"""Dispatch the remaining official-v1 model/year groups to two exclusive GPUs."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import NamedTemporaryFile

import launch_round as single

from src.benchmark.common.logger import run_logger
from src.benchmark.common.result_writer import run_lock
from src.benchmark.trec_dl.data_loader import load_dataset
from src.benchmark.trec_dl.run_trec_dl import read_config

# Claim expensive groups early to reduce idle time at the end of the round.
REMAINING_ORDER = ("mxbai_base_v2", "mxbai_large_v2", "qwen3_4b", "qwen3_06b")
MODEL_ORDER = (*REMAINING_ORDER, "jina_v2", "bge_v2_m3")
SCRIPT = Path(__file__).resolve()
RUNTIME = single.LOG / "dual-runtime.json"


def inventory():
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,name,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=10)
    cards = {}
    for line in output.splitlines():
        index, name, uuid, used, utilization = (part.strip() for part in line.split(","))
        cards[int(index)] = {"name": name, "uuid": uuid, "used": int(used),
                             "utilization": int(utilization)}
    return cards


def configure_gpu(physical, uuid):
    def require_cuda(logger):
        available = single.torch.cuda.is_available()
        count = single.torch.cuda.device_count()
        logger.info("gpu_physical=%s gpu_uuid=%s cuda_available=%s cuda_device_count=%s cuda_runtime=%s",
                    physical, uuid, available, count, single.torch.version.cuda)
        if not available or count != 1 or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
            raise single.CudaUnavailable(f"Physical GPU {physical} must be exclusively visible")
        gpu = single.torch.cuda.get_device_name(0)
        if gpu != "Tesla P100-SXM2-16GB":
            raise single.CudaUnavailable(f"Unexpected GPU {gpu}")
        logger.info("gpu=%s gpu_physical=%s gpu_uuid=%s logical_device=cuda:0", gpu, physical, uuid)
        return gpu

    def gpu_sample():
        output = subprocess.check_output([
            "nvidia-smi", "-i", uuid, "--query-gpu=utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ], text=True, timeout=10)
        return tuple(int(item.strip()) for item in output.strip().split(","))

    single.require_cuda = require_cuda
    single.gpu_sample = gpu_sample


def jobs_are_complete(model, year):
    directory = single.PRED / str(year) / single.RUN / model
    return (
        (single.METRICS / str(year) / f"{model}.json").is_file()
        and (directory / "predictions.jsonl").is_file()
        and sum(1 for _ in (directory / "queries").glob("*.json")) == 200
    )


def worker(physical, uuid):
    configure_gpu(physical, uuid)
    config = read_config(single.ROOT / "configs/trec_dl.yaml")
    specs = single.model_specs()
    datasets = {}
    runtime = json.loads(RUNTIME.read_text())
    with run_logger(single.LOG) as logger:
        single.require_cuda(logger)
        logger.info("stage=worker_start gpu_physical=%s pid=%s", physical, os.getpid())
        with NamedTemporaryFile("w", dir=single.LOG, prefix=f"telemetry-gpu{physical}-",
                                suffix=".jsonl", encoding="utf-8", delete=False) as telemetry:
            def record(event, **values):
                serialized = json.dumps({"event": event, "gpu_physical": physical, **values},
                                        ensure_ascii=False)
                print(serialized, file=telemetry, flush=True)

            for key in MODEL_ORDER:
                spec = specs[key]
                options = config["models"][key]
                model_runtime = dict(runtime)
                if key.startswith("mxbai_"):
                    model_runtime["sentence_transformers"] = single.version("sentence-transformers")
                metadata = {
                    "repo_id": spec["repo_id"], "revision": spec["revision"],
                    "device": str(single.DEVICE), "checkpoint": spec["directory"],
                    "runtime": model_runtime, **options,
                }
                for year in single.YEARS:
                    lock_path = single.LOG / "group-locks" / f"{key}-{year}.lock"
                    with lock_path.open("a") as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        if jobs_are_complete(key, year):
                            continue
                        logger.info("stage=claim model=%s year=%s gpu_physical=%s revision=%s dtype=%s",
                                    key, year, physical, spec["revision"], options["dtype"])
                        try:
                            if year not in datasets:
                                datasets[year] = load_dataset(single.ROOT / config["data_dir"], year)
                            result = single.ModelYear(
                                datasets[year], key, single.PRED / str(year) / single.RUN / key,
                                single.METRICS / str(year) / f"{key}.json", metadata, True,
                            )
                            adapter = single.create_reranker(
                                key, device=str(single.DEVICE),
                                dtype=getattr(single.torch, options["dtype"]),
                                batch_size=options["batch_size"],
                                models_dir=single.ROOT / config["models_dir"],
                            )
                            single.run_group(result, adapter, logger, record)
                        except single.CudaUnavailable:
                            logger.exception("status=cuda_unavailable gpu_physical=%s", physical)
                            return 2
                        except Exception:
                            logger.exception("status=group_error model=%s year=%s gpu_physical=%s",
                                             key, year, physical)
    return 0


def publish_report(specs, logger, statuses):
    target = single.REPORT
    with NamedTemporaryFile(dir=single.LOG, prefix="report-staging-", delete=False) as file:
        staging = Path(file.name)
    single.REPORT = staging
    try:
        status = single.make_report(specs, logger)
        report = staging.read_text()
    finally:
        single.REPORT = target
        staging.unlink(missing_ok=True)
    report = report.replace(
        "设备 Tesla P100-SXM2-16GB，物理 GPU 0。",
        "设备为两张 Tesla P100-SXM2-16GB。首轮使用物理 GPU 0，后续按模型年份组在 GPU 0 和 1 上续跑。",
    )
    devices = {}
    for path in sorted(single.LOG.glob("telemetry-*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event["event"] == "query" and event["ok"]:
                group = (event["model"], event["year"])
                devices.setdefault(group, set()).add(event.get("gpu_physical", 0))
    rows = ["", "## 物理 GPU 分配", "", "| 模型 | 年份 | GPU |", "| --- | ---: | --- |"]
    for key in single.PRECISIONS:
        for year in single.YEARS:
            values = ", ".join(map(str, sorted(devices.get((key, year), set())))) or "—"
            rows.append(f"| {key} | {year} | {values} |")
    rows += ["", "双卡续跑的两张 GPU 各自只向对应进程暴露一张物理卡，进程内设备名均为 `cuda:0`。"
             "推理累计秒数为各组相加，双卡执行期间部分组的实际时段重叠。", ""]
    output = report + "\n".join(rows)
    if not (target.is_file() and "共完成 12/12 组" in target.read_text()):
        with NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(output)
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
    logger.info("status=dual_round_finished worker_statuses=%s report=%s", statuses, target)
    return status


def controller():
    with run_lock(single.PRED / ".runs" / single.RUN), run_logger(single.LOG) as logger:
        cards = inventory()
        for physical in (0, 1):
            card = cards[physical]
            if card["name"] != "Tesla P100-SXM2-16GB" or card["used"] > 512 or card["utilization"] > 10:
                raise RuntimeError(f"GPU {physical} is unavailable: {card}")
        _, specs, _, runtime = single.verify_environment(logger)
        RUNTIME.write_text(json.dumps(runtime))
        (single.LOG / "group-locks").mkdir(exist_ok=True)
        workers = []

        def stop_workers(signum, frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, stop_workers)
        try:
            for physical in (0, 1):
                uuid = cards[physical]["uuid"]
                environment = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid}
                argv = [sys.executable, str(SCRIPT), "--worker", str(physical), uuid]
                process = subprocess.Popen(argv, env=environment)
                workers.append(process)
            statuses = [process.wait() for process in workers]
        finally:
            for process in workers:
                if process.poll() is None:
                    process.terminate()
            for process in workers:
                if process.poll() is None:
                    process.wait()
        return publish_report(specs, logger, statuses)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        raise SystemExit(worker(int(sys.argv[2]), sys.argv[3]))
    raise SystemExit(controller())
