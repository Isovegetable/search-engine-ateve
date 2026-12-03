"""Run the approved six-model round with the existing benchmark components."""
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from time import perf_counter
from importlib.metadata import version

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch

from src.benchmark.common.logger import run_logger
from src.benchmark.common.result_writer import run_lock
from src.benchmark.trec_dl.data_loader import file_sha256, load_dataset
from src.benchmark.trec_dl.run_trec_dl import model_options, read_config
from src.benchmark.trec_dl.runner import ModelYear, score_query
from src.rerankers.registry import ADAPTERS, create_reranker, model_specs

ROOT = Path.cwd()
RUN = "official-v1"
PRECISIONS = {
    "jina_v2": "float16",
    "bge_v2_m3": "float16",
    "mxbai_base_v2": "float16",
    "mxbai_large_v2": "float32",
    "qwen3_06b": "float16",
    "qwen3_4b": "float16",
}
YEARS = (2019, 2020)
DEVICE = torch.device("cuda:0")
MIB = 1024**2
OUT = ROOT / "outputs"
PRED = OUT / "predictions/trec_dl"
METRICS = OUT / "metrics/trec_dl" / RUN
LOG = OUT / "logs/trec_dl" / RUN
REPORT = OUT / "reports/trec_dl" / f"{RUN}-results.md"


class CudaUnavailable(RuntimeError):
    pass


def require_cuda(logger):
    available = torch.cuda.is_available()
    count = torch.cuda.device_count()
    logger.info("cuda_available=%s cuda_device_count=%s cuda_runtime=%s visible_devices=%s",
                available, count, torch.version.cuda, os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not available or count < 1 or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise CudaUnavailable("CUDA GPU 0 must be available and exclusively visible to this run")
    name = torch.cuda.get_device_name(0)
    logger.info("gpu=%s gpu_index=0 device=%s", name, DEVICE)
    if name != "Tesla P100-SXM2-16GB":
        raise CudaUnavailable(f"Unexpected GPU: {name}")
    return name


def gpu_sample():
    value = subprocess.check_output([
        "nvidia-smi", "-i", "0",
        "--query-gpu=utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=10)
    return tuple(int(part.strip()) for part in value.strip().split(","))


def verify_environment(logger):
    gpu = require_cuda(logger)
    assert (ROOT / "src/benchmark/trec_dl/run_trec_dl.py").is_file()
    config = read_config(ROOT / "configs/trec_dl.yaml")
    assert tuple(config["years"]) == YEARS and config["run_id"] == RUN and config["resume"]
    assert config["device"] == str(DEVICE)
    assert ROOT / config["predictions_dir"] == PRED
    assert ROOT / config["metrics_dir"] / RUN == METRICS
    assert ROOT / config["logs_dir"] / RUN == LOG
    specs = model_specs()
    for key, dtype in PRECISIONS.items():
        spec = specs[key]
        options = model_options(key, config["models"][key], ADAPTERS[key], spec)
        assert options["dtype"] == dtype and options["batch_size"] == 1
        model_path = ROOT / config["models_dir"] / spec["directory"]
        manifest_path = OUT / "logs/models" / f"{key}.manifest.json"
        manifest = json.loads(manifest_path.read_text())
        assert (manifest["repo_id"], manifest["revision"]) == (spec["repo_id"], spec["revision"])
        assert not manifest["partial_files"]
        for record in manifest["files"]:
            path = model_path / record["path"]
            assert record["status"] == "verified" and path.stat().st_size == record["bytes"], path
            assert file_sha256(path) == record["sha256"], path
        logger.info("preflight=checkpoint model=%s revision=%s sha256_files=%s",
                    key, spec["revision"], len(manifest["files"]))
    data = {}
    for year in YEARS:
        data[year] = load_dataset(ROOT / config["data_dir"], year)
        logger.info("preflight=data year=%s counts=%s sha256=%s",
                    year, data[year].counts, data[year].input_hashes)
    for directory in (PRED, METRICS, LOG, REPORT.parent):
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=directory):
            pass
    util, used = gpu_sample()
    free_gib = shutil.disk_usage(OUT).free / 1024**3
    logger.info("preflight=resources gpu_used_mib=%s gpu_util_pct=%s disk_free_gib=%.2f",
                used, util, free_gib)
    if used > 512 or util > 10:
        raise RuntimeError(f"GPU 0 is occupied: {used} MiB, {util}%")
    if free_gib < 2:
        raise RuntimeError(f"Insufficient output disk space: {free_gib:.2f} GiB")
    runtime = {
        "gpu": gpu,
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "transformers": version("transformers"),
    }
    return config, specs, data, runtime


class GpuSampler:
    def __init__(self, logger, model, year):
        self.logger = logger
        self.model = model
        self.year = year
        self.stop = Event()
        self.thread = Thread(target=self.poll, daemon=True)
        self.samples = []

    def __enter__(self):
        self.thread.start()
        return self

    def poll(self):
        while not self.stop.is_set():
            try:
                util, used = gpu_sample()
                self.samples.append(util)
                self.logger.info("stage=gpu_sample model=%s year=%s gpu_index=0 gpu_util_pct=%s gpu_used_mib=%s",
                                 self.model, self.year, util, used)
            except Exception:
                self.logger.exception("stage=gpu_sample model=%s year=%s", self.model, self.year)
            self.stop.wait(5)

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()


def release(adapter):
    adapter.unload()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_and_verify(adapter, key, year, logger):
    require_cuda(logger)
    started = perf_counter()
    adapter.load()
    actual_model = adapter.model.model if key.startswith("mxbai_") else adapter.model
    first = next(actual_model.parameters())
    assert first.device == DEVICE, f"Model parameter device is {first.device}"
    devices = {parameter.device for parameter in actual_model.parameters()}
    dtypes = {parameter.dtype for parameter in actual_model.parameters() if parameter.is_floating_point()}
    assert devices == {DEVICE}, devices
    assert dtypes == {adapter.dtype}, dtypes
    torch.cuda.synchronize(DEVICE)
    logger.info("stage=loaded model=%s year=%s parameter_device=%s inference_dtype=%s batch_size=%s load_seconds=%.4f",
                key, year, first.device, adapter.dtype, adapter.batch_size, perf_counter() - started)


def run_group(result, adapter, logger, record):
    key, year = result.model, result.dataset.year
    pending = result.pending()
    log_prefix = f"model={key} year={year}"
    logger.info("stage=group_start %s completed_queries=%d pending_queries=%d",
                log_prefix, 200 - len(pending), len(pending))
    if not pending:
        result.finalize()
        logger.info("status=complete %s resumed=true", log_prefix)
        return
    completed = 200 - len(pending)
    with GpuSampler(logger, key, year) as sampler:
        try:
            for attempt in (1, 2):
                if not pending:
                    break
                retry = []
                try:
                    load_and_verify(adapter, key, year, logger)
                except CudaUnavailable:
                    raise
                except Exception as exc:
                    logger.exception("stage=load %s affected_qids=%s", log_prefix, ",".join(pending))
                    record("load_failure", model=key, year=year, qids=pending,
                           oom=isinstance(exc, torch.cuda.OutOfMemoryError), error=str(exc))
                    break
                for qid in pending:
                    torch.cuda.reset_peak_memory_stats(DEVICE)
                    started = perf_counter()
                    error = None
                    try:
                        rows = score_query(adapter, key, result.dataset, qid)
                        torch.cuda.synchronize(DEVICE)
                    except Exception as exc:
                        oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "cuda out of memory" in str(exc).lower()
                        error = (str(exc), oom)
                        logger.exception("stage=score %s qid=%s attempt=%s cuda_oom=%s",
                                         log_prefix, qid, attempt, oom)
                    seconds = perf_counter() - started
                    peak = torch.cuda.max_memory_allocated(DEVICE)
                    reserved = torch.cuda.max_memory_reserved(DEVICE)
                    if error:
                        reason, oom = error
                        record("query", model=key, year=year, qid=qid, ok=False, oom=oom,
                               seconds=seconds, peak=peak, reserved=reserved, error=reason)
                        if oom and attempt == 1:
                            retry.append(qid)
                        gc.collect()
                        torch.cuda.empty_cache()
                        continue
                    result.save_query(qid, rows)
                    record("query", model=key, year=year, qid=qid, ok=True, oom=False,
                           seconds=seconds, peak=peak, reserved=reserved, candidates=len(rows))
                    completed += 1
                    logger.info("stage=query_complete %s qid=%s progress=%d/200 candidates=%d "
                                "inference_seconds=%.4f peak_allocated_mib=%.2f peak_reserved_mib=%.2f",
                                log_prefix, qid, completed, len(rows), seconds, peak / MIB, reserved / MIB)
                release(adapter)
                pending = retry
        finally:
            release(adapter)
    record("sampler", model=key, year=year, samples=sampler.samples)
    if completed == 200:
        result.finalize()
        logger.info("status=complete %s", log_prefix)
    else:
        logger.error("status=incomplete %s completed_queries=%d", log_prefix, completed)


def make_report(specs, logger):
    stats = {}
    for path in sorted(LOG.glob("telemetry-*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            group = (event["model"], event["year"])
            stats.setdefault(group, []).append(event)
    lines = [
        "# TREC DL19/20 六模型 GPU 正式评测",
        "",
        "运行 ID `official-v1`。设备 Tesla P100-SXM2-16GB，物理 GPU 0。运行使用完整官方候选和 Qrels。",
        "",
        "| 模型 | 年份 | 状态 | 完成 Query | nDCG@10 | MRR@10 | MAP | 成功推理总秒数 | 秒/Query | Query/秒 | 候选/秒 | 峰值显存 MiB | GPU 平均利用率 | CUDA OOM | 失败 Query | 精度 | Revision |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    complete_groups = 0
    for key, dtype in PRECISIONS.items():
        for year in YEARS:
            folder = PRED / str(year) / RUN / key
            metric = METRICS / str(year) / f"{key}.json"
            completed_qids = {path.stem for path in (folder / "queries").glob("*.json")}
            completed = len(completed_qids)
            complete = completed == 200 and metric.is_file() and (folder / "predictions.jsonl").is_file()
            events = stats.get((key, year), [])
            queries = [event for event in events if event["event"] == "query"]
            successful = {event["qid"]: event for event in queries if event["ok"]}
            failed_qids = ({event["qid"] for event in queries if not event["ok"]}
                           | {qid for event in events if event["event"] == "load_failure"
                              for qid in event["qids"]}) - completed_qids
            good_seconds = sum(event["seconds"] for event in successful.values())
            good_candidates = sum(event["candidates"] for event in successful.values())
            peak = max((event["peak"] for event in queries), default=0)
            utilization = [value for event in events if event["event"] == "sampler"
                           for value in event["samples"]]
            oom = sum(event.get("oom", False) for event in events)
            values = tuple(f"{x:.6f}" for x in (
                json.loads(metric.read_text())["aggregate"][name] for name in ("ndcg@10", "mrr@10", "map")
            )) if complete else ("—",) * 3
            timings = (
                f"{good_seconds:.3f}", f"{good_seconds / len(successful):.3f}",
                f"{len(successful) / good_seconds:.4f}", f"{good_candidates / good_seconds:.2f}",
            ) if good_seconds else ("—",) * 4
            reserved = max((event["reserved"] for event in queries), default=0)
            peak_cell = f"{peak / MIB:.2f} / {reserved / MIB:.2f}" if queries else "—"
            util_cell = f"{sum(utilization) / len(utilization):.1f}%" if utilization else "—"
            status = "完成" if complete else "未完成"
            complete_groups += complete
            cells = (key, year, status, f"{completed}/200", *values, *timings, peak_cell,
                     util_cell, oom, len(failed_qids), dtype, specs[key]["revision"])
            lines.append("| " + " | ".join(map(str, cells)) + " |")
            if failed_qids:
                logger.error("summary model=%s year=%s failed_qids=%s", key, year, ",".join(sorted(failed_qids)))
    failed_seconds = sum(event["seconds"] for events in stats.values() for event in events
                         if event["event"] == "query" and not event["ok"])
    success_seconds = sum(event["seconds"] for events in stats.values() for event in events
                          if event["event"] == "query" and event["ok"])
    lines.extend([
        "", f"共完成 {complete_groups}/12 组。已记录成功推理累计 {success_seconds:.3f} 秒，"
        f"失败推理尝试累计 {failed_seconds:.3f} 秒。",
        "", "每组成功推理耗时含输入验证、分词、GPU 前向、评分和同步。平均耗时与吞吐量按有计时记录的成功查询计算。"
        "峰值显存为 PyTorch allocated / reserved，GPU 利用率为组内每 5 秒采样的平均值，含加载和收尾。"
        "CUDA OOM 统计尝试次数，失败 Query 统计触发错误且仍缺少检查点的唯一 QID。",
        "", "完整预测、逐查询检查点和成绩分别保存在 `outputs/predictions/trec_dl` 和 "
        "`outputs/metrics/trec_dl/official-v1`。日志和计时记录见 `outputs/logs/trec_dl/official-v1`。",
    ])
    with NamedTemporaryFile("w", dir=REPORT.parent, encoding="utf-8", delete=False) as stream:
        stream.write("\n".join(lines) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary = Path(stream.name)
    try:
        if REPORT.exists() and "共完成 12/12 组" in REPORT.read_text():
            logger.info("Existing complete report preserved: %s", REPORT)
        else:
            os.replace(temporary, REPORT)
    finally:
        temporary.unlink(missing_ok=True)
    logger.info("status=round_finished complete_groups=%s report=%s", complete_groups, REPORT)
    return 0 if complete_groups == 12 else 1


def main():
    with run_lock(PRED / ".runs" / RUN), run_logger(LOG) as logger:
        config, specs, datasets, runtime = verify_environment(logger)
        with NamedTemporaryFile("w", dir=LOG, prefix="telemetry-", suffix=".jsonl",
                                encoding="utf-8", delete=False) as telemetry:
            def record(event, **values):
                print(json.dumps({"event": event, **values}, ensure_ascii=False), file=telemetry, flush=True)

            try:
                for key in PRECISIONS:
                    spec = specs[key]
                    options = config["models"][key]
                    model_runtime = dict(runtime)
                    if key.startswith("mxbai_"):
                        model_runtime["sentence_transformers"] = version("sentence-transformers")
                    metadata = {
                        "repo_id": spec["repo_id"], "revision": spec["revision"], "device": str(DEVICE),
                        "checkpoint": spec["directory"], "runtime": model_runtime, **options,
                    }
                    for year in YEARS:
                        logger.info("stage=group_setup model=%s year=%s revision=%s dtype=%s batch_size=%s",
                                    key, year, spec["revision"], options["dtype"], options["batch_size"])
                        try:
                            result = ModelYear(datasets[year], key, PRED / str(year) / RUN / key,
                                               METRICS / str(year) / f"{key}.json", metadata, True)
                            adapter = create_reranker(key, device=str(DEVICE),
                                                     dtype=getattr(torch, options["dtype"]),
                                                     batch_size=options["batch_size"],
                                                     models_dir=ROOT / config["models_dir"])
                            run_group(result, adapter, logger, record)
                        except CudaUnavailable:
                            raise
                        except Exception:
                            logger.exception("status=group_error model=%s year=%s", key, year)
            except CudaUnavailable:
                logger.exception("status=cuda_unavailable")
                make_report(specs, logger)
                return 2
            return make_report(specs, logger)


if __name__ == "__main__":
    sys.exit(main())
