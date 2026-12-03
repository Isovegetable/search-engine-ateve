"""Dispatch admitted dataset/model jobs to two independent P100 processes."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import mkdtemp
from time import sleep

from ..common.logger import run_logger
from ..common.result_writer import atomic_output, run_lock, write_json
from .admission import FOLDERS, ORDER
from .data import sha256_file, verify_sources

ROOT = Path(__file__).resolve().parents[3]
READY = {"READY", "PARTIAL_READY"}


def cards() -> dict[int, tuple[str, str, int]]:
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.used",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=10)
    result = {}
    for line in output.splitlines():
        index, uuid, name, memory = (item.strip() for item in line.split(","))
        result[int(index)] = (uuid, name, int(memory))
    return result


def _finished(paths, expected: int) -> bool:
    run_id, predictions, metrics = paths
    if not (predictions / "predictions.jsonl").is_file() or not metrics.is_file():
        return False
    record = json.loads(metrics.read_text())
    if record["run_id"] != run_id or record["counts"]["queries"] != expected:
        raise ValueError(f"Published metrics conflict with {run_id}")
    return True


def _jobs(catalog, benchmark):
    for item in catalog["tasks"]:
        if item["benchmark"] == benchmark and item["status"] in READY and item.get("format"):
            yield item


def worker(settings, catalog, physical, uuid, attempt, logger):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from ...rerankers.registry import model_specs
    from .runner import MODELS, job_paths, run_job

    specs = model_specs()
    locks = ROOT / "outputs/logs/suite/.locks"
    outstanding = [(task, model, job_paths(ROOT, task, model, specs[model]["revision"], settings.round_id))
                   for task in _jobs(catalog, settings.benchmark) for model in MODELS]
    while outstanding:
        next_pass = []
        for task, model, paths in outstanding:
            run_id = paths[0]
            result_path = attempt / f"{run_id}.json"
            if _finished(paths, task["counts"]["queries"]) or result_path.exists():
                continue
            with ExitStack() as claimed:
                try:
                    claimed.enter_context(run_lock(locks / f"job-{run_id}"))
                    claimed.enter_context(run_lock(locks / f"model-{model}"))
                except RuntimeError:
                    next_pass.append((task, model, paths))
                    continue
                if _finished(paths, task["counts"]["queries"]) or result_path.exists():
                    continue
                logger.info("status=claimed gpu=%s benchmark=%s dataset=%s split=%s model=%s run_id=%s",
                            physical, settings.benchmark, task["dataset"], task["split"], model, run_id)
                try:
                    success = run_job(ROOT, task, model, physical, uuid, settings.round_id, logger)
                except Exception:
                    logger.exception("status=error gpu=%s run_id=%s", physical, run_id)
                    success = False
                write_json(result_path, {"success": success, "gpu": physical, "run_id": run_id})
        outstanding = next_pass
        if outstanding:
            sleep(3)
    return 0


def wait_for_trec(logger):
    base = ROOT / "outputs/logs/trec_dl"
    job = base / "official-v1"
    while True:
        exit_file = job / "exit_code"
        if exit_file.is_file() and exit_file.read_text().strip():
            code = int(exit_file.read_text())
            if code:
                raise RuntimeError(f"TREC official-v1 exited with {code}. Wait for checkpoint recovery.")
            log = job / "verification.log"
            if log.is_file() and "verified_groups=12/12 benchmark_exit_code=0 " in log.read_text():
                logger.info("prerequisite=trec_dl status=verified")
                return
        pid = int((base / "official-v1.pid").read_text())
        verifier = int((job / "verification.pid").read_text())
        def active(item):
            try:
                return not Path(f"/proc/{item}/stat").read_text().split(") ", 1)[1].startswith("Z ")
            except FileNotFoundError:
                return False

        if not any(active(item) for item in (pid, verifier)):
            raise RuntimeError("TREC stopped without publishing proof of all twelve groups")
        sleep(20)


def wait_for_jina_v35(logger, run_id):
    base = ROOT / "outputs/logs/trec_dl"
    pid_file = base / f"{run_id}.pid"
    if not pid_file.is_file():
        return
    pid = int(pid_file.read_text())
    launcher = f"outputs/logs/trec_dl/{run_id}/launch_jina_v35.py".encode()
    command = Path(f"/proc/{pid}/cmdline")
    waiting = False
    while True:
        try:
            active = launcher in command.read_bytes()
        except FileNotFoundError:
            active = False
        if not active:
            return
        if not waiting:
            logger.info("status=waiting_for_gpu gpu=1 run_id=%s pid=%s", run_id, pid)
            waiting = True
        sleep(20)


def publish_status(settings, catalog, logger):
    from ...rerankers.registry import model_specs
    from .runner import MODELS, job_paths

    reports = ROOT / "outputs/reports" / FOLDERS[settings.benchmark]
    specs = model_specs()
    rows = []
    for task in catalog["tasks"]:
        if task["benchmark"] != settings.benchmark:
            continue
        if task["status"] not in READY or not task.get("format"):
            rows.append({"dataset": task["dataset"], "split": task["split"], "model": None,
                         "status": task["status"], "reason": task["reason"]})
            continue
        for model in MODELS:
            run_id, predictions, metrics = job_paths(ROOT, task, model, specs[model]["revision"],
                                                     settings.round_id)
            complete = _finished((run_id, predictions, metrics), task["counts"]["queries"])
            record = {"dataset": task["dataset"], "split": task["split"], "model": model,
                      "model_revision": specs[model]["revision"], "run_id": run_id,
                      "status": "complete" if complete else "incomplete"}
            preflight = predictions / "input-preflight.json"
            if not complete and preflight.is_file():
                blocked = json.loads(preflight.read_text())["blocked_qids"]
                if blocked:
                    record.update(status="incomplete", failed_queries=len(blocked),
                                  reason=f"{len(blocked)} 个完整查询超出模型输入约束，详见 {preflight}")
            if complete:
                data = json.loads(metrics.read_text())
                if sha256_file(predictions / "predictions.jsonl") != data["predictions_sha256"]:
                    raise ValueError(f"Published prediction checksum failed: {run_id}")
                record["metrics_sha256"] = sha256_file(metrics)
                for key in ("counts", "aggregate", "primary_metric", "gpu_indexes",
                            "dtype", "inference_seconds", "candidate_throughput", "mean_query_seconds",
                            "peak_allocated_mib", "failed_queries", "archive_manifest_sha256",
                            "predictions_sha256"):
                    record[key] = data[key]
            rows.append(record)
    revision = settings.attempt.name
    path = reports / f"{settings.round_id}-{revision}.json"
    write_json(path, {"benchmark": settings.benchmark, "results": rows})
    with atomic_output(path.with_suffix(".md")) as stream:
        stream.write(f"# {settings.benchmark} 正式评测\n\n")
        stream.write("| 子任务 | 划分 | 模型 | 状态 | nDCG@10 | MRR@10 | MAP | 主指标 | 推理秒 | 显存 MiB |\n")
        stream.write("| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |\n")
        for row in rows:
            score = row.get("aggregate", {})
            primary = row.get("primary_metric")
            label = f"{primary} {score[primary]:.6f}" if primary else "—"
            cells = (row["dataset"], row["split"] or "—", row["model"] or "—", row["status"],
                     *(f"{score[key]:.6f}" if key in score else "—"
                       for key in ("ndcg@10", "mrr@10", "map")), label,
                     row.get("inference_seconds", "—"), row.get("peak_allocated_mib", "—"))
            stream.write("| " + " | ".join(map(str, cells)) + " |\n")
    failed = sum(row["status"] == "incomplete" for row in rows)
    logger.info("phase_status=%s incomplete=%s report=%s", "incomplete" if failed else "complete",
                failed, path.with_suffix(".md"))
    return int(bool(failed))


def controller(settings, catalog, logger):
    if settings.after_trec:
        wait_for_trec(logger)
    from ...rerankers.registry import model_specs
    from .runner import MODELS, processed_source, source

    tasks = list(_jobs(catalog, settings.benchmark))
    for task in tasks:
        cache = source(task, ROOT)
        if any(not (cache / path).exists() for path in task["files"]):
            raise FileNotFoundError(f"Admitted dataset is not cached: {cache}")
        prepared = processed_source(task, ROOT)
        if prepared and any(not (prepared / path).exists() for path in task["processed_files"]):
            raise FileNotFoundError(f"First-stage artifacts are not cached: {prepared}")
    if not tasks:
        logger.info("phase_status=blocked benchmark=%s", settings.benchmark)
        return publish_status(settings, catalog, logger)
    specs = model_specs()
    for model in MODELS:
        spec = specs[model]
        manifest_path = ROOT / "outputs/logs/models" / f"{model}.manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if ((manifest["repo_id"], manifest["revision"]) != (spec["repo_id"], spec["revision"])
                or manifest["partial_files"] or any(row["status"] != "verified" for row in manifest["files"])):
            raise ValueError(f"Model archive does not match the pinned revision for {model}")
        files = {row["path"]: row for row in manifest["files"]}
        verify_sources(ROOT / "models" / spec["directory"], files)
        logger.info("preflight=model_verified model=%s revision=%s files=%d",
                    model, spec["revision"], len(files))
    for run_id in ("official-v1-jina-v35", "official-v1-jina-v35-judged"):
        wait_for_jina_v35(logger, run_id)
    gpus = cards()
    processes = []
    def terminate(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    try:
        for physical in (0, 1):
            uuid, name, memory = gpus[physical]
            if name != "Tesla P100-SXM2-16GB" or memory > 512:
                raise RuntimeError(f"GPU {physical} not ready: {name}, used MiB {memory}")
        for physical in (0, 1):
            uuid = gpus[physical][0]
            argv = [sys.executable, "-m", "src.benchmark.suite.scheduler", str(settings.catalog),
                    "--benchmark", settings.benchmark, "--round-id", settings.round_id,
                    "--attempt", str(settings.attempt), "--worker", str(physical), "--uuid", uuid]
            env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                   "CUDA_VISIBLE_DEVICES": str(physical)}
            processes.append(subprocess.Popen(argv, cwd=ROOT, env=env))
        statuses = [process.wait() for process in processes]
        logger.info("benchmark=%s worker_exit_codes=%s", settings.benchmark, statuses)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            if process.poll() is None:
                process.wait()
    return publish_status(settings, catalog, logger)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--benchmark", choices=ORDER[1:], required=True)
    parser.add_argument("--round-id", default="suite-v1")
    parser.add_argument("--after-trec", action="store_true")
    parser.add_argument("--worker", type=int, choices=(0, 1))
    parser.add_argument("--uuid")
    parser.add_argument("--attempt", type=Path)
    options = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", options.round_id):
        parser.error("Invalid round ID")
    options.catalog = options.catalog.resolve()
    catalog = json.loads(options.catalog.read_text())
    logs = ROOT / "outputs/logs/suite" / FOLDERS[options.benchmark]
    logs.mkdir(parents=True, exist_ok=True)
    if options.worker is not None:
        if options.attempt is None or options.uuid is None:
            parser.error("Worker requires its attempt directory and physical GPU UUID")
        with run_logger(options.attempt / f"gpu-{options.worker}") as logger:
            return worker(options, catalog, options.worker, options.uuid, options.attempt, logger)
    with run_lock(ROOT / "outputs/logs/suite/.locks/controller"), run_logger(logs) as logger:
        options.attempt = Path(mkdtemp(prefix="round-", dir=logs))
        return controller(options, catalog, logger)


if __name__ == "__main__":
    raise SystemExit(main())
