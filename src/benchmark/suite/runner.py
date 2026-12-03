"""Execute one fixed-candidate job on a verified physical P100."""
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
import json
import logging
from math import isfinite
import os
from pathlib import Path
import re
from shutil import disk_usage
import subprocess
from time import perf_counter

import torch

from ...rerankers.registry import create_reranker, model_specs
from ..common.result_writer import atomic_output, write_json
from ..trec_dl.protocol import ranking_key
from ..trec_dl.runner import jina_v3_memory_guard
from . import jina_attention
from .data import Dataset, load_dataset, sha256_file
from .input_preflight import check_inputs, query_text
from .metrics import evaluate

MIB = 1024**2
DEVICE = torch.device("cuda:0")
MODELS = ("jina_v3", "jina_v2", "bge_v2_m3", "mxbai_base_v2",
          "mxbai_large_v2", "qwen3_06b", "qwen3_4b")
RESULT_VERSION = 1


def job_paths(root: Path, task: dict, model: str, revision: str, round_id: str):
    key = (task["benchmark"], task["dataset"], task["split"], task["format"], model, revision)
    identity = sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()[:16]
    slug = re.sub(r"[^a-z0-9]+", "-", task["dataset"].lower()).strip("-")
    run_id = f"{round_id}-{slug}-{task['split']}-{model}-{identity}"
    relative = Path(task["directory"], task["split"], run_id)
    out = root / "outputs"
    return run_id, out / "predictions" / relative, out / "metrics" / relative / "metrics.json"


def source(task: dict, root: Path) -> Path:
    path = root / "data/raw" / task["cache_path"]
    if not path.resolve().is_relative_to((root / "data/raw").resolve()):
        raise ValueError(f"Unexpected cache path {path}")
    return path


def processed_source(task: dict, root: Path) -> Path | None:
    if not task.get("processed_path"):
        return None
    parent = root / "data/processed"
    path = parent / task["processed_path"]
    if not path.resolve().is_relative_to(parent.resolve()):
        raise ValueError(f"Unexpected processed cache path {path}")
    return path


def _model_metadata(task: dict, spec: dict, model: str, run_id: str) -> dict:
    return {
        "result_version": RESULT_VERSION,
        "run_id": run_id,
        "benchmark": task["benchmark"], "dataset": task["dataset"], "split": task["split"],
        "model_name": model, "model_revision": spec["revision"], "model_repository": spec["repo_id"],
        "dtype": spec.get("runtime_dtype", "float16"), "batch_size": 1,
        "source_files": task["files"], "source_revisions": task["sources"],
        "protocol_source": task["protocol_source"], "primary_metric": task["primary_metric"],
        "archive_manifest_sha256": task["archive_manifest_sha256"],
        "first_stage": task.get("first_stage"),
        "runtime": {
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "transformers": version("transformers"),
        },
    }


def _jina_backend(root: Path, metadata: dict) -> int | None:
    proof = root / "outputs/logs/trec_dl/official-v1-jina-v3-query-blocks/p100-parity.json"
    if not proof.exists():
        metadata["attention_backend"] = "native-eager"
        return None
    verified = json.loads(proof.read_text())
    settings = verified["model"]
    runtime = metadata["runtime"]
    successful_years = {check["year"] for check in verified["checks"] if check.get("known_eager_memory_block")}
    parity_years = {check["year"] for check in verified["checks"] if check.get("identical_ranking")}
    if (settings["revision"] != metadata["model_revision"]
            or settings["backend_sha256"] != sha256_file(Path(jina_attention.__file__))
            or any(settings[key] != runtime[key] for key in ("torch", "cuda", "transformers"))
            or successful_years != {2019, 2020} or parity_years != {2019, 2020}):
        raise ValueError("Jina v3 P100 attention proof does not match the current runtime")
    rows = settings["attention_query_rows"]
    if type(rows) is not int or rows < 1:
        raise ValueError("Invalid Jina v3 attention proof")
    metadata["attention_backend"] = {
        "name": "native-eager-per-query-block", "query_rows": rows, "proof_sha256": sha256_file(proof),
    }
    return rows


def _verify_model(adapter, model_name: str, expected_uuid: str) -> None:
    model = adapter.model.model if model_name.startswith("mxbai_") else adapter.model
    parameters = model.parameters()
    actual = next(parameters)
    if actual.device != DEVICE:
        raise RuntimeError(f"Model parameters are on {actual.device}, expected {DEVICE}")
    for parameter in model.parameters():
        if parameter.device != DEVICE or (parameter.is_floating_point() and parameter.dtype != adapter.dtype):
            raise RuntimeError(f"Model uses unexpected parameter device or precision: {parameter.device}, {parameter.dtype}")
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits",
    ], text=True, timeout=10)
    devices = {uuid.strip() for line in processes.splitlines()
               if len(cells := line.split(",")) == 2
               for pid, uuid in [cells] if pid.strip() == str(os.getpid())}
    if devices != {expected_uuid}:
        raise RuntimeError(f"Cannot verify model process on physical GPU {expected_uuid}: {devices}")


def _rank(adapter, query, corpus) -> list[dict]:
    result = adapter.rerank(query_text(query), [corpus[pid] for pid in query.candidates])
    indexes = [row["index"] for row in result]
    if any(type(i) is not int for i in indexes) or sorted(indexes) != list(range(len(query.candidates))):
        raise ValueError("Adapter returned an invalid or incomplete candidate permutation")
    if not all(isfinite(row["relevance_score"]) for row in result):
        raise ValueError("Adapter returned a nonfinite score")
    result = sorted(result, key=lambda row: ranking_key(row["relevance_score"], row["index"] + 1))
    return [{
        "pid": query.candidates[row["index"]], "original_rank": row["index"] + 1,
        "reranked_rank": rank, "relevance_score": float(row["relevance_score"]),
    } for rank, row in enumerate(result, 1)]


def _checkpoint(directory: Path, qid: str) -> Path:
    return directory / "queries" / f"{sha256(qid.encode()).hexdigest()}.json"


def _read(directory: Path, qid: str, query) -> dict:
    checkpoint = json.loads(_checkpoint(directory, qid).read_text())
    rows = checkpoint["rows"]
    if checkpoint["qid"] != qid or len(rows) != len(query.candidates):
        raise ValueError(f"Invalid checkpoint length or QID for {qid}")
    expected = dict(zip(query.candidates, range(1, len(query.candidates) + 1), strict=True))
    previous = (-float("inf"), 0)
    for rank, row in enumerate(rows, 1):
        score = row["relevance_score"]
        if (not isfinite(score) or row["reranked_rank"] != rank
                or expected.pop(row["pid"], None) != row["original_rank"]):
            raise ValueError(f"Invalid checkpoint prediction for {qid}/{row['pid']}")
        key = ranking_key(score, row["original_rank"])
        if key < previous:
            raise ValueError(f"Invalid checkpoint ranking order for {qid}")
        previous = key
    return checkpoint


def _finalize(data: Dataset, task: dict, metadata: dict, directory: Path, metrics_path: Path) -> dict:
    ranks, timings, peaks, reserved, gpu_ids = {}, [], [], [], set()
    fields = {key: metadata[key] for key in
              ("benchmark", "dataset", "split", "model_name", "model_revision")}
    with atomic_output(directory / "predictions.jsonl", accept_identical=True) as stream:
        for qid, query in data.queries.items():
            checkpoint = _read(directory, qid, query)
            rows = checkpoint["rows"]
            ranks[qid] = [(row["pid"], row["relevance_score"]) for row in rows]
            timings.append(checkpoint["seconds"])
            peaks.append(checkpoint["peak"])
            reserved.append(checkpoint["reserved"])
            gpu_ids.add(checkpoint["gpu_index"])
            for row in rows:
                stream.write(json.dumps({**fields, "qid": qid, **row},
                                        ensure_ascii=False, allow_nan=False) + "\n")
        metrics = evaluate(data, ranks, task)
    total = sum(timings)
    result = {**metadata, **metrics, "counts": data.counts(), "precision": metadata["dtype"],
              "gpu_name": "Tesla P100-SXM2-16GB", "gpu_indexes": sorted(gpu_ids),
              "inference_seconds": total, "mean_query_seconds": total / len(timings),
              "query_throughput": len(timings) / total,
              "candidate_throughput": data.counts()["candidates"] / total,
              "peak_allocated_mib": max(peaks) / MIB, "peak_reserved_mib": max(reserved) / MIB,
              "failed_queries": 0, "excluded_qids": data.excluded_qids,
              "predictions_sha256": sha256_file(directory / "predictions.jsonl")}
    write_json(metrics_path, result, accept_identical=True)
    return result


def run_job(root: Path, task, model, physical: int, uuid: str, round_id: str,
            log: logging.Logger) -> bool:
    spec = model_specs()[model]
    run_id, directory, metrics_path = job_paths(root, task, model, spec["revision"], round_id)
    data = load_dataset(task, source(task, root), processed_source(task, root))
    if data.counts() != task["counts"]:
        raise ValueError(f"Dataset no longer matches admission counts: {run_id}")
    metadata = _model_metadata(task, spec, model, run_id)
    jina_rows = _jina_backend(root, metadata) if model == "jina_v3" else None
    path = directory / "manifest.json"
    write_json(path, metadata, accept_identical=True)
    pending = []
    for qid, query in data.queries.items():
        if _checkpoint(directory, qid).exists():
            _read(directory, qid, query)
        else:
            pending.append(qid)
    if pending and ((directory / "predictions.jsonl").exists() or metrics_path.exists()):
        raise ValueError(f"Final outputs exist with missing checkpoints: {run_id}")
    pending_candidates = sum(len(data.queries[qid].candidates) for qid in pending)
    representative = {
        "benchmark": task["benchmark"], "dataset": task["dataset"], "split": task["split"],
        "model_name": model, "model_revision": spec["revision"],
        "qid": "0" * 32, "pid": "0" * 64, "original_rank": 1000,
        "reranked_rank": 1000, "relevance_score": 0.000000000000000001,
    }
    final_bytes = len(json.dumps(representative, ensure_ascii=False).encode()) + 1
    # Reserve room for pending rows, the full final file and a second active worker.
    required = (pending_candidates * 180 + data.counts()["candidates"] * final_bytes) * 2 + 1024**3
    if disk_usage(directory).free < required:
        raise OSError(f"Insufficient free disk space for {run_id}: need {required} bytes")
    log.info("status=start run_id=%s gpu=%s uuid=%s completed=%d pending=%d revision=%s dtype=%s",
             run_id, physical, uuid, len(data.queries) - len(pending), len(pending),
             spec["revision"], metadata["dtype"])
    preflight_path = directory / "input-preflight.json"
    preflight_identity = {
        "run_id": run_id, "counts": data.counts(),
        "inputs": {name: info["sha256"] for name, info in task["files"].items()},
        "processed": {name: info["sha256"] for name, info in task.get("processed_files", {}).items()},
        "transformers": metadata["runtime"]["transformers"],
    }
    if pending and not preflight_path.is_file():
        failures = check_inputs(model, data, data.queries)
        write_json(preflight_path, {**preflight_identity, "blocked_qids": failures})
    if pending:
        preflight = json.loads(preflight_path.read_text())
        if any(preflight.get(key) != value for key, value in preflight_identity.items()):
            raise ValueError(f"Input preflight does not match admitted data for {run_id}")
        if preflight["blocked_qids"]:
            log.error("status=input_blocked run_id=%s blocked_queries=%d report=%s",
                      run_id, len(preflight["blocked_qids"]), preflight_path)
            return False
    initial = pending
    for attempt in (1, 2):
        if not pending:
            break
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError(f"CUDA unavailable for physical GPU {physical}")
        adapter = create_reranker(model, device=str(DEVICE), batch_size=metadata["batch_size"])
        retry = []
        try:
            adapter.load()
            _verify_model(adapter, model, uuid)
            log.info("status=loaded model=%s device=%s gpu=%s dtype=%s batch_size=%s",
                     model, DEVICE, physical, adapter.dtype, adapter.batch_size)
            for qid in pending:
                query = data.queries[qid]
                torch.cuda.reset_peak_memory_stats(DEVICE)
                begin = perf_counter()
                failed = False
                try:
                    if model != "jina_v3":
                        guard = nullcontext()
                    elif jina_rows is None:
                        guard = jina_v3_memory_guard(adapter)
                    else:
                        guard = jina_attention.query_block_attention(adapter, jina_rows)
                    with guard:
                        rows = _rank(adapter, query, data.corpus)
                    torch.cuda.synchronize(DEVICE)
                except Exception as error:
                    oom = isinstance(error, torch.cuda.OutOfMemoryError)
                    log.exception("status=query_failed run_id=%s qid=%s gpu=%s cuda_oom=%s",
                                  run_id, qid, physical, oom)
                    if oom and attempt == 1:
                        retry.append(qid)
                    failed = True
                if failed:
                    torch.cuda.empty_cache()
                    continue
                write_json(_checkpoint(directory, qid), {
                    "qid": qid, "rows": rows, "seconds": perf_counter() - begin,
                    "gpu_index": physical,
                    "peak": torch.cuda.max_memory_allocated(DEVICE),
                    "reserved": torch.cuda.max_memory_reserved(DEVICE),
                })
        except Exception:
            log.exception("status=model_failed run_id=%s gpu=%s", run_id, physical)
            break
        finally:
            adapter.unload()
        pending = retry
    missing = [qid for qid in initial if not _checkpoint(directory, qid).exists()]
    if missing:
        log.error("status=incomplete run_id=%s failed_query_count=%s missing_qids=%s",
                  run_id, len(missing), ",".join(missing))
        return False
    result = _finalize(data, task, metadata, directory, metrics_path)
    log.info("status=complete run_id=%s counts=%s aggregate=%s inference_seconds=%.3f "
             "mean_query_seconds=%.3f candidate_throughput=%.2f peak_allocated_mib=%.2f failed_queries=0",
             run_id, result["counts"], result["aggregate"], result["inference_seconds"],
             result["mean_query_seconds"], result["candidate_throughput"], result["peak_allocated_mib"])
    return True
