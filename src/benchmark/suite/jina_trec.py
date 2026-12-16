"""Verify the Jina v3 attention backend before a separate TREC DL run."""
import argparse
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from importlib.metadata import version

from ...rerankers.registry import create_reranker, model_specs
from ..common.logger import run_logger
from ..common.result_writer import run_lock, write_json
from ..trec_dl.data_loader import Dataset, load_dataset
from ..trec_dl.runner import ModelYear, score_query
from . import jina_attention
from .data import sha256_file, verify_sources
from ..common.device import jina_v3_memory_guard, verify_model
from .scheduler import cards

ROOT = Path(__file__).resolve().parents[3]
RUN = "official-v1-jina-v3-query-blocks"
MODEL = "jina_v3"
ROWS = 384
SCORE_ATOL = 0.001
MIB = 1024**2
JUDGED_TOTALS = {2019: (43, 41042), 2020: (54, 50024)}


def judged_dataset(data: Dataset) -> Dataset:
    queries = {qid: query for qid, query in data.queries.items() if qid in data.qrels}
    subset = replace(
        data, queries=queries, candidates={qid: data.candidates[qid] for qid in queries},
        query_text_mismatches=tuple(qid for qid in data.query_text_mismatches if qid in queries),
    )
    if (subset.counts.queries, subset.counts.candidates) != JUDGED_TOTALS[data.year]:
        raise ValueError(f"Unexpected TREC DL {data.year} judged subset: {subset.counts}")
    return subset


def _environment(physical, logger):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(physical):
        raise RuntimeError("Exactly the selected P100 must be visible")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The requested P100 is unavailable")
    uuid, name, used = cards()[physical]
    if name != "Tesla P100-SXM2-16GB" or used > 512 or torch.cuda.get_device_name(0) != name:
        raise RuntimeError(f"Physical GPU {physical} is not an available P100")
    logger.info("gpu_physical=%s gpu_uuid=%s gpu=%s cuda=%s", physical, uuid, name, torch.version.cuda)
    return uuid


def _load(adapter, uuid):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA was lost before loading Jina v3")
    adapter.load()
    verify_model(adapter, MODEL, uuid)


def _parity(adapter, datasets, logger):
    comparisons = []
    for data in datasets:
        ordered = sorted(data.queries, key=lambda qid: len(data.candidates[qid]))
        for qid in ordered[:2]:
            with jina_v3_memory_guard(adapter):
                reference = score_query(adapter, MODEL, data, qid)
            with jina_attention.query_block_attention(adapter, ROWS):
                alternative = score_query(adapter, MODEL, data, qid)
            ranks = [row.pid for row in reference]
            if ranks != [row.pid for row in alternative]:
                raise RuntimeError(f"P100 parity failed: ranking changed for {data.year}/{qid}")
            largest = max(abs(old.relevance_score - new.relevance_score)
                          for old, new in zip(reference, alternative, strict=True))
            if largest > SCORE_ATOL:
                raise RuntimeError(f"P100 parity failed: score delta {largest} for {data.year}/{qid}")
            comparisons.append({"year": data.year, "qid": qid, "full_candidates": len(ranks),
                                "max_score_delta": largest, "identical_ranking": True})
            logger.info("stage=short_parity year=%s qid=%s candidates=%d max_score_delta=%g",
                        data.year, qid, len(ranks), largest)
    # These official queries have known listwise blocks beyond single-P100 eager capacity.
    for data in datasets:
        qid = {2019: "104861", 2020: "1127540"}[data.year]
        torch.cuda.reset_peak_memory_stats()
        with jina_attention.query_block_attention(adapter, ROWS):
            result = score_query(adapter, MODEL, data, qid)
        torch.cuda.synchronize()
        assert len(result) == len(data.candidates[qid]) and all(math.isfinite(row.relevance_score) for row in result)
        logger.info("stage=long_validation year=%s qid=%s candidates=%d peak_allocated_mib=%.2f",
                    data.year, qid, len(result), torch.cuda.max_memory_allocated() / MIB)
        comparisons.append({"year": data.year, "qid": qid, "full_candidates": len(result),
                            "peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
                            "known_eager_memory_block": True})
    return comparisons


def _run_year(adapter, result, uuid, physical, logger, telemetry):
    pending = result.pending()
    total = result.dataset.counts.queries
    completed = total - len(pending)
    logger.info("stage=group_start model=%s year=%s query_scope=official_judged_only progress=%d/%d",
                MODEL, result.dataset.year, completed, total)
    if not pending:
        result.finalize()
        return True
    try:
        _load(adapter, uuid)
        for qid in pending:
            begin = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            try:
                with jina_attention.query_block_attention(adapter, ROWS):
                    rows = score_query(adapter, MODEL, result.dataset, qid)
                torch.cuda.synchronize()
            except Exception:
                logger.exception("stage=score_failed year=%s qid=%s", result.dataset.year, qid)
                torch.cuda.empty_cache()
                continue
            result.save_query(qid, rows)
            completed += 1
            seconds = perf_counter() - begin
            peak = torch.cuda.max_memory_allocated()
            print(json.dumps({
                "event": "query", "model": MODEL, "year": result.dataset.year, "qid": qid,
                "ok": True, "seconds": seconds, "peak": peak, "gpu_physical": physical,
            }), file=telemetry, flush=True)
            logger.info("stage=query_complete year=%s qid=%s progress=%d/%d candidates=%d seconds=%.4f peak_mib=%.2f",
                        result.dataset.year, qid, completed, total, len(rows), seconds, peak / MIB)
    finally:
        adapter.unload()
        gc.collect()
        torch.cuda.empty_cache()
    missing = result.pending()
    if missing:
        logger.error("status=incomplete year=%s remaining_qids=%s", result.dataset.year, ",".join(missing))
        return False
    result.finalize()
    logger.info("status=complete year=%s result=%s", result.dataset.year, result.metrics_path)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, choices=(0, 1), default=0)
    parser.add_argument("--year", type=int, choices=(2019, 2020))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    predictions = ROOT / "outputs/predictions/trec_dl"
    logs = ROOT / "outputs/logs/trec_dl" / RUN
    metrics = ROOT / "outputs/metrics/trec_dl" / RUN
    with run_lock(predictions / ".runs" / RUN), run_logger(logs) as logger:
        uuid = _environment(args.physical, logger)
        spec = model_specs()[MODEL]
        manifest = json.loads((ROOT / "outputs/logs/models/jina_v3.manifest.json").read_text())
        if ((manifest["repo_id"], manifest["revision"]) != (spec["repo_id"], spec["revision"])
                or manifest["partial_files"] or not manifest["files"]
                or any(row["status"] != "verified" for row in manifest["files"])):
            raise ValueError("Jina v3 model manifest is incomplete or has a different revision")
        files = {row["path"]: {"size": row["bytes"], "sha256": row["sha256"]}
                 for row in manifest["files"]}
        verify_sources(ROOT / "models" / spec["directory"], files)
        years = (args.year,) if args.year else (2019, 2020)
        data = [load_dataset(ROOT / "data/raw/trec_dl/2019-2020", year) for year in years]
        runtime = {
            "repo_id": spec["repo_id"], "revision": spec["revision"], "device": "cuda:0",
            "checkpoint": spec["directory"], "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "dtype": "float16", "batch_size": 1, "transformers": version("transformers"),
            "attention_query_rows": ROWS, "backend_sha256": sha256_file(Path(jina_attention.__file__)),
        }
        proof_file = logs / (f"p100-parity-{args.year}.json" if args.year else "p100-parity.json")
        adapter = create_reranker(MODEL, device="cuda:0", batch_size=1)
        if proof_file.exists():
            if json.loads(proof_file.read_text())["model"] != runtime:
                raise ValueError("Jina v3 proof does not match the current runtime")
        else:
            try:
                _load(adapter, uuid)
                proof = {"model": runtime, "checks": _parity(adapter, data, logger)}
                write_json(proof_file, proof)
            finally:
                adapter.unload()
                gc.collect()
                torch.cuda.empty_cache()
        if args.validate_only:
            return 0
        failed = 0
        with NamedTemporaryFile("w", dir=logs, prefix="telemetry-", suffix=".jsonl", delete=False) as telemetry:
            for full_dataset in data:
                dataset = judged_dataset(full_dataset)
                result = ModelYear(dataset, MODEL, predictions / str(dataset.year) / RUN / MODEL,
                                   metrics / str(dataset.year) / f"{MODEL}.json",
                                   {**runtime, "query_scope": "official_judged_only"}, True)
                failed += not _run_year(adapter, result, uuid, args.physical, logger, telemetry)
        return int(bool(failed))


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    raise SystemExit(main())
