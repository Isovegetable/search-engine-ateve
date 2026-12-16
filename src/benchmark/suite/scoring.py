"""Ranking, resumable per-query files and finalization for fixed candidate pools."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from ..common.ranking import ranking_key
from ..common.result_writer import atomic_output, write_json
from .data import Dataset, sha256_file
from .input_preflight import query_text
from .metrics import evaluate

MIB = 1024**2


def rank_query(adapter, query, corpus) -> list[dict]:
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


def checkpoint_path(directory: Path, qid: str) -> Path:
    return directory / "queries" / f"{sha256(qid.encode()).hexdigest()}.json"


def read_checkpoint(directory: Path, qid: str, query) -> dict:
    checkpoint = json.loads(checkpoint_path(directory, qid).read_text())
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


def finalize_results(data: Dataset, task: dict, metadata: dict, directory: Path, metrics_path: Path) -> dict:
    ranks, timings, peaks, reserved, gpu_ids = {}, [], [], [], set()
    fields = {key: metadata[key] for key in
              ("benchmark", "dataset", "split", "model_name", "model_revision")}
    with atomic_output(directory / "predictions.jsonl", accept_identical=True) as stream:
        for qid, query in data.queries.items():
            checkpoint = read_checkpoint(directory, qid, query)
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
