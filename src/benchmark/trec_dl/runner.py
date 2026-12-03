"""Score complete candidate lists and publish complete model/year results."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import gc
import json
import logging
import math
from pathlib import Path

import torch

from ..common.metrics import evaluate
from ..common.result_writer import atomic_output, write_json
from .data_loader import Candidate, Dataset
from .protocol import METRICS, PRIMARY_METRIC, Qid, ranking_key

# Bump when a change makes predictions or their interpretation incompatible.
RESULT_VERSION = 1


@dataclass(frozen=True)
class Prediction:
    year: int
    qid: Qid
    pid: str
    original_rank: int
    reranked_rank: int
    relevance_score: float
    model_name: str


def score_query(adapter, model_name: str, dataset: Dataset, qid: Qid) -> list[Prediction]:
    candidates = dataset.candidates[qid]
    scored = adapter.rerank(dataset.queries[qid], [item.passage for item in candidates])
    indexes = [row["index"] for row in scored]
    if any(type(index) is not int for index in indexes) or sorted(indexes) != list(range(len(candidates))):
        raise ValueError("Adapter must score each candidate index exactly once")
    if not all(math.isfinite(row["relevance_score"]) for row in scored):
        raise ValueError("Adapter produced a non-finite score")
    ranked = sorted(scored, key=lambda row: ranking_key(
        row["relevance_score"], candidates[row["index"]].original_rank
    ))
    return [
        Prediction(dataset.year, qid, candidates[row["index"]].pid,
                   candidates[row["index"]].original_rank, rank,
                   float(row["relevance_score"]), model_name)
        for rank, row in enumerate(ranked, 1)
    ]


def _validate_rows(rows, candidates: list[Candidate], year: int, qid: Qid, model_name: str) -> None:
    expected = {item.pid: item.original_rank for item in candidates}
    if len(rows) != len(expected):
        raise ValueError(f"qid {qid}: expected {len(expected)} predictions, got {len(rows)}")
    previous = (-math.inf, 0)
    for rank, row in enumerate(rows, 1):
        if (row.year, row.qid, row.model_name, row.reranked_rank) != (year, qid, model_name, rank):
            raise ValueError(f"qid {qid}: prediction metadata or reranked rank mismatch")
        if expected.pop(row.pid, None) != row.original_rank or not math.isfinite(row.relevance_score):
            raise ValueError(f"qid {qid}: invalid candidate or score for pid {row.pid}")
        key = ranking_key(row.relevance_score, row.original_rank)
        if key < previous:
            raise ValueError(f"qid {qid}: invalid ranking order")
        previous = key


class ModelYear:
    def __init__(self, dataset: Dataset, model: str, directory: Path, metrics_path: Path,
                 model_metadata: dict, resume: bool):
        self.dataset = dataset
        self.model = model
        self.directory = directory
        self.metrics_path = metrics_path
        self.metadata = {
            "result_version": RESULT_VERSION,
            "year": dataset.year,
            "model_name": model,
            "model": model_metadata,
            "input_sha256": dataset.input_hashes,
            "counts": asdict(dataset.counts),
            "query_text_mismatches": list(dataset.query_text_mismatches),
            "metrics": list(METRICS),
        }
        manifest = directory / "manifest.json"
        if not manifest.is_file() and (
            metrics_path.exists() or
            (directory.exists() and any(not path.name.startswith(".pending-")
                                        for path in directory.iterdir()))
        ):
            raise FileExistsError(f"Outputs exist without a run manifest: {directory}")
        if manifest.is_file():
            if not resume:
                raise FileExistsError(f"Resume is disabled and results exist: {directory}")
            if json.loads(manifest.read_text(encoding="utf-8")) != self.metadata:
                raise ValueError(f"Run manifest differs from existing results: {manifest}")
        else:
            write_json(manifest, self.metadata)

    def _checkpoint(self, qid: Qid) -> Path:
        return self.directory / "queries" / f"{qid}.json"

    def _read(self, qid: Qid) -> list[Prediction]:
        path = self._checkpoint(qid)
        try:
            rows = [Prediction(**row) for row in json.loads(path.read_text(encoding="utf-8"))]
            _validate_rows(rows, self.dataset.candidates[qid], self.dataset.year, qid, self.model)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Invalid checkpoint {path}: {exc}") from exc
        return rows

    def pending(self) -> list[Qid]:
        pending = []
        for qid in self.dataset.queries:
            if self._checkpoint(qid).exists():
                self._read(qid)
            else:
                pending.append(qid)
        if pending and ((self.directory / "predictions.jsonl").exists() or self.metrics_path.exists()):
            raise ValueError(f"Final outputs exist with missing checkpoints: {self.directory}")
        return pending

    def save_query(self, qid: Qid, rows: list[Prediction]) -> None:
        _validate_rows(rows, self.dataset.candidates[qid], self.dataset.year, qid, self.model)
        write_json(self._checkpoint(qid), [asdict(row) for row in rows])

    def finalize(self) -> None:
        rankings = {}
        with atomic_output(self.directory / "predictions.jsonl", accept_identical=True) as stream:
            for qid in self.dataset.queries:
                rows = self._read(qid)
                if qid in self.dataset.qrels:
                    rankings[qid] = [row.pid for row in rows]
                for row in rows:
                    stream.write(json.dumps(asdict(row), ensure_ascii=False, allow_nan=False) + "\n")
            metrics = evaluate(rankings, self.dataset.qrels)
        write_json(self.metrics_path, {
            **self.metadata,
            "primary_metric": PRIMARY_METRIC,
            **metrics,
        }, accept_identical=True)


class ListwiseMemoryError(RuntimeError):
    """A Jina v3 eager attention block cannot fit on the selected device."""


@contextmanager
def jina_v3_memory_guard(adapter):
    """Check actual official prompts at the Qwen3 backbone entry point."""
    blocks_checked = 0

    def check_block(module, args, kwargs):
        nonlocal blocks_checked
        tokens = kwargs["input_ids"]
        batch, length = tokens.shape
        blocks_checked += 1
        item_bytes = torch.finfo(adapter.dtype).bits // 8
        # Eager softmax holds its FP32 output alongside the original attention scores.
        required = batch * module.config.num_attention_heads * length**2 * (item_bytes + 4)
        free, _ = torch.cuda.mem_get_info(adapter.device)
        reclaimable = torch.cuda.memory_reserved(adapter.device) - torch.cuda.memory_allocated(adapter.device)
        available = free + reclaimable
        if required > available:
            raise ListwiseMemoryError(
                f"Jina v3 eager listwise block {blocks_checked}, {length} tokens: "
                f"attention requires at least {required} bytes, at most {available} bytes available"
            )

    backbone = adapter.model.model
    handle = backbone.register_forward_pre_hook(check_block, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


def run_model(adapter, model: str, jobs: list[tuple[ModelYear, list[Qid]]],
              logger: logging.Logger) -> bool:
    """Return false when any model/year stays incomplete."""
    failed = False
    needs_model = any(pending for _, pending in jobs)
    loaded = False
    try:
        if needs_model:
            try:
                adapter.load()
                loaded = True
            except Exception:
                for result, pending in jobs:
                    if pending:
                        logger.exception("stage=load model=%s year=%s pending_qids=%s",
                                         model, result.dataset.year, ",".join(pending))
                failed = True
        for result, pending in jobs:
            year = result.dataset.year
            if pending and not loaded:
                continue
            failed_qids = []
            for qid in pending:
                try:
                    if model == "jina_v3" and adapter.device.type == "cuda":
                        with jina_v3_memory_guard(adapter):
                            rows = score_query(adapter, model, result.dataset, qid)
                    else:
                        rows = score_query(adapter, model, result.dataset, qid)
                except Exception:
                    logger.exception("stage=score model=%s year=%s qid=%s candidates=%s",
                                     model, year, qid, len(result.dataset.candidates[qid]))
                    failed_qids.append(qid)
                    if adapter.device.type == "cuda":
                        with torch.cuda.device(adapter.device):
                            torch.cuda.empty_cache()
                    continue
                result.save_query(qid, rows)
            if failed_qids:
                logger.error("status=incomplete model=%s year=%s failed_qids=%s",
                             model, year, ",".join(failed_qids))
                failed = True
            else:
                result.finalize()
                logger.info("status=complete model=%s year=%s output=%s",
                            model, year, result.directory)
    finally:
        if needs_model:
            adapter.unload()
            gc.collect()
            if adapter.device.type == "cuda":
                with torch.cuda.device(adapter.device):
                    torch.cuda.empty_cache()
    return not failed
