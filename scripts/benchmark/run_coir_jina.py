"""Run dense CoIR Test retrieval followed by Jina v3.5 reranking on a P100."""

import argparse
import gc
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter, sleep

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from src.benchmark.common.logger import run_logger
from src.benchmark.common.result_writer import atomic_output, run_lock, write_json
from src.benchmark.suite.data import Dataset, Query, _check, _corpus, _rows, sha256_file, verify_sources
from src.benchmark.suite.metrics import evaluate
from src.benchmark.suite.runner import _checkpoint, _finalize, _rank, _read

ROOT = Path.cwd()
BASELINE_LOG = ROOT / "outputs/logs/trec_dl/official-v1-jina-v35-judged"
import launch_jina_v35 as reranker

RUN = "coir-jina-code-v35-v1"
FORMAT = "coir-jina-code-dense-top100"
RETRIEVER = ROOT / "models/jina-code-embeddings-0.5b"
RETRIEVER_REV = "4db235132dafbe56a8b9c5f59b59795ecf58a4a7"
RETRIEVER_SHA = "e4be672e203959409ac76ded4387f324d17539f3456cab628bd66bd5d0439675"
DEVICE = torch.device("cuda:0")
TOP_K = 100
MAX_LENGTH = 32768
EMBED_CHUNK = 2048


def prompt_task(name):
    name = name.lower()
    if name.startswith("codesearchnet-ccr-"):
        return "code2completion"
    if name.startswith("codesearchnet-"):
        return "code2nl"
    if name in ("codetrans-dl", "codetrans-contest"):
        return "code2code"
    if name in ("stackoverflow-qa", "codefeedback-mt", "codefeedback-st"):
        return "qa"
    if name in ("apps", "cosqa", "synthetic-text2sql"):
        return "nl2code"
    raise ValueError(f"Unmapped official CoIR task: {name}")


def read_test(task):
    source = ROOT / "data/raw" / task["root"]
    verify_sources(source, task["files"])
    files = {role: [source / name for name in paths] for role, paths in task["layout"].items()}
    labels = {}
    for row in _rows(files["qrels"], ["query_id", "corpus_id", "score"]):
        qid, pid, grade = str(row["query_id"]), str(row["corpus_id"]), row["score"]
        group = labels.setdefault(qid, {})
        if pid in group or type(grade) is not int or grade < 0:
            raise ValueError(f"Invalid original qrel {qid}/{pid}: {grade}")
        group[pid] = grade
    queries = {}
    for row in _rows(files["queries"], ["_id", "text"]):
        qid = str(row["_id"])
        if qid in labels:
            if qid in queries or not isinstance(row["text"], str) or not row["text"].strip():
                raise ValueError(f"Invalid official query {qid}")
            queries[qid] = row["text"]
    corpus = _corpus(_rows(files["corpus"], ["_id", "title", "text"]), allow_empty=True)
    if not labels or queries.keys() != labels.keys():
        raise ValueError("CoIR Test Qrels and query IDs do not agree")
    missing = {pid for judgments in labels.values() for pid in judgments} - corpus.keys()
    if missing:
        raise ValueError(f"CoIR Qrels reference absent corpus IDs: {sorted(missing)[:5]}")
    return dict(sorted(queries.items())), dict(sorted(corpus.items())), labels


def embed_batch(model, tokenizer, prefix, ids, texts):
    tokens = tokenizer([prefix + texts[key] for key in ids], truncation=False, verbose=False)["input_ids"]
    for key, sequence in zip(ids, tokens, strict=True):
        if len(sequence) > MAX_LENGTH:
            raise ValueError(f"Original CoIR input {key} has {len(sequence)} tokens, model limit {MAX_LENGTH}")
    maximum = max(map(len, tokens))
    if len(ids) > 1 and len(ids) * maximum**2 > 16 * 1024**2:
        mid = len(ids) // 2
        return np.concatenate((
            embed_batch(model, tokenizer, prefix, ids[:mid], texts),
            embed_batch(model, tokenizer, prefix, ids[mid:], texts),
        ))
    batch = tokenizer.pad({"input_ids": tokens}, padding=True, return_attention_mask=True,
                          return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        out = model(**batch, use_cache=False).last_hidden_state[:, -1]
        norms = out.float().norm(dim=-1)
        if not torch.isfinite(norms).all() or not (norms > 0).all():
            raise ValueError(f"Invalid embeddings for IDs {ids[:3]}")
        return F.normalize(out.float(), dim=-1).cpu().numpy()


def embeddings(model, tokenizer, prefix, texts, directory, log):
    ids = list(texts)
    directory.mkdir(parents=True, exist_ok=True)
    shards = []
    for start in range(0, len(ids), EMBED_CHUNK):
        subset = ids[start:start + EMBED_CHUNK]
        path = directory / f"{start:08d}.npy"
        if path.exists():
            cached = np.load(path, mmap_mode="r", allow_pickle=False)
            if cached.shape != (len(subset), 896) or cached.dtype != np.float32:
                raise ValueError(f"Invalid embedding checkpoint {path}")
        else:
            pieces = []
            for offset in range(0, len(subset), 16):
                batch = subset[offset:offset + 16]
                try:
                    pieces.append(embed_batch(model, tokenizer, prefix, batch, texts))
                except torch.cuda.OutOfMemoryError:
                    if len(batch) == 1:
                        raise
                    gc.collect()
                    torch.cuda.empty_cache()
                    pieces.extend(embed_batch(model, tokenizer, prefix, [key], texts) for key in batch)
            with NamedTemporaryFile("wb", dir=directory, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    np.save(stream, np.concatenate(pieces), allow_pickle=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                    os.link(temporary, path)
                finally:
                    temporary.unlink()
        shards.append(path)
        log.info("role=%s embeddings=%d/%d", directory.name, start + len(subset), len(ids))
    return ids, shards


def exact_pool(query_ids, query_shards, corpus_ids, corpus_shards, destination):
    docs = torch.from_numpy(np.concatenate([np.load(path, allow_pickle=False)
                                             for path in corpus_shards])).to(DEVICE)
    if len(corpus_ids) <= TOP_K:
        raise ValueError("CoIR full corpus cannot supply Top-100 after excluding self matches")
    corpus_index = {pid: i for i, pid in enumerate(corpus_ids)}
    offset = 0
    with atomic_output(destination, accept_identical=True) as stream, torch.inference_mode():
        for query_shard in query_shards:
            items = np.load(query_shard, allow_pickle=False)
            for start in range(0, len(items), 32):
                q = torch.from_numpy(items[start:start + 32]).to(DEVICE)
                cosine = q @ docs.T
                keys = query_ids[offset + start:offset + start + len(q)]
                for i, qid in enumerate(keys):
                    if qid in corpus_index:
                        cosine[i, corpus_index[qid]] = -torch.inf
                positions = torch.argsort(cosine, dim=1, descending=True, stable=True)[:, :TOP_K]
                scores = cosine.gather(1, positions).cpu().tolist()
                for qid, ids, values in zip(keys, positions.cpu().tolist(), scores, strict=True):
                    row = {"qid": qid, "pids": [corpus_ids[i] for i in ids], "scores": values}
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            offset += len(items)


def read_pool(pool, queries, corpus, labels):
    ranks = {}
    first = {}
    for line in pool.open():
        row = json.loads(line)
        qid, pids, scores = row["qid"], tuple(row["pids"]), row["scores"]
        if qid in ranks or qid in pids or len(pids) != TOP_K or len(scores) != TOP_K:
            raise ValueError(f"Invalid dense Top-100 candidate pool: {qid}")
        ranks[qid] = Query(queries[qid], pids)
        first[qid] = list(zip(pids, scores, strict=True))
    if ranks.keys() != queries.keys():
        raise ValueError("Dense candidate pool does not cover every Test query")
    return _check(Dataset(ranks, corpus, labels)), first


def retrieve(identity, queries, corpus, directory, log):
    pool = directory / "dense-top100.jsonl"
    write_json(directory / "manifest.json", identity, accept_identical=True)
    if pool.is_file():
        return pool
    tokenizer = AutoTokenizer.from_pretrained(RETRIEVER, padding_side="left", local_files_only=True)
    model = AutoModel.from_pretrained(RETRIEVER, dtype=torch.float16,
                                      attn_implementation="sdpa", local_files_only=True).to(DEVICE).eval()
    if {param.device for param in model.parameters()} != {DEVICE}:
        raise ValueError("Retriever is not entirely on CUDA")
    try:
        qids, qvec = embeddings(model, tokenizer, identity["query_prompt"], queries, directory / "queries", log)
        pids, pvec = embeddings(model, tokenizer, identity["document_prompt"], corpus, directory / "corpus", log)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    exact_pool(qids, qvec, pids, pvec, pool)
    return pool


def rerank(data, metadata, directory, metrics_path, physical, log):
    write_json(directory / "manifest.json", metadata, accept_identical=True)
    pending = []
    for qid, query in data.queries.items():
        if _checkpoint(directory, qid).is_file():
            _read(directory, qid, query)
        else:
            pending.append(qid)
    total = len(data.queries)
    done = total - len(pending)
    if pending and ((directory / "predictions.jsonl").exists() or metrics_path.exists()):
        raise ValueError("Final outputs exist with missing checkpoints")
    if pending:
        adapter = reranker.Adapter()
        try:
            reranker.common.load_and_verify(adapter, reranker.MODEL, 0, log)
            for qid in pending:
                query = data.queries[qid]
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                try:
                    rows = _rank(adapter, query, data.corpus)
                    torch.cuda.synchronize()
                except (ValueError, RuntimeError):
                    log.exception("stage=query_failed dataset=%s qid=%s", metadata["dataset"], qid)
                    torch.cuda.empty_cache()
                    continue
                write_json(_checkpoint(directory, qid), {
                    "qid": qid, "rows": rows, "seconds": perf_counter() - start,
                    "peak": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved(),
                    "gpu_index": physical,
                })
                done += 1
                log.info("stage=query_complete dataset=%s qid=%s progress=%d/%d",
                         metadata["dataset"], qid, done, total)
        finally:
            reranker.common.release(adapter)
    if done != total:
        log.error("stage=incomplete dataset=%s completed=%d total=%d", metadata["dataset"], done, total)
        return False
    results = _finalize(data, {"format": FORMAT, "primary_metric": "ndcg@10"}, metadata, directory, metrics_path)
    log.info("stage=complete dataset=%s ndcg@10=%.8f", metadata["dataset"], results["aggregate"]["ndcg@10"])
    return True


def run(task, prompts, snapshot, physical, log, stage="both"):
    name = task["dataset"]
    log.info("stage=dataset_start dataset=%s split=test", name)
    queries, corpus, labels = read_test(task)
    suite_task = {"format": FORMAT, "primary_metric": "ndcg@10"}
    prompt = prompt_task(name)
    identity = {
        "dataset": name, "split": "test", "archive_manifest_sha256": task["archive_manifest_sha256"],
        "source_files": task["files"], "retriever_revision": RETRIEVER_REV, "retriever_files": snapshot,
        "query_prompt": prompts[prompt + "_query"], "document_prompt": prompts[prompt + "_document"],
        "prompt_task": prompt, "max_length": MAX_LENGTH, "top_k": TOP_K,
        "dtype": "float16", "embedding_dimension": 896, "dot_dtype": "float32",
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "transformers": version("transformers"),
    }
    directory = ROOT / "data/processed/coir" / RUN / name
    pool = directory / "dense-top100.jsonl"
    retrieval_metrics = ROOT / "outputs/metrics/coir" / RUN / name / "retrieval.json"
    if stage != "rerank":
        pool = retrieve(identity, queries, corpus, directory, log)
    data, first = read_pool(pool, queries, corpus, labels)
    digest = sha256_file(pool)
    if retrieval_metrics.is_file():
        first_metrics = json.loads(retrieval_metrics.read_text())
        if (first_metrics["identity"], first_metrics["counts"], first_metrics["fixed_pool_sha256"]) != (
                identity, data.counts(), digest):
            raise ValueError(f"Verified retrieval results disagree with the current fixed pool: {name}")
    else:
        if stage == "rerank":
            raise FileNotFoundError(f"Retrieval completion record missing: {retrieval_metrics}")
        first_metrics = evaluate(data, first, suite_task)
        recalls = []
        for qid, refs in labels.items():
            relevant = {pid for pid, grade in refs.items() if grade > 0}
            recalls.append(len(relevant.intersection(data.queries[qid].candidates)) / len(relevant) if relevant else 0.0)
        first_metrics["aggregate"]["recall@100"] = sum(recalls) / len(recalls)
        first_metrics.update(identity=identity, counts=data.counts(), fixed_pool_sha256=digest)
        write_json(retrieval_metrics, first_metrics, accept_identical=True)
    out = ROOT / "outputs"
    if stage != "rerank":
        log.info("stage=retrieval_complete dataset=%s queries=%d recall@100=%.6f ndcg@10=%.6f", name,
                 len(queries), first_metrics["aggregate"]["recall@100"], first_metrics["aggregate"]["ndcg@10"])
    if stage == "retrieve":
        return True
    metadata = {
        "run_id": RUN, "benchmark": "CoIR", "dataset": name, "split": "test",
        "model_name": reranker.MODEL, "model_revision": reranker.REVISION, "dtype": "float16",
        "archive_manifest_sha256": task["archive_manifest_sha256"],
        "retrieval": identity, "fixed_pool_sha256": first_metrics["fixed_pool_sha256"],
        "attention_query_rows": reranker.ROW_BLOCK, "top_k": TOP_K,
    }
    return rerank(data, metadata, out / "predictions/coir" / RUN / name,
                  out / "metrics/coir" / RUN / name / "reranking.json", physical, log)


def staged_tasks(tasks, names, prompts, snapshot, physical, stage, state, log):
    pending = dict.fromkeys(names)
    results = {}
    last_waiting = None
    while pending:
        progressed = False
        for name in list(pending):
            task = tasks[name]
            result_path = state / stage / f"{name}.json"
            retrieval_record = ROOT / "outputs/metrics/coir" / RUN / name / "retrieval.json"
            upstream_status = state / "retrieve" / f"{name}.json"
            if result_path.is_file():
                results[name] = json.loads(result_path.read_text())["success"]
            elif stage == "retrieve":
                source = ROOT / "data/raw" / task["root"]
                if any(not (source / path).is_file() or (source / path).stat().st_size != item["size"]
                       for path, item in task["files"].items()):
                    continue
            elif not retrieval_record.is_file():
                if not upstream_status.is_file():
                    continue
                if json.loads(upstream_status.read_text())["success"]:
                    raise RuntimeError(f"Successful retrieval has no published metrics: {name}")
                log.error("stage=retrieval_blocked dataset=%s", name)
                results[name] = False
                write_json(result_path, {"success": False, "reason": "retrieval_failed"})

            if name not in results:
                with run_lock(state / "locks" / stage / name):
                    try:
                        results[name] = run(task, prompts, snapshot, physical, log, stage)
                    except (ValueError, RuntimeError, OSError) as error:
                        log.exception("stage=dataset_failed dataset=%s worker=%s", name, stage)
                        results[name] = False
                        write_json(result_path, {"success": False, "reason": str(error)})
                    else:
                        write_json(result_path, {"success": results[name]})
            pending.pop(name)
            progressed = True
        if pending and not progressed:
            waiting = tuple(pending)
            if waiting != last_waiting:
                log.info("stage=waiting worker=%s datasets=%d", stage, len(waiting))
                last_waiting = waiting
            sleep(15)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, choices=(0, 1), required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--dataset", action="append", required=True)
    parser.add_argument("--stage", choices=("both", "retrieve", "rerank"), default="both")
    parser.add_argument("--state", type=Path)
    args = parser.parse_args()
    if args.stage != "both" and args.state is None:
        parser.error("--state is required for split-stage workers")
    tasks = {row["dataset"]: row for row in json.loads(args.catalog.read_text())["tasks"]}
    log_path = ROOT / "outputs/logs/coir" / RUN / f"gpu-{args.physical}"
    with run_lock(log_path), run_logger(log_path) as log:
        physical = args.physical
        card = reranker.inventory()[physical]
        if card["used"] > 512:
            raise RuntimeError(f"P100 GPU {physical} is not available: {card}")
        reranker.configure_gpu(physical, card["uuid"])
        reranker.common.require_cuda(log)
        assert (RETRIEVER / "REVISION").read_text().strip() == RETRIEVER_REV
        snapshot = {str(path.relative_to(RETRIEVER)): sha256_file(path)
                    for path in RETRIEVER.rglob("*") if path.is_file() and path.name != "REVISION"}
        assert snapshot["model.safetensors"] == RETRIEVER_SHA
        if args.stage != "retrieve":
            reranker.verify_snapshot()
        prompts = json.loads((RETRIEVER / "config_sentence_transformers.json").read_text())["prompts"]
        if args.stage != "both":
            results = staged_tasks(tasks, args.dataset, prompts, snapshot, physical, args.stage, args.state, log)
            log.info("stage=worker_finished worker=%s results=%s", args.stage, results)
            return int(not all(results.values()))
        results = {}
        for name in args.dataset:
            with run_lock(ROOT / "outputs/logs/coir" / RUN / "tasks" / name):
                try:
                    results[name] = run(tasks[name], prompts, snapshot, physical, log)
                except Exception:
                    log.exception("stage=dataset_failed dataset=%s", name)
                    results[name] = False
        log.info("stage=worker_finished results=%s", results)
        return int(not all(results.values()))


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    raise SystemExit(main())
