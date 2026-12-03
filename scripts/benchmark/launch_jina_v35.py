"""Run the separately approved Jina v3.5 TREC DL evaluation on P100 GPU 1."""
import gc
from dataclasses import replace
from hashlib import sha1, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch

from src.benchmark.common.result_writer import atomic_output, run_lock, write_json
from src.benchmark.suite.jina_attention import query_block_attention
from src.benchmark.trec_dl.runner import ModelYear, Prediction, jina_v3_memory_guard, score_query
from src.rerankers.jina_v35 import JinaV35Reranker

# Reuse the earlier launcher's tested logging, retries, checkpoint and CUDA lifecycle.
import launch_round as common
from dual_round import configure_gpu, inventory
from score_judged import run_group

MODEL = "jina_v35"
PREVIOUS = "official-v1-jina-v35"
RUN = "official-v1-jina-v35-judged"
EXPECTED = {2019: (43, 41042), 2020: (54, 50024)}
REVISION = "e8a93f33f0b22108f8c2364f8484ce3422552fbc"
WEIGHT_SHA = "50c684b703a1770389cd2992c6ca3c5f76ad0a270e975374c182cde3e5dfb6fe"
ROW_BLOCK = 384
DEVICE = torch.device("cuda:0")
ROOT = Path.cwd()
PATH = ROOT / "models/jina-reranker-v3.5"
PRED = ROOT / "outputs/predictions/trec_dl"
LOG = ROOT / "outputs/logs/trec_dl" / RUN
METRICS = ROOT / "outputs/metrics/trec_dl" / RUN
REPORT = ROOT / "outputs/reports/trec_dl" / f"{RUN}-results.md"


def verify_snapshot():
    checksums = {}
    meta = PATH / ".cache/huggingface/download"
    for record in sorted(meta.rglob("*.metadata")):
        revision, expected, *_ = record.read_text().splitlines()
        name = str(record.relative_to(meta)).removesuffix(".metadata")
        source = PATH / name
        if revision != REVISION or len(expected) not in (40, 64):
            raise ValueError(f"Unexpected local snapshot metadata: {name}")
        sha = sha256()
        git = sha1(f"blob {source.stat().st_size}\0".encode())
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024**2), b""):
                sha.update(chunk)
                if len(expected) == 40:
                    git.update(chunk)
        verified = sha.hexdigest() if len(expected) == 64 else git.hexdigest()
        if verified != expected:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
        checksums[name] = sha.hexdigest()
    required = {"config.json", "model.safetensors", "tokenizer.json", "modeling.py"}
    if not required <= checksums.keys() or checksums["model.safetensors"] != WEIGHT_SHA:
        raise ValueError("Jina v3.5 snapshot is incomplete or changed")
    return checksums


class Adapter:
    batch_size = 1
    dtype = torch.float16
    device = DEVICE

    def __init__(self):
        self.wrapper = None
        self.model = None
        self.chunked = True

    def load(self):
        if self.model is None:
            self.wrapper = JinaV35Reranker(PATH, str(DEVICE))
            self.model = self.wrapper.model
            if "sliding_attention" not in self.model.config.layer_types:
                raise RuntimeError("Official v3.5 hybrid attention configuration is missing")

    def unload(self):
        self.model = None
        if self.wrapper is not None:
            self.wrapper.close()
            self.wrapper = None

    def _check_inputs(self, query, documents):
        tokenizer = self.wrapper.tokenizer
        markers = self.model.special_tokens
        if any(marker in value for value in [query, *documents] for marker in markers.values()):
            raise ValueError("Input contains a reserved Jina marker")
        lengths = [len(item) for item in tokenizer(
            [query, *documents], truncation=False, verbose=False,
        )["input_ids"]]
        query_length, doc_lengths = lengths[0], lengths[1:]
        # The pinned public rerank API decodes when length equals its fixed cap.
        if query_length >= 1024:
            raise ValueError(f"Query has {query_length} tokens and would be altered")
        available = tokenizer.model_max_length - 2 * query_length
        limit = min(tokenizer.model_max_length, self.model.config.max_position_embeddings)
        formatter = sys.modules[type(self.model).__module__].format_docs_prompts_func

        def check_block(block):
            prompt = formatter(query, block, special_tokens=markers, no_thinking=True)
            count = len(tokenizer(prompt, truncation=False, verbose=False)["input_ids"])
            if count > limit:
                raise ValueError(f"Official listwise group has {count} tokens, limit {limit}")

        block = []
        for index, (doc, length) in enumerate(zip(documents, doc_lengths, strict=True)):
            if length >= 8192:
                raise ValueError(f"Candidate {index} has {length} tokens and would be altered")
            block.append(doc)
            available -= length
            if len(block) >= 125 or available <= 8192:
                check_block(block)
                block = []
                available = tokenizer.model_max_length - 2 * query_length
        if block:
            check_block(block)

    def rerank(self, query, documents):
        self._check_inputs(query, documents)
        if self.chunked:
            with query_block_attention(self, ROW_BLOCK):
                ranked = self.wrapper.rerank(query, documents, top_n=None)
        else:
            ranked = self.wrapper.rerank(query, documents, top_n=None)
        rows = []
        for row in ranked:
            index = int(row["index"])
            if not 0 <= index < len(documents) or row["document"] != documents[index]:
                raise ValueError(f"Official API returned unexpected candidate text at index {index}")
            rows.append({"index": index, "relevance_score": float(row["relevance_score"])})
        return rows


def validate_attention(adapter, data, runtime, logger):
    proof = LOG.parent / PREVIOUS / "p100-parity.json"
    if proof.exists():
        if json.loads(proof.read_text())["runtime"] != runtime:
            raise ValueError("The saved v3.5 parity proof belongs to a different snapshot or runtime")
        return
    checks = []
    try:
        common.load_and_verify(adapter, MODEL, 2019, logger)
        short = min(data.queries, key=lambda qid: len(data.candidates[qid]))
        moderate = min((qid for qid in data.queries if 20 < len(data.candidates[qid]) < 100),
                       key=lambda qid: len(data.candidates[qid]))
        for qid in (short, moderate):
            adapter.chunked = False
            with jina_v3_memory_guard(adapter):
                expected = score_query(adapter, MODEL, data, qid)
            adapter.chunked = True
            actual = score_query(adapter, MODEL, data, qid)
            if [row.pid for row in expected] != [row.pid for row in actual]:
                raise RuntimeError(f"Native vs query-block rank parity failed for {qid}")
            delta = max(abs(a.relevance_score - b.relevance_score)
                        for a, b in zip(expected, actual, strict=True))
            if delta > 0.001:
                raise RuntimeError(f"Native vs query-block score delta {delta} for {qid}")
            checks.append({"qid": qid, "candidates": len(actual), "maximum_score_error": delta})
            logger.info("stage=parity qid=%s candidates=%s max_delta=%g", qid, len(actual), delta)
        write_json(proof, {"runtime": runtime, "checks": checks})
    finally:
        adapter.chunked = True
        adapter.unload()
        gc.collect()
        torch.cuda.empty_cache()


def write_report():
    events = []
    for path in sorted(LOG.glob("telemetry-*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    completed = 0
    lines = [
        "# Jina v3.5 TREC DL19/20 官方有判定 Query 评测",
        "",
        f"运行 ID `{RUN}`，固定 revision `{REVISION}`，GPU 1 Tesla P100-SXM2-16GB，FP16。"
        "使用官方 listwise 分组和评分。分块调用原生 eager 内核，保持全部候选、完整注意力键值和官方滑窗遮罩。",
        "DL19 仅推理官方 Qrels 的 43 道 Query，DL20 为 54 道。耗时覆盖这两个集合，每道保留全部原始候选。",
        "",
        "| 年份 | 完成 Query | 候选 | nDCG@10 | MRR@10 | MAP | 推理秒 | 秒/Query | 候选/秒 | 峰值 MiB | OOM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for year in (2019, 2020):
        metric = METRICS / str(year) / f"{MODEL}.json"
        current = [item for item in events if item["year"] == year and item["event"] == "query"]
        success = {item["qid"]: item for item in current if item["ok"]}
        elapsed = sum(item["seconds"] for item in success.values())
        output = json.loads(metric.read_text()) if metric.is_file() else None
        completed += output is not None
        values = [f"{output['aggregate'][key]:.6f}" for key in ("ndcg@10", "mrr@10", "map")] if output else ["—"] * 3
        timings = [f"{elapsed:.2f}", f"{elapsed / len(success):.2f}",
                   f"{sum(item['candidates'] for item in success.values()) / elapsed:.2f}",
                   f"{max(item['peak'] for item in current) / common.MIB:.2f}"] if elapsed else ["—"] * 4
        cells = (year, len(success), sum(item["candidates"] for item in success.values()),
                 *values, *timings, sum(item["oom"] for item in current))
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines += ["", f"正式指标完成 {completed}/2 组。原始 Qrels 与六模型评测同口径。"]
    if completed == 2:
        with atomic_output(REPORT, accept_identical=True) as stream:
            stream.write("\n".join(lines) + "\n")
    else:
        with NamedTemporaryFile("w", dir=LOG, prefix="incomplete-results-", suffix=".md",
                                encoding="utf-8", delete=False) as stream:
            stream.write("\n".join(lines) + "\n")
    return int(completed != 2)



def restrict_to_judged(data):
    queries = {qid: query for qid, query in data.queries.items() if qid in data.qrels}
    subset = replace(
        data, queries=queries, candidates={qid: data.candidates[qid] for qid in queries},
        query_text_mismatches=tuple(qid for qid in data.query_text_mismatches if qid in queries),
    )
    if (subset.counts.queries, subset.counts.candidates) != EXPECTED[data.year]:
        raise ValueError(f"Unexpected judged subset: {subset.counts}")
    return subset


def inherit_checkpoints(result, full, runtime, logger, record):
    source = PRED / str(full.year) / PREVIOUS / MODEL
    if not (source / "manifest.json").is_file():
        return
    meta = json.loads((source / "manifest.json").read_text())
    if meta["model"] != runtime or meta["input_sha256"] != full.input_hashes:
        raise ValueError(f"Original runtime or input hashes differ: {source}")
    timings = {}
    for path in sorted((LOG.parent / PREVIOUS).glob("telemetry-*.jsonl")):
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if (event["event"] == "query" and event["model"] == MODEL
                    and event["year"] == full.year and event["ok"]):
                timings[event["qid"]] = event
    for qid in result.pending():
        checkpoint = source / "queries" / f"{qid}.json"
        if qid not in timings or not checkpoint.is_file():
            continue
        rows = [Prediction(**row) for row in json.loads(checkpoint.read_text())]
        event = timings[qid]
        if event["candidates"] != len(rows):
            raise ValueError(f"Inherited candidate total differs for {qid}")
        result.save_query(qid, rows)
        record(**{k: v for k, v in event.items() if k != "gpu_physical"})
        logger.info("stage=checkpoint_inherited year=%s qid=%s candidates=%d",
                    full.year, qid, len(rows))


def main():
    with run_lock(PRED / ".runs" / RUN), common.run_logger(LOG) as logger:
        card = inventory()[1]
        if card["used"] > 512 or card["utilization"] > 10:
            raise RuntimeError(f"Physical GPU 1 is occupied: {card}")
        configure_gpu(1, card["uuid"])
        name = common.require_cuda(logger)
        inputs = verify_snapshot()
        runtime = {
            "repo_id": "jinaai/jina-reranker-v3.5", "revision": REVISION,
            "dtype": "float16", "batch_size": 1, "gpu": name, "gpu_index": 1,
            "device": str(DEVICE), "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "transformers": version("transformers"), "attention_query_rows": ROW_BLOCK,
            "attention_backend_sha256": common.file_sha256(
                ROOT / "src/benchmark/suite/jina_attention.py"),
            "snapshot_sha256": inputs,
        }
        logger.info("model=%s revision=%s verified_files=%s official_listwise=true", MODEL, REVISION, len(inputs))
        data = [common.load_dataset(ROOT / "data/raw/trec_dl/2019-2020", year) for year in (2019, 2020)]
        adapter = Adapter()
        with NamedTemporaryFile("w", dir=LOG, prefix="telemetry-", suffix=".jsonl",
                                encoding="utf-8", delete=False) as telemetry:
            def record(event, **values):
                print(json.dumps({"event": event, "gpu_physical": 1, **values}), file=telemetry, flush=True)

            validate_attention(adapter, data[0], runtime, logger)
            for full in data:
                split = restrict_to_judged(full)
                result = ModelYear(split, MODEL, PRED / str(split.year) / RUN / MODEL,
                                   METRICS / str(split.year) / f"{MODEL}.json", runtime, True)
                inherit_checkpoints(result, full, runtime, logger, record)
                run_group(result, adapter, logger, record)
        return write_report()


if __name__ == "__main__":
    raise SystemExit(main())
