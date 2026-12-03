"""Compare both eager backends on the same complete DL19 candidate lists."""

from dataclasses import asdict
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import torch

from src.benchmark.common.logger import run_logger
from src.benchmark.common.result_writer import atomic_output, run_lock, write_json
from src.benchmark.suite.jina_sliding_attention import measured_query_blocks
from src.benchmark.trec_dl.runner import Prediction, _validate_rows, score_query


ROOT = Path.cwd()
BASELINE_RUN = "official-v1-jina-v35-judged"
RUN = "jina-v35-dl19-p100-sliding-ab"
PRIOR_LOG = ROOT / "outputs/logs/trec_dl" / BASELINE_RUN
LOG = ROOT / "outputs/logs/trec_dl" / RUN
REPORT = ROOT / "outputs/reports/trec_dl" / f"{RUN}.md"
QIDS = (
    "156493", "1110199", "1063750", "130510", "489204", "573724", "168216",
    "1133167", "527433", "1037798", "915593", "264014", "1121402",
)

import launch_jina_v35 as baseline


def measure(adapter, data, qid, trimmed):
    pairs = {"sliding": 0, "global": 0}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with measured_query_blocks(adapter, baseline.ROW_BLOCK, trim_sliding=trimmed, pairs=pairs):
        rows = score_query(adapter, baseline.MODEL, data, qid)
        torch.cuda.synchronize()
    return {
        "seconds": perf_counter() - start, "pairs": pairs,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "rows": [asdict(row) for row in rows],
    }


def compare_scores(reference, candidate):
    before = [row["pid"] for row in reference]
    after = [row["pid"] for row in candidate]
    if set(before) != set(after) or len(before) != len(after):
        raise ValueError("Prediction candidate sets differ")
    scores = {row["pid"]: row["relevance_score"] for row in reference}
    positions = {pid: rank for rank, pid in enumerate(before)}
    errors = [abs(scores[row["pid"]] - row["relevance_score"]) for row in candidate]
    movements = [abs(positions[pid] - rank) for rank, pid in enumerate(after)]
    return {
        "scores_changed": sum(error != 0 for error in errors),
        "mean_score_delta": mean(errors), "max_score_delta": max(errors),
        "ranks_changed": sum(move != 0 for move in movements), "max_rank_move": max(movements),
        "same_top_1": before[0] == after[0], "same_top_10_order": before[:10] == after[:10],
        "same_top_10_set": set(before[:10]) == set(after[:10]),
    }


def summarize(results, runtime):
    dense = sum(x["dense"]["seconds"] for x in results)
    trimmed = sum(x["trimmed"]["seconds"] for x in results)
    sliding_pairs = [sum(x[mode]["pairs"]["sliding"] for x in results) for mode in ("dense", "trimmed")]
    global_pairs = sum(x["dense"]["pairs"]["global"] for x in results)
    comparisons = [row["comparison"] for row in results]
    n = len(results)
    lines = [
        "# Jina v3.5 P100 滑窗实现对照",
        "",
        f"GPU 1 Tesla P100-SXM2-16GB，FP16，revision `{runtime['revision']}`。"
        f" {n} 个相同的 DL19 Query，每题保留 1,000 条官方候选。",
        "每个 Query 对两种实现分别实测，并交替交换先后顺序。耗时含模型评分、输入校验和 GPU 同步。",
        "新实现仅缩小滑窗层的键值范围。每个查询块内部仍使用原始注意力遮罩。",
        "",
        "| 实现 | 总秒数 | 秒/题 | 滑窗层计算位置 | 全局层计算位置 |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| 分块 eager | {dense:.3f} | {dense / n:.3f} | {sliding_pairs[0]} | {global_pairs} |",
        f"| 缩小键值范围 | {trimmed:.3f} | {trimmed / n:.3f} | {sliding_pairs[1]} | {global_pairs} |",
        "",
        f"加速 **{dense / trimmed:.3f}×**，耗时减少 **{(1 - trimmed / dense) * 100:.2f}%**。"
        f"滑窗层计算位置减少 **{(1 - sliding_pairs[1] / sliding_pairs[0]) * 100:.2f}%**。",
        f"分数变化 {sum(c['scores_changed'] for c in comparisons)}/{n * 1000}，"
        f"最大绝对差 {max(c['max_score_delta'] for c in comparisons):.9g}。"
        f"全排序相同 {sum(c['ranks_changed'] == 0 for c in comparisons)}/{n} 题。",
        f"Top-1 相同 {sum(c['same_top_1'] for c in comparisons)}/{n}，"
        f"Top-10 顺序相同 {sum(c['same_top_10_order'] for c in comparisons)}/{n}，"
        f"Top-10 文档集合相同 {sum(c['same_top_10_set'] for c in comparisons)}/{n}。",
        "",
        "| QID | 原实现秒 | 新实现秒 | 最大分数差 | 排名变化数 | 最大名次变化 | Top-10 顺序相同 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for result in results:
        c = result["comparison"]
        same = "是" if c["same_top_10_order"] else "否"
        lines.append(
            f"| {result['qid']} | {result['dense']['seconds']:.3f} | {result['trimmed']['seconds']:.3f} "
            f"| {c['max_score_delta']:.9g} | {c['ranks_changed']} | {c['max_rank_move']} | {same} |"
        )
    with atomic_output(REPORT, accept_identical=True) as output:
        output.write("\n".join(lines) + "\n")


def main():
    with run_lock(LOG), run_logger(LOG) as logger:
        card = baseline.inventory()[1]
        if card["used"] > 512:
            raise RuntimeError("Physical GPU 1 is already occupied")
        baseline.configure_gpu(1, card["uuid"])
        name = baseline.common.require_cuda(logger)
        data = baseline.common.load_dataset(ROOT / "data/raw/trec_dl/2019-2020", 2019)
        original = ROOT / "outputs/predictions/trec_dl/2019" / BASELINE_RUN / baseline.MODEL
        manifest = json.loads((original / "manifest.json").read_text())
        runtime = manifest["model"]
        if (manifest["input_sha256"] != data.input_hashes
                or runtime["snapshot_sha256"] != baseline.verify_snapshot()
                or runtime["revision"] != baseline.REVISION
                or runtime["dtype"] != "float16" or runtime["torch"] != str(torch.__version__)
                or runtime["cuda"] != torch.version.cuda or runtime["gpu"] != name
                or runtime["transformers"] != version("transformers")
                or runtime["attention_query_rows"] != baseline.ROW_BLOCK
                or runtime["attention_backend_sha256"] != baseline.common.file_sha256(
                    ROOT / "src/benchmark/suite/jina_attention.py")):
            raise ValueError("The experiment runtime differs from the prior DL19 baseline")
        write_json(LOG / "manifest.json", {
            "gpu_index": 1, "gpu_uuid": card["uuid"], "qids": QIDS, "model": runtime,
            "input_sha256": data.input_hashes, "optimized_backend_sha256": baseline.common.file_sha256(
                ROOT / "src/benchmark/suite/jina_sliding_attention.py"),
        }, accept_identical=True)
        adapter = baseline.Adapter()
        adapter.chunked = False
        results = []
        try:
            baseline.common.load_and_verify(adapter, baseline.MODEL, 2019, logger)
            for mode in (False, True):
                measure(adapter, data, "855410", mode)
            for index, qid in enumerate(QIDS):
                if len(data.candidates[qid]) != 1000 or qid not in data.qrels:
                    raise ValueError(f"Invalid fixed DL19 Query {qid}")
                checkpoint = LOG / "queries" / f"{qid}.json"
                if checkpoint.exists():
                    row = json.loads(checkpoint.read_text())
                    results.append(row)
                    continue
                old_rows = json.loads((original / "queries" / f"{qid}.json").read_text())
                _validate_rows([Prediction(**row) for row in old_rows], data.candidates[qid],
                               2019, qid, baseline.MODEL)
                row = {"qid": qid}
                order = ("dense", "trimmed") if index % 2 == 0 else ("trimmed", "dense")
                for mode in order:
                    row[mode] = measure(adapter, data, qid, mode == "trimmed")
                    logger.info("qid=%s implementation=%s seconds=%.3f", qid, mode, row[mode]["seconds"])
                if (row["dense"]["pairs"]["global"] != row["trimmed"]["pairs"]["global"]
                        or row["dense"]["pairs"]["sliding"] <= row["trimmed"]["pairs"]["sliding"]):
                    raise ValueError(f"Expected only sliding attention matrix sizes to decrease: {qid}")
                row["comparison"] = compare_scores(row["dense"]["rows"], row["trimmed"]["rows"])
                row["baseline_replay"] = compare_scores(old_rows, row["dense"]["rows"])
                write_json(checkpoint, row)
                results.append(row)
                logger.info("completed=%d/%d qid=%s comparison=%s", len(results), len(QIDS), qid, row["comparison"])
        finally:
            baseline.common.release(adapter)
        summarize(results, runtime)
        logger.info("status=complete report=%s", REPORT)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    main()
