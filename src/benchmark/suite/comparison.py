"""Render a comparison without supplying metric values for unrun tasks."""
import csv
from pathlib import Path

from ..common.result_writer import atomic_output
from .admission import ORDER

COLUMNS = (
    "benchmark", "dataset", "split", "year", "model", "revision", "admission", "status",
    "queries", "judged_queries", "candidates", "qrels", "ndcg@10", "mrr@10", "map",
    "primary_metric", "primary_value", "inference_seconds", "mean_query_seconds",
    "candidate_throughput", "peak_allocated_mib", "gpu_indexes", "precision",
    "failed_queries", "predictions_sha256", "metrics_sha256", "reason",
)


def result_row(benchmark: str, result: dict) -> dict:
    metrics = result.get("aggregate", {})
    counts = result.get("counts", {})
    primary = result.get("primary_metric")
    return {
        "benchmark": benchmark, "dataset": result.get("dataset"),
        "split": result.get("split"), "year": result.get("year"), "model": result.get("model"),
        "revision": result.get("model_revision"), "admission": result.get("admission"),
        "status": result["status"], "queries": counts.get("queries"),
        "judged_queries": counts.get("judged_queries"), "candidates": counts.get("candidates"),
        "qrels": counts.get("judgments"),
        "ndcg@10": metrics.get("ndcg@10"), "mrr@10": metrics.get("mrr@10"),
        "map": metrics.get("map"), "primary_metric": primary, "primary_value": metrics.get(primary),
        "inference_seconds": result.get("inference_seconds"),
        "mean_query_seconds": result.get("mean_query_seconds"),
        "candidate_throughput": result.get("candidate_throughput"),
        "peak_allocated_mib": result.get("peak_allocated_mib"),
        "gpu_indexes": ",".join(map(str, result.get("gpu_indexes", []))),
        "precision": result.get("dtype"), "failed_queries": result.get("failed_queries"),
        "predictions_sha256": result.get("predictions_sha256"),
        "metrics_sha256": result.get("metrics_sha256"), "reason": result.get("reason"),
    }


def write_comparison(directory: Path, phases: dict, catalog: dict):
    rows = []
    admissions = {(item["benchmark"], item["dataset"], item["split"]): item for item in catalog["tasks"]}
    for benchmark in ORDER:
        results = phases.get(benchmark, [])
        for result in results:
            task = admissions.get((benchmark, result.get("dataset"), result.get("split")), {})
            rows.append(result_row(benchmark, {**result, "admission": task.get("status")}))
        reported = {(result.get("dataset"), result.get("split")) for result in results}
        for item in catalog["tasks"]:
            if item["benchmark"] == benchmark and (item["dataset"], item["split"]) not in reported:
                rows.append(result_row(benchmark, {
                    "dataset": item["dataset"], "split": item["split"], "admission": item["status"],
                    "status": "not_run", "reason": item["reason"],
                }))
    basename = directory / "final_benchmark_comparison"
    with atomic_output(basename.with_suffix(".csv"), accept_identical=True) as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with atomic_output(basename.with_suffix(".md"), accept_identical=True) as stream:
        stream.write("# 七模型 Benchmark 横向比较\n\n")
        stream.write("按官方划分和数据版本展示指标。缺失指标留空，跨基准未做平均。\n\n")
        for benchmark in ORDER:
            stream.write(f"## {benchmark}\n\n")
            stream.write("| 子任务 | 划分 | 模型 | 准入 | 状态 | nDCG@10 | MRR@10 | MAP | 推理秒 | 峰值 MiB | 原因 |\n")
            stream.write("| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |\n")
            for row in rows:
                if row["benchmark"] != benchmark:
                    continue
                cells = [row[name] for name in ("dataset", "split", "model", "admission", "status",
                                                "ndcg@10", "mrr@10", "map", "inference_seconds",
                                                "peak_allocated_mib", "reason")]
                formatted = [f"{value:.6f}" if isinstance(value, float) else
                             str(value).replace("|", "\\|").replace("\n", " ") if value is not None else "—"
                             for value in cells]
                stream.write("| " + " | ".join(formatted) + " |\n")
            stream.write("\n")
