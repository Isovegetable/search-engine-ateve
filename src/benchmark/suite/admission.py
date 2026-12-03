"""Create a versioned experiment catalog from the independently verified archive inventory."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from ..common.result_writer import write_json, atomic_output
from ..trec_dl.data_loader import load_dataset as load_trec
from .data import (BEIR_RELEASE, FLAG_RELEASE, FOLLOWIR_RELEASE, FORMAT_RELEASE, MSMARCO_RELEASE,
                   ProtocolError, load_dataset, sha256_file)

ORDER = ("TREC DL19/20", "C-MTEB Reranker", "FollowIR", "MIRACL Reranking", "MTEB Reranking",
         "BEIR", "BRIGHT", "MS MARCO", "CoIR", "RTEB")
FOLDERS = dict(zip(ORDER, ("trec_dl", "c_mteb", "followir", "miracl", "mteb", "beir",
                          "bright", "msmarco", "coir", "rteb")))
C_MTEB_SPLITS = {
    "T2Reranking": "dev", "MMarcoReranking": "dev",
    "CMedQAv1-reranking": "test", "CMedQAv2-reranking": "test",
}
MTEB_SPLITS = {
    "AskUbuntuDupQuestions": ("test",), "SciDocsRR": ("test",),
    "StackOverflowDupQuestions": ("test",), "AlloprofReranking": ("test",),
    "VoyageMMarcoReranking": ("test",), "WikipediaRerankingMultilingual": ("test",),
    "RuBQReranking": ("test",), "T2Reranking": ("dev",),
    "WebLINXCandidatesReranking": ("validation", "test_iid", "test_cat", "test_geo", "test_vis", "test_web"),
}
REVISIONS = {
    FORMAT_RELEASE: "https://github.com/embeddings-benchmark/mteb/tree/db9750c4bf9ad933cdba1eee59287badb1866c2d",
    FLAG_RELEASE: "https://github.com/FlagOpen/FlagEmbedding/tree/897baa67c0ffddbfccf4e6776ff55310d67809d4/research/C_MTEB",
    FOLLOWIR_RELEASE: "https://github.com/orionw/FollowIR/tree/61ad33e0af1a39bfa08ffb70ffe457d2c0501e6c",
    BEIR_RELEASE: "https://github.com/beir-cellar/beir/blob/main/beir/datasets/data_loader.py",
    MSMARCO_RELEASE: "https://github.com/microsoft/MSMARCO-Passage-Ranking#passage-reranking-task-task",
}


def protocol(benchmark: str, name: str):
    if benchmark == "C-MTEB Reranker":
        base, _, qualifier = name.partition(" (")
        if base in C_MTEB_SPLITS:
            if qualifier:
                return FLAG_RELEASE, (C_MTEB_SPLITS[base],), "map"
            return FORMAT_RELEASE, (C_MTEB_SPLITS[base],), "map@1000"
    if benchmark == "FollowIR" and name in {"core17", "news21", "robust04"}:
        return FOLLOWIR_RELEASE, ("test",), "p-mrr"
    if benchmark == "MIRACL Reranking":
        return FORMAT_RELEASE, ("dev",), "ndcg@10"
    if benchmark == "MTEB Reranking" and name in MTEB_SPLITS:
        primary = "mrr@10" if name == "WebLINXCandidatesReranking" else "map@1000"
        return FORMAT_RELEASE, MTEB_SPLITS[name], primary
    return None, (None,), None


def archive_status(record):
    benchmark, name = record["benchmark"], record["dataset"]
    archive = record["status"]
    if archive == "待授权":
        return "REQUIRES_AUTHORIZATION", "官方任务需要授权"
    if name == "arguana":
        return "FAILED_VALIDATION", "验收报告确认官方 Qrels 的 5 个文档 ID 无法关联到语料"
    if name == "MIRACLRetrievalHardNegatives" and archive == "失败":
        return "FAILED_VALIDATION", "验收报告记录部分 Qrels/候选文档 ID 缺失"
    if benchmark == "BRIGHT":
        return "BLOCKED_PROTOCOL", "作者重排脚本要求一阶段评分文件，统一候选来源待确认"
    if archive != "完成" or not record.get("sha256_verified"):
        return "BLOCKED_DATA", f"OCI 归档验收状态为 {archive}"
    if benchmark == "BEIR":
        return "BLOCKED_DATA", "语料和标签已归档，正式固定候选及 Recall@100 待构建"
    if benchmark == "MTEB Reranking" and name == "MindSmallReranking":
        return "BLOCKED_PROTOCOL", "官方主指标需要按子查询求最大值，独立评估器待验证"
    if benchmark in {"CoIR", "RTEB"}:
        return "BLOCKED_PROTOCOL", "公开归档已验收，固定候选来源及该任务指标仍需逐项核实"
    return "BLOCKED_PROTOCOL", "尚未通过运行文件的完整性和协议核验"


def task_records(record):
    benchmark, name = record["benchmark"], record["dataset"]
    storage, _, relative = record.get("oci_path", "").partition("/benchmark-data/")
    format_name, splits, primary = protocol(benchmark, name)
    data_directory = Path(relative) if relative else None
    if data_directory is not None and (data_directory.is_absolute() or ".." in data_directory.parts):
        raise ValueError(f"Invalid archive relative path: {data_directory}")
    files = (record.get("manifest") or {}).get("files", {})
    source_specs = record.get("source_specs") or []
    languages = (
        sorted({Path(path).parent.name.removesuffix("-queries")
                for path in files if Path(path).parent.name.endswith("-queries")})
        if name == "WikipediaRerankingMultilingual" else [None]
    )
    for split in splits:
        for language in languages:
            status, reason = archive_status(record)
            if language:
                selected = {path: item for path, item in files.items()
                            if Path(path).parent.name.startswith(f"{language}-")
                            or Path(path).suffix in {".md", ".yaml"}}
            else:
                selected = files
            yield {
                "benchmark": benchmark, "directory": FOLDERS[benchmark],
                "dataset": f"{name} / {language}" if language else name,
                "language": language, "split": split, "format": format_name, "primary_metric": primary,
                "archive_state": record["status"], "oci_uri": record.get("oci_path"),
                "archive_manifest_sha256": record.get("manifest_sha256"),
                "staging_path": str(data_directory) if data_directory else None,
                "cache_path": str(Path(FOLDERS[benchmark], *data_directory.parts))
                if data_directory else None,
                "source": record.get("source_url"), "sources": source_specs,
                "protocol_source": REVISIONS.get(format_name),
                "files": {path: {"size": item["size"], "sha256": item["sha256"]}
                          for path, item in selected.items() if "size" in item and "sha256" in item},
                "status": status, "reason": reason,
                "archive_verified": bool(record.get("sha256_verified") and storage.startswith("oci://")),
            }


def beir_variants(task, staging: Path, processed: Path):
    candidates = processed / "beir" / task["dataset"]
    manifests = list(sorted(candidates.rglob("bm25-top100.manifest.json")))
    if not manifests or not task["archive_verified"]:
        yield task
        return
    for manifest in manifests:
        generated = json.loads(manifest.read_text())
        artifact = manifest.parent / "bm25-top100.jsonl"
        original = generated["sources"]
        if any(key not in task["files"] or task["files"][key]["sha256"] != value
               for key, value in original.items()):
            raise ValueError(f"BEIR candidate provenance disagrees with accepted sources: {manifest}")
        if sha256_file(artifact) != generated["fixed_candidate_sha256"]:
            raise ValueError(f"BEIR candidate SHA-256 mismatch: {artifact}")
        paths = tuple(next(key for key in original if key.endswith(suffix))
                      for suffix in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv"))
        local_root = staging / task["staging_path"]
        aliases = {path: path.removeprefix("extracted/") for path in paths
                   if not (local_root / path).is_file()}
        name = task["dataset"]
        if manifest.parent != candidates:
            name = f"{name} / {manifest.parent.name}"
        yield {
            **task, "dataset": name, "split": "test", "format": BEIR_RELEASE,
            "primary_metric": "ndcg@10", "protocol_source": REVISIONS[BEIR_RELEASE],
            "beir_sources": paths, "source_aliases": aliases,
            "files": {path: task["files"][path] for path in paths},
            "processed_path": str(manifest.parent.relative_to(processed)),
            "processed_files": {file.name: {"size": file.stat().st_size, "sha256": sha256_file(file)}
                                for file in (manifest, artifact)},
            "first_stage": generated,
        }


def check_task(task, staging: Path, processed: Path | None = None):
    if not task["format"] or task["archive_state"] != "完成":
        return
    pinned = ((task["sources"] and all(item.get("revision") for item in task["sources"]))
              or task["format"] in {BEIR_RELEASE, MSMARCO_RELEASE})
    if not (task["archive_verified"] and task["archive_manifest_sha256"] and task["files"] and pinned):
        task.update(status="FAILED_VALIDATION", reason="OCI 校验记录或固定上游版本不完整")
        return
    try:
        prepared = processed / task["processed_path"] if task.get("processed_path") and processed else None
        dataset = load_dataset(task, staging / task["staging_path"], prepared)
    except FileNotFoundError as exc:
        task.update(status="BLOCKED_DATA", reason=f"本地暂存缺少已验收的原文件：{exc}")
    except ProtocolError as exc:
        task.update(status="BLOCKED_PROTOCOL", reason=str(exc))
    except (ValueError, KeyError, OSError) as exc:
        task.update(status="FAILED_VALIDATION", reason=str(exc))
    else:
        task.update(
            status="READY", counts=dataset.counts(),
            excluded_judged_queries=len(dataset.excluded_qids),
            reason="固定版本和 OCI 归档已核验；本地原文件 SHA-256、候选次序、标签和 ID 关联通过",
        )


def trec_records(staging: Path):
    for year in (2019, 2020):
        try:
            dataset = load_trec(staging / "trec-dl-2019-2020", year)
        except FileNotFoundError as exc:
            yield {"benchmark": ORDER[0], "dataset": str(year), "split": "test",
                   "status": "BLOCKED_DATA", "reason": str(exc)}
        except (ValueError, OSError) as exc:
            yield {"benchmark": ORDER[0], "dataset": str(year), "split": "test",
                   "status": "FAILED_VALIDATION", "reason": str(exc)}
        else:
            counts = dict(vars(dataset.counts))
            yield {"benchmark": ORDER[0], "dataset": str(year), "split": "test",
                   "status": "READY", "counts": counts, "input_sha256": dataset.input_hashes,
                   "reason": "两年官方 SHA-256 与数量通过；沿用已启动的 official-v1，Jina v3 单独处理"}


def msmarco_records(archive: dict, staging: Path):
    from .msmarco import CANDIDATES, SHARED

    entry = next(task for task in archive["tasks"] if task["benchmark"] == "MS MARCO")
    base = next(task_records(entry))
    relative = base["staging_path"]
    accepted = archive.get("priority_acceptance", {}).get("objects", {})
    sources = {name: accepted.get(f"{relative}/{name}", {}) for name in (SHARED, CANDIDATES)}
    task = {**base, "dataset": "Passage Ranking v1", "split": "dev-small",
            "format": MSMARCO_RELEASE, "primary_metric": "mrr@10",
            "protocol_source": REVISIONS[MSMARCO_RELEASE]}
    if all(source.get("status") == "SHA256 验收通过" for source in sources.values()):
        task.update(
            archive_state="完成", archive_verified=True,
            archive_manifest_sha256=sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
            files={name: {key: source[key] for key in ("size", "sha256")} for name, source in sources.items()},
            sources=[{"repo": "microsoft/MSMARCO-Passage-Ranking", "release": "v1 dev-small"}],
        )
        check_task(task, staging)
    yield task
    yield {**base, "split": "eval-small", "status": "BLOCKED_DATA",
           "reason": "官方 Eval 候选未发布公开 Qrels，无法计算正式指标"}
    yield {**base, "split": "dev", "status": "BLOCKED_DATA",
           "reason": "公开完整 Dev 的查询与标签不同于固定 Top-1000 配套的 Dev-small"}
    yield {**base, "split": "train", "status": "BLOCKED_PROTOCOL",
           "reason": "官方训练划分不属于本轮公开 Dev-small 评测"}


def build_catalog(manifest: Path, staging: Path, processed: Path | None = None,
                  only: set[str] | None = None):
    archive = json.loads(manifest.read_text())
    records = list(trec_records(staging)) if only is None or ORDER[0] in only else []
    for benchmark in ORDER[1:]:
        if only is not None and benchmark not in only:
            continue
        if benchmark == "MS MARCO" and any(task["benchmark"] == benchmark for task in archive["tasks"]):
            records.extend(msmarco_records(archive, staging))
            continue
        for record in archive["tasks"]:
            if record["benchmark"] != benchmark:
                continue
            for entry in task_records(record):
                variants = beir_variants(entry, staging, processed) if benchmark == "BEIR" and processed else (entry,)
                for task in variants:
                    check_task(task, staging, processed)
                    records.append(task)
    ready = {task["benchmark"] for task in records if task["status"] == "READY"}
    pending = {task["benchmark"] for task in records if task["status"] != "READY"}
    for task in records:
        if task["status"] == "READY" and task["benchmark"] in ready & pending:
            task["status"] = "PARTIAL_READY"
    return {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "archive_generated_at": archive["generated_at"], "tasks": records,
    }


def write_markdown(path: Path, catalog: dict):
    with atomic_output(path) as stream:
        stream.write("# Reranker Benchmark 数据准入检查\n\n")
        stream.write(f"检查时间 {catalog['created_at']}。归档记录生成于 {catalog['archive_generated_at']}。\n\n")
        stream.write("| Benchmark | 子任务 | 划分 | 状态 | Query / 候选 / Qrels | 依据 |\n")
        stream.write("| --- | --- | --- | --- | --- | --- |\n")
        for task in catalog["tasks"]:
            counts = task.get("counts")
            numbers = f"{counts['queries']:,} / {counts['candidates']:,} / {counts['judgments']:,}" if counts else "—"
            reason = task["reason"].replace("|", "\\|").replace("\n", " ")
            if task.get("protocol_source"):
                reason += f"。[协议源码]({task['protocol_source']})"
            cells = (task["benchmark"], task["dataset"], task["split"] or "—",
                     task["status"], numbers, reason)
            stream.write("| " + " | ".join(map(str, cells)) + " |\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oci-manifest", type=Path, required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--processed", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    options = parser.parse_args(argv)
    catalog = build_catalog(options.oci_manifest, options.staging, options.processed)
    write_json(options.catalog, catalog)
    write_markdown(options.report, catalog)
    print(dict(Counter(task["status"] for task in catalog["tasks"])))


if __name__ == "__main__":
    main()
