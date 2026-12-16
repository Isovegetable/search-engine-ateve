"""Read verified fixed-candidate releases without changing source artifacts."""
from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path

FORMAT_RELEASE = "mteb-fixed-candidates"
FLAG_RELEASE = "flagembedding-original"
FOLLOWIR_RELEASE = "followir-original"
BEIR_RELEASE = "beir-bm25"
MSMARCO_RELEASE = "msmarco-passage-v1-dev-small"


class ProtocolError(ValueError):
    """Source data is readable, but the required protocol has not been established."""


@dataclass(frozen=True)
class Query:
    text: str
    candidates: tuple[str, ...]
    instruction: str | None = None


@dataclass
class Dataset:
    queries: dict[str, Query]
    corpus: dict[str, str]
    qrels: dict[str, dict[str, int]]
    excluded_qids: dict[str, str] = field(default_factory=dict)
    groups: dict[str, tuple[str, str]] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        return {
            "queries": len(self.queries),
            "judged_queries": len(self.qrels.keys() - self.excluded_qids.keys()),
            "candidates": sum(len(query.candidates) for query in self.queries.values()),
            "corpus": len(self.corpus),
            "judgments": sum(map(len, self.qrels.values())),
        }


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        digest = sha256()
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(data)
        return digest.hexdigest()


def source_path(root: Path, relative: str, aliases: dict[str, str]) -> Path:
    path = root / relative
    return path if path.is_file() else root / aliases.get(relative, relative)


def verify_sources(root: Path, files: dict[str, dict], aliases: dict[str, str] | None = None) -> list[Path]:
    result = []
    for relative, info in sorted(files.items()):
        path = source_path(root, relative, aliases or {})
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Manifest path leaves its dataset root: {relative}")
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != info["size"] or sha256_file(path) != info["sha256"]:
            raise ValueError(f"Byte count or SHA-256 mismatch: {path}")
        result.append(path)
    return result


def _text(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} is not nonempty text")
    return value


def _id(value) -> str:
    if type(value) is int:
        return str(value)
    return _text(value, "ID")


def _add(mapping: dict, key, value, label: str) -> None:
    if key in mapping:
        raise ValueError(f"Duplicate {label}: {key}")
    mapping[key] = value


def _rows(paths, columns):
    from pyarrow.parquet import ParquetFile

    for path in paths:
        source = ParquetFile(path)
        for batch in source.iter_batches(batch_size=8192, columns=columns):
            yield from batch.to_pylist()


def _json_rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _corpus(rows, *, allow_empty=False):
    documents = {}
    for row in rows:
        pid = _id(row["_id"])
        text = row["text"]
        title = row.get("title") or ""
        if not isinstance(title, str) or not isinstance(text, str):
            raise ValueError(f"Invalid title or body for {pid}")
        if not allow_empty and not text.strip() and not title.strip():
            raise ValueError(f"Document {pid} has neither a title nor a body")
        # The fixed-candidate protocol presents the title followed by the document.
        document = " ".join(part for part in (title, text) if part.strip())
        _add(documents, pid, document, "corpus ID")
    return documents


def _qrels(rows):
    judgments = defaultdict(dict)
    for row in rows:
        qid = _id(row["query-id"])
        pid = _id(row["corpus-id"])
        grade = row["score"]
        if type(grade) is not int or grade < 0:
            raise ValueError(f"Invalid original judgment for {qid}/{pid}: {grade!r}")
        _add(judgments[qid], pid, grade, f"judgment for {qid}")
    return dict(judgments)


def _check(data: Dataset) -> Dataset:
    if not data.queries or not data.corpus or not data.qrels:
        raise ValueError("Empty query, corpus or judgment data")
    missing_qids = data.qrels.keys() - data.queries.keys()
    if missing_qids:
        raise ValueError(f"{len(missing_qids)} qrel QIDs absent from queries: {sorted(missing_qids)[:5]}")
    for qid, query in data.queries.items():
        ids = query.candidates
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"Empty or duplicate candidate IDs for {qid}")
        referenced = set(ids) | data.qrels.get(qid, {}).keys()
        missing_pids = {pid for pid in referenced if pid not in data.corpus}
        if missing_pids:
            raise ValueError(f"{len(missing_pids)} candidate/qrel IDs missing for {qid}: {sorted(missing_pids)[:5]}")
        blank = [pid for pid in ids if not data.corpus[pid].strip()]
        if blank:
            raise ValueError(f"{len(blank)} candidate passages have no text for {qid}: {blank[:5]}")
    return data


def read_mteb(paths: list[Path], split: str) -> Dataset:
    parts = defaultdict(list)
    for path in paths:
        if path.suffix != ".parquet" or not path.name.startswith(f"{split}-"):
            continue
        name = path.parent.name
        role = next((key for key in ("corpus", "queries", "top_ranked", "qrels")
                     if name == key or name.endswith(f"-{key}")), None)
        if role is None and name == "data":
            role = "qrels"
        if role:
            parts[role].append(path)
    if set(parts) != {"corpus", "queries", "top_ranked", "qrels"}:
        raise ProtocolError(f"Missing official {split} fixed-candidate artifacts: {sorted(parts)}")
    corpus = _corpus(_rows(parts["corpus"], ["_id", "title", "text"]))
    labels = _qrels(_rows(parts["qrels"], ["query-id", "corpus-id", "score"]))
    ranks = {}
    for row in _rows(parts["top_ranked"], ["query-id", "corpus-ids"]):
        _add(ranks, _id(row["query-id"]), tuple(map(_id, row["corpus-ids"])), "candidate QID")
    queries = {}
    for row in _rows(parts["queries"], ["_id", "text"]):
        qid = _id(row["_id"])
        if qid not in ranks:
            raise ValueError(f"Query {qid} has no candidate row")
        _add(queries, qid, Query(_text(row["text"], f"Query {qid}"), ranks[qid]), "query")
    if ranks.keys() != queries.keys():
        raise ValueError(f"Unknown candidate QIDs: {sorted(ranks.keys() - queries.keys())[:5]}")
    return _check(Dataset(queries, corpus, labels))


def read_flag(paths: list[Path], split: str) -> Dataset:
    sources = [path for path in paths if path.suffix == ".parquet" and path.name.startswith(f"{split}-")]
    if not sources:
        raise ProtocolError(f"No original FlagEmbedding {split} parquet")
    queries, corpus, labels, excluded = {}, {}, {}, {}
    for index, row in enumerate(_rows(sources, ["query", "positive", "negative"])):
        qid = f"{split}_query{index}"
        labels[qid] = {}
        for field_name, prefix, score in (("positive", "apositive", 1), ("negative", "negative", 0)):
            for offset, document in enumerate(row[field_name]):
                pid = f"{prefix}_{qid}_{offset:05d}"
                corpus[pid] = _text(document, f"Document {pid}")
                labels[qid][pid] = score
        if not row["positive"] or not row["negative"]:
            excluded[qid] = "官方原版评估器要求同时存在正负候选"
        queries[qid] = Query(_text(row["query"], f"Query {qid}"), tuple(labels[qid]))
    return _check(Dataset(queries, corpus, labels, excluded))


def read_followir(root: Path) -> Dataset:
    raw = root / "raw"
    corpus = _corpus(_json_rows(raw / "corpus.jsonl"))
    ranks = defaultdict(list)
    for row in _json_rows(raw / "top_ranked.jsonl"):
        ranks[_id(row["qid"])].append(_id(row["pid"]))
    follow_labels = {variant: _qrels(_json_rows(raw / f"qrels_{variant}/test.jsonl"))
                     for variant in ("og", "changed")}
    queries, labels, groups = {}, {}, {}
    seen = set()
    for row in _json_rows(raw / "queries.jsonl"):
        qid = _id(row["_id"])
        if qid in seen:
            raise ValueError(f"Duplicate FollowIR QID: {qid}")
        seen.add(qid)
        variants = []
        for variant in ("og", "changed"):
            key = f"{qid}-{variant}"
            text = _text(row["text"], f"Query {qid}")
            instruction = _text(row[f"instruction_{variant}"], f"Instruction {key}")
            queries[key] = Query(text, tuple(ranks[qid]), instruction)
            if qid in follow_labels[variant]:
                labels[key] = follow_labels[variant][qid]
            variants.append(key)
        groups[qid] = tuple(variants)
    if ranks.keys() != seen or any(labels.keys() != seen for labels in follow_labels.values()):
        raise ValueError("FollowIR queries, fixed pools and judgment variants disagree")
    return _check(Dataset(queries, corpus, labels, groups=groups))


def load_dataset(task: dict, root: Path, processed: Path | None = None) -> Dataset:
    aliases = task.get("source_aliases", {})
    paths = verify_sources(root, task["files"], aliases)
    if task["format"] == FORMAT_RELEASE:
        return read_mteb(paths, task["split"])
    if task["format"] == FLAG_RELEASE:
        return read_flag(paths, task["split"])
    if task["format"] == FOLLOWIR_RELEASE:
        return read_followir(root)
    if task["format"] == BEIR_RELEASE:
        if processed is None:
            raise ProtocolError("BEIR requires the verified first-stage artifacts")
        verify_sources(processed, task["processed_files"])
        from .beir import read_fixed_pool

        return read_fixed_pool(
            *(source_path(root, path, aliases) for path in task["beir_sources"]),
            processed / "bm25-top100.jsonl",
        )
    if task["format"] == MSMARCO_RELEASE:
        from .msmarco import read_dev_small

        return read_dev_small(root)
    raise ProtocolError(f"Unsupported dataset protocol: {task['format']}")


# Public names for external dataset adapters. Keep legacy names for existing readers.
read_rows = _rows
build_corpus = _corpus
validate_dataset = _check
