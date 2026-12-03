"""Use the labeled official MS MARCO Passage Ranking v1 dev-small split."""
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import sys
import tarfile

from .data import Dataset, Query, _add, _check, _text

SHARED = "raw/collectionandqueries.tar.gz"
CANDIDATES = "raw/top1000.dev.tar.gz"
EXPECTED = {"queries": 6980, "candidates": 6668967, "judgments": 7437}


@contextmanager
def _members(path):
    with tarfile.open(path, "r|gz") as archive:
        yield archive


def _tsv(stream, columns):
    for number, raw in enumerate(stream, 1):
        fields = raw.rstrip(b"\r\n").decode("utf-8").split("\t", columns - 1)
        if len(fields) != columns:
            raise ValueError(f"MS MARCO TSV line {number}: expected {columns} fields")
        yield fields


def _official_inputs(path: Path):
    queries, qrels = {}, defaultdict(dict)
    seen = set()
    with _members(path) as archive:
        for info in archive:
            if info.name == "queries.dev.small.tsv":
                seen.add(info.name)
                for qid, query in _tsv(archive.extractfile(info), 2):
                    _add(queries, qid, _text(query, f"Query {qid}"), "MS MARCO QID")
            if info.name == "qrels.dev.small.tsv":
                seen.add(info.name)
                for qid, _, pid, raw_grade in _tsv(archive.extractfile(info), 4):
                    grade = int(raw_grade)
                    if grade not in (0, 1):
                        raise ValueError(f"Unexpected dev-small judgment {qid}/{pid}: {grade}")
                    _add(qrels[qid], pid, grade, f"MS MARCO Qrel for {qid}")
            if seen == {"queries.dev.small.tsv", "qrels.dev.small.tsv"}:
                break
    if not queries or not qrels:
        raise ValueError("Official dev-small query or judgment file is missing")
    return queries, dict(qrels)


def read_dev_small(root: Path):
    texts, qrels = _official_inputs(root / SHARED)
    ranks, corpus = defaultdict(list), {}
    found = False
    with _members(root / CANDIDATES) as archive:
        for info in archive:
            if info.name != "top1000.dev" or not info.isfile():
                continue
            if found:
                raise ValueError("Duplicate official top1000.dev archive member")
            found = True
            for qid, raw_pid, _inline_query, passage in _tsv(archive.extractfile(info), 4):
                pid = sys.intern(raw_pid)
                if not qid.isdecimal() or not pid.isdecimal():
                    raise ValueError(f"Invalid MS MARCO identifier {qid}/{pid}")
                if qid not in texts:
                    raise ValueError(f"Unexpected dev-small candidate QID {qid}")
                if pid in corpus:
                    if corpus[pid] != passage:
                        raise ValueError(f"Inconsistent original text for passage {pid}")
                else:
                    corpus[pid] = _text(passage, f"Passage {pid}")
                ranks[qid].append(pid)
    if ranks.keys() != texts.keys():
        raise ValueError("Candidate query IDs differ from the official dev-small split")
    missing = {pid for labels in qrels.values() for pid in labels if pid not in corpus}
    if missing:
        with _members(root / SHARED) as archive:
            for info in archive:
                if info.name != "collection.tsv":
                    continue
                for pid, passage in _tsv(archive.extractfile(info), 2):
                    if pid in missing:
                        corpus[pid] = _text(passage, f"Judged passage {pid}")
                        missing.remove(pid)
                        if not missing:
                            break
                break
    data = _check(Dataset({qid: Query(text, tuple(ranks[qid])) for qid, text in texts.items()},
                          corpus, qrels))
    counts = data.counts()
    if any(counts[key] != value for key, value in EXPECTED.items()):
        raise ValueError(f"Official MS MARCO dev-small counts differ: {counts}")
    return data
