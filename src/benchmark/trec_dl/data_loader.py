"""Read the full official passage reranking inputs without editing them."""

from collections import defaultdict
from dataclasses import dataclass
import gzip
from hashlib import sha256
from pathlib import Path

from .protocol import (
    GRADES, MAX_CANDIDATES, OFFICIAL_COUNTS, OFFICIAL_SHA256, DatasetCounts, Pid, Qid,
    Qrels, input_files,
)


@dataclass(frozen=True)
class Candidate:
    pid: Pid
    passage: str
    original_rank: int


@dataclass(frozen=True)
class Dataset:
    year: int
    queries: dict[Qid, str]
    candidates: dict[Qid, list[Candidate]]
    qrels: Qrels
    input_hashes: dict[str, str]
    query_text_mismatches: tuple[Qid, ...]

    @property
    def counts(self) -> DatasetCounts:
        return DatasetCounts(
            len(self.queries), sum(map(len, self.candidates.values())),
            len(self.qrels), sum(map(len, self.qrels.values())),
        )


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path, columns: int, *, compressed: bool):
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        for number, line in enumerate(stream, 1):
            fields = line.rstrip("\r\n").split("\t") if compressed else line.split()
            if len(fields) != columns or any(not field.strip() for field in fields):
                raise ValueError(f"{path}:{number}: expected {columns} nonempty fields")
            yield f"{path}:{number}", fields


def _check_id(value: str, location: str) -> None:
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"{location}: invalid MS MARCO ID {value!r}")


def load_dataset(root: Path, year: int, *, expected: DatasetCounts | None = None) -> Dataset:
    files = input_files(root, year)
    official = expected is None
    expected = OFFICIAL_COUNTS[year] if official else expected
    queries = {}
    for location, (qid, query) in _rows(files.queries, 2, compressed=True):
        _check_id(qid, location)
        if qid in queries:
            raise ValueError(f"{location}: duplicate query {qid}")
        queries[qid] = query

    candidates = defaultdict(list)
    seen = defaultdict(set)
    mismatches = set()
    for location, (qid, pid, inline_query, passage) in _rows(files.candidates, 4, compressed=True):
        _check_id(pid, location)
        if qid not in queries:
            raise ValueError(f"{location}: candidate qid {qid} missing from query file")
        if pid in seen[qid]:
            raise ValueError(f"{location}: duplicate candidate {qid}/{pid}")
        if len(candidates[qid]) == MAX_CANDIDATES:
            raise ValueError(f"{location}: qid {qid} exceeds {MAX_CANDIDATES} candidates")
        if inline_query != queries[qid]:
            mismatches.add(qid)
        candidates[qid].append(Candidate(pid, passage, len(candidates[qid]) + 1))
        seen[qid].add(pid)
    missing = queries.keys() - candidates.keys()
    if missing:
        raise ValueError(f"{files.candidates}: qids without any candidates: {sorted(missing)}")

    qrels = defaultdict(dict)
    for location, (qid, _, pid, raw_grade) in _rows(files.qrels, 4, compressed=False):
        _check_id(pid, location)
        if qid not in queries:
            raise ValueError(f"{location}: qrel qid {qid} missing from query file")
        grade = int(raw_grade)
        if grade not in GRADES or pid in qrels[qid]:
            raise ValueError(f"{location}: invalid grade or duplicate judgment for {qid}/{pid}")
        qrels[qid][pid] = grade

    dataset = Dataset(
        year, queries, dict(candidates), dict(qrels),
        {path.name: file_sha256(path) for path in (files.queries, files.candidates, files.qrels)},
        tuple(sorted(mismatches)),
    )
    if dataset.counts != expected:
        raise ValueError(f"TREC DL {year}: expected {expected}, got {dataset.counts}")
    if official:
        for (name, actual), expected_hash in zip(dataset.input_hashes.items(), OFFICIAL_SHA256[year]):
            if actual != expected_hash:
                raise ValueError(f"{name}: SHA-256 differs from the official data manifest")
    return dataset
