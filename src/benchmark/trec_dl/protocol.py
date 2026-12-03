"""Official TREC DL passage reranking inputs and evaluation conventions."""

from dataclasses import dataclass
from pathlib import Path

YEARS = (2019, 2020)
MAX_CANDIDATES = 1000
PRIMARY_METRIC = "ndcg@10"
METRICS = (PRIMARY_METRIC, "mrr@10", "map")
CUTOFF = 10
BINARY_RELEVANCE = 2  # NIST passage qrels count grades 2 and 3 as relevant.
GRADES = frozenset(range(4))

Qid = str
Pid = str
Qrels = dict[Qid, dict[Pid, int]]


@dataclass(frozen=True)
class DatasetCounts:
    queries: int
    candidates: int
    judged_queries: int
    judgments: int


OFFICIAL_COUNTS = {
    2019: DatasetCounts(200, 189877, 43, 9260),
    2020: DatasetCounts(200, 190699, 54, 11386),
}

# SHA-256 from the project's verified raw-data manifest, in InputFiles field order.
OFFICIAL_SHA256 = {
    2019: (
        "d66f01dfa8a3e60fe375ba645efc004f97ff4dd2a424536b8d5810c16182a3b5",
        "360406fb796f5d22735c940d1bfa21558aca7282e1464feb402f3f58ecda5d9e",
        "8a1f10d550732e4cd91d7fc49846a3784de4040972f583e69285a88f3c5fee92",
    ),
    2020: (
        "0c749b29fd8ca0ccbf129a1bdd283e4081d6c49e96d6bf6290ba554d5d71f7f1",
        "f9e426ec2a254fc3aa4b18724885b4fd0e2eb4871959bf5d711f194b31fdc867",
        "60d4c34561f9687f8f73e0a752ba80ab80159b3e9c1bedd0a351f747ed6f5684",
    ),
}


@dataclass(frozen=True)
class InputFiles:
    queries: Path
    candidates: Path
    qrels: Path


def input_files(root: Path, year: int) -> InputFiles:
    if year not in YEARS:
        raise ValueError(f"Unsupported TREC DL year: {year}")
    return InputFiles(
        root / f"msmarco-test{year}-queries.tsv.gz",
        root / f"msmarco-passagetest{year}-top1000.tsv.gz",
        root / f"{year}qrels-pass.txt",
    )


def ranking_key(score: float, original_rank: int) -> tuple[float, int]:
    """Higher scores rank first. Preserve candidate order within score ties."""
    return -score, original_rank
