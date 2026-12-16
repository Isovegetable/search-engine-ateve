import json
import hashlib
import itertools
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from src.labeling.dataset import prepare
from src.labeling.planning import plan, tasks

ROOT = Path(__file__).resolve().parents[1]


def test_snapshot_is_blind_and_preserves_duplicates(tmp_path):
    source = tmp_path / "input"
    row = {"query": "q", "url": "u", "chunk": "x\ny", "rank": 3, "human_grade": -1}
    source.write_bytes((json.dumps(row) + "\r\n").encode() * 2)
    info = prepare(source, "v1", tmp_path)
    folder = tmp_path / "data/labeling/v1"
    assert info == prepare(source, "v1", tmp_path)
    assert info["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert (folder / "raw.jsonl").read_bytes() == source.read_bytes()
    assert [json.loads(x) for x in (folder / "inputs.jsonl").read_text().splitlines()] == [
        dict(input_index=i, query="q", url="u", title=None, snippet="x\ny") for i in range(2)]
    assert json.loads((folder / "gold.jsonl").read_text().splitlines()[0])["normalized"] == 0
    source.write_text(json.dumps(row))
    with pytest.raises(FileExistsError):
        prepare(source, "v1", tmp_path)
    assert info["sha256"] == hashlib.sha256((folder / "raw.jsonl").read_bytes()).hexdigest()


@pytest.mark.parametrize("value", ["", "not-json", "{}", '{"query":"q","chunk":"t","human_grade":4}'])
def test_bad_input_not_published(tmp_path, value):
    f = tmp_path / "source"
    f.write_text(value)
    with pytest.raises(ValueError):
        prepare(f, "v1", tmp_path)
    assert not (tmp_path / "data/labeling/v1/raw.jsonl").exists()


def test_no_path_escape(tmp_path):
    with pytest.raises(ValueError):
        prepare(tmp_path / "file", "../oops", tmp_path)
    (tmp_path / "data").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        prepare(tmp_path / "file", "v1", tmp_path)


def test_unlabeled_and_singleton(tmp_path):
    f = tmp_path / "source"
    f.write_text("".join(json.dumps(dict(query=q, snippet="text")) + "\n" for q in "aba"))
    info = prepare(f, "v1", tmp_path)
    assert info["human_grades"] == {"missing": 3}
    for mode, count in [("pointwise", 3), ("pairwise", 2), ("listwise", 3)]:
        result = plan(info, mode, tmp_path)
        assert result["tasks"] == count and result["singleton_queries"] == 1
        assert result == plan(info, mode, tmp_path)
    assert result["pointwise_fallbacks"] == 1
    jobs = tmp_path / "outputs/labeling/v1/plans/pairwise/tasks.jsonl"
    assert [json.loads(l)["indices"] for l in jobs.read_text().splitlines()] == [[0, 2], [2, 0]]


@pytest.mark.parametrize("length", [20, 9000])
def test_balanced_positions(length):
    for n in range(1, 51):
        jobs = list(tasks({"q": list(range(n))}, "listwise", [length] * n))
        by_group = {}
        for job in jobs:
            by_group.setdefault(tuple(sorted(job)), []).append(job)
        assert sorted(itertools.chain.from_iterable(by_group)) == list(range(n))
        for group, layouts in by_group.items():
            assert len(group) > 1 or n == 1
            assert all(len(set(Counter(col).values())) == 1 for col in zip(*layouts))
            edges = Counter(pair for job in layouts for pair in zip(job, job[1:]))
            assert len(edges) == len(group) * (len(group) - 1)


def test_local_artifacts_ignored():
    if not (ROOT / ".git").exists():
        pytest.skip("Requires a Git checkout")
    for path in ["data/labeling/a/raw.jsonl", "data/labeling/a/gold.jsonl",
                 "outputs/labeling/run/result.json", "export.xlsx", "predictions.csv"]:
        subprocess.run(["git", "check-ignore", "--no-index", "-q", path], cwd=ROOT, check=True)


def test_no_tracked_private_workspace():
    if not (ROOT / ".git").exists():
        pytest.skip("Requires a Git checkout")
    tracked = subprocess.check_output(
        ["git", "ls-files", "--", "data/labeling", "outputs/labeling"], cwd=ROOT)
    assert not tracked, "Unstage local labeling data before publishing"


def test_pointwise_preserves_interleaved_order():
    assert list(tasks({"a": [0, 2], "b": [1]}, "pointwise", [1, 1, 1])) == [[0], [1], [2]]
