"""Stream document indices only. Never include human grades or query text in plans."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

from ..benchmark.common.result_writer import atomic_output, write_json
from .dataset import ROOT, project_path
from .layouts import balanced


def tasks(groups, mode, lengths):
    if mode == "listwise":
        yield from balanced(groups, lengths)
        return
    if mode == "pointwise":
        for i in range(len(lengths)):
            yield [i]
        return
    for ids in groups.values():
        for i, j in combinations(ids, 2):
            yield [i, j]
            yield [j, i]


def plan(manifest, mode, root=ROOT):
    if mode not in ("pointwise", "pairwise", "listwise"):
        raise ValueError("Invalid mode")
    root = root.resolve()
    name = manifest["dataset"]
    source = project_path(root, Path("data/labeling") / name / "inputs.jsonl")
    groups = defaultdict(list)
    lengths = []
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["input_index"] != len(lengths):
                raise ValueError("Input index mismatch")
            lengths.append(len(row["snippet"] or ""))
            groups[row["query"]].append(row["input_index"])
    if len(lengths) != manifest["rows"]:
        raise ValueError("Dataset size mismatch")
    key = mode
    dest = project_path(root, Path("outputs/labeling") / name / "plans" / key)
    count = 0
    fallback = 0
    with atomic_output(dest / "tasks.jsonl", accept_identical=True) as out:
        for ids in tasks(groups, mode, lengths):
            actual = "pointwise" if len(ids) == 1 else mode
            fallback += actual != mode
            out.write(json.dumps(dict(task_index=count, mode=actual, indices=ids)) + "\n")
            count += 1
    info = dict(dataset=name, sha256=manifest["sha256"], mode=mode, tasks=count,
                singleton_queries=sum(len(v) == 1 for v in groups.values()),
                pointwise_fallbacks=fallback)
    write_json(dest / "plan.json", info, accept_identical=True)
    return info
