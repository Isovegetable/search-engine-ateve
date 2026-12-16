"""Keep raw snapshots immutable and gold labels separate from model inputs."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from ..benchmark.common.result_writer import atomic_output, run_lock, write_json

ROOT = Path(__file__).resolve().parents[2]


def project_path(root, relative):
    """Reject symlink escapes from the local workspace."""
    path = root / relative
    if path.resolve() != path.absolute():
        raise ValueError(f"Use a local directory without symlinks: {relative}")
    return path


def read_record(line, index):
    try:
        obj = json.loads(line)
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid JSON on line {index + 1}") from exc
    if not isinstance(obj, dict) or not isinstance(obj.get("query"), str) or not obj["query"].strip():
        raise ValueError(f"Missing query on line {index + 1}")
    snippet = obj.get("snippet", obj.get("chunk"))
    if "snippet" in obj and "chunk" in obj and snippet != obj["chunk"]:
        raise ValueError(f"Conflicting snippet and chunk on line {index + 1}")
    if "snippet" not in obj and "chunk" not in obj:
        raise ValueError(f"Missing snippet or chunk on line {index + 1}")
    row = dict(input_index=index, query=obj["query"], url=obj.get("url"),
               title=obj.get("title"), snippet=snippet)
    for key in ("url", "title", "snippet"):
        if row[key] is not None and not isinstance(row[key], str):
            raise ValueError(f"Invalid {key} on line {index + 1}")
    grade = obj.get("human_grade")
    if grade is not None and (type(grade) is not int or grade not in range(-1, 4)):
        raise ValueError(f"Expected human_grade in -1..3 or null on line {index + 1}")
    return row, dict(input_index=index, human_grade=grade,
                     normalized=None if grade is None else grade + 1)


def prepare(source: Path, name: str, root: Path = ROOT):
    if not re.fullmatch(r"[\w-][\w.-]{0,99}", name):
        raise ValueError("Expected a dataset name, not a path")
    root = root.resolve()
    folder = project_path(root, Path("data/labeling") / name)
    groups = Counter()
    grades = Counter()
    total = 0
    digest = sha256()
    with run_lock(folder):
        with atomic_output(folder / "raw.jsonl", accept_identical=True) as raw, \
                source.open("rb") as stream:
            for line in stream:
                row, gold = read_record(line, total)
                raw.write(line.decode("utf-8"))
                digest.update(line)
                total += 1
                groups[row["query"]] += 1
                grade = gold["human_grade"]
                grades["missing" if grade is None else str(grade)] += 1
            if not total:
                raise ValueError("Empty input")
        with (folder / "raw.jsonl").open("rb") as snapshot, \
                atomic_output(folder / "inputs.jsonl", accept_identical=True) as inputs, \
                atomic_output(folder / "gold.jsonl", accept_identical=True) as labels:
            for i, line in enumerate(snapshot):
                row, gold = read_record(line, i)
                inputs.write(json.dumps(row, ensure_ascii=False) + "\n")
                labels.write(json.dumps(gold) + "\n")
        manifest = dict(version=1, dataset=name, sha256=digest.hexdigest(), rows=total,
                        queries=len(groups), human_grades=dict(grades))
        write_json(folder / "manifest.json", manifest, accept_identical=True)
    return manifest
