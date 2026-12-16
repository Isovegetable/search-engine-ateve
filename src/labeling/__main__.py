"""Prepare local JSONL data and optionally build a task plan without inference."""
import argparse
import json
import os
from pathlib import Path

from .dataset import prepare
from .planning import plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dataset", required=True, help="Local dataset name including version")
    parser.add_argument("--plan", choices=["pointwise", "pairwise", "listwise"])
    args = parser.parse_args()
    os.umask(0o077)
    manifest = prepare(args.source, args.dataset)
    print(json.dumps(manifest, ensure_ascii=False))
    if args.plan:
        print(json.dumps(plan(manifest, args.plan), ensure_ascii=False))


if __name__ == "__main__":
    main()
