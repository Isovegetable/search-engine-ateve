#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$ROOT/.venv/bin/python"
MODEL_DIR="$ROOT/models/jina-reranker-v3.5"
mkdir -p "$MODEL_DIR" "$ROOT/.cache/huggingface"
HF_HOME="$ROOT/.cache/huggingface" "$PY" - <<PY
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="jinaai/jina-reranker-v3.5", revision="e8a93f33f0b22108f8c2364f8484ce3422552fbc", local_dir="$MODEL_DIR")
print("MODEL_READY", p)
PY
