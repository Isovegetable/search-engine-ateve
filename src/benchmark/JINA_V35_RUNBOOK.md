# Jina Reranker v3.5 runbook

## Important integrity boundary
This runner does not itself download or convert benchmark datasets. Each benchmark must first be prepared using its official release and official protocol, retaining the complete query set, candidate pool, document text, qrels, and IDs. Do not use this generic JSONL runner as a substitute for a benchmark's official evaluation adapter.

## Model
Official repository: `jinaai/jina-reranker-v3.5`.
The model preparation script downloads the official checkpoint into `models/jina-reranker-v3.5/` without weight conversion or quantization.

## Candidate input schema
One JSON object per query, with `query_id`, `query`, and a `documents` array containing `doc_id` and `text`. The script refuses blank lines, duplicate query IDs, missing fields, or empty candidate lists. It preserves every supplied candidate ID and records the ranked IDs and relevance scores.

## Run
`bash src/benchmark/prepare_jina_v35_model.sh`

`python src/benchmark/run_jina_v35.py --input data/processed/<benchmark>/candidates.jsonl --output outputs/predictions/jina-v3.5/<benchmark>.jsonl --device cuda:0`

Do not run until the named input file has been prepared from that benchmark's official complete release and its candidate-generation protocol has been fixed. For retrieval-to-reranking benchmarks, candidate generation is a separate, protocol-controlled stage.
