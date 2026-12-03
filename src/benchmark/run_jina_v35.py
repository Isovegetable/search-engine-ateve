"""Run Jina v3.5 on an already prepared, official benchmark candidate file.

Input JSONL schema (one query per line):
{"query_id":"...","query":"...","documents":[{"doc_id":"...","text":"..."}, ...]}

The script preserves all query/document IDs and writes ranked document IDs/scores.
It deliberately does not download, sample, truncate, normalize, or rewrite benchmark data.
Dataset-specific official download/parsing belongs in separate adapters.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT))
from src.rerankers.jina_v35 import JinaV35Reranker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="JSONL of the full official benchmark candidate pool")
    ap.add_argument("--output", required=True, help="Output JSONL path")
    ap.add_argument("--model", default=str(PROJECT / "models/jina-reranker-v3.5"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--top-n", type=int, default=None)
    args = ap.parse_args()
    src, dst = Path(args.input), Path(args.output)
    if not src.is_file(): raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    model = JinaV35Reranker(args.model, args.device)
    seen = set(); count = 0; started = time.time()
    try:
        with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
            for line_no, line in enumerate(fin, 1):
                if not line.strip(): raise ValueError(f"Blank line at {line_no}; refusing to silently skip")
                row = json.loads(line)
                for field in ("query_id", "query", "documents"):
                    if field not in row: raise ValueError(f"Missing {field!r} at line {line_no}")
                qid = str(row["query_id"])
                if qid in seen: raise ValueError(f"Duplicate query_id {qid!r} at line {line_no}")
                seen.add(qid)
                docs = row["documents"]
                if not isinstance(docs, list) or not docs: raise ValueError(f"Empty/invalid documents at line {line_no}")
                if any("doc_id" not in d or "text" not in d for d in docs):
                    raise ValueError(f"Every document needs doc_id and text at line {line_no}")
                ranked = model.rerank(row["query"], [d["text"] for d in docs], top_n=args.top_n)
                out = {"query_id": qid, "query": row["query"], "input_candidate_count": len(docs),
                       "ranked": [{"doc_id": docs[int(x["index"])]["doc_id"],
                                   "score": float(x["relevance_score"]), "rank": i+1}
                                  for i, x in enumerate(ranked)]}
                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                count += 1
                if count % 10 == 0: print(f"processed_queries={count}", flush=True)
    finally:
        model.close()
    print(json.dumps({"status":"completed", "queries":count, "elapsed_sec":round(time.time()-started,2),
                      "input":str(src), "output":str(dst)}, ensure_ascii=False), flush=True)

if __name__ == "__main__": main()
