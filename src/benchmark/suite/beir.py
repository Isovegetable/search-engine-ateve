"""Build shared, auditable BEIR BM25 Top-100 candidates from approved raw sources."""
import argparse
import csv
from itertools import islice
import json
from math import fsum
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory

from ..common.result_writer import atomic_output, write_json
from .data import Dataset, Query, _add, _check, _corpus, _id, _json_rows, _text, sha256_file, verify_sources

TOP_K = 100
PARAMETERS = {
    "method": "SQLite FTS5 BM25", "k1": 1.2, "b": 0.75,
    "tokenizer": "unicode61 remove_diacritics 0",
    "query_tokenizer": "Unicode alphanumeric spans, OR, lowercase unique terms",
    "title_and_body": "single field, title then body", "top_k": TOP_K,
    "ties": "UTF-8 binary document ID ascending", "exclude_identical_query_document_id": True,
}

_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def _judgments(path):
    judgments = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            qid, pid = _id(row["query-id"]), _id(row["corpus-id"])
            grade = int(row["score"])
            if grade < -1:
                raise ValueError(f"Unexpected BEIR judgment {qid}/{pid}: {grade}")
            _add(judgments.setdefault(qid, {}), pid, grade, f"BEIR judgment for {qid}")
    return judgments


def _document_rows(corpus):
    for row in _json_rows(corpus):
        pid = _id(row["_id"])
        title, body = row.get("title") or "", row["text"]
        if not isinstance(title, str) or not isinstance(body, str):
            raise ValueError(f"Invalid document title or body for {pid}")
        yield pid, " ".join(value for value in (title, body) if value.strip())


def _index(db, corpus):
    db.executescript("""
        CREATE TABLE documents (pid TEXT PRIMARY KEY, contents TEXT NOT NULL);
        CREATE VIRTUAL TABLE terms USING fts5(
            contents, content='documents', content_rowid='rowid', tokenize='unicode61 remove_diacritics 0'
        );
    """)
    rows = iter(_document_rows(corpus))
    while block := list(islice(rows, 10000)):
        db.executemany("INSERT INTO documents (pid, contents) VALUES (?, ?)", block)
        db.commit()
    db.execute("INSERT INTO terms(terms) VALUES ('rebuild')")
    db.commit()


def _search(db, qid, query, ordered_ids, k=TOP_K):
    terms = tuple(dict.fromkeys(_WORD.findall(query.lower())))
    matches = []
    if terms:
        expression = " OR ".join(f'"{term}"' for term in terms)
        matches = db.execute("""
            SELECT d.pid, -bm25(terms) AS score
            FROM terms JOIN documents AS d ON d.rowid = terms.rowid
            WHERE terms MATCH ? AND d.pid != ?
            ORDER BY score DESC, d.pid COLLATE BINARY ASC LIMIT ?
        """, (expression, qid, k)).fetchall()
    if len(matches) < k:
        known = {qid, *(pid for pid, _ in matches)}
        matches.extend(islice(((pid, 0.0) for pid in ordered_ids if pid not in known), k - len(matches)))
    return matches


def build(corpus: Path, queries: Path, qrel_path: Path, destination: Path, source_hashes: dict):
    judgments = _judgments(qrel_path)
    query_text = {}
    for row in _json_rows(queries):
        qid = _id(row["_id"])
        _add(query_text, qid, _text(row["text"], f"Query {qid}"), "query")
    if not query_text or not judgments or judgments.keys() - query_text.keys():
        raise ValueError("Missing BEIR queries or judgments, or judged QIDs absent from queries")
    # BEIR's official split loader selects exactly the QIDs in the split's Qrels.
    query_text = {qid: query_text[qid] for qid in judgments}
    destination.mkdir(parents=True, exist_ok=True)
    ranking_path = destination / "bm25-top100.jsonl"
    with TemporaryDirectory(prefix="beir-bm25-") as temp:
        db = sqlite3.connect(Path(temp) / "bm25.sqlite3")
        try:
            _index(db, corpus)
            docs = db.execute("SELECT count(*) FROM documents").fetchone()[0]
            blank_docs = db.execute("SELECT count(*) FROM documents WHERE contents = ''").fetchone()[0]
            if not docs:
                raise ValueError("Empty BEIR corpus")
            k = min(TOP_K, docs)
            ordered = [row[0] for row in db.execute(
                "SELECT pid FROM documents ORDER BY pid COLLATE BINARY ASC LIMIT ?", (k + 1,))]
            for pid in {pid for group in judgments.values() for pid in group}:
                if db.execute("SELECT 1 FROM documents WHERE pid = ?", (pid,)).fetchone() is None:
                    raise ValueError(f"Official Qrels reference document absent from corpus: {pid}")
            recalls = []
            candidate_rows = 0
            with atomic_output(ranking_path, accept_identical=True) as stream:
                for qid, query in query_text.items():
                    ranking = _search(db, qid, query, ordered, k)
                    truth = {pid for pid, grade in judgments.get(qid, {}).items() if grade > 0}
                    pids = [pid for pid, _ in ranking]
                    recalls.append(len(truth.intersection(pids)) / len(truth) if truth else 0.0)
                    candidate_rows += len(pids)
                    row = {"qid": qid, "pids": pids, "scores": [score for _, score in ranking]}
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        finally:
            db.close()
    summary = {
        "protocol": PARAMETERS, "sqlite_version": sqlite3.sqlite_version,
        "sources": source_hashes, "queries": len(query_text), "corpus": docs,
        "judged_queries": len(judgments), "candidate_rows": candidate_rows,
        "qrels": sum(map(len, judgments.values())),
        "recall@100": fsum(recalls) / len(recalls) if recalls else None,
        "recall_judged_queries": len(recalls),
        "fixed_candidate_file": ranking_path.name, "fixed_candidate_sha256": sha256_file(ranking_path),
    }
    if blank_docs:
        summary["empty_corpus_records"] = blank_docs
    write_json(destination / "bm25-top100.manifest.json", summary, accept_identical=True)
    return summary


def read_fixed_pool(corpus: Path, queries: Path, qrel_path: Path, pool: Path):
    judgments = _judgments(qrel_path)
    texts = {}
    for row in _json_rows(queries):
        qid = _id(row["_id"])
        if qid in judgments:
            _add(texts, qid, _text(row["text"], f"Query {qid}"), "BEIR query")
    ranks = {}
    for row in _json_rows(pool):
        qid = _id(row["qid"])
        ids = tuple(map(_id, row["pids"]))
        if len(ids) > TOP_K or qid in ids or len(ids) != len(row["scores"]):
            raise ValueError(f"Invalid fixed BEIR candidate list for {qid}")
        _add(ranks, qid, ids, "fixed BEIR pool QID")
    if texts.keys() != ranks.keys() or ranks.keys() != judgments.keys():
        raise ValueError("BEIR queries, pools and test Qrels disagree")
    documents = _corpus(_json_rows(corpus), allow_empty=True)
    return _check(Dataset({qid: Query(text, ranks[qid]) for qid, text in texts.items()},
                          documents, judgments))


def approved_datasets(archive_path, staging, destination, only):
    archive = json.loads(archive_path.read_text())
    for task in archive["tasks"]:
        name = task["dataset"]
        if task["benchmark"] != "BEIR" or (only and name not in only):
            continue
        if not task.get("sha256_verified") or task["status"] != "完成":
            continue
        files = task["manifest"]["files"]
        root = staging / task["oci_path"].split("/benchmark-data/", 1)[1]
        for relative in sorted(files):
            qrel_file = Path(relative)
            if qrel_file.name != "test.tsv" or qrel_file.parent.name != "qrels":
                continue
            dataset = qrel_file.parent.parent
            originals = tuple(map(str, (dataset / "corpus.jsonl", dataset / "queries.jsonl", qrel_file)))
            if any(path not in files for path in originals):
                raise ValueError(f"Missing approved BEIR sources for {name}/{dataset.name}")
            sources = {path: files[path] for path in originals}
            local_paths = {path: path if (root / path).is_file() else path.removeprefix("extracted/")
                           for path in originals}
            target = destination / name
            if dataset.name != name:
                target = target / dataset.name
            try:
                verify_sources(root, {local_paths[path]: files[path] for path in originals})
                first_stage = build(*(root / local_paths[item] for item in originals), target,
                                    {path: item["sha256"] for path, item in sources.items()})
            except (ValueError, OSError, sqlite3.Error) as exc:
                print(f"BEIR candidate build failed for {name}/{dataset.name}: {exc}", file=sys.stderr)
            else:
                print(json.dumps({"dataset": name, "subset": dataset.name, **first_stage}, ensure_ascii=False),
                      flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oci-manifest", type=Path, required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--dataset", action="append")
    options = parser.parse_args(argv)
    approved_datasets(options.oci_manifest, options.staging, options.processed, options.dataset)


if __name__ == "__main__":
    main()
