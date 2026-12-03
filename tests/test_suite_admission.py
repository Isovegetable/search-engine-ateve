from pathlib import Path
import io
import json

import pytest

from src.benchmark.suite.admission import task_records
from src.benchmark.suite.beir import build as build_beir, read_fixed_pool
from src.benchmark.suite.data import Dataset, Query, FLAG_RELEASE, _check, _corpus, sha256_file, verify_sources
from src.benchmark.suite.metrics import evaluate
from src.benchmark.suite.msmarco import _tsv


def test_native_judgments_and_unjudged_rank_are_preserved():
    data = Dataset({"1": Query("Original Query", ("a", "b", "c"))},
                   {"a": "unjudged", "b": "related", "c": "strong", "d": "outside pool"},
                   {"1": {"b": 1, "c": 3, "d": 3}})
    result = evaluate(_check(data), {"1": [("a", 9.0), ("b", 8.0), ("c", 7.0)]},
                      {"format": "mteb-fixed-candidates", "primary_metric": "map@1000"})
    assert result["aggregate"]["mrr@10"] == 0.5
    assert result["aggregate"]["map@1000"] == pytest.approx((1 / 2 + 2 / 3) / 3)


def test_flagembedding_primary_ap_uses_equal_score_threshold_groups():
    data = Dataset({"1": Query("q", ("a", "b", "c"))},
                   dict.fromkeys(("a", "b", "c"), "text"), {"1": {"a": 1, "b": 0, "c": 1}})
    ranking = [("a", 1.0), ("b", 1.0), ("c", 0.0)]
    result = evaluate(data, {"1": ranking}, {"format": FLAG_RELEASE, "primary_metric": "map"})
    assert result["aggregate"]["map"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert result["aggregate"]["map@1000"] == pytest.approx((1 + 2 / 3) / 2)


def test_followir_pairs_keep_instruction_variants_and_downgrade_rank_metric():
    original, changed = "1-og", "1-changed"
    data = Dataset({
        original: Query("q", ("a", "b"), "Original instruction"),
        changed: Query("q", ("a", "b"), "New instruction"),
    }, {"a": "doc A", "b": "doc B"},
        {original: {"a": 2, "b": 0}, changed: {"a": 0, "b": 2}},
        groups={"1": (original, changed)})
    result = evaluate(_check(data), {original: [("a", 1), ("b", 0)], changed: [("b", 1), ("a", 0)]},
                      {"format": "followir-original", "primary_metric": "p-mrr"})
    assert result["aggregate"]["p-mrr"] == 0.5
    assert set(result["instruction_variants"]) == {"og", "changed"}


def test_title_only_is_usable_and_blank_documents_are_rejected():
    assert _corpus([{"_id": "1", "title": " A title ", "text": ""}]) == {"1": " A title "}
    with pytest.raises(ValueError, match="neither a title nor a body"):
        _corpus([{"_id": "1", "title": "", "text": " "}])


def test_source_hash_mismatch_blocks_admission(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"raw")
    files = {"source": {"size": 3, "sha256": sha256_file(source)}}
    assert verify_sources(tmp_path, files) == [source]
    source.write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_sources(tmp_path, files)


def test_multilingual_catalog_does_not_mix_repeated_local_ids():
    paths = ["raw/README.md", "raw/en-queries/test-0.parquet", "raw/fr-queries/test-0.parquet",
             "raw/en-corpus/test-0.parquet", "raw/fr-corpus/test-0.parquet"]
    files = {path: {"size": 1, "sha256": "verified"} for path in paths}
    records = list(task_records({
        "benchmark": "MTEB Reranking", "dataset": "WikipediaRerankingMultilingual",
        "status": "完成", "manifest": {"files": files},
    }))
    assert [record["language"] for record in records] == ["en", "fr"]
    assert records[1]["split"] == "test"
    assert all(f"/{record['language']}-" in key or Path(key).suffix == ".md"
               for record in records for key in record["files"])


def test_beir_pool_keeps_official_test_queries_and_excludes_query_document_identity(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    queries = tmp_path / "queries.jsonl"
    qrels = tmp_path / "test.tsv"
    corpus.write_text("".join(json.dumps({"_id": pid, "text": text, "title": ""}) + "\n"
                              for pid, text in (("q", "fruit"), ("2", "fruit only"), ("3", "no match"))))
    queries.write_text('{"_id":"q","text":"fruit"}\n{"_id":"train","text":"unrelated"}\n')
    qrels.write_text("query-id\tcorpus-id\tscore\nq\t2\t2\nq\t3\t-1\n")
    target = tmp_path / "prepared"
    report = build_beir(corpus, queries, qrels, target, {})
    assert report["queries"] == 1 and report["candidate_rows"] == 2
    assert report["recall@100"] == 1.0
    dataset = read_fixed_pool(corpus, queries, qrels, target / "bm25-top100.jsonl")
    assert dataset.queries["q"].candidates == ("2", "3")
    assert dataset.qrels["q"]["3"] == -1


def test_msmarco_candidate_parser_preserves_final_passage_column():
    rows = list(_tsv(io.BytesIO(b"1\t37\tQuery\tends with a tab\tand trailing spaces  \r\n"), 4))
    assert rows == [["1", "37", "Query", "ends with a tab\tand trailing spaces  "]]
