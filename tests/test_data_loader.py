import gzip

import pytest

from src.benchmark.trec_dl import data_loader
from src.benchmark.trec_dl.data_loader import load_dataset
from src.benchmark.trec_dl.protocol import DatasetCounts, input_files


@pytest.fixture
def raw_files(tmp_path):
    for year in (2019, 2020):
        files = input_files(tmp_path, year)
        with gzip.open(files.queries, "wt", encoding="utf-8") as stream:
            stream.write("001\tOfficial Query\n002\tSecond query\n")
        with gzip.open(files.candidates, "wt", encoding="utf-8") as stream:
            stream.write("001\t0010\tofficial query\t  first passage  \n"
                         "002\t0010\tSecond query\t  first passage  \n"
                         "001\t11\tofficial query\tsecond passage\n")
        files.qrels.write_text("001 0 0010 1\n001 0 99 3\n")
    return tmp_path


@pytest.mark.parametrize("year", [2019, 2020])
def test_reads_all_rows_and_preserves_text_ids_and_labels(raw_files, year):
    files = input_files(raw_files, year)
    paths = (files.queries, files.candidates, files.qrels)
    before = [path.read_bytes() for path in paths]
    expected = DatasetCounts(2, 3, 1, 2)
    data = load_dataset(raw_files, year, expected=expected)
    assert data.year == year
    assert data.counts == expected
    assert data.queries["001"] == "Official Query"
    assert data.query_text_mismatches == ("001",)
    assert data.candidates["001"][0].passage == "  first passage  "
    assert [(row.pid, row.original_rank) for row in data.candidates["001"]] == [("0010", 1), ("11", 2)]
    assert len(data.candidates["002"]) == 1
    assert data.qrels == {"001": {"0010": 1, "99": 3}}
    assert [path.read_bytes() for path in paths] == before


def test_checks_counts_and_qrel_correspondence(raw_files):
    with pytest.raises(ValueError, match="expected DatasetCounts"):
        load_dataset(raw_files, 2019)
    input_files(raw_files, 2019).qrels.write_text("003 0 0010 2\n")
    with pytest.raises(ValueError, match="qrel qid 003"):
        load_dataset(raw_files, 2019, expected=DatasetCounts(2, 3, 1, 1))


def test_official_load_checks_hash_even_when_counts_match(raw_files, monkeypatch):
    monkeypatch.setitem(data_loader.OFFICIAL_COUNTS, 2019, DatasetCounts(2, 3, 1, 2))
    with pytest.raises(ValueError, match="SHA-256"):
        load_dataset(raw_files, 2019)


@pytest.mark.parametrize("extra,match", [
    ("001\t0010\tofficial query\tduplicate\n", "duplicate candidate"),
    ("003\t0010\twrong query\tunknown\n", "candidate qid 003"),
    ("001\t33\tofficial query\n", "expected 4 nonempty fields"),
])
def test_rejects_bad_candidate_rows(raw_files, extra, match):
    with gzip.open(input_files(raw_files, 2019).candidates, "at", encoding="utf-8") as stream:
        stream.write(extra)
    with pytest.raises(ValueError, match=match):
        load_dataset(raw_files, 2019, expected=DatasetCounts(2, 4, 1, 2))
