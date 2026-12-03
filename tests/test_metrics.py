import os
import shutil
import subprocess

import pytest

from src.benchmark.common.metrics import evaluate


@pytest.fixture
def rankings_and_qrels():
    rankings = {
        "1": ["unjudged", "related", "relevant", "perfect"],
        "2": [f"u{i}" for i in range(10)] + ["late"],
        "3": ["nonrelevant"],
        "4": ["unjudged"],
        "5": ["unjudged_query"],
    }
    qrels = {
        "1": {"related": 1, "relevant": 2, "perfect": 3, "missing_ideal": 3},
        "2": {"late": 2, "missing_relevant": 3},
        "3": {"nonrelevant": 0},
        "4": {"never_found": 2},
    }
    return rankings, qrels


def test_threshold_cutoff_full_map_and_judged_denominator(rankings_and_qrels):
    results = evaluate(*rankings_and_qrels)
    assert results["judged_queries"] == 4
    assert set(results["per_query"]) == {"1", "2", "3", "4"}
    assert results["per_query"]["1"]["mrr@10"] == pytest.approx(1 / 3)
    assert results["per_query"]["1"]["map"] == pytest.approx((1 / 3 + 2 / 4) / 3)
    assert results["per_query"]["2"] == {"ndcg@10": 0.0, "mrr@10": 0.0, "map": 1 / 22}
    assert results["per_query"]["3"] == results["per_query"]["4"] == dict.fromkeys(
        ("ndcg@10", "mrr@10", "map"), 0.0
    )
    assert results["aggregate"]["mrr@10"] == pytest.approx(1 / 12)


def test_does_not_publish_missing_judged_query():
    with pytest.raises(ValueError, match="Missing predictions"):
        evaluate({}, {"1": {"pid": 3}})


def test_matches_nist_trec_eval(tmp_path, rankings_and_qrels):
    binary = os.environ.get("TREC_EVAL") or shutil.which("trec_eval")
    if not binary:
        pytest.skip("Use TREC_EVAL or put NIST trec_eval on PATH for the reference comparison")
    rankings, qrels = rankings_and_qrels
    qrels_path = tmp_path / "qrels"
    qrels_path.write_text("".join(f"{qid} 0 {pid} {grade}\n"
                                  for qid, entries in qrels.items() for pid, grade in entries.items()))

    def reference(cutoff, *measures):
        run = tmp_path / "run"
        # trec_eval sorts by score, so encode the finalized order with distinct scores.
        run.write_text("".join(
            f"{qid} Q0 {pid} {rank} {-rank} test\n"
            for qid, pids in rankings.items() for rank, pid in enumerate(pids[:cutoff], 1)
        ))
        command = [binary, "-q", "-c", "-l", "2"]
        for measure in measures:
            command.extend(["-m", measure])
        output = subprocess.check_output([*command, str(qrels_path), str(run)], text=True)
        return {(metric, qid): float(value)
                for metric, qid, value in map(str.split, output.splitlines())}

    official = reference(None, "ndcg_cut.10", "map") | reference(10, "recip_rank")
    measures = {"ndcg@10": "ndcg_cut_10", "map": "map", "mrr@10": "recip_rank"}
    actual = evaluate(rankings, qrels)
    for qid, row in (actual["per_query"] | {"all": actual["aggregate"]}).items():
        for metric, value in row.items():
            assert value == pytest.approx(official[measures[metric], qid], abs=0.000051)
