from types import SimpleNamespace

import pytest

from src.benchmark.common.ranking import dcg
from src.benchmark.suite.scoring import rank_query


def test_gain_policy_keeps_positions():
    assert dcg([-1, 0, 2]) == 0
    assert dcg([-1, 0, 2], positive_only=True) == 1


def test_rank_query_preserves_ties_and_checks_coverage():
    query = SimpleNamespace(text="q", instruction=None, candidates=["a", "b"])
    rows = [{"index": i, "relevance_score": 1.0} for i in (1, 0)]
    adapter = SimpleNamespace(rerank=lambda text, docs: rows)
    assert [r["pid"] for r in rank_query(adapter, query, dict(a="A", b="B"))] == ["a", "b"]
    rows.pop()
    with pytest.raises(ValueError):
        rank_query(adapter, query, dict(a="A", b="B"))
