"""Compute trec_eval-equivalent metrics over finalized ranked PID lists."""

from math import fsum, log2

from ..trec_dl.protocol import BINARY_RELEVANCE, CUTOFF, METRICS, Pid, Qid, Qrels


def _dcg(grades) -> float:
    return fsum(grade / log2(rank + 1) for rank, grade in enumerate(grades, 1))


def evaluate(rankings: dict[Qid, list[Pid]], qrels: Qrels) -> dict:
    """Macro-average over judged queries. Unjudged passages keep their ranks."""
    if not qrels:
        raise ValueError("Cannot evaluate an empty set of judged queries")
    missing = qrels.keys() - rankings.keys()
    if missing:
        raise ValueError(f"Missing predictions for judged qids: {sorted(missing)}")
    per_query = {}
    for qid, judgments in qrels.items():
        pids = rankings[qid]
        if not pids or len(set(pids)) != len(pids):
            raise ValueError(f"Empty or duplicate ranking for qid {qid}")
        grades = [judgments.get(pid, 0) for pid in pids]
        ideal = _dcg(sorted(judgments.values(), reverse=True)[:CUTOFF])
        relevant_ranks = [rank for rank, grade in enumerate(grades, 1)
                          if grade >= BINARY_RELEVANCE]
        relevant_total = sum(grade >= BINARY_RELEVANCE for grade in judgments.values())
        rr = 1 / relevant_ranks[0] if relevant_ranks and relevant_ranks[0] <= CUTOFF else 0.0
        ap = fsum(hit / rank for hit, rank in enumerate(relevant_ranks, 1))
        per_query[qid] = dict(zip(METRICS, (
            _dcg(grades[:CUTOFF]) / ideal if ideal else 0.0,
            rr,
            ap / relevant_total if relevant_total else 0.0,
        )))
    return {
        "judged_queries": len(per_query),
        "aggregate": {metric: fsum(row[metric] for row in per_query.values()) / len(per_query)
                      for metric in METRICS},
        "per_query": per_query,
    }
