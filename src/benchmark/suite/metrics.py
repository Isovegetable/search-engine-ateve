"""Score fixed-candidate tasks using their release-specific metric definitions."""
from itertools import groupby
from math import fsum, log2

from .data import Dataset, FLAG_RELEASE

CUTOFF = 10
MAP_CUTOFF = 1000


def _dcg(grades):
    return fsum(grade / log2(index + 2) for index, grade in enumerate(grades) if grade > 0)


def _average_precision(grades, relevant_total):
    found = 0
    contributions = []
    for rank, grade in enumerate(grades, 1):
        if grade > 0:
            found += 1
            contributions.append(found / rank)
    return fsum(contributions) / relevant_total if relevant_total else 0.0


def _legacy_ap(ranked, qrels):
    # scikit-learn average_precision_score integrates at distinct score thresholds.
    found = seen = 0
    contributions = []
    for _, block in groupby(ranked, key=lambda row: row[1]):
        labels = [qrels.get(pid, 0) > 0 for pid, _ in block]
        hits = sum(labels)
        found += hits
        seen += len(labels)
        contributions.append(hits * found / seen)
    return fsum(contributions) / found if found else 0.0


def _query_metrics(ranked, qrels, legacy=False):
    grades = [qrels.get(pid, 0) for pid, _ in ranked]
    relevant = sum(grade > 0 for grade in qrels.values())
    first = next((i for i, grade in enumerate(grades[:CUTOFF], 1) if grade > 0), None)
    ideal = sorted(qrels.values(), reverse=True)
    dcg10 = _dcg(ideal[:CUTOFF])
    dcg5 = _dcg(ideal[:5])
    hits = sum(grade > 0 for grade in grades[:CUTOFF])
    return {
        "ndcg@10": _dcg(grades[:CUTOFF]) / dcg10 if dcg10 else 0.0,
        "ndcg@5": _dcg(grades[:5]) / dcg5 if dcg5 else 0.0,
        "mrr@10": 1 / first if first else 0.0,
        "map": _legacy_ap(ranked, qrels) if legacy else _average_precision(grades, relevant),
        "map@1000": _average_precision(grades[:MAP_CUTOFF], relevant),
        "recall@10": hits / relevant if relevant else 0.0,
        "precision@10": hits / CUTOFF,
    }


def _average(per_query: dict) -> dict:
    first = next(iter(per_query.values()))
    return {metric: fsum(row[metric] for row in per_query.values()) / len(per_query)
            for metric in first}


def _pmrr(data: Dataset, rankings: dict) -> tuple[float, int]:
    per_query = []
    for original, changed in data.groups.values():
        changed_labels = data.qrels[changed]
        downgraded = {pid for pid, score in data.qrels[original].items()
                      if score > 0 and changed_labels.get(pid) == 0}
        if not downgraded:
            continue
        old_ranks = {pid: rank for rank, (pid, _) in enumerate(rankings[original], 1)}
        new_ranks = {pid: rank for rank, (pid, _) in enumerate(rankings[changed], 1)}
        scores = []
        for pid in sorted(downgraded):
            old = old_ranks.get(pid, len(old_ranks) + 1)
            new = new_ranks.get(pid, len(new_ranks) + 1)
            scores.append((new - old) / max(old, new))
        per_query.append(fsum(scores) / len(scores))
    if not per_query:
        raise ValueError("FollowIR has no judged changes from relevant to irrelevant")
    return fsum(per_query) / len(per_query), len(per_query)


def evaluate(data: Dataset, rankings: dict, task: dict) -> dict:
    if rankings.keys() != data.queries.keys():
        raise ValueError("Predictions must cover every official query")
    legacy = task["format"] == FLAG_RELEASE
    per_query = {qid: _query_metrics(rankings[qid], qrels, legacy)
                 for qid, qrels in data.qrels.items() if qid not in data.excluded_qids}
    if not per_query:
        raise ValueError("No judged queries can be evaluated")
    aggregate = _average(per_query)
    output = {"aggregate": aggregate, "per_query": per_query,
              "primary_metric": task["primary_metric"]}
    if data.groups:
        pmrr, evaluated = _pmrr(data, rankings)
        aggregate["p-mrr"] = pmrr
        output["p_mrr_judged_queries"] = evaluated
        output["instruction_variants"] = {
            variant: _average({qid: row for qid, row in per_query.items() if qid.endswith(f"-{variant}")})
            for variant in ("og", "changed")
        }
    return output
