"""Balanced layouts for testing position effects within a single query."""
from itertools import permutations
from random import Random


def partition(ids, lengths, rng):
    """Prefer triples for long snippets, otherwise prefer groups of four."""
    ids = list(ids)
    rng.shuffle(ids)
    n = len(ids)
    if n <= 2:
        return [ids]
    if max(lengths[i] for i in ids) > 8000:
        parts = [[] for _ in range((n + 2) // 3)]
        for i in sorted(ids, key=lambda j: -lengths[j]):
            slot = min((part for part in parts if len(part) < 3),
                       key=lambda part: sum(lengths[j] for j in part))
            slot.append(i)
        for part in parts:
            rng.shuffle(part)
        return parts
    triples = (-n) % 4
    if triples * 3 > n:  # Five candidates: a triple and a pair.
        return [ids[:3], ids[3:]]
    return ([ids[i:i + 3] for i in range(0, triples * 3, 3)] +
            [ids[i:i + 4] for i in range(triples * 3, n, 4)])


def balanced(groups, lengths, seed=121314):
    rng = Random(seed)
    for ids in groups.values():
        for part in partition(ids, lengths, rng):
            if len(part) == 4:
                for i in range(4):
                    yield [part[(k + i) % 4] for k in (0, 1, 3, 2)]
            else:
                for layout in permutations(part):
                    yield list(layout)
