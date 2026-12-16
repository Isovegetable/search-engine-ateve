"""Pure ranking primitives. Callers retain dataset-specific gain policies."""
from math import fsum, log2


def dcg(gains, *, positive_only=False):
    return fsum(gain / log2(rank + 1) for rank, gain in enumerate(gains, 1)
                if not positive_only or gain > 0)


def ranking_key(score: float, original_rank: int) -> tuple[float, int]:
    """Higher scores rank first. Preserve candidate order within score ties."""
    return -score, original_rank
