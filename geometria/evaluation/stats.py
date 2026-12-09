"""Paired statistics helpers (tested)."""
from __future__ import annotations

import math


def mcnemar_counts(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts (binomial, p = 0.5)."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
