"""How much of a genome's mean outcome is the genome and not luck, for a mean over k seeds."""

import numpy as np
from scipy.optimize import brentq


def mean_reliability(single: float, seeds: int) -> float:
    """Reliability of a mean over `seeds` seeds, given one seed's: k r / (1 + (k - 1) r)."""
    return seeds * single / (1 + (seeds - 1) * single)


def single_seed_reliability(correlation: float, seeds_first: int, seeds_second: int) -> float:
    """One seed's reliability from the correlation of two genome-mean halves of k1 and k2 seeds.

    Parallel halves correlate at sqrt(rel(k1) rel(k2)); equal halves reduce to Spearman-Brown.
    A non-positive correlation gives 0 and a correlation of 1 or more gives 1.
    """
    if correlation <= 0:
        return 0.0
    if correlation >= 1:
        return 1.0

    def miss(single: float) -> float:
        both = mean_reliability(single, seeds_first) * mean_reliability(single, seeds_second)
        return float(np.sqrt(both)) - correlation

    return float(brentq(miss, 0.0, 1.0))
