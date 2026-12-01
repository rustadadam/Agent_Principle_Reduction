"""The Mantel correlation of two genome-by-genome distance matrices, with its null and interval."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

MIN_GENOMES = 3
NULL_PERCENTILE = 95.0


class BootstrapCI(NamedTuple):
    """Percentile interval of r over genome resamples, and how many draws could not be scored."""

    low: float
    high: float
    dropped: int
    draws: int


def _aligned(principle: pd.DataFrame, performance: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Both matrices as arrays in the principle matrix's genome order; refuse any mismatch."""
    labels = set(principle.index)
    if principle.index.has_duplicates or performance.index.has_duplicates:
        raise ValueError("a genome label appears twice")
    if labels != set(performance.index) or labels != set(principle.columns):
        raise ValueError("the two matrices must cover the same genomes, rows and columns")
    if labels != set(performance.columns):
        raise ValueError("the two matrices must cover the same genomes, rows and columns")
    order = list(principle.index)
    arrays = tuple(
        matrix.loc[order, order].to_numpy(dtype=float) for matrix in (principle, performance)
    )
    for array in arrays:
        if not np.isfinite(array).all():
            raise ValueError("a distance matrix holds a NaN or infinite entry")
        if not np.allclose(array, array.T):
            raise ValueError("a distance matrix is not symmetric")
    return arrays


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    """Pearson r of two pair vectors; a constant one has no correlation."""
    if np.ptp(left) == 0 or np.ptp(right) == 0:
        raise ValueError("a matrix has the same distance for every pair, so r is undefined")
    return float(np.corrcoef(left, right)[0, 1])


def _upper_r(first: np.ndarray, second: np.ndarray) -> float:
    """Pearson r over the pairs above the diagonal."""
    rows, cols = np.triu_indices(len(first), k=1)
    return _correlation(first[rows, cols], second[rows, cols])


def _resampled_r(first: np.ndarray, second: np.ndarray, drawn: np.ndarray) -> float:
    """r over the pairs of a with-replacement draw, leaving out pairs between copies of a genome."""
    rows, cols = np.triu_indices(len(drawn), k=1)
    left, right = drawn[rows], drawn[cols]
    apart = left != right
    left, right = left[apart], right[apart]
    return _correlation(first[left, right], second[left, right])


def mantel_r(principle: pd.DataFrame, performance: pd.DataFrame) -> float:
    """Pearson correlation over the upper triangles, one value per genome pair."""
    return _upper_r(*_aligned(principle, performance))


def scrambled_null(
    principle: pd.DataFrame, performance: pd.DataFrame, draws: int, rng: np.random.Generator
) -> np.ndarray:
    """r after each random re-linking of footprints to performances (rows and columns together)."""
    first, second = _aligned(principle, performance)
    _upper_r(first, second)  # raises now, not inside a draw, if either triangle is constant
    null = np.empty(draws)
    for draw in range(draws):
        order = rng.permutation(len(second))
        null[draw] = _upper_r(first, second[np.ix_(order, order)])
    return null


def genome_bootstrap_ci(
    principle: pd.DataFrame,
    performance: pd.DataFrame,
    draws: int,
    rng: np.random.Generator,
    level: float = 0.95,
) -> BootstrapCI:
    """Percentile interval of r over object bootstraps: genomes redrawn with replacement.

    A genome drawn twice stays twice, and the pair between its two copies is left out, because
    its zero distance on both sides would inflate r. A draw with fewer than 3 distinct genomes, or
    whose pairs are all equally distant on either side, cannot be scored and is counted in
    `dropped`.
    """
    first, second = _aligned(principle, performance)
    _upper_r(first, second)
    scores = []
    for _ in range(draws):
        drawn = rng.integers(0, len(first), size=len(first))
        if len(np.unique(drawn)) < MIN_GENOMES:
            continue
        try:
            scores.append(_resampled_r(first, second, drawn))
        except ValueError:
            continue
    if not scores:
        raise ValueError("no bootstrap draw could be scored")
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(scores, [tail, 100 - tail])
    return BootstrapCI(float(low), float(high), draws - len(scores), draws)


def difference_ci(interval: BootstrapCI, null: np.ndarray) -> tuple[float, float]:
    """The interval of (r minus the null mean), the mean taken as one fixed number.

    A link-permutation null is centred on about 0, so this is in practice the interval of r.
    """
    centre = float(np.mean(null))
    return interval.low - centre, interval.high - centre


def verdict(r: float, null: np.ndarray, ci_difference: tuple[float, float]) -> str:
    """`supported` if r > 0, r tops the null's 95th percentile and the difference CI is above 0."""
    above_null = r > float(np.percentile(null, NULL_PERCENTILE))
    return "supported" if r > 0 and above_null and ci_difference[0] > 0 else "undecided"
