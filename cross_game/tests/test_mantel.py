"""The Mantel statistic, its null and its bootstrap, worked by hand."""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from core.seed import generator
from cross_game.mantel import (
    difference_ci,
    genome_bootstrap_ci,
    mantel_r,
    scrambled_null,
    verdict,
)


def _matrix(pairs: dict[tuple[int, int], float], size: int) -> pd.DataFrame:
    values = np.zeros((size, size))
    for (row, col), value in pairs.items():
        values[row, col] = values[col, row] = value
    labels = [f"g{index}" for index in range(size)]
    return pd.DataFrame(values, index=labels, columns=labels)


def _random_matrix(size: int, seed: int) -> pd.DataFrame:
    points = generator(seed).normal(size=(size, 2))
    gaps = np.linalg.norm(points[:, None] - points[None], axis=2)
    labels = [f"g{index}" for index in range(size)]
    return pd.DataFrame(gaps, index=labels, columns=labels)


# Six pairs in the order (0,1) (0,2) (0,3) (1,2) (1,3) (2,3).
PRINCIPLE = _matrix({(0, 1): 1, (0, 2): 2, (0, 3): 3, (1, 2): 4, (1, 3): 5, (2, 3): 6}, 4)
PERFORMANCE = _matrix({(0, 1): 1, (0, 2): 3, (0, 3): 2, (1, 2): 5, (1, 3): 4, (2, 3): 6}, 4)


def test_mantel_r_by_hand() -> None:
    # x = 1..6 (mean 3.5, sum sq dev 17.5); y = 1,3,2,5,4,6 (mean 3.5, sum sq dev 17.5).
    # Deviation products: 6.25 + 0.75 + 0.75 + 0.75 + 0.75 + 6.25 = 15.5, so r = 15.5 / 17.5.
    assert mantel_r(PRINCIPLE, PERFORMANCE) == pytest.approx(15.5 / 17.5, abs=1e-9)


def test_identical_matrices_give_r_one() -> None:
    assert mantel_r(PRINCIPLE, PRINCIPLE) == pytest.approx(1.0, abs=1e-12)


def test_labels_are_aligned_not_positional() -> None:
    shuffled = PERFORMANCE.loc[["g2", "g0", "g3", "g1"], ["g2", "g0", "g3", "g1"]]
    assert mantel_r(PRINCIPLE, shuffled) == pytest.approx(15.5 / 17.5, abs=1e-9)


def test_constant_matrix_raises() -> None:
    flat = _matrix({(0, 1): 1, (0, 2): 1, (0, 3): 1, (1, 2): 1, (1, 3): 1, (2, 3): 1}, 4)
    with pytest.raises(ValueError):
        mantel_r(PRINCIPLE, flat)


def test_null_permutes_rows_and_columns_together() -> None:
    # With four genomes there are 24 relabellings; every null r must be one of the values from
    # relabelling a whole matrix, and the unpermuted r must be among them.
    null = scrambled_null(PRINCIPLE, PERFORMANCE, 400, generator(0))
    possible = set()
    for order in permutations(range(4)):
        relabelled = PERFORMANCE.to_numpy()[np.ix_(order, order)]
        labels = PERFORMANCE.index
        possible.add(round(mantel_r(PRINCIPLE, pd.DataFrame(relabelled, labels, labels)), 9))
    assert {round(value, 9) for value in null} <= possible
    assert round(15.5 / 17.5, 9) in {round(value, 9) for value in null}


def test_planted_relationship_beats_the_null() -> None:
    base = _random_matrix(30, seed=1)
    noise = _random_matrix(30, seed=2)
    related = base + 2.0 * noise  # a moderate effect, r about 0.5
    null = scrambled_null(base, related, 500, generator(3))
    assert 0.2 < mantel_r(base, related) < 0.8
    assert mantel_r(base, related) > np.percentile(null, 99)


def test_independent_matrices_are_null_consistent() -> None:
    first, second = _random_matrix(30, seed=4), _random_matrix(30, seed=5)
    null = scrambled_null(first, second, 500, generator(6))
    assert abs(null.mean()) < 0.05
    assert np.percentile(null, 2.5) < mantel_r(first, second) < np.percentile(null, 97.5)


def test_null_and_bootstrap_are_reproducible_and_leave_inputs_alone() -> None:
    first, second = _random_matrix(20, seed=7), _random_matrix(20, seed=8)
    before = first.copy()
    assert np.array_equal(
        scrambled_null(first, second, 50, generator(9)),
        scrambled_null(first, second, 50, generator(9)),
    )
    assert genome_bootstrap_ci(first, second, 50, generator(9)) == genome_bootstrap_ci(
        first, second, 50, generator(9)
    )
    assert first.equals(before)


def test_bootstrap_leaves_out_pairs_between_copies_of_a_genome() -> None:
    # Unrelated matrices: a copy-with-copy pair would add a (0, 0) point to both and lift r by
    # about 0.12 here, so the interval's middle must stay at the observed r.
    first, second = _random_matrix(30, seed=4), _random_matrix(30, seed=5)
    interval = genome_bootstrap_ci(first, second, 300, generator(1))
    assert (interval.low + interval.high) / 2 == pytest.approx(mantel_r(first, second), abs=0.04)


def _related_pair(size: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = generator(seed)
    points = rng.normal(size=(size, 2))
    outcome = points[:, 0] + rng.normal(size=size)
    labels = [f"g{index}" for index in range(size)]
    first = np.linalg.norm(points[:, None] - points[None], axis=2)
    second = np.abs(outcome[:, None] - outcome[None])
    return pd.DataFrame(first, labels, labels), pd.DataFrame(second, labels, labels)


def test_bootstrap_spread_matches_the_sampling_spread() -> None:
    # Drawing the 200 genomes afresh 200 times gives the true SD of r; keeping each drawn genome
    # once would shrink the bootstrap SD to about 0.75 of it (this one gives about 0.89).
    true_sd = np.std([mantel_r(*_related_pair(200, seed)) for seed in range(200)])
    widths = []
    for seed in range(10):
        interval = genome_bootstrap_ci(*_related_pair(200, 1000 + seed), 200, generator(seed))
        widths.append((interval.high - interval.low) / (2 * 1.96))
    assert np.mean(widths) / true_sd == pytest.approx(1.0, abs=0.15)


def test_non_finite_or_asymmetric_matrices_raise() -> None:
    broken = PERFORMANCE.copy()
    broken.iloc[0, 1] = broken.iloc[1, 0] = np.nan
    with pytest.raises(ValueError):
        mantel_r(PRINCIPLE, broken)
    lopsided = PERFORMANCE.copy()
    lopsided.iloc[0, 1] = 9.0
    with pytest.raises(ValueError):
        mantel_r(PRINCIPLE, lopsided)


def test_bootstrap_counts_draws_it_cannot_score() -> None:
    # Four genomes: a draw often has fewer than 3 distinct genomes, and those are counted.
    interval = genome_bootstrap_ci(PRINCIPLE, PERFORMANCE, 300, generator(12))
    assert 0 < interval.dropped < interval.draws == 300


def test_verdict_is_undecided_at_the_null_95th_percentile() -> None:
    null = np.arange(101, dtype=float)  # 95th percentile is exactly 95
    assert verdict(95.0, null, (1.0, 2.0)) == "undecided"
    assert verdict(95.5, null, (1.0, 2.0)) == "supported"
    assert verdict(95.5, null, (-0.5, 2.0)) == "undecided"
    assert verdict(95.5, null - 100.0, (1.0, 2.0)) == "supported"
    assert verdict(-0.5, null - 100.0, (1.0, 2.0)) == "undecided"  # not positive


def test_difference_ci_subtracts_the_null_mean() -> None:
    interval = genome_bootstrap_ci(PRINCIPLE, PERFORMANCE, 20, generator(0))
    low, high = difference_ci(interval, np.array([0.1, 0.3]))
    assert low == pytest.approx(interval.low - 0.2)
    assert high == pytest.approx(interval.high - 0.2)
