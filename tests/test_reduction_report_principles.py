"""Population variance shares, principal angles and the performance comparison, by hand."""

import numpy as np
import pytest
from reduction.footprint import principal_angles
from reduction.report_principles import (
    Population,
    angle_table,
    behaviour_matrix,
    performance_row_count,
    performance_spread,
    performance_table,
    top_components,
    variance_share,
    variance_table,
)

# Two planted dimensions, already centred: dimension 0 holds 8 of the 10 units of variance.
PLANTED = np.array([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])


def test_planted_variance_shares_and_a_subspace_against_itself():
    top = top_components(PLANTED, 1)
    assert variance_share(PLANTED, top) == pytest.approx(0.8)
    assert variance_share(PLANTED, top_components(PLANTED, 2)) == pytest.approx(1.0)
    assert variance_share(PLANTED, np.array([[0.0], [1.0], [0.0]])) == pytest.approx(0.2)
    np.testing.assert_allclose(principal_angles(top, top), [1.0])


def test_behaviour_matrix_divides_by_the_medoid_se_then_centres_and_drops_the_target():
    labels = ["r00.give", "r19.relative_popularity", "r00.take"]
    targets = np.array([[2.0, 5.0, 4.0], [4.0, 7.0, 8.0], [6.0, 9.0, 12.0]])
    matrix, kept = behaviour_matrix(targets, labels, np.array([2.0, 1.0, 4.0]))
    assert kept == ["r00.give", "r00.take"]
    # give / 2 and take / 4 are both (1, 2, 3); centred they are (-1, 0, 1).
    np.testing.assert_allclose(matrix, [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])


def _population(popularity: np.ndarray) -> Population:
    return Population(PLANTED, ["a", "b", "c"], PLANTED[:, :2], popularity)


def test_a_footprint_equal_to_the_pcs_has_unit_cosines_and_the_pc_variance_share():
    populations = {"pool": _population(PLANTED[:, 0])}
    basis = top_components(PLANTED, 2)
    angles = angle_table(populations, basis, count=2)
    np.testing.assert_allclose(angles["cosine"], [1.0, 1.0])
    shares = variance_table(populations, basis, count=2).set_index("subspace")["share"]
    assert shares["F2"] == pytest.approx(shares["P2"])
    assert shares["F1"] == pytest.approx(0.8)


def test_performance_scores_carry_signal_only_along_their_direction():
    # Popularity is dimension 0, the quietest (SD 1 against 3 and 2): the footprint's first
    # direction recovers it, its second cannot, and the top-2 PCs (dimensions 1 and 2) miss it.
    rng = np.random.default_rng(0)
    behaviour = rng.normal(size=(300, 3)) * np.array([1.0, 3.0, 2.0])
    behaviour -= behaviour.mean(axis=0)
    population = Population(behaviour, ["a", "b", "c"], behaviour[:, :2], behaviour[:, 0])
    basis = np.eye(3)[:, :2]
    table = performance_table({"pool": population}, basis, count=2)
    ridge = table[table["model"] == "ridge"].set_index("predictors")["r2"]
    assert ridge["F2 scores"] > 0.999
    assert ridge["F1 alone"] > 0.999
    assert ridge["F2 alone"] < 0.05
    assert ridge["P2 scores"] < 0.1


def test_spread_over_seeds_is_mean_sd_min_max_and_the_gap_is_f_minus_p():
    rng = np.random.default_rng(1)
    behaviour = rng.normal(size=(200, 3)) * np.array([1.0, 3.0, 2.0])
    behaviour -= behaviour.mean(axis=0)
    population = Population(behaviour, ["a", "b", "c"], behaviour[:, :2], behaviour[:, 0])
    table = performance_spread({"pool": population}, np.eye(3)[:, :2], seeds=[0, 1], count=2)
    ridge = table[table["model"] == "ridge"].set_index("quantity")
    # F2 scores contain the signal exactly; the top-2 PCs do not, so the gap is about F2's R² (1).
    assert ridge.loc["F2 scores", "mean"] > 0.999
    assert ridge.loc["F - P gap", "mean"] > 0.9
    gap = ridge.loc["F - P gap"]
    assert gap["min"] <= gap["mean"] <= gap["max"]


def test_performance_row_count_counts_the_target_in_any_round():
    labels = ["r00.give", "r07.relative_popularity", "r19.relative_popularity"]
    assert performance_row_count(labels) == 2
