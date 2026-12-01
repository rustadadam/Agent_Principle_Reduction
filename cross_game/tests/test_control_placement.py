"""Control placement worked by hand on three points."""

import numpy as np
import pandas as pd
import pytest
from core.seed import generator
from cross_game.control_placement import (
    KILLED,
    SURVIVES,
    native_footprints,
    nearest_real_distance,
    placement_table,
    placement_verdict,
    real_pairwise_nearest,
    real_references,
    seed_bootstrap_interval,
    tidy_distances,
)

ONE = pd.Series({"retaliation": 1.0, "take_hurt": 1.0})
REAL = pd.DataFrame(
    {"retaliation": [0.0, 3.0, 0.0], "take_hurt": [0.0, 4.0, 4.0]}, index=[10, 11, 12]
)


def _controls(points: dict[str, tuple[float, float]]) -> pd.DataFrame:
    return pd.DataFrame(points, index=["retaliation", "take_hurt"]).T


def test_real_nearest_neighbours() -> None:
    # Pairs are 5, 4, 3 apart, so the nearest others are 4, 3, 3.
    nearest = real_pairwise_nearest(REAL, ONE)
    assert nearest["distance"].tolist() == [4.0, 3.0, 3.0]


def test_control_nearest_real_distance_is_kept_however_far() -> None:
    controls = _controls({"close": (0.0, 2.0), "far": (10.0, 4.0)})
    nearest = nearest_real_distance(controls, REAL, ONE)
    assert nearest["distance"].tolist() == pytest.approx([2.0, 7.0])
    assert nearest["nearest_genome"].tolist() == [10, 11]


def test_verdict_reads_the_75th_percentile_of_real_neighbours() -> None:
    # Real nearest distances 3, 3, 4 give a 25th, median and 75th percentile of 3, 3 and 3.5.
    real_nearest = real_pairwise_nearest(REAL, ONE)
    controls = _controls({"close": (0.0, 2.0), "far": (10.0, 4.0)})
    table = placement_table(nearest_real_distance(controls, REAL, ONE), real_nearest)
    assert table["real_q75"].iloc[0] == pytest.approx(3.5)
    assert table["as_close"].tolist() == [True, False]
    assert placement_verdict(table) == KILLED
    assert placement_verdict(table[table["agent"] == "far"]) == SURVIVES


def test_tidy_frame_names_the_groups() -> None:
    real_nearest = real_pairwise_nearest(REAL, ONE)
    controls = _controls({"always-defect": (10.0, 4.0)})
    table = placement_table(nearest_real_distance(controls, REAL, ONE), real_nearest)
    tidy = tidy_distances(table, real_nearest)
    assert list(tidy.columns) == ["group", "distance", "agent"]
    assert tidy["group"].tolist() == ["real_real"] * 3 + ["always_defect"]


def test_a_control_named_like_a_genome_is_refused() -> None:
    with pytest.raises(ValueError, match="collide"):
        nearest_real_distance(_controls({10: (0.0, 0.0)}), REAL, ONE)


def test_native_footprint_means_over_games_and_the_chosen_rounds() -> None:
    labels = ["r00.retaliation", "r00.hurt_share", "r01.retaliation", "r01.hurt_share",
              "r02.retaliation", "r02.hurt_share"]
    # One control, two games; round 0 and 2 are cut, so only round 1 counts.
    values = np.array([[[0.9, 0.9, 0.2, 0.4, 0.9, 0.9], [0.9, 0.9, 0.4, 0.6, 0.9, 0.9]]])
    footprint = native_footprints(values, labels, ["always_hurt"], range(1, 2))
    assert footprint.loc["always_hurt", "retaliation"] == pytest.approx(0.3)
    assert footprint.loc["always_hurt", "take_hurt"] == pytest.approx(0.5)


def test_duplicate_genomes_are_at_distance_zero() -> None:
    twins = pd.DataFrame({"retaliation": [1.0, 1.0, 5.0], "take_hurt": [2.0, 2.0, 5.0]})
    assert real_pairwise_nearest(twins, ONE)["distance"].iloc[:2].tolist() == [0.0, 0.0]


def test_pairwise_and_centroid_references() -> None:
    square = pd.DataFrame({"retaliation": [0.0, 2.0, 0.0, 2.0], "take_hurt": [0.0, 0.0, 2.0, 2.0]})
    references = real_references(square, ONE)
    # Four sides of 2 and two diagonals of 2 root 2; every corner is root 2 from the centre.
    assert references["pair_median"] == pytest.approx(2.0)
    assert references["pair_max"] == pytest.approx(2 * np.sqrt(2))
    assert references["centroid_max"] == pytest.approx(np.sqrt(2))


def test_seed_bootstrap_of_games_that_agree_is_a_point() -> None:
    games = pd.DataFrame({"retaliation": [0.0, 0.0, 0.0, 0.0], "take_hurt": [2.0] * 4})
    interval = seed_bootstrap_interval(
        games, np.array([1, 1, 2, 2]), REAL, 20, generator(0), ONE
    )
    assert interval == pytest.approx((2.0, 2.0))
