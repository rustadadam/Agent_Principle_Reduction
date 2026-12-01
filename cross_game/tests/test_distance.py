"""The distance matrices the Mantel comparison reads, worked by hand."""

import numpy as np
import pandas as pd
import pytest
from cross_game.distance import performance_distance, principle_distance

UNIT = pd.Series({"keep": 1.0, "retaliation": 1.0})


def test_principle_distance_is_euclidean_with_a_zero_diagonal() -> None:
    # (0,0), (3,4), (0,4): 3-4-5 triangle, so the pairs are 5, 4 and 3.
    footprints = pd.DataFrame(
        {"keep": [0.0, 3.0, 0.0], "retaliation": [0.0, 4.0, 4.0]}, index=["a", "b", "c"]
    )
    matrix = principle_distance(footprints, scale=UNIT)
    assert matrix.loc["a", "b"] == pytest.approx(5.0)
    assert matrix.loc["a", "c"] == pytest.approx(4.0)
    assert matrix.loc["b", "c"] == pytest.approx(3.0)
    assert np.allclose(np.diag(matrix), 0.0)
    assert np.allclose(matrix, matrix.T)


def test_principle_distance_divides_each_feature_by_its_scale() -> None:
    footprints = pd.DataFrame({"keep": [0.0, 6.0], "retaliation": [0.0, 4.0]}, index=["a", "b"])
    matrix = principle_distance(footprints, scale=pd.Series({"keep": 2.0, "retaliation": 4.0}))
    assert matrix.loc["a", "b"] == pytest.approx(np.sqrt(9 + 1))


def test_principle_distance_raises_on_a_missing_feature_or_zero_sd() -> None:
    footprints = pd.DataFrame({"keep": [0.0, 3.0]}, index=["a", "b"])
    with pytest.raises(ValueError):
        principle_distance(footprints, scale=UNIT)
    with pytest.raises(ValueError):
        principle_distance(pd.DataFrame({"keep": [1.0, 1.0]}, index=["a", "b"]))


def test_performance_distance_gaps_the_per_genome_means() -> None:
    # Means: a 0.2, b 0.5, c 0.1.
    scores = pd.DataFrame(
        {"genome": ["a", "a", "b", "c"], "score": [0.1, 0.3, 0.5, 0.1]}
    )
    matrix = performance_distance(scores)
    assert matrix.loc["a", "b"] == pytest.approx(0.3)
    assert matrix.loc["b", "c"] == pytest.approx(0.4)
    assert matrix.loc["a", "c"] == pytest.approx(0.1)


def test_performance_distance_raises_on_a_missing_score() -> None:
    with pytest.raises(ValueError):
        performance_distance(pd.DataFrame({"genome": ["a", "b"], "score": [0.1, np.nan]}))
