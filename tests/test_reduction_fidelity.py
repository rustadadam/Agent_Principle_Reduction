"""The registered stop rule's numbers, worked by hand."""

import numpy as np
import pytest
from reduction.fidelity import ladder, reduced_step, step_verdict, within_fraction


def test_within_fraction_counts_coordinates_inside_two_paired_se() -> None:
    own = np.zeros((4, 3))
    differences = np.array([[1, 2, 0], [3, 2, 0], [1, 2, 0], [3, 2, 0]], dtype=float)
    # Column 0: mean 2, SE 0.577, z 3.46 (outside); column 1: SE 0 but moved (outside); column 2 in.
    assert within_fraction(own, own + differences) == pytest.approx(1 / 3)


def test_step_verdict_uses_the_median_against_ninety_percent() -> None:
    passing = step_verdict([0.95, 0.85, 0.92])
    assert passing["passes"] and passing["median"] == pytest.approx(0.92)
    assert passing["n_below"] == 1 and passing["n_genomes"] == 3
    assert not step_verdict([0.95, 0.85, 0.88])["passes"]


def test_reduced_step_is_the_last_pass_before_the_first_failure() -> None:
    assert reduced_step([True, True, False, True]) == 1
    assert reduced_step([False, True]) == -1
    assert reduced_step([True, True, True]) == 2


def test_ladder_is_cumulative_and_fixes_a_gene_once() -> None:
    medoid = {"a": 1, "b": 2, "c": 3}
    assert ladder(["a b", "c=100"], medoid) == [{"a": 1, "b": 2}, {"a": 1, "b": 2, "c": 100}]
    with pytest.raises(ValueError):
        ladder(["a", "a=5"], medoid)
