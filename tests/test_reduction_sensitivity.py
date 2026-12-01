"""Tests for the measured Jacobian, Fisher matrix, eigen-analysis and G1 agreement."""

import numpy as np
import pytest
from hcab_jhg.genes import by_name
from reduction.sensitivity import (
    Probe,
    fisher,
    jacobian_genes,
    probes,
    spectrum,
    top_agreement,
)

ALPHA = by_name("alpha")
USAGE = by_name("fixedUsage")
MATRIX = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])


def linear(genes: np.ndarray) -> np.ndarray:
    return MATRIX @ genes


def measure(center: dict[str, int], found: list[Probe], function) -> tuple[np.ndarray, dict]:
    """Evaluate `function` on the center and on every probe end, one gene moved at a time."""
    names = list(center)

    def at(gene: str, value: int) -> np.ndarray:
        genes = np.array([value if name == gene else center[name] for name in names], dtype=float)
        return function(genes)

    means = {}
    for probe in found:
        means[(probe.gene, probe.low)] = at(probe.gene, probe.low)
        means[(probe.gene, probe.high)] = at(probe.gene, probe.high)
    return function(np.array([center[name] for name in names], dtype=float)), means


def test_jacobian_of_a_linear_map_is_its_matrix():
    center = {"alpha": 40, "fixedUsage": 60}
    found = probes(center, [ALPHA, USAGE], step=5, stepped_step=10)
    center_mean, means = measure(center, found, linear)
    jac = jacobian_genes(center_mean, means, found)
    np.testing.assert_allclose(jac, MATRIX)


def test_central_difference_of_a_square_at_ten_is_twenty():
    found = probes({"alpha": 10}, [ALPHA], step=5, stepped_step=10)
    assert found == [Probe("alpha", 5, 15, 10)]
    means = {("alpha", 5): np.array([25.0]), ("alpha", 15): np.array([225.0])}
    jac = jacobian_genes(np.array([100.0]), means, found)
    np.testing.assert_allclose(jac, [[20.0]])


















# J = [[1, 0], [0, 2], [1, 1]] with se (1, 2, 0.5): weights 1, 1/4, 4, so
# F00 = 1 + 4 = 5, F01 = 4, F11 = (1/4) * 4 + 4 = 5.
JAC = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
SE = np.array([1.0, 2.0, 0.5])


def test_fisher_matches_the_hand_computation():
    np.testing.assert_allclose(fisher(JAC, SE), [[5.0, 4.0], [4.0, 5.0]])


def test_fisher_refuses_a_zero_se():
    with pytest.raises(ValueError, match="se"):
        fisher(JAC, np.array([1.0, 0.0, 1.0]))




def test_spectrum_of_a_diagonal_matrix():
    values, vectors = spectrum(np.diag([3.0, 1.0]))
    np.testing.assert_allclose(values, [3.0, 1.0])
    np.testing.assert_allclose(vectors[:, 0], [1.0, 0.0])
    np.testing.assert_allclose(vectors[:, 1], [0.0, 1.0])






def test_top_agreement_of_a_matrix_with_itself_is_one():
    assert top_agreement(np.diag([3.0, 1.0]), np.diag([3.0, 1.0])) == pytest.approx(1.0)


def test_top_agreement_with_a_rotated_top_vector_is_zero():
    assert top_agreement(np.diag([3.0, 1.0]), np.diag([1.0, 3.0])) == pytest.approx(0.0, abs=1e-12)










def test_a_ratio_of_exactly_one_and_a_half_uses_the_top_vector():
    first = np.diag([1.5, 1.0, 0.1])
    second = np.diag([1.0, 1.5, 0.1])
    assert top_agreement(first, second) == pytest.approx(0.0, abs=1e-12)


