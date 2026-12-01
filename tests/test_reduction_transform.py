"""Tests for the gene <-> theta transform."""

import numpy as np
import pytest
from reduction.transform import (
    dgenes_dtheta,
    gene_to_theta_jacobian,
    round_genes,
    to_genes,
    to_theta,
)


@pytest.mark.parametrize("gene", [0, 1, 50, 99, 100])
def test_round_trip(gene):
    genes = np.array([gene], dtype=float)
    assert to_genes(to_theta(genes))[0] == pytest.approx(gene, abs=1e-9)


def test_endpoints_are_finite():
    theta = to_theta(np.array([0.0, 100.0]))
    expected = np.log(100.5 / 0.5)
    assert np.all(np.isfinite(theta))
    assert theta[1] == pytest.approx(expected)
    assert theta[0] == pytest.approx(-expected)


def test_dgenes_dtheta_at_50_by_hand():
    u = 50.5 / 101
    assert dgenes_dtheta(np.array([50.0]))[0] == pytest.approx(101 * u * (1 - u))
    assert u == 0.5
    assert dgenes_dtheta(np.array([50.0]))[0] == pytest.approx(25.25)


def test_dgenes_dtheta_matches_finite_difference():
    genes = np.array([0.0, 7.0, 50.0, 93.0, 100.0])
    theta = to_theta(genes)
    step = 1e-6
    numeric = (to_genes(theta + step) - to_genes(theta - step)) / (2 * step)
    assert dgenes_dtheta(genes) == pytest.approx(numeric, rel=1e-6)


def test_column_scaling_on_2x2():
    jac_genes = np.array([[1.0, 2.0], [3.0, 4.0]])
    genes = np.array([50.0, 100.0])
    scale = dgenes_dtheta(genes)
    jac_theta = gene_to_theta_jacobian(jac_genes, genes)
    expected = np.array([[1.0 * scale[0], 2.0 * scale[1]], [3.0 * scale[0], 4.0 * scale[1]]])
    assert jac_theta == pytest.approx(expected)


def test_round_genes_clips_and_returns_ints():
    rounded = round_genes(np.array([-3.2, 0.4, 49.6, 100.4, 120.0]))
    assert rounded.dtype.kind == "i"
    assert rounded.tolist() == [0, 0, 50, 100, 100]


def test_inputs_not_mutated():
    genes = np.array([0.0, 50.0, 100.0])
    jac = np.ones((2, 3))
    genes_before, jac_before = genes.copy(), jac.copy()
    theta = to_theta(genes)
    theta_before = theta.copy()
    to_genes(theta)
    round_genes(genes)
    dgenes_dtheta(genes)
    gene_to_theta_jacobian(jac, genes)
    assert np.array_equal(genes, genes_before)
    assert np.array_equal(jac, jac_before)
    assert np.array_equal(theta, theta_before)
