"""The footprint ignores parameterisation, and the comparison and style numbers are right."""

import numpy as np
from reduction.footprint import footprint, knob_effects, principal_angles


def test_footprint_does_not_depend_on_parameterisation() -> None:
    rng = np.random.default_rng(0)
    jac = rng.normal(size=(6, 3))
    reparameterise = np.array([[2.0, 0.5, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 0.5]])
    labels = [f"r00.f{row}" for row in range(6)]
    se = np.ones(6)
    cosines = principal_angles(
        footprint(jac, se, labels, 3), footprint(jac @ reparameterise, se, labels, 3)
    )
    assert np.all(cosines > 1 - 1e-9)


def test_principal_angles_of_identical_and_orthogonal_bases() -> None:
    basis = np.linalg.qr(np.random.default_rng(1).normal(size=(5, 2)))[0]
    np.testing.assert_allclose(principal_angles(basis, basis), [1.0, 1.0], atol=1e-12)
    first, second = np.eye(4)[:, :2], np.eye(4)[:, 2:]
    np.testing.assert_allclose(principal_angles(first, second), [0.0, 0.0], atol=1e-12)


def test_knob_effects_by_hand() -> None:
    jac = np.array([[3.0], [4.0], [1.0]])
    labels = ["r00.give", "r00.take", "r19.relative_popularity"]
    behaviour, performance = knob_effects(jac, np.ones(3), labels)
    np.testing.assert_allclose(behaviour, [5.0])
    np.testing.assert_allclose(performance, [1.0])
