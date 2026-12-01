"""The Level 1 table's numbers and its noise/zero verdict, worked by hand."""

import numpy as np
import pytest
from dumbbot_diplomacy.analysis import feature_shares, level1_table
from reduction.sensitivity import fisher, spectrum


def test_feature_shares_split_the_direction_energy_by_feature() -> None:
    # Direction (1, 0): J v = (2, 1, 3); over se (1, 1, 3) the energies are 4, 1, 1.
    jac = np.array([[2.0, 0.0], [1.0, 5.0], [3.0, 0.0]])
    shares = feature_shares(jac, np.array([1.0, 1.0, 3.0]), ["a", "b", "a"], np.array([1.0, 0.0]))
    assert shares["a"] == pytest.approx(5 / 6)
    assert shares["b"] == pytest.approx(1 / 6)


def test_a_zero_direction_is_reported_zero_and_a_noisy_one_is_noise() -> None:
    # Pooled J = diag(3, 2, 0): eigenvalues 9, 4, 0. Knob b's block half-difference is 3, so its
    # floor is 9 and 4 is below it; knob c has no response at all.
    jac_a, jac_b = np.diag([3.0, 5.0, 0.0]), np.diag([3.0, -1.0, 0.0])
    se = np.ones(3)
    values, vectors = spectrum(fisher((jac_a + jac_b) / 2, se))
    arrays = {
        "steps": np.array([0.1]),
        "labels": np.array(["r00.x", "r00.y", "r00.z"]),
        "mask": np.ones(3, dtype=bool),
        "knobs": np.array(["a", "b", "c"]),
        "center_se": se,
        "eigenvalues_pooled_s0.1": values,
        "eigenvectors_pooled_s0.1": vectors,
        "jac_theta_b0_s0.1": jac_a,
        "jac_theta_b1_s0.1": jac_b,
    }
    table = level1_table({"arrays": arrays})
    assert list(table["status"]) == ["signal", "noise", "zero"]
    assert table.loc[2, "eigenvalue"] == pytest.approx(0.0, abs=1e-12)
    assert table.loc[0, "top_features"].startswith("x +1.00")
