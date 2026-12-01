"""Tests for the emulator design and the JAX MLP."""

import numpy as np
import pytest
from hcab_jhg.genes import by_name
from reduction.emulator import Emulator, design, fit, hold_parameters, jacobian, predict

ALPHA = by_name("alpha")
COALITION = by_name("coalitionTarget")
CENTER = {"alpha": 40, "coalitionTarget": 3}  # coalitionTarget sits in the band [1, 4]
SPECS = (ALPHA, COALITION)


def make_design(seed: int = 0) -> np.ndarray:
    return design(CENTER, SPECS, n_global=16, n_local=8, local_sd=5.0, seed=seed)


def test_design_is_integer_and_inside_bands():
    rows = make_design()
    assert np.issubdtype(rows.dtype, np.integer)
    assert rows.shape[1] == 2
    assert rows[:, 0].min() >= 0 and rows[:, 0].max() <= 100
    assert rows[:, 1].min() >= 1 and rows[:, 1].max() <= 4






def test_design_is_deterministic_and_seed_dependent():
    assert np.array_equal(make_design(3), make_design(3))
    assert not np.array_equal(make_design(3), make_design(4))






def smooth_data(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    theta = np.random.default_rng(seed).uniform(-2, 2, size=(n, 2))
    y = np.sin(theta[:, 0]) + theta[:, 1] ** 2
    return theta, y[:, None]


@pytest.fixture(scope="module")
def smooth_fit() -> tuple[Emulator, dict]:
    theta, y = smooth_data()
    return fit(
        theta, y, y.mean(axis=0), y.std(axis=0), hidden=32, steps=2000,
        learning_rate=1e-2, patience=2000, holdout=0.2, seed=0,
    )


def test_fit_recovers_a_smooth_function(smooth_fit):
    _, info = smooth_fit
    assert info["holdout_r2"].shape == (1,)
    assert info["holdout_r2"][0] > 0.95
    assert info["steps_run"] <= 2000


def test_jacobian_matches_central_finite_difference(smooth_fit):
    emulator, _ = smooth_fit
    point = np.array([[0.3, -0.7]])
    jac = jacobian(emulator, point[0])
    assert jac.shape == (1, 2)
    step = 1e-2
    for axis in range(2):
        shift = np.zeros(2)
        shift[axis] = step
        numeric = (predict(emulator, point + shift) - predict(emulator, point - shift)) / (2 * step)
        assert jac[0, axis] == pytest.approx(numeric[0, 0], abs=1e-4)












def test_holding_inputs_gives_the_same_network_with_fewer_inputs():
    rng = np.random.default_rng(0)
    sizes = [(3, 5), (5, 5), (5, 2)]
    weights = tuple(
        array
        for n_in, n_out in sizes
        for array in (rng.normal(size=(n_in, n_out)), rng.normal(size=n_out))
    )
    center = np.array([0.3, -1.2, 0.8])
    full = Emulator(weights, center, np.zeros(2), np.ones(2), ("p", "q"), ("a", "b", "c"))
    held = hold_parameters(full, ["b"])
    assert held.param_names == ("a", "c") and held.theta_center.shape == (2,)
    free = rng.normal(size=(6, 2))
    expected = predict(full, np.insert(free, 1, center[1], axis=1))
    np.testing.assert_allclose(predict(held, free), expected, atol=1e-5)  # jax is float32
    with pytest.raises(ValueError):
        hold_parameters(full, ["nope"])


def test_a_held_input_can_be_fixed_away_from_the_centre():
    rng = np.random.default_rng(1)
    sizes = [(3, 5), (5, 5), (5, 2)]
    weights = tuple(
        array
        for n_in, n_out in sizes
        for array in (rng.normal(size=(n_in, n_out)), rng.normal(size=n_out))
    )
    full = Emulator(weights, np.zeros(3), np.zeros(2), np.ones(2), ("p", "q"), ("a", "b", "c"))
    held = hold_parameters(full, ["a", "c"], {"c": 2.5})
    free = rng.normal(size=(5, 1))
    pinned = np.hstack([np.zeros((5, 1)), free, np.full((5, 1), 2.5)])
    np.testing.assert_allclose(predict(held, free), predict(full, pinned), atol=1e-5)
    with pytest.raises(ValueError):
        hold_parameters(full, ["a"], {"c": 1.0})
