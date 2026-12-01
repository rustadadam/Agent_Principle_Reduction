"""DumbBot's knob transform: invertible, hand-checked, and one knob at a time."""

import numpy as np
import pytest
from dumbbot_diplomacy.knobs import KNOBS, defaults, from_theta, perturb, to_theta


def test_round_trip_recovers_the_defaults() -> None:
    back = from_theta(to_theta(defaults()))
    for name, value in defaults().items():
        assert back[name] == pytest.approx(value, rel=1e-12, abs=1e-12)


def test_theta_of_the_defaults_by_hand() -> None:
    values = defaults()
    theta = to_theta(values)
    index = [item.name for item in KNOBS].index
    assert theta[index("dumbbot_spring_attack_weight")] == pytest.approx(np.log(700))
    assert theta[index("dumbbot_play_alternative")] == 0.0


def test_play_alternative_at_a_bound_is_refused() -> None:
    for bad in (0.0, 1.0):
        values = {**defaults(), "dumbbot_play_alternative": bad}
        with pytest.raises(ValueError):
            to_theta(values)


def test_perturb_moves_one_coordinate_and_keeps_its_input() -> None:
    theta = to_theta(defaults())
    before = theta.copy()
    moved = perturb(theta, 3, 0.1)
    assert np.array_equal(theta, before)
    assert np.flatnonzero(moved != theta).tolist() == [3]
    assert moved[3] - theta[3] == pytest.approx(0.1)
