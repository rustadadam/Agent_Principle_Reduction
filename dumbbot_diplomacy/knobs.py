"""DumbBot's knobs: readable names, kinds, defaults, and the transform steps are taken in.

Eleven scalar weights are free; `spring_strength_weight` is held as the overall scale (the weights
are scale-free, so one must be fixed) and the proximity lists, size formula and neutral rule are
held too. Pure data and maths; no I/O.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from arena.crossplay.dumbbot.constants import DEFAULT_WEIGHTS, DumbWeights

Kind = Literal["continuous", "banded"]


@dataclass(frozen=True)
class Knob:
    name: str
    kind: Kind  # continuous: positive weight, log; banded: probability in (0, 1), logit
    default: float
    field: str  # the `DumbWeights` field it sets


def knob(name: str, kind: Kind, field: str) -> Knob:
    return Knob(name=name, kind=kind, default=float(getattr(DEFAULT_WEIGHTS, field)), field=field)


KNOBS: tuple[Knob, ...] = (
    knob("dumbbot_spring_attack_weight", "continuous", "spring_proximity_attack_weight"),
    knob("dumbbot_fall_attack_weight", "continuous", "fall_proximity_attack_weight"),
    knob("dumbbot_spring_defense_weight", "continuous", "spring_proximity_defense_weight"),
    knob("dumbbot_fall_defense_weight", "continuous", "fall_proximity_defense_weight"),
    knob("dumbbot_fall_strength_weight", "continuous", "fall_strength_weight"),
    knob("dumbbot_spring_competition_weight", "continuous", "spring_competition_weight"),
    knob("dumbbot_fall_competition_weight", "continuous", "fall_competition_weight"),
    knob("dumbbot_build_defense_weight", "continuous", "build_defense_weight"),
    knob("dumbbot_remove_defense_weight", "continuous", "remove_defense_weight"),
    knob("dumbbot_alternative_diff_modifier", "continuous", "alternative_diff_modifier"),
    knob("dumbbot_play_alternative", "banded", "play_alternative"),
)

# The play_alternative band the population is drawn in.
PLAY_ALTERNATIVE_BAND = (0.2, 0.8)

# Not knobs: the scale, and the items held at today's values and reported.
FIXED: dict[str, object] = {
    "dumbbot_spring_strength_weight": DEFAULT_WEIGHTS.spring_strength_weight,
    "dumbbot_spring_proximity_weights": DEFAULT_WEIGHTS.spring_proximity_weights,
    "dumbbot_fall_proximity_weights": DEFAULT_WEIGHTS.fall_proximity_weights,
    "dumbbot_build_proximity_weights": DEFAULT_WEIGHTS.build_proximity_weights,
    "dumbbot_remove_proximity_weights": DEFAULT_WEIGHTS.remove_proximity_weights,
    "dumbbot_size_square_coefficient": DEFAULT_WEIGHTS.size_square_coefficient,
    "dumbbot_size_coefficient": DEFAULT_WEIGHTS.size_coefficient,
    "dumbbot_size_constant": DEFAULT_WEIGHTS.size_constant,
    "dumbbot_neutral": DEFAULT_WEIGHTS.neutral,
}


def knob_names() -> list[str]:
    return [item.name for item in KNOBS]


def defaults() -> dict[str, float]:
    return {item.name: item.default for item in KNOBS}


def to_theta(knob_values: Mapping[str, float]) -> np.ndarray:
    """Knob values to θ, in `KNOBS` order: log for a weight, logit for the probability."""
    theta = np.empty(len(KNOBS))
    for index, item in enumerate(KNOBS):
        value = float(knob_values[item.name])
        if item.kind == "banded":
            if not 0 < value < 1:
                raise ValueError(f"{item.name} must be in (0, 1) for the logit: {value!r}")
            theta[index] = np.log(value / (1 - value))
        else:
            if value <= 0:
                raise ValueError(f"{item.name} must be positive for the log: {value!r}")
            theta[index] = np.log(value)
    return theta


def from_theta(theta: np.ndarray) -> dict[str, float]:
    """The inverse of `to_theta`."""
    if theta.shape != (len(KNOBS),) or not np.all(np.isfinite(theta)):
        raise ValueError(f"theta must be {len(KNOBS)} finite numbers: {theta!r}")
    values = {}
    for item, coordinate in zip(KNOBS, theta, strict=True):
        if item.kind == "banded":
            values[item.name] = float(1 / (1 + np.exp(-coordinate)))
        else:
            values[item.name] = float(np.exp(coordinate))
    return values


def perturb(theta: np.ndarray, knob_index: int, step: float) -> np.ndarray:
    """θ with one knob moved by `step`; the input is not changed."""
    if not 0 <= knob_index < len(KNOBS):
        raise ValueError(f"knob_index {knob_index} outside 0..{len(KNOBS) - 1}")
    moved = np.array(theta, dtype=float)
    moved[knob_index] += step
    if not np.isfinite(moved[knob_index]):
        raise ValueError(f"step {step!r} leaves {KNOBS[knob_index].name} out of range")
    return moved


def weights_of(theta: np.ndarray) -> DumbWeights:
    """The `DumbWeights` at θ: the knobs set, every held item at today's value."""
    values = from_theta(theta)
    return DEFAULT_WEIGHTS._replace(**{item.field: values[item.name] for item in KNOBS})
