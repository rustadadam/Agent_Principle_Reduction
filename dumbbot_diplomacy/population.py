"""The genomes the ladder is played on, and the reduction of one: pure, no I/O.

A genome is a θ vector over `KNOBS`. The population is a Latin hypercube in θ inside a box around
the default. A ladder step holds one more knob at its default; the order is an input, never chosen
here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from core.seed import generator
from reduction.fidelity import ladder, reduce_genome

from dumbbot_diplomacy.knobs import KNOBS, PLAY_ALTERNATIVE_BAND, defaults, knob_names, to_theta

HALF_WIDTH_LOG = 0.5


@dataclass(frozen=True)
class Prior:
    """A box in θ: genomes are drawn between `low` and `high` on every coordinate."""

    low: np.ndarray
    high: np.ndarray

    def __post_init__(self) -> None:
        if self.low.shape != self.high.shape or self.low.ndim != 1:
            raise ValueError(
                f"low and high must be equal vectors: {self.low.shape}, {self.high.shape}")
        if not np.all(self.low < self.high):
            raise ValueError("every low must be below its high")


def default_prior(half_width: float = HALF_WIDTH_LOG) -> Prior:
    """±`half_width` log units around each weight's default; `play_alternative` in its band."""
    centre = to_theta(defaults())
    low, high = centre - half_width, centre + half_width
    band = to_theta({**defaults(), "dumbbot_play_alternative": PLAY_ALTERNATIVE_BAND[0]})
    band_high = to_theta({**defaults(), "dumbbot_play_alternative": PLAY_ALTERNATIVE_BAND[1]})
    play = knob_names().index("dumbbot_play_alternative")
    low[play], high[play] = band[play], band_high[play]
    return Prior(low=low, high=high)


def design(size: int, seed: int, prior: Prior) -> np.ndarray:
    """`size` genomes in θ, one per stratum of every coordinate, inside the prior."""
    if size <= 0:
        raise ValueError(f"size must be positive: {size}")
    if prior.low.size != len(KNOBS):
        raise ValueError(f"the prior covers {prior.low.size} coordinates, not {len(KNOBS)}")
    rng = generator(seed)
    unit = np.empty((size, len(KNOBS)))
    for column in range(len(KNOBS)):
        unit[:, column] = (rng.permutation(size) + rng.random(size)) / size
    theta = prior.low + unit * (prior.high - prior.low)
    if np.any(theta < prior.low) or np.any(theta > prior.high):
        raise ValueError("a sampled genome fell outside the prior")
    return theta


def ladder_constants(
    order: Sequence[str], centre: Mapping[str, float]
) -> list[dict[str, float]]:
    """Cumulative constants per step: step k holds the first k+1 knobs of `order` at `centre`."""
    if sorted(order) != sorted(centre):
        raise ValueError(f"order must name each knob once: {list(order)} vs {sorted(centre)}")
    return ladder(list(order), centre)


def reduced_theta(
    theta: np.ndarray, constants: Mapping[str, float], names: Sequence[str] | None = None
) -> np.ndarray:
    """A copy of one genome's θ with the held knobs set to their constants."""
    names = list(names) if names is not None else knob_names()
    reduced = reduce_genome(dict(zip(names, theta, strict=True)), constants)
    return np.array([reduced[name] for name in names], dtype=float)
