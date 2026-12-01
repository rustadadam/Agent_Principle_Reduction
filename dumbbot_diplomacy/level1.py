"""Level 1 for DumbBot: the probe design in θ, no I/O.

θ is already the natural coordinate (log for a weight, logit for the probability), so the stage 1
probe and Jacobian maths (`jacobian_genes`) run unchanged on float ends. Each knob is stepped
±`step` in θ.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from reduction.sensitivity import Probe, probe_values

from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.knobs import KNOBS, perturb
from dumbbot_diplomacy.measure import Episode, episode_list


def block_episodes(config: DumbBotDiplomacyConfig) -> list[list[Episode]]:
    """One episode list per seed block; the blocks use disjoint seeds."""
    return [
        episode_list(block * config.seeds_per_block, config.seeds_per_block, config.focal_seats)
        for block in range(config.seed_blocks)
    ]


def knob_probes(theta: np.ndarray, step: float) -> list[Probe]:
    """One probe per knob, in `KNOBS` order, from θ - step to θ + step."""
    probes = []
    for index, item in enumerate(KNOBS):
        low, high = perturb(theta, index, -step)[index], perturb(theta, index, step)[index]
        probes.append(Probe(item.name, float(low), float(high), float(theta[index])))
    return probes


def design_points(theta: np.ndarray, steps: Sequence[float]) -> list[np.ndarray]:
    """The default point, then each knob low and high at each step: 1 + 2 * knobs * steps."""
    points = [np.array(theta, dtype=float)]
    for step in steps:
        for index in range(len(KNOBS)):
            points += [perturb(theta, index, -step), perturb(theta, index, step)]
    return points


def probe_ends(theta: np.ndarray, probes: Sequence[Probe]) -> list[tuple[str, np.ndarray]]:
    """The distinct (knob, θ) points to play for `probes`: every end that is not the center."""
    index_of = {item.name: index for index, item in enumerate(KNOBS)}
    ends = []
    for name, value in probe_values(probes):
        moved = np.array(theta, dtype=float)
        moved[index_of[name]] = value
        ends.append((name, moved))
    return ends


def probe_means(
    probes: Sequence[Probe], ends: Sequence[tuple[str, np.ndarray]], means: np.ndarray
) -> dict[tuple[str, float], np.ndarray]:
    """`means[i]` (mean vector at `ends[i]`) keyed the way `jacobian_genes` looks it up."""
    keys = probe_values(probes)
    if len(keys) != len(ends) or len(means) != len(ends):
        raise ValueError("ends and means must line up with the probes' distinct ends")
    return dict(zip(keys, means, strict=True))
