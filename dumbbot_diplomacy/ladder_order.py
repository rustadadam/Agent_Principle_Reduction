"""The fidelity ladder's order, from the Level 1 spectrum: least-loaded knob held first.

A knob's loading is the sum over the directions above the noise floor of eigenvalue times its
squared eigenvector entry: the Fisher diagonal restricted to the resolved signal subspace.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from reduction.report import NUMERIC_ZERO, noise_floor
from reduction.sensitivity import fisher, spectrum

from dumbbot_diplomacy.knobs import knob_names

TIE_DIGITS = 9


def knob_loadings(jac_a: np.ndarray, jac_b: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Each knob's loading, from the two seed blocks' θ Jacobians (pooled by their mean)."""
    pooled = (np.asarray(jac_a, dtype=float) + np.asarray(jac_b, dtype=float)) / 2.0
    values, vectors = spectrum(fisher(pooled, se))
    floor = noise_floor(jac_a, jac_b, se, vectors)
    resolved = values > np.maximum(floor, NUMERIC_ZERO * values.max())
    return (vectors[:, resolved] ** 2) @ values[resolved]


def tie_key(loadings: np.ndarray) -> np.ndarray:
    """Loadings with round-off removed, so equal knobs tie and the stable sort keeps their order.

    A loading at or below `NUMERIC_ZERO` of the largest is zero; the rest are rounded to
    `TIE_DIGITS` significant figures.
    """
    values = np.asarray(loadings, dtype=float)
    values = np.where(values <= NUMERIC_ZERO * values.max(), 0.0, values)
    with np.errstate(divide="ignore"):
        scale = 10.0 ** (TIE_DIGITS - 1 - np.floor(np.log10(np.where(values > 0, values, 1.0))))
    return np.where(values > 0, np.round(values * scale) / scale, 0.0)


def loading_order(
    jac_a: np.ndarray, jac_b: np.ndarray, se: np.ndarray, names: Sequence[str] | None = None
) -> tuple[str, ...]:
    """Knob names, least-loaded first; a tie keeps the order of `names`."""
    names = list(names) if names is not None else knob_names()
    loadings = knob_loadings(jac_a, jac_b, se)
    if loadings.shape != (len(names),):
        raise ValueError(f"{loadings.size} knobs in the Jacobian but {len(names)} names")
    ranked = sorted(range(len(names)), key=lambda index: tie_key(loadings)[index])
    return tuple(names[index] for index in ranked)


def load_loading_order(level1_path: Path | str) -> tuple[str, ...]:
    """The order from a Level 1 run's `level1.npz`, at its smallest step."""
    with np.load(level1_path) as data:
        step = float(data["steps"][0])
        return loading_order(
            data[f"jac_theta_b0_s{step}"],
            data[f"jac_theta_b1_s{step}"],
            data["center_se"],
            [str(name) for name in data["knobs"]],
        )
