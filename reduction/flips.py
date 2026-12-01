"""Flip effects: what changing a switch or crossing a band does to the decision vector."""

from collections.abc import Sequence

import numpy as np
from hcab_jhg.genes import SWITCH_AT, GeneSpec, band_of

from reduction.stats import Measured, paired_difference

SWITCH_ON = 75
SWITCH_OFF = 25
TOP_COUNT = 5


def flip_values(spec: GeneSpec, value: int) -> list[int]:
    """Values to test: the other side of a switch, or the midpoint of every other band."""
    if spec.kind == "switch":
        return [SWITCH_ON] if value < SWITCH_AT else [SWITCH_OFF]
    if spec.kind != "banded":
        return []
    own = band_of(spec, value)
    return [round((low + high) / 2) for low, high in spec.bands if (low, high) != own]


def flip_effect(
    center_episodes: np.ndarray, flipped_episodes: np.ndarray, labels: Sequence[str]
) -> Measured:
    """Mean and SE of flipped minus center, paired by episode."""
    return paired_difference(flipped_episodes, center_episodes, labels)


def summarise_flip(effect: Measured) -> dict:
    """RMS of mean/se over coordinates with se > 0, and the labels of the largest |z|."""
    informative = effect.se > 0
    if not informative.any():
        return {"rms_z": 0.0, "top": []}
    z_scores = effect.mean[informative] / effect.se[informative]
    labels = [label for label, keep in zip(effect.labels, informative, strict=True) if keep]
    order = np.argsort(-np.abs(z_scores), kind="stable")[:TOP_COUNT]
    return {
        "rms_z": float(np.sqrt(np.mean(z_scores**2))),
        "top": [labels[index] for index in order],
    }
