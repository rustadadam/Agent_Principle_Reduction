"""Episode statistics: mean and SE per coordinate, the drop mask, paired differences."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Measured:
    """Per-coordinate mean and standard error over `n` episodes."""

    mean: np.ndarray
    se: np.ndarray
    n: int
    labels: tuple[str, ...]


def _check_episodes(episodes: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    episodes = np.asarray(episodes, dtype=float)
    if episodes.ndim != 2:
        raise ValueError(f"episodes must be (n_episodes, D), got shape {episodes.shape}")
    if episodes.shape[0] < 2:
        raise ValueError("SE is undefined for fewer than 2 episodes")
    if episodes.shape[1] != len(labels):
        raise ValueError(f"{episodes.shape[1]} coordinates but {len(labels)} labels")
    return episodes


def summarise(episodes: np.ndarray, labels: Sequence[str]) -> Measured:
    """Mean and SE (std with ddof=1, over sqrt(n)) of (n_episodes, D) rows."""
    episodes = _check_episodes(episodes, labels)
    count = episodes.shape[0]
    se = episodes.std(axis=0, ddof=1) / np.sqrt(count)
    return Measured(mean=episodes.mean(axis=0), se=se, n=count, labels=tuple(labels))


def keep_mask(measured: Measured) -> np.ndarray:
    """True where the SE is positive; a zero-SE coordinate carries no information."""
    return measured.se > 0


def apply_mask(measured: Measured, mask: np.ndarray) -> Measured:
    """The coordinates where `mask` is true, as a new `Measured`."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != measured.mean.shape:
        raise ValueError(f"mask shape {mask.shape} does not match {measured.mean.shape}")
    labels = tuple(label for label, keep in zip(measured.labels, mask, strict=True) if keep)
    return Measured(mean=measured.mean[mask], se=measured.se[mask], n=measured.n, labels=labels)


def z_scores(delta: np.ndarray, se: np.ndarray) -> np.ndarray:
    """delta / SE; moved with no spread is infinite, did not move is 0."""
    delta = np.asarray(delta, dtype=float)
    se = np.asarray(se, dtype=float)
    z = np.zeros_like(delta)
    spread = se > 0
    z[spread] = delta[spread] / se[spread]
    z[~spread & (delta != 0)] = np.inf
    return z


def paired_difference(a: np.ndarray, b: np.ndarray, labels: Sequence[str]) -> Measured:
    """Mean and SE of the per-episode `a - b`; rows are paired by episode."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays differ in shape: {a.shape} vs {b.shape}")
    return summarise(a - b, labels)
