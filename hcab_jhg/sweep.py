"""Pure summaries for the gene sweep: how far real hCAB moves when one gene does, in noise units."""

from collections.abc import Sequence

import numpy as np
from reduction.stats import paired_difference, z_scores

SE_MULTIPLE = 2.0


def move_summary(
    center_episodes: np.ndarray,
    moved_episodes: np.ndarray,
    labels: Sequence[str],
    level1_se: np.ndarray,
) -> dict:
    """Effect of moving one gene, from episodes paired by (seed, seat); both are (n, D).

    `distance` is the length of the move in Level 1's SE units, the unit the Fisher matrix uses;
    `noise_distance` is what the paired noise alone would add to it.
    """
    difference = paired_difference(moved_episodes, center_episodes, labels)
    weighted = difference.mean / level1_se
    z = z_scores(difference.mean, difference.se)
    return {
        "delta": difference.mean,
        "paired_se": difference.se,
        "z": z,
        "n_beyond_2se": int((np.abs(z) > SE_MULTIPLE).sum()),
        "distance": float(np.linalg.norm(weighted)),
        "noise_distance": float(np.linalg.norm(difference.se / level1_se)),
    }


def emulator_agreement(
    real_delta: np.ndarray, emulator_delta: np.ndarray, se: np.ndarray
) -> dict:
    """How well the emulator's move matches real hCAB's, both in `se` units.

    The cosine and size ratio are None when real hCAB did not move at all.
    """
    real, guess = real_delta / se, emulator_delta / se
    real_norm, guess_norm = float(np.linalg.norm(real)), float(np.linalg.norm(guess))
    moved = real_norm > 0 and guess_norm > 0
    return {
        "cosine": float(real @ guess / (real_norm * guess_norm)) if moved else None,
        "size_ratio": guess_norm / real_norm if real_norm > 0 else None,
        "residual_distance": float(np.linalg.norm(real - guess)),
    }
