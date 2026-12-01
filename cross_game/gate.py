"""The pilot's gate: how much of a genome's mean centre share is the genome and not luck. No I/O.

The seeds split into an even-ranked and an odd-ranked half (a seed's seven seats stay together),
exactly as stage 2's cross-fit does, and the ceiling is read from the genome means of the two
halves with stage 2's `reliability` functions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dumbbot_diplomacy.reliability import mean_reliability, single_seed_reliability

MIN_GENOMES = 3
SCORE = "centre_share"


def half_means(games: pd.DataFrame) -> tuple[pd.Series, pd.Series, int, int]:
    """Each genome's mean centre share over the even-ranked seeds and over the odd-ranked ones,
    and how many seeds each half holds. Failed games carry no share and are skipped."""
    seeds = np.sort(games["seed"].unique())
    if len(seeds) < 2:
        raise ValueError(f"a split half needs at least 2 seeds; got {len(seeds)}")
    first = games["seed"].isin(seeds[::2])
    means = [games[mask].groupby("genome")[SCORE].mean() for mask in (first, ~first)]
    return means[0], means[1], len(seeds[::2]), len(seeds[1::2])


def split_half_ceiling(games: pd.DataFrame, floor: float) -> dict:
    """The ceiling of centre share (the mean over the two halves' matched ceilings), the full-mean
    reliability, the split-half correlation, and whether the ceiling meets `floor`."""
    first, second, seeds_first, seeds_second = half_means(games)
    both = pd.concat([first, second], axis=1, join="inner").dropna()
    if len(both) < MIN_GENOMES:
        raise ValueError(f"the gate needs {MIN_GENOMES} genomes in both halves; got {len(both)}")
    correlation = float(np.corrcoef(both.iloc[:, 0], both.iloc[:, 1])[0, 1])
    if not np.isfinite(correlation):
        raise ValueError("a half's genome means do not vary, so the split-half r is undefined")
    single = single_seed_reliability(correlation, seeds_first, seeds_second)
    ceiling = (mean_reliability(single, seeds_first) + mean_reliability(single, seeds_second)) / 2
    return {
        "genomes": len(both), "seeds_first": seeds_first, "seeds_second": seeds_second,
        "split_half_r": correlation, "single_seed_reliability": single,
        "ceiling": ceiling,
        "reliability_full": mean_reliability(single, seeds_first + seeds_second),
        "floor": floor, "passes": bool(ceiling >= floor),
    }
