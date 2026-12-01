"""Where the controls sit among the real hCAB genomes in principle distance.

Principle distance is `distance.principle_distance` on the shared features, each divided by the real
genomes' SD. A control is read against the real genomes' own nearest-neighbour distances, as stage 2
placed its controls (`controls_analysis.neighbour_distances`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cross_game.distance import principle_distance
from cross_game.vocabulary import SHARED_FEATURES, project_footprint

REAL_GROUP = "real_real"
KILLED = "killed"
SURVIVES = "survives"


def _scale(real: pd.DataFrame, scale: pd.Series | None) -> pd.Series:
    """The real genomes' SD per shared feature unless one is given."""
    return real[list(SHARED_FEATURES)].std(ddof=0) if scale is None else scale


def real_pairwise_nearest(real: pd.DataFrame, scale: pd.Series | None = None) -> pd.DataFrame:
    """Each real genome's distance to its nearest other real genome: `agent`, `distance`."""
    matrix = principle_distance(real, _scale(real, scale)).to_numpy(dtype=float, copy=True)
    np.fill_diagonal(matrix, np.inf)
    return pd.DataFrame({"agent": real.index, "distance": matrix.min(axis=1)})


def nearest_real_distance(
    controls: pd.DataFrame, real: pd.DataFrame, scale: pd.Series | None = None
) -> pd.DataFrame:
    """Each control's distance to its nearest real genome, never dropped however far: `agent`,
    `distance`, `nearest_genome`. Controls and real genomes are scaled by the same SDs."""
    scale = _scale(real, scale)
    clash = set(controls.index) & set(real.index)
    if clash:
        raise ValueError(f"control names collide with genome labels: {sorted(clash)}")
    features = list(scale.index)
    stacked = pd.concat([real[features], controls[features]])
    gaps = principle_distance(stacked, scale).loc[controls.index, real.index]
    return pd.DataFrame(
        {
            "agent": controls.index,
            "distance": gaps.min(axis=1).to_numpy(),
            "nearest_genome": gaps.idxmin(axis=1).to_numpy(),
        }
    )


def real_references(real: pd.DataFrame, scale: pd.Series | None = None) -> dict[str, float]:
    """Two more yardsticks for the real cloud: pairwise distances, and distances to its centroid.

    The nearest-neighbour distribution is zero-inflated (duplicate genomes), so a control is also
    read against how far apart real genomes are in general and how far they sit from the middle.
    """
    scale = _scale(real, scale)
    pairs = principle_distance(real, scale).to_numpy(dtype=float)
    pairs = pairs[np.triu_indices(len(real), k=1)]
    to_centre = centroid_distance(real, real, scale)
    return {
        "pair_median": float(np.median(pairs)), "pair_p95": float(np.quantile(pairs, 0.95)),
        "pair_max": float(pairs.max()), "centroid_median": float(np.median(to_centre)),
        "centroid_max": float(to_centre.max()),
    }


def centroid_distance(
    points: pd.DataFrame, real: pd.DataFrame, scale: pd.Series | None = None
) -> np.ndarray:
    """Each row of `points`' distance to the real genomes' centroid, in the real SD units."""
    scale = _scale(real, scale)
    features = list(scale.index)
    middle = real[features].mean()
    return np.linalg.norm(((points[features] - middle) / scale).to_numpy(dtype=float), axis=1)


def seed_bootstrap_interval(
    games: pd.DataFrame, seeds: np.ndarray, real: pd.DataFrame, draws: int,
    rng: np.random.Generator, scale: pd.Series | None = None,
) -> tuple[float, float]:
    """95% interval of a control's nearest-real distance, resampling the seeds its games share.

    `games` holds one row per game on the shared features; games on one seed are not independent,
    so whole seeds are redrawn with replacement.
    """
    scale = _scale(real, scale)
    features = list(scale.index)
    unique = np.unique(seeds)
    means = pd.DataFrame(
        {seed: games.loc[seeds == seed, features].mean() for seed in unique}
    ).T
    sizes = np.array([(seeds == seed).sum() for seed in unique], dtype=float)
    distances = np.empty(draws)
    for draw in range(draws):
        picked = rng.integers(0, len(unique), len(unique))
        weights = sizes[picked] / sizes[picked].sum()
        point = pd.DataFrame(
            [(means.iloc[picked].to_numpy() * weights[:, None]).sum(axis=0)], columns=features,
            index=["draw"],
        )
        distances[draw] = nearest_real_distance(point, real, scale)["distance"].iloc[0]
    return float(np.quantile(distances, 0.025)), float(np.quantile(distances, 0.975))


def placement_table(nearest: pd.DataFrame, real_nearest: pd.DataFrame) -> pd.DataFrame:
    """One row per control against the real nearest-neighbour distribution.

    `as_close` is True when the control's nearest-real distance is at or below the 75th percentile
    of the real distances, so it sits in their central 50% or closer than it.
    """
    spread = real_nearest["distance"]
    q25, median, q75 = (float(spread.quantile(level)) for level in (0.25, 0.5, 0.75))
    table = nearest.copy()
    table["real_q25"], table["real_median"], table["real_q75"] = q25, median, q75
    table["real_max"] = float(spread.max())
    table["real_n"] = len(spread)
    table["over_max_neighbour"] = table["distance"] / table["real_max"]
    table["in_central_half"] = (table["distance"] >= q25) & (table["distance"] <= q75)
    table["as_close"] = table["distance"] <= q75
    return table


def placement_verdict(table: pd.DataFrame, calibrated_only: bool = False) -> str:
    """`killed` if any control is as close to the real genomes as they are to each other.

    With `calibrated_only`, only the controls whose `calibrated` flag is set count (the JHG ones,
    measured on the same footing as the genomes).
    """
    rows = table[table["calibrated"]] if calibrated_only else table
    return KILLED if bool(rows["as_close"].any()) else SURVIVES


def tidy_distances(table: pd.DataFrame, real_nearest: pd.DataFrame) -> pd.DataFrame:
    """The figure's frame: `group`, `distance`, `agent`; one row per real genome and per control."""
    real = real_nearest.assign(group=REAL_GROUP)
    controls = table[["agent", "distance"]].assign(
        group=table["agent"].str.replace("-", "_", regex=False)
    )
    return pd.concat([real, controls])[["group", "distance", "agent"]].reset_index(drop=True)


def native_game_footprints(
    values: np.ndarray, labels: list[str], rounds: range
) -> np.ndarray:
    """`[control, game, (retaliation, hurt_share)]`: each game's mean over `rounds`."""
    values = np.asarray(values, dtype=float)
    columns = [
        [labels.index(f"r{index:02d}.{feature}") for index in rounds]
        for feature in ("retaliation", "hurt_share")
    ]
    return np.stack([np.nanmean(values[:, :, kept], axis=2) for kept in columns], axis=2)


def native_footprints(
    values: np.ndarray, labels: list[str], controls: list[str], rounds: range
) -> pd.DataFrame:
    """Each Diplomacy control's retaliation and hurt share on the shared vocabulary.

    `values[control, game, coordinate]` holds per-round coordinates labelled `rNN.<feature>`; each
    feature is the mean over games and over `rounds` (round 0 has no earlier round to retaliate
    against, and the last round is cut, as the JHG features skip their first and last).
    """
    games = native_game_footprints(values, labels, rounds)
    means = {"retaliation": games[:, :, 0].mean(axis=1), "hurt_share": games[:, :, 1].mean(axis=1)}
    return project_footprint("diplomacy", pd.DataFrame(means, index=controls))
