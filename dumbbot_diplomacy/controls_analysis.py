"""Where the control agents sit among the real agents in behaviour space.

A control has no knobs and so no footprint; it is placed by its behaviour vector alone. Distances
are Euclidean over Level 1's kept coordinates, each divided by its Level 1 SE and averaged over a
genome's (or control's) games, so a control is read on the same footing as a pool genome.
"""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dumbbot_diplomacy.footprint_analysis import pool_coordinate_se


def behaviour_means(
    values: np.ndarray, level1_arrays: Mapping[str, np.ndarray], decision_count: int
) -> np.ndarray:
    """Per agent, the mean over games of Level 1's kept decision coordinates over their SE.

    `values[agent, game, coordinate]` starts with `decision_count` decision coordinates.
    """
    full = len(np.asarray(level1_arrays["labels"]))
    if decision_count != full:
        raise ValueError(f"{decision_count} decision coordinates, Level 1 has {full}")
    kept = np.asarray(level1_arrays["mask"], dtype=bool)
    means = np.nanmean(np.asarray(values, dtype=float)[:, :, :full], axis=1)[:, kept]
    return means / np.asarray(level1_arrays["center_se"], dtype=float)


def pairwise_distances(vectors: np.ndarray) -> np.ndarray:
    """Distances between every two rows (each pair once), as a flat array."""
    vectors = np.asarray(vectors, dtype=float)
    if len(vectors) < 2:
        raise ValueError("pairwise distances need at least two agents")
    first, second = np.triu_indices(len(vectors), k=1)
    return np.linalg.norm(vectors[first] - vectors[second], axis=1)


def distances_to(vector: np.ndarray, population: np.ndarray) -> np.ndarray:
    """Distance from one control's behaviour vector to each real agent's."""
    gaps = np.asarray(population, dtype=float) - np.asarray(vector, dtype=float)
    return np.linalg.norm(gaps, axis=1)


def neighbour_distances(vectors: np.ndarray) -> np.ndarray:
    """Each real agent's distance to its nearest other real agent."""
    vectors = np.asarray(vectors, dtype=float)
    gaps = np.linalg.norm(vectors[:, None, :] - vectors[None, :, :], axis=2)
    np.fill_diagonal(gaps, np.inf)
    return gaps.min(axis=1)


def noise_distance(
    arrays: Mapping[str, np.ndarray], level1_arrays: Mapping[str, np.ndarray]
) -> float:
    """Distance two means of the same agent would sit apart from game noise alone: the root of
    twice the summed squared SEs of the kept coordinates (each over Level 1's SE)."""
    kept = np.asarray(level1_arrays["mask"], dtype=bool)
    labels = [str(label) for label in np.asarray(level1_arrays["labels"])[kept]]
    ratio = pool_coordinate_se(arrays, labels) / np.asarray(level1_arrays["center_se"], dtype=float)
    return float(np.sqrt(2 * np.sum(ratio**2)))


def placement_table(controls: Mapping[str, np.ndarray], population: np.ndarray) -> pd.DataFrame:
    """One row per control: its nearest and median distance to the real agents.

    The median is read as the share of the population's pairwise distances at or below it. The
    nearest distance is read against the real agents' own nearest-neighbour distances
    (`neighbour_min`, `neighbour_median`, `neighbour_max`) as `nearest_over_max_neighbour`: above
    1 means the control is farther from every real agent than any real agent is from its nearest
    other one.
    """
    pairs = np.sort(pairwise_distances(population))
    neighbours = neighbour_distances(population)
    rows = []
    for name, vector in controls.items():
        distance = distances_to(vector, population)
        nearest, median = float(distance.min()), float(np.median(distance))
        rows.append(
            {
                "control": name,
                "nearest": nearest,
                "median": median,
                "nearest_over_max_neighbour": nearest / float(neighbours.max()),
                "median_share": float(np.searchsorted(pairs, median, side="right") / len(pairs)),
                "neighbour_min": float(neighbours.min()),
                "neighbour_median": float(np.median(neighbours)),
                "neighbour_max": float(neighbours.max()),
                "pairs_median": float(np.median(pairs)),
                "pairs_p95": float(np.quantile(pairs, 0.95)),
                "n_agents": len(population),
                "n_pairs": len(pairs),
            }
        )
    return pd.DataFrame(rows)


def plot_controls(
    population: np.ndarray, table: pd.DataFrame, noise: float, note: str
) -> mpl.figure.Figure:
    """Real agents' pairwise and nearest-neighbour distances, the noise-only distance, and each
    control's median (solid) and nearest (dashed) distance to the real agents."""
    pairs = pairwise_distances(population)
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(pairs, bins=60, color="0.75", density=True, label="Real agents, pairwise")
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for colour, (_, row) in zip(colours, table.iterrows(), strict=False):
        axis.axvline(row["median"], color=colour, label=f"{row['control']}: median to real agents")
        axis.axvline(row["nearest"], color=colour, linestyle="--",
                     label=f"{row['control']}: nearest real agent")
    axis.hist(neighbour_distances(population), bins=40, color="C2", alpha=0.6, density=True,
              label="Real agents, nearest other real agent")
    axis.axvline(noise, color="black", linestyle=":", label="Distance from game noise alone")
    axis.set_xlabel("Behaviour distance (Level 1 SE units)")
    axis.set_ylabel("Density of pairs")
    axis.set_title(f"{note}\nControls have no knobs, so no footprint: placed by behaviour only.",
                   fontsize="small")
    axis.legend(fontsize="small")
    figure.tight_layout()
    return figure
