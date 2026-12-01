"""Do hCAB's footprint directions describe a whole population's behaviour and carry its performance?

The population's behaviour rows are weighted as the footprint is (divided by Level 1's medoid SE)
and centred across genomes. Tables are tested DataFrames; plots are thin.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reduction.behaviour import cv_r2, final_value, phase_summary
from reduction.footprint import behaviour_rows, principal_angles
from reduction.report import load_level1
from reduction.report_performance import BEHAVIOURS, PERFORMANCE_FILE

PERFORMANCE_FEATURE = "relative_popularity"
MODELS = ("ridge", "boosted")


@dataclass(frozen=True)
class Population:
    """One pool's behaviour (weighted, centred) beside its performance and the 21 summaries."""

    behaviour: np.ndarray
    behaviour_labels: list[str]
    summaries: np.ndarray
    popularity: np.ndarray


def performance_row_count(labels: list[str]) -> int:
    """How many of these coordinate labels are the performance target (any round)."""
    return sum(label.rsplit(".", 1)[-1] == PERFORMANCE_FEATURE for label in labels)


def behaviour_matrix(
    targets: np.ndarray, labels: list[str], medoid_se: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    """Behaviour rows only, divided by the medoid SE and centred across genomes."""
    rows = behaviour_rows(labels, PERFORMANCE_FEATURE)
    kept = [label for label, keep in zip(labels, rows, strict=True) if keep]
    if performance_row_count(kept):
        raise ValueError("the performance target is among the behaviour rows")
    weighted = np.asarray(targets, dtype=float)[:, rows] / np.asarray(medoid_se, dtype=float)[rows]
    return weighted - weighted.mean(axis=0), kept


def top_components(matrix: np.ndarray, count: int) -> np.ndarray:
    """The population's own top `count` principal directions, (behaviour rows, count)."""
    _, _, right = np.linalg.svd(matrix, full_matrices=False)
    return right[:count].T


def variance_share(matrix: np.ndarray, basis: np.ndarray) -> float:
    """Share of the matrix's total variance that its projection onto the basis keeps."""
    return float(np.sum((matrix @ basis) ** 2) / np.sum(matrix**2))


def load_population(
    run_path: Path | str, level1_labels: list[str], medoid_se: np.ndarray
) -> Population:
    """A performance run's behaviour, 21 summaries and final popularity, on Level 1's rows."""
    with np.load(Path(run_path) / PERFORMANCE_FILE) as stored:
        targets, labels = stored["targets"], stored["labels"].tolist()
    if labels != list(level1_labels):
        raise ValueError("the performance run's kept coordinates differ from Level 1's")
    behaviour, kept = behaviour_matrix(targets, labels, medoid_se)
    summaries, _ = phase_summary(targets, labels, BEHAVIOURS)
    return Population(behaviour, kept, summaries, final_value(targets, labels))


def load_populations(
    runs: Mapping[str, Path | str], level1_path: Path | str
) -> dict[str, Population]:
    """One `Population` per pool, weighted by Level 1's medoid SE."""
    arrays = load_level1(level1_path)["arrays"]
    labels = arrays["labels"][arrays["mask"]].tolist()
    return {pool: load_population(path, labels, arrays["medoid_se"]) for pool, path in runs.items()}


def angle_table(
    populations: Mapping[str, Population], basis: np.ndarray, count: int = 4
) -> pd.DataFrame:
    """Cosines of the principal angles between the footprint's leading `count` and the PCs."""
    rows = [
        {"pool": pool, "index": index + 1, "cosine": float(cosine)}
        for pool, population in populations.items()
        for index, cosine in enumerate(
            principal_angles(basis[:, :count], top_components(population.behaviour, count))
        )
    ]
    return pd.DataFrame(rows, columns=["pool", "index", "cosine"])


def variance_table(
    populations: Mapping[str, Population], basis: np.ndarray, count: int = 4
) -> pd.DataFrame:
    """Share of each pool's behaviour variance in F1, F`count`, the full footprint and P`count`."""
    full = basis.shape[1]
    rows = []
    for pool, population in populations.items():
        subspaces = {
            "F1": basis[:, :1], f"F{count}": basis[:, :count], f"F{full}": basis,
            f"P{count}": top_components(population.behaviour, count),
        }
        rows += [
            {"pool": pool, "subspace": name, "share": variance_share(population.behaviour, space)}
            for name, space in subspaces.items()
        ]
    return pd.DataFrame(rows, columns=["pool", "subspace", "share"])


def _predictor_sets(
    population: Population, basis: np.ndarray, count: int
) -> dict[str, tuple[np.ndarray, int | None]]:
    """Name -> (features, PCA components fitted inside each fold or None)."""
    scores = population.behaviour @ basis[:, :count]
    sets: dict[str, tuple[np.ndarray, int | None]] = {
        f"F{count} scores": (scores, None),
        f"P{count} scores": (population.behaviour, count),
    }
    sets.update({f"F{index + 1} alone": (scores[:, [index]], None) for index in range(count)})
    sets["21 summaries"] = (population.summaries, None)
    return sets


def performance_table(
    populations: Mapping[str, Population], basis: np.ndarray, count: int = 4
) -> pd.DataFrame:
    """Cross-validated R² of final popularity on each predictor set, per pool and model."""
    rows = [
        {"pool": pool, "predictors": name, "model": model,
         "r2": cv_r2(features, population.popularity, model, components=components)}
        for pool, population in populations.items()
        for name, (features, components) in _predictor_sets(population, basis, count).items()
        for model in MODELS
    ]
    return pd.DataFrame(rows, columns=["pool", "predictors", "model", "r2"])


def performance_spread(
    populations: Mapping[str, Population], basis: np.ndarray, seeds: Sequence[int], count: int = 4
) -> pd.DataFrame:
    """Descriptive: mean, SD (ddof = 1), min and max over fold-shuffle seeds of F, P, the
    21 summaries and the F - P gap, per pool and model. The verdict split stays seed 0."""
    rows = []
    for pool, population in populations.items():
        sets = _predictor_sets(population, basis, count)
        for model in MODELS:
            scores = {
                name: [
                    cv_r2(sets[name][0], population.popularity, model, seed, sets[name][1])
                    for seed in seeds
                ]
                for name in (f"F{count} scores", f"P{count} scores", "21 summaries")
            }
            scores["F - P gap"] = list(
                np.array(scores[f"F{count} scores"]) - np.array(scores[f"P{count} scores"])
            )
            rows += [
                {"pool": pool, "model": model, "quantity": name, "mean": np.mean(values),
                 "sd": np.std(values, ddof=1), "min": np.min(values), "max": np.max(values)}
                for name, values in scores.items()
            ]
    return pd.DataFrame(rows)


def plot_span(
    angles: pd.DataFrame, variance: pd.DataFrame, sizes: Mapping[str, str]
) -> mpl.figure.Figure:
    """Top row: principal-angle cosines. Bottom row: variance shares. One column per pool."""
    pools = list(dict.fromkeys(angles["pool"]))
    figure, axes = plt.subplots(
        2, len(pools), sharey="row", squeeze=False, figsize=(4.5 * len(pools) + 1, 7)
    )
    for column, pool in enumerate(pools):
        cosines = angles[angles["pool"] == pool].set_index("index")["cosine"]
        cosines.plot.bar(ax=axes[0][column], rot=0, color="C0")
        axes[0][column].set_ylim(0, 1)
        axes[0][column].set_xlabel("Principal angle (largest cosine first)")
        axes[0][column].set_title(f"{pool} pool\n{sizes[pool]}", fontsize="small")
        shares = variance[variance["pool"] == pool].set_index("subspace")["share"]
        shares.plot.bar(ax=axes[1][column], rot=0, color=["C1", "C1", "C1", "C2"])
        axes[1][column].set_ylim(0, 1)
        axes[1][column].set_xlabel("Subspace (F: hCAB footprint, P: the pool's own PCs)")
    axes[0][0].set_ylabel("Cosine between footprint and population PCs")
    axes[1][0].set_ylabel("Share of population behaviour variance")
    figure.tight_layout()
    return figure


def plot_performance(table: pd.DataFrame, sizes: Mapping[str, str]) -> mpl.figure.Figure:
    """Grouped bars of cross-validated R² (predictor set x model), one panel per pool."""
    pools = list(dict.fromkeys(table["pool"]))
    order = list(dict.fromkeys(table["predictors"]))
    figure, axes = plt.subplots(
        1, len(pools), sharey=True, squeeze=False, figsize=(6.5 * len(pools) + 1, 5)
    )
    for axis, pool in zip(axes[0], pools, strict=True):
        rows = table[table["pool"] == pool]
        wide = rows.pivot(index="predictors", columns="model", values="r2").loc[order, list(MODELS)]
        wide.plot.bar(ax=axis, rot=45, legend=False)
        axis.axhline(
            float(wide.loc["21 summaries", "ridge"]), color="black", linestyle="--", linewidth=1.0,
            label="21 summaries, ridge",
        )
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xlabel("Predictors")
        axis.set_title(f"{pool} pool\n{sizes[pool]}", fontsize="small")
    axes[0][0].set_ylim(min(0.0, table["r2"].min()) - 0.02, 1.2)
    axes[0][0].set_ylabel("Cross-validated R² of final popularity")
    axes[0][-1].legend(fontsize="small", loc="upper center", ncol=3)
    figure.tight_layout()
    return figure

