"""DumbBot's behavioural footprint and its span across a fresh pool, in natural units.

One natural unit is one population SD of a knob's θ. Tables are DataFrames over a loaded Level 1
run (`reduction.report.load_level1`) and a pool's arrays (`performance.load_pool`); plots are thin.
The footprint's rank is the number of pooled eigenvalues above their noise floor, as in stage 1.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reduction.footprint import feature_energy, footprint, natural_jacobian, population_sd
from reduction.report import NUMERIC_ZERO, noise_floor
from reduction.report_principles import Population, angle_table, behaviour_matrix, variance_table
from reduction.sensitivity import fisher, spectrum

from dumbbot_diplomacy.analysis import first_step
from dumbbot_diplomacy.knobs import knob_names

FEATURE_WORDS = {
    "hurt_share": "Hurt share",
    "keep_share": "Keep share",
    "retaliation": "Retaliation",
    "help_share": "Help share",
    "reciprocity": "Reciprocity",
    "concentration": "Help concentration",
}


@dataclass(frozen=True)
class Natural:
    """Level 1's θ Jacobians per population SD of each knob, on the kept coordinates."""

    knobs: list[str]
    sd: np.ndarray
    labels: list[str]
    se: np.ndarray
    pooled: np.ndarray
    blocks: tuple[np.ndarray, np.ndarray]


def natural_level1(level1: Mapping, genomes: np.ndarray) -> Natural:
    """The Jacobians at Level 1's first step, scaled by the SD of `genomes` (θ, one row each)."""
    arrays, step = level1["arrays"], first_step(level1["arrays"])
    knobs = [str(knob) for knob in arrays["knobs"]]
    if knobs != knob_names():
        raise ValueError(f"Level 1's knobs {knobs} differ from the knob list {knob_names()}")
    sd = population_sd(genomes, range(len(knobs)))
    if np.any(sd <= 0):
        flat = [knob for knob, spread in zip(knobs, sd, strict=True) if spread <= 0]
        raise ValueError(f"knobs with zero population SD: {flat}")
    blocks = tuple(
        natural_jacobian(arrays[f"jac_theta_b{block}_s{step}"], sd) for block in (0, 1)
    )
    kept = np.asarray(arrays["mask"], dtype=bool)
    return Natural(
        knobs=knobs,
        sd=sd,
        labels=[str(label) for label in np.asarray(arrays["labels"])[kept]],
        se=np.asarray(arrays["center_se"], dtype=float),
        pooled=(blocks[0] + blocks[1]) / 2.0,
        blocks=blocks,
    )


def rank_table(natural: Natural) -> pd.DataFrame:
    """Pooled natural-unit eigenvalues against their noise floor, one row per direction.

    An eigenvalue counts as above its floor only if it also exceeds numerical zero relative to the
    largest one, so a knob with no effect never adds rank.
    """
    values, vectors = spectrum(fisher(natural.pooled, natural.se))
    floor = noise_floor(*natural.blocks, natural.se, vectors)
    return pd.DataFrame(
        {
            "direction": np.arange(1, len(values) + 1),
            "eigenvalue": values,
            "noise_floor": floor,
            "above_floor": values > np.maximum(floor, NUMERIC_ZERO * values.max()),
        }
    )


def footprint_basis(natural: Natural) -> np.ndarray:
    """The footprint: the leading `rank` directions over the kept rows, (rows, rank)."""
    rank = int(rank_table(natural)["above_floor"].sum())
    if rank == 0:
        raise ValueError("no direction rises above its noise floor: the footprint is empty")
    return footprint(natural.pooled, natural.se, natural.labels, rank)


def footprint_table(natural: Natural) -> pd.DataFrame:
    """One row per footprint direction and feature: its energy share, and the direction's share
    of the Fisher trace (`variance_share`); `rank` is the noise-floor rank."""
    ranks = rank_table(natural)
    basis = footprint_basis(natural)
    rank = basis.shape[1]
    energy = feature_energy(basis, natural.labels)
    share = ranks["eigenvalue"].to_numpy()[:rank] / ranks["eigenvalue"].sum()
    return pd.DataFrame(
        [
            {
                "direction": direction + 1,
                "feature": feature,
                "energy": float(per_direction[direction]),
                "variance_share": float(share[direction]),
                "rank": rank,
            }
            for feature, per_direction in energy.items()
            for direction in range(rank)
        ]
    )


def pool_population(arrays: Mapping[str, np.ndarray], level1: Mapping) -> Population:
    """A pool's genome-mean behaviour on Level 1's kept rows, weighted by its SE and centred.

    The pool's decision columns must be Level 1's, in order, so the footprint's rows line up.
    """
    labels = [str(label) for label in np.asarray(arrays["labels"])]
    level1_arrays = level1["arrays"]
    full = [str(label) for label in np.asarray(level1_arrays["labels"])]
    if labels[: len(full)] != full:
        raise ValueError("the pool's decision coordinates differ from Level 1's")
    kept = np.asarray(level1_arrays["mask"], dtype=bool)
    means = np.nanmean(np.asarray(arrays["values"], dtype=float)[:, :, : len(full)], axis=1)
    behaviour, behaviour_labels = behaviour_matrix(
        means[:, kept], [label for label, keep in zip(full, kept, strict=True) if keep],
        np.asarray(level1_arrays["center_se"], dtype=float),
    )
    values = np.asarray(arrays["values"], dtype=float)
    centres = np.nanmean(values[:, :, labels.index("final_centres")], axis=1)
    return Population(behaviour, behaviour_labels, np.empty((len(means), 0)), centres)


def pool_coordinate_se(arrays: Mapping[str, np.ndarray], labels: list[str]) -> np.ndarray:
    """SE of a genome's mean of each labelled coordinate: sqrt of the mean over genomes of
    (variance over its games / its game count). Raw units, one value per label."""
    names = [str(label) for label in np.asarray(arrays["labels"])]
    columns = [names.index(label) for label in labels]
    values = np.asarray(arrays["values"], dtype=float)[:, :, columns]
    games = np.isfinite(values).sum(axis=1)
    return np.sqrt(np.mean(np.nanvar(values, axis=1, ddof=1) / games, axis=0))


def span_tables(
    pools: Mapping[str, Mapping[str, np.ndarray]], level1: Mapping, natural: Natural
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The default footprint against each pool's own top principal components of behaviour, as
    many as the footprint's rank: cosines of the principal angles, and the share of each pool's
    behaviour variance in F1, the full footprint (F) and the pool's own components (P)."""
    basis = footprint_basis(natural)
    populations = {pool: pool_population(arrays, level1) for pool, arrays in pools.items()}
    count = basis.shape[1]
    return angle_table(populations, basis, count), variance_table(populations, basis, count)


def plot_footprint(table: pd.DataFrame, ranks: pd.DataFrame, note: str) -> mpl.figure.Figure:
    """Left: feature energy of each footprint direction. Right: each eigenvalue and its floor."""
    wide = table.pivot(index="feature", columns="direction", values="energy")
    shares = table.drop_duplicates("direction").set_index("direction")["variance_share"]
    figure, (heat, spectrum_axis) = plt.subplots(
        1, 2, figsize=(1.2 * wide.shape[1] + 9, 4), gridspec_kw={"width_ratios": [1, 1.4]}
    )
    image = heat.imshow(wide.to_numpy(), vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
    heat.set_xticks(range(wide.shape[1]))
    heat.set_xticklabels([f"{d}\n{shares[d]:.1%}" for d in wide.columns], fontsize="small")
    heat.set_yticks(range(len(wide)))
    heat.set_yticklabels([FEATURE_WORDS.get(name, name) for name in wide.index])
    heat.set_xlabel("Footprint direction and its share of the Fisher trace")
    for row in range(wide.shape[0]):
        for column in range(wide.shape[1]):
            value = wide.iat[row, column]
            heat.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize="x-small",
                      color="white" if value < 0.5 else "black")
    figure.colorbar(image, ax=heat, label="Energy share of the direction (0 to 1)")
    positive = ranks[ranks["eigenvalue"] > NUMERIC_ZERO * ranks["eigenvalue"].max()]
    spectrum_axis.bar(positive["direction"], positive["eigenvalue"], color="C0", label="Eigenvalue")
    spectrum_axis.scatter(positive["direction"], positive["noise_floor"].clip(lower=1e-3),
                          color="C3", marker="_", s=300, zorder=3, label="Noise floor")
    spectrum_axis.set_yscale("log")
    spectrum_axis.set_xlabel("Direction (natural units; round-off eigenvalues not drawn)")
    spectrum_axis.set_ylabel("Fisher eigenvalue (log)")
    spectrum_axis.legend(fontsize="small")
    figure.suptitle(note, fontsize="small")
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    return figure
