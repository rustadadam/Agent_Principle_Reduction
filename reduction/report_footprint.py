"""hCAB's footprint and style versus substance, in natural units (one population SD of each knob).

Tables are tested DataFrames built from a Level 1 run and the recorded genomes; plots are thin.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arena.genome import GENE_NAMES
from hcab_jhg.genes import by_name

from reduction.footprint import (
    behaviour_rows,
    feature_energy,
    footprint,
    knob_effects,
    natural_jacobian,
    population_sd,
)
from reduction.report import NUMERIC_ZERO, load_level1, noise_floor
from reduction.report_performance import BEHAVIOURS, NATIVE_POOL
from reduction.sensitivity import fisher, spectrum


@dataclass(frozen=True)
class NaturalLevel1:
    """Level 1's gene-unit Jacobians per population SD of each knob, zero-SD genes removed."""

    genes: list[str]
    left_out: list[str]
    sd: np.ndarray
    labels: list[str]
    se: np.ndarray
    pooled: np.ndarray
    blocks: tuple[np.ndarray, np.ndarray]


def _natural_level1(level1_path: Path | str, genomes: np.ndarray) -> NaturalLevel1:
    arrays = load_level1(level1_path)["arrays"]
    step = int(arrays["steps"][0])
    names = arrays["mbam_genes"].tolist()
    sd = population_sd(genomes, [GENE_NAMES.index(name) for name in names])
    keep = sd > 0
    blocks = tuple(
        natural_jacobian(arrays[f"jac_gene_b{block}_s{step}"], sd)[:, keep] for block in (0, 1)
    )
    return NaturalLevel1(
        genes=[name for name, kept in zip(names, keep, strict=True) if kept],
        left_out=[name for name, kept in zip(names, keep, strict=True) if not kept],
        sd=sd[keep],
        labels=arrays["labels"][arrays["mask"]].tolist(),
        se=arrays["medoid_se"],
        pooled=(blocks[0] + blocks[1]) / 2.0,
        blocks=blocks,
    )


def left_out_genes(level1_path: Path | str, genomes: np.ndarray) -> list[str]:
    """MBAM genes whose SD across the genomes is 0: listed here and left out of every table."""
    return _natural_level1(level1_path, genomes).left_out


def knob_table(
    level1_path: Path | str, genomes: np.ndarray, gene_drop: pd.DataFrame, pool: str = NATIVE_POOL
) -> pd.DataFrame:
    """One row per MBAM gene with a nonzero population SD.

    `behaviour_move_per_sd` is the norm over behaviour coordinates of (effect of one SD / SE);
    `performance_move_per_sd` is that effect on final relative popularity (signed). The
    `*_half_gap` columns are half the difference between the two seed blocks, not an SE.
    `behaviour_noise` is the norm over behaviour coordinates of half the block difference: the
    noise the pooled `behaviour_move_per_sd` carries.
    `performance_loss` is the boosted R² lost when the gene is dropped, in `pool`.
    """
    natural = _natural_level1(level1_path, genomes)
    behaviour, performance = knob_effects(natural.pooled, natural.se, natural.labels)
    per_block = [knob_effects(block, natural.se, natural.labels) for block in natural.blocks]
    noise, _ = knob_effects(
        (natural.blocks[0] - natural.blocks[1]) / 2.0, natural.se, natural.labels
    )
    losses = gene_drop[gene_drop["pool"] == pool].set_index("gene")["loss"]
    missing = [gene for gene in natural.genes if gene not in losses.index]
    if missing:
        raise ValueError(f"gene_drop has no row in pool {pool!r} for {missing}")
    return pd.DataFrame(
        {
            "gene": natural.genes,
            "readable": [by_name(gene).readable for gene in natural.genes],
            "population_sd": natural.sd,
            "behaviour_move_per_sd": behaviour,
            "performance_move_per_sd": performance,
            "behaviour_half_gap": np.abs(per_block[0][0] - per_block[1][0]) / 2.0,
            "performance_half_gap": np.abs(per_block[0][1] - per_block[1][1]) / 2.0,
            "behaviour_noise": noise,
            "performance_loss": losses.loc[natural.genes].to_numpy(),
        }
    )


def rank_table(level1_path: Path | str, genomes: np.ndarray) -> pd.DataFrame:
    """Pooled Level 1 eigenvalues in natural units against their noise floor, one row each.

    An eigenvalue is above its floor only if it also exceeds numerical zero relative to the largest
    eigenvalue: a gene with no effect gives a zero eigenvalue and floor, and rounding must not
    count it.
    """
    natural = _natural_level1(level1_path, genomes)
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


def footprint_basis(level1_path: Path | str, genomes: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """The footprint: leading directions over the behaviour rows (as many as the noise-floor rank).

    Returns the (behaviour rows, rank) orthonormal basis and the behaviour rows' labels.
    """
    natural = _natural_level1(level1_path, genomes)
    rank = int(rank_table(level1_path, genomes)["above_floor"].sum())
    if rank == 0:
        raise ValueError("no direction rises above its noise floor: the footprint is empty")
    rows = behaviour_rows(natural.labels)
    labels = [label for label, kept in zip(natural.labels, rows, strict=True) if kept]
    return footprint(natural.pooled, natural.se, natural.labels, rank), labels


def footprint_table(level1_path: Path | str, genomes: np.ndarray) -> pd.DataFrame:
    """One row per footprint direction x behaviour feature.

    `energy` is the feature's share of the direction's squared loading; `variance_share` is the
    direction's share of the behaviour Fisher trace; `rank` is the number of pooled eigenvalues
    above their noise floor, and the footprint is the leading `rank` directions. `above_floor` is
    whether the pooled eigenvalue of the same index is itself above its floor.
    """
    natural = _natural_level1(level1_path, genomes)
    ranks = rank_table(level1_path, genomes)
    rank = int(ranks["above_floor"].sum())
    if rank == 0:
        raise ValueError("no direction rises above its noise floor: the footprint is empty")
    rows = behaviour_rows(natural.labels)
    basis = footprint(natural.pooled, natural.se, natural.labels, rank)
    behaviour_labels = [label for label, kept in zip(natural.labels, rows, strict=True) if kept]
    energy = feature_energy(basis, behaviour_labels)
    values, _ = spectrum(fisher(natural.pooled[rows], natural.se[rows]))
    share = values[:rank] / values.sum()
    return pd.DataFrame(
        [
            {
                "direction": direction + 1,
                "feature": feature,
                "energy": float(per_direction[direction]),
                "variance_share": float(share[direction]),
                "above_floor": bool(ranks["above_floor"].iloc[direction]),
                "rank": rank,
            }
            for feature, per_direction in energy.items()
            for direction in range(rank)
        ]
    )


def plot_style_substance(table: pd.DataFrame, note: str) -> mpl.figure.Figure:
    """One point per knob: behaviour move (log) against |final popularity move| per SD."""
    plotted = table[table["behaviour_move_per_sd"] > 0]
    figure, axis = plt.subplots(figsize=(12, 5.5))
    move = plotted["behaviour_move_per_sd"].to_numpy()
    lower = np.minimum(plotted["behaviour_half_gap"].to_numpy(), move * 0.99)
    height = plotted["performance_move_per_sd"].abs().to_numpy()
    axis.axvspan(
        plotted["behaviour_noise"].min(), plotted["behaviour_noise"].max(),
        color="0.9", label="Noise in a behaviour move (range over knobs)",
    )
    axis.errorbar(
        move, plotted["performance_move_per_sd"].abs(),
        xerr=[lower, plotted["behaviour_half_gap"].to_numpy()],
        yerr=[np.minimum(plotted["performance_half_gap"].to_numpy(), height),
              plotted["performance_half_gap"].to_numpy()],
        fmt="o", color="C0", ecolor="0.7", elinewidth=1,
    )
    # Points are numbered by behaviour move, descending; the key names them (names overlap).
    order = np.argsort(-move)
    for number, position in enumerate(order, start=1):
        axis.annotate(
            str(number), (move[position], abs(plotted["performance_move_per_sd"].iloc[position])),
            textcoords="offset points", xytext=(6, 4), fontsize="small",
        )
    key = "\n".join(
        f"{number}  {plotted['readable'].iloc[position].replace('_', ' ')}"
        for number, position in enumerate(order, start=1)
    )
    figure.text(0.74, 0.5, key, fontsize="x-small", va="center", family="monospace")
    axis.set_xscale("log")
    axis.set_xlim(move.min() * 0.25, move.max() * 3)
    axis.set_yscale("symlog", linthresh=1.0)
    axis.set_xlabel("Behaviour move per population SD of the knob (SE units, log)")
    axis.set_ylabel("|Final relative popularity move| per population SD (SE units, symlog)")
    axis.set_ylim(bottom=0)
    axis.legend(fontsize="x-small", loc="lower right")
    absent = table.loc[table["behaviour_move_per_sd"] <= 0, "readable"].tolist()
    caption = f"{note}. Bars: half the gap between the two seed blocks (clipped at 0)."
    if absent:
        caption += f" No effect, not drawn: {', '.join(absent)}."
    figure.text(0.01, 0.005, caption, fontsize="x-small", va="bottom", wrap=True)
    figure.tight_layout(rect=(0, 0.04, 0.73, 1))
    return figure


def plot_footprint(table: pd.DataFrame, note: str) -> mpl.figure.Figure:
    """Heat map of energy share: behaviour features (rows) by footprint direction (columns)."""
    features = [feature for feature in BEHAVIOURS if feature in set(table["feature"])]
    wide = table.pivot(index="feature", columns="direction", values="energy").loc[features]
    per_direction = table.drop_duplicates("direction").set_index("direction")
    shares, above = per_direction["variance_share"], per_direction["above_floor"]
    figure, axis = plt.subplots(figsize=(1.2 * wide.shape[1] + 4, 4.5))
    image = axis.imshow(wide.to_numpy(), vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
    axis.set_xticks(range(wide.shape[1]))
    axis.set_xticklabels(
        [
            f"{direction}\n{shares[direction]:.1%}" + ("" if above[direction] else "\nbelow floor")
            for direction in wide.columns
        ],
        fontsize="small",
    )
    for column, direction in enumerate(wide.columns):
        if not above[direction]:
            axis.add_patch(mpl.patches.Rectangle(
                (column - 0.5, -0.5), 1, wide.shape[0], fill=False, hatch="//",
                edgecolor="white", linewidth=0,
            ))
    axis.set_yticks(range(len(features)))
    axis.set_yticklabels([feature.replace("_", " ") for feature in features])
    axis.set_xlabel("Leading footprint direction and its share of behaviour variance")
    for row in range(wide.shape[0]):
        for column in range(wide.shape[1]):
            value = wide.iat[row, column]
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize="x-small",
                      color="white" if value < 0.5 else "black")
    figure.colorbar(image, ax=axis, label="Energy share of the direction (0 to 1)")
    axis.set_title(note, fontsize="small")
    figure.tight_layout()
    return figure


def plot_poster_principles(table: pd.DataFrame, note: str) -> mpl.figure.Figure:
    """Heat map of the four named hCAB behavioural principles for the poster."""
    names = {
        1: "Giving\n92.9%",
        2: "Give–take\ntrade-off\n3.8%",
        3: "Loyalty\n1.9%",
        4: "Partner\nchoice\n0.6%",
    }
    features = [feature for feature in BEHAVIOURS if feature in set(table["feature"])]
    directions = list(names)
    wide = table.pivot(index="feature", columns="direction", values="energy").loc[features, directions]
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    image = axis.imshow(wide.to_numpy(), vmin=0.0, vmax=0.7, cmap="viridis", aspect="auto")
    axis.set_xticks(range(len(directions)))
    axis.set_xticklabels([names[direction] for direction in directions], fontsize="small")
    axis.set_yticks(range(len(features)))
    axis.set_yticklabels([feature.replace("_", " ") for feature in features])
    for row in range(wide.shape[0]):
        for column in range(wide.shape[1]):
            value = wide.iat[row, column]
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize="x-small",
                      color="white" if value < 0.5 else "black")
    axis.set_xlabel("Behavioural principle and share of behaviour variance")
    axis.set_title(note, fontsize="small")
    figure.colorbar(image, ax=axis, label="Feature weight within the principle")
    figure.tight_layout()
    return figure


def top_features(table: pd.DataFrame, count: int = 3) -> pd.DataFrame:
    """Per direction, its `count` highest-energy features, descending."""
    ordered = table.sort_values(["direction", "energy"], ascending=[True, False])
    return ordered.groupby("direction", sort=True).head(count).reset_index(drop=True)

