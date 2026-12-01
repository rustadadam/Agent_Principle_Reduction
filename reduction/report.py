"""Level 1 tables and figures. Tables are tested DataFrames; plots are thin pandas calls on them."""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from core.metrics import eval_file, read_jsonl

from reduction.emulator import Emulator, jacobian, predict
from reduction.sensitivity import fisher
from reduction.transform import to_theta

LEVEL1_FILE = "level1.npz"
EMULATOR_FILE = "emulator.npz"
G2_SE_MULTIPLE = 2.0
# Lower edge of the fit figure; a ceiling below 0 is not estimable and is marked, not drawn.
CEILING_FLOOR = -0.1
# An eigenvalue below this fraction of the largest is round-off, not a direction the data constrain.
NUMERIC_ZERO = 1e-12
FLIP_COLUMNS = ["gene", "flipped_to", "rms_z", "top_coordinates"]


def spectrum_table(eigenvalues: np.ndarray) -> pd.DataFrame:
    """Eigenvalues in the order given (descending), with their share of the trace."""
    values = np.asarray(eigenvalues, dtype=float)
    trace = values.sum()
    if trace <= 0:
        raise ValueError(f"the trace must be positive to take shares, got {trace}")
    return pd.DataFrame(
        {
            "rank": np.arange(1, len(values) + 1),
            "eigenvalue": values,
            "share_of_trace": values / trace,
            "cumulative_share": np.cumsum(values) / trace,
        }
    )


def directions_for_share(eigenvalues: np.ndarray, share: float = 0.9) -> int:
    """How many leading directions (eigenvalues descending) hold `share` of the trace."""
    table = spectrum_table(eigenvalues)
    return int((table["cumulative_share"] < share).sum() + 1)


def episode_count(config: Mapping[str, Any]) -> int:
    """Episodes behind each coordinate mean: seed blocks x seeds per block x focal seats."""
    return len(config["seed_blocks"]) * config["seeds_per_block"] * len(config["focal_seats"])


def noise_floor(
    jac_a: np.ndarray, jac_b: np.ndarray, se: np.ndarray, eigenvectors: np.ndarray
) -> np.ndarray:
    """Finite-difference noise along each pooled direction, from the two blocks' Jacobians.

    (J_a - J_b) / 2 has the noise variance of the pooled J = (J_a + J_b) / 2, so its Fisher matrix,
    projected on the pooled eigenvectors, is the amount noise adds to each pooled eigenvalue.
    """
    half_difference = (np.asarray(jac_a, dtype=float) - np.asarray(jac_b, dtype=float)) / 2.0
    noise = fisher(half_difference, se)
    vectors = np.asarray(eigenvectors, dtype=float)
    return np.einsum("ij,ik,kj->j", vectors, noise, vectors)


def secant_theta_jacobian(
    jac_gene: np.ndarray, low: Sequence[int], high: Sequence[int]
) -> np.ndarray:
    """Gene-unit Jacobian scaled by each probe's secant, (high - low) / (theta_high - theta_low)."""
    ends_low, ends_high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    secant = (ends_high - ends_low) / (to_theta(ends_high) - to_theta(ends_low))
    return np.asarray(jac_gene, dtype=float) * secant[None, :]


def loadings_table(
    eigenvectors: np.ndarray, readable_names: Sequence[str], top: int = 5
) -> pd.DataFrame:
    """Long form: each gene's loading on the first `top` directions (columns of `eigenvectors`)."""
    vectors = np.asarray(eigenvectors, dtype=float)
    if vectors.shape[0] != len(readable_names):
        raise ValueError(f"{len(readable_names)} names for {vectors.shape[0]} eigenvector rows")
    count = min(top, vectors.shape[1])
    return pd.DataFrame(
        [
            {"direction": direction + 1, "gene": gene, "loading": float(vectors[row, direction])}
            for direction in range(count)
            for row, gene in enumerate(readable_names)
        ]
    )


def jacobian_table(
    jac_theta: np.ndarray, labels: Sequence[str], readable_names: Sequence[str]
) -> pd.DataFrame:
    """Long form: the response of every kept coordinate (`r05.give`) to every gene's theta."""
    jac = np.asarray(jac_theta, dtype=float)
    if jac.shape != (len(labels), len(readable_names)):
        raise ValueError(
            f"Jacobian {jac.shape} has {jac.shape[0]} rows and {jac.shape[1]} columns; "
            f"expected {len(labels)} labels by {len(readable_names)} genes"
        )
    rows = []
    for row, label in enumerate(labels):
        head, feature = label.split(".", 1)
        for column, gene in enumerate(readable_names):
            rows.append(
                {
                    "coordinate": label,
                    "round": int(head.removeprefix("r")),
                    "feature": feature,
                    "gene": gene,
                    "sensitivity": float(jac[row, column]),
                }
            )
    return pd.DataFrame(rows)


def flip_table(summaries: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """One row per flipped gene value, from the `flip` records the stage logs."""
    rows = [
        {
            "gene": summary["readable"],
            "flipped_to": summary["flipped_to"],
            "rms_z": summary["rms_z"],
            "top_coordinates": ", ".join(summary["top"]),
        }
        for summary in summaries
    ]
    return pd.DataFrame(rows, columns=FLIP_COLUMNS)


def direction_response(table: pd.DataFrame, direction_vector: pd.Series) -> pd.DataFrame:
    """Per round and feature, the response to moving along `direction_vector` (indexed by gene)."""
    if set(direction_vector.index) != set(table["gene"]):
        raise ValueError("direction_vector must be indexed by exactly the genes in the table")
    weighted = table["sensitivity"] * table["gene"].map(direction_vector)
    summed = weighted.groupby([table["round"], table["feature"]], sort=False).sum()
    return summed.rename("response").reset_index()


def plot_spectrum(
    table: pd.DataFrame,
    n_episodes: int,
    cos_blocks: float,
    cos_steps: float,
    noise: np.ndarray | None = None,
) -> mpl.figure.Figure:
    """Log-y bars of the Fisher eigenvalues; a steep fall across decades is sloppiness.

    `noise`, one value per rank, marks how much finite-difference noise adds along each direction.
    """
    figure, axes = plt.subplots()
    real = table[table["eigenvalue"] > NUMERIC_ZERO * table["eigenvalue"].max()]
    real.plot.bar(x="rank", y="eigenvalue", logy=True, legend=False, ax=axes)
    if noise is not None:
        shown = np.asarray(noise, dtype=float)[real.index.to_numpy()]
        axes.plot(
            range(len(shown)),
            shown,
            "_",
            color="black",
            markersize=14,
            markeredgewidth=2.5,
            label="noise floor (half block difference)",
        )
        axes.legend()
    dropped = len(table) - len(real)
    axes.set_xlabel(
        "Eigen-direction rank"
        + (f" ({dropped} more are zero to round-off, not drawn)" if dropped else "")
    )
    axes.set_ylabel("Fisher eigenvalue (log scale)")
    axes.set_title(
        f"n = {n_episodes} episodes; top-direction agreement "
        f"{cos_blocks:.2f} (blocks), {cos_steps:.2f} (steps)"
    )
    return figure


def plot_loadings(table: pd.DataFrame) -> mpl.figure.Figure:
    """Heatmap of genes by direction, coloured by loading on a symmetric scale."""
    grid = table.pivot(index="gene", columns="direction", values="loading")
    grid = grid.loc[table["gene"].unique()]
    figure, axes = plt.subplots()
    limit = max(float(np.abs(grid.to_numpy()).max()), 1e-12)
    image = axes.imshow(grid.to_numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    axes.set_xticks(range(grid.shape[1]), [f"{direction}" for direction in grid.columns])
    axes.set_yticks(range(grid.shape[0]), grid.index)
    axes.set_xlabel("Eigen-direction rank")
    axes.set_ylabel("Gene")
    figure.colorbar(image, ax=axes, label="Loading on the direction (unit vector)")
    return figure


def plot_flip_effects(table: pd.DataFrame) -> mpl.figure.Figure:
    """Horizontal bars of the decision change from flipping a gene, with the 1 SE line."""
    shown = table.assign(label=table["gene"] + " -> " + table["flipped_to"].astype(str))
    figure, axes = plt.subplots()
    shown.plot.barh(x="label", y="rms_z", legend=False, ax=axes)
    line = axes.axvline(1.0, color="black", linestyle="--", label="1 SE")
    axes.set_xlabel("RMS z of the decision change (SE units); no bar means no change")
    axes.set_ylabel("Gene flipped to value")
    axes.legend(handles=[line])
    return figure


def plot_feature_sensitivity(
    table: pd.DataFrame,
    direction_vector: pd.Series,
    n_episodes: int,
    block_tables: Sequence[pd.DataFrame] = (),
) -> mpl.figure.Figure:
    """Per-round response of each feature along one direction.

    Each `block_tables` entry is one seed block's Jacobian table; the band spans the blocks.
    """
    response = direction_response(table, direction_vector)
    wide = response.pivot(index="round", columns="feature", values="response")
    figure, axes = plt.subplots()
    wide.plot(ax=axes)
    if block_tables:
        blocks = [
            direction_response(block, direction_vector)
            .pivot(index="round", columns="feature", values="response")
            .reindex_like(wide)
            for block in block_tables
        ]
        low = np.minimum.reduce([block.to_numpy() for block in blocks])
        high = np.maximum.reduce([block.to_numpy() for block in blocks])
        for column, line in zip(range(wide.shape[1]), axes.get_lines(), strict=False):
            axes.fill_between(
                wide.index,
                low[:, column],
                high[:, column],
                color=line.get_color(),
                alpha=0.2,
                linewidth=0,
            )
    axes.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes.set_xlabel("Round")
    axes.set_xticks(wide.index)
    axes.set_ylabel("Change in feature share\nper unit theta along the direction")
    axes.set_title(
        f"n = {n_episodes} episodes"
        + ("; band = range of the two seed blocks" if block_tables else "")
    )
    axes.legend(title="Feature", fontsize="small", loc="center left", bbox_to_anchor=(1.0, 0.5))
    return figure


def load_level1(run_path: Path | str) -> dict[str, Any]:
    """Read a Level 1 run: `arrays`, `config`, and the medoid, g1, genes and flip records."""
    root = Path(run_path)
    with np.load(root / LEVEL1_FILE) as stored:
        arrays = {key: stored[key] for key in stored.files}
    records = read_jsonl(root / eval_file("level1"))
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_kind.setdefault(record["kind"], []).append(record)
    config_file = root / "config.yaml"
    config = yaml.safe_load(config_file.read_text()) if config_file.exists() else {}
    return {
        "config": config,
        "medoid": by_kind.get("medoid", [{}])[-1],
        "arrays": arrays,
        "g1": by_kind["g1"][-1],
        "genes": by_kind.get("genes", [{}])[-1],
        "flips": by_kind.get("flip", []),
    }


def load_emulator_run(run_path: Path | str) -> dict[str, Any]:
    """Read an emulator run: arrays, config, the rebuilt `emulator`, and the fit/g2/g3 records.

    Also its prediction and theta-Jacobian at the center (the medoid), the two things G2 and G3 use.
    """
    root = Path(run_path)
    with np.load(root / EMULATOR_FILE) as stored:
        arrays = {key: stored[key] for key in stored.files}
    records = read_jsonl(root / eval_file("emulator"))
    by_kind = {record["kind"]: record for record in records}
    weight_keys = sorted(key for key in arrays if key.startswith("weights_"))
    emulator = Emulator(
        weights=tuple(arrays[key] for key in weight_keys),
        theta_center=arrays["theta_center"],
        y_center=arrays["y_center"],
        y_scale=arrays["y_scale"],
        labels=tuple(arrays["labels"].tolist()),
        param_names=tuple(arrays["param_names"].tolist()),
    )
    config_file = root / "config.yaml"
    config = yaml.safe_load(config_file.read_text()) if config_file.exists() else {}
    return {
        "arrays": arrays,
        "config": config,
        "emulator": emulator,
        "prediction_at_center": predict(emulator, emulator.theta_center[None, :])[0],
        "jacobian_at_center": jacobian(emulator, emulator.theta_center),
        "fit": by_kind["fit"],
        "g2": by_kind["g2"],
        "g3": by_kind["g3"],
    }


def noise_ceiling(targets: np.ndarray, se: np.ndarray, n_level1: int, n_target: int) -> np.ndarray:
    """R^2 a perfect emulator would reach per coordinate: 1 - SE^2_genome / var(targets).

    The Level 1 SE is over `n_level1` episodes, so its per-episode variance is SE^2 * n_level1, and
    a genome measured on `n_target` episodes has SE^2_genome = SE^2 * n_level1 / n_target. The same
    value is used for every genome (it is the medoid's), and var is over the rows given (ddof 0,
    as in the held-out R^2). NaN where the targets are constant.
    """
    values = np.asarray(targets, dtype=float)
    genome_variance = np.asarray(se, dtype=float) ** 2 * n_level1 / n_target
    spread = values.var(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(spread > 0, 1.0 - genome_variance / spread, np.nan)


def emulator_fit_table(
    holdout_r2: np.ndarray, labels: Sequence[str], ceiling: np.ndarray
) -> pd.DataFrame:
    """One row per kept coordinate: its held-out R^2 and noise ceiling, with round and feature."""
    if not len(holdout_r2) == len(labels) == len(ceiling):
        raise ValueError(
            f"{len(holdout_r2)} R^2 values, {len(labels)} labels and {len(ceiling)} ceilings differ"
        )
    heads = [label.split(".", 1) for label in labels]
    return pd.DataFrame(
        {
            "coordinate": list(labels),
            "round": [int(head.removeprefix("r")) for head, _ in heads],
            "feature": [feature for _, feature in heads],
            "holdout_r2": np.asarray(holdout_r2, dtype=float),
            "noise_ceiling": np.asarray(ceiling, dtype=float),
        }
    )


def plot_emulator_fit(table: pd.DataFrame, n_genomes: int) -> mpl.figure.Figure:
    """Held-out R² per feature (box over rounds) against each feature's noise ceiling.

    The red mark is the median ceiling over rounds and its line the range over rounds. A median
    below 0 means the target noise exceeds the target spread, so it is not estimable: it is drawn
    as a triangle on the bottom edge instead of at its value, and the y-axis is clipped.
    """
    features = list(dict.fromkeys(table["feature"]))
    wide = table.pivot(index="round", columns="feature", values="holdout_r2")[features]
    spread = table.groupby("feature")["noise_ceiling"].agg(["min", "median", "max"]).loc[features]
    positions = np.arange(1, len(features) + 1)
    figure, axes = plt.subplots(figsize=(9, 5))
    wide.plot.box(ax=axes, rot=30)
    axes.set_xticklabels(features, ha="right")
    axes.set_ylim(CEILING_FLOOR - 0.05, 1.05)
    valid = spread["median"] >= 0
    axes.vlines(
        positions[valid], spread["min"][valid].clip(lower=CEILING_FLOOR), spread["max"][valid],
        color="red", linewidth=1.2,
    )
    axes.plot(
        positions[valid], spread["median"][valid], "_", color="red", markersize=24,
        markeredgewidth=2.5, label="noise ceiling: median (line = range over rounds)",
    )
    axes.plot(
        positions[~valid], np.full((~valid).sum(), CEILING_FLOOR), "v", color="red", markersize=10,
        label="median ceiling below 0: not estimable (target noise > target spread)",
    )
    axes.axhline(1.0, color="black", linestyle=":", linewidth=0.8)
    axes.set_xlabel("Decision feature (each box spans the rounds)")
    axes.set_ylabel("Held-out R²")
    axes.set_title(
        f"{n_genomes} held-out genomes; n = {wide.shape[0]} rounds per box; "
        f"axis clipped below {CEILING_FLOOR:g}"
    )
    axes.legend(loc="lower left", fontsize="small")
    return figure


def g2_precision_diagnosis(
    prediction: np.ndarray,
    first_target: np.ndarray,
    level1_mean: np.ndarray,
    level1_se: np.ndarray,
    n_level1: int,
    n_target: int,
) -> dict[str, float]:
    """G2's 2 SE bar for one independent `n_target`-game measurement, beside the emulator's gap.

    Against Level 1's mean (SE over `n_level1` games), one independent `n_target`-game mean differs
    by SD sqrt(n_level1 / n_target + 1) Level 1 SE, so it lands within 2 SE with the probability in
    `expected_within_single_target`; `fraction_within_target` is the design's medoid row, one such
    measurement. This says nothing about the emulator, which pools many genomes: its own gap
    (`emulator_gap_*`; `_raw` is in decision units, shares of the budget) is not explained by it.
    """
    se = np.asarray(level1_se, dtype=float)
    gap = np.abs(np.asarray(prediction, dtype=float) - np.asarray(level1_mean, dtype=float))
    mean = np.asarray(level1_mean, dtype=float)
    target_gap = np.abs(np.asarray(first_target, dtype=float) - mean)
    noise_sd = float(np.sqrt(n_level1 / n_target + 1.0))
    return {
        "noise_sd_in_se": noise_sd,
        "expected_within_single_target": math.erf(G2_SE_MULTIPLE / (noise_sd * math.sqrt(2))),
        "fraction_within_target": float((target_gap <= G2_SE_MULTIPLE * se).mean()),
        "fraction_within_emulator": float((gap <= G2_SE_MULTIPLE * se).mean()),
        "emulator_gap_median_se": float(np.median(gap / se)),
        "emulator_gap_max_se": float(np.max(gap / se)),
        "emulator_gap_median_raw": float(np.median(gap)),
        "emulator_gap_max_raw": float(np.max(gap)),
    }


def emulator_jacobian_table(
    emulator_jac: np.ndarray,
    measured_a: np.ndarray,
    measured_b: np.ndarray,
    labels: Sequence[str],
    readable_names: Sequence[str],
) -> pd.DataFrame:
    """Long form: the emulator's and the measured theta-sensitivity of each coordinate to each gene.

    `measured` is the mean of the two seed blocks; `measured_noise` is half their difference,
    the same size as the pooled estimate's noise.
    """
    shape = (len(labels), len(readable_names))
    arrays = [np.asarray(jac, dtype=float) for jac in (emulator_jac, measured_a, measured_b)]
    if any(array.shape != shape for array in arrays):
        raise ValueError(f"every Jacobian must be {shape}; got {[array.shape for array in arrays]}")
    emulated, first, second = arrays
    rows = [
        {
            "coordinate": label,
            "gene": gene,
            "measured": float((first[row, column] + second[row, column]) / 2),
            "measured_noise": float(abs(first[row, column] - second[row, column]) / 2),
            "emulator": float(emulated[row, column]),
        }
        for row, label in enumerate(labels)
        for column, gene in enumerate(readable_names)
    ]
    return pd.DataFrame(rows)


def plot_emulator_jacobian(table: pd.DataFrame, cos_top: float) -> mpl.figure.Figure:
    """Emulator against measured sensitivity per coordinate and gene, with a fit through the origin.

    The x bars are half the gap between the two seed blocks (a noise scale, not an SE).
    """
    measured, emulated = table["measured"].to_numpy(), table["emulator"].to_numpy()
    slope = float((measured * emulated).sum() / (measured**2).sum())
    figure, axes = plt.subplots()
    axes.errorbar(
        measured, emulated, xerr=table["measured_noise"], fmt="o", markersize=3, alpha=0.5,
        elinewidth=0.5,
        label=f"n = {len(table)} coordinate x gene points (bar = half block-to-block gap)",
    )
    low = float(min(measured.min(), emulated.min()))
    high = float(max(measured.max(), emulated.max()))
    axes.plot([low, high], [low, high], color="black", linestyle="--", label="identity")
    axes.plot(
        [low, high], [slope * low, slope * high], color="red",
        label=f"fit through origin, slope {slope:.2f}",
    )
    axes.set_xlabel("Measured sensitivity (decision share per unit theta)")
    axes.set_ylabel("Emulator sensitivity (decision share per unit theta)")
    axes.set_title(f"Top Fisher direction agreement (G3 cosine) = {cos_top:.3f}")
    axes.legend(loc="lower right", fontsize="x-small")
    return figure
