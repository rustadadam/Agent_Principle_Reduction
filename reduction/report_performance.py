"""Does behaviour carry performance on fresh data: tables, the registered verdicts, and plots.

Tables are tested DataFrames built from `performance.npz`; `verdicts` reads only the tables.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from reduction.behaviour import (
    cv_r2,
    drop_one_loss,
    final_value,
    group_r2,
    phase_summary,
)

PERFORMANCE_FILE = "performance.npz"
NATIVE_POOL = "literature"
BEHAVIOURS = (
    "give", "take", "give_to_last_givers", "give_to_last_partners",
    "take_from_last_attackers", "take_from_richer", "give_concentration",
)
SIDES = {
    "give": "give", "give_to_last_givers": "give", "give_to_last_partners": "give",
    "give_concentration": "give",
    "take": "take", "take_from_last_attackers": "take", "take_from_richer": "take",
}
STYLE_GENE = "defendFriendMultiplier"
# Registered thresholds (Stage 1b predictions).
P1_MIN_R2 = 0.90
P1_MIN_GAP = 0.05
P2_MIN_GAP = 0.20
P3_MAX_LOSS = 0.01
# Guards a gap sitting exactly on its threshold against float subtraction error.
_DECIMALS = 12


def _load_pool(run_path: Path | str) -> dict[str, Any]:
    """Design genes, behaviour summaries and final popularity of one performance run."""
    with np.load(Path(run_path) / PERFORMANCE_FILE) as stored:
        design, genes = stored["design"], stored["genes"].tolist()
        targets, labels = stored["targets"], stored["labels"].tolist()
    behaviour, names = phase_summary(targets, labels, BEHAVIOURS)
    return {
        "genes": design.astype(float), "gene_names": genes,
        "behaviour": behaviour, "behaviour_names": names,
        "popularity": final_value(targets, labels),
    }


def pool_sizes(runs: Mapping[str, Path]) -> dict[str, str]:
    """Per pool, `n = <genomes> genomes x <games> games` from the stored design and config."""
    sizes = {}
    for pool, path in runs.items():
        with np.load(Path(path) / PERFORMANCE_FILE) as stored:
            genomes = len(stored["design"])
        config = yaml.safe_load((Path(path) / "config.yaml").read_text())
        games = config["performance_seeds"] * len(config["focal_seats"])
        sizes[pool] = f"n = {genomes:,} genomes x {games} games"
    return sizes


def r2_table(runs: Mapping[str, Path]) -> pd.DataFrame:
    """One row per pool x predictors (genes, behaviour) x model (ridge, boosted): `r2`."""
    rows = []
    for pool, path in runs.items():
        data = _load_pool(path)
        for predictors in ("genes", "behaviour"):
            for model in ("ridge", "boosted"):
                score = cv_r2(data[predictors], data["popularity"], model)
                rows.append({"pool": pool, "predictors": predictors, "model": model, "r2": score})
    return pd.DataFrame(rows, columns=["pool", "predictors", "model", "r2"])


def single_table(runs: Mapping[str, Path]) -> pd.DataFrame:
    """One row per pool x behaviour: `side` and the boosted R² of that behaviour over all phases."""
    rows = []
    groups = {feature: [feature] for feature in BEHAVIOURS}
    for pool, path in runs.items():
        data = _load_pool(path)
        scores = group_r2(
            data["behaviour"], data["popularity"], data["behaviour_names"], groups, "boosted"
        )
        rows += [
            {"pool": pool, "feature": feature, "side": SIDES[feature], "r2": scores[feature]}
            for feature in BEHAVIOURS
        ]
    return pd.DataFrame(rows, columns=["pool", "feature", "side", "r2"])


def gene_drop_table(runs: Mapping[str, Path]) -> pd.DataFrame:
    """One row per pool x gene: the boosted R² lost when that gene is dropped from all 16."""
    rows = []
    for pool, path in runs.items():
        data = _load_pool(path)
        losses = drop_one_loss(
            data["genes"], data["popularity"], data["gene_names"], "boosted"
        )
        rows += [{"pool": pool, "gene": gene, "loss": loss} for gene, loss in losses.items()]
    return pd.DataFrame(rows, columns=["pool", "gene", "loss"])


def _r2_of(r2: pd.DataFrame, pool: str, predictors: str, model: str) -> float:
    match = r2[(r2["pool"] == pool) & (r2["predictors"] == predictors) & (r2["model"] == model)]
    if len(match) != 1:
        raise ValueError(f"expected one r2 row for {pool}/{predictors}/{model}, found {len(match)}")
    return float(match["r2"].iloc[0])


def _best_of(single: pd.DataFrame, pool: str, side: str) -> tuple[str, float]:
    rows = single[(single["pool"] == pool) & (single["side"] == side)]
    if rows.empty:
        raise ValueError(f"no {side}-side behaviour for pool {pool!r}")
    best = rows.loc[rows["r2"].idxmax()]
    return str(best["feature"]), float(best["r2"])


def verdicts(
    r2: pd.DataFrame, single: pd.DataFrame, gene_drop: pd.DataFrame, pool: str = NATIVE_POOL
) -> dict[str, dict[str, Any]]:
    """P1, P2 and P3 in the native pool, as registered; each holds `passed` and its numbers."""
    behaviour = _r2_of(r2, pool, "behaviour", "ridge")
    genes = _r2_of(r2, pool, "genes", "ridge")
    gap1 = round(behaviour - genes, _DECIMALS)
    give, give_r2 = _best_of(single, pool, "give")
    take, take_r2 = _best_of(single, pool, "take")
    gap2 = round(give_r2 - take_r2, _DECIMALS)
    style = gene_drop[(gene_drop["pool"] == pool) & (gene_drop["gene"] == STYLE_GENE)]
    if len(style) != 1:
        raise ValueError(f"expected one {STYLE_GENE} row for pool {pool!r}, found {len(style)}")
    loss = float(style["loss"].iloc[0])
    return {
        "P1": {
            "passed": bool(behaviour >= P1_MIN_R2 and gap1 >= P1_MIN_GAP),
            "behaviour_ridge": behaviour, "genes_ridge": genes, "gap": gap1,
        },
        "P2": {
            "passed": bool(gap2 >= P2_MIN_GAP),
            "best_give": give, "best_give_r2": give_r2,
            "best_take": take, "best_take_r2": take_r2, "gap": gap2,
        },
        "P3": {"passed": bool(loss < P3_MAX_LOSS), "gene": STYLE_GENE, "loss": loss},
    }


def _seed_row(data: dict[str, Any], pool: str, seed: int) -> dict[str, Any]:
    """The registered quantities of one pool under one fold shuffle, via `verdicts`."""
    target = data["popularity"]
    r2 = pd.DataFrame([
        {"pool": pool, "predictors": predictors, "model": "ridge",
         "r2": cv_r2(data[predictors], target, "ridge", seed)}
        for predictors in ("genes", "behaviour")
    ])
    groups = {feature: [feature] for feature in BEHAVIOURS}
    scores = group_r2(
        data["behaviour"], target, data["behaviour_names"], groups, "boosted", seed
    )
    single = pd.DataFrame([
        {"pool": pool, "feature": feature, "side": SIDES[feature], "r2": scores[feature]}
        for feature in BEHAVIOURS
    ])
    position = data["gene_names"].index(STYLE_GENE)
    without = np.delete(data["genes"], position, axis=1)
    loss = cv_r2(data["genes"], target, "boosted", seed) - cv_r2(without, target, "boosted", seed)
    drop = pd.DataFrame([{"pool": pool, "gene": STYLE_GENE, "loss": loss}])
    result = verdicts(r2, single, drop, pool)
    return {
        "pool": pool, "seed": seed,
        "behaviour_ridge": result["P1"]["behaviour_ridge"],
        "genes_ridge": result["P1"]["genes_ridge"],
        "p1_gap": result["P1"]["gap"], "p2_gap": result["P2"]["gap"],
        "best_give": result["P2"]["best_give"], "best_take": result["P2"]["best_take"],
        "p3_loss": result["P3"]["loss"],
    }


def seed_table(runs: Mapping[str, Path], seeds: Sequence[int] = range(20)) -> pd.DataFrame:
    """Descriptive: each registered quantity per pool and fold seed; verdicts use seed 0."""
    rows = []
    for pool, path in runs.items():
        data = _load_pool(path)
        rows += [_seed_row(data, pool, seed) for seed in seeds]
    return pd.DataFrame(rows)


def seed_spread(table: pd.DataFrame) -> pd.DataFrame:
    """Per pool and quantity: mean, SD (ddof = 1), min and max over the fold-shuffle seeds."""
    quantities = ["behaviour_ridge", "genes_ridge", "p1_gap", "p2_gap", "p3_loss"]
    long = table.melt(id_vars="pool", value_vars=quantities, var_name="quantity")
    spread = long.groupby(["pool", "quantity"], sort=False)["value"].agg(
        mean="mean", sd="std", min="min", max="max"
    )
    return spread.reset_index()


def plot_r2(table: pd.DataFrame, sizes: Mapping[str, str]) -> mpl.figure.Figure:
    """Grouped bars of cross-validated R² (predictors x model), one panel per pool."""
    pools = list(dict.fromkeys(table["pool"]))
    figure, axes = plt.subplots(1, len(pools), sharey=True, squeeze=False)
    for axis, pool in zip(axes[0], pools, strict=True):
        wide = table[table["pool"] == pool].pivot(index="predictors", columns="model", values="r2")
        wide.loc[["genes", "behaviour"], ["ridge", "boosted"]].plot.bar(
            ax=axis, rot=0, legend=False
        )
        axis.set_ylim(0, 1)
        axis.set_xlabel("Predictors")
        axis.set_title(f"{pool} pool\n{sizes[pool]}", fontsize="small")
    if NATIVE_POOL in pools:
        # The P1 floor applies to the ridge behaviour bar (the left bar of the second group).
        native = axes[0][pools.index(NATIVE_POOL)]
        native.hlines(
            P1_MIN_R2, 0.75, 1.0, color="black", linestyle="--", linewidth=1.2,
            label="P1 floor 0.90 (ridge, behaviour, native pool)",
        )
    axes[0][0].set_ylabel("Cross-validated R² of final popularity")
    axes[0][0].legend(
        title="Model", fontsize="small", loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2
    )
    return figure


def plot_single(table: pd.DataFrame, sizes: Mapping[str, str]) -> mpl.figure.Figure:
    """Horizontal bars of the R² of each behaviour alone, give side and take side coloured."""
    pools = list(dict.fromkeys(table["pool"]))
    colours = {"give": "C0", "take": "C3"}
    figure, axes = plt.subplots(
        1, len(pools), sharex=True, sharey=True, squeeze=False, figsize=(4 * len(pools) + 2, 4)
    )
    order = table[table["pool"] == pools[0]].sort_values("r2")["feature"].tolist()
    for axis, pool in zip(axes[0], pools, strict=True):
        rows = table[table["pool"] == pool].set_index("feature").loc[order]
        axis.barh([name.replace("_", " ") for name in order], rows["r2"],
                  color=[colours[side] for side in rows["side"]])
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_xlabel("Cross-validated R² from this behaviour alone", fontsize="small")
        axis.set_title(f"{pool} pool, {sizes[pool]}", fontsize="small")
    axes[0][0].set_xlim(min(0.0, table["r2"].min()) - 0.02, 1)
    handles = [mpl.patches.Patch(color=colour, label=f"{side} side")
               for side, colour in colours.items()]
    axes[0][-1].legend(handles=handles, fontsize="small", loc="lower right")
    return figure
