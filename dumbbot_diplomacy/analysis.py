"""Level 1 analysis for DumbBot: the spectrum table, the G1 verdict, and the ladder order.

Tables are DataFrames over a loaded Level 1 run (`reduction.report.load_level1`); the two plots
are thin pandas calls on them. Everything reads the pooled Jacobian at the run's first step.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reduction.report import NUMERIC_ZERO, noise_floor, spectrum_table
from reduction.sensitivity import g1_gate

from dumbbot_diplomacy.ladder_order import knob_loadings, load_loading_order, tie_key

TOP_FEATURES = 3
TOP_DIRECTIONS = 5
FEATURE_WORDS = {
    "hurt_share": "Hurt share of units",
    "keep_share": "Keep share of units",
    "retaliation": "Retaliation (hurt to last round's attackers)",
}
SIGNAL, NOISE, ZERO = "signal", "noise", "zero"


def episode_total(config: Mapping[str, Any]) -> int:
    """Games behind each coordinate mean: seed blocks x seeds per block x focal seats."""
    return config["seed_blocks"] * config["seeds_per_block"] * config["focal_seats"]


def first_step(arrays: Mapping[str, np.ndarray]) -> float:
    """The smallest step, the one the directions are read at."""
    return float(arrays["steps"][0])


def kept_features(arrays: Mapping[str, np.ndarray]) -> list[str]:
    """The feature of each kept coordinate (`r03.help_share` is `help_share`), in row order."""
    labels = np.asarray(arrays["labels"])[np.asarray(arrays["mask"], dtype=bool)]
    return [str(label).split(".", 1)[1] for label in labels]


def feature_shares(
    jac: np.ndarray, se: np.ndarray, features: list[str], direction: np.ndarray
) -> pd.Series:
    """Each feature's share of the Fisher energy along `direction`, over all its rounds.

    Coordinate i has energy (J v)_i^2 / se_i^2; they sum to the direction's eigenvalue.
    """
    energy = (np.asarray(jac, dtype=float) @ np.asarray(direction, dtype=float) / se) ** 2
    by_feature = pd.Series(energy).groupby(features, sort=False).sum()
    total = by_feature.sum()
    return by_feature / total if total > 0 else by_feature


def _status(eigenvalue: float, floor: float, largest: float) -> str:
    if eigenvalue <= NUMERIC_ZERO * largest:
        return ZERO
    return SIGNAL if eigenvalue > floor else NOISE


def level1_table(level1: Mapping[str, Any], top: int = TOP_FEATURES) -> pd.DataFrame:
    """One row per eigendirection: eigenvalue, share, floor, status, top knobs and features."""
    arrays, step = level1["arrays"], first_step(level1["arrays"])
    values, vectors = arrays[f"eigenvalues_pooled_s{step}"], arrays[f"eigenvectors_pooled_s{step}"]
    jac_a, jac_b = arrays[f"jac_theta_b0_s{step}"], arrays[f"jac_theta_b1_s{step}"]
    se, knobs, features = (
        arrays["center_se"],
        [str(k) for k in arrays["knobs"]],
        kept_features(arrays),
    )
    floor = noise_floor(jac_a, jac_b, se, vectors)
    table = spectrum_table(values).assign(noise_floor=floor)
    table["status"] = [
        _status(value, limit, values.max()) for value, limit in zip(values, floor, strict=True)
    ]
    table["above_noise"] = table["status"] == SIGNAL
    pooled = (jac_a + jac_b) / 2.0
    table["top_knobs"] = [
        _top_names(pd.Series(vectors[:, rank], index=knobs), top) for rank in range(len(values))
    ]
    table["top_features"] = [
        ""
        if state == ZERO
        else _top_names(feature_shares(pooled, se, features, vectors[:, rank]), top)
        for rank, state in enumerate(table["status"])
    ]
    return table


def _top_names(scores: pd.Series, top: int) -> str:
    leading = scores.reindex(scores.abs().sort_values(ascending=False).index).head(top)
    return "; ".join(f"{name} {score:+.2f}" for name, score in leading.items())


def g1_verdict(arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Gate G1 from the stored Fisher matrices: blocks at the first step, steps on the pooled J."""
    first, last = float(arrays["steps"][0]), float(arrays["steps"][-1])
    return g1_gate(
        arrays[f"fisher_b0_s{first}"],
        arrays[f"fisher_b1_s{first}"],
        arrays[f"fisher_pooled_s{first}"],
        arrays[f"fisher_pooled_s{last}"],
    )


def check_stored_g1(level1: Mapping[str, Any]) -> dict[str, Any]:
    """G1 recomputed here; raises if it differs from the verdict the run logged."""
    verdict = g1_verdict(level1["arrays"])
    logged = level1["g1"]
    if (
        verdict["g1_pass"] != logged["g1_pass"]
        or not np.isclose(
            [verdict["cos_blocks"], verdict["cos_steps"]],
            [logged["cos_blocks"], logged["cos_steps"]],
        ).all()
    ):
        raise ValueError(f"recomputed G1 {verdict} differs from the logged {logged}")
    return verdict


def feature_loadings(level1: Mapping[str, Any], directions: int = TOP_DIRECTIONS) -> pd.DataFrame:
    """Per direction and feature: share of the direction's energy, and its SE over the two blocks.

    Each block's Jacobian is read along the pooled direction. With two blocks the SE of their mean
    is half their gap.
    """
    arrays, step = level1["arrays"], first_step(level1["arrays"])
    vectors, se = arrays[f"eigenvectors_pooled_s{step}"], arrays["center_se"]
    features = kept_features(arrays)
    rows = []
    for direction in range(min(directions, vectors.shape[1])):
        first, second = (
            feature_shares(
                arrays[f"jac_theta_b{block}_s{step}"], se, features, vectors[:, direction]
            )
            for block in (0, 1)
        )
        for feature in first.index:
            rows.append(
                {
                    "direction": direction + 1,
                    "feature": feature,
                    "share": float((first[feature] + second[feature]) / 2),
                    "se": float(abs(first[feature] - second[feature]) / 2),
                }
            )
    return pd.DataFrame(rows)


def plot_feature_loadings(table: pd.DataFrame, n_episodes: int) -> mpl.figure.Figure:
    """Grouped bars: the share of each top direction's energy carried by each feature."""
    shares = table.pivot(index="direction", columns="feature", values="share").rename(
        columns=FEATURE_WORDS
    )
    errors = table.pivot(index="direction", columns="feature", values="se").rename(
        columns=FEATURE_WORDS
    )
    figure, axes = plt.subplots(figsize=(9, 5))
    shares.plot.bar(yerr=errors, ax=axes, rot=0, capsize=2)
    axes.set_xlabel("Eigen-direction rank")
    axes.set_ylabel("Share of the direction's Fisher energy")
    axes.set_title(f"n = {n_episodes} episodes; bars = SE over the two seed blocks")
    axes.legend(
        title="Behaviour feature", fontsize="small", loc="center left", bbox_to_anchor=(1.0, 0.5)
    )
    return figure


def ladder_order_step(level1_npz: Path | str) -> tuple[tuple[str, ...], pd.DataFrame]:
    """The fidelity ladder's order from a Level 1 run, and each knob's loading beside it.

    The order is `load_loading_order` unchanged; the table is built apart and must agree with it.
    """
    order = load_loading_order(level1_npz)
    with np.load(level1_npz) as data:
        step = float(data["steps"][0])
        loadings = knob_loadings(
            data[f"jac_theta_b0_s{step}"], data[f"jac_theta_b1_s{step}"], data["center_se"]
        )
        names = [str(name) for name in data["knobs"]]
    table = pd.DataFrame({"knob": names, "loading": loadings, "tie_key": tie_key(loadings)})
    table = (
        table.sort_values("tie_key", kind="stable").drop(columns="tie_key").reset_index(drop=True)
    )
    table.insert(0, "held_at_step", np.arange(1, len(table) + 1))
    if tuple(table["knob"]) != order:
        raise ValueError(
            f"ladder order {order} differs from the loading table {tuple(table['knob'])}"
        )
    return order, table
