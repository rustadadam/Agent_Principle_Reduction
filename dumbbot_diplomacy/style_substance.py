"""Style versus substance per knob: how far one population SD moves behaviour, and performance.

Level 1 has no performance coordinate, so the performance move is a global slope: genome-mean
final centres regressed on the design's θ over a fresh pool (no game noise in the regressors),
times the knob's population SD. Both axes are put on one base, the pool's SE of a genome's
63-game mean, so they compare: behaviour as a norm over Level 1's kept coordinates and as an RMS
per coordinate (the RMS is the like-for-like partner of one performance coordinate). The
behaviour move is local (Level 1's small steps); the slope is global over the design's range.
"""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reduction.footprint import knob_effects

from dumbbot_diplomacy.footprint_analysis import Natural, pool_coordinate_se

PERFORMANCE_LABEL = "r99.final_centres"


def genome_means(arrays: Mapping[str, np.ndarray]) -> tuple[np.ndarray, float]:
    """Each genome's mean final centres, and the SE of such a mean (games per genome pooled)."""
    labels = [str(label) for label in np.asarray(arrays["labels"])]
    outcome = np.asarray(arrays["values"], dtype=float)[:, :, labels.index("final_centres")]
    games = np.isfinite(outcome).sum(axis=1)
    if np.any(games < 2):
        raise ValueError("a genome has fewer than two games with an outcome")
    variance = np.nanvar(outcome, axis=1, ddof=1)
    return np.nanmean(outcome, axis=1), float(np.sqrt(np.mean(variance / games)))


def theta_slopes(design: np.ndarray, outcome: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS slopes of `outcome` on the design's θ columns (with an intercept), and their SEs."""
    design = np.asarray(design, dtype=float)
    if len(design) != len(outcome) or len(design) <= design.shape[1] + 1:
        raise ValueError(f"{len(design)} genomes, {len(outcome)} outcomes, {design.shape[1]} knobs")
    matrix = np.column_stack([np.ones(len(design)), design])
    coefficients, _, _, _ = np.linalg.lstsq(matrix, outcome, rcond=None)
    residual = outcome - matrix @ coefficients
    variance = residual @ residual / (len(outcome) - matrix.shape[1])
    covariance = variance * np.linalg.inv(matrix.T @ matrix)
    return coefficients[1:], np.sqrt(np.diag(covariance)[1:])


def outcome_scales(arrays: Mapping[str, np.ndarray]) -> dict[str, float]:
    """The genome-mean SD of final centres across genomes, and the SE of one genome's mean."""
    means, outcome_se = genome_means(arrays)
    return {"genome_sd": float(means.std(ddof=1)), "genome_mean_se": outcome_se}


def style_substance_table(natural: Natural, arrays: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """One row per knob, per population SD of the knob, in SE units of the pool's genome means.

    `behaviour_norm` is the norm over Level 1's kept coordinates; `behaviour_rms` is that norm over
    the square root of their count. `noise_norm` and `noise_rms` are the same for half the gap
    between Level 1's two seed blocks, the noise the move carries. `performance_move` is the global
    slope times SD over the SE of a genome mean, with its SE; `performance_centres` is the same
    in supply centres.
    """
    outcome, outcome_se = genome_means(arrays)
    slopes, slope_se = theta_slopes(np.asarray(arrays["design"], dtype=float), outcome)
    se = np.append(pool_coordinate_se(arrays, natural.labels), outcome_se)
    if np.any(se <= 0):
        raise ValueError("a kept coordinate has no variance across the pool's games")
    labels = [*natural.labels, PERFORMANCE_LABEL]
    centres = slopes * natural.sd

    def stacked(jac: np.ndarray) -> np.ndarray:
        return np.vstack([jac, centres])

    norm, found = knob_effects(stacked(natural.pooled), se, labels, PERFORMANCE_LABEL)
    noise, _ = knob_effects(
        stacked((natural.blocks[0] - natural.blocks[1]) / 2.0), se, labels, PERFORMANCE_LABEL
    )
    if not np.allclose(found, centres / outcome_se):
        raise ValueError("the performance row of knob_effects differs from slope x SD / SE")
    root = np.sqrt(len(natural.labels))
    return pd.DataFrame(
        {
            "knob": natural.knobs,
            "population_sd": natural.sd,
            "behaviour_norm": norm,
            "behaviour_rms": norm / root,
            "noise_norm": noise,
            "noise_rms": noise / root,
            "clears_noise": norm > noise,
            "slope_per_theta": slopes,
            "slope_se": slope_se,
            "slope_over_se": slopes / slope_se,
            "performance_move": centres / outcome_se,
            "performance_move_se": slope_se * natural.sd / outcome_se,
            "performance_centres": centres,
            "performance_centres_se": slope_se * natural.sd,
            "n_genomes": len(outcome),
        }
    )


def plot_style_substance(table: pd.DataFrame, note: str) -> mpl.figure.Figure:
    """RMS behaviour move (log) against the global performance move, one numbered point per knob,
    each with its own noise level marked."""
    plotted = table[table["behaviour_norm"] > 0].reset_index(drop=True)
    figure, axis = plt.subplots(figsize=(11, 5.5))
    axis.axhline(0, color="black", linewidth=0.8, label="No performance effect")
    axis.errorbar(
        plotted["behaviour_rms"], plotted["performance_move"],
        yerr=1.96 * plotted["performance_move_se"], fmt="o", color="C0", ecolor="0.6",
        label="Knob (bars: 95% interval of the slope)",
    )
    axis.scatter(plotted["noise_rms"], plotted["performance_move"], marker="|", s=250,
                 color="C3", zorder=3, label="Same knob's noise level in its behaviour move")
    for number, row in plotted.iterrows():
        axis.hlines(row["performance_move"], row["noise_rms"], row["behaviour_rms"],
                    color="C3", linewidth=0.6, alpha=0.5)
        axis.annotate(str(number + 1), (row["behaviour_rms"], row["performance_move"]),
                      textcoords="offset points", xytext=(6, 4), fontsize="small")
    key = "\n".join(
        f"{number + 1}  {name.replace('dumbbot_', '').replace('_', ' ')}"
        for number, name in enumerate(plotted["knob"])
    )
    figure.text(0.76, 0.5, key, fontsize="x-small", va="center", family="monospace")
    axis.set_xscale("log")
    axis.set_xlabel("Behaviour move per population SD, RMS per coordinate (genome-mean SE, log)")
    axis.set_ylabel("Performance move per population SD (SE of a genome mean)")
    axis.legend(fontsize="x-small", loc="upper left")
    caption = (
        f"{note}. Both axes use the pool's SE of a 63-game genome mean. Behaviour is local "
        "(Level 1 steps of 5% and 10%); performance is a global slope over the design (about "
        "+/-0.5 log units around the default), so the scopes differ."
    )
    absent = table.loc[table["behaviour_norm"] <= 0, "knob"].tolist()
    if absent:
        caption += f" No behaviour effect, not drawn: {', '.join(absent)}."
    figure.text(0.01, 0.005, caption, fontsize="x-small", va="bottom", wrap=True)
    figure.tight_layout(rect=(0, 0.07, 0.75, 1))
    return figure
