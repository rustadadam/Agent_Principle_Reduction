"""Fidelity-ladder tables and figures. Tables are tested DataFrames; plots are thin pandas calls."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from core.metrics import eval_file, read_jsonl

from reduction.fidelity import PASS_FRACTION, SE_MULTIPLE, reduced_step, step_verdict

FIDELITY_COLUMNS = [
    "genome_index", "step", "n_params", "fraction_within", "popularity_z", "identical",
]
STEP_COLUMNS = [
    "n_params", "median", "q25", "q75", "median_low", "median_high", "n_below", "n_identical",
    "passes",
]
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


def fidelity_table(run_path: Path | str) -> pd.DataFrame:
    """One row per genome x step, from the `fidelity` records the stage logs."""
    records = read_jsonl(Path(run_path) / eval_file("fidelity"))
    rows = [record for record in records if record["kind"] == "fidelity"]
    if not rows:
        raise ValueError(f"no fidelity records in {run_path}")
    frame = pd.DataFrame(rows)[FIDELITY_COLUMNS]
    return frame.sort_values(["genome_index", "step"]).reset_index(drop=True)


def median_interval(
    values: Sequence[float], seed: int = BOOTSTRAP_SEED, resamples: int = BOOTSTRAP_RESAMPLES
) -> tuple[float, float]:
    """Descriptive 95% percentile interval of the median over genomes, resampling genomes."""
    sample = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(sample), size=(resamples, len(sample)))
    low, high = np.percentile(np.median(sample[picks], axis=1), [2.5, 97.5])
    return float(low), float(high)


def step_table(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per step: the verdict over genomes, a descriptive interval, and unchanged genomes.

    `passes` is the registered plain median; `median_low`/`median_high` never enter it.
    """
    rows = {}
    for step, group in frame.groupby("step", sort=True):
        verdict = step_verdict(group["fraction_within"].tolist())
        low, high = median_interval(group["fraction_within"].tolist())
        rows[step] = {
            "n_params": int(group["n_params"].iloc[0]),
            "median": verdict["median"],
            "q25": verdict["q25"],
            "q75": verdict["q75"],
            "median_low": low,
            "median_high": high,
            "n_below": verdict["n_below"],
            "n_identical": int(group["identical"].sum()),
            "passes": verdict["passes"],
        }
    table = pd.DataFrame.from_dict(rows, orient="index", columns=STEP_COLUMNS)
    table.index.name = "step"
    return table


def _by_step(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Genomes as rows, steps as columns, in step order."""
    return frame.pivot(index="genome_index", columns="step", values=column)


def _parameter_labels(frame: pd.DataFrame) -> list[str]:
    counts = frame.groupby("step")["n_params"].first().sort_index()
    return [str(count) for count in counts]


def plot_fidelity_ladder(
    frame: pd.DataFrame,
    title: str | None = None,
    show_parameter_counts: bool = True,
    stop_at_first_failure: bool = False,
) -> mpl.figure.Figure:
    """Share of coordinates within 2 paired SE per step: genomes thin, median bold with IQR."""
    if stop_at_first_failure:
        all_verdicts = step_table(frame)
        failures = all_verdicts.index[~all_verdicts["passes"]]
        if len(failures):
            frame = frame.loc[frame["step"] <= failures[0]].copy()
    wide = _by_step(frame, "fraction_within")
    verdicts = step_table(frame)
    figure, axes = plt.subplots()
    wide.T.plot(ax=axes, color="grey", linewidth=0.5, alpha=0.6, legend=False)
    positions = verdicts.index.to_numpy()
    axes.fill_between(
        positions, verdicts["q25"], verdicts["q75"], color="C0", alpha=0.25, linewidth=0
    )
    (median,) = axes.plot(positions, verdicts["median"], color="C0", linewidth=2.5)
    below = verdicts["median"] - verdicts["median_low"]
    above = verdicts["median_high"] - verdicts["median"]
    axes.errorbar(
        positions, verdicts["median"], yerr=[below, above],
        fmt="none", ecolor="black", capsize=4, linewidth=1.2,
    )
    line = axes.axhline(PASS_FRACTION, color="black", linestyle="--")
    last = reduced_step(verdicts["passes"].tolist())
    reduced = "none passes" if last < 0 else f"{verdicts['n_params'].iloc[last]} parameters"
    labels = _parameter_labels(frame) if show_parameter_counts else [""] * len(positions)
    axes.set_xticks(positions, labels)
    axes.set_ylim(0, 1.02)
    xlabel = "Free decision parameters remaining (reduction increases →)"
    axes.set_xlabel(xlabel if show_parameter_counts else "Successive reduction steps →")
    axes.set_ylabel(f"Behaviour fidelity (within {SE_MULTIPLE:g} paired SE)")
    detail = f"n = {len(wide)} genomes; band = IQR; bars = descriptive 95% bootstrap of the median"
    if show_parameter_counts:
        detail += f"; reduced model: {reduced}"
    if title:
        figure.suptitle(title, fontsize="medium")
        axes.set_title(detail, fontsize="x-small", pad=6)
        figure.subplots_adjust(top=0.76)
    else:
        axes.set_title(detail, fontsize="small")
    axes.legend(
        [median, line], ["median over genomes", f"{PASS_FRACTION:.2f} threshold"],
        loc="lower left", fontsize="small",
    )
    return figure


def plot_fidelity_popularity(frame: pd.DataFrame) -> mpl.figure.Figure:
    """Paired z of final relative popularity per step, one box over genomes, lines at +-2."""
    wide = _by_step(frame, "popularity_z")
    infinite = int((~np.isfinite(wide.to_numpy())).sum())
    figure, axes = plt.subplots()
    wide.replace([np.inf, -np.inf], np.nan).plot.box(ax=axes)
    for bound in (-SE_MULTIPLE, SE_MULTIPLE):
        axes.axhline(bound, color="black", linestyle="--", linewidth=0.8)
    axes.set_xticklabels(_parameter_labels(frame))
    axes.set_xlabel("Free parameters left")
    axes.set_ylabel("Paired z of final popularity (reduced - own)")
    note = f"; {infinite} non-finite z not drawn" if infinite else ""
    axes.set_title(f"Descriptive; n = {len(wide)} genomes per box{note}")
    return figure
