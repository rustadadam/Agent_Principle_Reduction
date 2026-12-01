"""Load the registered analysis's tables and draw its figures: the null and the genome pairs."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from core.paths import runs_root

from cross_game.analysis import OBSERVED, SCRAMBLED_LINKS
from cross_game.analysis_stage import (
    BINS_FILE,
    PAIRS_FILE,
    PROJECT_RUNS,
    TABLE_FILE,
    VERDICT_FILE,
)

NULL_FIGURE = "cross-game-null"
PAIRS_FIGURE = "cross-game-pairs"


def load_primary(run_id: str) -> dict[str, pd.DataFrame]:
    """The four tables of one `cross-game-primary` run, by name."""
    path = runs_root().joinpath(*PROJECT_RUNS, run_id)
    files = {"table": TABLE_FILE, "verdict": VERDICT_FILE, "pairs": PAIRS_FILE, "bins": BINS_FILE}
    return {name: pd.read_csv(path / file) for name, file in files.items()}


def genome_count(pairs: pd.DataFrame) -> int:
    """How many distinct genomes the pair table covers."""
    return len(set(pairs["genome_a"]) | set(pairs["genome_b"]))


def plot_null(table: pd.DataFrame, verdict: pd.DataFrame) -> mpl.figure.Figure:
    """Histogram of the link-scrambled r with the observed r, the 95th percentile and the CI."""
    row = verdict.iloc[0]
    nulls = table[table["kind"] == SCRAMBLED_LINKS]
    observed = float(table.loc[table["kind"] == OBSERVED, "r"].iloc[0])
    figure, axes = plt.subplots(figsize=(6.5, 4))
    nulls["r"].plot.hist(bins=40, ax=axes, color="0.7", label="Scrambled pairings")
    axes.axvline(observed, color="C3", label="Real pairing")
    axes.axvline(row["null_p95"], color="k", linestyle="--", label="Scrambled 95th percentile")
    axes.axvline(0, color="0.4", linestyle=":", label="Zero")
    axes.axvspan(row["ci_low"], row["ci_high"], color="C3", alpha=0.12, label="Real 95% CI")
    axes.set_xlabel("Mantel correlation between principle distance and performance distance")
    axes.set_ylabel("Number of scrambles")
    axes.set_title("Do JHG principles predict Diplomacy performance? Real vs. scrambled pairings")
    axes.legend(fontsize=8, loc="upper right", framealpha=1)
    figure.tight_layout()
    return figure


def plot_pairs(pairs: pd.DataFrame, bins: pd.DataFrame, genomes: int) -> mpl.figure.Figure:
    """Pairs as points, the binned mean with its genome-bootstrap 95% band, a zero-slope line."""
    figure, axes = plt.subplots(figsize=(6.5, 4.5))
    pairs.plot.scatter(
        x="principle_distance", y="performance_distance", s=2, alpha=0.08, color="0.5", ax=axes
    )
    centre = bins["performance_distance"]
    errors = [centre - bins["ci_low"], bins["ci_high"] - centre]
    axes.errorbar(
        bins["principle_distance"], bins["performance_distance"], yerr=errors,
        color="C3", marker="o", label="Mean per bin, 95% bootstrap interval",
    )
    axes.axhline(
        pairs["performance_distance"].mean(), color="k", linestyle="--",
        label="No relation (overall mean)",
    )
    axes.set_xlabel("Principle distance (SD of retaliation and take-hurt, Euclidean)")
    axes.set_ylabel("Performance distance (gap in mean centre share)")
    axes.set_title(f"{genomes} genomes, {len(pairs)} pairs")
    axes.legend(fontsize=8)
    figure.tight_layout()
    return figure

