"""Load the intent-gap table and draw the figure: how much of each intent slot the orders carry."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from core.paths import runs_root

from cross_game.analysis_stage import PROJECT_RUNS
from cross_game.intent_gap_stage import SHARES_FILE

FIGURE = "cross-game-intent-gap"
SLOTS = {
    "help_share": "Help carried as help",
    "hurt_share": "Hurt carried as hurt",
    "keep_fallback_share": "Aimed weight that fell back to keep",
}


def load_shares(run_id: str) -> pd.DataFrame:
    """The per-genome slot shares of one `cross-game-intent-gap` run."""
    return pd.read_csv(runs_root().joinpath(*PROJECT_RUNS, run_id, SHARES_FILE))


def slot_summary(shares: pd.DataFrame) -> pd.DataFrame:
    """Per slot: the mean over genomes, the SD over genomes and the genomes counted."""
    columns = list(SLOTS)
    return pd.DataFrame({
        "slot": [SLOTS[name] for name in columns],
        "mean": [shares[name].mean() for name in columns],
        "sd": [shares[name].std() for name in columns],
        "genomes": [int(shares[name].notna().sum()) for name in columns],
    })


def plot_intent_gap(shares: pd.DataFrame, games: int) -> mpl.figure.Figure:
    """Mean share per slot with the genome spread (1 SD) as error bars and n on the figure."""
    summary = slot_summary(shares)
    figure, axes = plt.subplots(figsize=(6.5, 4))
    summary.plot.bar(x="slot", y="mean", yerr="sd", ax=axes, color="0.6", legend=False, capsize=4)
    axes.set_ylim(0, 1)
    axes.set_ylabel("Share of the slot's delivered weight (mean over genomes, bar = 1 SD)")
    axes.set_xlabel("")
    axes.tick_params(axis="x", rotation=15)
    counts = ", ".join(f"{row.genomes}" for row in summary.itertuples())
    axes.set_title(
        f"Exploratory: translator intent gap. Genomes per slot: {counts}; {games} games",
        fontsize=9,
    )
    figure.tight_layout()
    return figure
