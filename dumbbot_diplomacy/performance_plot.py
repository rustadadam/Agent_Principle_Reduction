"""The primary comparison drawn: cross-fit R² of behaviour and knobs against the matched ceiling."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes


def _bars(table: pd.DataFrame, model: str) -> list[list[float]]:
    """Lower and upper error lengths: the point to each end of its genome-bootstrap interval."""
    point = table[f"{model}_ridge"]
    return [(point - table[f"{model}_low"]).tolist(), (table[f"{model}_high"] - point).tolist()]


def plot_crossfit(table: pd.DataFrame, axes: Axes | None = None) -> Axes:
    """Bars of the cross-fit R² (fold seed 0) per pool and target, with 95% genome-bootstrap bars.

    `table` is `performance_table.comparison`. The dashed tick is the ceiling matched to the
    scored outcome halves; each group's text is the gap and its interval.
    """
    axes = axes or plt.subplots(figsize=(8, 4.5))[1]
    names = [f"pool {pool}\n{target.replace('_', ' ')}" for pool, target in zip(
        table["pool"], table["target"], strict=True)]
    bars = pd.DataFrame(
        {"Behaviour ridge": table["behaviour_ridge"].to_numpy(),
         "Knob ridge": table["knobs_ridge"].to_numpy()}, index=names)
    yerr = {"Behaviour ridge": _bars(table, "behaviour"), "Knob ridge": _bars(table, "knobs")}
    bars.plot.bar(yerr=yerr, ax=axes, capsize=3, rot=0)
    top = max(table["behaviour_high"].max(), table["knobs_high"].max(), table["ceiling"].max())
    for position, row in enumerate(table.itertuples()):
        axes.hlines(
            row.ceiling, position - 0.4, position + 0.4, colors="black", linestyles="dashed"
        )
        axes.text(
            position, top + 0.01,
            f"gap {row.gap:+.3f}\n[{row.gap_low:+.3f}, {row.gap_high:+.3f}]",
            ha="center", va="bottom", fontsize=8,
        )
    axes.axhline(0, color="grey", linewidth=0.8)
    axes.set_ylim(0, top + 0.1)
    axes.legend(loc="upper center", ncol=2)
    axes.set_ylabel("Cross-fit R² (fold seed 0)")
    first = table.iloc[0]
    axes.set_title(
        f"n = {first.genomes:,} genomes; outcome halves of {first.games_second} and "
        f"{first.games_first} games. Bars: 95% genome bootstrap; dashed: matched ceiling",
        fontsize=9,
    )
    return axes
