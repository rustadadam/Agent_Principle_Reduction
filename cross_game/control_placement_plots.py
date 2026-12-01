"""Load the placement tables and draw the figure: each control against the real neighbour spread."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from core.paths import runs_root

from cross_game.control_placement import REAL_GROUP
from cross_game.control_placement_stage import (
    DISTANCES_FILE,
    PERFORMANCE_FILE,
    PLACEMENT_FILE,
    PROJECT_RUNS,
)

FIGURE = "cross-game-controls"
LINEAR_UP_TO = 0.1


def load_placement(run_id: str) -> dict[str, pd.DataFrame]:
    """The three tables of one `cross-game-placement` run, by name."""
    path = runs_root().joinpath(*PROJECT_RUNS, run_id)
    files = {"table": PLACEMENT_FILE, "distances": DISTANCES_FILE, "performance": PERFORMANCE_FILE}
    return {name: pd.read_csv(path / file) for name, file in files.items()}


def plot_placement(distances: pd.DataFrame, table: pd.DataFrame, verdict: str) -> mpl.figure.Figure:
    """Real nearest-neighbour distances, their central 50% and the pairwise reference, and each
    control's distance with its seed-bootstrap interval."""
    real = distances[distances["group"] == REAL_GROUP]["distance"]
    row = table.iloc[0]
    figure, axes = plt.subplots(figsize=(10, 4.5))
    edges = np.concatenate([[0.0], np.geomspace(0.01, 100, 41)])
    real.plot.hist(
        bins=edges, ax=axes, color="0.7", label=f"Nearest other real genome (n = {len(real)})"
    )
    axes.axvspan(
        row["real_q25"], row["real_q75"], color="C0", alpha=0.2, label="Central 50% of real genomes"
    )
    axes.axvline(row["pair_p95"], color="0.3", linestyle=":", label="Real pairs: 95th percentile")
    axes.axvline(row["pair_max"], color="0.3", linestyle="-.", label="Real pairs: maximum")
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"][1:]
    top = axes.get_ylim()[1]
    for height, (colour, (_, control)) in enumerate(zip(colours, table.iterrows(), strict=False)):
        axes.errorbar(
            control["distance"], top * (0.9 - 0.15 * height), color=colour, marker="o",
            xerr=[[control["distance"] - control["distance_low"]],
                  [control["distance_high"] - control["distance"]]],
            label=f"{control['agent']}: {control['distance']:.1f} "
            f"({control['distance_low']:.1f} to {control['distance_high']:.1f})",
        )
    zeros = int((real == 0).sum())
    axes.annotate(
        f"{zeros} genomes at exactly 0", (0.005, top * 0.95), xytext=(0.15, top * 0.95),
        fontsize=8, arrowprops={"arrowstyle": "->"},
    )
    axes.set_xscale("symlog", linthresh=LINEAR_UP_TO)
    axes.set_xlim(0, 150)
    axes.set_xlabel("Principle distance to the nearest real genome (SD of the real genomes)")
    axes.set_ylabel("Genomes")
    axes.set_title(
        f"Kill condition 2: {verdict}. Points: control mean, 95% interval over 9 seeds.",
        fontsize="small",
    )
    axes.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    figure.text(
        0.01, 0.01, "always_hurt and random: stage 2's Diplomacy run (DumbBot opponents), "
        "not calibrated to the JHG scale; the verdict rests on jhg-random and always-defect.",
        fontsize=7,
    )
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    return figure
