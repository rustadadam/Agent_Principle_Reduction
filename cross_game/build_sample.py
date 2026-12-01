"""The fixed sample of hCAB genomes the cross-game test is run on, with their JHG footprints.

The population run stored each genome's mean decisions per round over its games. A genome's
footprint on a feature is that mean over the rounds where the feature was stored. The sample is
drawn once with the config's seed and written as a derived dataset; the Diplomacy run reads its
genomes from there.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from core.data.local import write_derived
from core.metrics import MetricLog, eval_file
from core.paths import experiment_dir
from core.run import Run

from cross_game.config import CrossGameConfig
from cross_game.genomes import read_population
from cross_game.pilot_stage import EXPERIMENT, PROJECT, sample_genomes
from cross_game.vocabulary import project_footprint

SAMPLE_NAME = "cross-game-hcab-sample"
# A smoke run must never overwrite the fixed sample the Diplomacy run reads.
SMOKE_SAMPLE_NAME = "cross-game-hcab-sample-smoke"
# The two JHG decision features the shared vocabulary reads.
JHG_FEATURES = ("take", "take_from_last_attackers")


def jhg_footprints(targets: np.ndarray, labels: Sequence[str]) -> pd.DataFrame:
    """One row per genome: each feature's mean over the rounds whose coordinate was stored."""
    if targets.ndim != 2 or targets.shape[1] != len(labels):
        raise ValueError(f"targets {targets.shape} do not match {len(labels)} labels")
    columns = {}
    for feature in JHG_FEATURES:
        kept = [index for index, label in enumerate(labels) if label.split(".", 1)[1] == feature]
        if not kept:
            raise KeyError(f"the population run stored no coordinate for {feature!r}")
        columns[feature] = targets[:, kept].mean(axis=1)
    return pd.DataFrame(columns)


def build_sample(
    population: Sequence[str],
    footprints: pd.DataFrame,
    count: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """The drawn genomes with projected footprints, and the row count after each step."""
    if len(footprints) != len(population):
        raise ValueError(f"{len(footprints)} footprints for {len(population)} genomes")
    rows, genomes = sample_genomes(list(population), count, seed)
    drawn = project_footprint("jhg", footprints.iloc[rows].reset_index(drop=True))
    sample = drawn.assign(population_row=rows, gene_str=genomes)
    complete = sample.dropna(subset=list(drawn.columns)).reset_index(drop=True)
    counts = {
        "read": len(population), "drawn": len(rows), "projected": len(sample),
        "complete": len(complete),
    }
    return complete[["population_row", "gene_str", *drawn.columns]], counts


def run_build_sample(config: CrossGameConfig, run: Run) -> Path:
    """Read the population run, draw the sample, log the counts, write the derived dataset."""
    root = experiment_dir(PROJECT, EXPERIMENT)
    population = read_population(root / config.population_run, root / config.level1_run)
    with np.load(root / config.population_run / "performance.npz") as stored:
        footprints = jhg_footprints(stored["targets"], [str(label) for label in stored["labels"]])
    sample, counts = build_sample(population, footprints, config.genome_count, config.seed)
    log = MetricLog(run.file(eval_file("sample")))
    log.log(
        kind="sample", population_run=config.population_run, seed=config.seed,
        dropped_incomplete=counts["projected"] - counts["complete"], **counts,
    )
    return write_derived(
        sample, SMOKE_SAMPLE_NAME if config.smoke else SAMPLE_NAME, made_by=run.run_id
    )
