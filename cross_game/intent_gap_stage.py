"""Exploratory analyses of the translator: the performance ceiling, the intent gap, the secondary.

This is the I/O edge for `intent_gap`. The ceiling reads the primary run's `games.csv`; the intent
gap reads the recorded replay's `intent_records.npz`; the secondary Mantel row reads the intent
scramble's `genome_means.csv`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from core.metrics import MetricLog, eval_file
from core.paths import runs_root
from core.run import Run
from core.seed import generator

from cross_game.analysis import join_inputs, secondary_intent_row
from cross_game.analysis_stage import PROJECT_RUNS
from cross_game.config import CrossGameConfig
from cross_game.intent_gap import game_slot_totals, genome_slot_shares, performance_ceiling
from cross_game.performance_stage import (
    GAMES_FILE,
    GENOME_MEANS_FILE,
    RECORDS_FILE,
    read_sample,
)

CEILING_FILE = "performance_ceiling.csv"
SHARES_FILE = "intent_gap_shares.csv"
SECONDARY_FILE = "secondary_intent_scramble.csv"


def run_intent_gap(config: CrossGameConfig, run: Run) -> dict:
    """Write the ceiling of the primary run's centre share and, when `recorded_run` is set, the
    per-genome slot shares of the recorded replay; return the ceiling row."""
    log = MetricLog(run.file(eval_file("intent_gap")))
    path = runs_root().joinpath(*PROJECT_RUNS, config.performance_run, GAMES_FILE)
    games = pd.read_csv(path)
    played = games[~games["failed"]]
    log.log(
        kind="inputs", performance_run=config.performance_run, games=len(games),
        failed=int(games["failed"].sum()), genomes=int(played["genome"].nunique()),
    )
    row = performance_ceiling(played, config.gate_floor)
    pd.DataFrame([row]).to_csv(run.file(CEILING_FILE), index=False)
    log.log(kind="ceiling", **row)
    if config.recorded_run:
        shares = recorded_shares(config)
        shares.to_csv(run.file(SHARES_FILE), index=False)
        log.log(
            kind="intent_gap", recorded_run=config.recorded_run, genomes=len(shares),
            **{f"{name}_mean": float(shares[name].mean()) for name in SHARE_COLUMNS},
        )
    return row


SHARE_COLUMNS = ("help_share", "hurt_share", "keep_fallback_share")


def recorded_shares(config: CrossGameConfig) -> pd.DataFrame:
    """Each genome's slot shares from the recorded replay (failed games are skipped, counted by
    the run's own `games.csv`)."""
    path = runs_root().joinpath(*PROJECT_RUNS, config.recorded_run)
    games = pd.read_csv(path / GAMES_FILE)
    with np.load(path / RECORDS_FILE) as stored:
        records = stored["records"]
    if len(records) != len(games):
        raise ValueError(f"{len(records)} records for {len(games)} games")
    totals = game_slot_totals(records, games["seat"].to_numpy())
    return genome_slot_shares(totals, games["population_row"])


def run_scramble_secondary(config: CrossGameConfig, run: Run) -> pd.DataFrame:
    """Write the secondary row: Mantel r under the intent scramble beside the honest map's."""
    log = MetricLog(run.file(eval_file("scramble_secondary")))
    sample, manifest = read_sample(config)
    root = runs_root().joinpath(*PROJECT_RUNS)
    honest = pd.read_csv(root / config.performance_run / GENOME_MEANS_FILE)
    inputs = join_inputs(sample, honest)
    scrambled = pd.read_csv(root / config.scramble_run / GENOME_MEANS_FILE)
    table = secondary_intent_row(
        inputs, scrambled, config.bootstrap_draws, generator(config.seed + 4)
    )
    table.to_csv(run.file(SECONDARY_FILE), index=False)
    log.log(
        kind="secondary", sample_hash=manifest["content_hash"], scramble_run=config.scramble_run,
        degradation=config.scramble_degradation, performance_run=config.performance_run,
        **inputs.counts,
    )
    for row in table.to_dict("records"):
        log.log(**row)
    return table
