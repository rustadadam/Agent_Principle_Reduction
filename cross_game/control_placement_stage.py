"""Place the four controls among the real genomes in principle distance and write the tables.

This is the I/O edge for `control_placement`. The JHG controls' footprints come from the controls
run; the Diplomacy controls' come from stage 2's control run, whose opponents were default DumbBots.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from core.metrics import MetricLog, eval_file
from core.paths import runs_root
from core.run import Run
from core.seed import generator

from cross_game.config import CrossGameConfig
from cross_game.control_game_footprints import jhg_game_footprints, native_game_frames
from cross_game.control_placement import (
    centroid_distance,
    native_footprints,
    nearest_real_distance,
    placement_table,
    placement_verdict,
    real_pairwise_nearest,
    real_references,
    seed_bootstrap_interval,
    tidy_distances,
)
from cross_game.controls_stage import FOOTPRINTS_FILE, MEANS_FILE
from cross_game.performance_stage import GENOME_MEANS_FILE, read_sample
from cross_game.vocabulary import SHARED_FEATURES

PROJECT_RUNS = ("middle-school-is-enough", "principle-reduction")
NATIVE_FILE = "controls.npz"
PLACEMENT_FILE = "placement_table.csv"
DISTANCES_FILE = "placement_distances.csv"
FOOTPRINTS_OUT = "placement_footprints.csv"
PERFORMANCE_FILE = "placement_performance.csv"
SOURCE_GAME = {"jhg-random": "jhg", "always-defect": "jhg", "always_hurt": "diplomacy",
               "random": "diplomacy"}


def read_native(config: CrossGameConfig) -> tuple[pd.DataFrame, dict]:
    """The Diplomacy controls on the shared vocabulary (and their games), from stage 2's run."""
    path = runs_root().joinpath(*PROJECT_RUNS, config.native_controls_run, NATIVE_FILE)
    with np.load(path, allow_pickle=False) as stored:
        labels = [str(label) for label in stored["labels"]]
        names = [str(name) for name in stored["controls"]]
        # The first and last rounds are cut, as the JHG features skip theirs.
        rounds = range(1, config.rounds - 1)
        means = native_footprints(stored["values"], labels, names, rounds)
        games = native_game_frames(stored["values"], labels, names, stored["episodes"], rounds)
    return means, games


def control_footprints(config: CrossGameConfig) -> pd.DataFrame:
    """All four controls, one row each: the JHG pair and the Diplomacy pair."""
    jhg = pd.read_csv(runs_root().joinpath(*PROJECT_RUNS, config.controls_run, FOOTPRINTS_FILE))
    jhg = jhg.set_index("control")[list(SHARED_FEATURES)]
    return pd.concat([jhg, read_native(config)[0]])


def performance_table(config: CrossGameConfig, genome_means: pd.DataFrame) -> pd.DataFrame:
    """The JHG controls' Diplomacy centre share against the hCAB genomes' range (secondary)."""
    path = runs_root().joinpath(*PROJECT_RUNS, config.controls_run, MEANS_FILE)
    table = pd.read_csv(path)[["control", "games", "failed", "centre_share"]]
    share = genome_means["centre_share"]
    table["hcab_min"], table["hcab_max"] = share.min(), share.max()
    table["hcab_mean"], table["hcab_genomes"] = share.mean(), len(share)
    table["above_every_hcab"] = table["centre_share"] > share.max()
    games = pd.read_csv(path.with_name("games.csv"))
    games = games[~games["failed"]]
    per_game = games.groupby("control")["centre_share"]
    per_seed = games.groupby(["control", "seed"])["centre_share"].mean().groupby("control")
    table["se_game"] = table["control"].map(per_game.std() / np.sqrt(per_game.size()))
    table["se_seed"] = table["control"].map(per_seed.std() / np.sqrt(per_seed.size()))
    table["seeds"] = table["control"].map(per_seed.size())
    return table


def add_references(
    config: CrossGameConfig, table: pd.DataFrame, real: pd.DataFrame, controls: pd.DataFrame,
    references: dict[str, float],
) -> pd.DataFrame:
    """The pairwise and centroid yardsticks, each control's centroid distance and seed interval."""
    games = {**jhg_game_footprints(config), **read_native(config)[1]}
    rng = generator(config.seed + 3)
    intervals = {
        name: seed_bootstrap_interval(frame, seeds, real, config.bootstrap_draws, rng)
        for name, (frame, seeds) in games.items()
    }
    table = table.assign(**references)
    table["distance_low"] = table["agent"].map(lambda name: intervals[name][0])
    table["distance_high"] = table["agent"].map(lambda name: intervals[name][1])
    table["centroid_distance"] = centroid_distance(controls.loc[table["agent"]], real)
    return table


def run_placement(config: CrossGameConfig, run: Run) -> str:
    """Write the placement table, tidy distances, footprints and performance; return the verdict."""
    log = MetricLog(run.file(eval_file("placement")))
    sample, manifest = read_sample(config)
    real = sample.set_index("population_row")[list(SHARED_FEATURES)]
    controls = control_footprints(config)
    performance_path = runs_root().joinpath(*PROJECT_RUNS, config.performance_run)
    genome_means = pd.read_csv(performance_path / GENOME_MEANS_FILE)
    real_nearest = real_pairwise_nearest(real)
    table = placement_table(nearest_real_distance(controls, real), real_nearest)
    table.insert(1, "source_game", table["agent"].map(SOURCE_GAME))
    table["calibrated"] = table["source_game"] == "jhg"
    table = add_references(config, table, real, controls, real_references(real))
    verdict = placement_verdict(table)
    verdict_jhg = placement_verdict(table, calibrated_only=True)
    outputs = {
        PLACEMENT_FILE: table, DISTANCES_FILE: tidy_distances(table, real_nearest),
        FOOTPRINTS_OUT: pd.concat([real.assign(group="real"), controls.assign(group="control")]),
        PERFORMANCE_FILE: performance_table(config, genome_means),
    }
    for name, frame in outputs.items():
        frame.to_csv(run.file(name), index=name == FOOTPRINTS_OUT)
    log.log(
        kind="inputs", sample_hash=manifest["content_hash"], real_genomes=len(real),
        controls=list(controls.index), controls_run=config.controls_run,
        native_controls_run=config.native_controls_run, performance_run=config.performance_run,
    )
    log.log(
        kind="verdict", verdict=verdict, verdict_jhg_controls=verdict_jhg,
        **table.set_index("agent")["as_close"].to_dict(),
    )
    return verdict
