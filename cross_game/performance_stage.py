"""The primary run: the fixed sample of hCAB genomes in Diplomacy through the translator.

This is the I/O edge. It reads the derived sample, refuses it unless its content hash is the one
the config pins, plays every genome the same (seed, seat) games, and writes one row per game
(`games.csv`), one row per genome (`genome_means.csv`) and a copy of the sample's manifest. A failed
game stays in the table, marked.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import pandas as pd
from core.data.local import frame_hash, read_manifest, read_table
from core.metrics import MetricLog, eval_file
from core.paths import derived_dir
from core.run import Run

from cross_game.build_sample import SAMPLE_NAME
from cross_game.config import CrossGameConfig
from cross_game.pilot import pilot_plan
from cross_game.pilot_stage import play_job, play_plan
from cross_game.watch import Watch

GAMES_FILE = "games.csv"
GENOME_MEANS_FILE = "genome_means.csv"
MANIFEST_COPY = "sample_manifest.json"
RECORDS_FILE = "intent_records.npz"


def write_records(path, records: list, rounds: int) -> None:
    """The recorded games as one float32 array (games, rounds, 3, seats), NaN where a game ended
    early or failed, beside each game's rounds played; row i is `games.csv` row i."""
    seats = next(record.shape[2] for record in records if record is not None)
    stacked = np.full((len(records), rounds, 3, seats), np.nan, dtype=np.float32)
    played = np.zeros(len(records), dtype=int)
    for index, record in enumerate(records):
        if record is not None:
            played[index] = len(record)
            stacked[index, : len(record)] = record
    np.savez_compressed(path, records=stacked, rounds_played=played)


def read_sample(config: CrossGameConfig) -> tuple[pd.DataFrame, dict]:
    """The fixed sample and its manifest; a table whose hash is not the pinned one is refused."""
    manifest = read_manifest(SAMPLE_NAME)
    if not manifest:
        raise FileNotFoundError(f"no manifest for the derived dataset {SAMPLE_NAME!r}")
    table = read_table(derived_dir(SAMPLE_NAME) / manifest["file"])
    found = frame_hash(table)
    if not (found == manifest["content_hash"] == config.sample_hash):
        raise ValueError(
            f"sample hash mismatch: table {found}, manifest {manifest['content_hash']}, "
            f"config pins {config.sample_hash}"
        )
    return table, manifest


def genome_means(games: pd.DataFrame) -> pd.DataFrame:
    """One row per genome: mean final centres and share over its played games, failures counted."""
    played = games[~games["failed"]]
    means = played.groupby("population_row")[["final_centres", "centre_share"]].mean()
    counts = games.groupby("population_row")["failed"].agg(games="size", failed="sum")
    return counts.join(means).reset_index()


def play_sample(
    config: CrossGameConfig, sample: pd.DataFrame, play: Callable, watch: Watch | None,
    records: list | None = None,
) -> pd.DataFrame:
    """Every sampled genome on the same games; the smoke plays only its first `genome_count`."""
    chosen = sample.iloc[: config.genome_count]
    plan = pilot_plan(chosen["gene_str"].tolist(), config.primary_games, config.primary_seed_start)
    games = play_plan(config, plan, play, watch, records)
    games["population_row"] = chosen["population_row"].to_numpy()[games["genome"].to_numpy()]
    return games


def run_primary(config: CrossGameConfig, run: Run, play: Callable = play_job) -> pd.DataFrame:
    """Play the sample, write the two tables and the sample's manifest, and log the cost."""
    sample, manifest = read_sample(config)
    if not config.smoke and len(sample) != config.genome_count:
        raise ValueError(
            f"the sample has {len(sample)} genomes; the config asks for {config.genome_count}"
        )
    log = MetricLog(run.file(eval_file("performance")))

    def report(line: str) -> None:
        print(line, flush=True)
        log.log(kind="progress", message=line)

    log.log(
        kind="sample", sample_hash=manifest["content_hash"], rows=manifest["rows"],
        made_by=manifest["made_by"], genomes=min(config.genome_count, len(sample)),
        seed_start=config.primary_seed_start, games_per_genome=config.primary_games,
        rounds=config.rounds, help_reading=config.help_reading,
    )
    run.file(MANIFEST_COPY).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    watch = Watch(report, config.progress_every, config.game_timeout_s)
    records: list | None = [] if config.record else None
    games = play_sample(config, sample, play, watch, records)
    if records is not None:
        write_records(run.file(RECORDS_FILE), records, config.rounds)
    games.to_csv(run.file(GAMES_FILE), index=False)
    genome_means(games).to_csv(run.file(GENOME_MEANS_FILE), index=False)
    log.log(
        kind="cost", games=len(games), failed=int(games["failed"].sum()),
        seconds_mean=float(games["seconds"].mean()), seconds_max=float(games["seconds"].max()),
        workers=config.workers,
    )
    return games
