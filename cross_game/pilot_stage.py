"""The pilot stage: hCAB genomes in Diplomacy through the translator, then the ceiling gate.

This is the I/O edge. It reads the fresh population, plays the pilot's cells, writes `pilot.csv`
(one row per game) and logs the cost and the gate to `eval_pilot.jsonl`. `play` is an argument so a
test can run it without the engine.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from arena.genome import hcab_genomes
from core.metrics import MetricLog, eval_file
from core.paths import experiment_dir
from core.run import Run
from core.seed import generator

from cross_game.config import CrossGameConfig
from cross_game.dip_play import Cell, play_cell
from cross_game.gate import split_half_ceiling
from cross_game.genomes import read_population
from cross_game.pilot import pilot_plan
from cross_game.watch import Watch, collect

PROJECT = "middle-school-is-enough"
EXPERIMENT = "principle-reduction"
PILOT_FILE = "pilot.csv"
# The ORC primary run (200 genomes x 63 games) the pilot's per-game time is scaled to.
PRIMARY_GAMES = 200 * 63


def play_job(job: tuple[CrossGameConfig, Cell]) -> dict:
    return play_cell(*job)


def sample_genomes(population: list[str], count: int, seed: int) -> tuple[np.ndarray, list[str]]:
    """`count` distinct population rows drawn with the config's seed, in row order."""
    if count > len(population):
        raise ValueError(f"asked for {count} genomes from a population of {len(population)}")
    rows = np.sort(generator(seed).choice(len(population), size=count, replace=False))
    return rows, [population[row] for row in rows]


def cell_name(job: tuple[CrossGameConfig, Cell]) -> str:
    """The identifiers of a game, for a log line."""
    cell = job[1]
    return f"seed={cell.seed} seat={cell.seat} gene_str={cell.gene_str}"


def play_plan(
    config: CrossGameConfig, plan: pd.DataFrame, play: Callable, watch: Watch | None = None,
    records: list | None = None,
) -> pd.DataFrame:
    """`plan` with each game's row beside it; the cells share one opponent pool.

    A game's recorder output (its `record` entry, absent when the recorder is off or the game
    failed) is taken out of the row and appended to `records` in game order, `None` for a game
    without one; the table is the same with the recorder on or off."""
    pool = tuple(genome.gene_str() for genome in hcab_genomes(("recorded",)))
    controls = plan["control"] if "control" in plan.columns else [""] * len(plan)
    jobs = [
        (config, Cell(row.gene_str, int(row.seed), int(row.seat), pool, control))
        for row, control in zip(plan.itertuples(), controls, strict=True)
    ]
    rows = collect(jobs, play, config.workers, cell_name, watch)
    if records is not None:
        records.extend(row.get("record") for row in rows)
    played = pd.DataFrame(
        [{key: value for key, value in row.items() if key != "record"} for row in rows]
    ).drop(columns=["seed", "seat"])
    return pd.concat([plan.drop(columns=["gene_str"]), played], axis=1)


def cost_record(games: pd.DataFrame, workers: int) -> dict:
    """Per-game wall time and what the primary run would cost at it; failures are counted."""
    seconds = games["seconds"]
    return {
        "kind": "cost", "games": len(games), "failed": int(games["failed"].sum()),
        "seconds_mean": float(seconds.mean()), "seconds_median": float(seconds.median()),
        "seconds_p95": float(seconds.quantile(0.95)),
        "primary_games": PRIMARY_GAMES,
        "primary_cpu_hours": float(PRIMARY_GAMES * seconds.mean() / 3600),
        "workers": workers,
    }


def run_pilot(
    config: CrossGameConfig, run: Run, play: Callable = play_job
) -> pd.DataFrame:
    """Play the pilot, write `pilot.csv`, and log the cost and the gate."""
    root = experiment_dir(PROJECT, EXPERIMENT)
    population = read_population(root / config.population_run, root / config.level1_run)
    rows, genomes = sample_genomes(population, config.pilot_genomes, config.seed)
    plan = pilot_plan(genomes, config.pilot_games, config.pilot_seed_start)
    games = play_plan(config, plan, play)
    games["population_row"] = rows[games["genome"].to_numpy()]
    games.to_csv(run.file(PILOT_FILE), index=False)

    log = MetricLog(run.file(eval_file("pilot")))
    log.log(
        kind="pilot", population=len(population), genomes=len(genomes), games=len(games),
        population_run=config.population_run, seed_start=config.pilot_seed_start,
        rounds=config.rounds, help_reading=config.help_reading,
    )
    log.log(**cost_record(games, config.workers))
    log.log(kind="gate", failed=int(games["failed"].sum()), **split_half_ceiling(
        games[~games["failed"]], config.gate_floor
    ))
    return games
