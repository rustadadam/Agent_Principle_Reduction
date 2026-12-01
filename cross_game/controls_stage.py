"""The controls run: `jhg-random` and always-defect in the JHG and in Diplomacy (translator).

This is the I/O edge. Each control plays the JHG as stage 1 played the fresh population (same table
and stored rounds), so its footprint on the shared features reads on the genomes' footing, and
plays the primary run's Diplomacy games (same opponents and settings) from its own seed block.
The native Diplomacy controls (always-hurt, random) are not played here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from arena.genome import hcab_genomes
from core.metrics import MetricLog, eval_file
from core.paths import experiment_dir
from core.run import Run
from hcab_jhg.config import Config
from hcab_jhg.decisions import coordinate_labels
from hcab_jhg.simulate import Table, measure

from cross_game.build_sample import jhg_footprints
from cross_game.config import CrossGameConfig
from cross_game.control_agents import CONTROLS, JHG_PLAYS
from cross_game.performance_stage import genome_means
from cross_game.pilot import COLUMNS, SEATS
from cross_game.pilot_stage import EXPERIMENT, PROJECT, play_job, play_plan
from cross_game.vocabulary import project_footprint
from cross_game.watch import Watch

FOOTPRINTS_FILE = "control_footprints.csv"
GAMES_FILE = "games.csv"
MEANS_FILE = "control_means.csv"
POPULATION_FILE = "performance.npz"


def control_plan(names: Sequence[str], games_per_control: int, seed_start: int) -> pd.DataFrame:
    """One row per (control, game): the same (seed, seat) games for every control, seat-fastest."""
    if games_per_control < 1:
        raise ValueError(f"games_per_control must be positive; got {games_per_control}")
    rows = [
        (index, game, seed_start + game // SEATS, game % SEATS, "", name)
        for index, name in enumerate(names)
        for game in range(games_per_control)
    ]
    return pd.DataFrame(rows, columns=[*COLUMNS, "control"])


def jhg_episodes(plan: pd.DataFrame) -> list[tuple[int, int]]:
    """The (seed, seat) games of the first control, which every control plays in the JHG too."""
    first = plan[plan["control"] == plan["control"].iloc[0]]
    return list(zip(first["seed"].astype(int), first["seat"].astype(int), strict=True))


def stored_labels(config: CrossGameConfig) -> list[str]:
    """The coordinates the fresh population stored, which a control's footprint is read over."""
    root = experiment_dir(PROJECT, EXPERIMENT)
    with np.load(root / config.population_run / POPULATION_FILE) as stored:
        return [str(label) for label in stored["labels"]]


def control_footprints(
    names: Sequence[str], episodes: list[tuple[int, int]], labels: list[str], workers: int,
    plays: dict[str, Callable] = JHG_PLAYS,
) -> pd.DataFrame:
    """Each control's `retaliation` and `take_hurt` in the JHG, one row per control."""
    settings = Config()
    pool = tuple(genome.gene_str() for genome in hcab_genomes(settings.hcab_sources))
    table = Table(settings.seats, settings.rounds, pool, settings.roster)
    every = coordinate_labels(settings.rounds)
    unknown = sorted(set(labels) - set(every))
    if unknown:
        raise ValueError(f"the population stored coordinates the JHG table lacks: {unknown[:3]}")
    mask = [label in set(labels) for label in every]
    rows = []
    for name in names:
        played = measure([name], table, episodes, workers, plays[name])
        targets = played[:, :, mask].mean(axis=1)
        footprint = jhg_footprints(targets, [label for label in every if label in set(labels)])
        rows.append(project_footprint("jhg", footprint).assign(control=name))
    return pd.concat(rows, ignore_index=True)


def control_means(games: pd.DataFrame) -> pd.DataFrame:
    """One row per control: games, failures and mean centres, as `genome_means` for a genome."""
    named = games.assign(population_row=games["control"])
    return genome_means(named).rename(columns={"population_row": "control"})


def run_controls(
    config: CrossGameConfig, run: Run, play: Callable = play_job,
    jhg_plays: dict[str, Callable] = JHG_PLAYS,
) -> pd.DataFrame:
    """Play both controls in the JHG and in Diplomacy; write the three tables and log the cost."""
    log = MetricLog(run.file(eval_file("controls")))

    def report(line: str) -> None:
        print(line, flush=True)
        log.log(kind="progress", message=line)

    plan = control_plan(CONTROLS, config.primary_games, config.control_seed_start)
    footprints = control_footprints(
        CONTROLS, jhg_episodes(plan), stored_labels(config), config.workers, jhg_plays
    )
    footprints.to_csv(run.file(FOOTPRINTS_FILE), index=False)
    log.log(
        kind="controls", controls=list(CONTROLS), games_per_control=config.primary_games,
        seed_start=config.control_seed_start, rounds=config.rounds,
        help_reading=config.help_reading,
    )
    watch = Watch(report, config.progress_every, config.game_timeout_s)
    games = play_plan(config, plan, play, watch)
    games.to_csv(run.file(GAMES_FILE), index=False)
    control_means(games).to_csv(run.file(MEANS_FILE), index=False)
    log.log(
        kind="cost", games=len(games), failed=int(games["failed"].sum()),
        seconds_mean=float(games["seconds"].mean()), seconds_max=float(games["seconds"].max()),
        workers=config.workers,
    )
    return games
