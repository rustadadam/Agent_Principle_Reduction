"""Each control's footprint game by game, with the seed each game was played on.

The controls run keeps only the 63-game mean, so the placement needs the games again to put an
interval on a control's distance. The JHG games are replayed (the same seeds and seats, about a
second each); the Diplomacy controls' games are in stage 2's `controls.npz`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from arena.genome import hcab_genomes
from hcab_jhg.config import Config
from hcab_jhg.decisions import coordinate_labels
from hcab_jhg.simulate import Table, measure

from cross_game.build_sample import jhg_footprints
from cross_game.config import CrossGameConfig
from cross_game.control_agents import CONTROLS, JHG_PLAYS
from cross_game.control_placement import native_game_footprints
from cross_game.controls_stage import control_plan, jhg_episodes, stored_labels
from cross_game.vocabulary import SHARED_FEATURES, project_footprint


def jhg_game_footprints(config: CrossGameConfig) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    """Per JHG control: one footprint row per game on the shared features, and each game's seed."""
    settings = Config()
    pool = tuple(genome.gene_str() for genome in hcab_genomes(settings.hcab_sources))
    table = Table(settings.seats, settings.rounds, pool, settings.roster)
    plan = control_plan(CONTROLS, config.primary_games, config.control_seed_start)
    episodes = jhg_episodes(plan)
    stored = set(stored_labels(config))
    every = coordinate_labels(settings.rounds)
    mask = [label in stored for label in every]
    kept = [label for label in every if label in stored]
    seeds = np.array([seed for seed, _ in episodes])
    games = {}
    for name in CONTROLS:
        played = measure([name], table, episodes, config.workers, JHG_PLAYS[name])
        frame = project_footprint("jhg", jhg_footprints(played[0][:, mask], kept))
        games[name] = (frame, seeds)
    return games


def native_game_frames(
    values: np.ndarray, labels: list[str], controls: list[str], episodes: np.ndarray, rounds: range
) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    """Per Diplomacy control: one footprint row per game on the shared features, and its seed."""
    games = native_game_footprints(values, labels, rounds)
    return {
        name: (
            project_footprint(
                "diplomacy", pd.DataFrame(games[index], columns=["retaliation", "hurt_share"])
            )[list(SHARED_FEATURES)],
            np.asarray(episodes)[:, 0],
        )
        for index, name in enumerate(controls)
    }
