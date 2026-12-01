"""The performance stage: play the fresh design against one opponent pool.

This is the I/O edge of the fresh pools: it plays the design and writes `performance.npz`. `play`
is an argument so a test can run it without the engine. One run is one pool, chosen by
`config.opponents`; the same design and games are played in both.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from core.metrics import MetricLog, eval_file
from core.run import Run

from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.knobs import weights_of
from dumbbot_diplomacy.measure import Play, coordinate_labels, measure, watch_of
from dumbbot_diplomacy.pools import (
    draw_indices,
    fresh_design,
    fresh_episodes,
    outcome_labels,
    play_outcome,
)

PERFORMANCE_FILE = "performance.npz"


def _draws_of(config: DumbBotDiplomacyConfig) -> Callable[[int, int], str]:
    return lambda seed, seat: f"draws={draw_indices(config, seed, seat).tolist()}"


def run_dip_performance(
    config: DumbBotDiplomacyConfig, run: Run, play: Play = play_outcome
) -> None:
    """Write `performance.npz`: every fresh genome's games in the configured pool, each game a
    decision vector then its outcomes, with the zero-filled rounds counted per game."""
    genomes = fresh_design(config)
    episodes = fresh_episodes(config)
    weights = [weights_of(theta) for theta in genomes]
    log = MetricLog(run.file(eval_file("performance")))
    describe = _draws_of(config) if config.opponents == "drawn" else None
    played = measure(
        weights, episodes, config, config.workers, play, watch_of(config, log, describe)
    )
    rounds = config.phases // 2
    labels = coordinate_labels(rounds) + outcome_labels(rounds)
    log.log(
        kind="pool", opponents=config.opponents, n_genomes=len(genomes), n_games=len(episodes),
        fresh_seed=config.fresh_seed, seed_start=config.fresh_seed_start,
        padded_rounds=int(played.padded.sum()), cycle_breaks=int(played.cycle_breaks.sum()),
    )
    draws = np.array([draw_indices(config, seed, seat) for seed, seat in episodes])
    np.savez(
        run.file(PERFORMANCE_FILE),
        design=genomes,
        episodes=np.array(episodes),
        labels=np.array(labels),
        values=played.values,
        padded=played.padded,
        game_times=played.seconds,
        cycle_breaks=played.cycle_breaks,
        draws=draws if config.opponents == "drawn" else np.empty((0, 0), dtype=int),
    )
