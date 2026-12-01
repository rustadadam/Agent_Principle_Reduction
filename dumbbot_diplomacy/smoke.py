"""The smoke stage: play the config's focal seats once each and read every game back.

Checks the whole path (weights, engine, board entries, behaviour) on a few short games.
"""

from __future__ import annotations

from arena.crossplay.dumbbot.constants import DEFAULT_WEIGHTS
from arena.games.diplomacy.reading import POWERS
from arena.games.diplomacy.translator import graph_from_map
from core.metrics import METRICS_FILE, MetricLog
from core.run import Run
from diplomacy import Game

from dumbbot_diplomacy.behaviour import END, centres_at, decision_features, year_readings
from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.simulate import run_episodes


def run_dip_smoke(config: DumbBotDiplomacyConfig, run: Run) -> None:
    log = MetricLog(run.file(METRICS_FILE))
    graph = graph_from_map(Game().map)
    for rotation in range(config.focal_seats):
        (record,) = run_episodes(DEFAULT_WEIGHTS, [0], rotation, config)
        years = year_readings(record.phases, graph, config.help_rule)
        rows = decision_features(years, record.focal).frame
        final = centres_at(record.phases, [], record.focal)[END]
        if final != record.payoff[POWERS.index(record.focal)]:
            raise ValueError(f"{record.focal}: centres_at {final} differs from the payoff")
        log.log(
            kind="smoke_game",
            focal=record.focal,
            phases=len(record.phases),
            rounds=len(rows),
            final_centres=final,
        )
