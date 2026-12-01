"""One Diplomacy game with the focal DumbBot among six fixed opponents.

The focal plays the given `DumbWeights`, the others play `DEFAULT_WEIGHTS`. Every power's coin is
its own stream spawned from the game's seed, so the same seed gives the same coins whatever
weights the focal plays (common random numbers). The game is a list of movement-phase entries in
the form `behaviour` reads.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from arena.crossplay.diplomacy_bots import in_unit_order
from arena.crossplay.dumbbot.constants import DEFAULT_WEIGHTS, DumbWeights
from arena.crossplay.dumbbot.movement import DumbStats
from arena.crossplay.dumbbot.ruleset import dumbbot_orders
from arena.games.diplomacy.arena import after_record, reading_of_orders
from arena.games.diplomacy.reading import POWERS
from arena.games.diplomacy.translator import (
    Graph,
    Position,
    board_record,
    graph_from_map,
    position_from_game,
    settle_game,
    unit_location,
)
from core.seed import generator

from dumbbot_diplomacy.behaviour import SUPPORT_RULE
from dumbbot_diplomacy.config import OPPONENT_POOLS, DumbBotDiplomacyConfig
from dumbbot_diplomacy.controls import check_control


@dataclass(frozen=True)
class GameRecord:
    """A finished game: `phases` are the movement phases played (fewer than the cap after a solo
    win), `payoff` the supply centres each power ended with, in `POWERS` order, `cycle_breaks`
    the wait cycles DumbBot broke (diagnostic only)."""

    focal: str
    seed: int
    phases: list[dict]
    payoff: list[int]
    cycle_breaks: int = 0


def check_orders(position: Position, power: str, orders: list[str]) -> None:
    """Every order must be legal for the unit it commands; an illegal one is never repaired."""
    for unit, order in zip(position.units[power], orders, strict=True):
        if order not in position.legal[unit_location(unit)]:
            raise ValueError(f"{power} issued an illegal order for {unit}: {order!r}")


def weights_by_power(
    focal: str, weights: DumbWeights, opponents: Sequence[DumbWeights] | None = None
) -> dict[str, DumbWeights]:
    """The focal plays `weights`; the six others play `opponents` in `POWERS` order (the focal's
    seat skipped), or the defaults when none are given."""
    if focal not in POWERS:
        raise ValueError(f"unknown power {focal!r}; known: {POWERS}")
    others = [power for power in POWERS if power != focal]
    if opponents is None:
        opponents = [DEFAULT_WEIGHTS] * len(others)
    if len(opponents) != len(others):
        raise ValueError(f"{len(others)} opponents needed, got {len(opponents)}")
    return {focal: weights, **dict(zip(others, opponents, strict=True))}


def play_phase(
    game,
    graph: Graph,
    by_power: dict[str, DumbWeights],
    coins: dict[str, np.random.Generator],
    neutral: str,
    control: tuple[str, str] | None = None,
    stats: DumbStats | None = None,
) -> dict:
    """Play the movement phase the game is in, then its retreats and builds; return its entry.
    `control` is `(power, name)`: that power's movement comes from the named control instead of
    DumbBot; its retreats and builds stay DumbBot's, with `by_power`'s weights. `stats` counts
    what DumbBot did across the phase."""
    position = position_from_game(game)
    name = game.get_current_phase()
    played: dict[str, list[str]] = {}
    for power in POWERS:
        if control is not None and control[0] == power:
            made = check_control(control[1])(position, graph, power, coins[power])
        else:
            made = dumbbot_orders(game, power, coins[power], neutral, by_power[power], stats)
        orders = in_unit_order(position.units[power], made)
        check_orders(position, power, orders)
        game.set_orders(power, orders)
        played[power] = orders
    game.process()
    rules = {
        power: (lambda state, own, coin=coins[power], found=by_power[power]: dumbbot_orders(
            state, own, coin, neutral, found, stats
        ))
        for power in POWERS
    }
    settle_game(game, graph, rules)
    return {
        "phase": name,
        **board_record(position),
        "orders": reading_of_orders(position, played, SUPPORT_RULE),
        "after": after_record(game),
    }


def play_game(
    weights: DumbWeights,
    focal: str,
    seed: int,
    config: DumbBotDiplomacyConfig,
    control: str | None = None,
    opponents: Sequence[DumbWeights] | None = None,
) -> GameRecord:
    """Play until `config.phases` movement phases or a solo win; a won game is not padded. With
    `control` (a name in `controls.CONTROLS`) the focal's movement is that control's. With
    `config.opponents == "drawn"` the six `opponents` are given; with "default" none are."""
    from diplomacy import Game

    if config.opponents not in OPPONENT_POOLS:
        raise ValueError(f"unknown opponents {config.opponents!r}; known: {OPPONENT_POOLS}")
    if (config.opponents == "drawn") != (opponents is not None):
        raise ValueError(f"opponents {config.opponents!r} and the six given disagree")
    by_power = weights_by_power(focal, weights, opponents)
    seat = None if control is None else (focal, control)
    if seat is not None:
        check_control(control)
    game = Game()
    graph = graph_from_map(game.map)
    coins = dict(zip(POWERS, generator(seed).spawn(len(POWERS)), strict=True))
    phases, stats = [], DumbStats()
    while len(phases) < config.phases and not game.is_game_done:
        phases.append(play_phase(game, graph, by_power, coins, config.neutral, seat, stats))
    payoff = [len(game.get_centers(power)) for power in POWERS]
    return GameRecord(focal, seed, phases, payoff, stats.cycle_breaks)


def run_episodes(
    weights: DumbWeights,
    seeds: Sequence[int],
    focal_rotation: int,
    config: DumbBotDiplomacyConfig,
) -> list[GameRecord]:
    """One game per seed with the focal in seat `focal_rotation % 7`."""
    focal = POWERS[focal_rotation % len(POWERS)]
    return [play_game(weights, focal, seed, config) for seed in seeds]
