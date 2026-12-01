"""The two control agents: `random` (the arena's, unchanged) and `always_hurt`.

Both are movement rules with one signature, `(position, graph, power, coin) -> orders` in the order
the power's units are listed. Retreats and builds are not theirs: the game that seats a control
settles them with DumbBot's default rule.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from arena.crossplay.diplomacy_bots import random_orders
from arena.games.diplomacy.reading import (
    holders_by_province,
    order_parts,
    owners_by_centre,
    province,
)
from arena.games.diplomacy.translator import (
    Graph,
    Position,
    distances_from,
    focus_of,
    hold_order,
    legal_options,
    unit_location,
    verb_of,
)

from dumbbot_diplomacy.behaviour import SUPPORT_RULE

Control = Callable[[Position, Graph, str, np.random.Generator], list[str]]


def _rivals(position: Position, power: str) -> dict[str, tuple[str, ...]]:
    return {other: units for other, units in position.units.items() if other != power}


def _hurts_a_rival(
    power: str, text: str, holders: dict[str, str], owners: dict[str, str]
) -> bool:
    parts = order_parts(power, text, holders, owners, SUPPORT_RULE)
    return any(weight < 0 and victim != power for victim, weight in parts)


def _step_toward(unit: str, moves: list[str], distance: dict[str, int]) -> str | None:
    """The move that gets strictly closer to the nearest rival centre, ties by order text."""
    here = distance.get(province(unit_location(unit)))
    closer = [
        (distance[focus_of(text)], text)
        for text in moves
        if focus_of(text) in distance and (here is None or distance[focus_of(text)] < here)
    ]
    return min(closer)[1] if closer else None


def always_hurt_orders(position: Position, graph: Graph, power: str) -> list[str]:
    """One order per unit: move into a province a rival's unit holds or a rival owns, if the unit
    can legally move into one (ties by order text); else step toward the nearest rival centre; else
    hold. Nothing is drawn: every tie is broken by name."""
    rivals = _rivals(position, power)
    holders = holders_by_province(rivals)
    owners = owners_by_centre({other: position.centres[other] for other in rivals})
    rival_centres = {province(centre) for other in rivals for centre in position.centres[other]}
    orders = []
    for unit in position.units.get(power, ()):
        options = legal_options(position, unit)
        moves = sorted(text for text in options if verb_of(text) == "-")
        hurts = [text for text in moves if _hurts_a_rival(power, text, holders, owners)]
        if hurts:
            orders.append(hurts[0])
            continue
        distance = distances_from(graph, rival_centres, kind=unit.split()[0])
        step = _step_toward(unit, moves, distance)
        orders.append(step or hold_order(options, unit))
    return orders


def random_control(
    position: Position, graph: Graph, power: str, coin: np.random.Generator
) -> list[str]:
    return random_orders(position, power, coin)


def always_hurt_control(
    position: Position, graph: Graph, power: str, coin: np.random.Generator
) -> list[str]:
    return always_hurt_orders(position, graph, power)


CONTROLS: dict[str, Control] = {"random": random_control, "always_hurt": always_hurt_control}


def check_control(name: str) -> Control:
    if name not in CONTROLS:
        raise ValueError(f"unknown control {name!r}; known: {tuple(CONTROLS)}")
    return CONTROLS[name]
