"""DumbBot's decision vector, read from the orders it issued on the board.

A game is the list of movement-phase entries a native run saves (`phase` name, `units` and
`centres` at the phase's start, `orders` as `{"text": ...}` items, `after` the board once the phase
settled). A phase reads as the signed 7x7 help / hurt / keep matrix of `reading.read_phase`, by
orders as issued (no cut or dislodged test), with the `split` rule the native runner uses. Passing
`rule=SPREAD_RULE` (`split_spread`) to `year_readings` reads it more broadly: an attack on a power
also helps that power's other neighbours (`arena.games.diplomacy.neighbours`). That spread help is
its own matrix (`phase_spread`), added to the year's help after the direct readings are netted, so
it never cancels a direct hurt; help and hurt then need not sum to the units, and a share can
exceed 1. It is opt-in (`config.help_rule`); every stage 2 run so far reads by `split`. Netting of
the direct help and hurt inside one phase is the arena's rule and stays.

Keep follows the `country` test of `registered.py`: a unit keeps only if its order ends at, or
covers by a support-hold, a supply centre its power owned when the phase began, and a unit of
another power could move into that centre by its type (`registered.reach_by_type`, the map's
adjacency). So a hold on an interior centre, in a province that is no own centre, or a move onto a
neutral centre is idle: no help, no hurt, no keep.

A round is one game year, a spring and a fall movement phase. Help and hurt are kept apart in each
phase and then summed over the year, so help in one phase never cancels hurt in the other. A
power's budget in a round is its unit-phases; help, hurt and keep are shares of it and the idle
units are the remainder.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from arena.games.diplomacy.neighbours import power_neighbours
from arena.games.diplomacy.reading import (
    POWERS,
    SPREAD_RULE,
    holders_by_province,
    order_parts,
    ordered_units,
    own_provinces,
    owners_by_centre,
    parse_order,
    read_phase,
    read_phase_spread,
)
from arena.games.diplomacy.registered import reach_by_type
from arena.games.diplomacy.rounds import PhaseRecord
from arena.games.diplomacy.translator import Graph

SUPPORT_RULE = "split"  # what the native runner, the controls and the features read an order by
KEEP_RULE = "split"  # keep reads the same under every rule; the spread needs no neighbour table
PHASES_PER_ROUND = 2
END = -1  # the key `centres_at` gives the last phase's count
FEATURES = (
    "help_share",
    "hurt_share",
    "keep_share",
    "reciprocity",
    "retaliation",
    "concentration",
)

Phase = Mapping[str, object]


@dataclass(frozen=True)
class Years:
    """Per round t: `help[t, i, j]` and `hurt[t, i, j]` what power i gave and took from j (counts,
    zero on the diagonal), `keep[t, i]` its country keeps, `budgets[t, i]` its unit-phases.
    `leftover_phases` counts the trailing phases that did not fill a year, left out."""

    help: np.ndarray
    hurt: np.ndarray
    keep: np.ndarray
    budgets: np.ndarray
    leftover_phases: int


@dataclass(frozen=True)
class Decisions:
    """One row per kept round. `dropped_rounds` counts the trailing rounds in which the focal had
    no unit (eliminated), which are not rows."""

    frame: pd.DataFrame
    dropped_rounds: int
    leftover_phases: int


def _defended_place(
    actor: str, where: str, text: str | None, holders: Mapping[str, str]
) -> str | None:
    """The place an order that reads as keep defends: where it holds, where it moves, or the place
    of the own unit a support-hold covers. A support-move or convoy defends nothing."""
    if text is None:
        return where
    order = parse_order(text)
    if order.kind == "hold":
        return where
    if order.kind == "move":
        return order.destination
    own_support = order.kind == "support" and order.destination is None
    return order.subject if own_support and holders.get(order.subject or "") == actor else None


def _country_keeps(phase: Phase, actor: str, reach: Mapping[str, set[str]]) -> int:
    """The actor's units whose keep defends an own centre another power's unit could move into."""
    units = phase["units"].get(actor, ())
    holders, owners = holders_by_province(phase["units"]), owners_by_centre(phase["centres"])
    texts = [item["text"] for item in phase["orders"].get(actor, ())]
    ordered = ordered_units(actor, texts, units)
    kept = 0
    for where in own_provinces(units):
        text = ordered.get(where)
        reads_keep = text is None or order_parts(actor, text, holders, owners, KEEP_RULE) == (
            (actor, 1.0),
        )
        place = _defended_place(actor, where, text, holders) if reads_keep else None
        threatened = place is not None and bool(reach.get(place.upper(), set()) - {actor})
        kept += threatened and owners.get(place) == actor
    return kept


def phase_matrix(phase: Phase, graph: Graph, rule: str = SUPPORT_RULE) -> np.ndarray:
    """The 7x7 reading of one phase, powers in `POWERS` order, the diagonal counted by the
    `country` keep test. `graph` is the map's static adjacency."""
    orders = {power: [item["text"] for item in found] for power, found in phase["orders"].items()}
    matrix = read_phase(orders, phase["units"], phase["centres"], rule=rule)
    record = PhaseRecord(phase["units"], phase["centres"], orders, {})
    reach = reach_by_type(record, graph)
    for index, actor in enumerate(POWERS):
        matrix[index, index] = _country_keeps(phase, actor, reach)
    return matrix


def phase_spread(phase: Phase, graph: Graph) -> np.ndarray:
    """The help the phase's attacks give the victims' other neighbours (`split_spread`), a
    non-negative 7x7 in `POWERS` order, kept apart from `phase_matrix`."""
    orders = {power: [item["text"] for item in found] for power, found in phase["orders"].items()}
    table = power_neighbours(phase["units"], phase["centres"], graph)
    return read_phase_spread(orders, phase["units"], phase["centres"], neighbours=table)[1]


def phase_budgets(phase: Phase) -> np.ndarray:
    """Each power's units at the phase's start, in `POWERS` order."""
    return np.array([len(own_provinces(phase["units"].get(power, ()))) for power in POWERS])


def check_years(phases: Sequence[Phase]) -> None:
    """The phases, taken two at a time, must be whole years, each a spring then a fall movement
    phase of one year (`S1901M`, `F1901M`); anything else fails loud."""
    for first in range(0, len(phases) - 1, PHASES_PER_ROUND):
        spring, fall = phases[first]["phase"], phases[first + 1]["phase"]
        if not (spring[0] == "S" and fall[0] == "F" and spring[1:] == fall[1:]):
            raise ValueError(f"phases {first} and {first + 1} are not one year: {spring}, {fall}")


def year_readings(phases: Sequence[Phase], graph: Graph, rule: str = SUPPORT_RULE) -> Years:
    """The phases read into years; a trailing part-year is counted in `leftover_phases`. `rule` is
    a support rule, or `SPREAD_RULE`, which adds `phase_spread` to the help."""
    check_years(phases)
    direct_rule = SUPPORT_RULE if rule == SPREAD_RULE else rule
    years = len(phases) // PHASES_PER_ROUND
    shape = (years, len(POWERS), len(POWERS))
    helped, hurt = np.zeros(shape), np.zeros(shape)
    keep, budgets = np.zeros((years, len(POWERS))), np.zeros((years, len(POWERS)))
    for position, phase in enumerate(phases[: years * PHASES_PER_ROUND]):
        year = position // PHASES_PER_ROUND
        matrix = phase_matrix(phase, graph, direct_rule)
        keep[year] += np.diag(matrix)
        off_diagonal = matrix - np.diag(np.diag(matrix))
        helped[year] += np.maximum(off_diagonal, 0.0)
        if rule == SPREAD_RULE:
            helped[year] += phase_spread(phase, graph)
        hurt[year] += np.maximum(-off_diagonal, 0.0)
        budgets[year] += phase_budgets(phase)
    return Years(helped, hurt, keep, budgets, len(phases) - years * PHASES_PER_ROUND)


def _decision_row(years: Years, round_index: int, focal: int) -> dict[str, float]:
    budget = float(years.budgets[round_index, focal])
    scale = budget if budget > 0 else 1.0
    helps = years.help[round_index, focal] / scale
    hurts = years.hurt[round_index, focal] / scale
    # Round 0 has no past; a power counts from last year if it acted on the focal in either phase.
    helped_me = years.help[round_index - 1, :, focal] > 0 if round_index else np.zeros(len(POWERS))
    hurt_me = years.hurt[round_index - 1, :, focal] > 0 if round_index else np.zeros(len(POWERS))
    return {
        "round": round_index,
        "help_share": helps.sum(),
        "hurt_share": hurts.sum(),
        "keep_share": years.keep[round_index, focal] / scale,
        "reciprocity": (helps * helped_me).sum(),
        "retaliation": (hurts * hurt_me).sum(),
        "concentration": (helps**2).sum(),
        "undefined": budget == 0,
    }


def decision_features(years: Years, focal: str) -> Decisions:
    """The focal's six features per round, each a share of its budget; stage 1's give, give-back,
    take-back and give concentration, read from help and hurt. Under `SPREAD_RULE` help plus hurt
    can exceed the budget, so a share can pass 1. A round with no unit has no
    denominator: its shares are 0 and `undefined` is True, unless it trails the game, where the
    focal was eliminated and the round is dropped and counted."""
    if focal not in POWERS:
        raise ValueError(f"unknown power {focal!r}; known: {POWERS}")
    seat = POWERS.index(focal)
    alive = np.flatnonzero(years.budgets[:, seat] > 0)
    kept = int(alive[-1]) + 1 if len(alive) else 0
    rows = [_decision_row(years, index, seat) for index in range(kept)]
    frame = pd.DataFrame(rows, columns=["round", *FEATURES, "undefined"])
    return Decisions(frame, len(years.budgets) - kept, years.leftover_phases)


def centres_at(phases: Sequence[Phase], turns: Sequence[int], focal: str) -> dict[int, int]:
    """The focal's supply-centre count once each round in `turns` (1-based years) has settled,
    and at the last phase under `END`. A turn after the game ended raises, as a game won solo
    before it has no such count; the caller decides what that means."""
    if focal not in POWERS:
        raise ValueError(f"unknown power {focal!r}; known: {POWERS}")
    if not phases:
        raise ValueError("a game with no phases has no centre count")
    check_years(phases)
    found = {END: len(phases[-1]["after"]["centres"][focal])}
    for turn in turns:
        last_phase = turn * PHASES_PER_ROUND
        if turn < 1 or last_phase > len(phases):
            raise ValueError(f"turn {turn} is outside the game's {len(phases)} phases")
        found[turn] = len(phases[last_phase - 1]["after"]["centres"][focal])
    return found
