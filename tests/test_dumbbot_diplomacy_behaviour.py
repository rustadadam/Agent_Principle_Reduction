"""The decision features, worked by hand on a small board (France is the focal).

Centres: France PAR MAR BRE, Germany MUN BER, England LON EDI, Italy ROM VEN NAP. Rule `split`, keep
by the `country` test on the standard map's adjacency. Each round is two phases.
"""

import pytest
from arena.games.diplomacy.reading import SPREAD_RULE
from arena.games.diplomacy.translator import graph_from_map
from diplomacy import Game
from dumbbot_diplomacy.behaviour import (
    centres_at,
    decision_features,
    phase_matrix,
    phase_spread,
    year_readings,
)

ENG, FRA, GER, ITA = 1, 2, 3, 4  # indices in POWERS order
GRAPH = graph_from_map(Game().map)
CENTRES = {
    "FRANCE": ["PAR", "MAR", "BRE"],
    "GERMANY": ["MUN", "BER"],
    "ENGLAND": ["LON", "EDI"],
    "ITALY": ["ROM", "VEN", "NAP"],
}


def _phase(name: str, units: dict[str, list[str]], orders: dict[str, list[str]]) -> dict:
    return {
        "phase": name,
        "units": units,
        "centres": CENTRES,
        "orders": {power: [{"text": text} for text in found] for power, found in orders.items()},
        "after": {"centres": {"FRANCE": CENTRES["FRANCE"]}},
    }


def _spring_zero() -> dict:
    units = {
        "FRANCE": ["A PAR", "A MAR", "F BRE"],
        "GERMANY": ["A MUN", "A BUR"],
        "ENGLAND": ["F ENG", "F EDI"],
        "ITALY": ["A PIE"],
    }
    orders = {
        # hurt Germany (holds BUR); hold MAR (German BUR can move in); help England into empty MAO
        "FRANCE": ["A PAR - BUR", "A MAR H", "F BRE S F ENG - MAO"],
        "GERMANY": ["A BUR H", "A MUN H"],
        "ENGLAND": ["F ENG - BRE", "F EDI H"],  # hurts France (BRE)
        "ITALY": ["A PIE S A MAR"],  # helps France
    }
    return _phase("S1901M", units, orders)


def _fall_zero() -> dict:
    units = {
        "FRANCE": ["A BUR", "A MAR", "F BRE"],
        "GERMANY": ["A MUN", "A BER"],
        "ENGLAND": ["F ENG", "F EDI"],
        "ITALY": ["A PIE"],
    }
    orders = {
        # hurt Germany (holds MUN); onto neutral SPA (idle); hold BRE (English F ENG can move in)
        "FRANCE": ["A BUR - MUN", "A MAR - SPA", "F BRE H"],
        "GERMANY": ["A MUN H", "A BER H"],
        "ENGLAND": ["F ENG H", "F EDI H"],
        "ITALY": ["A PIE H"],
    }
    return _phase("F1901M", units, orders)


def _spring_one() -> dict:
    units = {
        "FRANCE": ["A PAR", "A MAR", "F BRE"],
        "GERMANY": ["A MUN", "A BUR"],
        "ENGLAND": ["F ENG", "F EDI"],
        "ITALY": ["A PIE"],
    }
    orders = {
        # two hurt Germany (own move, own support of it); one help Italy (support-hold)
        "FRANCE": ["A PAR - BUR", "A MAR S A PAR - BUR", "F BRE S A PIE"],
        "GERMANY": ["A MUN H", "A BUR H"],
        "ENGLAND": ["F ENG H", "F EDI H"],
        "ITALY": ["A PIE H"],
    }
    return _phase("S1902M", units, orders)


def _fall_one() -> dict:
    units = {
        "FRANCE": ["A BUR", "A MAR", "F BRE"],
        "GERMANY": ["A MUN", "A BER"],
        "ENGLAND": ["F ENG", "F EDI"],
        "ITALY": ["A ROM"],
    }
    orders = {
        # help Italy; hold MAR, which no other power's unit can reach (idle); hurt England in ENG
        "FRANCE": ["A BUR S A ROM", "A MAR H", "F BRE - ENG"],
        "GERMANY": ["A MUN H", "A BER H"],
        "ENGLAND": ["F ENG H", "F EDI H"],
        "ITALY": ["A ROM H"],
    }
    return _phase("F1902M", units, orders)


def _two_rounds() -> list[dict]:
    return [_spring_zero(), _fall_zero(), _spring_one(), _fall_one()]


def test_phase_matrix_rows_by_hand() -> None:
    matrix = phase_matrix(_spring_zero(), GRAPH)
    # France: hurt Germany 1, help England 1, keep 1 (MAR held, German BUR can move in).
    assert matrix[FRA, GER] == -1 and matrix[FRA, ENG] == 1 and matrix[FRA, FRA] == 1
    assert matrix[ENG, FRA] == -1 and matrix[ITA, FRA] == 1
    # Germany's holds at BUR and MUN defend no centre it owns that a rival can reach.
    assert matrix[GER, GER] == 0
    fall = phase_matrix(_fall_zero(), GRAPH)
    # The move onto neutral SPA is idle; BRE is held and English F ENG can move in.
    assert fall[FRA, FRA] == 1 and fall[FRA, GER] == -1
    # MAR in the fall of year two: no rival unit can reach it, so the hold is idle.
    assert phase_matrix(_fall_one(), GRAPH)[FRA, FRA] == 0


def test_round_features_by_hand() -> None:
    years = year_readings(_two_rounds(), GRAPH)
    assert years.help.shape == (2, 7, 7) and years.leftover_phases == 0
    assert years.budgets[0, FRA] == 6
    decisions = decision_features(years, "FRANCE")
    zero, one = decisions.frame.iloc[0], decisions.frame.iloc[1]
    # Round 0: help England 1, hurt Germany 2, keep 2 (MAR, BRE) of a budget of 6.
    assert zero["help_share"] == pytest.approx(1 / 6)
    assert zero["hurt_share"] == pytest.approx(2 / 6)
    assert zero["keep_share"] == pytest.approx(2 / 6)
    assert zero["concentration"] == pytest.approx(1 / 36)
    assert zero["reciprocity"] == 0 and zero["retaliation"] == 0  # no round before it
    # Round 1: help Italy 2; hurt Germany 2 and England 1; keep 0.
    assert one["help_share"] == pytest.approx(2 / 6)
    assert one["hurt_share"] == pytest.approx(3 / 6)
    assert one["keep_share"] == 0
    assert one["concentration"] == pytest.approx(4 / 36)
    # Italy helped France in round 0, so the 2/6 help to Italy is all reciprocity (France helped
    # England in round 0, who gets none now). England hurt France in round 0, so only the 1/6 hurt
    # to England is retaliation (France hurt Germany in round 0, who did not hurt it).
    assert one["reciprocity"] == pytest.approx(2 / 6)
    assert one["retaliation"] == pytest.approx(1 / 6)
    assert not decisions.frame["undefined"].any()
    assert decisions.dropped_rounds == 0


def test_help_and_hurt_in_different_phases_do_not_cancel() -> None:
    units = {"FRANCE": ["A PAR"], "GERMANY": ["A BUR", "A MUN"]}
    spring = _phase("S1901M", units, {"FRANCE": ["A PAR - BUR"]})
    fall = _phase("F1901M", units, {"FRANCE": ["A PAR S A MUN"]})
    row = decision_features(year_readings([spring, fall], GRAPH), "FRANCE").frame.iloc[0]
    assert row["help_share"] == pytest.approx(1 / 2) and row["hurt_share"] == pytest.approx(1 / 2)


def test_eliminated_focal_drops_trailing_rounds_and_counts_them() -> None:
    gone = {"FRANCE": [], "GERMANY": ["A MUN"], "ENGLAND": ["F ENG"]}
    orders = {"GERMANY": ["A MUN H"], "ENGLAND": ["F ENG H"]}
    tail = [
        _phase("S1903M", gone, orders),
        _phase("F1903M", gone, orders),
        _phase("S1904M", gone, orders),
    ]
    years = year_readings([*_two_rounds(), *tail], GRAPH)
    decisions = decision_features(years, "FRANCE")
    assert len(decisions.frame) == 2 and decisions.dropped_rounds == 1
    assert decisions.leftover_phases == 1  # the seventh phase fills no year
    assert years.help.shape[0] == 3


def test_phases_out_of_order_fail_loud() -> None:
    with pytest.raises(ValueError):
        year_readings([_fall_zero(), _spring_one()], GRAPH)
    with pytest.raises(ValueError):
        centres_at([_spring_zero(), _fall_one()], [1], "FRANCE")


def test_the_opt_in_spread_rule_helps_the_victims_other_neighbours() -> None:
    # Germany (MUN, BER) borders Austria (A BOH) and Russia (A SIL): France's attack on MUN is hurt
    # 1 to Germany and help 1/2 to each; in a two-phase year of budget 2 the focal's shares are
    # help 1/2 (two halves of 1/4), hurt 1/2, concentration 2 * (1/4)^2.
    units = {"FRANCE": ["A BUR"], "GERMANY": ["A MUN"], "AUSTRIA": ["A BOH"], "RUSSIA": ["A SIL"]}
    spring = _phase("S1901M", units, {"FRANCE": ["A BUR - MUN"]})
    assert phase_matrix(spring, GRAPH)[FRA, 0] == 0  # the default rule reads no help
    assert phase_matrix(spring, GRAPH)[FRA, GER] == -1  # and the direct hurt is the same
    spread = phase_spread(spring, GRAPH)
    assert spread[FRA, 0] == 0.5 and spread[FRA, 5] == 0.5 and spread[FRA, GER] == 0  # AUT, RUS
    fall = _phase("F1901M", units, {"FRANCE": ["A BUR H"]})
    row = decision_features(year_readings([spring, fall], GRAPH, SPREAD_RULE), "FRANCE").frame.iloc[
        0
    ]
    assert row["help_share"] == pytest.approx(1 / 2) and row["hurt_share"] == pytest.approx(1 / 2)
    assert row["concentration"] == pytest.approx(1 / 8)


def test_spread_help_never_nets_away_a_direct_hurt_in_a_year() -> None:
    # France attacks Germany (MUN) and Austria (TYR), which touch: each attack's help goes to the
    # other victim, so the year's hurt stays 2 (1 each) and the help is 2 (1 each), budget 2 x 2.
    units = {"FRANCE": ["A BUR", "A PIE"], "GERMANY": ["A MUN"], "AUSTRIA": ["A TYR"]}
    orders = {"FRANCE": ["A BUR - MUN", "A PIE - TYR"]}
    phases = [_phase("S1901M", units, orders), _phase("F1901M", units, {})]
    row = decision_features(year_readings(phases, GRAPH, SPREAD_RULE), "FRANCE").frame.iloc[0]
    assert row["hurt_share"] == pytest.approx(2 / 4) and row["help_share"] == pytest.approx(2 / 4)
    plain = decision_features(year_readings(phases, GRAPH), "FRANCE").frame.iloc[0]
    assert plain["hurt_share"] == pytest.approx(2 / 4) and plain["help_share"] == 0
