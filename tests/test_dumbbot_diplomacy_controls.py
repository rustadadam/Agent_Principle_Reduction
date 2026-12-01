"""The controls do what their names say, and play legal games that `behaviour` can read."""

import numpy as np
import pytest
from arena.crossplay.dumbbot.constants import DEFAULT_WEIGHTS
from arena.games.diplomacy.translator import Graph, Position, graph_from_map
from diplomacy import Game
from dumbbot_diplomacy.behaviour import decision_features, year_readings
from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.controls import CONTROLS, always_hurt_orders, check_control
from dumbbot_diplomacy.simulate import play_game

# A line PIC - PAR - BUR - MUN: France in PAR, Germany in BUR (or only a centre in MUN).
GRAPH = Graph(
    neighbours={
        "PIC": frozenset({"PAR"}),
        "PAR": frozenset({"PIC", "BUR"}),
        "BUR": frozenset({"PAR", "MUN"}),
        "MUN": frozenset({"BUR"}),
    },
    supply_centres=frozenset({"PAR", "MUN"}),
    homes={},
)
LEGAL = {
    "PAR": ("A PAR H", "A PAR - BUR", "A PAR - PIC"),
    "BUR": ("A BUR H", "A BUR - PAR", "A BUR - MUN"),
}


def test_a_unit_next_to_a_rival_unit_moves_into_it():
    position = Position(
        units={"FRANCE": ("A PAR",), "GERMANY": ("A BUR",)},
        centres={"FRANCE": ("PAR",), "GERMANY": ("MUN",)},
        legal=LEGAL,
    )
    assert always_hurt_orders(position, GRAPH, "FRANCE") == ["A PAR - BUR"]


def test_a_unit_steps_toward_the_nearest_rival_centre_when_none_is_in_reach():
    position = Position(
        units={"FRANCE": ("A PAR",), "GERMANY": ()},
        centres={"FRANCE": ("PAR",), "GERMANY": ("MUN",)},
        legal=LEGAL,
    )
    # BUR is 1 from MUN, PAR is 2, PIC is 3: only BUR is closer.
    assert always_hurt_orders(position, GRAPH, "FRANCE") == ["A PAR - BUR"]


def test_a_unit_with_no_rival_to_reach_holds():
    position = Position(
        units={"FRANCE": ("A PAR",), "GERMANY": ()},
        centres={"FRANCE": ("PAR",), "GERMANY": ()},
        legal=LEGAL,
    )
    assert always_hurt_orders(position, GRAPH, "FRANCE") == ["A PAR H"]


def test_unknown_control_raises():
    with pytest.raises(ValueError, match="unknown control"):
        check_control("always_defect")


@pytest.mark.parametrize("name", sorted(CONTROLS))
def test_a_control_plays_legal_phases_and_behaviour_reads_them(name):
    config = DumbBotDiplomacyConfig(phases=2)
    # play_game raises on an illegal order
    record = play_game(DEFAULT_WEIGHTS, "FRANCE", 1, config, control=name)
    assert [phase["phase"] for phase in record.phases] == ["S1901M", "F1901M"]
    graph = graph_from_map(Game().map)
    features = decision_features(year_readings(record.phases, graph), "FRANCE")
    assert len(features.frame) == 1
    assert np.isfinite(features.frame.to_numpy(dtype=float)).all()
