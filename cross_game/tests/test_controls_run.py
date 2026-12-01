"""The controls must play the same games as each other and sit in the focal seat."""

import pandas as pd
import pytest
from arena.games.diplomacy.reading import POWERS
from cross_game.always_defect import AlwaysDefectAgent
from cross_game.controls_stage import control_means, control_plan
from cross_game.dip_play import seat_agents
from cross_game.pilot import SEATS


def test_every_control_plays_the_same_seed_and_seat_games_from_its_block():
    plan = control_plan(["a", "b"], 14, 60_000)
    first, second = plan[plan["control"] == "a"], plan[plan["control"] == "b"]
    assert first["seed"].tolist() == second["seed"].tolist() == [60_000] * 7 + [60_001] * 7
    assert first["seat"].tolist() == list(range(SEATS)) * 2


def test_a_control_takes_the_focal_seat_and_the_genome_the_rest():
    agents = seat_agents("", 3, ["genes_1"] * (len(POWERS) - 1), AlwaysDefectAgent())
    assert [isinstance(agent, AlwaysDefectAgent) for agent in agents] == [
        index == 3 for index in range(len(POWERS))
    ]


def test_control_means_average_each_control_over_its_played_games():
    games = pd.DataFrame({
        "control": ["a", "a", "b"], "final_centres": [4.0, 2.0, 6.0],
        "centre_share": [0.4, 0.2, 0.6], "failed": [False, False, False],
    })
    means = control_means(games).set_index("control")
    assert means.loc["a", "centre_share"] == pytest.approx(0.3)
    assert means.loc["b", "games"] == 1
