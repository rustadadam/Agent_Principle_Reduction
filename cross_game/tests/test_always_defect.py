"""The control's row is the hand-worked defection, and it is a legal row that spends the budget."""

import numpy as np
from arena.types import SocialView
from cross_game.always_defect import AlwaysDefectAgent, defect_row, play_always_defect
from hcab_jhg.decisions import FEATURES
from hcab_jhg.simulate import Table

GENOME = "genes_" + "_".join(["10"] * 33)


def test_four_seats_steal_a_slot_from_each_other_seat():
    # Budget 8 over 4 seats is a slot of 2: seat 1 keeps 2 and steals 2 from each other seat.
    row = defect_row(me=1, seats=4, budget=8.0)
    assert row.tolist() == [-2.0, 2.0, -2.0, -2.0]
    assert np.abs(row).sum() == 8.0


def test_agent_row_matches_and_spends_the_budget_in_l1():
    agent = AlwaysDefectAgent()
    view = SocialView(me=2, round=0, received=np.zeros(4), scores=np.full(4, 100.0),
                      influence=np.zeros((4, 4)), budget=8.0, extra={})
    action = agent.act(view)
    assert action.weights.tolist() == [-2.0, -2.0, 2.0, -2.0]
    assert np.abs(action.weights).sum() == action.budget


def test_played_episode_reads_as_pure_taking_in_the_stage_1_features():
    table = Table(seats=4, rounds=3, gene_pool=(GENOME,))
    rows = play_always_defect(GENOME, table, seed=7, seat=1)
    taking = FEATURES.index("take")
    giving = FEATURES.index("give")
    # Three others each lose a slot of 2 of the budget of 8: a take share of 0.75, no give.
    assert np.allclose(rows[:, taking], 0.75)
    assert np.allclose(rows[:, giving], 0.0)
