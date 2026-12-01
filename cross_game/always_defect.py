"""The always-defect JHG control: gives nothing, steals a full slot from every other seat.

Each seat has a slot of `budget / seats` tokens, as in `arena.jhg_random`. Toward every other seat
the control steals the whole slot and keeps its own, so the row spends exactly the budget in L1. It
never reads the view, and `play_always_defect` seats it as `hcab_jhg.simulate.play_one` seats hCAB,
so its decision rows are the stage 1 behaviour features.
"""

import numpy as np
from arena.agents import build_roster
from arena.degrade import preset
from arena.episode import play_episode
from arena.games import build
from arena.types import ArenaSpec, SocialAction, SocialView
from core.seed import generator
from hcab_jhg.decisions import decision_rows
from hcab_jhg.simulate import Table

NAME = "always-defect"


def defect_row(me: int, seats: int, budget: float) -> np.ndarray:
    """A signed row that steals one slot from every other seat and keeps the own slot."""
    slot = budget / seats
    weights = np.full(seats, -slot)
    weights[me] = slot
    return weights


class AlwaysDefectAgent:
    """Steals from everyone every round, in any seat of any rung that speaks the signed row."""

    def reset(self, seat: int, spec: ArenaSpec) -> None:
        """Nothing to set up: the move never depends on the seat's history."""

    def act(self, view: SocialView) -> SocialAction:
        weights = defect_row(view.me, len(view.scores), view.budget)
        return SocialAction(me=view.me, weights=weights, budget=view.budget)


def play_always_defect(gene_str: str, table: Table, seed: int, seat: int) -> np.ndarray:
    """(rounds, 8) decision rows of the control, the signature `hcab_jhg.simulate.measure` expects.

    `gene_str` is ignored: the control has no genes. The seeding and opponents mirror `play_one`.
    """
    arena = build("jhg", table.seats, table.rounds, {})
    roster_rng = generator(seed * 1000 + seat)
    agents = build_roster(
        "jhg", arena.spec, seat, AlwaysDefectAgent(), table.roster, table.gene_pool, roster_rng
    )
    result = play_episode(arena, agents, preset("none"), seed * 1000 + seat)
    return decision_rows(result.as_if, result.scores, seat, arena.spec.budget)
