"""The two JHG controls as seat-fillers: which one, and how it plays the JHG.

Both speak the signed row, so the same agent sits in the JHG and, through the translator, in
Diplomacy. `jhg-random` is `arena`'s; always-defect is this folder's.
"""

from __future__ import annotations

import numpy as np
from arena.agents import build_roster
from arena.degrade import preset
from arena.episode import play_episode
from arena.games import build
from arena.jhg_random import NAME as JHG_RANDOM
from arena.jhg_random import JhgRandomAgent
from arena.types import SocialAgent
from core.seed import generator
from hcab_jhg.decisions import decision_rows
from hcab_jhg.simulate import Table

from cross_game.always_defect import NAME as ALWAYS_DEFECT
from cross_game.always_defect import AlwaysDefectAgent, play_always_defect

CONTROLS = (JHG_RANDOM, ALWAYS_DEFECT)


def make_control(name: str, seed: int) -> SocialAgent:
    """A fresh control agent; `seed` is the game's, so each game's random row stream differs."""
    if name == JHG_RANDOM:
        return JhgRandomAgent(seed)
    if name == ALWAYS_DEFECT:
        return AlwaysDefectAgent()
    raise ValueError(f"unknown control {name!r}; known: {CONTROLS}")


def play_jhg_random(gene_str: str, table: Table, seed: int, seat: int) -> np.ndarray:
    """(rounds, 8) decision rows of `jhg-random`, seated as `play_always_defect` seats its control.

    `gene_str` is ignored; the signature is `hcab_jhg.simulate.measure`'s `play`.
    """
    arena = build("jhg", table.seats, table.rounds, {})
    roster_rng = generator(seed * 1000 + seat)
    agents = build_roster(
        "jhg", arena.spec, seat, make_control(JHG_RANDOM, seed), table.roster, table.gene_pool,
        roster_rng,
    )
    result = play_episode(arena, agents, preset("none"), seed * 1000 + seat)
    return decision_rows(result.as_if, result.scores, seat, arena.spec.budget)


JHG_PLAYS = {JHG_RANDOM: play_jhg_random, ALWAYS_DEFECT: play_always_defect}
