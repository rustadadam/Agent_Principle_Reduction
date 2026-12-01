"""One Diplomacy game with a focal hCAB genome, played through the translator hub arm.

This is the transfer project's `diplomacy` cell (the independent translator, no map degradation),
built from `arena` directly so the focal seat takes a chosen genome. Each power is a
`GeneSocialAgent`; the six opponents are drawn from a recorded pool, the same six for every focal
genome in the same game.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from arena.agents import GeneSocialAgent
from arena.degrade import preset
from arena.episode import EpisodeResult, play_episode
from arena.games import build
from arena.games.diplomacy.reading import POWERS
from arena.types import SocialAgent
from core.seed import generator

from cross_game.config import CrossGameConfig
from cross_game.control_agents import make_control

GAME = "diplomacy"
OPPONENT_SEATS = len(POWERS) - 1


@dataclass(frozen=True)
class Cell:
    """One game: the focal genome's string, its seed and seat, and the opponents' gene strings."""

    gene_str: str
    seed: int
    seat: int
    pool: tuple[str, ...]
    # A control's name seats that control instead of the genome (then `gene_str` is unused).
    control: str = ""


def arena_options(config: CrossGameConfig) -> dict[str, str | int]:
    """The transfer project's Diplomacy flags that the independent translator reads."""
    return {
        "support_rule": config.help_reading,
        "phases_per_round": config.phases_per_round,
        "standing": "centres",
        "keep": "in-play",
        "shield": "board",
        "protection": "local",
        "keep_orders": "hold",
    }


def opponent_rows(config: CrossGameConfig, pool_size: int, seed: int, seat: int) -> np.ndarray:
    """Six pool rows for one game, drawn with replacement; they depend on the game only."""
    stream = generator(config.draw_seed_start + seed * len(POWERS) + seat)
    return stream.integers(0, pool_size, size=OPPONENT_SEATS)


def seat_agents(
    gene_str: str, seat: int, opponents: Sequence[str], focal: SocialAgent | None = None
) -> list[SocialAgent]:
    """The seven agents in `POWERS` order: the focal in `seat` (`focal` if given, else the genome),
    the opponents elsewhere."""
    if len(opponents) != OPPONENT_SEATS:
        raise ValueError(f"{OPPONENT_SEATS} opponents needed, got {len(opponents)}")
    others = iter(opponents)
    seated = focal if focal is not None else GeneSocialAgent(gene_str)
    return [
        seated if index == seat else GeneSocialAgent(next(others)) for index in range(len(POWERS))
    ]


def play_cell(config: CrossGameConfig, cell: Cell) -> dict:
    """Play one game and return its row; a game that raises or ends with no centres is marked
    failed with the error named, never dropped."""
    rows = opponent_rows(config, len(cell.pool), cell.seed, cell.seat)
    opponents = [cell.pool[row] for row in rows]
    started = time.perf_counter()
    try:
        arena = build(GAME, len(POWERS), config.rounds, arena_options(config))
        focal = make_control(cell.control, cell.seed) if cell.control else None
        agents = seat_agents(cell.gene_str, cell.seat, opponents, focal)
        result = play_episode(
            arena, agents, preset(config.degradation), cell.seed * len(POWERS) + cell.seat
        )
        total = float(result.payoff.sum())
        if not np.isfinite(total) or total <= 0:
            raise ValueError(f"the game ended with {total} centres in total")
    # A failed game is evidence: it is counted in the table, so the error is kept, not raised.
    except Exception as error:  # noqa: BLE001
        failure = f"{type(error).__name__}: {error}"
        return _row(cell, np.nan, np.nan, 0, time.perf_counter() - started, failure)
    final = float(result.payoff[cell.seat])
    seconds = time.perf_counter() - started
    row = _row(cell, final, final / total, len(result.present), seconds, "")
    if config.record:
        row["record"] = focal_record(result, cell.seat)
    return row


def focal_record(result: EpisodeResult, seat: int) -> np.ndarray:
    """The focal seat's rows per round, float32 (rounds, 3, seats): what hCAB decided (`intended`),
    what the translator was handed after any degradation (`delivered`), and what the orders
    realised (`as_if`). Keep is the focal seat's own column."""
    rows = (result.intended, result.delivered, result.as_if)
    return np.stack([block[:, seat, :] for block in rows], axis=1).astype(np.float32)


def _row(
    cell: Cell, final: float, share: float, rounds: int, seconds: float, failure: str
) -> dict:
    return {
        "seed": cell.seed, "seat": cell.seat, "final_centres": final, "centre_share": share,
        "rounds_played": rounds, "seconds": seconds, "failed": bool(failure), "error": failure,
    }
