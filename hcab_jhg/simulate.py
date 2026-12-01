"""Play real hCAB in the JHG and return its per-episode decision rows."""

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from arena.agents import GeneSocialAgent, build_roster
from arena.degrade import preset
from arena.episode import play_episode
from arena.games import build
from arena.genome import GENE_NAMES, Genome
from core.seed import generator

from hcab_jhg.decisions import FEATURES, decision_rows


@dataclass(frozen=True)
class Table:
    seats: int
    rounds: int
    gene_pool: tuple[str, ...]
    roster: str = "literature"


def episode_list(
    seed_start: int, n_seeds: int, focal_seats: Sequence[int]
) -> list[tuple[int, int]]:
    """(seed, seat) pairs, seed-major."""
    return [
        (seed, seat)
        for seed in range(seed_start, seed_start + n_seeds)
        for seat in focal_seats
    ]


def play_one(gene_str: str, table: Table, seed: int, seat: int) -> np.ndarray:
    """(rounds, 8) decision rows of the focal seat; the seeding mirrors `arena.episode.evaluate`."""
    arena = build("jhg", table.seats, table.rounds, {})
    focal = GeneSocialAgent(gene_str)
    roster_rng = generator(seed * 1000 + seat)
    agents = build_roster("jhg", arena.spec, seat, focal, table.roster, table.gene_pool, roster_rng)
    result = play_episode(arena, agents, preset("none"), seed * 1000 + seat)
    return decision_rows(result.as_if, result.scores, seat, arena.spec.budget)


def _play_job(job: tuple[Callable, str, Table, int, int]) -> np.ndarray:
    play, gene_str, table, seed, seat = job
    return play(gene_str, table, seed, seat)


def _flatten(rows: np.ndarray, table: Table) -> np.ndarray:
    if rows.shape != (table.rounds, len(FEATURES)):
        expected = (table.rounds, len(FEATURES))
        raise ValueError(f"play returned rows of shape {rows.shape}, expected {expected}")
    return rows.reshape(-1)


def measure(
    gene_strs: Sequence[str],
    table: Table,
    episodes: Sequence[tuple[int, int]],
    workers: int,
    play: Callable = play_one,
) -> np.ndarray:
    """(n_genomes, n_episodes, rounds * 8), round-major like `coordinate_labels`.

    Every genome must be given the same `episodes` list: that is what makes the opponents common
    random numbers across genomes. `play` must be a module-level function when `workers > 1`.
    """
    jobs = [
        (play, gene_str, table, seed, seat) for gene_str in gene_strs for seed, seat in episodes
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outputs = list(pool.map(_play_job, jobs))
    else:
        outputs = [_play_job(job) for job in jobs]
    flat = np.stack([_flatten(rows, table) for rows in outputs])
    return flat.reshape(len(gene_strs), len(episodes), table.rounds * len(FEATURES))


def genome_to_str(values: dict[str, int]) -> str:
    return Genome(np.array([values[name] for name in GENE_NAMES])).gene_str()
