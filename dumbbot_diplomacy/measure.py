"""Playing games and reading each one as a decision vector, the shape the Level 1 maths takes.

A game's vector is its focal's six features per round (round-major, like `coordinate_labels`).
A round the focal did not reach (eliminated, or a solo win) reads as zeros and is counted.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from multiprocessing import RawArray

import numpy as np
from arena.crossplay.dumbbot.constants import DumbWeights
from arena.games.diplomacy.reading import POWERS
from arena.games.diplomacy.translator import graph_from_map
from core.metrics import MetricLog
from diplomacy import Game

from dumbbot_diplomacy.behaviour import FEATURES, Decisions, decision_features, year_readings
from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.simulate import GameRecord, play_game

Episode = tuple[int, int]  # (seed, focal rotation)
# One game: its decision vector, the rounds it could not fill, and optionally the wait cycles
# DumbBot broke (a play that reports two values counts zero).
Play = Callable[[DumbWeights, int, int, DumbBotDiplomacyConfig], tuple]


@dataclass(frozen=True)
class Played:
    """`values[g, e]` the vector of genome g in episode e; `padded[g, e]` its zero-filled rounds.
    Timing is diagnostic only: nothing downstream reads `seconds`."""

    values: np.ndarray
    padded: np.ndarray
    seconds: np.ndarray  # `seconds[g, e]`: wall time of that game
    cycle_breaks: np.ndarray | None = None  # `cycle_breaks[g, e]`: wait cycles broken in it


def coordinate_labels(rounds: int) -> list[str]:
    """`r{t:02d}.{feature}` for every round and feature, round-major."""
    return [f"r{index:02d}.{feature}" for index in range(rounds) for feature in FEATURES]


def episode_list(seed_start: int, n_seeds: int, focal_seats: int) -> list[Episode]:
    """(seed, rotation) pairs, seed-major."""
    return [
        (seed, seat)
        for seed in range(seed_start, seed_start + n_seeds)
        for seat in range(focal_seats)
    ]


def vector_of(decisions: Decisions, rounds: int) -> tuple[np.ndarray, int]:
    """The decision vector of `rounds` rounds, and how many were zero-filled."""
    frame = decisions.frame
    if len(frame) > rounds:
        raise ValueError(f"{len(frame)} rounds read but the game has {rounds}")
    grid = np.zeros((rounds, len(FEATURES)))
    grid[: len(frame)] = frame[list(FEATURES)].to_numpy(dtype=float)
    return grid.ravel(), rounds - len(frame)


def read_record(record: GameRecord, config: DumbBotDiplomacyConfig) -> tuple[np.ndarray, int]:
    """A finished game as its focal's decision vector, and the rounds that were zero-filled."""
    years = year_readings(record.phases, graph_from_map(Game().map), config.help_rule)
    return vector_of(decision_features(years, record.focal), config.phases // 2)


def play_vector(
    weights: DumbWeights, seed: int, rotation: int, config: DumbBotDiplomacyConfig
) -> tuple[np.ndarray, int, int]:
    """Play one game, focal in seat `rotation % 7`; return its reading and its cycle count."""
    focal = POWERS[rotation % len(POWERS)]
    record = play_game(weights, focal, seed, config)
    return (*read_record(record, config), record.cycle_breaks)


@dataclass(frozen=True)
class Watch:
    """Progress and slow-game logging for `measure`; it never changes a game or drops one.

    `report` takes one line. `describe(seed, rotation)` adds identifiers (a pool's draw indices).
    `timeout_s` of None is off; with workers a game still running past it is logged once, and
    in-process a game is logged after it ends, because nothing can interrupt it there.
    """

    report: Callable[[str], None]
    every: int = 500
    timeout_s: float | None = None
    describe: Callable[[int, int], str] | None = None


def watch_of(
    config: DumbBotDiplomacyConfig,
    log: MetricLog,
    describe: Callable[[int, int], str] | None = None,
) -> Watch:
    """A watch that prints to the job's stdout and appends to the run's log."""

    def report(line: str) -> None:
        print(line, flush=True)
        log.log(kind="measure_progress", message=line)

    return Watch(report, config.progress_every, config.game_timeout_s, describe)


# Set in each worker: when each job started (0 until it does), so the parent can see stalls.
_STARTS = None


def _share_starts(starts) -> None:
    global _STARTS
    _STARTS = starts


def _play_job(job: tuple[int, Play, DumbWeights, int, int, DumbBotDiplomacyConfig]):
    index, play, weights, seed, rotation, config = job
    if _STARTS is not None:
        _STARTS[index] = time.time()
    began = time.perf_counter()
    vector, padded, *rest = play(weights, seed, rotation, config)
    return index, vector, padded, time.perf_counter() - began, rest[0] if rest else 0


def _name(index: int, episodes: Sequence[Episode], watch: Watch) -> str:
    genome, game = divmod(index, len(episodes))
    seed, rotation = episodes[game]
    extra = watch.describe(seed, rotation) if watch.describe else ""
    return f"genome_index={genome} seed={seed} rotation={rotation} {extra}".strip()


def _stalled(starts, pending: set[int], flagged: set[int], limit: float) -> list[int]:
    """Jobs that started more than `limit` seconds ago, are unfinished, and were not yet flagged."""
    now = time.time()
    late = [
        index for index in pending - flagged if starts[index] > 0 and now - starts[index] > limit
    ]
    flagged.update(late)
    return late


def _collect_pool(jobs: list[tuple], workers: int, episodes, watch: Watch | None) -> list[tuple]:
    """Results in completion order, with progress and stall lines; `jobs` index their own slot."""
    starts = RawArray("d", len(jobs))
    outputs: list[tuple] = []
    pending = {job[0] for job in jobs}
    flagged: set[int] = set()
    poll = max(1.0, min(30.0, watch.timeout_s / 4)) if watch and watch.timeout_s else None
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_share_starts, initargs=(starts,)
    ) as pool:
        waiting = {pool.submit(_play_job, job) for job in jobs}
        while waiting:
            done, waiting = wait(waiting, timeout=poll, return_when=FIRST_COMPLETED)
            for future in done:
                output = future.result()
                outputs.append(output)
                pending.discard(output[0])
                _progress(len(outputs), len(jobs), watch)
            if watch and watch.timeout_s:
                for index in _stalled(starts, pending, flagged, watch.timeout_s):
                    watch.report(
                        f"game still running after {watch.timeout_s:.0f}s: "
                        f"{_name(index, episodes, watch)}"
                    )
    return outputs


def _collect_serial(jobs: list[tuple], episodes, watch: Watch | None) -> list[tuple]:
    outputs = []
    for job in jobs:
        output = _play_job(job)
        outputs.append(output)
        if watch and watch.timeout_s and output[3] > watch.timeout_s:
            watch.report(
                f"game took {output[3]:.0f}s (over {watch.timeout_s:.0f}s): "
                f"{_name(output[0], episodes, watch)}"
            )
        _progress(len(outputs), len(jobs), watch)
    return outputs


def _progress(count: int, total: int, watch: Watch | None) -> None:
    if watch and (count % watch.every == 0 or count == total):
        watch.report(f"measure: {count}/{total} games done")


def _report_slowest(seconds: np.ndarray, episodes, watch: Watch, top: int = 10) -> None:
    flat = seconds.ravel()
    for index in np.argsort(-flat, kind="stable")[:top]:
        watch.report(f"slow game {flat[index]:.1f}s: {_name(int(index), episodes, watch)}")


def measure(
    weights: Sequence[DumbWeights],
    episodes: Sequence[Episode],
    config: DumbBotDiplomacyConfig,
    workers: int = 1,
    play: Play = play_vector,
    watch: Watch | None = None,
) -> Played:
    """Every genome plays the same `episodes`, so the opponents' coins are common across genomes.
    `play` must be a module-level function when `workers > 1`. Results are in job order however
    the games finish; `watch` only logs."""
    jobs = [
        (genome * len(episodes) + game, play, found, seed, seat, config)
        for genome, found in enumerate(weights)
        for game, (seed, seat) in enumerate(episodes)
    ]
    if not jobs:
        raise ValueError("measure needs at least one genome and one episode")
    if workers > 1:
        outputs = _collect_pool(jobs, workers, episodes, watch)
    else:
        outputs = _collect_serial(jobs, episodes, watch)
    ordered = sorted(outputs, key=lambda output: output[0])
    shape = (len(weights), len(episodes))
    values = np.stack([vector for _, vector, *_ in ordered]).reshape(*shape, -1)
    padded = np.array([count for _, _, count, *_ in ordered]).reshape(shape)
    seconds = np.array([took for _, _, _, took, _ in ordered]).reshape(shape)
    cycles = np.array([count for *_, count in ordered]).reshape(shape)
    if watch:
        _report_slowest(seconds, episodes, watch)
    return Played(values, padded, seconds, cycles)
