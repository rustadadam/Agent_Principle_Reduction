"""Play jobs serially or on a pool, with progress and slow-game lines that change nothing.

The watch only logs: it never drops, pads or stops a game, so a slow game still ends up in the
table. With workers a game still running past the timeout is logged once while it runs; in-process
it is logged after it ends, because nothing can interrupt it there.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from multiprocessing import RawArray
from typing import Any

SLOWEST_LOGGED = 10


@dataclass(frozen=True)
class Watch:
    """`report` takes one line; `timeout_s` of None leaves the slow-game lines off."""

    report: Callable[[str], None]
    every: int = 500
    timeout_s: float | None = None


# Set in each worker: when each job started (0 until it does), so the parent can see stalls.
_STARTS = None


def _share_starts(starts) -> None:
    global _STARTS
    _STARTS = starts


def _timed(task: tuple[int, Callable, Any]) -> tuple[int, dict, float]:
    index, play, job = task
    if _STARTS is not None:
        _STARTS[index] = time.time()
    began = time.perf_counter()
    return index, play(job), time.perf_counter() - began


def _stalled(starts, pending: set[int], flagged: set[int], limit: float) -> list[int]:
    """Jobs that started more than `limit` seconds ago, are unfinished and were not yet flagged."""
    now = time.time()
    late = [
        index for index in pending - flagged if starts[index] > 0 and now - starts[index] > limit
    ]
    flagged.update(late)
    return late


def _progress(count: int, total: int, began: float, watch: Watch | None) -> None:
    if watch and (count % watch.every == 0 or count == total):
        watch.report(f"games: {count}/{total} done, {time.perf_counter() - began:.0f}s elapsed")


def _collect_pool(tasks: list[tuple], workers: int, name: Callable, watch: Watch | None) -> list:
    starts = RawArray("d", len(tasks))
    outputs: list[tuple] = []
    pending = {task[0] for task in tasks}
    flagged: set[int] = set()
    began = time.perf_counter()
    timeout = watch.timeout_s if watch else None
    poll = max(1.0, min(30.0, timeout / 4)) if timeout else None
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_share_starts, initargs=(starts,)
    ) as pool:
        waiting = {pool.submit(_timed, task) for task in tasks}
        while waiting:
            done, waiting = wait(waiting, timeout=poll, return_when=FIRST_COMPLETED)
            for future in done:
                output = future.result()
                outputs.append(output)
                pending.discard(output[0])
                _progress(len(outputs), len(tasks), began, watch)
            for index in _stalled(starts, pending, flagged, timeout) if timeout else []:
                watch.report(f"game still running after {timeout:.0f}s: {name(tasks[index][2])}")
    return outputs


def _collect_serial(tasks: list[tuple], name: Callable, watch: Watch | None) -> list:
    outputs: list[tuple] = []
    began = time.perf_counter()
    for task in tasks:
        output = _timed(task)
        outputs.append(output)
        if watch and watch.timeout_s and output[2] > watch.timeout_s:
            watch.report(
                f"game took {output[2]:.0f}s (over {watch.timeout_s:.0f}s): {name(task[2])}"
            )
        _progress(len(outputs), len(tasks), began, watch)
    return outputs


def collect(
    jobs: Sequence, play: Callable, workers: int, name: Callable[[Any], str], watch: Watch | None
) -> list[dict]:
    """`play(job)` for every job, in job order however the games finish.

    `play` must be a module-level function when `workers > 1`; `name(job)` identifies a job in a
    log line.
    """
    tasks = [(index, play, job) for index, job in enumerate(jobs)]
    if workers > 1:
        outputs = _collect_pool(tasks, workers, name, watch)
    else:
        outputs = _collect_serial(tasks, name, watch)
    ordered = sorted(outputs, key=lambda output: output[0])
    if watch:
        for index, _, took in sorted(ordered, key=lambda output: -output[2])[:SLOWEST_LOGGED]:
            watch.report(f"slow game {took:.1f}s: {name(jobs[index])}")
    return [row for _, row, _ in ordered]
