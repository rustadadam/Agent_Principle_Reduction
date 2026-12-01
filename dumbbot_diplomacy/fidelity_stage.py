"""The fidelity stage: play each sampled genome against its reduced versions, paired by game.

This is the I/O edge of the ladder: it reads a Level 1 run, plays the games and writes the run
files. `play` is an argument so a test can run it without the engine. The verdicts themselves are
`reduction.fidelity`, with the registered stop rule unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from core.metrics import MetricLog, eval_file
from core.run import Run
from reduction.fidelity import reduced_step, step_verdict, within_fraction

from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.knobs import KNOBS, defaults, knob_names, to_theta, weights_of
from dumbbot_diplomacy.level1_stage import LEVEL1_FILE
from dumbbot_diplomacy.measure import (
    Episode,
    Play,
    coordinate_labels,
    episode_list,
    measure,
    play_vector,
    watch_of,
)
from dumbbot_diplomacy.population import default_prior, design, ladder_constants, reduced_theta

FIDELITY_FILE = "fidelity.npz"


def ladder_episodes(config: DumbBotDiplomacyConfig) -> list[Episode]:
    """`ladder_seeds` seeds, each in every focal seat; the same games for every variant."""
    return episode_list(config.fidelity_seed_start, config.ladder_seeds, config.focal_seats)


def kept_mask(config: DumbBotDiplomacyConfig) -> np.ndarray:
    """Level 1's kept-coordinate mask, checked against this config's round count."""
    if not config.level1_run:
        raise ValueError("level1_run is empty: the ladder compares Level 1's kept coordinates")
    with np.load(Path(config.level1_run) / LEVEL1_FILE) as data:
        labels, mask = [str(label) for label in data["labels"]], data["mask"]
    if labels != coordinate_labels(config.phases // 2):
        raise ValueError("the Level 1 run's coordinates differ from this config's phases")
    return mask


def _log_genome(
    log: MetricLog, index: int, played: np.ndarray, padded: np.ndarray,
    thetas: np.ndarray, constants: Sequence[dict[str, float]],
) -> list[float]:
    """Log each step's fidelity for one genome; return its fractions."""
    fractions = []
    for step, (reduced, fixed) in enumerate(zip(played[1:], constants, strict=True)):
        fraction = within_fraction(played[0], reduced)
        fractions.append(fraction)
        log.log(
            kind="fidelity", genome_index=index, step=step, n_free=len(KNOBS) - len(fixed),
            fraction_within=fraction, identical=bool(np.array_equal(thetas[step + 1], thetas[0])),
            padded_rounds=int(padded[step + 1].sum()),
        )
    return fractions


def _log_verdicts(
    log: MetricLog, order: Sequence[str], constants: Sequence[dict[str, float]],
    fractions: np.ndarray,
) -> None:
    """One `step` record per step, then the `reduced_model` record."""
    verdicts = [step_verdict(fractions[:, step]) for step in range(len(constants))]
    for step, (fixed, verdict) in enumerate(zip(constants, verdicts, strict=True)):
        log.log(
            kind="step", step=step, n_free=len(KNOBS) - len(fixed), held=order[step], **verdict
        )
    last = reduced_step([verdict["passes"] for verdict in verdicts])
    free = len(KNOBS) if last < 0 else len(KNOBS) - len(constants[last])
    log.log(kind="reduced_model", step=last, n_free=free)


def run_dip_fidelity(config: DumbBotDiplomacyConfig, run: Run, play: Play = play_vector) -> None:
    """Write `fidelity.npz` and `eval_fidelity.jsonl`: each genome against its reduced versions."""
    if not config.ladder_order:
        raise ValueError("ladder_order is empty: write it from Level 1's loadings before this run")
    mask = kept_mask(config)
    centre = dict(zip(knob_names(), to_theta(defaults()), strict=True))
    constants = ladder_constants(config.ladder_order, centre)
    population = design(config.population_size, config.population_seed, default_prior())
    episodes = ladder_episodes(config)

    log = MetricLog(run.file(eval_file("fidelity")))
    fractions = []
    for index, genome in enumerate(population):
        thetas = np.stack([genome] + [reduced_theta(genome, fixed) for fixed in constants])
        weights = [weights_of(theta) for theta in thetas]
        played = measure(
            weights, episodes, config, config.workers, play, watch_of(config, log)
        )
        fractions.append(
            _log_genome(log, index, played.values[:, :, mask], played.padded, thetas, constants)
        )
    _log_verdicts(log, config.ladder_order, constants, np.array(fractions))
    np.savez(
        run.file(FIDELITY_FILE),
        fraction_within=np.array(fractions),
        population=population,
        order=np.array(config.ladder_order),
        n_free=np.array([len(KNOBS) - len(fixed) for fixed in constants]),
    )
