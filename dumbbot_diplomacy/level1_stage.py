"""The Level 1 stage: measure the default DumbBot's Jacobian in θ, test gate G1.

This is the I/O edge of Level 1: it plays the games and writes the run files. `play` is an
argument so a test can run it without the engine. The center is the default weights, so there is
no genome loader.
"""

from __future__ import annotations

import numpy as np
from core.metrics import MetricLog, eval_file
from core.run import Run
from reduction.sensitivity import fisher_bundle, g1_gate, jacobian_genes
from reduction.stats import Measured, apply_mask, keep_mask, summarise

from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.knobs import FIXED, defaults, knob_names, to_theta, weights_of
from dumbbot_diplomacy.level1 import block_episodes, knob_probes, probe_ends, probe_means
from dumbbot_diplomacy.measure import Play, coordinate_labels, measure, play_vector, watch_of

LEVEL1_FILE = "level1.npz"


def _measure_center(
    config: DumbBotDiplomacyConfig,
    theta: np.ndarray,
    blocks: list[list[tuple[int, int]]],
    labels: list[str],
    log: MetricLog,
    play: Play,
) -> tuple[np.ndarray, np.ndarray, Measured]:
    """Center episodes (block order), the keep mask, and the masked pooled summary."""
    pooled = [episode for block in blocks for episode in block]
    played = measure(
        [weights_of(theta)], pooled, config, config.workers, play, watch_of(config, log)
    )
    episodes = played.values[0]
    full = summarise(episodes, labels)
    mask = keep_mask(full)
    dropped = [label for label, keep in zip(labels, mask, strict=True) if not keep]
    log.log(
        kind="dropped_coordinates",
        n_dropped=len(dropped),
        labels=dropped,
        padded_rounds=int(played.padded.sum()),
        episodes=len(pooled),
    )
    return episodes, mask, apply_mask(full, mask)


def _jacobian_arrays(
    config: DumbBotDiplomacyConfig,
    theta: np.ndarray,
    blocks: list[list[tuple[int, int]]],
    center_episodes: np.ndarray,
    mask: np.ndarray,
    se: np.ndarray,
    log: MetricLog,
    play: Play,
) -> tuple[dict[str, np.ndarray], dict[tuple[int, float], np.ndarray]]:
    """Arrays per (block, step), and the Jacobians keyed by (block, step)."""
    arrays: dict[str, np.ndarray] = {}
    jacobians: dict[tuple[int, float], np.ndarray] = {}
    size = len(blocks[0])
    plans = {step: knob_probes(theta, step) for step in config.steps}
    every_probe = [probe for plan in plans.values() for probe in plan]
    ends = probe_ends(theta, every_probe)
    for block, episodes in enumerate(blocks):
        center_mean = center_episodes[block * size : (block + 1) * size][:, mask].mean(axis=0)
        played = measure(
            [weights_of(moved) for _, moved in ends],
            episodes,
            config,
            config.workers,
            play,
            watch_of(config, log),
        )
        log.log(kind="probe_padding", block=block, padded_rounds=int(played.padded.sum()))
        found = probe_means(every_probe, ends, played.values[:, :, mask].mean(axis=1))
        for step, plan in plans.items():
            jac = jacobian_genes(center_mean, found, plan)
            jacobians[(block, step)] = jac
            arrays[f"jac_theta_b{block}_s{step}"] = jac
            for name, value in fisher_bundle(jac, se).items():
                arrays[f"{name}_b{block}_s{step}"] = value
    return arrays, jacobians


def _pooled_arrays(
    config: DumbBotDiplomacyConfig, jacobians: dict[tuple[int, float], np.ndarray], se: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[float, np.ndarray]]:
    """Per step, the blocks' Jacobians averaged, then the Fisher matrix from that."""
    arrays: dict[str, np.ndarray] = {}
    fishers: dict[float, np.ndarray] = {}
    for step in config.steps:
        pooled = np.mean([jacobians[(block, step)] for block in range(config.seed_blocks)], axis=0)
        arrays[f"jac_theta_pooled_s{step}"] = pooled
        bundle = fisher_bundle(pooled, se)
        fishers[step] = bundle["fisher"]
        for name, value in bundle.items():
            arrays[f"{name}_pooled_s{step}"] = value
    return arrays, fishers


def run_level1(config: DumbBotDiplomacyConfig, run: Run, play: Play = play_vector) -> None:
    """Write `level1.npz` and `eval_level1.jsonl` for the default DumbBot."""
    if config.seed_blocks < 2:
        raise ValueError("gate G1 compares two independent seed blocks; give at least two")
    log = MetricLog(run.file(eval_file("level1")))
    theta = to_theta(defaults())
    labels = coordinate_labels(config.phases // 2)
    blocks = block_episodes(config)
    center_episodes, mask, kept = _measure_center(config, theta, blocks, labels, log, play)
    log.log(kind="knobs", free=knob_names(), fixed={name: value for name, value in FIXED.items()})

    arrays, jacobians = _jacobian_arrays(
        config, theta, blocks, center_episodes, mask, kept.se, log, play
    )
    pooled_arrays, fishers = _pooled_arrays(config, jacobians, kept.se)
    first, last = config.steps[0], config.steps[-1]
    log.log(
        kind="g1",
        **g1_gate(
            arrays[f"fisher_b0_s{first}"],
            arrays[f"fisher_b1_s{first}"],
            fishers[first],
            fishers[last],
        ),
    )
    header = {
        "labels": np.array(labels),
        "mask": mask,
        "center_mean": kept.mean,
        "center_se": kept.se,
        "knobs": np.array(knob_names()),
        "theta": theta,
        "steps": np.array(config.steps),
    }
    np.savez(run.file(LEVEL1_FILE), **header, **arrays, **pooled_arrays)
