"""The Level 1 stage: measure real hCAB's Jacobian at the medoid, test gate G1, measure flips.

This is the I/O edge of Level 1: it loads the genomes, plays the games and writes the run files.
The genome loader and `play` are arguments so a test can run it without the engine or the data.
"""

from collections.abc import Callable, Sequence

import numpy as np
from arena.genome import Genome, hcab_genomes
from core.metrics import MetricLog, eval_file
from core.run import Run
from reduction.sensitivity import dropped_probes, fisher_bundle, g1_gate, probes
from reduction.stats import Measured, apply_mask, keep_mask, summarise

from hcab_jhg.config import Config
from hcab_jhg.decisions import coordinate_labels
from hcab_jhg.genes import GeneSpec, mbam_genes, readable_names
from hcab_jhg.level1 import (
    Measurer,
    block_jacobian,
    flip_summaries,
    held_genes,
    measure_probe_means,
    seed_block_episodes,
    step_pairs,
)
from hcab_jhg.medoid import medoid_index
from hcab_jhg.simulate import Table, genome_to_str, measure, play_one

LEVEL1_FILE = "level1.npz"


def _medoid_of(genomes: Sequence[Genome], log: MetricLog) -> dict[str, int]:
    index = medoid_index(np.array([genome.values for genome in genomes]))
    center = genomes[index].named()
    readable = dict(zip(readable_names(list(center)), center.values(), strict=True))
    log.log(kind="medoid", index=index, values=center, readable_values=readable)
    return center


def _measure_medoid(
    measurer: Measurer,
    center: dict[str, int],
    blocks: list[list[tuple[int, int]]],
    labels: list[str],
    log: MetricLog,
) -> tuple[np.ndarray, np.ndarray, Measured]:
    """Medoid episodes (block order), the keep mask, and the masked pooled summary."""
    pooled = [episode for block in blocks for episode in block]
    episodes = measurer([genome_to_str(center)], pooled)[0]
    full = summarise(episodes, labels)
    mask = keep_mask(full)
    dropped = [label for label, keep in zip(labels, mask, strict=True) if not keep]
    log.log(kind="dropped_coordinates", n_dropped=len(dropped), labels=dropped)
    return episodes, mask, apply_mask(full, mask)


def _log_genes(
    log: MetricLog, config: Config, center: dict[str, int], movable: Sequence[GeneSpec]
) -> None:
    held = held_genes(center, movable)
    lost = {
        str(step): dropped_probes(center, movable, step, stepped)
        for step, stepped in step_pairs(config)
    }
    log.log(kind="genes", mbam=[spec.name for spec in movable], dropped_probes=lost, **held)


def _jacobian_arrays(
    measurer: Measurer,
    config: Config,
    center: dict[str, int],
    movable: Sequence[GeneSpec],
    block_episodes: list[list[tuple[int, int]]],
    medoid_episodes: np.ndarray,
    mask: np.ndarray,
    se: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[tuple[int, int], np.ndarray]]:
    """Arrays per (block, step), and the theta Jacobians keyed by (block, step)."""
    arrays: dict[str, np.ndarray] = {}
    thetas: dict[tuple[int, int], np.ndarray] = {}
    size = len(block_episodes[0])
    for block, episodes in enumerate(block_episodes):
        center_mean = medoid_episodes[block * size : (block + 1) * size][:, mask].mean(axis=0)
        plans = {
            step: probes(center, movable, step, stepped) for step, stepped in step_pairs(config)
        }
        every_probe = [probe for plan in plans.values() for probe in plan]
        means = measure_probe_means(measurer, center, every_probe, episodes, mask)
        for step, plan in plans.items():
            jac_gene, jac_theta = block_jacobian(center_mean, means, plan, center, movable)
            thetas[(block, step)] = jac_theta
            arrays[f"jac_gene_b{block}_s{step}"] = jac_gene
            arrays[f"jac_theta_b{block}_s{step}"] = jac_theta
            for name, value in fisher_bundle(jac_theta, se).items():
                arrays[f"{name}_b{block}_s{step}"] = value
    return arrays, thetas


def _pooled_arrays(
    config: Config, thetas: dict[tuple[int, int], np.ndarray], se: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[int, np.ndarray]]:
    """Per step, the two blocks' theta Jacobians averaged, then the Fisher matrix from that."""
    arrays: dict[str, np.ndarray] = {}
    fishers: dict[int, np.ndarray] = {}
    for step in config.steps:
        pooled = np.mean(
            [thetas[(block, step)] for block in range(len(config.seed_blocks))], axis=0
        )
        arrays[f"jac_theta_pooled_s{step}"] = pooled
        bundle = fisher_bundle(pooled, se)
        fishers[step] = bundle["fisher"]
        for name, value in bundle.items():
            arrays[f"{name}_pooled_s{step}"] = value
    return arrays, fishers


def _gate_g1(config: Config, arrays: dict[str, np.ndarray], fishers: dict[int, np.ndarray]) -> dict:
    first, last = config.steps[0], config.steps[-1]
    return g1_gate(
        arrays[f"fisher_b0_s{first}"], arrays[f"fisher_b1_s{first}"], fishers[first], fishers[last]
    )


def run_level1(
    config: Config,
    run: Run,
    load_genomes: Callable[[tuple[str, ...]], Sequence[Genome]] = hcab_genomes,
    play: Callable = play_one,
) -> None:
    """Measure the medoid hCAB's Level 1 Jacobian; write `level1.npz` and `eval_level1.jsonl`."""
    if len(config.seed_blocks) < 2:
        raise ValueError("gate G1 compares two independent seed blocks; give at least two")
    log = MetricLog(run.file(eval_file("level1")))
    genomes = load_genomes(config.hcab_sources)
    center = _medoid_of(genomes, log)
    pool = tuple(genome.gene_str() for genome in genomes)
    table = Table(config.seats, config.rounds, pool, config.roster)

    def measurer(gene_strs: Sequence[str], episodes: Sequence[tuple[int, int]]) -> np.ndarray:
        return measure(gene_strs, table, episodes, config.workers, play)

    labels = coordinate_labels(config.rounds)
    blocks = seed_block_episodes(config)
    medoid_episodes, mask, kept = _measure_medoid(measurer, center, blocks, labels, log)
    movable = mbam_genes(center)
    _log_genes(log, config, center, movable)

    arrays, thetas = _jacobian_arrays(
        measurer, config, center, movable, blocks, medoid_episodes, mask, kept.se
    )
    pooled_arrays, fishers = _pooled_arrays(config, thetas, kept.se)
    log.log(kind="g1", **_gate_g1(config, arrays, fishers))

    pooled = [episode for block in blocks for episode in block]
    for summary in flip_summaries(measurer, center, pooled, medoid_episodes, mask, kept.labels):
        log.log(kind="flip", **summary)

    header = {
        "labels": np.array(labels),
        "mask": mask,
        "medoid_mean": kept.mean,
        "medoid_se": kept.se,
        "mbam_genes": np.array([spec.name for spec in movable]),
        "seed_blocks": np.array(config.seed_blocks),
        "steps": np.array(config.steps),
    }
    np.savez(run.file(LEVEL1_FILE), **header, **arrays, **pooled_arrays)
