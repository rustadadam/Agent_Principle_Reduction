"""Level 1 helpers: probe genomes, held genes, the Jacobian and Fisher steps, G1, flips. No I/O.

Every function that plays games takes a `Measurer`, so the stage decides how games are played.
"""

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from reduction.flips import flip_effect, flip_values, summarise_flip
from reduction.sensitivity import Probe, jacobian_genes, probe_values
from reduction.transform import gene_to_theta_jacobian

from hcab_jhg.config import Config
from hcab_jhg.genes import GENES, GeneSpec, is_dormant
from hcab_jhg.simulate import episode_list, genome_to_str

# (genome strings, episodes) -> (n_genomes, n_episodes, D); the same episodes serve every genome.
Measurer = Callable[[Sequence[str], Sequence[tuple[int, int]]], np.ndarray]
Episodes = list[tuple[int, int]]


def seed_block_episodes(config: Config) -> list[Episodes]:
    """One episode list per seed block."""
    return [
        episode_list(start, config.seeds_per_block, config.focal_seats)
        for start in config.seed_blocks
    ]


def step_pairs(config: Config) -> list[tuple[int, int]]:
    """(step, stepped_step) pairs; the two config tuples are read side by side."""
    if len(config.steps) != len(config.stepped_steps):
        raise ValueError(
            f"steps {config.steps} and stepped_steps {config.stepped_steps} must have equal length"
        )
    return list(zip(config.steps, config.stepped_steps, strict=True))


def held_genes(center: Mapping[str, int], movable: Sequence[GeneSpec]) -> dict[str, list[str]]:
    """Genes MBAM will not move: `dormant` (motive off) and `held` (everything else not movable)."""
    moved = {spec.name for spec in movable}
    dormant = [spec.name for spec in GENES if is_dormant(spec, dict(center))]
    held = [spec.name for spec in GENES if spec.name not in moved and spec.name not in dormant]
    return {"dormant": dormant, "held": held}


def measure_probe_means(
    measure: Measurer,
    center: Mapping[str, int],
    probe_list: Sequence[Probe],
    episodes: Sequence[tuple[int, int]],
    mask: np.ndarray,
) -> dict[tuple[str, int], np.ndarray]:
    """Mean decision vector (kept coordinates) of the medoid with one gene moved, per probe end."""
    keys = probe_values(probe_list)
    gene_strs = [genome_to_str({**center, gene: value}) for gene, value in keys]
    means = measure(gene_strs, episodes)[:, :, mask].mean(axis=1)
    return dict(zip(keys, means, strict=True))


def theta_jacobian(
    jac_gene: np.ndarray, center: Mapping[str, int], movable: Sequence[GeneSpec]
) -> np.ndarray:
    genes = np.array([center[spec.name] for spec in movable], dtype=float)
    return gene_to_theta_jacobian(jac_gene, genes)


def block_jacobian(
    center_mean: np.ndarray,
    probe_means: Mapping[tuple[str, int], np.ndarray],
    probe_list: Sequence[Probe],
    center: Mapping[str, int],
    movable: Sequence[GeneSpec],
) -> tuple[np.ndarray, np.ndarray]:
    """(J in gene units, J in theta units), both (D, k)."""
    jac_gene = jacobian_genes(center_mean, probe_means, probe_list)
    return jac_gene, theta_jacobian(jac_gene, center, movable)


def flip_summaries(
    measure: Measurer,
    center: Mapping[str, int],
    episodes: Sequence[tuple[int, int]],
    center_episodes: np.ndarray,
    mask: np.ndarray,
    kept_labels: Sequence[str],
) -> list[dict]:
    """Flip effect of every switch and banded gene on the pooled episodes, kept coordinates only."""
    summaries = []
    for spec in GENES:
        for value in flip_values(spec, center[spec.name]):
            flipped = measure([genome_to_str({**center, spec.name: value})], episodes)[0]
            effect = flip_effect(center_episodes[:, mask], flipped[:, mask], kept_labels)
            summary = summarise_flip(effect)
            summaries.append(
                {"gene": spec.name, "readable": spec.readable, "flipped_to": value, **summary}
            )
    return summaries
