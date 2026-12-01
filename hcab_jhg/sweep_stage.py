"""The sweep stage: play real hCAB with one gene moved and measure what changed, in noise units.

This is the I/O edge: it reads a Level 1 run (and optionally an emulator run), plays the games on
Level 1's own episodes, and writes the run files. The genome loader and `play` are arguments so a
test can run it without the engine or the data.
"""

from collections.abc import Callable, Sequence

import numpy as np
from arena.genome import Genome, hcab_genomes
from core.metrics import MetricLog, eval_file
from core.run import Run
from reduction.emulator import Emulator, predict
from reduction.report import load_emulator_run
from reduction.transform import to_theta

from hcab_jhg.config import Config
from hcab_jhg.emulator_stage import check_medoid, read_level1
from hcab_jhg.genes import by_name
from hcab_jhg.level1 import seed_block_episodes
from hcab_jhg.simulate import Table, genome_to_str, measure, play_one
from hcab_jhg.sweep import emulator_agreement, move_summary

SWEEP_FILE = "sweep.npz"


def _emulator_delta(emulator: Emulator, gene: str, value: int) -> np.ndarray:
    """The emulator's change in decisions when `gene` moves from the medoid to `value`."""
    column = list(emulator.param_names).index(gene)
    moved = emulator.theta_center.copy()
    moved[column] = to_theta(np.array([value]))[0]
    at_center = predict(emulator, emulator.theta_center[None, :])[0]
    return predict(emulator, moved[None, :])[0] - at_center


def _load_emulator(config: Config, kept_labels: Sequence[str]) -> Emulator | None:
    if not config.emulator_run:
        return None
    emulator = load_emulator_run(config.emulator_run)["emulator"]
    if list(emulator.labels) != list(kept_labels):
        raise ValueError("the emulator and the Level 1 run keep different coordinates")
    return emulator


def _check_values(gene: str, center: dict[str, int], values: Sequence[int]) -> None:
    by_name(gene)  # fails loudly on an unknown gene
    if not values or any(not 0 <= value <= 100 for value in values):
        raise ValueError(f"sweep values must be genes in 0..100, got {list(values)}")
    if center[gene] in values:
        raise ValueError(f"{gene} is already {center[gene]} at the medoid; sweep other values")


def run_sweep(
    config: Config,
    run: Run,
    load_genomes: Callable[[tuple[str, ...]], Sequence[Genome]] = hcab_genomes,
    play: Callable = play_one,
) -> None:
    """Move `sweep_gene` to each of `sweep_values`; write `sweep.npz` and `eval_sweep.jsonl`."""
    level1, record = read_level1(config.level1_run)
    log = MetricLog(run.file(eval_file("sweep")))
    genomes = load_genomes(config.hcab_sources)
    center = check_medoid(genomes, record)
    _check_values(config.sweep_gene, center, config.sweep_values)

    mask, se = level1["mask"], level1["medoid_se"]
    kept = level1["labels"][mask].tolist()
    emulator = _load_emulator(config, kept)
    pool = tuple(genome.gene_str() for genome in genomes)
    table = Table(config.seats, config.rounds, pool, config.roster)
    episodes = [episode for block in seed_block_episodes(config) for episode in block]
    gene_strs = [genome_to_str(center)] + [
        genome_to_str({**center, config.sweep_gene: value}) for value in config.sweep_values
    ]
    played = measure(gene_strs, table, episodes, config.workers, play)[:, :, mask]

    arrays: dict[str, np.ndarray] = {"labels": np.array(kept), "level1_se": se}
    spec = by_name(config.sweep_gene)
    for value, moved in zip(config.sweep_values, played[1:], strict=True):
        summary = move_summary(played[0], moved, kept, se)
        arrays[f"delta_v{value}"] = summary["delta"]
        arrays[f"z_v{value}"] = summary["z"]
        scalars = {key: summary[key] for key in ("n_beyond_2se", "distance", "noise_distance")}
        log.log(
            kind="sweep", gene=spec.name, readable=spec.readable, medoid_value=center[spec.name],
            value=value, n_episodes=len(episodes), n_coordinates=len(kept), **scalars,
        )
        if emulator is not None and spec.name in emulator.param_names:
            guess = _emulator_delta(emulator, spec.name, value)
            arrays[f"emulator_delta_v{value}"] = guess
            agreement = emulator_agreement(summary["delta"], guess, se)
            log.log(kind="emulator_agreement", value=value, **agreement)
    np.savez(run.file(SWEEP_FILE), **arrays)
