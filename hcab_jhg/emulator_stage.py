"""The emulator stage: fit a smooth model to real hCAB's decisions and test gates G2 and G3.

This is the I/O edge of Level 2: it reads a Level 1 run, plays the design genomes and writes the
run files. The genome loader and `play` are arguments so a test can run it without the engine.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from arena.genome import Genome, hcab_genomes
from core.metrics import MetricLog, eval_file, read_jsonl
from core.run import Run
from reduction.emulator import Emulator, design, fit, jacobian, predict
from reduction.sensitivity import fisher, top_agreement
from reduction.transform import to_theta

from hcab_jhg.config import Config
from hcab_jhg.genes import GeneSpec, by_name
from hcab_jhg.medoid import medoid_index
from hcab_jhg.simulate import Table, episode_list, genome_to_str, measure, play_one

EMULATOR_FILE = "emulator.npz"
G2_SE_MULTIPLE = 2.0
G2_MIN_FRACTION = 0.9
G3_MIN_COSINE = 0.9


def g2_gate(predicted: np.ndarray, truth: np.ndarray, se: np.ndarray) -> dict:
    """Share of coordinates where the emulator is within 2 SE of real hCAB at the medoid."""
    within = np.abs(predicted - truth) <= G2_SE_MULTIPLE * se
    fraction = float(within.mean())
    return {
        "fraction_within": fraction,
        "n_within": int(within.sum()),
        "n_coordinates": int(within.size),
        "g2_pass": bool(fraction >= G2_MIN_FRACTION),
    }


def g3_gate(emulator_jac: np.ndarray, measured_jac: np.ndarray, se: np.ndarray) -> dict:
    """Top-direction agreement of the two Fisher matrices, both weighted by the same SE."""
    cos_top = top_agreement(fisher(emulator_jac, se), fisher(measured_jac, se))
    return {"cos_top": cos_top, "g3_pass": bool(cos_top >= G3_MIN_COSINE)}


def read_level1(level1_run: str) -> tuple[dict[str, np.ndarray], dict]:
    """The Level 1 arrays and its medoid record; the genome itself is only in the log."""
    if not level1_run:
        raise ValueError("the emulator stage needs --level1_run <a finished level1 run>")
    path = Path(level1_run)
    with np.load(path / "level1.npz") as arrays:
        loaded = {name: arrays[name] for name in arrays.files}
    medoid = next(
        record for record in read_jsonl(path / eval_file("level1")) if record["kind"] == "medoid"
    )
    return loaded, medoid


def check_medoid(genomes: Sequence[Genome], record: dict) -> dict[str, int]:
    """Fail if the reloaded pool is not the one Level 1 used, since opponents come from it."""
    center = genomes[medoid_index(np.array([genome.values for genome in genomes]))].named()
    if center != record["values"]:
        raise ValueError("the genomes loaded now give a different medoid than the Level 1 run")
    return center


def _design_genomes(
    config: Config, center: dict[str, int], movable: Sequence[GeneSpec]
) -> np.ndarray:
    return design(
        center, movable, config.emulator_global, config.emulator_local,
        config.emulator_local_sd, config.fit_seed,
    )


def _measure_targets(
    config: Config,
    center: dict[str, int],
    movable: Sequence[GeneSpec],
    rows: np.ndarray,
    mask: np.ndarray,
    table: Table,
    play: Callable,
) -> np.ndarray:
    """(n, kept) mean decisions per design genome on one shared episode list."""
    names = [spec.name for spec in movable]
    gene_strs = [genome_to_str({**center, **dict(zip(names, row, strict=True))}) for row in rows]
    episodes = episode_list(config.emulator_seed_start, config.emulator_seeds, config.focal_seats)
    return measure(gene_strs, table, episodes, config.workers, play)[:, :, mask].mean(axis=1)


def _fit_emulator(
    config: Config, theta: np.ndarray, targets: np.ndarray, level1: dict, names: list[str]
) -> tuple[Emulator, dict]:
    return fit(
        theta, targets, level1["medoid_mean"], level1["medoid_se"], config.hidden,
        config.train_steps, config.learning_rate, config.patience, config.holdout,
        config.fit_seed, theta_center=theta[0], labels=level1["labels"][level1["mask"]].tolist(),
        param_names=names,
    )


def _gates(emulator: Emulator, level1: dict) -> tuple[dict, dict]:
    se, center = level1["medoid_se"], emulator.theta_center
    guess = predict(emulator, center[None, :])[0]
    first = int(level1["steps"][0])
    measured = level1[f"jac_theta_pooled_s{first}"]
    g3 = g3_gate(jacobian(emulator, center), measured, se)
    return g2_gate(guess, level1["medoid_mean"], se), g3


def _save(run: Run, emulator: Emulator, rows: np.ndarray, targets: np.ndarray, info: dict) -> None:
    weights = {f"weights_{index}": weight for index, weight in enumerate(emulator.weights)}
    np.savez(
        run.file(EMULATOR_FILE),
        **weights,
        theta_center=emulator.theta_center,
        y_center=emulator.y_center,
        y_scale=emulator.y_scale,
        labels=np.array(emulator.labels),
        param_names=np.array(emulator.param_names),
        design=rows,
        targets=targets,
        holdout_r2=info["holdout_r2"],
        holdout_rows=info["holdout_rows"],
    )


def run_emulator(
    config: Config,
    run: Run,
    load_genomes: Callable[[tuple[str, ...]], Sequence[Genome]] = hcab_genomes,
    play: Callable = play_one,
) -> None:
    """Fit the emulator to real hCAB around the medoid; write `emulator.npz` and its gates."""
    level1, record = read_level1(config.level1_run)
    log = MetricLog(run.file(eval_file("emulator")))
    genomes = load_genomes(config.hcab_sources)
    center = check_medoid(genomes, record)
    movable = [by_name(name) for name in level1["mbam_genes"]]
    rows = _design_genomes(config, center, movable)
    genes = level1["mbam_genes"].tolist()
    log.log(kind="design", n_genomes=len(rows), n_genes=len(movable), genes=genes)

    pool = tuple(genome.gene_str() for genome in genomes)
    table = Table(config.seats, config.rounds, pool, config.roster)
    targets = _measure_targets(config, center, movable, rows, level1["mask"], table, play)
    names = [spec.name for spec in movable]
    emulator, info = _fit_emulator(config, to_theta(rows), targets, level1, names)
    log.log(
        kind="fit", train_loss=info["train_loss"], holdout_loss=info["holdout_loss"],
        steps_run=info["steps_run"], median_holdout_r2=float(np.nanmedian(info["holdout_r2"])),
    )
    g2, g3 = _gates(emulator, level1)
    log.log(kind="g2", **g2)
    log.log(kind="g3", **g3)
    _save(run, emulator, rows, targets, info)
