"""The fidelity stage: play each recorded genome against its reduced versions, paired by episode.

This is the I/O edge of the reduction check: it reads a Level 1 run, plays the games and writes the
run files. The genome loader and `play` are arguments so a test can run it without the engine or
the data. The verdicts themselves are `reduction.fidelity`.
"""

from collections.abc import Callable, Sequence

import numpy as np
from arena.genome import Genome, hcab_genomes
from core.metrics import MetricLog, eval_file
from core.run import Run
from reduction.fidelity import ladder, reduce_genome, reduced_step, step_verdict, within_fraction
from reduction.stats import paired_difference, z_scores

from hcab_jhg.config import Config
from hcab_jhg.emulator_stage import check_medoid, read_level1
from hcab_jhg.simulate import Table, episode_list, genome_to_str, measure, play_one

FIDELITY_FILE = "fidelity.npz"
# The movable parameters of the medoid hCAB, before any step holds one.
MBAM_PARAMETERS = 16
POPULARITY = "relative_popularity"


def _chosen_genomes(config: Config, genomes: Sequence[Genome]) -> list[Genome]:
    if config.fidelity_genomes > len(genomes):
        raise ValueError(
            f"fidelity_genomes is {config.fidelity_genomes} but only {len(genomes)} genomes exist"
        )
    return list(genomes[: config.fidelity_genomes or len(genomes)])


def _popularity_column(kept: Sequence[str], rounds: int) -> int:
    label = f"r{rounds - 1:02d}.{POPULARITY}"
    if label not in kept:
        raise ValueError(f"{label} is not a kept coordinate of the Level 1 run")
    return list(kept).index(label)


def _popularity_effect(own: np.ndarray, reduced: np.ndarray, column: int) -> tuple[float, float]:
    """Paired mean difference of the final popularity and its z score."""
    difference = paired_difference(reduced[:, [column]], own[:, [column]], [POPULARITY])
    return float(difference.mean[0]), float(z_scores(difference.mean, difference.se)[0])


def _step_gene_strs(genome: Genome, constants: Sequence[dict[str, int]]) -> list[str]:
    """The genome's own gene string, then one per step with that step's constants applied."""
    named = genome.named()
    return [genome_to_str(named)] + [
        genome_to_str(reduce_genome(named, step)) for step in constants
    ]


def _log_genome(
    log: MetricLog, index: int, played: np.ndarray, gene_strs: Sequence[str],
    constants: Sequence[dict[str, int]], column: int,
) -> tuple[list[float], list[float]]:
    """Log each step's fidelity for one genome; return its fractions and popularity z scores."""
    own = played[0]
    fractions: list[float] = []
    popularity_z: list[float] = []
    for step, (reduced, fixed) in enumerate(zip(played[1:], constants, strict=True)):
        fraction = within_fraction(own, reduced)
        delta, z = _popularity_effect(own, reduced, column)
        fractions.append(fraction)
        popularity_z.append(z)
        log.log(
            kind="fidelity", genome_index=index, step=step,
            n_params=MBAM_PARAMETERS - len(fixed), fraction_within=fraction,
            popularity_delta=delta, popularity_z=z, identical=gene_strs[step + 1] == gene_strs[0],
        )
    return fractions, popularity_z


def _log_verdicts(
    log: MetricLog, config: Config, constants: Sequence[dict[str, int]], fractions: np.ndarray
) -> None:
    """One `step` record per step, then the `reduced_model` record."""
    verdicts = [step_verdict(fractions[:, step]) for step in range(len(constants))]
    for step, (fixed, verdict) in enumerate(zip(constants, verdicts, strict=True)):
        log.log(
            kind="step", step=step, n_params=MBAM_PARAMETERS - len(fixed),
            genes_fixed=list(fixed), spec=config.fidelity_steps[step], **verdict,
        )
    last = reduced_step([verdict["passes"] for verdict in verdicts])
    n_params = MBAM_PARAMETERS if last < 0 else MBAM_PARAMETERS - len(constants[last])
    log.log(kind="reduced_model", step=last, n_params=n_params)


def run_fidelity(
    config: Config,
    run: Run,
    load_genomes: Callable[[tuple[str, ...]], Sequence[Genome]] = hcab_genomes,
    play: Callable = play_one,
) -> None:
    """Write `fidelity.npz` and `eval_fidelity.jsonl`: each genome against its reduced versions."""
    level1, record = read_level1(config.level1_run)
    genomes = load_genomes(config.hcab_sources)
    medoid = check_medoid(genomes, record)
    chosen = _chosen_genomes(config, genomes)
    mask = level1["mask"]
    column = _popularity_column(level1["labels"][mask].tolist(), config.rounds)

    constants = ladder(config.fidelity_steps, medoid)
    episodes = episode_list(config.fidelity_seed_start, config.fidelity_seeds, config.focal_seats)
    pool = tuple(genome.gene_str() for genome in genomes)
    table = Table(config.seats, config.rounds, pool, config.roster)

    log = MetricLog(run.file(eval_file("fidelity")))
    fractions, popularity_z = [], []
    for index, genome in enumerate(chosen):
        gene_strs = _step_gene_strs(genome, constants)
        played = measure(gene_strs, table, episodes, config.workers, play)[:, :, mask]
        genome_fractions, genome_z = _log_genome(log, index, played, gene_strs, constants, column)
        fractions.append(genome_fractions)
        popularity_z.append(genome_z)

    _log_verdicts(log, config, constants, np.array(fractions))
    np.savez(
        run.file(FIDELITY_FILE),
        fraction_within=np.array(fractions),
        popularity_z=np.array(popularity_z),
        n_params=np.array([MBAM_PARAMETERS - len(fixed) for fixed in constants]),
    )
