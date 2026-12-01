"""The performance stage: play a fresh design of genomes in one opponent pool.

This is the I/O edge of the replication data: it reads a Level 1 run, plays the design and writes
`performance.npz`. The genome loader and `play` are arguments so a test can run it without the
engine or the data.
"""

from collections.abc import Callable, Sequence

import numpy as np
from arena.genome import Genome, hcab_genomes
from core.metrics import MetricLog, eval_file
from core.run import Run
from reduction.emulator import design

from hcab_jhg.config import Config
from hcab_jhg.emulator_stage import check_medoid, read_level1
from hcab_jhg.genes import by_name
from hcab_jhg.simulate import Table, episode_list, genome_to_str, measure, play_one

PERFORMANCE_FILE = "performance.npz"
# The design the exploratory analysis used; the replication must not reuse it.
EXPLORATORY_DESIGN_SEED = 0


def _seed_ranges(config: Config) -> dict[str, range]:
    """Episode seeds already spent by Level 1's blocks and by the emulator design."""
    ranges = {
        f"Level 1 block starting at {start}": range(start, start + config.seeds_per_block)
        for start in config.seed_blocks
    }
    ranges["the emulator design"] = range(
        config.emulator_seed_start, config.emulator_seed_start + config.emulator_seeds
    )
    return ranges


def check_fresh(config: Config) -> None:
    """Fail if the design seed or any episode seed was used by earlier data."""
    if config.performance_design_seed == EXPLORATORY_DESIGN_SEED:
        raise ValueError("performance_design_seed 0 is the exploratory design; use fresh data")
    start = config.performance_seed_start
    mine = range(start, start + config.performance_seeds)
    for name, used in _seed_ranges(config).items():
        if mine.start < used.stop and used.start < mine.stop:
            raise ValueError(f"performance episode seeds {mine} overlap {name} {used}")


def run_performance(
    config: Config,
    run: Run,
    load_genomes: Callable[[tuple[str, ...]], Sequence[Genome]] = hcab_genomes,
    play: Callable = play_one,
) -> None:
    """Write `performance.npz`: each design genome's mean decisions in the configured pool."""
    check_fresh(config)
    level1, record = read_level1(config.level1_run)
    genomes = load_genomes(config.hcab_sources)
    center = check_medoid(genomes, record)
    genes = level1["mbam_genes"].tolist()
    movable = [by_name(name) for name in genes]
    rows = design(
        center, movable, config.performance_global, config.performance_local,
        config.emulator_local_sd, config.performance_design_seed,
    )

    pool = tuple(genome.gene_str() for genome in genomes)
    table = Table(config.seats, config.rounds, pool, config.roster)
    gene_strs = [genome_to_str({**center, **dict(zip(genes, row, strict=True))}) for row in rows]
    episodes = episode_list(
        config.performance_seed_start, config.performance_seeds, config.focal_seats
    )
    mask = level1["mask"]
    targets = measure(gene_strs, table, episodes, config.workers, play)[:, :, mask].mean(axis=1)

    log = MetricLog(run.file(eval_file("performance")))
    log.log(
        kind="design", n_genomes=len(rows), roster=config.roster,
        design_seed=config.performance_design_seed, seed_start=config.performance_seed_start,
    )
    np.savez(
        run.file(PERFORMANCE_FILE),
        design=rows, genes=np.array(genes), targets=targets,
        labels=level1["labels"][mask], roster=np.array(config.roster),
    )
