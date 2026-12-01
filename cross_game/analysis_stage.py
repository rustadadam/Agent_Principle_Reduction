"""The registered analysis as a tracked run: read the sample and the primary run, write the tables.

This is the I/O edge for `analysis`. The tables go to the run folder; the notebook reads them back.
"""

from __future__ import annotations

import pandas as pd
from core.metrics import MetricLog, eval_file
from core.paths import runs_root
from core.run import Run
from core.seed import generator

from cross_game.analysis import (
    binned_pairs,
    distance_matrices,
    join_inputs,
    pair_frame,
    primary_result,
    synthetic_inputs,
)
from cross_game.config import CrossGameConfig
from cross_game.performance_stage import GENOME_MEANS_FILE, read_sample

TABLE_FILE = "primary_table.csv"
VERDICT_FILE = "primary_verdict.csv"
PAIRS_FILE = "primary_pairs.csv"
BINS_FILE = "primary_bins.csv"
PROJECT_RUNS = ("middle-school-is-enough", "principle-reduction")


def run_primary_analysis(config: CrossGameConfig, run: Run) -> pd.DataFrame:
    """Join, test and write `primary_table.csv`, `primary_verdict.csv`, the pairs and the bins."""
    log = MetricLog(run.file(eval_file("primary")))
    if config.smoke:
        inputs = synthetic_inputs(max(config.genome_count, 6), generator(config.seed))
        log.log(kind="inputs", smoke=True, **inputs.counts)
    else:
        sample, manifest = read_sample(config)
        performance_path = runs_root().joinpath(*PROJECT_RUNS, config.performance_run)
        inputs = join_inputs(sample, pd.read_csv(performance_path / GENOME_MEANS_FILE))
        log.log(
            kind="inputs", sample_hash=manifest["content_hash"],
            performance_run=config.performance_run, **inputs.counts,
        )
    table, verdict_row = primary_result(
        inputs, config.scramble_draws, config.bootstrap_draws,
        generator(config.seed), generator(config.seed + 1),
    )
    pairs = pair_frame(*distance_matrices(inputs))
    bins = binned_pairs(
        pairs, config.scatter_bins, config.bootstrap_draws, generator(config.seed + 2)
    )
    for name, frame in ((TABLE_FILE, table), (VERDICT_FILE, verdict_row), (PAIRS_FILE, pairs),
                        (BINS_FILE, bins)):
        frame.to_csv(run.file(name), index=False)
    log.log(kind="verdict", **verdict_row.iloc[0].to_dict())
    return verdict_row
