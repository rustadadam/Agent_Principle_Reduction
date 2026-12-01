"""The cross-game stage: a stub that writes an empty table until a later step computes something."""

from __future__ import annotations

import pandas as pd
from core.metrics import METRICS_FILE, MetricLog
from core.run import Run

from cross_game.config import CrossGameConfig


def run_cross_game(config: CrossGameConfig, run: Run) -> pd.DataFrame:
    table = pd.DataFrame()
    log = MetricLog(run.file(METRICS_FILE))
    log.log(kind="stub", rows=len(table), genome_count=config.genome_count)
    return table
