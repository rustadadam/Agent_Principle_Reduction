"""The per-pool table of the primary comparison: cross-fit R², ceilings, intervals, diagnostics."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from dumbbot_diplomacy.performance import (
    TARGETS,
    crossfit,
    frame,
    load_pool,
    primary,
    seed_halves,
    spread,
)
from dumbbot_diplomacy.performance_bootstrap import bootstrap_gap


def comparison(
    runs: Mapping[str, Path | str], seed: int = 0, resamples: int = 1000
) -> pd.DataFrame:
    """One row per pool and target: cross-fit R² of behaviour and knobs, the gap, the ceiling.

    Carries each ceiling (`ceiling*`, matched to the scored half; `reliability_full` is secondary),
    the genome-bootstrap intervals (`*_low`, `*_high`), the outcome SD, the games in each half, the
    dropped columns, the padded genomes, the fewest games, and the same-games gap (diagnostic).
    """
    rows = []
    for pool, path in runs.items():
        arrays = load_pool(path)
        table = frame(arrays)
        games = {
            "games_first": int(seed_halves(arrays["episodes"])[0].sum()),
            "games_second": int(seed_halves(arrays["episodes"])[1].sum()),
        }
        for target in TARGETS:
            result = crossfit(arrays, target, seed)
            intervals = bootstrap_gap(arrays, target, seed, resamples)
            diagnostic = primary(table, target, seed)
            rows.append({
                "pool": pool, **{key: result[key] for key in (
                    "target", "genomes", "behaviour_ridge", "knobs_ridge", "gap",
                    "behaviour_first_to_second", "behaviour_second_to_first",
                    "knobs_first_to_second", "knobs_second_to_first",
                    "split_half_r", "seeds_first", "seeds_second",
                    "ceiling_first_to_second", "ceiling_second_to_first", "ceiling",
                    "reliability_full", "outcome_sd", "dropped")},
                **{f"{name}_{end}": intervals[name][end]
                   for name in ("behaviour", "knobs", "gap") for end in ("low", "high")},
                **games,
                "same_games_gap": diagnostic["gap"],
                "padded_genomes": diagnostic["padded_genomes"],
                "min_games": diagnostic["min_games"],
            })
    return pd.DataFrame(rows)


def spread_table(
    runs: Mapping[str, Path | str], seeds: Sequence[int] = range(5)
) -> pd.DataFrame:
    """One row per pool, target and quantity (behaviour, knobs, gap): `spread`, tabulated."""
    rows = []
    for pool, path in runs.items():
        arrays = load_pool(path)
        for target in TARGETS:
            for quantity, values in spread(arrays, target, seeds).items():
                rows.append({"pool": pool, "target": target, "quantity": quantity, **values})
    return pd.DataFrame(rows)
