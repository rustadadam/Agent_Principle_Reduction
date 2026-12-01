"""The registered test's join, its tidy frames and its verdict row, worked by hand."""

import numpy as np
import pandas as pd
import pytest
from core.seed import generator
from cross_game.analysis import (
    SCRAMBLED_LINKS,
    binned_pairs,
    join_inputs,
    pair_frame,
    primary_table,
    primary_verdict,
)
from cross_game.mantel import BootstrapCI


def _line(points: list[float]) -> pd.DataFrame:
    """Distance matrix of genomes at these positions on a line, labelled 10, 11, ..."""
    labels = [10 + index for index in range(len(points))]
    gaps = np.abs(np.subtract.outer(points, points))
    return pd.DataFrame(gaps, index=labels, columns=labels)


def test_join_counts_every_drop() -> None:
    sample = pd.DataFrame(
        {
            "population_row": [10, 11, 12, 13],
            "retaliation": [0.0, 1.0, np.nan, 3.0],
            "take_hurt": [0.0, 1.0, 2.0, 5.0],
        }
    )
    means = pd.DataFrame(
        {"population_row": [10, 11, 12, 14], "centre_share": [0.1, np.nan, 0.3, 0.4], "failed": 0}
    )
    joined = join_inputs(sample, means)
    assert list(joined.principles.index) == [10]
    assert joined.counts["genomes_with_footprint"] == 3
    assert joined.counts["genomes_with_score"] == 3
    assert joined.counts["genomes_after_join"] == 1


def test_pairs_and_bins_by_hand() -> None:
    principle, performance = _line([0, 1, 3]), _line([0, 10, 40])
    pairs = pair_frame(principle, performance)
    # Pairs (10,11), (10,12), (11,12): principle gaps 1, 3, 2 and performance gaps 10, 40, 30.
    assert pairs["principle_distance"].tolist() == [1, 3, 2]
    assert pairs["performance_distance"].tolist() == [10, 40, 30]
    # Two equal-count bins over gaps 1, 2, 3: {1} and {2, 3}, so means 10 and (30 + 40) / 2.
    bins = binned_pairs(pairs, bins=2, draws=20, rng=generator(0))
    assert bins["performance_distance"].tolist() == [10, 35]
    assert bins["principle_distance"].tolist() == [1, 2.5]


def test_table_and_verdict_row() -> None:
    principle = performance = _line([0, 1, 3, 7])
    table = primary_table(principle, performance, draws=7, rng=generator(0))
    assert table["kind"].tolist() == ["observed"] + [SCRAMBLED_LINKS] * 7
    assert table.loc[0, "r"] == pytest.approx(1.0)


def _draws(observed: float) -> pd.DataFrame:
    nulls = [0.0, 0.1, 0.2, 0.3, 0.4]
    return pd.DataFrame(
        {
            "kind": ["observed"] + [SCRAMBLED_LINKS] * 5,
            "r": [observed] + nulls,
            "draw": range(6),
        }
    )


def test_verdict_row_by_hand() -> None:
    # Null mean 0.2; 95th percentile 0.3 + 0.8 * 0.1 = 0.38; CI 0.3 to 0.7 minus 0.2 is 0.1 to 0.5.
    interval = BootstrapCI(0.3, 0.7, dropped=2, draws=10)
    row = primary_verdict(_draws(0.5), interval).iloc[0]
    assert row["null_mean"] == pytest.approx(0.2)
    assert row["null_p95"] == pytest.approx(0.38)
    assert (row["diff_ci_low"], row["diff_ci_high"]) == pytest.approx((0.1, 0.5))
    assert (row["bootstrap_dropped"], row["null_draws"], row["verdict"]) == (2, 5, "supported")
    assert primary_verdict(_draws(0.3), interval).iloc[0]["verdict"] == "undecided"


def test_secondary_intent_row_reports_both_maps_on_the_kept_genomes():
    from cross_game.analysis import SCRAMBLED_INTENTS, Inputs, secondary_intent_row

    rng = np.random.default_rng(0)
    labels = np.arange(8)
    principles = pd.DataFrame({"a": rng.random(8), "b": rng.random(8)}, index=labels)
    scores = pd.DataFrame({"genome": labels, "score": principles["a"].to_numpy() * 0.1})
    scrambled = pd.DataFrame({
        "population_row": labels, "centre_share": np.where(labels == 7, np.nan, rng.random(8)),
    })
    rows = secondary_intent_row(Inputs(principles, scores, {}), scrambled, 20, rng)
    assert list(rows["kind"]) == ["observed", SCRAMBLED_INTENTS]
    assert (rows["genomes_after_join"] == 7).all()
    assert rows.loc[0, "r"] > 0.5  # the honest scores follow feature a, one of two
