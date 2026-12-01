"""The ladder table's numbers, worked by hand."""

import pandas as pd
import pytest
from reduction.report_fidelity import median_interval, step_table


def _frame() -> pd.DataFrame:
    # Step 0: 1.0, 0.9, 0.8 (median 0.9 passes). Step 1: 0.9, 0.5, 0.6 (median 0.6 fails).
    fractions = {0: [1.0, 0.9, 0.8], 1: [0.9, 0.5, 0.6]}
    rows = [
        {
            "genome_index": genome, "step": step, "n_params": 14 - step,
            "fraction_within": values[genome], "popularity_z": 0.0,
            "identical": step == 0 and genome == 0,
        }
        for step, values in fractions.items()
        for genome in range(3)
    ]
    return pd.DataFrame(rows)


def test_step_table_gives_the_median_verdict_and_identical_count() -> None:
    table = step_table(_frame())
    assert table["median"].tolist() == pytest.approx([0.9, 0.6])
    assert table["q25"].tolist() == pytest.approx([0.85, 0.55])
    assert table["n_below"].tolist() == [1, 2]
    assert table["passes"].tolist() == [True, False]
    assert table["n_identical"].tolist() == [1, 0]
    assert table["n_params"].tolist() == [14, 13]


def test_median_interval_of_two_values_spans_them_and_of_a_constant_is_it() -> None:
    # A resampled pair has median 0, 0.5 or 1, so the 2.5th and 97.5th percentiles are 0 and 1.
    assert median_interval([0.0, 1.0]) == (0.0, 1.0)
    assert median_interval([0.4, 0.4, 0.4]) == (0.4, 0.4)
