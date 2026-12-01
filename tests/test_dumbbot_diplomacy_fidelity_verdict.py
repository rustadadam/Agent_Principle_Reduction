"""The registered stop rule on hand-built ladder records: the edge cases the verdict must honour."""

import json

import numpy as np
import pytest
from dumbbot_diplomacy.fidelity_verdict import fidelity_verdict

# Step 0: 1.0, 0.9, 0.8 (median exactly 0.9 passes). Step 1: 0.9, 0.5, 0.6 (median 0.6 fails).
# Step 2: 1.0 for all passes but follows the first failure, so it is not the reduced model.
FRACTIONS = [[1.0, 0.9, 0.8], [0.9, 0.5, 0.6], [1.0, 1.0, 1.0]]
STEP_RECORDS = [
    {"kind": "step", "step": 0, "median": 0.9, "passes": True},
    {"kind": "step", "step": 1, "median": 0.6, "passes": False},
    {"kind": "step", "step": 2, "median": 1.0, "passes": True},
]


def write_run(path, drop_step=None):
    fidelity = [
        {"kind": "fidelity", "genome_index": genome, "step": step, "n_free": 2 - step,
         "fraction_within": values[genome], "identical": False}
        for step, values in enumerate(FRACTIONS)
        for genome in range(3)
        if step != drop_step
    ]
    records = fidelity + STEP_RECORDS + [{"kind": "reduced_model", "step": 0, "n_free": 2}]
    (path / "eval_fidelity.jsonl").write_text("\n".join(json.dumps(record) for record in records))
    np.savez(
        path / "fidelity.npz", order=np.array(["a", "b", "c"]), population=np.zeros((3, 3)),
        fraction_within=np.array(FRACTIONS).T,
    )


def test_median_at_the_threshold_passes_and_the_reduced_model_stops_at_the_first_failure(tmp_path):
    write_run(tmp_path)
    table = fidelity_verdict(tmp_path)
    assert table["median"].tolist() == pytest.approx([0.9, 0.6, 1.0])
    assert table["passes"].tolist() == [True, False, True]
    assert table["reduced"].tolist() == [True, False, False]
    assert table["n_below"].tolist() == [1, 2, 0]
    assert table["held"].tolist() == ["a", "b", "c"]


def test_a_step_with_no_records_raises_instead_of_passing(tmp_path):
    write_run(tmp_path, drop_step=2)
    with pytest.raises(ValueError, match="every step needs all 3 genomes"):
        fidelity_verdict(tmp_path)
