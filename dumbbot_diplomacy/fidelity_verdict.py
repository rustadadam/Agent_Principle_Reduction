"""The fidelity verdict for DumbBot: the registered stop rule over a ladder run's records.

A thin wrapper over `reduction.report_fidelity` (the tables, the descriptive bootstrap interval of
each step's median, the ladder figure); it only adapts DumbBot's records and checks them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from core.metrics import eval_file, read_jsonl
from reduction.fidelity import reduced_step
from reduction.report_fidelity import step_table

from dumbbot_diplomacy.fidelity_stage import FIDELITY_FILE

RECORD_COLUMNS = ["genome_index", "step", "n_free", "fraction_within", "identical"]


def fidelity_frame(run_path: Path | str) -> pd.DataFrame:
    """One row per genome x step in `report_fidelity`'s layout; `n_params` is the free knobs left.

    Raises if a step has no records, if the steps do not hold the same genomes, or if the records'
    `fraction_within` differs from `fidelity.npz`.
    """
    run_path = Path(run_path)
    records = read_jsonl(run_path / eval_file("fidelity"))
    rows = [record for record in records if record["kind"] == "fidelity"]
    if not rows:
        raise ValueError(f"no fidelity records in {run_path}")
    with np.load(run_path / FIDELITY_FILE) as data:
        steps, genomes = len(data["order"]), len(data["population"])
        stored = data["fraction_within"]
    frame = pd.DataFrame(rows)[RECORD_COLUMNS].rename(columns={"n_free": "n_params"})
    counts = frame.groupby("step")["genome_index"].nunique().reindex(range(steps))
    duplicated = frame.duplicated(["genome_index", "step"]).any()
    if counts.isna().any() or (counts != genomes).any() or duplicated:
        raise ValueError(
            f"every step needs all {genomes} genomes once; genomes per step:\n{counts}"
        )
    frame = frame.sort_values(["genome_index", "step"]).reset_index(drop=True)
    pivot = frame.pivot(index="genome_index", columns="step", values="fraction_within")
    if not np.allclose(pivot.to_numpy(), stored):
        raise ValueError(f"fraction_within in the records differs from {FIDELITY_FILE}")
    return frame


def fidelity_verdict(run_path: Path | str) -> pd.DataFrame:
    """One row per ladder step: the median verdict, its interval, and the reduced model's step.

    `held` is the knob that step holds at its default; `reduced` marks the last step before the
    first failure (no row is marked when the first step fails). The logged verdict must agree;
    that only confirms the stage's own summary, not that the games were played as intended.
    """
    run_path = Path(run_path)
    frame = fidelity_frame(run_path)
    table = step_table(frame)
    with np.load(run_path / FIDELITY_FILE) as data:
        table.insert(0, "held", [str(name) for name in data["order"]])
    table.insert(1, "n_genomes", frame.groupby("step")["genome_index"].nunique())
    table["reduced"] = table.index == reduced_step(table["passes"].tolist())
    _check_logged(run_path, table)
    return table


def _check_logged(run_path: Path, table: pd.DataFrame) -> None:
    """Raise if the stage's logged `step` and `reduced_model` records differ from this."""
    records = read_jsonl(run_path / eval_file("fidelity"))
    logged = pd.DataFrame([record for record in records if record["kind"] == "step"])
    logged = logged.set_index("step").sort_index()
    if (
        list(logged.index) != list(table.index)
        or not np.allclose(logged["median"], table["median"])
        or list(logged["passes"]) != list(table["passes"])
    ):
        raise ValueError(f"recomputed verdict differs from the logged steps in {run_path}")
    (model,) = [record for record in records if record["kind"] == "reduced_model"]
    marked = table.index[table["reduced"]]
    if model["step"] != (marked[0] if len(marked) else -1):
        raise ValueError(f"recomputed reduced step differs from the logged {model['step']}")
