"""The hCAB genomes of stage 1's fresh population, rebuilt as gene strings.

The population run stored only the 16 genes it moved; the other genes are the medoid's, which the
Level 1 run logged. `gene_strings` is pure; `read_population` reads the two runs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from core.metrics import eval_file, read_jsonl
from hcab_jhg.simulate import genome_to_str


def gene_strings(
    design: np.ndarray, moved: Sequence[str], medoid: Mapping[str, int]
) -> list[str]:
    """One gene string per design row: the medoid's genes with the moved ones set from the row."""
    if design.ndim != 2 or design.shape[1] != len(moved):
        raise ValueError(f"design {design.shape} does not match the {len(moved)} moved genes")
    unknown = [name for name in moved if name not in medoid]
    if unknown:
        raise ValueError(f"moved genes missing from the medoid: {unknown}")
    return [
        genome_to_str({**medoid, **dict(zip(moved, map(int, row), strict=True))}) for row in design
    ]


def read_population(population_run: Path, level1_run: Path) -> list[str]:
    """The fresh population's genomes, in the order the population run stored them."""
    with np.load(population_run / "performance.npz") as stored:
        design, moved = stored["design"], [str(name) for name in stored["genes"]]
    records = read_jsonl(level1_run / eval_file("level1"))
    medoid = next(record for record in records if record["kind"] == "medoid")
    return gene_strings(design, moved, medoid["values"])
