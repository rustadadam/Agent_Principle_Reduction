"""The pilot's cells: which genome plays which game, seed and seat. No I/O.

Every genome plays the same (seed, seat) games, so the opponents are common random numbers across
genomes. Games run seat-fastest: 63 games are 9 seeds, each with the genome in every one of the 7
seats.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from arena.games.diplomacy.reading import POWERS
from arena.genome import GENE_FIELDS_USED

SEATS = len(POWERS)
COLUMNS = ["genome", "game", "seed", "seat", "gene_str"]


def check_fills_seat(gene_str: str) -> None:
    """A genome that does not give all 33 fields would leave its seat unplayable: refuse it."""
    fields = [part for part in gene_str.removeprefix("genes_").split("_") if part != ""]
    if len(fields) != GENE_FIELDS_USED or not all(part.lstrip("-").isdigit() for part in fields):
        raise ValueError(f"a genome needs {GENE_FIELDS_USED} integer fields; got {gene_str!r}")


def pilot_plan(
    genomes: Sequence[str], games_per_genome: int, seed_start: int = 0
) -> pd.DataFrame:
    """One row per (genome, game): its seed and the seat it sits in, in `POWERS` order."""
    if not genomes:
        raise ValueError("the pilot needs at least one genome")
    if games_per_genome < 1:
        raise ValueError(f"games_per_genome must be positive; got {games_per_genome}")
    for gene_str in genomes:
        check_fills_seat(gene_str)
    rows = [
        (index, game, seed_start + game // SEATS, game % SEATS, gene_str)
        for index, gene_str in enumerate(genomes)
        for game in range(games_per_genome)
    ]
    return pd.DataFrame(rows, columns=COLUMNS)
