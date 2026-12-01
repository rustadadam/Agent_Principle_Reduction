"""The medoid: the real genome closest in L1 to the per-gene median."""

import numpy as np
import pytest
from arena.genome import GENE_NAMES
from hcab_jhg.medoid import medoid_index

WIDTH = len(GENE_NAMES)


def rows(*first_genes: int) -> np.ndarray:
    """Genomes that are all 50 except gene 0, which takes the given values."""
    genomes = np.full((len(first_genes), WIDTH), 50, dtype=int)
    genomes[:, 0] = first_genes
    return genomes


def test_middle_row_is_the_medoid() -> None:
    genomes = np.array([np.full(WIDTH, 0), np.full(WIDTH, 10), np.full(WIDTH, 100)])
    assert medoid_index(genomes) == 1


def test_median_is_taken_per_gene() -> None:
    # Per-gene median is (10, 20): row 2 is exactly it, though no other row is close.
    genomes = np.full((3, WIDTH), 0, dtype=int)
    genomes[:, 0] = [10, 0, 10]
    genomes[:, 1] = [0, 20, 20]
    genomes[:, 2:] = 0
    assert medoid_index(genomes) == 2


def test_tie_goes_to_lowest_index() -> None:
    # Median of gene 0 is 50; rows 0 and 2 are both 5 away, rows 1 and 3 are 50 away.
    assert medoid_index(rows(45, 100, 55, 0)) == 0


def test_single_genome_returns_zero() -> None:
    assert medoid_index(rows(7)) == 0


def test_empty_array_raises() -> None:
    with pytest.raises(ValueError):
        medoid_index(np.empty((0, WIDTH), dtype=int))


def test_wrong_width_raises() -> None:
    with pytest.raises(ValueError):
        medoid_index(np.zeros((3, WIDTH - 1), dtype=int))
