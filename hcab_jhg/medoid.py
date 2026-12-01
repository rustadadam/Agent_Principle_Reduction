"""The medoid of the recorded genomes: a real agent standing in for their per-gene median."""

import numpy as np
from arena.genome import GENE_NAMES


def medoid_index(genomes: np.ndarray) -> int:
    """Row of `genomes` (n, 33) closest in L1 to the per-gene median; ties go to the first."""
    genomes = np.asarray(genomes)
    if genomes.ndim != 2 or genomes.shape[1] != len(GENE_NAMES):
        raise ValueError(f"expected (n, {len(GENE_NAMES)}) genomes, got shape {genomes.shape}")
    if genomes.shape[0] == 0:
        raise ValueError("cannot take the medoid of zero genomes")
    median = np.median(genomes, axis=0)
    distances = np.abs(genomes - median).sum(axis=1)
    return int(np.argmin(distances))
