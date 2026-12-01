"""Genome-by-genome distance matrices: principle distance and performance distance."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dumbbot_diplomacy.controls_analysis import pairwise_distances


def _square(flat: np.ndarray, labels: pd.Index) -> pd.DataFrame:
    """Lay each pair's distance out symmetrically with a zero diagonal."""
    matrix = np.zeros((len(labels), len(labels)))
    first, second = np.triu_indices(len(labels), k=1)
    matrix[first, second] = flat
    matrix[second, first] = flat
    return pd.DataFrame(matrix, index=labels, columns=labels)


def principle_distance(footprints: pd.DataFrame, scale: pd.Series | None = None) -> pd.DataFrame:
    """Euclidean distance between genomes over the shared features, each divided by `scale`.

    `footprints` has one row per genome and one column per feature; `scale` defaults to the
    population SD of each feature. A single genome has no spread to scale by and gives a 1x1 zero.
    """
    if scale is None:
        scale = footprints.std(ddof=0)
    missing = [feature for feature in scale.index if feature not in footprints.columns]
    if missing:
        raise ValueError(f"footprints lack the features {missing}")
    values = footprints[list(scale.index)]
    if values.isna().any().any():
        raise ValueError("a genome is missing a feature")
    if len(values) == 1:
        return _square(np.zeros(0), values.index)
    if (scale <= 0).any():
        raise ValueError(f"zero SD for {list(scale.index[scale <= 0])}")
    standardised = values.to_numpy(dtype=float) / scale.to_numpy(dtype=float)
    return _square(pairwise_distances(standardised), values.index)


def performance_distance(scores: pd.DataFrame) -> pd.DataFrame:
    """Absolute gap between genomes' mean performance; `scores` has columns `genome` and `score`."""
    if scores["score"].isna().any():
        raise ValueError("a genome is missing a score")
    means = scores.groupby("genome")["score"].mean()
    if len(means) == 1:
        return _square(np.zeros(0), means.index)
    return _square(pairwise_distances(means.to_numpy(dtype=float)[:, None]), means.index)
