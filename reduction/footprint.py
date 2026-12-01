"""Natural-unit knob effects, the behavioural footprint of a Jacobian, and principal angles."""

from collections.abc import Sequence

import numpy as np

ORTHONORMAL_TOLERANCE = 1e-8


def population_sd(genomes: np.ndarray, columns: Sequence[int]) -> np.ndarray:
    """SD (ddof = 1) across genomes of each chosen column."""
    genomes = np.asarray(genomes, dtype=float)
    if genomes.ndim != 2 or genomes.shape[0] < 2:
        raise ValueError(f"genomes must be (n >= 2, genes), got shape {genomes.shape}")
    return genomes[:, list(columns)].std(axis=0, ddof=1)


def natural_jacobian(jac_gene: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Effect of one population SD of each knob: column j scaled by sd[j]."""
    jac_gene = np.asarray(jac_gene, dtype=float)
    sd = np.asarray(sd, dtype=float)
    if sd.shape != (jac_gene.shape[1],):
        raise ValueError(f"jac has {jac_gene.shape[1]} columns but sd has shape {sd.shape}")
    return jac_gene * sd[None, :]


def _feature_of(label: str) -> str:
    return label.rsplit(".", 1)[-1]


def behaviour_rows(
    labels: Sequence[str], performance_feature: str = "relative_popularity"
) -> np.ndarray:
    """Boolean mask of the rows whose feature is not the performance feature."""
    return np.array([_feature_of(label) != performance_feature for label in labels], dtype=bool)


def _weighted(jac: np.ndarray, se: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    jac = np.asarray(jac, dtype=float)
    se = np.asarray(se, dtype=float)
    if jac.shape[0] != len(labels) or se.shape != (len(labels),):
        raise ValueError(f"jac {jac.shape}, se {se.shape} and {len(labels)} labels disagree")
    if np.any(se <= 0):
        raise ValueError("se must be positive: drop zero-se coordinates first")
    return jac / se[:, None]


def knob_effects(
    jac: np.ndarray,
    se: np.ndarray,
    labels: Sequence[str],
    performance_label: str = "r19.relative_popularity",
) -> tuple[np.ndarray, np.ndarray]:
    """Per column: the norm of jac / se over behaviour rows, and the performance row's jac / se."""
    weighted = _weighted(jac, se, labels)
    if performance_label not in labels:
        raise ValueError(f"performance label {performance_label!r} not in labels")
    rows = behaviour_rows(labels, _feature_of(performance_label))
    behaviour = np.linalg.norm(weighted[rows], axis=0)
    return behaviour, weighted[list(labels).index(performance_label)]


def footprint(jac: np.ndarray, se: np.ndarray, labels: Sequence[str], rank: int) -> np.ndarray:
    """Top `rank` left singular vectors of jac / se over behaviour rows, (rows, rank)."""
    weighted = _weighted(jac, se, labels)
    rows = behaviour_rows(labels)
    if rank < 1 or rank > min(weighted.shape[1], int(rows.sum())):
        raise ValueError(f"rank {rank} outside 1..min(columns, behaviour rows) of {weighted.shape}")
    left, _, _ = np.linalg.svd(weighted[rows], full_matrices=False)
    return left[:, :rank]


def principal_angles(basis_a: np.ndarray, basis_b: np.ndarray) -> np.ndarray:
    """Cosines of the principal angles between two orthonormal bases, descending."""
    basis_a, basis_b = np.asarray(basis_a, dtype=float), np.asarray(basis_b, dtype=float)
    for basis in (basis_a, basis_b):
        gram = basis.T @ basis
        if np.abs(gram - np.eye(gram.shape[0])).max() > ORTHONORMAL_TOLERANCE:
            raise ValueError("bases must have orthonormal columns")
    if basis_a.shape[0] != basis_b.shape[0]:
        raise ValueError(f"bases live in different spaces: {basis_a.shape} vs {basis_b.shape}")
    cosines = np.linalg.svd(basis_a.T @ basis_b, compute_uv=False)
    return np.clip(cosines, 0.0, 1.0)


def feature_energy(basis: np.ndarray, behaviour_labels: Sequence[str]) -> dict[str, np.ndarray]:
    """Per feature, each direction's share of squared loading; each direction sums to 1."""
    basis = np.asarray(basis, dtype=float)
    if basis.shape[0] != len(behaviour_labels):
        raise ValueError(f"basis has {basis.shape[0]} rows but {len(behaviour_labels)} labels")
    squared = basis**2
    share = squared / squared.sum(axis=0, keepdims=True)
    features = [_feature_of(label) for label in behaviour_labels]
    return {
        feature: share[[position for position, name in enumerate(features) if name == feature]].sum(
            axis=0
        )
        for feature in dict.fromkeys(features)
    }
