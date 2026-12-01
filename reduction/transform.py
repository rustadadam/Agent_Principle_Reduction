"""Gene <-> theta transform: theta = logit(u), u = (gene + 0.5) / 101."""

import numpy as np

SPAN = 101.0


def _unit(genes: np.ndarray) -> np.ndarray:
    return (np.asarray(genes, dtype=float) + 0.5) / SPAN


def to_theta(genes: np.ndarray) -> np.ndarray:
    """Logit of the shifted gene, finite at 0 and 100."""
    unit = _unit(genes)
    return np.log(unit / (1.0 - unit))


def to_genes(theta: np.ndarray) -> np.ndarray:
    """Inverse of `to_theta`, as unrounded floats."""
    unit = 1.0 / (1.0 + np.exp(-np.asarray(theta, dtype=float)))
    return unit * SPAN - 0.5


def round_genes(genes: np.ndarray) -> np.ndarray:
    """Nearest integer genes, clipped to [0, 100]."""
    return np.clip(np.rint(np.asarray(genes, dtype=float)), 0, 100).astype(int)


def dgenes_dtheta(genes: np.ndarray) -> np.ndarray:
    """Derivative of the gene with respect to theta: 101 * u * (1 - u)."""
    unit = _unit(genes)
    return SPAN * unit * (1.0 - unit)


def gene_to_theta_jacobian(jac_genes: np.ndarray, genes: np.ndarray) -> np.ndarray:
    """Scale each column of a gene-unit Jacobian into theta units."""
    return np.asarray(jac_genes, dtype=float) * dgenes_dtheta(genes)[None, :]
