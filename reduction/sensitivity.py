"""Measured Jacobian by finite differences, Fisher matrix, eigen-analysis and G1 agreement."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from hcab_jhg.genes import GeneSpec, band_of
from scipy.linalg import subspace_angles

# Below this top-two eigenvalue ratio the top vector is unstable, so the top-2 subspace is compared.
DEGENERATE_RATIO = 1.5
# G1 passes when both top-direction cosines reach this.
G1_MIN_COSINE = 0.9


@dataclass(frozen=True)
class Probe:
    """One finite-difference probe of a gene: evaluate at `low` and `high` around `center`."""

    gene: str
    low: int
    high: int
    center: int


def _probe_of(spec: GeneSpec, center: int, step: int, stepped_step: int) -> Probe:
    half = stepped_step if spec.kind == "stepped" else step
    band_low, band_high = band_of(spec, center)
    low = max(center - half, band_low)
    high = min(center + half, band_high)
    return Probe(spec.name, low, high, center)


def probes(
    center: Mapping[str, int], specs: Sequence[GeneSpec], step: int, stepped_step: int
) -> list[Probe]:
    """Probes in `specs` order; ends are clipped into the center's band, so an edge is one-sided."""
    found = [_probe_of(spec, center[spec.name], step, stepped_step) for spec in specs]
    return [probe for probe in found if probe.low < probe.high]


def dropped_probes(
    center: Mapping[str, int], specs: Sequence[GeneSpec], step: int, stepped_step: int
) -> list[str]:
    """Genes whose clipped probe has equal ends, so no difference can be taken."""
    found = [_probe_of(spec, center[spec.name], step, stepped_step) for spec in specs]
    return [probe.gene for probe in found if probe.low >= probe.high]


def probe_values(probe_list: Sequence[Probe]) -> list[tuple[str, int]]:
    """Distinct (gene, value) pairs that must be played: every probe end that is not its center."""
    found: dict[tuple[str, int], None] = {}
    for probe in probe_list:
        for value in (probe.low, probe.high):
            if value != probe.center:
                found[(probe.gene, value)] = None
    return list(found)


def _mean_at(
    probe: Probe,
    value: int,
    center_mean: np.ndarray,
    probe_means: Mapping[tuple[str, int], np.ndarray],
) -> np.ndarray:
    if value == probe.center:
        return center_mean
    return probe_means[(probe.gene, value)]


def jacobian_genes(
    center_mean: np.ndarray,
    probe_means: Mapping[tuple[str, int], np.ndarray],
    probes: Sequence[Probe],
) -> np.ndarray:
    """(D, k) matrix of (f(high) - f(low)) / (high - low), one column per probe, in gene units."""
    if len(probes) == 0:
        raise ValueError("no probes: the Jacobian has no columns")
    columns = []
    for probe in probes:
        high_mean = _mean_at(probe, probe.high, center_mean, probe_means)
        low_mean = _mean_at(probe, probe.low, center_mean, probe_means)
        columns.append((high_mean - low_mean) / (probe.high - probe.low))
    return np.stack(columns, axis=1)


def fisher(jac: np.ndarray, se: np.ndarray) -> np.ndarray:
    """J^T diag(1/se^2) J: each coordinate weighted by its inverse variance."""
    jac = np.asarray(jac, dtype=float)
    se = np.asarray(se, dtype=float)
    if jac.ndim != 2 or jac.shape[1] == 0:
        raise ValueError(f"jac must be (D, k) with k >= 1, got shape {jac.shape}")
    if se.shape != (jac.shape[0],):
        raise ValueError(f"jac has {jac.shape[0]} rows but se has shape {se.shape}")
    if np.any(se <= 0):
        raise ValueError("se must be positive: mask zero-se coordinates before the Fisher matrix")
    weighted = jac / se[:, None]
    return weighted.T @ weighted


def spectrum(fisher_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (descending) and eigenvectors (columns), each with a positive peak loading."""
    values, vectors = np.linalg.eigh(np.asarray(fisher_matrix, dtype=float))
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order].copy()
    for column in range(vectors.shape[1]):
        loadings = vectors[:, column]
        if loadings[np.argmax(np.abs(loadings))] < 0:
            vectors[:, column] = -loadings
    return values, vectors


def _top_ratio(values: np.ndarray) -> float:
    if len(values) < 2 or values[1] <= 0:
        return float("inf")
    return float(values[0] / values[1])


def top_agreement(fisher_a: np.ndarray, fisher_b: np.ndarray) -> float:
    """|cos| of the top eigenvectors; the smallest principal-angle cosine of the top-2 subspaces
    when either matrix has lambda1 / lambda2 < 1.5."""
    values_a, vectors_a = spectrum(fisher_a)
    values_b, vectors_b = spectrum(fisher_b)
    if vectors_a.shape != vectors_b.shape:
        raise ValueError(f"Fisher shapes differ: {vectors_a.shape} vs {vectors_b.shape}")
    if min(_top_ratio(values_a), _top_ratio(values_b)) < DEGENERATE_RATIO:
        angles = subspace_angles(vectors_a[:, :2], vectors_b[:, :2])
        return float(np.cos(angles.max()))
    return float(abs(vectors_a[:, 0] @ vectors_b[:, 0]))


def fisher_bundle(jac_theta: np.ndarray, se: np.ndarray) -> dict[str, np.ndarray]:
    """Fisher matrix, with its eigenvalues and eigenvectors, weighted by the pooled medoid SE."""
    matrix = fisher(jac_theta, se)
    values, vectors = spectrum(matrix)
    return {"fisher": matrix, "eigenvalues": values, "eigenvectors": vectors}


def g1_gate(
    fisher_a: np.ndarray, fisher_b: np.ndarray, fisher_first: np.ndarray, fisher_last: np.ndarray
) -> dict:
    """Block A vs B at the first step, and first vs last step on the pooled J; both must pass."""
    cos_blocks = top_agreement(fisher_a, fisher_b)
    cos_steps = top_agreement(fisher_first, fisher_last)
    return {
        "cos_blocks": cos_blocks,
        "cos_steps": cos_steps,
        "g1_pass": bool(min(cos_blocks, cos_steps) >= G1_MIN_COSINE),
    }
