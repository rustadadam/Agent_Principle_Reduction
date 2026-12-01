"""Fidelity of a reduction step: does reduced play match the unreduced agent, episode by episode."""

from collections.abc import Mapping, Sequence

import numpy as np

from reduction.stats import paired_difference, z_scores

SE_MULTIPLE = 2.0
PASS_FRACTION = 0.9


def parse_step(spec: str) -> dict[str, int | None]:
    """`gene` (held at the medoid's value, None) or `gene=value` tokens, space-separated."""
    tokens = spec.split()
    if not tokens:
        raise ValueError("a step must name at least one gene")
    held: dict[str, int | None] = {}
    for token in tokens:
        gene, separator, text = token.partition("=")
        if gene in held:
            raise ValueError(f"gene {gene!r} appears twice in step {spec!r}")
        held[gene] = _parse_value(text, token) if separator else None
    return held


def _parse_value(text: str, token: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise ValueError(f"value in {token!r} is not an integer") from None
    if not 0 <= value <= 100:
        raise ValueError(f"value in {token!r} is outside 0..100")
    return value


def ladder(steps: Sequence[str], medoid: Mapping[str, int]) -> list[dict[str, int]]:
    """Cumulative constants of each step: step k holds every gene of steps 0..k."""
    fixed: dict[str, int] = {}
    rungs: list[dict[str, int]] = []
    for spec in steps:
        for gene, value in parse_step(spec).items():
            if gene in fixed:
                raise ValueError(f"gene {gene!r} is fixed in more than one step")
            if gene not in medoid:
                raise KeyError(f"gene {gene!r} is not in the medoid")
            fixed[gene] = medoid[gene] if value is None else value
        rungs.append(dict(fixed))
    return rungs


def reduce_genome(genome: Mapping[str, int], constants: Mapping[str, int]) -> dict[str, int]:
    """A copy of `genome` with each constant's gene replaced."""
    missing = [gene for gene in constants if gene not in genome]
    if missing:
        raise KeyError(f"genes not in the genome: {missing}")
    return {**genome, **constants}


def within_fraction(own: np.ndarray, reduced: np.ndarray) -> float:
    """Share of coordinates where reduced play is within 2 paired SE of the genome's own play."""
    own = np.asarray(own, dtype=float)
    reduced = np.asarray(reduced, dtype=float)
    if own.shape != reduced.shape:
        raise ValueError(f"own and reduced differ in shape: {own.shape} vs {reduced.shape}")
    labels = [str(index) for index in range(own.shape[1])]
    difference = paired_difference(reduced, own, labels)
    z = z_scores(difference.mean, difference.se)
    return float(np.mean(np.abs(z) <= SE_MULTIPLE))


def step_verdict(fractions: Sequence[float], threshold: float = PASS_FRACTION) -> dict:
    """The population verdict of one step: the median genome's fraction against the threshold."""
    values = np.asarray(fractions, dtype=float)
    median = float(np.median(values))
    return {
        "median": median,
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
        "n_genomes": int(values.size),
        "n_below": int((values < threshold).sum()),
        "passes": median >= threshold,
    }


def reduced_step(passes: Sequence[bool]) -> int:
    """Index of the last passing step before the first failure; -1 if the first step fails."""
    for index, passed in enumerate(passes):
        if not passed:
            return index - 1
    return len(passes) - 1
