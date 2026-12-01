"""The registered test: Mantel r of JHG principle distance against Diplomacy performance distance.

Compute only. It joins the two inputs, calls `distance` and `mantel`, and returns tidy frames.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from cross_game.distance import performance_distance, principle_distance
from cross_game.mantel import (
    NULL_PERCENTILE,
    BootstrapCI,
    difference_ci,
    genome_bootstrap_ci,
    mantel_r,
    scrambled_null,
    verdict,
)
from cross_game.vocabulary import SHARED_FEATURES

OBSERVED = "observed"
SCRAMBLED_LINKS = "scrambled_links"
SCRAMBLED_INTENTS = "scrambled_intents"


class Inputs(NamedTuple):
    """Genomes present on both sides: footprints by genome, scores by game-mean, and the counts."""

    principles: pd.DataFrame
    scores: pd.DataFrame
    counts: dict[str, int]


def join_inputs(sample: pd.DataFrame, means: pd.DataFrame) -> Inputs:
    """Keep genomes with a footprint and a genome-mean centre share; count what each step drops."""
    footprints = sample.set_index("population_row")[list(SHARED_FEATURES)]
    scored = means.set_index("population_row")["centre_share"]
    footprints_ok = footprints.dropna()
    scored_ok = scored.dropna()
    kept = footprints_ok.index.intersection(scored_ok.index)
    counts = {
        "sample_genomes": len(footprints),
        "genomes_with_footprint": len(footprints_ok),
        "performance_genomes": len(scored),
        "genomes_with_score": len(scored_ok),
        "genomes_after_join": len(kept),
        "pairs": len(kept) * (len(kept) - 1) // 2,
        "failed_games": int(means["failed"].sum()) if "failed" in means else 0,
    }
    scores = pd.DataFrame({"genome": kept, "score": scored_ok.loc[kept].to_numpy()})
    return Inputs(footprints_ok.loc[kept], scores, counts)


def synthetic_inputs(genomes: int, rng: np.random.Generator) -> Inputs:
    """Random footprints and scores for a smoke run, so it never reads or reports real data."""
    labels = np.arange(genomes)
    footprints = pd.DataFrame(rng.random((genomes, len(SHARED_FEATURES))), index=labels,
                              columns=list(SHARED_FEATURES))
    scores = pd.DataFrame({"genome": labels, "score": rng.random(genomes)})
    counts = {"genomes_after_join": genomes, "pairs": genomes * (genomes - 1) // 2,
              "synthetic": 1}
    return Inputs(footprints, scores, counts)


def distance_matrices(inputs: Inputs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Principle distance (scaled by the sample SD) and performance distance, by genome."""
    return principle_distance(inputs.principles), performance_distance(inputs.scores)


def primary_table(
    principle: pd.DataFrame, performance: pd.DataFrame, draws: int, rng: np.random.Generator
) -> pd.DataFrame:
    """One `observed` row and one `scrambled_links` row per draw: columns `kind`, `r`, `draw`."""
    null = scrambled_null(principle, performance, draws, rng)
    r_observed = mantel_r(principle, performance)
    observed = pd.DataFrame({"kind": [OBSERVED], "r": [r_observed], "draw": [0]})
    scrambled = pd.DataFrame(
        {"kind": SCRAMBLED_LINKS, "r": null, "draw": np.arange(1, draws + 1)}
    )
    return pd.concat([observed, scrambled], ignore_index=True)


def primary_verdict(table: pd.DataFrame, interval: BootstrapCI) -> pd.DataFrame:
    """One row: r, the null mean and 95th percentile, the bootstrap CIs, drops and the verdict."""
    observed = float(table.loc[table["kind"] == OBSERVED, "r"].iloc[0])
    null = table.loc[table["kind"] == SCRAMBLED_LINKS, "r"].to_numpy()
    difference = difference_ci(interval, null)
    return pd.DataFrame(
        {
            "r": [observed],
            "null_mean": [float(np.mean(null))],
            "null_p95": [float(np.percentile(null, NULL_PERCENTILE))],
            "null_draws": [len(null)],
            "ci_low": [interval.low],
            "ci_high": [interval.high],
            "diff_ci_low": [difference[0]],
            "diff_ci_high": [difference[1]],
            "bootstrap_draws": [interval.draws],
            "bootstrap_dropped": [interval.dropped],
            "verdict": [verdict(observed, null, difference)],
        }
    )


def primary_result(
    inputs: Inputs,
    null_draws: int,
    bootstrap_draws: int,
    null_rng: np.random.Generator,
    bootstrap_rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The draws table and the one-row verdict, from joined inputs."""
    principle, performance = distance_matrices(inputs)
    table = primary_table(principle, performance, null_draws, null_rng)
    interval = genome_bootstrap_ci(principle, performance, bootstrap_draws, bootstrap_rng)
    return table, primary_verdict(table, interval)


def pair_frame(principle: pd.DataFrame, performance: pd.DataFrame) -> pd.DataFrame:
    """One row per genome pair: the two genomes and their principle and performance distances."""
    labels = principle.index
    first, second = np.triu_indices(len(labels), k=1)
    aligned = performance.loc[labels, labels].to_numpy()
    return pd.DataFrame(
        {
            "genome_a": labels[first],
            "genome_b": labels[second],
            "principle_distance": principle.to_numpy()[first, second],
            "performance_distance": aligned[first, second],
        }
    )


def _which_bin(gap: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Index of the bin each distance falls in; the top edge belongs to the last bin."""
    return np.clip(np.searchsorted(edges, gap, side="right") - 1, 0, len(edges) - 2)


def _weighted_means(which: np.ndarray, values: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Weighted mean of `values` in each bin; NaN for a bin with no weight."""
    bins = int(which.max()) + 1 if len(which) else 0
    sums = np.bincount(which, weights=weight * values, minlength=bins)
    totals = np.bincount(which, weights=weight, minlength=bins)
    return np.where(totals > 0, sums / np.where(totals > 0, totals, 1.0), np.nan)


def binned_pairs(
    pairs: pd.DataFrame, bins: int, draws: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Mean performance distance per equal-count principle-distance bin, with a bootstrap 95%.

    The interval redraws genomes (pairs share genomes, so a pair-level interval would be too narrow)
    with the bin edges held fixed and the pairs between copies of one genome left out.
    """
    labels = pd.Index(sorted(set(pairs["genome_a"]) | set(pairs["genome_b"])))
    rows = labels.get_indexer(pairs["genome_a"])
    cols = labels.get_indexer(pairs["genome_b"])
    gap_x = pairs["principle_distance"].to_numpy()
    gap_y = pairs["performance_distance"].to_numpy()
    edges = np.quantile(gap_x, np.linspace(0, 1, bins + 1))
    which = _which_bin(gap_x, edges)
    estimates = np.full((draws, bins), np.nan)
    for draw in range(draws):
        copies = np.bincount(rng.integers(0, len(labels), size=len(labels)), minlength=len(labels))
        weight = (copies[rows] * copies[cols]).astype(float)
        found = _weighted_means(which, gap_y, weight)
        estimates[draw, : len(found)] = found
    low, high = np.nanpercentile(estimates, [2.5, 97.5], axis=0)
    ones = np.ones(len(gap_x))
    return pd.DataFrame(
        {
            "bin": np.arange(bins),
            "principle_distance": _weighted_means(which, gap_x, ones),
            "performance_distance": _weighted_means(which, gap_y, ones),
            "ci_low": low,
            "ci_high": high,
        }
    )


def secondary_intent_row(
    inputs: Inputs, scrambled: pd.DataFrame, draws: int, rng: np.random.Generator
) -> pd.DataFrame:
    """The secondary: Mantel r of principle distance against performance in the intent-scramble
    games, beside the honest map's r on the same genomes, each with its genome-bootstrap interval.

    `scrambled` is the scramble run's `genome_means.csv`. It is reported with equal weight in the
    figure but does not change the registered decision rule, which reads the link null alone.
    A genome without a scrambled score is dropped and counted (`genomes_after_join`).
    """
    kept = inputs.principles.index.intersection(
        scrambled.set_index("population_row")["centre_share"].dropna().index
    )
    principle = principle_distance(inputs.principles.loc[kept])
    honest = inputs.scores[inputs.scores["genome"].isin(kept)]
    shuffled = scrambled[scrambled["population_row"].isin(kept)]
    shuffled = shuffled.rename(columns={"population_row": "genome", "centre_share": "score"})
    rows = []
    for kind, scores in ((OBSERVED, honest), (SCRAMBLED_INTENTS, shuffled)):
        performance = performance_distance(scores)
        interval = genome_bootstrap_ci(principle, performance, draws, rng)
        rows.append({
            "kind": kind, "r": mantel_r(principle, performance), "ci_low": interval.low,
            "ci_high": interval.high, "bootstrap_draws": interval.draws,
            "bootstrap_dropped": interval.dropped, "genomes_after_join": len(kept),
            "genomes_in_sample": len(inputs.principles),
            "mean_centre_share": float(scores["score"].mean()),
        })
    return pd.DataFrame(rows)
