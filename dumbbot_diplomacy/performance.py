"""Behaviour to performance on a fresh pool: one row per genome, and the ridge comparison.

`frame`, `crossfit` and the rest are pure; `load_pool` reads one run's `performance.npz`. A
genome's row is the mean over its games, so cross-validation splits genomes, never one genome's
games. Predictors are the knobs' θ or phase summaries of the decision features only; the
outcomes (`final_centres`, `centre_share`) are targets and never predictors.

The primary comparison is a cross-fit: behaviour is read from one half of the seeds and the
outcome from the other, so the two share no game and no luck. `primary` (behaviour and outcome
from the same games) is a diagnostic only; its R² can exceed the outcome's reliability.
"""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from reduction.behaviour import cv_r2, phase_summary

from dumbbot_diplomacy.behaviour import FEATURES
from dumbbot_diplomacy.knobs import knob_names
from dumbbot_diplomacy.reliability import mean_reliability, single_seed_reliability

PERFORMANCE_FILE = "performance.npz"
TARGETS = ("final_centres", "centre_share")
PHASE_NAMES = ("early", "mid", "late")
_DECISION = re.compile(r"r(\d+)\.(.+)")
_RESERVED = ("n_games", "padded", *TARGETS)


def load_pool(run_path: Path | str) -> dict[str, np.ndarray]:
    """The arrays of one performance run that `frame` reads."""
    with np.load(Path(run_path) / PERFORMANCE_FILE) as stored:
        return {
            name: stored[name] for name in ("design", "episodes", "labels", "values", "padded")
        }


def _decision_columns(labels: Sequence[str]) -> list[int]:
    return [position for position, label in enumerate(labels) if _DECISION.fullmatch(label)]


def _phases(labels: Sequence[str]) -> dict[str, range]:
    """The game's rounds in three equal consecutive phases, named early, mid and late."""
    rounds = 1 + max(int(_DECISION.fullmatch(label).group(1)) for label in labels)
    if rounds % len(PHASE_NAMES):
        raise ValueError(f"{rounds} rounds do not split into {len(PHASE_NAMES)} equal phases")
    size = rounds // len(PHASE_NAMES)
    return {name: range(index * size, (index + 1) * size) for index, name in enumerate(PHASE_NAMES)}


def frame(arrays: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """One row per genome: θ, decision summaries per phase, outcomes, `n_games` and `padded`.

    Means skip NaN, so a genome with fewer games uses the ones it has and `n_games` says how many.
    """
    labels = [str(label) for label in arrays["labels"]]
    values = np.asarray(arrays["values"], dtype=float)
    design = np.asarray(arrays["design"], dtype=float)
    if len(design) != len(values):
        raise ValueError(f"design has {len(design)} genomes, values {len(values)}")
    columns = _decision_columns(labels)
    decisions = [labels[position] for position in columns]
    means = np.nanmean(values[:, :, columns], axis=1)
    behaviour, names = phase_summary(means, decisions, FEATURES, _phases(decisions))
    outcomes = {name: np.nanmean(values[:, :, labels.index(name)], axis=1) for name in TARGETS}
    table = pd.DataFrame(design, columns=[f"theta.{name}" for name in knob_names()])
    parts = [table, pd.DataFrame(behaviour, columns=names), pd.DataFrame(outcomes)]
    table = pd.concat(parts, axis=1)
    table["n_games"] = np.isfinite(values[:, :, labels.index(TARGETS[0])]).sum(axis=1)
    table["padded"] = np.asarray(arrays["padded"]).sum(axis=1)
    return table


def predictors(table: pd.DataFrame) -> dict[str, list[str]]:
    """The knob columns and the behaviour columns; nothing else is ever a predictor."""
    knobs = [name for name in table.columns if name.startswith("theta.")]
    behaviour = [
        name for name in table.columns
        if name not in knobs and name not in _RESERVED and name.rsplit(".", 1)[0] in FEATURES
    ]
    return {"knobs": knobs, "behaviour": behaviour}


def _varying(table: pd.DataFrame, names: list[str]) -> tuple[list[str], list[str]]:
    """The columns that vary across genomes, and the constant ones that are dropped."""
    constant = [name for name in names if table[name].std(ddof=0) == 0]
    return [name for name in names if name not in constant], constant


def _score(table: pd.DataFrame, names: list[str], target: str, seed: int) -> float:
    if not names:
        return float("nan")
    return cv_r2(table[names].to_numpy(), table[target].to_numpy(), "ridge", seed)


def primary(table: pd.DataFrame, target: str = "final_centres", seed: int = 0) -> dict:
    """Diagnostic, same games: ridge R² of `target` from behaviour and knobs, and the gap.

    Constant columns are dropped and listed under `dropped`; they never fail the fit.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    groups = predictors(table)
    kept, dropped = {}, {}
    for group, names in groups.items():
        kept[group], dropped[group] = _varying(table, names)
    behaviour = _score(table, kept["behaviour"], target, seed)
    knobs = _score(table, kept["knobs"], target, seed)
    return {
        "target": target, "genomes": len(table), "behaviour_ridge": behaviour,
        "knobs_ridge": knobs, "gap": behaviour - knobs, "dropped": dropped,
        "padded_genomes": int((table["padded"] > 0).sum()),
        "min_games": int(table["n_games"].min()),
    }


def seed_halves(episodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Game masks of the even-ranked and odd-ranked seeds; a seed's seats stay together."""
    seeds = np.unique(episodes[:, 0])
    first = np.isin(episodes[:, 0], seeds[::2])
    return first, ~first


def _subset(arrays: Mapping[str, np.ndarray], games: np.ndarray) -> pd.DataFrame:
    kept = {"values": arrays["values"][:, games], "padded": arrays["padded"][:, games]}
    return frame({**arrays, **kept})


def fit_columns(source: pd.DataFrame) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """The predictor columns that vary across genomes, and the constant ones dropped, per group."""
    kept, dropped = {}, {}
    for group, names in predictors(source).items():
        kept[group], dropped[group] = _varying(source, names)
    return kept, dropped


def halves(arrays: Mapping[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """The two seed halves' genome frames and how many seeds each holds."""
    first_games, second_games = seed_halves(arrays["episodes"])
    seeds = arrays["episodes"][:, 0]
    counts = (len(np.unique(seeds[first_games])), len(np.unique(seeds[second_games])))
    return _subset(arrays, first_games), _subset(arrays, second_games), *counts


def _direction(source: pd.DataFrame, outcome: pd.DataFrame, target: str, seed: int) -> dict:
    """Behaviour and knobs read from `source`, scored on `outcome`'s genome means."""
    kept, dropped = fit_columns(source)
    scored = pd.concat([source[kept["behaviour"] + kept["knobs"]], outcome[[target]]], axis=1)
    return {
        "behaviour": _score(scored, kept["behaviour"], target, seed),
        "knobs": _score(scored, kept["knobs"], target, seed),
        "dropped": dropped,
    }


def crossfit(
    arrays: Mapping[str, np.ndarray], target: str = "final_centres", seed: int = 0
) -> dict:
    """The primary comparison: predictors from one seed half, `target` from the other, both ways.

    Returns each model's R² per direction (`first_to_second`, `second_to_first`) and their mean,
    the gap of the means, and the dropped columns. Each direction's R² is capped by the
    reliability of the outcome half it is scored on (`ceiling_*`, the mean of the two is
    `ceiling`); `reliability_full` is the 63-game mean's, a secondary number. Also `outcome_sd`.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    first, second, seeds_first, seeds_second = halves(arrays)
    forward = _direction(first, second, target, seed)
    backward = _direction(second, first, target, seed)
    result = {"target": target, "genomes": len(first), "dropped": forward["dropped"]}
    for model in ("behaviour", "knobs"):
        result[f"{model}_first_to_second"] = forward[model]
        result[f"{model}_second_to_first"] = backward[model]
        result[f"{model}_ridge"] = (forward[model] + backward[model]) / 2
    result["gap"] = result["behaviour_ridge"] - result["knobs_ridge"]
    correlation = float(np.corrcoef(first[target], second[target])[0, 1])
    single = single_seed_reliability(correlation, seeds_first, seeds_second)
    result.update({
        "split_half_r": correlation, "seeds_first": seeds_first, "seeds_second": seeds_second,
        "ceiling_first_to_second": mean_reliability(single, seeds_second),
        "ceiling_second_to_first": mean_reliability(single, seeds_first),
        "reliability_full": mean_reliability(single, seeds_first + seeds_second),
        "outcome_sd": float(frame(arrays)[target].std(ddof=0)),
    })
    result["ceiling"] = (
        result["ceiling_first_to_second"] + result["ceiling_second_to_first"]
    ) / 2
    return result


def spread(arrays: Mapping[str, np.ndarray], target: str, seeds: Sequence[int] = range(5)) -> dict:
    """Descriptive: mean, SD (ddof = 1), min, max of the R² and gap over fold seeds."""
    rows = [crossfit(arrays, target, seed) for seed in seeds]
    return {
        key: {
            "mean": float(np.mean([row[key] for row in rows])),
            "sd": float(np.std([row[key] for row in rows], ddof=1)),
            "min": float(np.min([row[key] for row in rows])),
            "max": float(np.max([row[key] for row in rows])),
        }
        for key in ("behaviour_ridge", "knobs_ridge", "gap")
    }
