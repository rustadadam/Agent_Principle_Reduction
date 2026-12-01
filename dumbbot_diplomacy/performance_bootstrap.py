"""A genome bootstrap of the cross-fit gap, on out-of-fold errors.

The 5-fold errors are made once per direction and model; a resample then redraws genomes with
replacement and rescores them. Refitting each resample would put a genome in both the training and
the test fold. Resampling is conditional on the two seed halves, and it leaves out the fit's own
variability. The fold-shuffle spread in `performance.spread` is not sampling uncertainty.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from core.seed import generator
from reduction.behaviour import _make_model
from sklearn.model_selection import KFold, cross_val_predict

from dumbbot_diplomacy.performance import TARGETS, fit_columns, halves


def oof_squared_errors(features: np.ndarray, target: np.ndarray, seed: int = 0) -> np.ndarray:
    """Squared out-of-fold errors of the registered ridge, on the folds `cv_r2` uses."""
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    predicted = cross_val_predict(_make_model("ridge"), features, target, cv=folds)
    return (target - predicted) ** 2


def _direction_errors(source: pd.DataFrame, outcome: pd.DataFrame, target: str, seed: int) -> dict:
    kept, _ = fit_columns(source)
    if not kept["behaviour"] or not kept["knobs"]:
        raise ValueError("a model has no varying predictor column to bootstrap")
    values = outcome[target].to_numpy()
    return {
        "target": values,
        "behaviour": oof_squared_errors(source[kept["behaviour"]].to_numpy(), values, seed),
        "knobs": oof_squared_errors(source[kept["knobs"]].to_numpy(), values, seed),
    }


def _r2(errors: np.ndarray, values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """R² per resample (rows is resamples x genomes), from squared errors and the target."""
    return 1.0 - errors[rows].mean(axis=1) / values[rows].var(axis=1)


def bootstrap_gap(
    arrays: Mapping[str, np.ndarray],
    target: str = "final_centres",
    seed: int = 0,
    resamples: int = 1000,
    level: float = 0.95,
    boot_seed: int = 0,
) -> dict:
    """Cross-fit R² of behaviour and knobs and their gap, each with a percentile interval.

    A resample redraws genomes, the same ones for both directions and both models; the R² is the
    mean of the two directions. `point` values are the full-sample ones.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    first, second, _, _ = halves(arrays)
    parts = [
        _direction_errors(first, second, target, seed),
        _direction_errors(second, first, target, seed),
    ]
    genomes = len(first)
    rows = generator(boot_seed).integers(0, genomes, size=(resamples, genomes))
    everyone = np.broadcast_to(np.arange(genomes), (1, genomes))
    drawn, point = {}, {}
    for model in ("behaviour", "knobs"):
        drawn[model] = np.mean([_r2(part[model], part["target"], rows) for part in parts], axis=0)
        point[model] = float(
            np.mean([_r2(part[model], part["target"], everyone)[0] for part in parts])
        )
    drawn["gap"] = drawn["behaviour"] - drawn["knobs"]
    point["gap"] = point["behaviour"] - point["knobs"]
    tail = 100 * (1 - level) / 2
    return {
        name: {
            "point": point[name],
            "low": float(np.percentile(drawn[name], tail)),
            "high": float(np.percentile(drawn[name], 100 - tail)),
        }
        for name in ("behaviour", "knobs", "gap")
    }
