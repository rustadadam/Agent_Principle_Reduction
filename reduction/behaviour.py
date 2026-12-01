"""Behaviour summaries per phase and cross-validated R² of performance on them."""

from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PHASES: dict[str, range] = {"early": range(0, 7), "mid": range(7, 14), "late": range(14, 20)}


def phase_summary(
    targets: np.ndarray,
    labels: Sequence[str],
    features: Sequence[str],
    phases: Mapping[str, range] = PHASES,
) -> tuple[np.ndarray, list[str]]:
    """Mean of each feature's kept `r{t:02d}.{feature}` columns per phase, named `feature.phase`."""
    index = {label: position for position, label in enumerate(labels)}
    columns: list[np.ndarray] = []
    names: list[str] = []
    for feature in features:
        before = len(names)
        for phase, rounds in phases.items():
            kept = [index[f"r{t:02d}.{feature}"] for t in rounds if f"r{t:02d}.{feature}" in index]
            if kept:
                columns.append(targets[:, kept].mean(axis=1))
                names.append(f"{feature}.{phase}")
        if len(names) == before:
            raise ValueError(f"no kept column for feature {feature!r}")
    return np.column_stack(columns), names


def final_value(
    targets: np.ndarray,
    labels: Sequence[str],
    feature: str = "relative_popularity",
    round_index: int = 19,
) -> np.ndarray:
    """The column `r{round_index:02d}.{feature}` of `targets`."""
    label = f"r{round_index:02d}.{feature}"
    if label not in labels:
        raise ValueError(f"label {label!r} is not among the kept coordinates")
    return np.asarray(targets)[:, list(labels).index(label)]


def _make_model(model: str, components: int | None = None):
    if model == "ridge":
        base = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    elif model == "boosted":
        base = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
    else:
        raise ValueError(f"model must be 'ridge' or 'boosted', got {model!r}")
    if components is None:
        return base
    return make_pipeline(PCA(n_components=components, svd_solver="full"), base)


def cv_r2(
    features: np.ndarray,
    target: np.ndarray,
    model: str,
    seed: int = 0,
    components: int | None = None,
) -> float:
    """5-fold cross-validated R² = 1 - mean squared CV error / target variance.

    `seed` shuffles the folds; 0 is the registered split. With `components`, the features are
    first reduced to that many principal components, fitted on each training fold only.
    """
    target = np.asarray(target, dtype=float)
    variance = target.var()
    if variance == 0:
        raise ValueError("target is constant; R² is undefined")
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    predicted = cross_val_predict(_make_model(model, components), features, target, cv=folds)
    return float(1.0 - np.mean((target - predicted) ** 2) / variance)


def group_r2(
    features: np.ndarray,
    target: np.ndarray,
    names: Sequence[str],
    groups: Mapping[str, Sequence[str]],
    model: str,
    seed: int = 0,
) -> dict[str, float]:
    """R² per group using only columns named `{feature}.{phase}` for the group's features."""
    scores: dict[str, float] = {}
    for group, members in groups.items():
        keep = [
            position
            for position, name in enumerate(names)
            if name.rsplit(".", 1)[0] in set(members)
        ]
        if not keep:
            raise ValueError(f"group {group!r} matches no column")
        scores[group] = cv_r2(features[:, keep], target, model, seed)
    return scores


def drop_one_loss(
    features: np.ndarray,
    target: np.ndarray,
    column_names: Sequence[str],
    model: str,
) -> dict[str, float]:
    """Full R² minus the R² without each column."""
    if features.shape[1] < 2:
        raise ValueError("drop-one needs at least two columns")
    full = cv_r2(features, target, model)
    return {
        name: full - cv_r2(np.delete(features, position, axis=1), target, model)
        for position, name in enumerate(column_names)
    }
