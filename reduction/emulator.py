"""Design sampling and a small JAX MLP that emulates measured decisions as a function of theta."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import optax
from core.seed import generator
from hcab_jhg.genes import GeneSpec, band_of
from scipy.stats import qmc

MIN_DESIGN_ROWS = 10


@dataclass(frozen=True)
class Emulator:
    """A fitted MLP; `weights` is (W1, b1, W2, b2, W3, b3), outputs standardized by the medoid."""

    weights: tuple[np.ndarray, ...]
    theta_center: np.ndarray
    y_center: np.ndarray
    y_scale: np.ndarray  # the medoid SE
    labels: tuple[str, ...]
    param_names: tuple[str, ...]


def _bands(center: Mapping[str, int], specs: Sequence[GeneSpec]) -> np.ndarray:
    return np.array([band_of(spec, center[spec.name]) for spec in specs], dtype=float)


def _sobol_part(bands: np.ndarray, count: int, seed: int) -> np.ndarray:
    if count == 0:
        return np.empty((0, len(bands)))
    sampler = qmc.Sobol(d=len(bands), scramble=True, seed=seed)
    unit = sampler.random_base2(int(np.ceil(np.log2(count))))[:count]
    return bands[:, 0] + unit * (bands[:, 1] - bands[:, 0])


def _local_part(
    center: Mapping[str, int], specs: Sequence[GeneSpec], bands: np.ndarray, count: int,
    local_sd: float, seed: int,
) -> np.ndarray:
    middle = np.array([center[spec.name] for spec in specs], dtype=float)
    noise = generator(seed).normal(0.0, local_sd, size=(count, len(specs)))
    return np.clip(middle + noise, bands[:, 0], bands[:, 1])


def design(
    center: dict[str, int], specs: Sequence[GeneSpec], n_global: int, n_local: int,
    local_sd: float, seed: int,
) -> np.ndarray:
    """(n, k) integer gene values: the center, a Sobol part in each center band, a Gaussian part."""
    if len(specs) == 0:
        raise ValueError("design needs at least one gene")
    bands = _bands(center, specs)
    middle = np.array([[center[spec.name] for spec in specs]], dtype=float)
    rows = np.vstack([
        middle,
        _sobol_part(bands, n_global, seed),
        _local_part(center, specs, bands, n_local, local_sd, seed),
    ])
    rounded = np.rint(rows).astype(int)
    _, first = np.unique(rounded, axis=0, return_index=True)
    return rounded[np.sort(first)]


def _init_weights(hidden: int, n_in: int, n_out: int, seed: int) -> tuple[jnp.ndarray, ...]:
    """LeCun-normal weights (suited to tanh) and zero biases, seeded from `seed`."""
    keys = jax.random.split(jax.random.PRNGKey(seed), 3)
    sizes = [(n_in, hidden), (hidden, hidden), (hidden, n_out)]
    weights: list[jnp.ndarray] = []
    for key, (fan_in, fan_out) in zip(keys, sizes, strict=True):
        weights.append(jax.random.normal(key, (fan_in, fan_out)) / jnp.sqrt(fan_in))
        weights.append(jnp.zeros(fan_out))
    return tuple(weights)


def forward(weights: Sequence, theta) -> jnp.ndarray:
    """Standardized outputs: two tanh hidden layers, then a linear layer."""
    first, bias1, second, bias2, last, bias3 = weights
    hidden = jnp.tanh(jnp.asarray(theta) @ first + bias1)
    hidden = jnp.tanh(hidden @ second + bias2)
    return hidden @ last + bias3


def _mse(weights: Sequence, theta: jnp.ndarray, target: jnp.ndarray) -> jnp.ndarray:
    return jnp.mean((forward(weights, theta) - target) ** 2)


def _split(n: int, holdout: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    order = generator(seed).permutation(n)
    n_holdout = max(1, int(round(holdout * n)))
    return order[n_holdout:], order[:n_holdout]


def _check_fit_inputs(theta: np.ndarray, y_scale: np.ndarray) -> None:
    if theta.ndim != 2 or theta.shape[1] == 0:
        raise ValueError("theta must be (n, k) with k >= 1")
    if len(theta) < MIN_DESIGN_ROWS:
        raise ValueError(f"need at least {MIN_DESIGN_ROWS} design rows, got {len(theta)}")
    if np.any(y_scale == 0):
        raise ValueError("y_scale has zeros; remove masked coordinates first")


def _train(
    start: tuple, train: tuple, held: tuple, steps: int, learning_rate: float, patience: int
) -> tuple[tuple, int, float, float]:
    """Full-batch adam; returns the lowest-holdout-loss weights and the steps run."""
    optimizer = optax.adam(learning_rate)

    @jax.jit
    def step(weights, state):
        loss, grads = jax.value_and_grad(_mse)(weights, *train)
        updates, state = optimizer.update(grads, state)
        return optax.apply_updates(weights, updates), state, loss

    weights, state = start, optimizer.init(start)
    best, best_loss, best_train, since_best, ran = start, np.inf, np.inf, 0, 0
    for _ in range(steps):
        ran += 1
        weights, state, train_loss = step(weights, state)
        held_loss = float(_mse(weights, *held))
        if held_loss < best_loss:
            best, best_loss, best_train, since_best = weights, held_loss, float(train_loss), 0
        else:
            since_best += 1
            if since_best >= patience:
                break
    return best, ran, best_train, best_loss


def _r2(truth: np.ndarray, guess: np.ndarray) -> np.ndarray:
    """Per-coordinate R²; NaN where the truth is constant."""
    spread = ((truth - truth.mean(axis=0)) ** 2).sum(axis=0)
    miss = ((truth - guess) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(spread > 0, 1.0 - miss / spread, np.nan)


def fit(
    theta: np.ndarray, y: np.ndarray, y_center: np.ndarray, y_scale: np.ndarray, hidden: int,
    steps: int, learning_rate: float, patience: int, holdout: float, seed: int,
    *, theta_center: np.ndarray | None = None, labels: Sequence[str] = (),
    param_names: Sequence[str] = (),
) -> tuple[Emulator, dict]:
    """Fit on a genome-level random holdout split; `theta_center` defaults to the first row."""
    theta, y = np.asarray(theta, dtype=float), np.asarray(y, dtype=float)
    y_center, y_scale = np.asarray(y_center, dtype=float), np.asarray(y_scale, dtype=float)
    _check_fit_inputs(theta, y_scale)
    train_rows, held_rows = _split(len(theta), holdout, seed)
    target = (y - y_center) / y_scale
    start = _init_weights(hidden, theta.shape[1], y.shape[1], seed)
    train = (jnp.asarray(theta[train_rows]), jnp.asarray(target[train_rows]))
    held = (jnp.asarray(theta[held_rows]), jnp.asarray(target[held_rows]))
    best, ran, train_loss, held_loss = _train(start, train, held, steps, learning_rate, patience)
    center = theta[0] if theta_center is None else np.asarray(theta_center, dtype=float)
    emulator = Emulator(
        tuple(np.asarray(weight) for weight in best), center, y_center, y_scale,
        tuple(labels), tuple(param_names),
    )
    held_r2 = _r2(y[held_rows], predict(emulator, theta[held_rows]))
    info = {
        "train_loss": train_loss, "holdout_loss": held_loss, "holdout_r2": held_r2,
        "steps_run": ran, "holdout_rows": np.sort(held_rows),
    }
    return emulator, info


def predict(emulator: Emulator, theta: np.ndarray) -> np.ndarray:
    """(n, d) predictions in decision units."""
    standardized = np.asarray(forward(emulator.weights, np.asarray(theta, dtype=float)))
    return emulator.y_center + emulator.y_scale * standardized


def jacobian(emulator: Emulator, theta: np.ndarray) -> np.ndarray:
    """(d, k) derivative of the decisions with respect to theta at one point, in decision units."""
    point = jnp.asarray(theta, dtype=float)
    slope = jax.jacfwd(lambda value: forward(emulator.weights, value))(point)
    return emulator.y_scale[:, None] * np.asarray(slope)


def hold_parameters(
    emulator: Emulator, held: Sequence[str], values: Mapping[str, float] | None = None
) -> Emulator:
    """The same network with `held` inputs fixed, folded into layer one.

    An input is fixed at its centre value unless `values` gives a theta for it.
    """
    values = dict(values or {})
    unknown = [name for name in [*held, *values] if name not in emulator.param_names]
    if unknown:
        raise ValueError(f"cannot hold {unknown}: not among {list(emulator.param_names)}")
    if not set(values) <= set(held):
        raise ValueError(f"values given for {sorted(set(values) - set(held))}, which are not held")
    fixed = np.array([name in held for name in emulator.param_names])
    pinned = np.array([
        values.get(name, center)
        for name, center in zip(emulator.param_names, emulator.theta_center, strict=True)
    ])
    first, bias, *rest = emulator.weights
    folded = np.asarray(bias) + pinned[fixed] @ np.asarray(first)[fixed]
    names = tuple(name for name, drop in zip(emulator.param_names, fixed, strict=True) if not drop)
    return replace(
        emulator,
        weights=(np.asarray(first)[~fixed], folded, *rest),
        theta_center=emulator.theta_center[~fixed],
        param_names=names,
    )
