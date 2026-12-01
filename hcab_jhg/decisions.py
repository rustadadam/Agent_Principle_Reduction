"""The per-round decision vector: what the focal seat does and whom it targets, as budget shares."""

import numpy as np

FEATURES: tuple[str, ...] = (
    "give",
    "take",
    "give_to_last_givers",
    "give_to_last_partners",
    "take_from_last_attackers",
    "take_from_richer",
    "give_concentration",
    "relative_popularity",
)


def coordinate_labels(rounds: int) -> list[str]:
    """`r{t:02d}.{feature}` for every round and feature, round-major."""
    return [
        f"r{round_index:02d}.{feature}"
        for round_index in range(rounds)
        for feature in FEATURES
    ]


def _check_inputs(as_if: np.ndarray, scores: np.ndarray, seat: int, budget: float) -> None:
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}")
    if as_if.ndim != 3 or as_if.shape[1] != as_if.shape[2]:
        raise ValueError(f"as_if must be (rounds, seats, seats), got shape {as_if.shape}")
    rounds, seats = as_if.shape[0], as_if.shape[1]
    if scores.shape != (rounds + 1, seats):
        raise ValueError(f"scores must be {(rounds + 1, seats)}, got {scores.shape}")
    if not 0 <= seat < seats:
        raise ValueError(f"seat {seat} is outside 0..{seats - 1}")
    if np.any(scores[1:].mean(axis=1) <= 0):
        raise ValueError("mean popularity must be positive in every round")


def decision_rows(as_if: np.ndarray, scores: np.ndarray, seat: int, budget: float) -> np.ndarray:
    """(rounds, 8) features for `seat`, columns in `FEATURES` order, all shares of `budget`.

    `as_if[t, i, j]` is what actor i gave (positive) or took (negative) from j in round t; the
    diagonal is keep. Sums over j exclude the focal seat itself: its diagonal is keep, not a gift.
    """
    as_if = np.asarray(as_if, dtype=float)
    scores = np.asarray(scores, dtype=float)
    _check_inputs(as_if, scores, seat, budget)
    rounds, seats = as_if.shape[0], as_if.shape[1]
    others = np.arange(seats) != seat

    action = as_if[:, seat, :] / budget
    gives = np.maximum(action, 0.0) * others
    takes = np.maximum(-action, 0.0) * others

    # Lagged masks are indexed by the round that reads them; round 0 has no past, so all False.
    gave_to_me = np.zeros((rounds, seats), dtype=bool)
    i_gave_to = np.zeros((rounds, seats), dtype=bool)
    took_from_me = np.zeros((rounds, seats), dtype=bool)
    gave_to_me[1:] = as_if[:-1, :, seat] > 0
    i_gave_to[1:] = as_if[:-1, seat, :] > 0
    took_from_me[1:] = as_if[:-1, :, seat] < 0
    gave_to_me &= others
    i_gave_to &= others
    took_from_me &= others

    popularity = scores[:-1]
    richer = popularity > popularity[:, [seat]]
    outcome = scores[1:]
    relative = outcome[:, seat] / outcome.mean(axis=1) - 1.0

    return np.column_stack(
        [
            gives.sum(axis=1),
            takes.sum(axis=1),
            (gives * gave_to_me).sum(axis=1),
            (gives * i_gave_to).sum(axis=1),
            (takes * took_from_me).sum(axis=1),
            (takes * richer).sum(axis=1),
            (gives**2).sum(axis=1),
            relative,
        ]
    )
