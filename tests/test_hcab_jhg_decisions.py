"""Decision features checked by hand on a 3-seat, 2-round game with budget 10."""

import numpy as np
import pytest
from hcab_jhg.decisions import FEATURES, coordinate_labels, decision_rows

BUDGET = 10.0


def _game() -> tuple[np.ndarray, np.ndarray]:
    """Round 0: seat 0 keeps 6, gives 4 to seat 1; seat 1 gives 3 to seat 0; seat 2 takes 4 from 0.

    Round 1: seat 0 keeps 3, gives 4 to seat 1 and takes 3 from seat 2.
    """
    round_zero = np.array([[6.0, 4.0, 0.0], [3.0, 7.0, 0.0], [-4.0, 0.0, 6.0]])
    round_one = np.array([[3.0, 4.0, -3.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
    scores = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 4.0], [2.0, 4.0, 6.0]])
    return np.stack([round_zero, round_one]), scores


def _row(rows: np.ndarray, round_index: int, feature: str) -> float:
    return float(rows[round_index, FEATURES.index(feature)])


def test_features_and_labels() -> None:
    assert len(FEATURES) == 8
    assert FEATURES[0] == "give" and FEATURES[-1] == "relative_popularity"
    labels = coordinate_labels(2)
    assert len(labels) == 16
    assert labels[0] == "r00.give"
    assert labels[8] == "r01.give"
    assert labels[-1] == "r01.relative_popularity"


def test_round_one_features_by_hand() -> None:
    as_if, scores = _game()
    rows = decision_rows(as_if, scores, seat=0, budget=BUDGET)
    assert rows.shape == (2, 8)
    assert _row(rows, 1, "give") == pytest.approx(0.4)
    assert _row(rows, 1, "take") == pytest.approx(0.3)
    # Seat 1 gave to seat 0 last round; seat 0's own keep (diagonal) must not count as a gift.
    assert _row(rows, 1, "give_to_last_givers") == pytest.approx(0.4)
    # Seat 0 gave to seat 1 last round, and gives 4 to it again.
    assert _row(rows, 1, "give_to_last_partners") == pytest.approx(0.4)
    assert _row(rows, 1, "take_from_last_attackers") == pytest.approx(0.3)
    assert _row(rows, 1, "take_from_richer") == pytest.approx(0.3)
    assert _row(rows, 1, "give_concentration") == pytest.approx(0.16)
    # scores[2] = [2, 4, 6], mean 4, seat 0 holds 2.
    assert _row(rows, 1, "relative_popularity") == pytest.approx(-0.5)


def test_round_zero_lags_are_zero_and_own_features_are_not() -> None:
    as_if, scores = _game()
    rows = decision_rows(as_if, scores, seat=0, budget=BUDGET)
    for feature in ("give_to_last_givers", "give_to_last_partners", "take_from_last_attackers"):
        assert _row(rows, 0, feature) == 0.0
    assert _row(rows, 0, "give") == pytest.approx(0.4)
    assert _row(rows, 0, "take") == 0.0
    assert _row(rows, 0, "give_concentration") == pytest.approx(0.16)
    # scores[1] = [2, 2, 4], mean 8/3.
    assert _row(rows, 0, "relative_popularity") == pytest.approx(2.0 / (8.0 / 3.0) - 1.0)


def test_partners_follow_the_previous_row_not_the_previous_column() -> None:
    as_if, scores = _game()
    as_if = as_if.copy()
    as_if[0, 0] = [6.0, 0.0, 4.0]  # seat 0 last gave to seat 2, not seat 1
    as_if[1, 0] = [2.0, 4.0, 4.0]  # now gives to both
    rows = decision_rows(as_if, scores, seat=0, budget=BUDGET)
    assert _row(rows, 1, "give_to_last_partners") == pytest.approx(0.4)
    assert _row(rows, 1, "give_to_last_givers") == pytest.approx(0.4)
    assert _row(rows, 1, "give") == pytest.approx(0.8)


def test_equal_popularity_is_not_richer() -> None:
    as_if, scores = _game()
    as_if = as_if.copy()
    as_if[1, 0] = [3.0, -3.0, 4.0]  # takes 3 from seat 1, whose popularity ties seat 0's
    rows = decision_rows(as_if, scores, seat=0, budget=BUDGET)
    assert _row(rows, 1, "take") == pytest.approx(0.3)
    assert _row(rows, 1, "take_from_richer") == 0.0


def test_all_keep_is_zero_except_popularity() -> None:
    as_if = np.stack([np.eye(3) * BUDGET] * 2)
    scores = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    rows = decision_rows(as_if, scores, seat=1, budget=BUDGET)
    popularity = FEATURES.index("relative_popularity")
    assert np.all(np.delete(rows, popularity, axis=1) == 0.0)
    assert rows[0, popularity] == pytest.approx(0.0)
    assert rows[1, popularity] == pytest.approx(2.0 / 2.0 - 1.0)


def test_bad_inputs_raise() -> None:
    as_if, scores = _game()
    with pytest.raises(ValueError):
        decision_rows(as_if, scores, seat=0, budget=0.0)
    with pytest.raises(ValueError):
        decision_rows(as_if[0], scores, seat=0, budget=BUDGET)
    with pytest.raises(ValueError):
        decision_rows(as_if, scores[:-1], seat=0, budget=BUDGET)
    with pytest.raises(ValueError):
        decision_rows(as_if, scores, seat=3, budget=BUDGET)
    bad_scores = scores.copy()
    bad_scores[2] = 0.0
    with pytest.raises(ValueError):
        decision_rows(as_if, bad_scores, seat=0, budget=BUDGET)
