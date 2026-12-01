"""Tests for episode statistics: mean, SE, drop mask, paired differences."""

import numpy as np
import pytest
from reduction.stats import Measured, apply_mask, keep_mask, paired_difference, summarise

LABELS = ("a", "b", "c")
# Column a: 1..4 (mean 2.5, var 5/3); b: 2,4,6,8 (mean 5, var 20/3); c: constant 5.
EPISODES = np.array([[1.0, 2.0, 5.0], [2.0, 4.0, 5.0], [3.0, 6.0, 5.0], [4.0, 8.0, 5.0]])


def test_summarise_gives_hand_computed_mean_and_se():
    measured = summarise(EPISODES, LABELS)
    assert measured.n == 4
    assert measured.labels == LABELS
    np.testing.assert_allclose(measured.mean, [2.5, 5.0, 5.0])
    np.testing.assert_allclose(measured.se, [np.sqrt(5 / 3) / 2, np.sqrt(20 / 3) / 2, 0.0])


def test_constant_column_is_masked_out():
    measured = summarise(EPISODES, LABELS)
    mask = keep_mask(measured)
    assert mask.tolist() == [True, True, False]
    kept = apply_mask(measured, mask)
    assert kept.labels == ("a", "b")
    assert kept.n == 4
    np.testing.assert_allclose(kept.mean, [2.5, 5.0])
    np.testing.assert_allclose(kept.se, measured.se[:2])


def test_paired_difference_of_constant_offset_has_zero_se():
    other = EPISODES - 2.0
    diff = paired_difference(EPISODES, other, LABELS)
    np.testing.assert_allclose(diff.mean, [2.0, 2.0, 2.0])
    np.testing.assert_allclose(diff.se, [0.0, 0.0, 0.0])
    assert diff.n == 4


def test_paired_difference_pairs_rows_by_episode():
    other = EPISODES[::-1]
    diff = paired_difference(EPISODES, other, LABELS)
    # Column a differences: 1-4, 2-3, 3-2, 4-1 = -3, -1, 1, 3: mean 0, var 20/3.
    np.testing.assert_allclose(diff.mean[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(diff.se[0], np.sqrt(20 / 3) / 2)


def test_fewer_than_two_episodes_raises():
    with pytest.raises(ValueError):
        summarise(EPISODES[:1], LABELS)
    with pytest.raises(ValueError):
        paired_difference(EPISODES[:1], EPISODES[:1], LABELS)


def test_shape_mismatches_raise():
    with pytest.raises(ValueError):
        summarise(EPISODES, ("a", "b"))
    with pytest.raises(ValueError):
        summarise(EPISODES[:, 0], LABELS)
    with pytest.raises(ValueError):
        paired_difference(EPISODES, EPISODES[:3], LABELS)
    measured = summarise(EPISODES, LABELS)
    with pytest.raises(ValueError):
        apply_mask(measured, np.array([True, False]))


def test_inputs_are_not_mutated():
    episodes = EPISODES.copy()
    other = EPISODES.copy() + 1.0
    other_before = other.copy()
    summarise(episodes, LABELS)
    paired_difference(episodes, other, LABELS)
    np.testing.assert_array_equal(episodes, EPISODES)
    np.testing.assert_array_equal(other, other_before)
    assert isinstance(summarise(episodes, LABELS), Measured)
