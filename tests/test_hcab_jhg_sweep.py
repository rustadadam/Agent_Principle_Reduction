"""The two numbers the gene sweep reports, worked by hand."""

import numpy as np
import pytest
from hcab_jhg.sweep import emulator_agreement, move_summary

LABELS = ("a", "b", "c")


def test_move_summary_in_noise_units() -> None:
    # Per-episode differences: a = [1, 3, 1, 3] (mean 2, SE sqrt(4/3)/2), b = 2 every time, c = 0.
    center = np.zeros((4, 3))
    moved = np.array([[1, 2, 0], [3, 2, 0], [1, 2, 0], [3, 2, 0]], dtype=float)
    summary = move_summary(center, moved, LABELS, level1_se=np.array([2.0, 4.0, 1.0]))
    np.testing.assert_allclose(summary["delta"], [2.0, 2.0, 0.0])
    np.testing.assert_allclose(summary["paired_se"][0], np.sqrt(4 / 3) / 2)
    # a is 2 / 0.57735 = 3.46 SE away; b moves with no spread (infinite z); c did not move.
    assert summary["n_beyond_2se"] == 2
    np.testing.assert_allclose(summary["distance"], np.sqrt((2 / 2) ** 2 + (2 / 4) ** 2))
    np.testing.assert_allclose(summary["noise_distance"], np.sqrt((np.sqrt(4 / 3) / 2 / 2) ** 2))


def test_emulator_agreement_in_level1_se_units() -> None:
    agreement = emulator_agreement(
        real_delta=np.array([2.0, 0.0]),
        emulator_delta=np.array([1.0, 1.0]),
        se=np.array([1.0, 1.0]),
    )
    np.testing.assert_allclose(agreement["cosine"], 1 / np.sqrt(2))
    np.testing.assert_allclose(agreement["size_ratio"], np.sqrt(2) / 2)
    np.testing.assert_allclose(agreement["residual_distance"], np.sqrt(2))


def test_emulator_agreement_has_no_cosine_when_real_hcab_did_not_move() -> None:
    agreement = emulator_agreement(np.zeros(2), np.array([1.0, 0.0]), np.ones(2))
    assert agreement["cosine"] is None and agreement["size_ratio"] is None


def test_paired_arrays_must_match() -> None:
    with pytest.raises(ValueError):
        move_summary(np.zeros((4, 3)), np.zeros((5, 3)), LABELS, np.ones(3))
