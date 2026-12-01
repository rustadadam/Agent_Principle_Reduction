"""Flip values for switch and banded genes, and the flip-effect summary."""

import numpy as np
from hcab_jhg.genes import by_name
from reduction.flips import flip_effect, flip_values, summarise_flip

LABELS = ("a", "b", "c", "d", "e", "f", "g")
# Per-episode flipped - center, built as mean + [-1, -1, 1, 1] * spread: se = spread / sqrt(3),
# so z = sqrt(3) * mean / spread. Column c is exactly constant, so its se is 0.
DIFFS = np.array(
    [
        [2 - 1, -3 - 1, 0, 1 - 1, 0 - 1, 3 - 2, 5 - 1],
        [2 - 1, -3 - 1, 0, 1 - 1, 0 - 1, 3 - 2, 5 - 1],
        [2 + 1, -3 + 1, 0, 1 + 1, 0 + 1, 3 + 2, 5 + 1],
        [2 + 1, -3 + 1, 0, 1 + 1, 0 + 1, 3 + 2, 5 + 1],
    ],
    dtype=float,
)
# z^2 by column: a 12, b 27, c (dropped), d 3, e 0, f 6.75, g 75.
EXPECTED_RMS_Z = np.sqrt((12 + 27 + 3 + 0 + 6.75 + 75) / 6)


def test_switch_below_threshold_flips_to_75():
    assert flip_values(by_name("safetyFirst"), 30) == [75]
    assert flip_values(by_name("safetyFirst"), 49) == [75]


def test_switch_at_or_above_threshold_flips_to_25():
    assert flip_values(by_name("safetyFirst"), 60) == [25]
    assert flip_values(by_name("safetyFirst"), 50) == [25]


def test_banded_gene_gives_the_midpoint_of_every_other_band():
    # Bands {0}, [1, 4], [5, 79], [80, 100]; 42 sits in [5, 79]. [1, 4] has midpoint 2.5 -> 2.
    assert flip_values(by_name("coalitionTarget"), 42) == [0, 2, 90]
    assert flip_values(by_name("coalitionTarget"), 0) == [2, 42, 90]








def test_flip_effect_is_flipped_minus_center_paired_by_episode():
    center = np.zeros((4, 7))
    effect = flip_effect(center, DIFFS, LABELS)
    assert effect.n == 4
    assert effect.labels == LABELS
    np.testing.assert_allclose(effect.mean, DIFFS.mean(axis=0))
    assert effect.se[2] == 0.0
    np.testing.assert_allclose(effect.se[0], 1 / np.sqrt(3))


def test_summarise_flip_gives_hand_computed_rms_z_and_top_order():
    summary = summarise_flip(flip_effect(np.zeros((4, 7)), DIFFS, LABELS))
    np.testing.assert_allclose(summary["rms_z"], EXPECTED_RMS_Z)
    # |z|: g 5*sqrt(3), b 3*sqrt(3), a 2*sqrt(3), f 1.5*sqrt(3), d sqrt(3); e is 0.
    assert summary["top"] == ["g", "b", "a", "f", "d"]




