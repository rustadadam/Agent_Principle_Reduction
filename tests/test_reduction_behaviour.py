import numpy as np
import pytest
from reduction.behaviour import cv_r2, drop_one_loss, final_value, group_r2, phase_summary


def _round_labels(feature: str) -> list[str]:
    return [f"r{round_index:02d}.{feature}" for round_index in range(20)]


def test_phase_summary_means_each_phase():
    # Round-t value is t: early mean(0..6)=3, mid mean(7..13)=10, late mean(14..19)=16.5.
    targets = np.arange(20, dtype=float)[None, :]
    summary, names = phase_summary(targets, _round_labels("give"), ["give"])
    assert names == ["give.early", "give.mid", "give.late"]
    np.testing.assert_allclose(summary[0], [3.0, 10.0, 16.5])


def test_phase_summary_uses_only_kept_columns():
    labels = [label for label in _round_labels("give") if label != "r00.give"]
    targets = np.arange(1, 20, dtype=float)[None, :]
    summary, _ = phase_summary(targets, labels, ["give"])
    np.testing.assert_allclose(summary[0, 0], 3.5)


def test_phase_summary_feature_without_columns_raises():
    with pytest.raises(ValueError):
        phase_summary(np.zeros((1, 20)), _round_labels("give"), ["give", "take"])


def test_final_value_reads_last_round_and_raises_when_missing():
    labels = _round_labels("relative_popularity")
    targets = np.arange(40, dtype=float).reshape(2, 20)
    np.testing.assert_allclose(final_value(targets, labels), [19.0, 39.0])
    with pytest.raises(ValueError):
        final_value(targets, _round_labels("give"))


def test_cv_r2_recovers_linear_signal_and_rejects_noise():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(500, 3))
    assert cv_r2(features, 2 * features[:, 0], "ridge") > 0.999
    assert cv_r2(features, rng.normal(size=500), "ridge") < 0.1


def test_cv_r2_constant_target_raises():
    with pytest.raises(ValueError):
        cv_r2(np.zeros((20, 2)), np.ones(20), "ridge")


def test_cv_r2_unknown_model_raises():
    with pytest.raises(ValueError):
        cv_r2(np.zeros((20, 2)), np.arange(20.0), "forest")


def test_drop_one_loss_attributes_signal_to_its_column():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(500, 2))
    loss = drop_one_loss(features, features[:, 0], ["signal", "noise"], "ridge")
    assert loss["signal"] > 0.5
    assert loss["noise"] < 0.02


def test_group_r2_matches_whole_feature_names_not_prefixes():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(300, 2))
    names = ["give_to_last_givers.early", "give.early"]
    groups = {"give": ["give"], "reciprocity": ["give_to_last_givers"]}
    scores = group_r2(features, features[:, 1], names, groups, "ridge")
    assert scores["give"] > 0.99
    assert scores["reciprocity"] < 0.1
