"""The shared vocabulary pairs the two games' columns exactly as Adam decided (take with hurt)."""

import pandas as pd
import pytest
from cross_game.distance import principle_distance
from cross_game.vocabulary import SHARED_FEATURES, project_footprint


def test_jhg_projection_pairs_take_and_last_attacker_take():
    footprint = pd.DataFrame(
        {"take": [0.25], "take_from_last_attackers": [0.5], "give": [0.9]}, index=["g1"]
    )
    projected = project_footprint("jhg", footprint)
    assert list(projected.columns) == list(SHARED_FEATURES)
    assert projected.loc["g1", "take_hurt"] == 0.25
    assert projected.loc["g1", "retaliation"] == 0.5


def test_diplomacy_projection_pairs_hurt_and_retaliation():
    footprint = pd.DataFrame(
        {"hurt_share": [0.75], "retaliation": [0.125], "keep_share": [0.3]}, index=["g1"]
    )
    projected = project_footprint("diplomacy", footprint)
    assert projected.loc["g1", "take_hurt"] == 0.75
    assert projected.loc["g1", "retaliation"] == 0.125


def test_missing_feature_raises_and_input_is_untouched():
    footprint = pd.DataFrame({"take": [0.25]})
    with pytest.raises(KeyError):
        project_footprint("jhg", footprint)
    assert list(footprint.columns) == ["take"]
    with pytest.raises(KeyError):
        project_footprint("public_goods", footprint)


def test_projection_feeds_principle_distance():
    footprint = pd.DataFrame(
        {"take": [0.0, 3.0], "take_from_last_attackers": [0.0, 4.0]}, index=["a", "b"]
    )
    projected = project_footprint("jhg", footprint)
    scale = pd.Series(1.0, index=list(SHARED_FEATURES))
    assert principle_distance(projected, scale).loc["a", "b"] == 5.0
