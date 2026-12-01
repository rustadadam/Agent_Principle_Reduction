"""The fresh pools: stale seeds are refused, both pools play one design, and a draw is the game's.

Stand-in play stays off the engine, except one two-phase game that checks the drawn opponents
reach the board.
"""

from dataclasses import replace

import numpy as np
import pytest
from arena.crossplay.dumbbot.constants import DEFAULT_WEIGHTS
from core.run import track_run
from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.performance_stage import PERFORMANCE_FILE, run_dip_performance
from dumbbot_diplomacy.pools import check_fresh, draw_indices, outcome_labels
from dumbbot_diplomacy.simulate import play_game, weights_by_power

CONFIG = DumbBotDiplomacyConfig(phases=4, focal_seats=2, fresh_size=3, fresh_seeds=2)


def stand_in_play(weights, seed, rotation, config):
    """Decisions of ones, then the outcome labels filled with the seed and the pool's size."""
    width = len(outcome_labels(config.phases // 2))
    rounds = config.phases // 2
    return np.concatenate([np.ones(rounds * 6), np.full(width, seed + rotation)]), 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"fresh_seed": 0}, "population's seed"),
        ({"fresh_seed_start": 100}, "Level 1's seeds"),
        ({"fresh_seed_start": 19_999}, "the ladder's seeds"),
    ],
)
def test_a_stale_seed_is_refused(change, message) -> None:
    with pytest.raises(ValueError, match=message):
        check_fresh(replace(CONFIG, **change))


def test_fresh_seeds_clear_of_the_earlier_data_pass() -> None:
    check_fresh(DumbBotDiplomacyConfig())


def run_pool(config, tmp_path, monkeypatch):
    monkeypatch.setenv("PHD_RUNS", str(tmp_path))
    with track_run("middle-school-is-enough", "principle-reduction", config) as run:
        run_dip_performance(config, run, play=stand_in_play)
    return np.load(run.path / PERFORMANCE_FILE)


def test_both_pools_play_the_same_design_and_games(tmp_path, monkeypatch) -> None:
    default = run_pool(CONFIG, tmp_path / "a", monkeypatch)
    drawn = run_pool(replace(CONFIG, opponents="drawn"), tmp_path / "b", monkeypatch)
    assert default["values"].shape == (3, 4, 12 + 4)
    assert np.array_equal(default["design"], drawn["design"])
    assert np.array_equal(default["episodes"], drawn["episodes"])
    assert default["draws"].size == 0
    assert drawn["draws"].shape == (4, 6)


def test_a_games_draw_is_seeded_and_its_own() -> None:
    config = replace(CONFIG, opponents="drawn", population_size=200)
    first = draw_indices(config, 40_000, 3)
    assert np.array_equal(first, draw_indices(config, 40_000, 3))
    assert not np.array_equal(first, draw_indices(config, 40_001, 3))
    assert first.min() >= 0 and first.max() < 200


def test_drawn_opponents_are_seated_and_only_with_the_drawn_pool() -> None:
    shifted = DEFAULT_WEIGHTS._replace(play_alternative=0.7)
    seated = weights_by_power("FRANCE", DEFAULT_WEIGHTS, [shifted] * 6)
    assert seated["FRANCE"] == DEFAULT_WEIGHTS
    assert [power for power, found in seated.items() if found == shifted] == [
        "AUSTRIA", "ENGLAND", "GERMANY", "ITALY", "RUSSIA", "TURKEY",
    ]
    with pytest.raises(ValueError, match="disagree"):
        play_game(DEFAULT_WEIGHTS, "FRANCE", 0, replace(CONFIG, phases=2, opponents="drawn"))
