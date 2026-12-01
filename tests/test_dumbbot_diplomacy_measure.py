"""`measure`'s watch only logs: outputs and their order are the same with it on or off."""

from __future__ import annotations

import time

import numpy as np
import pytest
from arena.crossplay.dumbbot.constants import DEFAULT_WEIGHTS
from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.measure import Watch, measure

CONFIG = DumbBotDiplomacyConfig(phases=4)
GENOMES = [DEFAULT_WEIGHTS._replace(spring_strength_weight=float(index)) for index in range(3)]
EPISODES = [(5, 0), (5, 1), (6, 0), (6, 1)]


def stand_in_play(weights, seed, rotation, config):
    """A vector that names its genome, seed and rotation, so any reordering shows."""
    return np.array([weights.spring_strength_weight, seed, rotation]), int(rotation)


@pytest.mark.parametrize("workers", [1, 2])
def test_watching_changes_neither_outputs_nor_order(workers: int) -> None:
    lines: list[str] = []
    watch = Watch(lines.append, every=5, timeout_s=0.0001, describe=lambda seed, seat: "extra")
    plain = measure(GENOMES, EPISODES, CONFIG, workers, stand_in_play)
    watched = measure(GENOMES, EPISODES, CONFIG, workers, stand_in_play, watch)
    np.testing.assert_array_equal(plain.values, watched.values)
    np.testing.assert_array_equal(plain.padded, watched.padded)
    assert watched.values[2, 3].tolist() == [2.0, 6, 1]
    assert watched.seconds.shape == (len(GENOMES), len(EPISODES))
    assert (watched.seconds >= 0).all()
    assert any("12/12 games done" in line for line in lines)
    slow = [line for line in lines if line.startswith("slow game")]
    assert len(slow) == 10
    assert all("genome_index=" in line and "extra" in line for line in slow)


def sleepy_play(weights, seed, rotation, config):
    time.sleep(2.5 if (seed, rotation) == (6, 1) else 0)
    return stand_in_play(weights, seed, rotation, config)


def test_a_game_running_past_the_timeout_is_logged_once_and_kept() -> None:
    lines: list[str] = []
    watch = Watch(lines.append, timeout_s=1.0)
    played = measure(GENOMES[:1], EPISODES, CONFIG, 2, sleepy_play, watch)
    stalled = [line for line in lines if line.startswith("game still running")]
    assert len(stalled) == 1 and "seed=6 rotation=1" in stalled[0]
    assert played.values.shape == (1, len(EPISODES), 3)
