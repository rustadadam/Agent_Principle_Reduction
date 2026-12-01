"""The ladder stage on stand-in play: refuses an empty order, holds knobs in the given order."""

from dataclasses import replace

import numpy as np
import pytest
from core.metrics import eval_file, read_jsonl
from core.run import track_run
from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.fidelity_stage import FIDELITY_FILE, run_dip_fidelity
from dumbbot_diplomacy.knobs import knob_names
from dumbbot_diplomacy.level1_stage import LEVEL1_FILE
from dumbbot_diplomacy.measure import coordinate_labels

CONFIG = DumbBotDiplomacyConfig(
    phases=4, focal_seats=2, population_size=4, ladder_seeds=2, workers=1,
)
# The stand-in play reads only the fall attack weight, so that knob is the one that matters.
LOADED = "dumbbot_fall_attack_weight"
ORDER = tuple([name for name in knob_names() if name != LOADED] + [LOADED])


def attack_play(weights, seed, rotation, config):
    """Common noise per game, plus the log of the fall attack weight in every coordinate."""
    noise = np.random.default_rng(seed * 10 + rotation).normal(0, 0.1, size=12)
    return noise + np.log(weights.fall_proximity_attack_weight), 0


@pytest.fixture()
def level1_run(tmp_path):
    labels = np.array(coordinate_labels(CONFIG.phases // 2))
    np.savez(tmp_path / LEVEL1_FILE, labels=labels, mask=np.ones(len(labels), dtype=bool))
    return tmp_path


def test_an_empty_ladder_order_raises(level1_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PHD_RUNS", str(tmp_path))
    config = replace(CONFIG, level1_run=str(level1_run), ladder_order=())
    with (
        track_run("middle-school-is-enough", "principle-reduction", config) as run,
        pytest.raises(ValueError, match="ladder_order is empty"),
    ):
        run_dip_fidelity(config, run, play=attack_play)


def test_holding_the_unloaded_knobs_first_keeps_fidelity_until_the_loaded_one(
    level1_run, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PHD_RUNS", str(tmp_path / "runs"))
    config = replace(CONFIG, level1_run=str(level1_run), ladder_order=ORDER)
    with track_run("middle-school-is-enough", "principle-reduction", config) as run:
        run_dip_fidelity(config, run, play=attack_play)
    saved = np.load(run.path / FIDELITY_FILE)
    assert saved["fraction_within"].shape == (4, 11)
    assert saved["fraction_within"][:, :10].tolist() == np.ones((4, 10)).tolist()
    assert saved["fraction_within"][:, 10].tolist() == [0.0] * 4
    entries = read_jsonl(run.path / eval_file("fidelity"))
    (reduced,) = [entry for entry in entries if entry["kind"] == "reduced_model"]
    assert (reduced["step"], reduced["n_free"]) == (9, 1)
