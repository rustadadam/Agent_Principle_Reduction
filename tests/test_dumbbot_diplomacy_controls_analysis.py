"""The footprint's natural-unit rank, the control placement, and the controls' games, by hand."""

import numpy as np
import pytest
from core.run import track_run
from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.controls import CONTROLS
from dumbbot_diplomacy.controls_analysis import noise_distance, placement_table
from dumbbot_diplomacy.controls_stage import CONTROLS_FILE, game_count, run_dip_controls
from dumbbot_diplomacy.footprint_analysis import footprint_table, natural_level1, rank_table
from dumbbot_diplomacy.knobs import knob_names
from dumbbot_diplomacy.measure import coordinate_labels
from dumbbot_diplomacy.pools import fresh_episodes, outcome_labels


def test_a_control_is_placed_by_its_distance_against_the_pairwise_distances() -> None:
    # Real agents at (0,0), (3,0), (0,4): pairs 3, 4, 5; nearest-other distances 3, 3, 4.
    population = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
    controls = {"inside": np.array([3.0, 4.0]), "far": np.array([6.0, 8.0])}
    table = placement_table(controls, population).set_index("control")
    # From (3,4): 5, 4, 3. Nearest 3 is 3/4 of the largest neighbour distance; median 4 has 2 of 3
    # pairs at or below it.
    assert table.loc["inside", "nearest"] == pytest.approx(3.0)
    assert table.loc["inside", "nearest_over_max_neighbour"] == pytest.approx(0.75)
    assert table.loc["inside", "median_share"] == pytest.approx(2 / 3)
    # From (6,8): 10, sqrt(73), sqrt(52); nearest sqrt(52) is beyond every real neighbour distance.
    assert table.loc["far", "median"] == pytest.approx(np.sqrt(73))
    assert table.loc["far", "nearest_over_max_neighbour"] == pytest.approx(np.sqrt(52) / 4)
    assert table.loc["far", "neighbour_max"] == pytest.approx(4.0)


def test_noise_distance_is_the_root_of_twice_the_summed_squared_se_ratios() -> None:
    # Two coordinates whose genome-mean SE is 0.5 each, over Level 1 SE 1: sqrt(2 * (0.25 + 0.25)).
    games = np.stack([np.array([[0.0, 0.0], [1.0, 1.0]])] * 5)  # 5 genomes, 2 games, 2 coordinates
    arrays = {"labels": np.array(["a", "b"]), "values": games}
    level1 = {"labels": np.array(["a", "b"]), "mask": np.array([True, True]),
              "center_se": np.ones(2)}
    assert noise_distance(arrays, level1) == pytest.approx(1.0)


def level1_arrays(first_se: float = 1.0) -> dict:
    """Two kept coordinates: knob 0 moves the first steadily, knob 1 moves the second noisily."""
    knobs = knob_names()
    jac_a, jac_b = np.zeros((2, len(knobs))), np.zeros((2, len(knobs)))
    jac_a[0, 0] = jac_b[0, 0] = 3.0
    jac_a[1, 1], jac_b[1, 1] = 5.0, -1.0
    return {
        "steps": np.array([0.05]), "knobs": np.array(knobs),
        "labels": np.array(["r00.hurt_share", "r00.keep_share"]),
        "mask": np.array([True, True]), "center_se": np.array([first_se, 1.0]),
        "jac_theta_b0_s0.05": jac_a, "jac_theta_b1_s0.05": jac_b,
    }


def test_the_footprint_rank_is_taken_in_natural_units_against_the_noise_floor() -> None:
    # Population SD: knob 0 is 2 (values 0, 2, 4), every other knob 1 (values 0, 1, 2).
    genomes = np.tile(np.array([[0.0], [1.0], [2.0]]), (1, len(knob_names())))
    genomes[:, 0] *= 2
    natural = natural_level1({"arrays": level1_arrays()}, genomes)
    ranks = rank_table(natural)
    # Natural J: coordinate 0 moves 3 * 2 = 6 per SD, so eigenvalue 36 with no noise; coordinate 1
    # moves 2 per SD (eigenvalue 4) with half-gap 3 (floor 9), so it is noise.
    assert ranks["eigenvalue"].iloc[:2].tolist() == pytest.approx([36.0, 4.0])
    assert ranks["above_floor"].iloc[:3].tolist() == [True, False, False]
    table = footprint_table(natural)
    assert set(table["rank"]) == {1}
    assert table.set_index("feature").loc["hurt_share", "energy"] == pytest.approx(1.0)


def stand_in(name: str):
    """A control that plays one fixed decision vector and its own final centres."""
    value = list(CONTROLS).index(name) + 1.0

    def play(weights, seed, rotation, config):
        rounds = config.phases // 2
        return np.full(len(coordinate_labels(rounds)) + len(outcome_labels(rounds)), value), 0, 0

    return play


def test_each_control_plays_the_pool_games_against_default_opponents(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PHD_RUNS", str(tmp_path))
    config = DumbBotDiplomacyConfig(phases=4, focal_seats=2, fresh_seeds=2)
    with track_run("middle-school-is-enough", "principle-reduction", config) as run:
        run_dip_controls(config, run, plays=stand_in)
    saved = np.load(run.path / CONTROLS_FILE)
    assert saved["episodes"].tolist() == [list(game) for game in fresh_episodes(config)]
    assert saved["controls"].tolist() == list(CONTROLS)
    assert saved["values"].shape[:2] == (len(CONTROLS), 4)
    assert game_count(config) == len(CONTROLS) * 4
    assert saved["values"][1].mean() == 2.0


def test_style_substance_puts_both_axes_on_the_pool_se_base() -> None:
    from dumbbot_diplomacy.footprint_analysis import Natural
    from dumbbot_diplomacy.style_substance import style_substance_table

    knobs = knob_names()
    jac = np.zeros((2, len(knobs)))
    jac[:, 0] = [3.0, 4.0]
    natural = Natural(knobs, np.full(len(knobs), 0.5), ["r00.hurt_share", "r00.keep_share"],
                      np.ones(2), jac, (jac, jac))
    design = np.random.default_rng(0).normal(size=(30, len(knobs)))
    # Each genome's two games differ by 1 in each behaviour coordinate (genome-mean SE 0.5), and
    # sit at -1 and +1 around 2 * theta_0 + 1 in final centres (SE 1, slope 2, one SD moves it 1).
    base = np.random.default_rng(1).normal(size=(30, 1))
    behaviour = np.stack([base, base + 1], axis=1)
    mean = 2 * design[:, 0] + 1
    outcome = np.stack([mean - 1, mean + 1], axis=1)[:, :, None]
    values = np.concatenate([behaviour, behaviour, outcome], axis=2)
    labels = np.array(["r00.hurt_share", "r00.keep_share", "final_centres"])
    row = style_substance_table(
        natural, {"design": design, "labels": labels, "values": values}
    ).iloc[0]
    # Natural effects per SD are 3 and 4 over SE 0.5: 6 and 8, a norm of 10, an RMS of 10 / sqrt(2).
    assert row["behaviour_norm"] == pytest.approx(10.0)
    assert row["behaviour_rms"] == pytest.approx(10 / np.sqrt(2))
    assert row["performance_move"] == pytest.approx(1.0)
    assert row["performance_centres"] == pytest.approx(1.0)
    assert row["slope_se"] == pytest.approx(0.0, abs=1e-9)
