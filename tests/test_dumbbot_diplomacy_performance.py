"""The behaviour-to-performance comparison: the genome row by hand, and the two leak guards."""

import numpy as np
import pytest
from dumbbot_diplomacy import performance
from dumbbot_diplomacy.behaviour import FEATURES
from dumbbot_diplomacy.knobs import KNOBS
from dumbbot_diplomacy.performance import (
    crossfit,
    frame,
    predictors,
    primary,
    seed_halves,
)
from dumbbot_diplomacy.performance_bootstrap import bootstrap_gap, oof_squared_errors
from dumbbot_diplomacy.pools import outcome_labels
from dumbbot_diplomacy.reliability import mean_reliability, single_seed_reliability
from reduction.behaviour import cv_r2

ROUNDS = 3
LABELS = [f"r{t:02d}.{name}" for t in range(ROUNDS) for name in FEATURES] + outcome_labels(ROUNDS)
OUTCOMES = [LABELS.index(name) for name in ("final_centres", "centre_share")]


def arrays(genomes: int, games: int) -> dict[str, np.ndarray]:
    return {
        "design": np.zeros((genomes, len(KNOBS))),
        "episodes": np.array([[seed, seat] for seed in range(games // 2 + 1) for seat in range(2)])[
            :games
        ],
        "labels": np.array(LABELS),
        "values": np.zeros((genomes, games, len(LABELS))),
        "padded": np.zeros((genomes, games), dtype=int),
    }


def test_a_genome_row_is_the_mean_of_its_games_with_n_and_padding_recorded() -> None:
    data = arrays(2, 2)
    column = {name: LABELS.index(name) for name in LABELS}
    # Genome 0: hurt_share 0.2 / 0.4 in round 0 (early), 1.0 / 3.0 in round 2 (late).
    data["values"][0, :, column["r00.hurt_share"]] = [0.2, 0.4]
    data["values"][0, :, column["r02.hurt_share"]] = [1.0, 3.0]
    data["values"][0, :, column["final_centres"]] = [4, 8]
    data["values"][0, :, column["centre_share"]] = [0.2, 0.4]
    # Genome 1 has only its first game: the whole second game is NaN. One round was zero-filled.
    data["values"][1, 1, :] = np.nan
    data["values"][1, 0, column["final_centres"]] = 10
    data["values"][1, 0, column["centre_share"]] = 0.5
    data["values"][1, 0, column["r00.hurt_share"]] = 0.6
    data["padded"][1] = [1, 0]
    table = frame(data)
    assert len(table) == 2
    assert table["hurt_share.early"].tolist() == pytest.approx([0.3, 0.6])
    assert table["hurt_share.late"].iloc[0] == pytest.approx(2.0)
    assert table["final_centres"].tolist() == pytest.approx([6.0, 10.0])
    assert table["centre_share"].tolist() == pytest.approx([0.3, 0.5])
    assert table["n_games"].tolist() == [2, 1]
    assert table["padded"].tolist() == [0, 1]


def varied(genomes: int = 10, games: int = 3) -> dict[str, np.ndarray]:
    """Genome g plays `games` games; its hurt_share is g/10 in every round and its centres 2g."""
    data = arrays(genomes, games)
    rng = np.random.default_rng(0)
    data["design"] = rng.normal(size=(genomes, len(KNOBS)))
    for genome in range(genomes):
        for name in ("hurt_share", "keep_share"):
            for t in range(ROUNDS):
                data["values"][genome, :, LABELS.index(f"r{t:02d}.{name}")] = (
                    genome / 10 if name == "hurt_share" else rng.normal()
                )
        data["values"][genome, :, OUTCOMES[0]] = 2.0 * genome
        data["values"][genome, :, OUTCOMES[1]] = genome / 10
    return data


def test_primary_is_the_stage_one_ridge_on_genome_rows_with_constants_dropped_and_listed() -> None:
    table = frame(varied())
    result = primary(table, "final_centres")
    names = predictors(table)
    # centres = 20 * hurt_share exactly, so the behaviour ridge recovers it (alpha floor 1e-3).
    assert result["behaviour_ridge"] == pytest.approx(1.0, abs=1e-3)
    knob_columns = table[names["knobs"]].to_numpy()
    expected = cv_r2(knob_columns, table["final_centres"], "ridge")
    assert result["knobs_ridge"] == pytest.approx(expected)
    assert result["gap"] == pytest.approx(result["behaviour_ridge"] - result["knobs_ridge"])
    # help_share is zero in every game: dropped and named, and the fit still runs.
    assert "help_share.early" in result["dropped"]["behaviour"]
    assert "hurt_share.early" not in result["dropped"]["behaviour"]


def test_no_predictor_is_built_from_an_outcome_column() -> None:
    data = varied()
    table = frame(data)
    names = predictors(table)
    used = names["knobs"] + names["behaviour"]
    assert not {"final_centres", "centre_share", "n_games", "padded"} & set(used)
    assert not [name for name in used if name.startswith("centres")]
    # Rewriting every outcome coordinate leaves every predictor column unchanged.
    changed = {key: value.copy() for key, value in data.items()}
    outcome_columns = [LABELS.index(name) for name in outcome_labels(ROUNDS)]
    changed["values"][:, :, outcome_columns] += 99.0
    assert frame(changed)[used].equals(table[used])


def test_folds_split_genomes_never_one_genomes_games(monkeypatch: pytest.MonkeyPatch) -> None:
    table = frame(varied(genomes=10, games=3))
    assert len(table) == 10  # one row per genome, not one per game
    seen = []

    def spy(features, target, model, seed=0, components=None):
        seen.append((np.asarray(features).shape[0], len(target)))
        return 0.0

    monkeypatch.setattr(performance, "cv_r2", spy)
    primary(table, "final_centres")
    assert seen == [(10, 10), (10, 10)]


def crossfit_data(seeds: int = 4, genomes: int = 10) -> dict[str, np.ndarray]:
    """Two seats per seed. Behaviour hurt_share = g/10 in every game; centres = 20 * it, plus a
    per-game luck term that is shared by a game's behaviour and outcome."""
    data = arrays(genomes, seeds * 2)
    data["episodes"] = np.array([[seed, seat] for seed in range(seeds) for seat in range(2)])
    rng = np.random.default_rng(1)
    data["design"] = rng.normal(size=(genomes, len(KNOBS)))
    for genome in range(genomes):
        for t in range(ROUNDS):
            data["values"][genome, :, LABELS.index(f"r{t:02d}.hurt_share")] = genome / 10
        data["values"][genome, :, OUTCOMES[0]] = 2.0 * genome
        data["values"][genome, :, OUTCOMES[1]] = genome / 10
    return data


def test_the_halves_share_no_seed_and_keep_each_seeds_seats_together() -> None:
    episodes = crossfit_data(seeds=5)["episodes"]
    first, second = seed_halves(episodes)
    assert not set(episodes[first, 0]) & set(episodes[second, 0])
    assert (first ^ second).all()
    for seed in range(5):
        assert first[episodes[:, 0] == seed].all() or second[episodes[:, 0] == seed].all()


def test_the_ceiling_is_for_the_mean_over_the_seeds_scored() -> None:
    # Equal halves of 4 seeds correlating at 0.5: 4r / (1 + 3r) = 0.5 gives r = 0.2 per seed,
    # so a 9-seed mean has 9 * 0.2 / (1 + 8 * 0.2) = 1.8 / 2.6.
    single = single_seed_reliability(0.5, 4, 4)
    assert single == pytest.approx(0.2)
    assert mean_reliability(single, 9) == pytest.approx(1.8 / 2.6)
    # Halves of 1 and 2 seeds at r = 0.5 per seed: reliabilities 1/2 and 2/3, so the halves
    # correlate at sqrt(1/3); that correlation returns 0.5, and a 3-seed mean has 1.5 / 2.
    unequal = single_seed_reliability(np.sqrt(1 / 3), 1, 2)
    assert unequal == pytest.approx(0.5)
    assert mean_reliability(unequal, 3) == pytest.approx(0.75)


def test_crossfit_reads_behaviour_and_outcome_from_different_seeds() -> None:
    data = crossfit_data()
    result = crossfit(data, "final_centres")
    # centres = 20 * hurt_share in both halves, so each direction recovers it.
    assert result["behaviour_first_to_second"] == pytest.approx(1.0, abs=1e-3)
    assert result["behaviour_second_to_first"] == pytest.approx(1.0, abs=1e-3)
    assert result["ceiling_first_to_second"] == pytest.approx(1.0)
    assert (result["seeds_first"], result["seeds_second"]) == (2, 2)
    assert result["outcome_sd"] == pytest.approx(np.std(2.0 * np.arange(10)))
    # Luck that is only in the outcome of one half cannot reach the other half's behaviour.
    noisy = {key: value.copy() for key, value in data.items()}
    first, _ = seed_halves(noisy["episodes"])
    noisy["values"][:, first, OUTCOMES[0]] += np.random.default_rng(2).normal(size=(10, 1)) * 5
    assert crossfit(noisy)["behaviour_second_to_first"] < result["behaviour_second_to_first"]


def test_the_bootstrap_point_is_the_crossfit_r2_from_out_of_fold_errors() -> None:
    data = varied(genomes=10, games=3)
    data["episodes"] = np.array([[0, 0], [1, 0], [2, 0]])
    data["values"] = data["values"][:, :3]
    # Out-of-fold errors reproduce `cv_r2` on the same folds.
    table = frame(data)
    features, target = table[["hurt_share.early"]].to_numpy(), table["final_centres"].to_numpy()
    errors = oof_squared_errors(features, target)
    assert 1 - errors.mean() / target.var() == pytest.approx(cv_r2(features, target, "ridge"))
    # Seeds 0 and 2 against seed 1: the bootstrap point matches `crossfit`.
    interval = bootstrap_gap(data, resamples=50)
    result = crossfit(data)
    assert interval["gap"]["point"] == pytest.approx(result["gap"])
    assert interval["gap"]["low"] <= interval["gap"]["high"]
