"""The pilot's cell list is what the run reads: one row per game, each genome on the same games."""

import pytest
from cross_game.pilot import COLUMNS, pilot_plan

GENOME_A = "genes_" + "_".join(["10"] * 33)
GENOME_B = "genes_" + "_".join(["20"] * 33)


def test_two_genomes_three_games_make_six_cells():
    plan = pilot_plan([GENOME_A, GENOME_B], 3, seed_start=100)
    assert list(plan.columns) == COLUMNS
    assert len(plan) == 6
    assert plan["genome"].tolist() == [0, 0, 0, 1, 1, 1]
    # Seat-fastest, and both genomes meet the same (seed, seat) games.
    assert plan["seat"].tolist() == [0, 1, 2, 0, 1, 2]
    assert plan["seed"].tolist() == [100, 100, 100, 100, 100, 100]
    games = plan.groupby("genome")[["seed", "seat"]].apply(lambda cells: cells.values.tolist())
    assert games[0] == games[1]


def test_a_full_genome_plays_every_seat_in_each_seed():
    plan = pilot_plan([GENOME_A], 63, seed_start=50_000)
    assert plan["seed"].nunique() == 9
    assert (plan.groupby("seed")["seat"].apply(sorted).map(tuple) == tuple(range(7))).all()


def test_a_short_genome_is_refused_before_any_game():
    with pytest.raises(ValueError, match="33 integer fields"):
        pilot_plan([GENOME_A, "genes_1_2_3"], 3)
