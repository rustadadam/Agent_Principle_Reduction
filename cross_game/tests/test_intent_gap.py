"""The ceiling reads the seed halves the pilot's gate reads, and a noiseless measure sits at 1."""

import numpy as np
import pandas as pd
import pytest
from cross_game.intent_gap import (
    DELIVERED,
    REALISED,
    game_slot_totals,
    genome_slot_shares,
    half_distance_agreement,
    performance_ceiling,
)


def _games(noise: float) -> pd.DataFrame:
    """Four genomes with true shares 0.1 to 0.4, four seeds, a per-seed offset of `noise`."""
    rows = [
        {"genome": genome, "seed": seed, "centre_share": 0.1 * (genome + 1) + noise * sign}
        for genome in range(4)
        for seed, sign in enumerate([1, -1, -1, 1])
    ]
    return pd.DataFrame(rows)


def test_a_noiseless_measure_reaches_the_ceiling_and_its_halves_agree():
    games = _games(0.0)
    row = performance_ceiling(games, floor=0.1)
    assert row["split_half_r"] == pytest.approx(1.0)
    assert row["ceiling"] == pytest.approx(1.0)
    assert half_distance_agreement(games) == pytest.approx(1.0)


def test_a_seed_block_of_noise_lowers_the_halves_agreement():
    games = _games(0.0)
    games.loc[games["seed"] == 0, "centre_share"] += np.array([0.3, -0.3, 0.2, -0.2])
    assert half_distance_agreement(games) < 1.0


def test_three_slots_with_one_unfilled_give_the_expected_shares():
    # Seat 0 delivers help 0.4 to seat 1, hurt 0.4 to seat 2 and keeps 0.2. The orders carry the
    # help, cannot fill the hurt and fall back to keep: realised help 0.4, hurt 0, keep 0.6.
    record = np.zeros((1, 1, 3, 3), dtype=np.float32)
    record[0, 0, DELIVERED] = [0.2, 0.4, -0.4]
    record[0, 0, REALISED] = [0.6, 0.4, 0.0]
    totals = game_slot_totals(record, np.array([0]))
    assert totals.loc[0, "help_delivered"] == pytest.approx(0.4)
    assert totals.loc[0, "help_carried"] == pytest.approx(0.4)
    assert totals.loc[0, "hurt_delivered"] == pytest.approx(0.4)
    assert totals.loc[0, "hurt_carried"] == pytest.approx(0.0)
    shares = genome_slot_shares(totals, pd.Series([7])).iloc[0]
    assert shares["help_share"] == pytest.approx(1.0)
    assert shares["hurt_share"] == pytest.approx(0.0)
    assert shares["keep_fallback_share"] == pytest.approx(0.5)


def test_padded_rounds_and_unrecorded_games_do_not_count():
    record = np.full((2, 2, 3, 3), np.nan, dtype=np.float32)
    record[0, 0, DELIVERED] = [0.5, 0.5, 0.0]
    record[0, 0, REALISED] = [0.5, 0.25, 0.0]
    totals = game_slot_totals(record, np.array([0, 1]))
    assert totals.loc[0, "help_carried"] == pytest.approx(0.25)
    assert totals.loc[1].isna().all()
    shares = genome_slot_shares(totals, pd.Series([3, 3]))
    assert shares.loc[0, "help_share"] == pytest.approx(0.5)
    assert np.isnan(shares.loc[0, "hurt_share"])
