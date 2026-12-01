"""The recorder is additive: with it on the game and its row are the ones PR 7 played."""

import numpy as np
import pytest
from arena.genome import hcab_genomes
from cross_game.config import CrossGameConfig
from cross_game.dip_play import Cell, play_cell


def _cell() -> Cell:
    pool = tuple(genome.gene_str() for genome in hcab_genomes(("recorded",)))[:8]
    return Cell(pool[0], 50_000, 2, pool)


def test_recording_does_not_change_the_game_and_the_record_is_the_focal_rows():
    config = CrossGameConfig(rounds=2)
    plain = play_cell(config, _cell())
    recorded = play_cell(CrossGameConfig(rounds=2, record=True), _cell())
    record = recorded.pop("record")
    assert "record" not in plain
    assert {key: value for key, value in recorded.items() if key != "seconds"} == {
        key: value for key, value in plain.items() if key != "seconds"
    }
    assert record.shape == (2, 3, 7) and record.dtype == np.float32
    assert np.allclose(record[:, 0], record[:, 1])  # no degradation: intended is delivered


def test_the_scramble_keeps_the_amounts_and_moves_the_targets():
    config = CrossGameConfig(rounds=2, record=True, degradation="targeting-per-round")
    row = play_cell(config, _cell())
    record = row["record"]
    intended, delivered = record[:, 0], record[:, 1]
    assert np.allclose(np.sort(intended, axis=1), np.sort(delivered, axis=1))
    assert intended[:, 2].tolist() == pytest.approx(delivered[:, 2].tolist())  # own keep slot
