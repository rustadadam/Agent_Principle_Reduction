"""The knob and footprint tables: natural units, left-out genes, and the noise-floor rank."""

import json

import numpy as np
import pandas as pd
import pytest
from arena.genome import GENE_NAMES
from reduction.report_footprint import footprint_table, knob_table, left_out_genes

LABELS = ["r00.give", "r00.take", "r19.relative_popularity"]
MBAM = ["alpha", "fixedUsage", "minKeep"]


def _run(tmp_path, jac_b0, jac_b1):
    """A minimal Level 1 run: 3 kept coordinates at SE 1 and the three genes in `MBAM`."""
    np.savez(
        tmp_path / "level1.npz",
        labels=np.array(LABELS), mask=np.ones(3, dtype=bool), medoid_se=np.ones(3),
        mbam_genes=np.array(MBAM), steps=np.array([5, 10]),
        jac_gene_b0_s5=jac_b0, jac_gene_b1_s5=jac_b1,
    )
    (tmp_path / "eval_level1.jsonl").write_text(json.dumps({"kind": "g1"}) + "\n")
    return tmp_path


def _genomes():
    """62-style population of 3: alpha SD 10, fixedUsage SD 10, minKeep constant."""
    genomes = np.zeros((3, len(GENE_NAMES)))
    genomes[:, GENE_NAMES.index("alpha")] = [0, 10, 20]
    genomes[:, GENE_NAMES.index("fixedUsage")] = [5, 15, 25]
    genomes[:, GENE_NAMES.index("minKeep")] = 7
    return genomes


# alpha moves the two behaviours by 0.3 and 0.4 per gene unit and final popularity by 0.1;
# fixedUsage and minKeep move nothing.
JAC = np.array([[0.3, 0.0, 0.0], [0.4, 0.0, 0.0], [0.1, 0.0, 0.0]])


def test_knob_table_in_natural_units_leaves_zero_sd_genes_out(tmp_path):
    run = _run(tmp_path, JAC, JAC)
    gene_drop = pd.DataFrame(
        {
            "pool": ["literature", "literature", "random-gene"],
            "gene": ["alpha", "fixedUsage", "alpha"],
            "loss": [0.2, 0.0, 0.9],
        }
    )
    table = knob_table(run, _genomes(), gene_drop).set_index("gene")
    assert left_out_genes(run, _genomes()) == ["minKeep"]
    assert list(table.index) == ["alpha", "fixedUsage"]
    # One population SD is 10 genes: behaviour norm of (3, 4) is 5, popularity move is 1.
    assert table.loc["alpha", "population_sd"] == pytest.approx(10.0)
    assert table.loc["alpha", "behaviour_move_per_sd"] == pytest.approx(5.0)
    assert table.loc["alpha", "performance_move_per_sd"] == pytest.approx(1.0)
    assert table.loc["alpha", "performance_loss"] == pytest.approx(0.2)  # native pool only
    assert table.loc["fixedUsage", "behaviour_move_per_sd"] == 0.0


def test_footprint_rank_counts_eigenvalues_above_the_noise_floor(tmp_path):
    # Identical blocks: no noise. alpha's natural Fisher eigenvalue is 3^2 + 4^2 + 1 = 26; the
    # other left-in gene has none, so the footprint has one direction, loading (3, 4) / 5.
    run = _run(tmp_path, JAC, JAC)
    table = footprint_table(run, _genomes())
    assert set(table["rank"]) == {1}
    energy = table.set_index("feature")["energy"]
    assert energy["give"] == pytest.approx(9 / 25)
    assert energy["take"] == pytest.approx(16 / 25)
    assert table["direction"].nunique() == 1


def test_noisy_direction_is_not_counted(tmp_path):
    # Blocks 0.3 and -0.3 for alpha's give effect average to 0 but each carries the noise.
    first, second = JAC.copy(), JAC.copy()
    first[:, 0] = [0.3, 0.0, 0.0]
    second[:, 0] = [-0.3, 0.0, 0.0]
    run = _run(tmp_path, first, second)
    with pytest.raises(ValueError, match="no direction"):
        footprint_table(run, _genomes())


def test_a_vanishing_effect_is_not_counted_as_a_direction(tmp_path):
    # fixedUsage moves give by 3e-7 per gene unit: natural Fisher eigenvalue 9e-12, above an
    # absolute 1e-12 but below 1e-12 times alpha's 26, so only alpha's direction counts.
    tiny = JAC.copy()
    tiny[0, 1] = 3e-7
    run = _run(tmp_path, tiny, tiny)
    assert set(footprint_table(run, _genomes())["rank"]) == {1}


def test_behaviour_noise_is_the_half_block_difference(tmp_path):
    # Blocks differ by 0.02 on alpha's give effect: half is 0.01, times SD 10 is 0.1 SE.
    second = JAC.copy()
    second[0, 0] = 0.28
    run = _run(tmp_path, JAC, second)
    gene_drop = pd.DataFrame(
        {"pool": ["literature"] * 2, "gene": ["alpha", "fixedUsage"], "loss": [0.0, 0.0]}
    )
    table = knob_table(run, _genomes(), gene_drop).set_index("gene")
    assert table.loc["alpha", "behaviour_noise"] == pytest.approx(0.1)
    assert table.loc["alpha", "behaviour_move_per_sd"] == pytest.approx(np.hypot(2.9, 4.0))
