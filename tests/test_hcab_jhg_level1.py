"""The pure Level 1 helpers: probe genomes, held genes, step pairing, the G1 verdict."""

import numpy as np
import pytest
from arena.genome import GENE_NAMES
from hcab_jhg.config import Config
from hcab_jhg.genes import by_name, mbam_genes
from hcab_jhg.level1 import (
    held_genes,
    seed_block_episodes,
    step_pairs,
)
from reduction.sensitivity import G1_MIN_COSINE, Probe, g1_gate, probe_values

CENTER = dict.fromkeys(GENE_NAMES, 50)


def test_seed_block_episodes_are_one_list_per_block() -> None:
    config = Config(seed_blocks=(0, 1000), seeds_per_block=2, focal_seats=(0, 1))
    blocks = seed_block_episodes(config)
    assert blocks == [
        [(0, 0), (0, 1), (1, 0), (1, 1)],
        [(1000, 0), (1000, 1), (1001, 0), (1001, 1)],
    ]


def test_step_pairs_zip_and_reject_unequal_lengths() -> None:
    assert step_pairs(Config(steps=(5, 10), stepped_steps=(10, 20))) == [(5, 10), (10, 20)]
    with pytest.raises(ValueError, match="steps"):
        step_pairs(Config(steps=(5, 10), stepped_steps=(10,)))


def test_probe_values_skip_the_center_and_repeats() -> None:
    probes = [
        Probe("alpha", 40, 60, 50),
        Probe("alpha", 40, 50, 50),
        Probe("limitingGive", 50, 55, 50),
    ]
    assert probe_values(probes) == [("alpha", 40), ("alpha", 60), ("limitingGive", 55)]


def test_held_genes_split_dormant_from_held() -> None:
    center = {**CENTER, "pillagePriority": 10, "coalitionTarget": 0}
    held = held_genes(center, mbam_genes(center))
    assert held["dormant"] == [
        "pillageFury",
        "pillageDelay",
        "pillageMargin",
        "pillageCompanionship",
    ]
    assert "coalitionTarget" in held["held"]
    assert "pillagePriority" in held["held"]
    assert "pillageFury" not in held["held"]
    assert by_name("joinCoop").name in held["held"]


def test_g1_passes_only_when_both_cosines_reach_the_bound() -> None:
    top_one = np.diag([4.0, 1.0])
    top_two = np.diag([1.0, 4.0])
    assert g1_gate(top_one, top_one, top_one, top_one)["g1_pass"] is True
    failed = g1_gate(top_one, top_two, top_one, top_one)
    assert failed["cos_blocks"] == pytest.approx(0.0)
    assert failed["g1_pass"] is False
    assert G1_MIN_COSINE == 0.9
