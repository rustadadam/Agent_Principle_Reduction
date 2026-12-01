"""The fidelity stage on stand-in play: genomes are compared with themselves, verdicts logged."""

from dataclasses import replace

import numpy as np
import pytest
from arena.genome import GENE_NAMES, Genome
from core.metrics import eval_file, read_jsonl
from core.run import track_run
from hcab_jhg.config import Config
from hcab_jhg.decisions import FEATURES
from hcab_jhg.fidelity_stage import FIDELITY_FILE, run_fidelity
from hcab_jhg.level1_stage import run_level1
from hcab_jhg.simulate import Table

ROUNDS = 3
WIDTH = ROUNDS * len(FEATURES)
LEVEL1_CONFIG = Config(
    rounds=ROUNDS, seed_blocks=(0, 1000), seeds_per_block=2, focal_seats=(0, 1),
    steps=(10,), stepped_steps=(10,), workers=1,
)
STEPS = ("initialDefense defenseUpdate", "defendFriendMax=100")
WEIGHTS = np.outer(np.arange(1, WIDTH + 1), np.arange(1, len(GENE_NAMES) + 1)) / 1000.0


def linear_play(gene_str: str, table: Table, seed: int, seat: int) -> np.ndarray:
    values = Genome.from_gene_str(gene_str).values.astype(float)
    noise = np.random.default_rng(seed * 1000 + seat).normal(0, 0.1, size=WIDTH)
    rows = (noise + WEIGHTS @ values / 100.0).reshape(table.rounds, len(FEATURES))
    rows[0, [2, 3, 4]] = 0.0
    return rows


def loader(sources):
    return [Genome(np.full(len(GENE_NAMES), 50)), Genome(np.full(len(GENE_NAMES), 30))]


@pytest.fixture()
def level1_run(tmp_path, monkeypatch):
    monkeypatch.setenv("PHD_RUNS", str(tmp_path))
    with track_run("middle-school-is-enough", "principle-reduction", LEVEL1_CONFIG) as run:
        run_level1(LEVEL1_CONFIG, run, load_genomes=loader, play=linear_play)
    return run


def run_stage(level1_run):
    config = replace(
        LEVEL1_CONFIG, stage="fidelity", level1_run=str(level1_run.path),
        fidelity_steps=STEPS, fidelity_seed_start=20_000, fidelity_seeds=2,
    )
    with track_run("middle-school-is-enough", "principle-reduction", config) as run:
        run_fidelity(config, run, load_genomes=loader, play=linear_play)
    return run


def records(run, kind: str) -> list[dict]:
    entries = read_jsonl(run.path / eval_file("fidelity"))
    return [entry for entry in entries if entry["kind"] == kind]


def test_a_genome_already_at_the_step_is_identical_and_matches_itself(level1_run) -> None:
    run = run_stage(level1_run)
    medoid = next(
        entry for entry in read_jsonl(level1_run.path / eval_file("level1"))
        if entry["kind"] == "medoid"
    )["index"]
    first_step = [entry for entry in records(run, "fidelity") if entry["step"] == 0]
    own = next(entry for entry in first_step if entry["genome_index"] == medoid)
    assert own["identical"] is True
    assert own["fraction_within"] == 1.0
    other = next(entry for entry in first_step if entry["genome_index"] != medoid)
    assert other["identical"] is False
    saved = np.load(run.path / FIDELITY_FILE)
    assert saved["fraction_within"].shape == (2, len(STEPS))
    assert saved["fraction_within"][medoid, 0] == 1.0


def test_one_step_record_per_step_and_one_reduced_model(level1_run) -> None:
    run = run_stage(level1_run)
    steps = records(run, "step")
    assert [entry["step"] for entry in steps] == list(range(len(STEPS)))
    assert [entry["n_params"] for entry in steps] == [14, 13]
    assert all(entry["n_genomes"] == 2 for entry in steps)
    assert len(records(run, "reduced_model")) == 1
