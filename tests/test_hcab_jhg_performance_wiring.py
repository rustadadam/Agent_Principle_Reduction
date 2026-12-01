"""The performance stage on stand-in play: a fresh design is played and saved, old data refused."""

from dataclasses import replace

import numpy as np
import pytest
from arena.genome import GENE_NAMES, Genome
from core.metrics import eval_file, read_jsonl
from core.run import track_run
from hcab_jhg.config import Config
from hcab_jhg.decisions import FEATURES
from hcab_jhg.emulator_stage import check_medoid
from hcab_jhg.genes import by_name
from hcab_jhg.level1_stage import run_level1
from hcab_jhg.performance_stage import PERFORMANCE_FILE, run_performance
from hcab_jhg.simulate import Table
from reduction.emulator import design

ROUNDS = 3
WIDTH = ROUNDS * len(FEATURES)
LEVEL1_CONFIG = Config(
    rounds=ROUNDS, seed_blocks=(0, 1000), seeds_per_block=2, focal_seats=(0, 1),
    steps=(10,), stepped_steps=(10,), workers=1,
)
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


def stage_config(level1_run, **changes) -> Config:
    return replace(
        LEVEL1_CONFIG, stage="performance", level1_run=str(level1_run.path),
        performance_global=4, performance_local=2, performance_seeds=2, **changes,
    )


def run_stage(config):
    with track_run("middle-school-is-enough", "principle-reduction", config) as run:
        run_performance(config, run, load_genomes=loader, play=linear_play)
    return run


def test_the_design_is_the_configured_seeds_and_targets_are_one_row_per_genome(level1_run) -> None:
    config = stage_config(level1_run, performance_design_seed=3, roster="random-gene")
    run = run_stage(config)
    saved = np.load(run.path / PERFORMANCE_FILE)
    level1 = np.load(level1_run.path / "level1.npz")
    center = check_medoid(loader(()), next(
        entry for entry in read_jsonl(level1_run.path / eval_file("level1"))
        if entry["kind"] == "medoid"
    ))
    movable = [by_name(name) for name in level1["mbam_genes"].tolist()]
    expected = design(center, movable, 4, 2, config.emulator_local_sd, 3)
    assert np.array_equal(saved["design"], expected)
    assert saved["targets"].shape == (len(expected), int(level1["mask"].sum()))
    assert str(saved["roster"]) == "random-gene"
    record = next(
        entry for entry in read_jsonl(run.path / eval_file("performance"))
        if entry["kind"] == "design"
    )
    assert record["n_genomes"] == len(expected)
    assert record["design_seed"] == 3


def test_the_exploratory_design_seed_is_refused(level1_run) -> None:
    with pytest.raises(ValueError, match="exploratory"):
        run_stage(stage_config(level1_run, performance_design_seed=0))


@pytest.mark.parametrize("start", [10_000, 9_999, 1_000, 0])
def test_episode_seeds_used_by_earlier_data_are_refused(level1_run, start) -> None:
    with pytest.raises(ValueError, match="overlap"):
        run_stage(stage_config(level1_run, performance_seed_start=start))
