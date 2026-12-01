"""The relevon-files stage on a tiny stand-in emulator run: files written, checked, and gated."""

import shutil
from dataclasses import replace

import numpy as np
import pytest
from arena.genome import GENE_NAMES, Genome
from core.metrics import eval_file, read_jsonl
from core.run import track_run
from hcab_jhg.config import Config
from hcab_jhg.decisions import FEATURES
from hcab_jhg.emulator_stage import EMULATOR_FILE, run_emulator
from hcab_jhg.genes import by_name
from hcab_jhg.level1_stage import run_level1
from hcab_jhg.relevon_stage import RELEVON_DIRECTORY, run_relevon_files
from hcab_jhg.simulate import Table
from reduction.emulator import predict
from reduction.report import load_emulator_run

ROUNDS = 3
WIDTH = ROUNDS * len(FEATURES)
LEVEL1_CONFIG = Config(
    rounds=ROUNDS, seed_blocks=(0, 1000), seeds_per_block=2, focal_seats=(0, 1),
    steps=(10,), stepped_steps=(10,), workers=1,
)
EMULATOR_CONFIG = replace(
    LEVEL1_CONFIG, stage="emulator", emulator_global=8, emulator_local=4, emulator_seeds=2,
    hidden=8, train_steps=30, patience=30, holdout=0.3,
)
WEIGHTS = np.outer(np.arange(1, WIDTH + 1), np.arange(1, len(GENE_NAMES) + 1)) / 1000.0
# The templates' file names, which Adam's Relevon upload expects.
FILES = {
    "full.py",
    "Parameters.py",
    "statistical_configuration.py",
    "parameter_map.py",
    "dataset.py",
    "dataset.npy",
    "dataset.csv",
}


def linear_play(gene_str: str, table: Table, seed: int, seat: int) -> np.ndarray:
    values = Genome.from_gene_str(gene_str).values.astype(float)
    noise = np.random.default_rng(seed * 1000 + seat).normal(0, 0.1, size=WIDTH)
    rows = (noise + WEIGHTS @ values / 100.0).reshape(table.rounds, len(FEATURES))
    rows[0, [2, 3, 4]] = 0.0
    return rows


def loader(sources):
    return [Genome(np.full(len(GENE_NAMES), 50)), Genome(np.full(len(GENE_NAMES), 30))]


@pytest.fixture()
def runs(tmp_path, monkeypatch):
    monkeypatch.setenv("PHD_RUNS", str(tmp_path))
    with track_run("middle-school-is-enough", "principle-reduction", LEVEL1_CONFIG) as first:
        run_level1(LEVEL1_CONFIG, first, load_genomes=loader, play=linear_play)
    config = replace(EMULATOR_CONFIG, level1_run=str(first.path))
    with track_run("middle-school-is-enough", "principle-reduction", config) as second:
        run_emulator(config, second, load_genomes=loader, play=linear_play)
    return first, second


def run_stage(emulator_run, model_id: str = "full"):
    config = Config(
        stage="relevon-files", emulator_run=str(emulator_run.path), model_id=model_id
    )
    with track_run("middle-school-is-enough", "principle-reduction", config) as run:
        run_relevon_files(config, run)
    return run


def force_g3(emulator_run, passed: bool) -> None:
    path = emulator_run.path / eval_file("emulator")
    text = path.read_text().replace(
        '"g3_pass": ' + ("false" if passed else "true"), '"g3_pass": ' + str(passed).lower()
    )
    path.write_text(text)


def test_four_files_are_written_and_checked(runs) -> None:
    _, emulator_run = runs
    force_g3(emulator_run, True)
    run = run_stage(emulator_run)
    assert {path.name for path in (run.path / RELEVON_DIRECTORY).iterdir()} == FILES
    record = next(
        entry for entry in read_jsonl(run.path / eval_file("relevon_files"))
        if entry["kind"] == "check_files"
    )
    assert record["n_params"] == len(np.load(emulator_run.path / EMULATOR_FILE)["param_names"])
    assert record["fraction_within_2_sigma"] == 1.0


def test_dataset_is_the_emulator_at_the_medoid_and_sigma_is_level1(runs) -> None:
    first, emulator_run = runs
    force_g3(emulator_run, True)
    run = run_stage(emulator_run)
    directory = run.path / RELEVON_DIRECTORY
    expected = predict(
        load_emulator_run(emulator_run.path)["emulator"],
        np.load(emulator_run.path / EMULATOR_FILE)["theta_center"][None, :],
    )[0]
    namespace: dict = {}
    stub = type("Stub", (), {"__init__": lambda self, **fields: self.__dict__.update(fields)})
    text = (directory / "dataset.py").read_text().replace("from relevon import Dataset", "")
    exec(text, {"Dataset": stub, "np": np}, namespace)
    np.testing.assert_allclose(np.concatenate(namespace["dataset"].values), expected, atol=1e-12)
    # The flat files hold exactly the values dataset.py holds, in the same order.
    flat = np.concatenate(namespace["dataset"].values)
    np.testing.assert_array_equal(np.load(directory / "dataset.npy"), flat)
    np.testing.assert_array_equal(np.loadtxt(directory / "dataset.csv"), flat)
    sigma_text = (directory / "statistical_configuration.py").read_text()
    sigma = np.array(eval(sigma_text.split("sigma=")[1].split("\n")[0].rstrip(",")))  # noqa: S307
    np.testing.assert_allclose(sigma, np.load(first.path / "level1.npz")["medoid_se"], atol=1e-12)


def test_parameters_are_named_readably_with_their_gene_notes(runs) -> None:
    _, emulator_run = runs
    force_g3(emulator_run, True)
    run = run_stage(emulator_run)
    model = (run.path / RELEVON_DIRECTORY / "full.py").read_text()
    gene = by_name(np.load(emulator_run.path / EMULATOR_FILE)["param_names"][0])
    assert f'"{gene.readable}"' in model
    assert gene.governs in model


def test_a_failed_g3_refuses_to_write(runs, tmp_path) -> None:
    _, emulator_run = runs
    force_g3(emulator_run, False)
    shutil.rmtree(emulator_run.path / RELEVON_DIRECTORY, ignore_errors=True)
    with pytest.raises(ValueError, match="g3"):
        run_stage(emulator_run)


def test_the_model_id_connects_parameters_and_parameter_map(runs) -> None:
    _, emulator_run = runs
    force_g3(emulator_run, True)
    directory = run_stage(emulator_run, "model_without_threat_tracking").path / RELEVON_DIRECTORY
    assert (directory / "model_without_threat_tracking.py").exists()
    expected = 'model_without_threat_tracking"'
    assert f'model_id="{expected}' in (directory / "Parameters.py").read_text()
    assert f'source_model="{expected}' in (directory / "parameter_map.py").read_text()
