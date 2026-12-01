"""The relevon-files stage: write the four Relevon files from a finished emulator run.

This is the I/O edge: it reads an emulator run and its Level 1 run, writes the files into the run
and logs `check_files`. The dataset is the emulator's own prediction at the medoid, so the medoid
is an exact best fit; sigma is Level 1's pooled medoid SE.
"""

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
from core.metrics import MetricLog, eval_file
from core.run import Run
from reduction.emulator import Emulator, hold_parameters
from reduction.relevon_files import (
    PARAMETERS_FILE,
    check_files,
    keep_indices,
    rounds_layout,
    write_dataset,
    write_dataset_arrays,
    write_model,
    write_parameter_map,
    write_parameters,
    write_statistical_configuration,
)
from reduction.report import LEVEL1_FILE, load_emulator_run
from reduction.transform import to_theta

from hcab_jhg.config import Config
from hcab_jhg.genes import by_name

# One folder per agent, so files for different agents are never mixed up.
RELEVON_DIRECTORY = "relevon/hcab_jhg"


def _level1_se(emulator_run: Path, recorded: str, width: int) -> np.ndarray:
    """Level 1's pooled medoid SE; a cluster path is looked up beside the emulator run."""
    path = Path(recorded)
    if not path.exists():
        path = emulator_run.parent / path.name
    with np.load(path / LEVEL1_FILE) as level1:
        se = level1["medoid_se"]
    if len(se) != width:
        raise ValueError(f"Level 1 SE has {len(se)} values, the emulator has {width} coordinates")
    return se


def _parse_held(specs: tuple[str, ...]) -> tuple[list[str], dict[str, float]]:
    """`name` holds a gene at the medoid; `name=gene` holds it at that gene value (0 to 100)."""
    names, thetas = [], {}
    for spec_text in specs:
        name, _, gene = spec_text.partition("=")
        names.append(name)
        if gene:
            thetas[name] = float(to_theta(np.array([int(gene)]))[0])
    return names, thetas


def _write_map(config: Config, loaded_emulator: Emulator, target: Emulator, path: Path) -> None:
    """A real source-to-target map when a source model is named, else the skeleton."""
    if not config.source_model_id:
        write_parameter_map(target.param_names, path, config.model_id)
        return
    names, thetas = _parse_held(config.source_held_params)
    source = hold_parameters(loaded_emulator, names, thetas)
    readable = [by_name(name).readable for name in source.param_names]
    keep = keep_indices(readable, target.param_names)
    write_parameter_map(readable, path, config.source_model_id, config.model_id, keep)


def _readable(emulator: Emulator) -> tuple[Emulator, dict[str, str]]:
    """The emulator with readable parameter names, and each name's gene and what it governs."""
    genes = [by_name(name) for name in emulator.param_names]
    notes = {gene.readable: f"gene {gene.name}; {gene.governs}" for gene in genes}
    return replace(emulator, param_names=tuple(gene.readable for gene in genes)), notes


def run_relevon_files(config: Config, run: Run) -> None:
    """Write `relevon/hcab_jhg/`: `<model_id>.py`, `Parameters.py`, `statistical_configuration.py`,
    `parameter_map.py`, `dataset.py` and flat `dataset.npy` and `dataset.csv`, then check them."""
    if not config.emulator_run:
        raise ValueError("the relevon-files stage needs --emulator_run <a finished emulator run>")
    source = Path(config.emulator_run)
    loaded = load_emulator_run(source)
    if not loaded["g3"]["g3_pass"]:
        raise ValueError("the emulator failed g3, so its files are not written")
    names, thetas = _parse_held(config.held_params)
    emulator, notes = _readable(hold_parameters(loaded["emulator"], names, thetas))
    se = _level1_se(source, loaded["config"]["level1_run"], len(emulator.labels))
    layout = rounds_layout(emulator.labels, loaded["config"]["rounds"])

    directory = run.file(f"{RELEVON_DIRECTORY}/{config.model_id}.py").parent
    write_model(emulator, layout, directory / f"{config.model_id}.py", notes)
    write_parameters(
        emulator.theta_center, emulator.param_names, directory / PARAMETERS_FILE, config.model_id
    )
    write_statistical_configuration(
        layout, se, emulator.labels, directory / "statistical_configuration.py"
    )
    _write_map(config, loaded["emulator"], emulator, directory / "parameter_map.py")
    source_note = f"emulator run {source.name} predicted at theta_center"
    write_dataset(loaded["prediction_at_center"], layout, source_note, directory / "dataset.py")
    write_dataset_arrays(loaded["prediction_at_center"], layout, directory)

    log = MetricLog(run.file(eval_file("relevon_files")))
    log.log(kind="check_files", **check_files(directory, config.model_id))
    # Importing the files for the check leaves bytecode that Adam should not upload.
    shutil.rmtree(directory / "__pycache__", ignore_errors=True)
