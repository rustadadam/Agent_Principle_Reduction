"""Write a fitted emulator as the four Relevon files, and check that they load and agree."""

import importlib.util
import re
import sys
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import jax
import numpy as np

from reduction.emulator import Emulator

TRANSFORM = "theta = logit((gene + 0.5) / 101)"
LABEL = re.compile(r"^r(\d+)\.")
STUB_NAME = "relevon"
# The platform finds the parameters file by this exact name and the model file by its model ID.
PARAMETERS_FILE = "Parameters.py"


def rounds_layout(labels: Sequence[str], rounds: int) -> list[list[int]]:
    """Per round, the indices of its kept coordinates; labels are `r{t:02d}.{feature}`."""
    layout: list[list[int]] = [[] for _ in range(rounds)]
    last = -1
    for index, label in enumerate(labels):
        match = LABEL.match(label)
        if match is None or int(match.group(1)) >= rounds:
            raise ValueError(f"label {label!r} is not a round below {rounds}")
        round_index = int(match.group(1))
        if round_index < last:
            raise ValueError(f"label {label!r} is out of round order")
        layout[round_index].append(index)
        last = round_index
    return layout


def _check_layout(layout: Sequence[Sequence[int]], n_coordinates: int) -> None:
    flat = [index for group in layout for index in group]
    if flat != list(range(n_coordinates)):
        raise ValueError(f"layout covers {len(flat)} indices, not 0..{n_coordinates - 1} in order")


def _records(layout: Sequence[Sequence[int]]) -> list[int]:
    return [round_index for round_index, group in enumerate(layout) if group]


def _literal(array) -> str:
    return repr(np.asarray(array, dtype=float).tolist())


def _model_header(emulator: Emulator, notes: Mapping[str, str]) -> str:
    lines = [
        "# Emulator of hCAB's per-round decisions, fitted to real-hCAB runs.",
        f"# Parameters are theta, where {TRANSFORM}.",
        "# Network: two tanh hidden layers and a linear output on standardized decisions.",
        "# predict_record returns the decisions of record['round'] in decision units.",
        "# Parameters, in order:",
    ]
    lines += [f"#   {name}: {notes.get(name, '')}".rstrip() for name in emulator.param_names]
    return "\n".join(lines)


def _model_body(emulator: Emulator, layout: Sequence[Sequence[int]]) -> str:
    names = ",\n    ".join(repr(name) for name in emulator.param_names).replace("'", '"')
    indices = ", ".join(f"{index}: {list(layout[index])}" for index in _records(layout))
    weights = "\n".join(
        f"_{name} = jnp.array({_literal(weight)})"
        for name, weight in zip(("W1", "B1", "W2", "B2", "W3", "B3"), emulator.weights, strict=True)
    )
    return f'''from jax import config
config.update("jax_enable_x64", True)

import jax.numpy as jnp

parameter_names = [
    {names},
]
n_params = len(parameter_names)

kwargs = dict(autodiff="jax")

{weights}
_Y_CENTER = jnp.array({_literal(emulator.y_center)})
_Y_SCALE = jnp.array({_literal(emulator.y_scale)})
_ROUND_INDICES = {{{indices}}}


def predict_record(params, record):
    """Decisions of record["round"], from theta in `params` (length n_params)."""
    hidden = jnp.tanh(params @ _W1 + _B1)
    hidden = jnp.tanh(hidden @ _W2 + _B2)
    decisions = _Y_CENTER + _Y_SCALE * (hidden @ _W3 + _B3)
    return decisions[jnp.array(_ROUND_INDICES[int(record["round"])])]
'''


def write_model(
    emulator: Emulator, rounds_layout: list[list[int]], path: Path,
    notes: Mapping[str, str] | None = None,
) -> None:
    """Write a self-contained model file (imports only jax); `notes` maps a name to its meaning."""
    _check_layout(rounds_layout, len(emulator.y_center))
    text = _model_header(emulator, notes or {}) + "\n\n" + _model_body(emulator, rounds_layout)
    Path(path).write_text(text)


def write_parameters(
    theta_center: np.ndarray, param_names: Sequence[str], path: Path, model_id: str = "full"
) -> None:
    """Write the parameters file: the medoid's theta in `param_names` order, for `model_id`."""
    if len(theta_center) != len(param_names):
        raise ValueError("theta_center and param_names differ in length")
    text = f'''import numpy as np
from relevon import Parameters

# Order: {", ".join(param_names)}
parameters = Parameters(
    values=np.array({_literal(theta_center)}),
    model_id="{model_id}",
    metadata={{
        "description": "Medoid hCAB genome in theta units",
        "source": "emulator theta_center",
        "transform": "{TRANSFORM}",
    }},
)
'''
    Path(path).write_text(text)


def keep_indices(source_names: Sequence[str], target_names: Sequence[str]) -> list[int]:
    """Where each target parameter sits in the source; the target is the source minus some."""
    if len(target_names) >= len(source_names):
        raise ValueError("the target must have fewer parameters than the source")
    places = []
    for name in target_names:
        if name not in source_names:
            raise ValueError(f"target parameter {name!r} is not a source parameter")
        places.append(list(source_names).index(name))
    if places != sorted(places):
        raise ValueError("the target keeps the source's parameter order; these are reordered")
    return places


def _map_body(param_names: Sequence[str], keep: Sequence[int] | None) -> tuple[str, str]:
    """The text before the decorator and the function's last lines."""
    if keep is None:
        return "", (
            "    # Fill in after the MBAM reduction: build the target's values from theta.\n"
            '    raise NotImplementedError("write the reduction found by MBAM")'
        )
    dropped = [
        f"{name} (index {index})" for index, name in enumerate(param_names) if index not in keep
    ]
    comment = f"# Kept source indices, in the target's order; dropped: {', '.join(dropped)}"
    before = f"{comment}\nKEEP = {list(keep)}\n\n\n"
    return before, "    return theta[KEEP]"


def write_parameter_map(
    param_names: Sequence[str],
    path: Path,
    source_model: str = "full",
    target_model: str = "target_model",
    keep: Sequence[int] | None = None,
) -> None:
    """Write `parameter_map.py` from the template.

    With `keep` (indices into `param_names`) the map drops every other parameter. Without it the map
    is what MBAM produces, so it cannot be known here and the body raises until it is written.
    """
    order = "\n".join(f"#   {index}: {name}" for index, name in enumerate(param_names))
    before, ending = _map_body(param_names, keep)
    text = f'''from relevon import parameter_reduction

# Source parameters, in the order of `parameters.values` (params.values[index]):
{order}


{before}@parameter_reduction(
    source_model="{source_model}",
    target_model="{target_model}",
)
def parameter_map(params):
    """Map from the source model's parameter space to the target's.

    The core MBAM reduction step: the source model has more parameters than the
    target, and this function implements the limit that collapses them.

    Return the target model's parameter *values*. The target model ID comes from
    the declaration above and is deliberately not repeated here — a target named
    in two places is a target that can disagree in two places.
    """
    theta = params.values
{ending}
'''
    Path(path).write_text(text)


def write_statistical_configuration(
    rounds_layout: list[list[int]], se: np.ndarray, labels: Sequence[str], path: Path
) -> None:
    """Write `statistical_configuration.py`: one record per round that kept a coordinate."""
    _check_layout(rounds_layout, len(labels))
    if len(se) != len(labels):
        raise ValueError("se and labels differ in length")
    rounds = _records(rounds_layout)
    comments = "\n".join(
        f"#   round {t}: {', '.join(labels[index] for index in rounds_layout[t])}" for t in rounds
    )
    text = f'''# Coordinates per record:
{comments}
records = [{", ".join(f'{{"round": {t}}}' for t in rounds)}]

kwargs = dict(
    prediction_layout={[len(rounds_layout[t]) for t in rounds]},
    sigma={_literal(se)},
)
'''
    Path(path).write_text(text)


def write_dataset_arrays(
    y_center: np.ndarray, rounds_layout: list[list[int]], directory: Path
) -> None:
    """Write `dataset.npy` and `dataset.csv`: `dataset.py`'s values as one flat vector.

    The order is the records' order, one value per coordinate, so `prediction_layout` in the
    statistical configuration says where each record ends. The csv has no header, one value a line.
    """
    _check_layout(rounds_layout, len(y_center))
    flat = np.concatenate(
        [np.asarray(y_center, dtype=float)[rounds_layout[t]] for t in _records(rounds_layout)]
    )
    np.save(Path(directory) / "dataset.npy", flat)
    np.savetxt(Path(directory) / "dataset.csv", flat, fmt="%.17g")


def write_dataset(
    y_center: np.ndarray, rounds_layout: list[list[int]], source_note: str, path: Path
) -> None:
    """Write `dataset.py`: the medoid's measured decisions, one array per record."""
    _check_layout(rounds_layout, len(y_center))
    arrays = ",\n        ".join(
        f"np.array({_literal(np.asarray(y_center)[rounds_layout[t]])})"
        for t in _records(rounds_layout)
    )
    text = f'''import numpy as np
from relevon import Dataset

dataset = Dataset(
    values=[
        {arrays},
    ],
    statistical_configuration="nominal",
    metadata={{
        "description": "Real hCAB decisions at the medoid, mean over episodes",
        "source": {source_note!r},
    }},
)
'''
    Path(path).write_text(text)


class _Stub:
    """Stands in for relevon's Parameters and Dataset: stores its keyword arguments."""

    def __init__(self, **fields) -> None:
        self.__dict__.update(fields)


@contextmanager
def _stub_relevon():
    """Put a stub `relevon` in sys.modules for the import only, then restore what was there."""
    stub = ModuleType(STUB_NAME)
    stub.Parameters = _Stub
    stub.Dataset = _Stub
    previous = sys.modules.get(STUB_NAME)
    sys.modules[STUB_NAME] = stub
    try:
        yield
    finally:
        if previous is None:
            del sys.modules[STUB_NAME]
        else:
            sys.modules[STUB_NAME] = previous


def _load(path: Path) -> ModuleType:
    """Execute a file as a module without registering it in sys.modules."""
    spec = importlib.util.spec_from_file_location(f"_relevon_check_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_all(
    directory: Path, model_id: str
) -> tuple[ModuleType, object, ModuleType, object]:
    """Return the model module, the Parameters object, the config module and the Dataset object."""
    with _stub_relevon():
        model = _load(directory / f"{model_id}.py")
        parameters = _load(directory / PARAMETERS_FILE).parameters
        config = _load(directory / "statistical_configuration.py")
        dataset = _load(directory / "dataset.py").dataset
    return model, parameters, config, dataset


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _predictions(
    model: ModuleType, params: np.ndarray, records: Sequence[dict]
) -> list[np.ndarray]:
    """Run each record under jit and check the shape of its Jacobian."""
    outputs = []
    for record in records:
        def apply(value, record=record):
            return model.predict_record(value, record)

        out = np.asarray(jax.jit(apply)(params))
        jac = np.asarray(jax.jacfwd(apply)(params))
        shape = (len(out), model.n_params)
        _require(jac.shape == shape, f"jacobian shape {jac.shape}, expected {shape}, for {record}")
        outputs.append(out)
    return outputs


def _check_sizes(model, parameters, config, dataset) -> list[int]:
    layout = list(config.kwargs["prediction_layout"])
    n_values = sum(len(part) for part in dataset.values)
    _require(len(parameters.values) == model.n_params, "parameters.values length != n_params")
    _require(len(config.records) == len(layout), "records and prediction_layout differ")
    _require(sum(layout) == len(config.kwargs["sigma"]), "sum of layout != len(sigma)")
    _require(sum(layout) == n_values, "sum of layout != dataset length")
    return layout


def check_files(directory: Path, model_id: str = "full") -> dict:
    """Import the files (the model as `<model_id>.py`) with a stub relevon and check them.

    Checks sizes, jit, jacfwd and the fit at the centre.
    """
    x64_before = jax.config.jax_enable_x64
    try:
        model, parameters, config, dataset = _load_all(Path(directory), model_id)
        layout = _check_sizes(model, parameters, config, dataset)
        params = np.asarray(parameters.values, dtype=float)
        outputs = _predictions(model, params, config.records)
        _require([len(out) for out in outputs] == layout, "outputs differ from prediction_layout")
        predicted, observed = np.concatenate(outputs), np.concatenate(dataset.values)
        z_scores = np.abs(predicted - observed) / np.asarray(config.kwargs["sigma"])
    finally:
        jax.config.update("jax_enable_x64", x64_before)
    return {
        "n_params": model.n_params, "n_records": len(config.records), "prediction_layout": layout,
        "n_values": len(predicted), "fraction_within_2_sigma": float(np.mean(z_scores <= 2.0)),
    }
