"""The written parameter map drops the right parameter and names the right models."""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from reduction.relevon_files import keep_indices, write_parameter_map


def test_keep_indices_are_the_targets_places_in_the_source() -> None:
    assert keep_indices(["a", "b", "c"], ["a", "c"]) == [0, 2]
    with pytest.raises(ValueError):
        keep_indices(["a", "b", "c"], ["c", "a"])  # order changed
    with pytest.raises(ValueError):
        keep_indices(["a", "b"], ["a", "z"])  # not in the source
    with pytest.raises(ValueError):
        keep_indices(["a", "b"], ["a", "b"])  # nothing dropped


def test_the_written_map_drops_the_parameter_and_connects_the_two_models(
    tmp_path, monkeypatch
) -> None:
    declared: dict = {}

    def parameter_reduction(source_model: str, target_model: str):
        declared.update(source_model=source_model, target_model=target_model)
        return lambda function: function

    stub = ModuleType("relevon")
    stub.parameter_reduction = parameter_reduction
    monkeypatch.setitem(sys.modules, "relevon", stub)
    path = tmp_path / "parameter_map.py"
    write_parameter_map(["a", "b", "c"], path, "source_id", "target_id", keep=[0, 2])
    namespace: dict = {}
    exec(path.read_text(), namespace)  # noqa: S102
    values = namespace["parameter_map"](SimpleNamespace(values=np.array([1.0, 2.0, 3.0])))
    np.testing.assert_array_equal(values, [1.0, 3.0])
    assert declared == {"source_model": "source_id", "target_model": "target_id"}
