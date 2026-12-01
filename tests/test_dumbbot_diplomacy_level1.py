"""The Level 1 design is the instrument: 45 points, one knob moved each, and the J it yields."""

import numpy as np
import pandas as pd
from dumbbot_diplomacy.behaviour import FEATURES, Decisions
from dumbbot_diplomacy.knobs import KNOBS, defaults, to_theta
from dumbbot_diplomacy.level1 import design_points, knob_probes, probe_ends, probe_means
from dumbbot_diplomacy.measure import vector_of
from reduction.sensitivity import fisher, jacobian_genes

THETA = to_theta(defaults())


def test_design_is_45_points_each_one_knob_off_the_default() -> None:
    points = design_points(THETA, (0.05, 0.10))
    assert len(points) == 45
    moves = sorted(
        (index, round(float(point[index] - THETA[index]), 12))
        for point in points[1:]
        for index in np.flatnonzero(point != THETA)
    )
    assert all(np.count_nonzero(point != THETA) == 1 for point in points[1:])
    expected = sorted(
        (index, delta) for index in range(len(KNOBS)) for delta in (-0.10, -0.05, 0.05, 0.10)
    )
    assert moves == expected


def test_two_knob_jacobian_and_fisher_by_hand() -> None:
    theta = np.zeros(len(KNOBS))
    probes = knob_probes(theta, 0.5)[:2]  # knobs 0 and 1: low -0.5, high +0.5
    ends = probe_ends(theta, probes)
    assert [name for name, _ in ends] == [probes[0].gene] * 2 + [probes[1].gene] * 2
    # Two coordinates at (knob 0 low, high, knob 1 low, high).
    means = np.array([[0.0, 1.0], [2.0, 3.0], [1.0, 0.0], [1.0, 4.0]])
    found = probe_means(probes, ends, means)
    center = np.array([1.0, 1.0])
    jac = jacobian_genes(center, found, probes)
    # Column = (high - low) / 1.0 : knob 0 -> [2, 2], knob 1 -> [0, 4].
    assert jac.tolist() == [[2.0, 0.0], [2.0, 4.0]]
    # se = [1, 2]: weighted rows [2, 0] and [1, 2] -> [[5, 2], [2, 4]].
    assert fisher(jac, np.array([1.0, 2.0])).tolist() == [[5.0, 2.0], [2.0, 4.0]]


def test_vector_is_round_major_and_pads_missing_rounds() -> None:
    frame = pd.DataFrame([{"round": 0, **dict.fromkeys(FEATURES, 0.5), "undefined": False}])
    frame.loc[0, "hurt_share"] = 0.25
    vector, padded = vector_of(Decisions(frame, dropped_rounds=2, leftover_phases=0), 3)
    assert vector.tolist() == [0.5, 0.25, 0.5, 0.5, 0.5, 0.5] + [0.0] * 12
    assert padded == 2
