"""The ladder order is fixed before the fidelity run; its rule is checked by hand."""

import numpy as np
from dumbbot_diplomacy.ladder_order import loading_order

NAMES = ["a", "b", "c"]
SE = np.ones(3)


def test_noisy_knob_is_outside_the_signal_subspace_and_goes_first() -> None:
    # Pooled J = diag(3, 1, 2): eigenvalues 9, 1, 4. Knob c's half-difference is 3, so its floor
    # is 9 and its eigenvalue 4 is below it. Loadings: a 9, b 1, c 0 (without the floor: 9, 1, 4).
    jac_a = np.diag([3.0, 1.0, 5.0])
    jac_b = np.diag([3.0, 1.0, -1.0])
    assert loading_order(jac_a, jac_b, SE, NAMES) == ("c", "b", "a")


def test_a_tie_keeps_the_knob_order() -> None:
    jac = np.diag([3.0, 0.0, 0.0])
    assert loading_order(jac, jac, SE, NAMES) == ("b", "c", "a")


def test_loadings_equal_up_to_round_off_tie_and_keep_the_knob_order() -> None:
    # Pooled J = diag(3 + 1e-12, 3, 1e-14): knob b is zero to round-off, x and a tie by value.
    jac = np.diag([3.0 + 1e-12, 3.0, 1e-14])
    assert loading_order(jac, jac, SE, ["x", "a", "b"]) == ("b", "x", "a")
