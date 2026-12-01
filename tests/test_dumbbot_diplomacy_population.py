"""The population and its ladder: the design is the instrument, the reduced genome is read."""

import numpy as np
import pytest
from dumbbot_diplomacy.knobs import KNOBS, defaults, knob_names, to_theta
from dumbbot_diplomacy.population import (
    Prior,
    default_prior,
    design,
    ladder_constants,
    reduced_theta,
)


def test_same_seed_same_design_and_a_new_seed_differs() -> None:
    prior = default_prior()
    assert np.array_equal(design(20, 7, prior), design(20, 7, prior))
    assert not np.array_equal(design(20, 7, prior), design(20, 8, prior))


def test_every_genome_is_inside_the_prior_in_theta() -> None:
    prior = default_prior()
    theta = design(200, 0, prior)
    assert theta.shape == (200, len(KNOBS))
    assert np.all(theta >= prior.low) and np.all(theta <= prior.high)


def test_prior_is_half_a_log_unit_and_the_play_alternative_band_in_theta() -> None:
    prior = default_prior()
    centre = to_theta(defaults())
    names = knob_names()
    play = names.index("dumbbot_play_alternative")
    for index in range(len(KNOBS)):
        if index == play:
            assert prior.low[index] == pytest.approx(np.log(0.2 / 0.8))
            assert prior.high[index] == pytest.approx(np.log(0.8 / 0.2))
        else:
            assert prior.low[index] == pytest.approx(centre[index] - 0.5)
            assert prior.high[index] == pytest.approx(centre[index] + 0.5)


def test_latin_hypercube_puts_one_genome_in_each_stratum_of_every_knob() -> None:
    prior = default_prior()
    size = 50
    theta = design(size, 3, prior)
    unit = (theta - prior.low) / (prior.high - prior.low)
    strata = np.floor(unit * size).astype(int)
    for column in range(theta.shape[1]):
        assert sorted(strata[:, column]) == list(range(size))


def test_a_prior_with_low_above_high_is_refused() -> None:
    with pytest.raises(ValueError):
        Prior(low=np.array([1.0]), high=np.array([0.0]))


def test_two_knob_ladder_and_reduced_genomes_by_hand() -> None:
    names = ["a", "b"]
    centre = {"a": 1.0, "b": -2.0}
    constants = ladder_constants(["b", "a"], centre)
    assert constants == [{"b": -2.0}, {"b": -2.0, "a": 1.0}]
    genome = np.array([5.0, 7.0])
    assert reduced_theta(genome, constants[0], names).tolist() == [5.0, -2.0]
    assert reduced_theta(genome, constants[1], names).tolist() == [1.0, -2.0]
    assert genome.tolist() == [5.0, 7.0]


def test_an_order_that_repeats_or_drops_a_knob_is_refused() -> None:
    centre = {"a": 1.0, "b": -2.0}
    for bad in (["a", "a"], ["a"], ["a", "c"]):
        with pytest.raises(ValueError):
            ladder_constants(bad, centre)
