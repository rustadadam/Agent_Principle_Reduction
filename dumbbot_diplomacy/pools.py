"""The fresh pools: the design, its games, who the opponents are, and what a game records.

No I/O. A pool is the same fresh design of genomes played against six default DumbBots
(`opponents="default"`) or six drawn from the ladder's population (`"drawn"`). The draw depends
only on the game, so every genome meets the same opponents in the same game.
"""

from __future__ import annotations

import numpy as np
from arena.crossplay.dumbbot.constants import DumbWeights
from arena.games.diplomacy.reading import POWERS
from core.seed import generator

from dumbbot_diplomacy.behaviour import END, centres_at
from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.knobs import weights_of
from dumbbot_diplomacy.measure import Episode, episode_list, read_record
from dumbbot_diplomacy.population import default_prior, design
from dumbbot_diplomacy.simulate import GameRecord, play_game

OPPONENT_SEATS = len(POWERS) - 1


def outcome_labels(rounds: int) -> list[str]:
    """The outcome coordinates after the decision ones: final centres, their share of the seven
    powers' total, then the focal's centres after each year (NaN once the game has ended)."""
    years = [f"centres.y{year:02d}" for year in range(1, rounds + 1)]
    return ["final_centres", "centre_share", *years]


def check_fresh(config: DumbBotDiplomacyConfig) -> None:
    """Fail if the design seed or a game seed was spent by the population, Level 1 or the ladder."""
    if config.fresh_seed == config.population_seed:
        raise ValueError(f"fresh_seed {config.fresh_seed} is the population's seed")
    mine = range(config.fresh_seed_start, config.fresh_seed_start + config.fresh_seeds)
    spent = {
        "Level 1's seeds": range(config.seed_blocks * config.seeds_per_block),
        "the ladder's seeds": range(
            config.fidelity_seed_start, config.fidelity_seed_start + config.ladder_seeds
        ),
    }
    for name, used in spent.items():
        if mine.start < used.stop and used.start < mine.stop:
            raise ValueError(f"fresh game seeds {mine} overlap {name} {used}")


def fresh_design(config: DumbBotDiplomacyConfig) -> np.ndarray:
    """The fresh genomes in θ, from the population's prior and the fresh seed."""
    check_fresh(config)
    return design(config.fresh_size, config.fresh_seed, default_prior())


def fresh_episodes(config: DumbBotDiplomacyConfig) -> list[Episode]:
    """`fresh_seeds` seeds, each in every focal seat; the same games for every genome."""
    return episode_list(config.fresh_seed_start, config.fresh_seeds, config.focal_seats)


def draw_indices(config: DumbBotDiplomacyConfig, seed: int, rotation: int) -> np.ndarray:
    """Six population rows for one game, drawn with replacement; a repeat is allowed."""
    stream = generator(config.draw_seed_start + seed * len(POWERS) + rotation % len(POWERS))
    return stream.integers(0, config.population_size, size=OPPONENT_SEATS)


def drawn_opponents(config: DumbBotDiplomacyConfig, seed: int, rotation: int) -> list[DumbWeights]:
    population = design(config.population_size, config.population_seed, default_prior())
    return [weights_of(population[row]) for row in draw_indices(config, seed, rotation)]


def outcome_vector(record: GameRecord, rounds: int) -> np.ndarray:
    """`outcome_labels(rounds)` for one game; years after an early end stay NaN."""
    years = len(record.phases) // 2
    found = centres_at(record.phases, range(1, years + 1), record.focal)
    final = found[END]
    if final != record.payoff[POWERS.index(record.focal)]:
        raise ValueError(f"{record.focal}: centres_at {final} differs from the payoff")
    per_year = np.full(rounds, np.nan)
    per_year[:years] = [found[year] for year in range(1, years + 1)]
    return np.array([final, final / sum(record.payoff), *per_year])


def play_outcome(
    weights: DumbWeights, seed: int, rotation: int, config: DumbBotDiplomacyConfig
) -> tuple[np.ndarray, int, int]:
    """One game as its decision vector then its outcomes, the rounds that were zero-filled, and
    the wait cycles DumbBot broke."""
    focal = POWERS[rotation % len(POWERS)]
    opponents = None
    if config.opponents == "drawn":
        opponents = drawn_opponents(config, seed, rotation)
    record = play_game(weights, focal, seed, config, opponents=opponents)
    decisions, padded = read_record(record, config)
    vector = np.concatenate([decisions, outcome_vector(record, config.phases // 2)])
    return vector, padded, record.cycle_breaks
