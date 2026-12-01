"""Everything that defines a run of the DumbBot-in-Diplomacy reduction.

One frozen dataclass, flat enough to override from the command line (`--seeds_per_block 32`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from arena.crossplay.dumbbot.constants import NEUTRAL_RULES
from arena.games.diplomacy.reading import READING_RULES

from dumbbot_diplomacy.knobs import knob_names

OPPONENT_POOLS = ("default", "drawn")


@dataclass(frozen=True)
class DumbBotDiplomacyConfig:
    # Movement phases per game; a year is two, so this must be even.
    phases: int = 30
    neutral: str = "uno"
    focal_seats: int = 7

    # Two independent seed blocks let the Jacobian be checked against itself.
    seed_blocks: int = 2
    seeds_per_block: int = 64
    population_size: int = 200
    fresh_size: int = 1000

    # Who sits against the focal DumbBot: six default DumbBots, or six drawn from the population.
    opponents: str = "default"
    keep_test: str = "country"
    # How help is read from orders: a rule of `arena.games.diplomacy.reading.READING_RULES`.
    # `split_spread` also reads an attack as help to the victim's other neighbours.
    help_rule: str = "split"
    steps: tuple[float, ...] = (0.05, 0.10)

    # Knob names, least-loaded first, written once from Level 1 run 20261124T221953Z-e9830c09
    # (`ladder_order.load_loading_order`; rule: Adam 2026-11-24; G1 waived). Never recompute it.
    # Five knobs tie at zero loading and the last two tie at 5,914; ties fall in `KNOBS` order.
    # The fidelity stage refuses an empty order.
    ladder_order: tuple[str, ...] = (
        "dumbbot_fall_strength_weight",
        "dumbbot_spring_competition_weight",
        "dumbbot_fall_competition_weight",
        "dumbbot_build_defense_weight",
        "dumbbot_remove_defense_weight",
        "dumbbot_alternative_diff_modifier",
        "dumbbot_spring_attack_weight",
        "dumbbot_spring_defense_weight",
        "dumbbot_play_alternative",
        "dumbbot_fall_attack_weight",
        "dumbbot_fall_defense_weight",
    )

    # The ladder: the population's seed, seeds per genome and step (each plays every focal seat,
    # so 9 x 7 = 63 games), the first game seed (clear of Level 1's), and the Level 1 run whose
    # kept coordinates it compares.
    population_seed: int = 0
    ladder_seeds: int = 9
    fidelity_seed_start: int = 20_000
    level1_run: str = ""

    # The fresh pools: the design's own seed (never the population's), seeds per genome (each
    # plays every focal seat, so 9 x 7 = 63 games), the first game seed (clear of Level 1's and
    # the ladder's), and the first seed of the stream that draws pool B's opponents.
    fresh_seed: int = 1
    fresh_seeds: int = 9
    fresh_seed_start: int = 40_000
    draw_seed_start: int = 1_000_000

    # Processes playing games at once; the default is one so a laptop stays usable.
    workers: int = 1

    # Diagnosis only, never a result: log every `progress_every` games, and log (never drop or
    # stop) a game running past `game_timeout_s` seconds; None leaves the watchdog off.
    progress_every: int = 500
    game_timeout_s: float | None = None

    # Shrinks the run so the whole pipeline can be checked in under a minute.
    smoke: bool = False

    def __post_init__(self) -> None:
        if self.neutral not in NEUTRAL_RULES:
            raise ValueError(f"unknown neutral rule {self.neutral!r}; known: {NEUTRAL_RULES}")
        if self.opponents not in OPPONENT_POOLS:
            raise ValueError(f"opponents must be one of {OPPONENT_POOLS}; got {self.opponents!r}")
        if self.help_rule not in READING_RULES:
            raise ValueError(f"help_rule must be one of {READING_RULES}; got {self.help_rule!r}")
        if self.ladder_order and sorted(self.ladder_order) != sorted(knob_names()):
            raise ValueError(f"ladder_order must name each knob once: {self.ladder_order}")
        if self.phases <= 0 or self.phases % 2:
            raise ValueError(f"phases must be positive and even (a year is two); got {self.phases}")

    def resolved(self) -> DumbBotDiplomacyConfig:
        """The config as it will actually run."""
        if not self.smoke:
            return self
        return replace(
            self,
            phases=4,
            focal_seats=2,
            seeds_per_block=1,
            population_size=4,
            fresh_size=4,
            steps=(0.10,),
            ladder_seeds=1,
            fresh_seeds=1,
        )
