"""Everything that defines a run of the cross-game test (JHG principles, Diplomacy performance).

One frozen dataclass, flat enough to override from the command line (`--genome_count 50`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from arena.games.diplomacy.reading import READING_RULES

PERFORMANCES = ("centre_share",)


@dataclass(frozen=True)
class CrossGameConfig:
    source_game: str = "jhg"
    target_game: str = "diplomacy"

    # hCAB genomes sampled from the fresh population, and the draws of the two statistics.
    genome_count: int = 200
    scramble_draws: int = 1000
    bootstrap_draws: int = 2000
    seed: int = 0

    # How help is read from Diplomacy orders: a rule of `READING_RULES`.
    help_reading: str = "split"
    # What Diplomacy performance is measured as.
    performance: str = "centre_share"

    # The pilot: hCAB genomes from the stage 1 fresh population (its run and its Level 1 run, which
    # holds the medoid they move around), games per genome (7 seats x 9 seeds), the first game
    # seed (clear of every earlier block), and the split-half ceiling below which the stage stops.
    population_run: str = "20261124T182621Z-11c565e0"
    level1_run: str = "20261119T160532Z-4d691435"
    pilot_genomes: int = 10
    pilot_games: int = 63
    pilot_seed_start: int = 50_000
    gate_floor: float = 0.10

    # The primary run: every genome of the fixed sample plays `primary_games` games from
    # `primary_seed_start`. `sample_hash` pins the sample's content so a changed table is refused.
    primary_games: int = 63
    primary_seed_start: int = 50_000
    sample_hash: str = "25ca7cfc0a006586"

    # The controls play `primary_games` games each from this seed block, clear of every earlier one.
    control_seed_start: int = 60_000

    # The registered analysis reads this primary run's `genome_means.csv`; its seed streams are
    # `seed` (link scramble), `seed + 1` (genome bootstrap) and `seed + 2` (binned scatter bands).
    performance_run: str = "20261130T185046Z-1b2379e6"
    scatter_bins: int = 10

    # The control placement reads the controls run's tables and stage 2's native control run, whose
    # Diplomacy opponents were default DumbBots.
    controls_run: str = "20261130T193623Z-c96b3dcb"
    native_controls_run: str = "20261126T174010Z-32ea0b80"

    # Diplomacy through the translator: a game is `rounds` years of `phases_per_round` movement
    # phases, and each game's six opponents are drawn (stream starting at `draw_seed_start`) from
    # the recorded hCAB genomes.
    rounds: int = 15
    phases_per_round: int = 2
    draw_seed_start: int = 2_000_000

    # Processes playing games at once; the default is one so a laptop stays usable.
    workers: int = 1

    # Diagnosis only, never a result: log every `progress_every` games, and log (never drop or
    # stop) a game running past `game_timeout_s` seconds; None leaves the slow-game lines off.
    progress_every: int = 500
    game_timeout_s: float | None = None

    # The recorder: with `record` on, each game also keeps its focal seat's intended, delivered
    # and realised rows per round (`intent_records.npz`). `degradation` is an `arena.degrade` preset
    # applied to every seat's intent ("none" is PR 7's honest map); `scramble_degradation` is the
    # preset the intent-scramble stage swaps in (the transfer project's degraded map: each seat's
    # intent slots are permuted across targets each round, amounts kept).
    record: bool = False
    degradation: str = "none"
    scramble_degradation: str = "targeting-per-round"

    # The intent-gap and secondary analyses read these runs of the two replay stages (set once
    # they have run on the cluster).
    recorded_run: str = ""
    scramble_run: str = ""

    stage: str = "smoke"

    # Shrinks the run so the whole pipeline can be checked in under a minute.
    smoke: bool = False

    def __post_init__(self) -> None:
        if self.help_reading not in READING_RULES:
            raise ValueError(f"help_reading must be in {READING_RULES}; got {self.help_reading!r}")
        if self.performance not in PERFORMANCES:
            raise ValueError(f"performance must be one of {PERFORMANCES}; got {self.performance!r}")

    def resolved(self) -> CrossGameConfig:
        """The config as it will actually run."""
        if not self.smoke:
            return self
        return replace(
            self, genome_count=4, scramble_draws=10, bootstrap_draws=10,
            pilot_genomes=3, pilot_games=14, primary_games=14, rounds=2, progress_every=5,
        )
