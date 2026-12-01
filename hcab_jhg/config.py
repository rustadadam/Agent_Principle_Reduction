"""Everything that defines a run of the hCAB-in-the-JHG reduction.

One frozen dataclass, flat enough to override from the command line (`--seeds_per_block 128`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

STAGES = ("level1", "emulator", "relevon-files", "sweep", "fidelity", "performance")
ROSTERS = ("literature", "random-gene")


@dataclass(frozen=True)
class Config:
    stage: str = "level1"
    seats: int = 8
    rounds: int = 20
    hcab_sources: tuple[str, ...] = ("recorded",)

    # Two independent seed blocks let the Jacobian be checked against itself (gate G1).
    seed_blocks: tuple[int, ...] = (0, 1000)
    seeds_per_block: int = 64
    focal_seats: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
    steps: tuple[int, ...] = (5, 10)
    stepped_steps: tuple[int, ...] = (10, 20)

    level1_run: str = ""
    emulator_run: str = ""

    emulator_global: int = 2048
    emulator_local: int = 1024
    emulator_local_sd: float = 10.0
    emulator_seeds: int = 8
    emulator_seed_start: int = 10_000

    hidden: int = 64
    train_steps: int = 20_000
    learning_rate: float = 1e-3
    patience: int = 1_000
    holdout: float = 0.2
    fit_seed: int = 0

    # The sweep stage plays the medoid with this gene moved to each value, on Level 1's episodes.
    sweep_gene: str = "defendFriendMax"
    sweep_values: tuple[int, ...] = (100, 60, 40, 20)

    # The fidelity stage plays each recorded genome against its reduced versions. Each step holds
    # genes (`gene` at the medoid's value, `gene=value` at a value) on top of the earlier steps.
    fidelity_steps: tuple[str, ...] = (
        "initialDefense defenseUpdate",
        "defendFriendMax=100",
        "coalitionTarget=100",
        "w_centrality",
        "w_prosocial",
        "w_familiarity",
    )
    fidelity_seed_start: int = 20_000
    fidelity_seeds: int = 16
    # 0 plays every recorded genome; otherwise the first n in recorded order.
    fidelity_genomes: int = 0

    # The performance stage plays a fresh design (new seeds) in one opponent pool.
    # Design seed 0 is the exploratory design, so it is refused.
    performance_global: int = 1024
    performance_local: int = 512
    performance_design_seed: int = 1
    performance_seed_start: int = 30_000
    performance_seeds: int = 8

    # Emulator inputs the relevon-files stage fixes: `gene` at the medoid, `gene=value` at a value.
    held_params: tuple[str, ...] = ()

    # The model ID written to parameters.py and to parameter_map.py's source_model; they must match.
    model_id: str = "full"

    # With a source model, parameter_map.py is a real map from it to this model, dropping the
    # parameters this model holds and the source does not.
    source_model_id: str = ""
    source_held_params: tuple[str, ...] = ()

    workers: int = 4

    # Who sits against the focal hCAB: the recorded genomes, or genes drawn uniformly at random.
    roster: str = "literature"

    # Shrinks the run so the whole pipeline can be checked in under a minute.
    smoke: bool = False

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"unknown stage {self.stage!r}; valid stages are {', '.join(STAGES)}")
        if self.roster not in ROSTERS:
            valid = ", ".join(ROSTERS)
            raise ValueError(f"unknown roster {self.roster!r}; valid rosters are {valid}")

    def resolved(self) -> Config:
        """The config as it will actually run."""
        if not self.smoke:
            return self
        return replace(
            self,
            rounds=4,
            seeds_per_block=2,
            focal_seats=(0, 1),
            steps=(10,),
            stepped_steps=(10,),
            emulator_global=8,
            emulator_local=4,
            emulator_seeds=1,
            train_steps=50,
        )
