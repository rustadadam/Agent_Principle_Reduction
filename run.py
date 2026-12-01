"""Run one stage of the hCAB-in-the-JHG principle reduction.

    uv run python projects/middle-school-is-enough/principle-reduction/run.py --smoke
    uv run python projects/middle-school-is-enough/principle-reduction/run.py --seeds_per_block 128
    uv run python projects/middle-school-is-enough/principle-reduction/run.py --stage emulator \
        --level1_run <level1 run>
    uv run python projects/middle-school-is-enough/principle-reduction/run.py \
        --stage relevon-files --emulator_run <emulator run> \
        --held_params initialDefense defenseUpdate defendFriendMax=100 \
        --model_id model_without_threat_tracking_and_defend_cap
    # with a real map from a source model: add --source_model_id <id> --source_held_params <genes>
    uv run python projects/middle-school-is-enough/principle-reduction/run.py --stage sweep \
        --level1_run <level1 run> --emulator_run <emulator run> --sweep_gene defendFriendMax
    uv run python projects/middle-school-is-enough/principle-reduction/run.py --stage fidelity \
        --level1_run <level1 run>
    uv run python projects/middle-school-is-enough/principle-reduction/run.py --stage performance \
        --level1_run <level1 run> --roster random-gene
    # DumbBot in Diplomacy: Level 1 (the smoke also plays each focal seat once)
    uv run python projects/middle-school-is-enough/principle-reduction/run.py \
        --stage dip-level1 --smoke
    # DumbBot in Diplomacy: the fidelity ladder (needs --ladder_order from Level 1's loadings)
    uv run python projects/middle-school-is-enough/principle-reduction/run.py \
        --stage dip-fidelity --level1_run <dip-level1 run> --ladder_order <11 knob names>
    # DumbBot in Diplomacy: a fresh pool, A (--opponents default) or B (--opponents drawn)
    uv run python projects/middle-school-is-enough/principle-reduction/run.py \
        --stage dip-performance --opponents default
    # DumbBot in Diplomacy: the two controls on pool A's games
    uv run python projects/middle-school-is-enough/principle-reduction/run.py \
        --stage dip-controls
    # Cross-game test (JHG principles against Diplomacy performance)
    uv run python projects/middle-school-is-enough/principle-reduction/run.py \
        --stage cross-game --smoke
    # Cross-game pilot: hCAB genomes in Diplomacy through the translator, cost and ceiling gate
    uv run python projects/middle-school-is-enough/principle-reduction/run.py \
        --stage cross-game-pilot --smoke
    # Cross-game primary run: the fixed sample's 200 genomes x 63 Diplomacy games (an ORC job)
    uv run python projects/middle-school-is-enough/principle-reduction/run.py \
        --stage cross-game-performance --smoke
    # Cross-game controls: jhg-random and always-defect in the JHG and in Diplomacy (63 games each)
    uv run python projects/middle-school-is-enough/principle-reduction/run.py \
        --stage cross-game-controls --smoke
    # Cross-game registered test: Mantel r of JHG principle distance against Diplomacy distance
    uv run python projects/middle-school-is-enough/principle-reduction/run.py \
        --stage cross-game-primary
    # Cross-game control placement: the controls' principle distance to the real genomes (seconds)
    uv run python projects/middle-school-is-enough/principle-reduction/run.py \
        --stage cross-game-placement
    # Cross-game exploratory: the primary run's split-half ceiling (seconds)
    uv run python projects/middle-school-is-enough/principle-reduction/run.py \
        --stage cross-game-intent-gap
    # Cross-game sample: the fixed 200 hCAB genomes and their JHG footprints (local, seconds)
    uv run python projects/middle-school-is-enough/principle-reduction/run.py \
        --stage cross-game-sample

Every run writes to `$PHD_RUNS/middle-school-is-enough/principle-reduction/<run-id>/` with the
config and git SHA that produced it. Nothing is written into the repo.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import replace

from core.config import parse_cli
from core.run import Run, track_run
from cross_game.analysis_stage import run_primary_analysis
from cross_game.build_sample import run_build_sample
from cross_game.config import CrossGameConfig
from cross_game.control_placement_stage import run_placement
from cross_game.controls_stage import run_controls
from cross_game.intent_gap_stage import run_intent_gap, run_scramble_secondary
from cross_game.performance_stage import run_primary
from cross_game.pilot_stage import run_pilot
from cross_game.stage import run_cross_game
from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.controls_stage import run_dip_controls
from dumbbot_diplomacy.fidelity_stage import run_dip_fidelity
from dumbbot_diplomacy.level1_stage import run_level1 as run_dip_level1
from dumbbot_diplomacy.performance_stage import run_dip_performance
from dumbbot_diplomacy.smoke import run_dip_smoke
from hcab_jhg.config import Config
from hcab_jhg.emulator_stage import run_emulator
from hcab_jhg.fidelity_stage import run_fidelity
from hcab_jhg.level1_stage import run_level1
from hcab_jhg.performance_stage import run_performance
from hcab_jhg.relevon_stage import run_relevon_files
from hcab_jhg.sweep_stage import run_sweep

PROJECT = "middle-school-is-enough"
EXPERIMENT = "principle-reduction"


# Stages whose smoke runs the stage itself; the others only write the resolved config.
SMOKED_STAGES = ("level1", "emulator")

STAGE_FUNCTIONS: dict[str, Callable[[Config, Run], None]] = {
    "level1": run_level1,
    "emulator": run_emulator,
    "relevon-files": run_relevon_files,
    "sweep": run_sweep,
    "fidelity": run_fidelity,
    "performance": run_performance,
}


DIP_STAGES = ("dip-level1", "dip-fidelity", "dip-performance", "dip-controls")
CROSS_GAME_STAGE = "cross-game"
CROSS_GAME_PILOT_STAGE = "cross-game-pilot"
CROSS_GAME_SAMPLE_STAGE = "cross-game-sample"
CROSS_GAME_PERFORMANCE_STAGE = "cross-game-performance"
CROSS_GAME_PRIMARY_STAGE = "cross-game-primary"
CROSS_GAME_CONTROLS_STAGE = "cross-game-controls"
CROSS_GAME_PLACEMENT_STAGE = "cross-game-placement"
CROSS_GAME_INTENT_GAP_STAGE = "cross-game-intent-gap"
CROSS_GAME_REPLAY_STAGE = "cross-game-replay-recorded"
CROSS_GAME_SCRAMBLE_STAGE = "cross-game-intent-scramble"
CROSS_GAME_SCRAMBLE_ANALYSIS_STAGE = "cross-game-scramble-secondary"
CROSS_GAME_STAGES = (
    CROSS_GAME_STAGE, CROSS_GAME_PILOT_STAGE, CROSS_GAME_SAMPLE_STAGE, CROSS_GAME_PERFORMANCE_STAGE,
    CROSS_GAME_PRIMARY_STAGE, CROSS_GAME_CONTROLS_STAGE, CROSS_GAME_PLACEMENT_STAGE,
    CROSS_GAME_INTENT_GAP_STAGE, CROSS_GAME_REPLAY_STAGE, CROSS_GAME_SCRAMBLE_STAGE,
    CROSS_GAME_SCRAMBLE_ANALYSIS_STAGE,
)


def dip_stage(args: list[str]) -> tuple[str | None, list[str]]:
    """The Diplomacy or cross-game stage named in `args` (or None), and the other arguments."""
    for index, arg in enumerate(args[:-1]):
        if arg == "--stage" and args[index + 1] in (*DIP_STAGES, *CROSS_GAME_STAGES):
            return args[index + 1], args[:index] + args[index + 2 :]
    return None, args


def stage_config(config: CrossGameConfig, stage: str) -> CrossGameConfig:
    """The two replay stages are PR 7's run with the recorder on; the scramble also swaps in the
    degraded map. Both reuse PR 7's sample, seeds and seats."""
    if stage == CROSS_GAME_REPLAY_STAGE:
        return replace(config, record=True)
    if stage == CROSS_GAME_SCRAMBLE_STAGE:
        return replace(config, record=True, degradation=config.scramble_degradation)
    return config


def main() -> None:
    stage, args = dip_stage(sys.argv[1:])
    if stage in CROSS_GAME_STAGES:
        cross_config = parse_cli(CrossGameConfig, args).resolved()
        cross_config = stage_config(cross_config, stage)
        with track_run(PROJECT, EXPERIMENT, cross_config) as run:
            if stage == CROSS_GAME_PILOT_STAGE:
                run_pilot(cross_config, run)
            elif stage in (CROSS_GAME_PERFORMANCE_STAGE, CROSS_GAME_REPLAY_STAGE,
                           CROSS_GAME_SCRAMBLE_STAGE):
                run_primary(cross_config, run)
            elif stage == CROSS_GAME_CONTROLS_STAGE:
                run_controls(cross_config, run)
            elif stage == CROSS_GAME_PLACEMENT_STAGE:
                run_placement(cross_config, run)
            elif stage == CROSS_GAME_SCRAMBLE_ANALYSIS_STAGE:
                run_scramble_secondary(cross_config, run)
            elif stage == CROSS_GAME_INTENT_GAP_STAGE:
                run_intent_gap(cross_config, run)
            elif stage == CROSS_GAME_PRIMARY_STAGE:
                run_primary_analysis(cross_config, run)
            elif stage == CROSS_GAME_SAMPLE_STAGE:
                run_build_sample(cross_config, run)
            else:
                run_cross_game(cross_config, run)
            report(run)
        return
    if stage is not None:
        dip_config = parse_cli(DumbBotDiplomacyConfig, args).resolved()
        with track_run(PROJECT, EXPERIMENT, dip_config) as run:
            if stage == "dip-fidelity":
                run_dip_fidelity(dip_config, run)
            elif stage == "dip-performance":
                run_dip_performance(dip_config, run)
            elif stage == "dip-controls":
                run_dip_controls(dip_config, run)
            else:
                if dip_config.smoke:
                    run_dip_smoke(dip_config, run)
                run_dip_level1(dip_config, run)
            report(run)
        return
    config = parse_cli(Config, args).resolved()
    with track_run(PROJECT, EXPERIMENT, config) as run:
        if not config.smoke or config.stage in SMOKED_STAGES:
            STAGE_FUNCTIONS[config.stage](config, run)
        report(run)


def report(run: Run) -> None:
    print(f"run: {run.path}")


if __name__ == "__main__":
    main()
