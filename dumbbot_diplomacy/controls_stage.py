"""The controls stage: play each control in the focal seat on the fresh pool's games.

This is the I/O edge of the controls: it plays them and writes `controls.npz`. A control meets the
same six default DumbBots in the same games as pool A, so its behaviour vector is read on the same
footing as a pool genome's. `play` is an argument so a test can run it without the engine.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np
from arena.crossplay.dumbbot.constants import DEFAULT_WEIGHTS, DumbWeights
from arena.games.diplomacy.reading import POWERS
from core.metrics import MetricLog, eval_file
from core.run import Run

from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.controls import CONTROLS
from dumbbot_diplomacy.measure import Play, coordinate_labels, measure, read_record, watch_of
from dumbbot_diplomacy.pools import fresh_episodes, outcome_labels, outcome_vector
from dumbbot_diplomacy.simulate import play_game

CONTROLS_FILE = "controls.npz"


def play_control(
    control: str, weights: DumbWeights, seed: int, rotation: int, config: DumbBotDiplomacyConfig
) -> tuple[np.ndarray, int, int]:
    """One game with `control` in the focal seat: its decision vector then its outcomes, the
    rounds zero-filled, and the wait cycles DumbBot broke."""
    focal = POWERS[rotation % len(POWERS)]
    record = play_game(weights, focal, seed, config, control=control)
    decisions, padded = read_record(record, config)
    vector = np.concatenate([decisions, outcome_vector(record, config.phases // 2)])
    return vector, padded, record.cycle_breaks


def control_play(control: str) -> Play:
    """`play_control` for one control, in the shape `measure` takes (picklable for workers)."""
    return partial(play_control, control)


def game_count(config: DumbBotDiplomacyConfig) -> int:
    """Games the stage plays: every control on every fresh game."""
    return len(CONTROLS) * len(fresh_episodes(config))


def run_dip_controls(
    config: DumbBotDiplomacyConfig,
    run: Run,
    plays: Callable[[str], Play] = control_play,
) -> None:
    """Write `controls.npz`: each control's games as a decision vector then the outcomes."""
    if config.opponents != "default":
        raise ValueError("controls play against six default DumbBots; set opponents default")
    episodes = fresh_episodes(config)
    log = MetricLog(run.file(eval_file("controls")))
    names, values, padded, breaks = list(CONTROLS), [], [], []
    for name in names:
        played = measure(
            [DEFAULT_WEIGHTS], episodes, config, config.workers, plays(name), watch_of(config, log)
        )
        values.append(played.values[0])
        padded.append(played.padded[0])
        breaks.append(played.cycle_breaks[0])
        log.log(kind="control", control=name, n_games=len(episodes),
                padded_rounds=int(played.padded.sum()), cycle_breaks=int(played.cycle_breaks.sum()))
    rounds = config.phases // 2
    np.savez(
        run.file(CONTROLS_FILE),
        controls=np.array(names),
        episodes=np.array(episodes),
        labels=np.array(coordinate_labels(rounds) + outcome_labels(rounds)),
        values=np.stack(values),
        padded=np.stack(padded),
        cycle_breaks=np.stack(breaks),
    )
