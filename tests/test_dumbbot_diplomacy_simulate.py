"""One simulated game: the same seed gives the same record, and an illegal order is never played.

Games are two phases long (one year) so the real engine stays cheap.
"""

import pytest
from arena.crossplay.dumbbot.constants import DEFAULT_WEIGHTS
from arena.games.diplomacy.translator import position_from_game
from diplomacy import Game
from dumbbot_diplomacy.config import DumbBotDiplomacyConfig
from dumbbot_diplomacy.simulate import check_orders, play_game, run_episodes

CONFIG = DumbBotDiplomacyConfig(phases=2)
SHIFTED = DEFAULT_WEIGHTS._replace(spring_proximity_attack_weight=1200.0, play_alternative=0.7)


def test_same_seed_and_weights_give_the_same_record():
    first = play_game(SHIFTED, "FRANCE", 3, CONFIG)
    second = play_game(SHIFTED, "FRANCE", 3, CONFIG)
    assert first == second
    assert [phase["phase"] for phase in first.phases] == ["S1901M", "F1901M"]


def test_run_episodes_seats_the_focal_by_rotation():
    records = run_episodes(DEFAULT_WEIGHTS, [0], 8, CONFIG)  # 8 % 7 = 1, the second power
    assert [record.focal for record in records] == ["ENGLAND"]


def test_an_illegal_order_raises():
    position = position_from_game(Game())
    with pytest.raises(ValueError, match="illegal order"):
        check_orders(position, "FRANCE", ["A PAR - MOS", "A MAR H", "F BRE H"])
