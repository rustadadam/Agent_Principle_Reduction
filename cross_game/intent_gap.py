"""Exploratory: what is the genome and what the translator carries. No I/O.

The ceiling reads the primary run's `games.csv`. The intent gap reads the recorder's output
(`intent_records.npz` of the `cross-game-replay-recorded` run): per game, the focal seat's
delivered and realised rows per round.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cross_game.distance import performance_distance
from cross_game.gate import half_means, split_half_ceiling
from cross_game.mantel import mantel_r


def half_distance_agreement(games: pd.DataFrame) -> float:
    """Mantel r between the performance distance matrices of the two seed halves.

    Each half is a mean over about half the seeds, so this is the distance statistic's own
    reproducibility at half the data; a link to another measure cannot be expected to exceed it by
    much.
    """
    first, second, _, _ = half_means(games)
    matrices = [
        performance_distance(half.rename("score").rename_axis("genome").reset_index())
        for half in (first, second)
    ]
    return mantel_r(*matrices)


def performance_ceiling(games: pd.DataFrame, floor: float) -> dict:
    """The split-half ceiling of centre share (stage 2's `reliability`, via the pilot's gate) and
    the half-against-half Mantel r of the performance distance."""
    return {
        **split_half_ceiling(games, floor),
        "half_mantel_r": half_distance_agreement(games),
    }


# Slot columns of one recorded round (see `dip_play.focal_record`): intended, delivered, realised.
INTENDED, DELIVERED, REALISED = 0, 1, 2


def game_slot_totals(records: np.ndarray, seats: np.ndarray) -> pd.DataFrame:
    """Per game, summed over its rounds, how much of each slot the realised orders carried.

    `records` is (games, rounds, 3, seats) with NaN after a game's last round; `seats[i]` is game
    i's focal seat (its own column is the keep slot). Per round and target, the help carried is the
    smaller of the delivered and the realised positive weight, and the hurt carried the same on the
    negative side. `keep_gain` is the keep the orders added beyond what was delivered: the slots
    that could not be filled and fell back to keep, counted as their own category. A game with no
    record has NaN totals.
    """
    delivered, realised = records[:, :, DELIVERED, :], records[:, :, REALISED, :]
    own = (np.arange(delivered.shape[-1])[None, :] == seats[:, None])[:, None, :]
    aimed = ~own
    totals = {}
    for name, sign in (("help", 1.0), ("hurt", -1.0)):
        want, got = np.clip(sign * delivered, 0, None), np.clip(sign * realised, 0, None)
        totals[f"{name}_delivered"] = np.nansum(np.where(aimed, want, 0), axis=(1, 2))
        carried = np.where(aimed, np.minimum(want, got), 0)
        totals[f"{name}_carried"] = np.nansum(carried, axis=(1, 2))
    gain = np.clip(realised - delivered, 0, None)
    totals["keep_gain"] = np.nansum(np.where(own, gain, 0), axis=(1, 2))
    frame = pd.DataFrame(totals)
    frame.loc[np.isnan(records).all(axis=(1, 2, 3)), :] = np.nan
    return frame


def genome_slot_shares(totals: pd.DataFrame, genomes: pd.Series) -> pd.DataFrame:
    """One row per genome: the share of its delivered help carried as help, of its delivered hurt
    carried as hurt, and the share of all it aimed at others that fell back to keep.

    Each is a ratio of sums over the genome's games, so a game that aimed more counts for more. A
    genome that never aimed at help (or hurt) has NaN for that share, not 0.
    """
    sums = totals.groupby(genomes.to_numpy()).sum(min_count=1)
    aimed = sums["help_delivered"] + sums["hurt_delivered"]
    help_aimed = sums["help_delivered"].where(sums["help_delivered"] > 0)
    hurt_aimed = sums["hurt_delivered"].where(sums["hurt_delivered"] > 0)
    shares = pd.DataFrame({
        "help_share": sums["help_carried"] / help_aimed,
        "hurt_share": sums["hurt_carried"] / hurt_aimed,
        "keep_fallback_share": sums["keep_gain"] / aimed.where(aimed > 0),
    })
    shares.index.name = "population_row"
    return shares.reset_index()
