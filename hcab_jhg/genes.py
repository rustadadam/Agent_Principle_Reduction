"""hCAB's 33 genes: readable names, kinds, bands, motives, and which ones MBAM may move.

Classified by reading `jhg/gene_agent.py` (`GeneAgent3`). Pure data and lookups; no I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Kind = Literal["continuous", "stepped", "banded", "switch", "inert"]

SWITCH_AT = 50
STEP = 10
FULL_BAND = ((0, 100),)
SWITCH_BANDS = ((0, SWITCH_AT - 1), (SWITCH_AT, 100))
# Modules whose readable-name prefix is two words.
WHOLE_MODULES = ("defend_friend", "compare_group")


@dataclass(frozen=True)
class GeneSpec:
    name: str  # the `GeneAgent3` name
    readable: str
    module: str
    kind: Kind
    bands: tuple[tuple[int, int], ...]  # inclusive
    switch_at: int | None
    step: int | None
    motive: str | None  # the switch gene that turns this gene's motive on, if any
    governs: str


def module_of(readable: str) -> str:
    for whole in WHOLE_MODULES:
        if readable.startswith(whole + "_"):
            return whole
    return readable.split("_", 1)[0]


def spec(
    name: str,
    readable: str,
    kind: Kind,
    governs: str,
    bands: tuple[tuple[int, int], ...] | None = None,
    motive: str | None = None,
) -> GeneSpec:
    if bands is None:
        bands = SWITCH_BANDS if kind == "switch" else FULL_BAND
    return GeneSpec(
        name=name,
        readable=readable,
        module=module_of(readable),
        kind=kind,
        bands=bands,
        switch_at=SWITCH_AT if kind == "switch" else None,
        step=STEP if kind == "stepped" else None,
        motive=motive,
        governs=governs,
    )


# In `arena.genome.GENE_NAMES` order.
GENES: tuple[GeneSpec, ...] = (
    spec("visualTrait", "inert_visual_trait", "inert",
         "Parsed, never read (the homophily path that would read it is commented out)"),
    spec("homophily", "inert_homophily", "inert",
         "Only in `get_homophily_vec`, whose caller is commented out"),
    spec("alpha", "group_positive_vs_negative_ties", "continuous",
         "Group finding maximises alpha*Q(positive ties) - (1-alpha)*Q(negative ties)"),
    spec("otherishDebtLimits", "give_tolerance_for_unreturned_gifts", "banded",
         "Debt limit = gene/25; unreturned giving past it scales gifts back; 0 disables",
         bands=((0, 0), (1, 100))),
    spec("coalitionTarget", "group_target_share_of_popularity", "banded",
         "Desired group share of total popularity; <5 -> 5%; >=80 -> adaptive mode",
         bands=((0, 0), (1, 4), (5, 79), (80, 100))),
    spec("fixedUsage", "give_flat_share_to_group", "continuous",
         "Share of tokens split evenly across the group before flexible giving"),
    spec("w_modularity", "group_score_weight_cohesion", "continuous",
         "Weight of a candidate group's modularity in its score"),
    spec("w_centrality", "group_score_weight_my_centrality", "continuous",
         "Weight of my centrality in the group"),
    spec("w_collective_strength", "group_score_weight_group_power", "continuous",
         "Weight of the group's collective strength"),
    spec("w_familiarity", "group_score_weight_familiarity", "continuous",
         "Weight of familiarity with the members"),
    spec("w_prosocial", "group_score_weight_prosociality", "continuous",
         "Weight of the members' prosociality"),
    spec("initialDefense", "keep_initial_threat_estimate", "continuous",
         "Round-0 threat = gene/100 x my popularity"),
    spec("minKeep", "keep_floor_share", "continuous",
         "Tokens always kept = gene/100 x budget"),
    spec("defenseUpdate", "keep_threat_update_rate", "continuous",
         "Threat estimate moves toward this round's attacks at rate gene/100"),
    spec("defensePropensity", "keep_caution_per_threat", "continuous",
         "Tokens kept per unit of threat, x gene/50"),
    spec("fearDefense", "keep_fear_of_outgroup_attack", "continuous",
         "Tokens kept against out-group attack on friends, x gene/50"),
    spec("safetyFirst", "keep_before_attacking", "switch",
         ">=50: kept tokens come off the attack budget first"),
    spec("pillageFury", "pillage_max_share", "continuous",
         "Raid size <= gene/100 x budget", motive="pillagePriority"),
    spec("pillageDelay", "pillage_earliest_round", "stepped",
         "No raid before round gene/10", motive="pillagePriority"),
    spec("pillagePriority", "pillage_on_and_rank", "switch",
         "<50: never raid; else ranks raid against revenge and defend-friend"),
    spec("pillageMargin", "pillage_min_gain_per_token", "continuous",
         "A target qualifies only if the gain per token exceeds gene/100",
         motive="pillagePriority"),
    spec("pillageCompanionship", "pillage_early_joint_raid_boost", "continuous",
         "Rounds < 5: predicted joint-steal ratio x(gene+100)/100", motive="pillagePriority"),
    spec("pillageFriends", "pillage_own_group_allowed", "switch",
         ">=50: own group members can be raided"),
    spec("vengenceMultiplier", "revenge_tokens_per_harm", "continuous",
         "Revenge size x gene/33", motive="vengencePriority"),
    spec("vengenceMax", "revenge_max_share", "continuous",
         "Revenge <= gene/100 x budget", motive="vengencePriority"),
    spec("vengencePriority", "revenge_on_and_rank", "switch",
         "<50: never take revenge; else ranks it"),
    spec("defendFriendMultiplier", "defend_friend_tokens_per_harm", "continuous",
         "Counter-attack size for a harmed friend x gene/33", motive="defendFriendPriority"),
    spec("defendFriendMax", "defend_friend_max_share", "continuous",
         "Counter-attack <= gene/100 x budget", motive="defendFriendPriority"),
    spec("defendFriendPriority", "defend_friend_on_and_rank", "switch",
         "<50: never defend friends; else ranks it"),
    spec("attackGoodGuys", "defend_friend_hits_good_guys", "switch",
         "<50: skip targets with a low bad-guy score"),
    spec("limitingGive", "give_cap_vs_receiver_popularity", "continuous",
         "A gift <= (their pop / my pop) x budget x gene/100"),
    spec("groupAware", "compare_group_power", "switch",
         ">=50: compares group strengths, which changes whom it raids and defends"),
    spec("joinCoop", "inert_join_coop", "inert", "Parsed, never read"),
)

_BY_NAME = {gene.name: gene for gene in GENES}
_BY_READABLE = {gene.readable: gene for gene in GENES}


def by_name(name: str) -> GeneSpec:
    if name not in _BY_NAME:
        raise KeyError(f"unknown gene name {name!r}")
    return _BY_NAME[name]


def by_readable(readable: str) -> GeneSpec:
    if readable not in _BY_READABLE:
        raise KeyError(f"unknown readable gene name {readable!r}")
    return _BY_READABLE[readable]


def readable_names(names: Sequence[str]) -> list[str]:
    return [by_name(name).readable for name in names]


def band_of(gene: GeneSpec, value: int) -> tuple[int, int]:
    """The inclusive band holding `value`; a switch has two, below and at/above its threshold."""
    for low, high in gene.bands:
        if low <= value <= high:
            return (low, high)
    raise ValueError(f"{gene.name} value {value} is outside [0, 100]")


def is_dormant(gene: GeneSpec, genome: dict[str, int]) -> bool:
    """True when the gene's motive switch is off, so its true derivative is zero."""
    return gene.motive is not None and genome[gene.motive] < SWITCH_AT


def mbam_genes(genome: dict[str, int]) -> tuple[GeneSpec, ...]:
    """Continuous, stepped and banded genes that are awake and sit in a band of width >= 1."""
    movable = []
    for gene in GENES:
        if gene.kind not in ("continuous", "stepped", "banded") or is_dormant(gene, genome):
            continue
        low, high = band_of(gene, genome[gene.name])
        if high > low:
            movable.append(gene)
    return tuple(movable)
