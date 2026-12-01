"""The gene dictionary: order, names, kinds, bands, dormancy, and which genes enter MBAM."""

import re
from collections import Counter

import pytest
from arena.genome import GENE_NAMES
from hcab_jhg.genes import (
    GENES,
    band_of,
    by_name,
    by_readable,
    is_dormant,
    mbam_genes,
    readable_names,
)


def all_at(value: int) -> dict[str, int]:
    return {name: value for name in GENE_NAMES}


def test_order_matches_gene_names() -> None:
    assert [spec.name for spec in GENES] == list(GENE_NAMES)


def test_readable_names_are_unique_and_lowercase() -> None:
    readable = [spec.readable for spec in GENES]
    assert len(set(readable)) == len(readable)
    assert all(re.fullmatch(r"[a-z_]+", name) for name in readable)


def test_kind_counts() -> None:
    counts = Counter(spec.kind for spec in GENES)
    assert counts == {"continuous": 20, "stepped": 1, "banded": 2, "switch": 7, "inert": 3}


def test_module_is_the_readable_prefix() -> None:
    assert by_name("alpha").module == "group"
    assert by_name("defendFriendMax").module == "defend_friend"
    assert by_name("groupAware").module == "compare_group"
    assert by_name("pillageFury").module == "pillage"
    assert by_name("joinCoop").module == "inert"


def test_lookups_and_unknown_names() -> None:
    spec = by_name("pillageDelay")
    assert spec.readable == "pillage_earliest_round"
    assert by_readable("pillage_earliest_round") is spec
    assert (spec.kind, spec.step) == ("stepped", 10)
    assert by_name("safetyFirst").switch_at == 50
    with pytest.raises(KeyError):
        by_name("nope")
    with pytest.raises(KeyError):
        by_readable("nope")


def test_readable_names_in_order() -> None:
    assert readable_names(["alpha", "groupAware"]) == [
        "group_positive_vs_negative_ties",
        "compare_group_power",
    ]


def test_motives_follow_the_dormancy_table() -> None:
    assert by_name("pillageFury").motive == "pillagePriority"
    assert by_name("vengenceMax").motive == "vengencePriority"
    assert by_name("defendFriendMultiplier").motive == "defendFriendPriority"
    assert by_name("alpha").motive is None


def test_band_of() -> None:
    coalition = by_name("coalitionTarget")
    assert band_of(coalition, 3) == (1, 4)
    assert band_of(coalition, 80) == (80, 100)
    assert band_of(coalition, 0) == (0, 0)
    assert band_of(by_name("alpha"), 42) == (0, 100)
    assert band_of(by_name("safetyFirst"), 49) == (0, 49)
    assert band_of(by_name("safetyFirst"), 50) == (50, 100)


def test_band_of_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        band_of(by_name("alpha"), 101)
    with pytest.raises(ValueError):
        band_of(by_name("alpha"), -1)


def test_dormant_when_motive_off() -> None:
    genome = all_at(50) | {"pillagePriority": 10}
    assert is_dormant(by_name("pillageFury"), genome)
    assert not is_dormant(by_name("vengenceMax"), genome)
    assert not is_dormant(by_name("alpha"), genome)
    assert "pillageFury" not in [spec.name for spec in mbam_genes(genome)]
    assert "pillageDelay" not in [spec.name for spec in mbam_genes(genome)]


def test_all_fifty_gives_23_mbam_genes() -> None:
    genes = mbam_genes(all_at(50))
    assert len(genes) == 23
    names = [spec.name for spec in genes]
    assert names == [name for name in GENE_NAMES if name in set(names)]


def test_singleton_band_is_held() -> None:
    genome = all_at(50) | {"coalitionTarget": 0}
    assert "coalitionTarget" not in [spec.name for spec in mbam_genes(genome)]
    assert len(mbam_genes(genome)) == 22
