"""The primary run needs the pinned sample, no lost game, and its slow games logged."""

import time

import pandas as pd
import pytest
from core.data.local import write_derived
from cross_game.config import CrossGameConfig
from cross_game.performance_stage import genome_means, read_sample
from cross_game.watch import Watch, collect


def test_a_sample_whose_hash_is_not_the_pinned_one_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("PHD_DATA", str(tmp_path))
    table = pd.DataFrame({"population_row": [1], "gene_str": ["genes_1"]})
    write_derived(table, "cross-game-hcab-sample")
    with pytest.raises(ValueError, match="sample hash mismatch"):
        read_sample(CrossGameConfig())


def test_genome_means_count_failed_games_and_average_the_rest():
    games = pd.DataFrame({
        "population_row": [5, 5, 5, 9],
        "final_centres": [4.0, 2.0, float("nan"), 6.0],
        "centre_share": [0.4, 0.2, float("nan"), 0.6],
        "failed": [False, False, True, False],
    })
    means = genome_means(games).set_index("population_row")
    assert means.loc[5, "games"] == 3
    assert means.loc[5, "failed"] == 1
    assert means.loc[5, "centre_share"] == pytest.approx(0.3)
    assert means.loc[9, "final_centres"] == 6.0


def _slow_on_two(job: int) -> dict:
    time.sleep(1.5 if job == 2 else 0.0)
    return {"job": job}


@pytest.mark.parametrize("workers", [1, 2])
def test_a_slow_game_is_logged_and_still_returned_in_job_order(workers):
    lines: list[str] = []
    watch = Watch(lines.append, every=100, timeout_s=0.1)
    rows = collect([0, 1, 2, 3], _slow_on_two, workers, lambda job: f"job={job}", watch)
    assert [row["job"] for row in rows] == [0, 1, 2, 3]
    assert any("job=2" in line and ("took" in line or "still running" in line) for line in lines)
