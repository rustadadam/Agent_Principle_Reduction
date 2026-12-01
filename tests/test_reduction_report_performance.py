import pandas as pd
from reduction.report_performance import seed_spread, verdicts


def _tables(behaviour=0.95, genes=0.85, give=0.90, take=0.70, loss=0.0):
    r2 = pd.DataFrame([
        ("literature", "behaviour", "ridge", behaviour),
        ("literature", "genes", "ridge", genes),
        # Boosted rows that would flip P1 if verdicts read them: P1 is registered on ridge.
        ("literature", "behaviour", "boosted", 0.10),
        ("literature", "genes", "boosted", 0.99),
        ("random-gene", "behaviour", "ridge", 0.0),
        ("random-gene", "genes", "ridge", 0.9),
    ], columns=["pool", "predictors", "model", "r2"])
    single = pd.DataFrame([
        ("literature", "give", "give", give),
        ("literature", "give_to_last_givers", "give", give - 0.3),
        ("literature", "take", "take", take),
        ("literature", "take_from_richer", "take", take - 0.3),
        ("random-gene", "give", "give", 0.0),
        ("random-gene", "take", "take", 0.9),
    ], columns=["pool", "feature", "side", "r2"])
    gene_drop = pd.DataFrame([
        ("literature", "defendFriendMultiplier", loss),
        ("literature", "minKeep", 0.5),
        ("random-gene", "defendFriendMultiplier", 0.5),
    ], columns=["pool", "gene", "loss"])
    return r2, single, gene_drop


def test_p1_needs_both_the_floor_and_the_gap():
    # 0.95 vs 0.85: floor met, gap 0.10 >= 0.05.
    assert verdicts(*_tables())["P1"]["passed"]
    # 0.89 is under the 0.90 floor even though the gap is large.
    assert not verdicts(*_tables(behaviour=0.89, genes=0.5))["P1"]["passed"]
    # 0.95 vs 0.92: floor met, gap 0.03 < 0.05.
    assert not verdicts(*_tables(behaviour=0.95, genes=0.92))["P1"]["passed"]


def test_p1_thresholds_are_inclusive():
    # Exactly 0.90 and exactly 0.05 ahead of genes pass.
    assert verdicts(*_tables(behaviour=0.90, genes=0.85))["P1"]["passed"]


def test_p2_compares_best_give_with_best_take_by_point_two():
    # 0.90 - 0.70 = 0.20 passes; 0.90 - 0.75 = 0.15 fails.
    assert verdicts(*_tables(give=0.90, take=0.70))["P2"]["passed"]
    result = verdicts(*_tables(give=0.90, take=0.75))["P2"]
    assert not result["passed"]
    assert result["best_give"] == "give" and result["best_take"] == "take"


def test_p3_needs_loss_under_one_hundredth():
    assert verdicts(*_tables(loss=0.009))["P3"]["passed"]
    assert not verdicts(*_tables(loss=0.01))["P3"]["passed"]


def test_verdicts_ignore_the_random_gene_pool():
    # The random-gene rows are built to fail every prediction; the native pool still passes.
    result = verdicts(*_tables())
    assert all(entry["passed"] for entry in result.values())


def test_seed_spread_is_zero_for_a_constant_and_hand_computed_otherwise():
    rows = [("literature", seed, 0.9, 0.1, 0.2, 0.3, 0.0) for seed in range(3)]
    rows += [("random-gene", seed, value, 0.1, 0.2, 0.3, 0.0)
             for seed, value in enumerate([0.8, 0.9, 1.0])]
    table = pd.DataFrame(rows, columns=[
        "pool", "seed", "behaviour_ridge", "genes_ridge", "p1_gap", "p2_gap", "p3_loss",
    ])
    spread = seed_spread(table).set_index(["pool", "quantity"])
    assert spread.loc[("literature", "behaviour_ridge"), "sd"] == 0.0
    row = spread.loc[("random-gene", "behaviour_ridge")]
    # mean 0.9; sample SD of 0.8, 0.9, 1.0 is 0.1.
    assert abs(row["mean"] - 0.9) < 1e-12 and abs(row["sd"] - 0.1) < 1e-12
    assert row["min"] == 0.8 and row["max"] == 1.0
