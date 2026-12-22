"""Tests for aggregation, priority scores, rank comparison and confidence filtering."""

import math

import pytest

from models.utils import Prediction
from src.analytics import aggregate, compare_rankings, insight_text, quadrants, rank_priorities
from src.reliability import calibration, filter_by_score, select_operational_threshold, threshold_table


def P(sid, cat, senti, span=(0, 1), score=None):
    return Prediction(sid, "x y z", None if span is None else "x", span, cat, senti, span is None, score, "m")


PREDS = [
    [P("s1", "BATTERY#GENERAL", "negative"), P("s1", "DISPLAY#GENERAL", "positive", (2, 3))],
    [P("s2", "BATTERY#GENERAL", "negative"), P("s2", "LAPTOP#GENERAL", "negative", None)],
    [P("s3", "DISPLAY#GENERAL", "positive")],
]


def test_priority_score_definition():
    df = aggregate(PREDS).set_index("category")
    # 5 mentions in total, 2 negative battery mentions -> 100 * 2 / 5 = 40
    assert df.loc["BATTERY#GENERAL", "priority"] == pytest.approx(40.0)
    assert df.loc["BATTERY#GENERAL", "priority"] == pytest.approx(
        100 * df.loc["BATTERY#GENERAL", "share"] * df.loc["BATTERY#GENERAL", "negative_rate"]
    )
    assert df.loc["DISPLAY#GENERAL", "negative_rate"] == 0.0
    assert df.loc["BATTERY#GENERAL", "sentences"] == 2


def test_zero_denominators_and_universe():
    df = aggregate([[], []], universe=["BATTERY#GENERAL"])
    row = df.iloc[0]
    assert row["mentions"] == 0 and row["negative_rate"] == 0.0 and row["priority"] == 0.0 and row["share"] == 0.0


def test_duplicate_predictions_counted_once():
    dup = [[P("s1", "BATTERY#GENERAL", "negative"), P("s1", "BATTERY#GENERAL", "negative")]]
    assert aggregate(dup).iloc[0]["mentions"] == 1


def test_min_support_and_quadrants():
    df = aggregate(PREDS)
    assert list(rank_priorities(df, min_support=2)["category"]) == ["BATTERY#GENERAL", "DISPLAY#GENERAL"]
    q = quadrants(df, min_support=2).set_index("category")
    assert q.loc["LAPTOP#GENERAL", "quadrant"] == "Low support"
    assert q.loc["BATTERY#GENERAL", "quadrant"] == "Frequent pain point"
    assert "66.7%" in insight_text(df, "BATTERY#GENERAL")


def test_rank_comparison_identical_and_ties():
    df = aggregate(PREDS)
    r = compare_rankings(df, df, k=2)
    assert r["spearman_rho"] == pytest.approx(1.0) and r["top2_overlap"] == 1.0 and r["mean_abs_diff"] == 0.0


def test_rank_comparison_missing_category_gets_zero_and_undefined_rho():
    gold = aggregate(PREDS)
    pred = aggregate([[P("s1", "DISPLAY#GENERAL", "negative")]])
    r = compare_rankings(gold, pred, k=1)
    t = r["table"].set_index("category")
    assert t.loc["BATTERY#GENERAL", "pred_priority"] == 0.0  # absent from predictions, kept with 0
    assert r["n_categories"] == 3
    const = compare_rankings(aggregate([[]], universe=["A#B", "C#D"]), gold)
    assert const["spearman_rho"] is None  # constant ranking -> undefined


def test_confidence_filtering_and_threshold_table():
    preds = [[P("s1", "A#B", "negative", score=0.9), P("s1", "C#D", "negative", score=0.2)]]
    gold = [[(0, 1, "A#B", "negative")]]
    assert len(filter_by_score(preds, 0.5)[0]) == 1
    tab = threshold_table(gold, preds, [0.0, 0.5, 0.95]).set_index("threshold")
    assert tab.loc[0.0, "precision"] == 0.5 and tab.loc[0.5, "precision"] == 1.0
    assert tab.loc[0.5, "retention_rate"] == 0.5 and tab.loc[0.95, "recall"] == 0.0
    assert select_operational_threshold(tab.reset_index(), 0.9)["threshold"] == 0.5
    unscored = [[P("s1", "A#B", "negative")]]
    assert len(filter_by_score(unscored, 0.99)[0]) == 1  # rule-based outputs are never dropped
    cal = calibration(gold, preds, n_bins=2)
    assert math.isclose(cal["ece"], 0.5 * abs(0 - 0.2) + 0.5 * abs(1 - 0.9))
