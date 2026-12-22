"""Metric tests on hand-built toy examples whose values are computed by hand."""

import numpy as np
import pytest

from src.evaluation import (
    bootstrap_ci,
    end_to_end_report,
    f1_from_counts,
    per_sentence_counts,
    prf,
    sentence_accuracy,
    sentiment_classification_report,
)

GOLD = [
    [(0, 1, "BATTERY#GENERAL", "positive"), (-1, -1, "LAPTOP#GENERAL", "negative")],
    [(2, 4, "DISPLAY#QUALITY", "negative")],
]
PRED = [
    [(0, 1, "BATTERY#GENERAL", "positive"), (-1, -1, "LAPTOP#PRICE", "negative")],
    [(2, 3, "DISPLAY#QUALITY", "negative"), (5, 6, "KEYBOARD#GENERAL", "neutral")],
]


def test_prf_zero_denominators():
    assert prf(0, 0, 0)["f1"] == 0.0
    assert prf(0, 3, 0)["precision"] == 0.0


def test_exact_span_extraction():
    # explicit gold spans {(0,1)}, {(2,4)}; pred {(0,1)}, {(2,3),(5,6)} -> TP=1 FP=2 FN=1
    r = end_to_end_report(GOLD, PRED)
    assert r["aspect_precision"] == pytest.approx(1 / 3)
    assert r["aspect_recall"] == pytest.approx(1 / 2)
    assert r["aspect_f1"] == pytest.approx(0.4)


def test_implicit_category_and_full_triples():
    r = end_to_end_report(GOLD, PRED)
    assert r["implicit_category_f1"] == 0.0  # LAPTOP#PRICE vs LAPTOP#GENERAL
    assert r["implicit_sentence_f1"] == 1.0  # both have an implicit aspect
    # aspect-sentiment: gold {(0,1,pos),(-1,-1,neg)},{(2,4,neg)}; pred {(0,1,pos),(-1,-1,neg)},{(2,3,neg),(5,6,neu)}
    assert r["aspect_sentiment_f1"] == pytest.approx(2 * 2 / (2 * 2 + 2 + 1))
    # full triples: only (0,1,BATTERY#GENERAL,positive) matches -> TP=1 FP=3 FN=2
    assert r["acs_f1"] == pytest.approx(2 / (2 + 3 + 2))
    assert r["sentence_accuracy"] == 0.0


def test_empty_prediction_sets():
    r = end_to_end_report(GOLD, [[], []])
    assert r["acs_precision"] == 0.0 and r["acs_recall"] == 0.0 and r["acs_f1"] == 0.0
    assert sentence_accuracy([[]], [[]]) == 1.0


def test_perfect_prediction():
    r = end_to_end_report(GOLD, GOLD)
    assert r["acs_f1"] == 1.0 and r["sentence_accuracy"] == 1.0


def test_duplicates_do_not_count_twice():
    dup = [[GOLD[0][0], GOLD[0][0]], []]
    c = per_sentence_counts(GOLD, dup, "acs")
    assert c.tolist() == [[1, 0, 1], [0, 0, 1]]


def test_sentiment_report():
    r = sentiment_classification_report(
        ["positive", "negative", "neutral", "positive"], ["positive", "positive", "neutral", "positive"]
    )
    assert r["accuracy"] == 0.75
    assert r["confusion_matrix"][0] == [0, 0, 1]  # gold negative predicted positive
    assert r["per_class"]["positive"]["precision"] == pytest.approx(2 / 3)
    assert r["macro_f1"] == pytest.approx((0 + 1 + 0.8) / 3)


def test_bootstrap_identical_systems_and_ci_contains_point():
    c = per_sentence_counts(GOLD * 20, PRED * 20, "acs")
    out = bootstrap_ci({"a": c, "b": c.copy()}, n_resamples=200, seed=1)
    assert out["a"]["low"] <= out["a"]["f1"] <= out["a"]["high"]
    assert out["a - b"]["diff"] == 0.0 and out["a - b"]["p_not_better"] == 1.0
    assert f1_from_counts(np.zeros((3, 3))) == 0.0


def test_error_matching_is_deterministic_and_exhaustive():
    from src.error_analysis import match_sentence

    gold = [(0, 1, "A#B", "positive"), (3, 5, "C#D", "negative"), (-1, -1, "E#F", "neutral")]
    pred = [(0, 1, "A#B", "negative"), (3, 4, "C#D", "negative"), (7, 8, "G#H", "positive")]
    errs = match_sentence(gold, pred)
    types = sorted(e["type"] for e in errs)
    # (0,1) polarity matches another aspect's gold polarity -> association error
    assert types == sorted(
        [
            "Wrong aspect-sentiment association",
            "Incorrect aspect boundary",
            "Missed implicit aspect",
            "False-positive aspect",
        ]
    )
    # every residual triple consumed exactly once
    assert sum(e["gold"] is not None for e in errs) == 3 and sum(e["pred"] is not None for e in errs) == 3
    assert match_sentence(gold, gold) == []


def test_missed_additional_label():
    from src.error_analysis import match_sentence

    gold = [(1, 2, "A#B", "positive"), (1, 2, "A#C", "positive")]
    errs = match_sentence(gold, [(1, 2, "A#B", "positive")])
    assert [e["type"] for e in errs] == ["Missed additional label"]
