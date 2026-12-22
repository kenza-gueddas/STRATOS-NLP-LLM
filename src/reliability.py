"""Model reliability: confidence filtering, calibration and business impact of NLP errors.

Terminology (kept distinct on purpose):

* **score** -- the raw tuple score of a prediction (product of a softmax span
  confidence and a sigmoid label probability, see ``src/inference.py``);
* **calibrated probability** -- a score shown to match empirical correctness
  (measured here with a reliability diagram / ECE, *not* assumed);
* **measured correctness** -- whether a predicted triple is in the gold set.

Rule-based predictions carry no score: they are always retained and reported
as N/A in confidence analyses.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from models.utils import Prediction
from src.analytics import aggregate, compare_rankings
from src.evaluation import prf


def filter_by_score(preds: Sequence[Sequence[Prediction]], threshold: float) -> List[List[Prediction]]:
    """Keep predictions with ``score >= threshold`` (unscored predictions are kept)."""
    return [[p for p in sp if p.score is None or p.score >= threshold] for sp in preds]


def threshold_table(
    gold: Sequence[Sequence[tuple]], preds: Sequence[Sequence[Prediction]], thresholds: Sequence[float]
) -> pd.DataFrame:
    """Retention / precision / recall / F1 of full triples for each confidence threshold.

    * retention rate = retained predictions / all predictions (NOT the share of
      gold triples recovered -- that is recall);
    * precision is measured on retained triples; recall against all gold triples.
    """
    n_all = sum(len({p.triple() for p in sp}) for sp in preds)
    rows = []
    for t in thresholds:
        kept = filter_by_score(preds, t)
        tp = fp = fn = 0
        n_kept = 0
        for g, sp in zip(gold, kept):
            ps, gs = {p.triple() for p in sp}, set(g)
            n_kept += len(ps)
            tp += len(ps & gs)
            fp += len(ps - gs)
            fn += len(gs - ps)
        m = prf(tp, fp, fn)
        rows.append(
            {
                "threshold": t,
                "retained": n_kept,
                "excluded": n_all - n_kept,
                "retention_rate": n_kept / n_all if n_all else 0.0,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
            }
        )
    return pd.DataFrame(rows)


def select_operational_threshold(table: pd.DataFrame, precision_target: float) -> Dict[str, float]:
    """Smallest threshold reaching ``precision_target`` on validation, else the F1-maximising one."""
    ok = table[table["precision"] >= precision_target]
    if len(ok):
        row = ok.sort_values("threshold").iloc[0]
        rule = f"smallest threshold with validation precision >= {precision_target:.2f}"
    else:
        row = table.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]
        rule = "precision target unreachable -> F1-maximising threshold"
    return {"threshold": float(row["threshold"]), "rule": rule}


def calibration(gold: Sequence[Sequence[tuple]], preds: Sequence[Sequence[Prediction]], n_bins: int = 10) -> Dict:
    """Reliability diagram data and Expected Calibration Error of tuple scores vs. correctness."""
    scores, correct = [], []
    for g, sp in zip(gold, preds):
        gs = set(g)
        for p in sp:
            if p.score is not None:
                scores.append(p.score)
                correct.append(p.triple() in gs)
    if not scores:
        return {"ece": None, "bins": []}
    s, c = np.array(scores), np.array(correct, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    bins, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & ((s < hi) if hi < 1 else (s <= hi))
        if m.sum() == 0:
            continue
        acc, conf = c[m].mean(), s[m].mean()
        ece += m.mean() * abs(acc - conf)
        bins.append(
            {"bin_low": lo, "bin_high": hi, "n": int(m.sum()), "mean_score": float(conf), "accuracy": float(acc)}
        )
    return {"ece": float(ece), "bins": bins, "n": len(scores)}


def business_impact(
    gold_preds: Sequence[Sequence[Prediction]],
    model_preds: Sequence[Sequence[Prediction]],
    universe: Sequence[str],
    k: int = 3,
    level: str = "category",
) -> Dict[str, object]:
    """Compare gold-based and prediction-based priority rankings on the same sentences."""
    g = aggregate(gold_preds, level=level, universe=universe)
    p = aggregate(model_preds, level=level, universe=universe)
    return compare_rankings(g, p, k=k, universe=universe)


def error_effects(gold: Sequence[Sequence[tuple]], preds: Sequence[Sequence[Prediction]]) -> Dict[str, int]:
    """Count the error types that distort aggregated priorities (FP / FN by polarity and aspect type)."""
    out = {"false_positive": 0, "false_negative": 0, "missed_implicit": 0, "polarity_flip": 0}
    for g, sp in zip(gold, preds):
        gs, ps = set(g), {p.triple() for p in sp}
        out["false_positive"] += len(ps - gs)
        out["false_negative"] += len(gs - ps)
        out["missed_implicit"] += sum(1 for t in gs - ps if t[0] < 0)
        g_pol = {(t[0], t[1], t[2]): t[3] for t in gs}
        out["polarity_flip"] += sum(
            1 for t in ps - gs if (t[0], t[1], t[2]) in g_pol and g_pol[(t[0], t[1], t[2])] != t[3]
        )
    return out
