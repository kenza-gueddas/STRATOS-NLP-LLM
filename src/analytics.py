"""STRATOS decision-intelligence layer: aggregation, priority score and ranking comparison.

Counting convention (identical for gold annotations and model predictions):
one *mention* = one de-duplicated ``(aspect, category, sentiment)`` triple of a
sentence. For category ``a``::

    mention share(a)  = mentions(a) / total mentions
    negative rate(a)  = negative mentions(a) / mentions(a)
    priority(a)       = 100 x share(a) x negative rate(a) = 100 x negative mentions(a) / total mentions

The priority score is the contribution of ``a`` to all aspect mentions that are
negative in the analysed sample. It is **not** a measure of financial impact,
causal importance or return on investment, and the sample (Laptop-ACOS review
sentences) is not a representative market survey.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from models.utils import Prediction, display_name, entity_of

COLUMNS = [
    "category",
    "name",
    "group",
    "mentions",
    "positive",
    "neutral",
    "negative",
    "positive_rate",
    "negative_rate",
    "share",
    "priority",
    "sentences",
]


def _group_key(category: str, level: str) -> str:
    return entity_of(category) if level == "entity" else category


def aggregate(
    preds: Sequence[Sequence[Prediction]], level: str = "category", universe: Optional[Iterable[str]] = None
) -> pd.DataFrame:
    """Aggregate per-sentence predictions (or gold annotations) by category.

    Args:
        preds: Per-sentence prediction lists (common STRATOS schema).
        level: ``"category"`` (official ENTITY#ATTRIBUTE labels) or ``"entity"``
            (deterministic business grouping = the ENTITY part).
        universe: Optional fixed set of keys; absent keys get zero counts.

    Returns:
        One row per key, sorted by decreasing priority then mentions.
    """
    counts: Dict[str, Dict[str, float]] = {}
    sent_sets: Dict[str, set] = {}
    seen = set()
    for sent_preds in preds:
        for p in sent_preds:
            t = (p.sentence_id, p.triple())
            if t in seen:
                continue
            seen.add(t)
            key = _group_key(p.category, level)
            c = counts.setdefault(key, {"positive": 0, "neutral": 0, "negative": 0})
            c[p.sentiment] += 1
            sent_sets.setdefault(key, set()).add(p.sentence_id)
    keys = set(counts) | set(universe or [])
    total = sum(sum(c.values()) for c in counts.values())
    rows = []
    for k in keys:
        c = counts.get(k, {"positive": 0, "neutral": 0, "negative": 0})
        m = sum(c.values())
        rows.append(
            {
                "category": k,
                "name": display_name(k) if level == "category" else k.replace("_", " ").title(),
                "group": entity_of(k),
                "mentions": m,
                **c,
                "positive_rate": c["positive"] / m if m else 0.0,
                "negative_rate": c["negative"] / m if m else 0.0,
                "share": m / total if total else 0.0,
                "priority": 100.0 * c["negative"] / total if total else 0.0,
                "sentences": len(sent_sets.get(k, ())),
            }
        )
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.sort_values(["priority", "mentions", "category"], ascending=[False, False, True]).reset_index(drop=True)


def rank_priorities(df: pd.DataFrame, min_support: int = 0) -> pd.DataFrame:
    """Rank categories with at least ``min_support`` mentions (rank 1 = highest priority)."""
    out = df[df["mentions"] >= min_support].copy()
    out = out.sort_values(["priority", "mentions", "category"], ascending=[False, False, True]).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def quadrants(df: pd.DataFrame, min_support: int = 5) -> pd.DataFrame:
    """Descriptive (heuristic) quadrant labels for the Strategic Priority Matrix.

    Boundaries are *descriptive heuristics*, not validated business thresholds:
    x-split = mean mention share of the supported categories, y-split = the
    overall negative rate of the sample.
    """
    out = df.copy()
    supported = out[out["mentions"] >= min_support]
    total = out["mentions"].sum()
    x_split = float(supported["share"].mean()) if len(supported) else 0.0
    y_split = out["negative"].sum() / total if total else 0.0

    def label(r: pd.Series) -> str:
        if r["mentions"] < min_support:
            return "Low support"
        hi_x, hi_y = r["share"] >= x_split, r["negative_rate"] >= y_split
        if hi_x and hi_y:
            return "Frequent pain point"
        if hi_y:
            return "Less frequent issue to investigate"
        if hi_x:
            return "Frequently mentioned strength"
        return "Minor, mostly positive"

    out["quadrant"] = out.apply(label, axis=1)
    out.attrs.update({"x_split": x_split, "y_split": y_split})
    return out


def evidence(
    preds: Sequence[Sequence[Prediction]],
    key: str,
    level: str = "category",
    sentiment: Optional[str] = "negative",
    limit: Optional[int] = None,
) -> pd.DataFrame:
    """Supporting statements for one category (evidence traceability)."""
    rows = []
    for sent_preds in preds:
        for p in sent_preds:
            if _group_key(p.category, level) != key or (sentiment and p.sentiment != sentiment):
                continue
            rows.append(
                {
                    "sentence_id": p.sentence_id,
                    "sentence": p.sentence,
                    "aspect": p.aspect if p.aspect else "(implicit)",
                    "span": p.span,
                    "category": p.category,
                    "sentiment": p.sentiment,
                    "score": p.score,
                    "model": p.model,
                }
            )
    df = pd.DataFrame(
        rows, columns=["sentence_id", "sentence", "aspect", "span", "category", "sentiment", "score", "model"]
    )
    if not df.empty and df["score"].notna().any():
        df = df.sort_values("score", ascending=False)
    return df.head(limit) if limit else df


def insight_text(df: pd.DataFrame, key: str) -> str:
    """Deterministic insight sentence; all numbers come from the aggregation table."""
    row = df[df["category"] == key]
    if row.empty:
        return f"No mention of {key} in the analysed sample."
    r = row.iloc[0]
    neg_total = df["negative"].sum()
    neg_share = r["negative"] / neg_total if neg_total else 0.0
    return (
        f"{r['name']} accounts for {neg_share:.1%} of all negative aspect mentions in the analysed sample "
        f"({int(r['negative'])} of {int(neg_total)}); {r['negative_rate']:.0%} of its {int(r['mentions'])} mentions "
        f"are negative. Investigate the supporting customer feedback before deciding on product improvements."
    )


def compare_rankings(
    gold: pd.DataFrame, pred: pd.DataFrame, k: int = 3, universe: Optional[Iterable[str]] = None
) -> Dict[str, object]:
    """Compare gold-based and prediction-based priority rankings on a fixed category universe.

    Categories absent from one side get a priority of 0 (never silently dropped).
    Spearman's rho uses average ranks for ties (``scipy.stats.spearmanr``); it is
    reported as ``None`` when undefined (constant input).
    """
    keys = sorted(set(universe or []) | set(gold["category"]) | set(pred["category"]))
    g = gold.set_index("category")["priority"].reindex(keys, fill_value=0.0)
    p = pred.set_index("category")["priority"].reindex(keys, fill_value=0.0)
    table = pd.DataFrame({"category": keys, "gold_priority": g.values, "pred_priority": p.values})
    table["abs_diff"] = (table["gold_priority"] - table["pred_priority"]).abs()
    # rank 1 = highest priority, ties -> average rank
    table["gold_rank"] = table["gold_priority"].rank(ascending=False, method="average")
    table["pred_rank"] = table["pred_priority"].rank(ascending=False, method="average")
    table["rank_change"] = table["pred_rank"] - table["gold_rank"]
    if g.nunique() < 2 or p.nunique() < 2:
        rho, pval = None, None
    else:
        res = spearmanr(g.values, p.values)
        rho, pval = float(res.statistic), float(res.pvalue)
    top_g = list(table.sort_values(["gold_priority", "category"], ascending=[False, True])["category"][:k])
    top_p = list(table.sort_values(["pred_priority", "category"], ascending=[False, True])["category"][:k])
    return {
        "table": table.sort_values("gold_rank").reset_index(drop=True),
        "spearman_rho": rho,
        "spearman_p": pval,
        f"top{k}_gold": top_g,
        f"top{k}_pred": top_p,
        f"top{k}_overlap": len(set(top_g) & set(top_p)) / k,
        "mean_abs_diff": float(table["abs_diff"].mean()) if len(table) else 0.0,
        "n_categories": len(keys),
    }
