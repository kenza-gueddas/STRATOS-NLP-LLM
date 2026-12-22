"""Evaluation framework shared by every STRATOS model.

All metrics operate on *sets* of projected triples ``(start, end, category,
sentiment)`` per sentence (implicit aspects: ``start = end = -1``). Scores are
micro-averaged over the corpus: with ``G_i`` the gold set and ``P_i`` the
predicted set of sentence *i* under a given *view* ``v`` (a projection of the
triple), we count

    TP = sum_i |v(G_i) ∩ v(P_i)|,  FP = sum_i |v(P_i) \\ v(G_i)|,  FN = sum_i |v(G_i) \\ v(P_i)|

and report ``P = TP/(TP+FP)``, ``R = TP/(TP+FN)``, ``F1 = 2PR/(P+R)`` (0 when a
denominator is 0). Views:

* ``aspect``            explicit spans ``(s, e)`` with ``s >= 0`` (exact span match)
* ``implicit_category`` categories ``c`` of implicit triples
* ``aspect_sentiment``  ``(s, e, sentiment)`` -- implicit aspects keep ``(-1, -1)``
* ``acs``               the full triple ``(s, e, category, sentiment)``
* ``acs_explicit`` / ``acs_implicit``  the full triple restricted by aspect type

End-to-end sentence accuracy is ``(1/N) sum_i 1[G_i == P_i]`` over full triples.
Gold-aspect sentiment classification is evaluated separately (see
:func:`sentiment_classification_report`) because it removes extraction errors.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import numpy as np

from src.preprocessing import SENTIMENTS, Triple

View = Callable[[Iterable[Triple]], Set[tuple]]

VIEWS: Dict[str, View] = {
    "aspect": lambda ts: {(s, e) for s, e, _, _ in ts if s >= 0},
    "implicit_category": lambda ts: {c for s, _, c, _ in ts if s < 0},
    "implicit_sentence": lambda ts: {True} if any(s < 0 for s, _, _, _ in ts) else set(),
    "aspect_category": lambda ts: {(s, e, c) for s, e, c, _ in ts},
    "aspect_sentiment": lambda ts: {(s, e, p) for s, e, _, p in ts},
    "acs": lambda ts: set(ts),
    "acs_explicit": lambda ts: {t for t in ts if t[0] >= 0},
    "acs_implicit": lambda ts: {t for t in ts if t[0] < 0},
}


def prf(tp: float, fp: float, fn: float) -> Dict[str, float]:
    """Precision, recall and F1 from counts, defined as 0 for empty denominators."""
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def per_sentence_counts(gold: Sequence[Iterable[Triple]], pred: Sequence[Iterable[Triple]], view: str) -> np.ndarray:
    """Return an ``(N, 3)`` array of per-sentence (TP, FP, FN) for one view.

    Used both for corpus metrics and for paired bootstrap resampling.
    """
    if len(gold) != len(pred):
        raise ValueError("gold and pred must be aligned sentence by sentence")
    fn_view = VIEWS[view]
    out = np.zeros((len(gold), 3), dtype=np.int64)
    for i, (g, p) in enumerate(zip(gold, pred)):
        gs, ps = fn_view(g), fn_view(p)
        out[i] = (len(gs & ps), len(ps - gs), len(gs - ps))
    return out


def f1_from_counts(counts: np.ndarray) -> float:
    """Micro F1 from a (N, 3) count array (rows may be bootstrap-resampled)."""
    tp, fp, fn = counts.sum(axis=0)
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def sentence_accuracy(gold: Sequence[Iterable[Triple]], pred: Sequence[Iterable[Triple]]) -> float:
    """Share of sentences whose predicted triple set equals the gold set exactly."""
    if not gold:
        return 0.0
    return float(np.mean([set(g) == set(p) for g, p in zip(gold, pred)]))


def end_to_end_report(gold: Sequence[Iterable[Triple]], pred: Sequence[Iterable[Triple]]) -> Dict[str, float]:
    """Compute every predicted-aspect metric as a flat ``{name: value}`` dict."""
    report: Dict[str, float] = {}
    for view in VIEWS:
        c = per_sentence_counts(gold, pred, view).sum(axis=0)
        for k, v in prf(*c).items():
            report[f"{view}_{k}"] = float(v)
    report["sentence_accuracy"] = sentence_accuracy(gold, pred)
    report["n_sentences"] = float(len(gold))
    report["n_gold_triples"] = float(sum(len(set(g)) for g in gold))
    report["n_pred_triples"] = float(sum(len(set(p)) for p in pred))
    return report


def sentiment_classification_report(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = SENTIMENTS
) -> Dict[str, object]:
    """Accuracy, macro-F1, per-class P/R/F1 and confusion matrix (rows = gold)."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    idx = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    per_class: Dict[str, Dict[str, float]] = {}
    for lab, i in idx.items():
        tp = cm[i, i]
        per_class[lab] = prf(tp, cm[:, i].sum() - tp, cm[i, :].sum() - tp)
        per_class[lab]["support"] = int(cm[i, :].sum())
    n = int(cm.sum())
    return {
        "accuracy": float(np.trace(cm) / n) if n else 0.0,
        "macro_f1": float(np.mean([per_class[lab]["f1"] for lab in labels])),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": list(labels),
        "n": n,
    }


def gold_aspect_sentiment_items(sentences: Sequence) -> List[Tuple[str, Tuple[int, int], str]]:
    """Gold candidates with a single unambiguous sentiment, for gold-aspect classification.

    Returns ``(sentence id, candidate span, gold sentiment)``. Candidates whose
    gold labels carry several polarities (55 / 9 / 13 in train / dev / test)
    are excluded from this specific metric and reported separately.
    """
    items = []
    for sent in sentences:
        per_cand: Dict[Tuple[int, int], Set[str]] = {}
        for s, e, _, p in sent.triples:
            per_cand.setdefault((s, e), set()).add(p)
        for cand, pols in per_cand.items():
            if len(pols) == 1:
                items.append((sent.sid, cand, next(iter(pols))))
    return items


def bootstrap_ci(
    counts: Mapping[str, np.ndarray], n_resamples: int = 2000, seed: int = 0, alpha: float = 0.05
) -> Dict[str, Dict[str, float]]:
    """Sentence-level bootstrap CI of micro-F1 for several systems (paired).

    Args:
        counts: ``{system: (N, 3) per-sentence counts}`` -- all aligned on the
            same N sentences.
        n_resamples: Number of bootstrap resamples.
        seed: Seed of the resampling generator (shared indices across systems).
        alpha: 1 - confidence level.

    Returns:
        ``{system: {"f1", "low", "high"}}`` plus, for every ordered pair
        ``"A - B"``, the difference CI and the share of resamples where A <= B.
    """
    systems = list(counts)
    n = len(next(iter(counts.values())))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    samples = {s: np.array([f1_from_counts(counts[s][row]) for row in idx]) for s in systems}
    out: Dict[str, Dict[str, float]] = {}
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    for s in systems:
        out[s] = {
            "f1": f1_from_counts(counts[s]),
            "low": float(np.percentile(samples[s], lo)),
            "high": float(np.percentile(samples[s], hi)),
        }
    for a in systems:
        for b in systems:
            if a == b:
                continue
            d = samples[a] - samples[b]
            out[f"{a} - {b}"] = {
                "diff": out[a]["f1"] - out[b]["f1"],
                "low": float(np.percentile(d, lo)),
                "high": float(np.percentile(d, hi)),
                "p_not_better": float(np.mean(d <= 0)),
            }
    return out
