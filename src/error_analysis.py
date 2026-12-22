"""Systematic error analysis: deterministic gold/prediction matching and an error taxonomy.

Matching (per sentence, after removing exact matches) -- every residual gold
or predicted triple is consumed at most once, so no mismatch is double counted:

1. same candidate (identical explicit span, or both implicit) -> *Incorrect category*
   (category differs) or *Incorrect sentiment polarity* (only polarity differs);
   a polarity error becomes *Wrong aspect-sentiment association* when the
   predicted polarity is the gold polarity of **another** aspect of the same
   sentence (multi-aspect, mixed-polarity sentences);
2. overlapping but different explicit spans -> *Incorrect aspect boundary*;
3. unmatched gold -> *Missed additional label* when the same candidate was predicted with other
   labels (multi-label recall), else *Missed explicit aspect* / *Missed implicit aspect*;
4. unmatched predictions -> *False-positive aspect* (explicit) /
   *False-positive implicit aspect*.

Secondary linguistic tags (negation, contrast, comparative, multi-aspect,
long sentence, category unseen in training, neutral gold) are keyword/structure
based **hypotheses**, never confirmed explanations. Rows with an AI-assisted
qualitative note (human verification pending) are flagged in the ``review`` column.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from models.utils import Prediction
from src.preprocessing import Sentence, Triple

NEG_RE = re.compile(
    r"\b(not|no|never|nothing|none|nor|without|hardly|barely|cannot)\b|n ' t\b"
    r"|\b(don|doesn|didn|isn|wasn|won|wouldn|can|couldn|aren|haven|hasn) ' t\b"
)
CONTRAST_RE = re.compile(r"\b(but|however|although|though|except|yet|while)\b")
COMPARATIVE_RE = re.compile(r"\b(than|better|worse|compared|faster|slower|cheaper)\b")

CONSEQUENCES = {
    "Missed explicit aspect": "A {pol} opinion on {cat} is not counted: its share (and its priority if negative) is "
    "underestimated.",
    "Missed additional label": "The aspect is detected but its {pol} {cat} label is not: under-counts {cat}.",
    "Missed implicit aspect": "Implicit {pol} feedback on {cat} is lost: priority of {cat} is underestimated.",
    "Incorrect aspect boundary": "Opinion counted on a mis-delimited span: category counts are preserved if the label "
    "is right, but the evidence highlighting is wrong.",
    "Incorrect category": "Opinion attributed to {pcat} instead of {cat}: shifts mentions (and priority) between "
    "two categories.",
    "Incorrect sentiment polarity": "{cat} mention counted as {ppol} instead of {pol}: distorts its negative rate.",
    "Wrong aspect-sentiment association": "Polarity of another aspect leaks onto {cat}: strengths and pain points "
    "can be swapped.",
    "False-positive aspect": "Spurious {ppol} mention of {pcat}: inflates its share{neg_note}.",
    "False-positive implicit aspect": "Spurious implicit {ppol} opinion on {pcat}: inflates its share{neg_note}.",
}


def _overlap(a: Triple, b: Triple) -> bool:
    return a[0] >= 0 and b[0] >= 0 and (a[0], a[1]) != (b[0], b[1]) and a[0] < b[1] and b[0] < a[1]


def match_sentence(gold: Sequence[Triple], pred: Sequence[Triple]) -> List[Dict[str, object]]:
    """Return error records ``{type, gold, pred}`` for one sentence (exact matches excluded)."""
    g_left = sorted(set(gold) - set(pred))
    p_left = sorted(set(pred) - set(gold))
    gold_pol = {(t[0], t[1]): {x[3] for x in gold if (x[0], x[1]) == (t[0], t[1])} for t in gold}
    errors = []

    def take(cond) -> None:
        for g in list(g_left):
            for p in list(p_left):
                if cond(g, p):
                    errors.append(_pair_type(g, p, gold_pol))
                    g_left.remove(g)
                    p_left.remove(p)
                    break

    take(lambda g, p: (g[0], g[1]) == (p[0], p[1]) and g[2] == p[2])  # same candidate & category
    take(lambda g, p: (g[0], g[1]) == (p[0], p[1]))  # same candidate
    take(_overlap)  # boundary
    pred_spans = {(p[0], p[1]) for p in pred}
    for g in g_left:
        if (g[0], g[1]) in pred_spans:  # the aspect was found but one of its several gold labels was not
            etype = "Missed additional label"
        else:
            etype = "Missed implicit aspect" if g[0] < 0 else "Missed explicit aspect"
        errors.append({"type": etype, "gold": g, "pred": None})
    for p in p_left:
        errors.append(
            {"type": "False-positive implicit aspect" if p[0] < 0 else "False-positive aspect", "gold": None, "pred": p}
        )
    return errors


def _pair_type(g: Triple, p: Triple, gold_pol: Dict[Tuple[int, int], Set[str]]) -> Dict[str, object]:
    if (g[0], g[1]) != (p[0], p[1]):
        return {"type": "Incorrect aspect boundary", "gold": g, "pred": p}
    if g[2] != p[2]:
        return {"type": "Incorrect category", "gold": g, "pred": p, "also_polarity": g[3] != p[3]}
    other_pols = set().union(*[v for k, v in gold_pol.items() if k != (g[0], g[1])]) if len(gold_pol) > 1 else set()
    if p[3] in other_pols and p[3] not in gold_pol.get((g[0], g[1]), set()):
        return {"type": "Wrong aspect-sentiment association", "gold": g, "pred": p}
    return {"type": "Incorrect sentiment polarity", "gold": g, "pred": p}


def _fmt(t: Optional[Triple], sent: Sentence) -> str:
    if t is None:
        return ""
    asp = "NULL" if t[0] < 0 else " ".join(sent.tokens[t[0] : t[1]])
    return f"({asp} [{t[0]},{t[1]}), {t[2]}, {t[3]})"


def secondary_tags(sent: Sentence, rec: Dict[str, object], train_categories: Set[str]) -> List[str]:
    """Keyword/structure-based linguistic tags (hypotheses, not confirmed causes)."""
    tags = []
    if NEG_RE.search(sent.text):
        tags.append("negation cue")
    if CONTRAST_RE.search(sent.text):
        tags.append("contrast cue")
    if COMPARATIVE_RE.search(sent.text):
        tags.append("comparative")
    if len({(t[0], t[1]) for t in sent.triples}) > 1:
        tags.append("multi-aspect sentence")
    if len(sent.tokens) > 30:
        tags.append("long sentence")
    g = rec.get("gold")
    if g is not None and g[2] not in train_categories:
        tags.append("category unseen in training")
    if g is not None and g[3] == "neutral":
        tags.append("neutral gold")
    if rec.get("also_polarity"):
        tags.append("polarity also wrong")
    return tags


def explain(rec: Dict[str, object]) -> str:
    """Automatic (template) description of the mismatch; a qualitative note may refine it."""
    g, p, t = rec.get("gold"), rec.get("pred"), rec["type"]
    if t == "Incorrect sentiment polarity":
        return f"Aspect and category correct; polarity predicted {p[3]} instead of {g[3]}."
    if t == "Wrong aspect-sentiment association":
        return f"Predicted {p[3]}, the polarity of another aspect in the sentence, instead of {g[3]}."
    if t == "Incorrect category":
        return f"Category {p[2]} predicted instead of {g[2]}" + (
            " (polarity also wrong)." if rec.get("also_polarity") else "."
        )
    if t == "Incorrect aspect boundary":
        return f"Predicted span [{p[0]},{p[1]}) overlaps gold span [{g[0]},{g[1]})."
    if t == "Missed additional label":
        return f"Aspect detected, but its additional gold label {g[2]} / {g[3]} was not predicted."
    if t.startswith("Missed"):
        return f"No prediction for the gold {'implicit ' if g[0] < 0 else ''}opinion {g[2]} / {g[3]}."
    return f"Prediction {p[2]} / {p[3]} has no gold counterpart."


def consequence(rec: Dict[str, object]) -> str:
    """Potential business consequence of the error for aggregated priorities."""
    g, p = rec.get("gold"), rec.get("pred")
    return CONSEQUENCES[rec["type"]].format(
        cat=g[2] if g else "",
        pol=g[3] if g else "",
        pcat=p[2] if p else "",
        ppol=p[3] if p else "",
        neg_note=" and its priority score" if p and p[3] == "negative" else "",
    )


#: Globally unique error-ID prefixes (the old ``model[:3]`` rule gave ``TRA`` to both
#: ``transformer`` and ``traditional_ml``).
ERROR_ID_PREFIX = {"transformer": "TRF", "traditional_ml": "TML", "rule_based": "RUL"}

#: Label used for the qualitative notes in ``results/error_review.json``. They were drafted
#: with AI assistance and have not been verified by a human yet.
REVIEW_LABEL = "AI-assisted qualitative analysis (human verification pending)"


#: Columns of the error table that quote or paraphrase dataset sentences.
ERROR_TEXT_COLUMNS = ("sentence", "gold", "predicted")


def public_error_table(err: pd.DataFrame) -> pd.DataFrame:
    """Text-free copy of the error table: no sentence, no aspect words, no quoted notes.

    Template explanations and business consequences only name categories and polarities and are
    kept; the AI-assisted notes quote sentences, so they are replaced by a pointer.
    """
    out = err.drop(columns=[c for c in ERROR_TEXT_COLUMNS if c in err.columns]).copy()
    noted = out["review"].str.startswith(REVIEW_LABEL)
    out.loc[noted, "explanation"] = "AI-assisted note in results/error_review.json (local only)"
    return out


def error_id_prefix(model: str) -> str:
    """Prefix of a model's error IDs; unknown models use their full upper-cased name."""
    return ERROR_ID_PREFIX.get(model, model.upper())


def apply_review(err: pd.DataFrame, review: Sequence[dict]) -> pd.DataFrame:
    """Attach qualitative notes using the composite key (model, error_id).

    Raises ``KeyError`` if a note matches no error, so a stale review file cannot pass silently.
    """
    err = err.copy()
    for note in review:
        m = (err["model"] == note["model"]) & (err["error_id"] == note["error_id"])
        if m.sum() != 1:
            raise KeyError(f"review note {note['model']}/{note['error_id']} matches {int(m.sum())} errors")
        err.loc[m, "explanation"] = note["explanation"]
        err.loc[m, "review"] = f"{REVIEW_LABEL}: {note['status']}"
    return err


def error_table(
    sentences: Sequence[Sentence], preds: Sequence[Sequence[Prediction]], model: str, train_categories: Set[str]
) -> pd.DataFrame:
    """All errors of one model on one split, one row per residual mismatch."""
    rows = []
    for sent, sp in zip(sentences, preds):
        scores = {p.triple(): p.score for p in sp}
        for rec in match_sentence(sent.triples, [p.triple() for p in sp]):
            ref = rec["gold"] if rec["gold"] is not None else rec["pred"]
            rows.append(
                {
                    "model": model,
                    "sentence_id": sent.sid,
                    "sentence": sent.text,
                    "gold": _fmt(rec["gold"], sent),
                    "predicted": _fmt(rec["pred"], sent),
                    "error_type": rec["type"],
                    "aspect_status": "implicit" if ref[0] < 0 else "explicit",
                    "gold_category": rec["gold"][2] if rec["gold"] else "",
                    "gold_sentiment": rec["gold"][3] if rec["gold"] else "",
                    "pred_category": rec["pred"][2] if rec["pred"] else "",
                    "pred_sentiment": rec["pred"][3] if rec["pred"] else "",
                    "score": scores.get(rec["pred"]) if rec["pred"] else None,
                    "secondary_tags": "; ".join(secondary_tags(sent, rec, train_categories)),
                    "explanation": explain(rec),
                    "business_consequence": consequence(rec),
                    "review": "automatic (hypothesis)",
                }
            )
    df = pd.DataFrame(rows)
    if len(df):
        df.insert(0, "error_id", [f"{error_id_prefix(model)}-{i:04d}" for i in range(len(df))])
    return df


def summarise(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Quantitative breakdowns used by the report and the dashboard."""
    out = {
        "by_type": df.groupby(["model", "error_type"]).size().unstack(0, fill_value=0),
        "by_status": df.groupby(["model", "aspect_status"]).size().unstack(0, fill_value=0),
        "by_gold_sentiment": df[df["gold_sentiment"] != ""]
        .groupby(["model", "gold_sentiment"])
        .size()
        .unstack(0, fill_value=0),
    }
    tags = Counter()
    for m, t in zip(df["model"], df["secondary_tags"]):
        for x in filter(None, (s.strip() for s in t.split(";"))):
            tags[(m, x)] += 1
    out["by_tag"] = pd.Series(tags).unstack(0, fill_value=0) if tags else pd.DataFrame()
    return out
