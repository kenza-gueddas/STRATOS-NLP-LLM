"""Shared utilities: prediction schema, persistence, seeding, display names."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.preprocessing import Sentence, Triple


@dataclass
class Prediction:
    """One predicted (or gold) aspect-level opinion, in the common STRATOS schema."""

    sentence_id: str
    sentence: str
    aspect: Optional[str]  # surface form, None for implicit aspects
    span: Optional[Tuple[int, int]]  # word span [start, end), None for implicit
    category: str
    sentiment: str
    implicit: bool
    score: Optional[float]  # tuple score in [0, 1]; None if the model has none
    model: str

    def triple(self) -> Triple:
        """Return the evaluation triple ``(start, end, category, sentiment)``."""
        s, e = self.span if self.span is not None else (-1, -1)
        return (s, e, self.category, self.sentiment)


def make_prediction(
    sent: Sentence, span: Tuple[int, int], category: str, sentiment: str, score: Optional[float], model: str
) -> Prediction:
    """Build a :class:`Prediction` from a word span (``(-1, -1)`` = implicit)."""
    implicit = span[0] < 0
    return Prediction(
        sentence_id=sent.sid,
        sentence=sent.text,
        aspect=None if implicit else " ".join(sent.tokens[span[0] : span[1]]),
        span=None if implicit else (int(span[0]), int(span[1])),
        category=category,
        sentiment=sentiment,
        implicit=implicit,
        score=None if score is None else float(score),
        model=model,
    )


def gold_predictions(sentences: Sequence[Sentence]) -> List[List[Prediction]]:
    """Express gold annotations in the prediction schema (model = ``gold``)."""
    return [[make_prediction(s, (a, b), c, p, None, "gold") for a, b, c, p in s.triples] for s in sentences]


def dedup_predictions(preds: Iterable[Prediction]) -> List[Prediction]:
    """Keep the highest-scoring prediction for each distinct triple."""
    best: Dict[Triple, Prediction] = {}
    for p in preds:
        t = p.triple()
        if t not in best or (p.score or 0.0) > (best[t].score or 0.0):
            best[t] = p
    return list(best.values())


#: Fields that carry dataset text. They are not written to prediction files, which keep only
#: sentence IDs, word offsets, labels and scores; the text is restored from the local dataset
#: when the file is loaded (the dataset licence is unresolved, see docs/data_card.md).
TEXT_FIELDS = ("sentence", "aspect")


def save_predictions(preds: Sequence[Sequence[Prediction]], path: str | Path) -> None:
    """Write predictions as text-free JSON lines (one prediction per line)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for sent_preds in preds:
            for p in sent_preds:
                d = {k: v for k, v in asdict(p).items() if k not in TEXT_FIELDS}
                f.write(json.dumps(d) + "\n")


def load_predictions(path: str | Path, sentences: Sequence[Sentence]) -> List[List[Prediction]]:
    """Read JSON-lines predictions and align them with ``sentences`` (empty lists allowed).

    The sentence text and the aspect surface form are rebuilt from ``sentences``; files written
    by older versions, which still contain them, are read the same way.
    """
    by_sent = {s.sid: s for s in sentences}
    by_sid: Dict[str, List[Prediction]] = {s.sid: [] for s in sentences}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            sent = by_sent.get(d["sentence_id"])
            if sent is None:
                continue
            span = tuple(d["span"]) if d.get("span") is not None else None
            d["span"] = span
            d["sentence"] = sent.text
            d["aspect"] = None if span is None else " ".join(sent.tokens[span[0] : span[1]])
            by_sid[sent.sid].append(Prediction(**d))
    return [by_sid[s.sid] for s in sentences]


def triples_of(preds: Sequence[Sequence[Prediction]], min_score: Optional[float] = None) -> List[List[Triple]]:
    """Convert per-sentence predictions into triple lists, optionally score-filtered."""
    out = []
    for sent_preds in preds:
        keep = [p for p in sent_preds if min_score is None or p.score is None or p.score >= min_score]
        out.append(sorted({p.triple() for p in keep}))
    return out


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover - torch is a hard dependency in practice
        pass


ENTITY_NAMES = {
    "LAPTOP": "Laptop",
    "SUPPORT": "Support",
    "COMPANY": "Brand/company",
    "BATTERY": "Battery",
    "DISPLAY": "Display",
    "KEYBOARD": "Keyboard",
    "CPU": "CPU",
    "MEMORY": "Memory (RAM)",
    "HARD_DISC": "Storage",
    "OS": "Operating system",
    "SOFTWARE": "Software",
    "GRAPHICS": "Graphics",
    "MULTIMEDIA_DEVICES": "Audio/camera",
    "POWER_SUPPLY": "Power supply",
    "PORTS": "Ports",
    "MOUSE": "Touchpad/mouse",
    "SHIPPING": "Shipping",
    "WARRANTY": "Warranty",
    "FANS&COOLING": "Fans & cooling",
    "HARDWARE": "Hardware",
    "OPTICAL_DRIVES": "Optical drive",
    "MOTHERBOARD": "Motherboard",
    "Out_Of_Scope": "Out of scope",
}
ATTRIBUTE_NAMES = {
    "GENERAL": "general",
    "PRICE": "price",
    "PRICES": "prices",
    "STYLE_OPTIONS": "style & options",
    "QUALITY": "quality",
    "OPERATION_PERFORMANCE": "performance",
    "DESIGN_FEATURES": "design",
    "USABILITY": "usability",
    "PORTABILITY": "portability",
    "CONNECTIVITY": "connectivity",
    "MISCELLANEOUS": "misc.",
}


def display_name(category: str) -> str:
    """Human-readable label for an official ``ENTITY#ATTRIBUTE`` category."""
    if "#" not in category:
        return category
    ent, att = category.split("#", 1)
    return f"{ENTITY_NAMES.get(ent, ent.title())} – {ATTRIBUTE_NAMES.get(att, att.lower())}"


def entity_of(category: str) -> str:
    """Business group = the official entity part of the category (deterministic mapping)."""
    return category.split("#", 1)[0]
