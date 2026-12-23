"""Parsing and projection of the ACOS datasets (Laptop-ACOS and Restaurant-ACOS).

The official ACOS files contain one sentence per line followed by tab-separated
quadruples ``"a_start,a_end CATEGORY sentiment o_start,o_end"`` where:

* spans are **word** indices over the whitespace-tokenised sentence, with an
  **inclusive start and exclusive end** (verified against the official code,
  where ``acer`` -> ``ace ##r`` is annotated ``0,2`` after BERT tokenisation);
* ``-1,-1`` marks an implicit aspect (first field) or an implicit opinion
  (last field) -- these are two distinct phenomena;
* sentiment is encoded ``0 = negative, 1 = neutral, 2 = positive``
  (stated in ``data/Readme.md`` of the official repository).

STRATOS projects each quadruple onto the target triple
``(aspect span, aspect category, sentiment)``. Opinion spans are kept only for
analysis (EDA, rule-based lexicon construction). Identical projected triples
are de-duplicated; distinct categories or polarities for the same span are
preserved.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SENTIMENT_MAP: Dict[int, str] = {0: "negative", 1: "neutral", 2: "positive"}
SENTIMENTS: Tuple[str, ...] = ("negative", "neutral", "positive")
IMPLICIT_SPAN: Tuple[int, int] = (-1, -1)

# A projected annotation / prediction triple used everywhere in evaluation:
# (start, end, category, sentiment); implicit aspects use start = end = -1.
Triple = Tuple[int, int, str, str]


@dataclass(frozen=True)
class Quad:
    """One original ACOS quadruple."""

    aspect: Tuple[int, int]
    category: str
    sentiment: str
    opinion: Tuple[int, int]

    @property
    def implicit_aspect(self) -> bool:
        """True when the aspect is not lexicalised in the sentence."""
        return self.aspect == IMPLICIT_SPAN

    @property
    def implicit_opinion(self) -> bool:
        """True when the opinion expression is not lexicalised."""
        return self.opinion == IMPLICIT_SPAN


@dataclass
class Sentence:
    """A review sentence with its original quadruples."""

    sid: str
    text: str
    tokens: List[str]
    quads: List[Quad] = field(default_factory=list)

    @property
    def triples(self) -> List[Triple]:
        """Deduplicated projected triples, in first-occurrence order."""
        return project_quads(self.quads)


def _parse_span(raw: str) -> Tuple[int, int]:
    start, end = raw.split(",")
    return int(start), int(end)


def parse_line(line: str, sid: str) -> Sentence:
    """Parse one TSV line of an ACOS file.

    Args:
        line: Raw line (sentence, then tab-separated quadruples).
        sid: Identifier assigned to the sentence.

    Returns:
        The parsed :class:`Sentence`.

    Raises:
        ValueError: If a quadruple is malformed or a span is out of bounds.
    """
    parts = line.rstrip("\n").split("\t")
    text = parts[0].strip()
    if not text:
        raise ValueError(f"{sid}: empty sentence")
    tokens = text.split(" ")
    quads: List[Quad] = []
    for raw in parts[1:]:
        raw = raw.strip()
        if not raw:
            continue
        fields = raw.split(" ")
        if len(fields) != 4:
            raise ValueError(f"{sid}: malformed quadruple {raw!r}")
        aspect, category, senti, opinion = fields
        a_span, o_span = _parse_span(aspect), _parse_span(opinion)
        if o_span[0] == o_span[1]:  # empty opinion span (one Restaurant-ACOS training row): no opinion words
            o_span = IMPLICIT_SPAN
        for span in (a_span, o_span):
            if span != IMPLICIT_SPAN and not 0 <= span[0] < span[1] <= len(tokens):
                raise ValueError(f"{sid}: span {span} out of bounds ({len(tokens)} tokens)")
        if int(senti) not in SENTIMENT_MAP:
            raise ValueError(f"{sid}: unknown sentiment code {senti}")
        quads.append(Quad(a_span, category, SENTIMENT_MAP[int(senti)], o_span))
    return Sentence(sid=sid, text=text, tokens=tokens, quads=quads)


def load_split(path: str | Path, split: str) -> List[Sentence]:
    """Load one official split. Sentence ids are ``<split>-<line index>``."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [parse_line(line, f"{split}-{i:04d}") for i, line in enumerate(lines) if line.strip()]


def load_dataset(raw_dir: str | Path, files: Dict[str, str]) -> Dict[str, List[Sentence]]:
    """Load all splits declared in the configuration."""
    raw_dir = Path(raw_dir)
    return {split: load_split(raw_dir / name, split) for split, name in files.items()}


def project_quads(quads: Iterable[Quad]) -> List[Triple]:
    """Project quadruples to deduplicated ``(start, end, category, sentiment)`` triples."""
    seen: Dict[Triple, None] = {}
    for q in quads:
        seen.setdefault((q.aspect[0], q.aspect[1], q.category, q.sentiment), None)
    return list(seen)


def explicit_spans(triples: Sequence[Triple]) -> List[Tuple[int, int]]:
    """Unique explicit aspect spans of a triple list, sorted by position."""
    return sorted({(s, e) for s, e, _, _ in triples if s >= 0})


def overlapping_span_pairs(spans: Sequence[Tuple[int, int]]) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Return pairs of distinct spans that overlap (cannot both be BIO-encoded)."""
    out = []
    for i, a in enumerate(spans):
        for b in spans[i + 1 :]:
            if a != b and a[0] < b[1] and b[0] < a[1]:
                out.append((a, b))
    return out


def bio_tags(n_tokens: int, spans: Sequence[Tuple[int, int]]) -> List[str]:
    """Encode explicit aspect spans as word-level BIO tags.

    Overlapping spans are resolved deterministically: spans are processed by
    start position then by decreasing length, and a span that overlaps an
    already-encoded one is skipped (the audit shows how rare this is).
    """
    tags = ["O"] * n_tokens
    for start, end in sorted(set(spans), key=lambda s: (s[0], -(s[1] - s[0]))):
        if any(t != "O" for t in tags[start:end]):
            continue
        tags[start] = "B"
        for i in range(start + 1, end):
            tags[i] = "I"
    return tags


def bio_to_spans(tags: Sequence[str]) -> List[Tuple[int, int]]:
    """Decode BIO tags into ``[start, end)`` spans. A stray ``I`` opens a span."""
    spans: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for i, tag in enumerate(tags):
        if tag == "B" or (tag == "I" and start is None):
            if start is not None:
                spans.append((start, i))
            start = i
        elif tag == "O":
            if start is not None:
                spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(tags)))
    return spans


def label_space(sentences: Iterable[Sentence]) -> List[str]:
    """Sorted ``CATEGORY|sentiment`` labels observed in the given (training) sentences."""
    labels = {f"{c}|{s}" for sent in sentences for _, _, c, s in sent.triples}
    return sorted(labels)


def candidate_labels(sentence: Sentence) -> Dict[Tuple[int, int], List[str]]:
    """Map each gold candidate (explicit span or ``(-1, -1)``) to its gold labels."""
    out: Dict[Tuple[int, int], List[str]] = {}
    for s, e, c, p in sentence.triples:
        out.setdefault((s, e), [])
        lab = f"{c}|{p}"
        if lab not in out[(s, e)]:
            out[(s, e)].append(lab)
    return out


def dataset_statistics(sentences: Sequence[Sentence]) -> Dict[str, float]:
    """Compute headline statistics for one split (used by the EDA and data card)."""
    n_quads = sum(len(s.quads) for s in sentences)
    triples = [t for s in sentences for t in s.triples]
    n_implicit_asp = sum(1 for t in triples if t[0] < 0)
    n_implicit_op = sum(1 for s in sentences for q in s.quads if q.implicit_opinion)
    multi_senti = sum(1 for s in sentences if len({t[3] for t in s.triples}) > 1)
    sentiments = Counter(t[3] for t in triples)
    return {
        "sentences": len(sentences),
        "quadruples": n_quads,
        "projected_triples": len(triples),
        "implicit_aspect_triples": n_implicit_asp,
        "implicit_aspect_rate": n_implicit_asp / max(len(triples), 1),
        "implicit_opinion_quads": n_implicit_op,
        "implicit_opinion_rate": n_implicit_op / max(n_quads, 1),
        "sentences_multi_sentiment": multi_senti,
        "avg_tokens": sum(len(s.tokens) for s in sentences) / max(len(sentences), 1),
        "max_tokens": max((len(s.tokens) for s in sentences), default=0),
        **{f"triples_{k}": sentiments.get(k, 0) for k in SENTIMENTS},
    }
