"""Inference utilities: text normalisation, candidate decoding and the CPU predictor.

Decoding rule shared by the traditional-ML baseline and the Transformer
(the thresholds are selected on the validation split only):

* every **explicit** candidate (a span returned by the extractor) receives its
  top-1 ``CATEGORY|sentiment`` label, plus any other label whose probability is
  ``>= tau_explicit`` (one aspect may carry several labels);
* the **implicit** candidate receives every label with probability
  ``>= tau_implicit`` (possibly none: most sentences have no implicit aspect).

Tuple score (exposed as *score*, not as a calibrated probability):
``span_confidence x label_probability`` for explicit aspects, where
``span_confidence`` is the minimum BIO-tag probability over the span's words,
and ``label_probability`` alone for implicit aspects. It therefore combines
the uncertainty of extraction and of classification.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from models.utils import Prediction, make_prediction
from src.preprocessing import SENTIMENTS, Sentence

_PUNCT = re.compile(r"([^\w\s])", flags=re.UNICODE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def normalise_text(text: str) -> List[str]:
    """Tokenise like the ACOS files: lower-case, every punctuation mark is a token.

    ``"I don't like it!"`` -> ``["i", "don", "'", "t", "like", "it", "!"]``.
    """
    return _PUNCT.sub(r" \1 ", text.lower()).split()


def split_sentences(text: str) -> List[str]:
    """Rule-based sentence splitter (on ``.``, ``!``, ``?`` followed by space, or newlines)."""
    return [s.strip() for s in _SENT_SPLIT.split(text.strip()) if s.strip()]


def text_to_sentences(text: str, prefix: str = "input") -> List[Sentence]:
    """Turn free text into :class:`Sentence` objects without annotations."""
    out = []
    for i, raw in enumerate(split_sentences(text)):
        toks = normalise_text(raw)
        if toks:
            out.append(Sentence(sid=f"{prefix}-{i:03d}", text=" ".join(toks), tokens=toks))
    return out


@dataclass
class CandidateScores:
    """Raw model output for one candidate of one sentence."""

    span: Tuple[int, int]
    span_confidence: float
    probs: np.ndarray  # (L,) label probabilities


@dataclass
class SentenceScores:
    """All candidates of a sentence (explicit ones first, implicit last)."""

    sentence: Sentence
    candidates: List[CandidateScores] = field(default_factory=list)


def decode_candidates(
    scores: Sequence[SentenceScores],
    labels: Sequence[str],
    model_name: str,
    tau_explicit: float = 0.5,
    tau_implicit: float = 0.5,
    use_implicit: bool = True,
) -> List[List[Prediction]]:
    """Apply the thresholding rule above to raw candidate scores."""
    out: List[List[Prediction]] = []
    for ss in scores:
        preds: Dict[Tuple[int, int, str, str], Prediction] = {}
        for cand in ss.candidates:
            implicit = cand.span[0] < 0
            if implicit and not use_implicit:
                continue
            order = np.argsort(-cand.probs)
            chosen = [j for j in order if cand.probs[j] >= (tau_implicit if implicit else tau_explicit)]
            if not implicit and order.size and order[0] not in chosen:
                chosen.insert(0, int(order[0]))
            for j in chosen:
                cat, senti = labels[j].split("|")
                score = float(cand.probs[j]) * (1.0 if implicit else cand.span_confidence)
                p = make_prediction(ss.sentence, cand.span, cat, senti, score, model_name)
                key = p.triple()
                if key not in preds or score > (preds[key].score or 0):
                    preds[key] = p
        out.append(list(preds.values()))
    return out


def sentiment_from_probs(probs: np.ndarray, labels: Sequence[str]) -> Tuple[str, float]:
    """Polarity of a candidate = argmax over sentiments of max over categories."""
    best = {s: 0.0 for s in SENTIMENTS}
    for j, lab in enumerate(labels):
        s = lab.split("|")[1]
        best[s] = max(best[s], float(probs[j]))
    senti = max(best, key=best.get)
    return senti, best[senti]


def tune_thresholds(
    scores: Sequence[SentenceScores],
    gold: Sequence[Sequence],
    labels: Sequence[str],
    grid_explicit: Sequence[float],
    grid_implicit: Sequence[float],
) -> Tuple[Dict[str, float], List[dict]]:
    """Grid-search the two decoding thresholds on *validation* scores (maximise ACS F1)."""
    from src.evaluation import end_to_end_report
    from models.utils import triples_of

    rows = []
    for te in grid_explicit:
        for ti in grid_implicit:
            pred = triples_of(decode_candidates(scores, labels, "tune", te, ti))
            r = end_to_end_report(gold, pred)
            rows.append(
                {
                    "tau_explicit": te,
                    "tau_implicit": ti,
                    "acs_f1": r["acs_f1"],
                    "aspect_sentiment_f1": r["aspect_sentiment_f1"],
                }
            )
    best = max(rows, key=lambda r: (r["acs_f1"], -abs(r["tau_explicit"] - 0.5) - abs(r["tau_implicit"] - 0.5)))
    return {"tau_explicit": best["tau_explicit"], "tau_implicit": best["tau_implicit"]}, rows


class TransformerPredictor:
    """Load a saved STRATOS checkpoint and run CPU inference on sentences or free text."""

    def __init__(self, checkpoint_dir: str | Path, device: str = "cpu", num_threads: Optional[int] = None) -> None:
        import torch
        from transformers import AutoConfig

        from models.advanced import ABSATokenizer, TransformerABSA

        self.dir = Path(checkpoint_dir)
        if not (self.dir / "stratos_meta.json").exists():
            raise FileNotFoundError(f"No STRATOS checkpoint found in {self.dir}")
        if num_threads:
            torch.set_num_threads(num_threads)
        self.meta = json.loads((self.dir / "stratos_meta.json").read_text(encoding="utf-8"))
        self.labels: List[str] = self.meta["labels"]
        self.tokenizer = ABSATokenizer(str(self.dir / "encoder"), self.meta["max_length"])
        enc_cfg = AutoConfig.from_pretrained(self.dir / "encoder")
        # Architecture rebuilt from the saved config: no pretrained download needed at inference.
        model = TransformerABSA(
            len(self.labels), encoder_config=enc_cfg, conditioning=self.meta["conditioning"], dropout=0.0
        )
        # Weights are stored in half precision; load_state_dict converts them to float32 one tensor at a time.
        state = torch.load(self.dir / "model.pt", map_location=device, weights_only=True, mmap=True)
        model.load_state_dict(state)
        del state
        self.model = model.to(device).eval()
        self.device = device
        self.tau_explicit = float(self.meta["thresholds"]["tau_explicit"])
        self.tau_implicit = float(self.meta["thresholds"]["tau_implicit"])
        self.name = self.meta.get("model_name", "transformer")

    @property
    def size_mb(self) -> float:
        """Size on disk of the weight file in MB."""
        return (self.dir / "model.pt").stat().st_size / 1e6

    def score(
        self,
        sentences: Sequence[Sentence],
        batch_size: int = 32,
        gold_candidates: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
    ) -> List[SentenceScores]:
        """Run the model and return raw candidate scores.

        Args:
            sentences: Sentences to analyse.
            batch_size: Inference batch size.
            gold_candidates: If given, score these spans instead of extracted ones
                (used for gold-aspect sentiment classification).
        """
        from models.advanced import score_sentences

        return score_sentences(self.model, self.tokenizer, sentences, batch_size, gold_candidates)

    def predict(self, sentences: Sequence[Sentence], use_implicit: bool = True) -> List[List[Prediction]]:
        """Predict triples for pre-tokenised sentences with the frozen validation thresholds."""
        return decode_candidates(
            self.score(sentences), self.labels, self.name, self.tau_explicit, self.tau_implicit, use_implicit
        )

    def predict_gold_sentiment(
        self, sentences: Sequence[Sentence], items: Sequence[Tuple[str, Tuple[int, int], str]]
    ) -> List[str]:
        """Polarity of gold candidates (gold-aspect sentiment classification)."""
        by_id = {s.sid: s for s in sentences}
        sc = self.score([by_id[sid] for sid, _, _ in items], gold_candidates=[[span] for _, span, _ in items])
        return [sentiment_from_probs(x.candidates[0].probs, self.labels)[0] for x in sc]

    def analyse_text(self, text: str) -> Tuple[List[Sentence], List[List[Prediction]], float, List[bool]]:
        """Analyse free text; returns sentences, predictions, latency (ms) and truncation flags."""
        sents = text_to_sentences(text)
        t0 = time.perf_counter()
        scores = self.score(sents) if sents else []
        preds = decode_candidates(scores, self.labels, self.name, self.tau_explicit, self.tau_implicit)
        ms = (time.perf_counter() - t0) * 1000
        lengths = [len(self.tokenizer.tok(s.tokens, is_split_into_words=True)["input_ids"]) for s in sents]
        return sents, preds, ms, [n > self.tokenizer.max_length for n in lengths]


def load_model(checkpoint_dir: str | Path):
    """Load any saved STRATOS model (rule-based, traditional ML or Transformer) from its directory."""
    d = Path(checkpoint_dir)
    meta_path = d / "stratos_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No STRATOS model in {d} (missing stratos_meta.json)")
    if (d / "model.joblib").exists():
        import joblib

        model = joblib.load(d / "model.joblib")
        model.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model.dir = d
        return model
    return TransformerPredictor(d)


def model_size_mb(checkpoint_dir: str | Path) -> float:
    """Total size on disk of a saved model directory, in MB."""
    return sum(f.stat().st_size for f in Path(checkpoint_dir).rglob("*") if f.is_file()) / 1e6
