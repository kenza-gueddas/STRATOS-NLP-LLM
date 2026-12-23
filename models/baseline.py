"""The two STRATOS baselines.

1. :class:`RuleBasedABSA` -- transparent dictionary + lexicon rules.
   * Aspect dictionary built from *training* annotations: a term is kept if it
     is annotated as an aspect in at least ``min_precision`` of its training
     occurrences (precision filter), and maps to its most frequent category.
   * Greedy longest-match keyword matching for explicit aspects.
   * Sentiment: opinion words from a domain lexicon (training opinion spans)
     backed by the general-purpose VADER lexicon (Hutto & Gilbert, 2014),
     restricted to the aspect's clause, with negation flipping (3-word scope)
     and intensifier / diminisher scaling.
   * Implicit aspects: category trigger words mined from training sentences
     with implicit aspects; otherwise a default implicit opinion on the
     most frequent implicit category (``LAPTOP#GENERAL``) when no explicit aspect is found but the sentence is polar.

2. :class:`TraditionalMLABSA` -- supervised, non-neural pipeline.
   * Linear-chain CRF (sklearn-crfsuite) with lexical/orthographic window
     features for BIO aspect extraction.
   * One-vs-rest Logistic Regression over ``CATEGORY|sentiment`` labels, on
     TF-IDF features of the sentence + the candidate aspect words + the
     candidate's local context window + an implicit-candidate flag, so the
     prediction is conditioned on the candidate. The implicit candidate is
     scored for every sentence; decoding uses the shared thresholding rule.
"""

from __future__ import annotations

import itertools
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from scipy import sparse

from models.utils import Prediction, make_prediction, triples_of
from src.evaluation import end_to_end_report
from src.inference import CandidateScores, SentenceScores, decode_candidates, sentiment_from_probs, tune_thresholds
from src.preprocessing import Sentence, bio_tags, candidate_labels, explicit_spans, label_space

NEGATIONS = {
    "not",
    "no",
    "never",
    "nothing",
    "none",
    "nobody",
    "neither",
    "nor",
    "without",
    "hardly",
    "barely",
    "cannot",
    "t",
    "isn",
    "wasn",
    "doesn",
    "don",
    "didn",
    "won",
    "wouldn",
    "couldn",
    "shouldn",
    "aren",
    "weren",
    "hasn",
    "haven",
}
INTENSIFIERS = {
    "very": 1.5,
    "really": 1.5,
    "super": 1.5,
    "so": 1.3,
    "extremely": 1.8,
    "incredibly": 1.8,
    "too": 1.3,
    "absolutely": 1.6,
    "highly": 1.5,
    "quite": 1.2,
    "pretty": 1.2,
}
DIMINISHERS = {"slightly": 0.5, "somewhat": 0.5, "bit": 0.6, "little": 0.6, "fairly": 0.7, "kinda": 0.6}
CLAUSE_BREAKS = {",", ".", ";", "!", "?", "but", "however", "although", "though", "while", "except", ":"}
STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "it",
    "is",
    "was",
    "this",
    "that",
    "i",
    "my",
    "with",
    "as",
    "at",
    "be",
    "have",
    "has",
    "had",
    "are",
    "were",
    "me",
    "you",
    "its",
    "it",
    "'",
    "s",
    ".",
    ",",
    "!",
    "?",
    "-",
    "(",
    ")",
    "they",
    "we",
    "so",
    "but",
    "just",
    "one",
}


def load_vader_lexicon() -> Dict[str, float]:
    """Load the VADER lexicon shipped with the ``vaderSentiment`` package (valence in [-4, 4])."""
    import vaderSentiment

    path = Path(os.path.dirname(vaderSentiment.__file__)) / "vader_lexicon.txt"
    lex = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            try:
                lex[parts[0]] = float(parts[1]) / 4.0
            except ValueError:
                continue
    return lex


# --------------------------------------------------------------------------------------------
# Baseline 1: rule-based
# --------------------------------------------------------------------------------------------
class RuleBasedABSA:
    """Dictionary and lexicon rules; no probabilistic scores (score = None)."""

    name = "rule_based"

    def __init__(
        self,
        min_precision: float = 0.3,
        min_count: int = 1,
        window: int = 6,
        neutral_band: float = 0.0,
        trigger_precision: float = 0.6,
        trigger_min_count: int = 3,
        default_implicit: bool = True,
    ) -> None:
        self.min_precision = min_precision
        self.min_count = min_count
        self.window = window
        self.neutral_band = neutral_band
        self.trigger_precision = trigger_precision
        self.trigger_min_count = trigger_min_count
        self.default_implicit = default_implicit

    # ---------------- fitting ----------------
    def fit(self, train: Sequence[Sentence]) -> "RuleBasedABSA":
        """Build the aspect dictionary, domain opinion lexicon and implicit triggers from training data."""
        term_cats: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)
        annotated: Counter = Counter()
        for s in train:
            for a, b in explicit_spans(s.triples):
                annotated[tuple(s.tokens[a:b])] += 1
            for a, b, c, _ in s.triples:
                if a >= 0:
                    term_cats[tuple(s.tokens[a:b])][c] += 1
        occurrences: Counter = Counter()
        max_len = max((len(t) for t in term_cats), default=1)
        for s in train:
            for n in range(1, max_len + 1):
                for i in range(len(s.tokens) - n + 1):
                    gram = tuple(s.tokens[i : i + n])
                    if gram in term_cats:
                        occurrences[gram] += 1
        self.term_stats = {
            t: (annotated[t], occurrences[t], cats.most_common(1)[0][0]) for t, cats in term_cats.items()
        }
        self.max_term_len = max_len

        # Domain opinion lexicon from training opinion spans (single words only).
        pol = defaultdict(Counter)
        for s in train:
            for q in s.quads:
                if not q.implicit_opinion and q.opinion[1] - q.opinion[0] == 1:
                    pol[s.tokens[q.opinion[0]]][q.sentiment] += 1
        self.domain_lex = {}
        for w, c in pol.items():
            n = sum(c.values())
            if n >= 2 and w not in NEGATIONS:
                self.domain_lex[w] = (c["positive"] - c["negative"]) / n
        self.vader = load_vader_lexicon()

        # Implicit-category trigger words.
        word_cat: Dict[str, Counter] = defaultdict(Counter)
        word_n: Counter = Counter()
        for s in train:
            words = {w for w in s.tokens if w not in STOPWORDS and w.isalpha()}
            imp = {c for a, _, c, _ in s.triples if a < 0}
            for w in words:
                word_n[w] += 1
                for c in imp:
                    word_cat[w][c] += 1
        imp_cats = Counter(c for s in train for a, _, c, _ in s.triples if a < 0)
        self.default_category = imp_cats.most_common(1)[0][0]  # LAPTOP#GENERAL, RESTAURANT#GENERAL
        self.triggers = {}
        for w, cats in word_cat.items():
            c, n = cats.most_common(1)[0]
            if n >= self.trigger_min_count and n / word_n[w] >= self.trigger_precision and c != self.default_category:
                self.triggers[w] = c
        return self

    def _lexicon(self) -> Dict[Tuple[str, ...], str]:
        return {
            t: c
            for t, (n_ann, n_occ, c) in self.term_stats.items()
            if n_ann >= self.min_count and n_ann / max(n_occ, 1) >= self.min_precision
        }

    # ---------------- sentiment ----------------
    def word_polarity(self, w: str) -> float:
        """Polarity of a word: domain lexicon first, VADER as back-off, else 0."""
        if w in self.domain_lex:
            return self.domain_lex[w]
        return self.vader.get(w, 0.0)

    def polarity_score(self, tokens: Sequence[str], lo: int, hi: int, exclude: Tuple[int, int] = (-1, -1)) -> float:
        """Sum of (negation / intensity adjusted) word polarities in ``tokens[lo:hi]``."""
        score = 0.0
        for i in range(lo, hi):
            if exclude[0] <= i < exclude[1]:
                continue
            p = self.word_polarity(tokens[i])
            if p == 0.0:
                continue
            prev = tokens[max(lo, i - 3) : i]
            if any(t in NEGATIONS for t in prev):
                p = -p
            for t in prev[-2:]:
                p *= INTENSIFIERS.get(t, 1.0) * DIMINISHERS.get(t, 1.0)
            score += p
        return score

    def clause_bounds(self, tokens: Sequence[str], a: int, b: int) -> Tuple[int, int]:
        """Clause around ``[a, b)`` bounded by punctuation / contrastive connectives and the window."""
        lo = a
        while lo > 0 and a - lo < self.window and tokens[lo - 1] not in CLAUSE_BREAKS:
            lo -= 1
        hi = b
        while hi < len(tokens) and hi - b < self.window and tokens[hi] not in CLAUSE_BREAKS:
            hi += 1
        return lo, hi

    def to_label(self, score: float) -> str:
        """Map a polarity score to a sentiment label (neutral inside the band)."""
        if score > self.neutral_band:
            return "positive"
        if score < -self.neutral_band:
            return "negative"
        return "neutral"

    def sentiment_for(self, sent: Sentence, span: Tuple[int, int]) -> str:
        """Sentiment of a candidate: its clause for explicit spans, the whole sentence otherwise."""
        if span[0] < 0:
            return self.to_label(self.polarity_score(sent.tokens, 0, len(sent.tokens)))
        lo, hi = self.clause_bounds(sent.tokens, *span)
        score = self.polarity_score(sent.tokens, lo, hi, exclude=span)
        if score == 0.0:  # back off to the whole sentence when the clause carries no opinion word
            score = self.polarity_score(sent.tokens, 0, len(sent.tokens), exclude=span)
        return self.to_label(score)

    # ---------------- prediction ----------------
    def match_aspects(self, tokens: Sequence[str]) -> List[Tuple[int, int, str]]:
        """Greedy longest-match of dictionary terms (non-overlapping)."""
        lex = self._lexicon()
        out, i = [], 0
        while i < len(tokens):
            for n in range(min(self.max_term_len, len(tokens) - i), 0, -1):
                gram = tuple(tokens[i : i + n])
                if gram in lex:
                    out.append((i, i + n, lex[gram]))
                    i += n
                    break
            else:
                i += 1
        return out

    def predict_one(self, sent: Sentence, use_implicit: bool = True) -> List[Prediction]:
        """Predict all triples of one sentence (implicit rules can be disabled for ablations)."""
        preds = [
            make_prediction(sent, (a, b), c, self.sentiment_for(sent, (a, b)), None, self.name)
            for a, b, c in self.match_aspects(sent.tokens)
        ]
        imp_cats = {self.triggers[w] for w in sent.tokens if w in self.triggers}
        sent_label = self.sentiment_for(sent, (-1, -1))
        if not imp_cats and not preds and self.default_implicit and sent_label != "neutral":
            imp_cats = {self.default_category}
        if not use_implicit:
            imp_cats = set()
        for c in sorted(imp_cats):
            preds.append(make_prediction(sent, (-1, -1), c, sent_label, None, self.name))
        return preds

    def predict(self, sentences: Sequence[Sentence], use_implicit: bool = True) -> List[List[Prediction]]:
        """Predict triples for every sentence."""
        return [self.predict_one(s, use_implicit) for s in sentences]

    def predict_gold_sentiment(
        self, sentences: Sequence[Sentence], items: Sequence[Tuple[str, Tuple[int, int], str]]
    ) -> List[str]:
        """Polarity of gold candidates (gold-aspect sentiment classification)."""
        by_id = {s.sid: s for s in sentences}
        return [self.sentiment_for(by_id[sid], span) for sid, span, _ in items]


# --------------------------------------------------------------------------------------------
# Baseline 2: CRF + logistic regression
# --------------------------------------------------------------------------------------------
def _shape(w: str) -> str:
    out = []
    for ch in w:
        k = "d" if ch.isdigit() else ("x" if ch.isalpha() else ch)
        if not out or out[-1] != k:
            out.append(k)
    return "".join(out)


def word_features(tokens: Sequence[str], i: int) -> Dict[str, object]:
    """CRF features of word ``i``: identity, affixes, shape and a +/-2 word window."""
    w = tokens[i]
    f: Dict[str, object] = {
        "bias": 1.0,
        "w": w,
        "suf3": w[-3:],
        "suf2": w[-2:],
        "pre3": w[:3],
        "shape": _shape(w),
        "isdigit": w.isdigit(),
        "isalpha": w.isalpha(),
        "len>3": len(w) > 3,
        "stop": w in STOPWORDS,
    }
    for d in (-2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(tokens):
            f[f"{d}:w"] = tokens[j]
            f[f"{d}:suf3"] = tokens[j][-3:]
        else:
            f[f"{d}:pad"] = True
    if i > 0:
        f["-1:w|w"] = tokens[i - 1] + "|" + w
    if i < len(tokens) - 1:
        f["w|+1:w"] = w + "|" + tokens[i + 1]
    return f


class TraditionalMLABSA:
    """CRF aspect extractor + aspect-conditioned one-vs-rest logistic regression."""

    name = "traditional_ml"

    def __init__(
        self,
        c1: float = 0.1,
        c2: float = 0.1,
        C: float = 4.0,
        class_weight: Optional[str] = None,
        context: int = 3,
        max_iter: int = 200,
        seed: int = 13,
    ) -> None:
        self.c1, self.c2, self.C, self.class_weight = c1, c2, C, class_weight
        self.context, self.max_iter, self.seed = context, max_iter, seed
        self.tau_explicit, self.tau_implicit = 0.5, 0.5

    # --------- extraction ---------
    def fit_crf(self, train: Sequence[Sentence]) -> None:
        """Train the BIO CRF."""
        import sklearn_crfsuite

        X = [[word_features(s.tokens, i) for i in range(len(s.tokens))] for s in train]
        y = [bio_tags(len(s.tokens), explicit_spans(s.triples)) for s in train]
        self.crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs", c1=self.c1, c2=self.c2, max_iterations=self.max_iter, all_possible_transitions=True
        )
        self.crf.fit(X, y)

    def extract(self, sentences: Sequence[Sentence]) -> List[List[Tuple[Tuple[int, int], float]]]:
        """Spans with a confidence = minimum marginal probability of the predicted tags."""
        from src.preprocessing import bio_to_spans

        X = [[word_features(s.tokens, i) for i in range(len(s.tokens))] for s in sentences]
        tags = self.crf.predict(X)
        margs = self.crf.predict_marginals(X)
        out = []
        for t, m in zip(tags, margs):
            out.append([((a, b), min(m[i][t[i]] for i in range(a, b))) for a, b in bio_to_spans(t)])
        return out

    # --------- classification ---------
    def _texts(self, sent: Sentence, span: Tuple[int, int]) -> Tuple[str, str, str]:
        if span[0] < 0:
            return sent.text, "", ""
        a, b = span
        ctx = sent.tokens[max(0, a - self.context) : a] + sent.tokens[b : b + self.context]
        return sent.text, " ".join(sent.tokens[a:b]), " ".join(ctx)

    def _features(self, items: Sequence[Tuple[Sentence, Tuple[int, int]]]):
        texts = [self._texts(s, sp) for s, sp in items]
        flag = sparse.csr_matrix(np.array([[1.0 if sp[0] < 0 else 0.0] for _, sp in items]))
        return sparse.hstack(
            [
                self.vec_sent.transform([t[0] for t in texts]),
                self.vec_asp.transform([t[1] for t in texts]),
                self.vec_ctx.transform([t[2] for t in texts]),
                flag,
            ]
        ).tocsr()

    def fit_classifier(self, train: Sequence[Sentence]) -> None:
        """Fit TF-IDF vocabularies and the one-vs-rest classifier on training candidates."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.multiclass import OneVsRestClassifier

        self.labels = label_space(train)
        index = {lab: i for i, lab in enumerate(self.labels)}
        items, Y = [], []
        for s in train:
            gold = candidate_labels(s)
            for cand in [c for c in gold if c[0] >= 0] + [(-1, -1)]:
                y = np.zeros(len(self.labels))
                y[[index[x] for x in gold.get(cand, [])]] = 1
                items.append((s, cand))
                Y.append(y)
        tok = dict(token_pattern=r"[^ ]+", lowercase=False, sublinear_tf=True)
        self.vec_sent = TfidfVectorizer(ngram_range=(1, 2), min_df=2, **tok).fit([s.text for s in train])
        self.vec_asp = TfidfVectorizer(ngram_range=(1, 1), **tok).fit([self._texts(s, c)[1] for s, c in items] + ["x"])
        self.vec_ctx = TfidfVectorizer(ngram_range=(1, 1), **tok).fit([self._texts(s, c)[2] for s, c in items] + ["x"])
        X = self._features(items)
        base = LogisticRegression(
            C=self.C, class_weight=self.class_weight, max_iter=1000, solver="liblinear", random_state=self.seed
        )
        self.clf = OneVsRestClassifier(base, n_jobs=1).fit(X, np.array(Y))

    def fit(self, train: Sequence[Sentence]) -> "TraditionalMLABSA":
        """Fit extractor and classifier on the training split."""
        self.fit_crf(train)
        self.fit_classifier(train)
        return self

    def score(
        self, sentences: Sequence[Sentence], gold_candidates: Optional[Sequence[Sequence[Tuple[int, int]]]] = None
    ) -> List[SentenceScores]:
        """Raw candidate scores (extracted spans + implicit candidate, or given gold candidates)."""
        if gold_candidates is None:
            spans = self.extract(sentences)
            cands = [sp + [((-1, -1), 1.0)] for sp in spans]
        else:
            cands = [[(c, 1.0) for c in g] for g in gold_candidates]
        items = [(s, c) for s, cs in zip(sentences, cands) for c, _ in cs]
        probs = self.clf.predict_proba(self._features(items)) if items else np.zeros((0, len(self.labels)))
        out, k = [], 0
        for s, cs in zip(sentences, cands):
            cl = []
            for c, conf in cs:
                cl.append(CandidateScores(span=c, span_confidence=float(conf), probs=probs[k]))
                k += 1
            out.append(SentenceScores(sentence=s, candidates=cl))
        return out

    def predict(self, sentences: Sequence[Sentence], use_implicit: bool = True) -> List[List[Prediction]]:
        """Predict triples with the validation-selected thresholds."""
        return decode_candidates(
            self.score(sentences), self.labels, self.name, self.tau_explicit, self.tau_implicit, use_implicit
        )

    def predict_gold_sentiment(
        self, sentences: Sequence[Sentence], items: Sequence[Tuple[str, Tuple[int, int], str]]
    ) -> List[str]:
        """Polarity of gold candidates (argmax sentiment over category labels)."""
        by_id = {s.sid: s for s in sentences}
        sc = self.score([by_id[sid] for sid, _, _ in items], [[span] for _, span, _ in items])
        return [sentiment_from_probs(x.candidates[0].probs, self.labels)[0] for x in sc]


# --------------------------------------------------------------------------------------------
# Fitting with validation-based model selection
# --------------------------------------------------------------------------------------------
def _grid(space: Dict[str, list]) -> List[dict]:
    keys = list(space)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(space[k] for k in keys))]


def fit_baseline(cfg: dict, data: Dict[str, List[Sentence]], out_dir: str | Path) -> dict:
    """Fit a baseline on train, select its hyper-parameters on dev, and save it.

    Every configuration of ``cfg["search"]`` is scored by validation ACS F1;
    the selection log is written to ``out_dir/selection.json``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_gold = [s.triples for s in data["dev"]]
    log = []
    t0 = time.time()
    if cfg["model_type"] == "rule_based":
        model = RuleBasedABSA(**cfg["params"]).fit(data["train"])
        for params in _grid(cfg["search"]):
            for k, v in params.items():
                setattr(model, k, v)
            if any(k.startswith("trigger") for k in params):
                model.fit(data["train"])
            r = end_to_end_report(dev_gold, triples_of(model.predict(data["dev"])))
            log.append({**params, "dev_acs_f1": r["acs_f1"], "dev_aspect_f1": r["aspect_f1"]})
            print(json.dumps(log[-1]), flush=True)
        best = max(log, key=lambda r: r["dev_acs_f1"])
        for k in cfg["search"]:
            setattr(model, k, best[k])
        model.fit(data["train"])
    else:
        best_model, best_f1 = None, -1.0
        for params in _grid(cfg["search"]):
            p = {**cfg["params"], **params}
            t = time.time()
            m = TraditionalMLABSA(**p).fit(data["train"])
            dev_scores = m.score(data["dev"])
            th, _ = tune_thresholds(
                dev_scores, dev_gold, m.labels, cfg["threshold_grid"]["explicit"], cfg["threshold_grid"]["implicit"]
            )
            m.tau_explicit, m.tau_implicit = th["tau_explicit"], th["tau_implicit"]
            r = end_to_end_report(dev_gold, triples_of(m.predict(data["dev"])))
            log.append(
                {
                    **params,
                    **th,
                    "dev_acs_f1": r["acs_f1"],
                    "dev_aspect_f1": r["aspect_f1"],
                    "fit_seconds": time.time() - t,
                }
            )
            print(json.dumps(log[-1]), flush=True)
            if r["acs_f1"] > best_f1:
                best_model, best_f1 = m, r["acs_f1"]
        model = best_model
        best = max(log, key=lambda r: r["dev_acs_f1"])
    fit_seconds = time.time() - t0
    joblib.dump(model, out_dir / "model.joblib")
    meta = {
        "model_name": cfg["model_name"],
        "model_type": cfg["model_type"],
        "selected": best,
        "search_seconds": fit_seconds,
        "config": cfg,
    }
    (out_dir / "stratos_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (out_dir / "selection.json").write_text(json.dumps(log, indent=2))
    return {"best_dev": best["dev_acs_f1"], "selected": best, "search_seconds": fit_seconds, "out_dir": str(out_dir)}
