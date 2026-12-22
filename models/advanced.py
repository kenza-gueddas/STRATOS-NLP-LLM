"""STRATOS advanced model: a multi-task RoBERTa for explicit and implicit ABSA.

Architecture (one shared encoder, two task heads)::

    words ──► RoBERTa encoder ──► H (subword states)
                                  ├─► BIO head (token classification on the first
                                  │   sub-token of every word)  -> explicit aspect spans
                                  └─► candidate classifier
                                        input  = [h_CLS ; r_cand]
                                        r_cand = mean of H over the candidate's sub-tokens (explicit)
                                               = learned "implicit aspect" vector     (implicit)
                                        output = sigmoid over the |L| CATEGORY|sentiment labels

The candidate classifier is *conditioned on the aspect* through span pooling
over contextual states, as in span-based extract-then-classify ABSA (Hu et al.,
2019). Using a joint ``CATEGORY|sentiment`` multi-label output follows the
category-sentiment step of Extract-Classify-ACOS (Cai et al., 2021) and lets one
aspect carry several category/polarity combinations. The implicit candidate is
scored for every sentence independently of the extracted spans.

Ablation switches (one component at a time):

* ``conditioning=False``  -- r_cand is replaced by a learned *type* vector
  (explicit vs. implicit), so the classifier sees the sentence but not *which*
  aspect it is scoring;
* ``freeze_encoder=True`` -- encoder weights are not updated;
* class weighting / implicit inference are controlled in training / decoding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

BIO_LABELS: Tuple[str, ...] = ("O", "B", "I")
IGNORE_INDEX = -100


@dataclass
class EncodedBatch:
    """Tensors for a batch of sentences and their aspect candidates."""

    input_ids: torch.Tensor  # (B, T)
    attention_mask: torch.Tensor  # (B, T)
    bio_labels: torch.Tensor  # (B, T) with IGNORE_INDEX on non-first sub-tokens / specials
    cand_sentence: torch.Tensor  # (C,) index of the sentence of each candidate
    cand_mask: torch.Tensor  # (C, T) 1 on the sub-tokens of an explicit candidate
    cand_implicit: torch.Tensor  # (C,) bool
    cand_labels: Optional[torch.Tensor]  # (C, L) multi-hot, None at inference
    word_ids: List[List[Optional[int]]]  # sub-token -> word index, per sentence
    truncated: List[bool]  # whether a sentence lost words to max_length


class ABSATokenizer:
    """Word-level <-> sub-token alignment for pre-tokenised review sentences."""

    def __init__(self, name_or_path: str, max_length: int = 160) -> None:
        kwargs = {"add_prefix_space": True} if "roberta" in name_or_path.lower() else {}
        self.tok = AutoTokenizer.from_pretrained(name_or_path, use_fast=True, **kwargs)
        self.max_length = max_length

    def encode(
        self,
        batch_words: Sequence[Sequence[str]],
        bio: Optional[Sequence[Sequence[str]]] = None,
        candidates: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
        cand_labels: Optional[Sequence[Sequence[Sequence[int]]]] = None,
        n_labels: int = 0,
    ) -> EncodedBatch:
        """Tokenise words, align BIO labels to first sub-tokens and build candidate masks.

        Args:
            batch_words: Pre-tokenised sentences.
            bio: Optional word-level BIO tags (training).
            candidates: Per sentence, candidate spans; ``(-1, -1)`` = implicit candidate.
            cand_labels: Per sentence and candidate, indices of gold labels (training).
            n_labels: Size of the label space (needed when ``cand_labels`` is given).
        """
        enc = self.tok(
            [list(w) for w in batch_words],
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        B, T = enc["input_ids"].shape
        bio_labels = torch.full((B, T), IGNORE_INDEX, dtype=torch.long)
        word_ids_all, truncated = [], []
        rows, masks, implicit, labels = [], [], [], []
        for b in range(B):
            wids = enc.word_ids(b)
            word_ids_all.append(wids)
            seen = [w for w in wids if w is not None]
            truncated.append(len(set(seen)) < len(batch_words[b]))
            prev = None
            for t, w in enumerate(wids):
                if w is not None and w != prev and bio is not None:
                    bio_labels[b, t] = BIO_LABELS.index(bio[b][w])
                prev = w
            if candidates is None:
                continue
            for c, (s, e) in enumerate(candidates[b]):
                m = torch.zeros(T)
                if s >= 0:
                    for t, w in enumerate(wids):
                        if w is not None and s <= w < e:
                            m[t] = 1.0
                    if m.sum() == 0:  # span fully truncated away -> skip candidate
                        continue
                rows.append(b)
                masks.append(m)
                implicit.append(s < 0)
                if cand_labels is not None:
                    y = torch.zeros(n_labels)
                    y[list(cand_labels[b][c])] = 1.0
                    labels.append(y)
        return EncodedBatch(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            bio_labels=bio_labels,
            cand_sentence=torch.tensor(rows, dtype=torch.long),
            cand_mask=torch.stack(masks) if masks else torch.zeros((0, T)),
            cand_implicit=torch.tensor(implicit, dtype=torch.bool),
            cand_labels=(
                torch.stack(labels) if labels else (torch.zeros((0, n_labels)) if cand_labels is not None else None)
            ),
            word_ids=word_ids_all,
            truncated=truncated,
        )


class TransformerABSA(nn.Module):
    """Shared-encoder model with a BIO head and an aspect-conditioned multi-label head."""

    def __init__(
        self,
        n_labels: int,
        encoder_name_or_path: Optional[str] = None,
        encoder_config=None,
        conditioning: bool = True,
        freeze_encoder: bool = False,
        dropout: float = 0.1,
    ) -> None:
        """Build the model from pretrained weights or (for reloading a checkpoint) from a config."""
        super().__init__()
        if encoder_config is not None:
            self.encoder = AutoModel.from_config(encoder_config, add_pooling_layer=False)
        elif encoder_name_or_path is not None:
            self.encoder = AutoModel.from_pretrained(encoder_name_or_path, add_pooling_layer=False)
        else:
            raise ValueError("encoder_name_or_path or encoder_config is required")
        hidden = self.encoder.config.hidden_size
        self.conditioning = conditioning
        self.dropout = nn.Dropout(dropout)
        self.bio_head = nn.Linear(hidden, len(BIO_LABELS))
        self.implicit_vector = nn.Parameter(torch.zeros(hidden).normal_(0, 0.02))
        self.type_embedding = nn.Embedding(2, hidden)  # used only without conditioning
        self.cls_head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_labels)
        )
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Contextual states ``(B, T, H)`` and BIO logits ``(B, T, 3)``."""
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = self.dropout(h)
        return h, self.bio_head(h)

    def classify(
        self, h: torch.Tensor, cand_sentence: torch.Tensor, cand_mask: torch.Tensor, cand_implicit: torch.Tensor
    ) -> torch.Tensor:
        """Label logits ``(C, L)`` for candidates, given the encoder states of their sentences."""
        if cand_sentence.numel() == 0:
            return h.new_zeros((0, self.cls_head[-1].out_features))
        h_c = h[cand_sentence]  # (C, T, H)
        cls = h_c[:, 0]
        if self.conditioning:
            denom = cand_mask.sum(1, keepdim=True).clamp(min=1.0)
            span = (cand_mask.unsqueeze(-1) * h_c).sum(1) / denom  # mean pooling over the span
            rep = torch.where(cand_implicit.unsqueeze(-1), self.implicit_vector.expand_as(span), span)
        else:
            rep = self.type_embedding(cand_implicit.long())  # aspect identity removed
        return self.cls_head(torch.cat([cls, rep], dim=-1))

    def forward(self, batch: EncodedBatch) -> Dict[str, torch.Tensor]:
        """Return BIO logits ``(B, T, 3)`` and candidate label logits ``(C, L)``."""
        h, bio_logits = self.encode(batch.input_ids, batch.attention_mask)
        cand = self.classify(h, batch.cand_sentence, batch.cand_mask, batch.cand_implicit)
        return {"bio_logits": bio_logits, "cand_logits": cand}


def multitask_loss(
    out: Dict[str, torch.Tensor],
    batch: EncodedBatch,
    pos_weight: Optional[torch.Tensor] = None,
    cls_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Cross-entropy on BIO tags + weighted binary cross-entropy on candidate labels.

    ``pos_weight`` re-weights the positive term of each label (class weighting);
    padding, special tokens and non-first sub-tokens carry ``IGNORE_INDEX``.
    """
    bio = nn.functional.cross_entropy(
        out["bio_logits"].reshape(-1, len(BIO_LABELS)), batch.bio_labels.reshape(-1), ignore_index=IGNORE_INDEX
    )
    if batch.cand_labels is not None and batch.cand_labels.numel() > 0:
        cls = nn.functional.binary_cross_entropy_with_logits(
            out["cand_logits"], batch.cand_labels, pos_weight=pos_weight
        )
    else:
        cls = bio.new_zeros(())
    return {"loss": bio + cls_weight * cls, "bio_loss": bio.detach(), "cls_loss": cls.detach()}


@torch.no_grad()
def score_sentences(
    model: TransformerABSA,
    tokenizer: ABSATokenizer,
    sentences: Sequence,
    batch_size: int = 32,
    gold_candidates: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
):
    """Extract spans and score candidates with a single encoder pass per batch.

    Returns a list of :class:`src.inference.SentenceScores` (explicit candidates
    first, then the implicit candidate). With ``gold_candidates``, the given
    spans are scored instead of extracted ones (span confidence = 1).
    """
    from src.inference import CandidateScores, SentenceScores
    from src.preprocessing import bio_to_spans

    model.eval()
    results: List = [None] * len(sentences)
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i].tokens))
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        batch_sents = [sentences[i] for i in idx]
        enc = tokenizer.encode([s.tokens for s in batch_sents])
        h, bio_logits = model.encode(enc.input_ids, enc.attention_mask)
        bio_probs = bio_logits.softmax(-1)
        cand_spans, cand_conf = [], []
        for b, sent in enumerate(batch_sents):
            wids = enc.word_ids[b]
            first = {}
            for t, w in enumerate(wids):
                if w is not None and w not in first:
                    first[w] = t
            n_words = len(sent.tokens)
            word_probs = [bio_probs[b, first[w]] if w in first else None for w in range(n_words)]
            tags = [BIO_LABELS[int(p.argmax())] if p is not None else "O" for p in word_probs]
            if gold_candidates is not None:
                spans = [c for c in gold_candidates[idx[b]] if c[0] >= 0]
                conf = [1.0] * len(spans)
            else:
                spans = bio_to_spans(tags)
                conf = [min(float(word_probs[w].max()) for w in range(s, e)) for s, e in spans]
            implicit_needed = gold_candidates is None or (-1, -1) in gold_candidates[idx[b]]
            cand_spans.append(spans + ([(-1, -1)] if implicit_needed else []))
            cand_conf.append(conf + ([1.0] if implicit_needed else []))
        rows, masks, implicit = [], [], []
        T = enc.input_ids.shape[1]
        for b, spans in enumerate(cand_spans):
            for s, e in spans:
                m = torch.zeros(T)
                if s >= 0:
                    for t, w in enumerate(enc.word_ids[b]):
                        if w is not None and s <= w < e:
                            m[t] = 1.0
                rows.append(b)
                masks.append(m)
                implicit.append(s < 0)
        logits = model.classify(
            h,
            torch.tensor(rows, dtype=torch.long),
            torch.stack(masks) if masks else torch.zeros((0, T)),
            torch.tensor(implicit, dtype=torch.bool),
        )
        probs = logits.sigmoid().numpy()
        k = 0
        for b, (spans, confs) in enumerate(zip(cand_spans, cand_conf)):
            cands = []
            for span, c in zip(spans, confs):
                cands.append(CandidateScores(span=span, span_confidence=c, probs=probs[k]))
                k += 1
            results[idx[b]] = SentenceScores(sentence=batch_sents[b], candidates=cands)
    return results


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
