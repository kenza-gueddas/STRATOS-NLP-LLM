# Model card — STRATOS Transformer (reference checkpoint `checkpoints/transformer`)

| Item | Value |
|---|---|
| Task | Explicit + implicit aspect-based sentiment: (aspect span or NULL, `ENTITY#ATTRIBUTE` category, polarity) |
| Architecture | RoBERTa-base encoder (125.4M parameters) + BIO head + span-pooled multi-label head (237 `CATEGORY\|sentiment` sigmoids); one encoder pass per sentence |
| Pretrained weights | **RoBERTa-base encoder taken from spaCy `en_core_web_trf` 3.8.0** (further fine-tuned by Explosion on OntoNotes 5), exported to Hugging Face format by `data/scripts/export_spacy_roberta.py` and verified numerically (max abs. hidden-state difference 6.1e-6). **It is not the vanilla Hugging Face `roberta-base` checkpoint**; results with `roberta-base` were not measured |
| Training data | Laptop-ACOS train split (2,934 sentences), commit `45d179a` |
| Selection | dev split only: encoder LR 5e-5 (vs 2e-5), head LR 5e-4, 6 epochs, best epoch by tuned dev ACS F1; thresholds τe = 0.9, τi = 0.7 |
| Loss | CE(BIO) + BCE with positive weights min((N⁻/N⁺)^0.5, 30) |
| Hardware | 2 CPU cores, no GPU; 1,271 s for the final training run (tuning: 3 configurations, 3,632 s in total including one incomplete run); peak RSS ≈ 3.3 GB |
| Inference | CPU, median 39.7 ms / p95 52.2 ms per sentence; 256 MB on disk (fp16 weights) |
| Seed | 13 (seeds 42 and 7 trained for variance) |

## Test performance (816 sentences)

Explicit aspect F1 0.810 · implicit category F1 0.406 · implicit sentence detection F1 0.621 (rule-based: 0.637) · gold-aspect sentiment accuracy 0.863 / macro-F1 0.618 ·
aspect-sentiment F1 0.680 · ACS F1 0.342 (3 seeds: 0.351 ± 0.008) · sentence accuracy 0.262.
Neutral gold aspects: 3/60 recovered. Against CRF + LogReg the margin is supported by the paired bootstrap for
explicit aspect F1, aspect-sentiment F1 and gold-aspect macro-F1, but **not** for ACS F1 (+0.020, 95% CI
[−0.010, 0.050]) nor implicit-category F1 (+0.063, [−0.004, 0.129]).

**Scores are not probabilities.** Expected calibration error of tuple scores: 0.387 on test (0.359 on dev);
the scores are over-confident. The operational threshold 0.7 is an F1-maximising cut-off chosen on dev (the
0.70 precision target was unreachable); it filters predictions but does **not** turn scores into reliable
probabilities (test precision at 0.7: 0.442).

## Supplementary: longer training

The same configuration trained for up to 12 epochs with early stopping on dev (`checkpoints/long_es12`, seed 13,
best epoch 10, 2,458 s) reaches on test: explicit aspect F1 0.816, implicit-category F1 0.503, implicit sentence
detection F1 0.716, aspect-sentiment F1 0.709, ACS F1 0.401, gold-aspect macro-F1 0.665. It is **not** the
reference checkpoint: all other analyses use the 6-epoch model. Single seed; decided after the audit.

## Restaurant model (`checkpoints/restaurant/transformer`)

Same architecture and hyper-parameters, no new tuning, trained on Restaurant-ACOS (1,530 sentences) for up to 12
epochs with early stopping. Seed 13 (fixed in advance): best epoch 7, 1,155 s, τe = 0.5, τi = 0.7. Test (583
sentences): explicit aspect F1 0.830, implicit-category F1 0.582, aspect-sentiment F1 0.702, ACS F1 0.600,
gold-aspect macro-F1 0.667, sentence accuracy 0.413. Three seeds: ACS F1 0.642 ± 0.037 (seed 13 is the lowest; it was
not replaced after seeing the test scores). All five bootstrapped margins over CRF + LogReg are supported. ECE 0.293
on test. With τe = 0.5 some spans receive several labels, sometimes with opposite polarities.

Without retraining, explicit aspect F1 falls from 0.830 to 0.653 on restaurants (12-epoch laptop model) and from
0.816 to 0.689 on laptops (restaurant model): do not use a model outside its own domain without re-evaluation.

## Intended use

Exploratory analysis of English laptop- or restaurant-review sentences (with the matching model), with a human reviewing the supporting evidence.
**Not** for autonomous product or business decisions, not a representative market measurement, other domains or languages without re-evaluation, nor for assessing
individual reviewers.

## Known limitations

Category (attribute) confusion is the main error (42% of errors); neutral and rare labels are rarely predicted;
independent sigmoids can output contradictory polarities for the same implicit category (e.g. "way too
expensive" → `LAPTOP#PRICE` negative and positive); scores are raw, not probabilities; categories absent from
training cannot be predicted. Licence of the training data is unknown: the checkpoint is not redistributed.
