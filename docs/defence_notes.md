# Defence notes — explaining every design choice

Short, plain-language answers to the questions an examiner is likely to ask. Numbers refer to files in
`results/`; formulas are in `docs/metrics.md`.

## Data and preprocessing

**What exactly is in Laptop-ACOS?** 4,076 Amazon laptop-review *sentences* (not full reviews). Each opinion
is a quadruple: aspect span (or NULL), category `ENTITY#ATTRIBUTE` (e.g. `BATTERY#OPERATION_PERFORMANCE`),
opinion span (or NULL) and polarity. We keep three elements: (aspect, category, polarity).

**Why drop the opinion span?** Option 7 asks for aspects and their sentiment, not opinion-term extraction,
and the business layer aggregates (category, polarity). Dropping it means two quadruples that differ only by
their opinion word become one triple — we de-duplicate them, in gold and predictions alike.

**Implicit aspect vs. implicit opinion?** Implicit *aspect*: the target is not written (*"way too
expensive"* → `LAPTOP#PRICE`, no aspect word). Implicit *opinion*: the aspect is written but no opinion
word is (*"it boots in 9 seconds"*). Only implicit aspects matter for our task; we detect them with a special
"implicit candidate".

**How did you check the span convention?** In the official repository's pre-tokenised files, `acer` becomes
`ace ##r` and is annotated `0,2` → the end index is exclusive. Unit tests encode this
(`speakers` = `12,13` is one word).

**Why not remove stop words / lowercase / lemmatise?** Negations (*not*, *n't*), intensifiers (*very*) and
contrast words (*but*) carry sentiment; removing them would destroy exactly what ABSA needs. The data is
already lower-cased; the Transformer uses its own sub-word tokenizer.

## Models

**Rule-based baseline in one sentence?** Look up aspect words learned from the training annotations, then sum
the polarity of opinion words in the same clause, flipping it after a negation; if no aspect word is found but
the sentence is polar, emit an implicit `LAPTOP#GENERAL` opinion.

**Why is the CRF a good baseline?** A CRF scores whole tag sequences, so it learns that `I` must follow `B`
and uses neighbouring words as features. It is fast and interpretable — a fair non-neural competitor.

**What does "aspect-conditioned" mean?** The classifier must know *which* aspect it is scoring. In *"the
screen is great but the battery dies fast"* the sentence is both positive and negative; only the aspect tells
which polarity applies. We condition by averaging the encoder states of the aspect's sub-tokens (span
pooling). Ablation 1 removes this to measure its value.

**Why one encoder for both tasks?** Efficiency (one pass per sentence on CPU) and multi-task learning: the
extraction signal and the classification signal share the same representations.

**Why sigmoid (multi-label) and not softmax?** One aspect can have several labels — e.g. *screen*: positive
colours (`DISPLAY#QUALITY`) but negative size (`DISPLAY#DESIGN_FEATURES`). Softmax would force exactly one.

**What is BIO tagging and sub-word alignment?** B = beginning of an aspect, I = inside, O = outside.
RoBERTa splits words into sub-tokens; we put the label on the first sub-token of each word and ignore the
others (`-100`) in the loss, so each word counts once.

**What is class weighting here?** In BCE, each label's positive term is multiplied by
`min(sqrt(N_neg/N_pos), 30)`: rare labels (e.g. `GRAPHICS#GENERAL|negative`) are not ignored. Ablation 3
removes it.

**Why can't you use the 0.5 threshold?** Class weighting deliberately inflates positive probabilities, so
0.5 is arbitrary. We choose the two decoding thresholds on the validation set — never on test.

**Which pretrained weights?** RoBERTa-base as packaged in spaCy's `en_core_web_trf` (the sandbox could not
reach the Hugging Face Hub). Same architecture and tokenizer as `roberta-base`, but further fine-tuned by spaCy
on OntoNotes; the export was verified numerically. Re-running with the official `roberta-base` only requires
`--encoder roberta-base`.

## Evaluation

**Exact match — isn't it harsh?** Yes: predicting *"battery"* when gold is *"battery life"* counts as one
false positive and one false negative. It is the standard ABSA protocol and makes systems comparable.

**Gold-aspect vs. end-to-end?** Gold-aspect sentiment gives each model the correct aspects and asks only for
the polarity — it isolates sentiment ability. End-to-end scores everything (extraction + category +
polarity). Never compare the two numbers directly.

**What is the paired bootstrap?** Resample the 816 test sentences with replacement 2,000 times; for each
resample compute both systems' F1 *on the same sentences*; the spread gives a 95% interval for each score and
for their difference. If the interval of the difference excludes 0, the improvement is supported.

**Seeds vs. bootstrap?** Bootstrap = uncertainty due to *which test sentences* we happened to have. Seeds =
uncertainty due to *training randomness* (initialisation, batch order). They answer different questions.

**Why sentence accuracy is so low?** A sentence counts as correct only if *every* triple (span, category,
polarity) is right and nothing extra is predicted — with 114 categories this is very strict.

## Business layer

**What does the priority score mean?** The share of all aspect mentions that are negative mentions of that
category. Example: 100 × 50 negative `LAPTOP#GENERAL` mentions / 1,040 mentions ≈ 4.8. It combines how often
an aspect is discussed and how negative it is. It is *not* revenue impact or causality.

**Why compare gold and predicted rankings?** A model with decent F1 can still distort decisions if its errors
are concentrated (e.g. it systematically misses negative implicit opinions on price). Spearman's ρ and top-3
overlap measure whether the decision-relevant output survives model errors.

**Are the quadrant lines "true" thresholds?** No — they are descriptive heuristics (mean share, overall
negative rate) chosen to make the chart readable, and the app says so.

**Ethics?** Reviews are public but written by people: we use no user identifiers; aggregated insights should
support, not replace, human judgement; each model is evaluated on its own domain (laptops or restaurants, English) and loses
much accuracy elsewhere; dataset licence uncertainty is disclosed and the data is not redistributed.

## Questions raised by the December 2026 audit

**Is the Transformer the best system?** On most metrics it has the highest point estimate, and its lead over the
CRF is supported by the bootstrap for aspect extraction, aspect-sentiment F1 and gold-aspect macro-F1. It is
*not* supported on ACS F1 (+0.020, CI [−0.010, 0.050]) or implicit-category F1. The rule-based system is slightly
better at deciding whether a sentence has an implicit aspect (0.637 vs 0.621).

**Who reviewed the 46 qualitative error notes?** They were drafted with AI assistance from the gold and predicted
tuples and are labelled "human verification pending". An earlier version called them "manually reviewed"
and, because of an id collision (`TRA-` for both `transformer` and `traditional_ml`), also copied them onto 46 CRF
errors. Both problems were fixed; a regression test guards the ids.

**Why are some result files missing from GitHub?** The ACOS repository has no licence. Files that quote review
text stay local; prediction files keep only ids, offsets, labels and scores; a CI check looks for leaked sentences.

**Do the 6 test sentences that also appear in training inflate the scores?** No: removing them changes every main
metric by at most 0.009 and does not change the ordering of the systems.

**Which encoder did you fine-tune?** The RoBERTa-base encoder from spaCy `en_core_web_trf` 3.8.0, which Explosion
had further fine-tuned on OntoNotes 5 — not the vanilla `roberta-base`. The Hub was unreachable.

**Is the model under-trained?** Yes. Retrained for up to 12 epochs with early stopping on dev, it peaks at epoch 10
with test ACS F1 0.401 (+0.058 over the reference, supported), and its margin over the CRF becomes supported. It is
one seed, run after the main results, so it is reported as supplementary and the reference was kept.

## Questions about the restaurant extension

**Why restaurants?** Same authors, format and annotation scheme, so only the domain changes. It answers "does the
method work outside laptops?" with the same code and the same Transformer settings.

**Why are restaurant scores higher?** Mostly an easier label space: 12 categories instead of 114. The two test sets
are different, so the scores must not be compared directly. Compare systems *within* a domain.

**Is RoBERTa's lead certain here?** Yes: all five bootstrap intervals exclude 0, for example ACS F1 +0.143
[0.103, 0.183] over the CRF. On laptops this margin is not supported with the 6-epoch reference.

**Why report 0.600 when another seed gives 0.667?** Seed 13 was fixed before looking at the test. Picking the best seed
afterwards would be cheating. The average of the three is 0.642.

**Why do the seeds differ so much?** The decision threshold is chosen on only 171 dev sentences. Seed 13 got a low one
(0.5), so it sometimes gives several labels to the same aspect, which creates false positives.

**What happens without retraining?** The CRF and the rules rely on domain words and collapse (aspect F1 about 0.02 to
0.21). RoBERTa keeps 79 to 84% of its aspect F1. Categories cannot be compared because the labels are different.
