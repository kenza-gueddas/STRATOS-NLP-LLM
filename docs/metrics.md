# Evaluation protocol and metric definitions

Implementation: `src/evaluation.py` (tested in `tests/test_metrics.py` on hand-computed toy examples).

## Target representation

For sentence $i$, the gold set $G_i$ and the predicted set $P_i$ contain **de-duplicated** triples
$t=(s,e,c,p)$: word span $[s,e)$ (implicit aspect: $s=e=-1$), official category $c$ and polarity
$p\in\{\text{neg},\text{neu},\text{pos}\}$. A *view* $v$ projects a triple set onto the elements being scored.

## Micro-averaged precision, recall, F1

$$TP_v=\sum_i |v(G_i)\cap v(P_i)|,\quad FP_v=\sum_i |v(P_i)\setminus v(G_i)|,\quad FN_v=\sum_i |v(G_i)\setminus v(P_i)|$$

$$P_v=\frac{TP_v}{TP_v+FP_v},\qquad R_v=\frac{TP_v}{TP_v+FN_v},\qquad F1_v=\frac{2P_vR_v}{P_v+R_v}=\frac{2TP_v}{2TP_v+FP_v+FN_v}$$

(each defined as 0 when its denominator is 0). Matching is **exact**: a span that is one word too long is
both a false positive and a false negative.

| Metric (report name) | View $v(T)$ |
|---|---|
| Explicit aspect extraction P / R / F1 | $\{(s,e) : (s,e,c,p)\in T,\ s\ge 0\}$ |
| Implicit aspect (category) detection P / R / F1 | $\{c : (s,e,c,p)\in T,\ s<0\}$ |
| Implicit sentence detection F1 (supplementary) | $\{\top\}$ if $T$ contains an implicit triple, else $\varnothing$ |
| End-to-end aspect-sentiment F1 | $\{(s,e,p)\}$ (implicit aspects keep $(-1,-1)$) |
| End-to-end aspect-category F1 | $\{(s,e,c)\}$ |
| End-to-end aspect-category-sentiment (ACS) F1 | $T$ itself (full triple) |
| ACS F1, explicit / implicit subsets | $T$ restricted to $s\ge0$ / $s<0$ |

**End-to-end sentence accuracy** $=\frac1N\sum_i \mathbb 1[G_i=P_i]$ (the full predicted triple set of
the sentence must equal the gold set; a sentence with $G_i=P_i=\varnothing$ would count as correct, but every
Laptop-ACOS sentence has at least one annotation).

## Gold-aspect sentiment classification (separate from end-to-end)

Extraction errors are removed: each model receives the **gold** aspect candidates (explicit spans and the
implicit candidate). Candidates whose gold labels carry a single polarity are kept (test: 980 of 993 aspect
candidates; 13 mixed-polarity candidates are excluded from this metric only). The predicted polarity of a
candidate is $\arg\max_p \max_c \hat y_{c|p}$ for the probabilistic models and the lexicon decision for the
rule-based system. Reported: accuracy, macro-F1 $=\frac13\sum_p F1_p$, per-class P/R/F1 and the
confusion matrix (rows = gold).

These scores are **not comparable** with the end-to-end scores, which also include extraction and
category errors.

## Statistical uncertainty

*Paired sentence-level bootstrap* (Berg-Kirkpatrick et al., 2012): $B=2000$ resamples of the 816 test
sentences with replacement (seed 2024); the **same** resampled indices are used for all systems. For each
resample $b$, micro-F1 is recomputed from the summed per-sentence counts. The 95% CI is the
[2.5, 97.5] percentile interval; for a difference $\Delta=F1_A-F1_B$ we report its percentile CI and
$\hat p=\frac1B\sum_b \mathbb 1[\Delta_b\le 0]$ (share of resamples in which A is not better). A difference
is called *supported* only if its 95% CI excludes 0. For gold-aspect macro-F1, the resampling unit is the
gold candidate.

Training randomness is measured separately: the reference Transformer is trained with three seeds
(13, 42, 7) and we report mean ± sample standard deviation (ddof = 1).

## Reliability metrics

* Tuple score: $\text{score}=\text{conf}_{span}\cdot\sigma(z_{c|p})$ for explicit aspects with
  $\text{conf}_{span}=\min_{w\in span}\max_k \text{softmax}(\text{BIO}_w)_k$, and $\sigma(z_{c|p})$ for implicit aspects.
* For a threshold $\tau$: retained $=|\{t:\text{score}(t)\ge\tau\}|$; retention rate = retained / all
  predictions (not recall); precision on retained triples; recall against **all** gold triples.
* Expected Calibration Error with 10 equal-width bins: $ECE=\sum_b \frac{n_b}{n}|acc_b-\overline{score}_b|$,
  where $acc_b$ is the share of predicted triples of bin $b$ that are in the gold set.

## Business metrics

For category $a$ with $m_a$ mentions, $n_a$ negative mentions, $M=\sum_a m_a$:
share $=m_a/M$, negative rate $=n_a/m_a$ (0 if $m_a=0$), **priority** $=100\,n_a/M$.
Gold vs. predicted rankings are compared on a fixed universe (all categories in train ∪ test gold; absent
categories get 0): Spearman's $\rho$ with average ranks for ties (undefined → reported as such),
top-3 overlap $|Top3_{gold}\cap Top3_{pred}|/3$ and mean absolute priority difference.
