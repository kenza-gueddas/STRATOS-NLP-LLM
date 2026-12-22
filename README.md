# STRATOS — aspect-based sentiment analysis for decision support

[![CI](https://github.com/kenza-gueddas/STRATOS/actions/workflows/ci.yml/badge.svg)](https://github.com/kenza-gueddas/STRATOS/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
![Tests](https://img.shields.io/badge/tests-43%20passing-brightgreen)

*From customer reviews to evidence-based priorities, with an honest measure of how far the model can be trusted.*

STRATOS extracts **explicit and implicit aspects** from laptop reviews, gives each a fine-grained
`ENTITY#ATTRIBUTE` category and a polarity, aggregates them into a transparent **priority ranking** of pain
points, and measures how much that ranking changes when it comes from an imperfect model rather than from
human annotations.

> Final NLP course project — Option 7 *Aspect-Based Sentiment Analysis for Product Reviews*
> (BSc Artificial Intelligence, Data and Management, CentraleSupélec × ESSEC).
> **Report:** [`report.pdf`](report.pdf) · **AI-usage disclosure:** [`docs/ai_usage.md`](docs/ai_usage.md) ·
> **Data card:** [`docs/data_card.md`](docs/data_card.md) · **Model card:** [`docs/model_card.md`](docs/model_card.md)

---

## Contents

1. [Results at a glance](#1-results-at-a-glance)
2. [Quick start](#2-quick-start)
3. [Repository layout](#3-repository-layout)
4. [Dataset and licence](#4-dataset-and-licence)
5. [Method](#5-method)
6. [Training](#6-training)
7. [Evaluation and analyses](#7-evaluation-and-analyses)
8. [Dashboard](#8-dashboard)
9. [Docker and deployment](#9-docker-and-deployment)
10. [Tests and continuous integration](#10-tests-and-continuous-integration)
11. [Transparency: what was run, what was not](#11-transparency-what-was-run-what-was-not)
12. [Limitations and future work](#12-limitations-and-future-work)
13. [References](#13-references)

---

## 1. Results at a glance

Official Laptop-ACOS test split (816 sentences). Bold = highest point estimate, which is **not** always a
statistically supported difference (see below).

| Metric | Rule-based | CRF + LogReg | Transformer (RoBERTa) |
|---|---:|---:|---:|
| Explicit aspect F1 (exact span) | 0.715 | 0.749 | **0.810** |
| Implicit aspect (category) F1 | 0.206 | 0.343 | **0.406** |
| Implicit sentence detection F1 | **0.637** | 0.537 | 0.621 |
| Gold-aspect sentiment macro-F1 | 0.601 | 0.555 | **0.618** |
| End-to-end aspect-sentiment F1 | 0.557 | 0.558 | **0.680** |
| End-to-end aspect-category-sentiment (ACS) F1 | 0.242 | 0.323 | **0.343** (3 seeds: 0.351 ± 0.008) |
| End-to-end sentence accuracy | 0.185 | 0.200 | **0.262** |
| CPU latency, median per sentence | 0.14 ms | 19 ms | 40 ms |
| Size on disk | 0.2 MB | 19 MB | 256 MB |
| Final-configuration training time | not measured separately | 11 s | 1,271 s |
| Tuning: configurations / total time | 60 / 2 s | 12 / 126 s | 3 (1 incomplete) / 3,632 s |

**How to read it**

* Against CRF + LogReg, the Transformer's margin is supported by 95% paired-bootstrap intervals for explicit
  aspect F1 (+0.061, [0.037, 0.088]), aspect-sentiment F1 (+0.122, [0.093, 0.153]) and gold-aspect macro-F1
  (+0.063, [0.019, 0.103]). It is **not** supported for ACS F1 (+0.020, [−0.010, 0.050]) nor for
  implicit-category F1 (+0.063, [−0.004, 0.129]). The rule-based system is slightly better at detecting
  *whether* a sentence has an implicit aspect.
* Ablations (test ACS F1): no aspect conditioning 0.281 · no implicit detection 0.301 · no class weighting 0.237
  · frozen encoder 0.174. Each drop has a bootstrap interval that excludes zero.
* Business impact: priority rankings from predictions vs. from annotations agree at Spearman ρ = 0.75 on
  categories (CRF: 0.80) and > 0.92 on product groups. A higher F1 did **not** give a better ranking.
* **Longer training (supplementary, one seed).** The reference was trained for 6 epochs and was still improving.
  Retrained for up to 12 epochs with early stopping on dev, it peaks at epoch 10: test ACS F1 **0.401**
  (+0.058 over the reference, [0.034, 0.083]; +0.078 over CRF + LogReg, [0.052, 0.106], now supported),
  implicit-category F1 0.503, implicit sentence detection F1 0.716. Every other analysis still uses the 6-epoch
  reference ([`results/metrics/longer_training.json`](results/metrics/longer_training.json)).
* Removing the 6 test sentences that also occur verbatim in training changes no metric by more than 0.009
  ([`results/duplicate_sensitivity.csv`](results/duplicate_sensitivity.csv)).
* Scores are **not calibrated probabilities** (expected calibration error 0.387); the 0.7 operational threshold
  is an F1-maximising cut-off chosen on dev, not a guarantee of 70% precision (test precision at 0.7: 0.442).
* Main failure modes (865 Transformer errors): wrong category (42%), neutral polarity (3/60 recovered),
  clause leakage in contrastive sentences.

Full tables: [`results/model_comparison.csv`](results/model_comparison.csv),
[`results/ablation_results.csv`](results/ablation_results.csv),
[`results/metrics/significance.json`](results/metrics/significance.json),
[`results/experiment_log.csv`](results/experiment_log.csv).

## 2. Quick start

Prerequisites: Python 3.11–3.13, Git, ~4 GB RAM (training on CPU), ~2 GB disk. Works on Linux, macOS and Windows.

```bash
git clone https://github.com/<your-github-user>/STRATOS.git
cd STRATOS
python -m venv .venv
source .venv/bin/activate                     # Windows: .venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python data/scripts/download_data.py          # Laptop-ACOS at a pinned commit (not stored in this repo)
pytest                                        # 43 tests, ~10 s
streamlit run app.py                          # http://localhost:8501
```

The dashboard needs a trained model in `checkpoints/transformer/`. Train it (section 6) or unzip the checkpoint
archive shared for grading at the repository root. Without it, every page that needs it says so and the others work.

## 3. Repository layout

```
STRATOS/
├── .github/workflows/ci.yml   lint + tests (Linux, Windows) + Docker build check
├── .streamlit/config.toml     dashboard server and theme settings
├── app.py                     Streamlit dashboard (5 pages)
├── train.py                   fit any model from a YAML config
├── evaluate.py                evaluate frozen models, efficiency, comparison table
├── configs/                   config.yaml, rule_based.yaml, traditional_ml.yaml, transformer.yaml, ablations/
├── data/
│   ├── raw/, processed/       git-ignored: the dataset is downloaded, never committed
│   └── scripts/               download_data.py, export_spacy_roberta.py
├── deploy/                    docker-compose.yml and deployment notes
├── docs/                      data card, model card, metrics, AI usage, traceability, status, audit, screenshots
├── experiments/               hp_sweep.py, run_analysis.py, duplicate_sensitivity.py, build_experiment_log.py, …
├── models/                    baseline.py (rules, CRF + LogReg), advanced.py (Transformer), utils.py (schema)
├── notebooks/                 exploration.ipynb (EDA), analysis.ipynb (results and figures), both executed
├── report/                    LaTeX sources of report.pdf
├── results/                   metrics, text-free predictions, tables, figures
├── src/                       preprocessing, training, inference, evaluation, analytics, reliability,
│                              error_analysis, platform_utils
├── tests/                     pytest suite (synthetic fixtures only)
├── tools/                     dataset-text leak check, notebook builders, dashboard screenshots
├── Dockerfile, .dockerignore
├── pytest.ini, setup.cfg      test and flake8 settings
├── requirements.txt           runtime (pinned)
├── requirements-dev.txt       + tests, notebooks, screenshots
└── report.pdf
```

## 4. Dataset and licence

* **Laptop-ACOS** (Cai, Xia & Yu, ACL 2021): Amazon laptop-review sentences annotated with (aspect, category,
  opinion, sentiment) quadruples, including implicit aspects. Source: <https://github.com/NUSTM/ACOS>,
  pinned commit `45d179a`. Official splits, unchanged: 2,934 train / 326 dev / 816 test sentences;
  ≈ 20% implicit aspects; 6% neutral; 114 categories in train (118 including dev/test-only ones).
* **Licence: unresolved.** The ACOS repository has no licence file or data-usage statement. No licence is
  assumed. Therefore this repository does **not** contain the dataset, the trained checkpoints, or any
  sentence-level artefact that quotes review text:
  * `data/raw/`, `checkpoints/`, `results/error_analysis.csv` and `results/error_review.json` are git-ignored
    and stay local for academic analysis;
  * prediction files are **text-free** (sentence ids, word offsets, labels, scores); the text is rebuilt from
    the downloaded dataset when they are loaded;
  * shareable versions without text are committed: `results/error_analysis_public.csv`,
    `results/error_review_index.csv`;
  * `tools/check_dataset_text.py` (run in CI) fails if a tracked file quotes a dataset sentence.

  The report quotes about ten test sentences as error examples; whether that is acceptable is an open question
  recorded in the data card. Please cite the dataset authors when using the data.

## 5. Method

```
 review sentence ─► RoBERTa-base encoder (one pass) ─► contextual states H
                       │
                       ├─► BIO head (first sub-token of each word) ──► explicit aspect spans
                       │
                       └─► candidate classifier  [h_CLS ; r] ─► MLP ─► 237 sigmoids (CATEGORY|sentiment)
                              r = mean(H over the span)            for each explicit span
                              r = learned implicit-aspect vector   for the implicit candidate (every sentence)
 decoding: explicit span → top-1 label + labels ≥ τe ; implicit → labels ≥ τi   (τ tuned on dev)
 aggregation: priority(category) = 100 × negative mentions / all mentions → matrix, ranking, evidence
```

* **Encoder initialisation.** The reported results use a **RoBERTa-base encoder taken from spaCy
  `en_core_web_trf` 3.8.0** (further fine-tuned by Explosion on OntoNotes 5), exported to Hugging Face format by
  `data/scripts/export_spacy_roberta.py` and verified numerically. It is **not** the vanilla Hugging Face
  `roberta-base` checkpoint (the Hub was unreachable from the development machine). The code runs unchanged
  with `--encoder roberta-base`; those results were not measured.
* Loss: cross-entropy on BIO tags + multi-label BCE with positive weights `min((N⁻/N⁺)^0.5, 30)`.
* Baselines: (1) rules — training-derived aspect dictionary, domain + VADER lexicon, clause window, negation and
  intensifier rules, implicit trigger words; (2) CRF (BIO) + aspect-conditioned TF-IDF one-vs-rest logistic regression.
* The priority score is a descriptive share of negative feedback **in this review sample**. It is not a
  financial impact, not a market measurement, and not a decision: STRATOS is decision *support* and expects a
  human to read the evidence.

## 6. Training

```bash
python train.py --config configs/rule_based.yaml          # ~3 s, 60-configuration dev grid
python train.py --config configs/traditional_ml.yaml      # ~2 min, 12-configuration dev grid
python train.py --config configs/transformer.yaml --encoder roberta-base     # ~21 min on 2 CPU cores
python train.py --config configs/transformer.yaml --smoke # 10-step end-to-end check
# validation sweep, seeds and ablations
python experiments/hp_sweep.py --encoder roberta-base
ENCODER=roberta-base bash experiments/run_after_sweep.sh
```

To reproduce the reported numbers exactly, export the spaCy encoder first
(`python data/scripts/export_spacy_roberta.py`) and pass its folder to `--encoder`. All reference runs used
2 CPU cores, no GPU. Hyper-parameter tuning was small and **not exhaustive**; see section 11. The supplementary longer run:
`python train.py --config configs/transformer.yaml --run-name long_es12 --set epochs=12`, then
`python evaluate.py --models long_es12 --split test` and `python experiments/longer_training.py`.

## 7. Evaluation and analyses

```bash
python evaluate.py --models rule_based traditional_ml transformer --split test
python experiments/run_analysis.py                  # ablations, bootstrap, seeds, confidence, business impact, errors
python experiments/run_analysis.py --errors-only    # error analysis only
python experiments/duplicate_sensitivity.py         # supplementary: train/test duplicate sentences
python experiments/build_experiment_log.py          # completed and incomplete runs
python experiments/longer_training.py               # supplementary 12-epoch run vs reference and CRF
python evaluate.py --models rule_based traditional_ml transformer --compare
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

Metrics ([`docs/metrics.md`](docs/metrics.md)): exact-span aspect P/R/F1, implicit-category F1, gold-aspect
sentiment accuracy / macro-F1 / confusion matrix, end-to-end aspect-sentiment and aspect-category-sentiment F1,
sentence accuracy, 95% paired-bootstrap intervals (2,000 resamples, seed 2024), CPU latency and size.

**Error analysis.** Every test error of the three systems (2,874) is matched deterministically and labelled with
one primary type plus heuristic tags. Error ids are unique per system (`TRF-`, `TML-`, `RUL-`). A stratified
sample of 46 Transformer errors has **AI-assisted qualitative notes, human verification pending**; they are
attached by (model, error id) and are not described as a manual review.

## 8. Dashboard

```bash
streamlit run app.py        # http://localhost:8501
```

Pages: **Executive Overview** · **Review Analyzer** (live CPU inference, highlighted spans, scores, latency, model
size, examples, input validation) · **Decision Intelligence** (priority matrix, ranking, evidence drill-down, CSV
export) · **AI Reliability** (threshold slider, calibration, gold-vs-model rankings) · **Research Lab**
(comparison, intervals, ablations, confusion matrices, error taxonomy).

| Review Analyzer | Decision Intelligence |
|---|---|
| ![analyzer](docs/screenshots/2_review_analyzer.png) | ![decision](docs/screenshots/3_decision_intelligence.png) |
| **AI Reliability** | **Research Lab** |
| ![reliability](docs/screenshots/4_ai_reliability.png) | ![lab](docs/screenshots/5_research_lab.png) |

## 9. Docker and deployment

```bash
docker build -t stratos .
docker run --rm -p 8501:8501 \
  -v "$PWD/checkpoints:/app/checkpoints:ro" \
  -v "$PWD/data/raw:/app/data/raw:ro" \
  stratos
# or: docker compose -f deploy/docker-compose.yml up --build
```

CPU-only image (`python:3.12-slim` + CPU PyTorch). The checkpoint and the dataset are mounted at run time, never
baked in; `.dockerignore` also keeps the text-bearing result files out of the image.

> **Verification status.** The image has **not** been built yet: Docker Hub was unreachable from the development
> sandbox. Verified instead: the pinned requirements resolve for Python 3.12, and the app serves all five pages
> without exceptions with the container's environment variables and file layout. The CI workflow builds the image
> and probes its health endpoint on the first push. Public hosting is deliberately not set up while the dataset
> licence is unresolved ([`deploy/README.md`](deploy/README.md)).

## 10. Tests and continuous integration

```bash
pytest                       # 43 tests
flake8 .                     # max line length 120
python tools/check_dataset_text.py --tracked-only   # after git init / clone, with the dataset downloaded
```

Tests cover parsing and span conventions, BIO round trips, sub-word alignment, model forward/backward and
checkpoint reload, every metric on hand-computed toy cases, analytics and rankings, decoding, error-id uniqueness
and review attachment, and Windows portability (the `resource` module is optional). Fixtures are synthetic: no
dataset sentence and no checkpoint is needed. `.github/workflows/ci.yml` runs lint and tests on Ubuntu and
Windows, the leak check, and a Docker build.

## 11. Transparency: what was run, what was not

* [`results/experiment_log.csv`](results/experiment_log.csv) lists every training run with its status:
  2 completed tuning runs, 1 **incomplete** run (head learning rate 2e-3, stopped after epoch 5 by a session
  interruption, not used), 3 seeds, 3 ablations + 1 supplementary, and 1 supplementary longer run (below).
* Single-run training time and total tuning time are reported separately; a baseline grid and one Transformer run
  are not directly comparable.
* All numbers come from runs recorded in `results/`; none is typed by hand.
* AI assistance is disclosed in [`docs/ai_usage.md`](docs/ai_usage.md), including the corrections made after an
  independent audit (error-id collision, an over-stated comparison, a mislabelled review).
* Still open: Docker build, CI first run, licence clarification, human verification of the 46 error notes,
  a run with the vanilla `roberta-base`, seeds and downstream analyses for the longer training schedule ([`docs/project_status.md`](docs/project_status.md)).

## 12. Limitations and future work

Single domain, English only, sentence level, no product metadata; uncalibrated scores; small CPU-bound tuning;
spaCy-derived encoder; the 6-epoch reference is under-trained (see the longer run). Next steps: retrain the
reference for 10+ epochs with several seeds and redo the downstream analyses on it; train the vanilla `roberta-base` on a GPU; hierarchical
category prediction (entity → attribute) for the dominant error; polarity-consistent decoding and temperature
scaling; clause-aware aspect marking for contrastive sentences; ranking stability on another domain
(Restaurant-ACOS).

## 13. References

* Cai, Xia & Yu (2021). Aspect-Category-Opinion-Sentiment Quadruple Extraction with Implicit Aspects and Opinions. ACL-IJCNLP. doi:10.18653/v1/2021.acl-long.29
* Pontiki et al. (2014). SemEval-2014 Task 4: Aspect Based Sentiment Analysis. doi:10.3115/v1/S14-2004
* Pontiki et al. (2016). SemEval-2016 Task 5: Aspect Based Sentiment Analysis. doi:10.18653/v1/S16-1002
* Hu & Liu (2004). Mining and Summarizing Customer Reviews. KDD. doi:10.1145/1014052.1014073
* Hutto & Gilbert (2014). VADER. ICWSM. doi:10.1609/icwsm.v8i1.14550
* Lafferty, McCallum & Pereira (2001). Conditional Random Fields. ICML.
* Vaswani et al. (2017). Attention Is All You Need. NeurIPS.
* Devlin et al. (2019). BERT. NAACL. doi:10.18653/v1/N19-1423
* Liu et al. (2019). RoBERTa. arXiv:1907.11692
* Sun, Huang & Qiu (2019). Utilizing BERT for ABSA via Constructing Auxiliary Sentence. NAACL. doi:10.18653/v1/N19-1035
* Hu et al. (2019). Open-Domain Targeted Sentiment Analysis via Span-Based Extraction and Classification. ACL. doi:10.18653/v1/P19-1051
* Zhang et al. (2021). Aspect Sentiment Quad Prediction as Paraphrase Generation. EMNLP. doi:10.18653/v1/2021.emnlp-main.726
* Zhang et al. (2023). A Survey on Aspect-Based Sentiment Analysis. IEEE TKDE. doi:10.1109/TKDE.2022.3230975
* Berg-Kirkpatrick, Burkett & Klein (2012). An Empirical Investigation of Statistical Significance in NLP. EMNLP.
* Guo et al. (2017). On Calibration of Modern Neural Networks. ICML.
* Desai & Durrett (2020). Calibration of Pre-trained Transformers. EMNLP. doi:10.18653/v1/2020.emnlp-main.21

---

**Data.** Laptop-ACOS © its authors (Cai, Xia & Yu, 2021); no licence stated, not redistributed here.
**Code licence.** Not chosen yet — add a `LICENSE` file before making the repository public.
