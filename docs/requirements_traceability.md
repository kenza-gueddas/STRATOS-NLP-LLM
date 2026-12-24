# Requirements traceability matrix

Sources: official assignment (gist `bdallard/0918ee6d04faa1f2f52bd98cf686df9a`: mandatory deliverables,
Option 7, rubric, guidelines) and the STRATOS specification. Refreshed after the December 2026 audit (section E). Status legend: ✅ done and verified ·
⚠️ done with a documented limitation · ❌ not done.

## A. Option 7 objectives and technical challenges

| # | Requirement | Implementation | Tests / verification | Results | Deliverable | Status |
|---|---|---|---|---|---|---|
| O1 | Explicit aspect term extraction | BIO head of `models/advanced.py`; CRF in `models/baseline.py`; dictionary matching (rules) | `tests/test_model.py::test_subword_alignment`, `test_preprocessing.py::test_bio_roundtrip_and_overlap` | exact-span P/R/F1 in `results/model_comparison.csv` | Report §4, dashboard › Research Lab | ✅ |
| O2 | Aspect-level sentiment (pos/neg/neu) | candidate classifier (`CATEGORY|sentiment` labels); gold-aspect evaluation in `evaluate.py` | `tests/test_metrics.py::test_sentiment_report` | accuracy, macro-F1, per-class, confusion matrices (`results/metrics/*_test.json`) | Report §4 | ✅ |
| O3 | Implicit aspect detection | implicit candidate (learned vector) scored for every sentence; trigger rules; LogReg implicit flag | `tests/test_inference.py::test_decoding_rules` | implicit-category F1, Ablation 2 | Report §4–5 | ✅ |
| O4 | Aggregation across reviews | `src/analytics.py` (`aggregate`, `rank_priorities`, `quadrants`) | `tests/test_analytics.py` | `results/business_impact.csv` | Dashboard › Overview / Decision Intelligence | ✅ |
| O5 | Interactive aspect-sentiment dashboard | `app.py` (Streamlit + Plotly, 5 pages) | screenshots `docs/screenshots/`, Playwright check for exceptions | — | Demo | ✅ |
| C1 | Fine-grained categories | 114 official `ENTITY#ATTRIBUTE` categories, joint label space (237 labels) | label space built from train only | category-level F1 views | Report §3 | ✅ |
| C2 | Aspect–sentiment dependencies | span-pooled aspect conditioning | Ablation 1 | `results/ablation_results.csv` | Report §4.3 | ✅ |
| C3 | Multiple aspects per sentence | multi-candidate decoding, multi-label outputs | `test_preprocessing.py::test_multiple_aspects_in_one_sentence` | ACS F1 on multi-aspect subset (ablation table) | Report §4.3 | ✅ |
| C4 | Implicit aspects | see O3 | | | | ✅ |
| C5 | Negation and modifier scope | rules: 3-word negation scope + intensifiers; contextual encoder for the Transformer; no stop-word / negation removal in preprocessing | error tags `negation cue` | `results/error_summary_by_tag.csv` | Report §5 | ✅ |
| M1 | Aspect extraction F1 | `src/evaluation.py` view `aspect` | `test_metrics.py::test_exact_span_extraction` | model comparison | | ✅ |
| M2 | Aspect-sentiment F1 | view `aspect_sentiment` | `test_implicit_category_and_full_triples` | | | ✅ |
| M3 | End-to-end accuracy | `sentence_accuracy` | `test_empty_prediction_sets`, `test_perfect_prediction` | | | ✅ |

## B. Mandatory deliverables (assignment)

| Deliverable | Where | Status |
|---|---|---|
| Code repository with README (overview, installation, dataset, architecture & tuning, training, evaluation, demo, Docker, structure, future work, references) | `README.md` | ✅ (repository to be pushed by the student; data/checkpoints excluded) |
| Interactive web demo: text input, real-time predictions, visualisations (confidence, highlighting), examples, error handling, inference time & model size | `app.py` › Review Analyzer | ✅ |
| 10–15 min video | — | ❌ postponed at the student's request (defence notes in `docs/defence_notes.md`) |
| Technical report 5–10 pages, required sections, ≥ 10 papers, ≥ 3 ablations, significance tests, ≥ 2 pages error analysis, 100+ errors | `report.pdf` (sources in `report/`) | ✅ |
| Code structure `data/ models/ src/ notebooks/ configs/ tests/ app.py Dockerfile requirements.txt README.md report.pdf` | repository root (+ `.github/`, `.streamlit/`, `deploy/`, `tools/`, `experiments/`, `docs/`, `results/`) | ✅ |
| Docstrings, comments, type hints | all modules | ✅ |
| Unit tests: preprocessing, forward pass, metrics | `tests/` | ✅ (49 passed, see `docs/project_status.md`) |

## C. Rubric (100 points) — evidence

| Criterion | Pts | Evidence |
|---|---:|---|
| Correctness | 10 | tests, exact metric definitions (`docs/metrics.md`), checkpoint reload test |
| Code quality | 8 | modular `src/` / `models/`, typed, documented, configs instead of constants |
| Efficiency | 6 | CPU latency / size / training time (`results/metrics/*_efficiency.json`), length-grouped batching, single encoder pass per sentence at inference |
| Reproducibility | 6 | pinned data revision + SHA-256, pinned packages, seeds, configs, exact commands (README) |
| Two baselines | 6 | rule-based + CRF/LogReg, same protocol |
| Ablations (≥ 3) | 8 | 3 required + 1 supplementary (`results/ablation_results.csv`) |
| Hyper-parameter tuning | 3 | `results/hyperparameter_results.csv`, `results/experiment_log.csv` (validation only; completed vs incomplete runs; tuning time separate) |
| Statistical significance | 3 | paired bootstrap CIs + 3 seeds (`results/metrics/significance.json`) |
| Error analysis (quant./qual./insights) | 15 | `results/error_analysis_public.csv` (full table local), summaries, report §5; 46 AI-assisted notes, human verification pending |
| Report (clarity / completeness / methodology) | 15 | `report.pdf` |
| Demo (functionality / UI) | 6 | `app.py`, screenshots |
| Presentation | 4 | to be prepared by the student |
| README / comments | 5 | `README.md`, docstrings |
| Docker / ease of use | 5 | `Dockerfile`, `.dockerignore`, `deploy/docker-compose.yml`, CI Docker job (builds and starts on every push), online demo |

## D. STRATOS extensions

| Requirement | Implementation | Results |
|---|---|---|
| Strategic Priority Engine (score = 100 × negative mentions / all mentions) | `src/analytics.py` | dashboard, `results/business_ranking_transformer.csv` |
| Strategic Priority Matrix (descriptive quadrants) | `app.py::page_decision`, `analytics.quadrants` | |
| Evidence traceability | `analytics.evidence`, highlighted spans in the dashboard | |
| Confidence threshold analysis (frozen on dev, applied to test) | `src/reliability.py`, `experiments/run_analysis.py` | `results/confidence_analysis.csv`, `results/metrics/operational_threshold.json` |
| Calibration (optional) | reliability diagram + ECE | `results/metrics/calibration.json` |
| Business impact of NLP errors (gold vs. predicted ranking) | `reliability.business_impact` | `results/business_impact.csv` |

| Second domain and transfer without retraining | `src/domains.py`, `--domain restaurant`, `experiments/cross_domain.py` | `results/restaurant/`, `results/cross_domain.csv` |

## E. Audit corrections (December 2026)

| # | Finding | Fix | Verification | Status |
|---|---|---|---|---|
| A1 | Error ids `TRA-` shared by Transformer and CRF; 46 notes duplicated onto CRF errors | prefixes `TRF`/`TML`/`RUL`; notes applied by (model, id); stale note raises | `tests/test_error_analysis.py`; regenerated table: 2,874 unique ids, 46 notes, all Transformer | ✅ |
| A2 | Qualitative notes called "manually reviewed" | relabelled *AI-assisted qualitative analysis (human verification pending)* in code, report, docs | grep: no "manually reviewed" left | ✅ (human check pending) |
| A3 | "Best on every quality metric" | reworded in report (results, abstract, conclusion), README, model card, dashboard caption | rule-based leads implicit sentence detection (0.637 vs 0.621); 2 Transformer–CRF gaps unsupported | ✅ |
| A4 | Text-bearing artefacts not excluded | text-free prediction files; full error table and notes git-ignored; public text-free copies; leak check in CI; EDA notebook hides text | `tools/check_dataset_text.py`: no leak in shareable files | ✅ (licence itself unresolved) |
| A5 | `import resource` breaks Windows | `src/platform_utils.py` (resource → psutil → None) | `tests/test_platform.py` (simulated Windows); CI on `windows-latest` passes | ✅ |
| A6 | Tuning transparency | `results/experiment_log.csv`; final-run vs tuning time in table and report; one supplementary 12-epoch early-stopping run | `results/metrics/longer_training.json` (test ACS F1 0.401, supported +0.078 over CRF) | ✅ |
| A7 | Train/test duplicates | `experiments/duplicate_sensitivity.py` (6 sentences; max change 0.009) | `results/duplicate_sensitivity.csv` | ✅ |
| A8 | Consistency (encoder, calibration, no market/decision claims) | README, cards, report, app | manual pass | ✅ |
