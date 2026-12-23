# Project status (final)

Legend: **Implemented** (code exists) · **Tested** (unit/smoke tests pass) · **Validated** (real experiment run,
outputs in `results/`) · **Pending** · **Optional** · **Blocked**.

| Component | Status | Evidence |
|---|---|---|
| Data download, parsing, audits, EDA | Validated | `data/scripts/download_data.py`, `notebooks/exploration.ipynb`, `docs/data_card.md` |
| Evaluation framework + metric definitions | Tested | `src/evaluation.py`, `tests/test_metrics.py`, `docs/metrics.md` |
| Rule-based baseline | Validated | `checkpoints/rule_based`, `results/metrics/rule_based_*.json` |
| CRF + LogReg baseline | Validated | `checkpoints/traditional_ml`, metrics files |
| Transformer (smoke test, training, checkpoint reload) | Validated | `tests/test_model.py`, reload reproduces dev ACS F1 0.3729 exactly |
| Hyper-parameter tuning | Validated (limited, not exhaustive) | `results/experiment_log.csv` separates completed from incomplete runs: 2 completed encoder-LR runs; the head-LR 2e-3 run is **incomplete** (stopped after epoch 5, not resumed, not used; `results/hp_lr5e-5_head2e-3_partial.log`) |
| 3 ablations + 1 supplementary | Validated | `results/ablation_results.csv` |
| Paired bootstrap + 3 seeds | Validated | `results/metrics/significance.json` |
| Efficiency (CPU latency, size, params, time) | Validated | `results/metrics/*_efficiency.json` (measured on idle machine) |
| Error analysis (2,874 errors; 46 with AI-assisted notes, human verification pending) | Validated (ID collision fixed) | `results/error_analysis_public.csv`, `results/error_review_index.csv` (public); full tables local only |
| Longer training with early stopping (supplementary, 1 seed) | Validated | `checkpoints/long_es12` (local), `results/metrics/long_es12_test.json`, `results/metrics/longer_training.json`: test ACS F1 0.401 |
| Duplicate-split sensitivity (6 test sentences also in train) | Validated | `results/duplicate_sensitivity.csv`, `results/metrics/duplicate_sensitivity.json` |
| Second domain, restaurants (3 systems, 3 Transformer seeds, cross-domain transfer) | Validated | `results/restaurant/`, `results/cross_domain.csv`, `tests/test_domains.py` |
| Windows portability (no `resource` import) | Tested | `src/platform_utils.py`, `tests/test_platform.py` (simulated); CI matrix includes `windows-latest` (not yet run) |
| Analytics, priority engine, evidence traceability | Tested + Validated | `src/analytics.py`, `tests/test_analytics.py` |
| Confidence thresholds, calibration, business impact | Validated | `results/confidence_analysis.csv`, `results/business_impact.csv` |
| Streamlit app (5 pages) | Validated | Playwright run: 0 exceptions on all pages, with and without artefacts; `docs/screenshots/` |
| Unit tests | Tested | 49 passed (`pytest`), flake8 clean (max line 120) |
| Dockerfile | **Blocked in sandbox** | Docker Hub unreachable → image not built. Verified: dependency resolution for Python 3.12, cp312 torch wheel, container-like startup. Must be built once locally |
| README, report (PDF, ~9.3 pages + refs), docs | Done | `README.md`, `report.pdf`, `docs/` |
| Video presentation | **Pending (student)** | postponed at the student's request; `docs/defence_notes.md` available |
| Licence clarification with dataset authors | **Pending (student)** | see `docs/data_card.md`; text-bearing artefacts are git-ignored meanwhile |
| Human verification of the 46 AI-assisted error notes | **Pending (student)** | `results/error_review.json` (local) |
| CI workflow (lint, tests on Linux + Windows, Docker build) | Implemented, **not yet run** | `.github/workflows/ci.yml` runs on the first push |
| Vanilla `roberta-base` / GPU re-run | Optional | command in README |
| Seeds + downstream analyses for the longer schedule | Optional | only one 12-epoch run so far |

## Exact environment of the reported runs
Python 3.13.18, torch 2.15.0 (CPU execution), transformers 4.57.6, scikit-learn 1.9.1, sklearn-crfsuite 0.5.0,
Linux x86_64, 2 vCPU, 8 GB RAM, no GPU. Seeds: 13 (reference), 42, 7; bootstrap seed 2024 (2,000 resamples).

## Commands actually executed (in order)
```
python data/scripts/download_data.py
python train.py --config configs/rule_based.yaml
python train.py --config configs/traditional_ml.yaml
python train.py --config configs/transformer.yaml --smoke --encoder <spacy-export>
python experiments/hp_sweep.py --encoder <spacy-export>           # lr 2e-5, 5e-5 (+ partial head-LR run)
python train.py --config configs/ablations/{no_conditioning,no_class_weighting,frozen_encoder}.yaml --encoder <spacy-export>
python train.py --config configs/transformer.yaml --seed {42,7} --encoder <spacy-export>
python evaluate.py --models rule_based traditional_ml transformer --efficiency
python experiments/run_analysis.py
jupyter nbconvert --execute notebooks/{exploration,analysis}.ipynb
# audit corrections (December 2026)
python experiments/run_analysis.py --errors-only     # regenerate the error analysis with unique ids
python experiments/duplicate_sensitivity.py
python train.py --config configs/transformer.yaml --encoder <spacy-export> --run-name long_es12 --set epochs=12
python evaluate.py --models long_es12 --split test; python evaluate.py --models long_es12 --split dev
python experiments/longer_training.py
python experiments/build_experiment_log.py
# second domain (December 2026)
python data/scripts/download_data.py
python train.py --domain restaurant --config configs/rule_based.yaml
python train.py --domain restaurant --config configs/traditional_ml.yaml
python train.py --domain restaurant --config configs/restaurant/transformer.yaml --encoder <spacy-export> --seed {13,42,7}
python experiments/run_analysis.py --domain restaurant
python evaluate.py --domain restaurant --models rule_based traditional_ml transformer --efficiency
python experiments/duplicate_sensitivity.py --domain restaurant
python experiments/cross_domain.py
```
