# Audit corrections — December 2026

Response to an independent review of the project archive. The architecture, the reference model and every
valid experiment were kept; nothing was re-tuned on test. Test outcomes below were obtained by running the code.

## Summary of corrections

| Priority | Correction | Result |
|---|---|---|
| 1 | Error ids are now unique per system (`TRF-`, `TML-`, `RUL-`); qualitative notes are attached by (model, error id); a note that matches no error, or matches the wrong system, raises an error. `results/error_review.json` was rewritten with model-specific keys (the old ambiguous id is kept as `legacy_id`). The error analysis was regenerated. The notes are labelled *AI-assisted qualitative analysis (human verification pending)*. | 2,874 errors, all ids unique; exactly 46 notes, all on Transformer errors; 0 on CRF or rule-based errors (it was 46 + 46 before). Error-type counts unchanged. Report error ids updated (`TRA-` → `TRF-`; each cited id re-checked against its sentence). |
| 2 | "The Transformer is the best system on every quality metric" removed. Report (results, abstract, discussion, conclusion), README, model card and dashboard caption now say: highest point estimate on most metrics; the rule-based system leads on implicit sentence detection (0.637 vs 0.621); the Transformer–CRF gaps on ACS F1 (+0.020, [−0.010, 0.050]) and implicit-category F1 (+0.063, [−0.004, 0.129]) are not supported. The RQ2 sentence "better than both baselines" on implicit aspects was corrected the same way. While checking, the contrastive-sentence error rate was corrected from 89% to 88% (113 sentences). | Numbers and intervals unchanged. |
| 3 | Prediction files are now text-free (sentence id, word offsets, labels, scores); text is rebuilt from the local dataset at load time — reload verified identical for all 18 files. `results/error_analysis.csv` and `results/error_review.json` are git-ignored and kept locally; text-free copies `results/error_analysis_public.csv` and `results/error_review_index.csv` are committed. The EDA notebook hides sentences unless `STRATOS_SHOW_TEXT=1`. Two test fixtures that quoted dataset lines were replaced by invented sentences. `tools/check_dataset_text.py` scans tracked files (also in CI). README and data card describe exactly what is and is not committed and state that the licence is unresolved. | Leak scan of all shareable files: no dataset sentence (≥ 6 words). Remaining quotations: ~10 short test sentences in the report as error examples, flagged as "to be confirmed" in the data card. |
| 4 | `src/platform_utils.peak_memory_mb()`: `resource` on Unix, `psutil` otherwise, `None` if neither; `src/training.py` no longer imports `resource`. Text files are read as UTF-8 everywhere (Windows default encoding differs). `psutil` added to requirements. | `tests/test_platform.py`: 4 tests, including a simulated Windows import of `src.training`. CI runs on `windows-latest` (not yet executed). |
| 5 | `results/experiment_log.csv` lists every run with its status (completed / incomplete). Comparison table and report separate final-configuration training time from total tuning time and number of configurations. The search is described as small and non-exhaustive. One longer run (12 epochs max, early stopping on dev, patience 2) was executed. | Longer run: best epoch 10, dev ACS F1 0.445; test ACS F1 0.401 (+0.058 [0.034, 0.083] vs the 6-epoch reference; +0.078 [0.052, 0.106] vs CRF + LogReg). Reported as supplementary (single seed, decided after the main results); the reference model is unchanged. |
| 6 | `experiments/duplicate_sensitivity.py`: test sentences whose exact text occurs in train are removed and the saved predictions re-scored (no retraining). | 6 of 816 test sentences; every main metric of every system changes by ≤ 0.009; system ordering unchanged; Transformer–CRF ACS gap still unsupported (+0.022, [−0.009, 0.052]). |
| 7 | Consistency pass over README, data card, model card, AI usage, project status, grading audit, traceability, defence notes, report and app captions: encoder identified as RoBERTa-base from spaCy `en_core_web_trf` 3.8.0 (not vanilla `roberta-base`); ECE 0.387 kept; the operational threshold is described as an F1-maximising cut-off, not a calibration; no market-representativeness or autonomous-decision claim. | — |
| Repo | GitHub layout: `.github/workflows/ci.yml` (lint, tests on Ubuntu + Windows, leak check, Docker build + health probe), `.streamlit/config.toml`, `deploy/` (compose file, hosting notes), `tools/` (leak check, notebook builders, screenshots), `pytest.ini`; new README. `use_container_width` replaced by `width="stretch"` (deprecated parameter). | All five pages run without exception (Streamlit `AppTest`), also with only the public error table. |

## Test outcomes (executed)

* `pytest`: **43 passed** (35 before + 4 error-id tests + 4 portability tests).
* `flake8 .` (max line length 120): clean.
* `tools/check_dataset_text.py --tracked-only` on a simulated Git checkout: no dataset sentence found; no `.tsv`,
  checkpoint or text-bearing result file tracked (164 files).
* Notebooks re-executed without error; `report.pdf` rebuilt (body 10 pages, references from page 11).

## Files

Added: `.github/workflows/ci.yml`, `.streamlit/config.toml`, `deploy/docker-compose.yml`, `deploy/README.md`,
`pytest.ini`, `src/platform_utils.py`, `tests/test_error_analysis.py`, `tests/test_platform.py`,
`tools/check_dataset_text.py`, `experiments/duplicate_sensitivity.py`, `experiments/build_experiment_log.py`,
`experiments/longer_training.py`, `docs/audit_corrections.md`, `results/error_analysis_public.csv`,
`results/error_review_index.csv`, `results/experiment_log.csv`, `results/duplicate_sensitivity.csv`,
`results/metrics/{duplicate_sensitivity,longer_training,long_es12_dev,long_es12_test}.json`,
`results/predictions/long_es12_{dev,test}.jsonl`.

Moved: `experiments/{build_eda_notebook,build_analysis_notebook,screenshot_app}.py` → `tools/`.

Modified: `.gitignore`, `.dockerignore`, `Dockerfile`, `README.md`, `app.py`, `train.py`, `evaluate.py`,
`setup.cfg`, `requirements.txt`, `requirements-dev.txt`, `models/utils.py`, `src/error_analysis.py`,
`src/training.py`, `src/inference.py`, `experiments/run_analysis.py`, `experiments/hp_sweep.py`,
`experiments/collect_hparams.py`, `experiments/pipeline_sandbox.sh`, `data/scripts/download_data.py`,
`data/scripts/export_spacy_roberta.py`, `tests/test_preprocessing.py`, `notebooks/*.ipynb`, `report/report.tex`,
`report/sections/{abstract,results,errors,discussion}.tex`, `report.pdf`, all `docs/*.md` listed above,
`results/model_comparison.csv`, `results/metrics/*_efficiency.json`, `results/predictions/*.jsonl` (text removed),
and, locally only, `results/error_analysis.csv`, `results/error_review.json`.

## Still blocked or pending

* Docker image never built (Docker Hub unreachable in the development sandbox); the CI job will build it.
* CI never run (needs a push to GitHub); Windows behaviour is tested only by simulation until then.
* Dataset licence unresolved; the ~10 test sentences quoted in the report need the instructor's or authors' OK.
* The 46 AI-assisted error notes have not been verified by a human.
* The longer training schedule has one seed only, and the ablations, reliability and business analyses were not
  redone on it.
* No run with the vanilla Hugging Face `roberta-base` (Hub unreachable).
* Video presentation (postponed by the student); a code licence has not been chosen.
