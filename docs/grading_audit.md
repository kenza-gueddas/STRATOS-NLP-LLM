# Final grading audit (self-assessment — not a grade)

| Criterion (pts) | Files | Evidence / verification | Status | Remaining risk |
|---|---|---|---|---|
| Correctness (10) | `src/`, `models/` | 43 tests (incl. error-ID regression test); metrics checked on hand-computed toy cases; checkpoint reload reproduces dev score | Done | Encoder is spaCy-exported RoBERTa, not vanilla (disclosed) |
| Code quality (8) | all `.py` | modular, typed, docstrings, flake8 clean, configs | Done | Long `app.py` (single file required) |
| Efficiency (6) | `evaluate.py --efficiency` | latency / size / params / time for all models, single encoder pass | Done | CPU only; no GPU measurements |
| Reproducibility (6) | README, configs, pinned data & deps, CI | seeds, exact commands, SHA-256 of data, portable on Windows (simulated test), duplicate-split sensitivity | Done | Docker not built in sandbox; CI not yet run |
| Two baselines (6) | `models/baseline.py` | same protocol, dev-tuned | Done | — |
| Ablations (8) | `results/ablation_results.csv` | 3 required + 1, bootstrap-supported | Done | single seed per ablation |
| Hyper-parameter tuning (3) | `results/hyperparameter_results.csv`, `results/experiment_log.csv` | sequential, dev only; completed vs incomplete runs listed; tuning time separate from training time | Partial | small, non-exhaustive search (CPU budget); one run incomplete |
| Significance (3) | `significance.json` | paired bootstrap + 3 seeds | Done | — |
| Error analysis quant./qual./insights (15) | `error_analysis_public.csv`, report §5 | 2,874 errors, taxonomy (ID collision fixed), 46 AI-assisted notes, ≈2 pages | Done | notes not yet verified by a human |
| Report (15) | `report.pdf` | 196-word abstract, all sections, 16 verified refs, ~9.3 pages | Done | student should proofread |
| Demo (6) | `app.py` | 5 pages, examples, errors handled, latency & size | Done | — |
| Presentation (4) | — | postponed by the student | Pending | video still to record |
| README / comments (5) | `README.md` | mandatory structure + results + screenshots | Done | replace `<your-fork-url>` |
| Docker / ease of use (5) | `Dockerfile` | not built here; startup verified in equivalent layout | At risk | build and run once locally |
