# AI usage disclosure

The instructor authorised extensive AI assistance provided it is transparently disclosed. This file records
what was done with AI assistance, what was verified and how.

## Tools

| Tool | Role |
|---|---|
| Claude (Anthropic), agentic coding session with shell access | Planning, code generation, debugging, running experiments, literature verification (web search), drafting documentation and report |
| Python tooling (pytest, nbconvert, Playwright, pdflatex) | Executed by the agent to test code, execute notebooks, capture screenshots and build the PDF |

## Contributions by type

| Area | AI contribution | Human / verification step |
|---|---|---|
| Requirements analysis | Read the assignment (gist) and the STRATOS specification; built `docs/requirements_traceability.md` | Student must re-read the official rubric and confirm the mapping |
| Data validation | Wrote the parser and audits; verified span convention against the official ACOS code and README | Assertions in `tests/test_preprocessing.py`; all statistics computed from the raw files |
| Code | Generated all modules (`src/`, `models/`, `app.py`, CLIs); no external implementation was copied | 49 pytest tests; smoke tests; inspection of dashboard screenshots |
| Architecture | Proposed the shared-encoder BIO + span-pooled multi-label design, citing Hu et al. (2019) and Cai et al. (2021) for the underlying ideas | Student should be able to explain every component (see `docs/defence_notes.md`) |
| Experiments | Launched every training / evaluation run; all numbers in `results/` come from these runs | Logs in `checkpoints/*/train_log.json`; no number was typed by hand |
| Error analysis | Deterministic matching + taxonomy implemented in code. The qualitative notes on 46 sampled Transformer errors were **written by the AI agent** from the gold and predicted tuples; they are labelled *AI-assisted qualitative analysis (human verification pending)* in `results/error_analysis.csv` and in the report | **No human has verified these notes yet**; the student must check them before calling them reviewed |
| Literature | References were found and **verified by web search** (title, authors, venue, year, DOI/URL) | Only metadata and abstracts were accessed for most papers; the report does not claim detailed reading beyond what is stated |
| Writing | Drafted README, docs and report | Student review and editing required before submission |

## Changes made after critical review (examples)

* Model selection initially used fixed 0.5/0.5 decoding thresholds; the first epochs showed that class
  weighting inflates probabilities, making fixed thresholds misleading. Selection was changed to the
  validation F1 after threshold tuning, and the learning-rate sweep was **restarted** so that every
  configuration uses the same rule.
* `--set lr=2e-5` was parsed by YAML as a string (YAML 1.1); fixed and the sweep relaunched.
* The quadrant split `1/K` ignored low-support categories; replaced by the mean share of supported categories
  (caught by a unit test).
* Dashboard: a pandas `melt` name clash and label overlap in the priority matrix were found from screenshots and fixed.

## Corrections after an independent audit (December 2026)

* **Error-ID collision (bug).** IDs were built from the first three letters of the model name, so `transformer`
  and `traditional_ml` both got `TRA-…`, and the 46 qualitative notes, applied by ID alone, were copied onto 46
  unrelated CRF errors. IDs are now `TRF-` / `TML-` / `RUL-`, notes are applied by (model, ID) and a stale note
  raises an error (`tests/test_error_analysis.py`). Exactly 46 Transformer errors carry notes; none elsewhere.
* **Over-claim.** "The Transformer is the best system on every quality metric" was false (rule-based is higher on
  implicit sentence detection, 0.637 vs 0.621). Report, README, model card and dashboard were reworded.
* **Mislabel.** The qualitative notes had been called "manually reviewed"; they are AI-assisted and unverified.
* **Text exposure.** Prediction files and the error table quoted dataset sentences although the licence is
  unresolved. Prediction files are now text-free; text-bearing tables are git-ignored; a CI check scans for leaks.
* **Portability.** `src/training.py` imported `resource` (missing on Windows); replaced by a portable helper.
* **Transparency.** Final-run training time and tuning time are reported separately; an experiment log lists
  completed and incomplete runs; a duplicate-split sensitivity analysis was added. One longer training run
  (12 epochs max, early stopping on dev) was executed: it showed the 6-epoch reference was under-trained
  (test ACS F1 0.401 vs 0.343). It is reported as supplementary; the reference was not replaced.
* While checking, one figure in the report was corrected: sentences with a contrastive connective contain at
  least one Transformer error in 88% of cases (113 sentences), not 89%.

## Second domain (December 2026)

The restaurant extension (code, training runs, analysis, report section 4.5) was also produced with AI assistance at the
student's request. Laptop results were not re-run or changed. The main ACS F1 (0.600) was recomputed with a separate
script that does not use the project's metric code, and matched.

## Unsuccessful / constrained attempts (not hidden)

* `huggingface.co`, `download.pytorch.org` and Docker Hub are not reachable from the execution sandbox.
  The pretrained encoder was therefore obtained from spaCy's `en_core_web_trf-3.8.0` package (GitHub
  release), which contains a RoBERTa-base encoder **further fine-tuned by Explosion on OntoNotes 5**.
  It was exported to Hugging Face format with `data/scripts/export_spacy_roberta.py`; the export was
  verified numerically (max |Δ hidden state| = 6.1e-6, identical tokenisation). Results are therefore
  *not* those of the vanilla `roberta-base` checkpoint; the code runs unchanged with `roberta-base`
  (default in `configs/transformer.yaml`).
* The Docker image could not be built in the sandbox (base image unreachable). See README › Docker.
* One training run (lr 5e-5) was killed by the out-of-memory killer because the agent ran a second model in
  parallel; it was restarted from scratch. A session interruption later stopped the head-LR 2e-3 run at epoch 5;
  it was not resumed (log kept in `results/hp_lr5e-5_head2e-3_partial.log`).
* The originally planned learning-rate 1e-5 run was replaced by a sequential sweep after the first runs showed
  under-fitting; this decision used validation data only.

## Experiments actually executed

See `docs/project_status.md` (status per phase) and the run logs referenced in `results/`.
