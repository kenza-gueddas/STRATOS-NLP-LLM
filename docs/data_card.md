# Data card — Laptop-ACOS (as used by STRATOS)

## Source

| Item | Value |
|---|---|
| Dataset | Laptop-ACOS (Aspect-Category-Opinion-Sentiment quadruples, laptop domain) |
| Authors | Hongjie Cai, Rui Xia, Jianfei Yu (Nanjing University of Science and Technology) |
| Paper | *Aspect-Category-Opinion-Sentiment Quadruple Extraction with Implicit Aspects and Opinions*, ACL-IJCNLP 2021, pp. 340–350, doi:10.18653/v1/2021.acl-long.29 |
| Repository | https://github.com/NUSTM/ACOS |
| Pinned revision | `45d179a3dcc6a3dedd848d81b16f2552454805fe` (2022-10-20) |
| Files | `data/Laptop-ACOS/laptop_quad_{train,dev,test}.tsv` |
| Retrieval | `python data/scripts/download_data.py` (downloads the pinned revision, checks line counts) |
| SHA-256 | train `75572e18…7320`, dev `824d7485…4c20`, test `8c745fa5…04d3` |

According to its authors, Laptop-ACOS was collected from Amazon laptop reviews and annotated with
quadruples including implicit aspects and implicit opinions.

## Licence and usage conditions

**The official repository contains no licence file and no explicit data-usage statement** (checked at the
pinned revision: no `LICENSE`, `COPYING` or licence section in `README.md` / `data/Readme.md`). The README
only asks users to cite the paper. Public availability does not grant redistribution rights, and **no licence
is assumed here. The question is unresolved** and must be clarified with the dataset authors (or the
instructor) before any public release of review text.

What STRATOS commits to Git, and what it keeps local:

| Artefact | Contains review text? | In Git? |
|---|---|---|
| `data/raw/`, `data/processed/` | yes (the dataset) | **no** — download with `data/scripts/download_data.py` |
| `checkpoints/` (trained weights) | derived from the data | **no** — shared only with the instructor for grading |
| `results/error_analysis.csv` | yes (sentences, aspect words) | **no** — local only, for academic analysis |
| `results/error_review.json` (AI-assisted notes) | yes (quoted fragments) | **no** — local only |
| `results/error_analysis_public.csv` | no (ids, labels, scores, tags) | yes |
| `results/error_review_index.csv` | no (model, error id, status) | yes |
| `results/predictions/*.jsonl` | no (sentence ids, word offsets, labels, scores; text is rebuilt from the local dataset when loaded) | yes |
| aggregate metrics, CSV tables, figures | no | yes |
| `notebooks/*.ipynb` (executed) | no — the EDA notebook hides sentences unless `STRATOS_SHOW_TEXT=1` | yes |
| `report/`, `report.pdf`, this card | **a few short quotations**: about ten test sentences are quoted as error examples in the report, and fragments of at most four words in this card | yes — *to be confirmed*: if the authors or the instructor object, replace the quotations by sentence ids |

`tools/check_dataset_text.py` fails when a file quotes a dataset sentence of six words or more; it runs in CI on
every tracked file. The original authors and repository are cited everywhere the data is used.


Open action: ask the instructor / dataset authors whether redistribution of trained artefacts is permitted.

## Annotation format and verified conventions

Each line: `sentence<TAB>quad<TAB>quad…`, each quadruple `a_start,a_end CATEGORY sentiment o_start,o_end`.
Verified programmatically (`src/preprocessing.py`, `tests/test_preprocessing.py`) and against the official code:

| Convention | Verified value | Evidence |
|---|---|---|
| Token indexing | word indices over the whitespace-tokenised sentence, 0-based | all 8,709 spans within bounds |
| Span boundaries | inclusive start, **exclusive end** | official `tokenized_data`: `acer → ace ##r` annotated `0,2`; `speakers` = `12,13` |
| Implicit aspect marker | `-1,-1` in the first field | |
| Implicit opinion marker | `-1,-1` in the last field (distinct phenomenon) | |
| Sentiment encoding | `0 = negative, 1 = neutral, 2 = positive` | stated in `data/Readme.md` of the official repo |
| Category ontology | `ENTITY#ATTRIBUTE`, 23 entities × 9 attributes; 114 categories in train | |
| Text normalisation | lower-cased, every punctuation mark is a token (`don ' t`) | no upper-case character in any file |

## Statistics (computed by `notebooks/exploration.ipynb`)

| Split | Sentences | Quadruples | Projected triples | Implicit-aspect triples | Implicit-opinion quads |
|---|---:|---:|---:|---:|---:|
| Train | 2,934 | 4,172 | 3,783 | 837 (22.1%) | 1,148 (27.5%) |
| Dev | 326 | 440 | 404 | 78 (19.3%) | 116 (26.4%) |
| Test | 816 | 1,161 | 1,040 | 205 (19.7%) | 319 (27.5%) |
| **Total** | **4,076** | **5,773** | **5,227** | 1,120 | 1,583 |

These are annotated review **sentences**, not 4,076 independent reviews.

* Sentiment (projected triples, train): 1,301 negative / 221 neutral / 2,261 positive — neutral ≈ 6%.
* Quadruple types (train): explicit aspect & explicit opinion 56.2%, explicit aspect & implicit opinion 21.5%,
  implicit aspect & explicit opinion 16.3%, implicit aspect & implicit opinion 6.1%.
* Sentences with ≥ 1 implicit aspect: 26.1% (train), 22.4% (dev), 23.2% (test).
* Sentences with > 1 aspect candidate: 16.6% / 13.5% / 16.8%; with > 1 polarity: 5.1% / 5.8% / 4.4%.
* Length: median 14 words (train), max 107 words = 116 RoBERTa sub-tokens.
* Long tail: 237 joint `CATEGORY|sentiment` labels in train, 129 with < 5 examples and 60 singletons;
  `LAPTOP#GENERAL` alone covers 21.3% of training triples; 45 of 114 categories have < 5 training triples.
* Categories absent from training: dev `OS#PRICE`, `HARD_DISC#MISCELLANEOUS`, `MOUSE#DESIGN_FEATURES`
  (1 triple each); test `MOTHERBOARD#GENERAL`, `KEYBOARD#MISCELLANEOUS`, `MOUSE#USABILITY`,
  `Out_Of_Scope#DESIGN_FEATURES` (1 triple each) — unreachable for supervised models, kept in the benchmark.

## Data quality findings

* **Exact duplicate quadruples:** 9 (train), 1 (dev), 5 (test) — removed by projection de-duplication.
* **Nested explicit spans:** 5 sentences (3 train, 2 test), e.g. `oem stylus` / `stylus`. BIO cannot encode
  both; the longer span is kept for *training targets* (deterministic rule). Gold *evaluation* sets are never altered.
* **Duplicate sentences:** 13 repeated occurrences inside train; 5 train∩dev and 6 train∩test identical
  sentence strings (mostly very short, e.g. *"love this computer !"*); dev∩test = 0.
* **Inconsistent annotations:** 4 identical sentences annotated differently, e.g. *"love this computer !"*
  (aspect `computer` in train vs. `this computer` in test) and *"works great !"* (explicit
  `LAPTOP#OPERATION_PERFORMANCE` in train vs. implicit `LAPTOP#GENERAL` in dev).
* **Category ambiguity of frequent terms:** e.g. `screen` → `DISPLAY#DESIGN_FEATURES` 37,
  `DISPLAY#GENERAL` 37, `DISPLAY#OPERATION_PERFORMANCE` 36, `DISPLAY#QUALITY` 25 — an intrinsic ceiling for
  category prediction.
* Typos are preserved in the data (e.g. *"eyboard key"*).

The official test split is used unchanged and remains the primary benchmark. A supplementary sensitivity
analysis (`experiments/duplicate_sensitivity.py`, `results/duplicate_sensitivity.csv`) re-scores the saved
predictions without the **6 of 816 test sentences** whose exact text also occurs in training
(`test-0205`, `test-0321`, `test-0326`, `test-0650`, `test-0729`, `test-0802`). No model is retrained.
Every main metric moves by at most 0.009 for every system (Transformer ACS F1 0.3425 → 0.3412; CRF+LR
0.3226 → 0.3196; rules 0.2418 → 0.2402); the ranking of the systems is unchanged and the Transformer–CRF
difference on ACS F1 stays unsupported by the bootstrap (+0.022, 95% CI [−0.009, 0.052]). Only exact string
matches were checked; near-duplicates (e.g. differing by one word) were not.

## Projection used by STRATOS

`(aspect span, opinion span, category, sentiment)` → `(aspect span, category, sentiment)`;
implicit aspect → span `(-1, -1)`; identical projected triples are de-duplicated (389 / 36 / 121 quadruples
collapse in train / dev / test), distinct categories or polarities on the same span are preserved
(55 / 9 / 13 aspect candidates carry more than one polarity). The same rules are applied to gold
annotations and predictions. Opinion spans are only used for analysis and for the rule-based lexicon.

## Second domain: Restaurant-ACOS

Same repository, pinned revision, format and unresolved licence as Laptop-ACOS; files
`data/Restaurant-ACOS/rest16_quad_{train,dev,test}.tsv`, official splits unchanged.

| Split | Sentences | Quadruples | Projected triples | Implicit-aspect triples | Neg / Neu / Pos |
|---|---:|---:|---:|---:|---:|
| Train | 1,530 | 2,484 | 2,240 | 570 (25.4%) | 673 / 84 / 1,483 |
| Dev | 171 | 261 | 242 | 58 (24.0%) | 64 / 11 / 167 |
| Test | 583 | 916 | 853 | 209 (24.5%) | 204 / 41 / 608 |

* 12 categories and 34 joint `CATEGORY|sentiment` labels in train; the dev split has one unseen category
  (`FOOD#GENERAL`), the test split none.
* One training row (`train-0450`) has an **empty opinion span** (`3,3`). Its aspect, category and sentiment are valid,
  so the row is kept and the opinion is treated as not lexicalised. Empty *aspect* spans still raise an error.
* 3 of 583 test sentences also occur verbatim in train; removing them changes every main metric by at most 0.004
  (`results/restaurant/duplicate_sensitivity.csv`).
* `results/restaurant/error_analysis.csv` quotes sentences and is git-ignored, like its laptop counterpart.

## Known limitations

Two domains (laptops, restaurants), English only, sentence level (no review-level or product metadata: no
brand, product id, date or rating), class imbalance (neutral, rare categories), annotation subjectivity for
category and implicit aspects.
