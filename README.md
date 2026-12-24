# STRATOS: aspect-based sentiment analysis

**Try the app:** https://stratos-nlp.streamlit.app/

My NLP course project. The goal: take product reviews, find **what** people talk about (battery, screen,
price...), whether they are happy or not, and which problems come up the most.

It also handles **implicit aspects**: "it died after two hours" is about the battery, even if the word is never
written.

I built it on laptop reviews first, then tested it on restaurant reviews to see if it still works.

![Decision page](docs/screenshots/3_decision_intelligence.png)

## What I compared

1. A rule-based system (aspect dictionary + sentiment lexicon)
2. CRF + logistic regression
3. A RoBERTa model trained for both tasks at once

### Laptops (816 test sentences)

| F1 score | Rules | CRF + LogReg | RoBERTa |
|---|---:|---:|---:|
| Finding explicit aspects | 0.715 | 0.749 | **0.810** |
| Implicit aspects (category) | 0.206 | 0.343 | **0.406** |
| Aspect + sentiment | 0.557 | 0.557 | **0.680** |
| Aspect + category + sentiment | 0.242 | 0.323 | **0.342** |

### Restaurants (583 test sentences)

Same settings, trained again on restaurant reviews, but for up to 12 epochs instead of 6:

| F1 score | Rules | CRF + LogReg | RoBERTa |
|---|---:|---:|---:|
| Finding explicit aspects | 0.621 | 0.683 | **0.830** |
| Implicit aspects (category) | 0.383 | 0.423 | **0.582** |
| Aspect + sentiment | 0.462 | 0.529 | **0.702** |
| Aspect + category + sentiment | 0.380 | 0.457 | **0.600** |

I trained RoBERTa three times here: the last line goes from 0.600 to 0.667 (average 0.642).

### Can a model change domain without retraining?

| Finding explicit aspects (F1) | CRF + LogReg | RoBERTa |
|---|---:|---:|
| Trained on laptops, tested on restaurants | 0.167 | **0.653** |
| Trained on restaurants, tested on laptops | 0.206 | **0.689** |

For laptops, this table uses the longer training (12 epochs max), so both models had the same training.

### What I take from it

- RoBERTa is clearly better at finding aspects and their sentiment, in both domains.
- On the hardest score (last line), its lead is clear for restaurants but too small to be sure of it for laptops.
- RoBERTa partly works on a new domain, the CRF does not. Retraining is still much better.
- Restaurants have 12 categories and laptops 114, so the two tables cannot be compared directly.
- On laptops, training it longer (best epoch 10 instead of 6 epochs) gave 0.401 on that score. I only ran it once.
- Its confidence scores are not reliable probabilities, so a human should still read the reviews.

## Where the model fails (laptops)

- It picks the wrong category (42% of its errors).
- It almost never recognises neutral opinions (3 out of 60).
- In sentences like "great screen but awful battery", one half can influence the other.

## Limits

Only two domains, only English, and little hyperparameter tuning because I trained on CPU. The detailed error analysis and
the ablations are only on laptops. Next, I would train the laptop model longer with several seeds.

## Run it

You need Python 3.11 to 3.13.

```bash
git clone https://github.com/kenza-gueddas/STRATOS-NLP-LLM.git
cd STRATOS-NLP-LLM
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python data/scripts/download_data.py
streamlit run app.py
```

You choose laptops or restaurants in the sidebar. To analyse your own review, the app needs trained models, which are too
big for GitHub: `checkpoints/transformer/` and `checkpoints/restaurant/transformer/`. To train them:

```bash
python train.py --config configs/transformer.yaml --encoder roberta-base
python train.py --domain restaurant --config configs/restaurant/transformer.yaml --encoder roberta-base
```

My results used the RoBERTa encoder from spaCy (`en_core_web_trf`), so plain `roberta-base` may give slightly
different numbers. To use the same one, run `python data/scripts/export_spacy_roberta.py` first.

To run the tests: `pip install -r requirements-dev.txt`, then `pytest`.

## Folders

| Folder | Content |
|---|---|
| `src/`, `models/` | preprocessing, models, training, evaluation |
| `configs/` | settings for each model |
| `experiments/` | ablations, error analysis, extra runs |
| `notebooks/` | data exploration and result analysis |
| `results/` | metrics, predictions, figures |
| `tests/` | unit tests |
| `docs/` | data card, model card, more details |

## Data

[Laptop-ACOS and Restaurant-ACOS](https://github.com/NUSTM/ACOS) (Cai, Xia and Yu, ACL 2021). The repository gives no licence, so the
data is not included here: the script downloads it.

| | Train | Validation | Test | Implicit aspects (test) |
|---|---:|---:|---:|---:|
| Laptops | 2,934 | 326 | 816 | 20% |
| Restaurants | 1,530 | 171 | 583 | 25% |

## More

- [Full report](report.pdf)
- [How I used AI](docs/ai_usage.md)
