# STRATOS: aspect-based sentiment analysis

My NLP course project. The goal: take laptop reviews, find **what** people talk about (battery, screen,
price...), whether they are happy or not, and which problems come up the most.

It also handles **implicit aspects**: "it died after two hours" is about the battery, even if the word is never
written.

![Decision page](docs/screenshots/3_decision_intelligence.png)

## What I compared

1. A rule-based system (aspect dictionary + sentiment lexicon)
2. CRF + logistic regression
3. A RoBERTa model trained for both tasks at once

Results on the test set (816 sentences):

| F1 score | Rules | CRF + LogReg | RoBERTa |
|---|---:|---:|---:|
| Finding explicit aspects | 0.715 | 0.749 | **0.810** |
| Implicit aspects (category) | 0.206 | 0.343 | **0.406** |
| Aspect + sentiment | 0.557 | 0.558 | **0.680** |
| Aspect + category + sentiment | 0.242 | 0.323 | **0.343** |

What I take from it:

- RoBERTa is clearly better at finding aspects and their sentiment.
- On the hardest score (last line), its lead over the CRF is too small to be sure of it.
- Training it longer (best epoch 10 instead of 6 epochs) gave 0.401 on that score. I only ran it once.
- Its confidence scores are not reliable probabilities, so a human should still read the reviews.

## Where the model fails

- It picks the wrong category (42% of its errors).
- It almost never recognises neutral opinions (3 out of 60).
- In sentences like "great screen but awful battery", one half can influence the other.

## Limits

Only laptop reviews, only English, and little hyperparameter tuning because I trained on CPU. Next, I would train
longer with several seeds and try the model on another domain, like restaurants.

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

The app needs a trained model in `checkpoints/transformer/` (too big for GitHub). To train one:

```bash
python train.py --config configs/transformer.yaml --encoder roberta-base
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

[Laptop-ACOS](https://github.com/NUSTM/ACOS) (Cai, Xia and Yu, ACL 2021). The repository gives no licence, so the
dataset is not included here: the script downloads it.

It has 2,934 training, 326 validation and 816 test sentences. About 20% of the aspects are implicit.

## More

- [Full report](report.pdf)
- [How I used AI](docs/ai_usage.md)
