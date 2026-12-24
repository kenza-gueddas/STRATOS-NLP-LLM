# Deployment

## Local (recommended)

```bash
python data/scripts/download_data.py          # dataset, pinned revision
# put the trained model in checkpoints/transformer/ (train it, or unzip the archive shared for grading)
streamlit run app.py                          # http://localhost:8501
```

## Docker Compose

```bash
docker compose -f deploy/docker-compose.yml up --build
```

The image holds the code and the text-free `results/`; `checkpoints/` and `data/raw/` are mounted read-only.
Without them the app starts and says which artefact is missing.

## Online demo (Streamlit Community Cloud)

Main file: `deploy/streamlit_cloud/app.py`, Python 3.12. At the first start it downloads the dataset from its
official repository and the models from a **private** Hugging Face repository, then runs the normal dashboard.

* Secrets: `HF_REPO` (for example `user/stratos-models`) and `HF_TOKEN` (read-only). Never commit them.
* The dataset has no explicit licence (`docs/data_card.md`), so the demo never displays its sentences
  (`STRATOS_HIDE_TEXT=1`) and the models cannot be downloaded from it.
* One model is kept in memory at a time: about 1.9 GB at peak, measured locally on the full dashboard.
