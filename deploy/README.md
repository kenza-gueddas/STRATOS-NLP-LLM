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

## Public hosting (Streamlit Community Cloud, Hugging Face Spaces, …) — not recommended yet

A public instance would display Laptop-ACOS sentences (Review evidence, error examples) to anyone and would
need the trained checkpoint, which is derived from the data. The dataset has **no explicit licence**
(`docs/data_card.md`), so STRATOS is **not deployed publicly** until the dataset authors or the instructor
confirm that this is allowed. If permission is granted:

1. Host the checkpoint where the platform can fetch it (e.g. a private release asset), and download it at start-up
   together with `python data/scripts/download_data.py`.
2. Point the platform to `app.py`; `.streamlit/config.toml` already sets the server and theme options.
3. Expect CPU-only inference (~40 ms per sentence on 2 cores) and ~3.5 GB of RAM.
