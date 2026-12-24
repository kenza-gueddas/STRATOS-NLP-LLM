"""Entry point of the online demo (Streamlit Community Cloud).

It gets what is not in the repository (dataset from its official source, trained models from a private
Hugging Face repository), hides the dataset sentences, then runs the normal dashboard.

Secrets (Streamlit "Advanced settings"):
    HF_REPO  = "user/stratos-models"
    HF_TOKEN = "hf_..."   (read-only token)
"""

import os
import runpy
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["STRATOS_HIDE_TEXT"] = "1"


@st.cache_resource(show_spinner="First start: downloading the data and the models (about a minute)…")
def prepare() -> bool:
    """Download the dataset and the models once per server."""
    from huggingface_hub import snapshot_download

    from src.domains import DOMAINS, domain_config

    download = runpy.run_path(str(ROOT / "data" / "scripts" / "download_data.py"))["download"]
    if not all([download(domain_config(d), False) for d in DOMAINS]):
        raise RuntimeError("dataset files are incomplete")
    snapshot_download(st.secrets["HF_REPO"], token=st.secrets["HF_TOKEN"], local_dir=ROOT / "checkpoints")
    return True


problem = None
try:
    prepare()
except Exception as exc:  # the saved results stay readable without the models
    print(f"[STRATOS] setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    problem = type(exc).__name__

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
if problem:
    st.sidebar.warning(f"Setup incomplete ({problem}): the Review Analyzer may be unavailable.")
