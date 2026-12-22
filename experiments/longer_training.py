"""Supplementary experiment: the reference configuration trained for up to 12 epochs with early stopping.

The reference model (6 epochs) stays the model used everywhere else in the project; this script only
compares the longer run with it and with the baselines on the official test split, with paired bootstrap
intervals. The longer run's epoch and thresholds were selected on the dev split only.

Run (after ``python train.py --config configs/transformer.yaml --run-name long_es12 --set epochs=12`` and
``python evaluate.py --models long_es12 --split test``):  ``python experiments/longer_training.py``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.utils import load_predictions, triples_of  # noqa: E402
from src.evaluation import bootstrap_ci, per_sentence_counts  # noqa: E402
from src.preprocessing import load_dataset  # noqa: E402

SYSTEMS = ["long_es12", "transformer", "traditional_ml"]
VIEWS = {"aspect": "aspect", "implicit_category": "implicit_category", "aspect_sentiment": "aspect_sentiment",
         "acs": "acs"}


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    test = load_dataset(ROOT / cfg["data"]["raw_dir"], cfg["data"]["files"])["test"]
    gold = [s.triples for s in test]
    preds = {n: triples_of(load_predictions(ROOT / "results" / "predictions" / f"{n}_test.jsonl", test))
             for n in SYSTEMS}
    out = {"description": __doc__.split("\n\n")[0], "bootstrap": {}}
    for key, view in VIEWS.items():
        counts = {n: per_sentence_counts(gold, preds[n], view) for n in SYSTEMS}
        out["bootstrap"][key] = bootstrap_ci(counts, n_resamples=2000, seed=2024)
    log = json.loads((ROOT / "checkpoints" / "long_es12" / "train_log.json").read_text(encoding="utf-8"))
    out["dev_curve"] = [{"epoch": e["epoch"], "dev_acs_f1_tuned": e["dev_acs_f1_tuned"]} for e in log["epochs"]]
    meta = json.loads((ROOT / "checkpoints" / "long_es12" / "stratos_meta.json").read_text(encoding="utf-8"))
    out["selected_epoch"] = meta.get("best_epoch")
    out["train_seconds"] = meta.get("train_seconds")
    (ROOT / "results" / "metrics" / "longer_training.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for key, res in out["bootstrap"].items():
        a, b = res["long_es12 - transformer"], res["long_es12 - traditional_ml"]
        print(
            f"{key:18s} long {res['long_es12']['f1']:.3f}"
            f"  vs ref {a['diff']:+.3f} [{a['low']:+.3f}, {a['high']:+.3f}]"
            f"  vs CRF {b['diff']:+.3f} [{b['low']:+.3f}, {b['high']:+.3f}]"
        )


if __name__ == "__main__":
    main()
