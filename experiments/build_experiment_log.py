"""Write ``results/experiment_log.csv``: every training experiment, completed or not.

Reads the checkpoint metadata (local only) and the log of the interrupted run. Completed and
incomplete experiments are listed separately in the ``status`` column, and single-run training
time is kept apart from tuning time.

Run: ``python experiments/build_experiment_log.py``
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints"

# (checkpoint, purpose, role)
RUNS = [
    ("rule_based", "baseline: dev grid search (60 configurations)", "tuning + final model"),
    ("traditional_ml", "baseline: dev grid search (12 configurations)", "tuning + final model"),
    ("hp_lr2e-5", "Transformer tuning: encoder lr 2e-5", "tuning"),
    ("hp_lr5e-5", "Transformer tuning: encoder lr 5e-5 (selected = reference model)", "tuning + final model"),
    ("transformer_seed42", "training variance: reference configuration, seed 42", "variance"),
    ("transformer_seed7", "training variance: reference configuration, seed 7", "variance"),
    ("abl_no_conditioning", "ablation: no aspect conditioning", "ablation"),
    ("abl_no_class_weighting", "ablation: no class weighting", "ablation"),
    ("abl_frozen_encoder", "ablation: frozen encoder (supplementary)", "ablation"),
    ("long_es12", "supplementary: reference configuration, up to 12 epochs, early stopping (patience 2)",
     "supplementary (not the reference model)"),
]


# second domain (checkpoints/restaurant): same hyper-parameters, no Transformer tuning
RESTAURANT_RUNS = [
    ("restaurant/rule_based", "restaurant baseline: dev grid search (60 configurations)", "tuning + final model"),
    ("restaurant/traditional_ml", "restaurant baseline: dev grid search (12 configurations)", "tuning + final model"),
    ("restaurant/transformer", "restaurant Transformer: laptop hyper-parameters, up to 12 epochs, seed 13",
     "final model"),
    ("restaurant/transformer_seed42", "restaurant training variance: seed 42", "variance"),
    ("restaurant/transformer_seed7", "restaurant training variance: seed 7", "variance"),
]


def main() -> None:
    rows = []
    for name, purpose, role in RUNS + RESTAURANT_RUNS:
        meta = json.loads((CK / name / "stratos_meta.json").read_text(encoding="utf-8"))
        log_p = CK / name / "train_log.json"
        log = json.loads(log_p.read_text(encoding="utf-8")) if log_p.exists() else None
        if log:
            best = max(log["epochs"], key=lambda e: e["dev_acs_f1_tuned"])
            rows.append({"experiment": name, "purpose": purpose, "role": role, "status": "completed",
                         "configurations": 1, "epochs_run": len(log["epochs"]), "epochs_planned": meta.get(
                             "config", {}).get("epochs", len(log["epochs"])),
                         "selected_epoch": best["epoch"], "dev_acs_f1_tuned": round(best["dev_acs_f1_tuned"], 4),
                         "wall_seconds": round(meta["train_seconds"], 1)})
        else:
            sel = meta["selected"] if isinstance(meta.get("selected"), dict) else {}
            n = len(json.loads((CK / name / "selection.json").read_text(encoding="utf-8")))
            rows.append({"experiment": name, "purpose": purpose, "role": role, "status": "completed",
                         "configurations": n, "epochs_run": None, "epochs_planned": None, "selected_epoch": None,
                         "dev_acs_f1_tuned": round(sel.get("dev_acs_f1", float("nan")), 4) if sel else None,
                         "wall_seconds": round(meta["search_seconds"], 1)})
    # interrupted run: only its log survives
    part = ROOT / "results" / "hp_lr5e-5_head2e-3_partial.log"
    ep = [json.loads(x) for x in part.read_text(encoding="utf-8").splitlines() if x.startswith("{")]
    rows.append({"experiment": "hp_lr5e-5_head2e-3", "purpose": "Transformer tuning: head lr 2e-3",
                 "role": "tuning", "status": "incomplete (session interrupted after epoch 5; not resumed, not used)",
                 "configurations": 1, "epochs_run": len(ep), "epochs_planned": 6, "selected_epoch": None,
                 "dev_acs_f1_tuned": round(ep[-1]["dev_acs_f1_tuned"], 4),
                 "wall_seconds": round(sum(e["epoch_seconds"] for e in ep), 1)})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "experiment_log.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
