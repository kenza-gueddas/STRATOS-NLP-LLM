"""Collect the validation-only learning-rate sweep into results/hyperparameter_results.csv.

The selection criterion is the validation ACS F1 after threshold tuning (best
cell of each run's threshold grid). The test split is never read here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def collect() -> pd.DataFrame:
    """One row per (run, epoch) plus the tuned validation F1 of the kept epoch."""
    rows = []
    for d in sorted((ROOT / "checkpoints").glob("hp_*")):
        meta_p, log_p = d / "stratos_meta.json", d / "train_log.json"
        if not meta_p.exists():
            continue
        meta, log = json.loads(meta_p.read_text(encoding="utf-8")), json.loads(log_p.read_text(encoding="utf-8"))
        tuned = max(r["acs_f1"] for r in log["threshold_grid"])
        for e in log["epochs"]:
            rows.append(
                {
                    "run": d.name,
                    "lr": meta["config"]["lr"],
                    "batch_size": meta["config"]["batch_size"],
                    "head_lr": meta["config"]["head_lr"],
                    "class_weighting": meta["config"]["class_weighting"]["enabled"],
                    "epoch": e["epoch"],
                    "train_loss": e["train_loss"],
                    "dev_acs_f1_tau0.5": e["dev_acs_f1"],
                    "dev_acs_f1_tuned": e["dev_acs_f1_tuned"],
                    "dev_aspect_f1": e["dev_aspect_f1"],
                    "dev_implicit_category_f1": e["dev_implicit_category_f1"],
                    "epoch_seconds": e["epoch_seconds"],
                    "kept_epoch": meta["best_epoch"],
                    "dev_acs_f1_tuned_thresholds": tuned,
                    "tau_explicit": meta["thresholds"]["tau_explicit"],
                    "tau_implicit": meta["thresholds"]["tau_implicit"],
                    "run_train_seconds": meta["train_seconds"],
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-best-lr", action="store_true")
    args = ap.parse_args()
    df = collect()
    df.to_csv(ROOT / "results" / "hyperparameter_results.csv", index=False)
    best = df.groupby("run").first().sort_values("dev_acs_f1_tuned_thresholds", ascending=False).iloc[0]
    if args.print_best_lr:
        print(str(best.name).replace("hp_lr", ""))
    else:
        print(df.groupby("run")[["dev_acs_f1_tuned_thresholds", "kept_epoch", "run_train_seconds"]].first())
