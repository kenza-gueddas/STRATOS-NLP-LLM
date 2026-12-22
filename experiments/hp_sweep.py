"""Sequential (one factor at a time) hyper-parameter tuning on the validation split.

Stage A: encoder learning rate  {2e-5, 5e-5}          (head lr 5e-4, 6 epochs)
Stage B: head learning rate     {5e-4, 2e-3}          (best encoder lr)
Stage C: number of epochs       {6, 10}               (best of A and B; early stopping still active)

Selection criterion: validation ACS F1 after threshold tuning (``train_log.json``). The test split is
never read. At the end the winning values are written into ``configs/transformer.yaml`` and the winning
run is copied to ``checkpoints/transformer`` (reference model, seed 13).

Usage: python experiments/hp_sweep.py --encoder /path/or/roberta-base
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tuned_f1(run: str) -> float:
    """Best validation ACS F1 (tuned thresholds) of a finished run."""
    log = json.loads((ROOT / "checkpoints" / run / "train_log.json").read_text(encoding="utf-8"))
    return max(e["dev_acs_f1_tuned"] for e in log["epochs"])


def run(name: str, overrides: dict, encoder: str) -> float:
    """Train one configuration (skipped if already finished) and return its validation score."""
    if not (ROOT / "checkpoints" / name / "train_log.json").exists():
        sets = [f"{k}={v}" for k, v in overrides.items()]
        (ROOT / "logs").mkdir(exist_ok=True)
        with open(ROOT / "logs" / f"{name}.log", "w", encoding="utf-8") as log:
            subprocess.run(
                [
                    sys.executable,
                    "train.py",
                    "--config",
                    "configs/transformer.yaml",
                    "--encoder",
                    encoder,
                    "--run-name",
                    name,
                    "--set",
                    *sets,
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    score = tuned_f1(name)
    print(f"{name:32s} {overrides} -> dev ACS F1 (tuned) = {score:.4f}", flush=True)
    return score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    args = ap.parse_args()
    base = {"head_lr": 5e-4, "epochs": 6}
    a = {lr: run(f"hp_lr{lr}", {"lr": lr, **base}, args.encoder) for lr in ("2e-5", "5e-5")}
    lr = max(a, key=a.get)
    b = {"5e-4": a[lr], "2e-3": run(f"hp_lr{lr}_head2e-3", {"lr": lr, "head_lr": "2e-3", "epochs": 6}, args.encoder)}
    head = max(b, key=b.get)
    best_run = f"hp_lr{lr}" if head == "5e-4" else f"hp_lr{lr}_head2e-3"
    c_name = f"hp_lr{lr}_head{head}_ep10"
    c = run(c_name, {"lr": lr, "head_lr": head, "epochs": 10}, args.encoder)
    epochs = 10 if c > b[head] else 6
    best_run = c_name if epochs == 10 else best_run
    print(f"SELECTED lr={lr} head_lr={head} epochs={epochs} run={best_run}", flush=True)

    cfg_path = ROOT / "configs" / "transformer.yaml"
    text = cfg_path.read_text(encoding="utf-8")
    text = re.sub(
        r"^lr: .*$",
        f"lr: {float(lr):.1e}                   # encoder learning rate (selected on validation, hp_sweep.py)",
        text,
        flags=re.M,
    )
    text = re.sub(
        r"^head_lr: .*$",
        f"head_lr: {float(head):.1e}              # task heads (selected on validation)",
        text,
        flags=re.M,
    )
    text = re.sub(
        r"^epochs: .*$",
        f"epochs: {epochs}                    # selected on validation (early stopping, patience 2)",
        text,
        flags=re.M,
    )
    cfg_path.write_text(text)
    dst = ROOT / "checkpoints" / "transformer"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ROOT / "checkpoints" / best_run, dst)
    (ROOT / "logs" / "hp_status").write_text("ALLDONE\n", encoding="utf-8")


if __name__ == "__main__":
    main()
