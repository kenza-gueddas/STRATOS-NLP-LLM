"""Supplementary sensitivity analysis: test sentences whose exact text also appears in training.

The official test split stays the primary benchmark and is not modified. This script only
*re-scores* the saved test predictions on the subset of test sentences whose text does not
occur in the training split, and reports the difference.

Outputs ``results/duplicate_sensitivity.csv`` and ``results/metrics/duplicate_sensitivity.json``.
Run: ``python experiments/duplicate_sensitivity.py``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.utils import load_predictions, triples_of  # noqa: E402
from src.domains import DOMAINS, domain_config  # noqa: E402
from src.evaluation import bootstrap_ci, end_to_end_report, per_sentence_counts  # noqa: E402
from src.preprocessing import load_dataset  # noqa: E402

MODELS = {"rule_based": "Rule-based", "traditional_ml": "CRF + LogReg", "transformer": "Transformer (RoBERTa)"}
METRICS = {
    "aspect_f1": "Explicit aspect F1",
    "implicit_category_f1": "Implicit aspect (category) F1",
    "aspect_sentiment_f1": "Aspect-sentiment F1",
    "acs_f1": "Aspect-category-sentiment F1",
    "sentence_accuracy": "Sentence accuracy",
}


def overlap_mask(train, test) -> np.ndarray:
    """True for test sentences whose exact text also occurs in the training split."""
    train_texts = {s.text for s in train}
    return np.array([s.text in train_texts for s in test])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", choices=DOMAINS, default="laptop")
    cfg = domain_config(ap.parse_args().domain)
    results = ROOT / cfg["paths"]["results"]
    data = load_dataset(ROOT / cfg["data"]["raw_dir"], cfg["data"]["files"])
    train, test = data["train"], data["test"]
    dup = overlap_mask(train, test)
    keep = ~dup
    gold = [s.triples for s in test]
    rows, counts_keep = [], {}
    for name, label in MODELS.items():
        path = results / "predictions" / f"{name}_test.jsonl"
        if not path.exists():
            continue
        pred = triples_of(load_predictions(path, test))
        full = end_to_end_report(gold, pred)
        sub = end_to_end_report([g for g, k in zip(gold, keep) if k], [p for p, k in zip(pred, keep) if k])
        dup_only = end_to_end_report([g for g, k in zip(gold, dup) if k], [p for p, k in zip(pred, dup) if k])
        counts_keep[name] = per_sentence_counts(
            [g for g, k in zip(gold, keep) if k], [p for p, k in zip(pred, keep) if k], "acs"
        )
        for key, mlabel in METRICS.items():
            rows.append(
                {
                    "model": label,
                    "metric": mlabel,
                    "official_test": round(full[key], 4),
                    "filtered_test": round(sub[key], 4),
                    "difference": round(sub[key] - full[key], 4),
                    "overlapping_sentences_only": round(dup_only[key], 4),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(results / "duplicate_sensitivity.csv", index=False)
    ci = bootstrap_ci(counts_keep, n_resamples=2000, seed=2024) if counts_keep else {}
    out = {
        "description": "Test sentences whose exact text occurs in train are removed; predictions are re-scored, "
        "no model is retrained. The official test split remains the primary benchmark.",
        "n_test_sentences": int(len(test)),
        "n_overlapping_test_sentences": int(dup.sum()),
        "n_distinct_overlapping_texts": int(len({s.text for s, d in zip(test, dup) if d})),
        "overlapping_sentence_ids": [s.sid for s, d in zip(test, dup) if d],
        "n_filtered_test_sentences": int(keep.sum()),
        "acs_f1_bootstrap_on_filtered_subset": ci,
    }
    (results / "metrics" / "duplicate_sensitivity.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(f"{dup.sum()} of {len(test)} test sentences also occur verbatim in train")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
