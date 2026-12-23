"""Evaluate saved STRATOS models with the shared protocol.

Examples::

    # predictions + metrics for one or more frozen models on a split
    python evaluate.py --models rule_based traditional_ml transformer --split test
    # ablation 2: same checkpoint, implicit candidate disabled at inference
    python evaluate.py --models transformer --split test --no-implicit --tag no_implicit
    # CPU latency / size (run on an otherwise idle machine)
    python evaluate.py --models rule_based traditional_ml transformer --efficiency
    # final comparison table
    python evaluate.py --models rule_based traditional_ml transformer --compare

Outputs go to ``results/metrics/<name>_<split>.json`` and
``results/predictions/<name>_<split>.jsonl``.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from models.utils import save_predictions, triples_of
from src.domains import DOMAINS, domain_config
from src.evaluation import end_to_end_report, gold_aspect_sentiment_items, sentiment_classification_report
from src.inference import load_model, model_size_mb
from src.preprocessing import load_dataset

ROOT = Path(__file__).resolve().parent
GCFG = domain_config("laptop")
RESULTS = ROOT / GCFG["paths"]["results"]
CKPT = ROOT / GCFG["paths"]["checkpoints"]


def use_domain(domain: str) -> None:
    """Point the module (dataset files, checkpoints, results) to another domain."""
    global GCFG, RESULTS, CKPT
    GCFG = domain_config(domain)
    RESULTS = ROOT / GCFG["paths"]["results"]
    CKPT = ROOT / GCFG["paths"]["checkpoints"]


def evaluate_model(name: str, split: str, data: Dict, use_implicit: bool = True, tag: Optional[str] = None) -> dict:
    """Predict a split with a frozen model, save predictions and metrics, return the metrics."""
    model = load_model(CKPT / name)
    sents = data[split]
    t0 = time.perf_counter()
    preds = model.predict(sents, use_implicit=use_implicit)
    seconds = time.perf_counter() - t0
    out_name = f"{name}{'_' + tag if tag else ''}_{split}"
    save_predictions(preds, RESULTS / "predictions" / f"{out_name}.jsonl")
    report = end_to_end_report([s.triples for s in sents], triples_of(preds))
    items = gold_aspect_sentiment_items(sents)
    y_pred = model.predict_gold_sentiment(sents, items)
    report["gold_aspect_sentiment"] = sentiment_classification_report([i[2] for i in items], y_pred)
    report["gold_aspect_sentiment_explicit"] = sentiment_classification_report(
        [i[2] for i in items if i[1][0] >= 0], [p for i, p in zip(items, y_pred) if i[1][0] >= 0]
    )
    report["gold_aspect_sentiment_implicit"] = sentiment_classification_report(
        [i[2] for i in items if i[1][0] < 0], [p for i, p in zip(items, y_pred) if i[1][0] < 0]
    )
    report["batch_predict_seconds"] = seconds
    report["model"] = name
    report["split"] = split
    report["use_implicit"] = use_implicit
    path = RESULTS / "metrics" / f"{out_name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    print(
        f"{out_name:40s} aspect F1={report['aspect_f1']:.4f} implicit-cat F1={report['implicit_category_f1']:.4f} "
        f"AS F1={report['aspect_sentiment_f1']:.4f} ACS F1={report['acs_f1']:.4f} "
        f"sent-acc={report['sentence_accuracy']:.4f} "
        f"gold-asp macro-F1={report['gold_aspect_sentiment']['macro_f1']:.4f}"
    )
    return report


def measure_efficiency(name: str, data: Dict, n: int = 200, warmup: int = 10) -> dict:
    """Single-sentence CPU latency (median, p95) over ``n`` test sentences, plus size."""
    model = load_model(CKPT / name)
    sents = data["test"][:n]
    for s in sents[:warmup]:
        model.predict([s])
    times = []
    for s in sents:
        t = time.perf_counter()
        model.predict([s])
        times.append((time.perf_counter() - t) * 1000)
    meta = getattr(model, "meta", {})
    params = meta.get("parameters", {}).get("total") if isinstance(meta, dict) else None
    if params is None and hasattr(model, "clf"):
        params = int(
            sum(e.coef_.size + e.intercept_.size for e in model.clf.estimators_)
            + len(model.crf.state_features_)
            + len(model.crf.transition_features_)
        )
    if params is None and hasattr(model, "term_stats"):
        params = None  # rules have no learned parameters (dictionary entries reported separately)
    train_s = meta.get("train_seconds", meta.get("search_seconds")) if isinstance(meta, dict) else None
    out = {
        "model": name,
        "device": "cpu",
        "latency_ms_median": statistics.median(times),
        "latency_ms_p95": float(np.percentile(times, 95)),
        "n_sentences": len(sents),
        "size_mb": model_size_mb(CKPT / name),
        "parameters": params,
        "training_seconds": train_s,
    }
    if hasattr(model, "term_stats"):
        out["dictionary_terms"] = len(model._lexicon())
    # Single-run training time and tuning time are kept apart: for the baselines ``search_seconds``
    # covers the whole dev grid, for the Transformer ``train_seconds`` is one run.
    if isinstance(meta, dict):
        if "train_seconds" in meta:
            out["final_fit_seconds"] = meta["train_seconds"]
        elif isinstance(meta.get("selected"), dict) and "fit_seconds" in meta["selected"]:
            out["final_fit_seconds"] = meta["selected"]["fit_seconds"]
        if "search_seconds" in meta:
            out["tuning_seconds"] = meta["search_seconds"]
            grid = CKPT / name / "selection.json"
            if grid.exists():
                out["tuning_configurations"] = len(json.loads(grid.read_text(encoding="utf-8")))
    path = RESULTS / "metrics" / f"{name}_efficiency.json"
    if path.exists():  # keep the tuning summary recorded by experiments/build_experiment_log.py
        old = json.loads(path.read_text(encoding="utf-8"))
        for k in ("final_fit_seconds", "tuning_seconds", "tuning_configurations", "tuning_note"):
            if k in old and k not in out:
                out[k] = old[k]
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out))
    return out


def compare(names: List[str], split: str = "test") -> None:
    """Write ``results/model_comparison.csv`` from saved metrics and efficiency files."""
    rows = [
        ("Explicit aspect precision", lambda m, e: m["aspect_precision"]),
        ("Explicit aspect recall", lambda m, e: m["aspect_recall"]),
        ("Explicit aspect F1", lambda m, e: m["aspect_f1"]),
        ("Implicit aspect (category) F1", lambda m, e: m["implicit_category_f1"]),
        ("Implicit sentence detection F1", lambda m, e: m["implicit_sentence_f1"]),
        ("Gold-aspect sentiment accuracy", lambda m, e: m["gold_aspect_sentiment"]["accuracy"]),
        ("Gold-aspect sentiment macro-F1", lambda m, e: m["gold_aspect_sentiment"]["macro_f1"]),
        ("End-to-end aspect-sentiment F1", lambda m, e: m["aspect_sentiment_f1"]),
        ("End-to-end aspect-category F1", lambda m, e: m["aspect_category_f1"]),
        ("End-to-end aspect-category-sentiment F1", lambda m, e: m["acs_f1"]),
        ("  of which explicit-aspect triples F1", lambda m, e: m["acs_explicit_f1"]),
        ("  of which implicit-aspect triples F1", lambda m, e: m["acs_implicit_f1"]),
        ("End-to-end sentence accuracy", lambda m, e: m["sentence_accuracy"]),
        ("CPU latency, median ms / sentence", lambda m, e: e.get("latency_ms_median") if e else None),
        ("CPU latency, p95 ms / sentence", lambda m, e: e.get("latency_ms_p95") if e else None),
        ("Model size on disk (MB)", lambda m, e: e.get("size_mb") if e else None),
        ("Learned parameters", lambda m, e: e.get("parameters") if e else None),
        ("Final configuration training time (s)", lambda m, e: e.get("final_fit_seconds") if e else None),
        ("Tuning search time, all configurations (s)", lambda m, e: e.get("tuning_seconds") if e else None),
        ("Configurations tried during tuning", lambda m, e: e.get("tuning_configurations") if e else None),
    ]
    metrics = {n: json.loads((RESULTS / "metrics" / f"{n}_{split}.json").read_text(encoding="utf-8")) for n in names}
    eff = {}
    for n in names:
        p = RESULTS / "metrics" / f"{n}_efficiency.json"
        eff[n] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    path = RESULTS / "model_comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric"] + names)
        for label, fn in rows:
            vals = []
            for n in names:
                v = fn(metrics[n], eff[n])
                vals.append("N/A" if v is None else (f"{v:.4f}" if isinstance(v, float) else v))
            w.writerow([label] + vals)
    print(path.read_text(encoding="utf-8"))


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="checkpoint sub-directories")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--no-implicit", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--efficiency", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--domain", choices=DOMAINS, default="laptop")
    args = ap.parse_args()
    use_domain(args.domain)
    if args.compare:
        compare(args.models, args.split)
        return
    data = load_dataset(ROOT / GCFG["data"]["raw_dir"], GCFG["data"]["files"])
    for name in args.models:
        if args.efficiency:
            measure_efficiency(name, data)
        else:
            evaluate_model(name, args.split, data, use_implicit=not args.no_implicit, tag=args.tag)


if __name__ == "__main__":
    main()
