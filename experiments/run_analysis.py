"""Post-training analysis pipeline (run once all configurations are frozen).

Produces, from saved checkpoints and predictions only:

* test (and dev) metrics + predictions for every model, seed and ablation;
* ``results/ablation_results.csv``;
* ``results/metrics/significance.json`` (paired sentence-level bootstrap + seeds);
* ``results/confidence_analysis.csv``, ``results/metrics/operational_threshold.json``,
  ``results/metrics/calibration.json`` (threshold frozen on dev, applied to test);
* ``results/business_impact.csv`` and ``results/business_ranking_transformer.csv``;
* ``results/error_analysis.csv`` (+ summary tables);
* ``results/model_comparison.csv``.

Usage: ``python experiments/run_analysis.py`` (add ``--skip-predict`` to reuse saved
predictions, ``--domain restaurant`` for the second domain; missing ablations are skipped).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import evaluate  # noqa: E402
from evaluate import CKPT, GCFG, RESULTS, compare, evaluate_model  # noqa: E402
from models.utils import gold_predictions, load_predictions, triples_of  # noqa: E402
from src.domains import DOMAINS  # noqa: E402
from src.error_analysis import apply_review, public_error_table, error_table, summarise  # noqa: E402
from src.evaluation import (  # noqa: E402
    bootstrap_ci,
    end_to_end_report,
    gold_aspect_sentiment_items,
    per_sentence_counts,
    sentiment_classification_report,
)
from src.inference import load_model  # noqa: E402
from src.preprocessing import load_dataset  # noqa: E402
from src.reliability import (  # noqa: E402
    business_impact,
    calibration,
    error_effects,
    filter_by_score,  # noqa: E402
    select_operational_threshold,
    threshold_table,
)

MAIN = ["rule_based", "traditional_ml", "transformer"]
SEEDS = {"transformer": 13, "transformer_seed42": 42, "transformer_seed7": 7}
ABLATIONS = {
    "Full model (reference)": ("transformer", None),
    "Ablation 1: without aspect conditioning": ("abl_no_conditioning", None),
    "Ablation 2: without implicit-aspect detection": ("transformer", "no_implicit"),
    "Ablation 3: without class weighting": ("abl_no_class_weighting", None),
    "Ablation 4: frozen encoder (supplementary)": ("abl_frozen_encoder", None),
}
PRECISION_TARGET = 0.70


def use_domain(domain: str) -> None:
    """Run the whole analysis on another domain (its own checkpoints and results directory)."""
    global CKPT, GCFG, RESULTS
    evaluate.use_domain(domain)
    CKPT, GCFG, RESULTS = evaluate.CKPT, evaluate.GCFG, evaluate.RESULTS


def preds_path(name: str, split: str, tag: str | None = None) -> Path:
    return RESULTS / "predictions" / f"{name}{'_' + tag if tag else ''}_{split}.jsonl"


def metrics(name: str, split: str, tag: str | None = None) -> dict:
    path = RESULTS / "metrics" / f"{name}{'_' + tag if tag else ''}_{split}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def subset_report(sents, preds, mask) -> dict:
    g = [s.triples for s, m in zip(sents, mask) if m]
    p = [tp for tp, m in zip(triples_of(preds), mask) if m]
    return end_to_end_report(g, p)


def rare_label_recall(train, sents, preds, max_count: int = 10) -> float:
    """Recall of gold triples whose CATEGORY|sentiment label has < max_count training examples."""
    freq = Counter(f"{c}|{p}" for s in train for _, _, c, p in s.triples)
    tp = n = 0
    for s, sp in zip(sents, preds):
        ps = {x.triple() for x in sp}
        for t in s.triples:
            if freq.get(f"{t[2]}|{t[3]}", 0) < max_count:
                n += 1
                tp += t in ps
    return tp / n if n else 0.0


def run_error_analysis(test, train, P) -> None:
    """Step 6: error table of the three main systems, AI-assisted notes, summaries."""
    train_cats = {t[2] for s in train for t in s.triples}
    err = pd.concat(
        [error_table(test, P[n], n, train_cats) for n in ["transformer", "traditional_ml", "rule_based"]],
        ignore_index=True,
    )
    review_path = RESULTS / "error_review.json"
    if review_path.exists():  # AI-assisted qualitative notes, keyed by (model, error_id)
        err = apply_review(err, json.loads(review_path.read_text(encoding="utf-8"))["notes"])
    # full table with sentences, spans and notes: kept locally (git-ignored, dataset licence unresolved)
    err.to_csv(RESULTS / "error_analysis.csv", index=False)
    # text-free copy that can be shared: ids, labels, scores, tags and review status only
    public_error_table(err).to_csv(RESULTS / "error_analysis_public.csv", index=False)
    if review_path.exists():
        notes = json.loads(review_path.read_text(encoding="utf-8"))["notes"]
        pd.DataFrame(notes)[["model", "error_id", "status"]].to_csv(RESULTS / "error_review_index.csv", index=False)
    for k, v in summarise(err).items():
        v.to_csv(RESULTS / f"error_summary_{k}.csv")
    print(err.groupby(["model", "error_type"]).size().unstack(0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-predict", action="store_true")
    ap.add_argument("--resamples", type=int, default=GCFG["evaluation"]["bootstrap_resamples"])
    ap.add_argument("--domain", choices=DOMAINS, default="laptop")
    ap.add_argument("--errors-only", action="store_true", help="regenerate only the error analysis")
    args = ap.parse_args()
    use_domain(args.domain)
    if args.errors_only:
        main_errors_only()
        return
    data = load_dataset(ROOT / GCFG["data"]["raw_dir"], GCFG["data"]["files"])
    test, dev, train = data["test"], data["dev"], data["train"]
    available = {d.name for d in CKPT.iterdir() if (d / "stratos_meta.json").exists()}

    # 1. predictions + metrics -------------------------------------------------------------
    if not args.skip_predict:
        for name in MAIN + list(SEEDS) + [v[0] for v in ABLATIONS.values()]:
            if name in available and not preds_path(name, "test").exists():
                evaluate_model(name, "test", data)
            if name in available and not preds_path(name, "dev").exists():
                evaluate_model(name, "dev", data)
        evaluate_model("transformer", "test", data, use_implicit=False, tag="no_implicit")
        evaluate_model("transformer", "dev", data, use_implicit=False, tag="no_implicit")
    P = {n: load_predictions(preds_path(n, "test"), test) for n in MAIN}

    # 2. ablations -------------------------------------------------------------------------
    multi = [len({(t[0], t[1]) for t in s.triples}) > 1 for s in test]
    mixed = [len({t[3] for t in s.triples}) > 1 for s in test]
    universe = sorted({t[2] for s in train for t in s.triples} | {t[2] for s in test for t in s.triples})
    gold_test = gold_predictions(test)
    rows = []
    ref = None
    for label, (name, tag) in ABLATIONS.items():
        if name not in available:
            continue
        m, md = metrics(name, "test", tag), metrics(name, "dev", tag)
        pr = load_predictions(preds_path(name, "test", tag), test)
        bi = business_impact(gold_test, pr, universe)
        row = {
            "configuration": label,
            "checkpoint": name,
            "dev_acs_f1": md["acs_f1"],
            "test_aspect_f1": m["aspect_f1"],
            "test_implicit_category_f1": m["implicit_category_f1"],
            "test_gold_aspect_sentiment_macro_f1": m["gold_aspect_sentiment"]["macro_f1"],
            "test_neutral_f1_gold_aspect": m["gold_aspect_sentiment"]["per_class"]["neutral"]["f1"],
            "test_aspect_sentiment_f1": m["aspect_sentiment_f1"],
            "test_acs_f1": m["acs_f1"],
            "test_acs_f1_multi_aspect_sentences": subset_report(test, pr, multi)["acs_f1"],
            "test_aspect_sentiment_f1_mixed_polarity_sentences": subset_report(test, pr, mixed)["aspect_sentiment_f1"],
            "test_rare_label_recall": rare_label_recall(train, test, pr),
            "test_sentence_accuracy": m["sentence_accuracy"],
            "negative_mentions_predicted": int(sum(p.sentiment == "negative" for sp in pr for p in sp)),
            "business_spearman": bi["spearman_rho"],
            "business_top3_overlap": bi["top3_overlap"],
        }
        if ref is None:
            ref = row
        row["delta_test_acs_f1"] = row["test_acs_f1"] - ref["test_acs_f1"]
        row["relative_delta_test_acs_f1_%"] = (
            100 * row["delta_test_acs_f1"] / ref["test_acs_f1"] if ref["test_acs_f1"] else None
        )
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS / "ablation_results.csv", index=False)
    print(pd.DataFrame(rows)[["configuration", "dev_acs_f1", "test_acs_f1", "delta_test_acs_f1"]].to_string())

    # 3. significance ----------------------------------------------------------------------
    gold_t = [s.triples for s in test]
    sig = {
        "n_resamples": args.resamples,
        "seed": GCFG["evaluation"]["bootstrap_seed"],
        "unit": "test sentence",
        "bootstrap": {},
        "ablation_vs_full": {},
    }
    for view in ["aspect", "implicit_category", "aspect_sentiment", "acs"]:
        counts = {n: per_sentence_counts(gold_t, triples_of(P[n]), view) for n in MAIN}
        res = bootstrap_ci(counts, args.resamples, GCFG["evaluation"]["bootstrap_seed"])
        sig["bootstrap"][view] = {
            k: v
            for k, v in res.items()
            if " - " not in k
            or k in ("transformer - traditional_ml", "transformer - rule_based", "traditional_ml - rule_based")
        }
    # gold-aspect sentiment macro-F1 (resampling candidates)
    items = gold_aspect_sentiment_items(test)
    y = [i[2] for i in items]
    yp = {n: load_model(CKPT / n).predict_gold_sentiment(test, items) for n in MAIN}
    rng = np.random.default_rng(GCFG["evaluation"]["bootstrap_seed"])
    idx = rng.integers(0, len(items), size=(args.resamples, len(items)))
    samp = {
        n: np.array(
            [sentiment_classification_report([y[i] for i in r], [yp[n][i] for i in r])["macro_f1"] for r in idx]
        )
        for n in MAIN
    }
    gm = {}
    for n in MAIN:
        gm[n] = {
            "f1": sentiment_classification_report(y, yp[n])["macro_f1"],
            "low": float(np.percentile(samp[n], 2.5)),
            "high": float(np.percentile(samp[n], 97.5)),
        }
    for a, b in [("transformer", "traditional_ml"), ("transformer", "rule_based"), ("traditional_ml", "rule_based")]:
        d = samp[a] - samp[b]
        gm[f"{a} - {b}"] = {
            "diff": gm[a]["f1"] - gm[b]["f1"],
            "low": float(np.percentile(d, 2.5)),
            "high": float(np.percentile(d, 97.5)),
            "p_not_better": float(np.mean(d <= 0)),
        }
    sig["bootstrap"]["gold_aspect_sentiment_macro"] = gm
    full_counts = per_sentence_counts(gold_t, triples_of(P["transformer"]), "acs")
    for label, (name, tag) in list(ABLATIONS.items())[1:]:
        if name not in available:
            continue
        c = per_sentence_counts(gold_t, triples_of(load_predictions(preds_path(name, "test", tag), test)), "acs")
        r = bootstrap_ci({"full": full_counts, "ablation": c}, args.resamples, GCFG["evaluation"]["bootstrap_seed"])
        sig["ablation_vs_full"][label] = r["full - ablation"]
    seed_rows = []
    for name, seed in SEEDS.items():
        if name in available:
            m, md = metrics(name, "test"), metrics(name, "dev")
            seed_rows.append(
                {
                    "run": name,
                    "seed": seed,
                    "dev_acs_f1": md["acs_f1"],
                    "test_aspect_f1": m["aspect_f1"],
                    "test_implicit_category_f1": m["implicit_category_f1"],
                    "test_aspect_sentiment_f1": m["aspect_sentiment_f1"],
                    "test_acs_f1": m["acs_f1"],
                    "test_gold_aspect_macro_f1": m["gold_aspect_sentiment"]["macro_f1"],
                }
            )
    sd = pd.DataFrame(seed_rows)
    summary = {
        c: {"mean": float(sd[c].mean()), "std": float(sd[c].std(ddof=1)) if len(sd) > 1 else None}
        for c in sd.columns
        if c.startswith(("dev_", "test_"))
    }
    sig["seeds"] = {
        "description": f"{len(sd)} training seeds of the reference configuration (sample std, ddof=1). "
        "This measures training randomness; bootstrap CIs measure test-sample variability.",
        "table": seed_rows,
        "summary": summary,
    }
    (RESULTS / "metrics" / "significance.json").write_text(json.dumps(sig, indent=2))
    print(
        json.dumps(
            {
                v: {k: round(x["f1"] if "f1" in x else x["diff"], 4) for k, x in r.items()}
                for v, r in sig["bootstrap"].items()
            },
            indent=1,
        )
    )

    # 4. confidence analysis ---------------------------------------------------------------
    ths = GCFG["evaluation"]["confidence_thresholds"]
    conf_rows = []
    for split, sents in (("dev", dev), ("test", test)):
        for n in MAIN:
            pr = load_predictions(preds_path(n, split), sents)
            scored = any(p.score is not None for sp in pr for p in sp)
            tab = threshold_table([s.triples for s in sents], pr, ths if scored else [0.0])
            tab.insert(0, "split", split)
            tab.insert(0, "model", n)
            tab["scores_available"] = scored
            conf_rows.append(tab)
    conf = pd.concat(conf_rows, ignore_index=True)
    conf.to_csv(RESULTS / "confidence_analysis.csv", index=False)
    dev_tab = conf[(conf.model == "transformer") & (conf.split == "dev")]
    op = select_operational_threshold(dev_tab, PRECISION_TARGET)
    test_row = conf[
        (conf.model == "transformer") & (conf.split == "test") & (np.isclose(conf.threshold, op["threshold"]))
    ].iloc[0]
    op.update(
        {
            "precision_target": PRECISION_TARGET,
            "selected_on": "dev",
            "test_at_threshold": {
                k: float(test_row[k]) for k in ("precision", "recall", "f1", "retention_rate", "retained")
            },
        }
    )
    (RESULTS / "metrics" / "operational_threshold.json").write_text(json.dumps(op, indent=2))
    cal = {
        n: {
            s: calibration([x.triples for x in d], load_predictions(preds_path(n, s), d))
            for s, d in (("dev", dev), ("test", test))
        }
        for n in ("traditional_ml", "transformer")
    }
    (RESULTS / "metrics" / "calibration.json").write_text(json.dumps(cal, indent=2))
    print("operational threshold", op)

    # 5. business impact -------------------------------------------------------------------
    bi_rows = []
    variants = [(n, None, 0.0) for n in MAIN] + [("transformer", None, op["threshold"])]
    variants += [(name, tag, 0.0) for label, (name, tag) in list(ABLATIONS.items())[1:] if name in available]
    variants += [(n, None, 0.0) for n in SEEDS if n != "transformer" and n in available]
    for level in ("category", "entity"):
        uni = universe if level == "category" else sorted({c.split("#")[0] for c in universe})
        for name, tag, th in variants:
            pr = filter_by_score(load_predictions(preds_path(name, "test", tag), test), th)
            r = business_impact(gold_test, pr, uni, level=level)
            m = end_to_end_report(gold_t, triples_of(pr))
            bi_rows.append(
                {
                    "level": level,
                    "model": name + (f"_{tag}" if tag else ""),
                    "confidence_threshold": th,
                    "test_acs_f1": m["acs_f1"],
                    "test_aspect_category_f1": m["aspect_category_f1"],
                    "spearman_rho": r["spearman_rho"],
                    "spearman_p": r["spearman_p"],
                    "top3_overlap": r["top3_overlap"],
                    "mean_abs_priority_diff": r["mean_abs_diff"],
                    "top3_gold": " | ".join(r["top3_gold"]),
                    "top3_pred": " | ".join(r["top3_pred"]),
                    "n_categories": r["n_categories"],
                    **error_effects(gold_t, pr),
                }
            )
            if level == "category" and name == "transformer" and tag is None and th == 0.0:
                r["table"].to_csv(RESULTS / "business_ranking_transformer.csv", index=False)
    pd.DataFrame(bi_rows).to_csv(RESULTS / "business_impact.csv", index=False)
    print(
        pd.DataFrame(bi_rows)[
            ["level", "model", "confidence_threshold", "test_acs_f1", "spearman_rho", "top3_overlap"]
        ].to_string()
    )

    # 6. error analysis --------------------------------------------------------------------
    run_error_analysis(test, train, P)

    # 7. comparison table ------------------------------------------------------------------
    compare(MAIN, "test")


def main_errors_only() -> None:
    """Regenerate only the error analysis from the saved test predictions."""
    data = load_dataset(ROOT / GCFG["data"]["raw_dir"], GCFG["data"]["files"])
    test, train = data["test"], data["train"]
    run_error_analysis(test, train, {n: load_predictions(preds_path(n, "test"), test) for n in MAIN})


if __name__ == "__main__":
    main()
