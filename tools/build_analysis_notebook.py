"""Build notebooks/analysis.ipynb (results analysis + report figures). Execute it with nbconvert."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md("""# STRATOS — Results analysis

All tables and figures are read from saved artefacts in `results/` (produced by `evaluate.py` and
`experiments/run_analysis.py`). Figures are written to `results/figures/` and used in the report.""")
code("""import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, yaml
from models.utils import display_name, gold_predictions, load_predictions
from src.preprocessing import load_dataset
from src.analytics import aggregate, quadrants
R = ROOT / "results"; FIG = R / "figures"; FIG.mkdir(exist_ok=True)
cfg = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
D = load_dataset(ROOT / cfg["data"]["raw_dir"], cfg["data"]["files"])
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10})
MODELS = {"rule_based": "Rule-based", "traditional_ml": "CRF + LogReg", "transformer": "Transformer"}
MCOL = {"rule_based": "#f47230", "traditional_ml": "#00b894", "transformer": "#257de0"}
SENT = {"negative": "#ec4647", "neutral": "#9c9c9c", "positive": "#257de0"}
sig = json.loads((R / "metrics/significance.json").read_text(encoding="utf-8"))""")
md("## 1. Model comparison (official test split)")
code("""comp = pd.read_csv(R / "model_comparison.csv"); comp""")
code("""views = [("aspect", "Explicit aspect\\nF1"), ("implicit_category", "Implicit category\\nF1"),
         ("gold_aspect_sentiment_macro", "Gold-aspect sentiment\\nmacro-F1"), ("aspect_sentiment", "Aspect-sentiment\\nF1 (end-to-end)"), ("acs", "Aspect-category-sentiment\\nF1 (end-to-end)")]
fig, ax = plt.subplots(figsize=(7.2, 3.0)); w = 0.26; x = np.arange(len(views))
for k, m in enumerate(MODELS):
    vals = [sig["bootstrap"][v][m]["f1"] for v, _ in views]
    lo = [sig["bootstrap"][v][m]["f1"] - sig["bootstrap"][v][m]["low"] for v, _ in views]
    hi = [sig["bootstrap"][v][m]["high"] - sig["bootstrap"][v][m]["f1"] for v, _ in views]
    b = ax.bar(x + (k - 1) * w, vals, w - 0.02, color=MCOL[m], label=MODELS[m], yerr=[lo, hi], capsize=2, error_kw={"lw": 0.8})
    for xi, v in zip(x + (k - 1) * w, vals): ax.text(xi, v + 0.06, f"{v:.2f}", ha="center", fontsize=6.5)
ax.set_xticks(x, [l for _, l in views], fontsize=7.5); ax.set_ylim(0, 1.05); ax.set_ylabel("score (test)")
ax.set_title("Test-set scores with 95% paired-bootstrap confidence intervals"); ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=7.5)
fig.tight_layout(); fig.savefig(FIG / "fig_model_comparison.png", bbox_inches="tight", dpi=200)""")
code("""rows = []
for v, res in sig["bootstrap"].items():
    for k, r in res.items():
        if " - " in k: rows.append({"metric": v, "comparison": k, "diff": r["diff"], "ci_low": r["low"], "ci_high": r["high"], "p_not_better": r["p_not_better"], "supported (CI excludes 0)": r["low"] > 0 or r["high"] < 0})
pd.DataFrame(rows).round(4)""")
code("""pd.DataFrame(sig["seeds"]["table"]).round(4), pd.DataFrame(sig["seeds"]["summary"]).T.round(4)""")
md("## 2. Hyper-parameter tuning (validation split only)")
code("""hp = pd.read_csv(R / "hyperparameter_results.csv")
fig, ax = plt.subplots(figsize=(6, 2.8))
cols = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]
for c, (run, g) in zip(cols, hp.groupby("run")):
    ax.plot(g["epoch"], g["dev_acs_f1_tuned"], marker="o", ms=4, lw=2, color=c, label=run)
ax.set_xlabel("epoch"); ax.set_ylabel("dev ACS F1 (tuned thresholds)"); ax.legend(frameon=False, fontsize=7)
ax.set_title("Validation curves of the sequential sweep")
fig.tight_layout(); fig.savefig(FIG / "fig_hp_curves.png", bbox_inches="tight", dpi=200)
hp.groupby("run").agg(lr=("lr", "first"), head_lr=("head_lr", "first"), best_dev=("dev_acs_f1_tuned", "max"), kept_epoch=("kept_epoch", "first"), minutes=("run_train_seconds", lambda s: s.iloc[0] / 60)).round(4)""")
md("## 3. Ablation studies")
code("""abl = pd.read_csv(R / "ablation_results.csv")
show = ["configuration", "dev_acs_f1", "test_aspect_f1", "test_implicit_category_f1", "test_gold_aspect_sentiment_macro_f1", "test_neutral_f1_gold_aspect",
        "test_acs_f1", "test_acs_f1_multi_aspect_sentences", "test_aspect_sentiment_f1_mixed_polarity_sentences", "test_rare_label_recall", "delta_test_acs_f1", "relative_delta_test_acs_f1_%", "business_spearman"]
abl[show].round(4)""")
code("""pd.DataFrame(sig["ablation_vs_full"]).T.round(4)""")
code("""fig, ax = plt.subplots(figsize=(6.4, 2.6))
lab = [c.split(":")[0] if ":" in c else "Full" for c in abl["configuration"]]
lab = ["Full model", "−aspect cond.", "−implicit", "−class weights", "frozen enc."][:len(abl)]
cols = ["#257de0"] + ["#9c9c9c"] * (len(abl) - 1)
b = ax.bar(lab, abl["test_acs_f1"], color=cols, width=0.6)
for r, v in zip(b, abl["test_acs_f1"]): ax.text(r.get_x() + r.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.5)
ax.set_ylabel("test ACS F1"); ax.set_title("Ablations (one component removed at a time)")
fig.tight_layout(); fig.savefig(FIG / "fig_ablations.png", bbox_inches="tight", dpi=200)""")
md("## 4. Gold-aspect sentiment classification")
code("""fig, axes = plt.subplots(1, 3, figsize=(8, 2.6))
for ax, m in zip(axes, MODELS):
    met = json.loads((R / f"metrics/{m}_test.json").read_text(encoding="utf-8"))["gold_aspect_sentiment"]
    cm = np.array(met["confusion_matrix"]); labs = met["labels"]
    ax.imshow(cm, cmap="Blues"); ax.grid(False)
    for i in range(3):
        for j in range(3): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(3), [l[:3] for l in labs]); ax.set_yticks(range(3), [l[:3] for l in labs])
    ax.set_xlabel("predicted"); ax.set_ylabel("gold"); ax.set_title(f"{MODELS[m]} (macro-F1 {met['macro_f1']:.3f})", fontsize=8.5)
fig.tight_layout(); fig.savefig(FIG / "fig_confusion.png", bbox_inches="tight", dpi=200)
pd.DataFrame({MODELS[m]: {f"{k} F1": v["f1"] for k, v in json.loads((R / f"metrics/{m}_test.json").read_text(encoding="utf-8"))["gold_aspect_sentiment"]["per_class"].items()} for m in MODELS}).round(3)""")
md("## 5. Error analysis")
code("""# the text-free public table has every column used below (the full one stays local)
err = pd.read_csv(R / "error_analysis_public.csv")
print("errors per model:", err.groupby("model").size().to_dict())
by = err.groupby(["error_type", "model"]).size().unstack(fill_value=0)[list(MODELS)]
by = by.loc[by.sum(axis=1).sort_values().index]
fig, ax = plt.subplots(figsize=(6.6, 3.4)); h = 0.26; y = np.arange(len(by))
for k, m in enumerate(MODELS): ax.barh(y + (k - 1) * h, by[m], h - 0.02, color=MCOL[m], label=MODELS[m])
ax.set_yticks(y, by.index, fontsize=7.5); ax.set_xlabel("number of errors (test)"); ax.legend(frameon=False, fontsize=7.5)
ax.set_title("Error taxonomy (primary label, deterministic matching)")
fig.tight_layout(); fig.savefig(FIG / "fig_error_taxonomy.png", bbox_inches="tight", dpi=200)
by""")
code("""t = err[err.model == "transformer"]
print(pd.crosstab(t.error_type, t.aspect_status, margins=True))
print(pd.crosstab(t.error_type, t.gold_sentiment.fillna("(spurious)"), margins=True))""")
code("""tags = pd.read_csv(R / "error_summary_by_tag.csv", index_col=0); tags""")
code("""# share of errors in sentences carrying each cue, compared with the share of such sentences in the test set
import re
from src.error_analysis import NEG_RE, CONTRAST_RE
test = D["test"]
base = {"negation cue": np.mean([bool(NEG_RE.search(s.text)) for s in test]), "contrast cue": np.mean([bool(CONTRAST_RE.search(s.text)) for s in test]),
        "multi-aspect sentence": np.mean([len({(x[0], x[1]) for x in s.triples}) > 1 for s in test])}
err_sent = t.drop_duplicates("sentence_id")
for k, v in base.items():
    share = np.mean([k in str(x) for x in err_sent.secondary_tags])
    print(f"{k:22s} sentences in test: {v:.1%} | among sentences with >=1 Transformer error: {share:.1%}")
# error rate per sentence group
ids_err = set(t.sentence_id)
for k, f in [("negation", lambda s: bool(NEG_RE.search(s.text))), ("contrast", lambda s: bool(CONTRAST_RE.search(s.text))), ("multi-aspect", lambda s: len({(x[0], x[1]) for x in s.triples}) > 1), ("implicit gold", lambda s: any(x[0] < 0 for x in s.triples))]:
    g = [s for s in test if f(s)]; o = [s for s in test if not f(s)]
    print(f"P(sentence has an error | {k}) = {np.mean([s.sid in ids_err for s in g]):.1%} (n={len(g)}) vs {np.mean([s.sid in ids_err for s in o]):.1%} otherwise")""")
md("## 6. Reliability: confidence thresholds and calibration")
code("""conf = pd.read_csv(R / "confidence_analysis.csv"); op = json.loads((R / "metrics/operational_threshold.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
for ax, split in zip(axes, ["dev", "test"]):
    d = conf[(conf.model == "transformer") & (conf.split == split)]
    for col, c, ls in [("precision", "#257de0", "-"), ("recall", "#f47230", "-"), ("f1", "#00b894", "-"), ("retention_rate", "#666666", ":")]:
        ax.plot(d.threshold, d[col], ls, color=c, lw=2, marker="o", ms=3, label=col.replace("_", " "))
    ax.axvline(op["threshold"], color="#111", lw=0.8); ax.set_ylim(0, 1.02); ax.set_xlabel("tuple-score threshold"); ax.set_title(f"Transformer, {split} split")
axes[0].legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(FIG / "fig_confidence.png", bbox_inches="tight", dpi=200)
print(op); conf[(conf.model == "transformer")].round(3)""")
code("""cal = json.loads((R / "metrics/calibration.json").read_text(encoding="utf-8"))
fig, ax = plt.subplots(figsize=(3.4, 3.0)); ax.plot([0, 1], [0, 1], ":", color="#999")
for m, c in [("traditional_ml", MCOL["traditional_ml"]), ("transformer", MCOL["transformer"])]:
    b = pd.DataFrame(cal[m]["test"]["bins"]); ax.plot(b.mean_score, b.accuracy, "-o", color=c, ms=4, lw=2, label=f"{MODELS[m]} (ECE {cal[m]['test']['ece']:.3f})")
ax.set_xlabel("mean tuple score"); ax.set_ylabel("share correct"); ax.set_title("Reliability diagram (test)"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig_calibration.png", bbox_inches="tight", dpi=200)""")
md("## 7. Business impact of NLP errors")
code("""bi = pd.read_csv(R / "business_impact.csv"); bi.round(3)""")
code("""rk = pd.read_csv(R / "business_ranking_transformer.csv"); top = rk[(rk.gold_priority > 0) | (rk.pred_priority > 0)].head(12)
fig, ax = plt.subplots(figsize=(6.6, 3.4)); y = np.arange(len(top))
ax.barh(y - 0.2, top.gold_priority, 0.38, color="#9c9c9c", label="gold annotations"); ax.barh(y + 0.2, top.pred_priority, 0.38, color="#257de0", label="Transformer predictions")
ax.set_yticks(y, [display_name(c) for c in top.category], fontsize=7.5); ax.invert_yaxis(); ax.set_xlabel("priority score = 100 × negative mentions / all mentions")
ax.legend(frameon=False, fontsize=7.5); ax.set_title("Top gold priorities vs. model-based priorities (test split)")
fig.tight_layout(); fig.savefig(FIG / "fig_business_ranking.png", bbox_inches="tight", dpi=200)
top.round(3)""")
code("""fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
QC = {"Frequent pain point": "#ec4647", "Less frequent issue to investigate": "#f47230", "Frequently mentioned strength": "#257de0", "Minor, mostly positive": "#00b894", "Low support": "#c4c4c4"}
preds = {"Gold annotations": gold_predictions(D["test"]), "Transformer predictions": load_predictions(R / "predictions/transformer_test.jsonl", D["test"])}
for ax, (name, p) in zip(axes, preds.items()):
    q = quadrants(aggregate(p, level="entity"), min_support=5); q = q[q.mentions > 0]
    for qq, g in q.groupby("quadrant"): ax.scatter(g["share"], g["negative_rate"], s=g["mentions"] * 1.2 + 10, color=QC[qq], label=qq, edgecolor="white", lw=0.8)
    for _, r in q[q.mentions >= 15].iterrows(): ax.annotate(r["name"], (r["share"], r["negative_rate"]), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    ax.axvline(q.attrs["x_split"], ls=":", color="#999"); ax.axhline(q.attrs["y_split"], ls=":", color="#999"); ax.set_xscale("log")
    ax.set_xlabel("share of aspect mentions (log)"); ax.set_title(name)
axes[0].set_ylabel("negative rate"); h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), markerscale=0.5)
fig.suptitle("Strategic Priority Matrix by business group (test split; quadrant lines are descriptive heuristics)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig_priority_matrix.png", bbox_inches="tight", dpi=200)""")
md("## 8. Efficiency (CPU)")
code("""pd.DataFrame([json.loads((R / f"metrics/{m}_efficiency.json").read_text(encoding="utf-8")) for m in MODELS if (R / f"metrics/{m}_efficiency.json").exists()])""")
md("""## 9. Sensitivity: test sentences that also appear in training (supplementary)

The official test split stays the primary benchmark. Here the saved predictions are only re-scored without the
test sentences whose exact text occurs in the training split (`experiments/duplicate_sensitivity.py`).""")
code("""ds = json.loads((R / "metrics/duplicate_sensitivity.json").read_text(encoding="utf-8"))
print(f"{ds['n_overlapping_test_sentences']} of {ds['n_test_sentences']} test sentences also occur in train:", ds["overlapping_sentence_ids"])
pd.read_csv(R / "duplicate_sensitivity.csv")""")
md("## 10. Experiment log (completed and incomplete runs)")
code("""pd.read_csv(R / "experiment_log.csv")""")
md("""## 11. Second domain: restaurants

Restaurant-ACOS, same code and same Transformer settings (no new tuning), up to 12 epochs with early stopping.
Produced by `experiments/run_analysis.py --domain restaurant` and `experiments/cross_domain.py`.""")
code("""RR = R / "restaurant"; pd.read_csv(RR / "model_comparison.csv")""")
code("""rs = json.loads((RR / "metrics/significance.json").read_text(encoding="utf-8"))
pd.DataFrame([{"metric": v, "comparison": k, **r} for v, res in rs["bootstrap"].items() for k, r in res.items() if " - " in k]).round(4)""")
code("""pd.DataFrame(rs["seeds"]["table"]).round(4)""")
md("Transfer without retraining. The category labels differ between domains, so only category-free metrics are shown.")
code("""pd.read_csv(R / "cross_domain.csv")""")
nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "analysis.ipynb")
print("written")
