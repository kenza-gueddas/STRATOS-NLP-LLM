import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))
md("""# STRATOS — Exploratory data analysis of Laptop-ACOS

Dataset: **Laptop-ACOS** (Cai, Xia & Yu, ACL 2021), official repository `NUSTM/ACOS`, pinned revision `45d179a`.
Every number below is computed from the raw files by `src/preprocessing.py`; nothing is typed by hand.

Conventions verified in Phase 1 (see `docs/data_card.md`): word-level spans, inclusive start / exclusive end,
`-1,-1` = implicit (aspect or opinion), sentiment `0/1/2 = negative/neutral/positive`.
The official test split is only *described* here (distributions); it is never modified or used for modelling choices.""")
code("""import os, sys, re
from pathlib import Path
# Dataset sentences are not printed by default: the ACOS licence is unresolved and executed notebooks are
# committed to Git. Run with STRATOS_SHOW_TEXT=1 to display them locally.
SHOW_TEXT = os.environ.get("STRATOS_SHOW_TEXT") == "1"
def txt(s): return s.text if SHOW_TEXT else f"<text hidden, {len(s.tokens)} words>"
from collections import Counter
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, yaml
from src.preprocessing import load_dataset, dataset_statistics, explicit_spans, candidate_labels, overlapping_span_pairs, SENTIMENTS
cfg = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
D = load_dataset(ROOT / cfg["data"]["raw_dir"], cfg["data"]["files"])
FIG = ROOT / "results/figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "font.size": 9, "axes.titlesize": 10})
SPLIT_COLORS = {"train": "#257de0", "dev": "#f47230", "test": "#00b894"}
SENT_COLORS = {"negative": "#ec4647", "neutral": "#9c9c9c", "positive": "#257de0"}""")
md("## 1. Sentences and annotations per split")
code("""stats = pd.DataFrame({k: dataset_statistics(v) for k, v in D.items()}).T
stats.loc["total"] = pd.Series(dataset_statistics([s for v in D.values() for s in v]))
stats[["sentences","quadruples","projected_triples","implicit_aspect_triples","implicit_aspect_rate","implicit_opinion_quads","implicit_opinion_rate","avg_tokens","max_tokens"]].round(3)""")
md("""*Projected triples* = quadruples projected onto (aspect span, category, sentiment) and de-duplicated:
quadruples that differ only in their opinion span collapse into one triple (see `docs/data_card.md`).""")
md("## 2. Sentiment class distribution")
code("""rows = []
for split, sents in D.items():
    c = Counter(t[3] for s in sents for t in s.triples); n = sum(c.values())
    for k in SENTIMENTS: rows.append({"split": split, "sentiment": k, "count": c[k], "share": c[k] / n})
sent_df = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(6, 2.8))
x = np.arange(3); w = 0.26
for i, split in enumerate(D):
    sub = sent_df[sent_df.split == split]
    bars = ax.bar(x + (i - 1) * w, sub["share"] * 100, w - 0.02, label=split, color=SPLIT_COLORS[split])
    for b, v in zip(bars, sub["share"]): ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{v:.0%}", ha="center", fontsize=7)
ax.set_xticks(x, SENTIMENTS); ax.set_ylabel("share of projected triples (%)")
ax.set_title("Sentiment distribution per split"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "eda_sentiment_distribution.png", bbox_inches="tight")
sent_df.pivot(index="sentiment", columns="split", values="count")""")
md("## 3. Aspect category distribution and long tail")
code("""cat_train = Counter(t[2] for s in D["train"] for t in s.triples)
top = cat_train.most_common(20)[::-1]
fig, ax = plt.subplots(figsize=(6.5, 4.6))
ax.barh([c for c, _ in top], [n for _, n in top], color="#257de0", height=0.7)
for i, (_, n) in enumerate(top): ax.text(n + 5, i, str(n), va="center", fontsize=7)
ax.set_xlabel("number of training triples"); ax.set_title(f"Top-20 of {len(cat_train)} aspect categories (training split)")
fig.tight_layout(); fig.savefig(FIG / "eda_top_categories.png", bbox_inches="tight")
ent = Counter(c.split("#")[0] for s in D["train"] for _, _, c, _ in s.triples)
pd.Series(ent).sort_values(ascending=False).to_frame("train triples").T""")
code("""labels = Counter(f"{c}|{p}" for s in D["train"] for _, _, c, p in s.triples)
counts = np.array(sorted(labels.values(), reverse=True))
fig, ax = plt.subplots(figsize=(6, 2.6))
ax.plot(np.arange(1, len(counts) + 1), counts, color="#257de0", lw=2)
ax.set_yscale("log"); ax.set_xlabel("CATEGORY|sentiment label rank"); ax.set_ylabel("training triples (log)")
ax.set_title("Long tail of the joint category-sentiment label space")
fig.tight_layout(); fig.savefig(FIG / "eda_label_long_tail.png", bbox_inches="tight")
print(f"{len(labels)} joint labels; {sum(counts < 5)} have < 5 training examples; {sum(counts == 1)} are singletons")
print(f"{len(cat_train)} categories; {sum(1 for v in cat_train.values() if v < 5)} with < 5 training triples")
print(f"Top-1 category LAPTOP#GENERAL covers {cat_train['LAPTOP#GENERAL'] / sum(cat_train.values()):.1%} of training triples")
for split in ("dev", "test"):
    c = Counter(t[2] for s in D[split] for t in s.triples)
    absent = {k: v for k, v in c.items() if k not in cat_train}
    print(f"{split}: categories absent from train -> {absent} ({sum(absent.values())} triples, unreachable for supervised models)")""")
md("## 4. Explicit vs implicit aspects and opinions")
code("""rows = []
for split, sents in D.items():
    c = Counter(("IA" if q.implicit_aspect else "EA") + "&" + ("IO" if q.implicit_opinion else "EO") for s in sents for q in s.quads)
    n = sum(c.values())
    rows.append({"split": split, **{k: c[k] / n for k in ["EA&EO", "EA&IO", "IA&EO", "IA&IO"]}})
quad_types = pd.DataFrame(rows).set_index("split")
print("Share of quadruples by explicit (E) / implicit (I) aspect (A) and opinion (O):")
display(quad_types.round(3))
imp_sent = {k: np.mean([any(t[0] < 0 for t in s.triples) for s in v]) for k, v in D.items()}
print("Share of sentences with at least one implicit aspect:", {k: round(v, 3) for k, v in imp_sent.items()})
imp_cat = Counter(t[2] for s in D["train"] for t in s.triples if t[0] < 0)
print("Most frequent implicit categories (train):", imp_cat.most_common(8))""")
md("""Implicit **aspects** (`IA`, no aspect term) and implicit **opinions** (`IO`, no opinion expression) are different phenomena:
e.g. *"it boots in 10 seconds"* has an explicit target but no explicit opinion word, whereas *"very happy with it"* has no lexicalised aspect.""")
md("## 5. Aspects per sentence, sentence length and multiple sentiments")
code("""fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
n_asp = [len(candidate_labels(s)) for s in D["train"]]
vc = pd.Series(n_asp).value_counts().sort_index()
axes[0].bar(vc.index.astype(str), vc.values, color="#257de0", width=0.7)
axes[0].set_xlabel("aspect candidates per sentence (explicit spans + implicit)"); axes[0].set_ylabel("training sentences")
axes[0].set_title("Aspects per sentence (train)")
for split in D:
    axes[1].hist([len(s.tokens) for s in D[split]], bins=range(0, 110, 4), histtype="step", lw=2, density=True, color=SPLIT_COLORS[split], label=split)
axes[1].set_xlabel("sentence length (words)"); axes[1].set_ylabel("density"); axes[1].set_title("Sentence length"); axes[1].legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "eda_aspects_and_length.png", bbox_inches="tight")
for split, sents in D.items():
    multi_asp = np.mean([len(candidate_labels(s)) > 1 for s in sents])
    multi_sent = np.mean([len({t[3] for t in s.triples}) > 1 for s in sents])
    print(f"{split:5s} sentences with >1 aspect candidate: {multi_asp:.1%} | with >1 polarity: {multi_sent:.1%} | median length {np.median([len(s.tokens) for s in sents]):.0f} words")""")
md("## 6. Duplicates, cross-split overlap and annotation consistency")
code("""texts = {k: Counter(s.text for s in v) for k, v in D.items()}
for k in D: print(f"{k}: {sum(n - 1 for n in texts[k].values() if n > 1)} duplicate sentence occurrences inside the split")
for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
    print(f"{a} ∩ {b}: {len(set(texts[a]) & set(texts[b]))} identical sentence strings")
# identical sentences annotated differently (within or across splits)
by_text = {}
for k, v in D.items():
    for s in v: by_text.setdefault(s.text, []).append((k, s.sid, tuple(sorted(s.triples))))
conflicts = {t: occ for t, occ in by_text.items() if len(occ) > 1 and len({o[2] for o in occ}) > 1}
print(f"Identical sentences with different annotations: {len(conflicts)}")
for t, occ in list(conflicts.items())[:4]:
    print(" -", (t[:90] if SHOW_TEXT else f"<text hidden, {len(t.split())} words>"), "|", [(o[1], o[2]) for o in occ])""")
code("""# Same surface term annotated with different categories / polarity ambiguity of opinion words (train)
term_cat = {}
for s in D["train"]:
    for a, b, c, _ in s.triples:
        if a >= 0: term_cat.setdefault(" ".join(s.tokens[a:b]), Counter())[c] += 1
amb = sorted(((t, c) for t, c in term_cat.items() if sum(c.values()) >= 10 and len(c) > 1), key=lambda x: -sum(x[1].values()))
print("Frequent aspect terms mapped to several categories (train):")
for t, c in amb[:8]: print(f"  {t!r:16s} {dict(c.most_common(4))}")
ov = [(s.sid, overlapping_span_pairs(explicit_spans(s.triples))) for v in D.values() for s in v]
print("Sentences with overlapping (nested) explicit spans:", [(sid, o) for sid, o in ov if o])
mixed = sum(1 for s in D["train"] for c, l in candidate_labels(s).items() if len({x.split("|")[1] for x in l}) > 1)
print("Training candidates carrying >1 polarity (e.g. 'screen' good colours, poor size):", mixed)""")
md("## 7. Representative examples")
code("""def show(s):
    out = []
    for a, b, c, p in s.triples:
        out.append(f"[{'IMPLICIT' if a < 0 else ' '.join(s.tokens[a:b])}] {c} -> {p}")
    print(f"{s.sid}: {txt(s)}\\n    " + "\\n    ".join(out))
tr = D["train"]
pick = {
 "multiple aspects, mixed polarity": next(s for s in tr if len({t[3] for t in s.triples}) > 1 and len(explicit_spans(s.triples)) >= 2 and len(s.tokens) < 25),
 "implicit aspect only": next(s for s in tr if all(t[0] < 0 for t in s.triples) and len(s.tokens) < 15),
 "negation": next(s for s in tr if re.search(r"\\bnot\\b|n ' t", s.text) and any(t[0] >= 0 for t in s.triples) and len(s.tokens) < 18),
 "neutral (explicit aspect)": next(s for s in tr if any(t[3] == "neutral" and t[0] >= 0 for t in s.triples) and len(s.tokens) < 18),
}
for k, s in pick.items(): print("##", k); show(s)""")
md("""## 8. Take-aways for modelling

The printed figures above drive the design (they are re-used in `docs/data_card.md` and the report):

* **Imbalance.** Neutral triples are a small minority, and the joint `CATEGORY|sentiment` label space has a long tail
  dominated by `LAPTOP#*` → class weighting is a planned component (Ablation 3) and macro-F1 is reported.
* **Implicit aspects are frequent** (about a fifth of triples) → a dedicated implicit candidate is needed (Ablation 2).
* **Multi-aspect / multi-polarity sentences** exist → candidate-level (aspect-conditioned) classification (Ablation 1).
* **Nested spans are almost absent** → BIO tagging is faithful (a deterministic tie-break covers the rare cases).
* A handful of dev/test categories never occur in training and are unreachable for supervised models — reported, not hidden.
* Sentences are short (no truncation needed with `max_length = 160` sub-tokens).
* Cross-split duplicates are very rare and are documented; the official benchmark is left unchanged.""")
nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "notebooks" / "exploration.ipynb"))
