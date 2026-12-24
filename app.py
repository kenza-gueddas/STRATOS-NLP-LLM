"""STRATOS — AI-Powered Decision Intelligence (Streamlit dashboard).

Run:  streamlit run app.py
Environment variables:
    STRATOS_CHECKPOINT   laptop model used by the Review Analyzer (default: checkpoints/transformer)
    STRATOS_CHECKPOINT_RESTAURANT   restaurant model (default: checkpoints/restaurant/transformer)
    STRATOS_DATA_DIR     directory with the ACOS TSV files (default: data/raw)
    STRATOS_HIDE_TEXT    "1" to never display dataset sentences (used by the online demo)

Every number displayed is read from saved experimental artefacts (``results/``)
or computed live from saved predictions and gold annotations. Nothing is hardcoded.
"""

from __future__ import annotations

import gc
import html
import json
import os
import threading
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from models.utils import display_name, gold_predictions, load_predictions
from src.analytics import aggregate, compare_rankings, evidence, insight_text, quadrants, rank_priorities
from src.domains import domain_config
from src.preprocessing import load_dataset
from src.reliability import calibration, filter_by_score, threshold_table

ROOT = Path(__file__).resolve().parent
DOMAIN_NAMES = {"laptop": "Laptops", "restaurant": "Restaurants"}
CHECKPOINT_ENV = {"laptop": "STRATOS_CHECKPOINT", "restaurant": "STRATOS_CHECKPOINT_RESTAURANT"}
MODELS = {
    "transformer": "Transformer (RoBERTa)",
    "traditional_ml": "Traditional ML (CRF + LogReg)",
    "rule_based": "Rule-based",
}
SENT_COLORS = {"negative": "#ec4647", "neutral": "#9c9c9c", "positive": "#257de0"}
QUAD_COLORS = {
    "Frequent pain point": "#ec4647",
    "Less frequent issue to investigate": "#f47230",
    "Frequently mentioned strength": "#257de0",
    "Minor, mostly positive": "#00b894",
    "Low support": "#c4c4c4",
}
MAX_CHARS = 5000
HIDE_TEXT = os.environ.get("STRATOS_HIDE_TEXT") == "1"

st.set_page_config(page_title="STRATOS — Decision Intelligence", page_icon="◆", layout="wide")
st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; max-width: 1300px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.stratos-brand {font-weight: 700; font-size: 1.35rem; letter-spacing: 0.08em;}
.stratos-sub {color: #6b7280; font-size: 0.82rem; margin-top: -0.3rem;}
.badge {display:inline-block; padding: 0.1rem 0.5rem; border-radius: 0.4rem; font-size: 0.75rem;
        background: #eef2f7; color: #374151; margin-right: 0.3rem;}
.review-text {font-size: 1.05rem; line-height: 2.0;}
.review-text mark {padding: 0.1rem 0.25rem; border-radius: 0.3rem; color: #111;}
.note {color:#6b7280; font-size:0.82rem;}
</style>""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        "<div class='stratos-brand'>◆ STRATOS</div><div class='stratos-sub'>AI-Powered Decision Intelligence</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    DOMAIN = st.radio("Reviews", list(DOMAIN_NAMES), format_func=DOMAIN_NAMES.get, horizontal=True, key="domain")

# Everything below depends on the selected domain (the script is re-run on each interaction).
GCFG = domain_config(DOMAIN)
DATASET = GCFG["data"]["folder"]
RESULTS = ROOT / GCFG["paths"]["results"]
CHECKPOINT = Path(os.environ.get(CHECKPOINT_ENV[DOMAIN], ROOT / GCFG["paths"]["checkpoints"] / "transformer"))
DATA_DIR = Path(os.environ.get("STRATOS_DATA_DIR", ROOT / GCFG["data"]["raw_dir"]))


# ------------------------------------------------------------------ loaders
# The cached functions take the domain or a full path as argument: it is part of the cache key.
@st.cache_data(show_spinner=False)
def _load_data(data_dir: str, domain: str) -> Optional[Dict[str, list]]:
    try:
        return load_dataset(data_dir, domain_config(domain)["data"]["files"])
    except FileNotFoundError:
        return None


def load_data() -> Optional[Dict[str, list]]:
    """Gold annotations of every split, or None if the dataset is missing."""
    return _load_data(str(DATA_DIR), DOMAIN)


@st.cache_data(show_spinner=False)
def _load_preds(path: str, data_dir: str, domain: str, split: str):
    data = _load_data(data_dir, domain)
    if data is None or not Path(path).exists():
        return None
    return load_predictions(path, data[split])


def load_preds(model: str, split: str = "test"):
    """Saved predictions of a model (or None)."""
    return _load_preds(str(RESULTS / "predictions" / f"{model}_{split}.jsonl"), str(DATA_DIR), DOMAIN, split)


@st.cache_data(show_spinner=False)
def _read_json(path: str):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def read_json(rel: str):
    return _read_json(str(RESULTS / rel))


@st.cache_data(show_spinner=False)
def _read_csv(path: str) -> Optional[pd.DataFrame]:
    return pd.read_csv(path) if Path(path).exists() else None


def read_csv(rel: str) -> Optional[pd.DataFrame]:
    return _read_csv(str(RESULTS / rel))


@st.cache_resource(show_spinner=False)
def _model_slot() -> dict:
    """Holds the only model kept in memory (shared by all sessions)."""
    return {"lock": threading.Lock(), "path": None, "model": None}


def load_predictor(checkpoint: str):
    """The Transformer predictor used for live analysis (CPU). The previous one is freed first."""
    from src.inference import load_model

    slot = _model_slot()
    with slot["lock"]:
        if slot["path"] != checkpoint:
            slot["path"] = slot["model"] = None
            gc.collect()
            with st.spinner("Loading model checkpoint…"):
                slot["model"] = load_model(checkpoint)
            slot["path"] = checkpoint
        return slot["model"]


def missing(what: str, how: str) -> None:
    st.info(f"**{what} not available yet.** {how}")


def source_badges(view: str, split: str = "test") -> None:
    st.markdown(
        f"<span class='badge'>Data: {DATASET} · {split} split</span>"
        f"<span class='badge'>View: {html.escape(view)}</span>",
        unsafe_allow_html=True,
    )


def choose_view(key: str, default_model: str = "transformer"):
    """Gold-annotation vs model-prediction selector; returns (label, per-sentence predictions)."""
    data = load_data()
    options = ["Gold annotations"] + [f"Predictions — {MODELS[m]}" for m in MODELS if load_preds(m) is not None]
    idx = (
        options.index(f"Predictions — {MODELS[default_model]}")
        if f"Predictions — {MODELS[default_model]}" in options
        else 0
    )
    label = st.selectbox(
        "Data view",
        options,
        index=idx,
        key=key,
        help="Gold = human annotations (reference). Predictions = model output on the same held-out sentences.",
    )
    if label == "Gold annotations":
        return label, gold_predictions(data["test"])
    model = next(m for m in MODELS if label.endswith(MODELS[m]))
    return label, load_preds(model)


# ------------------------------------------------------------------ pages
def page_overview() -> None:
    st.header("Executive Overview")
    data = load_data()
    if data is None:
        return missing("Dataset", "Run `python data/scripts/download_data.py`.")
    view, preds = choose_view("ov_view")
    source_badges(view)
    df = aggregate(preds)
    n_sent = len(data["test"])
    total = int(df["mentions"].sum())
    pos, neu, neg = (int(df[k].sum()) for k in ("positive", "neutral", "negative"))
    c = st.columns(5)
    c[0].metric("Analysed sentences", f"{n_sent:,}")
    c[1].metric("Aspect mentions", f"{total:,}")
    c[2].metric("Positive", f"{pos / total:.0%}" if total else "–")
    c[3].metric("Negative", f"{neg / total:.0%}" if total else "–")
    c[4].metric("Implicit mentions", f"{sum(p.implicit for sp in preds for p in sp):,}")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Sentiment distribution")
        dist = pd.DataFrame({"sentiment": ["positive", "neutral", "negative"], "mentions": [pos, neu, neg]})
        fig = px.bar(
            dist,
            x="mentions",
            y="sentiment",
            orientation="h",
            color="sentiment",
            color_discrete_map=SENT_COLORS,
            text="mentions",
        )
        fig.update_layout(
            showlegend=False,
            height=220,
            margin=dict(l=0, r=10, t=10, b=0),
            yaxis_title=None,
            xaxis_title="aspect mentions",
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        min_sup = GCFG["analytics"]["min_support"]
        sup = df[df["mentions"] >= min_sup]
        st.subheader("Main strengths and weaknesses")
        st.caption(
            f"Categories with ≥ {min_sup} mentions. Weakness = highest priority score; "
            "strength = most positive mentions."
        )
        s1, s2 = st.columns(2)
        s1.markdown("**Weaknesses**")
        for _, r in sup.sort_values("priority", ascending=False).head(4).iterrows():
            s1.markdown(f"- {r['name']} — {int(r['negative'])} neg. / {int(r['mentions'])} ({r['negative_rate']:.0%})")
        s2.markdown("**Strengths**")
        for _, r in sup.sort_values(["positive", "positive_rate"], ascending=False).head(4).iterrows():
            s2.markdown(f"- {r['name']} — {int(r['positive'])} pos. / {int(r['mentions'])} ({r['positive_rate']:.0%})")

    st.subheader("Sentiment by aspect category")
    level = st.radio("Granularity", ["Official category", "Business group (entity)"], horizontal=True, key="ov_lvl")
    agg = aggregate(preds, level="entity" if level.startswith("Business") else "category")
    top = agg.sort_values("mentions", ascending=False).head(15)
    long = top[["name", "positive", "neutral", "negative"]].melt(
        id_vars=["name"], var_name="sentiment", value_name="count"
    )
    fig = px.bar(
        long,
        y="name",
        x="count",
        color="sentiment",
        orientation="h",
        color_discrete_map=SENT_COLORS,
        category_orders={"name": list(top["name"]), "sentiment": ["positive", "neutral", "negative"]},
    )
    fig.update_layout(
        height=470,
        margin=dict(l=0, r=10, t=10, b=0),
        yaxis_title=None,
        xaxis_title="aspect mentions",
        legend=dict(orientation="h", y=1.05, x=0),
        bargap=0.25,
    )
    st.plotly_chart(fig, width="stretch")
    st.subheader("Most frequently mentioned issues")
    issues = agg[agg["negative"] > 0].sort_values("negative", ascending=False).head(8)
    st.dataframe(
        issues[["name", "negative", "mentions", "negative_rate", "priority"]]
        .rename(
            columns={
                "name": "Category",
                "negative": "Negative mentions",
                "mentions": "All mentions",
                "negative_rate": "Negative rate",
                "priority": "Priority score",
            }
        )
        .style.format({"Negative rate": "{:.0%}", "Priority score": "{:.2f}"}),
        hide_index=True,
        width="stretch",
    )


EXAMPLES_BY_DOMAIN = {
    "laptop": {
        "Multiple aspects": "The keyboard is comfortable and the screen is bright, but the speakers are weak.",
        "Mixed sentiment": "Great battery life, but the trackpad stopped working after two weeks.",
        "Implicit aspect": "It is way too expensive for what you get.",
        "Negation": "The display is not bright enough and the fan is never quiet.",
        "Neutral": "I bought this laptop for my daughter to use at college.",
    },
    "restaurant": {
        "Multiple aspects": "The pasta was delicious and the terrace is lovely, but the wine list is short.",
        "Mixed sentiment": "Excellent desserts, but the waiter forgot our order twice.",
        "Implicit aspect": "We waited an hour before anyone came to see us.",
        "Negation": "The soup was not hot and the staff were never friendly.",
        "Neutral": "The pizza was okay, nothing more.",
    },
}
EXAMPLES = EXAMPLES_BY_DOMAIN[DOMAIN]


def highlight(sentence, preds) -> str:
    """HTML of a sentence with predicted explicit spans highlighted (colour = sentiment)."""
    toks = list(sentence.tokens)
    marks: Dict[int, tuple] = {}
    for p in preds:
        if p.span is not None:
            marks.setdefault(p.span[0], (p.span[1], p.sentiment, p.category))
    out, i = [], 0
    while i < len(toks):
        if i in marks:
            end, senti, cat = marks[i]
            text = html.escape(" ".join(toks[i:end]))
            out.append(
                f"<mark style='background:{SENT_COLORS[senti]}33; border-bottom:2px solid {SENT_COLORS[senti]}' "
                f"title='{html.escape(cat)} · {senti}'>{text}</mark>"
            )
            i = end
        else:
            out.append(html.escape(toks[i]))
            i += 1
    return " ".join(out)


def page_analyzer() -> None:
    st.header("Review Analyzer")
    st.caption(
        "Live CPU inference with the frozen STRATOS Transformer. The model was trained and evaluated on "
        f"**{DOMAIN} reviews ({DATASET})**; outputs on other domains are not evaluated."
    )
    if not (CHECKPOINT / "stratos_meta.json").exists():
        return missing(
            "Model checkpoint",
            f"Expected at `{CHECKPOINT}`. Train it (`python train.py --domain {DOMAIN} --config "
            f"configs/{'' if DOMAIN == 'laptop' else DOMAIN + '/'}transformer.yaml`) "
            "or mount it with Docker.",
        )
    try:
        model = load_predictor(str(CHECKPOINT))
    except Exception as exc:  # corrupted / incompatible checkpoint
        st.error(f"The checkpoint could not be loaded: {exc}")
        return
    cols = st.columns(len(EXAMPLES))
    for col, (name, text) in zip(cols, EXAMPLES.items()):
        if col.button(name, width="stretch"):
            st.session_state["review"] = text
    text = st.text_area(
        "Product review", key="review", height=120, placeholder=f"Paste one or several sentences of a {DOMAIN} review…"
    )
    if not st.button("Analyse", type="primary"):
        if not text:
            st.markdown(
                "<p class='note'>Choose an example or type a review, then press <b>Analyse</b>.</p>",
                unsafe_allow_html=True,
            )
            return
    if not text or not text.strip():
        st.warning("Please enter a review (the input is empty).")
        return
    if len(text) > MAX_CHARS:
        st.warning(f"Input is {len(text):,} characters; only the first {MAX_CHARS:,} are analysed.")
        text = text[:MAX_CHARS]
    sents, preds, ms, truncated = model.analyse_text(text)
    if not sents:
        st.warning("No analysable words were found in the input.")
        return
    if any(truncated):
        st.warning("Some sentences exceed the model's maximum length; words beyond the limit are not analysed.")
    m = st.columns(4)
    m[0].metric("Sentences", len(sents))
    m[1].metric("Aspect opinions", sum(len(p) for p in preds))
    m[2].metric("Inference time", f"{ms:.0f} ms")
    m[3].metric("Model size", f"{model.size_mb:.0f} MB")
    st.markdown(
        "<p class='note'>Sentence splitting: on <code>. ! ?</code> followed by a space, and on new lines. "
        "Text is lower-cased and punctuation separated, as in the training data.</p>",
        unsafe_allow_html=True,
    )
    rows = []
    for s, ps in zip(sents, preds):
        st.markdown(f"<div class='review-text'>{highlight(s, ps)}</div>", unsafe_allow_html=True)
        for p in sorted(ps, key=lambda x: -(x.score or 0)):
            rows.append(
                {
                    "Sentence": s.sid.split("-")[-1],
                    "Aspect": p.aspect or "— implicit —",
                    "Type": "implicit" if p.implicit else "explicit",
                    "Category": display_name(p.category),
                    "Official label": p.category,
                    "Sentiment": p.sentiment,
                    "Score": p.score,
                }
            )
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(
            df.style.format({"Score": "{:.2f}"}).map(
                lambda v: f"color: {SENT_COLORS.get(v, 'inherit')}; font-weight:600" if v in SENT_COLORS else "",
                subset=["Sentiment"],
            ),
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("No aspect-level opinion detected above the decision thresholds.")
    st.caption(
        f"Score = span confidence × label probability (implicit: label probability). Raw model scores, "
        f"not calibrated probabilities — see AI Reliability. Thresholds frozen on validation: "
        f"explicit {model.tau_explicit}, implicit {model.tau_implicit}."
    )


def page_decision() -> None:
    st.header("Decision Intelligence")
    data = load_data()
    if data is None:
        return missing("Dataset", "Run `python data/scripts/download_data.py`.")
    c1, c2, c3 = st.columns([2, 1.2, 1])
    with c1:
        view, preds = choose_view("di_view")
    with c2:
        level = st.radio("Granularity", ["Official category", "Business group"], horizontal=True, key="di_lvl")
    lvl = "entity" if level == "Business group" else "category"
    with c3:
        min_sup = st.slider(
            "Minimum support",
            1,
            30,
            GCFG["analytics"]["min_support"],
            help="Categories with fewer mentions are flagged as low support and not ranked.",
        )
    source_badges(view)
    agg = quadrants(aggregate(preds, level=lvl), min_support=min_sup)
    st.subheader("Strategic Priority Matrix")
    plot = agg[agg["mentions"] > 0].copy()
    sup = plot[plot["mentions"] >= min_sup]
    to_label = set(sup.nlargest(8, "priority")["category"]) | set(sup.nlargest(3, "mentions")["category"])
    plot["label"] = plot.apply(lambda r: r["name"] if r["category"] in to_label else "", axis=1)
    fig = px.scatter(
        plot,
        x="share",
        y="negative_rate",
        size="mentions",
        color="quadrant",
        log_x=True,
        color_discrete_map=QUAD_COLORS,
        hover_name="name",
        size_max=38,
        text="label",
        category_orders={"quadrant": list(QUAD_COLORS)},
        hover_data={
            "mentions": True,
            "positive": True,
            "neutral": True,
            "negative": True,
            "priority": ":.2f",
            "share": ":.1%",
            "negative_rate": ":.0%",
            "quadrant": False,
            "label": False,
        },
    )
    fig.add_vline(x=agg.attrs["x_split"], line_dash="dot", line_color="#9ca3af")
    fig.add_hline(y=agg.attrs["y_split"], line_dash="dot", line_color="#9ca3af")
    fig.update_traces(textposition="top center", textfont_size=10, marker=dict(line=dict(width=1, color="white")))
    fig.update_layout(
        height=540,
        xaxis_tickformat=".1%",
        yaxis_tickformat=".0%",
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Share of all aspect mentions (log scale)",
        yaxis_title="Negative sentiment rate",
        legend=dict(orientation="h", y=-0.15, title=None),
    )
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        f"<p class='note'>Dotted lines are descriptive heuristics, not validated business thresholds: "
        f"x = mean share of supported categories ({agg.attrs['x_split']:.1%}), y = overall negative rate "
        f"({agg.attrs['y_split']:.0%}). Labels: 8 highest priorities and 3 most mentioned categories. "
        "Frequencies describe this review sample, not the market.</p>",
        unsafe_allow_html=True,
    )

    st.subheader("Ranked improvement opportunities")
    ranked = rank_priorities(agg, min_support=min_sup)
    for _, r in ranked.head(3).iterrows():
        st.markdown(f"**{int(r['rank'])}. {r['name']}** — {insight_text(agg, r['category'])}")
    show = ranked[
        [
            "rank",
            "name",
            "category",
            "mentions",
            "positive",
            "neutral",
            "negative",
            "share",
            "negative_rate",
            "priority",
            "sentences",
        ]
    ]
    st.dataframe(
        show.style.format({"share": "{:.1%}", "negative_rate": "{:.0%}", "priority": "{:.2f}"}),
        hide_index=True,
        width="stretch",
        height=300,
    )
    st.download_button(
        "Download analysis table (CSV)",
        show.to_csv(index=False).encode(),
        file_name=f"stratos_priorities_{lvl}.csv",
        mime="text/csv",
    )
    st.caption(
        "Priority score = 100 × negative mentions of the category / all aspect mentions. It measures the "
        "contribution to negative feedback in the sample — not financial impact, causality or ROI."
    )

    st.subheader("Evidence drill-down")
    if ranked.empty:
        st.info("No category reaches the minimum support.")
        return
    cat = st.selectbox(
        "Category", list(ranked["category"]), format_func=lambda c: ranked.set_index("category").loc[c, "name"]
    )
    senti = st.radio("Sentiment", ["negative", "neutral", "positive", "all"], horizontal=True)
    ev = evidence(preds, cat, level=lvl, sentiment=None if senti == "all" else senti)
    left, right = st.columns([1, 2.2])
    with left:
        r = agg.set_index("category").loc[cat]
        d = pd.DataFrame(
            {"sentiment": ["positive", "neutral", "negative"], "mentions": [r["positive"], r["neutral"], r["negative"]]}
        )
        fig = px.pie(
            d, names="sentiment", values="mentions", hole=0.6, color="sentiment", color_discrete_map=SENT_COLORS
        )
        fig.update_layout(height=260, margin=dict(l=0, r=0, t=0, b=0), showlegend=True)
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown(
            f"**{len(ev)} supporting statements** — sentence id, detected aspect (or *implicit*), label and score."
        )
        sent_by_id = {s.sid: s for s in data["test"]}
        for _, e in ev.head(12).iterrows():
            s = sent_by_id[e["sentence_id"]]
            p_list = [
                p
                for p in (preds[data["test"].index(s)])
                if p.category == e["category"]
                and p.sentiment == e["sentiment"]
                and (p.aspect or "(implicit)") == e["aspect"]
            ]
            shown = html.escape(e["aspect"]) if HIDE_TEXT else highlight(s, p_list)
            score = "N/A" if e["score"] is None or pd.isna(e["score"]) else f"{e['score']:.2f}"
            st.markdown(
                f"<div class='review-text' style='font-size:0.95rem;line-height:1.7'>"
                f"<span class='badge'>{e['sentence_id']}</span>{shown}"
                f" <span class='note'>→ {e['category']} · {e['sentiment']} · score {score}"
                f"{' · implicit aspect (no span)' if e['aspect'] == '(implicit)' else ''}</span></div>",
                unsafe_allow_html=True,
            )
        if HIDE_TEXT:
            st.caption("Online demo: dataset sentences are hidden (no licence to republish them).")
        else:
            st.caption("Highlighting shows the extracted span; it is not an explanation of the model's reasoning.")


def page_reliability() -> None:
    st.header("AI Reliability")
    data = load_data()
    conf = read_csv("confidence_analysis.csv")
    preds = load_preds("transformer")
    if data is None or preds is None:
        return missing("Transformer test predictions", "Run `python evaluate.py --models transformer --split test`.")
    op = read_json("metrics/operational_threshold.json")
    st.caption(
        f"All metrics on this page are measured on the **labelled {DATASET} test split**. "
        "They do not describe predictions on arbitrary user inputs, which have no labels."
    )
    default = float(op["threshold"]) if op else 0.0
    tau = st.slider("Confidence threshold on tuple score", 0.0, 0.95, default, 0.05)
    gold = [s.triples for s in data["test"]]
    live = threshold_table(gold, preds, [0.0, tau]).set_index("threshold")
    row, base = live.loc[tau], live.loc[0.0]
    c = st.columns(5)
    c[0].metric(
        "Retained predictions", f"{int(row['retained']):,}", f"-{int(row['excluded'])} excluded", delta_color="off"
    )
    c[1].metric("Retention rate", f"{row['retention_rate']:.0%}")
    c[2].metric("Precision (retained)", f"{row['precision']:.3f}", f"{row['precision'] - base['precision']:+.3f}")
    c[3].metric("Recall (all gold)", f"{row['recall']:.3f}", f"{row['recall'] - base['recall']:+.3f}")
    c[4].metric("F1", f"{row['f1']:.3f}", f"{row['f1'] - base['f1']:+.3f}")
    if op:
        st.markdown(
            f"<p class='note'>Recommended operational threshold <b>{op['threshold']}</b> was frozen on the "
            f"validation split ({html.escape(op['rule'])}).</p>",
            unsafe_allow_html=True,
        )
    left, right = st.columns(2)
    with left:
        st.subheader("Precision, recall and retention vs. threshold")
        if conf is None:
            missing("Confidence analysis", "Run `python experiments/run_analysis.py`.")
        else:
            split = st.radio("Split", ["test", "dev"], horizontal=True, key="rel_split")
            d = conf[(conf["model"] == "transformer") & (conf["split"] == split)]
            fig = go.Figure()
            for col, color, dash in [
                ("precision", "#257de0", None),
                ("recall", "#f47230", None),
                ("f1", "#00b894", None),
                ("retention_rate", "#6b7280", "dot"),
            ]:
                fig.add_scatter(
                    x=d["threshold"],
                    y=d[col],
                    name=col.replace("_", " "),
                    mode="lines+markers",
                    line=dict(color=color, width=2, dash=dash),
                    marker=dict(size=6),
                )
            fig.add_vline(x=tau, line_color="#111", line_width=1)
            fig.update_layout(
                height=340,
                margin=dict(l=0, r=0, t=10, b=0),
                xaxis_title="tuple score threshold",
                yaxis_range=[0, 1.02],
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Calibration (reliability diagram)")
        cal = calibration(gold, preds, n_bins=10)
        if cal["bins"]:
            b = pd.DataFrame(cal["bins"])
            fig = go.Figure()
            fig.add_scatter(
                x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="#9ca3af"), name="perfect calibration"
            )
            fig.add_scatter(
                x=b["mean_score"],
                y=b["accuracy"],
                mode="lines+markers",
                name="Transformer",
                line=dict(color="#257de0", width=2),
                marker=dict(size=np.clip(b["n"] / b["n"].max() * 22, 6, 22)),
                customdata=b[["n"]],
                hovertemplate="score %{x:.2f}<br>accuracy %{y:.2f}<br>n=%{customdata[0]}",
            )
            fig.update_layout(
                height=340,
                margin=dict(l=0, r=0, t=10, b=0),
                xaxis_title="mean tuple score in bin",
                yaxis_title="share of correct triples",
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig, width="stretch")
            st.caption(
                f"Expected Calibration Error = {cal['ece']:.3f} over {cal['n']:,} predicted triples. "
                "Scores are raw model outputs, not guaranteed probabilities of correctness."
            )

    st.subheader("Business impact of NLP errors: gold vs. model priority ranking")
    universe = sorted(
        {t[2] for s in data["train"] for t in s.triples} | {t[2] for s in data["test"] for t in s.triples}
    )
    g_agg = aggregate(gold_predictions(data["test"]), universe=universe)
    p_agg = aggregate(filter_by_score(preds, tau), universe=universe)
    cmp = compare_rankings(g_agg, p_agg, k=3, universe=universe)
    m = st.columns(3)
    m[0].metric(
        "Spearman ρ (all categories)", "undefined" if cmp["spearman_rho"] is None else f"{cmp['spearman_rho']:.3f}"
    )
    m[1].metric("Top-3 overlap", f"{cmp['top3_overlap']:.0%}")
    m[2].metric("Mean |Δ priority|", f"{cmp['mean_abs_diff']:.3f}")
    t = cmp["table"].copy()
    t = t[(t["gold_priority"] > 0) | (t["pred_priority"] > 0)].head(15)
    t["name"] = t["category"].map(display_name)
    fig = go.Figure()
    fig.add_bar(y=t["name"], x=t["gold_priority"], name="gold annotations", orientation="h", marker_color="#9c9c9c")
    fig.add_bar(
        y=t["name"], x=t["pred_priority"], name="Transformer predictions", orientation="h", marker_color="#257de0"
    )
    fig.update_layout(
        barmode="group",
        height=480,
        yaxis=dict(autorange="reversed"),
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="priority score",
        legend=dict(orientation="h", y=1.05),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Gold-derived rankings are annotation-based reference rankings, not verified business decisions. "
        f"Top-3 gold: {', '.join(cmp['top3_gold'])} · Top-3 predicted: {', '.join(cmp['top3_pred'])}."
    )
    bi = read_csv("business_impact.csv")
    if bi is not None:
        with st.expander("Ranking agreement for every model and threshold (results/business_impact.csv)"):
            st.dataframe(bi, hide_index=True, width="stretch")


LAPTOP_CAPTION = (
    "The Transformer has the highest point estimate on most metrics, but not on implicit sentence detection "
    "(rule-based 0.637 vs 0.621). Its margins over CRF + LogReg on aspect-category-sentiment F1 (+0.020, "
    "95% CI [-0.010, 0.050]) and implicit-category F1 (+0.063, [-0.004, 0.129]) are not supported by the "
    "paired bootstrap below. A supplementary 10-epoch run (one seed, not loaded here) reaches ACS F1 0.401 "
    "with a supported margin over CRF + LogReg; see the report."
)


def page_research() -> None:
    st.header("Research Lab")
    comp = read_csv("model_comparison.csv")
    if comp is None:
        return missing("Model comparison", "Run the evaluation pipeline (README › Evaluation).")
    st.subheader("Model comparison (official test split)")
    st.dataframe(
        comp.rename(columns={"metric": "Metric", **MODELS}), hide_index=True, width="stretch", height=600
    )
    if DOMAIN == "restaurant":
        st.caption(
            "Same Transformer settings as for laptops (no new tuning), up to 12 epochs with early stopping. The "
            "scores are those of seed 13; the three seeds are listed below. Scores of the two domains are not "
            "directly comparable: restaurants have 12 categories, laptops 114."
        )
    else:
        st.caption(LAPTOP_CAPTION)
    cross = _read_csv(str(ROOT / "results" / "cross_domain.csv"))
    if cross is not None:
        st.subheader("Transfer between laptops and restaurants (no retraining)")
        st.dataframe(cross.drop(columns=["implicit_sentence_f1"]), hide_index=True, width="stretch")
        st.caption(
            "The categories of the two domains are different, so only category-free metrics are shown. "
            "Test split of the target domain, thresholds chosen on the source domain."
        )
    sig = read_json("metrics/significance.json")
    if sig:
        st.subheader("Uncertainty: 95% paired-bootstrap confidence intervals (test sentences)")
        rows = []
        for metric, res in sig["bootstrap"].items():
            for k, v in res.items():
                if " - " not in k:
                    rows.append(
                        {
                            "metric": metric,
                            "system": MODELS.get(k, k),
                            "f1": v["f1"],
                            "low": v["low"],
                            "high": v["high"],
                        }
                    )
        d = pd.DataFrame(rows)
        metric = st.selectbox("Metric", list(sig["bootstrap"]))
        dd = d[d["metric"] == metric]
        fig = go.Figure()
        fig.add_scatter(
            x=dd["f1"],
            y=dd["system"],
            mode="markers",
            marker=dict(size=10, color="#257de0"),
            error_x=dict(type="data", symmetric=False, array=dd["high"] - dd["f1"], arrayminus=dd["f1"] - dd["low"]),
        )
        fig.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=f"{metric} F1")
        st.plotly_chart(fig, width="stretch")
        diffs = [{"comparison": k, **v} for k, v in sig["bootstrap"][metric].items() if " - " in k]
        st.dataframe(
            pd.DataFrame(diffs).style.format(
                {"diff": "{:+.4f}", "low": "{:+.4f}", "high": "{:+.4f}", "p_not_better": "{:.4f}"}
            ),
            hide_index=True,
            width="stretch",
        )
        if "seeds" in sig:
            st.markdown(f"**Training randomness** — {sig['seeds']['description']}")
            st.dataframe(pd.DataFrame(sig["seeds"]["table"]), hide_index=True, width="stretch")
    abl = read_csv("ablation_results.csv")
    if abl is not None:
        st.subheader("Ablation studies")
        st.dataframe(abl, hide_index=True, width="stretch")
    st.subheader("Gold-aspect sentiment confusion matrices (test)")
    cols = st.columns(3)
    for col, m in zip(cols, MODELS):
        met = read_json(f"metrics/{m}_test.json")
        if met is None:
            continue
        cm = np.array(met["gold_aspect_sentiment"]["confusion_matrix"])
        labs = met["gold_aspect_sentiment"]["labels"]
        fig = px.imshow(
            cm,
            x=labs,
            y=labs,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="predicted", y="gold", color="count"),
        )
        fig.update_layout(
            height=300,
            margin=dict(l=0, r=0, t=30, b=0),
            coloraxis_showscale=False,
            title=dict(text=f"{MODELS[m]} · macro-F1 {met['gold_aspect_sentiment']['macro_f1']:.3f}", font_size=12),
        )
        col.plotly_chart(fig, width="stretch")
    # full table (with sentences) exists only locally; a fresh clone has the text-free public copy
    err = None if HIDE_TEXT else read_csv("error_analysis.csv")
    if err is None:
        err = read_csv("error_analysis_public.csv")
    if err is not None:
        st.subheader("Error taxonomy (test split)")
        counts = err.groupby(["model", "error_type"]).size().reset_index(name="errors")
        counts["model"] = counts["model"].map(lambda m: MODELS.get(m, m))
        fig = px.bar(
            counts,
            y="error_type",
            x="errors",
            color="model",
            barmode="group",
            orientation="h",
            color_discrete_sequence=["#257de0", "#f47230", "#00b894"],
        )
        fig.update_layout(
            height=420, margin=dict(l=0, r=0, t=10, b=0), yaxis_title=None, legend=dict(orientation="h", y=1.08)
        )
        st.plotly_chart(fig, width="stretch")
        st.markdown("**Representative failures**")
        f1, f2 = st.columns(2)
        etype = f1.selectbox("Error type", sorted(err["error_type"].unique()))
        model = f2.selectbox("Model", sorted(err["model"].unique()), format_func=lambda m: MODELS.get(m, m))
        sub = err[(err["error_type"] == etype) & (err["model"] == model)]
        st.dataframe(
            sub[
                [c for c in ["error_id", "sentence", "gold", "predicted", "secondary_tags", "explanation", "review"]
                 if c in sub.columns]
            ].head(30),
            hide_index=True,
            width="stretch",
        )
    hp = read_csv("hyperparameter_results.csv")
    if hp is not None:
        st.subheader("Hyper-parameter tuning (validation only)")
        fig = px.line(hp, x="epoch", y="dev_acs_f1_tau0.5", color="run", markers=True)
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="dev ACS F1 (τ = 0.5)")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(
            hp.groupby("run")
            .first()
            .reset_index()[
                [
                    "run",
                    "lr",
                    "kept_epoch",
                    "dev_acs_f1_tuned_thresholds",
                    "tau_explicit",
                    "tau_implicit",
                    "run_train_seconds",
                ]
            ],
            hide_index=True,
            width="stretch",
        )


PAGES = {
    "Executive Overview": page_overview,
    "Review Analyzer": page_analyzer,
    "Decision Intelligence": page_decision,
    "AI Reliability": page_reliability,
    "Research Lab": page_research,
}

with st.sidebar:
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.markdown(
        "<p class='note'>From unstructured customer feedback to evidence-based decisions.<br><br>"
        f"Aspect-based sentiment analysis on {DATASET} (Cai, Xia &amp; Yu, ACL 2021). "
        "Insights describe the analysed review sample and must be reviewed by a human before any decision.</p>",
        unsafe_allow_html=True,
    )

PAGES[page]()
