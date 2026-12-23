"""Does a model trained on one domain work on the other one without retraining?

Every frozen system is applied to the official test split of both domains. The category labels of the two
domains are different (LAPTOP#PRICE does not exist for restaurants), so only the category-free metrics
are meaningful here: aspect extraction, aspect + sentiment, sentiment of gold aspects and implicit-sentence
detection. Thresholds stay those chosen on the *source* dev split; nothing is tuned on the target domain.

Outputs ``results/cross_domain.csv`` and ``results/metrics/cross_domain.json``.
Run: ``python experiments/cross_domain.py``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.utils import triples_of  # noqa: E402
from src.domains import DOMAINS, domain_config  # noqa: E402
from src.evaluation import (  # noqa: E402
    bootstrap_ci,
    end_to_end_report,
    gold_aspect_sentiment_items,
    per_sentence_counts,
    sentiment_classification_report,
)
from src.inference import load_model  # noqa: E402
from src.preprocessing import load_dataset  # noqa: E402

#: label -> checkpoint per source domain. The laptop Transformer exists in two versions; "same recipe" is the
#: one trained like the restaurant model (up to 12 epochs, early stopping), so it is the fair counterpart.
SYSTEMS = {
    "Rule-based": {"laptop": "rule_based", "restaurant": "rule_based"},
    "CRF + LogReg": {"laptop": "traditional_ml", "restaurant": "traditional_ml"},
    "Transformer": {"laptop": "long_es12", "restaurant": "transformer"},
    "Transformer (laptop 6-epoch reference)": {"laptop": "transformer"},
}


def main() -> None:
    cfgs = {d: domain_config(d) for d in DOMAINS}
    tests = {d: load_dataset(ROOT / c["data"]["raw_dir"], c["data"]["files"])["test"] for d, c in cfgs.items()}
    rows, triples = [], {}
    for system, sources in SYSTEMS.items():
        for source, name in sources.items():
            model = load_model(ROOT / cfgs[source]["paths"]["checkpoints"] / name)
            for target, sents in tests.items():
                pred = triples_of(model.predict(sents))
                triples[system, source, target] = pred
                rep = end_to_end_report([s.triples for s in sents], pred)
                items = gold_aspect_sentiment_items(sents)
                y = model.predict_gold_sentiment(sents, items)
                gold_sent = sentiment_classification_report([i[2] for i in items], y)
                rows.append(
                    {
                        "system": system,
                        "trained_on": source,
                        "tested_on": target,
                        "aspect_f1": round(rep["aspect_f1"], 4),
                        "aspect_sentiment_f1": round(rep["aspect_sentiment_f1"], 4),
                        "gold_aspect_sentiment_macro_f1": round(gold_sent["macro_f1"], 4),
                        "implicit_sentence_f1": round(rep["implicit_sentence_f1"], 4),
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "cross_domain.csv", index=False)
    print(df.to_string(index=False))

    boot = {}
    for system, sources in SYSTEMS.items():
        if len(sources) < 2:
            continue
        for target, sents in tests.items():
            other = next(d for d in DOMAINS if d != target)
            for view in ("aspect", "aspect_sentiment"):
                gold = [s.triples for s in sents]
                counts = {
                    "in_domain": per_sentence_counts(gold, triples[system, target, target], view),
                    "transferred": per_sentence_counts(gold, triples[system, other, target], view),
                }
                boot[f"{system} | test {target} | {view}"] = bootstrap_ci(counts, 2000, 2024)
    out = {"description": __doc__.split("\n\n")[0], "bootstrap": boot}
    (ROOT / "results" / "metrics" / "cross_domain.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
