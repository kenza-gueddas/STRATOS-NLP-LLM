"""Error-analysis identifiers and review attachment (regression test for the TRA- collision)."""

import pandas as pd
import pytest

from src.error_analysis import REVIEW_LABEL, apply_review, error_id_prefix


def test_prefixes_are_unique_per_model():
    prefixes = [error_id_prefix(m) for m in ["transformer", "traditional_ml", "rule_based"]]
    assert prefixes == ["TRF", "TML", "RUL"]
    assert len(set(prefixes)) == 3


def _errors():
    return pd.DataFrame(
        {
            "model": ["transformer", "traditional_ml", "rule_based"],
            "error_id": ["TRF-0001", "TML-0001", "RUL-0001"],
            "explanation": ["auto", "auto", "auto"],
            "review": ["automatic (hypothesis)"] * 3,
        }
    )


def test_review_uses_model_and_id():
    note = {"model": "transformer", "error_id": "TRF-0001", "status": "Confirmed", "explanation": "x"}
    out = apply_review(_errors(), [note])
    assert out.loc[0, "review"] == f"{REVIEW_LABEL}: Confirmed"
    assert out.loc[0, "explanation"] == "x"
    # other models never inherit the note
    assert (out.loc[1:, "review"] == "automatic (hypothesis)").all()
    assert (out.loc[1:, "explanation"] == "auto").all()


def test_review_with_wrong_model_is_rejected():
    note = {"model": "traditional_ml", "error_id": "TRF-0001", "status": "Confirmed", "explanation": "x"}
    with pytest.raises(KeyError):
        apply_review(_errors(), [note])


def test_review_label_is_not_called_manual():
    assert "manual" not in REVIEW_LABEL.lower()
    assert "pending" in REVIEW_LABEL.lower()
