"""Tests of text normalisation, decoding rules, input handling and an end-to-end smoke run."""

import numpy as np
import pytest

from models.utils import triples_of
from src.evaluation import end_to_end_report
from src.inference import (
    CandidateScores,
    SentenceScores,
    decode_candidates,
    load_model,
    normalise_text,
    sentiment_from_probs,
    split_sentences,
    text_to_sentences,
)
from src.preprocessing import Sentence

LABELS = ["BATTERY#GENERAL|negative", "BATTERY#GENERAL|positive", "LAPTOP#GENERAL|positive"]


def test_normalise_like_acos():
    assert normalise_text("I don't like it!") == ["i", "don", "'", "t", "like", "it", "!"]
    assert normalise_text("$170, 4-5 stars") == ["$", "170", ",", "4", "-", "5", "stars"]


def test_sentence_splitting_and_empty_input():
    assert split_sentences("Great screen. Bad battery!  Ok?") == ["Great screen.", "Bad battery!", "Ok?"]
    assert text_to_sentences("   ") == []
    assert text_to_sentences("!!!")[0].tokens == ["!", "!", "!"]


def test_decoding_rules():
    s = Sentence("s", "the battery", ["the", "battery"])
    sc = [
        SentenceScores(
            s,
            [
                CandidateScores((1, 2), 0.8, np.array([0.3, 0.2, 0.1])),
                CandidateScores((-1, -1), 1.0, np.array([0.1, 0.1, 0.7])),
            ],
        )
    ]
    preds = decode_candidates(sc, LABELS, "m", tau_explicit=0.5, tau_implicit=0.5)[0]
    trip = {p.triple(): p for p in preds}
    # explicit candidate always keeps its top-1 label, even below tau_explicit
    assert (1, 2, "BATTERY#GENERAL", "negative") in trip
    assert trip[(1, 2, "BATTERY#GENERAL", "negative")].score == pytest.approx(0.3 * 0.8)
    assert (-1, -1, "LAPTOP#GENERAL", "positive") in trip
    assert len(preds) == 2
    no_imp = decode_candidates(sc, LABELS, "m", 0.5, 0.5, use_implicit=False)[0]
    assert all(not p.implicit for p in no_imp)
    nothing = decode_candidates(sc, LABELS, "m", 0.5, 0.9)[0]
    assert all(not p.implicit for p in nothing)


def test_sentiment_from_probs():
    assert sentiment_from_probs(np.array([0.2, 0.1, 0.6]), LABELS) == ("positive", 0.6)


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "does_not_exist")


def test_end_to_end_smoke(tmp_path):
    """Tiny model: train -> save -> reload -> analyse free text -> evaluate (no download)."""
    from src.training import train_transformer
    from tests.helpers import tiny_encoder, tiny_train_config, toy_data

    enc = tiny_encoder(tmp_path / "enc")
    data = toy_data()
    train_transformer(tiny_train_config(), data, tmp_path / "ckpt", encoder=enc)
    model = load_model(tmp_path / "ckpt")
    sents, preds, ms, truncated = model.analyse_text("The battery life is great. The screen is not bright!")
    assert len(sents) == 2 and len(preds) == 2 and ms >= 0 and truncated == [False, False]
    sents, preds, ms, truncated = model.analyse_text("")
    assert sents == [] and preds == []
    long_text = " ".join(["word"] * 300)
    _, _, _, truncated = model.analyse_text(long_text)
    assert truncated == [True]  # flagged so the UI can warn the user
    rep = end_to_end_report([s.triples for s in data["dev"]], triples_of(model.predict(data["dev"])))
    assert 0.0 <= rep["acs_f1"] <= 1.0
