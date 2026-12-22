"""Tests of the Transformer: sub-word alignment, forward pass, loss, ablation switches, checkpoints."""

import pytest
import torch

from models.advanced import IGNORE_INDEX, ABSATokenizer, TransformerABSA, multitask_loss, score_sentences
from tests.helpers import tiny_encoder, tiny_train_config, toy_data


@pytest.fixture(scope="module")
def enc_dir(tmp_path_factory):
    return tiny_encoder(tmp_path_factory.mktemp("tiny"))


def _batch(tok, sents, n_labels=4):
    return tok.encode(
        [s.tokens for s in sents],
        [["O"] * len(s.tokens) for s in sents],
        [[(1, 3), (-1, -1)] for _ in sents],
        [[[0], [1, 2]] for _ in sents],
        n_labels,
    )


def test_subword_alignment(enc_dir):
    tok = ABSATokenizer(enc_dir, 64)
    words = ["the", "keyboard", "is", "nice"]
    b = tok.encode([words], [["O", "B", "O", "O"]], [[(1, 2)]], [[[0]]], 2)
    wids = b.word_ids[0]
    labelled = [t for t in range(len(wids)) if b.bio_labels[0, t] != IGNORE_INDEX]
    # exactly one label per word, on its first sub-token; specials and padding ignored
    assert [wids[t] for t in labelled] == [0, 1, 2, 3]
    assert b.bio_labels[0, labelled[1]].item() == 1  # "B"
    # the candidate mask covers *all* sub-tokens of "keyboard" and nothing else
    covered = {wids[t] for t in range(len(wids)) if b.cand_mask[0, t] == 1}
    assert covered == {1}
    assert sum(1 for w in wids if w == 1) == int(b.cand_mask[0].sum())
    assert b.truncated == [False]


def test_forward_and_loss_backward(enc_dir):
    tok = ABSATokenizer(enc_dir, 64)
    sents = toy_data()["train"][:2]
    model = TransformerABSA(4, encoder_name_or_path=enc_dir)
    b = _batch(tok, sents)
    out = model(b)
    assert out["bio_logits"].shape == (*b.input_ids.shape, 3)
    assert out["cand_logits"].shape == (4, 4)  # 2 sentences x 2 candidates
    loss = multitask_loss(out, b, pos_weight=torch.ones(4) * 2)
    assert torch.isfinite(loss["loss"])
    loss["loss"].backward()
    assert model.encoder.embeddings.word_embeddings.weight.grad is not None
    assert model.implicit_vector.grad is not None


def test_ablation_switches(enc_dir):
    tok = ABSATokenizer(enc_dir, 64)
    sents = toy_data()["train"][:1]
    b = tok.encode([sents[0].tokens], None, [[(1, 3), (0, 1), (-1, -1)]])
    m = TransformerABSA(4, encoder_name_or_path=enc_dir, conditioning=False).eval()
    logits = m(b)["cand_logits"]
    # without conditioning, two different explicit spans of the same sentence get identical scores
    assert torch.allclose(logits[0], logits[1])
    frozen = TransformerABSA(4, encoder_name_or_path=enc_dir, freeze_encoder=True)
    assert not any(p.requires_grad for p in frozen.encoder.parameters())


def test_training_checkpoint_roundtrip(enc_dir, tmp_path):
    from src.inference import TransformerPredictor, load_model
    from src.training import train_transformer

    data = toy_data()
    cfg = tiny_train_config()
    summary = train_transformer(cfg, data, tmp_path / "ckpt", encoder=enc_dir)
    assert summary["best_epoch"] in (1, 2)
    pred = load_model(tmp_path / "ckpt")
    assert isinstance(pred, TransformerPredictor)
    out = pred.predict(data["dev"])
    assert len(out) == len(data["dev"])
    # reloaded scores match a fresh pass of the same reloaded weights (deterministic, eval mode)
    s1 = pred.score(data["dev"])
    s2 = score_sentences(pred.model, pred.tokenizer, data["dev"])
    for a, b in zip(s1, s2):
        for ca, cb in zip(a.candidates, b.candidates):
            assert ca.span == cb.span and abs(ca.probs - cb.probs).max() < 1e-6
    assert pred.size_mb > 0
