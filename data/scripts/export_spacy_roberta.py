"""Fallback when the Hugging Face Hub is unreachable: export the RoBERTa-base encoder shipped in spaCy's
``en_core_web_trf`` (3.8.0) pipeline to Hugging Face format, and verify the export numerically.

IMPORTANT: this encoder is RoBERTa-base *further fine-tuned by Explosion on OntoNotes 5* (tagging, parsing,
NER); it is not the vanilla ``roberta-base`` checkpoint. Use ``--encoder roberta-base`` whenever the Hub is
reachable. This script was used in the original sandbox, where only PyPI and GitHub were reachable.

Setup::

    pip install "spacy>=3.8,<3.9" "spacy-curated-transformers>=0.3,<0.4"
    pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_trf-3.8.0/en_core_web_trf-3.8.0-py3-none-any.whl
    python data/scripts/export_spacy_roberta.py --out pretrained/roberta-base-spacy

The check compares the last hidden states of the exported Hugging Face model with the curated-transformers
model on the same token ids (expected max |diff| ~ 1e-5) and the tokenisation of both tokenizers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    """Export, verify and save the encoder and its tokenizer."""
    import spacy
    import torch
    from curated_transformers.models.attention import AttentionMask
    from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    nlp = spacy.load("en_core_web_trf")
    trf = nlp.get_pipe("transformer").model
    enc = [n for n in trf.walk() if n.name == "pytorch"][0].shims[0]._model.eval()
    bpe = [n for n in trf.walk() if n.name == "byte_bpe_encoder"][0].attrs["byte_bpe_processor"]

    # 1. tokenizer: byte-level BPE vocabulary and merges
    vocab = bpe.vocab() if callable(bpe.vocab) else bpe.vocab
    merges = bpe.merges() if callable(bpe.merges) else bpe.merges
    (out / "vocab.json").write_text(json.dumps(vocab))
    with open(out / "merges.txt", "w") as f:
        f.write("#version: 0.2\n")
        f.writelines(f"{a} {b}\n" for a, b in merges)

    # 2. weights: curated-transformers -> Hugging Face key mapping (fused QKV is split in q, k, v order)
    cfg = RobertaConfig(vocab_size=50265, hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
                        intermediate_size=3072, max_position_embeddings=514, type_vocab_size=1,
                        layer_norm_eps=1e-5, pad_token_id=1, bos_token_id=0, eos_token_id=2)
    hf = RobertaModel(cfg, add_pooling_layer=False).eval()
    sd, p, new = enc.state_dict(), "curated_encoder.", {}
    emb = {"word_embeddings": "word_embeddings", "token_type_embeddings": "token_type_embeddings",
           "position_embeddings": "position_embeddings", "LayerNorm": "layer_norm"}
    for hf_name, cu_name in emb.items():
        for suffix in ("weight", "bias"):
            key = f"{p}embeddings.inner.{cu_name}.{suffix}"
            if key in sd:
                new[f"embeddings.{hf_name}.{suffix}"] = sd[key]
    for i in range(cfg.num_hidden_layers):
        q, h = f"{p}layers.{i}.", f"encoder.layer.{i}."
        wq, wk, wv = sd[q + "mha.input.weight"].chunk(3, 0)
        bq, bk, bv = sd[q + "mha.input.bias"].chunk(3, 0)
        for name, w, b in (("query", wq, bq), ("key", wk, bk), ("value", wv, bv)):
            new[h + f"attention.self.{name}.weight"], new[h + f"attention.self.{name}.bias"] = w, b
        pairs = {"attention.output.dense": "mha.output", "attention.output.LayerNorm": "attn_output_layernorm",
                 "intermediate.dense": "ffn.intermediate", "output.dense": "ffn.output",
                 "output.LayerNorm": "ffn_output_layernorm"}
        for hf_name, cu_name in pairs.items():
            for suffix in ("weight", "bias"):
                new[h + f"{hf_name}.{suffix}"] = sd[q + f"{cu_name}.{suffix}"]
    missing, unexpected = hf.load_state_dict(new, strict=False)
    assert not missing and not unexpected, (missing, unexpected)

    # 3. verification
    tok = RobertaTokenizerFast(vocab_file=str(out / "vocab.json"), merges_file=str(out / "merges.txt"),
                               add_prefix_space=True)
    texts = ["the battery life is not great but the screen is gorgeous .",
             "the vendor asked $ 90 just to inspect it and then added the repair cost on top ."]
    for t in texts:
        assert tok(t)["input_ids"] == [0] + list(bpe.encode_as_ids(" " + t)) + [2], "tokenisation differs"
    ids = torch.tensor([tok(texts[0])["input_ids"]])
    with torch.no_grad():
        diff = (hf(ids).last_hidden_state - enc(ids, AttentionMask(ids != 1)).all_outputs[-1]).abs().max()
    print(f"max |hidden-state difference| = {diff.item():.2e}")
    assert diff < 1e-4
    hf.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"Saved Hugging Face encoder to {out}")


if __name__ == "__main__":
    main()
