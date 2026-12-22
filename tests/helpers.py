"""Test fixtures: a tiny randomly initialised RoBERTa and a toy ACOS dataset (no download)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from src.preprocessing import Sentence, parse_line

TOY_LINES = [
    "the battery life is great .\t1,3 BATTERY#OPERATION_PERFORMANCE 2 4,5",
    "the screen is not bright but the keyboard is nice .\t1,2 DISPLAY#QUALITY 0 3,5\t7,8 KEYBOARD#GENERAL 2 9,10",
    "very happy with it .\t-1,-1 LAPTOP#GENERAL 2 0,2",
    "it was too expensive .\t-1,-1 LAPTOP#PRICE 0 2,4",
    "the price is ok .\t1,2 LAPTOP#PRICE 1 3,4",
    "slow and the screen is dim .\t-1,-1 LAPTOP#OPERATION_PERFORMANCE 0 0,1\t3,4 DISPLAY#QUALITY 0 5,6",
]


def toy_data() -> Dict[str, List[Sentence]]:
    """Train / dev splits built from the toy lines."""
    sents = [parse_line(line, f"toy-{i}") for i, line in enumerate(TOY_LINES)]
    return {"train": sents, "dev": sents[:3]}


def tiny_encoder(path: Path) -> str:
    """Create and save a tiny random RoBERTa + byte-level BPE tokenizer; return its directory."""
    from tokenizers import ByteLevelBPETokenizer
    from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast

    path.mkdir(parents=True, exist_ok=True)
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(
        [line.split("\t")[0] for line in TOY_LINES] * 5,
        vocab_size=300,
        min_frequency=1,
        special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"],
    )
    bpe.save_model(str(path))
    tok = RobertaTokenizerFast(
        vocab_file=str(path / "vocab.json"), merges_file=str(path / "merges.txt"), add_prefix_space=True
    )
    tok.save_pretrained(str(path))
    cfg = RobertaConfig(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=130,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        type_vocab_size=1,
    )
    RobertaModel(cfg, add_pooling_layer=False).save_pretrained(str(path))
    return str(path)


def tiny_train_config() -> dict:
    """A fast configuration for unit / smoke tests."""
    return {
        "model_name": "tiny",
        "encoder": None,
        "max_length": 64,
        "batch_size": 3,
        "lr": 1e-3,
        "head_lr": 1e-3,
        "weight_decay": 0.0,
        "epochs": 2,
        "warmup_ratio": 0.0,
        "patience": 5,
        "grad_clip": 1.0,
        "dropout": 0.0,
        "cls_loss_weight": 1.0,
        "conditioning": True,
        "freeze_encoder": False,
        "class_weighting": {"enabled": True, "power": 0.5, "max_weight": 30},
        "select_metric": "acs_f1",
        "seed": 0,
        "num_threads": 1,
        "threshold_grid": {"explicit": [0.5], "implicit": [0.3, 0.5]},
    }
