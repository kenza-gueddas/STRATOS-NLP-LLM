"""Training loop of the STRATOS Transformer (multi-task BIO + candidate classification).

Protocol (no test data is touched here):

1. Fit on the official training split, with gold explicit spans and one
   implicit candidate per sentence as classifier inputs (an implicit candidate
   whose label vector is all-zero is a negative example).
2. After each epoch, score the validation split, tune the two decoding
   thresholds on it, and keep the weights with the best tuned validation ACS F1
   (early stopping with ``patience``). Metrics at the default 0.5 / 0.5
   thresholds are logged too.
3. Select the decoding thresholds on validation scores, save the checkpoint
   (fp16 weights, encoder config, tokenizer, labels, thresholds) and reload it
   to verify that saving / loading is lossless enough to reproduce the metrics.
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from models.advanced import ABSATokenizer, TransformerABSA, count_parameters, multitask_loss, score_sentences
from models.utils import set_seed, triples_of
from src.evaluation import end_to_end_report
from src.inference import decode_candidates, tune_thresholds
from src.platform_utils import peak_memory_mb
from src.preprocessing import Sentence, bio_tags, candidate_labels, explicit_spans, label_space


def build_examples(sentences: Sequence[Sentence], label_index: Dict[str, int]) -> List[dict]:
    """Training examples: words, BIO tags, candidates (gold spans + implicit) and label ids."""
    examples = []
    for s in sentences:
        gold = candidate_labels(s)
        cands = [c for c in gold if c[0] >= 0] + [(-1, -1)]
        labels = [[label_index[x] for x in gold.get(c, []) if x in label_index] for c in cands]
        examples.append(
            {
                "tokens": s.tokens,
                "bio": bio_tags(len(s.tokens), explicit_spans(s.triples)),
                "cands": cands,
                "labels": labels,
            }
        )
    return examples


def positive_weights(examples: Sequence[dict], n_labels: int, power: float, max_weight: float) -> torch.Tensor:
    """Per-label BCE positive weights ``min((N_neg / N_pos) ** power, max_weight)``."""
    pos = np.zeros(n_labels)
    n = 0
    for ex in examples:
        for labs in ex["labels"]:
            n += 1
            pos[labs] += 1
    w = np.where(pos > 0, ((n - pos) / np.maximum(pos, 1)) ** power, 1.0)
    return torch.tensor(np.clip(w, 1.0, max_weight), dtype=torch.float)


def length_grouped_batches(examples: Sequence[dict], batch_size: int, rng: random.Random) -> List[List[int]]:
    """Shuffle, sort inside mega-batches by length, then shuffle batches (less padding on CPU)."""
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    mega = batch_size * 50
    batches = []
    for i in range(0, len(idx), mega):
        chunk = sorted(idx[i : i + mega], key=lambda j: len(examples[j]["tokens"]))
        batches += [chunk[k : k + batch_size] for k in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


def evaluate_split(
    model: TransformerABSA,
    tok: ABSATokenizer,
    sentences: Sequence[Sentence],
    labels: List[str],
    tau_e: float = 0.5,
    tau_i: float = 0.5,
) -> Tuple[Dict[str, float], list]:
    """Decode a split and compute the end-to-end metrics."""
    scores = score_sentences(model, tok, sentences)
    preds = decode_candidates(scores, labels, "transformer", tau_e, tau_i)
    return end_to_end_report([s.triples for s in sentences], triples_of(preds)), scores


def train_transformer(
    cfg: dict, data: Dict[str, List[Sentence]], out_dir: str | Path, encoder: Optional[str] = None
) -> dict:
    """Train one configuration and save it to ``out_dir``. Returns a summary dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    torch.set_num_threads(cfg.get("num_threads", torch.get_num_threads()))
    encoder = encoder or cfg["encoder"]
    labels = label_space(data["train"])
    label_index = {lab: i for i, lab in enumerate(labels)}
    train_ex = build_examples(data["train"], label_index)

    tok = ABSATokenizer(encoder, cfg["max_length"])
    model = TransformerABSA(
        len(labels),
        encoder_name_or_path=encoder,
        conditioning=cfg["conditioning"],
        freeze_encoder=cfg["freeze_encoder"],
        dropout=cfg["dropout"],
    )
    cw = cfg["class_weighting"]
    pos_weight = positive_weights(train_ex, len(labels), cw["power"], cw["max_weight"]) if cw["enabled"] else None

    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    groups = [{"params": head_params, "lr": cfg["head_lr"]}]
    if enc_params:
        groups.append({"params": enc_params, "lr": cfg["lr"]})
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    steps_per_epoch = math.ceil(len(train_ex) / cfg["batch_size"])
    total = steps_per_epoch * cfg["epochs"]
    warm = int(cfg["warmup_ratio"] * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else max(0.0, (total - s) / max(total - warm, 1))
    )

    rng = random.Random(cfg["seed"])
    log, best, best_state, bad_epochs = [], -1.0, None, 0
    t_start = time.time()
    max_steps = cfg.get("max_steps")  # smoke tests only
    step = 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t_ep, losses = time.time(), []
        for b_idx in length_grouped_batches(train_ex, cfg["batch_size"], rng):
            exs = [train_ex[i] for i in b_idx]
            batch = tok.encode(
                [e["tokens"] for e in exs],
                [e["bio"] for e in exs],
                [e["cands"] for e in exs],
                [e["labels"] for e in exs],
                len(labels),
            )
            out = model(batch)
            loss = multitask_loss(out, batch, pos_weight, cfg["cls_loss_weight"])
            loss["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append([loss["loss"].item(), loss["bio_loss"].item(), loss["cls_loss"].item()])
            step += 1
            if max_steps and step >= max_steps:
                break
        dev_rep, dev_scores = evaluate_split(model, tok, data["dev"], labels)
        # model selection uses the validation F1 *after* threshold tuning (validation data only)
        th_ep, _ = tune_thresholds(
            dev_scores,
            [s.triples for s in data["dev"]],
            labels,
            cfg["threshold_grid"]["explicit"],
            cfg["threshold_grid"]["implicit"],
        )
        tuned_rep = end_to_end_report(
            [s.triples for s in data["dev"]],
            triples_of(
                decode_candidates(dev_scores, labels, "transformer", th_ep["tau_explicit"], th_ep["tau_implicit"])
            ),
        )
        mean_losses = np.mean(losses, axis=0)
        entry = {
            "epoch": epoch,
            "train_loss": float(mean_losses[0]),
            "bio_loss": float(mean_losses[1]),
            "cls_loss": float(mean_losses[2]),
            "dev_acs_f1": dev_rep["acs_f1"],
            "dev_aspect_f1": dev_rep["aspect_f1"],
            "dev_aspect_sentiment_f1": dev_rep["aspect_sentiment_f1"],
            "dev_implicit_category_f1": dev_rep["implicit_category_f1"],
            "dev_acs_f1_tuned": tuned_rep["acs_f1"],
            "dev_aspect_sentiment_f1_tuned": tuned_rep["aspect_sentiment_f1"],
            "dev_implicit_category_f1_tuned": tuned_rep["implicit_category_f1"],
            **{f"epoch_{k}": v for k, v in th_ep.items()},
            "epoch_seconds": time.time() - t_ep,
        }
        log.append(entry)
        print(json.dumps(entry), flush=True)
        if tuned_rep[cfg["select_metric"]] > best:
            best, bad_epochs = tuned_rep[cfg["select_metric"]], 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print(f"Early stopping after epoch {epoch}", flush=True)
                break
        if max_steps and step >= max_steps:
            break
    train_seconds = time.time() - t_start
    model.load_state_dict(best_state)
    best_epoch = max(log, key=lambda e: e["dev_" + cfg["select_metric"] + "_tuned"])["epoch"]

    # Threshold selection on validation scores only.
    _, dev_scores = evaluate_split(model, tok, data["dev"], labels)
    thresholds, grid = tune_thresholds(
        dev_scores,
        [s.triples for s in data["dev"]],
        labels,
        cfg["threshold_grid"]["explicit"],
        cfg["threshold_grid"]["implicit"],
    )

    # Save: fp16 weights + encoder config + tokenizer + metadata.
    state16 = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save(state16, out_dir / "model.pt")
    model.encoder.config.save_pretrained(out_dir / "encoder")
    tok.tok.save_pretrained(out_dir / "encoder")
    meta = {
        "model_name": cfg["model_name"],
        "labels": labels,
        "max_length": cfg["max_length"],
        "conditioning": cfg["conditioning"],
        "thresholds": thresholds,
        "config": cfg,
        "encoder_source": encoder,
        "best_epoch": best_epoch,
        "train_seconds": train_seconds,
        "peak_rss_mb": peak_memory_mb(),
        "parameters": count_parameters(model),
        "torch": torch.__version__,
    }
    (out_dir / "stratos_meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "train_log.json").write_text(json.dumps({"epochs": log, "threshold_grid": grid}, indent=2))
    return {
        "best_dev": best,
        "best_epoch": best_epoch,
        "thresholds": thresholds,
        "train_seconds": train_seconds,
        "log": log,
        "out_dir": str(out_dir),
    }
