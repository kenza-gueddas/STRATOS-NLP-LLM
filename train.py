"""Train (or fit) a STRATOS model from a YAML configuration.

Examples::

    python train.py --config configs/rule_based.yaml
    python train.py --config configs/traditional_ml.yaml
    python train.py --config configs/transformer.yaml                       # downloads roberta-base
    python train.py --config configs/transformer.yaml --seed 42 --run-name transformer_seed42
    python train.py --config configs/ablations/no_conditioning.yaml
    python train.py --config configs/transformer.yaml --set lr=5e-5 --run-name hp_lr5e-5
    python train.py --config configs/transformer.yaml --smoke              # 10 steps, 1 epoch
    python train.py --domain restaurant --config configs/restaurant/transformer.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.domains import DOMAINS, domain_config
from src.preprocessing import load_dataset

ROOT = Path(__file__).resolve().parent


def load_config(path: str, overrides: list[str]) -> dict:
    """Read a YAML config, resolve ``base:`` inheritance and apply ``key=value`` overrides."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if "base" in cfg:
        base = load_config(str(ROOT / cfg.pop("base")), [])
        base.update(cfg)
        cfg = base
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        parsed = yaml.safe_load(value)
        if isinstance(parsed, str):  # YAML 1.1 reads "2e-5" as a string
            try:
                parsed = float(parsed)
            except ValueError:
                pass
        node[leaf] = parsed
    return cfg


def main() -> None:
    """Parse arguments and dispatch to the right trainer."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--domain", choices=DOMAINS, default="laptop")
    ap.add_argument("--run-name", default=None, help="checkpoint sub-directory (default: model_name)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--encoder", default=None, help="override the pretrained encoder id or local path")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline end to end")
    args = ap.parse_args()

    gcfg = domain_config(args.domain)
    cfg = load_config(args.config, args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg["domain"] = args.domain
    if args.smoke:
        cfg.update({"epochs": 1, "max_steps": 10, "patience": 1})
    run_name = args.run_name or cfg["model_name"] + ("_smoke" if args.smoke else "")
    out_dir = ROOT / gcfg["paths"]["checkpoints"] / run_name
    data = load_dataset(ROOT / gcfg["data"]["raw_dir"], {k: v for k, v in gcfg["data"]["files"].items() if k != "test"})

    if cfg["model_type"] == "transformer":
        from src.training import train_transformer

        summary = train_transformer(cfg, data, out_dir, encoder=args.encoder)
    elif cfg["model_type"] in ("rule_based", "traditional_ml"):
        from models.baseline import fit_baseline

        summary = fit_baseline(cfg, data, out_dir)
    else:
        raise ValueError(f"Unknown model_type {cfg['model_type']}")
    print(json.dumps({k: v for k, v in summary.items() if k != "log"}, indent=2, default=str))


if __name__ == "__main__":
    main()
