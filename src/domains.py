"""Review domains supported by STRATOS (laptop = main study, restaurant = second domain).

Each domain has its own dataset files, checkpoints and results, so a run on one domain can never
overwrite or read the artefacts of the other one. The laptop paths are the original ones.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("laptop", "restaurant")


def domain_config(domain: str = "laptop", path: str | Path | None = None) -> dict:
    """Return the global configuration with the ``data`` and ``paths`` sections of ``domain``."""
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain {domain!r}, expected one of {DOMAINS}")
    cfg = yaml.safe_load(Path(path or ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    others = cfg.pop("domains", {})
    cfg["domain"] = domain
    if domain != "laptop":
        cfg = copy.deepcopy(cfg)
        cfg["data"].update(others[domain]["data"])
        cfg["paths"].update(others[domain]["paths"])
    return cfg
