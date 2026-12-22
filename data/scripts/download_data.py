"""Download the Laptop-ACOS files at a pinned revision of the official repository.

The raw data is *not* committed to this repository because the official ACOS
repository does not state an explicit licence (see ``docs/data_card.md``).

Usage::

    python data/scripts/download_data.py            # uses configs/config.yaml
    python data/scripts/download_data.py --force    # re-download
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW_URL = "https://raw.githubusercontent.com/NUSTM/ACOS/{rev}/data/Laptop-ACOS/{name}"


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    """Download each split and check its number of lines against the config."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    for split, name in cfg["data"]["files"].items():
        dest = raw_dir / name
        if not dest.exists() or args.force:
            url = RAW_URL.format(rev=cfg["data"]["revision"], name=name)
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, dest)
        n = sum(1 for line in dest.read_text(encoding="utf-8").splitlines() if line.strip())
        expected = cfg["data"]["expected_sizes"][split]
        status = "OK" if n == expected else "MISMATCH"
        ok &= n == expected
        print(f"{split:5s} {name:28s} {n:5d} lines (expected {expected}) {status} sha256={sha256(dest)[:16]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
