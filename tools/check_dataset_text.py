"""Fail if a shareable file quotes a Laptop-ACOS or Restaurant-ACOS sentence verbatim.

The ACOS licence is unresolved, so dataset text must not be committed (see docs/data_card.md).
The check compares every file (or, with ``--tracked-only``, every Git-tracked file) with the
sentences of the downloaded dataset that have at least ``--min-words`` words; short generic
sentences such as "great laptop ." are ignored. Binary files are skipped.

Run after ``python data/scripts/download_data.py``:
    python tools/check_dataset_text.py [--tracked-only] [--min-words 6]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.domains import DOMAINS, domain_config  # noqa: E402
from src.preprocessing import load_dataset  # noqa: E402

BINARY = {".png", ".jpg", ".pdf", ".pt", ".woff2", ".pyc", ".zip", ".gif", ".ico"}
#: local-only by design (git-ignored); see .gitignore
LOCAL_ONLY = {
    "results/error_analysis.csv",
    "results/error_review.json",
    "results/restaurant/error_analysis.csv",
}
SKIP_DIRS = ("data/raw/", "data/processed/", "checkpoints/", ".git/", "logs/", ".venv/", "venv/")


def candidate_files(tracked_only: bool):
    if tracked_only:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        names = [n for n in out.splitlines() if n]
    else:
        names = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()]
    for n in names:
        if n.startswith(SKIP_DIRS) or "__pycache__" in n or n in LOCAL_ONLY:
            continue
        if Path(n).suffix.lower() in BINARY:
            continue
        yield n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracked-only", action="store_true", help="scan only files tracked by Git")
    ap.add_argument("--min-words", type=int, default=6)
    args = ap.parse_args()
    try:
        cfgs = [domain_config(d) for d in DOMAINS]
        data = [load_dataset(ROOT / c["data"]["raw_dir"], c["data"]["files"]) for c in cfgs]
    except FileNotFoundError:
        print("Dataset not found: run python data/scripts/download_data.py first.")
        return 2
    sentences = {s.text for d in data for split in d.values() for s in split if len(s.tokens) >= args.min_words}
    leaks = []
    for name in candidate_files(args.tracked_only):
        text = (ROOT / name).read_text(encoding="utf-8", errors="ignore")
        hits = [s for s in sentences if s in text]
        if hits:
            leaks.append((name, len(hits)))
    for name, n in leaks:
        print(f"LEAK {name}: {n} dataset sentence(s)")
    print(f"{len(leaks)} file(s) quote dataset sentences" if leaks else "OK: no dataset sentence found")
    return 1 if leaks else 0


if __name__ == "__main__":
    sys.exit(main())
