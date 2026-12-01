"""Download a reproducible, class-balanced subset of PlantVillage (color images).

Source: https://github.com/spMohanty/PlantVillage-Dataset (CC BY-SA 3.0)
Needs `git` (only to list file names, no images are cloned) and internet access.

Example:
    python scripts/download_data.py --per-class 250 --out data
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import random
import subprocess
import tempfile
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"
RAW = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/"


def list_files() -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["git", "clone", "-q", "--filter=blob:none", "--no-checkout", "--depth", "1", REPO, tmp], check=True
        )
        out = subprocess.run(
            ["git", "-C", tmp, "ls-tree", "-r", "--name-only", "HEAD", "raw/color"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    return [line for line in out.splitlines() if line]


def fetch(url: str, dst: Path, retries: int = 3) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(retries):
        try:
            dst.write_bytes(urllib.request.urlopen(url, timeout=60).read())
            return True
        except OSError:
            continue
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=250, help="max images per class (0 = all ~54k)")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    by_class: dict[str, list[str]] = defaultdict(list)
    for path in list_files():
        by_class[path.split("/")[2]].append(path)
    rng = random.Random(args.seed)
    selected = []
    for cls in sorted(by_class):
        files = sorted(by_class[cls])
        rng.shuffle(files)
        selected += files if args.per_class <= 0 else files[: args.per_class]
    print(f"{len(by_class)} classes, downloading {len(selected)} images ...")

    out = Path(args.out)
    jobs = [(RAW + urllib.parse.quote(p), out / p) for p in selected]
    jobs.append((RAW + "leaf-map.json", out / "leaf-map.json"))
    with cf.ThreadPoolExecutor(args.workers) as ex:
        ok = list(ex.map(lambda j: fetch(*j), jobs))
    failed = ok.count(False)
    print(f"done: {len(ok) - failed} ok, {failed} failed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
