"""Create leakage-free train/val/test CSV splits (grouped by physical leaf)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from plantdx.data import build_index, group_split, save_splits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw/color")
    ap.add_argument("--leaf-map", default="data/leaf-map.json")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    leaf_map = json.loads(Path(args.leaf_map).read_text()) if Path(args.leaf_map).exists() else {}
    if not leaf_map:
        print("WARNING: leaf-map.json not found, splitting per image (may leak same-leaf photos)")
    records = build_index(args.data_dir, leaf_map)
    mapped = sum("|file:" not in r.group for r in records)
    splits = group_split(records, args.val, args.test, args.seed)
    classes = save_splits(splits, args.out)
    print(f"{len(records)} images, {len(classes)} classes, {mapped} ({mapped / len(records):.0%}) with a known leaf id")
    for name, recs in splits.items():
        print(f"  {name:5s} {len(recs):5d} images, smallest class {min(Counter(r.label for r in recs).values())}")
    groups = {n: {r.group for r in recs} for n, recs in splits.items()}
    assert (
        not (groups["train"] & groups["test"])
        and not (groups["train"] & groups["val"])
        and not (groups["val"] & groups["test"])
    )
    print("OK: no leaf appears in more than one split")


if __name__ == "__main__":
    main()
