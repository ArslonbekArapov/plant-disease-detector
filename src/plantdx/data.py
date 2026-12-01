"""Dataset indexing, leakage-free splitting, and PyTorch datasets.

PlantVillage often contains several photos of the *same physical leaf*.
If those photos land in both train and test, the test score is inflated.
We therefore split by **leaf group** (using PlantVillage's ``leaf-map.json``),
so every photo of one leaf stays in exactly one split.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

_SUFFIX_RE = re.compile(
    r"(_final_masked|_new30degfliplr|_180deg|_90deg|_270deg|_fliplr|_fliptb|_change_\d+| copy)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Record:
    path: str  # path relative to the data directory
    label: str
    group: str  # all images of one physical leaf share a group id


def leaf_key(filename: str) -> str:
    """Turn a PlantVillage file name into the key used by ``leaf-map.json``.

    ``"<uuid>___RS_Erly.B 7557.JPG"`` -> ``"rs_erly.b 7557"``
    """
    stem = filename.rsplit(".", 1)[0]
    if "___" in stem:
        stem = stem.split("___", 1)[1]
    stem = _SUFFIX_RE.sub("", stem)
    return stem.lower()


def build_index(data_dir: str | Path, leaf_map: dict[str, list[str]] | None = None) -> list[Record]:
    """Scan ``data_dir/<class>/<image>`` and attach a leaf group to each image.

    Images that are not in the leaf map get their own unique group, which is
    the safe default (it can never cause leakage between two different images
    we *know* are the same leaf, and unknown images are treated as distinct).
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    leaf_map = leaf_map or {}
    records: list[Record] = []
    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        for img in sorted(class_dir.iterdir()):
            if img.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            key = leaf_key(img.name)
            label = class_dir.name
            # Camera file names are not globally unique, so one key can map to
            # leaves of several classes. Prefer the entry for this class and
            # always scope the group by class.
            entries = leaf_map.get(key) or []
            match = next((e for e in entries if e.startswith(label + ":::")), entries[0] if entries else None)
            group = f"{label}|{match}" if match else f"{label}|file:{img.name}"
            records.append(Record(str(img.relative_to(data_dir)), label, group))
    if not records:
        raise ValueError(f"No images found under {data_dir}")
    return records


def group_split(
    records: list[Record], val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42
) -> dict[str, list[Record]]:
    """Stratified (per class) split where no leaf group crosses splits."""
    if not 0 < val_frac < 1 or not 0 < test_frac < 1 or val_frac + test_frac >= 1:
        raise ValueError("val_frac and test_frac must be in (0, 1) and sum to < 1")
    rng = random.Random(seed)
    by_class: dict[str, dict[str, list[Record]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_class[r.label][r.group].append(r)

    splits: dict[str, list[Record]] = {"train": [], "val": [], "test": []}
    for label in sorted(by_class):
        groups = sorted(by_class[label].items())
        rng.shuffle(groups)
        total = sum(len(v) for _, v in groups)
        targets = {"test": test_frac * total, "val": val_frac * total}
        counts = {"test": 0, "val": 0}
        for _, members in groups:
            # Fill test first, then val, then everything else goes to train.
            for name in ("test", "val"):
                if counts[name] < targets[name]:
                    splits[name].extend(members)
                    counts[name] += len(members)
                    break
            else:
                splits["train"].extend(members)
    return splits


def save_splits(splits: dict[str, list[Record]], out_dir: str | Path) -> list[str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, recs in splits.items():
        with open(out_dir / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "label", "group"])
            w.writerows((r.path, r.label, r.group) for r in recs)
    classes = sorted({r.label for recs in splits.values() for r in recs})
    (out_dir / "classes.json").write_text(json.dumps(classes, indent=2))
    return classes


def load_split(splits_dir: str | Path, name: str) -> list[Record]:
    path = Path(splits_dir) / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/make_splits.py first.")
    with open(path, newline="") as f:
        return [Record(row["path"], row["label"], row["group"]) for row in csv.DictReader(f)]


def load_classes(splits_dir: str | Path) -> list[str]:
    return json.loads((Path(splits_dir) / "classes.json").read_text())


def build_transforms(img_size: int = 224, train: bool = False) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(20),
                transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(img_size * 256 / 224)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class PlantDataset(Dataset):
    def __init__(self, records: list[Record], data_dir: str | Path, classes: list[str], transform=None):
        self.records = records
        self.data_dir = Path(data_dir)
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        with Image.open(self.data_dir / rec.path) as im:
            img = im.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.class_to_idx[rec.label]
