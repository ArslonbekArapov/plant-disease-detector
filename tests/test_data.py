from collections import Counter

import pytest
from PIL import Image

from plantdx.data import (
    PlantDataset,
    Record,
    build_index,
    build_transforms,
    group_split,
    leaf_key,
    load_split,
    save_splits,
)


@pytest.mark.parametrize(
    "name,key",
    [
        ("ef35-uuid___FREC_Scab 3202.JPG", "frec_scab 3202"),
        ("abc___RS_GLSp 3810 copy.jpg", "rs_glsp 3810"),
        ("abc___UF.GRC_YLCV_Lab 01234_flipLR.JPG", "uf.grc_ylcv_lab 01234"),
        ("plain 12.png", "plain 12"),
    ],
)
def test_leaf_key(name, key):
    assert leaf_key(name) == key


def _records(n_classes=3, leaves=40, photos=3):
    return [
        Record(f"c{c}/l{leaf}_{p}.jpg", f"c{c}", f"c{c}|{leaf}")
        for c in range(n_classes)
        for leaf in range(leaves)
        for p in range(photos)
    ]


def test_group_split_has_no_leakage_and_is_stratified():
    splits = group_split(_records(), val_frac=0.15, test_frac=0.15, seed=1)
    groups = {k: {r.group for r in v} for k, v in splits.items()}
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]
    assert sum(len(v) for v in splits.values()) == 3 * 40 * 3
    for name in ("val", "test"):
        counts = Counter(r.label for r in splits[name])
        assert set(counts) == {"c0", "c1", "c2"}
        assert all(15 <= n <= 24 for n in counts.values())  # ~15% of 120 per class


def test_group_split_is_deterministic():
    a = group_split(_records(), seed=7)
    b = group_split(_records(), seed=7)
    assert [r.path for r in a["test"]] == [r.path for r in b["test"]]


def test_group_split_rejects_bad_fractions():
    with pytest.raises(ValueError):
        group_split(_records(), val_frac=0.6, test_frac=0.5)


def test_index_dataset_and_splits_roundtrip(tmp_path):
    root = tmp_path / "color"
    for cls in ("A___x", "B___healthy"):
        (root / cls).mkdir(parents=True)
        for i in range(4):
            Image.new("RGB", (64, 64), (i * 40, 100, 50)).save(root / cls / f"u{i}___IMG {i}.JPG")
    (root / "A___x" / "notes.txt").write_text("ignore me")
    leaf_map = {"img 0": ["A___x:::1.0"], "img 1": ["A___x:::1.0"]}
    records = build_index(root, leaf_map)
    assert len(records) == 8
    assert records[0].group == records[1].group == "A___x|A___x:::1.0"

    classes = save_splits({"train": records[:6], "val": records[6:7], "test": records[7:]}, tmp_path / "splits")
    assert classes == ["A___x", "B___healthy"]
    loaded = load_split(tmp_path / "splits", "train")
    ds = PlantDataset(loaded, root, classes, build_transforms(32, train=True))
    x, y = ds[0]
    assert tuple(x.shape) == (3, 32, 32) and y == 0


def test_build_index_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_index(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        build_index(tmp_path / "empty")
