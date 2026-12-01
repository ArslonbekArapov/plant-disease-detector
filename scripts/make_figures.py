"""Create README figures: training curves and a Grad-CAM gallery of test images."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from plantdx.data import load_split  # noqa: E402
from plantdx.predict import Predictor, pretty_label  # noqa: E402


def training_curves(history_path: Path, out: Path) -> None:
    hist = json.loads(history_path.read_text())
    ep = [h["epoch"] for h in hist]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key, ax, title in (("loss", axes[0], "Loss"), ("acc", axes[1], "Accuracy")):
        ax.plot(ep, [h[f"train_{key}"] for h in hist], "o-", label="train")
        ax.plot(ep, [h[f"val_{key}"] for h in hist], "s-", label="validation")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    switch = sum(h["stage"] == "head" for h in hist) + 0.5
    for ax in axes:
        ax.axvline(switch, color="gray", ls="--", lw=1)
        ax.text(switch, ax.get_ylim()[1], " unfreeze backbone", va="top", fontsize=8, color="gray")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def gallery(model: str, splits_dir: str, data_dir: str, out: Path, n: int = 6, seed: int = 3) -> None:
    pred = Predictor(model)
    recs = load_split(splits_dir, "test")
    rng = random.Random(seed)
    by_label = {}
    for r in rng.sample(recs, len(recs)):
        by_label.setdefault(r.label, r)
    picks = rng.sample(sorted(by_label.values(), key=lambda r: r.label), n)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 7))
    for i, rec in enumerate(picks):
        img = Image.open(Path(data_dir) / rec.path).convert("RGB")
        top = pred.predict(img, 1)[0]
        ok = top.label == rec.label
        axes[0, i].imshow(img)
        axes[0, i].set_title("True: " + "\n".join(pretty_label(rec.label)), fontsize=8)
        axes[1, i].imshow(pred.explain(img))
        axes[1, i].set_title(
            f"{'correct' if ok else 'WRONG'}: {top.plant}: {top.condition}\n{top.confidence:.0%}",
            fontsize=8,
            color="green" if ok else "red",
        )
        for ax in axes[:, i]:
            ax.axis("off")
    fig.suptitle("Held-out test images (top) and Grad-CAM with prediction (bottom)")
    fig.tight_layout(h_pad=2.5)
    fig.savefig(out, dpi=110, pil_kwargs={"quality": 85})
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best.pt")
    ap.add_argument("--history", default="models/history.json")
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--data-dir", default="data/raw/color")
    ap.add_argument("--out", default="docs/images")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    training_curves(Path(args.history), out / "training_curves.png")
    gallery(args.model, args.splits_dir, args.data_dir, out / "gradcam_gallery.jpg")


if __name__ == "__main__":
    main()
