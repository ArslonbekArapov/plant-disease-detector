"""Evaluate a checkpoint on the held-out test split.

Writes reports/metrics.json, reports/classification_report.txt,
docs/images/confusion_matrix.png and measures CPU inference latency.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from .data import PlantDataset, build_transforms, load_split
from .model import load_checkpoint
from .predict import pretty_label


@torch.inference_mode()
def predict_all(model, loader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs, targets = [], []
    for x, y in loader:
        probs.append(model(x).softmax(1))
        targets.append(y)
    p = torch.cat(probs).numpy()
    return p, p.argmax(1), torch.cat(targets).numpy()


@torch.inference_mode()
def measure_latency(model, img_size: int, runs: int = 50) -> dict:
    x = torch.randn(1, 3, img_size, img_size)
    for _ in range(5):
        model(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "p50_ms": round(float(np.percentile(times, 50)), 1),
        "p95_ms": round(float(np.percentile(times, 95)), 1),
        "threads": torch.get_num_threads(),
    }


def confidence_gate(probs: np.ndarray, pred: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    """What happens if the app says "not sure" below `threshold` confidence?"""
    confident = probs.max(1) >= threshold
    wrong = pred != y
    return {
        "threshold": threshold,
        "flagged_fraction": round(float((~confident).mean()), 4),
        "accuracy_when_confident": round(float((~wrong[confident]).mean()), 4),
        "errors_flagged": int((wrong & ~confident).sum()),
        "errors_total": int(wrong.sum()),
    }


def plot_confusion(cm: np.ndarray, classes: list[str], path: Path) -> None:
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    names = [" / ".join(pretty_label(c)) for c in classes]
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Test-set confusion matrix (row-normalised)")
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(
                    j, i, cm[i, j], ha="center", va="center", fontsize=5, color="white" if norm[i, j] > 0.6 else "black"
                )
    fig.colorbar(im, fraction=0.03)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate(
    model_path: str,
    splits_dir: str,
    data_dir: str,
    split: str = "test",
    reports_dir: str = "reports",
    figure: str = "docs/images/confusion_matrix.png",
) -> dict:
    model, meta = load_checkpoint(model_path)
    classes = meta["classes"]
    ds = PlantDataset(load_split(splits_dir, split), data_dir, classes, build_transforms(meta["img_size"], False))
    probs, pred, y = predict_all(model, DataLoader(ds, batch_size=64, num_workers=4))
    labels = list(range(len(classes)))
    metrics = {
        "split": split,
        "num_images": len(y),
        "num_classes": len(classes),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro", labels=labels)), 4),
        "weighted_f1": round(float(f1_score(y, pred, average="weighted", labels=labels)), 4),
        "uncertainty_threshold": confidence_gate(probs, pred, y, threshold=0.5),
        "latency_cpu_batch1": measure_latency(model, meta["img_size"]),
        "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "checkpoint_epoch": meta.get("epoch"),
    }
    out = Path(reports_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = classification_report(y, pred, labels=labels, target_names=classes, digits=3, zero_division=0)
    (out / "classification_report.txt").write_text(report)
    cm = confusion_matrix(y, pred, labels=labels)
    off = [(int(cm[i, j]), classes[i], classes[j]) for i in labels for j in labels if i != j and cm[i, j]]
    metrics["top_confusions"] = [{"count": c, "true": t, "predicted": p} for c, t, p in sorted(off, reverse=True)[:8]]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion(cm, classes, Path(figure))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a trained checkpoint")
    ap.add_argument("--model", default="models/best.pt")
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--data-dir", default="data/raw/color")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = ap.parse_args()
    print(json.dumps(evaluate(args.model, args.splits_dir, args.data_dir, args.split), indent=2))


if __name__ == "__main__":
    main()
