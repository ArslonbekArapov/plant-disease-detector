"""Two-stage transfer learning.

Stage 1 ("head"):   backbone frozen, only the new classifier learns.
Stage 2 ("finetune"): every layer learns with a smaller learning rate and a
                      cosine schedule.

The checkpoint with the best validation macro-F1 is kept as models/best.pt.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from .config import TrainConfig
from .data import PlantDataset, build_transforms, load_classes, load_split
from .model import create_model, save_checkpoint, set_backbone_trainable

log = logging.getLogger("plantdx.train")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, optimizer=None, scheduler=None) -> dict:
    train = optimizer is not None
    model.train(train)
    total_loss, preds, targets = 0.0, [], []
    with torch.enable_grad() if train else torch.inference_mode():
        for x, y in loader:
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total_loss += loss.item() * len(y)
            preds.append(logits.argmax(1))
            targets.append(y)
    p, t = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return {
        "loss": total_loss / len(t),
        "acc": float((p == t).mean()),
        "macro_f1": float(f1_score(t, p, average="macro")),
    }


def train(cfg: TrainConfig) -> dict:
    seed_everything(cfg.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    classes = load_classes(cfg.splits_dir)
    train_ds = PlantDataset(
        load_split(cfg.splits_dir, "train"), cfg.data_dir, classes, build_transforms(cfg.img_size, True)
    )
    val_ds = PlantDataset(
        load_split(cfg.splits_dir, "val"), cfg.data_dir, classes, build_transforms(cfg.img_size, False)
    )
    g = torch.Generator().manual_seed(cfg.seed)
    train_dl = DataLoader(
        train_ds,
        cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        generator=g,
        persistent_workers=cfg.num_workers > 0,
    )
    val_dl = DataLoader(val_ds, cfg.batch_size * 2, num_workers=cfg.num_workers, persistent_workers=cfg.num_workers > 0)
    log.info("classes=%d train=%d val=%d", len(classes), len(train_ds), len(val_ds))

    model = create_model(cfg.arch, len(classes), cfg.pretrained_weights)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mlflow = None
    if cfg.mlflow:
        try:
            import mlflow as _mlflow

            _mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
            _mlflow.set_experiment(cfg.experiment_name)
            mlflow = _mlflow
        except ImportError:
            log.warning("mlflow not installed; continuing without experiment tracking")

    history: list[dict] = []
    best_f1, epoch_no = -1.0, 0
    stages = [("head", cfg.head_epochs, cfg.head_lr, False), ("finetune", cfg.finetune_epochs, cfg.finetune_lr, True)]
    with mlflow.start_run() if mlflow else nullcontext():
        if mlflow:
            mlflow.log_params(cfg.to_dict())
        for stage, epochs, lr, backbone in stages:
            if epochs <= 0:
                continue
            set_backbone_trainable(model, backbone)
            params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.weight_decay)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=lr, total_steps=epochs * len(train_dl), pct_start=0.15
            )
            for _ in range(epochs):
                epoch_no += 1
                t0 = time.time()
                tr = run_epoch(model, train_dl, criterion, optimizer, scheduler)
                va = run_epoch(model, val_dl, criterion)
                row = {
                    "epoch": epoch_no,
                    "stage": stage,
                    "seconds": round(time.time() - t0, 1),
                    **{f"train_{k}": v for k, v in tr.items()},
                    **{f"val_{k}": v for k, v in va.items()},
                }
                history.append(row)
                log.info(json.dumps(row))
                if mlflow:
                    mlflow.log_metrics({k: v for k, v in row.items() if isinstance(v, float)}, step=epoch_no)
                if va["macro_f1"] > best_f1:
                    best_f1 = va["macro_f1"]
                    save_checkpoint(
                        out_dir / "best.pt",
                        model,
                        classes,
                        cfg.arch,
                        cfg.img_size,
                        epoch=epoch_no,
                        val_macro_f1=best_f1,
                    )
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        if mlflow:
            mlflow.log_metric("best_val_macro_f1", best_f1)
            mlflow.log_artifact(str(out_dir / "history.json"))
    return {"best_val_macro_f1": best_f1, "history": history}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Train the plant disease classifier")
    ap.add_argument("--config", default="configs/train.yaml")
    args = ap.parse_args()
    result = train(TrainConfig.from_yaml(args.config))
    log.info("best val macro-F1: %.4f", result["best_val_macro_f1"])


if __name__ == "__main__":
    main()
