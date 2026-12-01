"""Training configuration loaded from a YAML file."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


@dataclass
class TrainConfig:
    data_dir: str = "data/raw/color"
    splits_dir: str = "data/splits"
    output_dir: str = "models"
    pretrained_weights: str | None = "weights/mobilenetv3_large_100_ra-f55367f5.pth"
    arch: str = "mobilenetv3_large_100"
    img_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    head_epochs: int = 2  # stage 1: train only the classifier head
    finetune_epochs: int = 4  # stage 2: train the whole network
    head_lr: float = 1e-3
    finetune_lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    seed: int = 42
    mlflow: bool = True
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "plant-disease-detector"

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def to_dict(self) -> dict:
        return asdict(self)
