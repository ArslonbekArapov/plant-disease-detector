"""Model creation, checkpoint saving and loading."""

from __future__ import annotations

from pathlib import Path

import timm
import torch
from torch import nn


def create_model(arch: str, num_classes: int, pretrained_weights: str | None = None) -> nn.Module:
    """Create a timm model and optionally load ImageNet weights from a local file.

    Weights are loaded from a local ``.pth`` file (not downloaded at runtime),
    so training is reproducible and works offline. The ImageNet classifier is
    dropped and replaced by a new head with ``num_classes`` outputs.
    """
    model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
    if pretrained_weights:
        path = Path(pretrained_weights)
        if not path.exists():
            raise FileNotFoundError(f"Pretrained weights not found: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        head = model.default_cfg.get("classifier", "classifier")
        state = {k: v for k, v in state.items() if not k.startswith(head + ".")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or any(not k.startswith(head + ".") for k in missing):
            raise RuntimeError(f"Weight mismatch. missing={missing} unexpected={unexpected}")
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze everything except the classifier head."""
    head = model.get_classifier()
    head_params = {id(p) for p in head.parameters()}
    for p in model.parameters():
        if id(p) not in head_params:
            p.requires_grad = trainable


def save_checkpoint(path: str | Path, model: nn.Module, classes: list[str], arch: str, img_size: int, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "classes": classes, "arch": arch, "img_size": img_size, **extra},
        path,
    )


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    for key in ("state_dict", "classes", "arch", "img_size"):
        if key not in ckpt:
            raise ValueError(f"Invalid checkpoint {path}: missing '{key}'")
    model = create_model(ckpt["arch"], num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
