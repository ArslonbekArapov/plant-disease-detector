"""Grad-CAM: which parts of the leaf made the model choose a class?

Grad-CAM takes the feature maps of the last convolutional stage, weights
each map by how much it increases the chosen class score (the average
gradient), sums them and keeps the positive part. The result is a coarse
heatmap that we upsample and overlay on the image.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer

    def __call__(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        store: dict[str, torch.Tensor] = {}

        def fwd_hook(_m, _i, out):
            store["act"] = out
            out.register_hook(lambda g: store.__setitem__("grad", g))

        handle = self.target_layer.register_forward_hook(fwd_hook)
        try:
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                x = x.clone().requires_grad_(True)
                logits = self.model(x)
                logits[0, class_idx].backward()
        finally:
            handle.remove()
        act, grad = store["act"].detach(), store["grad"].detach()
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1))[0]
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam.numpy()


def overlay_heatmap(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a [0, 1] heatmap (red = important) on top of the RGB image."""
    import matplotlib

    heat = Image.fromarray(np.uint8(cam * 255)).resize(image.size, Image.BILINEAR)
    colored = matplotlib.colormaps["jet"](np.asarray(heat) / 255.0)[..., :3]
    colored = Image.fromarray(np.uint8(colored * 255))
    return Image.blend(image.convert("RGB"), colored, alpha)
