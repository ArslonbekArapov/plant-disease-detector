"""Inference wrapper used by the API, the CLI and the evaluation script."""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError

from .data import build_transforms
from .gradcam import GradCAM, overlay_heatmap
from .model import load_checkpoint


def _clean(text: str) -> str:
    return " ".join(text.replace("_", " ").split())


def pretty_label(label: str) -> tuple[str, str]:
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight')."""
    plant, _, disease = label.partition("___")
    return _clean(plant), _clean(disease) or "unknown"


@dataclass
class Prediction:
    label: str
    plant: str
    condition: str
    confidence: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class Predictor:
    def __init__(self, checkpoint: str | Path, device: str = "cpu", uncertain_below: float = 0.5):
        self.model, meta = load_checkpoint(checkpoint, device)
        self.classes: list[str] = meta["classes"]
        self.img_size: int = meta["img_size"]
        self.device = device
        self.uncertain_below = uncertain_below
        self.transform = build_transforms(self.img_size, train=False)
        self._cam = GradCAM(self.model, self.model.blocks[-1]) if hasattr(self.model, "blocks") else None

    @staticmethod
    def load_image(data: bytes) -> Image.Image:
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                return im.convert("RGB")
        except (UnidentifiedImageError, OSError) as e:
            raise ValueError("File is not a valid image") from e

    def _tensor(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict(self, image: Image.Image, top_k: int = 3) -> list[Prediction]:
        top_k = max(1, min(top_k, len(self.classes)))
        probs = self.model(self._tensor(image)).softmax(dim=1)[0]
        values, indices = probs.topk(top_k)
        out = []
        for p, i in zip(values.tolist(), indices.tolist(), strict=True):
            plant, cond = pretty_label(self.classes[i])
            out.append(Prediction(self.classes[i], plant, cond, round(p, 4)))
        return out

    def explain(self, image: Image.Image, class_idx: int | None = None) -> Image.Image:
        if self._cam is None:
            raise RuntimeError("Grad-CAM is not supported for this architecture")
        x = self._tensor(image)
        if class_idx is None:
            with torch.inference_mode():
                class_idx = int(self.model(x).argmax(dim=1))
        cam = self._cam(x, class_idx)
        # Show the heatmap on the same center crop the model actually saw.
        view = build_transforms(self.img_size, train=False).transforms[:2]
        shown = image
        for t in view:
            shown = t(shown)
        return overlay_heatmap(shown, cam)


def main() -> None:
    ap = argparse.ArgumentParser(description="Classify plant leaf images")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="models/best.pt")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--explain-dir", help="Save Grad-CAM overlays to this folder")
    args = ap.parse_args()
    pred = Predictor(args.model)
    for path in args.images:
        image = Predictor.load_image(Path(path).read_bytes())
        result = {"image": path, "predictions": [p.to_dict() for p in pred.predict(image, args.top_k)]}
        print(json.dumps(result, indent=2))
        if args.explain_dir:
            out = Path(args.explain_dir)
            out.mkdir(parents=True, exist_ok=True)
            pred.explain(image).save(out / f"{Path(path).stem}_gradcam.png")


if __name__ == "__main__":
    main()
