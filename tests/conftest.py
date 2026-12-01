import io

import pytest
import torch
from PIL import Image

from plantdx.model import create_model, save_checkpoint

CLASSES = ["Apple___Apple_scab", "Apple___healthy", "Tomato___Late_blight"]


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory):
    """A tiny randomly initialised checkpoint: tests the plumbing, not accuracy."""
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("model") / "test.pt"
    model = create_model("mobilenetv3_large_100", num_classes=len(CLASSES))
    save_checkpoint(path, model, CLASSES, "mobilenetv3_large_100", img_size=96)
    return path


@pytest.fixture
def leaf_png() -> bytes:
    img = Image.new("RGB", (128, 128), (40, 140, 60))
    for x in range(40, 60):
        for y in range(40, 60):
            img.putpixel((x, y), (120, 80, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
