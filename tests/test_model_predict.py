import pytest
import torch

from plantdx.model import create_model, load_checkpoint, set_backbone_trainable
from plantdx.predict import Predictor, pretty_label


def test_forward_shape():
    model = create_model("mobilenetv3_large_100", num_classes=5).eval()
    assert model(torch.randn(2, 3, 96, 96)).shape == (2, 5)


def test_freeze_backbone_leaves_only_head_trainable():
    model = create_model("mobilenetv3_large_100", num_classes=5)
    set_backbone_trainable(model, False)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("classifier") for n in trainable)
    set_backbone_trainable(model, True)
    assert all(p.requires_grad for p in model.parameters())


def test_missing_weights_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_model("mobilenetv3_large_100", 3, str(tmp_path / "nope.pth"))


def test_load_checkpoint_validation(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt")
    bad = tmp_path / "bad.pt"
    torch.save({"state_dict": {}}, bad)
    with pytest.raises(ValueError):
        load_checkpoint(bad)


def test_pretty_label():
    assert pretty_label("Tomato___Late_blight") == ("Tomato", "Late blight")
    assert pretty_label("Corn_(maize)___Common_rust_") == ("Corn (maize)", "Common rust")


def test_predictor_outputs_sorted_probabilities(checkpoint, leaf_png):
    pred = Predictor(checkpoint)
    image = Predictor.load_image(leaf_png)
    out = pred.predict(image, top_k=10)  # clipped to number of classes
    assert len(out) == 3
    confs = [p.confidence for p in out]
    assert confs == sorted(confs, reverse=True)
    assert abs(sum(confs) - 1) < 1e-3


def test_predictor_explain_returns_image(checkpoint, leaf_png):
    pred = Predictor(checkpoint)
    overlay = pred.explain(Predictor.load_image(leaf_png))
    assert overlay.size == (96, 96) and overlay.mode == "RGB"


def test_load_image_rejects_garbage():
    with pytest.raises(ValueError):
        Predictor.load_image(b"definitely not an image")
