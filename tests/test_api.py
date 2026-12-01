import base64

import pytest
from fastapi.testclient import TestClient

from plantdx.api import app


@pytest.fixture
def client(checkpoint, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(checkpoint))
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.5")
    with TestClient(app) as c:
        yield c


def test_health_and_classes(client):
    assert client.get("/health").json()["status"] == "ok"
    assert len(client.get("/classes").json()) == 3


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Plant Disease Detector" in r.text


def test_predict_with_explanation(client, leaf_png):
    r = client.post("/predict?top_k=2&explain=true", files={"file": ("leaf.png", leaf_png, "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["predictions"]) == 2
    assert isinstance(body["uncertain"], bool) and body["message"]
    assert base64.b64decode(body["gradcam_png_base64"])[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize(
    "payload,ctype,status",
    [
        (b"hello", "text/plain", 415),
        (b"not really a png", "image/png", 400),
        (b"", "image/png", 400),
        (b"x" * (600 * 1024), "image/png", 413),
    ],
)
def test_predict_rejects_bad_input(client, payload, ctype, status):
    r = client.post("/predict", files={"file": ("f", payload, ctype)})
    assert r.status_code == status


def test_service_reports_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pt"))
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "model_not_loaded"
        r = c.post("/predict", files={"file": ("f.png", b"x", "image/png")})
        assert r.status_code == 503
