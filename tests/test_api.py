"""Integration tests for the FastAPI inference API.

Skipped automatically when torch / torchvision / fastapi / Pillow are missing.
On a machine with the full stack installed, these stand up the real app against
an in-memory random-initialised checkpoint (no trained weights needed).
"""

from __future__ import annotations

import io

import pytest

torch = pytest.importorskip("torch")
torchvision = pytest.importorskip("torchvision")  # noqa: F841
fastapi = pytest.importorskip("fastapi")  # noqa: F841
PIL = pytest.importorskip("PIL")  # noqa: F841
httpx = pytest.importorskip("httpx")  # noqa: F841

from fastapi.testclient import TestClient  # noqa: E402

from classifier.config import Settings  # noqa: E402
from classifier.labels import build_label_index, save_labels  # noqa: E402
from classifier.model import build_backbone, save_checkpoint  # noqa: E402
from classifier.serve import create_app  # noqa: E402


@pytest.fixture()
def app_client(tmp_path):
    """Build a real app served over an in-memory random-init checkpoint."""
    classes = ["checkerboards", "circles", "stripes"]
    model = build_backbone("resnet18", num_classes=len(classes), pretrained=False)
    model_path = tmp_path / "model.pt"
    labels_path = tmp_path / "labels.json"
    save_checkpoint(model=model, backbone="resnet18", classes=classes, path=model_path)
    save_labels(build_label_index(classes), labels_path)

    settings = Settings(
        model_path=model_path,
        labels_path=labels_path,
        backbone="resnet18",
        top_k=3,
        max_image_mb=5,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    PIL.Image.new("RGB", (64, 64), (123, 200, 50)).save(buf, format="PNG")
    return buf.getvalue()


def test_root_endpoint(app_client) -> None:
    resp = app_client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == "image-classifier-api"
    assert "/predict" in body["endpoints"]


def test_health_reports_loaded_model(app_client) -> None:
    resp = app_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["backbone"] == "resnet18"
    assert body["num_classes"] == 3


def test_predict_returns_top_k(app_client) -> None:
    resp = app_client.post(
        "/predict",
        files={"file": ("sample.png", _png_bytes(), "image/png")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["content_type"] == "image/png"
    preds = body["predictions"]
    assert len(preds) == 3
    confidences = [p["confidence"] for p in preds]
    assert confidences == sorted(confidences, reverse=True)
    # Confidence scores are valid probabilities.
    assert pytest.approx(sum(confidences), abs=1e-3) <= 1.0 + 1e-6
    assert all(0.0 <= c <= 1.0 for c in confidences)


def test_predict_rejects_bad_content_type(app_client) -> None:
    resp = app_client.post(
        "/predict",
        files={"file": ("sample.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 422


def test_predict_rejects_oversized_upload(app_client) -> None:
    # 6 MB payload with a 5 MB limit.
    big = _png_bytes() + b"\x00" * (6 * 1024 * 1024)
    resp = app_client.post(
        "/predict",
        files={"file": ("big.png", big, "image/png")},
    )
    assert resp.status_code == 422
