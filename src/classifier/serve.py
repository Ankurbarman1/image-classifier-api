"""FastAPI inference server for the transfer-learned classifier.

Endpoints:

* ``GET  /health``  — liveness + model readiness probe.
* ``GET  /``        — minimal service info.
* ``POST /predict`` — accept a single image upload and return the top-k
  predicted classes with confidence scores.

Run locally::

    uvicorn classifier.serve:app --reload

PyTorch, torchvision, Pillow and FastAPI are imported lazily so this file
compiles (``python -m py_compile``) on machines without the heavy stack. Tests
guard these imports with ``pytest.importorskip``.
"""

from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__
from .config import Settings, load_settings
from .labels import LabelIndex, load_labels
from .predictions import format_predictions, rank_top_k, softmax
from .validation import InvalidImageUpload, validate_upload

logger = logging.getLogger("classifier.serve")


class Predictor:
    """Owns the loaded model, transforms, label index, and runs inference.

    The model is built on demand from the checkpoint so that constructing a
    ``Predictor`` (e.g. in tests or before the artefacts exist) never raises.
    """

    def __init__(
        self,
        *,
        model_path: Path,
        labels_path: Path,
        backbone: str,
        top_k: int,
        max_image_bytes: int,
    ) -> None:
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self.backbone = backbone
        self.top_k = top_k
        self.max_image_bytes = max_image_bytes

        self._model: Optional[Any] = None
        self._labels: Optional[LabelIndex] = None
        self._transform: Optional[Any] = None
        self._device: Optional[Any] = None
        self._metadata: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------
    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self, *, force: bool = False) -> "Predictor":
        """Build the model + transforms and load weights from disk.

        Raises:
            FileNotFoundError: if the checkpoint or labels file is missing.
        """
        if self._model is not None and not force:
            return self

        from .model import load_checkpoint, select_device
        from .transforms import build_inference_transform

        logger.info("loading checkpoint from %s", self.model_path)
        model, classes, checkpoint = load_checkpoint(
            self.model_path, map_location="cpu"
        )
        self._metadata = {
            "backbone": checkpoint.get("backbone", self.backbone),
            "num_classes": len(classes),
            "format_version": checkpoint.get("format_version"),
        }
        labels_from_file = load_labels(self.labels_path)
        if [labels_from_file[i] for i in range(len(classes))] != classes:
            logger.warning(
                "labels.json does not match checkpoint class order; "
                "preferring labels.json."
            )
        self._labels = labels_from_file
        self._model = model
        self._device = select_device()
        model.to(self._device)
        backbone = self._metadata.get("backbone", self.backbone)
        self._transform = build_inference_transform(backbone)
        logger.info(
            "model ready: backbone=%s classes=%d device=%s",
            backbone,
            len(classes),
            self._device,
        )
        return self

    def predict(self, image_bytes: bytes, *, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Run inference on a raw image buffer and return formatted predictions."""
        if self._model is None or self._transform is None or self._labels is None:
            raise RuntimeError("Predictor is not loaded; call .load() first.")

        from PIL import Image  # type: ignore

        k = top_k or self.top_k
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = img.convert("RGB")
            tensor = self._transform(img)

        import torch  # type: ignore

        batch = tensor.unsqueeze(0).to(self._device)
        self._model.eval()
        with torch.no_grad():
            logits = self._model(batch)
        probs = softmax(logits[0].tolist())
        ranked = rank_top_k(probs, self._labels, k)
        return format_predictions(ranked)


# ---------------------------------------------------------------------------
# FastAPI app construction
# ---------------------------------------------------------------------------


def _build_predictor(settings: Settings) -> Predictor:
    return Predictor(
        model_path=settings.model_path,
        labels_path=settings.labels_path,
        backbone=settings.backbone,
        top_k=settings.top_k,
        max_image_bytes=settings.max_image_bytes,
    )


@asynccontextmanager
async def _lifespan(app):  # type: ignore[no-untyped-def]
    """Load the model on startup if the artefacts exist; fail soft otherwise."""
    predictor: Predictor = app.state.predictor
    try:
        if predictor.model_path.exists() and predictor.labels_path.exists():
            predictor.load()
        else:
            logger.warning(
                "model artefacts missing (%s, %s); /predict will return 503 until "
                "a checkpoint is available.",
                predictor.model_path,
                predictor.labels_path,
            )
    except Exception:  # pragma: no cover - startup logging
        logger.exception("failed to load model at startup")
    yield


def create_app(settings: Optional[Settings] = None) -> Any:
    """Construct the FastAPI application.

    Args:
        settings: Optional pre-resolved settings. Defaults to env-derived
            :func:`load_settings`.
    """
    from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
    from fastapi.responses import JSONResponse

    settings = settings or load_settings()
    app = FastAPI(
        title="image-classifier-api",
        version=__version__,
        description="Transfer-learning image classifier inference API.",
        lifespan=_lifespan,
    )
    app.state.predictor = _build_predictor(settings)
    app.state.settings = settings

    @app.get("/", tags=["meta"])
    async def root() -> Dict[str, Any]:
        return {
            "name": "image-classifier-api",
            "version": __version__,
            "endpoints": ["/health", "/predict"],
        }

    @app.get("/health", tags=["ops"])
    async def health(request: Request) -> Dict[str, Any]:
        predictor: Predictor = request.app.state.predictor
        meta = dict(predictor._metadata)
        return {
            "status": "ok",
            "model_loaded": predictor.is_loaded,
            "backbone": meta.get("backbone", settings.backbone),
            "num_classes": meta.get("num_classes"),
        }

    @app.post("/predict", tags=["inference"])
    async def predict(request: Request, file: UploadFile = File(...)) -> JSONResponse:
        predictor: Predictor = request.app.state.predictor
        if not predictor.is_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="model is not loaded; train a checkpoint first.",
            )
        data = await file.read()
        try:
            validate_upload(
                content_type=file.content_type,
                data=data,
                max_bytes=settings.max_image_bytes,
            )
        except InvalidImageUpload as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

        try:
            predictions = predictor.predict(data)
        except Exception as exc:  # pragma: no cover - inference-time errors
            logger.exception("inference failed")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"inference failed: {exc}",
            ) from exc

        return JSONResponse(
            {
                "filename": file.filename,
                "content_type": file.content_type,
                "predictions": predictions,
            }
        )

    return app


# Module-level ASGI app for ``uvicorn classifier.serve:app``. Built lazily so
# that importing this module never requires fastapi (or torch); the app stays
# ``None`` until ``create_app()`` is called explicitly or the deps are present.
def _build_default_app() -> "Any":
    try:
        import fastapi  # type: ignore  # noqa: F401
    except ImportError:
        logger.debug(
            "fastapi is not installed; classifier.serve:app is None. "
            "Call create_app() after installing the [serve] extra."
        )
        return None
    try:
        return create_app()
    except Exception:  # pragma: no cover - defensive, never fatal at import
        logger.exception("could not build default app; create_app() must be called explicitly")
        return None


app = _build_default_app()


__all__ = ["Predictor", "create_app", "app", "main"]


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point: serve the app with uvicorn (``serve`` console script)."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="serve",
        description="Serve the image-classifier-api FastAPI app with uvicorn.",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--reload", action="store_true", help="Enable uvicorn auto-reload (dev only)."
    )
    args = parser.parse_args(argv)

    try:
        import uvicorn  # type: ignore
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "uvicorn is required to serve the API. "
            "Install it with: pip install 'image-classifier-api[serve]'"
        ) from exc

    uvicorn.run(
        "classifier.serve:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
