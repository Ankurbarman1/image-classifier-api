"""Runtime configuration loaded from environment variables.

This module is deliberately dependency-free (standard library only) so that it
can be imported and unit-tested in environments where neither PyTorch nor
FastAPI are installed. All defaults are tuned for the bundled sample dataset and
a modest CPU/GPU workstation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, Mapping

# --- Defaults ---------------------------------------------------------------
DEFAULT_MODEL_PATH: Final[Path] = Path("models/model.pt")
DEFAULT_LABELS_PATH: Final[Path] = Path("models/labels.json")
DEFAULT_BACKBONE: Final[str] = "resnet18"
DEFAULT_TOP_K: Final[int] = 3
DEFAULT_MAX_IMAGE_MB: Final[int] = 10

# Backbone names understood by :mod:`classifier.model`. Kept here so the config
# layer can validate user input without importing torch.
SUPPORTED_BACKBONES: Final[tuple[str, ...]] = (
    "resnet18",
    "resnet50",
    "efficientnet_b0",
    "efficientnet_b3",
)

# Image MIME types accepted by the inference API.
ALLOWED_IMAGE_MIME: Final[frozenset[str]] = frozenset(
    {"image/jpeg", "image/png", "image/webp", "image/gif"}
)

# File extensions used by :mod:`classifier.dataset` to recognise images when
# scanning an ImageFolder-style directory tree.
ALLOWED_IMAGE_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
)


@dataclass(frozen=True)
class Settings:
    """Resolved application settings.

    Instances are immutable so they can be safely shared across request
    handlers in the FastAPI app.
    """

    model_path: Path
    labels_path: Path
    backbone: str
    top_k: int
    max_image_mb: int

    @property
    def max_image_bytes(self) -> int:
        """Maximum accepted upload size, in bytes."""
        return self.max_image_mb * 1024 * 1024

    def validate(self) -> "Settings":
        """Validate the resolved settings and return ``self`` for chaining.

        Raises:
            ValueError: if ``top_k``/``max_image_mb`` are non-positive or the
                configured backbone is not supported.
        """
        if self.top_k <= 0:
            raise ValueError(f"TOP_K must be a positive integer, got {self.top_k}")
        if self.max_image_mb <= 0:
            raise ValueError(
                f"MAX_IMAGE_MB must be a positive integer, got {self.max_image_mb}"
            )
        if self.backbone not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"BACKBONE={self.backbone!r} is not supported. "
                f"Choose one of {', '.join(SUPPORTED_BACKBONES)}."
            )
        return self


def _env_str(environ: Mapping[str, str], name: str, default: str) -> str:
    raw = environ.get(name)
    return default if raw is None or raw.strip() == "" else raw.strip()


def _env_int(environ: Mapping[str, str], name: str, default: int) -> int:
    raw = environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:  # pragma: no cover - defensive
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def load_settings(
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Build a :class:`Settings` instance from an environment mapping.

    Args:
        environ: Optional mapping to read variables from. Defaults to
            ``os.environ``. Passing an explicit mapping keeps this function
            pure and easy to unit-test.

    Returns:
        A validated :class:`Settings`.
    """
    env = MappingProxyType(environ) if environ is not None else os.environ
    settings = Settings(
        model_path=Path(_env_str(env, "MODEL_PATH", str(DEFAULT_MODEL_PATH))),
        labels_path=Path(_env_str(env, "LABELS_PATH", str(DEFAULT_LABELS_PATH))),
        backbone=_env_str(env, "BACKBONE", DEFAULT_BACKBONE),
        top_k=_env_int(env, "TOP_K", DEFAULT_TOP_K),
        max_image_mb=_env_int(env, "MAX_IMAGE_MB", DEFAULT_MAX_IMAGE_MB),
    )
    return settings.validate()


__all__ = [
    "Settings",
    "load_settings",
    "SUPPORTED_BACKBONES",
    "ALLOWED_IMAGE_MIME",
    "ALLOWED_IMAGE_EXTENSIONS",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_LABELS_PATH",
    "DEFAULT_BACKBONE",
    "DEFAULT_TOP_K",
    "DEFAULT_MAX_IMAGE_MB",
]
