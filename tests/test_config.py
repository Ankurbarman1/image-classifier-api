"""Unit tests for the env-driven config layer (no torch required)."""

from __future__ import annotations

import pytest

from classifier.config import (
    DEFAULT_BACKBONE,
    DEFAULT_MAX_IMAGE_MB,
    DEFAULT_TOP_K,
    SUPPORTED_BACKBONES,
    Settings,
    load_settings,
)


def test_defaults_when_env_empty() -> None:
    settings = load_settings(environ={})
    assert settings.backbone == DEFAULT_BACKBONE
    assert settings.top_k == DEFAULT_TOP_K
    assert settings.max_image_mb == DEFAULT_MAX_IMAGE_MB
    assert settings.model_path.name == "model.pt"
    assert settings.labels_path.name == "labels.json"


def test_reads_overrides_from_environ() -> None:
    settings = load_settings(
        environ={
            "MODEL_PATH": "/tmp/m.pt",
            "LABELS_PATH": "/tmp/labels.json",
            "BACKBONE": "efficientnet_b0",
            "TOP_K": "5",
            "MAX_IMAGE_MB": "2",
        }
    )
    assert str(settings.model_path) == "/tmp/m.pt"
    assert str(settings.labels_path) == "/tmp/labels.json"
    assert settings.backbone == "efficientnet_b0"
    assert settings.top_k == 5
    assert settings.max_image_mb == 2


def test_blank_values_fall_back_to_defaults() -> None:
    settings = load_settings(environ={"BACKBONE": "   ", "TOP_K": ""})
    assert settings.backbone == DEFAULT_BACKBONE
    assert settings.top_k == DEFAULT_TOP_K


def test_max_image_bytes_property() -> None:
    settings = load_settings(environ={"MAX_IMAGE_MB": "3"})
    assert settings.max_image_bytes == 3 * 1024 * 1024


@pytest.mark.parametrize("bad_k", ["0", "-1", "abc"])
def test_invalid_top_k_raises(bad_k: str) -> None:
    with pytest.raises((ValueError, SystemExit)):
        load_settings(environ={"TOP_K": bad_k})


def test_invalid_backbone_raises() -> None:
    with pytest.raises(ValueError, match="BACKBONE"):
        load_settings(environ={"BACKBONE": "vgg99"})


def test_supported_backbones_advertised() -> None:
    assert "resnet18" in SUPPORTED_BACKBONES
    assert "efficientnet_b0" in SUPPORTED_BACKBONES


def test_settings_is_frozen() -> None:
    settings = load_settings(environ={})
    with pytest.raises(Exception):
        settings.top_k = 99  # type: ignore[misc]
