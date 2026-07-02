"""Backbone construction, checkpoint (de)serialisation, and inference helpers.

PyTorch / torchvision are imported **lazily** inside every public function so
that ``import classifier.model`` does not require the heavy stack to be
installed. This keeps the rest of the package (and the test suite) importable
on machines that only have the lightweight dependencies.

Supported backbones (see ``SUPPORTED_BACKBONES`` in :mod:`classifier.config`):

* ``resnet18``      — fast, lightweight, great default.
* ``resnet50``      — deeper, higher capacity.
* ``efficientnet_b0`` — strong accuracy/param trade-off.
* ``efficientnet_b3`` — larger EfficientNet variant.

All backbones load ImageNet-pretrained weights by default and replace their
final classification head with a fresh ``Linear`` sized to ``num_classes``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

# ---------------------------------------------------------------------------
# Lazily-imported torch/torchvision. Importing this module must NOT pull them in;
# only calling the functions below does.
# ---------------------------------------------------------------------------
_BACKBONE_WEIGHTS_ATTR = {
    "resnet18": "ResNet18_Weights",
    "resnet50": "ResNet50_Weights",
    "efficientnet_b0": "EfficientNet_B0_Weights",
    "efficientnet_b3": "EfficientNet_B3_Weights",
}

CHECKPOINT_FORMAT_VERSION = 1


def _import_torch():
    """Import and return ``(torch, torchvision.models)`` or raise a clear error."""
    try:
        import torch  # type: ignore
        from torchvision import models  # type: ignore
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "PyTorch / torchvision are required for this operation. "
            "Install them with: pip install torch torchvision"
        ) from exc
    return torch, models


def select_device(prefer_mps: bool = True) -> "Any":
    """Pick the best available torch device.

    Prefers CUDA, then Apple Silicon MPS, then CPU. Returns a ``torch.device``.
    """
    import torch  # type: ignore

    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and getattr(torch.backends, "mps", None) is not None:
        try:
            if torch.backends.mps.is_available():
                return torch.device("mps")
        except Exception:  # pragma: no cover - MPS is platform specific
            pass
    return torch.device("cpu")


def build_backbone(
    backbone: str,
    num_classes: int,
    *,
    pretrained: bool = True,
    freeze: bool = False,
) -> "Any":
    """Construct a classification model with a fresh head.

    Args:
        backbone: One of :data:`classifier.config.SUPPORTED_BACKBONES`.
        num_classes: Number of output classes; size of the new head.
        pretrained: Load ImageNet-pretrained backbone weights.
        freeze: If ``True``, freeze all backbone parameters and only train the
            replacement head (classic linear-probe / head-only fine-tune).

    Returns:
        A ``torch.nn.Module`` ready for training or inference.
    """
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    if backbone not in _BACKBONE_WEIGHTS_ATTR:
        raise ValueError(
            f"unsupported backbone {backbone!r}; expected one of "
            f"{sorted(_BACKBONE_WEIGHTS_ATTR)}"
        )

    torch, models = _import_torch()
    weights_attr = getattr(models, _BACKBONE_WEIGHTS_ATTR[backbone])
    weights = weights_attr.DEFAULT if pretrained else None
    model = getattr(models, backbone)(weights=weights)

    in_features = _replace_head(model, backbone, num_classes, torch)

    if freeze:
        for param in model.parameters():
            param.requires_grad = False
        head = _get_head(model, backbone)
        for param in head.parameters():
            param.requires_grad = True

    # Tag the model with metadata used at checkpoint save/load time.
    setattr(model, "_classifier_backbone", backbone)
    setattr(model, "_classifier_in_features", in_features)
    return model


def _replace_head(model: "Any", backbone: str, num_classes: int, torch: "Any") -> int:
    """Swap in a fresh ``Linear`` head. Returns the previous head's in_features."""
    if backbone.startswith("resnet"):
        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, num_classes)
        return in_features
    if backbone.startswith("efficientnet"):
        in_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(in_features, num_classes)
        return in_features
    raise ValueError(f"do not know how to replace head for backbone {backbone!r}")


def _get_head(model: "Any", backbone: str) -> "Any":
    """Return the trainable head module for *backbone*."""
    if backbone.startswith("resnet"):
        return model.fc
    if backbone.startswith("efficientnet"):
        return model.classifier[1]
    raise ValueError(f"unknown backbone {backbone!r}")


def trainable_parameters(model: "Any") -> List["Any"]:
    """Return the parameters of *model* that require gradients."""
    return [p for p in model.parameters() if p.requires_grad]


def save_checkpoint(
    *,
    model: "Any",
    backbone: str,
    classes: List[str],
    path: str | "Any",
    train_config: "Dict[str, Any] | None" = None,
) -> None:
    """Persist model weights + metadata to *path* (a ``.pt`` checkpoint).

    The checkpoint format is self-describing so the serving layer can rebuild
    the architecture without any out-of-band information.
    """
    import torch  # type: ignore

    if len(classes) != len(set(classes)):
        raise ValueError(f"duplicate class names: {classes}")
    backbone_attr = getattr(model, "_classifier_backbone", backbone)
    checkpoint = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "backbone": backbone_attr,
        "num_classes": len(classes),
        "classes": list(classes),
        "state_dict": model.state_dict(),
        "train_config": dict(train_config or {}),
    }
    target = str(path)
    import os

    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    torch.save(checkpoint, target)


def load_checkpoint(
    path: str | "Any",
    *,
    map_location: "Any | None" = None,
    freeze: bool = False,
) -> Tuple["Any", List[str], Dict[str, Any]]:
    """Load a checkpoint and rebuild the model.

    Args:
        path: Path to a ``.pt`` file written by :func:`save_checkpoint`.
        map_location: torch device to map tensors to (e.g. ``"cpu"``).
        freeze: Whether to rebuild the model in head-only mode.

    Returns:
        ``(model, classes, checkpoint_metadata)`` where *classes* is the
        ``list[str]`` aligned with model output indices and *metadata* is the
        full checkpoint dict (useful for ``/health`` reporting).
    """
    import torch  # type: ignore

    checkpoint = torch.load(str(path), map_location=map_location, weights_only=False)
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"unsupported checkpoint format_version: {checkpoint.get('format_version')!r}"
        )
    backbone = checkpoint["backbone"]
    classes = list(checkpoint["classes"])
    model = build_backbone(
        backbone, len(classes), pretrained=False, freeze=freeze
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, classes, checkpoint


def predict_logits(
    model: "Any",
    images: "Any",
    device: "Any | None" = None,
) -> "Any":
    """Run the model under ``torch.no_grad`` and return raw logits.

    *images* must already be a batched, transformed tensor of shape
    ``(N, 3, H, W)``. The caller is responsible for preprocessing.
    """
    import torch  # type: ignore

    dev = device or select_device()
    model = model.to(dev).eval()
    images = images.to(dev)
    with torch.no_grad():
        return model(images)


__all__ = [
    "build_backbone",
    "select_device",
    "trainable_parameters",
    "save_checkpoint",
    "load_checkpoint",
    "predict_logits",
    "CHECKPOINT_FORMAT_VERSION",
]
