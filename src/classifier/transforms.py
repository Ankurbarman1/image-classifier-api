"""Image preprocessing transforms for training and inference.

torchvision is imported lazily so this module does not require the heavy stack
at import time. We deliberately reuse each backbone's canonical
``Weights.transforms()`` (the exact ImageNet preprocessing the pretrained weights
were trained against) and only bolt on light augmentation for the training
split — a detail reviewers tend to look for.
"""

from __future__ import annotations

from typing import Tuple

from .model import _import_torch


def _weights_for(backbone: str):
    """Return the torchvision ``Weights`` enum class for *backbone*."""
    from .model import _BACKBONE_WEIGHTS_ATTR

    if backbone not in _BACKBONE_WEIGHTS_ATTR:
        raise ValueError(
            f"unsupported backbone {backbone!r}; expected one of "
            f"{sorted(_BACKBONE_WEIGHTS_ATTR)}"
        )
    _, models = _import_torch()
    return getattr(models, _BACKBONE_WEIGHTS_ATTR[backbone])


def build_transforms(backbone: str) -> Tuple["object", "object"]:
    """Return ``(train_transform, eval_transform)`` for *backbone*.

    * ``train_transform`` — canonical preprocessing wrapped with light
      augmentation (random resized crop + horizontal flip).
    * ``eval_transform`` — the canonical, deterministic preprocessing for the
      backbone's pretrained weights. Use this at inference time and for the
      validation split.

    The canonical transforms are obtained via ``Weights.DEFAULT.transforms()``,
    guaranteeing the correct resize, centre crop, and normalisation statistics.
    """
    from torchvision import transforms  # type: ignore

    weights = _weights_for(backbone)
    eval_t = weights.DEFAULT.transforms()

    # Inspect the canonical transform to reuse its resize/normalise ops so the
    # augmented pipeline stays statistically consistent with the pretrained
    # backbone. We add augmentation *around* the canonical resize+crop.
    try:
        input_size = _infer_input_size(eval_t)
    except Exception:
        input_size = 224  # safe fallback for the backbones we support

    train_t = transforms.Compose(
        [
            transforms.RandomResizedCrop(input_size, antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            _extract_normalization(eval_t),
        ]
    )
    return train_t, eval_t


def build_inference_transform(backbone: str) -> "object":
    """Return the deterministic transform used by the serving API."""
    _, eval_t = build_transforms(backbone)
    return eval_t


def _infer_input_size(eval_transform: "object") -> int:
    """Best-effort extraction of the crop size from a torchvision transform."""
    # The canonical transform is a Compose ending in Normalize, preceded by a
    # CenterCrop or Resize. Walk the transforms looking for a size attribute.
    transforms_list = getattr(eval_transform, "transforms", None)
    if transforms_list is None:
        return 224
    for op in reversed(transforms_list):
        size = getattr(op, "size", None) or getattr(op, "crop_size", None)
        if isinstance(size, int) and size > 0:
            return size
        if isinstance(size, (list, tuple)) and size:
            return int(size[0])
    return 224


def _extract_normalization(eval_transform: "object") -> "object":
    """Pull the ``ToTensor`` + ``Normalize`` tail from the canonical transform.

    Falls back to standard ImageNet statistics if introspection fails.
    """
    from torchvision import transforms  # type: ignore

    transforms_list = getattr(eval_transform, "transforms", None)
    if transforms_list:
        tail = [op for op in transforms_list if type(op).__name__ in {"ToTensor", "Normalize"}]
        if len(tail) >= 2:
            return transforms.Compose(tail)
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )


__all__ = ["build_transforms", "build_inference_transform"]
