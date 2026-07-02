"""Model-building + checkpoint round-trip tests.

These require torch/torchvision and are skipped automatically when the heavy
stack is not installed.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
torchvision = pytest.importorskip("torchvision")  # noqa: F841

from classifier.model import (  # noqa: E402
    CHECKPOINT_FORMAT_VERSION,
    build_backbone,
    load_checkpoint,
    save_checkpoint,
    trainable_parameters,
)


def test_resnet18_head_replaced_and_output_shape() -> None:
    model = build_backbone("resnet18", num_classes=4, pretrained=False)
    logits = model(torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, 4)


def test_efficientnet_b0_head_replaced() -> None:
    model = build_backbone("efficientnet_b0", num_classes=3, pretrained=False)
    logits = model(torch.randn(1, 3, 224, 224))
    assert logits.shape == (1, 3)


def test_freeze_backbone_leaves_only_head_trainable() -> None:
    model = build_backbone("resnet18", num_classes=5, pretrained=False, freeze=True)
    trainable = trainable_parameters(model)
    assert trainable, "head should remain trainable when backbone is frozen"
    total = sum(p.numel() for p in model.parameters())
    grad = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # The head (fc) of resnet18 is ~ (512 * 5) + 5 params; backbone is ~11M.
    assert grad < total
    assert grad == sum(p.numel() for p in model.fc.parameters())


def test_unsupported_backbone_raises() -> None:
    with pytest.raises(ValueError):
        build_backbone("vgg99", num_classes=2, pretrained=False)


def test_checkpoint_round_trip(tmp_path) -> None:
    classes = ["a", "b", "c"]
    model = build_backbone("resnet18", num_classes=3, pretrained=False)
    ckpt = tmp_path / "model.pt"
    save_checkpoint(model=model, backbone="resnet18", classes=classes, path=ckpt)

    loaded, loaded_classes, meta = load_checkpoint(ckpt, map_location="cpu")
    assert loaded_classes == classes
    assert meta["backbone"] == "resnet18"
    assert meta["format_version"] == CHECKPOINT_FORMAT_VERSION

    # Forward pass on the rebuilt model should match shapes.
    logits = loaded(torch.randn(1, 3, 224, 224))
    assert logits.shape == (1, 3)
