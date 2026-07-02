"""Tests for the training CLI.

The argument parser is pure-Python (no torch), so its tests are always green.
The end-to-end training smoke test requires torch and is importorskip-guarded.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from classifier.train import parse_args


def test_parse_args_defaults() -> None:
    args = parse_args(["--data-dir", "data/sample"])
    assert args.data_dir == Path("data/sample")
    assert args.backbone == "resnet18"
    assert args.epochs == 10
    assert args.batch_size == 32
    assert args.output == Path("models/model.pt")
    assert args.freeze_backbone is False
    assert args.no_pretrained is False


def test_parse_args_backbone_choice_validated() -> None:
    args = parse_args(["--data-dir", "x", "--backbone", "efficientnet_b0"])
    assert args.backbone == "efficientnet_b0"
    with pytest.raises(SystemExit):
        parse_args(["--data-dir", "x", "--backbone", "not-a-model"])


def test_parse_args_flags() -> None:
    args = parse_args(
        ["--data-dir", "x", "--freeze-backbone", "--no-pretrained", "--epochs", "1"]
    )
    assert args.freeze_backbone is True
    assert args.no_pretrained is True
    assert args.epochs == 1


def test_parse_args_requires_data_dir() -> None:
    with pytest.raises(SystemExit):
        parse_args([])


def test_train_smoke_one_epoch(tmp_path):
    """End-to-end: run one epoch on the bundled sample dataset.

    Skipped when torch is unavailable.
    """
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    from classifier.train import main

    repo_root = Path(__file__).resolve().parent.parent
    output = tmp_path / "model.pt"
    rc = main(
        [
            "--data-dir",
            str(repo_root / "data" / "sample"),
            "--backbone",
            "resnet18",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--num-workers",
            "0",
            "--output",
            str(output),
        ]
    )
    assert rc == 0
    assert output.exists()
    assert output.with_name("labels.json").exists()
