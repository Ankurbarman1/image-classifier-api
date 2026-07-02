"""Transfer-learning training CLI.

Replaces the classification head of an ImageNet-pretrained backbone and
fine-tunes it on an ImageFolder-style dataset. Runs entirely on the user's
own machine (CPU, CUDA, or Apple MPS) — it is *not* executed during the build.

Usage::

    python -m classifier.train \\
        --data-dir data/sample \\
        --backbone resnet18 \\
        --epochs 10 \\
        --output models/model.pt

The training script writes two artefacts side by side:

* ``<output>``              — a self-describing torch checkpoint (``.pt``).
* ``<output_dir>/labels.json`` — the ``{index: class_name}`` mapping.

PyTorch / torchvision are imported lazily inside :func:`main` so that
``python -m py_compile classifier.train`` succeeds on machines without torch.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import __version__
from .config import SUPPORTED_BACKBONES
from .dataset import resolve_split_dirs, validate_image_folder
from .labels import build_label_index, save_labels
from .model import CHECKPOINT_FORMAT_VERSION


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for the training CLI."""
    parser = argparse.ArgumentParser(
        prog="classifier.train",
        description="Fine-tune an image classifier via transfer learning.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="ImageFolder-style dataset root (per-class subdirs, or train/ + val/ splits).",
    )
    parser.add_argument(
        "--backbone",
        choices=SUPPORTED_BACKBONES,
        default="resnet18",
        help="Pretrained backbone to fine-tune (default: resnet18).",
    )
    parser.add_argument(
        "--epochs", type=int, default=10, help="Number of training epochs (default: 10)."
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Mini-batch size (default: 32)."
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Peak learning rate for the OneCycleLR schedule (default: 3e-4).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="torch DataLoader workers (default: 2).",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Fraction of images held out for validation when the dataset has no "
        "train//val split (default: 0.2). Ignored if <data-dir>/train and val exist.",
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Freeze the backbone and train only the new classification head.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Do not load ImageNet-pretrained weights (train from scratch).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/model.pt"),
        help="Where to write the checkpoint (default: models/model.pt).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)."
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Training pipeline. Imports torch lazily.
# ---------------------------------------------------------------------------


def build_dataloaders(
    data_dir: Path,
    backbone: str,
    *,
    batch_size: int,
    num_workers: int,
    val_split: float,
    seed: int,
) -> Tuple["Any", "Any", List[str], Dict[int, str]]:
    """Construct train/val DataLoaders and the label index.

    Supports both the split layout (``data_dir/train``, ``data_dir/val``) and
    the flat layout (classes directly under ``data_dir``). For the flat layout
    the data is split randomly but stratified-by-directory using torch's
    ``random_split``.
    """
    import torch  # type: ignore
    from torch.utils.data import DataLoader, random_split
    from torchvision import datasets  # type: ignore

    from .transforms import build_transforms

    torch.manual_seed(seed)
    train_t, eval_t = build_transforms(backbone)
    train_dir, val_dir = resolve_split_dirs(data_dir)

    if val_dir is not None:
        train_dataset = datasets.ImageFolder(str(train_dir), transform=train_t)
        val_dataset = datasets.ImageFolder(str(val_dir), transform=eval_t)
        if train_dataset.classes != val_dataset.classes:
            raise ValueError(
                "train/ and val/ classes differ: "
                f"{train_dataset.classes} vs {val_dataset.classes}"
            )
    else:
        full = datasets.ImageFolder(str(train_dir), transform=train_t)
        n_val = max(1, int(len(full) * val_split))
        n_train = len(full) - n_val
        generator = torch.Generator().manual_seed(seed)
        train_dataset, val_dataset = random_split(
            full, [n_train, n_val], generator=generator
        )
        # The flat-layout val split inherits the train transform; switch it to
        # the deterministic eval transform via a thin wrapper.
        val_dataset = _TransformOverride(val_dataset, eval_t)

    classes = sorted(train_dataset.classes if hasattr(train_dataset, "classes") else _flat_classes(train_dir))
    label_index = build_label_index(classes)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader, classes, label_index


class _TransformOverride:
    """Wrap a ``Subset`` so it applies a different transform than its parent."""

    def __init__(self, subset: Any, transform: Any) -> None:
        self._subset = subset
        self._transform = transform

    def __len__(self) -> int:
        return len(self._subset)

    def __getitem__(self, index: int):
        # ImageFolder stores (path, target); re-read the path to apply the new
        # transform instead of the parent's training transform.
        path, target = self._subset.dataset.samples[self._subset.indices[index]]
        from PIL import Image  # type: ignore

        with Image.open(path) as img:
            img = img.convert("RGB")
        return self._transform(img), target


def _flat_classes(root: Path) -> List[str]:
    from .dataset import discover_classes

    return discover_classes(root)


def train_one_epoch(
    model: Any,
    loader: Any,
    criterion: Any,
    optimizer: Any,
    scheduler: Any,
    device: Any,
) -> Tuple[float, float]:
    """Run a single training epoch. Returns ``(average_loss, accuracy)``."""
    import torch  # type: ignore

    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        running_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += images.size(0)
    return running_loss / max(total, 1), correct / max(total, 1)


def evaluate(
    model: Any,
    loader: Any,
    criterion: Any,
    device: Any,
) -> Tuple[float, float]:
    """Evaluate *model* on *loader*. Returns ``(average_loss, accuracy)``."""
    import torch  # type: ignore

    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            running_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += images.size(0)
    return running_loss / max(total, 1), correct / max(total, 1)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = parse_args(argv)

    if args.epochs < 1:
        raise SystemExit("--epochs must be >= 1")
    if not (0.0 < args.val_split < 1.0):
        raise SystemExit("--val-split must be in the open interval (0, 1)")

    import torch  # type: ignore

    from .model import (
        build_backbone,
        save_checkpoint,
        select_device,
        trainable_parameters,
    )

    device = select_device()
    print(f"[train] device={device} backbone={args.backbone} epochs={args.epochs}")

    train_loader, val_loader, classes, label_index = build_dataloaders(
        args.data_dir,
        args.backbone,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_split=args.val_split,
        seed=args.seed,
    )
    print(f"[train] classes={classes} ({len(classes)} total)")

    model = build_backbone(
        args.backbone,
        len(classes),
        pretrained=not args.no_pretrained,
        freeze=args.freeze_backbone,
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, math.ceil(len(train_loader)))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps_per_epoch
    )

    history: List[Dict[str, float]] = []
    best_val_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        dt = time.time() - t0
        print(
            f"[train] epoch {epoch:>2}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e} ({dt:.1f}s)"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        best_val_acc = max(best_val_acc, val_acc)

    labels_path = args.output.with_name("labels.json")
    save_checkpoint(
        model=model,
        backbone=args.backbone,
        classes=classes,
        path=args.output,
        train_config={
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "freeze_backbone": args.freeze_backbone,
            "pretrained": not args.no_pretrained,
            "seed": args.seed,
            "best_val_acc": best_val_acc,
            "history": history,
        },
    )
    save_labels(label_index, labels_path)
    print(f"[train] saved checkpoint -> {args.output}")
    print(f"[train] saved labels     -> {labels_path}")
    print(f"[train] best_val_acc={best_val_acc:.4f}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
