"""ImageFolder-style dataset discovery utilities.

PyTorch's :class:`torchvision.datasets.ImageFolder` expects a directory layout
of the form::

    data_dir/
        class_a/
            img1.jpg
            img2.png
        class_b/
            img3.jpg

This module performs read-only structural checks against that layout using only
the standard library, so the data pipeline can be validated (and unit-tested)
before torch is ever imported. The actual tensor loading still happens in
:mod:`classifier.train` via torchvision.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from .config import ALLOWED_IMAGE_EXTENSIONS


def is_image_file(path: str | Path) -> bool:
    """Return ``True`` if *path* has a recognised image extension."""
    return Path(path).suffix.lower() in ALLOWED_IMAGE_EXTENSIONS


def list_images(directory: str | Path) -> List[Path]:
    """Return a sorted list of image files directly inside *directory*.

    Subdirectories are not descended into. Non-image files are ignored.
    """
    d = Path(directory)
    if not d.is_dir():
        return []
    return sorted(
        p
        for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
    )


def discover_classes(data_dir: str | Path) -> List[str]:
    """Return the sorted class names (immediate subdirs containing images).

    A subdirectory counts as a class only if it contains at least one image
    file directly within it. Hidden directories (leading ``.``) are skipped.

    Args:
        data_dir: Root of an ImageFolder-style dataset.

    Returns:
        Alphabetically sorted list of class names.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"data directory not found: {root}")
    classes: List[str] = []
    for child in root.iterdir():
        if not child.is_dir() or child.name.startswith("."):
            continue
        if list_images(child):
            classes.append(child.name)
    return sorted(classes)


def count_images(directory: str | Path) -> int:
    """Count image files directly inside *directory*."""
    return len(list_images(directory))


def resolve_split_dirs(data_dir: str | Path) -> Tuple[Path, Optional[Path]]:
    """Resolve train/validation directories for *data_dir*.

    Supports two common layouts:

    1. **Split layout** — ``data_dir/train`` and ``data_dir/val`` both exist.
       Returns ``(train_dir, val_dir)``.
    2. **Flat layout** — class folders live directly under *data_dir*. Returns
       ``(data_dir, None)``; the caller is responsible for creating a
       train/val split (see :mod:`classifier.train`).

    Raises:
        FileNotFoundError: if *data_dir* does not exist.
        ValueError: in split layout, if either split has zero classes.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"data directory not found: {root}")
    train_dir = root / "train"
    val_dir = root / "val"
    if train_dir.is_dir() and val_dir.is_dir():
        if not discover_classes(train_dir):
            raise ValueError(f"no image classes found under {train_dir}")
        if not discover_classes(val_dir):
            raise ValueError(f"no image classes found under {val_dir}")
        return train_dir, val_dir
    if not discover_classes(root):
        raise ValueError(
            f"no image classes found under {root}. Expected an ImageFolder-style "
            "layout (one subdirectory per class containing images)."
        )
    return root, None


def validate_image_folder(data_dir: str | Path) -> List[str]:
    """Validate an ImageFolder dataset and return its sorted class names.

    Performs consistency checks useful both at train time and for the bundled
    sample dataset smoke test:

    * The directory exists.
    * At least two classes are present (single-class data is meaningless for
      classification).
    * Every class has at least one image.

    Args:
        data_dir: Root of an ImageFolder-style dataset.

    Returns:
        Sorted class names.

    Raises:
        FileNotFoundError: if *data_dir* is missing.
        ValueError: on structural problems (see above).
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"data directory not found: {root}")
    classes = discover_classes(root)
    if len(classes) < 2:
        raise ValueError(
            f"expected >=2 image classes under {root}, found {len(classes)}: {classes}"
        )
    for cls in classes:
        if not count_images(root / cls):
            raise ValueError(f"class {cls!r} contains no images")
    return classes


__all__ = [
    "is_image_file",
    "list_images",
    "discover_classes",
    "count_images",
    "resolve_split_dirs",
    "validate_image_folder",
]
