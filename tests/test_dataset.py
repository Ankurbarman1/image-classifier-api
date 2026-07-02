"""Unit tests for ImageFolder discovery (no torch required).

These exercise the bundled synthetic dataset under ``data/sample`` so the data
pipeline is smoke-tested on a concrete tree.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from classifier.dataset import (
    count_images,
    discover_classes,
    is_image_file,
    list_images,
    resolve_split_dirs,
    validate_image_folder,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = REPO_ROOT / "data" / "sample"


def test_is_image_file_extension_case_insensitive() -> None:
    assert is_image_file("a.JPG")
    assert is_image_file("a.png")
    assert not is_image_file("a.txt")
    assert not is_image_file("a.pdf")


def test_discover_classes_on_bundled_sample() -> None:
    classes = discover_classes(SAMPLE_DIR)
    assert classes == ["checkerboards", "circles", "stripes"]


def test_discover_classes_missing_dir(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_classes(tmp_path / "does-not-exist")


def test_count_images_per_class() -> None:
    for cls in discover_classes(SAMPLE_DIR):
        assert count_images(SAMPLE_DIR / cls) >= 2


def test_list_images_is_sorted_and_filtered(tmp_path) -> None:
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "b.png").write_bytes(b"")
    (tmp_path / "x" / "a.png").write_bytes(b"")
    (tmp_path / "x" / "ignore.txt").write_bytes(b"")
    paths = list_images(tmp_path / "x")
    assert [p.name for p in paths] == ["a.png", "b.png"]


def test_validate_image_folder_passes_on_sample() -> None:
    assert validate_image_folder(SAMPLE_DIR) == ["checkerboards", "circles", "stripes"]


def test_validate_image_folder_rejects_single_class(tmp_path) -> None:
    (tmp_path / "only").mkdir()
    (tmp_path / "only" / "a.png").write_bytes(b"")
    with pytest.raises(ValueError, match=">=2"):
        validate_image_folder(tmp_path)


def test_resolve_split_dirs_flat_layout_uses_root(tmp_path) -> None:
    for cls in ("a", "b"):
        d = tmp_path / cls
        d.mkdir()
        (d / "1.png").write_bytes(b"")
    train_dir, val_dir = resolve_split_dirs(tmp_path)
    assert train_dir == tmp_path
    assert val_dir is None


def test_resolve_split_dirs_split_layout(tmp_path) -> None:
    for split in ("train", "val"):
        for cls in ("a", "b"):
            d = tmp_path / split / cls
            d.mkdir(parents=True)
            (d / "1.png").write_bytes(b"")
    train_dir, val_dir = resolve_split_dirs(tmp_path)
    assert train_dir.name == "train"
    assert val_dir is not None and val_dir.name == "val"
