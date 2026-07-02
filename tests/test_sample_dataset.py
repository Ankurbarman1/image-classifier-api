"""Smoke test: the bundled synthetic dataset is well-formed and loadable.

This is the canonical "green out of the box" test — it exercises the real
``data/sample`` directory tree shipped with the repo and the full label-index
pipeline, with zero heavy dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path

from classifier.dataset import discover_classes
from classifier.labels import build_label_index, invert_label_index

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = REPO_ROOT / "data" / "sample"


def test_bundled_sample_has_expected_classes() -> None:
    assert discover_classes(SAMPLE_DIR) == ["checkerboards", "circles", "stripes"]


def test_bundled_sample_has_multiple_images_per_class() -> None:
    for cls in discover_classes(SAMPLE_DIR):
        images = list((SAMPLE_DIR / cls).glob("*.png"))
        assert len(images) >= 5, f"class {cls!r} has too few sample images"


def test_label_index_round_trips_over_sample(tmp_path) -> None:
    classes = discover_classes(SAMPLE_DIR)
    idx = build_label_index(classes)
    assert idx == {0: "checkerboards", 1: "circles", 2: "stripes"}

    out = tmp_path / "labels.json"
    out.write_text(json.dumps({str(k): v for k, v in idx.items()}))
    assert invert_label_index(idx) == {
        "checkerboards": 0,
        "circles": 1,
        "stripes": 2,
    }
