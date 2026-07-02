"""Unit tests for the label-index mapping logic (no torch required)."""

from __future__ import annotations

import json

import pytest

from classifier.labels import (
    build_label_index,
    invert_label_index,
    load_labels,
    save_labels,
    to_response_pairs,
)


def test_build_label_index_sorts_alphabetically() -> None:
    # Mirror ImageFolder semantics: indices follow sorted class names.
    idx = build_label_index(["zebra", "apple", "mango"])
    assert idx == {0: "apple", 1: "mango", 2: "zebra"}


def test_build_label_index_accepts_mapping_values() -> None:
    # Passing ImageFolder.class_to_idx through should still produce sorted order.
    idx = build_label_index({"zebra": 2, "apple": 0, "mango": 1})
    assert idx == {0: "apple", 1: "mango", 2: "zebra"}


def test_build_label_index_rejects_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        build_label_index(["cat", "cat", "dog"])


def test_build_label_index_rejects_empty_names() -> None:
    with pytest.raises(ValueError):
        build_label_index(["cat", ""])


def test_invert_label_index() -> None:
    inv = invert_label_index({0: "a", 1: "b"})
    assert inv == {"a": 0, "b": 1}


def test_save_and_load_round_trip(tmp_path) -> None:
    idx = build_label_index(["circles", "stripes", "checkerboards"])
    out = save_labels(idx, tmp_path / "labels.json")
    assert out.exists()
    # On disk, keys are JSON strings.
    disk = json.loads(out.read_text())
    assert set(disk.keys()) == {"0", "1", "2"}
    # On load, keys are coerced back to int.
    loaded = load_labels(out)
    assert loaded == idx
    assert all(isinstance(k, int) for k in loaded)


def test_load_labels_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_labels(tmp_path / "nope.json")


def test_load_labels_rejects_non_integer_key(tmp_path) -> None:
    bad = tmp_path / "labels.json"
    bad.write_text(json.dumps({"zero": "a"}))
    with pytest.raises(ValueError):
        load_labels(bad)


def test_to_response_pairs_length_mismatch() -> None:
    with pytest.raises(ValueError):
        to_response_pairs({0: "a", 1: "b"}, [0.1, 0.2, 0.3])
