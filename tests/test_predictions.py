"""Unit tests for prediction post-processing (no torch required)."""

from __future__ import annotations

import pytest

from classifier.labels import build_label_index
from classifier.predictions import format_predictions, rank_top_k, softmax


def test_softmax_sums_to_one() -> None:
    probs = softmax([0.0, 0.0, 0.0])
    assert len(probs) == 3
    assert pytest.approx(sum(probs), abs=1e-9) == 1.0
    assert probs == pytest.approx([1 / 3, 1 / 3, 1 / 3], abs=1e-6)


def test_softmax_empty() -> None:
    assert softmax([]) == []


def test_softmax_numerical_stability_with_large_logits() -> None:
    probs = softmax([1000.0, 1001.0, 1002.0])
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert pytest.approx(sum(probs), abs=1e-6) == 1.0
    assert probs[2] > probs[1] > probs[0]


def test_rank_top_k_orders_by_score_desc() -> None:
    labels = build_label_index(["a", "b", "c"])  # {0:a,1:b,2:c}
    ranked = rank_top_k([0.1, 0.5, 0.4], labels, top_k=3)
    assert [name for name, _ in ranked] == ["b", "c", "a"]


def test_rank_top_k_clamps_k() -> None:
    labels = build_label_index(["a", "b"])
    assert len(rank_top_k([0.2, 0.8], labels, top_k=10)) == 2
    assert len(rank_top_k([0.2, 0.8], labels, top_k=0)) == 1


def test_rank_top_k_length_mismatch_raises() -> None:
    labels = build_label_index(["a", "b"])
    with pytest.raises(ValueError):
        rank_top_k([0.1], labels, top_k=1)


def test_format_predictions_shape() -> None:
    out = format_predictions([("cat", 0.7), ("dog", 0.3)])
    assert out == [{"class": "cat", "confidence": 0.7}, {"class": "dog", "confidence": 0.3}]
