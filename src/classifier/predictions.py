"""Pure-Python prediction post-processing.

Given a vector of per-class scores (logits or probabilities) and a label index,
produce a ranked top-k list of ``(class_name, score)`` pairs. Operating on plain
``list[float]`` keeps this fully unit-testable without torch; the serving layer
converts model tensors into a flat list before calling in.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from .labels import LabelIndex

Prediction = Tuple[str, float]


def softmax(logits: Sequence[float]) -> List[float]:
    """Numerically-stable softmax over a sequence of logits.

    Implemented here so the inference path can compute probabilities without a
    numpy/torch dependency in the common single-row case.
    """
    if not logits:
        return []
    mx = max(logits)
    exps = [pow(2.718281828459045, x - mx) for x in logits]  # math.e, spelled out
    total = sum(exps)
    if total <= 0:
        raise ValueError("softmax denominator is non-positive; logits not finite?")
    return [e / total for e in exps]


def rank_top_k(
    scores: Sequence[float], labels: LabelIndex, top_k: int
) -> List[Prediction]:
    """Return the ``top_k`` ``(class_name, score)`` pairs sorted by score desc.

    Args:
        scores: One score per class, aligned with ``labels`` keys ``0..n-1``.
        labels: ``{class_id: class_name}`` mapping.
        top_k: Number of predictions to return. Clamped to ``[1, n_classes]``.

    Raises:
        ValueError: if ``scores`` and ``labels`` lengths disagree.
    """
    if len(scores) != len(labels):
        raise ValueError(
            f"got {len(scores)} scores for {len(labels)} labels"
        )
    k = max(1, min(top_k, len(labels)))
    indexed = sorted(
        ((labels[i], float(scores[i])) for i in range(len(labels))),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return indexed[:k]


def format_predictions(predictions: Sequence[Prediction]) -> List[dict]:
    """Render predictions as the JSON-friendly dicts returned by the API."""
    return [
        {"class": name, "confidence": round(conf, 6)} for name, conf in predictions
    ]


__all__ = ["softmax", "rank_top_k", "format_predictions", "Prediction"]
