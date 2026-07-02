"""Class-index mapping helpers.

PyTorch ``ImageFolder`` assigns integer labels by sorting class (subdirectory)
names alphabetically. We persist that mapping to ``labels.json`` so the serving
layer can translate model logits back into human-readable class names without
re-inferring the order from disk.

This module is standard-library only and fully unit-testable without torch.
The on-disk format is JSON with string keys (JSON has no integer keys)::

    {"0": "cats", "1": "dogs", "2": "birds"}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

# Type aliases for readability.
LabelIndex = Dict[int, str]  # {class_id: class_name}
InverseIndex = Dict[str, int]  # {class_name: class_id}


def build_label_index(class_names: Mapping[str, object] | List[str]) -> LabelIndex:
    """Build a ``{index: name}`` mapping from class names.

    Class names are sorted alphabetically (mirroring ``ImageFolder`` semantics)
    before indices are assigned, so the same directory always yields the same
    mapping regardless of filesystem listing order.

    Args:
        class_names: Either an iterable of class names, or any mapping whose
            keys are class names (the values are ignored — e.g. you can pass
            ``ImageFolder.class_to_idx`` straight through).

    Returns:
        A dict mapping ``0..n-1`` to the sorted class names.
    """
    if isinstance(class_names, Mapping):
        names = list(class_names.keys())
    else:
        names = list(class_names)
    if any(not isinstance(n, str) or n == "" for n in names):
        raise ValueError("class names must be non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate class names: {names}")
    sorted_names = sorted(names)
    return {idx: name for idx, name in enumerate(sorted_names)}


def invert_label_index(mapping: LabelIndex) -> InverseIndex:
    """Return the inverse ``{class_name: class_id}`` mapping."""
    inverted = {name: idx for idx, name in mapping.items()}
    if len(inverted) != len(mapping):
        raise ValueError(f"duplicate names in label index: {mapping}")
    return inverted


def save_labels(mapping: LabelIndex, path: str | Path) -> Path:
    """Persist a label index to ``path`` as JSON (sorted by class id)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    serialisable = {str(idx): name for idx, name in sorted(mapping.items())}
    out.write_text(json.dumps(serialisable, indent=2, sort_keys=True), encoding="utf-8")
    return out


def load_labels(path: str | Path) -> LabelIndex:
    """Load a label index from JSON, coercing string keys back to ``int``.

    Args:
        path: Path to a ``labels.json`` file.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the JSON is malformed or keys are not integer-like.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"labels file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"labels file must contain a non-empty object: {p}")
    result: LabelIndex = {}
    for key, value in raw.items():
        try:
            idx = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"non-integer label key {key!r} in {p}") from exc
        if not isinstance(value, str) or value == "":
            raise ValueError(f"invalid label value for {key!r} in {p}: {value!r}")
        result[idx] = value
    return result


def to_response_pairs(
    mapping: LabelIndex, scores: List[float]
) -> List[Tuple[str, float]]:
    """Zip class names with per-class scores, validating length match.

    Useful for turning a model output vector into ``(name, score)`` pairs in a
    torch-free context (e.g. tests).
    """
    if len(mapping) != len(scores):
        raise ValueError(
            f"label index has {len(mapping)} classes but got {len(scores)} scores"
        )
    return [(mapping[i], float(scores[i])) for i in range(len(scores))]


__all__ = [
    "LabelIndex",
    "InverseIndex",
    "build_label_index",
    "invert_label_index",
    "save_labels",
    "load_labels",
    "to_response_pairs",
]
