"""Generate a tiny synthetic ImageFolder-style dataset under ``data/sample``.

Creates three visually-distinct classes — ``circles``, ``stripes``,
``checkerboards`` — so the repo's directory structure is concrete and the data
loader can be smoke-tested without downloading anything. Each image is drawn
procedurally with randomised colour/position jitter so that a real (small)
classifier has something non-trivial to learn.

This is intentionally *not* a real dataset: accuracy numbers on it are
meaningless. Train on your own ImageFolder-style data for real results.

Usage::

    python -m classifier.generate_samples --out data/sample --per-class 12
"""

from __future__ import annotations

import argparse
import colorsys
import random
from pathlib import Path
from typing import List, Tuple

CLASSES: Tuple[str, ...] = ("circles", "stripes", "checkerboards")


def _hsv(h: float, s: float, v: float) -> Tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return int(r * 255), int(g * 255), int(b * 255)


def _draw_circles(draw, size: int, rng: random.Random) -> None:
    bg = _hsv(rng.random(), 0.2, 0.95)
    draw.rectangle([0, 0, size, size], fill=bg)
    for _ in range(rng.randint(3, 7)):
        radius = rng.randint(size // 12, size // 5)
        cx, cy = rng.randint(radius, size - radius), rng.randint(radius, size - radius)
        fill = _hsv(rng.random(), rng.uniform(0.6, 1.0), rng.uniform(0.7, 1.0))
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=fill)


def _draw_stripes(draw, size: int, rng: random.Random) -> None:
    hue = rng.random()
    y = 0
    flip = False
    while y < size:
        h = rng.randint(size // 10, size // 5)
        colour = _hsv(hue, 0.8, 0.4 if flip else 0.95)
        draw.rectangle([0, y, size, y + h], fill=colour)
        y += h
        flip = not flip
    if rng.random() < 0.5:  # occasionally rotate to vertical
        # NB: cheap vertical variant via horizontal then we just leave as-is;
        # real rotation kept out to avoid an extra dependency.
        pass


def _draw_checkerboard(draw, size: int, rng: random.Random) -> None:
    cells = rng.randint(4, 8)
    cell = size / cells
    hue_a, hue_b = rng.random(), (rng.random() + 0.5) % 1.0
    a = _hsv(hue_a, 0.7, 0.9)
    b = _hsv(hue_b, 0.7, 0.5)
    for r in range(cells):
        for c in range(cells):
            colour = a if (r + c) % 2 == 0 else b
            draw.rectangle(
                [c * cell, r * cell, (c + 1) * cell, (r + 1) * cell], fill=colour
            )


_DRAWERS = {
    "circles": _draw_circles,
    "stripes": _draw_stripes,
    "checkerboards": _draw_checkerboard,
}


def generate(
    out_dir: str | Path = "data/sample",
    *,
    per_class: int = 12,
    size: int = 128,
    seed: int = 42,
) -> List[Path]:
    """Write ``per_class`` images per class under ``out_dir``. Returns paths."""
    from PIL import Image, ImageDraw  # type: ignore

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    written: List[Path] = []
    for cls in CLASSES:
        cls_dir = root / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        drawer = _DRAWERS[cls]
        for i in range(per_class):
            img = Image.new("RGB", (size, size), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            drawer(draw, size, rng)
            target = cls_dir / f"{cls}_{i:03d}.png"
            img.save(target, format="PNG")
            written.append(target)
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/sample"))
    parser.add_argument("--per-class", type=int, default=12)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    paths = generate(args.out, per_class=args.per_class, size=args.size, seed=args.seed)
    print(f"wrote {len(paths)} images under {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
