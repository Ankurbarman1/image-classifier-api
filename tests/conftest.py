"""Pytest bootstrap: make the ``src`` layout importable without an install.

This keeps ``pytest`` green out of the box on a fresh clone (before
``pip install -e .``) and is independent of pytest-version-specific features.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for entry in (str(ROOT), str(SRC)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
