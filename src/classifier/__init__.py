"""image-classifier-api — transfer-learning image classifier with a FastAPI serving layer.

The public submodules are intentionally split so that the non-torch pieces
(config, label mapping, dataset discovery, request validation) can be imported
and unit-tested without PyTorch installed. The torch/torchvision-dependent code
(model building, training loop, inference server) imports torch lazily so that
``import classifier`` never hard-requires the heavy stack.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
