"""Pure-Python request validation for the inference API.

Kept separate from :mod:`classifier.serve` so that upload validation can be
unit-tested without FastAPI or torch. The FastAPI layer delegates here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .config import ALLOWED_IMAGE_MIME


@dataclass(frozen=True)
class UploadedImage:
    """Lightweight descriptor for a validated in-memory image upload."""

    filename: str
    content_type: str
    data: bytes

    @property
    def size_bytes(self) -> int:
        return len(self.data)


class InvalidImageUpload(ValueError):
    """Raised when an uploaded file fails size/type/magic-byte validation."""


def validate_content_type(content_type: Optional[str]) -> str:
    """Return a normalised ``content_type`` or raise :class:`InvalidImageUpload`."""
    if not content_type:
        raise InvalidImageUpload("missing Content-Type")
    # Tolerate ``image/jpeg; charset=...``-style parameters.
    mime = content_type.split(";", 1)[0].strip().lower()
    if mime not in ALLOWED_IMAGE_MIME:
        raise InvalidImageUpload(
            f"unsupported content type {content_type!r}; expected one of "
            f"{sorted(ALLOWED_IMAGE_MIME)}"
        )
    return mime


def validate_size(size_bytes: int, max_bytes: int) -> int:
    """Return *size_bytes* if within ``max_bytes``, else raise."""
    if size_bytes <= 0:
        raise InvalidImageUpload("uploaded file is empty")
    if size_bytes > max_bytes:
        raise InvalidImageUpload(
            f"uploaded file is {size_bytes} bytes; limit is {max_bytes} bytes"
        )
    return size_bytes


def sniff_mime(data: bytes) -> Optional[str]:
    """Return the MIME type inferred from magic bytes, or ``None`` if unknown.

    This is a defence-in-depth check: even if a client lies in ``Content-Type``,
    we refuse payloads whose leading bytes do not match a recognised image
    signature.
    """
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if len(data) >= 6 and data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return None


def validate_upload(
    *,
    content_type: Optional[str],
    data: bytes,
    max_bytes: int,
    sniff: bool = True,
) -> UploadedImage:
    """Validate an upload and return an :class:`UploadedImage`.

    Args:
        content_type: The ``Content-Type`` header from the request.
        data: Raw file bytes.
        max_bytes: Maximum accepted size in bytes.
        sniff: If ``True`` (default), verify the magic bytes agree with the
            declared ``content_type``.

    Raises:
        InvalidImageUpload: on any validation failure.
    """
    mime = validate_content_type(content_type)
    validate_size(len(data), max_bytes)
    if sniff:
        actual = sniff_mime(data)
        if actual is None:
            raise InvalidImageUpload("file does not contain a recognised image signature")
        if actual != mime:
            raise InvalidImageUpload(
                f"content type {mime!r} does not match magic bytes ({actual!r})"
            )
    return UploadedImage(
        filename="<upload>",  # filled in by the caller when available
        content_type=mime,
        data=data,
    )


__all__ = [
    "UploadedImage",
    "InvalidImageUpload",
    "validate_content_type",
    "validate_size",
    "sniff_mime",
    "validate_upload",
]
