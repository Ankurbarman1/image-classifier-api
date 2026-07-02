"""Unit tests for the upload validation helpers (no torch required)."""

from __future__ import annotations

import io
import struct
import zlib

import pytest

from classifier.validation import (
    InvalidImageUpload,
    sniff_mime,
    validate_content_type,
    validate_size,
    validate_upload,
)


# --- Minimal valid image payloads ------------------------------------------
def _png_bytes() -> bytes:
    """A 1x1 transparent PNG."""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = b"".join(
        [
            b"IHDR",
            struct.pack(">II", 1, 1),
            bytes([8, 6, 0, 0, 0]),  # 8-bit RGBA
        ]
    )
    ihdr_chunk = struct.pack(">I", len(ihdr) - 4) + ihdr
    ihdr_chunk += struct.pack(">I", zlib.crc32(ihdr) & 0xFFFFFFFF)
    raw = b"\x00\x00\x00\x00\x00"  # filter byte + one RGBA pixel
    comp = zlib.compress(raw)
    idat = b"IDAT" + comp
    idat_chunk = struct.pack(">I", len(comp)) + idat
    idat_chunk += struct.pack(">I", zlib.crc32(idat) & 0xFFFFFFFF)
    iend = b"IEND"
    iend_chunk = struct.pack(">I", 0) + iend + struct.pack(">I", zlib.crc32(iend) & 0xFFFFFFFF)
    return sig + ihdr_chunk + idat_chunk + iend_chunk


def _jpeg_bytes() -> bytes:
    return b"\xff\xd8\xff\xe0" + b"\x00" * 16  # SOI + APP0 marker + filler


def test_validate_content_type_accepts_known_mimes() -> None:
    assert validate_content_type("image/png") == "image/png"
    assert validate_content_type("IMAGE/JPEG") == "image/jpeg"


def test_validate_content_type_strips_parameters() -> None:
    assert validate_content_type("image/png; charset=binary") == "image/png"


def test_validate_content_type_rejects_unknown() -> None:
    with pytest.raises(InvalidImageUpload):
        validate_content_type("application/pdf")


def test_validate_content_type_rejects_missing() -> None:
    with pytest.raises(InvalidImageUpload):
        validate_content_type(None)


def test_validate_size_bounds() -> None:
    assert validate_size(5, 10) == 5
    with pytest.raises(InvalidImageUpload):
        validate_size(0, 10)
    with pytest.raises(InvalidImageUpload):
        validate_size(11, 10)


def test_sniff_mime_png_jpeg() -> None:
    assert sniff_mime(_png_bytes()) == "image/png"
    assert sniff_mime(_jpeg_bytes()) == "image/jpeg"
    assert sniff_mime(b"not an image") is None


def test_validate_upload_happy_path_png() -> None:
    data = _png_bytes()
    img = validate_upload(content_type="image/png", data=data, max_bytes=10_000)
    assert img.content_type == "image/png"
    assert img.size_bytes == len(data)


def test_validate_upload_rejects_size_overrun() -> None:
    with pytest.raises(InvalidImageUpload, match="limit"):
        validate_upload(content_type="image/png", data=_png_bytes(), max_bytes=2)


def test_validate_upload_rejects_mime_magic_mismatch() -> None:
    # Declares PNG but payload is a JPEG signature.
    with pytest.raises(InvalidImageUpload, match="magic bytes"):
        validate_upload(
            content_type="image/png", data=_jpeg_bytes(), max_bytes=10_000
        )


def test_validate_upload_skips_sniff_when_disabled() -> None:
    # With sniffing off, a mismatched signature is accepted (type only).
    img = validate_upload(
        content_type="image/png",
        data=_jpeg_bytes(),
        max_bytes=10_000,
        sniff=False,
    )
    assert img.content_type == "image/png"
