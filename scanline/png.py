"""A PNG writer: enough of the format to save a frame, in thirty lines."""

from __future__ import annotations

import zlib
from struct import pack


def _chunk(kind: bytes, data: bytes) -> bytes:
    return pack(">I", len(data)) + kind + data + pack(">I", zlib.crc32(kind + data))


def encode(width: int, height: int, rgba: bytes) -> bytes:
    """An 8-bit RGBA PNG from ``width * height * 4`` bytes, rows top to bottom."""
    if len(rgba) != width * height * 4:
        raise ValueError("pixel data does not match the image size")
    stride = width * 4
    rows = b"".join(b"\x00" + rgba[y * stride:(y + 1) * stride] for y in range(height))
    return b"".join([
        b"\x89PNG\r\n\x1a\n",
        _chunk(b"IHDR", pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)),
        _chunk(b"IDAT", zlib.compress(rows, 6)),
        _chunk(b"IEND", b""),
    ])
