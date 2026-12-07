"""The contract between a compiled program and whatever runs it.

A ScanLine program never asks its host for anything: it has no imports. The
host writes a frame's inputs into the uniform block, calls ``render``, and
reads pixels back out of linear memory. This module is that contract in Python,
shared by the reference interpreter, the tests and the command line. The
browser runtime does the same thing with two typed arrays.

    address 0 ......... uniform block, 128 slots of 4 bytes (types.SLOT_*)
    address 1024 ...... pixels, 4 bytes each (R, G, B, 255), rows top to bottom

``render(y0, y1)`` draws rows ``y0`` up to ``y1`` and stores them starting at
address 1024, so a worker that draws one band of the frame needs memory for
that band only.
"""

from __future__ import annotations

from struct import pack

from .checker import Checked
from .f32 import f32
from .types import (
    BOOL,
    F32,
    I32,
    MAX_SLOTS,
    SLOT_HEIGHT,
    SLOT_JITTER_X,
    SLOT_JITTER_Y,
    SLOT_MOUSE_X,
    SLOT_MOUSE_Y,
    SLOT_TIME,
    SLOT_WIDTH,
    VEC3,
)


class Frame:
    """One frame's inputs: the size, the clock, the pointer and the params."""

    def __init__(self, checked: Checked, width: int, height: int, time: float = 0.0,
                 mouse: tuple[float, float] = (0.0, 0.0),
                 jitter: tuple[float, float] = (0.0, 0.0),
                 params: dict[str, object] | None = None) -> None:
        if not (1 <= width <= 8192 and 1 <= height <= 8192):
            raise ValueError("width and height must be between 1 and 8192")
        self.width = width
        self.height = height
        #: slot -> value. Integer slots hold ints, float slots hold rounded floats.
        self.slots: list[int | float] = [0] * MAX_SLOTS
        self.is_float = [False] * MAX_SLOTS
        self.slots[SLOT_WIDTH] = width
        self.slots[SLOT_HEIGHT] = height
        for slot, value in ((SLOT_TIME, time), (SLOT_MOUSE_X, mouse[0]), (SLOT_MOUSE_Y, mouse[1]),
                            (SLOT_JITTER_X, jitter[0]), (SLOT_JITTER_Y, jitter[1])):
            self.slots[slot] = f32(float(value))
            self.is_float[slot] = True
        given = dict(params or {})
        for uniform in checked.uniforms:
            value = given.pop(uniform.name, uniform.default)
            if uniform.ty is VEC3:
                parts = tuple(value)  # type: ignore[arg-type]
                if len(parts) != 3:
                    raise ValueError(f"param {uniform.name} needs three numbers")
            else:
                parts = tuple(value) if isinstance(value, tuple | list) else (value,)
                if len(parts) != 1:
                    raise ValueError(f"param {uniform.name} needs one value")
            for offset, part in enumerate(parts):
                slot = uniform.slot + offset
                if uniform.ty in (F32, VEC3):
                    self.slots[slot] = f32(float(part))
                    self.is_float[slot] = True
                elif uniform.ty is I32:
                    self.slots[slot] = int(part)
                elif uniform.ty is BOOL:
                    self.slots[slot] = 1 if part else 0
        if given:
            raise ValueError(f"unknown param {sorted(given)[0]!r}")

    def block(self) -> bytes:
        """The uniform block as the bytes to copy to address 0."""
        return b"".join(
            pack("<f", value) if is_float else pack("<i", value)
            for value, is_float in zip(self.slots, self.is_float, strict=True)
        )
