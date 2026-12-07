"""The five types of the language, and where the host's values live.

A vector is nothing more than two or three ``f32`` components. The compiler
takes vectors apart as soon as the program is type-checked, so everything after
the checker deals in scalars only.
"""

from __future__ import annotations


class Type:
    __slots__ = ("name", "n")

    def __init__(self, name: str, n: int) -> None:
        self.name = name
        #: Number of scalar components: 1 for scalars, 2 or 3 for vectors, 0 for void.
        self.n = n

    def __repr__(self) -> str:
        return self.name


F32 = Type("f32", 1)
I32 = Type("i32", 1)
BOOL = Type("bool", 1)
VEC2 = Type("vec2", 2)
VEC3 = Type("vec3", 3)
#: The type of an ``if`` or a block that is used for its assignments, not a value.
VOID = Type("void", 0)

BY_NAME: dict[str, Type] = {t.name: t for t in (F32, I32, BOOL, VEC2, VEC3)}
VECTORS = (VEC2, VEC3)
#: Types made of ``f32`` components.
FLOATS = (F32, VEC2, VEC3)


def float_type(n: int) -> Type:
    """The float type with ``n`` components."""
    return {1: F32, 2: VEC2, 3: VEC3}[n]


# ── The uniform block ────────────────────────────────────────────────────────
#
# The host (a browser, the command line, a test) hands a frame's inputs to the
# compiled program through a small table of 32-bit slots at the start of linear
# memory. Slots 0 to 15 belong to the compiler; a program's own ``param``
# declarations are numbered from 16, in the order they are written.

SLOT_WIDTH = 0       # i32: frame width in pixels
SLOT_HEIGHT = 1      # i32: frame height in pixels
SLOT_TIME = 2        # f32: seconds
SLOT_MOUSE_X = 3     # f32: pointer, in the same coordinates as a pixel
SLOT_MOUSE_Y = 4
SLOT_JITTER_X = 5    # f32: sub-pixel offset, for anti-aliasing by accumulation
SLOT_JITTER_Y = 6
USER_SLOT_BASE = 16
MAX_SLOTS = 128

#: Linear-memory address of the uniform block, and of the first pixel.
UNIFORM_BASE = 0
FRAMEBUFFER_BASE = 1024
