"""The frame loop: the code around ``pixel`` that makes a picture of it.

A program only says what color one point is. Something has to walk the frame,
turn each pixel's column and row into the position the program expects, call
it, turn the color into bytes and store them. That something is built here,
directly in IR, as a function ``render(y0, y1)``::

    for y in y0 .. y1:
        for x in 0 .. width (step: 1, or 4 with SIMD):
            p = position of pixel (x, y)
            r, g, b = pixel(p)
            store the pixel at 1024 + 4 * ((y - y0) * width + x)

Writing the loop in IR rather than in hand-made WebAssembly is what lets the
optimizer work across it. Once ``pixel`` is inlined into the loop body, loop
invariant code motion sees that anything depending only on the time or the
params is the same for every pixel and moves it out of both loops, to be
computed once per call; anything depending only on the row moves out of the
column loop. A program never has to say "per frame" or "per row".

With ``lanes=4`` the column counter advances four pixels at a time and the
position uses ``x + lane`` (see :class:`scanline.ir.Lane`). The loop is still
scalar IR at this point; the vectorizer turns it into SIMD.
"""

from __future__ import annotations

from . import ir as I
from .types import (
    FRAMEBUFFER_BASE,
    SLOT_HEIGHT,
    SLOT_JITTER_X,
    SLOT_JITTER_Y,
    SLOT_WIDTH,
)

#: Opaque alpha in the high byte of a little-endian RGBA pixel.
ALPHA = -16777216  # 0xFF000000 as a signed 32-bit integer


def build_render(pixel: I.Function, lanes: int = 1) -> I.Function:
    """Build ``render(y0, y1)`` around the lowered ``pixel`` function."""
    assert lanes in (1, I.LANES)
    y0, y1 = I.Arg("i32", "y0"), I.Arg("i32", "y1")
    fn = I.Function("render", [y0, y1], [])

    block = fn.body

    def op(name: str, ty: str, *args: I.Value) -> I.Value:
        value = I.Op(name, ty, list(args))
        block.instrs.append(value)
        return value

    width = I.Uniform("i32", SLOT_WIDTH)
    height = I.Uniform("i32", SLOT_HEIGHT)
    wf = op("i2f", "f32", width)
    hf = op("i2f", "f32", height)

    rows = I.Loop()
    y = I.LoopVar("i32", rows, y0)
    rows.vars.append(y)
    block.instrs.append(rows)

    block = rows.head
    rows.cond = op("ilt", "bool", y, y1)

    block = rows.body
    # p.y runs from 1 at the top row to -1 at the bottom one.
    fy = op("fadd", "f32", op("fadd", "f32", op("i2f", "f32", y), I.fconst(0.5)),
            I.Uniform("f32", SLOT_JITTER_Y))
    py = op("fdiv", "f32", op("fsub", "f32", hf, op("fmul", "f32", I.fconst(2.0), fy)), hf)
    row = op("imul", "i32", op("isub", "i32", y, y0), width)

    cols = I.Loop()
    x = I.LoopVar("i32", cols, I.iconst(0))
    cols.vars.append(x)
    block.instrs.append(cols)
    y.next = op("iadd", "i32", y, I.iconst(1))

    block = cols.head
    cols.cond = op("ilt", "bool", x, width)

    block = cols.body
    column = op("iadd", "i32", x, I.Lane()) if lanes > 1 else x
    fx = op("fadd", "f32", op("fadd", "f32", op("i2f", "f32", column), I.fconst(0.5)),
            I.Uniform("f32", SLOT_JITTER_X))
    px = op("fdiv", "f32", op("fsub", "f32", op("fmul", "f32", I.fconst(2.0), fx), wf), hf)

    call = I.Call(pixel, [px, py])
    block.instrs.append(call)

    # Clamp to 0..1, scale to 0..255, round to nearest, pack as R, G, B, 255.
    channels = []
    for color in call.results:
        clamped = op("fmin", "f32", op("fmax", "f32", color, I.fconst(0.0)), I.fconst(1.0))
        channels.append(op("f2i", "i32", op("fadd", "f32", op("fmul", "f32", clamped,
                                                                I.fconst(255.0)), I.fconst(0.5))))
    red, green, blue = channels
    packed = op("ior", "i32",
                op("ior", "i32", red, op("ishl", "i32", green, I.iconst(8))),
                op("ior", "i32", op("ishl", "i32", blue, I.iconst(16)), I.iconst(ALPHA)))
    address = op("iadd", "i32", I.iconst(FRAMEBUFFER_BASE),
                 op("ishl", "i32", op("iadd", "i32", row, x), I.iconst(2)))
    block.instrs.append(I.Store(address, packed))
    x.next = op("iadd", "i32", x, I.iconst(lanes))
    return fn
