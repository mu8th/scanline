"""What every operation means, written once, in plain Python.

This module is the definition of ScanLine's arithmetic. The reference
interpreter evaluates programs with these functions, the optimizer folds
constants with them, and the test suite holds the generated WebAssembly to
them bit for bit. So each function here must agree exactly with the
WebAssembly instruction it stands for.

Python computes in 64-bit floats, the language in 32-bit ones. For addition,
subtraction, multiplication, division and square root that is not a problem:
computing in double precision and then rounding to single gives the same
answer as computing in single precision directly. A double has 53 bits of
significand, more than the 2 x 24 + 2 = 50 that make the second rounding
harmless (Figueroa, "When is double rounding innocuous?", 1995). That fact is
what lets twenty lines of ``struct`` calls stand in for IEEE 754 hardware.
"""

from __future__ import annotations

import math
from struct import Struct

_F = Struct("<f")
_I = Struct("<i")

INF = math.inf
NAN = math.nan


def f32(x: float) -> float:
    """Round a Python float to the nearest 32-bit float (ties to even)."""
    try:
        return _F.unpack(_F.pack(x))[0]
    except OverflowError:  # finite, but beyond the largest f32: rounds to infinity
        return INF if x > 0 else -INF


def wrap(x: int) -> int:
    """Reduce an integer to a signed 32-bit value, as hardware addition does."""
    return ((x + 0x8000_0000) & 0xFFFF_FFFF) - 0x8000_0000


# ── f32 ──────────────────────────────────────────────────────────────────────


def fadd(a: float, b: float) -> float:
    return f32(a + b)


def fsub(a: float, b: float) -> float:
    return f32(a - b)


def fmul(a: float, b: float) -> float:
    return f32(a * b)


def fdiv(a: float, b: float) -> float:
    if b == 0.0:
        if a == 0.0 or a != a:
            return NAN
        negative = (math.copysign(1.0, a) < 0) != (math.copysign(1.0, b) < 0)
        return -INF if negative else INF
    return f32(a / b)


def fneg(a: float) -> float:
    return -a


def fabs(a: float) -> float:
    return math.fabs(a)


def fsqrt(a: float) -> float:
    if a < 0.0:
        return NAN
    return f32(math.sqrt(a))  # sqrt(-0.0) is -0.0, as IEEE 754 says


def _whole(a: float, rounded: float) -> float:
    # A result of zero keeps the sign of the input: ceil(-0.5) is -0.0.
    return math.copysign(0.0, a) if rounded == 0.0 else rounded


def ffloor(a: float) -> float:
    if a != a or math.isinf(a):
        return a
    return _whole(a, float(math.floor(a)))


def fceil(a: float) -> float:
    if a != a or math.isinf(a):
        return a
    return _whole(a, float(math.ceil(a)))


def ftrunc(a: float) -> float:
    if a != a or math.isinf(a):
        return a
    return _whole(a, float(math.trunc(a)))


def fnearest(a: float) -> float:
    """Round to the nearest whole number, halves to the even neighbour."""
    if a != a or math.isinf(a):
        return a
    return _whole(a, float(round(a)))


def fmin(a: float, b: float) -> float:
    """WebAssembly's min: NaN if either is NaN, and -0.0 is below +0.0."""
    if a != a or b != b:
        return NAN
    if a == b:
        return a if math.copysign(1.0, a) < 0 else b
    return a if a < b else b


def fmax(a: float, b: float) -> float:
    if a != a or b != b:
        return NAN
    if a == b:
        return a if math.copysign(1.0, a) > 0 else b
    return a if a > b else b


def i2f(a: int) -> float:
    """i32 to f32. Above 2**24 not every integer has a float; round to nearest."""
    return f32(float(a))


def f2i(a: float) -> int:
    """f32 to i32: drop the fraction, clamp to the i32 range, NaN becomes 0.

    This is WebAssembly's saturating conversion, chosen because it cannot trap.
    """
    if a != a:
        return 0
    if a >= 2147483648.0:
        return 2147483647
    if a <= -2147483648.0:
        return -2147483648
    return int(a)


def bits(a: float) -> int:
    """The 32 bits of a float, read as an integer."""
    return _I.unpack(_F.pack(a))[0]


def from_bits(a: int) -> float:
    """The float whose 32 bits are this integer's."""
    return _F.unpack(_I.pack(a))[0]


# ── i32 ──────────────────────────────────────────────────────────────────────


def iadd(a: int, b: int) -> int:
    return wrap(a + b)


def isub(a: int, b: int) -> int:
    return wrap(a - b)


def imul(a: int, b: int) -> int:
    return wrap(a * b)


def ishl(a: int, b: int) -> int:
    return wrap(a << (b & 31))


def ishr_s(a: int, b: int) -> int:
    """Shift right, copying the sign bit in (``>>``)."""
    return a >> (b & 31)


def ishr_u(a: int, b: int) -> int:
    """Shift right, shifting zeros in (``>>>``)."""
    return wrap((a & 0xFFFF_FFFF) >> (b & 31))


def iabs(a: int) -> int:
    return wrap(-a) if a < 0 else a


# ── One table for everyone ───────────────────────────────────────────────────
#
# Keyed by IR opcode. The IR interpreter and the constant folder look
# operations up here; the syntax-tree interpreter calls the functions above
# directly. Booleans are Python bools throughout.

OPS: dict[str, object] = {
    "fadd": fadd, "fsub": fsub, "fmul": fmul, "fdiv": fdiv,
    "fneg": fneg, "fabs": fabs, "fsqrt": fsqrt,
    "ffloor": ffloor, "fceil": fceil, "ftrunc": ftrunc, "fnearest": fnearest,
    "fmin": fmin, "fmax": fmax,
    "feq": lambda a, b: a == b, "fne": lambda a, b: a != b,
    "flt": lambda a, b: a < b, "fle": lambda a, b: a <= b,
    "fgt": lambda a, b: a > b, "fge": lambda a, b: a >= b,
    "i2f": i2f, "f2i": f2i, "fbits": bits, "ibits": from_bits,
    "iadd": iadd, "isub": isub, "imul": imul,
    "iand": lambda a, b: a & b, "ior": lambda a, b: a | b, "ixor": lambda a, b: a ^ b,
    "ishl": ishl, "ishr_s": ishr_s, "ishr_u": ishr_u,
    "ieq": lambda a, b: a == b, "ine": lambda a, b: a != b,
    "ilt": lambda a, b: a < b, "ile": lambda a, b: a <= b,
    "igt": lambda a, b: a > b, "ige": lambda a, b: a >= b,
    "band": lambda a, b: a and b, "bor": lambda a, b: a or b, "bnot": lambda a: not a,
    "beq": lambda a, b: a == b, "bne": lambda a, b: a != b,
    "b2i": lambda a: 1 if a else 0,
    "select": lambda c, a, b: a if c else b,
}
