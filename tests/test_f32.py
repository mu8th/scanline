"""The arithmetic: each function must be the WebAssembly instruction it stands for."""

from __future__ import annotations

import math
from struct import pack, unpack

from scanline import f32

INF, NAN = math.inf, math.nan


def single(x: float) -> float:
    return unpack("<f", pack("<f", x))[0]


def test_rounding_to_single_precision():
    assert f32.f32(0.1) == single(0.1) != 0.1
    assert f32.f32(16777217.0) == 16777216.0          # ties go to the even neighbour
    assert f32.f32(3.5e38) == INF and f32.f32(-3.5e38) == -INF
    assert f32.f32(1e-46) == 0.0 and math.copysign(1.0, f32.f32(-1e-46)) == -1.0
    assert math.isnan(f32.f32(NAN))


def test_arithmetic_rounds_once_and_never_raises():
    assert f32.fadd(single(0.1), single(0.2)) == single(single(0.1) + single(0.2))
    assert f32.fmul(3.0e38, 10.0) == INF
    assert f32.fdiv(1.0, 0.0) == INF and f32.fdiv(-1.0, 0.0) == -INF
    assert f32.fdiv(1.0, -0.0) == -INF
    assert math.isnan(f32.fdiv(0.0, 0.0)) and math.isnan(f32.fsub(INF, INF))
    assert math.isnan(f32.fsqrt(-1.0)) and f32.fsqrt(4.0) == 2.0
    assert math.copysign(1.0, f32.fsqrt(-0.0)) == -1.0


def test_rounding_to_whole_numbers_keeps_the_sign_of_zero():
    assert f32.ffloor(-0.5) == -1.0 and f32.fceil(0.5) == 1.0 and f32.ftrunc(-1.7) == -1.0
    for function, value in ((f32.fceil, -0.5), (f32.ftrunc, -0.5), (f32.fnearest, -0.3),
                            (f32.ffloor, -0.0)):
        assert function(value) == 0.0 and math.copysign(1.0, function(value)) == -1.0
    # Halves round to the even neighbour, not away from zero.
    assert [f32.fnearest(x) for x in (0.5, 1.5, 2.5, -0.5, -1.5)] == [0.0, 2.0, 2.0, -0.0, -2.0]
    assert f32.ffloor(INF) == INF and math.isnan(f32.fnearest(NAN))


def test_min_and_max_follow_webassembly_not_python():
    assert math.isnan(f32.fmin(1.0, NAN)) and math.isnan(f32.fmax(NAN, 1.0))
    assert math.copysign(1.0, f32.fmin(0.0, -0.0)) == -1.0
    assert math.copysign(1.0, f32.fmax(-0.0, 0.0)) == 1.0
    assert f32.fmin(-INF, 3.0) == -INF and f32.fmax(2.0, 3.0) == 3.0


def test_conversions_saturate_instead_of_trapping():
    assert f32.f2i(3.99) == 3 and f32.f2i(-3.99) == -3
    assert f32.f2i(1e20) == 2147483647 and f32.f2i(-1e20) == -2147483648
    assert f32.f2i(NAN) == 0 and f32.f2i(INF) == 2147483647
    assert f32.i2f(16777217) == 16777216.0 and f32.i2f(-7) == -7.0
    assert f32.bits(1.0) == 0x3F800000 and f32.from_bits(0x40490FDB) == single(math.pi)
    assert f32.bits(-0.0) == -2147483648


def test_integers_wrap_at_32_bits():
    assert f32.iadd(2147483647, 1) == -2147483648
    assert f32.imul(65536, 65536) == 0 and f32.imul(-2147483648, -1) == -2147483648
    assert f32.ishl(1, 31) == -2147483648 and f32.ishl(1, 32) == 1      # the count is mod 32
    assert f32.ishr_s(-8, 1) == -4 and f32.ishr_u(-8, 1) == 0x7FFFFFFC
    assert f32.ishr_u(-1, 0) == -1 and f32.iabs(-2147483648) == -2147483648
