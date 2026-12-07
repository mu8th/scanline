"""The reference interpreter: the language's meaning, checked on small programs."""

from __future__ import annotations

import math

import pytest

import scanline
from scanline import f32
from scanline.host import Frame
from scanline.interp import BudgetExceeded, Interpreter, quantize


def value(body: str, extra: str = "", x: float = 0.0, y: float = 0.0, **params):
    """Run a program on one pixel whose `p` is (x, y); return what `pixel` returns."""
    program = scanline.frontend(
        "param x: f32 = 0.0; param y: f32 = 0.0;\n" + extra
        + "\nfn pixel(q: vec2) -> vec3 { let p = vec2(x, y); " + body + " }")
    frame = Frame(program, 4, 4, time=2.0, mouse=(0.25, -0.5), params={"x": x, "y": y, **params})
    return Interpreter(program, frame).color(0, 0)


def test_arithmetic_is_single_precision():
    r, g, b = value("vec3(0.1 + 0.2, 1.0 / 3.0, 16777216.0 + 1.0)")
    assert r == f32.fadd(f32.f32(0.1), f32.f32(0.2)) != 0.1 + 0.2
    assert g == f32.f32(1.0 / 3.0) and b == 16777216.0


def test_vectors_and_swizzles():
    assert value("let v = vec3(1.0, 2.0, 3.0); v.zyx * 2.0 - vec3(1.0)") == (5.0, 3.0, 1.0)
    assert value("var v = vec3(1.0); v.y = 5.0; v.z += 2.0; v") == (1.0, 5.0, 3.0)
    assert value("vec3(vec2(4.0, 5.0), 6.0).yzx") == (5.0, 6.0, 4.0)
    assert value("vec3(dot(vec2(1.0, 2.0), vec2(3.0, 4.0)), length(vec3(2.0, 3.0, 6.0)), 0.0)") \
        == (11.0, 7.0, 0.0)
    assert value("cross(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0))") == (0.0, 0.0, 1.0)


def test_loops_break_and_shadowing():
    assert value("var s = 0.0; for i in 0..5 { s += f32(i); } vec3(s)")[0] == 10.0
    assert value("var s = 0.0; for i in 3..3 { s = 9.0; } vec3(s)")[0] == 0.0
    assert value(
        "var n = 0; while true { n += 1; if n * n > 50 { break; } } vec3(f32(n))")[0] == 8.0
    # A break leaves only the innermost loop, and skips the rest of its body.
    assert value("""
        var total = 0.0;
        for i in 0..4 {
            for j in 0..10 {
                if j > i { break; }
                total += 1.0;
            }
            total += 100.0;
        }
        vec3(total)""")[0] == 410.0
    assert value("let a = 1.0; let a = a + 1.0; let b = if a > 1.5 { let a = 9.0; a } else { a }; "
                 "vec3(a, b, 0.0)") == (2.0, 9.0, 0.0)


def test_integers_and_conversions():
    assert value("vec3(f32(7 >> 1), f32(-7 >> 1), f32(-1 >>> 28))") == (3.0, -4.0, 15.0)
    assert value("vec3(f32(0x7fffffff + 1 < 0), f32(i32(3.9)), f32(i32(-3.9)))") == (1.0, 3.0, -3.0)
    assert value("vec3(f32(i32(1e20)), f32(i32(0.0 / 0.0)), f32(~5 & 0xff))") == (
        f32.i2f(2147483647), 0.0, 250.0)
    assert value(
        "vec3(f32(max(min(9, 4), abs(-2))), f32(hash(1) == hash(1)), 0.0)")[:2] == (4.0, 1.0)


def test_both_sides_of_a_logical_operator_are_bools():
    assert value("let a = x > 0.0 && y > 0.0; let b = x > 0.0 || y > 0.0; "
                 "vec3(f32(a), f32(b), f32(!a == b))", x=1.0, y=-1.0) == (0.0, 1.0, 1.0)


def test_host_inputs_and_params():
    assert value("vec3(time, mouse.x, mouse.y)") == (2.0, 0.25, -0.5)
    assert value("vec3(resolution, aspect)") == (4.0, 4.0, 1.0)
    extra = ("param k: i32 = 2 in 0..9; param on: bool = false; "
             "param c: vec3 = vec3(0.5, 0.25, 1.0);")
    assert value("if on { c * f32(k) } else { c }", extra) == (0.5, 0.25, 1.0)
    assert value("if on { c * f32(k) } else { c }", extra, on=True, k=4) == (2.0, 1.0, 4.0)
    program = scanline.frontend("fn pixel(p: vec2) -> vec3 { vec3(0.0) }")
    with pytest.raises(ValueError, match="unknown param"):
        Frame(program, 4, 4, params={"nope": 1.0})


def test_pixels_are_sampled_at_their_centres_with_y_up():
    program = scanline.frontend("fn pixel(p: vec2) -> vec3 { vec3(p, 0.0) }")
    interpreter = Interpreter(program, Frame(program, 8, 4))
    assert interpreter.color(0, 0) == (-1.75, 0.75, 0.0)       # top-left
    assert interpreter.color(7, 3) == (1.75, -0.75, 0.0)       # bottom-right
    shifted = Interpreter(program, Frame(program, 8, 4, jitter=(0.5, -0.5)))
    assert shifted.color(0, 0) == (-1.5, 1.0, 0.0)


def test_colors_become_bytes_by_clamping_and_rounding():
    assert quantize((0.0, 0.5, 1.0)) == bytes([0, 128, 255, 255])
    assert quantize((-3.0, 7.0, 0.002)) == bytes([0, 255, 1, 255])
    assert quantize((math.nan, math.inf, -math.inf)) == bytes([0, 255, 0, 255])


def test_a_runaway_program_is_stopped_by_its_budget():
    program = scanline.frontend(
        "fn pixel(p: vec2) -> vec3 { var n = 0; while true { n += 1; } vec3(0.0) }")
    interpreter = Interpreter(program, Frame(program, 4, 4), budget=5000)
    with pytest.raises(BudgetExceeded):
        interpreter.pixel(0, 0)
    assert interpreter.steps > 5000
