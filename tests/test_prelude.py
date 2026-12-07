"""The standard library, which is written in ScanLine: how close is it to libm?"""

from __future__ import annotations

import math
import random

import pytest

import scanline
from scanline.host import Frame
from scanline.interp import Interpreter


def evaluator(expression: str):
    program = scanline.frontend(
        "param a: f32 = 0.0; param b: f32 = 0.0;\n"
        f"fn pixel(p: vec2) -> vec3 {{ vec3({expression}) }}")

    def run(a: float, b: float = 0.0) -> tuple[float, float, float]:
        interpreter = Interpreter(program, Frame(program, 1, 1, params={"a": a, "b": b}))
        # The param is rounded to single precision on the way in; report what was used.
        return interpreter.color(0, 0)[0], interpreter.frame.slots[16], interpreter.frame.slots[17]

    return run


@pytest.mark.parametrize(("expression", "exact", "low", "high", "tolerance", "relative"), [
    ("sin(a)", math.sin, -40.0, 40.0, 2.5e-7, False),
    ("cos(a)", math.cos, -40.0, 40.0, 2.5e-7, False),
    ("sin(a)", math.sin, -4000.0, 4000.0, 2e-6, False),
    ("tan(a)", math.tan, -1.4, 1.4, 4e-6, False),
    ("atan(a)", math.atan, -60.0, 60.0, 3e-7, False),
    ("asin(a)", math.asin, -1.0, 1.0, 1e-6, False),
    ("acos(a)", math.acos, -1.0, 1.0, 1e-6, False),
    ("exp(a)", math.exp, -30.0, 30.0, 3e-7, True),
    ("log(a)", math.log, 1e-8, 1e8, 2e-6, False),
    ("log2(a)", math.log2, 1e-8, 1e8, 3e-6, False),
    ("tanh(a)", math.tanh, -8.0, 8.0, 3e-7, False),
    ("pow(a, 2.2)", lambda x: x ** 2.2, 0.01, 30.0, 2e-6, True),
])
def test_accuracy_against_libm(expression, exact, low, high, tolerance, relative):
    run = evaluator(expression)
    rng = random.Random(7)
    worst = 0.0
    for _ in range(1500):
        got, a, _ = run(rng.uniform(low, high))
        want = exact(a)
        error = abs(got - want)
        if relative:
            error /= abs(want)
        worst = max(worst, error)
    assert worst < tolerance, f"{expression}: worst error {worst:.3g}"


def test_atan2_knows_its_quadrants():
    run = evaluator("atan2(a, b)")
    rng = random.Random(11)
    for _ in range(600):
        y, x = rng.uniform(-9.0, 9.0), rng.uniform(-9.0, 9.0)
        got, y32, x32 = run(y, x)
        assert got == pytest.approx(math.atan2(y32, x32), abs=1e-6)
    assert run(1.0, 0.0)[0] == pytest.approx(math.pi / 2)
    assert run(-1.0, 0.0)[0] == pytest.approx(-math.pi / 2)
    assert run(0.0, 0.0)[0] == 0.0


def test_special_values():
    assert evaluator("exp(a)")(0.0)[0] == 1.0
    assert evaluator("exp(a)")(1000.0)[0] == math.inf
    assert evaluator("exp(a)")(-1000.0)[0] == 0.0
    assert math.isnan(evaluator("exp(a)")(math.nan)[0])
    assert evaluator("log(a)")(1.0)[0] == 0.0
    assert evaluator("log(a)")(0.0)[0] == -math.inf
    assert evaluator("log(a)")(math.inf)[0] == math.inf
    assert math.isnan(evaluator("log(a)")(-1.0)[0])
    # A subnormal: log has to rescale it before it can read the exponent.
    got, tiny, _ = evaluator("log(a)")(1e-42)
    assert got == pytest.approx(math.log(tiny), rel=1e-6)
    assert evaluator("pow(a, 0.5)")(0.0)[0] == 0.0


def test_shaping_functions():
    assert evaluator("fract(a)")(-1.25)[0] == 0.75
    assert evaluator("mod(a, 3.0)")(-1.0)[0] == 2.0
    assert evaluator("clamp(a, -1.0, 1.0)")(7.0)[0] == 1.0
    assert evaluator("mix(2.0, 4.0, a)")(0.25)[0] == 2.5
    assert evaluator("step(0.5, a)")(0.5)[0] == 1.0 and evaluator("step(0.5, a)")(0.49)[0] == 0.0
    assert evaluator("smoothstep(0.0, 2.0, a)")(1.0)[0] == 0.5
    assert [evaluator("sign(a)")(v)[0] for v in (-3.0, 0.0, 2.0)] == [-1.0, 0.0, 1.0]


def test_noise_is_smooth_bounded_and_repeatable():
    run = evaluator("noise(vec2(a, b))")
    rng = random.Random(3)
    for _ in range(300):
        x, y = rng.uniform(-50.0, 50.0), rng.uniform(-50.0, 50.0)
        here = run(x, y)[0]
        assert 0.0 <= here <= 1.0
        assert run(x, y)[0] == here
        assert abs(run(x + 1e-3, y)[0] - here) < 0.01   # no jumps between neighbours
    # At whole-number points noise is the lattice's own random value.
    assert run(3.0, 4.0)[0] == evaluator("rand(vec2(a, b))")(3.0, 4.0)[0]
    fractal = evaluator("fbm(vec2(a, b))")
    assert all(0.0 <= fractal(rng.uniform(-9, 9), rng.uniform(-9, 9))[0] < 1.0 for _ in range(100))


def lowbias32(x: int) -> int:
    """The hash the library implements (Chris Wellons's lowbias32), in plain Python."""
    x &= 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    return x ^ (x >> 16)


def test_hash_is_the_published_function():
    low = evaluator("f32(hash(i32(a)) & 0xffff)")
    high = evaluator("f32((hash(i32(a)) >>> 16) & 0xffff)")
    for n in (0, 1, 2, 12345, -7, 1 << 20, 16777215):
        want = lowbias32(n)
        assert low(float(n))[0] == want & 0xFFFF
        assert high(float(n))[0] == want >> 16
