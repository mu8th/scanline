"""The vectorizer: four lanes must compute what four runs of the scalar program do."""

from __future__ import annotations

import pytest

import scanline
from scanline import ir as I
from scanline.driver import build_render
from scanline.lower import Lowering
from scanline.passes.dce import dce
from scanline.passes.inline import inline_all
from scanline.passes.licm import licm
from scanline.passes.simplify import simplify
from scanline.passes.unroll import unroll
from scanline.vectorize import find_varying, vectorize

from .programs import PROGRAMS, reference
from .test_ir import draw


def simd_driver(checked, optimize: bool) -> I.Function:
    render = build_render(Lowering(checked).function(checked.entry), lanes=I.LANES)
    inline_all(render)
    if optimize:
        for step in (simplify, dce, unroll, simplify, dce, licm, simplify, dce):
            step(render)
    return render


@pytest.mark.parametrize("name", PROGRAMS)
@pytest.mark.parametrize("optimize", [False, True], ids=["as written", "optimized"])
def test_four_lanes_draw_the_same_frame(name, optimize):
    checked, frame, expected = reference(PROGRAMS[name])
    vector = vectorize(simd_driver(checked, optimize))
    assert draw(vector, frame) == expected, "vectorize"
    for step in (simplify, dce, licm, simplify, dce):
        step(vector)
    assert draw(vector, frame) == expected, "vector cleanup"


def program(body: str, extra: str = "") -> I.Function:
    checked = scanline.frontend(extra + "\nfn pixel(p: vec2) -> vec3 { " + body + " }")
    return simd_driver(checked, optimize=True)


def kinds(fn: I.Function) -> dict[str, int]:
    seen: dict[str, int] = {}
    for instr in I.walk(fn.body):
        if isinstance(instr, I.Op):
            key = instr.op + ("/v" if instr.is_vector else "")
            seen[key] = seen.get(key, 0) + 1
    return seen


def test_only_what_depends_on_the_column_becomes_a_vector():
    scalar = program("let frame = sin(time); let row = p.y * p.y; vec3(frame, row, p.x * p.x)")
    varying = find_varying(scalar)
    names = {v.op for v in varying if isinstance(v, I.Op)}
    assert "fnearest" not in names            # sin(time) is the same in every lane
    assert any(isinstance(v, I.Op) and v.op == "fmul" for v in varying)   # p.x * p.x is not
    vector = vectorize(scalar)
    found = kinds(vector)
    assert found.get("fnearest") == 1 and "fnearest/v" not in found
    assert found.get("fmul/v", 0) >= 1 and found.get("splat/v", 0) >= 1


def test_a_varying_branch_becomes_a_blend():
    vector = vectorize(program(
        "let a = if p.x > 0.0 { sqrt(p.x) + exp(p.x) } else { p.x * p.x }; vec3(a)"))
    ifs = [i for i in I.walk(vector.body) if isinstance(i, I.If)]
    # The cheap arm runs unconditionally; the expensive one only if some lane wants it.
    assert len(ifs) == 1 and ifs[0].cond.op == "any"
    assert "select/v" in kinds(vector)


def test_a_uniform_branch_stays_a_branch():
    vector = vectorize(program(
        "var c = vec3(p.x); if on { c = vec3(sqrt(abs(p.x)) + exp(p.x), 0.0, 1.0); } c",
        "param on: bool = false;"))
    ifs = [i for i in I.walk(vector.body) if isinstance(i, I.If)]
    assert len(ifs) == 1 and ifs[0].cond.ty == "bool" and not ifs[0].cond.is_vector
    assert all(phi.is_vector for phi in ifs[0].phis)


def test_a_loop_the_lanes_leave_at_different_times_carries_a_mask():
    vector = vectorize(program(
        "var z = p.x; var n = 0; while n < 50 && z < 4.0 { z = z * z + 0.3; n += 1; } "
        "vec3(z, f32(n), 0.0)"))
    loops = [i for i in I.walk(vector.body) if isinstance(i, I.Loop)]
    inner = loops[-1]
    assert [v.ty for v in inner.vars].count("mask") == 1
    assert inner.cond.op == "any"
    # Every carried value advances only in the lanes still running.
    assert all(v.next.op == "select" for v in inner.vars if v.ty != "mask")


def test_a_loop_every_lane_runs_equally_needs_no_mask():
    checked = scanline.frontend(
        "param n: i32 = 6 in 0..9;\n"
        "fn pixel(p: vec2) -> vec3 { var s = 0.0; for i in 0..n { s += p.x * f32(i); } vec3(s) }")
    vector = vectorize(simd_driver(checked, optimize=True))
    inner = [i for i in I.walk(vector.body) if isinstance(i, I.Loop)][-1]
    assert sorted(v.ty for v in inner.vars) == ["f32x4", "i32"]   # the counter stays scalar
    assert not inner.cond.is_vector and inner.cond.op == "ilt"


def test_a_shift_by_a_varying_count_goes_lane_by_lane():
    vector = vectorize(program("let k = i32(p.x * 9.0); vec3(f32((77 << (k & 7)) >>> 2))"))
    found = kinds(vector)
    assert found.get("extract") == 4 and found.get("pack/v") == 1   # << by a varying count
    assert found.get("ishr_u/v") == 1                               # >>> by a constant
