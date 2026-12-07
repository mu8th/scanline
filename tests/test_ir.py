"""The IR and the passes: each stage must compute what the stage before it did.

Everything here runs on the IR interpreter, so a failure points at one pass,
not at the WebAssembly generated afterwards.
"""

from __future__ import annotations

import pytest

import scanline
from scanline import ir as I
from scanline.driver import build_render
from scanline.irinterp import Machine
from scanline.lower import Lowering
from scanline.passes.dce import dce
from scanline.passes.inline import inline_all, inlined_size
from scanline.passes.licm import licm
from scanline.passes.simplify import simplify
from scanline.passes.unroll import unroll
from scanline.source import CompileError
from scanline.types import FRAMEBUFFER_BASE

from .programs import HEIGHT, PROGRAMS, WIDTH, reference


def draw(render: I.Function, frame) -> bytes:
    size = frame.width * frame.height * 4
    machine = Machine(frame.slots, bytearray(FRAMEBUFFER_BASE + size), max_iterations=5_000_000)
    machine.run(render, [0, frame.height])
    return bytes(machine.memory[FRAMEBUFFER_BASE:FRAMEBUFFER_BASE + size])


def lowered(checked) -> I.Function:
    return build_render(Lowering(checked).function(checked.entry))


def pixel_ir(body: str, extra: str = "") -> I.Function:
    checked = scanline.frontend(extra + "\nfn pixel(p: vec2) -> vec3 { " + body + " }")
    return Lowering(checked).function(checked.entry)


def ops(fn: I.Function) -> list[str]:
    return [instr.op for instr in I.walk(fn.body) if isinstance(instr, I.Op)]


def count(fn: I.Function, kind: type) -> int:
    return sum(1 for instr in I.walk(fn.body) if isinstance(instr, kind))


@pytest.mark.parametrize("name", PROGRAMS)
def test_lowering_and_every_pass_preserve_the_frame(name):
    checked, frame, expected = reference(PROGRAMS[name])
    render = lowered(checked)
    assert draw(render, frame) == expected, "lowering"
    steps = [("inline", inline_all), ("simplify", simplify), ("dce", dce), ("unroll", unroll),
             ("simplify", simplify), ("dce", dce), ("licm", licm), ("simplify", simplify),
             ("dce", dce)]
    for label, step in steps:
        step(render)
        assert draw(render, frame) == expected, label
    assert count(render, I.Call) == 0


def test_vectors_become_scalars_and_variables_become_phis():
    fn = pixel_ir("var v = vec3(p, 1.0); if p.x > 0.0 { v.y = 2.0; } v * 2.0")
    assert [a.name for a in fn.args] == ["p.x", "p.y"] and fn.result_types == ["f32"] * 3
    node = next(i for i in fn.body.instrs if isinstance(i, I.If))
    # Only the component that the branch assigned needs a phi.
    assert len(node.phis) == 1 and node.phis[0].ty == "f32"
    assert ops(fn).count("fmul") == 3


def test_a_loop_carries_exactly_the_variables_it_assigns():
    fn = pixel_ir("let k = p.x * 2.0; var s = 0.0; var t = 1.0; var i = 0; "
                  "while i < 4 { s += k; i += 1; } vec3(s, t, f32(i))")
    loop = next(i for i in fn.body.instrs if isinstance(i, I.Loop))
    assert sorted(v.ty for v in loop.vars) == ["f32", "i32"]   # s and i; not t, not k


def test_break_becomes_a_flag_and_a_guard():
    fn = pixel_ir("var s = 0.0; for i in 0..9 { if s > p.x { break; } s += 1.0; } vec3(s)")
    loop = next(i for i in fn.body.instrs if isinstance(i, I.Loop))
    assert [v.ty for v in loop.vars].count("bool") == 1          # the hidden "broke" variable
    guard = [i for i in loop.body.instrs if isinstance(i, I.If)]
    assert len(guard) == 2                                        # the `if`, then `if !broke`
    with pytest.raises(CompileError, match="inside an `if` that produces a value"):
        pixel_ir("var s = 0.0; while true { let a = if s > 1.0 { break; 1.0 } else { 2.0 }; "
                 "s += a; } vec3(s)")


def test_simplify_folds_reuses_and_only_applies_exact_identities():
    fn = pixel_ir("let a = (2.0 + 3.0) * p.x; let b = p.x * 5.0; let c = p.y * 1.0 + 0.0; "
                  "let d = p.y / 4.0; let e = 7 * 8; vec3(a - b, c, d + f32(e))")
    simplify(fn)
    dce(fn)
    listing = I.dump(fn)
    assert ops(fn).count("fmul") == 2          # a and b are one multiplication; d is another
    assert "fdiv" not in ops(fn)               # / 4.0 became * 0.25, which is exact
    assert "0.25" in listing and "56.0" in listing and "0.5" not in listing.replace("0.25", "")
    assert "fadd p.y, 0.0" in listing          # x + 0.0 is NOT x (it loses -0.0), so it stays


def test_simplify_resolves_constant_branches_and_selects_tiny_ones():
    fn = pixel_ir("let a = if 1.0 < 2.0 { p.x } else { sqrt(p.y) }; "
                  "let b = if p.x < 0.0 { -p.x } else { p.x }; "
                  "let c = if p.y < 0.0 { 1.0 / p.y } else { p.y }; vec3(a, b, c)")
    simplify(fn)
    dce(fn)
    assert "fsqrt" not in ops(fn)                         # the dead arm is gone
    assert ops(fn).count("select") == 1                   # b: one cheap operation per arm
    assert count(fn, I.If) == 1                           # c keeps its branch: a division is
    #                                                       never run before the test that skips it


def test_dead_code_goes_and_separates_two_loop_variables():
    fn = pixel_ir("var used = 0.0; var unused = 0.0; var n = 0; "
                  "while n < 5 { used += 1.0; unused += sqrt(p.y); n += 1; } vec3(used)")
    assert "fsqrt" in ops(fn)
    dce(fn)
    assert "fsqrt" not in ops(fn)
    loop = next(i for i in fn.body.instrs if isinstance(i, I.Loop))
    assert len(loop.vars) == 2                            # used and n; unused is gone


def test_unrolling_needs_a_trip_count_it_can_compute():
    fixed = pixel_ir("var s = 0.0; for i in 0..5 { s += p.x * f32(i); } vec3(s)")
    assert unroll(fixed) and count(fixed, I.Loop) == 0
    simplify(fixed)
    dce(fixed)
    assert sorted(set(ops(fixed))) == ["fadd", "fmul"]    # the counter and its test are gone
    by_data = pixel_ir("var s = 0.0; for i in 0..5 { if s > p.x { break; } s += 1.0; } vec3(s)")
    assert not unroll(by_data) and count(by_data, I.Loop) == 1
    by_param = pixel_ir("var s = 0.0; for i in 0..n { s += 1.0; } vec3(s)",
                        "param n: i32 = 3 in 0..8;")
    assert not unroll(by_param)
    long = pixel_ir("var s = 0.0; for i in 0..200 { s += 1.0; } vec3(s)")
    assert not unroll(long)
    empty = pixel_ir("var s = 1.0; for i in 4..4 { s = 9.0; } vec3(s)")
    assert unroll(empty) and count(empty, I.Loop) == 0


def test_nested_fixed_loops_unroll_together():
    fn = pixel_ir("var s = 0.0; for i in 0..3 { for j in 0..2 { s += p.x * f32(i * 2 + j); } } "
                  "vec3(s)")
    before = Machine([0] * 128).run(fn, [0.5, 0.25])
    assert unroll(fn) and count(fn, I.Loop) == 0
    assert Machine([0] * 128).run(fn, [0.5, 0.25]) == before


def test_invariant_code_moves_out_one_loop_at_a_time():
    checked = scanline.frontend(
        "fn pixel(p: vec2) -> vec3 { let per_frame = cos(time); let per_row = p.y * p.y; "
        "vec3(per_frame, per_row, p.x) }")
    render = lowered(checked)
    inline_all(render)
    simplify(render)
    dce(render)
    rows = next(i for i in render.body.instrs if isinstance(i, I.Loop))
    columns = next(i for i in rows.body.instrs if isinstance(i, I.Loop))
    before = (len(render.body.instrs), len(rows.body.instrs), len(columns.body.instrs))
    assert licm(render)
    after = (len(render.body.instrs), len(rows.body.instrs), len(columns.body.instrs))
    # The cosine (some twenty operations) now runs once per call, not once per pixel...
    assert after[0] > before[0] + 15 and after[2] < before[2] - 15
    hoisted = [i.op for i in render.body.instrs if isinstance(i, I.Op)]
    assert "fnearest" in hoisted and "fnearest" not in ops_in(columns)
    # ...and p.y * p.y once per row.
    assert "fmul" in [i.op for i in rows.body.instrs if isinstance(i, I.Op)]


def ops_in(loop: I.Loop) -> list[str]:
    return [i.op for block in (loop.head, loop.body) for i in I.walk(block) if isinstance(i, I.Op)]


def test_inlining_refuses_programs_that_would_explode():
    layers = "\n".join(
        f"fn f{i}(x: f32) -> f32 {{ f{i - 1}(x) + f{i - 1}(x + 1.0) * f{i - 1}(x * 2.0) }}"
        for i in range(1, 14))
    checked = scanline.frontend(
        "fn f0(x: f32) -> f32 { x * 0.5 }\n" + layers
        + "\nfn pixel(p: vec2) -> vec3 { vec3(f13(p.x)) }")
    render = lowered(checked)
    assert inlined_size(render) > 1_000_000
    with pytest.raises(CompileError, match="too large"):
        inline_all(render)


def test_the_listing_is_readable_and_stable():
    fn = pixel_ir("var s = 0.0; for i in 0..3 { s += p.x; } vec3(s)")
    listing = I.dump(fn)
    assert listing.splitlines()[0] == "fn pixel(p.x: f32, p.y: f32) -> (f32, f32, f32) {"
    assert listing.splitlines()[1:8] == [
        "  loop (v0: f32 = 0.0, v1: i32 = 0) {",
        "    v2: bool = ilt v1, 3",
        "    while v2",
        "    v3: f32 = fadd v0, p.x",
        "    v4: i32 = iadd v1, 1",
        "    next v0 <- v3, v1 <- v4",
        "  }",
    ]
    assert I.dump(fn) == listing


def test_frames_of_any_size_and_band(tmp_path):
    checked, frame, expected = reference(PROGRAMS["rings"], width=WIDTH, height=HEIGHT)
    render = lowered(checked)
    size = WIDTH * 3 * 4
    machine = Machine(frame.slots, bytearray(FRAMEBUFFER_BASE + size))
    machine.run(render, [2, 5])                             # rows 2, 3, 4 only
    assert bytes(machine.memory[FRAMEBUFFER_BASE:FRAMEBUFFER_BASE + size]) == \
        expected[2 * WIDTH * 4:5 * WIDTH * 4]
