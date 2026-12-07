"""The type checker: what it accepts, what it refuses, and how it says so."""

from __future__ import annotations

import pytest

import scanline
from scanline import CompileError, Source, ast
from scanline.types import F32, I32, VEC2, VEC3


def check(body: str, extra: str = ""):
    return scanline.frontend(extra + "\nfn pixel(p: vec2) -> vec3 { " + body + " }")


def error(body: str, extra: str = "") -> CompileError:
    with pytest.raises(CompileError) as caught:
        check(body, extra)
    return caught.value


def test_integer_literals_bend_to_floats():
    checked = check("let a = p.x * 2; let b = 1 + p.y; let c: f32 = 3; vec3(a, b, c + 1)")
    lets = checked.entry.body.stmts
    assert [stmt.init.ty for stmt in lets] == [F32, F32, F32]
    assert isinstance(lets[0].init.right, ast.FloatLit) and lets[0].init.right.value == 2.0
    # A variable is never converted silently.
    bad = error("let n = 2; vec3(p.x * n)")
    assert "cannot apply `*` to f32 and i32" in bad.message
    assert "`n` is i32 because it was given a whole number" in bad.hint


def test_scalar_functions_map_over_vectors():
    checked = check("let a = sin(p); let b = mix(vec3(0.0), vec3(1.0), 0.5); "
                    "let c = max(a, 0.0); let d = floor(b); vec3(c, d.x)")
    a, b, c, d = (stmt.init for stmt in checked.entry.body.stmts)
    assert (a.ty, a.lift) == (VEC2, 2)
    assert (b.ty, b.lift) == (VEC3, 3)
    assert (c.ty, d.ty) == (VEC2, VEC3)
    bad = error("vec3(mix(p, vec3(1.0), 0.5))")
    assert "`mix` cannot be called with (vec2, vec3, f32)" in bad.message
    assert "maps over vectors of one size" in bad.hint


def test_overloads_are_picked_by_argument_types():
    checked = check("let a = dot(p, p); let b = length(vec3(p, 1.0)); let c = abs(-3); "
                    "let d = min(1, 2); let e = min(p.x, 2); vec3(a, b, f32(c + d) + e)")
    a, b, c, d, e = (stmt.init for stmt in checked.entry.body.stmts)
    assert a.target.param_types == (VEC2, VEC2) and b.target.param_types == (VEC3,)
    assert (c.ty, d.ty, e.ty) == (I32, I32, F32)


def test_swizzles():
    checked = check("let a = vec3(1.0, 2.0, 3.0); let b = a.zyx; let c = a.xz; let d = b.rg; "
                    "vec3(c, d.y)")
    _, b, c, d = (stmt.init for stmt in checked.entry.body.stmts)
    assert (b.indices, c.indices, d.indices) == ((2, 1, 0), (0, 2), (0, 1))
    assert "a vec2 has no `z` component" in error("vec3(p.z)").message
    assert "f32 has no components" in error("vec3(p.x.y)").message
    assert "not a component selection" in error("vec3(p.xw, 0.0)").message


@pytest.mark.parametrize(("body", "message", "hint"), [
    ("vec3(tmie)", "`tmie` is not defined", "did you mean `time`"),
    ("vec3(lenght(p))", "no function named `lenght`", "did you mean `length`"),
    ("let a = 1.0; a = 2.0; vec3(a)", "`a` was declared with `let`", "var a"),
    ("p = p * 2.0; vec3(p, 0.0)", "`p` is a function parameter", "copy it first"),
    ("time = 1.0; vec3(0.0)", "`time` is provided by the host", None),
    ("let a = 7 / 2; vec3(f32(a))", "integer division is not part of the language", "f32(a)"),
    ("if p.x { vec3(1.0) } else { vec3(0.0) }", "an `if` condition must be bool", None),
    ("if p.x > 0.0 { vec3(1.0) } else { 1.0 }", "different types: vec3 and f32", None),
    ("let a = if p.x > 0.0 { 1.0 }; vec3(a)", "without `else` cannot produce a value", "else"),
    ("vec3(p, 1.0, 2.0)", "vec3 needs 3 components, but 4 were given", None),
    ("vec3(p < p)", "cannot compare vec2 with vec2", "one component at a time"),
    ("break; vec3(0.0)", "`break` outside a loop", None),
    ("let a = p.x & 3; vec3(a)", "`&` works on i32 only", None),
    ("for i in 0.0..3 { } vec3(0.0)", "the start of a `for` range must be i32", "i32(...)"),
    ("while true { 1.0 } vec3(0.0)", "last expression is never used", None),
    ("var v = p; v.xy = 1.0; vec3(v, 0.0)", "assign one component at a time", None),
    ("vec3(__bits(p.x))", "internal to the standard library", None),
    ("p.x", "`pixel` returns vec3, but its last expression is f32", None),
    ("let a = vec3(0.0);", "must end with a value of type vec3", "without `;`"),
])
def test_errors_name_the_problem_and_the_way_out(body, message, hint):
    caught = error(body)
    assert message in caught.message
    if hint:
        assert caught.hint and hint in caught.hint


def test_recursion_is_refused_with_the_cycle():
    caught = error("vec3(a(p.x))", "fn a(x: f32) -> f32 { b(x) }\nfn b(x: f32) -> f32 { a(x) }")
    assert "recursion is not supported: a -> b -> a" in caught.message
    assert "rewrite it as a loop" in caught.hint


def test_params_and_constants():
    checked = check(
        "vec3(speed) * tone + f32(count) * LIMIT",
        "param speed: f32 = 1.5 in 0.0..2.0;\nparam count: i32 = 3 in 1..8;\n"
        "param on: bool = true;\nparam tone: vec3 = vec3(0.1, 0.2, 0.3);\n"
        "const LIMIT: f32 = sqrt(2.0) * PI;")
    described = [(u.name, u.ty.name, u.slot, u.lo, u.hi) for u in checked.uniforms]
    assert described == [("speed", "f32", 16, 0.0, 2.0), ("count", "i32", 17, 1, 8),
                         ("on", "bool", 18, None, None), ("tone", "vec3", 19, None, None)]
    assert "outside the range" in error("vec3(0.0)", "param a: f32 = 3.0 in 0.0..2.0;").message
    assert "expected a f32 literal" in error("vec3(0.0)", "param a: f32 = 1.0 + 1.0;").message
    assert "cannot depend on `time`" in error("vec3(0.0)", "const T: f32 = time;").message
    assert "already defined" in error("vec3(0.0)", "const PI: f32 = 3.0;").message


def test_the_entry_point_is_required_and_has_one_shape():
    with pytest.raises(CompileError, match="no `pixel` function"):
        scanline.frontend("fn f() -> f32 { 1.0 }")
    with pytest.raises(CompileError, match="one vec2 and return a vec3"):
        scanline.frontend("fn pixel(p: vec3) -> vec3 { p }")
    # The standard library cannot be redefined, but it can be overloaded.
    with pytest.raises(CompileError, match="already defined in the standard library"):
        scanline.frontend("fn sin(x: f32) -> f32 { x }\nfn pixel(p: vec2) -> vec3 { vec3(0.0) }")
    scanline.frontend("fn sin(x: i32) -> i32 { x }\nfn pixel(p: vec2) -> vec3 { vec3(0.0) }")


def test_an_error_renders_with_the_line_underlined():
    text = "fn pixel(p: vec2) -> vec3 {\n    vec3(lenght(p))\n}\n"
    with pytest.raises(CompileError) as caught:
        scanline.frontend(text, "demo.sl")
    shown = caught.value.render(Source(text, "demo.sl"))
    assert shown.splitlines()[0] == "demo.sl:2:10: error: there is no function named `lenght`"
    assert shown.splitlines()[2].strip() == "^^^^^^"
    assert "did you mean `length`?" in shown
