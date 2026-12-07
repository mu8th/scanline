"""The parser: structure, precedence, and errors that say what to do."""

from __future__ import annotations

import pytest

from scanline import CompileError, Source, ast
from scanline.parser import parse


def body(text: str) -> ast.Block:
    return parse(Source("fn f() -> f32 { " + text + " }")).functions[0].body


def shape(expr: ast.Expr) -> object:
    """An expression as nested tuples, for comparing structure."""
    if isinstance(expr, ast.Binary):
        return (expr.op, shape(expr.left), shape(expr.right))
    if isinstance(expr, ast.Unary):
        return (expr.op, shape(expr.operand))
    if isinstance(expr, ast.Call):
        return (expr.name, *map(shape, expr.args))
    if isinstance(expr, ast.Field):
        return (".", shape(expr.base), expr.name)
    if isinstance(expr, ast.Name):
        return expr.name
    return expr.value  # type: ignore[attr-defined]


def test_precedence_follows_c():
    assert shape(body("a + b * c").tail) == ("+", "a", ("*", "b", "c"))
    assert shape(body("a * b + c").tail) == ("+", ("*", "a", "b"), "c")
    assert shape(body("a - b - c").tail) == ("-", ("-", "a", "b"), "c")
    assert shape(body("a < b && c || d").tail) == ("||", ("&&", ("<", "a", "b"), "c"), "d")
    assert shape(body("a | b ^ c & d << 1").tail) == (
        "|", "a", ("^", "b", ("&", "c", ("<<", "d", 1))))
    assert shape(body("-a.x * f(b, 2.0)").tail) == ("*", ("-", (".", "a", "x")), ("f", "b", 2.0))


def test_a_minus_sign_folds_into_a_literal():
    assert shape(body("-1.5").tail) == -1.5
    assert shape(body("-2147483648").tail) == -2147483648
    assert shape(body("a - 1").tail) == ("-", "a", 1)


def test_blocks_end_in_their_value():
    block = body("let a = 1.0; var b = a; b = b + 1.0; b")
    assert [type(s).__name__ for s in block.stmts] == ["Let", "Let", "Assign"]
    assert block.stmts[1].mutable and not block.stmts[0].mutable
    assert shape(block.tail) == "b"
    # `return e;` in last position is the same thing.
    assert shape(body("let a = 1.0; return a;").tail) == "a"


def test_if_is_an_expression_and_else_if_chains():
    tail = body("if a { 1.0 } else if b { 2.0 } else { 3.0 }").tail
    assert isinstance(tail, ast.If) and isinstance(tail.els.tail, ast.If)
    statement = body("if a { x = 1.0; } y").stmts[0]
    assert isinstance(statement, ast.ExprStmt)


def test_loops_and_compound_assignment():
    block = body("for i in 0..n + 1 { s += f32(i); } while s > 1.0 { s *= 0.5; break; } s")
    loop, spin = block.stmts
    assert isinstance(loop, ast.For) and shape(loop.hi) == ("+", "n", 1)
    assert loop.body.stmts[0].op == "+="
    assert isinstance(spin, ast.While) and isinstance(spin.body.stmts[1], ast.Break)


def test_declarations():
    program = parse(Source(
        "param speed: f32 = 1.0 in 0.0..2.0;\nconst K: i32 = 3;\n"
        "fn pixel(p: vec2) -> vec3 { vec3(0.0) }"))
    assert program.uniforms[0].name == "speed" and program.uniforms[0].hi.value == 2.0
    assert program.consts[0].declared == "i32"
    assert [p.type_name for p in program.functions[0].params] == ["vec2"]


@pytest.mark.parametrize(("text", "message", "hint"), [
    ("let a = 1.0 a", "expected `;`", None),
    ("a + 1.0 b", "expected `;`", "does nothing"),
    ("a + 1.0;", "never used", "does nothing"),
    ("return 1.0; let b = 2.0; b", "only allowed as the last statement", "no early return"),
    ("let a = 5 % 2; a", "`%` is not an operator", "mod(a, b)"),
    ("let a; a", "expected `=`", "starts with a value"),
    ("f(1.0 2.0)", "expected `)`", "separated by commas"),
    ("(1.0", "expected `)`", None),
])
def test_errors_say_what_to_write_instead(text, message, hint):
    with pytest.raises(CompileError) as caught:
        body(text)
    assert message in caught.value.message
    if hint:
        assert hint in caught.value.hint


def test_statements_do_not_belong_at_the_top_level():
    with pytest.raises(CompileError, match="expected `fn`, `param` or `const`"):
        parse(Source("let x = 1.0;"))
    with pytest.raises(CompileError, match="never closed"):
        parse(Source("fn f() -> f32 { 1.0"))


def test_deep_nesting_is_refused_not_crashed_on():
    text = "(" * 100 + "1.0" + ")" * 100
    with pytest.raises(CompileError, match="nested more than"):
        body(text)
