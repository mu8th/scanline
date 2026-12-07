"""The lexer: the three things the grammar depends on it to get right."""

from __future__ import annotations

import pytest

from scanline import CompileError, Source
from scanline.lexer import tokenize


def kinds(text: str) -> list[str]:
    return [token.kind for token in tokenize(Source(text))][:-1]


def values(text: str) -> list:
    return [token.value for token in tokenize(Source(text)) if token.value is not None]


def test_a_range_of_integers_is_not_a_float():
    assert kinds("0..8") == ["int", "..", "int"]
    assert kinds("1.5..2") == ["float", "..", "int"]
    assert values("0..8") == [0, 8]


def test_floats_need_a_digit_after_the_point():
    assert values("1.0 0.25 3e2 1.5e-3 2E+1") == [1.0, 0.25, 300.0, 0.0015, 20.0]
    assert kinds("v.x") == ["ident", ".", "ident"]
    assert kinds("7.x") == ["int", ".", "ident"]


def test_integers_are_32_bit_and_wrap_like_c():
    assert values("2147483647 2147483648 0xffffffff 0x846ca68b") == [
        2147483647, -2147483648, -1, -2073254261]
    with pytest.raises(CompileError, match="32 bits"):
        tokenize(Source("4294967296"))
    with pytest.raises(CompileError, match="32 bits"):
        tokenize(Source("0x1ffffffff"))


def test_the_longest_operator_wins():
    assert kinds("a >>> b >> c >= d > e") == ["ident", ">>>", "ident", ">>", "ident", ">=",
                                               "ident", ">", "ident"]
    assert kinds("x += 1; y -> z") == ["ident", "+=", "int", ";", "ident", "->", "ident"]


def test_comments_are_dropped():
    assert kinds("a // to the end\nb /* over\nlines */ c") == ["ident", "ident", "ident"]
    with pytest.raises(CompileError, match="never closed"):
        tokenize(Source("a /* b"))


def test_keywords_are_their_own_kind():
    assert kinds("fn let var if else while for in return break true false param const") == [
        "fn", "let", "var", "if", "else", "while", "for", "in", "return", "break",
        "true", "false", "param", "const"]
    assert kinds("format lets") == ["ident", "ident"]


def test_errors_carry_the_place():
    with pytest.raises(CompileError) as caught:
        tokenize(Source("let x = 1;\nlet y = 2 $ 3;"))
    where = caught.value.located(Source("let x = 1;\nlet y = 2 $ 3;"))
    assert (where["line"], where["col"]) == (2, 11)
    with pytest.raises(CompileError, match="runs straight into a name"):
        tokenize(Source("12abc"))
