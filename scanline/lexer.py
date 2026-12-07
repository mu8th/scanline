"""The lexer: program text to tokens.

A hand-written scanner, one pass, no regular expressions. It knows three
things the grammar depends on:

* ``0..8`` is a range of two integers, not the float ``0.`` followed by ``.8``.
  A float needs a digit on both sides of its point.
* Integer literals are 32-bit. ``0x846ca68b`` is a perfectly good hash constant
  even though it is above the largest signed value: it wraps, as in C.
* Comments nest nowhere and are dropped here, so the parser never sees them.
"""

from __future__ import annotations

from dataclasses import dataclass

from .source import CompileError, Source, Span

KEYWORDS = frozenset({
    "fn", "let", "var", "if", "else", "while", "for", "in", "return", "break",
    "true", "false", "param", "const",
})

# Longest first, so ">>>" is not read as ">>" then ">".
PUNCTUATION = (
    ">>>",
    "->", "..", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>", "+=", "-=", "*=", "/=",
    "(", ")", "{", "}", ",", ";", ":", ".", "+", "-", "*", "/", "<", ">", "=", "!",
    "&", "|", "^", "~", "%",
)

#: Longest program the compiler reads. A shader is a page of text, not a megabyte.
MAX_SOURCE_CHARS = 64_000


@dataclass(frozen=True, slots=True)
class Token:
    """One token. ``kind`` is ``"ident"``, ``"int"``, ``"float"``, ``"eof"``, or
    the keyword or punctuation itself (``"fn"``, ``"+="``)."""

    kind: str
    text: str
    span: Span
    value: int | float | None = None


def _wrap_i32(value: int) -> int:
    return ((value + 0x8000_0000) & 0xFFFF_FFFF) - 0x8000_0000


def tokenize(source: Source) -> list[Token]:
    """Every token of the program, ending with one ``eof`` token."""
    text = source.text
    if len(text) > MAX_SOURCE_CHARS:
        raise CompileError(
            f"the program is {len(text):,} characters; the limit is {MAX_SOURCE_CHARS:,}",
            Span(MAX_SOURCE_CHARS, len(text)),
        )
    tokens: list[Token] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in " \t\r\n":
            i += 1
            continue
        if c == "/" and text.startswith("//", i):
            end = text.find("\n", i)
            i = n if end < 0 else end
            continue
        if c == "/" and text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end < 0:
                raise CompileError("this comment is never closed", Span(i, i + 2),
                                   "end it with */")
            i = end + 2
            continue
        if c.isdigit():
            i = _number(text, i, tokens)
            continue
        if c.isalpha() or c == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            word = text[i:j]
            tokens.append(Token(word if word in KEYWORDS else "ident", word, Span(i, j)))
            i = j
            continue
        for mark in PUNCTUATION:
            if text.startswith(mark, i):
                tokens.append(Token(mark, mark, Span(i, i + len(mark))))
                i += len(mark)
                break
        else:
            raise CompileError(f"unexpected character {c!r}", Span(i, i + 1))
    tokens.append(Token("eof", "", Span(n, n)))
    return tokens


def _number(text: str, i: int, tokens: list[Token]) -> int:
    """Scan one numeric literal starting at ``i``; return the offset after it."""
    n = len(text)
    if text.startswith(("0x", "0X"), i):
        j = i + 2
        while j < n and text[j] in "0123456789abcdefABCDEF_":
            j += 1
        digits = text[i + 2:j].replace("_", "")
        if not digits:
            raise CompileError("a hex literal needs digits after 0x", Span(i, j))
        value = int(digits, 16)
        if value > 0xFFFF_FFFF:
            raise CompileError("this hex literal does not fit in 32 bits", Span(i, j))
        tokens.append(Token("int", text[i:j], Span(i, j), _wrap_i32(value)))
        return j

    j = i
    while j < n and (text[j].isdigit() or text[j] == "_"):
        j += 1
    is_float = False
    # A point makes a float only when a digit follows it: "0..8" is a range.
    if j + 1 < n and text[j] == "." and text[j + 1].isdigit():
        is_float = True
        j += 1
        while j < n and text[j].isdigit():
            j += 1
    if j < n and text[j] in "eE":
        k = j + 1
        if k < n and text[k] in "+-":
            k += 1
        if k < n and text[k].isdigit():
            is_float = True
            j = k
            while j < n and text[j].isdigit():
                j += 1
    if j < n and (text[j].isalpha() or text[j] == "_"):
        raise CompileError("a number runs straight into a name here", Span(i, j + 1),
                           "put a space or an operator between them")
    literal = text[i:j].replace("_", "")
    if is_float:
        tokens.append(Token("float", text[i:j], Span(i, j), float(literal)))
    else:
        value = int(literal)
        if value > 0xFFFF_FFFF:
            raise CompileError("this integer does not fit in 32 bits", Span(i, j),
                               "write it as a float (add .0) if you meant a real number")
        tokens.append(Token("int", text[i:j], Span(i, j), _wrap_i32(value)))
    return j
