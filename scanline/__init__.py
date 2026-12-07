"""ScanLine: a small shading language and an optimizing compiler for it.

A program is one function, ``pixel``, from a position on the screen to a
color. The compiler turns it into a WebAssembly module that fills a frame,
four pixels per instruction when asked to use SIMD.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from .checker import Checked, check
from .parser import parse
from .source import CompileError, Source

__version__ = "0.1.0"

__all__ = ["CompileError", "Source", "frontend", "prelude", "__version__"]


@cache
def prelude() -> Checked:
    """The standard library, parsed and checked once per process."""
    path = Path(__file__).with_name("prelude.sl")
    source = Source(path.read_text(encoding="utf-8"), "prelude.sl")
    try:
        return check(source, parse(source), builtin=True)
    except CompileError as error:  # pragma: no cover - a bug in the library itself
        raise RuntimeError("standard library: " + error.render(source)) from error


def frontend(text: str, name: str = "<input>") -> Checked:
    """Parse and type-check a program. Raises :class:`CompileError`."""
    source = Source(text, name)
    try:
        return check(source, parse(source), base=prelude())
    except RecursionError:
        from .source import Span

        raise CompileError("the program is nested too deeply to compile", Span(0, 0),
                           "split long expressions into `let` bindings") from None
