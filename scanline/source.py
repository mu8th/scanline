"""Source text, positions in it, and the one kind of error the compiler reports.

Every token and syntax node carries a :class:`Span`, a pair of character
offsets into the program text. Nothing downstream stores a line or a column:
they are computed from the offsets only when an error is shown, so the lexer
and parser never have to keep them in step.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Span:
    """A half-open range of character offsets, ``start <= offset < end``."""

    start: int
    end: int

    def to(self, other: Span) -> Span:
        """The smallest span covering this one and ``other``."""
        return Span(min(self.start, other.start), max(self.end, other.end))


#: Used for nodes the compiler makes up itself (the standard library, the frame loop).
NOWHERE = Span(0, 0)


class Source:
    """A program's text, and the arithmetic that turns an offset into a line."""

    def __init__(self, text: str, name: str = "<input>") -> None:
        self.text = text
        self.name = name
        self._line_starts = [0]
        for index, char in enumerate(text):
            if char == "\n":
                self._line_starts.append(index + 1)

    def line_col(self, offset: int) -> tuple[int, int]:
        """1-based line and column of a character offset."""
        offset = max(0, min(offset, len(self.text)))
        line = bisect_right(self._line_starts, offset) - 1
        return line + 1, offset - self._line_starts[line] + 1

    def line_text(self, line: int) -> str:
        """The text of a 1-based line, without its newline."""
        start = self._line_starts[line - 1]
        end = self._line_starts[line] - 1 if line < len(self._line_starts) else len(self.text)
        return self.text[start:end].rstrip("\r")


class CompileError(Exception):
    """A program the compiler cannot accept, with the place and a way forward.

    ``hint`` is one more sentence for the person at the keyboard: what to write
    instead. The message says what is wrong; the hint says what would be right.
    """

    def __init__(self, message: str, span: Span, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.span = span
        self.hint = hint

    def located(self, source: Source) -> dict:
        """The error as plain data for an editor: message, hint, 1-based range."""
        line, col = source.line_col(self.span.start)
        end_line, end_col = source.line_col(max(self.span.end, self.span.start + 1))
        return {
            "message": self.message,
            "hint": self.hint,
            "line": line,
            "col": col,
            "end_line": end_line,
            "end_col": end_col,
            "start": self.span.start,
            "end": max(self.span.end, self.span.start + 1),
        }

    def render(self, source: Source) -> str:
        """The error the way a terminal shows it, with the offending text underlined."""
        where = self.located(source)
        line, col = where["line"], where["col"]
        text = source.line_text(line)
        width = where["end_col"] - col if where["end_line"] == line else len(text) - col + 1
        gutter = f"{line:>4} | "
        out = [
            f"{source.name}:{line}:{col}: error: {self.message}",
            gutter + text,
            " " * (len(gutter) + col - 1) + "^" * max(1, width),
        ]
        if self.hint:
            out.append(f"       hint: {self.hint}")
        return "\n".join(out)
