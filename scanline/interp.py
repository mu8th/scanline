"""The reference interpreter: the program's meaning, executed the slow way.

This walks the checked syntax tree and computes one pixel at a time with the
arithmetic in :mod:`scanline.f32`. It does no optimization and shares no code
with the compiler's back half: not the IR, not the passes, not the code
generator. That independence is the point. When the compiler's WebAssembly and
this interpreter agree on every byte of a frame, two unrelated implementations
of the language have arrived at the same answer.

It is about a hundred thousand times slower than the compiled code, which is
fine: it only ever has to be right.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from . import ast, f32
from .checker import Binding, Checked
from .host import Frame
from .types import BOOL, F32, I32, SLOT_JITTER_X, SLOT_JITTER_Y, VEC3


class BudgetExceeded(Exception):
    """The program ran for more steps than the caller allowed."""


class _Break(Exception):
    pass


_FLOAT_ARITH: dict[str, Callable[[float, float], float]] = {
    "+": f32.fadd, "-": f32.fsub, "*": f32.fmul, "/": f32.fdiv,
}
_INT_ARITH: dict[str, Callable[[int, int], int]] = {
    "+": f32.iadd, "-": f32.isub, "*": f32.imul,
    "&": lambda a, b: a & b, "|": lambda a, b: a | b, "^": lambda a, b: a ^ b,
    "<<": f32.ishl, ">>": f32.ishr_s, ">>>": f32.ishr_u,
}
_COMPARE: dict[str, Callable[[Any, Any], bool]] = {
    "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b, "!=": lambda a, b: a != b,
}
_FLOAT_INTRINSICS: dict[str, Callable[..., float]] = {
    "sqrt": f32.fsqrt, "floor": f32.ffloor, "ceil": f32.fceil, "trunc": f32.ftrunc,
    "round": f32.fnearest, "abs": f32.fabs, "min": f32.fmin, "max": f32.fmax,
}
_INT_INTRINSICS: dict[str, Callable[..., int]] = {
    "abs": f32.iabs, "min": min, "max": max,
}


class Interpreter:
    """Evaluates a checked program for the pixels of one frame."""

    def __init__(self, checked: Checked, frame: Frame, budget: int | None = None) -> None:
        self.checked = checked
        self.frame = frame
        #: Steps left before :class:`BudgetExceeded`; None means no limit.
        self.budget = budget
        self.steps = 0
        self._consts: dict[int, Any] = {}
        width, height = f32.i2f(frame.width), f32.i2f(frame.height)
        self._resolution = (width, height)
        self._aspect = f32.fdiv(width, height)

    # ── A pixel ──────────────────────────────────────────────────────────

    def position(self, x: int, y: int) -> tuple[float, float]:
        """Where pixel (x, y) is in the program's coordinates.

        ``p.y`` runs from -1 at the bottom edge to 1 at the top; ``p.x`` uses
        the same unit, so it spans ``-aspect`` to ``aspect``. Pixels are sampled
        at their centres, moved by the frame's sub-pixel jitter.
        """
        width, height = self._resolution
        slots = self.frame.slots
        fx = f32.fadd(f32.fadd(f32.i2f(x), 0.5), slots[SLOT_JITTER_X])
        fy = f32.fadd(f32.fadd(f32.i2f(y), 0.5), slots[SLOT_JITTER_Y])
        px = f32.fdiv(f32.fsub(f32.fmul(2.0, fx), width), height)
        py = f32.fdiv(f32.fsub(height, f32.fmul(2.0, fy)), height)
        return px, py

    def color(self, x: int, y: int) -> tuple[float, float, float]:
        """The value ``pixel`` returns for pixel (x, y), before quantization."""
        entry = self.checked.entry
        return self.call(entry, [self.position(x, y)])

    def pixel(self, x: int, y: int) -> bytes:
        """The four bytes (R, G, B, 255) stored for pixel (x, y)."""
        return quantize(self.color(x, y))

    def render(self, y0: int = 0, y1: int | None = None) -> bytes:
        """Rows ``y0`` up to ``y1`` of the frame, as RGBA bytes."""
        y1 = self.frame.height if y1 is None else y1
        out = bytearray()
        for y in range(y0, y1):
            for x in range(self.frame.width):
                out += self.pixel(x, y)
        return bytes(out)

    # ── Functions and blocks ─────────────────────────────────────────────

    def call(self, fn: ast.FnDecl, args: list[Any]) -> Any:
        env: dict[Binding, Any] = {}
        for param, value in zip(fn.params, args, strict=True):
            env[param.binding] = value
        return self.block(fn.body, env)

    def block(self, block: ast.Block, env: dict[Binding, Any]) -> Any:
        for stmt in block.stmts:
            self.stmt(stmt, env)
        if block.tail is not None:
            return self.eval(block.tail, env)
        return None

    def stmt(self, stmt: ast.Stmt, env: dict[Binding, Any]) -> None:
        if isinstance(stmt, ast.Let):
            env[stmt.binding] = self.eval(stmt.init, env)
        elif isinstance(stmt, ast.Assign):
            value = self.eval(stmt.value, env)
            if stmt.component is None:
                env[stmt.binding] = value
            else:
                parts = list(env[stmt.binding])
                parts[stmt.component] = value
                env[stmt.binding] = tuple(parts)
        elif isinstance(stmt, ast.While):
            try:
                while self.eval(stmt.cond, env):
                    self.block(stmt.body, env)
            except _Break:
                pass
        elif isinstance(stmt, ast.For):
            i = self.eval(stmt.lo, env)
            hi = self.eval(stmt.hi, env)
            try:
                while i < hi:
                    self.tick()
                    env[stmt.binding] = i
                    self.block(stmt.body, env)
                    i = f32.iadd(i, 1)
            except _Break:
                pass
        elif isinstance(stmt, ast.Break):
            raise _Break
        elif isinstance(stmt, ast.ExprStmt):
            self.eval(stmt.expr, env)
        else:  # pragma: no cover
            raise AssertionError(stmt)

    def tick(self) -> None:
        self.steps += 1
        if self.budget is not None and self.steps > self.budget:
            raise BudgetExceeded

    # ── Expressions ──────────────────────────────────────────────────────

    def eval(self, expr: ast.Expr, env: dict[Binding, Any]) -> Any:
        self.tick()
        if isinstance(expr, ast.FloatLit | ast.IntLit | ast.BoolLit):
            return expr.value
        if isinstance(expr, ast.Name):
            return self.name(expr.binding, env)
        if isinstance(expr, ast.Binary):
            return self.binary(expr, env)
        if isinstance(expr, ast.Call):
            return self.call_expr(expr, env)
        if isinstance(expr, ast.Field):
            base = self.eval(expr.base, env)
            if len(expr.indices) == 1:
                return base[expr.indices[0]]
            return tuple(base[i] for i in expr.indices)
        if isinstance(expr, ast.Unary):
            value = self.eval(expr.operand, env)
            if expr.op == "!":
                return not value
            if expr.op == "~":
                return f32.wrap(~value)
            if expr.ty is I32:
                return f32.wrap(-value)
            if expr.ty is F32:
                return -value
            return tuple(-part for part in value)
        if isinstance(expr, ast.If):
            if self.eval(expr.cond, env):
                return self.block(expr.then, env)
            if expr.els is not None:
                return self.block(expr.els, env)
            return None
        if isinstance(expr, ast.Block):
            return self.block(expr, env)
        raise AssertionError(expr)  # pragma: no cover

    def name(self, binding: Binding, env: dict[Binding, Any]) -> Any:
        kind = binding.kind
        if kind in ("local", "argument"):
            return env[binding]
        if kind == "uniform":
            slots = self.frame.slots
            if binding.ty is VEC3:
                return tuple(slots[binding.slot:binding.slot + 3])
            if binding.ty is BOOL:
                return bool(slots[binding.slot])
            return slots[binding.slot]
        if kind == "const":
            key = id(binding)
            if key not in self._consts:
                self._consts[key] = self.eval(binding.value, {})  # type: ignore[arg-type]
            return self._consts[key]
        if binding.name == "time":
            return self.frame.slots[binding.slot]
        if binding.name == "mouse":
            return tuple(self.frame.slots[binding.slot:binding.slot + 2])
        if binding.name == "resolution":
            return self._resolution
        if binding.name == "aspect":
            return self._aspect
        raise AssertionError(binding.name)  # pragma: no cover

    def binary(self, expr: ast.Binary, env: dict[Binding, Any]) -> Any:
        # Both sides are always evaluated, `&&` and `||` included. Expressions
        # have no side effects, so the only thing this decides is cost, and the
        # compiled code has no branches here either.
        a = self.eval(expr.left, env)
        b = self.eval(expr.right, env)
        op = expr.op
        if op == "&&":
            return a and b
        if op == "||":
            return a or b
        if op in _COMPARE:
            return _COMPARE[op](a, b)
        if expr.ty is I32:
            return _INT_ARITH[op](a, b)
        fn = _FLOAT_ARITH[op]
        if expr.ty is F32:
            return fn(a, b)
        # A vector result: component by component, a scalar side repeated.
        n = expr.ty.n
        left = a if isinstance(a, tuple) else (a,) * n
        right = b if isinstance(b, tuple) else (b,) * n
        return tuple(fn(x, y) for x, y in zip(left, right, strict=True))

    def call_expr(self, expr: ast.Call, env: dict[Binding, Any]) -> Any:
        args = [self.eval(arg, env) for arg in expr.args]
        kind = expr.kind
        if kind == "construct":
            parts: list[float] = []
            for arg in args:
                if isinstance(arg, tuple):
                    parts.extend(arg)
                else:
                    parts.append(arg)
            if len(parts) == 1:
                parts = parts * expr.ty.n
            return tuple(parts)
        if kind == "cast":
            source = expr.args[0].ty
            value = args[0]
            if expr.ty is F32:
                if source is I32:
                    return f32.i2f(value)
                return (1.0 if value else 0.0) if source is BOOL else value
            if source is F32:
                return f32.f2i(value)
            return (1 if value else 0) if source is BOOL else value
        if kind == "intrinsic":
            apply = self.intrinsic(expr)
        else:
            fn = expr.target

            def apply(*scalars: Any) -> Any:
                return self.call(fn, list(scalars))

        if not expr.lift:
            return apply(*args)
        # A scalar function over vectors: once per component.
        return tuple(
            apply(*[arg[i] if isinstance(arg, tuple) else arg for arg in args])
            for i in range(expr.lift)
        )

    @staticmethod
    def intrinsic(expr: ast.Call) -> Callable[..., Any]:
        name = expr.target
        if name == "__bits":
            return f32.bits
        if name == "__from_bits":
            return f32.from_bits
        scalar = expr.args[0].ty
        if scalar is I32:
            return _INT_INTRINSICS[name]
        return _FLOAT_INTRINSICS[name]


def quantize(color: tuple[float, float, float]) -> bytes:
    """Three floats to the four bytes of a pixel.

    Each channel is clamped to 0..1, scaled to 0..255 and rounded to nearest.
    A NaN channel comes out as 0. The compiled frame loop performs exactly
    these operations, in this order.
    """
    out = bytearray(4)
    for i in range(3):
        v = f32.fmin(f32.fmax(color[i], 0.0), 1.0)
        out[i] = f32.f2i(f32.fadd(f32.fmul(v, 255.0), 0.5))
    out[3] = 255
    return bytes(out)
