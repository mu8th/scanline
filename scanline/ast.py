"""The syntax tree.

The parser builds these nodes and the type checker fills in the fields marked
"set by the checker". After checking, the tree is the program's meaning: the
reference interpreter runs it directly, and the lowering pass turns it into IR.
No later stage looks at the source text again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .source import Span

# ── Expressions ──────────────────────────────────────────────────────────────


@dataclass(slots=True, eq=False)
class Expr:
    span: Span
    #: The expression's type. Set by the checker.
    ty: Any = field(default=None, init=False)


@dataclass(slots=True, eq=False)
class IntLit(Expr):
    value: int = 0


@dataclass(slots=True, eq=False)
class FloatLit(Expr):
    value: float = 0.0


@dataclass(slots=True, eq=False)
class BoolLit(Expr):
    value: bool = False


@dataclass(slots=True, eq=False)
class Name(Expr):
    name: str = ""
    #: The binding this name refers to (a ``checker.Binding``). Set by the checker.
    binding: Any = field(default=None, init=False)


@dataclass(slots=True, eq=False)
class Unary(Expr):
    op: str = ""
    operand: Expr = None  # type: ignore[assignment]


@dataclass(slots=True, eq=False)
class Binary(Expr):
    op: str = ""
    left: Expr = None  # type: ignore[assignment]
    right: Expr = None  # type: ignore[assignment]


@dataclass(slots=True, eq=False)
class Call(Expr):
    name: str = ""
    args: list[Expr] = field(default_factory=list)
    name_span: Span = None  # type: ignore[assignment]
    #: What the call means: "construct", "cast", "intrinsic" or "function".
    kind: str = field(default="", init=False)
    #: The ``FnDecl`` (for "function") or the intrinsic's name. Set by the checker.
    target: Any = field(default=None, init=False)
    #: For a scalar function applied to vectors: how many components it maps over
    #: (0 when the call is not lifted). Set by the checker.
    lift: int = field(default=0, init=False)


@dataclass(slots=True, eq=False)
class Field(Expr):
    """A swizzle: ``v.x``, ``v.xy``, ``c.bgr``."""

    base: Expr = None  # type: ignore[assignment]
    name: str = ""
    #: Component indices picked, in order. Set by the checker.
    indices: tuple[int, ...] = field(default=(), init=False)


@dataclass(slots=True, eq=False)
class If(Expr):
    """``if`` is an expression. Used as a statement, its type is ``void``."""

    cond: Expr = None  # type: ignore[assignment]
    then: Block = None  # type: ignore[assignment]
    els: Block | None = None


# ── Statements ───────────────────────────────────────────────────────────────


@dataclass(slots=True, eq=False)
class Stmt:
    span: Span


@dataclass(slots=True, eq=False)
class Let(Stmt):
    name: str = ""
    declared: str | None = None
    init: Expr = None  # type: ignore[assignment]
    mutable: bool = False
    name_span: Span = None  # type: ignore[assignment]
    binding: Any = field(default=None, init=False)


@dataclass(slots=True, eq=False)
class Assign(Stmt):
    """``x = e``, ``x += e``, or one component: ``v.y = e``."""

    target: Expr = None  # type: ignore[assignment]
    op: str = "="
    value: Expr = None  # type: ignore[assignment]
    binding: Any = field(default=None, init=False)
    #: Component written by ``v.y = e``; None when the whole variable is assigned.
    component: int | None = field(default=None, init=False)


@dataclass(slots=True, eq=False)
class While(Stmt):
    cond: Expr = None  # type: ignore[assignment]
    body: Block = None  # type: ignore[assignment]


@dataclass(slots=True, eq=False)
class For(Stmt):
    """``for i in lo..hi { }``: ``i`` counts from ``lo`` up to, not including, ``hi``."""

    var: str = ""
    lo: Expr = None  # type: ignore[assignment]
    hi: Expr = None  # type: ignore[assignment]
    body: Block = None  # type: ignore[assignment]
    var_span: Span = None  # type: ignore[assignment]
    binding: Any = field(default=None, init=False)


@dataclass(slots=True, eq=False)
class Break(Stmt):
    pass


@dataclass(slots=True, eq=False)
class ExprStmt(Stmt):
    """An ``if`` used for its effect on variables. No other expression may stand alone."""

    expr: Expr = None  # type: ignore[assignment]


@dataclass(slots=True, eq=False)
class Block(Expr):
    """Statements, then optionally one last expression that is the block's value."""

    stmts: list[Stmt] = field(default_factory=list)
    tail: Expr | None = None


# ── Declarations ─────────────────────────────────────────────────────────────


@dataclass(slots=True, eq=False)
class ParamDecl:
    name: str
    type_name: str
    span: Span
    binding: Any = field(default=None, init=False)


@dataclass(slots=True, eq=False)
class FnDecl:
    name: str
    params: list[ParamDecl]
    return_type: str
    body: Block
    span: Span
    name_span: Span
    #: Parameter and return types. Set by the checker.
    param_types: tuple = field(default=(), init=False)
    ret: Any = field(default=None, init=False)
    #: True for functions from the standard library.
    builtin: bool = field(default=False, init=False)


@dataclass(slots=True, eq=False)
class UniformDecl:
    """``param name: f32 = 1.0 in 0.0..2.0;`` — a value the host can change per frame."""

    name: str
    type_name: str
    default: Expr
    lo: Expr | None
    hi: Expr | None
    span: Span
    name_span: Span
    binding: Any = field(default=None, init=False)


@dataclass(slots=True, eq=False)
class ConstDecl:
    name: str
    declared: str | None
    value: Expr
    span: Span
    name_span: Span
    binding: Any = field(default=None, init=False)


@dataclass(slots=True, eq=False)
class Program:
    functions: list[FnDecl] = field(default_factory=list)
    uniforms: list[UniformDecl] = field(default_factory=list)
    consts: list[ConstDecl] = field(default_factory=list)
