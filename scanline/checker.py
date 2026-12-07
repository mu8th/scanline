"""The type checker: gives every expression a type and every name a meaning.

After this pass the tree needs no more questions asked of it. Each ``Name``
points at its binding, each ``Call`` says whether it builds a vector, converts
a number, is a machine instruction or calls a function, and each compound
assignment has been rewritten as a plain one.

Three rules do most of the work:

* **Integer literals bend.** ``x * 2`` is fine when ``x`` is an ``f32``: the
  literal becomes ``2.0``. Variables never convert on their own; ``f32(i)``
  says so in the text.
* **Scalar functions lift.** Any function whose parameters and result are all
  ``f32`` may be called on vectors, and maps over their components, with scalar
  arguments repeated: ``mix(a, b, 0.5)`` works for three vectors' worth of
  ``a`` and ``b``. This is why the standard library defines ``sin`` once.
* **No recursion.** Calls form a tree, so every call can be inlined, and a
  program's running time is bounded by its loops alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import get_close_matches
from typing import Any

from . import ast
from .f32 import f32
from .source import CompileError, Source, Span
from .types import (
    BOOL,
    BY_NAME,
    F32,
    FLOATS,
    I32,
    MAX_SLOTS,
    SLOT_MOUSE_X,
    SLOT_TIME,
    USER_SLOT_BASE,
    VEC2,
    VEC3,
    VECTORS,
    VOID,
    Type,
    float_type,
)


@dataclass(eq=False, slots=True)
class Binding:
    """What a name refers to."""

    name: str
    ty: Type
    #: "local", "argument", "uniform", "const" or "builtin".
    kind: str
    mutable: bool = False
    #: First uniform slot, for "uniform" and slot-backed "builtin" bindings.
    slot: int = -1
    #: The initializer, for "const".
    value: ast.Expr | None = None
    #: True when an untyped ``let``/``var`` got ``i32`` from a bare integer literal.
    from_int_literal: bool = False


@dataclass(slots=True)
class Uniform:
    """One ``param`` declaration, as the host needs to know it."""

    name: str
    ty: Type
    slot: int
    default: tuple
    lo: float | int | None
    hi: float | int | None

    def to_dict(self) -> dict:
        return {"name": self.name, "type": self.ty.name, "slot": self.slot,
                "default": list(self.default), "min": self.lo, "max": self.hi}


@dataclass(slots=True)
class Checked:
    """A type-checked program: everything later stages need."""

    source: Source
    program: ast.Program
    #: Every function that can be called, the standard library's included.
    functions: dict[str, list[ast.FnDecl]]
    uniforms: list[Uniform]
    entry: ast.FnDecl
    globals: dict[str, Binding] = field(default_factory=dict)


# Machine operations the language exposes by name. Each maps onto one
# WebAssembly instruction; everything else is written in ScanLine itself.
INTRINSICS: dict[str, list[tuple[tuple[Type, ...], Type]]] = {
    "sqrt": [((F32,), F32)],
    "floor": [((F32,), F32)],
    "ceil": [((F32,), F32)],
    "trunc": [((F32,), F32)],
    "round": [((F32,), F32)],
    "abs": [((F32,), F32), ((I32,), I32)],
    "min": [((F32, F32), F32), ((I32, I32), I32)],
    "max": [((F32, F32), F32), ((I32, I32), I32)],
    # Bit casts, for the standard library's exp and log only (names starting
    # with two underscores are refused in user programs).
    "__bits": [((F32,), I32)],
    "__from_bits": [((I32,), F32)],
}

RESERVED = frozenset({"vec2", "vec3", "f32", "i32", "bool", *INTRINSICS})

_SWIZZLES = ("xyz", "rgb")


def _is_int_literal(expr: ast.Expr) -> bool:
    return isinstance(expr, ast.IntLit)


def _as_float(expr: ast.Expr) -> ast.FloatLit:
    assert isinstance(expr, ast.IntLit)
    lit = ast.FloatLit(expr.span, f32(float(expr.value)))
    lit.ty = F32
    return lit


class Checker:
    def __init__(self, source: Source, program: ast.Program, base: Checked | None,
                 builtin: bool = False) -> None:
        self.source = source
        self.program = program
        self.builtin = builtin
        self.functions: dict[str, list[ast.FnDecl]] = {}
        self.globals: dict[str, Binding] = {}
        if base is not None:
            self.functions = {name: list(group) for name, group in base.functions.items()}
            self.globals = dict(base.globals)
        else:
            self.globals = {
                "time": Binding("time", F32, "builtin", slot=SLOT_TIME),
                "mouse": Binding("mouse", VEC2, "builtin", slot=SLOT_MOUSE_X),
                "resolution": Binding("resolution", VEC2, "builtin"),
                "aspect": Binding("aspect", F32, "builtin"),
            }
        self.scopes: list[dict[str, Binding]] = []
        self.loop_depth = 0
        self.const_context = False
        self.current: ast.FnDecl | None = None
        #: caller -> [(callee, call span)], for the recursion check.
        self.calls: dict[int, list[tuple[ast.FnDecl, Span]]] = {}
        self.uniforms: list[Uniform] = []

    # ── Entry ────────────────────────────────────────────────────────────

    def run(self) -> Checked:
        for fn in self.program.functions:
            self.declare_function(fn)
        for decl in self.program.consts:
            self.declare_const(decl)
        next_slot = USER_SLOT_BASE
        for decl in self.program.uniforms:
            next_slot = self.declare_uniform(decl, next_slot)
        for fn in self.program.functions:
            self.check_function(fn)
        self.check_no_recursion()
        entry = None if self.builtin else self.find_entry()
        return Checked(self.source, self.program, self.functions, self.uniforms,
                       entry, self.globals)  # type: ignore[arg-type]

    def type_named(self, name: str, span: Span) -> Type:
        ty = BY_NAME.get(name)
        if ty is None:
            close = get_close_matches(name, BY_NAME, n=1)
            raise CompileError(f"`{name}` is not a type", span,
                               f"did you mean `{close[0]}`?" if close
                               else "types are f32, i32, bool, vec2 and vec3")
        return ty

    def check_new_global(self, name: str, span: Span) -> None:
        if name.startswith("__") and not self.builtin:
            raise CompileError("names starting with `__` are reserved for the standard library",
                               span)
        if name in RESERVED:
            raise CompileError(f"`{name}` is built into the language and cannot be redefined", span)
        if name in self.globals:
            what = self.globals[name].kind
            raise CompileError(f"`{name}` is already defined (as a {what})", span)

    # ── Declarations ─────────────────────────────────────────────────────

    def declare_const(self, decl: ast.ConstDecl) -> None:
        self.check_new_global(decl.name, decl.name_span)
        want = self.type_named(decl.declared, decl.name_span) if decl.declared else None
        self.const_context = True
        self.scopes = [{}]
        decl.value = self.expr(decl.value, want)
        self.const_context = False
        self.scopes = []
        if decl.value.ty is VOID:
            raise CompileError("a constant needs a value", decl.value.span)
        if want is not None and decl.value.ty is not want:
            raise CompileError(
                f"`{decl.name}` is declared {want} but its value is {decl.value.ty}",
                decl.value.span)
        binding = Binding(decl.name, decl.value.ty, "const", value=decl.value)
        decl.binding = binding
        self.globals[decl.name] = binding

    def declare_uniform(self, decl: ast.UniformDecl, slot: int) -> int:
        self.check_new_global(decl.name, decl.name_span)
        ty = self.type_named(decl.type_name, decl.name_span)
        if ty is VEC2:
            raise CompileError("a param can be f32, i32, bool or vec3 (a color)", decl.name_span)
        default = self.literal(decl.default, ty)
        lo = hi = None
        if decl.lo is not None:
            if ty not in (F32, I32):
                raise CompileError(f"a {ty} param has no range", decl.lo.span,
                                   "only f32 and i32 params take `in lo..hi`")
            lo = self.literal(decl.lo, ty)[0]
            hi = self.literal(decl.hi, ty)[0]  # type: ignore[arg-type]
            if not lo < hi:
                raise CompileError("the range is empty: its low end must be below its high end",
                                   decl.lo.span.to(decl.hi.span))  # type: ignore[union-attr]
            if not lo <= default[0] <= hi:
                raise CompileError(f"the default {default[0]} is outside the range {lo}..{hi}",
                                   decl.default.span)
        if slot + ty.n > MAX_SLOTS:
            raise CompileError("too many params: the host has room for "
                               f"{MAX_SLOTS - USER_SLOT_BASE} values", decl.name_span)
        binding = Binding(decl.name, ty, "uniform", slot=slot)
        decl.binding = binding
        self.globals[decl.name] = binding
        self.uniforms.append(Uniform(decl.name, ty, slot, default, lo, hi))
        return slot + ty.n

    def literal(self, expr: ast.Expr, ty: Type) -> tuple:
        """The value of a param's default or range bound, which must be written out."""
        if ty is VEC3:
            if isinstance(expr, ast.Call) and expr.name == "vec3" and len(expr.args) in (1, 3):
                parts = [self.literal(arg, F32)[0] for arg in expr.args]
                return tuple(parts * 3) if len(parts) == 1 else tuple(parts)
            raise CompileError("a vec3 param's default is written `vec3(r, g, b)`", expr.span)
        if ty is F32 and isinstance(expr, ast.FloatLit | ast.IntLit):
            return (f32(float(expr.value)),)
        if ty is I32 and isinstance(expr, ast.IntLit):
            return (expr.value,)
        if ty is BOOL and isinstance(expr, ast.BoolLit):
            return (expr.value,)
        raise CompileError(f"expected a {ty} literal here", expr.span,
                           "a param's default and range are plain numbers, not expressions")

    def declare_function(self, fn: ast.FnDecl) -> None:
        if fn.name.startswith("__") and not self.builtin:
            raise CompileError("names starting with `__` are reserved for the standard library",
                               fn.name_span)
        if fn.name in RESERVED:
            raise CompileError(f"`{fn.name}` is built into the language and cannot be redefined",
                               fn.name_span)
        fn.builtin = self.builtin
        seen: set[str] = set()
        types = []
        for param in fn.params:
            if param.name in seen:
                raise CompileError(f"two parameters are named `{param.name}`", param.span)
            seen.add(param.name)
            types.append(self.type_named(param.type_name, param.span))
        fn.param_types = tuple(types)
        fn.ret = self.type_named(fn.return_type, fn.name_span)
        group = self.functions.setdefault(fn.name, [])
        for other in group:
            if other.param_types == fn.param_types:
                where = "the standard library" if other.builtin else "this program"
                raise CompileError(
                    f"`{fn.name}({', '.join(t.name for t in fn.param_types)})` "
                    f"is already defined in {where}", fn.name_span,
                    "give it another name, or different parameter types")
        group.append(fn)

    def check_function(self, fn: ast.FnDecl) -> None:
        self.current = fn
        self.calls[id(fn)] = []
        scope: dict[str, Binding] = {}
        for param, ty in zip(fn.params, fn.param_types, strict=True):
            param.binding = Binding(param.name, ty, "argument")
            scope[param.name] = param.binding
        self.scopes = [scope]
        self.loop_depth = 0
        self.block(fn.body, want=fn.ret, new_scope=False)
        got = fn.body.ty
        if got is not fn.ret:
            where = fn.body.tail.span if fn.body.tail is not None else fn.name_span
            if got is VOID:
                raise CompileError(
                    f"`{fn.name}` must end with a value of type {fn.ret}", where,
                    "the last expression of a function, written without `;`, is its result")
            raise CompileError(
                f"`{fn.name}` returns {fn.ret}, but its last expression is {got}", where)
        self.scopes = []
        self.current = None

    def check_no_recursion(self) -> None:
        state: dict[int, int] = {}
        by_id = {id(fn): fn for group in self.functions.values() for fn in group}

        def visit(fn: ast.FnDecl, path: list[str]) -> None:
            state[id(fn)] = 1
            for callee, span in self.calls.get(id(fn), ()):
                mark = state.get(id(callee), 0)
                if mark == 1:
                    chain = " -> ".join([*path, fn.name, callee.name])
                    raise CompileError(f"recursion is not supported: {chain}", span,
                                       "rewrite it as a loop; every call is inlined, so a "
                                       "function cannot call itself")
                if mark == 0 and id(callee) in by_id:
                    visit(callee, [*path, fn.name])
            state[id(fn)] = 2

        for fn in self.program.functions:
            if state.get(id(fn), 0) == 0:
                visit(fn, [])

    def find_entry(self) -> ast.FnDecl:
        group = [fn for fn in self.functions.get("pixel", []) if not fn.builtin]
        if not group:
            raise CompileError(
                "the program has no `pixel` function", Span(0, 0),
                "add `fn pixel(p: vec2) -> vec3 { ... }`: it is called once for every pixel")
        for fn in group:
            if fn.param_types == (VEC2,) and fn.ret is VEC3:
                return fn
        raise CompileError("`pixel` must take one vec2 and return a vec3", group[0].name_span,
                           "`fn pixel(p: vec2) -> vec3`: a position in, a color out")

    # ── Scopes ───────────────────────────────────────────────────────────

    def lookup(self, name: str) -> Binding | None:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return self.globals.get(name)

    def visible_names(self) -> list[str]:
        names = set(self.globals)
        for scope in self.scopes:
            names.update(scope)
        return sorted(names)

    # ── Statements ───────────────────────────────────────────────────────

    def block(self, block: ast.Block, want: Type | None = None, new_scope: bool = True) -> None:
        if new_scope:
            self.scopes.append({})
        for stmt in block.stmts:
            self.stmt(stmt)
        if block.tail is not None:
            block.tail = self.expr(block.tail, want)
            block.ty = block.tail.ty
        else:
            block.ty = VOID
        if new_scope:
            self.scopes.pop()

    def stmt(self, stmt: ast.Stmt) -> None:
        if isinstance(stmt, ast.Let):
            want = self.type_named(stmt.declared, stmt.name_span) if stmt.declared else None
            bare_int = _is_int_literal(stmt.init)
            stmt.init = self.expr(stmt.init, want)
            ty = stmt.init.ty
            if ty is VOID:
                raise CompileError("this has no value to bind", stmt.init.span,
                                   "an `if` used as a value needs an `else`, and each branch "
                                   "must end with an expression")
            if want is not None and ty is not want:
                raise CompileError(f"`{stmt.name}` is declared {want} but its value is {ty}",
                                   stmt.init.span, self.convert_hint(ty, want))
            if stmt.name in BY_NAME:
                raise CompileError(f"`{stmt.name}` is a type and cannot name a variable",
                                   stmt.name_span)
            stmt.binding = Binding(stmt.name, ty, "local", mutable=stmt.mutable,
                                   from_int_literal=bare_int and ty is I32)
            self.scopes[-1][stmt.name] = stmt.binding
        elif isinstance(stmt, ast.Assign):
            self.assign(stmt)
        elif isinstance(stmt, ast.While):
            stmt.cond = self.expr(stmt.cond)
            self.require(stmt.cond, BOOL, "a `while` condition")
            self.loop_depth += 1
            self.block(stmt.body)
            self.loop_depth -= 1
            self.no_value(stmt.body)
        elif isinstance(stmt, ast.For):
            stmt.lo = self.expr(stmt.lo)
            stmt.hi = self.expr(stmt.hi)
            self.require(stmt.lo, I32, "the start of a `for` range")
            self.require(stmt.hi, I32, "the end of a `for` range")
            stmt.binding = Binding(stmt.var, I32, "local")
            self.scopes.append({stmt.var: stmt.binding})
            self.loop_depth += 1
            self.block(stmt.body)
            self.loop_depth -= 1
            self.scopes.pop()
            self.no_value(stmt.body)
        elif isinstance(stmt, ast.Break):
            if self.loop_depth == 0:
                raise CompileError("`break` outside a loop", stmt.span)
        elif isinstance(stmt, ast.ExprStmt):
            stmt.expr = self.expr(stmt.expr)
            if stmt.expr.ty is not VOID:
                raise CompileError("this `if` produces a value that is never used",
                                   stmt.expr.span,
                                   "bind it with `let`, or assign to a `var` inside the branches")
        else:  # pragma: no cover - the parser makes nothing else
            raise AssertionError(stmt)

    def no_value(self, block: ast.Block) -> None:
        if block.ty is not VOID:
            raise CompileError("a loop body's last expression is never used",
                               block.tail.span,  # type: ignore[union-attr]
                               "end the statement with `;`, or assign it to a variable")

    def assign(self, stmt: ast.Assign) -> None:
        target = stmt.target
        component: int | None = None
        if isinstance(target, ast.Field) and isinstance(target.base, ast.Name):
            name_node = target.base
        elif isinstance(target, ast.Name):
            name_node = target
        else:
            raise CompileError("this cannot be assigned to", target.span,
                               "assign to a variable, or to one component such as `v.x`")
        binding = self.lookup(name_node.name)
        if binding is None:
            self.unknown_name(name_node)
        assert binding is not None
        if not binding.mutable:
            reason = {
                "local": (f"`{binding.name}` was declared with `let`",
                          f"declare it with `var {binding.name} = ...;` to change it later"),
                "argument": (f"`{binding.name}` is a function parameter",
                             f"copy it first: `var {binding.name}2 = {binding.name};`"),
                "uniform": (f"`{binding.name}` is a param, set by the host", None),
                "const": (f"`{binding.name}` is a constant", None),
                "builtin": (f"`{binding.name}` is provided by the host", None),
            }[binding.kind]
            raise CompileError(f"cannot assign: {reason[0]}", name_node.span, reason[1])
        if isinstance(target, ast.Field):
            checked = self.expr(target)
            assert isinstance(checked, ast.Field)
            if len(checked.indices) != 1:
                raise CompileError("assign one component at a time", target.span,
                                   f"or assign the whole vector: `{binding.name} = ...;`")
            component = checked.indices[0]
        want = F32 if component is not None else binding.ty
        if stmt.op != "=":
            # `x += e` means `x = x + e`: rewrite it so later stages see one form.
            stmt.value = ast.Binary(stmt.span, stmt.op[0], target, stmt.value)
            stmt.op = "="
        stmt.value = self.expr(stmt.value, want)
        if stmt.value.ty is not want:
            written = self.source.text[target.span.start:target.span.end]
            raise CompileError(
                f"cannot assign {stmt.value.ty} to `{written}`, which is {want}",
                stmt.value.span, self.convert_hint(stmt.value.ty, want))
        stmt.binding = binding
        stmt.component = component

    # ── Expressions ──────────────────────────────────────────────────────

    def require(self, expr: ast.Expr, ty: Type, what: str) -> None:
        if expr.ty is not ty:
            raise CompileError(f"{what} must be {ty}, but this is {expr.ty}", expr.span,
                               self.convert_hint(expr.ty, ty))

    @staticmethod
    def convert_hint(got: Type, want: Type) -> str | None:
        if got is I32 and want is F32:
            return "convert it with f32(...), or write the literal with a decimal point"
        if got is F32 and want is I32:
            return "convert it with i32(...), which drops the fraction"
        if got is F32 and want in VECTORS:
            return f"repeat it across components with {want}(...)"
        return None

    def unknown_name(self, node: ast.Name) -> None:
        if node.name in self.functions or node.name in INTRINSICS:
            raise CompileError(f"`{node.name}` is a function; call it with `(...)`", node.span)
        close = get_close_matches(node.name, self.visible_names(), n=1)
        raise CompileError(f"`{node.name}` is not defined", node.span,
                           f"did you mean `{close[0]}`?" if close else None)

    def expr(self, expr: ast.Expr, want: Type | None = None) -> ast.Expr:
        """Check ``expr`` and return it (or the node that replaces it).

        ``want`` is the type the surroundings expect. It only matters for a
        bare integer literal, which becomes a float when a float is wanted.
        """
        if isinstance(expr, ast.IntLit):
            if want is F32:
                return _as_float(expr)
            expr.ty = I32
        elif isinstance(expr, ast.FloatLit):
            expr.value = f32(expr.value)
            expr.ty = F32
        elif isinstance(expr, ast.BoolLit):
            expr.ty = BOOL
        elif isinstance(expr, ast.Name):
            binding = self.lookup(expr.name)
            if binding is None:
                self.unknown_name(expr)
            assert binding is not None
            if self.const_context and binding.kind != "const":
                raise CompileError(f"a constant cannot depend on `{expr.name}`, which changes "
                                   "from frame to frame", expr.span,
                                   "compute it inside a function instead")
            expr.binding = binding
            expr.ty = binding.ty
        elif isinstance(expr, ast.Unary):
            self.unary(expr)
        elif isinstance(expr, ast.Binary):
            self.binary(expr)
        elif isinstance(expr, ast.Call):
            self.call(expr)
        elif isinstance(expr, ast.Field):
            self.field(expr)
        elif isinstance(expr, ast.If):
            self.if_(expr, want)
        elif isinstance(expr, ast.Block):
            self.block(expr, want)
        else:  # pragma: no cover
            raise AssertionError(expr)
        return expr

    def unary(self, expr: ast.Unary) -> None:
        expr.operand = self.expr(expr.operand)
        ty = expr.operand.ty
        allowed = {"-": (F32, I32, VEC2, VEC3), "!": (BOOL,), "~": (I32,)}[expr.op]
        if ty not in allowed:
            names = " or ".join(t.name for t in allowed)
            raise CompileError(f"`{expr.op}` needs {names}, but this is {ty}", expr.operand.span)
        expr.ty = ty

    def binary(self, expr: ast.Binary) -> None:
        expr.left = self.expr(expr.left)
        expr.right = self.expr(expr.right)
        op = expr.op
        # A bare integer literal next to a float is a float.
        if _is_int_literal(expr.left) and expr.right.ty in FLOATS:
            expr.left = _as_float(expr.left)
        elif _is_int_literal(expr.right) and expr.left.ty in FLOATS:
            expr.right = _as_float(expr.right)
        lt, rt = expr.left.ty, expr.right.ty

        if op in ("+", "-", "*", "/"):
            if lt is I32 and rt is I32:
                if op == "/":
                    raise CompileError(
                        "integer division is not part of the language", expr.span,
                        "divide as floats with f32(a) / f32(b), or shift with `>>`")
                expr.ty = I32
            elif lt in FLOATS and rt in FLOATS and (lt is rt or lt is F32 or rt is F32):
                expr.ty = rt if lt is F32 else lt
            else:
                raise CompileError(f"cannot apply `{op}` to {lt} and {rt}", expr.span,
                                   self.mix_hint(expr))
        elif op in ("<", "<=", ">", ">=", "==", "!="):
            ok = (lt is rt and lt in (F32, I32)) or (op in ("==", "!=") and lt is rt is BOOL)
            if not ok:
                hint = self.mix_hint(expr)
                if lt in VECTORS or rt in VECTORS:
                    hint = "compare one component at a time, or compare lengths"
                raise CompileError(f"cannot compare {lt} with {rt}", expr.span, hint)
            expr.ty = BOOL
        elif op in ("&&", "||"):
            if lt is not BOOL or rt is not BOOL:
                raise CompileError(f"`{op}` needs two bool values, but these are {lt} and {rt}",
                                   expr.span)
            expr.ty = BOOL
        else:  # & | ^ << >> >>>
            if lt is not I32 or rt is not I32:
                raise CompileError(f"`{op}` works on i32 only, but these are {lt} and {rt}",
                                   expr.span,
                                   "for bool values use `&&` and `||`" if lt is BOOL else None)
            expr.ty = I32

    def mix_hint(self, expr: ast.Binary) -> str | None:
        """Explain the commonest mistake: an integer variable in float arithmetic."""
        pair = {expr.left.ty, expr.right.ty}
        if not (I32 in pair and pair & set(FLOATS)):
            return None
        for side in (expr.left, expr.right):
            if isinstance(side, ast.Name) and side.binding.from_int_literal:
                return (f"`{side.name}` is i32 because it was given a whole number; "
                        "write the number with a decimal point to make it f32")
        return "convert the integer with f32(...)"

    def field(self, expr: ast.Field) -> None:
        expr.base = self.expr(expr.base)
        base = expr.base.ty
        if base not in VECTORS:
            raise CompileError(f"{base} has no components", expr.span,
                               "only vec2 and vec3 have `.x`, `.y`, `.z`")
        letters = next((s for s in _SWIZZLES if all(c in s for c in expr.name)), None)
        if letters is None or not 1 <= len(expr.name) <= 3:
            raise CompileError(f"`.{expr.name}` is not a component selection", expr.span,
                               "use up to three of x, y, z (or r, g, b), such as `.xy`")
        indices = tuple(letters.index(c) for c in expr.name)
        if max(indices) >= base.n:
            raise CompileError(f"a {base} has no `{expr.name[indices.index(max(indices))]}` "
                               "component", expr.span)
        expr.indices = indices
        expr.ty = float_type(len(indices))

    def if_(self, expr: ast.If, want: Type | None) -> None:
        expr.cond = self.expr(expr.cond)
        self.require(expr.cond, BOOL, "an `if` condition")
        self.block(expr.then, want)
        if expr.els is None:
            if expr.then.ty is not VOID:
                raise CompileError("an `if` without `else` cannot produce a value",
                                   expr.then.tail.span,  # type: ignore[union-attr]
                                   "add an `else` branch, or end the line with `;`")
            expr.ty = VOID
            return
        self.block(expr.els, want)
        a, b = expr.then, expr.els
        # `if c { 1 } else { x }` with x an f32: the literal follows the other branch.
        if a.ty is not b.ty and a.tail is not None and b.tail is not None:
            if _is_int_literal(a.tail) and b.ty is F32:
                a.tail = _as_float(a.tail)
                a.ty = F32
            elif _is_int_literal(b.tail) and a.ty is F32:
                b.tail = _as_float(b.tail)
                b.ty = F32
        if a.ty is not b.ty:
            if VOID in (a.ty, b.ty):
                missing = a if a.ty is VOID else b
                raise CompileError("one branch of this `if` has a value and the other does not",
                                   missing.span,
                                   "end both branches with an expression, or neither")
            raise CompileError(f"the branches of this `if` have different types: {a.ty} and {b.ty}",
                               b.tail.span)  # type: ignore[union-attr]
        expr.ty = a.ty

    # ── Calls ────────────────────────────────────────────────────────────

    def call(self, expr: ast.Call) -> None:
        name = expr.name
        if name.startswith("__") and not self.builtin:
            raise CompileError(f"`{name}` is internal to the standard library", expr.name_span)
        if name in ("vec2", "vec3"):
            self.construct(expr, BY_NAME[name])
        elif name in ("f32", "i32"):
            self.cast(expr, BY_NAME[name])
        elif name in INTRINSICS:
            expr.args = [self.expr(arg) for arg in expr.args]
            sig = self.resolve(expr, [(params, ret, name) for params, ret in INTRINSICS[name]])
            expr.kind = "intrinsic"
            expr.target = sig[2]
        elif name in self.functions:
            expr.args = [self.expr(arg) for arg in expr.args]
            sig = self.resolve(expr, [(fn.param_types, fn.ret, fn) for fn in self.functions[name]])
            expr.kind = "function"
            expr.target = sig[2]
            if self.current is not None:
                self.calls[id(self.current)].append((sig[2], expr.name_span))
            elif self.const_context:
                pass  # a constant may call functions; it is evaluated like any expression
        else:
            if self.lookup(name) is not None:
                raise CompileError(f"`{name}` is a value, not a function", expr.name_span)
            known = [*self.functions, *INTRINSICS, "vec2", "vec3", "f32", "i32"]
            close = get_close_matches(name, [k for k in known if not k.startswith("__")], n=1)
            raise CompileError(f"there is no function named `{name}`", expr.name_span,
                               f"did you mean `{close[0]}`?" if close else None)

    def construct(self, expr: ast.Call, ty: Type) -> None:
        expr.args = [self.expr(arg, F32) for arg in expr.args]
        count = 0
        for arg in expr.args:
            if arg.ty not in FLOATS:
                raise CompileError(f"{ty} is built from f32 values and vectors, not {arg.ty}",
                                   arg.span, self.convert_hint(arg.ty, F32))
            count += arg.ty.n
        splat = len(expr.args) == 1 and expr.args[0].ty is F32
        if count != ty.n and not splat:
            raise CompileError(f"{ty} needs {ty.n} components, but {count} were given", expr.span,
                               f"`{ty}(x)` repeats one value; otherwise give {ty.n} in total")
        expr.kind = "construct"
        expr.ty = ty

    def cast(self, expr: ast.Call, ty: Type) -> None:
        if len(expr.args) != 1:
            raise CompileError(f"`{ty}(...)` converts exactly one value", expr.span)
        expr.args = [self.expr(expr.args[0])]
        got = expr.args[0].ty
        if got not in (F32, I32, BOOL):
            raise CompileError(f"cannot convert {got} to {ty}", expr.args[0].span)
        expr.kind = "cast"
        expr.ty = ty

    def resolve(self, expr: ast.Call, candidates: list[tuple[tuple[Type, ...], Type, Any]]):
        """Pick the overload a call means, and finish typing the call.

        Preference order: an exact match; then one that only needs integer
        literals read as floats; then a scalar function mapped over vectors.
        """
        args = expr.args
        best: tuple[int, int, tuple] | None = None
        for candidate in candidates:
            params, ret, _ = candidate
            if len(params) != len(args):
                continue
            cost = 0
            lift = 0
            ok = True
            for arg, param in zip(args, params, strict=True):
                if arg.ty is param:
                    continue
                if param is F32 and _is_int_literal(arg):
                    cost = max(cost, 1)
                elif param is F32 and arg.ty in VECTORS and ret is F32 and all(
                        p is F32 for p in params):
                    if lift not in (0, arg.ty.n):
                        ok = False
                        break
                    lift = arg.ty.n
                    cost = max(cost, 2)
                else:
                    ok = False
                    break
            if ok and (best is None or cost < best[0]):
                best = (cost, lift, candidate)
        if best is None:
            given = ", ".join(str(arg.ty) for arg in args)
            shapes = "; ".join("(" + ", ".join(p.name for p in params) + ")"
                               for params, _, _ in candidates)
            lifts = any(ret is F32 and all(p is F32 for p in params)
                        for params, ret, _ in candidates)
            raise CompileError(
                f"`{expr.name}` cannot be called with ({given})", expr.span,
                f"it takes {shapes}" + (", and maps over vectors of one size" if lifts else ""))
        _, lift, candidate = best
        params, ret, _ = candidate
        for index, (arg, param) in enumerate(zip(args, params, strict=True)):
            if param is F32 and _is_int_literal(arg):
                args[index] = _as_float(arg)
        expr.lift = lift
        expr.ty = float_type(lift) if lift else ret
        return candidate


def check(source: Source, program: ast.Program, base: Checked | None = None,
          builtin: bool = False) -> Checked:
    """Type-check ``program``. ``base`` is the already-checked standard library."""
    return Checker(source, program, base, builtin).run()
