"""Lowering: the checked syntax tree to IR.

Three things happen on the way down.

**Vectors disappear.** A ``vec3`` becomes three ``f32`` values, a function
taking a ``vec2`` takes two parameters, ``a + b`` on vectors becomes three
additions. Nothing after this file knows vectors existed.

**Variables disappear.** The program assigns to ``var``s; the IR has no
assignment. Lowering keeps a table from each variable to the value it holds
right now. An assignment just updates the table. Where two paths meet, the
table is reconciled:

* after an ``if``, a variable the two branches left with different values
  becomes a ``Phi`` choosing between them;
* a variable a loop assigns to becomes a ``LoopVar``, whose ``next`` is
  whatever the table says at the end of the body.

This is SSA construction, and it needs no dominance frontiers here, because
with only structured control flow the places where paths meet are written in
the syntax.

**``break`` disappears.** A loop that contains ``break`` gets a hidden boolean,
false on entry. ``break`` sets it; the statements that follow a possible break
are wrapped in ``if !broke { ... }``; and the loop's condition gains
``&& !broke``. What remains is a loop with a single exit, at its top.
"""

from __future__ import annotations

from . import ast
from . import ir as I
from .checker import Binding, Checked
from .source import CompileError
from .types import BOOL, F32, I32, SLOT_HEIGHT, SLOT_WIDTH, Type

_KIND = {F32: "f32", I32: "i32", BOOL: "bool"}

_FLOAT_BINARY = {"+": "fadd", "-": "fsub", "*": "fmul", "/": "fdiv"}
_INT_BINARY = {"+": "iadd", "-": "isub", "*": "imul", "&": "iand", "|": "ior", "^": "ixor",
               "<<": "ishl", ">>": "ishr_s", ">>>": "ishr_u"}
_FLOAT_COMPARE = {"<": "flt", "<=": "fle", ">": "fgt", ">=": "fge", "==": "feq", "!=": "fne"}
_INT_COMPARE = {"<": "ilt", "<=": "ile", ">": "igt", ">=": "ige", "==": "ieq", "!=": "ine"}
_FLOAT_INTRINSIC = {"sqrt": "fsqrt", "floor": "ffloor", "ceil": "fceil", "trunc": "ftrunc",
                    "round": "fnearest", "abs": "fabs", "min": "fmin", "max": "fmax"}


def scalar_types(ty: Type) -> list[str]:
    """The IR types a language type lowers to: one per component."""
    if ty.n > 1:
        return ["f32"] * ty.n
    return [_KIND[ty]]


class Lowering:
    """Lowers functions on demand, so only code reachable from ``pixel`` is built."""

    def __init__(self, checked: Checked) -> None:
        self.checked = checked
        self.functions: dict[int, I.Function] = {}

    def function(self, decl: ast.FnDecl) -> I.Function:
        known = self.functions.get(id(decl))
        if known is not None:
            return known
        args: list[I.Arg] = []
        env: dict[Binding, tuple[I.Value, ...]] = {}
        for param, ty in zip(decl.params, decl.param_types, strict=True):
            parts = scalar_types(ty)
            suffix = ("",) if len(parts) == 1 else (".x", ".y", ".z")
            values = tuple(I.Arg(kind, param.name + s) for kind, s in zip(parts, suffix,
                                                                           strict=False))
            args.extend(values)
            env[param.binding] = values
        name = decl.name
        if len(self.checked.functions.get(decl.name, ())) > 1:
            name += "$" + "_".join(t.name for t in decl.param_types)
        fn = I.Function(name, args, scalar_types(decl.ret))
        self.functions[id(decl)] = fn
        builder = _Builder(self, fn.body, env)
        fn.results = list(builder.value_block(decl.body))
        return fn


class _Builder:
    """Lowers one function body. ``env`` maps each variable to its current values."""

    def __init__(self, lowering: Lowering, block: I.Block,
                 env: dict[Binding, tuple[I.Value, ...]]) -> None:
        self.lowering = lowering
        self.block = block
        self.env = env
        #: The hidden "has broken out" variable of each enclosing loop that has a
        #: ``break`` in it (None for loops without one).
        self.breaks: list[Binding | None] = []

    def emit(self, op: str, ty: str, *args: I.Value) -> I.Value:
        value = I.Op(op, ty, list(args))
        self.block.instrs.append(value)
        return value

    # ── Blocks and statements ────────────────────────────────────────────

    def value_block(self, block: ast.Block) -> tuple[I.Value, ...]:
        """Lower a block that ends in a value; return that value's components."""
        self.statements(block.stmts, in_value_block=True)
        assert block.tail is not None
        return self.expr(block.tail)

    def statements(self, stmts: list[ast.Stmt], in_value_block: bool = False) -> None:
        for index, stmt in enumerate(stmts):
            if isinstance(stmt, ast.Break):
                if in_value_block:
                    raise CompileError(
                        "`break` inside an `if` that produces a value", stmt.span,
                        "break from an `if` used as a statement instead")
                flag = self.breaks[-1]
                assert flag is not None
                self.env[flag] = (I.TRUE,)
                return  # whatever follows a `break` in the same block never runs
            self.statement(stmt)
            if self.breaks and self.breaks[-1] is not None and _may_break(stmt):
                if in_value_block:
                    raise CompileError(
                        "`break` inside an `if` that produces a value", stmt.span,
                        "break from an `if` used as a statement instead")
                rest = stmts[index + 1:]
                if rest:
                    self.guarded(rest)
                return

    def guarded(self, rest: list[ast.Stmt]) -> None:
        """Lower ``rest`` so that it runs only if the current loop has not broken."""
        flag = self.breaks[-1]
        assert flag is not None
        not_broken = self.emit("bnot", "bool", self.env[flag][0])
        node = I.If(not_broken)
        before = dict(self.env)
        outer = self.block
        self.block = node.then
        self.statements(rest)
        self.block = outer
        self.merge(node, before, self.env, before)
        self.block.instrs.append(node)

    def merge(self, node: I.If, before: dict[Binding, tuple[I.Value, ...]],
              then_env: dict[Binding, tuple[I.Value, ...]],
              else_env: dict[Binding, tuple[I.Value, ...]]) -> None:
        """Set ``self.env`` for the code after ``node``: a phi wherever the sides differ."""
        merged: dict[Binding, tuple[I.Value, ...]] = {}
        for binding in before:  # variables declared inside a branch end with it
            a, b = then_env[binding], else_env[binding]
            if a is b or all(_same(x, y) for x, y in zip(a, b, strict=True)):
                merged[binding] = a
                continue
            parts = []
            for x, y in zip(a, b, strict=True):
                if _same(x, y):
                    parts.append(x)
                else:
                    phi = I.Phi(x.ty, node, x, y)
                    node.phis.append(phi)
                    parts.append(phi)
            merged[binding] = tuple(parts)
        self.env = merged

    def statement(self, stmt: ast.Stmt) -> None:
        if isinstance(stmt, ast.Let):
            self.env[stmt.binding] = self.expr(stmt.init)
        elif isinstance(stmt, ast.Assign):
            value = self.expr(stmt.value)
            if stmt.component is None:
                self.env[stmt.binding] = value
            else:
                parts = list(self.env[stmt.binding])
                parts[stmt.component] = value[0]
                self.env[stmt.binding] = tuple(parts)
        elif isinstance(stmt, ast.ExprStmt):
            self.expr(stmt.expr)
        elif isinstance(stmt, ast.While):
            self.loop(stmt.body, cond=stmt.cond)
        elif isinstance(stmt, ast.For):
            self.loop(stmt.body, counter=stmt)
        else:  # pragma: no cover - Break is handled by `statements`
            raise AssertionError(stmt)

    def loop(self, body: ast.Block, cond: ast.Expr | None = None,
             counter: ast.For | None = None) -> None:
        before = dict(self.env)
        has_break = _contains_break(body)
        flag = Binding("<broke>", BOOL, "local", mutable=True) if has_break else None
        hi: I.Value | None = None
        if counter is not None:
            self.env[counter.binding] = self.expr(counter.lo)
            hi = self.expr(counter.hi)[0]
        if flag is not None:
            self.env[flag] = (I.FALSE,)

        # Every variable the body assigns to is carried around the loop.
        carried = [b for b in self.env if b in _assigned(body) or b is flag
                   or (counter is not None and b is counter.binding)]
        node = I.Loop()
        for binding in carried:
            variables = tuple(I.LoopVar(v.ty, node, v) for v in self.env[binding])
            node.vars.extend(variables)
            self.env[binding] = variables
        entry = {binding: self.env[binding] for binding in carried}

        outer = self.block
        self.block = node.head
        if counter is not None:
            assert hi is not None
            test = self.emit("ilt", "bool", self.env[counter.binding][0], hi)
        else:
            assert cond is not None
            test = self.expr(cond)[0]
        if flag is not None:
            test = self.emit("band", "bool", test, self.emit("bnot", "bool", self.env[flag][0]))
        node.cond = test

        self.block = node.body
        self.breaks.append(flag)
        self.statements(_effects(body))
        self.breaks.pop()
        if counter is not None:
            index = self.env[counter.binding][0]
            self.env[counter.binding] = (self.emit("iadd", "i32", index, I.iconst(1)),)
        for binding in carried:
            for variable, value in zip(entry[binding], self.env[binding], strict=True):
                variable.next = value  # type: ignore[attr-defined]

        # After the loop each carried variable holds its value at the exit test.
        self.block = outer
        self.block.instrs.append(node)
        after = {b: v for b, v in before.items()}
        for binding in carried:
            if binding in before:
                after[binding] = entry[binding]
        self.env = after

    # ── Expressions ──────────────────────────────────────────────────────

    def expr(self, expr: ast.Expr) -> tuple[I.Value, ...]:
        """Lower an expression; return its value, one IR value per component."""
        if isinstance(expr, ast.FloatLit):
            return (I.fconst(expr.value),)
        if isinstance(expr, ast.IntLit):
            return (I.iconst(expr.value),)
        if isinstance(expr, ast.BoolLit):
            return (I.bconst(expr.value),)
        if isinstance(expr, ast.Name):
            return self.name(expr.binding)
        if isinstance(expr, ast.Binary):
            return self.binary(expr)
        if isinstance(expr, ast.Call):
            return self.call(expr)
        if isinstance(expr, ast.Field):
            base = self.expr(expr.base)
            return tuple(base[i] for i in expr.indices)
        if isinstance(expr, ast.Unary):
            operand = self.expr(expr.operand)
            if expr.op == "!":
                return (self.emit("bnot", "bool", operand[0]),)
            if expr.op == "~":
                return (self.emit("ixor", "i32", operand[0], I.iconst(-1)),)
            if expr.ty is I32:
                return (self.emit("isub", "i32", I.iconst(0), operand[0]),)
            return tuple(self.emit("fneg", "f32", part) for part in operand)
        if isinstance(expr, ast.If):
            return self.if_(expr)
        raise AssertionError(expr)  # pragma: no cover

    def name(self, binding: Binding) -> tuple[I.Value, ...]:
        kind = binding.kind
        if kind in ("local", "argument"):
            return self.env[binding]
        if kind == "uniform":
            if binding.ty is BOOL:
                raw = I.Uniform("i32", binding.slot)
                return (self.emit("ine", "bool", raw, I.iconst(0)),)
            ty = "i32" if binding.ty is I32 else "f32"
            return tuple(I.Uniform(ty, binding.slot + i) for i in range(binding.ty.n))
        if kind == "const":
            # A constant is its defining expression, written out at each use. The
            # optimizer folds it; unoptimized code recomputes it, which is honest.
            assert binding.value is not None
            return _Builder(self.lowering, self.block, {}).expr(binding.value)
        if binding.name == "time":
            return (I.Uniform("f32", binding.slot),)
        if binding.name == "mouse":
            return (I.Uniform("f32", binding.slot), I.Uniform("f32", binding.slot + 1))
        width = self.emit("i2f", "f32", I.Uniform("i32", SLOT_WIDTH))
        height = self.emit("i2f", "f32", I.Uniform("i32", SLOT_HEIGHT))
        if binding.name == "resolution":
            return (width, height)
        assert binding.name == "aspect"
        return (self.emit("fdiv", "f32", width, height),)

    def binary(self, expr: ast.Binary) -> tuple[I.Value, ...]:
        a = self.expr(expr.left)
        b = self.expr(expr.right)
        op = expr.op
        if op == "&&":
            return (self.emit("band", "bool", a[0], b[0]),)
        if op == "||":
            return (self.emit("bor", "bool", a[0], b[0]),)
        operand = expr.left.ty
        if op in _FLOAT_COMPARE:
            if operand is F32:
                return (self.emit(_FLOAT_COMPARE[op], "bool", a[0], b[0]),)
            if operand is I32:
                return (self.emit(_INT_COMPARE[op], "bool", a[0], b[0]),)
            return (self.emit("beq" if op == "==" else "bne", "bool", a[0], b[0]),)
        if expr.ty is I32:
            return (self.emit(_INT_BINARY[op], "i32", a[0], b[0]),)
        n = expr.ty.n
        left = a if len(a) == n else a * n   # a scalar side is repeated
        right = b if len(b) == n else b * n
        return tuple(self.emit(_FLOAT_BINARY[op], "f32", x, y)
                     for x, y in zip(left, right, strict=True))

    def call(self, expr: ast.Call) -> tuple[I.Value, ...]:
        args = [self.expr(arg) for arg in expr.args]
        kind = expr.kind
        if kind == "construct":
            parts = [part for arg in args for part in arg]
            return tuple(parts * expr.ty.n) if len(parts) == 1 else tuple(parts)
        if kind == "cast":
            source, value = expr.args[0].ty, args[0][0]
            if expr.ty is F32:
                if source is I32:
                    return (self.emit("i2f", "f32", value),)
                if source is BOOL:
                    return (self.emit("select", "f32", value, I.fconst(1.0), I.fconst(0.0)),)
                return (value,)
            if source is F32:
                return (self.emit("f2i", "i32", value),)
            if source is BOOL:
                return (self.emit("b2i", "i32", value),)
            return (value,)
        if not expr.lift:
            return self.apply(expr, [part for arg in args for part in arg])
        # A scalar function over vectors: once per component, scalars repeated.
        out: list[I.Value] = []
        for i in range(expr.lift):
            out.extend(self.apply(expr, [arg[i] if len(arg) > 1 else arg[0] for arg in args]))
        return tuple(out)

    def apply(self, expr: ast.Call, args: list[I.Value]) -> tuple[I.Value, ...]:
        if expr.kind == "intrinsic":
            name = expr.target
            if name == "__bits":
                return (self.emit("fbits", "i32", args[0]),)
            if name == "__from_bits":
                return (self.emit("ibits", "f32", args[0]),)
            if args[0].ty == "i32":
                return (self.int_intrinsic(name, args),)
            return (self.emit(_FLOAT_INTRINSIC[name], "f32", *args),)
        callee = self.lowering.function(expr.target)
        node = I.Call(callee, args)
        self.block.instrs.append(node)
        return tuple(node.results)

    def int_intrinsic(self, name: str, args: list[I.Value]) -> I.Value:
        """Integer abs, min and max have no instruction: build them from a select."""
        if name == "abs":
            negative = self.emit("ilt", "bool", args[0], I.iconst(0))
            return self.emit("select", "i32", negative,
                             self.emit("isub", "i32", I.iconst(0), args[0]), args[0])
        a, b = args
        first = self.emit("ilt" if name == "min" else "igt", "bool", a, b)
        return self.emit("select", "i32", first, a, b)

    def if_(self, expr: ast.If) -> tuple[I.Value, ...]:
        cond = self.expr(expr.cond)[0]
        node = I.If(cond)
        before = dict(self.env)
        outer = self.block
        has_value = expr.ty.n > 0

        self.block = node.then
        self.env = dict(before)
        then_value = self.arm(expr.then, has_value)
        then_env = self.env

        self.block = node.els
        self.env = dict(before)
        else_value = self.arm(expr.els, has_value) if expr.els is not None else ()
        else_env = self.env

        self.block = outer
        self.merge(node, before, then_env, else_env)
        result = []
        for a, b in zip(then_value, else_value, strict=True):
            phi = I.Phi(a.ty, node, a, b)
            node.phis.append(phi)
            result.append(phi)
        self.block.instrs.append(node)
        return tuple(result)

    def arm(self, block: ast.Block, has_value: bool) -> tuple[I.Value, ...]:
        if has_value:
            return self.value_block(block)
        self.statements(_effects(block))
        return ()


# ── Questions about the tree ─────────────────────────────────────────────────


def _same(a: I.Value, b: I.Value) -> bool:
    return a is b or (isinstance(a, I.Const | I.Uniform) and a == b)


def _effects(block: ast.Block) -> list[ast.Stmt]:
    """The statements of a block run for its assignments, a trailing ``if`` included."""
    if block.tail is None:
        return block.stmts
    return [*block.stmts, ast.ExprStmt(block.tail.span, block.tail)]


def _children(node: object):
    """The expressions, statements and blocks directly inside ``node``."""
    if isinstance(node, ast.Block):
        yield from node.stmts
        if node.tail is not None:
            yield node.tail
    elif isinstance(node, ast.Let):
        yield node.init
    elif isinstance(node, ast.Assign):
        yield node.value
    elif isinstance(node, ast.ExprStmt):
        yield node.expr
    elif isinstance(node, ast.While):
        yield node.cond
        yield node.body
    elif isinstance(node, ast.For):
        yield node.lo
        yield node.hi
        yield node.body
    elif isinstance(node, ast.If):
        yield node.cond
        yield node.then
        if node.els is not None:
            yield node.els
    elif isinstance(node, ast.Unary):
        yield node.operand
    elif isinstance(node, ast.Binary):
        yield node.left
        yield node.right
    elif isinstance(node, ast.Call):
        yield from node.args
    elif isinstance(node, ast.Field):
        yield node.base


_assigned_cache: dict[int, tuple[ast.Block, frozenset[Binding]]] = {}


def _assigned(block: ast.Block) -> frozenset[Binding]:
    """Every variable assigned anywhere inside ``block``."""
    hit = _assigned_cache.get(id(block))
    if hit is not None and hit[0] is block:
        return hit[1]
    found: set[Binding] = set()
    stack: list[object] = [block]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Assign):
            found.add(node.binding)
        stack.extend(_children(node))
    result = frozenset(found)
    if len(_assigned_cache) > 4096:
        _assigned_cache.clear()
    _assigned_cache[id(block)] = (block, result)
    return result


def _contains_break(node: object) -> bool:
    """Is there a ``break`` in ``node`` that belongs to the loop around ``node``?"""
    stack: list[object] = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, ast.Break):
            return True
        if isinstance(item, ast.While | ast.For) and item is not node:
            continue  # a nested loop keeps its own breaks
        stack.extend(_children(item))
    return False


def _may_break(stmt: ast.Stmt) -> bool:
    if isinstance(stmt, ast.While | ast.For):
        return False
    return _contains_break(stmt)
