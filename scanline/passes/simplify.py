"""Simplify: constant folding, algebraic identities and value numbering, in one sweep.

The pass walks a function once, front to back, rebuilding each block. For every
operation it asks three questions in order:

1. **Are all operands constants?** Then compute the result now, with the same
   functions the reference interpreter uses (:mod:`scanline.f32`).
2. **Does an identity apply?** ``x * 1`` is ``x``; ``a - (-b)`` is ``a + b``;
   ``x / 4`` is ``x * 0.25``.
3. **Has this exact operation been computed already,** somewhere that is
   guaranteed to have run? Then reuse that value (global value numbering). In
   structured SSA "guaranteed to have run" is "earlier, in this block or an
   enclosing one", so the table of known operations is simply scoped to the
   nesting.

Because uses always come after definitions, answering these in one forward
sweep lets each answer feed the next operation: a fold exposes an identity,
which exposes a duplicate.

Regions are simplified too. An ``if`` on a constant keeps only the arm that
runs. An ``if`` whose arms are next to nothing (``if x < 0 { -x } else { x }``)
becomes those operations followed by ``select`` (if-conversion), trading a
branch for a conditional move. The threshold is deliberately low. Measured on
real programs, converting larger arms made scalar code slower: a branch that
goes the same way for a run of neighbouring pixels is predicted and costs
almost nothing, while a select always pays for both sides. A division is never
moved in front of the branch that would have skipped it.

**Every rewrite here is exact.** Floating-point arithmetic is not the algebra
of real numbers: ``x + 0.0`` is not ``x`` (it turns -0.0 into +0.0), ``x * 0.0``
is not ``0.0`` (it is NaN for infinity), and ``(a + b) + c`` is not
``a + (b + c)``. A compiler that applies such rules is faster and slightly
wrong. This one promises output identical, bit for bit, to the reference
interpreter, so it applies only identities that hold for every input,
including NaN, infinities and signed zeros. Integer arithmetic wraps and is a
true ring, so integers get the full set.
"""

from __future__ import annotations

from .. import ir as I
from ..f32 import bits, f32
from ..irinterp import Machine

#: An ``if`` is turned into selects when each arm costs at most this much.
IF_CONVERT_LIMIT = 2
#: What an operation costs when it runs although its result may be discarded.
#: Division and square root take many cycles; everything else is one.
_SPECULATION_COST = {"fdiv": 10, "fsqrt": 10}

_NEGATED_INT_COMPARE = {"ieq": "ine", "ine": "ieq", "ilt": "ige", "ige": "ilt",
                        "igt": "ile", "ile": "igt"}
_SAME_OPERAND_COMPARE = {"ieq": True, "ile": True, "ige": True,
                         "ine": False, "ilt": False, "igt": False}


def _key(value: I.Value) -> tuple:
    """A hashable identity for an operand, ordered so constants sort last."""
    if isinstance(value, I.Const):
        return (1, value.ty, value.key[1])
    if isinstance(value, I.Uniform):
        return (0, -1, value.slot, value.ty)
    return (0, id(value))


def _same(a: I.Value, b: I.Value) -> bool:
    return a is b or (isinstance(a, I.Const | I.Uniform) and a == b)


def _const(value: I.Value, want: object) -> bool:
    """Is ``value`` the constant ``want`` (in every lane, for a vector)?

    Floats are compared by bits, so 0.0 does not match -0.0.
    """
    if not isinstance(value, I.Const):
        return False
    lanes = value.value if isinstance(value.value, tuple) else (value.value,)
    if isinstance(want, float):
        pattern = bits(want)
        return all(isinstance(lane, float) and bits(lane) == pattern for lane in lanes)
    return all(type(lane) is type(want) and lane == want for lane in lanes)


def _const_like(ty: str, scalar: object) -> I.Const:
    """The constant ``scalar`` in type ``ty``, repeated across lanes if ``ty`` is a vector."""
    if ty in I.SCALAR_OF:
        return I.Const(ty, (scalar,) * I.LANES)
    return I.Const(ty, scalar)


def _is(value: I.Value, op: str) -> bool:
    return isinstance(value, I.Op) and value.op == op


def _power_of_two_reciprocal(value: I.Value) -> float | None:
    """1/c if ``value`` is a constant power of two whose reciprocal is also exact."""
    if not isinstance(value, I.Const) or value.ty != "f32":
        return None
    c = value.value
    if not isinstance(c, float) or c != c or c in (0.0, float("inf"), float("-inf")):
        return None
    pattern = bits(c)
    exponent = (pattern >> 23) & 0xFF
    if pattern & 0x7FFFFF or not 2 <= exponent <= 252:  # mantissa zero, both ends normal
        return None
    return f32(1.0 / c)


class Simplifier:
    def __init__(self, if_convert: bool = True) -> None:
        self.if_convert = if_convert
        #: replaced value -> the value that replaces it. Keyed by the object, not
        #: its id(): the dict must keep replaced values alive, or Python would
        #: hand their ids to new values and those would be "replaced" too.
        self.sub: dict[I.Value, I.Value] = {}
        #: operation key -> the value already computing it, for enclosing scopes
        self.table: dict[tuple, I.Value] = {}
        self.scopes: list[list[tuple]] = [[]]
        self.out: list = []
        self.changed = False

    # ── Plumbing ─────────────────────────────────────────────────────────

    def v(self, value: I.Value) -> I.Value:
        """The current replacement for ``value`` (itself, if it was kept)."""
        sub = self.sub
        while True:
            replacement = sub.get(value)
            if replacement is None:
                return value
            value = replacement

    def run(self, fn: I.Function) -> bool:
        fn.body = self.block(fn.body)
        fn.results = [self.v(r) for r in fn.results]
        return self.changed

    def push(self) -> None:
        self.scopes.append([])

    def pop(self) -> None:
        for key in self.scopes.pop():
            del self.table[key]

    def block(self, block: I.Block) -> I.Block:
        outer = self.out
        self.out = []
        self.instrs(block.instrs)
        result = I.Block(self.out)
        self.out = outer
        return result

    def scoped(self, block: I.Block) -> I.Block:
        self.push()
        result = self.block(block)
        self.pop()
        return result

    def instrs(self, instrs: list) -> None:
        for instr in instrs:
            if isinstance(instr, I.Op):
                args = [self.v(a) for a in instr.args]
                result = self.make(instr.op, instr.ty, args, instr)
                if result is not instr:
                    self.sub[instr] = result
                    self.changed = True
            elif isinstance(instr, I.If):
                self.if_(instr)
            elif isinstance(instr, I.Loop):
                self.loop(instr)
            elif isinstance(instr, I.Store):
                instr.addr = self.v(instr.addr)
                instr.value = self.v(instr.value)
                self.out.append(instr)
            elif isinstance(instr, I.Call):
                self.call(instr)
            else:  # pragma: no cover
                raise AssertionError(instr)

    # ── Operations ───────────────────────────────────────────────────────

    def make(self, op: str, ty: str, args: list[I.Value], reuse: I.Op | None = None) -> I.Value:
        """The simplest value equal to ``op(args)``; emits an instruction only if needed."""
        if all(isinstance(a, I.Const) for a in args):
            probe = I.Op(op, ty, args)
            return I.Const(ty, Machine.op(probe, [a.value for a in args]))  # type: ignore[attr-defined]
        if op in I.COMMUTATIVE and _key(args[0]) > _key(args[1]):
            args = [args[1], args[0]]  # one canonical order; constants end up on the right
        simpler = self.identity(op, ty, args)
        if simpler is not None:
            return simpler
        key = (op, ty, *map(_key, args))
        known = self.table.get(key)
        if known is not None:
            return known
        if reuse is not None:
            reuse.op, reuse.ty, reuse.args = op, ty, args
            value: I.Value = reuse
        else:
            value = I.Op(op, ty, args)
        self.out.append(value)
        self.table[key] = value
        self.scopes[-1].append(key)
        return value

    def identity(self, op: str, ty: str, a: list[I.Value]) -> I.Value | None:
        """Apply one exact algebraic identity, or return None."""
        x = a[0]
        y = a[1] if len(a) > 1 else x
        make = self.make

        # ── f32: only what holds for NaN, infinities and both zeros ──────
        if op == "fadd":
            if _const(y, -0.0):
                return x                                   # x + -0.0 == x  (x + 0.0 is not)
            if _is(y, "fneg"):
                return make("fsub", ty, [x, y.args[0]])    # type: ignore[attr-defined]
            if _is(x, "fneg"):
                return make("fsub", ty, [y, x.args[0]])    # type: ignore[attr-defined]
        elif op == "fsub":
            if _const(y, 0.0):
                return x                                   # x - 0.0 == x
            if _const(x, -0.0):
                return make("fneg", ty, [y])               # -0.0 - x == -x
            if _is(y, "fneg"):
                return make("fadd", ty, [x, y.args[0]])    # type: ignore[attr-defined]
        elif op == "fmul":
            if _const(y, 1.0):
                return x
            if _const(y, -1.0):
                return make("fneg", ty, [x])
            if _is(x, "fneg") and _is(y, "fneg"):
                return make("fmul", ty, [x.args[0], y.args[0]])  # type: ignore[attr-defined]
        elif op == "fdiv":
            if _const(y, 1.0):
                return x
            if _const(y, -1.0):
                return make("fneg", ty, [x])
            reciprocal = _power_of_two_reciprocal(y)
            if reciprocal is not None:
                # Dividing by a power of two and multiplying by its reciprocal
                # round the same real number, so they agree exactly.
                return make("fmul", ty, [x, I.fconst(reciprocal)])
        elif op == "fneg":
            if _is(x, "fneg"):
                return x.args[0]                           # type: ignore[attr-defined]
        elif op == "fabs":
            if _is(x, "fabs"):
                return x
            if _is(x, "fneg"):
                return make("fabs", ty, [x.args[0]])       # type: ignore[attr-defined]
        elif op in ("fmin", "fmax"):
            if _same(x, y):
                return x

        # ── i32: wrapping arithmetic is a ring, so everything goes ───────
        elif op == "iadd":
            if _const(y, 0):
                return x
            if isinstance(y, I.Const) and _is(x, "iadd") and ty == "i32":
                inner = x.args[1]                          # type: ignore[attr-defined]
                if isinstance(inner, I.Const):             # (x + c1) + c2
                    total = ((inner.value + y.value + 0x8000_0000) & 0xFFFF_FFFF) - 0x8000_0000
                    return make("iadd", ty, [x.args[0], I.iconst(total)])  # type: ignore[attr-defined]
        elif op == "isub":
            if _const(y, 0):
                return x
            if _same(x, y):
                return _const_like(ty, 0)
            if isinstance(y, I.Const) and ty == "i32":     # x - c  ->  x + (-c)
                negated = ((-y.value + 0x8000_0000) & 0xFFFF_FFFF) - 0x8000_0000
                return make("iadd", ty, [x, I.iconst(negated)])
        elif op == "imul":
            if _const(y, 1):
                return x
            if _const(y, 0):
                return _const_like(ty, 0)
            if isinstance(y, I.Const) and ty == "i32" and y.value > 0 and \
                    y.value & (y.value - 1) == 0:          # x * 2^k  ->  x << k
                return make("ishl", ty, [x, I.iconst(y.value.bit_length() - 1)])
        elif op == "iand":
            if _const(y, 0):
                return _const_like(ty, 0)
            if _const(y, -1) or _same(x, y):
                return x
        elif op == "ior":
            if _const(y, 0) or _same(x, y):
                return x
            if _const(y, -1):
                return _const_like(ty, -1)
        elif op == "ixor":
            if _const(y, 0):
                return x
            if _same(x, y):
                return _const_like(ty, 0)
        elif op in ("ishl", "ishr_s", "ishr_u"):
            if isinstance(y, I.Const) and y.ty == "i32" and y.value & 31 == 0:
                return x
        elif op in _SAME_OPERAND_COMPARE:
            if _same(x, y):
                return _const_like(ty, _SAME_OPERAND_COMPARE[op])

        # ── bool ─────────────────────────────────────────────────────────
        elif op == "band":
            if _const(y, True) or _same(x, y):
                return x
            if _const(y, False):
                return _const_like(ty, False)
        elif op == "bor":
            if _const(y, False) or _same(x, y):
                return x
            if _const(y, True):
                return _const_like(ty, True)
        elif op == "bnot":
            if _is(x, "bnot"):
                return x.args[0]                           # type: ignore[attr-defined]
            if isinstance(x, I.Op) and x.op in _NEGATED_INT_COMPARE:
                return make(_NEGATED_INT_COMPARE[x.op], ty, list(x.args))
            if _is(x, "feq"):                              # exact even for NaN
                return make("fne", ty, list(x.args))       # type: ignore[attr-defined]
            if _is(x, "fne"):
                return make("feq", ty, list(x.args))       # type: ignore[attr-defined]
        elif op in ("beq", "bne"):
            if isinstance(y, I.Const):
                keeps = _const(y, True) if op == "beq" else _const(y, False)
                flips = _const(y, False) if op == "beq" else _const(y, True)
                if keeps:
                    return x
                if flips:
                    return make("bnot", ty, [x])
        elif op == "select":
            cond, then, other = a
            if isinstance(cond, I.Const) and cond.ty == "bool":
                return then if cond.value else other
            if _const(cond, True):
                return then
            if _const(cond, False):
                return other
            if _same(then, other):
                return then
            if _is(cond, "bnot"):
                return make("select", ty, [cond.args[0], other, then])  # type: ignore[attr-defined]
            if ty in ("bool", "mask") and cond.ty == ty:
                if _const(then, True) and _const(other, False):
                    return cond
                if _const(then, False) and _const(other, True):
                    return make("bnot", ty, [cond])
        return None

    # ── Regions ──────────────────────────────────────────────────────────

    def if_(self, node: I.If) -> None:
        cond = self.v(node.cond)
        if isinstance(cond, I.Const):
            # The condition is known: the arm that runs becomes straight-line code.
            self.instrs((node.then if cond.value else node.els).instrs)
            for phi in node.phis:
                self.sub[phi] = self.v(phi.a if cond.value else phi.b)
            self.changed = True
            return
        if self.if_convert and _cheap(node.then) and _cheap(node.els):
            # Both arms are a few pure operations: run both, then choose.
            self.instrs(node.then.instrs)
            self.instrs(node.els.instrs)
            for phi in node.phis:
                self.sub[phi] = self.make("select", phi.ty,
                                              [cond, self.v(phi.a), self.v(phi.b)])
            self.changed = True
            return
        node.cond = cond
        node.then = self.scoped(node.then)
        node.els = self.scoped(node.els)
        kept = []
        for phi in node.phis:
            phi.a, phi.b = self.v(phi.a), self.v(phi.b)
            if _same(phi.a, phi.b):
                self.sub[phi] = phi.a
                self.changed = True
            else:
                kept.append(phi)
        node.phis = kept
        if not kept and not _has_effect(node.then) and not _has_effect(node.els):
            self.changed = True
            return  # nothing comes out of it
        self.out.append(node)

    def loop(self, node: I.Loop) -> None:
        kept = []
        for var in node.vars:
            var.init = self.v(var.init)
            if var.next is var:
                # Carried around the loop unchanged: it is just its initial value.
                self.sub[var] = var.init
                self.changed = True
            else:
                kept.append(var)
        node.vars = kept
        self.push()
        node.head = self.block(node.head)
        node.cond = self.v(node.cond)
        self.push()
        node.body = self.block(node.body)
        for var in node.vars:
            var.next = self.v(var.next)
        self.pop()
        self.pop()
        if _const(node.cond, False):
            # Never entered. (A condition that depends on the loop's own
            # variables is the unroller's business, not this pass's.)
            for var in node.vars:
                self.sub[var] = var.init
            self.changed = True
            return
        self.out.append(node)

    def call(self, node: I.Call) -> None:
        node.args = [self.v(a) for a in node.args]
        key = ("call", id(node.fn), *map(_key, node.args))
        known = self.table.get(key)
        if known is not None:  # functions are pure: same arguments, same results
            for result, earlier in zip(node.results, known.results, strict=True):  # type: ignore[attr-defined]
                self.sub[result] = earlier
            self.changed = True
            return
        self.out.append(node)
        self.table[key] = node  # type: ignore[assignment]
        self.scopes[-1].append(key)


def _cheap(block: I.Block) -> bool:
    cost = 0
    for instr in block.instrs:
        if not isinstance(instr, I.Op):
            return False
        cost += _SPECULATION_COST.get(instr.op, 1)
    return cost <= IF_CONVERT_LIMIT


def _has_effect(block: I.Block) -> bool:
    return any(isinstance(instr, I.Store) for instr in I.walk(block))


def simplify(fn: I.Function, if_convert: bool = True) -> bool:
    """Simplify ``fn`` in place. Returns True if anything changed."""
    return Simplifier(if_convert).run(fn)
