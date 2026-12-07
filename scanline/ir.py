"""The intermediate representation: structured SSA.

Every value is defined exactly once (static single assignment), but there is
no control-flow graph. Control stays structured, as nested ``If`` and ``Loop``
regions, because the target is WebAssembly, whose own control flow is nested
blocks. An IR that never leaves structured form needs no algorithm to get back
into it, and "defined before use" is simply "written earlier or in an
enclosing region".

Where a CFG would have phi nodes, this IR has two things:

* an ``If`` carries a list of :class:`Phi` values, each naming the value to
  take from the ``then`` side and from the ``else`` side;
* a ``Loop`` carries a list of :class:`LoopVar` values, each with an initial
  value and the value for the next iteration.

A loop runs like this::

    vars = their initial values
    repeat:
        run ``head``                      (computes ``cond`` from the vars)
        if not cond: stop                 (the vars keep their current values)
        run ``body``
        vars = their ``next`` values      (all at once)

After the loop, a ``LoopVar`` means the value it had when the loop stopped.

Types are ``f32``, ``i32`` and ``bool``, plus their four-lane SIMD forms
``f32x4``, ``i32x4`` and ``mask`` once the vectorizer has run. There are no
vectors in the language sense here: lowering splits a ``vec3`` into three
scalar values, so no later pass ever has to reason about aggregates.

All operations are pure and none can trap (integer division is not in the
language, float-to-int conversion saturates). So any operation may be moved,
duplicated, removed when unused, or run when its result is not needed. Every
pass relies on that; the only instruction with an effect is :class:`Store`.
"""

from __future__ import annotations

from itertools import count

from .f32 import bits, f32

SCALAR_TYPES = ("f32", "i32", "bool")
VECTOR_OF = {"f32": "f32x4", "i32": "i32x4", "bool": "mask"}
SCALAR_OF = {v: k for k, v in VECTOR_OF.items()}
I_VECTOR_TYPES = tuple(SCALAR_OF)
LANES = 4

_ids = count(1)


class Value:
    """Something an instruction can use as an operand."""

    __slots__ = ("ty", "id")

    def __init__(self, ty: str) -> None:
        self.ty = ty
        self.id = next(_ids)

    @property
    def is_vector(self) -> bool:
        return self.ty in SCALAR_OF


class Const(Value):
    """A literal. Two constants with the same type and bits are the same value."""

    __slots__ = ("value", "key")

    def __init__(self, ty: str, value: object) -> None:
        super().__init__(ty)
        self.value = value
        if ty == "f32":
            pattern: object = bits(value)  # type: ignore[arg-type]  # tells -0.0 from 0.0
        elif ty == "f32x4":
            pattern = tuple(bits(lane) for lane in value)  # type: ignore[union-attr]
        else:
            pattern = value
        self.key = (ty, pattern)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Const) and other.key == self.key

    def __hash__(self) -> int:
        return hash(self.key)


class Uniform(Value):
    """A slot of the host's uniform block. It does not change during ``render``."""

    __slots__ = ("slot",)

    def __init__(self, ty: str, slot: int) -> None:
        super().__init__(ty)
        self.slot = slot

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Uniform) and other.slot == self.slot and other.ty == self.ty

    def __hash__(self) -> int:
        return hash(("uniform", self.slot, self.ty))


class Arg(Value):
    """A function parameter."""

    __slots__ = ("name",)

    def __init__(self, ty: str, name: str) -> None:
        super().__init__(ty)
        self.name = name


class Lane(Value):
    """Which pixel of a SIMD group this is: 0, 1, 2, 3 across the four lanes.

    The frame loop adds it to the column counter. It is the one value that
    differs between lanes to begin with; everything "varying" in a vectorized
    program is varying because it depends on this.
    """

    __slots__ = ()

    def __init__(self) -> None:
        super().__init__("i32")


class Op(Value):
    """A pure operation: ``op`` applied to ``args``."""

    __slots__ = ("op", "args")

    def __init__(self, op: str, ty: str, args: list[Value]) -> None:
        super().__init__(ty)
        self.op = op
        self.args = args


class Phi(Value):
    """The value of a variable after an ``If``: ``a`` if it was taken, else ``b``."""

    __slots__ = ("owner", "a", "b")

    def __init__(self, ty: str, owner: If, a: Value, b: Value) -> None:
        super().__init__(ty)
        self.owner = owner
        self.a = a
        self.b = b


class LoopVar(Value):
    """A value carried around a loop: ``init`` on entry, ``next`` each time round."""

    __slots__ = ("owner", "init", "next")

    def __init__(self, ty: str, owner: Loop, init: Value) -> None:
        super().__init__(ty)
        self.owner = owner
        self.init = init
        self.next: Value = self


class Result(Value):
    """One result of a :class:`Call`."""

    __slots__ = ("owner", "index")

    def __init__(self, ty: str, owner: Call, index: int) -> None:
        super().__init__(ty)
        self.owner = owner
        self.index = index


class Block:
    """A straight-line sequence of instructions (which may contain regions)."""

    __slots__ = ("instrs",)

    def __init__(self, instrs: list | None = None) -> None:
        self.instrs: list = instrs if instrs is not None else []


class If:
    __slots__ = ("cond", "then", "els", "phis")

    def __init__(self, cond: Value) -> None:
        self.cond = cond
        self.then = Block()
        self.els = Block()
        self.phis: list[Phi] = []


class Loop:
    __slots__ = ("vars", "head", "cond", "body")

    def __init__(self) -> None:
        self.vars: list[LoopVar] = []
        self.head = Block()
        self.cond: Value = Const("bool", False)
        self.body = Block()


class Call:
    __slots__ = ("fn", "args", "results")

    def __init__(self, fn: Function, args: list[Value]) -> None:
        self.fn = fn
        self.args = args
        self.results = [Result(ty, self, i) for i, ty in enumerate(fn.result_types)]


class Store:
    """Write 4 bytes (or 16, for an ``i32x4``) to linear memory. The one effect."""

    __slots__ = ("addr", "value")

    def __init__(self, addr: Value, value: Value) -> None:
        self.addr = addr
        self.value = value


class Function:
    __slots__ = ("name", "args", "body", "results", "result_types")

    def __init__(self, name: str, args: list[Arg], result_types: list[str]) -> None:
        self.name = name
        self.args = args
        self.body = Block()
        self.results: list[Value] = []
        self.result_types = result_types


# ── Constants ────────────────────────────────────────────────────────────────

TRUE = Const("bool", True)
FALSE = Const("bool", False)


def fconst(value: float) -> Const:
    return Const("f32", value)


def iconst(value: int) -> Const:
    return Const("i32", value)


def bconst(value: bool) -> Const:
    return TRUE if value else FALSE


# ── Operations ───────────────────────────────────────────────────────────────

#: Opcodes whose two operands can be swapped without changing the result.
COMMUTATIVE = frozenset({
    "fadd", "fmul", "fmin", "fmax", "feq", "fne",
    "iadd", "imul", "iand", "ior", "ixor", "ieq", "ine",
    "band", "bor", "beq", "bne",
})

#: The result type of each opcode on scalars ("=" means: the type of its operands).
RESULT_TYPE = {
    "fadd": "f32", "fsub": "f32", "fmul": "f32", "fdiv": "f32",
    "fneg": "f32", "fabs": "f32", "fsqrt": "f32",
    "ffloor": "f32", "fceil": "f32", "ftrunc": "f32", "fnearest": "f32",
    "fmin": "f32", "fmax": "f32",
    "feq": "bool", "fne": "bool", "flt": "bool", "fle": "bool", "fgt": "bool", "fge": "bool",
    "i2f": "f32", "f2i": "i32", "fbits": "i32", "ibits": "f32",
    "iadd": "i32", "isub": "i32", "imul": "i32",
    "iand": "i32", "ior": "i32", "ixor": "i32",
    "ishl": "i32", "ishr_s": "i32", "ishr_u": "i32",
    "ieq": "bool", "ine": "bool", "ilt": "bool", "ile": "bool", "igt": "bool", "ige": "bool",
    "band": "bool", "bor": "bool", "bnot": "bool", "beq": "bool", "bne": "bool",
    "b2i": "i32",
    "select": "=",
    # Vector-only operations, introduced by the vectorizer.
    "splat": "=", "any": "bool",
}


# ── Walking and measuring ────────────────────────────────────────────────────


def walk(block: Block):
    """Every instruction in ``block`` and the regions inside it, in program order."""
    for instr in block.instrs:
        yield instr
        if isinstance(instr, If):
            yield from walk(instr.then)
            yield from walk(instr.els)
        elif isinstance(instr, Loop):
            yield from walk(instr.head)
            yield from walk(instr.body)


def size(fn: Function) -> int:
    """How many instructions a function has: the unit every pass reports in."""
    total = 0
    pending = [fn.body]
    while pending:  # a loop, not `walk`: this runs after every pass
        block = pending.pop()
        total += len(block.instrs)
        for instr in block.instrs:
            kind = type(instr)
            if kind is If:
                pending.append(instr.then)
                pending.append(instr.els)
            elif kind is Loop:
                pending.append(instr.head)
                pending.append(instr.body)
    return total


def functions_called(fn: Function) -> list[Function]:
    """The distinct functions ``fn`` calls directly, in first-call order."""
    seen: dict[int, Function] = {}
    for instr in walk(fn.body):
        if isinstance(instr, Call):
            seen.setdefault(id(instr.fn), instr.fn)
    return list(seen.values())


def reachable(root: Function) -> list[Function]:
    """``root`` and everything it calls, callees before callers."""
    order: list[Function] = []
    seen: set[int] = set()

    def visit(fn: Function) -> None:
        if id(fn) in seen:
            return
        seen.add(id(fn))
        for callee in functions_called(fn):
            visit(callee)
        order.append(fn)

    visit(root)
    return order


# ── Printing ─────────────────────────────────────────────────────────────────


class Printer:
    """Writes IR as text. Values are numbered in the order they are printed."""

    def __init__(self) -> None:
        self.names: dict[int, str] = {}
        self.lines: list[str] = []

    def name(self, value: Value) -> str:
        if isinstance(value, Const):
            return _literal(value)
        if isinstance(value, Uniform):
            return f"uniform[{value.slot}]"
        if isinstance(value, Lane):
            return "lane"
        if isinstance(value, Arg):
            return value.name
        key = id(value)
        if key not in self.names:
            self.names[key] = f"v{len(self.names)}"
        return self.names[key]

    def function(self, fn: Function) -> str:
        args = ", ".join(f"{a.name}: {a.ty}" for a in fn.args)
        results = ", ".join(fn.result_types)
        self.lines.append(f"fn {fn.name}({args})" + (f" -> ({results})" if results else "") + " {")
        self.block(fn.body, 1)
        if fn.results:
            self.lines.append("  return " + ", ".join(self.name(v) for v in fn.results))
        self.lines.append("}")
        return "\n".join(self.lines)

    def block(self, block: Block, depth: int) -> None:
        pad = "  " * depth
        for instr in block.instrs:
            if isinstance(instr, Op):
                operands = ", ".join(self.name(a) for a in instr.args)
                self.lines.append(f"{pad}{self.name(instr)}: {instr.ty} = {instr.op} {operands}")
            elif isinstance(instr, Store):
                self.lines.append(
                    f"{pad}store {self.name(instr.addr)}, {self.name(instr.value)}")
            elif isinstance(instr, Call):
                outs = ", ".join(self.name(r) for r in instr.results)
                operands = ", ".join(self.name(a) for a in instr.args)
                self.lines.append(f"{pad}{outs} = call {instr.fn.name}({operands})")
            elif isinstance(instr, If):
                self.lines.append(f"{pad}if {self.name(instr.cond)} {{")
                self.block(instr.then, depth + 1)
                if instr.els.instrs:
                    self.lines.append(f"{pad}}} else {{")
                    self.block(instr.els, depth + 1)
                self.lines.append(f"{pad}}}")
                for phi in instr.phis:
                    self.lines.append(f"{pad}{self.name(phi)}: {phi.ty} = "
                                      f"phi {self.name(phi.a)}, {self.name(phi.b)}")
            elif isinstance(instr, Loop):
                header = ", ".join(f"{self.name(v)}: {v.ty} = {self.name(v.init)}"
                                   for v in instr.vars)
                self.lines.append(f"{pad}loop ({header}) {{")
                self.block(instr.head, depth + 1)
                self.lines.append(f"{pad}  while {self.name(instr.cond)}")
                self.block(instr.body, depth + 1)
                nexts = ", ".join(f"{self.name(v)} <- {self.name(v.next)}" for v in instr.vars)
                self.lines.append(f"{pad}  next {nexts}")
                self.lines.append(f"{pad}}}")


def _literal(value: Const) -> str:
    v = value.value
    if value.ty == "bool":
        return "true" if v else "false"
    if value.ty == "f32":
        return _float(v)  # type: ignore[arg-type]
    if value.ty in I_VECTOR_TYPES:
        lanes = [_float(lane) if value.ty == "f32x4" else str(lane).lower()
                 for lane in v]  # type: ignore[union-attr]
        if len(set(lanes)) == 1:
            return f"<{lanes[0]} x{LANES}>"   # the same value in every lane
        return "<" + ", ".join(lanes) + ">"
    return str(v)


def _float(v: float) -> str:
    """The shortest decimal that names this 32-bit float exactly."""
    if v != v or v in (float("inf"), float("-inf")):
        return "nan" if v != v else ("inf" if v > 0 else "-inf")
    for digits in range(1, 10):
        text = f"{v:.{digits}g}"
        if f32(float(text)) == v:
            break
    return text if any(c in text for c in ".en") else text + ".0"


def dump(fn: Function) -> str:
    """The function as text."""
    return Printer().function(fn)


def dump_all(root: Function) -> str:
    """``root`` and every function it still calls, as text."""
    return "\n\n".join(dump(fn) for fn in reversed(reachable(root)))
