"""Code generation: IR to WebAssembly instructions.

WebAssembly is a stack machine with structured control flow, and the IR is
structured SSA, so there is little distance to cover:

* an ``If`` region is an ``if`` ... ``else`` ... ``end``;
* a ``Loop`` region is ``block (loop head; exit-if-false; body; repeat)``;
* a value is a local variable, or nothing at all.

"Nothing at all" is the one piece of real work here. The naive translation
gives every value a local: compute, ``local.set``, and ``local.get`` at each
use. But a value that is used exactly once, in the block that defines it, never
needs a name. It can be computed right where it is consumed and left on the
stack, so ``a*b + c`` becomes three pushes and two operators instead of five
locals' worth of traffic. Because operations are pure, moving one down to its
use changes nothing. This is the pass ``trees`` turns on; with it off, the
output is the naive translation, kept so the difference can be measured.

Values leave regions through locals. A phi is a local assigned at the end of
both arms; a loop variable is a local assigned before the loop and again at
the end of each iteration. Those assignments must happen all at once (think of
a loop that swaps two variables), so the new values are all pushed first and
then popped into place.
"""

from __future__ import annotations

from .. import ir as I
from ..types import UNIFORM_BASE
from . import encoder as E

#: Longest chain of operations folded into one expression. Beyond it a local is
#: used, which keeps this recursive generator, and readers, out of trouble.
MAX_TREE_DEPTH = 40

_WASM_TYPE = {"i32": E.I32, "bool": E.I32, "f32": E.F32,
              "f32x4": E.V128, "i32x4": E.V128, "mask": E.V128}

_SCALAR = {
    "fadd": "f32.add", "fsub": "f32.sub", "fmul": "f32.mul", "fdiv": "f32.div",
    "fmin": "f32.min", "fmax": "f32.max", "fabs": "f32.abs", "fneg": "f32.neg",
    "fsqrt": "f32.sqrt", "ffloor": "f32.floor", "fceil": "f32.ceil", "ftrunc": "f32.trunc",
    "fnearest": "f32.nearest",
    "feq": "f32.eq", "fne": "f32.ne", "flt": "f32.lt", "fle": "f32.le", "fgt": "f32.gt",
    "fge": "f32.ge",
    "i2f": "f32.convert_i32_s", "f2i": "i32.trunc_sat_f32_s",
    "fbits": "i32.reinterpret_f32", "ibits": "f32.reinterpret_i32",
    "iadd": "i32.add", "isub": "i32.sub", "imul": "i32.mul",
    "iand": "i32.and", "ior": "i32.or", "ixor": "i32.xor",
    "ishl": "i32.shl", "ishr_s": "i32.shr_s", "ishr_u": "i32.shr_u",
    "ieq": "i32.eq", "ine": "i32.ne", "ilt": "i32.lt_s", "ile": "i32.le_s",
    "igt": "i32.gt_s", "ige": "i32.ge_s",
    # A bool is an i32 that is 0 or 1.
    "band": "i32.and", "bor": "i32.or", "bnot": "i32.eqz", "beq": "i32.eq", "bne": "i32.ne",
}

_VECTOR = {
    "fadd": "f32x4.add", "fsub": "f32x4.sub", "fmul": "f32x4.mul", "fdiv": "f32x4.div",
    "fmin": "f32x4.min", "fmax": "f32x4.max", "fabs": "f32x4.abs", "fneg": "f32x4.neg",
    "fsqrt": "f32x4.sqrt", "ffloor": "f32x4.floor", "fceil": "f32x4.ceil",
    "ftrunc": "f32x4.trunc", "fnearest": "f32x4.nearest",
    "feq": "f32x4.eq", "fne": "f32x4.ne", "flt": "f32x4.lt", "fle": "f32x4.le",
    "fgt": "f32x4.gt", "fge": "f32x4.ge",
    "i2f": "f32x4.convert_i32x4_s", "f2i": "i32x4.trunc_sat_f32x4_s",
    "iadd": "i32x4.add", "isub": "i32x4.sub", "imul": "i32x4.mul",
    "iand": "v128.and", "ior": "v128.or", "ixor": "v128.xor",
    "ishl": "i32x4.shl", "ishr_s": "i32x4.shr_s", "ishr_u": "i32x4.shr_u",
    "ieq": "i32x4.eq", "ine": "i32x4.ne", "ilt": "i32x4.lt_s", "ile": "i32x4.le_s",
    "igt": "i32x4.gt_s", "ige": "i32x4.ge_s",
    # A mask lane is all ones or all zeros, so logic is bitwise.
    "band": "v128.and", "bor": "v128.or", "bnot": "v128.not", "bne": "v128.xor",
}


class _FunctionCodegen:
    def __init__(self, fn: I.Function, index_of: dict[I.Function, int], trees: bool) -> None:
        self.fn = fn
        self.index_of = index_of
        self.trees = trees
        self.code: list[tuple] = []
        self.uses: dict[I.Value, int] = {}
        #: For a value used once: the block that use is evaluated in.
        self.used_in: dict[I.Value, I.Block] = {}
        self.defined_in: dict[I.Value, I.Block] = {}
        self.inline: set[I.Value] = set()
        self.local: dict[I.Value, int] = {}
        self.uniforms: list[I.Uniform] = []
        self.local_types: list[int] = []
        self.local_names: list[str] = []

    # ── Analysis: who uses what, and where ───────────────────────────────

    def use(self, value: I.Value, block: I.Block) -> None:
        if isinstance(value, I.Const):
            return
        self.uses[value] = self.uses.get(value, 0) + 1
        self.used_in[value] = block

    def count(self, block: I.Block) -> None:
        for instr in block.instrs:
            if isinstance(instr, I.Op):
                self.defined_in[instr] = block
                for arg in instr.args:
                    self.use(arg, block)
            elif isinstance(instr, I.If):
                self.use(instr.cond, block)
                self.count(instr.then)
                self.count(instr.els)
                for phi in instr.phis:  # read at the end of each arm
                    self.use(phi.a, instr.then)
                    self.use(phi.b, instr.els)
            elif isinstance(instr, I.Loop):
                for var in instr.vars:
                    self.use(var.init, block)
                self.count(instr.head)
                self.use(instr.cond, instr.head)
                self.count(instr.body)
                for var in instr.vars:
                    self.use(var.next, instr.body)
            elif isinstance(instr, I.Store):
                self.use(instr.addr, block)
                self.use(instr.value, block)
            elif isinstance(instr, I.Call):
                for arg in instr.args:
                    self.use(arg, block)

    def choose_trees(self, block: I.Block, depth: dict[I.Value, int]) -> None:
        """Decide which operations are emitted at their single use instead of into a local."""

        def consider(value: I.Value, user_depth: int) -> int:
            if (isinstance(value, I.Op) and self.uses.get(value) == 1
                    and self.used_in[value] is self.defined_in.get(value)
                    and depth.get(value, 1) < MAX_TREE_DEPTH):
                self.inline.add(value)
                return max(user_depth, depth.get(value, 1) + 1)
            return user_depth

        for instr in block.instrs:
            if isinstance(instr, I.Op):
                d = 1
                for arg in instr.args:
                    d = consider(arg, d)
                depth[instr] = d
            elif isinstance(instr, I.If):
                consider(instr.cond, 1)
                self.choose_trees(instr.then, depth)
                self.choose_trees(instr.els, depth)
                for phi in instr.phis:
                    consider(phi.a, 1)
                    consider(phi.b, 1)
            elif isinstance(instr, I.Loop):
                for var in instr.vars:
                    consider(var.init, 1)
                self.choose_trees(instr.head, depth)
                consider(instr.cond, 1)
                self.choose_trees(instr.body, depth)
                for var in instr.vars:
                    consider(var.next, 1)
            elif isinstance(instr, I.Store):
                consider(instr.addr, 1)
                consider(instr.value, 1)
            elif isinstance(instr, I.Call):
                for arg in instr.args:
                    consider(arg, 1)

    # ── Locals ───────────────────────────────────────────────────────────

    def assign_locals(self) -> None:
        wanted: list[tuple[I.Value, str]] = []
        uniforms: dict[I.Uniform, None] = {}

        def note(value: I.Value) -> None:
            if isinstance(value, I.Uniform):
                uniforms.setdefault(value)

        def visit(block: I.Block) -> None:
            for instr in block.instrs:
                if isinstance(instr, I.Op):
                    for arg in instr.args:
                        note(arg)
                    if instr not in self.inline:
                        wanted.append((instr, "v"))
                elif isinstance(instr, I.If):
                    note(instr.cond)
                    visit(instr.then)
                    visit(instr.els)
                    for phi in instr.phis:
                        note(phi.a)
                        note(phi.b)
                        wanted.append((phi, "phi"))
                elif isinstance(instr, I.Loop):
                    for var in instr.vars:
                        note(var.init)
                        wanted.append((var, "loop"))
                    visit(instr.head)
                    note(instr.cond)
                    visit(instr.body)
                    for var in instr.vars:
                        note(var.next)
                elif isinstance(instr, I.Store):
                    note(instr.addr)
                    note(instr.value)
                elif isinstance(instr, I.Call):
                    for arg in instr.args:
                        note(arg)
                    wanted.extend((result, "ret") for result in instr.results)

        visit(self.fn.body)
        for result in self.fn.results:
            note(result)
        self.uniforms = sorted(uniforms, key=lambda u: (u.slot, u.ty))
        for arg in self.fn.args:
            self.local[arg] = len(self.local_names)
            self.local_names.append(arg.name.replace(".", "_"))
        # WebAssembly declares locals in runs of one type, so group them by type.
        everything = [(u, f"u{u.slot}") for u in self.uniforms] + [
            (value, kind) for value, kind in wanted]
        for wasm_type in (E.I32, E.F32, E.V128):
            for value, kind in everything:
                if _WASM_TYPE[value.ty] != wasm_type:
                    continue
                index = len(self.local_names)
                self.local[value] = index
                self.local_types.append(wasm_type)
                self.local_names.append(kind if kind.startswith("u") and kind[1:].isdigit()
                                        else f"{kind}{index}")

    # ── Emission ─────────────────────────────────────────────────────────

    def emit(self, *instr: object) -> None:
        self.code.append(instr)

    def generate(self) -> E.Function:
        self.count(self.fn.body)
        for result in self.fn.results:
            self.use(result, self.fn.body)
        if self.trees:
            self.choose_trees(self.fn.body, {})
        self.assign_locals()
        # Read each uniform the function needs once, up front. They cannot
        # change during the call, and a local is cheaper than a load in a loop.
        for uniform in self.uniforms:
            self.emit("i32.const", UNIFORM_BASE)
            self.emit("f32.load" if uniform.ty == "f32" else "i32.load", 2, uniform.slot * 4)
            self.emit("local.set", self.local[uniform])
        self.block(self.fn.body)
        for result in self.fn.results:
            self.value(result)
        return E.Function(
            self.fn.name.replace("$", "."),
            [_WASM_TYPE[a.ty] for a in self.fn.args],
            [_WASM_TYPE[t] for t in self.fn.result_types],
            self.local_types, self.code, self.local_names)

    def value(self, value: I.Value) -> None:
        """Push ``value`` onto the stack."""
        if isinstance(value, I.Const):
            if value.ty == "f32":
                self.emit("f32.const", value.value)
            elif value.ty == "i32":
                self.emit("i32.const", value.value)
            elif value.ty == "bool":
                self.emit("i32.const", 1 if value.value else 0)
            else:
                self.emit("v128.const", value.ty, value.value)
        elif value in self.inline:
            self.expression(value)  # type: ignore[arg-type]
        else:
            self.emit("local.get", self.local[value])

    def set_all(self, targets: list[I.Value], values: list[I.Value]) -> None:
        """Assign ``values`` to ``targets`` simultaneously: push all, then pop all."""
        for value in values:
            self.value(value)
        for target in reversed(targets):
            self.emit("local.set", self.local[target])

    def block(self, block: I.Block) -> None:
        for instr in block.instrs:
            if isinstance(instr, I.Op):
                if instr not in self.inline:
                    self.expression(instr)
                    self.emit("local.set", self.local[instr])
            elif isinstance(instr, I.If):
                self.value(instr.cond)
                self.emit("if")
                self.block(instr.then)
                self.set_all(list(instr.phis), [phi.a for phi in instr.phis])
                if instr.els.instrs or instr.phis:
                    self.emit("else")
                    self.block(instr.els)
                    self.set_all(list(instr.phis), [phi.b for phi in instr.phis])
                self.emit("end")
            elif isinstance(instr, I.Loop):
                self.set_all(list(instr.vars), [var.init for var in instr.vars])
                self.emit("block")
                self.emit("loop")
                self.block(instr.head)
                self.value(instr.cond)
                self.emit("i32.eqz")
                self.emit("br_if", 1)          # leave: out of the enclosing block
                self.block(instr.body)
                self.set_all(list(instr.vars), [var.next for var in instr.vars])
                self.emit("br", 0)             # again: back to the top of the loop
                self.emit("end")
                self.emit("end")
            elif isinstance(instr, I.Store):
                self.value(instr.addr)
                self.value(instr.value)
                self.emit("v128.store" if instr.value.is_vector else "i32.store", 2, 0)
            elif isinstance(instr, I.Call):
                for arg in instr.args:
                    self.value(arg)
                self.emit("call", self.index_of[instr.fn])
                for result in reversed(instr.results):
                    self.emit("local.set", self.local[result])
            else:  # pragma: no cover
                raise AssertionError(instr)

    def expression(self, op: I.Op) -> None:
        """Push the result of ``op``, computing its operands first."""
        name, args = op.op, op.args
        vector = op.is_vector or any(a.is_vector for a in args)
        if not vector:
            if name == "select":
                self.value(args[1])
                self.value(args[2])
                self.value(args[0])
                self.emit("select")
            elif name == "b2i":
                self.value(args[0])            # already 0 or 1
            else:
                for arg in args:
                    self.value(arg)
                self.emit(_SCALAR[name])
            return

        if name == "select":
            self.value(args[1])
            self.value(args[2])
            self.value(args[0])
            # A mask picks lane by lane; a single bool picks one whole vector.
            self.emit("v128.bitselect" if args[0].is_vector else "select_v128")
        elif name == "splat":
            source = args[0]
            if source.ty == "bool":            # 0 or 1  ->  0 or -1 in every lane
                self.emit("i32.const", 0)
                self.value(source)
                self.emit("i32.sub")
                self.emit("i32x4.splat")
            else:
                self.value(source)
                self.emit("f32x4.splat" if source.ty == "f32" else "i32x4.splat")
        elif name == "any":
            self.value(args[0])
            self.emit("v128.any_true")
        elif name == "extract":
            self.value(args[0])
            lane = args[1].value               # type: ignore[attr-defined]
            if args[0].ty == "f32x4":
                self.emit("f32x4.extract_lane", lane)
            else:
                self.emit("i32x4.extract_lane", lane)
                if args[0].ty == "mask":       # -1 or 0  ->  1 or 0
                    self.emit("i32.const", 1)
                    self.emit("i32.and")
        elif name == "pack":
            kind = "f32x4" if op.ty == "f32x4" else "i32x4"
            for lane, arg in enumerate(args):
                if op.ty == "mask":
                    self.emit("i32.const", 0)
                    self.value(arg)
                    self.emit("i32.sub")
                else:
                    self.value(arg)
                if lane == 0:
                    self.emit(f"{kind}.splat")
                else:
                    self.emit(f"{kind}.replace_lane", lane)
        elif name in ("fbits", "ibits"):
            self.value(args[0])                # the same 128 bits, read differently
        elif name == "b2i":
            self.value(args[0])
            self.emit("i32x4.abs")             # -1 or 0  ->  1 or 0
        elif name == "beq":
            self.value(args[0])
            self.value(args[1])
            self.emit("v128.xor")
            self.emit("v128.not")
        else:
            for arg in args:
                self.value(arg)
            self.emit(_VECTOR[name])


def generate(root: I.Function, trees: bool = True) -> E.Module:
    """The WebAssembly module for ``root`` (exported) and the functions it calls."""
    order = I.reachable(root)  # callees first, so every call target has an index
    index_of = {fn: index for index, fn in enumerate(order)}
    module = E.Module()
    for fn in order:
        module.add(_FunctionCodegen(fn, index_of, trees).generate(), export=fn is root)
    return module
