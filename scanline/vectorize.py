"""The vectorizer: one program, four pixels at a time.

WebAssembly SIMD has 128-bit registers: four ``f32`` side by side, added or
multiplied by a single instruction. The frame loop already steps four columns
at a time (see :mod:`scanline.driver`); this pass rewrites the scalar program
so that each value holds four pixels' worth, one per *lane*. This is the SPMD
model, "single program, multiple data", the one ISPC and GPU shading
languages use.

**Uniform and varying.** Not every value differs between the four pixels. The
time, the params, anything computed from them, and the row's ``p.y`` are the
same in all four lanes: *uniform*. Only what depends on the column is
*varying*. A first pass finds the varying values by following data flow from
the one seed, the lane index, to a fixed point. Uniform values stay scalar, so
a rotation matrix built from ``time`` costs what it did before, and is still
hoisted out of the loops afterwards.

**Straight-line code** maps one to one: ``fadd`` on ``f32`` becomes ``fadd``
on ``f32x4``. A comparison of varying values yields a *mask*, a lane of all
ones or all zeros.

**Control flow** is the real work, because four pixels cannot branch four
ways.

* ``if`` on a uniform condition stays an ``if``.
* ``if`` on a varying condition runs *both* arms for all lanes and then takes,
  lane by lane, the value from the arm that lane wanted (``select`` on a
  mask). This is legal only because no operation has an effect or can trap:
  computing a value nobody takes is merely wasted. An arm that is expensive is
  wrapped in ``if any lane wants it``.
* A loop whose condition is varying keeps running while *any* lane wants to
  continue. A mask of the lanes still running is carried round the loop, and
  each variable advances only in those lanes: a lane that has finished keeps
  the value it finished with, exactly as if it had left the loop.

The result is checked the way everything else is: the four lanes must produce,
bit for bit, what four runs of the scalar program produce.
"""

from __future__ import annotations

from . import ir as I

#: An arm of a varying ``if`` larger than this, or containing a loop, is skipped
#: when no lane takes it.
GUARD_LIMIT = 24

_LEAVES = (I.Const, I.Uniform, I.Arg)
_SHIFTS = ("ishl", "ishr_s", "ishr_u")

LANE_INDEX = I.Const("i32x4", (0, 1, 2, 3))
ALL_LANES = I.Const("mask", (True,) * I.LANES)


def find_varying(fn: I.Function) -> set[I.Value]:
    """The values that can differ between lanes.

    A value is varying if it is the lane index, is computed from a varying
    value, or is chosen by varying control: a phi of an ``if`` with a varying
    condition, or a variable of a loop with a varying exit condition (its lanes
    leave at different times, so they leave with different values).
    """
    varying: set[I.Value] = set()

    def is_varying(value: I.Value) -> bool:
        return isinstance(value, I.Lane) or value in varying

    changed = True

    def add(value: I.Value) -> None:
        nonlocal changed
        if value not in varying:
            varying.add(value)
            changed = True

    def scan(block: I.Block) -> None:
        for instr in block.instrs:
            if isinstance(instr, I.Op):
                if any(is_varying(a) for a in instr.args):
                    add(instr)
            elif isinstance(instr, I.If):
                scan(instr.then)
                scan(instr.els)
                by_control = is_varying(instr.cond)
                for phi in instr.phis:
                    if by_control or is_varying(phi.a) or is_varying(phi.b):
                        add(phi)
            elif isinstance(instr, I.Loop):
                scan(instr.head)
                scan(instr.body)
                by_control = is_varying(instr.cond)
                for var in instr.vars:
                    if by_control or is_varying(var.init) or is_varying(var.next):
                        add(var)

    while changed:  # loops feed values backwards, so repeat until nothing is added
        changed = False
        scan(fn.body)
    return varying


def _heavy(block: I.Block) -> bool:
    for count, instr in enumerate(I.walk(block), start=1):
        if isinstance(instr, I.Loop) or count > GUARD_LIMIT:
            return True
    return False


def _zero(ty: str) -> I.Const:
    return I.Const(ty, ((0.0 if ty == "f32x4" else False if ty == "mask" else 0),) * I.LANES)


class Vectorizer:
    def __init__(self, fn: I.Function) -> None:
        self.fn = fn
        self.varying = find_varying(fn)
        #: scalar value -> its value in the vectorized function
        self.map: dict[I.Value, I.Value] = {}
        self.out: list = []
        #: Mask of the lanes for which the code being emitted really runs, or
        #: None when that is all of them.
        self.active: I.Value | None = None

    def run(self) -> I.Function:
        result = I.Function(self.fn.name, self.fn.args, self.fn.result_types)
        self.out = result.body.instrs
        self.instrs(self.fn.body.instrs)
        return result

    # ── Values ───────────────────────────────────────────────────────────

    def emit(self, op: str, ty: str, *args: I.Value) -> I.Value:
        value = I.Op(op, ty, list(args))
        self.out.append(value)
        return value

    def val(self, old: I.Value) -> I.Value:
        if isinstance(old, I.Lane):
            return LANE_INDEX
        if isinstance(old, _LEAVES):
            return old
        return self.map[old]

    def vec(self, value: I.Value) -> I.Value:
        """``value`` as a vector: itself, or the scalar repeated in every lane."""
        if value.is_vector:
            return value
        if isinstance(value, I.Const):
            return I.Const(I.VECTOR_OF[value.ty], (value.value,) * I.LANES)
        return self.emit("splat", I.VECTOR_OF[value.ty], value)

    # ── Instructions ─────────────────────────────────────────────────────

    def instrs(self, instrs: list) -> None:
        for instr in instrs:
            if isinstance(instr, I.Op):
                self.op(instr)
            elif isinstance(instr, I.If):
                self.if_(instr)
            elif isinstance(instr, I.Loop):
                self.loop(instr)
            elif isinstance(instr, I.Store):
                address = self.val(instr.addr)
                assert not address.is_vector and self.active is None, \
                    "only the frame loop stores, and never under varying control"
                self.out.append(I.Store(address, self.vec(self.val(instr.value))))
            else:
                raise AssertionError("calls must be inlined before vectorizing")

    def op(self, old: I.Op) -> None:
        args = [self.val(a) for a in old.args]
        if old not in self.varying:
            self.map[old] = self.emit(old.op, old.ty, *args)
            return
        ty = I.VECTOR_OF[old.ty]
        if old.op in _SHIFTS:
            if args[1].is_vector:
                # SIMD shifts take one count for all lanes. A count that varies
                # is rare; handle it one lane at a time.
                self.map[old] = self.lane_by_lane(old, args)
            else:
                self.map[old] = self.emit(old.op, ty, self.vec(args[0]), args[1])
        elif old.op == "select":
            # The condition may be one bool for all lanes or a mask; the arms are vectors.
            self.map[old] = self.emit("select", ty, args[0], self.vec(args[1]), self.vec(args[2]))
        else:
            self.map[old] = self.emit(old.op, ty, *[self.vec(a) for a in args])

    def lane_by_lane(self, old: I.Op, args: list[I.Value]) -> I.Value:
        lanes = []
        for lane in range(I.LANES):
            scalars = [self.emit("extract", I.SCALAR_OF[a.ty], a, I.iconst(lane))
                       if a.is_vector else a for a in args]
            lanes.append(self.emit(old.op, old.ty, *scalars))
        return self.emit("pack", I.VECTOR_OF[old.ty], *lanes)

    def if_(self, old: I.If) -> None:
        cond = self.val(old.cond)
        if not cond.is_vector:
            self.uniform_if(old, cond)
            return
        # A varying condition: run both arms, then blend their results by lane.
        then_values = self.arm(old.then, cond, True, [phi.a for phi in old.phis])
        else_values = self.arm(old.els, cond, False, [phi.b for phi in old.phis])
        for phi, a, b in zip(old.phis, then_values, else_values, strict=True):
            self.map[phi] = self.emit("select", I.VECTOR_OF[phi.ty], cond,
                                      self.vec(a), self.vec(b))

    def uniform_if(self, old: I.If, cond: I.Value) -> None:
        node = I.If(cond)
        outer = self.out
        sides = []
        for block, new_block, pick in ((old.then, node.then, "a"), (old.els, node.els, "b")):
            self.out = new_block.instrs
            self.instrs(block.instrs)
            values = []
            for phi in old.phis:
                value = self.val(getattr(phi, pick))
                # A phi fed a varying value on one side needs a vector on both.
                values.append(self.vec(value) if phi in self.varying else value)
            sides.append(values)
        self.out = outer
        for phi, a, b in zip(old.phis, sides[0], sides[1], strict=True):
            new_phi = I.Phi(a.ty, node, a, b)
            node.phis.append(new_phi)
            self.map[phi] = new_phi
        self.out.append(node)

    def arm(self, block: I.Block, cond: I.Value, wanted: bool,
            outputs: list[I.Value]) -> list[I.Value]:
        """Emit one arm of a varying ``if``; return the new values of ``outputs``."""
        if not _heavy(block):
            self.instrs(block.instrs)
            return [self.val(v) for v in outputs]
        # Expensive, or it has a loop that needs to know which lanes are real:
        # compute the mask of lanes taking this arm, and skip it if there are none.
        mask = cond if wanted else self.emit("bnot", "mask", cond)
        if self.active is not None:
            mask = self.emit("band", "mask", self.active, mask)
        guard = I.If(self.emit("any", "bool", mask))
        outer_out, outer_active = self.out, self.active
        self.out, self.active = guard.then.instrs, mask
        self.instrs(block.instrs)
        inner = [self.vec(self.val(v)) for v in outputs]
        self.out, self.active = outer_out, outer_active
        results: list[I.Value] = []
        for value in inner:
            # When the arm is skipped no lane will take its value, so any will do.
            phi = I.Phi(value.ty, guard, value, _zero(value.ty))
            guard.phis.append(phi)
            results.append(phi)
        self.out.append(guard)
        return results

    def loop(self, old: I.Loop) -> None:
        node = I.Loop()
        for var in old.vars:
            init = self.val(var.init)
            if var in self.varying:
                init = self.vec(init)
            new_var = I.LoopVar(init.ty, node, init)
            node.vars.append(new_var)
            self.map[var] = new_var
        user_vars = list(node.vars)
        outer_out, outer_active = self.out, self.active

        if old.cond not in self.varying:
            # Every lane runs the same number of times: an ordinary loop over vectors.
            self.out = node.head.instrs
            self.instrs(old.head.instrs)
            node.cond = self.val(old.cond)
            self.out = node.body.instrs
            self.instrs(old.body.instrs)
            for var, new_var in zip(old.vars, user_vars, strict=True):
                step = self.val(var.next)
                new_var.next = self.vec(step) if new_var.is_vector else step
        else:
            # Lanes leave at different times. `alive` is the lanes still looping.
            alive = I.LoopVar("mask", node, outer_active if outer_active is not None
                              else ALL_LANES)
            node.vars.append(alive)
            self.out = node.head.instrs
            self.instrs(old.head.instrs)
            running = self.emit("band", "mask", alive, self.vec(self.val(old.cond)))
            node.cond = self.emit("any", "bool", running)
            self.out = node.body.instrs
            self.active = running
            self.instrs(old.body.instrs)
            for var, new_var in zip(old.vars, user_vars, strict=True):
                # Advance only the lanes that ran this iteration; the rest keep
                # the value they left the loop with.
                step = self.vec(self.val(var.next))
                new_var.next = self.emit("select", new_var.ty, running, step, new_var)
            alive.next = running

        self.out, self.active = outer_out, outer_active
        self.out.append(node)


def vectorize(fn: I.Function) -> I.Function:
    """The SIMD version of a call-free function built with ``lanes=4``."""
    return Vectorizer(fn).run()
