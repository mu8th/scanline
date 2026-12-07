"""Loop unrolling: a loop that runs a known, small number of times becomes
that many copies of its body.

``for octave in 0..5`` in a noise function is the typical case. Unrolled, each
copy has its own constant ``octave``, so the amplitude ``0.5``, ``0.25``, ...
folds to a literal, the loop counter and its compare disappear, and when the
loop sat inside a per-pixel loop the vectorizer no longer has a loop there to
reason about at all.

To learn the trip count the pass simply runs the loop's control at compile
time. Starting from the initial values that are constants, it evaluates the
exit condition and the next values, again and again, with the interpreter's
own arithmetic. If the condition comes out false after a few rounds, the trip
count is that number, exactly, with no pattern matching on the shape of the
loop. If the condition ever depends on something not known at compile time (a
pixel's position, a param, a ``break`` that depends on data), the loop is left
alone.
"""

from __future__ import annotations

from .. import ir as I
from ..irinterp import Machine
from .inline import clone_block

#: Loops are unrolled up to this many iterations.
MAX_TRIPS = 16
#: ...and only while one loop's copies stay under this many instructions,
MAX_COPIED = 6_000
#: and all the copies made in one function under this many.
MAX_GROWTH = 30_000


class _Unknown(Exception):
    pass


def _trip_count(loop: I.Loop) -> int | None:
    """How many times ``loop`` runs, if that can be computed now; else None."""
    known: dict[I.Value, object] = {
        var: var.init.value for var in loop.vars if isinstance(var.init, I.Const)
    }
    if not known:
        return None

    def evaluate(value: I.Value, state: dict, memo: dict) -> object:
        if isinstance(value, I.Const):
            return value.value
        if value in state:
            return state[value]
        if value in memo:
            return memo[value]
        if not isinstance(value, I.Op):
            raise _Unknown  # a uniform, a phi, another loop's variable, ...
        result = Machine.op(value, [evaluate(a, state, memo) for a in value.args])
        memo[value] = result
        return result

    state = known
    for trip in range(MAX_TRIPS + 1):
        memo: dict[I.Value, object] = {}
        try:
            if not evaluate(loop.cond, state, memo):
                return trip
        except _Unknown:
            return None
        advanced: dict[I.Value, object] = {}
        for var in loop.vars:
            try:
                advanced[var] = evaluate(var.next, state, memo)
            except _Unknown:
                continue  # no longer known; the condition may not need it
        state = advanced
    return None


class _Unroller:
    """One forward sweep. Uses of an unrolled loop's variables are rewritten as
    the sweep reaches them, so a loop nested in another is already in its final
    form by the time the outer one is copied."""

    def __init__(self) -> None:
        self.mapping: dict[I.Value, I.Value] = {}
        self.count = 0
        self.grown = 0

    def m(self, value: I.Value) -> I.Value:
        while True:
            replacement = self.mapping.get(value)
            if replacement is None:
                return value
            value = replacement

    def block(self, block: I.Block) -> None:
        m = self.m
        out: list = []
        for instr in block.instrs:
            if isinstance(instr, I.Op):
                instr.args = [m(a) for a in instr.args]
            elif isinstance(instr, I.Store):
                instr.addr, instr.value = m(instr.addr), m(instr.value)
            elif isinstance(instr, I.Call):
                instr.args = [m(a) for a in instr.args]
            elif isinstance(instr, I.If):
                instr.cond = m(instr.cond)
                self.block(instr.then)
                self.block(instr.els)
                for phi in instr.phis:
                    phi.a, phi.b = m(phi.a), m(phi.b)
            elif isinstance(instr, I.Loop):
                for var in instr.vars:
                    var.init = m(var.init)
                self.block(instr.head)
                instr.cond = m(instr.cond)
                self.block(instr.body)
                for var in instr.vars:
                    var.next = m(var.next)
                if self.expand(instr, out):
                    continue
            out.append(instr)
        block.instrs = out

    def expand(self, loop: I.Loop, out: list) -> bool:
        trips = _trip_count(loop)
        if trips is None:
            return False
        per_trip = sum(1 for _ in I.walk(loop.head)) + sum(1 for _ in I.walk(loop.body))
        if trips * per_trip > MAX_COPIED or self.grown + trips * per_trip > MAX_GROWTH:
            return False
        self.grown += trips * per_trip
        current: dict[I.Value, I.Value] = {var: var.init for var in loop.vars}
        for _ in range(trips):
            values = dict(current)
            out.extend(clone_block(loop.head, values).instrs)
            out.extend(clone_block(loop.body, values).instrs)
            current = {var: values.get(var.next, var.next) for var in loop.vars}
        # After the loop, each variable is whatever the last copy left it as.
        self.mapping.update(current)
        self.count += 1
        return True


def unroll(fn: I.Function) -> bool:
    """Unroll the fixed-count loops of ``fn`` in place. Returns True if any were."""
    unroller = _Unroller()
    unroller.block(fn.body)
    fn.results = [unroller.m(r) for r in fn.results]
    return unroller.count > 0
