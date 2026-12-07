"""Dead code elimination: remove everything whose result nobody needs.

A frame is the bytes ``render`` stores. So the stores are the roots, and an
instruction is live only if a store depends on it. The pass marks backwards
from the roots, then sweeps away whatever was never marked.

Regions take a little care. An ``if`` or a loop must stay when something
inside it has an effect, or when one of its outputs (a phi, a loop variable)
is live, and a region that stays keeps its condition alive. A loop variable
that is live keeps its initial and its next value alive, which is what pulls
in the part of the loop body that computes it, and nothing more: two
accumulators in one loop are separated here if only one is used.

Removing a loop that produces nothing assumes the loop would have ended. A
program that spins forever to compute an unused value stops spinning.
"""

from __future__ import annotations

from .. import ir as I

_LEAVES = (I.Const, I.Uniform, I.Arg, I.Lane)


def dce(fn: I.Function) -> bool:
    """Remove dead instructions from ``fn`` in place. Returns True if any were removed."""
    live: set[int] = set()        # ids of live values
    regions: set[int] = set()     # ids of If / Loop / Call nodes that must stay
    work: list[I.Value] = []

    def mark(value: I.Value) -> None:
        if not isinstance(value, _LEAVES) and id(value) not in live:
            live.add(id(value))
            work.append(value)

    def keep(region: I.If | I.Loop) -> None:
        if id(region) not in regions:
            regions.add(id(region))
            mark(region.cond)

    # Roots: every store, the regions around it, and the function's results.
    def seed(block: I.Block, enclosing: list) -> None:
        for instr in block.instrs:
            if isinstance(instr, I.Store):
                mark(instr.addr)
                mark(instr.value)
                for region in enclosing:
                    keep(region)
            elif isinstance(instr, I.If):
                enclosing.append(instr)
                seed(instr.then, enclosing)
                seed(instr.els, enclosing)
                enclosing.pop()
            elif isinstance(instr, I.Loop):
                enclosing.append(instr)
                seed(instr.head, enclosing)
                seed(instr.body, enclosing)
                enclosing.pop()

    seed(fn.body, [])
    for result in fn.results:
        mark(result)

    while work:
        value = work.pop()
        if isinstance(value, I.Op):
            for arg in value.args:
                mark(arg)
        elif isinstance(value, I.Phi):
            keep(value.owner)
            mark(value.a)
            mark(value.b)
        elif isinstance(value, I.LoopVar):
            keep(value.owner)
            mark(value.init)
            mark(value.next)
        elif isinstance(value, I.Result) and id(value.owner) not in regions:
            regions.add(id(value.owner))
            for arg in value.owner.args:
                mark(arg)

    removed = 0

    def sweep(block: I.Block) -> None:
        nonlocal removed
        kept = []
        for instr in block.instrs:
            if isinstance(instr, I.Op):
                if id(instr) in live:
                    kept.append(instr)
                else:
                    removed += 1
            elif isinstance(instr, I.Store):
                kept.append(instr)
            elif id(instr) not in regions:
                removed += 1
            else:
                if isinstance(instr, I.If):
                    removed += sum(1 for phi in instr.phis if id(phi) not in live)
                    instr.phis = [phi for phi in instr.phis if id(phi) in live]
                    sweep(instr.then)
                    sweep(instr.els)
                elif isinstance(instr, I.Loop):
                    removed += sum(1 for var in instr.vars if id(var) not in live)
                    instr.vars = [var for var in instr.vars if id(var) in live]
                    sweep(instr.head)
                    sweep(instr.body)
                kept.append(instr)
        block.instrs = kept

    sweep(fn.body)
    return removed > 0
