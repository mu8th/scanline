"""Loop-invariant code motion: compute once what a loop computes every time.

An operation inside a loop whose operands are all defined outside it gives the
same answer on every iteration. It is moved to just before the loop. That can
make another operation invariant, which moves too, and so on down the chain.

For a shader this is the difference between "per pixel" and "per frame".
After inlining, the frame loop looks like::

    for y: for x:
        c = cos(time * 0.2)        # needs nothing from x or y
        k = p.y * p.y              # needs only y
        ...the rest, which needs x

``c``, with the twenty-odd operations of a cosine behind it, moves out of both
loops and runs once per ``render`` call instead of once per pixel. ``k`` moves
out of the inner loop and runs once per row. The program's author never had to
say which values are per-frame: the compiler reads it off the data flow.

Two things make this simple here. The IR is structured, so "inside the loop"
is the loop's two blocks and nothing needs a dominator tree. And every
operation is pure and cannot trap, so it is always safe to compute one even
when the loop would have run zero times, or when it sat under an ``if`` that
is not taken: the worst case is a little wasted work, never a wrong answer.
"""

from __future__ import annotations

from .. import ir as I

_LEAVES = (I.Const, I.Uniform, I.Arg, I.Lane)


def _defined_in(loop: I.Loop) -> set[int]:
    inside = {id(var) for var in loop.vars}
    for block in (loop.head, loop.body):
        for instr in I.walk(block):
            if isinstance(instr, I.Op):
                inside.add(id(instr))
            elif isinstance(instr, I.If):
                inside.update(id(phi) for phi in instr.phis)
            elif isinstance(instr, I.Loop):
                inside.update(id(var) for var in instr.vars)
            elif isinstance(instr, I.Call):
                inside.update(id(result) for result in instr.results)
    return inside


def _hoist(block: I.Block, inside: set[int], hoisted: list) -> None:
    """Move invariant operations out of ``block`` (and the ``if``s in it) into ``hoisted``."""
    kept = []
    for instr in block.instrs:
        if isinstance(instr, I.Op):
            if all(isinstance(a, _LEAVES) or id(a) not in inside for a in instr.args):
                hoisted.append(instr)
                inside.discard(id(instr))  # whatever uses it may now be invariant too
                continue
        elif isinstance(instr, I.If):
            _hoist(instr.then, inside, hoisted)
            _hoist(instr.els, inside, hoisted)
        # A nested loop was processed before this one: what is left in it depends
        # on its own variables, so there is nothing more to take from it.
        kept.append(instr)
    block.instrs = kept


def _licm_block(block: I.Block) -> int:
    count = 0
    out: list = []
    for instr in block.instrs:
        if isinstance(instr, I.If):
            count += _licm_block(instr.then)
            count += _licm_block(instr.els)
        elif isinstance(instr, I.Loop):
            # Inner loops first: what they give up lands in this loop's body,
            # where the next step can move it further out.
            count += _licm_block(instr.head)
            count += _licm_block(instr.body)
            hoisted: list = []
            inside = _defined_in(instr)
            _hoist(instr.head, inside, hoisted)
            _hoist(instr.body, inside, hoisted)
            out.extend(hoisted)
            count += len(hoisted)
        out.append(instr)
    block.instrs = out
    return count


def licm(fn: I.Function) -> bool:
    """Hoist loop-invariant operations in ``fn`` in place. Returns True if any moved."""
    return _licm_block(fn.body) > 0
