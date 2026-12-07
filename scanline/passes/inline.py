"""Inlining: replace every call with a copy of the function it calls.

The language has no recursion, so the calls of a program form a tree and all
of them can be inlined. That is done here, callees first, until ``render`` is
one function with no calls left.

Inlining is the pass that makes the others matter. A shader is many small
functions (``sin``, ``mix``, ``length``, the scene's distance function) called
in tight loops. While they are calls, the optimizer cannot see that
``rotate(p, time)`` computes the same sine for every pixel of the frame, or
that two calls to ``scene`` share most of their work. Once the bodies are in
one place, value numbering and loop-invariant code motion find all of it. The
vectorizer needs a single function too.

The cost is size: a function called from ten places becomes ten copies. So the
size of the fully inlined program is computed first, by arithmetic alone, and a
program that would exceed the budget is refused before any copying happens.
"""

from __future__ import annotations

from .. import ir as I
from ..source import NOWHERE, CompileError

#: Largest fully inlined program, in instructions. Far beyond any real shader;
#: small enough that nobody can make the compiler work for minutes.
MAX_INSTRUCTIONS = 60_000


def inlined_size(fn: I.Function, memo: dict[int, int] | None = None) -> int:
    """How many instructions ``fn`` will have once every call in it is inlined."""
    memo = {} if memo is None else memo
    known = memo.get(id(fn))
    if known is not None:
        return known
    total = 0
    for instr in I.walk(fn.body):
        total += inlined_size(instr.fn, memo) if isinstance(instr, I.Call) else 1
        if total > 10 * MAX_INSTRUCTIONS:
            break
    memo[id(fn)] = total
    return total


def clone_block(block: I.Block, values: dict[I.Value, I.Value]) -> I.Block:
    """A deep copy of ``block``. ``values`` maps old values to their copies; it
    is extended as values are copied, and values missing from it (constants,
    anything defined outside the block) are shared, not copied.

    Maps in the passes are keyed by the value objects themselves, never by
    their ``id()``. A map has to keep its keys alive: otherwise a freed value's
    id can be handed to a new value, which is then looked up as if it were the
    old one.
    """

    def m(value: I.Value) -> I.Value:
        return values.get(value, value)

    out = I.Block()
    for instr in block.instrs:
        if isinstance(instr, I.Op):
            copy = I.Op(instr.op, instr.ty, [m(a) for a in instr.args])
            values[instr] = copy
            out.instrs.append(copy)
        elif isinstance(instr, I.If):
            node = I.If(m(instr.cond))
            node.then = clone_block(instr.then, values)
            node.els = clone_block(instr.els, values)
            for phi in instr.phis:
                copy_phi = I.Phi(phi.ty, node, m(phi.a), m(phi.b))
                node.phis.append(copy_phi)
                values[phi] = copy_phi
            out.instrs.append(node)
        elif isinstance(instr, I.Loop):
            loop = I.Loop()
            for var in instr.vars:
                copy_var = I.LoopVar(var.ty, loop, m(var.init))
                loop.vars.append(copy_var)
                values[var] = copy_var
            loop.head = clone_block(instr.head, values)
            loop.cond = m(instr.cond)
            loop.body = clone_block(instr.body, values)
            for var, copy_var in zip(instr.vars, loop.vars, strict=True):
                copy_var.next = m(var.next)
            out.instrs.append(loop)
        elif isinstance(instr, I.Store):
            out.instrs.append(I.Store(m(instr.addr), m(instr.value)))
        elif isinstance(instr, I.Call):
            call = I.Call(instr.fn, [m(a) for a in instr.args])
            for result, copy_result in zip(instr.results, call.results, strict=True):
                values[result] = copy_result
            out.instrs.append(call)
        else:  # pragma: no cover
            raise AssertionError(instr)
    return out


def replace_uses(fn: I.Function, mapping: dict[I.Value, I.Value]) -> None:
    """Rewrite every use of a value in ``mapping`` (old -> new), in place."""
    if not mapping:
        return

    def m(value: I.Value) -> I.Value:
        while True:
            replacement = mapping.get(value)
            if replacement is None:
                return value
            value = replacement

    for instr in I.walk(fn.body):
        if isinstance(instr, I.Op):
            instr.args = [m(a) for a in instr.args]
        elif isinstance(instr, I.If):
            instr.cond = m(instr.cond)
            for phi in instr.phis:
                phi.a, phi.b = m(phi.a), m(phi.b)
        elif isinstance(instr, I.Loop):
            instr.cond = m(instr.cond)
            for var in instr.vars:
                var.init, var.next = m(var.init), m(var.next)
        elif isinstance(instr, I.Store):
            instr.addr, instr.value = m(instr.addr), m(instr.value)
        elif isinstance(instr, I.Call):
            instr.args = [m(a) for a in instr.args]
    fn.results = [m(r) for r in fn.results]


def _inline_calls(block: I.Block, results: dict[I.Value, I.Value]) -> None:
    """Replace each call in ``block`` (and its regions) with a copy of the callee's body."""
    out: list = []
    for instr in block.instrs:
        if isinstance(instr, I.Call):
            callee = instr.fn
            values: dict[I.Value, I.Value] = dict(zip(callee.args, instr.args, strict=True))
            body = clone_block(callee.body, values)
            out.extend(body.instrs)
            for result, value in zip(instr.results, callee.results, strict=True):
                results[result] = values.get(value, value)
            continue
        if isinstance(instr, I.If):
            _inline_calls(instr.then, results)
            _inline_calls(instr.els, results)
        elif isinstance(instr, I.Loop):
            _inline_calls(instr.head, results)
            _inline_calls(instr.body, results)
        out.append(instr)
    block.instrs = out


def inline_all(root: I.Function) -> bool:
    """Inline every call reachable from ``root``. Returns True if there were any."""
    order = I.reachable(root)  # callees before callers
    if len(order) == 1:
        return False
    if inlined_size(root) > MAX_INSTRUCTIONS:
        raise CompileError(
            f"the program is too large: inlining its calls would produce more than "
            f"{MAX_INSTRUCTIONS:,} instructions", NOWHERE,
            "call large functions from fewer places, or shorten fixed-count loops")
    for fn in order:
        if not I.functions_called(fn):
            continue
        results: dict[I.Value, I.Value] = {}
        _inline_calls(fn.body, results)  # the callees are already call-free
        replace_uses(fn, results)
    return True
