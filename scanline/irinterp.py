"""An interpreter for the IR, scalar and vector.

The tests use it to check each compiler stage on its own. Lowering is right if
the IR it produces computes what the syntax-tree interpreter computes; a pass
is right if the IR computes the same thing after it as before; the vectorizer
is right if four lanes compute what four separate runs did. Only then does
WebAssembly enter, and a failure there is known to be in the code generator.

A scalar value is a Python float, int or bool. A vector value is a tuple of
four of them. Every operation is the scalar function from
:mod:`scanline.f32`, applied once or once per lane.
"""

from __future__ import annotations

from struct import pack_into

from . import ir as I
from .f32 import OPS


class StepLimit(Exception):
    """The function ran for more loop iterations than the caller allowed."""


class Machine:
    """Runs IR functions against a uniform block and a block of memory."""

    def __init__(self, slots: list, memory: bytearray | None = None,
                 max_iterations: int | None = None) -> None:
        self.slots = slots
        self.memory = memory if memory is not None else bytearray(65536)
        self.max_iterations = max_iterations
        self.iterations = 0

    def run(self, fn: I.Function, args: list) -> list:
        env: dict[int, object] = {}
        for arg, value in zip(fn.args, args, strict=True):
            env[id(arg)] = value
        self.block(fn.body, env)
        return [self.get(v, env) for v in fn.results]

    def get(self, value: I.Value, env: dict[int, object]) -> object:
        if isinstance(value, I.Const):
            return value.value
        if isinstance(value, I.Uniform):
            return self.slots[value.slot]
        if isinstance(value, I.Lane):
            raise AssertionError("a Lane reached the interpreter: the function was "
                                 "built for SIMD but never vectorized")
        return env[id(value)]

    def block(self, block: I.Block, env: dict[int, object]) -> None:
        get = self.get
        for instr in block.instrs:
            if isinstance(instr, I.Op):
                env[id(instr)] = self.op(instr, [get(a, env) for a in instr.args])
            elif isinstance(instr, I.If):
                taken = get(instr.cond, env)
                self.block(instr.then if taken else instr.els, env)
                values = [get(phi.a if taken else phi.b, env) for phi in instr.phis]
                for phi, value in zip(instr.phis, values, strict=True):
                    env[id(phi)] = value
            elif isinstance(instr, I.Loop):
                self.loop(instr, env)
            elif isinstance(instr, I.Store):
                address = get(instr.addr, env)
                value = get(instr.value, env)
                if isinstance(value, tuple):
                    pack_into("<4i", self.memory, address, *value)
                else:
                    pack_into("<i", self.memory, address, value)
            elif isinstance(instr, I.Call):
                results = self.run(instr.fn, [get(a, env) for a in instr.args])
                for result, value in zip(instr.results, results, strict=True):
                    env[id(result)] = value
            else:  # pragma: no cover
                raise AssertionError(instr)

    def loop(self, loop: I.Loop, env: dict[int, object]) -> None:
        get = self.get
        values = [get(v.init, env) for v in loop.vars]
        while True:
            for var, value in zip(loop.vars, values, strict=True):
                env[id(var)] = value
            self.block(loop.head, env)
            if not get(loop.cond, env):
                return
            self.iterations += 1
            if self.max_iterations is not None and self.iterations > self.max_iterations:
                raise StepLimit
            self.block(loop.body, env)
            values = [get(v.next, env) for v in loop.vars]

    @staticmethod
    def op(instr: I.Op, args: list) -> object:
        name = instr.op
        if name == "splat":
            return (args[0],) * I.LANES
        if name == "any":
            return any(args[0])
        if name == "extract":
            return args[0][args[1]]
        if name == "pack":
            return tuple(args)
        fn = OPS[name]
        if not instr.is_vector and not any(isinstance(a, tuple) for a in args):
            return fn(*args)  # type: ignore[operator]
        if name == "select" and not isinstance(args[0], tuple):
            return args[1] if args[0] else args[2]  # one condition picks a whole vector
        # Lane by lane; a scalar operand (a shift count) is the same in every lane.
        lanes = [a if isinstance(a, tuple) else (a,) * I.LANES for a in args]
        return tuple(fn(*column) for column in zip(*lanes, strict=True))  # type: ignore[operator]
