"""Run a compiled module outside a browser, with wasmtime.

Only the tests and the command line need this, so ``wasmtime`` is an optional
dependency: the compiler itself is standard-library Python and never executes
the code it produces.
"""

from __future__ import annotations

from .compiler import Compiled
from .host import Frame
from .types import FRAMEBUFFER_BASE, UNIFORM_BASE

PAGE = 65536


class Runner:
    """A compiled module, instantiated once and ready to render bands of a frame."""

    def __init__(self, compiled: Compiled) -> None:
        try:
            import wasmtime
        except ImportError as error:  # pragma: no cover - depends on the environment
            raise RuntimeError("running compiled code needs the wasmtime package: "
                               "pip install wasmtime") from error
        self._store = wasmtime.Store(wasmtime.Engine())
        module = wasmtime.Module(self._store.engine, compiled.wasm)
        instance = wasmtime.Instance(self._store, module, [])
        exports = instance.exports(self._store)
        self._memory = exports["memory"]
        self._render = exports["render"]

    def render(self, frame: Frame, y0: int = 0, y1: int | None = None) -> bytes:
        """Rows ``y0`` up to ``y1`` of ``frame`` as RGBA bytes."""
        y1 = frame.height if y1 is None else y1
        size = frame.width * (y1 - y0) * 4
        needed = FRAMEBUFFER_BASE + size
        have = self._memory.data_len(self._store)
        if needed > have:
            self._memory.grow(self._store, -(-(needed - have) // PAGE))
        self._memory.write(self._store, frame.block(), UNIFORM_BASE)
        self._render(self._store, y0, y1)
        return bytes(self._memory.read(self._store, FRAMEBUFFER_BASE, FRAMEBUFFER_BASE + size))


def render(compiled: Compiled, frame: Frame, y0: int = 0, y1: int | None = None) -> bytes:
    return Runner(compiled).render(frame, y0, y1)
