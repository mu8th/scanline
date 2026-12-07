"""The compiler, end to end: program text in, a WebAssembly module out.

    text -> tokens -> syntax tree -> checked tree -> IR -> optimized IR
         -> (vector IR) -> WebAssembly

Each arrow is one module of this package. This file only strings them
together and keeps a record, pass by pass, of what each one did, so a caller
(the command line, the web page) can show the pipeline rather than just its
result.

Every optimization can be switched off on its own. That is not for users, who
want all of them; it is so the effect of each can be measured, and so the
tests can check that the output is identical with any subset enabled.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from time import perf_counter

from . import frontend
from . import ir as I
from .checker import Checked, Uniform
from .driver import build_render
from .lower import Lowering
from .passes.dce import dce
from .passes.inline import MAX_INSTRUCTIONS, inline_all
from .passes.licm import licm
from .passes.simplify import simplify
from .passes.unroll import unroll
from .source import NOWHERE, CompileError
from .vectorize import vectorize
from .wasm import codegen, encoder

#: Rounds of the optimization loop. Real programs settle in two.
MAX_ROUNDS = 4
#: Seconds a compilation may take. Sizes are bounded already; this is the belt
#: to those braces, for a compiler that answers requests from the internet.
MAX_SECONDS = 8.0


@dataclass(frozen=True, slots=True)
class Options:
    """Which transformations to apply. The default is all of them, without SIMD."""

    #: Replace calls with the body of the function called.
    inline: bool = True
    #: Fold constants, apply exact identities, reuse repeated computations.
    simplify: bool = True
    #: Turn small branches into ``select``.
    if_convert: bool = True
    #: Replace fixed-count loops with copies of their body.
    unroll: bool = True
    #: Move loop-invariant work out of loops (per pixel -> per row -> per frame).
    licm: bool = True
    #: Remove computations whose result is never used.
    dce: bool = True
    #: Keep single-use values on the stack instead of in locals.
    trees: bool = True
    #: Compute four pixels per instruction with WebAssembly SIMD.
    simd: bool = False

    @classmethod
    def none(cls, simd: bool = False) -> Options:
        """No optimization at all: the direct translation of the program."""
        off = {f.name: False for f in fields(cls)}
        # SIMD needs one call-free function, so it brings inlining with it.
        return cls(**{**off, "simd": simd, "inline": simd})

    @classmethod
    def from_dict(cls, data: dict) -> Options:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown option {unknown[0]!r}")
        for key, value in data.items():
            if not isinstance(value, bool):
                raise ValueError(f"option {key!r} must be true or false")
        options = cls(**data)
        if options.simd and not options.inline:
            raise ValueError("simd needs inline: the vectorizer works on one function")
        return options

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(slots=True)
class PassRecord:
    name: str
    before: int
    after: int
    ms: float

    def to_dict(self) -> dict:
        return {"name": self.name, "before": self.before, "after": self.after,
                "ms": round(self.ms, 3)}


@dataclass(slots=True)
class Compiled:
    """Everything a compilation produced."""

    checked: Checked
    options: Options
    wasm: bytes
    module: encoder.Module
    #: The final IR of ``render``.
    ir: I.Function
    #: The IR as first lowered, before any pass, for showing "before and after".
    ir_initial: str
    passes: list[PassRecord] = field(default_factory=list)
    ms: float = 0.0
    #: Instruction counts as lowered and as compiled, across all functions.
    size_lowered: int = 0
    size_final: int = 0

    @property
    def uniforms(self) -> list[Uniform]:
        return self.checked.uniforms

    def wat(self) -> str:
        """The module as WebAssembly text."""
        return encoder.listing(self.module)

    def ir_text(self) -> str:
        return I.dump_all(self.ir)


def _size(root: I.Function) -> int:
    return sum(I.size(fn) for fn in I.reachable(root))


def optimize(root: I.Function, options: Options) -> tuple[I.Function, list[PassRecord]]:
    """Run the enabled passes over ``root``. Returns the final function and the log."""
    log: list[PassRecord] = []
    began = perf_counter()
    current = _size(root)

    def run(name: str, action) -> bool:
        nonlocal current
        before = current
        start = perf_counter()
        changed = bool(action())
        after = current = _size(root)
        log.append(PassRecord(name, before, after, (perf_counter() - start) * 1e3))
        if after > MAX_INSTRUCTIONS or perf_counter() - began > MAX_SECONDS:
            raise CompileError(
                "the program is too large to optimize "
                f"({after:,} instructions after {name})", NOWHERE,
                "shorten fixed-count loops, or call large functions from fewer places")
        return changed

    def cleanup(target: I.Function) -> bool:
        changed = False
        if options.simplify:
            changed |= simplify(target, options.if_convert)
        if options.dce:
            changed |= dce(target)
        return changed

    if options.inline:
        run("inline", lambda: inline_all(root))
    # Without inlining, each function is optimized on its own.
    targets = [root] if options.inline else I.reachable(root)

    settled = False
    for _ in range(MAX_ROUNDS):
        changed = False
        if options.simplify:
            changed |= run("simplify", lambda: any([simplify(t, options.if_convert)
                                                    for t in targets]))
        if options.dce:
            changed |= run("dce", lambda: any([dce(t) for t in targets]))
        if options.unroll:
            changed |= run("unroll", lambda: any([unroll(t) for t in targets]))
        if options.licm:
            changed |= run("licm", lambda: any([licm(t) for t in targets]))
        if not changed:
            settled = True
            break
    if (options.simplify or options.dce) and not settled:
        # Unrolling or hoisting ran last; fold and sweep what it left behind.
        run("cleanup", lambda: any([cleanup(t) for t in targets]))

    if options.simd:
        start = perf_counter()
        vector = vectorize(root)
        vector_size = I.size(vector)
        log.append(PassRecord("vectorize", current, vector_size,
                              (perf_counter() - start) * 1e3))
        root = vector

        def tidy() -> bool:
            # The vectorizer repeats scalars into vectors wherever they meet a
            # varying value; merge the repeats and lift them out of the loops.
            changed = cleanup(root)
            if options.licm:
                changed |= licm(root)
                changed |= cleanup(root)
            return changed

        start = perf_counter()
        tidy()
        log.append(PassRecord("vector cleanup", vector_size, I.size(root),
                              (perf_counter() - start) * 1e3))
    return root, log


def compile_checked(checked: Checked, options: Options | None = None) -> Compiled:
    """Compile an already-checked program."""
    options = options or Options()
    start = perf_counter()
    lowering = Lowering(checked)
    pixel = lowering.function(checked.entry)
    root = build_render(pixel, lanes=I.LANES if options.simd else 1)
    initial = I.dump_all(root)
    lowered = _size(root)
    root, log = optimize(root, options)
    module = codegen.generate(root, trees=options.trees)
    wasm = module.to_bytes()
    return Compiled(checked, options, wasm, module, root, initial, log,
                    (perf_counter() - start) * 1e3, lowered, _size(root))


def compile_source(text: str, options: Options | None = None, name: str = "<input>") -> Compiled:
    """Compile program text. Raises :class:`scanline.CompileError` on a bad program."""
    return compile_checked(frontend(text, name), options)
