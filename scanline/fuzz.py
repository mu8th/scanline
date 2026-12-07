"""The fuzzer: random programs, every build, one right answer.

Hand-written tests check what their author thought of. This module checks the
rest. From a seed it writes a random, well-typed ScanLine program (nested
loops with data-dependent ``break``, branches, integer bit tricks, vectors,
calls, the works), draws a small frame with the reference interpreter, then
compiles the program every way the compiler can and demands the same bytes
from each build.

It is differential testing: no one has to know what the right picture is, only
that two independent implementations of the language must agree on it. Any
disagreement is a bug in one of them, found without a human writing the test
that would have caught it. The program that exposes it is printed with its
seed, so the failure can be replayed forever.

The generator builds programs top-down by type. Asked for an ``f32`` it picks
a production that yields one (a literal, a variable in scope, ``a + b`` of two
more ``f32``, ``length`` of a vector, an ``if`` expression, ...) and recurses,
so every program it writes type-checks by construction. Loops are always
bounded by a counter, so every program halts.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from . import frontend
from .compiler import Options, compile_checked
from .host import Frame
from .interp import Interpreter

#: The builds each generated program is compiled to.
BUILDS: dict[str, Options] = {
    "unoptimized": Options.none(),
    "optimized": Options(),
    "optimized, calls kept": Options(inline=False),
    "SIMD, unoptimized": Options.none(simd=True),
    "SIMD, optimized": Options(simd=True),
}

_F1 = ("sqrt", "abs", "floor", "ceil", "fract", "sin", "cos", "saturate", "sign", "round",
       "trunc", "exp", "atan", "tanh")
_F2 = ("min", "max", "mod", "step", "atan2")
_F3 = ("mix", "clamp", "smoothstep")
_COMPARE = ("<", "<=", ">", ">=", "==", "!=")


class Generator:
    """Writes one random program per call to :meth:`program`."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.scopes: list[dict[str, tuple[str, bool]]] = []  # name -> (type, mutable)
        self.functions: list[tuple[str, list[str], str]] = []
        self.counter = 0
        self.loop_depth = 0
        self.lines: list[str] = []
        self.indent = 1
        #: True while writing `pixel`, the one function where `p` exists.
        self.in_pixel = False

    # ── Names and scopes ─────────────────────────────────────────────────

    def fresh(self, prefix: str) -> str:
        self.counter += 1
        return f"{prefix}{self.counter}"

    def visible(self, ty: str, mutable: bool = False) -> list[str]:
        names = []
        for scope in self.scopes:
            for name, (kind, can_change) in scope.items():
                if kind == ty and (can_change or not mutable):
                    names.append(name)
        return names

    def emit(self, text: str) -> None:
        self.lines.append("    " * self.indent + text)

    # ── Expressions, by type ─────────────────────────────────────────────

    def expr(self, ty: str, depth: int) -> str:
        return getattr(self, "_" + ty)(depth)

    def literal_f32(self) -> str:
        r = self.rng
        pick = r.random()
        if pick < 0.1:
            return r.choice(["0.0", "1.0", "-1.0", "0.5", "2.0", "1e-6", "1e9", "-0.0"])
        return f"{r.uniform(-4.0, 4.0):.4f}"

    def _f32(self, depth: int) -> str:
        r = self.rng
        names = self.visible("f32")
        if depth <= 0 or r.random() < 0.18:
            pick = r.random()
            if names and pick < 0.5:
                return r.choice(names)
            if pick < 0.62:
                inputs = ["time", "mouse.x", "mouse.y", "aspect", "resolution.y", "gain"]
                if self.in_pixel:
                    inputs += ["p.x", "p.y", "p.x", "p.y"]
                return r.choice(inputs)
            return self.literal_f32()
        d = depth - 1
        kind = r.randrange(14)
        if kind < 4:
            return f"({self._f32(d)} {r.choice('+-*/')} {self._f32(d)})"
        if kind == 4:
            return f"(-{self._f32(d)})"
        if kind == 5:
            return f"{r.choice(_F1)}({self._f32(d)})"
        if kind == 6:
            return f"{r.choice(_F2)}({self._f32(d)}, {self._f32(d)})"
        if kind == 7:
            return f"{r.choice(_F3)}({self._f32(d)}, {self._f32(d)}, {self._f32(d)})"
        if kind == 8:
            return f"f32({self._i32(d)})"
        if kind == 9:
            vec = r.choice(["vec2", "vec3"])
            return f"{self.expr(vec, d)}.{r.choice('xy' if vec == 'vec2' else 'xyz')}"
        if kind == 10:
            vec = r.choice(["vec2", "vec3"])
            if r.random() < 0.5:
                return f"length({self.expr(vec, d)})"
            return f"dot({self.expr(vec, d)}, {self.expr(vec, d)})"
        if kind == 11:
            return f"(if {self._bool(d)} {{ {self._f32(d)} }} else {{ {self._f32(d)} }})"
        if kind == 12:
            call = self.call("f32", d)
            if call:
                return call
        return f"f32({self._bool(d)})"

    def _i32(self, depth: int) -> str:
        r = self.rng
        names = self.visible("i32")
        if depth <= 0 or r.random() < 0.22:
            if names and r.random() < 0.55:
                return r.choice(names)
            if r.random() < 0.15:
                return r.choice(["steps", "0x7fffffff", "-2147483648", "0xdeadbeef"])
            return str(r.randint(-9, 40))
        d = depth - 1
        kind = r.randrange(11)
        if kind < 3:
            return f"({self._i32(d)} {r.choice('+-*')} {self._i32(d)})"
        if kind < 5:
            return f"({self._i32(d)} {r.choice('&|^')} {self._i32(d)})"
        if kind == 5:
            # Mostly a constant count, sometimes one that differs per pixel:
            # SIMD shifts take a single count, so that path is special.
            count = str(r.randint(0, 33)) if r.random() < 0.7 else f"({self._i32(d)} & 31)"
            return f"({self._i32(d)} {r.choice(['<<', '>>', '>>>'])} {count})"
        if kind == 6:
            return f"i32({self._f32(d)})"
        if kind == 7:
            return f"{r.choice(['min', 'max'])}({self._i32(d)}, {self._i32(d)})"
        if kind == 8:
            return f"abs({self._i32(d)})"
        if kind == 9:
            return f"(if {self._bool(d)} {{ {self._i32(d)} }} else {{ {self._i32(d)} }})"
        return f"(~{self._i32(d)})" if r.random() < 0.5 else f"i32({self._bool(d)})"

    def _bool(self, depth: int) -> str:
        r = self.rng
        names = self.visible("bool")
        if depth <= 0 or r.random() < 0.12:
            if names and r.random() < 0.6:
                return r.choice(names)
            return r.choice(["true", "false", "flip"])
        d = depth - 1
        kind = r.randrange(8)
        if kind < 3:
            return f"({self._f32(d)} {r.choice(_COMPARE)} {self._f32(d)})"
        if kind < 5:
            return f"({self._i32(d)} {r.choice(_COMPARE)} {self._i32(d)})"
        if kind == 5:
            return f"({self._bool(d)} {r.choice(['&&', '||', '==', '!='])} {self._bool(d)})"
        if kind == 6:
            return f"(!{self._bool(d)})"
        return f"(if {self._bool(d)} {{ {self._bool(d)} }} else {{ {self._bool(d)} }})"

    def _vec(self, ty: str, depth: int) -> str:
        r = self.rng
        n = 2 if ty == "vec2" else 3
        names = self.visible(ty)
        if depth <= 0 or r.random() < 0.2:
            pick = r.random()
            if names and pick < 0.5:
                return r.choice(names)
            if ty == "vec2" and pick < 0.7:
                return r.choice(["p", "p", "mouse"] if self.in_pixel else ["mouse", "resolution"])
            if ty == "vec3" and pick < 0.62:
                return "tint"
            return f"{ty}({', '.join(self.literal_f32() for _ in range(n))})"
        d = depth - 1
        kind = r.randrange(11)
        if kind == 0:
            return f"{ty}({', '.join(self._f32(d) for _ in range(n))})"
        if kind == 1:
            return f"{ty}({self._f32(d)})"
        if kind < 5:
            other = self._vec(ty, d) if r.random() < 0.6 else self._f32(d)
            pair = [self._vec(ty, d), other]
            r.shuffle(pair)
            return f"({pair[0]} {r.choice('+-*/')} {pair[1]})"
        if kind == 5:
            lifted = r.choice(("abs", "floor", "fract", "sin", "sqrt", "saturate"))
            return f"{lifted}({self._vec(ty, d)})"
        if kind == 6:
            return f"mix({self._vec(ty, d)}, {self._vec(ty, d)}, {self._f32(d)})"
        if kind == 7:
            return f"(if {self._bool(d)} {{ {self._vec(ty, d)} }} else {{ {self._vec(ty, d)} }})"
        if kind == 8:
            # A swizzle of a vector of either size.
            source = r.choice(["vec2", "vec3"])
            letters = "xy" if source == "vec2" else "xyz"
            return f"{self._vec(source, d)}.{''.join(r.choice(letters) for _ in range(n))}"
        if kind == 9:
            if ty == "vec3":
                if r.random() < 0.5:
                    return f"cross({self._vec('vec3', d)}, {self._vec('vec3', d)})"
                return f"vec3({self._vec('vec2', d)}, {self._f32(d)})"
            return f"rotate({self._vec('vec2', d)}, {self._f32(d)})"
        call = self.call(ty, d)
        return call or f"(-{self._vec(ty, d)})"

    def _vec2(self, depth: int) -> str:
        return self._vec("vec2", depth)

    def _vec3(self, depth: int) -> str:
        return self._vec("vec3", depth)

    def call(self, ty: str, depth: int) -> str | None:
        """A call to an earlier generated function returning ``ty``, if there is one."""
        options = [f for f in self.functions if f[2] == ty]
        if not options:
            return None
        name, params, _ = self.rng.choice(options)
        return f"{name}({', '.join(self.expr(p, depth) for p in params)})"

    # ── Statements ───────────────────────────────────────────────────────

    def statement(self, depth: int) -> None:
        r = self.rng
        kind = r.randrange(12)
        ty = r.choice(["f32", "f32", "i32", "bool", "vec2", "vec3"])
        if kind < 3:
            name = self.fresh("v")
            mutable = r.random() < 0.6
            self.emit(f"{'var' if mutable else 'let'} {name} = {self.expr(ty, 3)};")
            self.scopes[-1][name] = (ty, mutable)
        elif kind < 6:
            targets = self.visible(ty, mutable=True)
            if not targets:
                return
            target = r.choice(targets)
            if ty in ("f32", "vec2", "vec3") and r.random() < 0.4:
                self.emit(f"{target} {r.choice(['+=', '-=', '*='])} {self.expr(ty, 2)};")
            elif ty in ("vec2", "vec3") and r.random() < 0.3:
                letters = "xy" if ty == "vec2" else "xyz"
                self.emit(f"{target}.{r.choice(letters)} = {self._f32(2)};")
            else:
                self.emit(f"{target} = {self.expr(ty, 3)};")
        elif kind < 8 and depth > 0:
            self.emit(f"if {self._bool(2)} {{")
            self.block(depth - 1, r.randint(1, 3))
            if r.random() < 0.6:
                self.emit("} else {")
                self.block(depth - 1, r.randint(1, 3))
            self.emit("}")
        elif kind < 10 and depth > 0:
            index = self.fresh("i")
            self.emit(f"for {index} in {r.randint(-1, 1)}..{r.randint(1, 5)} {{")
            self.loop_body(depth - 1, {index: ("i32", False)})
            self.emit("}")
        elif kind == 10 and depth > 0:
            index = self.fresh("n")
            self.emit(f"var {index} = 0;")
            self.scopes[-1][index] = ("i32", False)  # not offered as an assignment target
            self.emit(f"while {index} < {r.randint(1, 5)} && {self._bool(2)} {{")
            self.loop_body(depth - 1, {}, tail=f"{index} += 1;")
            self.emit("}")
        elif self.loop_depth and r.random() < 0.5:
            self.emit(f"if {self._bool(2)} {{ break; }}")

    def block(self, depth: int, count: int, scope: dict | None = None) -> None:
        self.scopes.append(dict(scope or {}))
        self.indent += 1
        for _ in range(count):
            self.statement(depth)
        self.indent -= 1
        self.scopes.pop()

    def loop_body(self, depth: int, scope: dict, tail: str | None = None) -> None:
        self.loop_depth += 1
        self.scopes.append(dict(scope))
        self.indent += 1
        for _ in range(self.rng.randint(1, 4)):
            self.statement(depth)
        if tail:
            self.emit(tail)
        self.indent -= 1
        self.scopes.pop()
        self.loop_depth -= 1

    # ── Whole programs ───────────────────────────────────────────────────

    def function(self) -> None:
        r = self.rng
        ret = r.choice(["f32", "f32", "i32", "vec2", "vec3"])
        params = [r.choice(["f32", "f32", "i32", "bool", "vec2", "vec3"])
                  for _ in range(r.randint(1, 3))]
        name = self.fresh("fn")
        scope = {f"a{i}": (ty, False) for i, ty in enumerate(params)}
        signature = ", ".join(f"a{i}: {ty}" for i, ty in enumerate(params))
        self.lines.append(f"fn {name}({signature}) -> {ret} {{")
        self.scopes.append(scope)
        for _ in range(r.randint(0, 3)):
            self.statement(1)
        self.emit(self.expr(ret, 3))
        self.scopes.pop()
        self.lines.append("}")
        self.lines.append("")
        self.functions.append((name, params, ret))

    def program(self) -> str:
        r = self.rng
        self.lines = [
            "param gain: f32 = 1.25 in 0.0..4.0;",
            "param steps: i32 = 3 in 0..8;",
            "param flip: bool = true;",
            "param tint: vec3 = vec3(0.3, 0.6, 0.9);",
            "",
        ]
        self.functions = []
        self.scopes = []
        for _ in range(r.randint(0, 3)):
            self.function()
        self.lines.append("fn pixel(p: vec2) -> vec3 {")
        self.scopes.append({})
        self.in_pixel = True
        for _ in range(r.randint(2, 7)):
            self.statement(2)
        self.emit(f"{self._vec3(3)} * 0.25 + 0.5")
        self.in_pixel = False
        self.scopes.pop()
        self.lines.append("}")
        return "\n".join(self.lines) + "\n"


def generate(seed: int) -> str:
    """The program for ``seed``. The same seed always gives the same program."""
    return Generator(random.Random(seed)).program()


@dataclass(slots=True)
class Mismatch:
    """A build that drew something other than what the interpreter drew."""

    seed: int
    build: str
    pixel: tuple[int, int]
    expected: bytes
    got: bytes
    source: str

    def describe(self) -> str:
        x, y = self.pixel
        return (f"seed {self.seed}: the {self.build} build differs from the interpreter at "
                f"pixel ({x}, {y}): expected {self.expected.hex()}, got {self.got.hex()}\n"
                f"{self.source}")


def check_seed(seed: int, width: int = 8, height: int = 4) -> Mismatch | None:
    """Generate the program for ``seed`` and compare every build with the interpreter."""
    from .runtime import Runner

    source = generate(seed)
    checked = frontend(source, f"seed-{seed}.sl")  # a CompileError here is a generator bug
    rng = random.Random(seed ^ 0x5EED)
    frame = Frame(checked, width, height, time=rng.uniform(0.0, 9.0),
                  mouse=(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)),
                  params={"gain": rng.uniform(0.0, 4.0), "steps": rng.randint(0, 8),
                          "flip": rng.random() < 0.5})
    expected = Interpreter(checked, frame).render()
    for build, options in BUILDS.items():
        got = Runner(compile_checked(checked, options)).render(frame)
        if got != expected:
            for i in range(0, len(expected), 4):
                if got[i:i + 4] != expected[i:i + 4]:
                    at = (i // 4 % width, i // 4 // width)
                    return Mismatch(seed, build, at, expected[i:i + 4], got[i:i + 4], source)
    return None
