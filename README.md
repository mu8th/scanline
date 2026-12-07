# ScanLine

ScanLine is a small shading language and an optimizing compiler for it. A
program says what color one point of the screen is. The compiler turns it into
a WebAssembly module that fills a whole frame, four pixels per instruction when
asked to use SIMD.

It exists to answer one question properly: how do you know a compiler is
right? Every build ScanLine can produce, optimized or not, vectorized or not,
is held to a reference interpreter and must draw the same picture **bit for
bit**. Not "close". The same bytes.

Pure Python 3.11 or later, standard library only. Nothing is borrowed: the
lexer, the type checker, the SSA intermediate representation, the optimization
passes, the vectorizer and the WebAssembly binary encoder are all in this
repository, about 6,600 lines. The design notes are in
[docs/DESIGN.md](docs/DESIGN.md) and the language is described in
[docs/LANGUAGE.md](docs/LANGUAGE.md).

A live version runs at [muath.online](https://muath.online/#project-scanline):
an editor, the picture, and the four builds measured in your browser. The black
hole at the top of that page is one of the bundled programs
([scanline/gallery/blackhole.sl](scanline/gallery/blackhole.sl)).

## See it work

A program is one function, `pixel`, from a position to a color:

```rust
param speed: f32 = 1.0 in 0.0..4.0;

fn pixel(p: vec2) -> vec3 {
    let rings = 0.5 + 0.5 * sin(12.0 * length(p) - time * speed);
    vec3(rings, rings * rings, sqrt(rings))
}
```

Draw it. The compiled module runs under [wasmtime](https://wasmtime.dev/):

```console
$ python -m scanline render rings.sl -o rings.png --size 1280x720 --simd
rings.png: 1280x720 in 418 ms (wasm)
```

Then ask the question this project is about. `check` draws the frame with the
reference interpreter, compiles the program five different ways, and compares
every build's output with the interpreter's, byte by byte:

```console
$ python -m scanline check rings.sl
reference interpreter: 64x36, 9,216 bytes in 268 ms
  unoptimized                  879 bytes      0.51 ms  identical
  optimized                    517 bytes      0.35 ms  identical
  optimized, no inlining       615 bytes      0.35 ms  identical
  SIMD, unoptimized          1,312 bytes      0.28 ms  identical
  SIMD, optimized            1,036 bytes      0.28 ms  identical
every build matches the interpreter bit for bit
```

And for programs nobody wrote, `fuzz` generates them. Each is a random,
well-typed program with nested loops, data-dependent `break`, integer bit
tricks and vectors; each is compiled all five ways and compared the same way:

```console
$ python -m scanline fuzz --count 4000
   4,000 programs, 5 builds each: all identical (305 s)
```

When the compiler rejects a program it says where, and what to write instead:

```console
$ python -m scanline compile bad.sl
bad.sl:3:10: error: cannot apply `*` to f32 and i32
   3 |     vec3(p.x * n)
                ^^^^^^^
       hint: `n` is i32 because it was given a whole number; write the number with a decimal point to make it f32
```

## How it is built

```
program text
  │  lexer.py, parser.py          tokens, then a syntax tree
  ▼
syntax tree
  │  checker.py                   types, overloads, no recursion
  ▼
checked tree ───────────────────► interp.py   the reference interpreter
  │  lower.py, driver.py          vectors become scalars, variables become SSA values,
  ▼                               and the loop over the frame is wrapped around `pixel`
IR (structured SSA)
  │  passes/                      inline · simplify · dead code · unroll · hoist
  ▼
optimized IR
  │  vectorize.py                 optional: one value becomes four lanes
  ▼
vector IR
  │  wasm/codegen.py, encoder.py  instructions, then the binary module
  ▼
WebAssembly
```

Each arrow is one module, and each module's docstring explains what it does
and why it is done that way. The short version:

**The IR is structured SSA.** Every value is defined once, but there is no
control-flow graph: `if` and `loop` stay nested regions, because WebAssembly's
own control flow is nested blocks. An `if` carries phis; a loop carries
variables with an initial and a next value. "Defined before use" is just
"written earlier, or in an enclosing region", so no pass needs a dominator
tree.

**Every operation is pure and none can trap.** There is no integer division in
the language and float-to-integer conversion saturates. So any operation may be
moved, copied, dropped when unused, or run when its result is not needed. Each
pass leans on that.

**The frame loop is part of the program.** The loop over rows and columns is
built in IR around `pixel`, not hand-written in WebAssembly. Once `pixel` is
inlined into it, loop-invariant code motion sees that anything depending only
on `time` or a param is the same for every pixel, and moves it out of both
loops; anything depending only on the row moves out of the inner one. Here is
the top of the optimized IR for the program above. `time * speed` is computed
once per call, and `p.y * p.y` once per row, with nobody having asked:

```
fn render(y0: i32, y1: i32) {
  v0: f32 = i2f uniform[0]
  v1: f32 = i2f uniform[1]
  v2: f32 = fmul uniform[2], uniform[16]        ← time * speed: once per frame
  loop (v3: i32 = y0) {
    ...
    v13: f32 = fmul v10, v10                    ← p.y * p.y: once per row
    loop (v14: i32 = 0) {
      ...
      v22: f32 = fmul v21, v21
      v23: f32 = fadd v13, v22
      v24: f32 = fsqrt v23                      ← length(p), per pixel
      v25: f32 = fmul v24, 12.0
      v26: f32 = fsub v25, v2
```

**The optimizer never trades exactness for speed.** Floating-point arithmetic
is not the algebra of real numbers. `x + 0.0` is not `x` (it turns -0.0 into
+0.0), `x * 0.0` is not `0.0` (it is NaN for infinity), and `(a + b) + c` is
not `a + (b + c)`. A compiler that applies those rules is faster and slightly
wrong, and "slightly wrong" cannot be tested by comparing bytes. So
`passes/simplify.py` applies only identities that hold for every input,
including NaN, infinities and both zeros: `x * 1.0`, `x - 0.0`, `x / 4.0` as
`x * 0.25`. Integers wrap, so they get the full set.

**The standard library is written in the language.** WebAssembly has
instructions for `+ - * /`, `sqrt` and `floor`, and no sine or exponential.
Importing them from the host would make each browser's rounding part of the
picture. Instead `sin`, `cos`, `atan`, `exp`, `log`, `pow`, a hash and value
noise are 270 lines of ScanLine in
[scanline/prelude.sl](scanline/prelude.sl), built from those few instructions.
The same program therefore draws the same bytes on every machine, and the
reference interpreter, which runs that same file, can agree exactly. The tests
hold each function to within a few units in the last place of Python's `math`.

**The vectorizer is SPMD, like ISPC.** The scalar program is rewritten so each
value holds four pixels, one per SIMD lane. Values that cannot differ between
the four (the time, the params, the row) are found by data flow and stay
scalar. An `if` on a varying condition runs both arms and blends the results
by lane. A loop whose lanes finish at different times carries a mask of the
lanes still running, and each variable advances only in those lanes, so a lane
that has finished keeps the value it finished with.

**The module imports nothing.** The host writes a frame's inputs into the first
512 bytes of the module's memory, calls `render(y0, y1)`, and reads the pixels
back. That is the entire interface, which is why the same module runs under
wasmtime here and across a pool of workers in a browser.

## Numbers

One thread, under wasmtime, on a 2020 laptop (Core i7-10850H). `scanline bench`
prints this table; each figure is the best of 20 frames at 480 × 270.

| Program   | As written | Optimized | SIMD    | Speedup |
|-----------|-----------:|----------:|--------:|--------:|
| blackhole |   276.1 ms |  211.0 ms | 102.0 ms |   2.7× |
| julia     |    45.7 ms |   30.5 ms |  13.7 ms |   3.3× |
| contours  |   282.7 ms |  119.6 ms |  43.9 ms |   6.4× |
| orbs      |   389.4 ms |  168.1 ms |  61.5 ms |   6.3× |
| plasma    |    17.2 ms |   10.6 ms |   3.5 ms |   5.0× |

Two honest notes. Most of the scalar gain is inlining: wasmtime's own compiler
already folds constants and removes repeated work inside a function, so those
passes show up in the instruction counts more than in the time. What an engine
will not do for you is vectorize, and that is where the larger factor is. In a
browser the frame is also split across cores (the runtime that does that is in
the [portfolio site's repository](https://github.com/mu8th/portfolio-website)),
which multiplies these by roughly the number of cores.

## The pieces

| Module | What it is |
|---|---|
| `source.py`, `lexer.py`, `parser.py`, `ast.py` | Program text to a syntax tree; errors with a place and a hint. |
| `types.py`, `checker.py` | Types, overloads, literal coercion, scalar functions lifted over vectors. |
| `prelude.sl` | The standard library, in ScanLine. |
| `f32.py` | What every operation means: the one definition of the arithmetic. |
| `interp.py` | The reference interpreter. Shares no code with the compiler's back half. |
| `ir.py`, `lower.py`, `driver.py` | The IR, SSA construction, and the frame loop. |
| `irinterp.py` | Runs IR, scalar or vector, so each pass can be tested alone. |
| `passes/` | `inline`, `simplify`, `dce`, `unroll`, `licm`. |
| `vectorize.py` | Scalar IR to four-lane IR. |
| `wasm/` | Instruction selection and the binary format. |
| `compiler.py` | The pipeline, with a record of what each pass did. |
| `fuzz.py` | The random program generator and the comparison. |
| `api.py`, `cli.py` | The JSON API the website calls, and the command line. |

## Tests

```console
$ pip install pytest wasmtime
$ python -m pytest
263 passed
```

The suite checks each stage against the one before it: lowering against the
interpreter, each pass against the IR before it, the vectorizer against the
scalar IR, and finally fifteen combinations of switches, as real WebAssembly,
against the interpreter. `SCANLINE_SOAK=1` runs the fuzzer on 1,500 programs
instead of 120; CI runs both.

The differential tests earned their keep while this was being written. They
caught a substitution table keyed by Python's `id()`, which silently rewired
values after a garbage collection reused an id; and an unroller that copied an
outer loop before finishing with the loop inside it. Neither produced a crash.
Both produced a slightly different picture, which is the kind of bug this
project is arranged to make impossible to miss.

## What it does not do

It is a shading language, not a general one: no arrays, no textures, no
strings, no recursion, no integer division. Vectors are `vec2` and `vec3`.
SIMD is four lanes of `f32`, the width WebAssembly offers. The optimizer is
exact by rule, so it will not reassociate or contract floating-point
expressions even where that would be faster.

## License

MIT. See [LICENSE](LICENSE).
