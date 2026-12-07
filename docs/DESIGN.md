# Design notes

These notes explain why ScanLine is built the way it is: the decisions, what
each one bought, and what it cost. The README says what the project does;
each module's docstring says how its part works. This is the reasoning in
between.

## The goal that shaped everything

"Is this compiler correct?" usually has a weak answer: it passes its tests.
The tests are examples somebody thought of, and an optimizer's bugs live in
the cases nobody thought of.

ScanLine was designed so the question has a strong answer. There are two
implementations of the language that share no code past the type checker: a
tree-walking interpreter that is too simple to be wrong in interesting ways,
and the compiler. For any program and any input, they must produce the same
bytes. That turns correctness into a property a machine can check on programs
no person wrote, by the thousand.

Nearly every other decision follows from wanting that comparison to be an
equality. Equality is what makes it sharp. If two builds were only required to
be "close", a bug that changed one pixel in a million by one level would pass,
and so would a real miscompilation that happened to stay under the threshold.

## Why floating point had to be exact

Comparing bytes means every operation must have one defined result, and the
interpreter and the generated code must both produce it.

WebAssembly helps: its `f32` operations are IEEE 754 single precision,
rounded to nearest, on every engine and every processor. The one thing it
leaves open is the bit pattern of a NaN, and the language gives a program no
way to look at that (there is no bit cast outside the standard library), so a
pixel cannot depend on it.

Three places needed care.

**The interpreter runs in Python, which has only doubles.** `scanline/f32.py`
computes each operation in double precision and rounds the result to single.
For `+ - * /` and `sqrt` this gives exactly what single-precision hardware
gives. The reason is a theorem about double rounding: rounding twice is the
same as rounding once when the wider format has at least 2p + 2 bits of
significand, and a double's 53 is more than 2 × 24 + 2 = 50. Everything else
(`floor`, `min`, conversions) is written out to match WebAssembly's
definition, including the awkward cases: `min(0.0, -0.0)` is `-0.0`,
`ceil(-0.5)` is `-0.0`, a NaN converts to the integer 0.

**The optimizer may not use the algebra of real numbers.** The rewrites people
expect a compiler to make are mostly wrong for floats:

| Rewrite | Why it is not exact |
|---|---|
| `x + 0.0` → `x` | `-0.0 + 0.0` is `+0.0` |
| `x * 0.0` → `0.0` | infinity and NaN give NaN; negative `x` gives `-0.0` |
| `x - x` → `0.0` | NaN and infinity give NaN |
| `(a + b) + c` → `a + (b + c)` | each addition rounds; the two orders round differently |
| `x / 3.0` → `x * (1.0 / 3.0)` | one rounding became two |
| `!(a < b)` → `a >= b` | both are false when either is NaN |

`passes/simplify.py` keeps a short list of identities that hold for every bit
pattern (`x * 1.0`, `x - 0.0`, `x + -0.0`, `-(-x)`, `x / 4.0` as `x * 0.25`,
since a power of two's reciprocal is exact) and applies nothing else to
floats. Integers wrap, which makes them a ring, so integer code gets
everything.

This costs speed. A compiler with `-ffast-math` would reassociate a sum to
shorten its dependency chain, or fuse a multiply and an add. Refusing to is a
choice: the project's claim is "same bytes", and it would not survive the
first inexact rewrite.

**The math library could not come from the host.** `Math.sin` in two browsers
can differ in the last bit, and Python's `math.sin` differs from both. So
`sin`, `cos`, `atan`, `exp`, `log` and `pow` are written in ScanLine, from
operations that are exact everywhere: a range reduction (Cody and Waite's
trick of splitting π into a short part and a correction, so the subtraction
keeps its low bits) followed by a polynomial. Since the interpreter runs that
same source, both sides compute the same thing by construction, and the
library goes through the optimizer and the vectorizer like any other code. It
is accurate to a few units in the last place, which the tests measure against
`math`.

## The IR: SSA without a control-flow graph

Textbook SSA sits on a graph of basic blocks. To get from that back to
WebAssembly, whose control flow is strictly nested, a compiler needs an
algorithm to rediscover structure (Relooper, Stackifier), and those are
intricate.

ScanLine's source language has only structured control flow (`if`, `while`,
`for`, and `break`, which is removed during lowering). So the IR never leaves
structured form: `If` and `Loop` are regions that contain blocks. Where a
graph would have phi nodes, an `If` holds a list of phis (value if taken,
value if not), and a `Loop` holds its carried variables (initial value, next
value). A loop variable read after the loop means "its value when the loop
stopped".

What this buys:

* **No dominator tree.** A value is available wherever it is "written earlier
  in this block or an enclosing one". Value numbering uses a hash table scoped
  to the nesting. Loop-invariant code motion's question, "is this operand
  defined inside the loop?", is a set lookup.
* **SSA construction is a walk.** Variables need a phi exactly where two paths
  meet, and with structured control those places are in the syntax: after an
  `if`, and at the top of a loop. `lower.py` keeps a table from each variable
  to its current value and reconciles the table at those two points. There
  are no dominance frontiers to compute.
* **Code generation is direct.** An `If` is an `if`; a `Loop` is a `block`
  around a `loop`.

What it costs: transformations that want to restructure control are harder.
Jump threading or switching a loop's exit from top to bottom would need the IR
to express things it cannot. For shaders that has not mattered.

`break` is handled before any of this by a classic rewriting. A loop with a
`break` gets a hidden boolean; `break` sets it, the statements after a possible
break are wrapped in `if !broke`, and the loop's condition gains `&& !broke`.
What remains has one exit, at the top.

## Purity is the load-bearing wall

Every IR operation is a pure function of its operands, and none can trap.
There is no integer division (the one arithmetic instruction that traps in
WebAssembly), and float-to-integer conversion uses the saturating instruction.
The only instruction with an effect is the store of a finished pixel.

This single property is what makes each pass short:

* Dead code elimination can delete any operation whose result is unused.
* Value numbering can merge any two identical operations.
* Loop-invariant code motion can hoist without asking whether the loop runs at
  least once, or whether the operation sat under a branch.
* If-conversion can run both arms of a branch.
* The vectorizer can compute a value for lanes that will throw it away.

A language with exceptions, memory or I/O needs an analysis behind each of
those. This one needs a sentence.

## The frame loop is IR, not runtime code

The obvious design has the compiler emit `pixel(x, y)` and a hand-written
loop call it. ScanLine instead builds the loop over rows and columns in IR
(`driver.py`), calls `pixel` from inside it, and then optimizes the whole.

The reason is the most valuable optimization a shader can get. A program is
written per pixel, but much of what it computes does not depend on the pixel:
the camera's rotation is a function of `time`, a palette's constants are
functions of params. On a GPU the author hoists these by hand into uniforms.
Here, once `pixel` is inlined into the loop nest, ordinary loop-invariant code
motion does it: an operation whose operands are all defined outside the column
loop moves out of it, and if they are also outside the row loop, it moves
again. Per-pixel work becomes per-row or per-frame work with no annotation and
no special case in the compiler. The pass is ninety lines.

## Inlining everything

The language forbids recursion, so the call graph is a tree and every call can
be inlined. ScanLine does exactly that: after the `inline` pass, `render` is
one function with no calls.

For this kind of code that is the right trade. Shaders are small functions
called in tight loops, and what the other passes need to see (that two calls
share work, that an argument is constant) is only visible once the bodies are
in one place. The vectorizer also needs a single function.

The risk is size, since a function called from ten places becomes ten copies.
A chain of functions that each call the next three times grows as 3ⁿ. So the
inlined size is computed first, by arithmetic over the call tree, and a
program that would exceed the budget is refused before any copying.

One real cost showed up in browsers. An engine compiles each WebAssembly
function with a fast baseline compiler first, and swaps in optimized code
later, between calls. One large function takes the optimizing compiler longer
than many small ones, so a freshly compiled program runs at baseline speed for
its first second or so. The page's benchmark waits for timings to settle for
that reason.

## The vectorizer

WebAssembly SIMD offers 128-bit vectors: four `f32`. The frame loop steps four
columns at a time and each value in the program becomes four values, one per
pixel. This is the SPMD model (single program, multiple data), the one ISPC
introduced for CPUs and every GPU shading language uses.

**Uniform and varying.** A first pass decides which values can differ between
the four lanes. There is exactly one source of difference, the lane index that
the frame loop adds to the column counter. A value is *varying* if it is
computed from a varying value, or chosen by varying control flow: a phi of an
`if` with a varying condition, or a variable of a loop whose lanes exit at
different times. Everything else is *uniform* and stays a scalar. The time,
the params and the row coordinate are uniform, so the per-frame and per-row
work that code motion pulled out stays cheap scalar code.

**Branches.** Four pixels cannot go four ways. An `if` on a varying condition
runs both arms for all lanes, then blends: each lane takes its value from the
arm it wanted, with a bitwise select on the comparison's mask. Purity makes
that legal. An arm that is expensive (it contains a loop, or more than a
couple of dozen operations) is wrapped in "if any lane wants it", so a shading
calculation needed by no pixel of the four is skipped.

**Loops.** A ray marcher's loop ends at a different iteration for each pixel.
The vector loop runs while *any* lane wants to continue, and carries a mask of
the lanes still running. At the end of each iteration every variable is
blended: lanes that ran take the new value, lanes that have finished keep the
old one. A finished lane's variables therefore hold exactly what they held
when its condition failed, which is what the scalar program would leave in
them. Its lane of the arithmetic keeps computing garbage, which nothing reads.

**The corner.** SIMD shifts take one count for all four lanes. A shift whose
count varies per lane has no instruction, so it is done one lane at a time and
reassembled. It is rare, and the fuzzer generates it on purpose.

The vectorizer is tested like everything else: an IR interpreter runs the
vector IR with four-element tuples for values, and the frame must equal the
scalar one.

## Generating WebAssembly

The translation from structured IR is nearly one to one. The interesting part
is what not to emit.

The naive translation gives every value a local variable. But a value used
exactly once, in the block that defines it, never needs a name: it can be
computed where it is consumed and left on the stack. `a*b + c` becomes three
pushes and two operators instead of a stream of `local.set` and `local.get`.
Since operations are pure, moving one down to its use is always sound. The
code generator finds these single-use values and emits expression trees,
capped at a depth so that a long chain cannot become a deep recursion.

Values cross region boundaries in locals. Assignments to phis and loop
variables are simultaneous by definition (a loop that swaps two variables
must not read one after writing the other), so all the new values are pushed
first and then popped into place.

The binary encoder is by hand: LEB128 integers, the type, function, memory,
export and code sections, and a name section so that browser tools show
`render` instead of `func0`. Instructions are kept as tuples until the end,
and the same list is both encoded to bytes and printed as text, so the listing
a reader sees cannot drift from the module that runs.

## Three ways the testing is layered

1. **Each stage against the one before.** `irinterp.py` executes IR directly.
   Lowering must match the interpreter; the IR after each pass must match the
   IR before; the vector IR must match the scalar. A failure names a pass.
2. **Every build against the interpreter.** Fifteen combinations of switches,
   compiled to real WebAssembly and run under wasmtime, on programs chosen to
   stress different parts of the language.
3. **Random programs.** `fuzz.py` generates programs by type, so they always
   compile, with bounded loops, so they always halt. Each is compiled five
   ways and compared.

During development, layer 1 caught two bugs within minutes of the passes
being written, and neither would have crashed anything:

* The simplifier kept its "this value is replaced by that one" table keyed by
  Python's `id()`. Replaced values were garbage-collected, Python reused their
  ids for new values, and the new values were then "replaced" as well. The
  symptom was a function returning the wrong one of its own temporaries. The
  tables are now keyed by the objects, which keeps them alive.
* The unroller copied an outer loop's body before it had finished rewriting
  the uses of an inner loop it had just unrolled, leaving references to values
  that no longer existed in the copy. It now substitutes as it sweeps.

Both are ordinary mistakes. The point is how they surfaced: as "the frame
differs at pixel (0, 0)" with the pass named, before any WebAssembly existed.

## Bounded cost

The compiler runs on a web server and accepts programs from strangers, so
every cost has a ceiling: the length of the source, nesting depth in the
parser, the size of the fully inlined program (computed before inlining), the
growth unrolling may cause, the total time of a compilation, and the number of
steps the reference interpreter may spend on a check. A program can still be
slow to *run*, but it runs in the visitor's browser, in workers the page can
stop.

## What I would do next

* **Vectorize functions, not just the whole program.** Today SIMD requires
  inlining everything. A vector version of each function, taking a mask, would
  keep functions small, which engines' tiered compilers prefer.
* **Blend less in masked loops.** A variable that is not read after a loop
  does not need to be frozen when its lane finishes. Skipping those selects
  would help loops like the black hole's, which carry many variables.
* **Reuse locals.** Values with disjoint lifetimes could share a local, which
  would shrink the function the engine has to compile.
* **A WebGPU back end.** The language is pure and per-pixel, so the same IR
  could be emitted as WGSL. The CPU builds would remain the reference: a GPU
  does not promise the same bits.
