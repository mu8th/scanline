# The ScanLine language

A ScanLine program describes a picture by saying what color each point is. It
is one function, called once per pixel:

```rust
fn pixel(p: vec2) -> vec3 {
    vec3(p.x * 0.5 + 0.5, p.y * 0.5 + 0.5, 0.5)
}
```

`p` is the pixel's position. `p.y` runs from -1 at the bottom edge of the
frame to 1 at the top, and `p.x` uses the same unit, so on a 16:9 frame it
runs from about -1.78 to 1.78. The result is a color: red, green and blue,
each from 0 to 1. Values outside that range are clamped, and each channel is
rounded to one of 256 levels.

The syntax will look familiar from Rust and from GLSL. This page is the whole
language.

## Types

| Type   | What it is |
|--------|-----------|
| `f32`  | A 32-bit float. |
| `i32`  | A 32-bit integer. Arithmetic wraps around. |
| `bool` | `true` or `false`. |
| `vec2` | Two `f32`: `x`, `y`. |
| `vec3` | Three `f32`: `x`, `y`, `z` (or `r`, `g`, `b`). |

A number with a decimal point or an exponent is an `f32` (`1.0`, `2.5e-3`).
A number without is an `i32` (`7`, `0xff`). Nothing converts on its own,
with one exception: a bare integer **literal** written where a float is needed
becomes one, so `p.x * 2` is fine. A variable never converts; write `f32(i)`
or `i32(x)`. `i32(x)` drops the fraction, clamps to the range of an `i32`, and
turns NaN into 0.

## Values and variables

```rust
let a = 1.5;            // cannot change
var b = vec2(0.0);      // can
b = b + a;
b.y = 3.0;              // one component at a time
b *= 2.0;               // also += -= /=
let c: f32 = 2;         // a type may be written; it is checked, not needed
```

Every variable starts with a value. A name can be declared again, in the same
block or an inner one; the new one hides the old.

## Expressions

Arithmetic: `+ - * /` on floats and vectors. Between two vectors they work
component by component; between a vector and an `f32`, the `f32` is used for
every component. On integers, `+ - *` wrap. There is no integer division and
no `%`: use `f32(a) / f32(b)`, shifts, or `mod(a, b)` for floats.

Comparison: `< <= > >= == !=` on two `f32` or two `i32`, giving a `bool`.
Logic: `&& || !`. Both sides of `&&` and `||` are always evaluated; since
expressions have no side effects, that changes nothing but cost.

Bits, on `i32`: `& | ^ ~ << >> >>>`. `>>` copies the sign bit in, `>>>`
shifts zeros in. A shift count uses its low five bits.

Building and taking apart vectors:

```rust
let v = vec3(1.0, 2.0, 3.0);
let w = vec3(0.5);            // 0.5 in every component
let u = vec3(v.xy, 1.0);      // from a vec2 and an f32
let s = v.zyx;                // any order
let t = v.xz;                 // a vec2
```

`if` is an expression. Both branches must have the same type:

```rust
let side = if p.x < 0.0 { -1.0 } else { 1.0 };
```

A block's value is its last expression, written without a semicolon. That is
also how a function returns: there is no early `return`.

## Control flow

```rust
if d < 0.001 { hit = true; } else if t > 20.0 { done = true; }

while n < 100 && dot(z, z) < 4.0 {
    z = step(z);
    n += 1;
}

for i in 0..8 {              // i is 0, 1, ..., 7
    if far(i) { break; }     // leaves the innermost loop
    total += sample(i);
}
```

## Functions

```rust
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = saturate(0.5 + 0.5 * (b - a) / k);
    mix(b, a, h) - k * h * (1.0 - h)
}
```

Two functions may share a name if their parameter types differ. Functions may
be used before they are defined. A function may not call itself, directly or
through others: every call is inlined, so a program's running time is bounded
by its loops.

**Scalar functions lift.** A function whose parameters and result are all
`f32` can be called with vectors. It is applied to each component, and any
`f32` argument is repeated: `mix(a, b, 0.5)` works when `a` and `b` are
`vec3`, and so does `sin(v)`. This is why the library defines `sin` once.

## Inputs

A program can read these anywhere:

| Name         | Type   | Meaning |
|--------------|--------|---------|
| `time`       | `f32`  | Seconds. |
| `mouse`      | `vec2` | The pointer, in the same coordinates as `p`. |
| `resolution` | `vec2` | The frame's width and height in pixels. |
| `aspect`     | `f32`  | Width divided by height. |

and its own, declared with `param`. A host shows each as a control:

```rust
param zoom: f32 = 1.0 in 0.25..8.0;     // a slider
param steps: i32 = 64 in 8..256;        // a whole-number slider
param invert: bool = false;             // a switch
param tint: vec3 = vec3(0.6, 0.7, 1.0); // a color
```

The default and the range are plain numbers. Changing a param does not
recompile the program.

Constants are named expressions, evaluated by the compiler:

```rust
const TURNS: f32 = 3.0 * TAU;
```

## The library

Each of these is written in ScanLine, in `scanline/prelude.sl`. Functions
marked * are single machine instructions.

| | |
|---|---|
| Rounding | `floor`* `ceil`* `trunc`* `round`* `fract` |
| Shaping | `abs`* `min`* `max`* `sign` `mod` `clamp` `saturate` `mix` `step` `smoothstep` |
| Powers | `sqrt`* `exp` `exp2` `log` `log2` `pow` `tanh` |
| Angles | `sin` `cos` `tan` `atan` `atan2(y, x)` `asin` `acos` |
| Vectors | `dot` `length` `distance` `normalize` `cross` `reflect` `rotate(v, angle)` |
| Noise | `hash(i32...)` `rand(i32)` `rand(vec2)` `noise(vec2)` `noise(vec3)` `fbm(vec2)` `fbm(vec3)` |
| Color | `palette(t, a, b, c, d)` `luminance` `tonemap` `gamma` |

and the constants `PI` and `TAU`.

`round` rounds halves to the even neighbour. `abs`, `min` and `max` also work
on `i32`. `noise` returns a value from 0 to 1 that changes smoothly; `fbm`
adds five octaves of it. `hash` scrambles integers (it is the lowbias32
function), and `rand` turns the result into a float from 0 to 1.

## What a program may not do

There are no arrays, no strings, no recursion and no way to read or write
anything but its inputs and its result. This is on purpose. A program is a
pure function of a position, which is what allows the compiler to reorder it,
to run four pixels of it at once, and to run a frame of it on every core
without the pieces knowing about each other.
