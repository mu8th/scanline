"""Programs the tests share, and the two ways of drawing them.

Each program leans on a different part of the language, so a test that runs
"all of them" covers loops with a data-dependent exit, ``break``, the noise
library with its unrolled loops, a ray marcher with calls inside loops, and
integer arithmetic at its edges.
"""

from __future__ import annotations

import scanline
from scanline.host import Frame
from scanline.interp import Interpreter

#: Small enough for the interpreter, a multiple of 4 wide for the SIMD builds.
WIDTH, HEIGHT = 12, 8


def reference(source: str, width: int = WIDTH, height: int = HEIGHT, **frame) -> tuple:
    """The checked program, its frame, and the bytes the interpreter draws."""
    checked = scanline.frontend(source)
    inputs = Frame(checked, width, height, **{"time": 0.7, "mouse": (0.2, -0.1), **frame})
    return checked, inputs, Interpreter(checked, inputs).render()


PROGRAMS: dict[str, str] = {
"rings": """
param speed: f32 = 1.0 in 0.0..4.0;
fn pixel(p: vec2) -> vec3 {
    let r = length(p);
    let a = atan2(p.y, p.x);
    let v = 0.5 + 0.5 * sin(10.0 * r - time * speed + a * 3.0);
    vec3(v, v * v, sqrt(v)) * smoothstep(1.0, 0.9, r)
}
""",
"mandel": """
param iterations: i32 = 40 in 1..200;
fn pixel(p: vec2) -> vec3 {
    let c = p * 1.3 - vec2(0.6, 0.0);
    var z = vec2(0.0);
    var n = 0;
    while n < iterations && dot(z, z) < 16.0 {
        z = vec2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;
        n += 1;
    }
    let t = f32(n) / f32(iterations);
    if n == iterations {
        vec3(0.0)
    } else {
        palette(t, vec3(0.5), vec3(0.5), vec3(1.0), vec3(0.0, 0.1, 0.2))
    }
}
""",
"breaks": """
fn pixel(p: vec2) -> vec3 {
    var acc = 0.0;
    var hit = 0.0;
    for i in 0..24 {
        let d = length(p - vec2(sin(f32(i) * 0.7), cos(f32(i) * 1.3)) * 0.6) - 0.1;
        if d < 0.0 {
            hit = 1.0 + f32(i) * 0.03;
            break;
        }
        acc += 0.02 / (0.05 + d);
        if acc > 3.0 { break; }
    }
    var k = 0;
    while true {
        k += 1;
        if k > 5 { if p.x > 0.0 { break; } }
        if k > 9 { break; }
    }
    vec3(hit, acc * 0.3, f32(k) * 0.1)
}
""",
"noise": """
param warp: f32 = 1.5 in 0.0..4.0;
param tint: vec3 = vec3(0.2, 0.5, 0.9);
param invert: bool = false;
fn pixel(p: vec2) -> vec3 {
    let q = p * 3.0 + vec2(time * 0.1, 0.0);
    let w = vec2(fbm(q), fbm(q + vec2(5.2, 1.3)));
    let f = fbm(q + warp * w);
    let n3 = noise(vec3(p * 4.0, time));
    var c = mix(tint, vec3(1.0, 0.9, 0.7), f) * (0.4 + 0.6 * n3);
    c.y = c.y * 0.9;
    if invert { c = vec3(1.0) - c; }
    let g = rand(p * resolution.y);
    c + (g - 0.5) * 0.02 + vec3(aspect * 0.0, mouse.x * 0.0, 0.0)
}
""",
"march": """
fn scene(p: vec3) -> f32 {
    let s = length(p - vec3(0.0, 0.0, 0.0)) - 1.0;
    let g = p.y + 1.0;
    min(s, g)
}
fn normal(p: vec3) -> vec3 {
    let e = 0.001;
    normalize(vec3(scene(p + vec3(e, 0.0, 0.0)) - scene(p - vec3(e, 0.0, 0.0)),
                   scene(p + vec3(0.0, e, 0.0)) - scene(p - vec3(0.0, e, 0.0)),
                   scene(p + vec3(0.0, 0.0, e)) - scene(p - vec3(0.0, 0.0, e))))
}
fn pixel(p: vec2) -> vec3 {
    let ro = vec3(0.0, 0.3, -3.5);
    let rd = normalize(vec3(p, 1.6));
    var t = 0.0;
    var hit = false;
    for i in 0..48 {
        let d = scene(ro + rd * t);
        if d < 0.002 { hit = true; break; }
        t += d;
        if t > 20.0 { break; }
    }
    if hit {
        let pos = ro + rd * t;
        let n = normal(pos);
        let l = normalize(vec3(0.6, 0.8, -0.5));
        let diff = max(dot(n, l), 0.0);
        let spec = pow(max(dot(reflect(-l, n), -rd), 0.0), 24.0);
        vec3(0.9, 0.5, 0.3) * (0.15 + diff) + vec3(spec)
    } else {
        mix(vec3(0.02, 0.03, 0.08), vec3(0.4, 0.5, 0.8), saturate(p.y * 0.5 + 0.5))
    }
}
""",
"ints": """
const K: i32 = 0x9e3779b9;
const SCALE: f32 = 1.0 / 64.0;
fn mixbits(a: i32, b: i32) -> i32 { ((a << 5) ^ (b >> 3) ^ (a >>> 7)) * K + ~b }
fn pixel(p: vec2) -> vec3 {
    let x = i32(floor(p.x * 37.0));
    let y = i32(p.y * 1e12);
    let h = mixbits(x, y);
    let m = max(min(h & 255, 200), abs(-17));
    let big = i32(p.x * 3e9) + 2147483647;
    let f = f32(h | 1) * 4.6566e-10;
    let t = if (h & 4) != 0 { 1 } else { 0 };
    vec3(f32(m) * SCALE * 0.25, abs(f), f32(t + (big & 1)) * 0.5)
}
""",
}
