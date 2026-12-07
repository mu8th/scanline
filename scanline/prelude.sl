// The ScanLine standard library, written in ScanLine.
//
// WebAssembly has instructions for +, -, *, /, sqrt, floor and a handful of
// others, and nothing else: no sine, no exponential. Rather than import them
// from the host, where every browser's math library rounds a little
// differently, each function here is built from those few instructions. Two
// things follow. The same program draws the same bytes on every machine, and
// the reference interpreter, which runs this same file, agrees with the
// compiled code exactly.
//
// A function of f32 values also works on vectors, one component at a time, so
// each is defined once.

const PI: f32 = 3.14159265358979;
const TAU: f32 = 6.28318530717959;

// ── Shaping ─────────────────────────────────────────────────────────────────

fn fract(x: f32) -> f32 { x - floor(x) }

fn mod(x: f32, y: f32) -> f32 { x - y * floor(x / y) }

fn clamp(x: f32, lo: f32, hi: f32) -> f32 { min(max(x, lo), hi) }

fn saturate(x: f32) -> f32 { min(max(x, 0.0), 1.0) }

fn mix(a: f32, b: f32, t: f32) -> f32 { a + (b - a) * t }

fn step(edge: f32, x: f32) -> f32 { if x < edge { 0.0 } else { 1.0 } }

fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = saturate((x - lo) / (hi - lo));
    t * t * (3.0 - 2.0 * t)
}

fn sign(x: f32) -> f32 {
    if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 }
}

// ── Vectors ─────────────────────────────────────────────────────────────────

fn dot(a: vec2, b: vec2) -> f32 { a.x * b.x + a.y * b.y }
fn dot(a: vec3, b: vec3) -> f32 { a.x * b.x + a.y * b.y + a.z * b.z }

fn length(v: vec2) -> f32 { sqrt(v.x * v.x + v.y * v.y) }
fn length(v: vec3) -> f32 { sqrt(v.x * v.x + v.y * v.y + v.z * v.z) }

fn distance(a: vec2, b: vec2) -> f32 { length(a - b) }
fn distance(a: vec3, b: vec3) -> f32 { length(a - b) }

fn normalize(v: vec2) -> vec2 { v * (1.0 / length(v)) }
fn normalize(v: vec3) -> vec3 { v * (1.0 / length(v)) }

fn cross(a: vec3, b: vec3) -> vec3 {
    vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}

fn reflect(v: vec3, n: vec3) -> vec3 { v - n * (2.0 * dot(n, v)) }

// Turn a 2D vector counter-clockwise by an angle in radians.
fn rotate(v: vec2, angle: f32) -> vec2 {
    let c = cos(angle);
    let s = sin(angle);
    vec2(c * v.x - s * v.y, s * v.x + c * v.y)
}

// ── Trigonometry ────────────────────────────────────────────────────────────
//
// sin and cos first bring the angle into [-pi/2, pi/2] by subtracting the
// nearest multiple k of pi, then evaluate a short polynomial there. Subtracting
// k*pi in one step would lose the low bits of the result, so pi is split into
// a part with few bits (k times it is exact) and a small correction: the
// Cody-Waite reduction. An odd k flips the sign.

fn sin(x: f32) -> f32 {
    let k = round(x * 0.31830988618);
    let r = (x - k * 3.140625) - k * 0.00096765358979;
    let r2 = r * r;
    let s = r + r * r2 * (-0.16666667 + r2 * (0.0083333338 + r2 * (-0.00019841270
          + r2 * (2.7557319e-6 + r2 * -2.5052108e-8))));
    if (i32(k) & 1) == 0 { s } else { -s }
}

fn cos(x: f32) -> f32 {
    let k = round(x * 0.31830988618);
    let r = (x - k * 3.140625) - k * 0.00096765358979;
    let r2 = r * r;
    let c = 1.0 + r2 * (-0.5 + r2 * (0.041666668 + r2 * (-0.0013888889
          + r2 * (2.4801587e-5 + r2 * (-2.7557319e-7 + r2 * 2.0876757e-9)))));
    if (i32(k) & 1) == 0 { c } else { -c }
}

fn tan(x: f32) -> f32 { sin(x) / cos(x) }

// atan folds its argument into [0, tan(pi/8)] with two identities, then uses
// a degree-9 polynomial (the coefficients are Cephes's atanf).
fn atan(x: f32) -> f32 {
    let a = abs(x);
    let far = a > 2.4142137;
    let mid = a > 0.41421357;
    let z = if far { -1.0 / a } else if mid { (a - 1.0) / (a + 1.0) } else { a };
    let base = if far { 1.5707964 } else if mid { 0.7853982 } else { 0.0 };
    let z2 = z * z;
    let r = base + (z + z * z2 * (-0.33332950 + z2 * (0.19977711
          + z2 * (-0.13877686 + z2 * 0.080537446))));
    if x < 0.0 { -r } else { r }
}

// The angle of the point (x, y), in (-pi, pi]. Note the argument order.
fn atan2(y: f32, x: f32) -> f32 {
    let a = atan(y / x);
    if x > 0.0 { a }
    else if x < 0.0 { if y < 0.0 { a - PI } else { a + PI } }
    else if y > 0.0 { 1.5707964 }
    else if y < 0.0 { -1.5707964 }
    else { 0.0 }
}

fn asin(x: f32) -> f32 { atan2(x, sqrt(1.0 - x * x)) }
fn acos(x: f32) -> f32 { atan2(sqrt(1.0 - x * x), x) }

// ── Exponentials ────────────────────────────────────────────────────────────

// 2 to an integer power between -126 and 127, built straight from its bits.
fn __pow2(k: i32) -> f32 { __from_bits((k + 127) << 23) }

// e^x. Write x = k ln2 + r with |r| <= ln2/2, so e^x = 2^k e^r; e^r is a
// polynomial (Cephes's expf) and 2^k is exact. The scaling is applied in two
// halves so that results smaller than the smallest normal float still round
// correctly instead of collapsing to zero early.
fn exp(x: f32) -> f32 {
    let c = min(max(x, -104.0), 89.0);
    let k = round(c * 1.44269504);
    let r = (c - k * 0.693359375) - k * -2.12194440e-4;
    let p = 1.0 + r + r * r * (0.5 + r * (0.16666666 + r * (0.041665796
          + r * (0.0083334519 + r * (0.0013981999 + r * 0.00019875691)))));
    let ki = i32(k);
    let half = ki >> 1;
    p * __pow2(half) * __pow2(ki - half)
}

// Natural logarithm. Split x into 2^e times a mantissa m in [sqrt(1/2),
// sqrt(2)), read straight from the bits; then log m = 2 atanh((m-1)/(m+1)),
// a series in a variable that never exceeds 0.172.
fn log(x: f32) -> f32 {
    let tiny = x < 1.1754944e-38;
    let scaled = if tiny { x * 8388608.0 } else { x };
    let b = __bits(scaled);
    let m1 = __from_bits((b & 0x007fffff) | 0x3f800000);
    let big = m1 > 1.4142135;
    let m = if big { m1 * 0.5 } else { m1 };
    let e = f32(((b >> 23) & 255) - 127 + (if big { 1 } else { 0 }) - (if tiny { 23 } else { 0 }));
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let lm = 2.0 * s * (1.0 + s2 * (0.33333334 + s2 * (0.2 + s2 * (0.14285715 + s2 * 0.11111111))));
    let r = e * 0.693359375 + (lm + e * -2.12194440e-4);
    if x > 0.0 {
        if x < 1.0 / 0.0 { r } else { x }
    } else if x == 0.0 {
        -1.0 / 0.0
    } else {
        0.0 / 0.0
    }
}

fn exp2(x: f32) -> f32 { exp(x * 0.69314718) }
fn log2(x: f32) -> f32 { log(x) * 1.44269504 }

// x to the power y, for x >= 0.
fn pow(x: f32, y: f32) -> f32 { exp(y * log(x)) }

fn tanh(x: f32) -> f32 {
    let e = exp(2.0 * min(max(x, -10.0), 10.0));
    (e - 1.0) / (e + 1.0)
}

// ── Hashing and noise ───────────────────────────────────────────────────────
//
// Randomness in a shader is a hash of where you are. This one is lowbias32
// (Chris Wellons): two multiplies and three xor-shifts that leave no visible
// pattern, in integer arithmetic that is the same everywhere.

fn hash(n: i32) -> i32 {
    var x = n;
    x = x ^ (x >>> 16);
    x = x * 0x7feb352d;
    x = x ^ (x >>> 15);
    x = x * 0x846ca68b;
    x ^ (x >>> 16)
}

fn hash(x: i32, y: i32) -> i32 { hash(x ^ hash(y)) }
fn hash(x: i32, y: i32, z: i32) -> i32 { hash(x ^ hash(y ^ hash(z))) }

// A hash as a float in [0, 1).
fn rand(n: i32) -> f32 { f32(hash(n) & 0xffffff) * 5.9604645e-8 }
fn rand(p: vec2) -> f32 { f32(hash(i32(floor(p.x)), i32(floor(p.y))) & 0xffffff) * 5.9604645e-8 }

fn __lattice(x: i32, y: i32) -> f32 { f32(hash(x, y) & 0xffffff) * 5.9604645e-8 }
fn __lattice(x: i32, y: i32, z: i32) -> f32 { f32(hash(x, y, z) & 0xffffff) * 5.9604645e-8 }

// Value noise in [0, 1]: random values at whole-number points, blended smoothly.
fn noise(p: vec2) -> f32 {
    let cell = floor(p);
    let f = p - cell;
    let u = f * f * (3.0 - 2.0 * f);
    let x = i32(cell.x);
    let y = i32(cell.y);
    let bottom = mix(__lattice(x, y), __lattice(x + 1, y), u.x);
    let top = mix(__lattice(x, y + 1), __lattice(x + 1, y + 1), u.x);
    mix(bottom, top, u.y)
}

fn noise(p: vec3) -> f32 {
    let cell = floor(p);
    let f = p - cell;
    let u = f * f * (3.0 - 2.0 * f);
    let x = i32(cell.x);
    let y = i32(cell.y);
    let z = i32(cell.z);
    let a = mix(mix(__lattice(x, y, z), __lattice(x + 1, y, z), u.x),
                mix(__lattice(x, y + 1, z), __lattice(x + 1, y + 1, z), u.x), u.y);
    let b = mix(mix(__lattice(x, y, z + 1), __lattice(x + 1, y, z + 1), u.x),
                mix(__lattice(x, y + 1, z + 1), __lattice(x + 1, y + 1, z + 1), u.x), u.y);
    mix(a, b, u.z)
}

// Fractal noise: five octaves of noise, each twice as fine and half as strong.
fn fbm(p: vec2) -> f32 {
    var sum = 0.0;
    var amplitude = 0.5;
    var q = p;
    for octave in 0..5 {
        sum += amplitude * noise(q);
        q = vec2(1.6 * q.x - 1.2 * q.y, 1.2 * q.x + 1.6 * q.y);
        amplitude *= 0.5;
    }
    sum
}

fn fbm(p: vec3) -> f32 {
    var sum = 0.0;
    var amplitude = 0.5;
    var q = p;
    for octave in 0..5 {
        sum += amplitude * noise(q);
        q = q * 2.02 + vec3(7.1, 3.3, 1.7);
        amplitude *= 0.5;
    }
    sum
}

// ── Color ───────────────────────────────────────────────────────────────────

// A smooth cyclic palette (Inigo Quilez): a + b cos(2 pi (c t + d)).
fn palette(t: f32, a: vec3, b: vec3, c: vec3, d: vec3) -> vec3 {
    a + b * cos(TAU * (c * t + d))
}

fn luminance(c: vec3) -> f32 { dot(c, vec3(0.2126, 0.7152, 0.0722)) }

// Bring unbounded light into 0..1 (the ACES filmic curve, Narkowicz's fit).
fn tonemap(c: vec3) -> vec3 {
    saturate((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14))
}

// Linear light to display values (gamma 2.2, by way of exp and log).
fn gamma(c: vec3) -> vec3 { pow(max(c, 0.0), 0.45454545) }
