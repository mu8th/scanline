// title: Orbs
// about: Spheres that melt into each other over a polished floor, found by marching rays.

param blend: f32 = 0.6 in 0.05..1.4;
param gloss: f32 = 60.0 in 4.0..300.0;
param surface: vec3 = vec3(0.72, 0.80, 1.0);
param speed: f32 = 0.5 in 0.0..2.0;

const FLOOR: f32 = -1.0;

// Smooth minimum: where two shapes come close, they flow together.
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = saturate(0.5 + 0.5 * (b - a) / k);
    mix(b, a, h) - k * h * (1.0 - h)
}

// Distance from p to the nearest orb. Each orb is one line.
fn orbs(p: vec3) -> f32 {
    let t = time * speed;
    var d = length(p - vec3(sin(t) * 1.55, -0.15 + 0.3 * sin(t * 1.7), cos(t) * 1.3)) - 0.62;
    d = smin(d, length(p - vec3(sin(t * 0.7 + 2.0) * 1.9, -0.25 + 0.3 * cos(t * 1.3), cos(t * 0.9 + 1.0) * 1.2)) - 0.5, blend);
    d = smin(d, length(p - vec3(0.0, 0.05 + 0.3 * sin(t * 0.9 + 1.0), 0.0)) - 0.78, blend);
    smin(d, length(p - vec3(cos(t * 1.1) * 1.1, 0.95 + 0.3 * sin(t * 2.1), sin(t * 1.4) * 0.9)) - 0.36, blend)
}

// Walk along a ray, each step as long as the distance to the nearest surface
// allows. Returns how far it got, or -1 if it reached `far` without a hit.
fn march(from: vec3, dir: vec3, far: f32) -> f32 {
    var t = 0.02;
    var found = -1.0;
    for i in 0..64 {
        let d = orbs(from + dir * t);
        if d < 0.0012 * t + 0.0004 { found = t; break; }
        t += d;
        if t > far { break; }
    }
    found
}

fn normal(p: vec3) -> vec3 {
    let e = 0.0015;
    normalize(vec3(orbs(p + vec3(e, 0.0, 0.0)) - orbs(p - vec3(e, 0.0, 0.0)),
                   orbs(p + vec3(0.0, e, 0.0)) - orbs(p - vec3(0.0, e, 0.0)),
                   orbs(p + vec3(0.0, 0.0, e)) - orbs(p - vec3(0.0, 0.0, e))))
}

// How much of the light reaches p: march toward it and note the near misses.
fn shadow(p: vec3, light: vec3) -> f32 {
    var lit = 1.0;
    var t = 0.05;
    for i in 0..22 {
        let d = orbs(p + light * t);
        lit = min(lit, 7.0 * d / t);
        t += clamp(d, 0.04, 0.5);
        if lit < 0.02 || t > 7.0 { break; }
    }
    saturate(lit)
}

fn sky(d: vec3) -> vec3 {
    mix(vec3(0.016, 0.022, 0.075), vec3(0.002, 0.003, 0.012), saturate(d.y * 1.5 + 0.2))
}

const LIGHT: vec3 = vec3(0.5298, 0.7417, -0.4115);     // a unit vector toward the lamp

// The color of an orb's surface at p, seen along dir.
fn orb(p: vec3, dir: vec3) -> vec3 {
    let n = normal(p);
    let diffuse = max(dot(n, LIGHT), 0.0);
    let shine = pow(max(dot(reflect(dir, n), LIGHT), 0.0), gloss);
    let rim = 1.0 - max(dot(n, -dir), 0.0);
    let under = saturate(0.5 - 0.5 * n.y);                 // light bounced up from the floor
    surface * (0.015 + 0.74 * diffuse * shadow(p + n * 0.02, LIGHT) + 0.06 * under) + vec3(shine * 2.2)
        + vec3(0.22, 0.34, 0.95) * (rim * rim * 0.42)
}

fn pixel(p: vec2) -> vec3 {
    let turn = mouse.x * 1.2 + 0.45;
    let eye = vec3(sin(turn) * 5.2, 0.9 + mouse.y * 1.3, -cos(turn) * 5.2);
    let forward = normalize(vec3(0.0, -0.05, 0.0) - eye);
    let right = normalize(cross(vec3(0.0, 1.0, 0.0), forward));
    let up = cross(forward, right);
    let dir = normalize(forward * 2.0 + right * p.x + up * p.y);

    // The floor is a plane, so where the ray meets it is plain arithmetic.
    let to_floor = if dir.y < -0.0001 { (FLOOR - eye.y) / dir.y } else { 1000.0 };
    let hit = march(eye, dir, min(to_floor, 16.0));
    var color = sky(dir);
    if hit > 0.0 {
        color = orb(eye + dir * hit, dir);
    } else if to_floor < 60.0 {
        let at = eye + dir * to_floor;
        let lit = shadow(at, LIGHT);
        let tile = 0.5 + 0.5 * step(0.0, sin(at.x * 3.1416) * sin(at.z * 3.1416));
        var ground = vec3(0.020, 0.028, 0.085) * (0.18 + 0.82 * lit * LIGHT.y) * (0.72 + 0.28 * tile);
        // A polished floor shows the orbs upside down.
        let bounce = vec3(dir.x, -dir.y, dir.z);
        let mirror = march(at, bounce, 9.0);
        if mirror > 0.0 {
            ground = mix(ground, orb(at + bounce * mirror, bounce), 0.28);
        } else {
            ground = ground + sky(bounce) * 0.3;
        }
        color = mix(sky(dir), ground, exp(-0.004 * to_floor * to_floor));
    }
    sqrt(tonemap(color * 1.05))
}
