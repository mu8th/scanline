// title: Orbs
// about: Spheres that melt into each other, found by marching rays through a distance field.

param blend: f32 = 0.55 in 0.05..1.2;
param gloss: f32 = 48.0 in 4.0..200.0;
param surface: vec3 = vec3(0.70, 0.78, 1.0);
param speed: f32 = 0.5 in 0.0..2.0;

// Smooth minimum: where two shapes are close, they flow together.
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = saturate(0.5 + 0.5 * (b - a) / k);
    mix(b, a, h) - k * h * (1.0 - h)
}

// Distance from p to the nearest surface.
fn scene(p: vec3) -> f32 {
    let t = time * speed;
    var d = length(p - vec3(sin(t) * 1.1, 0.25 * sin(t * 1.7), cos(t) * 1.1)) - 0.62;
    d = smin(d, length(p - vec3(sin(t * 0.7 + 2.0) * 1.3, 0.4 * cos(t * 1.3), cos(t * 0.9 + 1.0) * 0.9)) - 0.5, blend);
    d = smin(d, length(p - vec3(0.0, 0.35 * sin(t * 0.9 + 1.0), 0.0)) - 0.78, blend);
    d = smin(d, length(p - vec3(cos(t * 1.1) * 0.9, 0.7 + 0.3 * sin(t * 2.1), sin(t * 1.4) * 0.8)) - 0.36, blend);
    min(d, p.y + 1.05)
}

fn normal(p: vec3) -> vec3 {
    let e = 0.0015;
    normalize(vec3(scene(p + vec3(e, 0.0, 0.0)) - scene(p - vec3(e, 0.0, 0.0)),
                   scene(p + vec3(0.0, e, 0.0)) - scene(p - vec3(0.0, e, 0.0)),
                   scene(p + vec3(0.0, 0.0, e)) - scene(p - vec3(0.0, 0.0, e))))
}

// How much of the light reaches p: march toward it and note the near misses.
fn shadow(p: vec3, light: vec3) -> f32 {
    var lit = 1.0;
    var t = 0.04;
    for i in 0..24 {
        let d = scene(p + light * t);
        lit = min(lit, 9.0 * d / t);
        t += clamp(d, 0.03, 0.4);
        if lit < 0.02 || t > 7.0 { break; }
    }
    saturate(lit)
}

fn sky(d: vec3) -> vec3 {
    mix(vec3(0.045, 0.060, 0.150), vec3(0.012, 0.016, 0.045), saturate(d.y * 1.4 + 0.3))
}

fn pixel(p: vec2) -> vec3 {
    let turn = mouse.x * 1.2 + 0.4;
    let eye = vec3(sin(turn) * 4.6, 1.1 + mouse.y * 1.2, -cos(turn) * 4.6);
    let forward = normalize(vec3(0.0, -0.1, 0.0) - eye);
    let right = normalize(cross(vec3(0.0, 1.0, 0.0), forward));
    let up = cross(forward, right);
    let dir = normalize(forward * 1.9 + right * p.x + up * p.y);

    var t = 0.0;
    var hit = false;
    for i in 0..72 {
        let d = scene(eye + dir * t);
        if d < 0.0015 * t { hit = true; break; }
        t += d;
        if t > 24.0 { break; }
    }
    if hit {
        let pos = eye + dir * t;
        let n = normal(pos);
        let light = normalize(vec3(0.55, 0.75, -0.4));
        let floor_ = step(pos.y, -1.04);
        let lit = shadow(pos + n * 0.01, light);
        let diffuse = max(dot(n, light), 0.0) * lit;
        let shine = pow(max(dot(reflect(dir, n), light), 0.0), gloss) * lit;
        let rim = pow(1.0 - max(dot(n, -dir), 0.0), 3.0);
        let albedo = mix(surface, vec3(0.10, 0.13, 0.30), floor_);
        let color = albedo * (0.06 + 0.9 * diffuse) + vec3(1.0) * shine * (1.0 - floor_)
                  + sky(reflect(dir, n)) * rim * 1.6;
        let fog = exp(-0.012 * t * t);
        sqrt(tonemap(mix(sky(dir), color, fog)))
    } else {
        sqrt(tonemap(sky(dir)))
    }
}
