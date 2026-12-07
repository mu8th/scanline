// title: Julia set
// about: Square a point and add a constant, again and again; color by how long it takes to escape.

param real: f32 = -0.772 in -1.5..1.5;
param imaginary: f32 = 0.124 in -1.5..1.5;
param zoom: f32 = 1.55 in 0.2..8.0;
param iterations: i32 = 260 in 16..800;
param glow: vec3 = vec3(0.56, 0.70, 1.0);

fn pixel(p: vec2) -> vec3 {
    // The pointer nudges the constant; tiny changes reshape the whole set.
    let c = vec2(real, imaginary) + mouse * 0.05;
    var z = p * (1.3 / zoom);
    var n = 0;
    var nearest = 1000.0;                 // closest the orbit comes to the origin
    while n < iterations && dot(z, z) < 256.0 {
        z = vec2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;
        nearest = min(nearest, dot(z, z));
        n += 1;
    }
    if n == iterations {
        // Never escaped: inside the set, which is where the light is absent.
        vec3(0.010, 0.013, 0.035) + glow * (0.05 * sqrt(nearest))
    } else {
        // Escaped after n steps; the fractional part smooths the bands away.
        let steps = f32(n) + 1.0 - log2(0.5 * log(dot(z, z)));
        // 0 far from the set, 1 at its edge, where points take longest to leave.
        let near = 1.0 - exp(-0.045 * steps);
        let rings = 0.82 + 0.18 * cos(0.55 * steps);
        let haze = mix(vec3(0.030, 0.040, 0.105), glow, near * near) * rings;
        let edge = near * near * near * near;
        haze + vec3(1.0, 0.97, 0.92) * (edge * edge * 0.9)
    }
}
