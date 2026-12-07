// title: Julia set
// about: Square a point and add a constant, again and again; color by how long it takes to escape.

param real: f32 = -0.772 in -1.5..1.5;
param imaginary: f32 = 0.124 in -1.5..1.5;
param zoom: f32 = 1.0 in 0.2..6.0;
param iterations: i32 = 220 in 16..600;
param glow: vec3 = vec3(0.62, 0.74, 1.0);

fn pixel(p: vec2) -> vec3 {
    // The pointer nudges the constant; tiny changes reshape the whole set.
    let c = vec2(real, imaginary) + mouse * 0.06;
    var z = p * (1.35 / zoom);
    var n = 0;
    var nearest = 1000.0;                 // closest the orbit comes to the origin
    while n < iterations && dot(z, z) < 256.0 {
        z = vec2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;
        nearest = min(nearest, dot(z, z));
        n += 1;
    }
    if n == iterations {
        // Never escaped: inside the set. Shade by how close the orbit came to zero.
        vec3(0.020, 0.027, 0.075) + glow * (0.10 * sqrt(nearest))
    } else {
        // Escaped after n steps. The fractional part smooths the bands away.
        let smooth = f32(n) + 1.0 - log2(0.5 * log(dot(z, z)));
        let t = sqrt(smooth / f32(iterations));
        let ember = palette(t * 2.2 + 0.58, vec3(0.5), vec3(0.5), vec3(1.0, 1.0, 0.9),
                            vec3(0.62, 0.52, 0.36));
        let edge = exp(-3.2 * t);
        mix(vec3(0.03, 0.045, 0.12) + ember * (0.9 * (1.0 - edge)), vec3(1.0), 0.9 * edge * edge)
            * (0.35 + 0.65 * smoothstep(0.0, 0.25, t))
    }
}
