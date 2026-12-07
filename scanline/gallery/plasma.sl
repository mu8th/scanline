// title: Plasma
// about: Four sine waves added together. Cheap enough to run at full resolution on one core.

param speed: f32 = 0.6 in 0.0..3.0;
param density: f32 = 4.0 in 1.0..12.0;
param low: vec3 = vec3(0.040, 0.055, 0.160);
param high: vec3 = vec3(0.780, 0.830, 1.000);

fn pixel(p: vec2) -> vec3 {
    let t = time * speed;
    let q = p * density + mouse * 1.5;
    let a = sin(q.x + t);
    let b = sin(q.y * 1.3 - t * 0.7);
    let c = sin((q.x + q.y) * 0.7 + t * 1.3);
    let d = sin(length(q - vec2(sin(t * 0.4), cos(t * 0.3)) * 3.0) * 1.6 - t);
    let v = 0.25 * (a + b + c + d);            // -1..1
    // Draw the waves as bright ridges where the sum crosses zero.
    let ridge = 1.0 - smoothstep(0.0, 0.14, abs(v));
    let body = 0.5 + 0.5 * sin(v * 6.2831853);
    mix(low, high, 0.10 * body + 0.9 * ridge * ridge)
}
