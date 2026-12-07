// title: Contours
// about: A slow field of noise, folded through itself and drawn as the lines of a map.

param scale: f32 = 1.25 in 0.4..4.0;
param warp: f32 = 1.6 in 0.0..3.0;
param lines: f32 = 26.0 in 4.0..70.0;
param speed: f32 = 0.05 in 0.0..0.5;
param ink: vec3 = vec3(0.74, 0.81, 1.0);

// Three octaves of noise: smooth enough that its contours are clean curves.
fn hills(p: vec2) -> f32 {
    0.57 * noise(p) + 0.29 * noise(p * 2.03 + vec2(13.7, 4.1)) + 0.14 * noise(p * 4.1 + vec2(2.9, 31.3))
}

fn height(p: vec2) -> f32 {
    let drift = vec2(time * speed, time * speed * 0.6);
    // Bend the map with the field itself: this is what makes it look like flow.
    let a = vec2(hills(p + drift), hills(p + vec2(5.2, 1.3) - drift));
    let b = vec2(hills(p + warp * a + vec2(1.7, 9.2)), hills(p + warp * a + vec2(8.3, 2.8)));
    hills(p + warp * b)
}

fn pixel(p: vec2) -> vec3 {
    let q = p * scale + mouse * 0.4;
    let h = height(q);
    // How fast the height changes here, measured with two more samples. It
    // sets how wide a line has to be drawn to look equally thin everywhere.
    let e = 0.003;
    let slope = length(vec2(height(q + vec2(e, 0.0)) - h, height(q + vec2(0.0, e)) - h)) / e;
    let pixel_size = 2.0 * scale / resolution.y;
    let level = h * lines;
    // Distance to the nearest contour, converted from height to pixels.
    let away = abs(fract(level + 0.5) - 0.5) / (lines * slope * pixel_size + 0.0001);
    // Every fifth line is heavier, as on a map.
    let index = floor(level + 0.5);
    let major = step(0.5, 1.0 - abs(mod(index, 5.0)));
    let stroke = 1.0 - smoothstep(0.35 + 0.75 * major, 1.25 + 0.75 * major, away);
    let relief = smoothstep(0.25, 0.75, h);
    let ground = mix(vec3(0.022, 0.030, 0.085), vec3(0.070, 0.095, 0.230), relief);
    ground + ink * stroke * (0.22 + 0.55 * major) * (0.35 + 0.65 * relief)
}
