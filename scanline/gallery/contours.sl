// title: Contours
// about: A slow field of noise, folded through itself and drawn as lines of equal height.

param scale: f32 = 1.7 in 0.5..5.0;
param warp: f32 = 1.4 in 0.0..3.0;
param lines: f32 = 22.0 in 4.0..60.0;
param speed: f32 = 0.06 in 0.0..0.5;
param ink: vec3 = vec3(0.78, 0.83, 1.0);

fn field(p: vec2) -> f32 {
    let drift = vec2(time * speed, time * speed * 0.6);
    // Warp the domain with the field itself: this is what makes it look like flow.
    let a = vec2(fbm(p + drift), fbm(p + vec2(5.2, 1.3) - drift));
    let b = vec2(fbm(p + warp * a + vec2(1.7, 9.2)), fbm(p + warp * a + vec2(8.3, 2.8)));
    fbm(p + warp * b)
}

fn pixel(p: vec2) -> vec3 {
    let q = p * scale + mouse * 0.3;
    let h = field(q);
    // Distance, in line spacings, to the nearest contour of the height.
    let level = h * lines;
    let near = abs(fract(level) - 0.5);
    // How fast the height changes here sets how wide a line must be drawn
    // to look equally thin everywhere.
    let e = 0.004;
    let slope = length(vec2(field(q + vec2(e, 0.0)) - h, field(q + vec2(0.0, e)) - h)) / e;
    let width = lines * slope * 2.2 / resolution.y;
    let line = 1.0 - smoothstep(0.5 - width * 1.4, 0.5, near + 0.0) ;
    let stroke = smoothstep(0.5 - width * 1.6, 0.5 - width * 0.2, near);
    // Every fifth line is heavier, as on a map.
    let major = step(0.8, fract(floor(level + 0.5) * 0.2 + 0.1));
    let depth = smoothstep(0.25, 0.75, h);
    let ground = mix(vec3(0.030, 0.040, 0.110), vec3(0.075, 0.100, 0.240), depth);
    ground + ink * stroke * (0.16 + 0.5 * major) * (0.4 + 0.6 * depth) + vec3(line * 0.0)
}
