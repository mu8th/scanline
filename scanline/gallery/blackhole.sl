// title: Black hole
// about: Every pixel follows one ray of light as gravity bends it around a black hole.

param distance: f32 = 16.0 in 7.0..30.0;
param tilt: f32 = 0.085 in -0.6..0.6;
param spin: f32 = 0.35 in 0.0..2.0;
param heat: f32 = 1.0 in 0.2..3.0;
param tint: vec3 = vec3(0.55, 0.70, 1.0);
param sky: vec3 = vec3(0.012, 0.016, 0.040);
param center_x: f32 = 0.0 in -1.5..1.5;
param center_y: f32 = 0.0 in -1.0..1.0;

// Lengths are in units of the hole's radius: the horizon is at 1, light can
// orbit at 1.5, and matter cannot hold a stable orbit inside 3.
const INNER: f32 = 2.6;
const OUTER: f32 = 10.5;

// Noise that repeats around the ring, so the disk has no seam.
fn ring(angle: f32, radius: f32) -> f32 {
    let x = angle * 5.092958;           // 32 cells around the circle
    let cell = floor(vec2(x, radius));
    let f = vec2(x, radius) - cell;
    let u = f * f * (3.0 - 2.0 * f);
    let i = i32(cell.x);
    let j = i32(cell.y);
    let a = f32(hash(i & 31, j) & 0xffff) / 65535.0;
    let b = f32(hash((i + 1) & 31, j) & 0xffff) / 65535.0;
    let c = f32(hash(i & 31, j + 1) & 0xffff) / 65535.0;
    let d = f32(hash((i + 1) & 31, j + 1) & 0xffff) / 65535.0;
    mix(mix(a, b, u.x), mix(c, d, u.x), u.y)
}

// The glowing disk where a ray crosses it: color and brightness.
fn disk(hit: vec3, toward: vec3) -> vec3 {
    let r = length(hit.xz);
    let angle = atan2(hit.z, hit.x);
    // Inner orbits are faster, which shears the gas into fine streaks.
    let turn = angle + time * spin * 6.0 / (r * sqrt(r));
    let fine = 0.45 * ring(turn, r * 6.0) + 0.35 * ring(turn * 2.0, r * 17.0)
             + 0.20 * ring(turn * 3.0, r * 41.0);
    let clumps = 0.35 + 0.65 * ring(turn * 0.5 + 1.7, r * 0.9);
    let lines = fine * fine * fine * clumps;
    // Gas on the side turning toward us is brighter and bluer (Doppler
    // beaming); light climbing out from near the hole is dimmer and redder.
    let speed = sqrt(0.5 / r);
    let orbit = vec3(-hit.z, 0.0, hit.x) / r;
    let shift = sqrt(1.0 - 1.5 / r) / (1.0 - speed * dot(orbit, toward));
    let edge = smoothstep(INNER, INNER + 0.3, r) * smoothstep(OUTER, OUTER * 0.5, r);
    let fall = INNER / r;
    let power = heat * edge * (0.05 + 3.4 * lines) * fall * fall * shift * shift * shift * shift;
    // Hottest, and whitest, at the inner edge; the tint takes over further out.
    let hot = saturate(1.3 * fall * fall * shift - 0.15);
    let cool = mix(tint * vec3(0.55, 0.75, 1.0), tint, saturate(fall * 2.0));
    let base = mix(cool, vec3(1.0, 0.96, 0.92), hot);
    mix(vec3(1.0, 0.50, 0.26), base, saturate(shift * 1.5 - 0.35)) * (power * 6.0)
}

// Stars: one in a few cells of a grid wrapped around the viewer.
fn stars(d: vec3) -> vec3 {
    let p = d * 80.0;
    let cell = floor(p);
    let h = hash(i32(cell.x), i32(cell.y), i32(cell.z));
    let pick = f32(h & 0xffff) / 65535.0;
    let where = vec3(f32((h >> 4) & 255), f32((h >> 12) & 255), f32((h >> 20) & 255)) / 255.0;
    let dist = length(p - cell - (0.25 + 0.5 * where));
    let size = 0.05 + 0.11 * f32((h >> 8) & 15) / 15.0;
    let bright = pick * 18.0;
    let star = if pick < 0.07 { smoothstep(size, 0.0, dist) * (0.15 + bright * bright * 2.2) } else { 0.0 };
    let color = mix(vec3(0.70, 0.80, 1.0), vec3(1.0, 0.86, 0.72), f32((h >> 16) & 7) / 7.0 * 0.6);
    // A faint band of unresolved stars, like the Milky Way, well off to one side.
    let across = d.y * 0.8 + d.x * 0.6 + 0.35;
    let band = fbm(d.xz * 5.0 + d.y * 3.0);
    let milky = band * band * band / (1.0 + 40.0 * across * across);
    color * star + vec3(0.20, 0.28, 0.62) * milky * 0.24
}

fn pixel(p: vec2) -> vec3 {
    // A camera circling the hole, looking at it.
    let yaw = mouse.x * 0.7;
    let pitch = tilt + mouse.y * 0.35;
    let eye = vec3(sin(yaw) * cos(pitch), sin(pitch), -cos(yaw) * cos(pitch)) * distance;
    let forward = normalize(-eye);
    let right = normalize(cross(vec3(0.0, 1.0, 0.0), forward));
    let up = cross(forward, right);
    let q = p - vec2(center_x, center_y);

    var pos = eye;
    var dir = normalize(forward * 1.7 + right * q.x + up * q.y);
    // Angular momentum, which the ray keeps: it sets how hard gravity bends it.
    let h = cross(pos, dir);
    let h2 = dot(h, h);

    var light = vec3(0.0);
    var haze = 0.0;
    var open = 1.0;          // how much of what lies behind still shows through
    for i in 0..200 {
        let r2 = dot(pos, pos);
        if r2 < 1.0 { open = 0.0; break; }      // through the horizon: no light returns
        if r2 > 1600.0 { break; }                // far away again: the bending is over
        let r = sqrt(r2);
        let dt = 0.02 + 0.08 * (r - 1.0);
        dir = dir - pos * (1.5 * h2 * dt / (r2 * r2 * r));
        let next = pos + dir * dt;
        // Thin hot gas just above and below the inner disk scatters a little light.
        let thick = 1.0 + 9.0 * pos.y * pos.y;
        haze += open * dt * smoothstep(INNER - 0.5, INNER + 0.6, r) * smoothstep(7.5, 3.5, r)
              / (thick * thick * r2);
        if pos.y * next.y < 0.0 {                // crossed the plane of the disk
            let hit = pos + (next - pos) * (pos.y / (pos.y - next.y));
            let rr = dot(hit.xz, hit.xz);
            if rr > INNER * INNER && rr < OUTER * OUTER {
                let c = disk(hit, -normalize(dir));
                light += open * c;
                open *= 1.0 - saturate(luminance(c) * 1.1);
            }
        }
        pos = next;
    }
    let lit = light + mix(tint, vec3(1.0), 0.35) * (haze * heat * 1.1) + open * stars(normalize(dir));
    let shown = sqrt(tonemap(lit));
    // The sky has a color; the hole itself is the absence of any.
    let ground = sky * open;
    ground + shown * (1.0 - ground)
}
