//! Deterministic pure-Rust 3D procedural noise primitives (Perlin gradient, FBM,
//! ridged multifractal, Worley/Voronoi cellular, anisotropic brushed grain, and scratches).
//!
//! Evaluating procedural materials in 3D object space completely eliminates UV seam
//! discontinuities across chart boundaries.

#[inline]
fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let mut h = (x as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((y as u32).wrapping_mul(668_265_263))
        .wrapping_add((z as u32).wrapping_mul(2_147_483_647))
        .wrapping_add(seed.wrapping_mul(1_597_334_677));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

#[inline]
fn hash3_f32(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    (hash3(x, y, z, seed) & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn grad3(hash: u32, x: f32, y: f32, z: f32) -> f32 {
    match hash & 15 {
        0 => x + y,
        1 => -x + y,
        2 => x - y,
        3 => -x - y,
        4 => x + z,
        5 => -x + z,
        6 => x - z,
        7 => -x - z,
        8 => y + z,
        9 => -y + z,
        10 => y - z,
        11 => -y - z,
        12 => x + y,
        13 => -x + y,
        14 => -y + z,
        _ => -y - z,
    }
}

/// Smooth 3D Perlin gradient noise returning values approximately in `[-1.0, 1.0]`.
pub fn perlin3(p: [f32; 3], seed: u32) -> f32 {
    let xi = p[0].floor() as i32;
    let yi = p[1].floor() as i32;
    let zi = p[2].floor() as i32;
    let xf = p[0] - xi as f32;
    let yf = p[1] - yi as f32;
    let zf = p[2] - zi as f32;

    let u = fade(xf);
    let v = fade(yf);
    let w = fade(zf);

    let g000 = grad3(hash3(xi, yi, zi, seed), xf, yf, zf);
    let g100 = grad3(hash3(xi + 1, yi, zi, seed), xf - 1.0, yf, zf);
    let g010 = grad3(hash3(xi, yi + 1, zi, seed), xf, yf - 1.0, zf);
    let g110 = grad3(hash3(xi + 1, yi + 1, zi, seed), xf - 1.0, yf - 1.0, zf);
    let g001 = grad3(hash3(xi, yi, zi + 1, seed), xf, yf, zf - 1.0);
    let g101 = grad3(hash3(xi + 1, yi, zi + 1, seed), xf - 1.0, yf, zf - 1.0);
    let g011 = grad3(hash3(xi, yi + 1, zi + 1, seed), xf, yf - 1.0, zf - 1.0);
    let g111 = grad3(hash3(xi + 1, yi + 1, zi + 1, seed), xf - 1.0, yf - 1.0, zf - 1.0);

    let x00 = lerp(g000, g100, u);
    let x10 = lerp(g010, g110, u);
    let x01 = lerp(g001, g101, u);
    let x11 = lerp(g011, g111, u);
    let y0 = lerp(x00, x10, v);
    let y1 = lerp(x01, x11, v);
    lerp(y0, y1, w)
}

/// 3D Perlin noise remapped to `[0.0, 1.0]`.
#[inline]
pub fn perlin3_01(p: [f32; 3], seed: u32) -> f32 {
    (perlin3(p, seed) * 0.5 + 0.5).clamp(0.0, 1.0)
}

/// Multi-octave 3D Fractional Brownian Motion normalized to `[0.0, 1.0]`.
pub fn fbm3(p: [f32; 3], octaves: u32, lacunarity: f32, gain: f32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut freq = 1.0f32;
    for oct in 0..octaves.max(1) {
        let q = [p[0] * freq, p[1] * freq, p[2] * freq];
        sum += amp * perlin3_01(q, seed.wrapping_add(oct.wrapping_mul(1013)));
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// Ridged multifractal 3D noise in `[0.0, 1.0]` — sharp organic ridges ideal for rust crust,
/// chipped paint borders, and rock cracks.
pub fn ridged3(p: [f32; 3], octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut norm = 0.0f32;
    let mut freq = 1.0f32;
    for oct in 0..octaves.max(1) {
        let q = [p[0] * freq, p[1] * freq, p[2] * freq];
        let n = 1.0 - perlin3(q, seed.wrapping_add(oct.wrapping_mul(1933))).abs();
        sum += amp * (n * n);
        norm += amp;
        freq *= 2.05;
        amp *= 0.5;
    }
    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Domain-warped 3D FBM in `[0.0, 1.0]` for organic rust blooms, patina, and weathered streaks.
pub fn warped_fbm3(p: [f32; 3], octaves: u32, warp_strength: f32, seed: u32) -> f32 {
    let wx = perlin3(p, seed.wrapping_add(31));
    let wy = perlin3([p[0] + 5.2, p[1] + 1.3, p[2] - 2.7], seed.wrapping_add(67));
    let wz = perlin3([p[0] - 3.1, p[1] + 4.8, p[2] + 7.4], seed.wrapping_add(113));
    let wp = [
        p[0] + wx * warp_strength,
        p[1] + wy * warp_strength,
        p[2] + wz * warp_strength,
    ];
    fbm3(wp, octaves, 2.04, 0.52, seed.wrapping_add(211))
}

/// 3D Worley / Voronoi cellular noise returning `(f1, f2_minus_f1)` in approximately `[0.0, 1.0]`.
/// `f1` produces pitted corrosion / hammered dimples; `f2_minus_f1` highlights cell cracks.
pub fn worley3(p: [f32; 3], seed: u32) -> (f32, f32) {
    let xi = p[0].floor() as i32;
    let yi = p[1].floor() as i32;
    let zi = p[2].floor() as i32;
    let mut f1 = 1e9f32;
    let mut f2 = 1e9f32;

    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let cx = xi + dx;
                let cy = yi + dy;
                let cz = zi + dz;
                let px = cx as f32 + hash3_f32(cx, cy, cz, seed);
                let py = cy as f32 + hash3_f32(cx, cy, cz, seed.wrapping_add(7919));
                let pz = cz as f32 + hash3_f32(cx, cy, cz, seed.wrapping_add(15485));
                let rx = px - p[0];
                let ry = py - p[1];
                let rz = pz - p[2];
                let d2 = rx * rx + ry * ry + rz * rz;
                if d2 < f1 {
                    f2 = f1;
                    f1 = d2;
                } else if d2 < f2 {
                    f2 = d2;
                }
            }
        }
    }
    let d1 = f1.sqrt().clamp(0.0, 1.5);
    let d2 = f2.sqrt().clamp(0.0, 1.5);
    (d1.clamp(0.0, 1.0), (d2 - d1).clamp(0.0, 1.0))
}

/// Anisotropic brushed-grain noise stretched along `stretch` (smaller component = longer streaks).
#[inline]
pub fn brushed3(p: [f32; 3], stretch: [f32; 3], seed: u32) -> f32 {
    let q = [p[0] * stretch[0], p[1] * stretch[1], p[2] * stretch[2]];
    fbm3(q, 3, 2.2, 0.55, seed)
}

/// Sparse crisp micro-scratches in `[0.0, 1.0]` combining two angled anisotropic ridge layers.
pub fn scratches3(p: [f32; 3], scale: f32, seed: u32) -> f32 {
    let q1 = [
        (p[0] * 0.866 - p[1] * 0.5) * scale * 0.18,
        (p[0] * 0.5 + p[1] * 0.866) * scale * 3.8,
        p[2] * scale * 2.4,
    ];
    let q2 = [
        (p[0] * 0.707 + p[2] * 0.707) * scale * 3.6,
        p[1] * scale * 2.2,
        (-p[0] * 0.707 + p[2] * 0.707) * scale * 0.22,
    ];
    let s1 = (1.0 - perlin3(q1, seed.wrapping_add(409)).abs()).powf(10.0);
    let s2 = (1.0 - perlin3(q2, seed.wrapping_add(823)).abs()).powf(10.0);
    let mask = smoothstep(0.45, 0.72, fbm3([p[0] * scale * 0.35, p[1] * scale * 0.35, p[2] * scale * 0.35], 2, 2.0, 0.5, seed.wrapping_add(997)));
    (s1.max(s2) * mask).clamp(0.0, 1.0)
}

/// Smooth Hermite interpolation in `[0.0, 1.0]`.
#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-8 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
