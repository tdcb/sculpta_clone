//! CPU orthographic rasterizer: 4x4 supersampled, Lambert two-sun shading, ACES tone map, mask (holdout) pass.
use glam::Vec3;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

pub const SS: usize = 4;
const BAND: usize = 16; // pixel rows per work unit
/// Pixel reconstruction filter: Blackman-Harris, total width 3 px (Blender's default film filter, radius 1.5 px).
const FILTER_WIDTH: f32 = 3.0;
const HALO: usize = 2; // extra pixel rows rendered above/below a band for the filter
const HALO_SS: f32 = (HALO * SS) as f32;

fn blackman_harris(d: f32) -> f32 {
    if d.abs() >= FILTER_WIDTH * 0.5 {
        return 0.0;
    }
    let x = 2.0 * std::f32::consts::PI * (d / FILTER_WIDTH + 0.5);
    0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos() - 0.01168 * (3.0 * x).cos()
}

pub struct Texture {
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<[f32; 4]>, // linear rgb, alpha as stored
    pub wrap: [u32; 2],
}

fn wrap(i: i64, n: usize, mode: u32) -> usize {
    let n = n as i64;
    (match mode {
        33071 => i.clamp(0, n - 1),
        33648 => {
            let m = i.rem_euclid(2 * n);
            if m < n {
                m
            } else {
                2 * n - 1 - m
            }
        }
        _ => i.rem_euclid(n),
    }) as usize
}

impl Texture {
    fn sample(&self, u: f32, v: f32) -> [f32; 4] {
        // a non-finite coordinate (NaN, or a huge UV overflowing the product) reads texel 0
        let fin = |x: f32| if x.is_finite() { x } else { 0.0 };
        let x = fin(u * self.w as f32 - 0.5);
        let y = fin(v * self.h as f32 - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        // the saturating cast of a finite coordinate is the texel the sampler always read; the neighbour must not overflow it
        let (x0, y0) = (x0 as i64, y0 as i64);
        let t = |dx: i64, dy: i64| {
            self.rgba[wrap(y0.saturating_add(dy), self.h, self.wrap[1]) * self.w
                + wrap(x0.saturating_add(dx), self.w, self.wrap[0])]
        };
        let (a, b, c, d) = (t(0, 0), t(1, 0), t(0, 1), t(1, 1));
        let mut o = [0.0; 4];
        for k in 0..4 {
            o[k] =
                (a[k] * (1.0 - fx) + b[k] * fx) * (1.0 - fy) + (c[k] * (1.0 - fx) + d[k] * fx) * fy;
        }
        o
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum AlphaMode {
    Opaque,
    Mask(f32),
    Blend,
}

#[derive(Clone)]
pub struct Material {
    pub base: [f32; 4], // linear
    pub tex: Option<Arc<Texture>>,
    pub emissive: [f32; 3],
    pub alpha: AlphaMode,
    pub double_sided: bool,
}

impl Material {
    pub fn plain(rgb: [f32; 3]) -> Self {
        Material {
            base: [rgb[0], rgb[1], rgb[2], 1.0],
            tex: None,
            emissive: [0.0; 3],
            alpha: AlphaMode::Opaque,
            double_sided: false,
        }
    }
}

/// One glTF primitive, already in world space.
pub struct Prim {
    pub pos: Vec<Vec3>,
    pub nrm: Vec<Vec3>,
    pub uv: Vec<[f32; 2]>,  // empty when the material has no texture
    pub col: Vec<[f32; 4]>, // empty when no COLOR_0
    pub idx: Vec<u32>,
    pub mat: Material,
    pub mask: bool, // belongs to the masked item (else holdout)
    pub flip: bool, // node transform mirrors: winding is reversed
}

pub struct Camera {
    pub right: Vec3,
    pub up: Vec3,
    pub fwd: Vec3,        // direction the camera looks along
    pub center: Vec3,     // world point at the image centre
    pub span: (f32, f32), // visible width, height in world units
    pub size: (usize, usize),
}

pub struct Lights {
    pub suns: Vec<(Vec3, f32)>, // unit direction TO the light, strength
    pub ambient: f32,
    pub exposure: f32, // linear gain before the tone map
}

pub struct Out {
    pub color: Vec<u8>, // RGBA, straight alpha, w*h*4
    pub mask: Vec<u8>,  // alpha only, w*h
}

type BandOut = (usize, Vec<u8>, Vec<u8>);

struct Tri {
    prim: u32,
    tri: u32,
    back: bool,
}

pub fn aces(c: [f32; 3]) -> [f32; 3] {
    let c = Vec3::from(c);
    let m_in = glam::Mat3::from_cols(
        Vec3::new(0.59719, 0.07600, 0.02840),
        Vec3::new(0.35458, 0.90834, 0.13383),
        Vec3::new(0.04823, 0.01566, 0.83777),
    );
    let m_out = glam::Mat3::from_cols(
        Vec3::new(1.60475, -0.10208, -0.00327),
        Vec3::new(-0.53108, 1.10813, -0.07276),
        Vec3::new(-0.07367, -0.00605, 1.07602),
    );
    let v = m_in * c;
    let f = (v * (v + Vec3::splat(0.0245786)) - Vec3::splat(0.000090537))
        / (v * (v * 0.983729 + Vec3::splat(0.432951)) + Vec3::splat(0.238081));
    (m_out * f).clamp(Vec3::ZERO, Vec3::ONE).to_array()
}

fn srgb(x: f32) -> f32 {
    if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Visit every sample of a triangle (SS-pixel coordinates, z = depth) inside rows [sy0, sy1).
fn tri_samples(
    p: [[f32; 3]; 3],
    sy0: usize,
    sy1: usize,
    ws: usize,
    mut f: impl FnMut(usize, f32, [f32; 3]),
) {
    let area =
        (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
    if !area.is_finite() || area == 0.0 {
        return;
    }
    let ord = if area > 0.0 { [0, 1, 2] } else { [0, 2, 1] };
    let (a, b, c) = (p[ord[0]], p[ord[1]], p[ord[2]]);
    let area = area.abs();
    let minx = a[0].min(b[0]).min(c[0]);
    let maxx = a[0].max(b[0]).max(c[0]);
    let miny = a[1].min(b[1]).min(c[1]);
    let maxy = a[1].max(b[1]).max(c[1]);
    let x0 = (minx - 0.5).ceil().max(0.0) as usize;
    let x1 = (((maxx - 0.5).floor().min(ws as f32 - 1.0)) as i64).min(ws as i64 - 1);
    let y0 = ((miny - 0.5).ceil().max(sy0 as f32)) as usize;
    let y1 = (((maxy - 0.5).floor().min(sy1 as f32 - 1.0)) as i64).min(sy1 as i64 - 1);
    if x1 < x0 as i64 || y1 < y0 as i64 {
        return;
    }
    // endpoints in canonical order, so a shared edge evaluates to exactly +e / -e in its two triangles
    let edge = |p: [f32; 3], q: [f32; 3], x: f32, y: f32| {
        let (p, q, sign) = if (p[0], p[1]) <= (q[0], q[1]) {
            (p, q, 1.0)
        } else {
            (q, p, -1.0)
        };
        sign * ((q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]))
    };
    // shared edges belong to exactly one triangle: direction (dx,dy) vs its reverse
    let bias = |p: [f32; 3], q: [f32; 3]| {
        let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
        dy > 0.0 || (dy == 0.0 && dx < 0.0)
    };
    let (ba, bb, bc) = (bias(b, c), bias(c, a), bias(a, b));
    let inside = |e: f32, b: bool| e > 0.0 || (e == 0.0 && b);
    for y in y0..=(y1 as usize) {
        let py = y as f32 + 0.5;
        for x in x0..=(x1 as usize) {
            let px = x as f32 + 0.5;
            let (ea, eb, ec) = (edge(b, c, px, py), edge(c, a, px, py), edge(a, b, px, py));
            if inside(ea, ba) && inside(eb, bb) && inside(ec, bc) {
                let (la, lb, lc) = (ea / area, eb / area, ec / area);
                let mut bary = [0.0; 3];
                bary[ord[0]] = la;
                bary[ord[1]] = lb;
                bary[ord[2]] = lc;
                let z = la * a[2] + lb * b[2] + lc * c[2];
                f((y - sy0) * ws + x, z, bary);
            }
        }
    }
}

/// Linear premultiplied-friendly shading of one sample: (rgb, alpha).
fn shade(pr: &Prim, t: [u32; 3], w: [f32; 3], back: bool, lights: &Lights) -> ([f32; 3], f32) {
    let m = &pr.mat;
    let mut n = Vec3::ZERO;
    for k in 0..3 {
        n += pr.nrm[t[k] as usize] * w[k];
    }
    let mut n = n.normalize_or_zero();
    if back {
        n = -n;
    }
    let mut base = m.base;
    if !pr.col.is_empty() {
        for k in 0..4 {
            base[k] *= pr.col[t[0] as usize][k] * w[0]
                + pr.col[t[1] as usize][k] * w[1]
                + pr.col[t[2] as usize][k] * w[2];
        }
    }
    if let (Some(tex), false) = (&m.tex, pr.uv.is_empty()) {
        let mut uv = [0.0f32; 2];
        for k in 0..3 {
            uv[0] += pr.uv[t[k] as usize][0] * w[k];
            uv[1] += pr.uv[t[k] as usize][1] * w[k];
        }
        let s = tex.sample(uv[0], uv[1]);
        for k in 0..4 {
            base[k] *= s[k];
        }
    }
    let mut irr = lights.ambient;
    for (d, s) in &lights.suns {
        irr += s * n.dot(*d).max(0.0);
    }
    let rgb = [
        base[0] * irr + m.emissive[0],
        base[1] * irr + m.emissive[1],
        base[2] * irr + m.emissive[2],
    ];
    (rgb, base[3])
}

pub fn render(prims: &[Prim], cam: &Camera, lights: &Lights, want_mask: bool) -> Out {
    let (w, h) = cam.size;
    let (ws, hs) = (w * SS, h * SS);
    let nbands = h.div_ceil(BAND);
    // project every vertex to SS pixel coordinates + depth
    let scr: Vec<Vec<[f32; 3]>> = prims
        .iter()
        .map(|p| {
            p.pos
                .iter()
                .map(|&q| {
                    let d = q - cam.center;
                    [
                        (d.dot(cam.right) / cam.span.0 + 0.5) * ws as f32,
                        (0.5 - d.dot(cam.up) / cam.span.1) * hs as f32,
                        d.dot(cam.fwd),
                    ]
                })
                .collect()
        })
        .collect();
    // cull + bin triangles by band
    let mut opaque: Vec<Vec<Tri>> = (0..nbands).map(|_| Vec::new()).collect();
    let mut blend_all: Vec<(f32, Tri, f32, f32)> = Vec::new();
    for (pi, p) in prims.iter().enumerate() {
        for (ti, t) in p.idx.chunks_exact(3).enumerate() {
            let (a, b, c) = (
                p.pos[t[0] as usize],
                p.pos[t[1] as usize],
                p.pos[t[2] as usize],
            );
            let front = ((b - a).cross(c - a).dot(cam.fwd) < 0.0) != p.flip;
            if !front && !p.mat.double_sided {
                continue;
            }
            let s = [
                scr[pi][t[0] as usize],
                scr[pi][t[1] as usize],
                scr[pi][t[2] as usize],
            ];
            let miny = s[0][1].min(s[1][1]).min(s[2][1]);
            let maxy = s[0][1].max(s[1][1]).max(s[2][1]);
            if !(miny.is_finite() && maxy.is_finite()) {
                continue;
            }
            let tri = Tri {
                prim: pi as u32,
                tri: ti as u32,
                back: !front,
            };
            if p.mat.alpha == AlphaMode::Blend {
                blend_all.push(((s[0][2] + s[1][2] + s[2][2]) / 3.0, tri, miny, maxy));
            } else {
                for band in band_range(miny, maxy, nbands) {
                    opaque[band].push(Tri {
                        prim: pi as u32,
                        tri: ti as u32,
                        back: !front,
                    });
                }
            }
        }
    }
    blend_all.sort_by(|a, b| b.0.total_cmp(&a.0)); // far to near
    let mut blend: Vec<Vec<Tri>> = (0..nbands).map(|_| Vec::new()).collect();
    for (_, t, miny, maxy) in blend_all {
        for band in band_range(miny, maxy, nbands) {
            blend[band].push(Tri {
                prim: t.prim,
                tri: t.tri,
                back: t.back,
            });
        }
    }

    let next = AtomicUsize::new(0);
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(nbands);
    // no locks: each worker returns its own bands (a panic in one re-panics here, never a hang)
    let results: Vec<BandOut> = std::thread::scope(|sc| {
        let workers: Vec<_> = (0..nthreads)
            .map(|_| {
                sc.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let b = next.fetch_add(1, Ordering::Relaxed);
                        if b >= nbands {
                            break mine;
                        }
                        let r = do_band(
                            b, prims, &scr, &opaque[b], &blend[b], cam, lights, want_mask,
                        );
                        mine.push((b, r.0, r.1));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("raster worker panicked"))
            .collect()
    });
    let mut out = Out {
        color: vec![0; w * h * 4],
        mask: vec![0; w * h],
    };
    for (b, c, m) in results {
        let y0 = b * BAND;
        out.color[y0 * w * 4..y0 * w * 4 + c.len()].copy_from_slice(&c);
        out.mask[y0 * w..y0 * w + m.len()].copy_from_slice(&m);
    }
    out
}

fn band_range(miny: f32, maxy: f32, nbands: usize) -> std::ops::Range<usize> {
    let per = (BAND * SS) as f32;
    let lo = ((miny - HALO_SS) / per).floor().max(0.0) as usize;
    let hi = ((maxy + HALO_SS) / per).floor().max(-1.0);
    if hi < 0.0 || lo >= nbands {
        return 0..0;
    }
    lo..(hi as usize).min(nbands - 1) + 1
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the reference function it ports"
)]
fn do_band(
    b: usize,
    prims: &[Prim],
    scr: &[Vec<[f32; 3]>],
    opaque: &[Tri],
    blend: &[Tri],
    cam: &Camera,
    lights: &Lights,
    want_mask: bool,
) -> (Vec<u8>, Vec<u8>) {
    let (w, h) = cam.size;
    let ws = w * SS;
    let y0 = b * BAND;
    let y1 = (y0 + BAND).min(h);
    let (sy0, sy1) = (y0.saturating_sub(HALO) * SS, (y1 + HALO).min(h) * SS);
    let n = ws * (sy1 - sy0);
    let mut depth = vec![f32::INFINITY; n];
    let mut col = vec![[0.0f32; 4]; n]; // premultiplied rgb + alpha
    let mut mask = vec![0.0f32; n];
    let verts = |t: &Tri| {
        let p = &prims[t.prim as usize];
        let i = t.tri as usize * 3;
        let v = [p.idx[i], p.idx[i + 1], p.idx[i + 2]];
        (
            p,
            v,
            [
                scr[t.prim as usize][v[0] as usize],
                scr[t.prim as usize][v[1] as usize],
                scr[t.prim as usize][v[2] as usize],
            ],
        )
    };
    for t in opaque {
        let (p, v, s) = verts(t);
        let cutoff = if let AlphaMode::Mask(c) = p.mat.alpha {
            Some(c)
        } else {
            None
        };
        tri_samples(s, sy0, sy1, ws, |i, z, bw| {
            if z >= depth[i] {
                return;
            }
            let (rgb, a) = shade(p, v, bw, t.back, lights);
            if cutoff.is_some_and(|c| a < c) {
                return;
            }
            depth[i] = z;
            col[i] = [rgb[0], rgb[1], rgb[2], 1.0];
            mask[i] = if p.mask { 1.0 } else { 0.0 };
        });
    }
    for t in blend {
        let (p, v, s) = verts(t);
        tri_samples(s, sy0, sy1, ws, |i, z, bw| {
            if z >= depth[i] {
                return;
            }
            let (rgb, a) = shade(p, v, bw, t.back, lights);
            let a = a.clamp(0.0, 1.0);
            let c = &mut col[i];
            *c = [
                rgb[0] * a + c[0] * (1.0 - a),
                rgb[1] * a + c[1] * (1.0 - a),
                rgb[2] * a + c[2] * (1.0 - a),
                a + c[3] * (1.0 - a),
            ];
            mask[i] = if p.mask { a } else { 0.0 } + mask[i] * (1.0 - a);
        });
    }
    let mut oc = vec![0u8; (y1 - y0) * w * 4];
    let mut om = vec![0u8; (y1 - y0) * w];
    // filter taps: sample offset t (in SS samples, relative to the pixel's first sample) -> weight
    let taps: Vec<(i64, f32)> = (-(HALO as i64) * SS as i64..(HALO as i64 + 1) * SS as i64)
        .map(|t| (t, blackman_harris((t as f32 + 0.5) / SS as f32 - 0.5)))
        .filter(|&(_, wt)| wt > 0.0)
        .collect();
    for py in 0..(y1 - y0) {
        for px in 0..w {
            let (mut s, mut m, mut wsum) = ([0.0f32; 4], 0.0f32, 0.0f32);
            for &(ty, wy) in &taps {
                let sy = ((y0 + py) * SS) as i64 + ty;
                if sy < sy0 as i64 || sy >= sy1 as i64 {
                    continue;
                }
                let row = (sy as usize - sy0) * ws;
                for &(tx, wx) in &taps {
                    let sx = (px * SS) as i64 + tx;
                    if sx < 0 || sx >= ws as i64 {
                        continue;
                    }
                    let (i, wt) = (row + sx as usize, wx * wy);
                    for k in 0..4 {
                        s[k] += col[i][k] * wt;
                    }
                    m += mask[i] * wt;
                    wsum += wt;
                }
            }
            let inv = 1.0 / wsum;
            let a = s[3] * inv;
            if a > 0.0 {
                let lin = [
                    s[0] / s[3] * lights.exposure,
                    s[1] / s[3] * lights.exposure,
                    s[2] / s[3] * lights.exposure,
                ];
                let t = aces(lin);
                let o = (py * w + px) * 4;
                for k in 0..3 {
                    oc[o + k] = (srgb(t[k]) * 255.0 + 0.5) as u8;
                }
                oc[o + 3] = (a.min(1.0) * 255.0 + 0.5) as u8;
            }
            if want_mask {
                om[py * w + px] = ((m * inv).min(1.0) * 255.0 + 0.5) as u8;
            }
        }
    }
    (oc, om)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_survives_huge_and_nan_uvs() {
        for mode in [10497, 33071, 33648] {
            let t = Texture {
                w: 2,
                h: 2,
                rgba: vec![[1.0; 4]; 4],
                wrap: [mode, mode],
            };
            for u in [f32::NAN, f32::INFINITY, 3.0e38, -3.0e38, 1e30, 0.25] {
                assert_eq!(t.sample(u, u), [1.0; 4]);
            }
        }
    }

    #[test]
    fn finite_uv_keeps_the_saturated_texel() {
        // 3 texels wide: u = -2^64 saturates to i64::MIN, whose REPEAT texel is column 1 (the sampler always read it)
        let t = Texture {
            w: 3,
            h: 1,
            rgba: (0..3).map(|i| [i as f32; 4]).collect(),
            wrap: [10497, 10497],
        };
        assert_eq!(t.sample(-1.8446744e19, 0.5), [1.0; 4]);
        t.sample(1.8446744e19, 0.5); // the neighbour of i64::MAX must not overflow
    }
}
