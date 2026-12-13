//! Ultra-fast (<3 ms), zero-dependency pure-Rust headless software 3D preview renderer.
//!
//! Renders a 2x2 multi-view studio contact sheet (Front / Right / Top / Isometric 3/4)
//! with Z-buffered hemisphere+key+rim shading, per-face PBR base colors, sharp feature-edge
//! overlays, and a zero-dependency pure-Rust PNG encoder (for VLM visual inspection without
//! needing a GPU, X11/Wayland, or Blender).

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::simd::F32x4;
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

mod blend;
mod camera;
pub use camera::{Camera, LEGACY_MAX_CAMERA_DIM, MAX_CAMERA_DIM, MAX_RENDER_PIXELS};
use camera::Frame;

const DEFAULT_BG_TOP: [u8; 3] = [246, 248, 252];
const DEFAULT_BG_BOTTOM: [u8; 3] = [234, 237, 244];

/// Coordinate space for the preview rasterizer's directional key and fill lights.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum LightRig {
    /// Lights follow the active camera basis (default for single-view studio previews).
    #[default]
    CameraRelative,
    /// Lights stay fixed in right-handed Z-up world coordinates; vectors point toward the lights.
    World { key_dir: [f64; 3], fill_dir: [f64; 3] },
}

/// Rendering options for explicit-camera RGB frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraRenderOptions {
    pub light_rig: LightRig,
    pub bg_top: [u8; 3],
    pub bg_bottom: [u8; 3],
    /// Optional fixed eye-space `(near, far)` depth window (`0 < near < far`) to prevent
    /// frame-to-frame depth normalization flicker during animation playback.
    pub depth_range: Option<(f64, f64)>,
    /// Supersampling factor (`1` = native, `2` = 2x2 box-filtered antialiasing).
    pub ssaa: usize,
    /// Maximum allowed output width or height before supersampling.
    pub max_dim: usize,
}

impl Default for CameraRenderOptions {
    fn default() -> Self {
        Self {
            light_rig: LightRig::CameraRelative,
            bg_top: DEFAULT_BG_TOP,
            bg_bottom: DEFAULT_BG_BOTTOM,
            depth_range: None,
            ssaa: 1,
            max_dim: MAX_CAMERA_DIM,
        }
    }
}

fn normalize_vec3_safe(v: [f64; 3]) -> Option<Vec3> {
    if !v.iter().all(|c| c.is_finite()) {
        return None;
    }
    let scale = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let s = Vec3::new(v[0] / scale, v[1] / scale, v[2] / scale);
    let len = s.len();
    if !len.is_finite() || len <= 1e-12 {
        return None;
    }
    Some(s / len)
}

#[derive(Clone, Copy)]
enum EdgeBias {
    FixedScale(f32),
    Perspective { infinity_depth: f32 },
}

fn clip_line_2d_z(
    p0: [f32; 3],
    p1: [f32; 3],
    vp: (i32, i32, i32, i32),
) -> Option<([f32; 3], [f32; 3])> {
    if vp.0 >= vp.2 || vp.1 >= vp.3 {
        return None;
    }
    if !p0.iter().all(|v| v.is_finite()) || !p1.iter().all(|v| v.is_finite()) {
        return None;
    }
    // Bound to pixel coordinates that round strictly inside [vp.0, vp.2 - 1] x [vp.1, vp.3 - 1].
    let xmin = f64::from(vp.0) - 0.49;
    let xmax = f64::from(vp.2 - 1) + 0.49;
    let ymin = f64::from(vp.1) - 0.49;
    let ymax = f64::from(vp.3 - 1) + 0.49;
    let mut a = [f64::from(p0[0]), f64::from(p0[1]), f64::from(p0[2])];
    let mut b = [f64::from(p1[0]), f64::from(p1[1]), f64::from(p1[2])];
    let outcode = |p: [f64; 3]| -> u8 {
        let mut c = 0u8;
        if p[0] < xmin {
            c |= 1;
        } else if p[0] > xmax {
            c |= 2;
        }
        if p[1] < ymin {
            c |= 4;
        } else if p[1] > ymax {
            c |= 8;
        }
        c
    };
    let mut c0 = outcode(a);
    let mut c1 = outcode(b);
    for _ in 0..8 {
        if (c0 | c1) == 0 {
            let r0 = [a[0] as f32, a[1] as f32, a[2] as f32];
            let r1 = [b[0] as f32, b[1] as f32, b[2] as f32];
            if !r0.iter().all(|v| v.is_finite()) || !r1.iter().all(|v| v.is_finite()) {
                return None;
            }
            return Some((r0, r1));
        }
        if (c0 & c1) != 0 {
            return None;
        }
        let out = if c0 != 0 { c0 } else { c1 };
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let dz = b[2] - a[2];
        let clipped = if (out & 8) != 0 {
            if dy.abs() <= 1e-12 {
                return None;
            }
            let t = ((ymax - a[1]) / dy).clamp(0.0, 1.0);
            [a[0] + dx * t, ymax, a[2] + dz * t]
        } else if (out & 4) != 0 {
            if dy.abs() <= 1e-12 {
                return None;
            }
            let t = ((ymin - a[1]) / dy).clamp(0.0, 1.0);
            [a[0] + dx * t, ymin, a[2] + dz * t]
        } else if (out & 2) != 0 {
            if dx.abs() <= 1e-12 {
                return None;
            }
            let t = ((xmax - a[0]) / dx).clamp(0.0, 1.0);
            [xmax, a[1] + dy * t, a[2] + dz * t]
        } else {
            if dx.abs() <= 1e-12 {
                return None;
            }
            let t = ((xmin - a[0]) / dx).clamp(0.0, 1.0);
            [xmin, a[1] + dy * t, a[2] + dz * t]
        };
        if !clipped.iter().all(|v| v.is_finite()) {
            return None;
        }
        if out == c0 {
            a = clipped;
            c0 = outcode(a);
        } else {
            b = clipped;
            c1 = outcode(b);
        }
    }
    None
}

fn downsample_rgb_2x(src: &[u8], out_w: usize, out_h: usize) -> Vec<u8> {
    let src_w = out_w * 2;
    let src_stride = src_w * 3;
    let mut dst = vec![0u8; out_w * out_h * 3];
    for y in 0..out_h {
        let row0 = &src[(y * 2) * src_stride..(y * 2 + 1) * src_stride];
        let row1 = &src[(y * 2 + 1) * src_stride..(y * 2 + 2) * src_stride];
        let out_row = &mut dst[y * out_w * 3..(y + 1) * out_w * 3];
        for x in 0..out_w {
            let s0 = x * 6;
            let s1 = s0 + 3;
            let d = x * 3;
            for c in 0..3 {
                let sum = u16::from(row0[s0 + c])
                    + u16::from(row0[s1 + c])
                    + u16::from(row1[s0 + c])
                    + u16::from(row1[s1 + c])
                    + 2;
                out_row[d + c] = (sum >> 2) as u8;
            }
        }
    }
    dst
}

thread_local! {
    static RENDER_POOL: RefCell<Framebuffer> = const {
        RefCell::new(Framebuffer {
            w: 0,
            h: 0,
            rgb: Vec::new(),
            alpha: Vec::new(),
            zbuf: Vec::new(),
        })
    };
}

struct Framebuffer {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
    alpha: Vec<u8>,
    zbuf: Vec<f32>,
}

/// Which pixel centres a screen triangle covers, decided exactly.
///
/// Vertices snap to 1/16 pixel and the edge functions are evaluated in integers, so a pixel
/// centre on an edge two triangles share is drawn by exactly one of them (a top-left rule).
/// Testing it in `f32` with a small tolerance let rounding leave such a pixel to neither.
struct TriCoverage {
    /// Per edge, for the pixel centres of the current row: a centre x is covered when
    /// `slope * x >= need`. `step` moves `need` down one row.
    edges: [(i128, i128, i128); 3],
}

impl TriCoverage {
    /// Coverage of the triangle, starting at pixel row `y`.
    fn new(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], y: i32) -> Option<Self> {
        let snap = |p: [f32; 3]| {
            let fixed = |v: f32| {
                let v = (f64::from(v) * 16.0).round();
                (v.abs() < 2f64.powi(50)).then_some(v as i128)
            };
            Some([fixed(p[0])?, fixed(p[1])?])
        };
        let (a, mut b, mut c) = (snap(p0)?, snap(p1)?, snap(p2)?);
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area == 0 {
            return None;
        }
        if area < 0 {
            std::mem::swap(&mut b, &mut c);
        }
        let py = i128::from(y) * 16 + 8;
        let edge = |from: [i128; 2], to: [i128; 2]| {
            let d = [to[0] - from[0], to[1] - from[1]];
            // Of two triangles sharing an edge, each sees it in the opposite direction:
            // exactly one of them owns the pixel centres lying on it.
            let owns = d[1] > 0 || (d[1] == 0 && d[0] < 0);
            // Edge function at the centre of pixel x in row y: k + slope * x.
            let k = d[0] * (py - from[1]) - d[1] * (8 - from[0]);
            (-16 * d[1], i128::from(!owns) - k, 16 * d[0])
        };
        Some(Self { edges: [edge(b, c), edge(c, a), edge(a, b)] })
    }

    /// First and last covered pixel column of the current row within `x0..=x1`, then
    /// moves to the next row.
    fn next_span(&mut self, x0: i32, x1: i32) -> Option<(usize, usize)> {
        let (mut lo, mut hi) = (i128::from(x0), i128::from(x1));
        for (slope, need, step) in &mut self.edges {
            let (slope, need) = (*slope, std::mem::replace(need, *need - *step));
            if slope > 0 {
                lo = lo.max(-Self::floor_div(-need, slope));
            } else if slope < 0 {
                hi = hi.min(Self::floor_div(-need, -slope));
            } else if need > 0 {
                lo = hi + 1;
            }
        }
        (lo <= hi).then_some((lo as usize, hi as usize))
    }

    /// `floor(n / d)` for `d > 0`, in 64-bit arithmetic whenever both fit, as on screen.
    fn floor_div(n: i128, d: i128) -> i128 {
        match (i64::try_from(n), i64::try_from(d)) {
            (Ok(n), Ok(d)) => i128::from(n.div_euclid(d)),
            _ => n.div_euclid(d),
        }
    }
}

// Screen barycentrics are proportional to opposite edge functions. Weight each
// by reciprocal eye distance before normalizing, in raster order.
struct PerspectivePaint {
    edges: [[f64; 3]; 3],
    rgb: [[f32; 3]; 3],
}

impl PerspectivePaint {
    fn new(frame: &Frame, p: [[f32; 3]; 3], rgb: [[f32; 3]; 3], sign: f32) -> Option<Self> {
        if p[0][2] == p[1][2] && p[1][2] == p[2][2] {
            return None;
        }
        let edges = std::array::from_fn(|i| {
            let [ax, ay, _] = p[(i + 1) % 3].map(f64::from);
            let [bx, by, _] = p[(i + 2) % 3].map(f64::from);
            let k = frame.reciprocal_distance(p[i][2]) * f64::from(sign);
            [(ay - by) * k, (bx - ax) * k, (ax * by - ay * bx) * k]
        });
        Some(Self { edges, rgb })
    }

    fn sample(&self, x: usize, y: i32) -> [f32; 3] {
        // Evaluate at the pixel centre in f64 to avoid accumulating scanline error.
        // Snapped coverage may admit a centre just outside an unsnapped edge.
        let [a, b, c] = self.edges.map(|[dx, dy, k]| {
            (dx * (x as f64 + 0.5) + dy * (f64::from(y) + 0.5) + k).max(0.)
        });
        let scale = (a + b + c).recip();
        let [u, v] = [(b * scale) as f32, (c * scale) as f32];
        let [r0, r1, r2] = self.rgb;
        std::array::from_fn(|i| {
            (r0[i] + u * (r1[i] - r0[i]) + v * (r2[i] - r0[i])).clamp(0., 255.)
        })
    }

    fn four(&self, x: usize, y: i32) -> [[f32; 4]; 3] {
        let pixels: [_; 4] = std::array::from_fn(|i| self.sample(x + i, y));
        std::array::from_fn(|i| pixels.map(|p| p[i]))
    }
}

// PNG stores straight colour. Weight the source by its share of output opacity.
fn blend_pixel(dst: &mut [u8], opacity: Option<&mut u8>, src: [f32; 3], a: f32) {
    let (src_weight, dst_weight) = match opacity {
        Some(dst_a) if *dst_a != 255 => {
            let behind = (*dst_a as f32 / 255.0) * (1.0 - a);
            let out = a + behind;
            *dst_a = (out * 255.0).round() as u8;
            (a / out, behind / out)
        }
        _ => (a, 1.0 - a),
    };
    for i in 0..3 {
        dst[i] = (src[i] * src_weight + dst[i] as f32 * dst_weight).clamp(0.0, 255.0) as u8;
    }
}

// Anchor the screen-space gradients at the farthest perspective vertex.
// A near-plane vertex can project hundreds of thousands of pixels away.
// Subtracting it from both far vertices loses their separation in f32.
// Rotate the attributes together to preserve winding and corner colours.
fn raster_order(z0: f32, z1: f32, z2: f32) -> [usize; 3] {
    if z0 >= 0.0 || z0 >= z1.max(z2) {
        [0, 1, 2]
    } else if z1 >= z2 {
        [1, 2, 0]
    } else {
        [2, 0, 1]
    }
}

impl Framebuffer {
    #[cfg(test)]
    fn reset(&mut self, w: usize, h: usize) {
        self.reset_with_bg(w, h, DEFAULT_BG_TOP, DEFAULT_BG_BOTTOM);
    }

    fn reset_with_bg(&mut self, w: usize, h: usize, bg_top: [u8; 3], bg_bottom: [u8; 3]) {
        self.w = w;
        self.h = h;
        let rgb_len = w * h * 3;
        if self.rgb.len() != rgb_len {
            self.rgb.resize(rgb_len, 0);
        }
        let inv_h = 1.0f32 / (h.max(1) as f32);
        let top = [f32::from(bg_top[0]), f32::from(bg_top[1]), f32::from(bg_top[2])];
        let delta = [
            f32::from(bg_bottom[0]) - top[0],
            f32::from(bg_bottom[1]) - top[1],
            f32::from(bg_bottom[2]) - top[2],
        ];
        // Subtle studio vertical gradient — fill 8 pixels (24 bytes) at a time for SIMD stores
        for (y, row) in self.rgb.chunks_exact_mut(w * 3).enumerate() {
            let t = y as f32 * inv_h;
            let r = (top[0] + delta[0] * t).clamp(0.0, 255.0) as u8;
            let g = (top[1] + delta[1] * t).clamp(0.0, 255.0) as u8;
            let b = (top[2] + delta[2] * t).clamp(0.0, 255.0) as u8;
            let pat = [
                r, g, b, r, g, b, r, g, b, r, g, b,
                r, g, b, r, g, b, r, g, b, r, g, b,
            ];
            let mut chunks = row.chunks_exact_mut(24);
            for dst in &mut chunks {
                dst.copy_from_slice(&pat);
            }
            for dst in chunks.into_remainder().chunks_exact_mut(3) {
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
            }
        }
        let z_len = w * h;
        if self.zbuf.len() != z_len {
            self.zbuf.resize(z_len, 2.0);
        }
        // Depth spans [-1, 0] in perspective and [0, 1] otherwise. Keep 2 as the SSAO sentinel.
        self.zbuf.fill(2.0);
    }

    #[inline]
    fn set_px(&mut self, x: i32, y: i32, r: u8, g: u8, b: u8) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let idx = (y as usize * self.w + x as usize) * 3;
        self.rgb[idx] = r;
        self.rgb[idx + 1] = g;
        self.rgb[idx + 2] = b;
        if !self.alpha.is_empty() {
            self.alpha[idx / 3] = 255;
        }
    }

    fn raster_tri(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        color: [u8; 3],
        vp: (i32, i32, i32, i32), // (x0, y0, x1, y1)
    ) {
        let order = raster_order(p0[2], p1[2], p2[2]);
        let [p0, p1, p2] = order.map(|i| [p0, p1, p2][i]);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;

        let x0 = min_x.max(vp.0);
        let x1 = max_x.min(vp.2 - 1);
        let y0 = min_y.max(vp.1);
        let y1 = max_y.min(vp.3 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }

        let sign = area.signum();
        let inv_area_s = 1.0 / abs_area;

        // Precompute exact partial derivatives of w0, w1, w2 wrt px and py (Pineda half-space rasterizer)
        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;

        let z0_s = p0[2];
        let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
        let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
        let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
        let mut z_row = z0_s + w1_row * dz_dw1 + w2_row * dz_dw2;

        let c0 = color[0];
        let c1 = color[1];
        let c2 = color[2];
        let color4 = [c0, c1, c2, c0, c1, c2, c0, c1, c2, c0, c1, c2];
        let dz_dx4 = F32x4::splat(dz_dx * 4.0);

        let x0u = x0 as usize;
        let x1u = x1 as usize;
        let Some(mut coverage) = TriCoverage::new(p0, p1, p2, y0) else {
            return;
        };
        for y in y0..=y1 {
            if let Some((sx0, sx1)) = coverage.next_span(x0, x1) {
                let (s0, s1) = (sx0 - x0u, sx1 - x0u);
                let row = y as usize * self.w;
                let z_slice = &mut self.zbuf[row + x0u..=row + x1u];
                let rgb_slice = &mut self.rgb[(row + x0u) * 3..(row + x1u + 1) * 3];
                let dxf = s0 as f32;
                let mut dx = s0;
                let end = s1 + 1;
                if dx + 4 <= end {
                    let mut z_v = F32x4::step_from(z_row + dxf * dz_dx, dz_dx);
                    while dx + 4 <= end {
                        let zcur = F32x4::load_slice(&z_slice[dx..dx + 4]);
                        let pass = z_v.lt(zcur);
                        let mask = pass.bitmask();
                        if mask == 0xF {
                            z_v.store_slice(&mut z_slice[dx..dx + 4]);
                            let ci = dx * 3;
                            rgb_slice[ci..ci + 12].copy_from_slice(&color4);
                        } else if mask != 0 {
                            F32x4::select(pass, z_v, zcur).store_slice(&mut z_slice[dx..dx + 4]);
                            for lane in 0..4 {
                                if (mask & (1 << lane)) != 0 {
                                    let ci = (dx + lane) * 3;
                                    rgb_slice[ci] = c0;
                                    rgb_slice[ci + 1] = c1;
                                    rgb_slice[ci + 2] = c2;
                                }
                            }
                        }
                        z_v = z_v + dz_dx4;
                        dx += 4;
                    }
                }
                if dx < end {
                    let tf = dx as f32;
                    let mut z = z_row + tf * dz_dx;
                    while dx < end {
                        if z < z_slice[dx] {
                            z_slice[dx] = z;
                            let ci = dx * 3;
                            rgb_slice[ci] = c0;
                            rgb_slice[ci + 1] = c1;
                            rgb_slice[ci + 2] = c2;
                        }
                        z += dz_dx;
                        dx += 1;
                    }
                }
            }
            z_row += dz_dy;
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "hot software triangle rasterizer taking per-vertex positions, colors, and viewport"
    )]
    fn raster_tri_gouraud(
        &mut self,
        paint_frame: Option<&Frame>,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        c0: [f32; 3],
        c1: [f32; 3],
        c2: [f32; 3],
        vp: (i32, i32, i32, i32),
    ) {
        let order = raster_order(p0[2], p1[2], p2[2]);
        let [p0, p1, p2] = order.map(|i| [p0, p1, p2][i]);
        let [c0, c1, c2] = order.map(|i| [c0, c1, c2][i]);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;

        let x0 = min_x.max(vp.0);
        let x1 = max_x.min(vp.2 - 1);
        let y0 = min_y.max(vp.1);
        let y1 = max_y.min(vp.3 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }

        let sign = area.signum();
        let inv_area_s = 1.0 / abs_area;

        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;

        let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
        let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
        let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;

        let paint = paint_frame.and_then(|f| PerspectivePaint::new(f, [p0, p1, p2], [c0, c1, c2], sign));
        let dr_dw1 = (c1[0] - c0[0]) * inv_area_s;
        let dr_dw2 = (c2[0] - c0[0]) * inv_area_s;
        let dr_dx = e1_dx * dr_dw1 + e2_dx * dr_dw2;
        let dr_dy = e1_dy * dr_dw1 + e2_dy * dr_dw2;

        let dg_dw1 = (c1[1] - c0[1]) * inv_area_s;
        let dg_dw2 = (c2[1] - c0[1]) * inv_area_s;
        let dg_dx = e1_dx * dg_dw1 + e2_dx * dg_dw2;
        let dg_dy = e1_dy * dg_dw1 + e2_dy * dg_dw2;

        let db_dw1 = (c1[2] - c0[2]) * inv_area_s;
        let db_dw2 = (c2[2] - c0[2]) * inv_area_s;
        let db_dx = e1_dx * db_dw1 + e2_dx * db_dw2;
        let db_dy = e1_dy * db_dw1 + e2_dy * db_dw2;

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
        let mut z_row = p0[2] + w1_row * dz_dw1 + w2_row * dz_dw2;
        let mut r_row = c0[0] + w1_row * dr_dw1 + w2_row * dr_dw2;
        let mut g_row = c0[1] + w1_row * dg_dw1 + w2_row * dg_dw2;
        let mut b_row = c0[2] + w1_row * db_dw1 + w2_row * db_dw2;

        let zero4 = F32x4::splat(0.0);
        let c255_4 = F32x4::splat(255.0);
        let dz_dx4 = F32x4::splat(dz_dx * 4.0);
        let dr_dx4 = F32x4::splat(dr_dx * 4.0);
        let dg_dx4 = F32x4::splat(dg_dx * 4.0);
        let db_dx4 = F32x4::splat(db_dx * 4.0);

        let x0u = x0 as usize;
        let x1u = x1 as usize;
        let Some(mut coverage) = TriCoverage::new(p0, p1, p2, y0) else {
            return;
        };
        for y in y0..=y1 {
            if let Some((sx0, sx1)) = coverage.next_span(x0, x1) {
                let (s0, s1) = (sx0 - x0u, sx1 - x0u);
                let row = y as usize * self.w;
                let z_slice = &mut self.zbuf[row + x0u..=row + x1u];
                let rgb_slice = &mut self.rgb[(row + x0u) * 3..(row + x1u + 1) * 3];
                let dxf = s0 as f32;
                let mut dx = s0;
                let end = s1 + 1;
                if dx + 4 <= end {
                    let mut z_v = F32x4::step_from(z_row + dxf * dz_dx, dz_dx);
                    let mut r_v = F32x4::step_from(r_row + dxf * dr_dx, dr_dx);
                    let mut g_v = F32x4::step_from(g_row + dxf * dg_dx, dg_dx);
                    let mut b_v = F32x4::step_from(b_row + dxf * db_dx, db_dx);
                    while dx + 4 <= end {
                        let zcur = F32x4::load_slice(&z_slice[dx..dx + 4]);
                        let pass = z_v.lt(zcur);
                        let mask = pass.bitmask();
                        if mask != 0 {
                            if mask == 0xF {
                                z_v.store_slice(&mut z_slice[dx..dx + 4]);
                            } else {
                                F32x4::select(pass, z_v, zcur)
                                    .store_slice(&mut z_slice[dx..dx + 4]);
                            }
                            let [ra, ga, ba] = match &paint {
                                Some(p) => p.four(x0u + dx, y),
                                None => [r_v, g_v, b_v].map(|v| v.clamp(zero4, c255_4).to_array()),
                            };
                            if mask == 0xF {
                                let ci = dx * 3;
                                rgb_slice[ci] = ra[0] as u8;
                                rgb_slice[ci + 1] = ga[0] as u8;
                                rgb_slice[ci + 2] = ba[0] as u8;
                                rgb_slice[ci + 3] = ra[1] as u8;
                                rgb_slice[ci + 4] = ga[1] as u8;
                                rgb_slice[ci + 5] = ba[1] as u8;
                                rgb_slice[ci + 6] = ra[2] as u8;
                                rgb_slice[ci + 7] = ga[2] as u8;
                                rgb_slice[ci + 8] = ba[2] as u8;
                                rgb_slice[ci + 9] = ra[3] as u8;
                                rgb_slice[ci + 10] = ga[3] as u8;
                                rgb_slice[ci + 11] = ba[3] as u8;
                            } else {
                                for lane in 0..4 {
                                    if (mask & (1 << lane)) != 0 {
                                        let ci = (dx + lane) * 3;
                                        rgb_slice[ci] = ra[lane] as u8;
                                        rgb_slice[ci + 1] = ga[lane] as u8;
                                        rgb_slice[ci + 2] = ba[lane] as u8;
                                    }
                                }
                            }
                        }
                        z_v = z_v + dz_dx4;
                        r_v = r_v + dr_dx4;
                        g_v = g_v + dg_dx4;
                        b_v = b_v + db_dx4;
                        dx += 4;
                    }
                }
                if dx < end {
                    let tf = dx as f32;
                    let mut z = z_row + tf * dz_dx;
                    let mut r = r_row + tf * dr_dx;
                    let mut g = g_row + tf * dg_dx;
                    let mut b = b_row + tf * db_dx;
                    while dx < end {
                        if z < z_slice[dx] {
                            z_slice[dx] = z;
                            let ci = dx * 3;
                            let rgb = match &paint {
                                Some(p) => p.sample(x0u + dx, y),
                                None => [r, g, b].map(|v| v.clamp(0.0, 255.0)),
                            };
                            rgb_slice[ci..ci + 3].copy_from_slice(&rgb.map(|v| v as u8));
                        }
                        z += dz_dx;
                        r += dr_dx;
                        g += dg_dx;
                        b += db_dx;
                        dx += 1;
                    }
                }
            }
            z_row += dz_dy;
            r_row += dr_dy;
            g_row += dg_dy;
            b_row += db_dy;
        }
    }

    /// Alpha-blended Gouraud triangle rasterizer tested against opaque `zbuf` without writing depth.
    #[expect(
        clippy::too_many_arguments,
        reason = "hot alpha-blended software triangle rasterizer taking per-vertex positions, colors, alpha, and viewport"
    )]
    fn raster_tri_blend(
        &mut self,
        paint_frame: Option<&Frame>,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        c0: [f32; 3],
        c1: [f32; 3],
        c2: [f32; 3],
        alpha: f32,
        vp: (i32, i32, i32, i32),
    ) {
        let a = alpha.clamp(0.0, 1.0);
        if a <= 1e-4 {
            return;
        }
        let order = raster_order(p0[2], p1[2], p2[2]);
        let [p0, p1, p2] = order.map(|i| [p0, p1, p2][i]);
        let [c0, c1, c2] = order.map(|i| [c0, c1, c2][i]);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }

        let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
        let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
        let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
        let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;

        let x0 = min_x.max(vp.0);
        let x1 = max_x.min(vp.2 - 1);
        let y0 = min_y.max(vp.1);
        let y1 = max_y.min(vp.3 - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }

        let sign = area.signum();
        let inv_area_s = 1.0 / abs_area;

        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;

        let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
        let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
        let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;

        let paint = paint_frame.and_then(|f| PerspectivePaint::new(f, [p0, p1, p2], [c0, c1, c2], sign));
        let dr_dw1 = (c1[0] - c0[0]) * inv_area_s;
        let dr_dw2 = (c2[0] - c0[0]) * inv_area_s;
        let dr_dx = e1_dx * dr_dw1 + e2_dx * dr_dw2;
        let dr_dy = e1_dy * dr_dw1 + e2_dy * dr_dw2;

        let dg_dw1 = (c1[1] - c0[1]) * inv_area_s;
        let dg_dw2 = (c2[1] - c0[1]) * inv_area_s;
        let dg_dx = e1_dx * dg_dw1 + e2_dx * dg_dw2;
        let dg_dy = e1_dy * dg_dw1 + e2_dy * dg_dw2;

        let db_dw1 = (c1[2] - c0[2]) * inv_area_s;
        let db_dw2 = (c2[2] - c0[2]) * inv_area_s;
        let db_dx = e1_dx * db_dw1 + e2_dx * db_dw2;
        let db_dy = e1_dy * db_dw1 + e2_dy * db_dw2;

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
        let mut z_row = p0[2] + w1_row * dz_dw1 + w2_row * dz_dw2;
        let mut r_row = c0[0] + w1_row * dr_dw1 + w2_row * dr_dw2;
        let mut g_row = c0[1] + w1_row * dg_dw1 + w2_row * dg_dw2;
        let mut b_row = c0[2] + w1_row * db_dw1 + w2_row * db_dw2;

        let zero4 = F32x4::splat(0.0);
        let c255_4 = F32x4::splat(255.0);
        let dz_dx4 = F32x4::splat(dz_dx * 4.0);
        let dr_dx4 = F32x4::splat(dr_dx * 4.0);
        let dg_dx4 = F32x4::splat(dg_dx * 4.0);
        let db_dx4 = F32x4::splat(db_dx * 4.0);

        let x0u = x0 as usize;
        let x1u = x1 as usize;
        let Some(mut coverage) = TriCoverage::new(p0, p1, p2, y0) else {
            return;
        };
        for y in y0..=y1 {
            if let Some((sx0, sx1)) = coverage.next_span(x0, x1) {
                let (s0, s1) = (sx0 - x0u, sx1 - x0u);
                let row = y as usize * self.w;
                let z_slice = &self.zbuf[row + x0u..=row + x1u];
                let rgb_slice = &mut self.rgb[(row + x0u) * 3..(row + x1u + 1) * 3];
                let dxf = s0 as f32;
                let mut dx = s0;
                let end = s1 + 1;
                if dx + 4 <= end {
                    let mut z_v = F32x4::step_from(z_row + dxf * dz_dx, dz_dx);
                    let mut r_v = F32x4::step_from(r_row + dxf * dr_dx, dr_dx);
                    let mut g_v = F32x4::step_from(g_row + dxf * dg_dx, dg_dx);
                    let mut b_v = F32x4::step_from(b_row + dxf * db_dx, db_dx);
                    while dx + 4 <= end {
                        let zcur = F32x4::load_slice(&z_slice[dx..dx + 4]);
                        let mask = z_v.lt(zcur).bitmask();
                        if mask != 0 {
                            let [ra, ga, ba] = match &paint {
                                Some(p) => p.four(x0u + dx, y),
                                None => [r_v, g_v, b_v].map(|v| v.clamp(zero4, c255_4).to_array()),
                            };
                            for lane in 0..4 {
                                if (mask & (1 << lane)) != 0 {
                                    let ci = (dx + lane) * 3;
                                    blend_pixel(
                                        &mut rgb_slice[ci..ci + 3],
                                        self.alpha.get_mut(row + x0u + dx + lane),
                                        [ra[lane], ga[lane], ba[lane]],
                                        a,
                                    );
                                }
                            }
                        }
                        z_v = z_v + dz_dx4;
                        r_v = r_v + dr_dx4;
                        g_v = g_v + dg_dx4;
                        b_v = b_v + db_dx4;
                        dx += 4;
                    }
                }
                if dx < end {
                    let tf = dx as f32;
                    let mut z = z_row + tf * dz_dx;
                    let mut r = r_row + tf * dr_dx;
                    let mut g = g_row + tf * dg_dx;
                    let mut b = b_row + tf * db_dx;
                    while dx < end {
                        if z < z_slice[dx] {
                            let ci = dx * 3;
                            blend_pixel(
                                &mut rgb_slice[ci..ci + 3],
                                self.alpha.get_mut(row + x0u + dx),
                                match &paint {
                                    Some(p) => p.sample(x0u + dx, y),
                                    None => [r, g, b].map(|v| v.clamp(0.0, 255.0)),
                                },
                                a,
                            );
                        }
                        z += dz_dx;
                        r += dr_dx;
                        g += dg_dx;
                        b += db_dx;
                        dx += 1;
                    }
                }
            }
            z_row += dz_dy;
            r_row += dr_dy;
            g_row += dg_dy;
            b_row += db_dy;
        }
    }

    fn draw_line_z(
        &mut self,
        orig_p0: [f32; 3],
        orig_p1: [f32; 3],
        color: [u8; 3],
        edge_bias: EdgeBias,
        vp: (i32, i32, i32, i32),
    ) {
        let orig_nonempty = (orig_p1[0] - orig_p0[0]).abs().max((orig_p1[1] - orig_p0[1]).abs()) > 0.0;
        let Some((p0, p1)) = clip_line_2d_z(orig_p0, orig_p1, vp) else {
            return;
        };
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let steps = dx.abs().max(dy.abs()).ceil() as i32;
        let max_steps = (self.w.max(self.h) * 2).max(2048) as i32;
        if steps < 0 || steps > max_steps || (steps == 0 && !orig_nonempty) {
            return;
        }
        let inv = if steps == 0 { 0.0 } else { 1.0 / (steps as f32) };
        for s in 0..=steps {
            let t = s as f32 * inv;
            let x = (p0[0] + dx * t).round() as i32;
            let y = (p0[1] + dy * t).round() as i32;
            if x < vp.0 || x >= vp.2 || y < vp.1 || y >= vp.3 {
                continue;
            }
            let z = p0[2] + (p1[2] - p0[2]) * t;
            let pi = y as usize * self.w + x as usize;
            // In perspective, z(infinity) - z is proportional to 1 / eye distance.
            // Cap the combined bias at 0.35% of that range so that a near object
            // cannot expose distant edges. Keep the original rounding at full bias.
            let scale = match edge_bias {
                EdgeBias::Perspective { infinity_depth } => (infinity_depth - z).clamp(0.0, 1.0),
                EdgeBias::FixedScale(s) => s,
            };
            if z - 0.0025 * scale <= self.zbuf[pi] + 0.001 * scale {
                let ci = pi * 3;
                if !self.alpha.is_empty() && self.alpha[pi] < 255 {
                    blend_pixel(
                        &mut self.rgb[ci..ci + 3],
                        Some(&mut self.alpha[pi]),
                        color.map(f32::from),
                        5.0 / 8.0,
                    );
                    continue;
                }
                // Crisp dark blend
                self.rgb[ci] = ((self.rgb[ci] as u16 * 3 + color[0] as u16 * 5) / 8) as u8;
                self.rgb[ci + 1] = ((self.rgb[ci + 1] as u16 * 3 + color[1] as u16 * 5) / 8) as u8;
                self.rgb[ci + 2] = ((self.rgb[ci + 2] as u16 * 3 + color[2] as u16 * 5) / 8) as u8;
            }
        }
    }

    fn draw_label(&mut self, mut x: i32, y: i32, text: &str) {
        for ch in text.bytes() {
            let glyph: [u8; 5] = match ch {
                b'-' => [0, 0, 0b111, 0, 0],
                b'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
                b'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
                b'C' => [0b011, 0b100, 0b100, 0b100, 0b011],
                b'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
                b'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
                b'G' => [0b011, 0b100, 0b101, 0b101, 0b011],
                b'H' => [0b101, 0b101, 0b111, 0b101, 0b101],
                b'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
                b'K' => [0b101, 0b101, 0b110, 0b101, 0b101],
                b'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
                b'N' => [0b101, 0b111, 0b111, 0b101, 0b101],
                b'O' => [0b111, 0b101, 0b101, 0b101, 0b111],
                b'P' => [0b110, 0b101, 0b110, 0b100, 0b100],
                b'R' => [0b110, 0b101, 0b110, 0b101, 0b101],
                b'S' => [0b011, 0b100, 0b010, 0b001, 0b110],
                b'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
                _ => [0; 5],
            };
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..3 {
                    if (bits >> (2 - col)) & 1 != 0 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                self.set_px(x + col * 2 + dx, y + row as i32 * 2 + dy, 70, 82, 102);
                            }
                        }
                    }
                }
            }
            x += 8;
        }
    }
}

#[derive(Clone, Copy)]
struct OrthoCam {
    right: Vec3,
    up: Vec3,
    fwd: Vec3, // pointing from camera toward scene
}

impl OrthoCam {
    fn from_dir(view_dir: Vec3, world_up: Vec3) -> Self {
        let fwd = view_dir.normalized();
        let right = fwd.cross(world_up).normalized();
        let up = right.cross(fwd).normalized();
        Self { right, up, fwd }
    }
}

fn project_view_bounds(verts: &[Vec3], cam: &OrthoCam) -> (f64, f64, f64, f64, f64, f64) {
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut d_min, mut d_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &p in verts {
        let u = p.dot(cam.right);
        let v = p.dot(cam.up);
        let d = p.dot(cam.fwd);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
        d_min = d_min.min(d);
        d_max = d_max.max(d);
    }
    (u_min, u_max, v_min, v_max, d_min, d_max)
}

type ViewSpec<'a> = (&'a str, OrthoCam, (i32, i32, i32, i32));

#[cfg(test)]
mod look_at_camera_tests {
    use super::*;
    use crate::primitives::make_box;

    #[test]
    fn opaque_wall_hides_edges_even_with_an_offscreen_box_at_the_eye() {
        let camera = Camera {
            eye: [0.; 3],
            target: [0., 10., 0.],
            up: [0., 0., 1.],
            width: 320,
            height: 180,
            ortho_height: None,
            fov_y_degrees: Some(42.),
        };
        let mut wall = make_box(8., 0.2, 5., 0);
        wall.translate(Vec3::new(0., 5., 0.));
        // Outside the image, but stretches the range of reciprocal depths.
        let mut side = make_box(0.4, 0.4, 0.4, 0);
        side.translate(Vec3::new(30., 0., 0.));
        wall.append_mesh(&side);
        let control = render_camera_png_bytes(&wall, &camera).expect("render wall");
        let with_box = |y| {
            let mut scene = wall.clone();
            let mut cube = make_box(1.9, 0.6, 1.4, 0);
            cube.translate(Vec3::new(0., y, 0.));
            scene.append_mesh(&cube);
            render_camera_png_bytes(&scene, &camera).expect("render wall and box")
        };
        assert!(with_box(7.) == control, "a fully hidden box changed the wall");
        assert!(with_box(5.2) != control, "a flush box lost its outline");
    }

    fn camera() -> Camera {
        Camera { eye: [0., -5., 0.], target: [0.; 3], up: [0., 0., 1.],
            width: 200, height: 100, ortho_height: Some(4.), fov_y_degrees: None }
    }

    #[test]
    fn rectangular_camera_uses_vertical_span_or_vertical_fov() {
        let mut mesh = make_box(0.5, 0.5, 0.5, 0);
        for p in &mut mesh.verts { p.x += 1.0; }
        let mut c = camera();
        for (perspective, expected_x) in [(false, 125), (true, 110)] {
            if perspective { c.ortho_height = None; c.fov_y_degrees = Some(90.); }
            let png = render_camera_png_bytes(&mesh, &c).unwrap();
            assert_eq!(&png[16..24], &[0, 0, 0, 200, 0, 0, 0, 100]);
            RENDER_POOL.with(|pool| {
                let fb = pool.borrow();
                assert!(fb.zbuf[50 * fb.w + expected_x] < 2.);
                assert_eq!(fb.zbuf[50 * fb.w + 100], 2.);
            });
        }
        c.ortho_height = Some(4.);
        assert!(render_camera_png_bytes(&mesh, &c).is_err());
    }

    #[test]
    fn coplanar_translucent_faces_blend_in_one_order_across_their_overlap() {
        // Two translucent boxes overlap by half: their top faces share the plane z = 0.5.
        let mut mesh = PolyMesh::new();
        for (dx, rgb) in [(0.0, [0.3, 0.5, 0.8]), (0.5, [0.93, 0.6, 0.2])] {
            let mut part = make_box(1.0, 1.0, 1.0, 0);
            for p in &mut part.verts {
                p.x += dx;
            }
            let mat = part.add_material(crate::mesh::Material {
                color: [rgb[0], rgb[1], rgb[2], 0.55],
                ..crate::mesh::Material::default()
            });
            for f in &mut part.faces {
                f.mat_id = mat;
            }
            mesh.append_mesh(&part);
        }
        assert_uniform_overlap(&mesh);
        let bytes = crate::export::write_glb_bytes(&mesh, true).unwrap();
        let reloaded = crate::import::read_glb_bytes(&bytes).unwrap();
        assert!(reloaded.faces.iter().all(|f| f.verts.len() == 3));
        assert_uniform_overlap(&reloaded);
    }

    fn assert_uniform_overlap(mesh: &PolyMesh) {
        let c = Camera { eye: [3.5, -5., 3.5], target: [0.25, 0., 0.], up: [0., 0., 1.],
            width: 400, height: 300, ortho_height: Some(2.6), fov_y_degrees: None };
        render_camera_png_bytes(mesh, &c).unwrap();
        let frame = Frame::new(&c, mesh).unwrap();
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            // Colours at points spread over the overlap, kept away from its edges.
            let samples: Vec<[u8; 3]> = (1..8).flat_map(|i| (1..8).map(move |j| (i, j)))
                .map(|(i, j)| {
                    let [x, y, _] = frame.project(Vec3::new(0.05 + 0.4 * f64::from(i) / 8.0, -0.45 + 0.9 * f64::from(j) / 8.0, 0.5));
                    let k = (y as usize * fb.w + x as usize) * 3;
                    [fb.rgb[k], fb.rgb[k + 1], fb.rgb[k + 2]]
                })
                .collect();
            let spread = (0..3).map(|ch| {
                let v = samples.iter().map(|s| s[ch]);
                v.clone().max().unwrap_or(0) - v.min().unwrap_or(0)
            }).max().unwrap_or(0);
            assert!(spread <= 8, "colour spread {spread} over the overlap: {samples:?}");
        });
    }

    #[test]
    fn perspective_keeps_the_nearer_rail_in_front_of_a_wall() {
        let mut mesh = PolyMesh::new();
        for (size, center, color) in [
            ([0.14, 10., 2.7], [1.24, 4., 1.47], [1., 0., 0., 1.]),
            ([0.12, 7.5, 0.54], [1.1, 4.25, 1.5], [0., 1., 0., 1.]),
        ] {
            let mut part = make_box(size[0], size[1], size[2], 0);
            part.translate(Vec3::from_array(center));
            let mat = part.add_material(crate::mesh::Material { color, ..Default::default() });
            for face in &mut part.faces {
                face.mat_id = mat;
            }
            mesh.append_mesh(&part);
        }
        for distance in [5., 1., 4., 6.] {
            let c = Camera {
                eye: [0., 2.5, 1.5],
                target: [0., 2.5 + distance, 1.5],
                width: 640,
                height: 360,
                ortho_height: None,
                fov_y_degrees: Some(54.),
                ..camera()
            };
            render_camera_png_bytes(&mesh, &c).expect("render rail");
            // These rays hit the green face at x = 1.04 before the red wall at x = 1.17.
            RENDER_POOL.with(|pool| {
                let fb = pool.borrow();
                for y in 165..195 {
                    for x in 495..545 {
                        let i = (y * fb.w + x) * 3;
                        assert!(fb.rgb[i + 1] > fb.rgb[i], "wall at ({x}, {y}), target {distance}");
                    }
                }
            });
        }
    }

    #[test]
    fn free_camera_clips_geometry_behind_the_eye() {
        let mesh = make_box(2., 2., 2., 0);
        let mut c = camera();
        c.eye = [0., 0., 0.];
        c.target = [0., 1., 0.];
        c.ortho_height = None;
        c.fov_y_degrees = Some(60.);
        let frame = Frame::new(&c, &mesh).unwrap();
        let cut = frame.clip(&mesh).unwrap();
        assert!(!cut.faces.is_empty());
        assert!(cut.verts.iter().all(|&p| frame.distance(p) >= frame.near - 1e-12));
        c.eye = [0., 4., 0.];
        c.target = [0., 5., 0.];
        render_camera_png_bytes(&mesh, &c).unwrap();
        RENDER_POOL.with(|p| assert!(p.borrow().zbuf.iter().all(|&d| d == 2.)));
    }

    #[test]
    fn perspective_paint_midpoint_stays_on_the_surface() {
        // At x = 1, the ray 40 pixels right of centre hits y = 120 / 40 = 3,
        // halfway between y = 1 and 5. Try both diagonals and both paint passes.
        let c = Camera {
            eye: [0.; 3], target: [0., 1., 0.], width: 361, height: 240,
            ortho_height: None, fov_y_degrees: Some(90.), ..camera()
        };
        let mut mesh = PolyMesh::new();
        mesh.verts = vec![
            Vec3::new(1., 1., -1.), Vec3::new(1., 1., 1.),
            Vec3::new(1., 5., 1.), Vec3::new(1., 5., -1.),
        ];
        for alpha in [1., 0.5] {
            for diagonal in 0..2 {
                mesh.faces.clear();
                for mut indices in [[0, 1, 2], [0, 2, 3]] {
                    indices = indices.map(|i| (i + diagonal) % 4);
                    let fi = mesh.add_face(indices.to_vec(), 0, None);
                    mesh.faces[fi].colors = indices.map(|i| {
                        if i < 2 { [0., 0., 1., alpha] } else { [1., 0., 0., alpha] }
                    }).to_vec();
                }
                render_camera_png_bytes(&mesh, &c).expect("render painted surface");
                RENDER_POOL.with(|pool| {
                    let fb = pool.borrow();
                    for y in 105..135 {
                        let sample = |x: usize, k: usize| fb.rgb[(y * fb.w + x) * 3 + k] as f32;
                        let paint = |k| sample(220, k) - (1. - alpha) * sample(10, k);
                        let (r, b) = (paint(0), paint(2));
                        assert!(r + b > 30. && (r - b).abs() <= 2., "{alpha} {diagonal} {y}: {r} {b}");
                    }
                });
            }
        }
    }

    #[test]
    fn vertex_colors_blend_across_a_face() {
        // Blue corners at the bottom, red at the top: the front face is a gradient, not
        // one colour averaged from its four corners.
        let mut mesh = make_box(1.0, 1.0, 1.0, 0);
        for fi in 0..mesh.faces.len() {
            let colors = mesh.faces[fi].verts.iter()
                .map(|&v| if mesh.verts[v].z > 0.0 { [1.0, 0.0, 0.0, 1.0] } else { [0.0, 0.0, 1.0, 1.0] })
                .collect();
            mesh.faces[fi].colors = colors;
        }
        render_view_png_bytes(&mesh, 256, "front").unwrap();
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            let rows: Vec<usize> = (0..fb.h).filter(|&y| fb.zbuf[y * fb.w + fb.w / 2] < 2.0).collect();
            let rgb = |y: usize| {
                let i = (y * fb.w + fb.w / 2) * 3;
                [fb.rgb[i], fb.rgb[i + 1], fb.rgb[i + 2]]
            };
            let (top, bottom) = (rgb(rows[4]), rgb(rows[rows.len() - 5]));
            assert!(top[0] > bottom[0] + 60 && bottom[2] > top[2] + 60, "top {top:?} bottom {bottom:?}");
        });
    }

    #[test]
    fn iso_places_the_positive_x_marker_on_the_right() {
        // Looking from (+X, -Y, +Z), +X projects to the right.
        // Render unlike boxes so a horizontal reflection changes the result.
        let mut mesh = make_box(1.0, 1.0, 1.0, 0);
        let mut marker = make_box(0.3, 0.3, 0.3, 0);
        for p in &mut marker.verts {
            p.x += 3.0;
        }
        mesh.append_mesh(&marker);
        render_view_png_bytes(&mesh, 256, "iso").unwrap();
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            let mut count = [0; 2];
            for (i, &depth) in fb.zbuf.iter().enumerate() {
                if depth < 2.0 {
                    count[(i % fb.w >= fb.w / 2) as usize] += 1;
                }
            }
            assert!(count[1] > 100 && count[0] > 4 * count[1], "{count:?}");
        });
    }

    /// Background pixels whose four neighbours are all drawn: holes in a convex solid.
    fn enclosed_background_pixels() -> Vec<(usize, usize)> {
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            let drawn = |x: usize, y: usize| fb.zbuf[y * fb.w + x] < 2.0;
            let mut holes = Vec::new();
            for y in 1..fb.h - 1 {
                for x in 1..fb.w - 1 {
                    if !drawn(x, y)
                        && drawn(x - 1, y)
                        && drawn(x + 1, y)
                        && drawn(x, y - 1)
                        && drawn(x, y + 1)
                    {
                        holes.push((x, y));
                    }
                }
            }
            holes
        })
    }

    #[test]
    fn translucent_diagonal_is_blended_exactly_once_in_either_winding() {
        let a = [0., 0., 0.5];
        let b = [9., 0., 0.5];
        let c = [9., 9., 0.5];
        let d = [0., 9., 0.5];
        let black = [0.; 3];
        RENDER_POOL.with(|pool| {
            let mut fb = pool.borrow_mut();
            for triangles in [[[a, b, c], [a, c, d]], [[c, b, a], [d, c, a]]] {
                fb.reset(9, 9);
                fb.rgb.fill(200);
                for [p, q, r] in triangles {
                    fb.raster_tri_blend(None, p, q, r, black, black, black, 0.5, (0, 0, 9, 9));
                }
                // Uncovered channels stay at 200 and double-blended channels fall to 50.
                assert!(fb.rgb.iter().all(|&v| v == 100));
            }
        });
    }

    #[test]
    fn triangles_that_share_an_edge_leave_no_hole_between_them() {
        // In the 512 px sheet the right view puts the box face's diagonal exactly on pixel
        // centres (x + y = 523), where both of the face's triangles meet.
        let mesh = make_box(1.0, 1.0, 1.0, 0);
        render_quad_png_bytes(&mesh, 512).unwrap();
        assert_eq!(enclosed_background_pixels(), []);
    }
}

/// Named preview settings. Defaults preserve the labelled RGB studio view.
#[derive(Clone, Copy, Default)]
pub struct PreviewOptions {
    /// Write an RGBA PNG with a transparent background.
    pub transparent: bool,
    /// Omit view names and quad dividers, and centre each view.
    pub hide_labels: bool,
}

fn render_views_to_png(
    mesh: &PolyMesh,
    size: usize,
    views: &[ViewSpec<'_>],
    options: PreviewOptions,
) -> Result<Vec<u8>, String> {
    render_framebuffer(mesh, size, size, views, options, None)
}

/// Render one explicitly framed view. The camera's vertical span or field of
/// view stays fixed when the aspect ratio changes.
pub fn render_camera_png_bytes(mesh: &PolyMesh, camera: &Camera) -> Result<Vec<u8>, String> {
    let frame = Frame::new(camera, mesh)?;
    let clipped = frame.clip(mesh);
    let vp = (0, 0, camera.width as i32, camera.height as i32);
    render_framebuffer(
        clipped.as_ref().unwrap_or(mesh),
        camera.width,
        camera.height,
        &[("", frame.axes, vp)],
        PreviewOptions::default(),
        Some(&frame),
    )
}

/// Render one explicitly framed view directly to tightly packed RGB24 bytes (`width * height * 3`),
/// supporting world-space lighting, custom background gradients, fixed depth ranges, and 2x SSAA.
pub fn render_camera_rgb_with_options(
    mesh: &PolyMesh,
    camera: &Camera,
    options: &CameraRenderOptions,
) -> Result<Vec<u8>, String> {
    render_parts_camera_rgb_with_options(&[mesh], camera, options)
}

/// Render multiple independent parts into one explicitly framed RGB24 buffer while preserving
/// each part's own smoothing angle, weighted-normal setting, and material fallback independently.
pub fn render_parts_camera_rgb_with_options(
    parts: &[&PolyMesh],
    camera: &Camera,
    options: &CameraRenderOptions,
) -> Result<Vec<u8>, String> {
    if options.ssaa != 1 && options.ssaa != 2 {
        return Err(format!("ssaa must be 1 or 2 (got {})", options.ssaa));
    }
    if options.max_dim == 0 || camera.width == 0 || camera.height == 0 {
        return Err("camera width, height, and max_dim must be positive".into());
    }
    if camera.width > options.max_dim || camera.height > options.max_dim {
        return Err(format!(
            "camera width and height must each be in 1..={} (got {}x{})",
            options.max_dim, camera.width, camera.height
        ));
    }
    if let LightRig::World { key_dir, fill_dir } = options.light_rig {
        if normalize_vec3_safe(key_dir).is_none() || normalize_vec3_safe(fill_dir).is_none() {
            return Err("world light_rig key_dir and fill_dir must be finite non-zero vectors".into());
        }
    }
    let render_w = camera
        .width
        .checked_mul(options.ssaa)
        .ok_or_else(|| "supersampled render width overflow".to_string())?;
    let render_h = camera
        .height
        .checked_mul(options.ssaa)
        .ok_or_else(|| "supersampled render height overflow".to_string())?;
    let mut scaled_cam = camera.clone();
    scaled_cam.width = render_w;
    scaled_cam.height = render_h;
    let max_internal_dim = options.max_dim.saturating_mul(options.ssaa);
    let frame = Frame::new_for_parts_with_options(
        &scaled_cam,
        parts,
        options.depth_range,
        max_internal_dim,
    )?;
    let clipped: Vec<Option<PolyMesh>> = parts.iter().map(|part| frame.clip(part)).collect();
    let active_parts: Vec<&PolyMesh> = parts
        .iter()
        .zip(&clipped)
        .map(|(&orig, c)| c.as_ref().unwrap_or(orig))
        .collect();
    let vp = (0, 0, render_w as i32, render_h as i32);
    let out_w = camera.width;
    let out_h = camera.height;
    let ssaa = options.ssaa;
    render_framebuffer_parts_with(
        &active_parts,
        render_w,
        render_h,
        &[("", frame.axes, vp)],
        PreviewOptions { transparent: false, hide_labels: true },
        Some(&frame),
        options.light_rig,
        options.bg_top,
        options.bg_bottom,
        |fb| {
            if ssaa == 2 {
                downsample_rgb_2x(&fb.rgb, out_w, out_h)
            } else {
                fb.rgb.clone()
            }
        },
    )
}

/// Encode packed 8-bit RGB24 pixels (`width * height * 3` bytes) into a PNG byte stream.
pub fn encode_rgb_png(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>, String> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| "PNG buffer dimensions overflow".to_string())?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return Err(format!(
            "RGB buffer size mismatch: expected {expected} bytes for {width}x{height}, got {}",
            rgb.len()
        ));
    }
    Ok(encode_png_slices(width as usize, height as usize, rgb, &[]))
}

fn render_framebuffer(
    mesh: &PolyMesh,
    width: usize,
    height: usize,
    views: &[ViewSpec<'_>],
    options: PreviewOptions,
    frame: Option<&Frame>,
) -> Result<Vec<u8>, String> {
    render_framebuffer_parts_with(
        &[mesh],
        width,
        height,
        views,
        options,
        frame,
        LightRig::CameraRelative,
        DEFAULT_BG_TOP,
        DEFAULT_BG_BOTTOM,
        encode_png,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal rasterizer entry shared by PNG previews and multi-part animation RGB frames"
)]
fn render_framebuffer_parts_with<R>(
    parts: &[&PolyMesh],
    width: usize,
    height: usize,
    views: &[ViewSpec<'_>],
    options: PreviewOptions,
    frame: Option<&Frame>,
    light_rig: LightRig,
    bg_top: [u8; 3],
    bg_bottom: [u8; 3],
    finish: impl FnOnce(&Framebuffer) -> R,
) -> Result<R, String> {
    let any_geometry = parts.iter().any(|m| !m.faces.is_empty() && !m.verts.is_empty());
    if frame.is_none() && !any_geometry {
        return Err("cannot render empty mesh".into());
    }

    // Pre-extract indexed triangles with face + corner normals & base colors (avoids re-projecting shared verts per face)
    struct RenderTri {
        verts: [usize; 3],
        blend_slot: usize,
        face_n: Vec3,
        corner_n: [Vec3; 3],
        is_smooth: bool,
        /// Base colour at each corner, so vertex colours blend across the triangle.
        base: [[f32; 3]; 3],
        emissive: [f32; 3],
        alpha: f32,
        double_sided: bool,
    }

    struct PreparedPartGeom<'a> {
        mesh: &'a PolyMesh,
        tris: Vec<RenderTri>,
        blend_faces: Vec<blend::BlendFace>,
        feature_edges: Vec<(usize, usize)>,
        proj_verts: Vec<[f32; 3]>,
    }

    let mut prepared_parts: Vec<PreparedPartGeom<'_>> = Vec::with_capacity(parts.len());
    for &mesh in parts {
        if mesh.faces.is_empty() || mesh.verts.is_empty() {
            continue;
        }
        let corner_normals = if mesh.smooth_angle_deg.is_some() {
            Some(mesh.compute_corner_normals_flat())
        } else {
            None
        };

        let mut tris: Vec<RenderTri> = Vec::with_capacity(mesh.faces.len() * 2);
        let mut translucent_faces = Vec::new();
        let mut face_normals: Vec<Vec3> = Vec::with_capacity(mesh.faces.len());
        let mut edge_runs: Vec<(u64, u32)> = Vec::with_capacity(mesh.faces.len() * 4);
        for (fi, f) in mesh.faces.iter().enumerate() {
            let n = mesh.face_normal(fi);
            face_normals.push(n);
            let material = mesh.materials.get(f.mat_id as usize);
            let (base_rgb, emissive_rgb, mut alpha, double_sided) =
                if let Some(mat) = material {
                    let raw_a = mat.color[3].clamp(0.0, 1.0);
                    let trans = mat.transmission.clamp(0.0, 1.0);
                    // Show transmissive glass/water as translucent in the software preview too.
                    let eff_a = if trans > 1e-4 && raw_a >= 0.995 {
                        (1.0 - 0.72 * trans).clamp(0.12, 0.95)
                    } else {
                        raw_a
                    };
                    let em_s = mat.emissive_strength.max(0.0);
                    (
                        [mat.color[0], mat.color[1], mat.color[2]],
                        [mat.emissive[0] * em_s, mat.emissive[1] * em_s, mat.emissive[2] * em_s],
                        eff_a,
                        mat.double_sided,
                    )
                } else {
                    ([0.66, 0.75, 0.86], [0.0, 0.0, 0.0], 1.0, false)
                };
            let has_mat = material.is_some();
            let has_colors = !f.colors.is_empty() && f.colors.len() == f.verts.len();
            if has_colors {
                let inv_n = 1.0 / (f.colors.len() as f32);
                let avg_a = f.colors.iter().map(|c| c[3].clamp(0.0, 1.0) * inv_n).sum::<f32>();
                alpha = if has_mat { (alpha * avg_a).clamp(0.0, 1.0) } else { avg_a };
            }
            // Vertex colours tint the material at each corner (or replace the default colour).
            let corner_rgb = |ci: usize| {
                if !has_colors {
                    return base_rgb;
                }
                let c = f.colors[ci].map(|v| v.clamp(0.0, 1.0));
                if has_mat {
                    [base_rgb[0] * c[0], base_rgb[1] * c[1], base_rgb[2] * c[2]]
                } else {
                    [c[0], c[1], c[2]]
                }
            };
            let is_trans = alpha < 0.995;
            let nv_f = f.verts.len();
            if !is_trans {
                for i in 0..nv_f {
                    let u = f.verts[i];
                    let v = f.verts[(i + 1) % nv_f];
                    if u != v {
                        let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                        edge_runs.push(((lo << 32) | hi, fi as u32));
                    }
                }
            }
            if n.len_sq() <= 1e-18 {
                continue;
            }
            let blend_slot = translucent_faces.len();
            if is_trans {
                translucent_faces.push(fi);
            }
            // Keep the original corner index for each attribute, even when a vertex is reused.
            if has_colors || corner_normals.is_some() {
                let normals = corner_normals.as_ref().map(|(all, offsets)| {
                    &all[offsets[fi]..offsets[fi + 1]]
                });
                for corners in mesh.triangulate_face_corners(fi) {
                    let [n0, n1, n2] = normals.map_or([n; 3], |cn| corners.map(|i| cn[i]));
                    let is_smooth = (n0 - n1).len_sq() > 1e-6
                        || (n0 - n2).len_sq() > 1e-6
                        || (n0 - n).len_sq() > 1e-6;
                    tris.push(RenderTri {
                        verts: corners.map(|i| f.verts[i]),
                        blend_slot,
                        face_n: n,
                        corner_n: [n0, n1, n2],
                        is_smooth,
                        base: corners.map(corner_rgb),
                        emissive: emissive_rgb,
                        alpha,
                        double_sided,
                    });
                }
            } else {
                for tri in mesh.triangulate_face(fi) {
                    tris.push(RenderTri {
                        verts: tri,
                        blend_slot,
                        face_n: n,
                        corner_n: [n, n, n],
                        is_smooth: false,
                        base: [base_rgb; 3],
                        emissive: emissive_rgb,
                        alpha,
                        double_sided,
                    });
                }
            }
        }

        let blend_faces = blend::prepare(mesh, &face_normals, &translucent_faces);

        // Collect crisp feature edges (respecting each part's smooth_angle_deg)
        edge_runs.sort_unstable_by_key(|&(k, _)| k);
        let edge_angle_deg = mesh.smooth_angle_deg.map(|a| a.clamp(22.0, 89.0)).unwrap_or(22.0);
        let cos_thresh = edge_angle_deg.to_radians().cos();
        let mut feature_edges: Vec<(usize, usize)> = Vec::new();
        let mut ei = 0usize;
        while ei < edge_runs.len() {
            let key = edge_runs[ei].0;
            let mut ej = ei + 1;
            while ej < edge_runs.len() && edge_runs[ej].0 == key {
                ej += 1;
            }
            let is_sharp = if ej - ei != 2 {
                true
            } else {
                let n0 = face_normals[edge_runs[ei].1 as usize];
                let n1 = face_normals[edge_runs[ei + 1].1 as usize];
                n0.len_sq() > 1e-18 && n1.len_sq() > 1e-18 && n0.dot(n1) < cos_thresh
            };
            if is_sharp {
                feature_edges.push(((key >> 32) as usize, (key & 0xFFFF_FFFF) as usize));
            }
            ei = ej;
        }

        let proj_verts = vec![[0.0; 3]; mesh.verts.len()];
        prepared_parts.push(PreparedPartGeom {
            mesh,
            tris,
            blend_faces,
            feature_edges,
            proj_verts,
        });
    }

    let flat_two_sided_key = matches!(light_rig, LightRig::CameraRelative);

    RENDER_POOL.with(|pool| {
        let mut fb = pool.borrow_mut();
        fb.reset_with_bg(width, height, bg_top, bg_bottom);
        fb.alpha.clear();
        if options.transparent {
            fb.alpha.resize(width * height, 0);
        }

        for (label, cam, vp) in views {
            let ssao_vp = if let Some(frame) = frame {
                for part in &mut prepared_parts {
                    for (dst, &p) in part.proj_verts.iter_mut().zip(&part.mesh.verts) {
                        let [x, y, d] = frame.project(p);
                        *dst = [x as f32, y as f32, frame.buffer_depth(d) as f32];
                    }
                }
                *vp
            } else {
                let vpw = (vp.2 - vp.0) as f64;
                let vph = (vp.3 - vp.1) as f64;
                let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
                let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
                let (mut d_min, mut d_max) = (f64::INFINITY, f64::NEG_INFINITY);
                for part in &prepared_parts {
                    let (pu0, pu1, pv0, pv1, pd0, pd1) = project_view_bounds(&part.mesh.verts, cam);
                    u_min = u_min.min(pu0);
                    u_max = u_max.max(pu1);
                    v_min = v_min.min(pv0);
                    v_max = v_max.max(pv1);
                    d_min = d_min.min(pd0);
                    d_max = d_max.max(pd1);
                }
                let u_mid = 0.5 * (u_min + u_max);
                let v_mid = 0.5 * (v_min + v_max);
                let u_span = (u_max - u_min).max(1e-4);
                let v_span = (v_max - v_min).max(1e-4);
                let d_span = (d_max - d_min).max(1e-4);
                let inv_d_span = 1.0 / d_span;
                let label_pad = if options.hide_labels { 0.0 } else { 22.0f64.min(vph * 0.12) };
                let scale = (0.86 * vpw / u_span).min(0.86 * (vph - label_pad) / v_span);
                let cx = vp.0 as f64 + 0.5 * vpw;
                let cy = vp.1 as f64 + 0.5 * label_pad + 0.5 * vph;

                for part in &mut prepared_parts {
                    for (dst, &p) in part.proj_verts.iter_mut().zip(&part.mesh.verts) {
                        let sx = cx + (p.dot(cam.right) - u_mid) * scale;
                        let sy = cy - (p.dot(cam.up) - v_mid) * scale;
                        let sz = (p.dot(cam.fwd) - d_min) * inv_d_span;
                        *dst = [sx as f32, sy as f32, sz as f32];
                    }
                }

                // Tight screen bounds derived directly from projected extents (zero per-triangle overhead!)
                let half_u = 0.5 * (u_max - u_min) * scale;
                let half_v = 0.5 * (v_max - v_min) * scale;
                (
                    ((cx - half_u).floor() as i32 - 2).max(vp.0),
                    ((cy - half_v).floor() as i32 - 2).max(vp.1),
                    ((cx + half_u).ceil() as i32 + 2).min(vp.2),
                    ((cy + half_v).ceil() as i32 + 2).min(vp.3),
                )
            };
            let (key_dir, fill_dir) = match light_rig {
                LightRig::CameraRelative => (
                    (cam.right * 0.45 + cam.up * 0.65 - cam.fwd * 0.62).normalized(),
                    (-cam.right * 0.6 + cam.up * 0.3 - cam.fwd * 0.5).normalized(),
                ),
                LightRig::World { key_dir, fill_dir } => (
                    normalize_vec3_safe(key_dir).unwrap_or(Vec3::Z),
                    normalize_vec3_safe(fill_dir).unwrap_or(Vec3::Z),
                ),
            };

            let paint_frame = |t: &RenderTri| {
                frame.filter(|f| f.perspective && (t.base[0] != t.base[1] || t.base[1] != t.base[2]))
            };
            let mut translucent_indices: Vec<(f32, usize, usize, usize, bool)> = Vec::new();
            for (part_idx, part) in prepared_parts.iter().enumerate() {
                let depths = blend::depths(part.mesh, &part.blend_faces, &part.proj_verts);
                for (ti, t) in part.tris.iter().enumerate() {
                    // Backface cull on outward-wound solids unless double_sided (cam.fwd points into scene)
                    let view_dir = match frame {
                        Some(f) if f.perspective => {
                            (part.mesh.verts[t.verts[0]] - f.eye).normalized()
                        }
                        _ => cam.fwd,
                    };
                    let back_facing = t.face_n.dot(view_dir) > 0.05;
                    if back_facing && !t.double_sided {
                        continue;
                    }
                    if t.alpha < 0.995 {
                        let group = part.blend_faces[t.blend_slot].group;
                        translucent_indices.push((
                            depths[group] as f32,
                            part_idx,
                            group,
                            ti,
                            back_facing,
                        ));
                        continue;
                    }
                    let p0 = part.proj_verts[t.verts[0]];
                    let p1 = part.proj_verts[t.verts[1]];
                    let p2 = part.proj_verts[t.verts[2]];
                    let flip = if back_facing { -1.0 } else { 1.0 };
                    if t.is_smooth {
                        let shade = |nv: Vec3, base: [f32; 3]| -> [f32; 3] {
                            let nv = nv * flip;
                            let ndotk = nv.dot(key_dir).max(0.0);
                            let ndotf = nv.dot(fill_dir).max(0.0);
                            let hemi = 0.5 + 0.5 * nv.z;
                            let lum = (0.24 + 0.16 * hemi + 0.52 * ndotk + 0.18 * ndotf) as f32;
                            [
                                ((base[0] * lum + t.emissive[0]) * 255.0).clamp(0.0, 255.0),
                                ((base[1] * lum + t.emissive[1]) * 255.0).clamp(0.0, 255.0),
                                ((base[2] * lum + t.emissive[2]) * 255.0).clamp(0.0, 255.0),
                            ]
                        };
                        fb.raster_tri_gouraud(
                            paint_frame(t),
                            p0,
                            p1,
                            p2,
                            shade(t.corner_n[0], t.base[0]),
                            shade(t.corner_n[1], t.base[1]),
                            shade(t.corner_n[2], t.base[2]),
                            *vp,
                        );
                    } else {
                        let n = t.face_n * flip;
                        let ndotk = if flat_two_sided_key {
                            n.dot(key_dir).abs()
                        } else {
                            n.dot(key_dir).max(0.0)
                        };
                        let ndotf = n.dot(fill_dir).max(0.0);
                        let hemi = 0.5 + 0.5 * n.z;
                        let lum = (0.24 + 0.16 * hemi + 0.52 * ndotk + 0.18 * ndotf) as f32;
                        let col = |base: [f32; 3]| {
                            [
                                ((base[0] * lum + t.emissive[0]) * 255.0).clamp(0.0, 255.0),
                                ((base[1] * lum + t.emissive[1]) * 255.0).clamp(0.0, 255.0),
                                ((base[2] * lum + t.emissive[2]) * 255.0).clamp(0.0, 255.0),
                            ]
                        };
                        if t.base[0] == t.base[1] && t.base[1] == t.base[2] {
                            fb.raster_tri(p0, p1, p2, col(t.base[0]).map(|c| c as u8), *vp);
                        } else {
                            let [c0, c1, c2] = t.base.map(col);
                            fb.raster_tri_gouraud(paint_frame(t), p0, p1, p2, c0, c1, c2, *vp);
                        }
                    }
                }
            }

            if options.transparent {
                let Framebuffer { alpha, zbuf, .. } = &mut *fb;
                for y in vp.1 as usize..vp.3 as usize {
                    let row = y * width + vp.0 as usize..y * width + vp.2 as usize;
                    for (a, &z) in alpha[row.clone()].iter_mut().zip(&zbuf[row]) {
                        *a = if z < 2.0 { 255 } else { 0 };
                    }
                }
            }

            // Crisp dark feature edges on opaque geometry
            let edge_bias = match frame {
                Some(f) if f.perspective => EdgeBias::Perspective {
                    infinity_depth: f.buffer_depth(f64::INFINITY) as f32,
                },
                Some(f) => {
                    // Scale orthographic edge bias to ~0.75 screen pixel in world depth with no
                    // artificial normalized floor so very wide depth spans never expose hidden edges.
                    let px_tol = 0.75 / (f.scale * f.depth_span);
                    EdgeBias::FixedScale((px_tol / 0.0035).clamp(0.0, 1.0) as f32)
                }
                None => EdgeBias::FixedScale(1.0),
            };
            for part in &prepared_parts {
                for &(a, b) in &part.feature_edges {
                    fb.draw_line_z(
                        part.proj_verts[a],
                        part.proj_verts[b],
                        [32, 42, 58],
                        edge_bias,
                        *vp,
                    );
                }
            }

            // Fast branchless 3x3 depth-discontinuity silhouette & screen-space cavity AO pass
            apply_ssao_and_silhouettes(&mut fb, ssao_vp);

            // Back-to-front alpha-blended translucent pass (tested against opaque zbuf)
            if !translucent_indices.is_empty() {
                translucent_indices.sort_unstable_by(|a, b| {
                    // Keep each patch together even when several share a depth.
                    b.0.total_cmp(&a.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                        .then_with(|| a.3.cmp(&b.3))
                });
                for &(_, part_idx, _, ti, back_facing) in &translucent_indices {
                    let part = &prepared_parts[part_idx];
                    let t = &part.tris[ti];
                    let flip = if back_facing { -1.0 } else { 1.0 };
                    let p0 = part.proj_verts[t.verts[0]];
                    let p1 = part.proj_verts[t.verts[1]];
                    let p2 = part.proj_verts[t.verts[2]];
                    let shade = |nv: Vec3, base: [f32; 3]| -> [f32; 3] {
                        let nv = nv * flip;
                        let ndotk = nv.dot(key_dir).max(0.0);
                        let ndotf = nv.dot(fill_dir).max(0.0);
                        let hemi = 0.5 + 0.5 * nv.z;
                        let lum = (0.28 + 0.16 * hemi + 0.48 * ndotk + 0.18 * ndotf) as f32;
                        [
                            ((base[0] * lum + t.emissive[0]) * 255.0).clamp(0.0, 255.0),
                            ((base[1] * lum + t.emissive[1]) * 255.0).clamp(0.0, 255.0),
                            ((base[2] * lum + t.emissive[2]) * 255.0).clamp(0.0, 255.0),
                        ]
                    };
                    let n = if t.is_smooth { t.corner_n } else { [t.face_n; 3] };
                    let (c0, c1, c2) = (shade(n[0], t.base[0]), shade(n[1], t.base[1]), shade(n[2], t.base[2]));
                    fb.raster_tri_blend(paint_frame(t), p0, p1, p2, c0, c1, c2, t.alpha, *vp);
                }
            }

            if !options.hide_labels {
                fb.draw_label(vp.0 + 8, vp.1 + 8, label);
            }
        }

        if views.len() > 1 && !options.hide_labels {
            for x in 0..width as i32 {
                fb.set_px(x, (height / 2) as i32, 196, 204, 218);
            }
            for y in 0..height as i32 {
                fb.set_px((width / 2) as i32, y, 196, 204, 218);
            }
        }

        Ok(finish(&fb))
    })
}

/// Render a 2x2 multi-view orthographic + isometric contact sheet of `mesh` into a PNG file.
/// `size` is the total square width & height in pixels (e.g. `512` -> four 256x256 views).
pub fn render_quad_png(mesh: &PolyMesh, path: &Path, size: usize) -> Result<(), String> {
    let bytes = render_quad_png_bytes(mesh, size)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// True when an orthographic quad panel would show only a thin edge strip: its
/// two projected extents differ by more than 8:1 (#462; counted from the part
/// bounding boxes of 104 print scenes, 12 panels were past 8:1, nearly all flat
/// parts seen edge-on from the front and the right).
fn quad_panel_edge_on(a: f64, b: f64) -> bool {
    let hi = a.max(b);
    let lo = a.min(b);
    hi > 0.0 && (lo <= 0.0 || hi / lo > 8.0)
}

/// Render a 2x2 studio contact sheet directly to PNG bytes in memory (<3 ms for 512x512).
/// Each quadrant independently frames the mesh's exact 2D projected extents so elongated props stay readable.
/// An orthographic panel whose projected extents differ by more than 8:1 would
/// show only an edge, so it is swapped for an isometric from another corner
/// (labelled ISO-B/-L/-F) instead (#462). Balanced parts keep F/R/T/ISO.
pub fn render_quad_png_bytes(mesh: &PolyMesh, size: usize) -> Result<Vec<u8>, String> {
    render_view_png_with_options(mesh, size, "quad", PreviewOptions::default())
}

fn render_quad(mesh: &PolyMesh, size: usize, options: PreviewOptions) -> Result<Vec<u8>, String> {
    let bb = mesh.aabb();
    let extents = if bb.is_valid() { bb.size() } else { Vec3::ZERO };
    let views = quad_view_specs(extents, size);
    render_views_to_png(mesh, size, &views, options)
}

/// The four quad panels for a part with `extents`, at total `size` pixels:
/// F/R/T/ISO, with any edge-on orthographic panel swapped for the next
/// alternate-corner isometric (see `quad_panel_edge_on`).
fn quad_view_specs(extents: Vec3, size: usize) -> [ViewSpec<'static>; 4] {
    let half = size / 2;
    // Alternate isometric corners, consumed in panel order by swapped panels.
    // Each entry: (label, look direction); the camera sits opposite it.
    let alt_isos: [(&'static str, Vec3); 3] = [
        ("ISO-B", Vec3::new(-1.0, -1.0, -0.78)), // from back-right-above
        ("ISO-L", Vec3::new(1.0, -1.0, -0.78)),  // from back-left-above
        ("ISO-F", Vec3::new(1.0, 1.0, -0.78)),   // from front-left-above
    ];
    let mut alt = alt_isos.iter();
    let mut panel = |label: &'static str,
                     cam: OrthoCam,
                     proj: (f64, f64),
                     vp: (i32, i32, i32, i32)|
     -> ViewSpec<'static> {
        if quad_panel_edge_on(proj.0, proj.1) {
            if let Some(&(alt_label, dir)) = alt.next() {
                return (alt_label, OrthoCam::from_dir(dir, Vec3::Z), vp);
            }
        }
        (label, cam, vp)
    };
    [
        panel(
            "F",
            OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z),
            (extents.x, extents.z),
            (0, 0, half as i32, half as i32),
        ),
        panel(
            "R",
            OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z),
            (extents.y, extents.z),
            (half as i32, 0, size as i32, half as i32),
        ),
        panel(
            "T",
            OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y),
            (extents.x, extents.y),
            (0, half as i32, half as i32, size as i32),
        ),
        (
            "ISO",
            OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z),
            (half as i32, half as i32, size as i32, size as i32),
        ),
    ]
}

/// Render a named view (`quad`, `front`, `back`, `right`, `left`, `top`, `iso`) directly to PNG bytes.
pub fn render_view_png_bytes(mesh: &PolyMesh, size: usize, view: &str) -> Result<Vec<u8>, String> {
    render_view_png_with_options(mesh, size, view, PreviewOptions::default())
}

/// Render a named PNG preview with explicit background and label settings.
pub fn render_view_png_with_options(
    mesh: &PolyMesh,
    size: usize,
    view: &str,
    options: PreviewOptions,
) -> Result<Vec<u8>, String> {
    let size = size.clamp(128, 2048);
    let vp = (0, 0, size as i32, size as i32);
    match view.to_ascii_lowercase().as_str() {
        "quad" | "all" => render_quad(mesh, size, options),
        "front" | "f" => render_views_to_png(
            mesh,
            size,
            &[("FRONT", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), vp)],
            options,
        ),
        "back" | "b" => render_views_to_png(
            mesh,
            size,
            &[("BACK", OrthoCam::from_dir(Vec3::new(0.0, -1.0, 0.0), Vec3::Z), vp)],
            options,
        ),
        "right" | "r" => render_views_to_png(
            mesh,
            size,
            &[("RIGHT", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), vp)],
            options,
        ),
        "left" | "l" => render_views_to_png(
            mesh,
            size,
            &[("LEFT", OrthoCam::from_dir(Vec3::new(1.0, 0.0, 0.0), Vec3::Z), vp)],
            options,
        ),
        "top" | "t" => render_views_to_png(
            mesh,
            size,
            &[("TOP", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), vp)],
            options,
        ),
        "iso" | "hero" => render_views_to_png(
            mesh,
            size,
            &[("ISO", OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z), vp)],
            options,
        ),
        other => Err(format!(
            "unknown render view '{other}' (expected quad|front|back|right|left|top|iso)"
        )),
    }
}

/// Render a named view (`quad`, `front`, `back`, `right`, `left`, `top`, `iso`) to a PNG file.
pub fn render_view_png(mesh: &PolyMesh, path: &Path, size: usize, view: &str) -> Result<(), String> {
    let bytes = render_view_png_bytes(mesh, size, view)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Fast 4-wide SIMD screen-space ambient occlusion (cavity darkening) + outer/step depth silhouette pass.
fn apply_ssao_and_silhouettes(fb: &mut Framebuffer, vp: (i32, i32, i32, i32)) {
    let x0 = (vp.0 + 1).max(1) as usize;
    let x1 = (vp.2 - 1).min(fb.w as i32 - 1) as usize;
    let y0 = (vp.1 + 1).max(1) as usize;
    let y1 = (vp.3 - 1).min(fb.h as i32 - 1) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let w = fb.w;
    let zbuf = &fb.zbuf;
    let v_1_5 = F32x4::splat(1.5);
    let v_045 = F32x4::splat(0.045);
    let v_0025 = F32x4::splat(0.0025);
    let v_zero = F32x4::splat(0.0);
    let v_one = F32x4::splat(1.0);
    let v_2_8 = F32x4::splat(2.8);
    let v_032 = F32x4::splat(0.32);

    for y in y0..y1 {
        let prev = &zbuf[(y - 1) * w..y * w];
        let cur = &zbuf[y * w..(y + 1) * w];
        let next = &zbuf[(y + 1) * w..(y + 2) * w];
        let rgb_row = &mut fb.rgb[y * w * 3..(y + 1) * w * 3];
        let mut x = x0;
        while x + 4 <= x1 {
            let z = F32x4::load_slice(&cur[x..x + 4]);
            let fg = v_1_5.ge(z);
            if !fg.any() {
                x += 4;
                continue;
            }
            let n0 = F32x4::load_slice(&cur[x - 1..x + 3]);
            let n1 = F32x4::load_slice(&cur[x + 1..x + 5]);
            let n2 = F32x4::load_slice(&prev[x..x + 4]);
            let n3 = F32x4::load_slice(&next[x..x + 4]);
            let n4 = F32x4::load_slice(&prev[x - 1..x + 3]);
            let n5 = F32x4::load_slice(&prev[x + 1..x + 5]);
            let n6 = F32x4::load_slice(&next[x - 1..x + 3]);
            let n7 = F32x4::load_slice(&next[x + 1..x + 5]);

            let max_n = n0.max(n1).max(n2.max(n3)).max(n4.max(n5).max(n6.max(n7)));
            let min_n = n0.min(n1).min(n2.min(n3)).min(n4.min(n5).min(n6.min(n7)));
            let max_dz = z - min_n;
            let sil_mask = fg.and(max_n.gt(v_1_5).or(max_dz.gt(v_045)));
            let ao_mask = fg.and(max_dz.gt(v_0025));
            let any_mask = sil_mask.or(ao_mask).bitmask();
            if any_mask == 0 {
                x += 4;
                continue;
            }
            let sil_bits = sil_mask.bitmask();
            let ao_only_bits = ao_mask.bitmask() & !sil_bits;
            let factors = if ao_only_bits != 0 {
                let mut occl = v_zero;
                for nz in [n0, n1, n2, n3, n4, n5, n6, n7] {
                    let dz = z - nz;
                    occl = occl + F32x4::select(dz.gt(v_0025), dz, v_zero);
                }
                (v_one - (occl * v_2_8).min(v_032)).to_array()
            } else {
                [1.0; 4]
            };
            for (lane, &factor) in factors.iter().enumerate() {
                let bit = 1u8 << lane;
                if (sil_bits & bit) != 0 {
                    let ci = (x + lane) * 3;
                    rgb_row[ci] = ((rgb_row[ci] as u16 * 3 + 150) >> 3) as u8;
                    rgb_row[ci + 1] = ((rgb_row[ci + 1] as u16 * 3 + 190) >> 3) as u8;
                    rgb_row[ci + 2] = ((rgb_row[ci + 2] as u16 * 3 + 260) >> 3) as u8;
                } else if (ao_only_bits & bit) != 0 {
                    let ci = (x + lane) * 3;
                    rgb_row[ci] = (rgb_row[ci] as f32 * factor) as u8;
                    rgb_row[ci + 1] = (rgb_row[ci + 1] as f32 * factor) as u8;
                    rgb_row[ci + 2] = (rgb_row[ci + 2] as f32 * factor) as u8;
                }
            }
            x += 4;
        }
        while x < x1 {
            let z = cur[x];
            if z > 1.5 {
                x += 1;
                continue;
            }
            let n0 = cur[x - 1];
            let n1 = cur[x + 1];
            let n2 = prev[x];
            let n3 = next[x];
            let n4 = prev[x - 1];
            let n5 = prev[x + 1];
            let n6 = next[x - 1];
            let n7 = next[x + 1];
            let max_n = n0.max(n1).max(n2.max(n3)).max(n4.max(n5).max(n6.max(n7)));
            let min_n = n0.min(n1).min(n2.min(n3)).min(n4.min(n5).min(n6.min(n7)));
            let max_dz = z - min_n;
            if max_n > 1.5 || max_dz > 0.045 {
                let ci = x * 3;
                rgb_row[ci] = ((rgb_row[ci] as u16 * 3 + 150) >> 3) as u8;
                rgb_row[ci + 1] = ((rgb_row[ci + 1] as u16 * 3 + 190) >> 3) as u8;
                rgb_row[ci + 2] = ((rgb_row[ci + 2] as u16 * 3 + 260) >> 3) as u8;
            } else if max_dz > 0.0025 {
                let mut occl = 0.0f32;
                for nz in [n0, n1, n2, n3, n4, n5, n6, n7] {
                    let dz = z - nz;
                    if dz > 0.0025 {
                        occl += dz;
                    }
                }
                let factor = 1.0 - (occl * 2.8).min(0.32);
                let ci = x * 3;
                rgb_row[ci] = (rgb_row[ci] as f32 * factor) as u8;
                rgb_row[ci + 1] = (rgb_row[ci + 1] as f32 * factor) as u8;
                rgb_row[ci + 2] = (rgb_row[ci + 2] as f32 * factor) as u8;
            }
            x += 1;
        }
    }
}

const fn rev_bits(val: u32, n: u8) -> u16 {
    let mut rev = 0u32;
    let mut i = 0u8;
    while i < n {
        if (val >> (n - 1 - i)) & 1 != 0 {
            rev |= 1 << i;
        }
        i += 1;
    }
    rev as u16
}

const FIXED_LIT_LUT: [(u16, u8); 288] = {
    let mut t = [(0u16, 0u8); 288];
    let mut s = 0usize;
    while s < 288 {
        let (code, bits) = if s <= 143 {
            (0x30 + s as u32, 8u8)
        } else if s <= 255 {
            (0x190 + (s - 144) as u32, 9u8)
        } else if s <= 279 {
            ((s - 256) as u32, 7u8)
        } else {
            (0xC0 + (s - 280) as u32, 8u8)
        };
        t[s] = (rev_bits(code, bits), bits);
        s += 1;
    }
    t
};

const FIXED_DIST5_LUT: [u16; 32] = {
    let mut t = [0u16; 32];
    let mut d = 0usize;
    while d < 32 {
        t[d] = rev_bits(d as u32, 5);
        d += 1;
    }
    t
};

const FIXED_LEN_LUT: [(u16, u8, u8); 259] = {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
        115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    let mut t = [(0u16, 0u8, 0u8); 259];
    let mut len = 3usize;
    while len <= 258 {
        let mut li = 0usize;
        while li + 1 < 29 && (LEN_BASE[li + 1] as usize) <= len {
            li += 1;
        }
        t[len] = (257 + li as u16, LEN_EXTRA[li], (len - LEN_BASE[li] as usize) as u8);
        len += 1;
    }
    t
};

#[inline(always)]
fn match_len_word(raw: &[u8], i: usize, dist: usize, max_len: usize) -> usize {
    let src = i - dist;
    let mut l = 3usize;
    if dist >= 8 {
        while l + 8 <= max_len {
            let a = u64::from_ne_bytes(
                raw[i + l..i + l + 8]
                    .try_into()
                    .expect("slice length is 8 bytes"),
            );
            let b = u64::from_ne_bytes(
                raw[src + l..src + l + 8]
                    .try_into()
                    .expect("slice length is 8 bytes"),
            );
            if a != b {
                let diff = a ^ b;
                #[cfg(target_endian = "little")]
                let eq = (diff.trailing_zeros() >> 3) as usize;
                #[cfg(target_endian = "big")]
                let eq = (diff.leading_zeros() >> 3) as usize;
                return l + eq;
            }
            l += 8;
        }
    } else if dist == 1 {
        let b0 = raw[i];
        let pat = u64::from_ne_bytes([b0; 8]);
        while l + 8 <= max_len {
            let a = u64::from_ne_bytes(
                raw[i + l..i + l + 8]
                    .try_into()
                    .expect("slice length is 8 bytes"),
            );
            if a != pat {
                let diff = a ^ pat;
                #[cfg(target_endian = "little")]
                let eq = (diff.trailing_zeros() >> 3) as usize;
                #[cfg(target_endian = "big")]
                let eq = (diff.leading_zeros() >> 3) as usize;
                return l + eq;
            }
            l += 8;
        }
    }
    while l < max_len && raw[i + l] == raw[src + l] {
        l += 1;
    }
    l
}

#[inline(always)]
fn dist_code_fast(dist: usize) -> (u32, u8, u32) {
    // Exact O(1) RFC 1951 distance code via leading_zeros (for dist in 1..=32768)
    let d = (dist - 1) as u32;
    if d < 4 {
        (d, 0, 0)
    } else {
        let msb = 31 - d.leading_zeros();
        let extra = (msb - 1) as u8;
        let code = (msb << 1) + ((d >> extra) & 1);
        let rem = d & ((1u32 << extra) - 1);
        (code, extra, rem)
    }
}

struct BitWriter {
    out: Vec<u8>,
    bitbuf: u64,
    bitcnt: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bitbuf: 0,
            bitcnt: 0,
        }
    }
    #[inline(always)]
    fn write_bits_lsb(&mut self, val: u32, n: u8) {
        self.bitbuf |= (val as u64) << self.bitcnt;
        self.bitcnt += n;
        if self.bitcnt >= 32 {
            self.out.extend_from_slice(&(self.bitbuf as u32).to_le_bytes());
            self.bitbuf >>= 32;
            self.bitcnt -= 32;
        }
    }
    #[inline(always)]
    fn write_bits_msb(&mut self, val: u32, n: u8) {
        if n == 5 && val < 32 {
            self.write_bits_lsb(FIXED_DIST5_LUT[val as usize] as u32, 5);
        } else {
            self.write_bits_lsb(rev_bits(val, n) as u32, n);
        }
    }
    #[inline(always)]
    fn write_fixed_lit(&mut self, sym: u16) {
        let (code, bits) = FIXED_LIT_LUT[sym as usize];
        self.write_bits_lsb(code as u32, bits);
    }
    #[inline(always)]
    fn write_match(&mut self, len: usize, dist: usize) {
        let (sym, l_extra, l_rem) = FIXED_LEN_LUT[len];
        self.write_fixed_lit(sym);
        if l_extra > 0 {
            self.write_bits_lsb(l_rem as u32, l_extra);
        }
        let (di, d_extra, d_rem) = dist_code_fast(dist);
        self.write_bits_msb(di, 5);
        if d_extra > 0 {
            self.write_bits_lsb(d_rem, d_extra);
        }
    }
    fn finish(mut self) -> Vec<u8> {
        while self.bitcnt >= 8 {
            self.out.push((self.bitbuf & 0xFF) as u8);
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
        }
        if self.bitcnt > 0 {
            self.out.push((self.bitbuf & 0xFF) as u8);
        }
        self.out
    }
}

/// Zero-dependency pure-Rust L1-streaming PNG encoder (2-row ring buffer = ~3 KB instead of 786 KB!).
/// Combines PNG Sub-filter + RFC 1951 Fixed-Huffman LZ77/RLE + incremental Adler-32 in one L1-hot pass.
fn encode_png(fb: &Framebuffer) -> Vec<u8> {
    encode_png_slices(fb.w, fb.h, &fb.rgb, &fb.alpha)
}

fn encode_png_slices(fb_w: usize, fb_h: usize, fb_rgb: &[u8], fb_alpha: &[u8]) -> Vec<u8> {
    let (w, h) = (fb_w as u32, fb_h as u32);
    let channels = if fb_alpha.is_empty() { 3 } else { 4 };
    let row_len = fb_w * channels;
    let stride = 1 + row_len;
    let raw_len = (h as usize) * stride;
    let check_stride = stride <= 32768;

    let mut cur_row = vec![0u8; stride];
    let mut prev_row = vec![0u8; stride];

    let mut bw = BitWriter::new(raw_len / 6 + 64);
    bw.out.push(0x78); // zlib CMF
    bw.out.push(0x01); // zlib FLG (0x7801 % 31 == 0)
    bw.write_bits_lsb(1, 1); // BFINAL = 1
    bw.write_bits_lsb(1, 2); // BTYPE = 01 (Fixed Huffman)

    const ADLER_MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;

    for y in 0..(h as usize) {
        // 1. Sub-filter scanline into L1-resident `cur_row`
        cur_row[0] = 1u8;
        let start = y * fb_w;
        let rgb = &fb_rgb[start * 3..(start + fb_w) * 3];
        if channels == 4 {
            let mut left = [0; 4];
            for (x, dst) in cur_row[1..].chunks_exact_mut(4).enumerate() {
                let a = fb_alpha[start + x];
                let i = 3 * x;
                let pixel = if a == 0 { [0; 4] } else { [rgb[i], rgb[i + 1], rgb[i + 2], a] };
                for i in 0..4 {
                    dst[i] = pixel[i].wrapping_sub(left[i]);
                }
                left = pixel;
            }
        } else {
            cur_row[1..4].copy_from_slice(&rgb[..3]);
            for ((d, &cur), &left) in cur_row[4..].iter_mut().zip(&rgb[3..]).zip(rgb) {
                *d = cur.wrapping_sub(left);
            }
        }

        // 2. Incremental 8x-unrolled Adler-32 directly from L1 cache
        for chunk in cur_row.chunks(5552) {
            let mut iter = chunk.chunks_exact(8);
            for c in &mut iter {
                let b0 = c[0] as u32;
                let b1 = c[1] as u32;
                let b2 = c[2] as u32;
                let b3 = c[3] as u32;
                let b4 = c[4] as u32;
                let b5 = c[5] as u32;
                let b6 = c[6] as u32;
                let b7 = c[7] as u32;
                s2 += s1 * 8 + b0 * 8 + b1 * 7 + b2 * 6 + b3 * 5 + b4 * 4 + b5 * 3 + b6 * 2 + b7;
                s1 += b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
            }
            for &b in iter.remainder() {
                s1 += b as u32;
                s2 += s1;
            }
            s1 %= ADLER_MOD;
            s2 %= ADLER_MOD;
        }

        // 3. Deflate `cur_row` directly from L1 cache (RLE dist=1 + prev-scanline dist=stride)
        let has_prev = y > 0 && check_stride;
        let mut i = 0usize;
        while i < stride {
            let b0 = cur_row[i];
            if b0 == 0 && i >= 1 && cur_row[i - 1] == 0 && i + 3 <= stride && cur_row[i + 1] == 0 && cur_row[i + 2] == 0 {
                let mut end = i + 3;
                while end + 8 <= stride
                    && u64::from_ne_bytes(
                        cur_row[end..end + 8]
                            .try_into()
                            .expect("slice length is 8 bytes"),
                    ) == 0
                {
                    end += 8;
                }
                while end < stride && cur_row[end] == 0 {
                    end += 1;
                }
                let mut rem = end - i;
                while rem >= 258 {
                    bw.write_match(258, 1);
                    rem -= 258;
                }
                if rem >= 3 {
                    bw.write_match(rem, 1);
                } else {
                    for _ in 0..rem {
                        bw.write_fixed_lit(0);
                    }
                }
                i = end;
                continue;
            }
            let max_len = (stride - i).min(258);
            if max_len >= 3 {
                let b1 = cur_row[i + 1];
                let b2 = cur_row[i + 2];
                if i >= 1 && b0 == cur_row[i - 1] && b0 == b1 && b0 == b2 {
                    let l = match_len_word(&cur_row, i, 1, max_len);
                    bw.write_match(l, 1);
                    i += l;
                    continue;
                }
                if has_prev && prev_row[i] == b0 && prev_row[i + 1] == b1 && prev_row[i + 2] == b2 {
                    let mut l = 3usize;
                    while l + 8 <= max_len {
                        let a = u64::from_ne_bytes(
                            cur_row[i + l..i + l + 8]
                                .try_into()
                                .expect("slice length is 8 bytes"),
                        );
                        let b = u64::from_ne_bytes(
                            prev_row[i + l..i + l + 8]
                                .try_into()
                                .expect("slice length is 8 bytes"),
                        );
                        if a != b {
                            let diff = a ^ b;
                            #[cfg(target_endian = "little")]
                            let eq = (diff.trailing_zeros() >> 3) as usize;
                            #[cfg(target_endian = "big")]
                            let eq = (diff.leading_zeros() >> 3) as usize;
                            l += eq;
                            break;
                        }
                        l += 8;
                    }
                    while l < max_len && cur_row[i + l] == prev_row[i + l] {
                        l += 1;
                    }
                    bw.write_match(l, stride);
                    i += l;
                    continue;
                }
            }
            bw.write_fixed_lit(b0 as u16);
            i += 1;
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }

    bw.write_fixed_lit(256); // End of block
    let mut zlib = bw.finish();
    let adler = (s2 << 16) | s1;
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]); // PNG signature

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = if channels == 4 { 6 } else { 2 }; // RGBA or RGB
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let crc = crc32(tag, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Render a crisp vector 1200x900 orthographic + isometric SVG technical blueprint into a String
/// (using metres for dimension labels).
pub fn render_blueprint_svg_string(mesh: &PolyMesh, title: &str) -> Result<String, String> {
    render_blueprint_svg_string_with_unit(mesh, title, crate::units::Unit::Meter)
}

/// Render a crisp vector 1200x900 orthographic + isometric SVG technical blueprint into a String,
/// labeling dimensions and volume with `unit`.
pub fn render_blueprint_svg_string_with_unit(
    mesh: &PolyMesh,
    title: &str,
    unit: crate::units::Unit,
) -> Result<String, String> {
    let unit_sym = unit.symbol();
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot draw blueprint of empty mesh".into());
    }
    let inv = crate::invariants::MeshInvariants::compute(mesh);
    let bb = mesh.aabb();
    let sz = bb.size();

    // Collect crisp feature edges in deterministic lexicographic order (dihedral > 22 deg or boundary)
    let face_normals: Vec<Vec3> = (0..mesh.faces.len()).map(|fi| mesh.face_normal(fi)).collect();
    let mut edge_runs: Vec<(u64, u32)> = Vec::with_capacity(mesh.faces.len() * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                edge_runs.push(((lo << 32) | hi, fi as u32));
            }
        }
    }
    edge_runs.sort_unstable_by_key(|&(k, _)| k);
    let cos_thresh = 22.0f64.to_radians().cos();
    let mut feature_edges: Vec<(Vec3, Vec3)> = Vec::new();
    // Smooth manifold edges with their two face normals: drawn per view where they form the
    // outline (one face toward the viewer, one away), so spheres and cylinder sides show (#188).
    let mut smooth_edges: Vec<(Vec3, Vec3, Vec3, Vec3)> = Vec::new();
    let mut ei = 0usize;
    while ei < edge_runs.len() {
        let key = edge_runs[ei].0;
        let mut ej = ei + 1;
        while ej < edge_runs.len() && edge_runs[ej].0 == key {
            ej += 1;
        }
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        if ej - ei != 2 || face_normals[edge_runs[ei].1 as usize].dot(face_normals[edge_runs[ei + 1].1 as usize]) < cos_thresh {
            feature_edges.push((mesh.verts[u], mesh.verts[v]));
        } else {
            smooth_edges.push((
                mesh.verts[u],
                mesh.verts[v],
                face_normals[edge_runs[ei].1 as usize],
                face_normals[edge_runs[ei + 1].1 as usize],
            ));
        }
        ei = ej;
    }

    let w = 1200.0f64;
    let h = 900.0f64;
    let mut svg = String::with_capacity(feature_edges.len() * 140 + 4096);
    svg.push_str(&format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="1200" height="900">
<rect width="{w}" height="{h}" fill="#f8fafc"/>
<rect x="20" y="20" width="1160" height="860" fill="none" stroke="#1e293b" stroke-width="2"/>
<line x1="600" y1="20" x2="600" y2="880" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<line x1="20" y1="450" x2="1180" y2="450" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<defs><marker id="arr" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/></marker></defs>
"##
    ));

    type BlueprintView<'a> = (&'a str, OrthoCam, (f64, f64, f64, f64), Option<(f64, f64)>);
    let views: [BlueprintView<'_>; 4] = [
        ("FRONT (X-Z)", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), (20.0, 20.0, 580.0, 430.0), Some((sz.x, sz.z))),
        ("RIGHT (Y-Z)", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), (600.0, 20.0, 580.0, 430.0), Some((sz.y, sz.z))),
        ("TOP (X-Y)", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), (20.0, 450.0, 580.0, 430.0), Some((sz.x, sz.y))),
        ("ISOMETRIC 3/4", OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z), (600.0, 450.0, 580.0, 340.0), None),
    ];

    for (label, cam, (vx, vy, vw, vh), dims) in &views {
        let (u_min, u_max, v_min, v_max, _, _) = project_view_bounds(&mesh.verts, cam);
        let u_mid = 0.5 * (u_min + u_max);
        let v_mid = 0.5 * (v_min + v_max);
        let u_span = (u_max - u_min).max(1e-4);
        let v_span = (v_max - v_min).max(1e-4);
        let avail_w = if dims.is_some() { vw - 120.0 } else { vw - 50.0 };
        let avail_h = if dims.is_some() { vh - 105.0 } else { vh - 60.0 };
        let scale = (avail_w.max(40.0) / u_span).min(avail_h.max(40.0) / v_span);
        let cx = vx + if dims.is_some() { 0.46 * vw } else { 0.5 * vw };
        let cy = vy + if dims.is_some() { 0.48 * vh } else { 0.52 * vh };

        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-family="ui-monospace, Menlo, monospace" font-size="13" font-weight="700" fill="#475569">{label}</text>"##,
            vx + 16.0,
            vy + 26.0
        ));
        svg.push('\n');

        // Dimensions span the whole projected model, not only the lines drawn (#188).
        let min_x = cx + (u_min - u_mid) * scale;
        let max_x = cx + (u_max - u_mid) * scale;
        let min_y = cy - (v_max - v_mid) * scale;
        let max_y = cy - (v_min - v_mid) * scale;

        let silhouette = smooth_edges.iter().filter_map(|&(a, b, n1, n2)| {
            let (s1, s2) = (n1.dot(cam.fwd), n2.dot(cam.fwd));
            ((s1 > 1e-9 && s2 <= 1e-9) || (s2 > 1e-9 && s1 <= 1e-9) || (s1 < -1e-9 && s2 >= -1e-9) || (s2 < -1e-9 && s1 >= -1e-9))
                .then_some((a, b))
        });
        let view_edges: Vec<(Vec3, Vec3)> = feature_edges.iter().copied().chain(silhouette).collect();

        svg.push_str(r##"<g stroke="#0f172a" stroke-width="1.35" stroke-linecap="round">"##);
        for &(a, b) in &view_edges {
            let x0 = cx + (a.dot(cam.right) - u_mid) * scale;
            let y0 = cy - (a.dot(cam.up) - v_mid) * scale;
            let x1 = cx + (b.dot(cam.right) - u_mid) * scale;
            let y1 = cy - (b.dot(cam.up) - v_mid) * scale;
            if (x1 - x0).hypot(y1 - y0) > 0.3 {
                svg.push_str(&format!(
                    r#"<line x1="{x0:.2}" y1="{y0:.2}" x2="{x1:.2}" y2="{y1:.2}"/>"#
                ));
            }
        }
        svg.push_str("</g>\n");

        // Automatic engineering dimension callouts on orthographic views
        if let Some((dim_h, dim_v)) = dims {
            if min_x.is_finite() {
                let dy = max_y + 24.0;
                svg.push_str(&format!(
                    r##"<g stroke="#2563eb" stroke-width="1.1" fill="#2563eb" font-family="ui-monospace, Menlo, monospace" font-size="12">
<line x1="{min_x:.1}" y1="{max_y:.1}" x2="{min_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{max_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{min_x:.1}" y1="{dy:.1}" x2="{max_x:.1}" y2="{dy:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" text-anchor="middle" stroke="none">{dim_h:.3} {unit_sym}</text>
"##,
                    dy + 5.0, dy + 5.0, 0.5 * (min_x + max_x), dy + 16.0
                ));
                let dx = max_x + 24.0;
                svg.push_str(&format!(
                    r##"<line x1="{max_x:.1}" y1="{min_y:.1}" x2="{:.1}" y2="{min_y:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{:.1}" y2="{max_y:.1}" stroke-opacity="0.45"/>
<line x1="{dx:.1}" y1="{min_y:.1}" x2="{dx:.1}" y2="{max_y:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" stroke="none">{dim_v:.3} {unit_sym}</text>
</g>
"##,
                    dx + 5.0, dx + 5.0, dx + 8.0, 0.5 * (min_y + max_y) + 4.0
                ));
            }
        }
    }

    // ISO Engineering Title Block
    let wt_str = if inv.watertight && inv.non_manifold_edges == 0 { "WATERTIGHT (NM=0)" } else { "NON-MANIFOLD" };
    let esc_title = title.replace('&', "&amp;").replace('<', "&lt;");
    let version = env!("CARGO_PKG_VERSION");
    svg.push_str(&format!(
        r##"<g font-family="ui-monospace, Menlo, monospace">
<rect x="615" y="795" width="555" height="75" fill="#ffffff" stroke="#1e293b" stroke-width="1.5"/>
<line x1="615" y1="825" x2="1170" y2="825" stroke="#1e293b" stroke-width="1"/>
<line x1="900" y1="825" x2="900" y2="870" stroke="#1e293b" stroke-width="1"/>
<text x="628" y="815" font-size="14" font-weight="700" fill="#0f172a">PART: {esc_title}</text>
<text x="1158" y="815" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">SCULTA v{version} CAD</text>
<text x="628" y="844" font-size="11" fill="#334155">SIZE: {:.3} x {:.3} x {:.3} {unit_sym}</text>
<text x="628" y="861" font-size="11" fill="#334155">VOL:  {:.4} {unit_sym}^3  |  GENUS: {}</text>
<text x="912" y="844" font-size="11" fill="#334155">MESH: V={} F={}</text>
<text x="912" y="861" font-size="11" font-weight="700" fill="#059669">{wt_str}</text>
</g>
</svg>
"##,
        sz.x, sz.y, sz.z, inv.volume, inv.genus, inv.verts, inv.faces
    ));
    Ok(svg)
}

/// Export a crisp vector 1200x900 orthographic + isometric SVG technical blueprint to disk (in metres).
pub fn write_blueprint_svg(mesh: &PolyMesh, title: &str, path: &Path) -> Result<(), String> {
    write_blueprint_svg_with_unit(mesh, title, path, crate::units::Unit::Meter)
}

/// Export a crisp vector 1200x900 orthographic + isometric SVG technical blueprint to disk,
/// labeling dimensions and volume with `unit`.
pub fn write_blueprint_svg_with_unit(
    mesh: &PolyMesh,
    title: &str,
    path: &Path,
    unit: crate::units::Unit,
) -> Result<(), String> {
    let svg = render_blueprint_svg_string_with_unit(mesh, title, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut bw = BufWriter::new(f);
    bw.write_all(svg.as_bytes()).map_err(|e| e.to_string())?;
    bw.flush().map_err(|e| e.to_string())
}

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(test)]
mod camera_tests {
    use super::*;
    use crate::primitives::make_box;

    #[test]
    fn simd_ssao_matches_scalar_reference_bit_for_bit() {
        let mut mesh = crate::primitives::make_sphere(1.0, 24, 16, 0);
        let bar = make_box(2.4, 0.4, 0.4, 1);
        mesh.append_mesh(&bar);
        render_quad_png_bytes(&mesh, 256).unwrap();

        let (w, h, zbuf, base_rgb) = RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            (fb.w, fb.h, fb.zbuf.clone(), vec![180u8; fb.rgb.len()])
        });
        let mut fb_simd = Framebuffer {
            w,
            h,
            rgb: base_rgb.clone(),
            alpha: Vec::new(),
            zbuf: zbuf.clone(),
        };
        let mut fb_scalar = Framebuffer {
            w,
            h,
            rgb: base_rgb,
            alpha: Vec::new(),
            zbuf,
        };
        let vp = (0, 0, w as i32, h as i32);
        apply_ssao_and_silhouettes(&mut fb_simd, vp);

        // Scalar reference pass across the entire viewport
        for y in 1..(h - 1) {
            let prev = &fb_scalar.zbuf[(y - 1) * w..y * w];
            let cur = &fb_scalar.zbuf[y * w..(y + 1) * w];
            let next = &fb_scalar.zbuf[(y + 1) * w..(y + 2) * w];
            let rgb_row = &mut fb_scalar.rgb[y * w * 3..(y + 1) * w * 3];
            for x in 1..(w - 1) {
                let z = cur[x];
                if z > 1.5 {
                    continue;
                }
                let ns = [
                    cur[x - 1],
                    cur[x + 1],
                    prev[x],
                    next[x],
                    prev[x - 1],
                    prev[x + 1],
                    next[x - 1],
                    next[x + 1],
                ];
                let max_n = ns.into_iter().fold(f32::NEG_INFINITY, f32::max);
                let min_n = ns.into_iter().fold(f32::INFINITY, f32::min);
                let max_dz = z - min_n;
                let ci = x * 3;
                if max_n > 1.5 || max_dz > 0.045 {
                    rgb_row[ci] = ((rgb_row[ci] as u16 * 3 + 150) >> 3) as u8;
                    rgb_row[ci + 1] = ((rgb_row[ci + 1] as u16 * 3 + 190) >> 3) as u8;
                    rgb_row[ci + 2] = ((rgb_row[ci + 2] as u16 * 3 + 260) >> 3) as u8;
                } else if max_dz > 0.0025 {
                    let mut occl = 0.0f32;
                    for nz in ns {
                        let dz = z - nz;
                        if dz > 0.0025 {
                            occl += dz;
                        }
                    }
                    let factor = 1.0 - (occl * 2.8).min(0.32);
                    rgb_row[ci] = (rgb_row[ci] as f32 * factor) as u8;
                    rgb_row[ci + 1] = (rgb_row[ci + 1] as f32 * factor) as u8;
                    rgb_row[ci + 2] = (rgb_row[ci + 2] as f32 * factor) as u8;
                }
            }
        }
        assert_eq!(fb_simd.rgb, fb_scalar.rgb);
    }
    #[test]
    fn quad_panels_swap_only_when_edge_on() {
        let labels = |extents: Vec3| {
            quad_view_specs(extents, 512)
                .iter()
                .map(|v| v.0)
                .collect::<Vec<_>>()
        };
        // Balanced part: the conventional sheet, unchanged.
        assert_eq!(labels(Vec3::new(1.0, 1.0, 1.0)), ["F", "R", "T", "ISO"]);
        // Exactly 8:1 is not past the threshold.
        assert_eq!(labels(Vec3::new(8.0, 8.0, 1.0)), ["F", "R", "T", "ISO"]);
        // Flat plate: F and R look at the edge, T sees the face.
        assert_eq!(
            labels(Vec3::new(10.0, 10.0, 0.1)),
            ["ISO-B", "ISO-L", "T", "ISO"]
        );
        // Long rod along X: F and T are strips, R sees the square end.
        assert_eq!(
            labels(Vec3::new(8.0, 0.4, 0.4)),
            ["ISO-B", "R", "ISO-L", "ISO"]
        );
        // Tall thin wall: R and T look at the edge, F sees the face.
        assert_eq!(
            labels(Vec3::new(10.0, 0.1, 5.0)),
            ["F", "ISO-B", "ISO-L", "ISO"]
        );
        // Degenerate extents keep the conventional panels.
        assert_eq!(labels(Vec3::ZERO), ["F", "R", "T", "ISO"]);
        assert!(quad_panel_edge_on(10.0, 0.0));
        assert!(!quad_panel_edge_on(0.0, 0.0));
        // The swapped sheet still renders a valid PNG.
        let plate = make_box(10.0, 10.0, 0.1, 1);
        let png = render_quad_png_bytes(&plate, 256).unwrap();
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(png.len() > 1500, "quad png too small ({} bytes)", png.len());
    }

    #[test]
    fn camera_rgb_options_support_world_lighting_custom_bg_ssaa_and_clip_line() {
        let mut cube = make_box(1.0, 1.0, 1.0, 1);
        cube.rotate_deg(0.0, 0.0, 28.0);
        let camera = Camera {
            eye: [0.0, -4.5, 0.4],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            width: 120,
            height: 80,
            ortho_height: None,
            fov_y_degrees: Some(40.0),
        };
        let opts = CameraRenderOptions {
            light_rig: LightRig::World {
                key_dir: [0.5, -0.6, 0.6],
                fill_dir: [-0.5, -0.4, 0.3],
            },
            bg_top: [12, 24, 36],
            bg_bottom: [48, 60, 72],
            depth_range: Some((0.05, 50.0)),
            ssaa: 2,
            max_dim: MAX_CAMERA_DIM,
        };
        let rgb = render_camera_rgb_with_options(&cube, &camera, &opts).expect("render rgb");
        assert_eq!(rgb.len(), 120 * 80 * 3);
        // Top-left background pixel reflects custom bg_top gradient.
        assert_eq!(&rgb[0..3], &[12, 24, 36]);
        let png = encode_rgb_png(120, 80, &rgb).expect("encode png");
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png[16..24], &[0, 0, 0, 120, 0, 0, 0, 80]);

        // Huge offscreen segment clipping preserves linear depth interpolation inside viewport
        // and lands strictly inside column 0..width-1 after rounding.
        let clipped = clip_line_2d_z([-10000.0, 40.0, 0.2], [10000.0, 40.0, 0.8], (0, 0, 120, 80))
            .expect("line crosses viewport");
        assert_eq!(clipped.0[0].round() as i32, 0);
        assert_eq!(clipped.1[0].round() as i32, 119);
        assert!((clipped.0[2] - 0.5).abs() < 1e-2);
    }

    #[test]
    fn explicit_depth_range_far_clip_and_order_independence() {
        let mut red = make_box(2.0, 0.5, 2.0, 1);
        red.materials.push(crate::mesh::Material {
            name: "red".into(),
            color: [1.0, 0.0, 0.0, 1.0],
            ..Default::default()
        });
        for f in &mut red.faces {
            f.mat_id = 0;
        }
        red.translate(Vec3::new(0.0, 6.0, 0.0));

        let mut green = make_box(2.0, 0.5, 2.0, 2);
        green.materials.push(crate::mesh::Material {
            name: "green".into(),
            color: [0.0, 1.0, 0.0, 1.0],
            ..Default::default()
        });
        for f in &mut green.faces {
            f.mat_id = 0;
        }
        green.translate(Vec3::new(0.0, 4.0, 0.0));

        let cam = Camera {
            eye: [0.0; 3],
            target: [0.0, 5.0, 0.0],
            up: [0.0, 0.0, 1.0],
            width: 64,
            height: 64,
            ortho_height: None,
            fov_y_degrees: Some(60.0),
        };
        let center_px = |rgb: &[u8]| {
            let idx = (32 * 64 + 32) * 3;
            [rgb[idx], rgb[idx + 1], rgb[idx + 2]]
        };

        // Inside [1, 7], green (d=4) occludes red (d=6) regardless of submission order.
        let opts_in = CameraRenderOptions { depth_range: Some((1.0, 7.0)), ..Default::default() };
        let rgb_ab = render_parts_camera_rgb_with_options(&[&red, &green], &cam, &opts_in).unwrap();
        let rgb_ba = render_parts_camera_rgb_with_options(&[&green, &red], &cam, &opts_in).unwrap();
        assert_eq!(rgb_ab, rgb_ba);
        let px = center_px(&rgb_ab);
        assert!(px[1] > px[0] + 80, "expected green center pixel, got {px:?}");

        // Outside [1, 1.1], both boxes are far-clipped cleanly to background regardless of order.
        let opts_far = CameraRenderOptions {
            depth_range: Some((1.0, 1.1)),
            bg_top: [10, 20, 30],
            bg_bottom: [10, 20, 30],
            ..Default::default()
        };
        let far_ab = render_parts_camera_rgb_with_options(&[&red, &green], &cam, &opts_far).unwrap();
        let far_ba = render_parts_camera_rgb_with_options(&[&green, &red], &cam, &opts_far).unwrap();
        assert_eq!(far_ab, far_ba);
        assert_eq!(center_px(&far_ab), [10, 20, 30]);
    }

    #[test]
    fn multipart_render_isolates_smoothing_and_materials_and_respects_world_key_direction() {
        let mut sphere = crate::primitives::make_sphere(0.8, 20, 14, 1);
        sphere.smooth_angle_deg = Some(60.0);
        let unmat_box = make_box(0.8, 0.8, 0.8, 2);

        let mut offscreen_flat = make_box(0.5, 0.5, 0.5, 3);
        offscreen_flat.smooth_angle_deg = None;
        offscreen_flat.materials.push(crate::mesh::Material {
            name: "accent".into(),
            color: [0.9, 0.1, 0.1, 1.0],
            ..Default::default()
        });
        for f in &mut offscreen_flat.faces {
            f.mat_id = 0;
        }
        offscreen_flat.translate(Vec3::new(50.0, 0.0, 0.0));

        let cam = Camera {
            eye: [0.0, -4.0, 0.2],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            width: 96,
            height: 96,
            ortho_height: None,
            fov_y_degrees: Some(45.0),
        };
        let opts = CameraRenderOptions {
            depth_range: Some((1.0, 10.0)),
            light_rig: LightRig::World {
                key_dir: [0.0, -1.0, 0.2],
                fill_dir: [0.0, 0.0, 1.0],
            },
            ..Default::default()
        };

        // Toggling offscreen flat + material-bearing part must change 0 pixels of smooth sphere.
        let s_only = render_parts_camera_rgb_with_options(&[&sphere], &cam, &opts).unwrap();
        let s_with = render_parts_camera_rgb_with_options(&[&offscreen_flat, &sphere], &cam, &opts).unwrap();
        assert_eq!(s_only, s_with, "offscreen flat part altered smooth sphere shading");

        // Same isolation for unmaterialed box's fallback shading.
        let b_only = render_parts_camera_rgb_with_options(&[&unmat_box], &cam, &opts).unwrap();
        let b_with = render_parts_camera_rgb_with_options(&[&offscreen_flat, &unmat_box], &cam, &opts).unwrap();
        assert_eq!(b_only, b_with, "offscreen material-bearing part altered fallback color");

        // Reversing world key light from front (-Y) to back (+Y) must darken front face of flat box.
        let opts_back = CameraRenderOptions {
            light_rig: LightRig::World {
                key_dir: [0.0, 1.0, 0.2],
                fill_dir: [0.0, 0.0, 1.0],
            },
            ..opts
        };
        let front_lit = render_camera_rgb_with_options(&unmat_box, &cam, &opts).unwrap();
        let back_lit = render_camera_rgb_with_options(&unmat_box, &cam, &opts_back).unwrap();
        let c = (48 * 96 + 48) * 3;
        assert!(
            front_lit[c] > back_lit[c] + 30,
            "world key reversal should darken flat box: front={:?}, back={:?}",
            &front_lit[c..c + 3],
            &back_lit[c..c + 3]
        );
    }

    #[test]
    fn orthographic_wide_depth_span_hides_occluded_edges_and_clips_column_zero() {
        let mut wall = make_box(8.0, 0.2, 5.0, 1);
        wall.translate(Vec3::new(0.0, 5.0, 0.0));
        let mut hidden = make_box(2.0, 0.5, 2.0, 2);
        hidden.translate(Vec3::new(0.0, 7.0, 0.0));
        let cam = Camera {
            eye: [0.0; 3],
            target: [0.0, 5.0, 0.0],
            up: [0.0, 0.0, 1.0],
            width: 96,
            height: 64,
            ortho_height: Some(4.0),
            fov_y_degrees: None,
        };
        let opts = CameraRenderOptions {
            depth_range: Some((1.0, 10_000.0)),
            ..Default::default()
        };
        let wall_only = render_parts_camera_rgb_with_options(&[&wall], &cam, &opts).unwrap();
        let wall_and_hidden =
            render_parts_camera_rgb_with_options(&[&wall, &hidden], &cam, &opts).unwrap();
        assert_eq!(wall_only, wall_and_hidden, "hidden box bled through opaque wall in ortho");

        // Extreme orthographic depth span (10^7) must still hide occluded background edges.
        let opts_huge = CameraRenderOptions {
            depth_range: Some((1.0, 10_000_000.0)),
            ..Default::default()
        };
        let huge_only = render_parts_camera_rgb_with_options(&[&wall], &cam, &opts_huge).unwrap();
        let huge_both =
            render_parts_camera_rgb_with_options(&[&wall, &hidden], &cam, &opts_huge).unwrap();
        assert_eq!(huge_only, huge_both, "hidden box bled through at 10^7 ortho depth span");

        // Top horizontal edge of the wide orthographic box crosses column 0 -> must draw column 0.
        let mut wide = make_box(20.0, 1.0, 2.0, 3);
        wide.translate(Vec3::new(0.0, 5.0, 0.0));
        let wide_rgb = render_camera_rgb_with_options(
            &wide,
            &cam,
            &CameraRenderOptions { depth_range: Some((1.0, 10.0)), ..Default::default() },
        )
        .unwrap();
        // Top silhouette of z=+1 sits at y = 32 - 1 * (64/4) = 16; column 0 should be dark edge/silhouette, not bright fill.
        let row_edge = (16 * 96) * 3;
        let row_fill = (32 * 96) * 3;
        assert!(
            wide_rgb[row_edge] < wide_rgb[row_fill],
            "column 0 top edge missing: edge={:?}, fill={:?}",
            &wide_rgb[row_edge..row_edge + 3],
            &wide_rgb[row_fill..row_fill + 3]
        );

        // Alternating transparent preview and RGB render on the same thread leaves no stale alpha state.
        let trans_png = render_view_png_with_options(
            &wall,
            64,
            "quad",
            PreviewOptions { transparent: true, hide_labels: true },
        )
        .unwrap();
        assert_eq!(trans_png[25], 6, "expected RGBA PNG");
        let after_rgb = render_parts_camera_rgb_with_options(&[&wall], &cam, &opts).unwrap();
        assert_eq!(wall_only, after_rgb);
    }

    #[test]
    fn perspective_far_depth_precision_is_order_independent_under_tiny_near_plane() {
        let mut wall = make_box(20.0, 0.2, 20.0, 1);
        wall.materials.push(crate::mesh::Material {
            name: "red".into(),
            color: [1.0, 0.0, 0.0, 1.0],
            ..Default::default()
        });
        for f in &mut wall.faces {
            f.mat_id = 0;
        }
        wall.translate(Vec3::new(0.0, 80.0, 0.0));

        let mut behind = make_box(10.0, 0.2, 10.0, 2);
        behind.materials.push(crate::mesh::Material {
            name: "green".into(),
            color: [0.0, 1.0, 0.0, 1.0],
            ..Default::default()
        });
        for f in &mut behind.faces {
            f.mat_id = 0;
        }
        behind.translate(Vec3::new(0.0, 81.0, 0.0));

        let mut floor = make_box(40.0, 200.0, 0.2, 3);
        floor.translate(Vec3::new(0.0, 50.0, -5.0));

        let cam = Camera {
            eye: [0.0; 3],
            target: [0.0, 80.0, 0.0],
            up: [0.0, 0.0, 1.0],
            width: 128,
            height: 96,
            ortho_height: None,
            fov_y_degrees: Some(45.0),
        };
        let opts = CameraRenderOptions {
            depth_range: Some((0.0001, 105.0)),
            light_rig: LightRig::World {
                key_dir: [0.0, -1e250, 0.0],
                fill_dir: [0.0, 0.0, 1e250],
            },
            ..Default::default()
        };
        let rgb_wb =
            render_parts_camera_rgb_with_options(&[&floor, &wall, &behind], &cam, &opts).unwrap();
        let rgb_bw =
            render_parts_camera_rgb_with_options(&[&floor, &behind, &wall], &cam, &opts).unwrap();
        assert_eq!(rgb_wb, rgb_bw, "opaque far occlusion depended on part submission order");
        let c = (48 * 128 + 64) * 3;
        assert!(
            u16::from(rgb_wb[c]) > u16::from(rgb_wb[c + 1]) + 80,
            "expected red wall at center, got {:?}",
            &rgb_wb[c..c + 3]
        );
    }
}
