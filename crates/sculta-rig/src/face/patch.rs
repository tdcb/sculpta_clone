//! Flat patches laid on a surface: polar patches (stickers, the mouth's parts), the ray-cast `lay`, eye domes (a UV sphere
//! in Blender's vertex order), the open mouth's design. Ported from the face section of the host's build script.
use crate::fit::linspace;
use crate::geom::Bvh;
use glam::{DVec3, Vec3};
use std::f64::consts::PI;

pub type P2 = [f64; 2];
pub type Faces = Vec<Vec<usize>>;

/// A surface to ray-cast against, from polygons as the host's BVH tree sees them: float32 vertices, a quad split into two
/// triangles along the diagonal its loop-triangle rule picks.
pub struct Surface {
    bvh: Bvh,
}

impl Surface {
    pub fn new(verts: &[DVec3], faces: &[Vec<usize>]) -> Surface {
        let v: Vec<Vec3> = verts.iter().map(|p| p.as_vec3()).collect();
        let mut tris: Vec<[u32; 3]> = vec![];
        for f in faces {
            let i = |k: usize| f[k] as u32;
            match f.len() {
                0..=2 => {}
                4 => {
                    // is_quad_flip_v3_first_third_fast: the 0-2 diagonal runs outside a concave quad
                    let (v1, v2, v3, v4) = (v[f[0]], v[f[1]], v[f[2]], v[f[3]]);
                    let (d12, d13, d14) = (v2 - v1, v3 - v1, v4 - v1);
                    if d12.cross(d13).dot(d14.cross(d13)) > 0.0 {
                        tris.push([i(0), i(1), i(3)]);
                        tris.push([i(1), i(2), i(3)]);
                    } else {
                        tris.push([i(0), i(1), i(2)]);
                        tris.push([i(0), i(2), i(3)]);
                    }
                }
                n => tris.extend((1..n - 1).map(|k| [i(0), i(k), i(k + 1)])),
            }
        }
        Surface {
            bvh: Bvh::new(&v, &tris),
        }
    }

    /// First hit of the ray within `max` (`BVHTree.ray_cast`: float32, either face); the hit point.
    pub fn ray(&self, o: DVec3, d: DVec3, max: f64) -> Option<DVec3> {
        let (o, d) = (o.as_vec3(), d.as_vec3().normalize());
        let (t, _) = self.bvh.ray(o, d, max as f32)?;
        Some((o + d * t).as_dvec3())
    }
}

/// `numpy.round`/`round` of the host's patch sizes (half to even).
fn round(x: f64) -> usize {
    x.round_ties_even() as usize
}

/// polar_patch's ring radii (outline = 1) and points per ring, inside out.
pub fn ring_sizes(rings: usize, segments: usize, taper: bool) -> (Vec<f64>, Vec<usize>) {
    let f: Vec<f64> = (1..=rings)
        .map(|k| (k as f64 / rings as f64).powf(0.8))
        .collect();
    let counts = f
        .iter()
        .map(|&r| {
            if taper {
                round(segments as f64 * r).max(6)
            } else {
                segments
            }
        })
        .collect();
    (f, counts)
}

/// Each polar_patch point's ring radius (0 at the centre, 1 on the outline).
pub fn patch_radius(rings: usize, segments: usize, taper: bool) -> Vec<f64> {
    let (f, counts) = ring_sizes(rings, segments, taper);
    let mut out = vec![0.0];
    for (r, n) in f.iter().zip(&counts) {
        out.extend(std::iter::repeat_n(*r, *n));
    }
    out
}

/// 0 at a polar patch's rim, 1 at its centre: a round dome over it.
pub fn dome_lift(rings: usize, segments: usize, taper: bool) -> Vec<f64> {
    patch_radius(rings, segments, taper)
        .iter()
        .map(|r| (1.0 - r * r).clamp(0.0, 1.0).sqrt())
        .collect()
}

/// A flat patch filling a star-shaped region: rings follow the outline, so edges stay smooth.
pub fn polar_patch(
    inside: &dyn Fn(f64, f64) -> bool,
    centre: P2,
    rings: usize,
    segments: usize,
    taper: bool,
) -> (Vec<P2>, Faces) {
    if rings == 0 {
        crate::bad_input("a polar patch needs at least one ring ('rings' is 0)".into());
    }
    let (f, counts) = ring_sizes(rings, segments, taper);
    let mut verts = vec![centre];
    let mut rows: Vec<Vec<usize>> = vec![];
    for (&r, &n) in f.iter().zip(&counts) {
        let ang = linspace(0.0, 2.0 * PI, n, false);
        let mut lo = vec![0.0; n];
        let mut hi = vec![3.0; n];
        for _ in 0..32 {
            for i in 0..n {
                let mid = (lo[i] + hi[i]) / 2.0;
                if inside(
                    centre[0] + mid * ang[i].cos(),
                    centre[1] + mid * ang[i].sin(),
                ) {
                    lo[i] = mid;
                } else {
                    hi[i] = mid;
                }
            }
        }
        rows.push((verts.len()..verts.len() + n).collect());
        for i in 0..n {
            verts.push([
                centre[0] + r * lo[i] * ang[i].cos(),
                centre[1] + r * lo[i] * ang[i].sin(),
            ]);
        }
    }
    let first = &rows[0];
    let mut faces: Faces = (0..first.len())
        .map(|a| vec![0, first[a], first[(a + 1) % first.len()]])
        .collect();
    for w in rows.windows(2) {
        let (o, n) = (&w[0], &w[1]);
        if o.len() == n.len() {
            for a in 0..n.len() {
                faces.push(vec![o[a], n[a], n[(a + 1) % n.len()], o[(a + 1) % o.len()]]);
            }
            continue;
        }
        // zip two rings of different counts by angle, both start at angle 0
        let (mut i, mut j) = (0, 0);
        while i < o.len() || j < n.len() {
            if j < n.len() && (i == o.len() || (j + 1) * o.len() <= (i + 1) * n.len()) {
                faces.push(vec![o[i % o.len()], n[j], n[(j + 1) % n.len()]]);
                j += 1;
            } else {
                faces.push(vec![o[i], n[j % n.len()], o[(i + 1) % o.len()]]);
                i += 1;
            }
        }
    }
    (verts, faces)
}

/// A surface point's frame: (right, up) of the face there, turned by `tilt_deg`.
pub fn face_frame(normal: DVec3, tilt_deg: f64) -> (DVec3, DVec3) {
    let right = DVec3::Z.cross(normal).normalize();
    let up = normal.cross(right).normalize();
    let (s, c) = tilt_deg.to_radians().sin_cos();
    (right * c + up * s, up * c - right * s)
}

/// Flat design points (x, y) laid on the surface below them, `offset` above it (one value, or one per point), seen
/// undistorted along `normal`; a point whose ray misses stays where it is.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the reference function it ports"
)]
pub fn lay(
    flat: &[P2],
    at: DVec3,
    normal: DVec3,
    axes: (DVec3, DVec3),
    scale: P2,
    target: &Surface,
    offset: &dyn Fn(usize) -> f64,
    reach: (f64, f64),
) -> Vec<DVec3> {
    let (right, up) = axes;
    flat.iter()
        .enumerate()
        .map(|(k, &[x, y])| {
            let p = at + right * (x * scale[0]) + up * (y * scale[1]);
            let hit = target.ray(p + normal * reach.0, -normal, reach.1);
            hit.unwrap_or(p) + normal * offset(k)
        })
        .collect()
}

/// A sticker: a patch laid on the surface, `offset` above it, `puff` (in units of scale[0]) doming it up from its rim.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the reference function it ports"
)]
pub fn sticker(
    inside: &dyn Fn(f64, f64) -> bool,
    centre: P2,
    at: DVec3,
    normal: DVec3,
    axes: (DVec3, DVec3),
    scale: P2,
    target: &Surface,
    offset: f64,
    puff: f64,
    (rings, segments): (usize, usize),
    reach: (f64, f64),
) -> (Vec<DVec3>, Faces) {
    let (flat, faces) = polar_patch(inside, centre, rings, segments, true);
    let radius = patch_radius(rings, segments, true);
    let lift =
        |k: usize| offset + puff * scale[0] * (1.0 - radius[k] * radius[k]).clamp(0.0, 1.0).sqrt();
    (
        lay(&flat, at, normal, axes, scale, target, &lift, reach),
        faces,
    )
}

/// A UV sphere of radius 1 (z the axis) in Blender's vertex order and polygon corners, `segments` around and `bands` rings of
/// latitude, then `x, y, z` of it taken along `right`, `up`, `normal` scaled by `radii` and moved to `centre`.
pub fn dome(
    centre: DVec3,
    normal: DVec3,
    axes: (DVec3, DVec3),
    radii: [f64; 3],
    segments: usize,
    bands: usize,
) -> (Vec<DVec3>, Faces) {
    let (right, up) = axes;
    let on = |m: usize, k: usize| -> DVec3 {
        let (az, pol) = (
            2.0 * PI * m as f64 / segments as f64,
            PI * k as f64 / bands as f64,
        );
        DVec3::new(pol.sin() * az.sin(), pol.sin() * az.cos(), pol.cos())
    };
    // Blender's order: the top pole, the first meridian's rings 2.., the bottom pole, every other meridian's rings 1..,
    // and last the first meridian's ring 1 (the spin's closing copy, merged into it)
    let mut v = vec![on(0, 0)];
    v.extend((2..bands).map(|k| on(0, k)));
    v.push(on(0, bands));
    for m in 1..segments {
        v.extend((1..bands).map(|k| on(m, k)));
    }
    v.push(on(0, 1));
    let ring = |m: usize, k: usize| -> usize {
        match (m % segments, k) {
            (0, 1) => v.len() - 1,
            (0, k) => k - 1,
            (m, k) => bands + (m - 1) * (bands - 1) + k - 1,
        }
    };
    let (top, bottom) = (0, bands - 1);
    let mut faces: Faces = vec![];
    for m in 0..segments {
        faces.push(vec![ring(m, 1), top, ring(m + 1, 1)]);
        faces.push(vec![bottom, ring(m, bands - 1), ring(m + 1, bands - 1)]);
        for k in 1..bands - 1 {
            faces.push(vec![
                ring(m, k + 1),
                ring(m, k),
                ring(m + 1, k),
                ring(m + 1, k + 1),
            ]);
        }
    }
    let verts = v
        .iter()
        .map(|p| {
            centre + right * (radii[0] * p.x) + up * (radii[1] * p.y) + normal * (radii[2] * p.z)
        })
        .collect();
    (verts, faces)
}

pub fn disc(x: f64, y: f64) -> bool {
    x * x + y * y <= 1.0
}

/// The open mouth's outline functions, in mouth units.
pub struct MouthShape {
    pub top: f64,
    pub exponent: f64,
    pub tongue: [f64; 3],
    pub fang_tip: [f64; 2],
}

impl MouthShape {
    pub fn mouth_top(&self, x: f64) -> f64 {
        self.top * x * x
    }
    pub fn in_mouth(&self, x: f64, y: f64) -> bool {
        y <= self.mouth_top(x) && x.abs().powf(self.exponent) + y * y <= 1.0
    }
    pub fn in_tongue(&self, x: f64, y: f64) -> bool {
        let [a, b, c] = self.tongue;
        self.in_mouth(x, y) && (x / a).powi(2) + ((y + b) / c).powi(2) <= 1.0
    }
    pub fn in_tooth(&self, cx: f64, half: f64, height: f64, x: f64, y: f64) -> bool {
        let d = (self.mouth_top(cx) - y) / height;
        self.in_mouth(x, y)
            && (-0.2..=1.0).contains(&d)
            && ((x - cx) / half).abs().powf(self.fang_tip[0])
                + d.clamp(0.0, 1.0).powf(self.fang_tip[1])
                <= 1.0
    }
}

/// A teardrop, bulb of radius 1 at the origin, its point at y = tip above it.
pub fn in_drop(tip: f64, x: f64, y: f64) -> bool {
    let (yt, xt) = (1.0 / tip, (1.0 - 1.0 / (tip * tip)).sqrt());
    let cone = y >= yt && y <= tip && x.abs() <= xt * (tip - y) / (tip - yt);
    x * x + y * y <= 1.0 || cone
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disc_patch_sizes() {
        let (v, f) = polar_patch(&disc, [0.0, 0.0], 3, 40, true);
        assert_eq!(v.len(), 87);
        assert_eq!(patch_radius(3, 40, true).len(), 87);
        assert!(f.iter().all(|q| q.iter().all(|&i| i < v.len())));
        let (v, _) = polar_patch(&disc, [0.0, 0.0], 1, 8, true);
        assert_eq!(v.len(), 9);
        // every ring lies on its radius
        assert!(v[1..].iter().all(|p| (p[0].hypot(p[1]) - 1.0).abs() < 1e-8));
    }

    #[test]
    fn dome_is_blenders_uvsphere() {
        // Blender 5.2's bmesh.ops.create_uvsphere(u_segments=32, v_segments=6, radius=1): vertices and polygons, in order
        let t: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/uvsphere_32x6.json")).unwrap();
        let (v, f) = dome(DVec3::ZERO, DVec3::Z, (DVec3::X, DVec3::Y), [1.0; 3], 32, 6);
        let want = t["verts"].as_array().unwrap();
        assert_eq!(v.len(), want.len());
        for (p, w) in v.iter().zip(want) {
            let w = DVec3::new(
                w[0].as_f64().unwrap(),
                w[1].as_f64().unwrap(),
                w[2].as_f64().unwrap(),
            );
            assert!((*p - w).length() < 5e-6, "{p} vs {w}"); // the spin adds float32 steps
        }
        let faces: Vec<Vec<usize>> = t["faces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|q| {
                q.as_array()
                    .unwrap()
                    .iter()
                    .map(|i| i.as_u64().unwrap() as usize)
                    .collect()
            })
            .collect();
        // the polygons are Blender's (each from the same corner, the same way round); only their order in the list differs
        let (mut a, mut b) = (f, faces);
        a.sort();
        b.sort();
        assert_eq!(a, b);
    }

    #[test]
    fn rays_hit_a_quad_surface() {
        let v = [
            DVec3::new(-1.0, 0.0, -1.0),
            DVec3::new(1.0, 0.0, -1.0),
            DVec3::new(1.0, 0.0, 1.0),
            DVec3::new(-1.0, 0.0, 1.0),
        ];
        let s = Surface::new(&v, &[vec![0, 1, 2, 3]]);
        let h = s.ray(DVec3::new(0.2, -5.0, 0.3), DVec3::Y, 1e9).unwrap();
        assert!((h - DVec3::new(0.2, 0.0, 0.3)).length() < 1e-6);
        assert!(s.ray(DVec3::new(2.0, -5.0, 0.3), DVec3::Y, 1e9).is_none());
    }
}
