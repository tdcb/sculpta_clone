//! Polygon-mesh toolkit for garments: solids of revolution, face winding made outward, smooth vertex normals.
use crate::fit::linspace;
use glam::DVec3;
use std::collections::HashMap;

/// How a piece is skinned: rigid to one bone, or a blend of several (weights per vertex, one row per vertex).
#[derive(Clone)]
pub enum Skin {
    Bone(String),
    Blend(Vec<String>, Vec<Vec<f64>>),
}

/// Part of an item: vertices, polygon faces, skinning, material slot and per-vertex UVs (None: all 0.5).
#[derive(Clone)]
pub struct Piece {
    pub name: String,
    pub verts: Vec<DVec3>,
    pub faces: Vec<Vec<usize>>,
    pub mat: usize,
    pub uv: Option<Vec<[f64; 2]>>,
    pub skin: Skin,
    /// Hard edges (vertex pairs): the smooth normals split along them.
    pub sharp: Vec<(usize, usize)>,
    /// Morph target positions, one vertex list per target of the fit (None: the host's hat morph).
    pub morph: Option<Vec<Vec<DVec3>>>,
    /// Per-vertex colour (glTF COLOR_0: a baked shade).
    pub colour: Option<Vec<[f64; 3]>>,
    /// A tiling UV set (u counts `period` repeats round a tube) for TEXCOORD_0; `uv` then goes to TEXCOORD_1.
    pub fabric: Option<(Vec<[f64; 2]>, f64)>,
    /// How many leading faces are the cloth itself (the rest are folds); 0: all of them.
    pub shell: usize,
}

impl Piece {
    pub fn new(
        name: &str,
        verts: Vec<DVec3>,
        faces: Vec<Vec<usize>>,
        bone: &str,
        mat: usize,
    ) -> Piece {
        Piece {
            name: name.to_string(),
            verts,
            faces,
            mat,
            uv: None,
            skin: Skin::Bone(bone.to_string()),
            sharp: vec![],
            morph: None,
            colour: None,
            fabric: None,
            shell: 0,
        }
    }

    /// Faces wound so their normals point out of each closed part.
    pub fn recalc(mut self) -> Piece {
        self.faces = outward(&self.verts, &self.faces);
        self
    }
}

/// Reshapes a lathe ring: (angles, r, h) -> (r, h) per angle.
pub type Around = dyn Fn(&[f64], f64, f64) -> (Vec<f64>, Vec<f64>);

/// Spin (r, h) points about the z axis; points with r = 0 become poles. `around(angles, r, h)` reshapes a ring (ribs, waves).
/// Faces point out when the profile runs from the top down the outside. Ring 0 of a segment j sits at (r sin a, -r cos a).
pub fn lathe(
    profile: &[(f64, f64)],
    segments: usize,
    around: Option<&Around>,
) -> (Vec<DVec3>, Vec<Vec<usize>>) {
    // callers check their own keys; this is the backstop for a product no single count shows
    if let Err(e) = crate::fit::size(
        profile.len() as f64 * segments as f64,
        "lathe rows x segments",
    ) {
        crate::bad_input(e)
    }
    let angles = linspace(0.0, 2.0 * std::f64::consts::PI, segments, false);
    let (mut verts, mut rings): (Vec<DVec3>, Vec<Vec<usize>>) = (vec![], vec![]);
    for &(r, h) in profile {
        if r <= 1e-9 {
            rings.push(vec![verts.len()]);
            verts.push(DVec3::new(0.0, 0.0, h));
            continue;
        }
        let (rr, hh) = match around {
            Some(f) => f(&angles, r, h),
            None => (vec![r; segments], vec![h; segments]),
        };
        rings.push((verts.len()..verts.len() + segments).collect());
        for (j, a) in angles.iter().enumerate() {
            verts.push(DVec3::new(rr[j] * a.sin(), -rr[j] * a.cos(), hh[j]));
        }
    }
    let mut faces = vec![];
    for w in rings.windows(2) {
        let (above, below) = (&w[0], &w[1]);
        if above.len() == 1 && below.len() == 1 {
            continue; // two poles in a row: nothing between them
        }
        for j in 0..segments {
            let k = (j + 1) % segments;
            faces.push(if above.len() == 1 {
                vec![above[0], below[j], below[k]]
            } else if below.len() == 1 {
                vec![above[j], below[0], above[k]]
            } else {
                vec![above[j], below[j], below[k], above[k]]
            });
        }
    }
    (verts, faces)
}

/// Vertex indices of lathe rings from profile point `first` on (poles are one vertex).
pub fn ring_indices(profile: &[(f64, f64)], segments: usize, first: usize) -> Vec<usize> {
    let (mut out, mut k) = (vec![], 0);
    for (i, &(r, _)) in profile.iter().enumerate() {
        let n = if r <= 1e-9 { 1 } else { segments };
        if i >= first {
            out.extend(k..k + n);
        }
        k += n;
    }
    out
}

/// Newell normal of a polygon (unit, or zero when degenerate).
pub fn face_normal(verts: &[DVec3], f: &[usize]) -> DVec3 {
    let mut n = DVec3::ZERO;
    for i in 0..f.len() {
        let (a, b) = (verts[f[i]], verts[f[(i + 1) % f.len()]]);
        n += DVec3::new(
            (a.y - b.y) * (a.z + b.z),
            (a.z - b.z) * (a.x + b.x),
            (a.x - b.x) * (a.y + b.y),
        );
    }
    n.normalize_or_zero()
}

/// Faces wound consistently within each edge-connected part and pointing away from its centre (the face whose centre
/// is farthest from the bounds' centre decides), as Blender's "recalculate outside".
pub fn outward(verts: &[DVec3], faces: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut edges: HashMap<(usize, usize), Vec<(usize, bool)>> = HashMap::new();
    for (fi, f) in faces.iter().enumerate() {
        for i in 0..f.len() {
            let (a, b) = (f[i], f[(i + 1) % f.len()]);
            edges
                .entry((a.min(b), a.max(b)))
                .or_default()
                .push((fi, a < b));
        }
    }
    let mut flip: Vec<Option<bool>> = vec![None; faces.len()];
    let mut out = faces.to_vec();
    for start in 0..faces.len() {
        if flip[start].is_some() {
            continue;
        }
        flip[start] = Some(false);
        let mut group = vec![start];
        let mut q = 0;
        while q < group.len() {
            let fi = group[q];
            q += 1;
            let f = &faces[fi];
            for i in 0..f.len() {
                let (a, b) = (f[i], f[(i + 1) % f.len()]);
                let list = &edges[&(a.min(b), a.max(b))];
                if list.len() != 2 {
                    continue;
                }
                let me = flip[fi].unwrap_or(false) ^ (a < b);
                for &(gi, fwd) in list {
                    if gi != fi && flip[gi].is_none() {
                        // the neighbour must run the edge the other way round
                        flip[gi] = Some(fwd == me);
                        group.push(gi);
                    }
                }
            }
        }
        let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
        for &fi in &group {
            for &i in &faces[fi] {
                lo = lo.min(verts[i]);
                hi = hi.max(verts[i]);
            }
        }
        let centre = (lo + hi) / 2.0;
        let (mut best, mut best_d) = (group[0], f64::MIN);
        for &fi in &group {
            let c = faces[fi].iter().map(|&i| verts[i]).sum::<DVec3>() / faces[fi].len() as f64;
            let d = (c - centre).length_squared();
            if d > best_d {
                (best, best_d) = (fi, d);
            }
        }
        let f = &faces[best];
        let mut n = face_normal(verts, f);
        let c = f.iter().map(|&i| verts[i]).sum::<DVec3>() / f.len() as f64;
        if flip[best].unwrap_or(false) {
            n = -n;
        }
        let global = n.dot(c - centre) < 0.0;
        for &fi in &group {
            if flip[fi].unwrap_or(false) ^ global {
                out[fi].reverse();
            }
        }
    }
    out
}

/// Smooth vertex normals: face normals weighted by each corner's angle (Blender's default for smooth shading).
pub fn vertex_normals(verts: &[DVec3], faces: &[Vec<usize>]) -> Vec<DVec3> {
    let mut n = vec![DVec3::ZERO; verts.len()];
    for f in faces {
        let fnorm = face_normal(verts, f);
        let m = f.len();
        for i in 0..m {
            let c = verts[f[i]];
            let e1 = (verts[f[(i + m - 1) % m]] - c).normalize_or_zero();
            let e2 = (verts[f[(i + 1) % m]] - c).normalize_or_zero();
            n[f[i]] += fnorm * e1.dot(e2).clamp(-1.0, 1.0).acos();
        }
    }
    n.into_iter().map(|v| v.normalize_or_zero()).collect()
}

/// Triangles of a polygon for the collapse passes, which stand in for the host's decimate modifier (it triangulates along the
/// shorter diagonal first): a fan, a quad split along its shorter diagonal.
pub fn triangulate_short(verts: &[DVec3], f: &[usize]) -> Vec<[usize; 3]> {
    if f.len() == 4 {
        let (d02, d13) = (
            verts[f[0]].distance_squared(verts[f[2]]),
            verts[f[1]].distance_squared(verts[f[3]]),
        );
        return if d13 < d02 {
            vec![[f[0], f[1], f[3]], [f[1], f[2], f[3]]]
        } else {
            vec![[f[0], f[1], f[2]], [f[0], f[2], f[3]]]
        };
    }
    (1..f.len().saturating_sub(1))
        .map(|k| [f[0], f[k], f[k + 1]])
        .collect()
}

/// Triangles of a polygon as the host's tessellation (loop triangles: export, ray casts) makes them: a fan, and a quad split along its first-third diagonal
/// unless the quad is concave there (`is_quad_flip_v3_first_third_fast`, single precision), then along the other one.
pub fn triangulate(verts: &[DVec3], f: &[usize]) -> Vec<[usize; 3]> {
    if f.len() == 4 {
        let p = |i: usize| verts[f[i]].as_vec3();
        let (d12, d13, d14) = (p(1) - p(0), p(2) - p(0), p(3) - p(0));
        let flip = d12.cross(d13).dot(d14.cross(d13)) > 0.0;
        return if flip {
            vec![[f[0], f[1], f[3]], [f[1], f[2], f[3]]]
        } else {
            vec![[f[0], f[1], f[2]], [f[0], f[2], f[3]]]
        };
    }
    (1..f.len().saturating_sub(1))
        .map(|k| [f[0], f[k], f[k + 1]])
        .collect()
}

/// A puffy five-pointed (or `points`-pointed) star lying on a surface at `at`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the reference function it ports"
)]
pub fn star_prism(
    at: DVec3,
    normal: DVec3,
    up: DVec3,
    size: f64,
    thickness: f64,
    points: usize,
    inner: f64,
    base_depth: f64,
) -> (Vec<DVec3>, Vec<Vec<usize>>) {
    let n = normal.normalize();
    let u = (up - n * up.dot(n)).normalize();
    let x = u.cross(n);
    let m = 2 * points;
    let outline: Vec<(f64, f64)> = (0..m)
        .map(|k| {
            let a = std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * k as f64 / points as f64;
            let r = if k % 2 == 0 { size } else { size * inner };
            (r * a.cos(), r * a.sin())
        })
        .collect();
    let mut verts = vec![at + n * (thickness * 1.6)];
    verts.extend(
        outline
            .iter()
            .map(|&(ox, oy)| at + x * ox + u * oy + n * thickness),
    );
    verts.extend(
        outline
            .iter()
            .map(|&(ox, oy)| at + x * ox + u * oy - n * base_depth),
    );
    let mut faces: Vec<Vec<usize>> = (0..m).map(|k| vec![0, 1 + k, 1 + (k + 1) % m]).collect();
    faces.extend((0..m).map(|k| vec![1 + k, 1 + m + k, 1 + m + (k + 1) % m, 1 + (k + 1) % m]));
    (verts, faces)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lathe_sphere_is_closed_and_outward() {
        let prof: Vec<(f64, f64)> = [0.0f64, 0.5, 0.9, 1.0, 0.9, 0.5, 0.0]
            .iter()
            .enumerate()
            .map(|(i, &r)| (r, 1.0 - i as f64 / 3.0))
            .collect();
        let (v, f) = lathe(&prof, 12, None);
        // reversed winding in, outward out
        let rev: Vec<Vec<usize>> = f
            .iter()
            .map(|x| x.iter().rev().copied().collect())
            .collect();
        let fixed = outward(&v, &rev);
        let centre = DVec3::new(0.0, 0.0, 0.0);
        for face in &fixed {
            let c = face.iter().map(|&i| v[i]).sum::<DVec3>() / face.len() as f64;
            assert!(face_normal(&v, face).dot(c - centre) > 0.0);
        }
        let n = vertex_normals(&v, &fixed);
        assert!(n.iter().all(|x| (x.length() - 1.0).abs() < 1e-9));
    }
}
