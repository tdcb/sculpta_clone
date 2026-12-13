//! A polygon soup in the layout of the host's mesh-primitive operators (uv sphere, cube, cone) and a lathe, with a material slot
//! and a smooth / flat flag per face: what the held props are made of. Vertices are laid out as the operators lay them out
//! (poles, meridians starting towards +y), faces wound outwards.
use glam::{DMat4, DVec3};
use std::f64::consts::PI;

/// Faces, vertices and their per-face slot and shading.
#[derive(Default, Clone)]
pub struct Soup {
    pub verts: Vec<DVec3>,
    pub faces: Vec<Vec<usize>>,
    pub slot: Vec<usize>,
    pub flat: Vec<bool>,
}

/// `Euler((a, b, c)).to_matrix().to_4x4()`: XYZ order, so x turns first.
pub fn euler(a: f64, b: f64, c: f64) -> DMat4 {
    DMat4::from_rotation_z(c) * DMat4::from_rotation_y(b) * DMat4::from_rotation_x(a)
}

pub fn translate(t: DVec3) -> DMat4 {
    DMat4::from_translation(t)
}

pub fn scale(s: DVec3) -> DMat4 {
    DMat4::from_scale(s)
}

/// Stops `a * b` vertices before the generator allocates them.
fn bound_product(a: usize, b: usize, what: &str) {
    if let Err(e) = crate::fit::size(a as f64 * b as f64, what) {
        crate::bad_input(e)
    }
}

impl Soup {
    pub fn vert(&mut self, p: DVec3) -> usize {
        self.verts.push(p);
        self.verts.len() - 1
    }

    pub fn face(&mut self, f: Vec<usize>, slot: usize, flat: bool) {
        self.faces.push(f);
        self.slot.push(slot);
        self.flat.push(flat);
    }

    /// `create_uvsphere`: `u` meridians, `v` rings between the poles (top pole first, then each meridian top to bottom).
    pub fn uvsphere(&mut self, u: usize, v: usize, radius: f64, m: DMat4, slot: usize, flat: bool) {
        if u < 3 || v < 2 {
            crate::bad_input(format!(
                "a uv sphere needs u >= 3 and v >= 2, has {u} x {v}"
            ))
        }
        bound_product(u, v, "a uv sphere's u x v");
        let at = |p: DVec3| m.transform_point3(p);
        let top = self.vert(at(DVec3::new(0.0, 0.0, radius)));
        let bottom = self.vert(at(DVec3::new(0.0, 0.0, -radius)));
        let first = self.verts.len();
        for k in 0..u {
            let t = 2.0 * PI * k as f64 / u as f64;
            for j in 1..v {
                let p = PI * j as f64 / v as f64;
                self.vert(at(DVec3::new(
                    radius * p.sin() * t.sin(),
                    radius * p.sin() * t.cos(),
                    radius * p.cos(),
                )));
            }
        }
        let ring = |j: usize, k: usize| first + (k % u) * (v - 1) + j - 1;
        for k in 0..u {
            self.face(vec![ring(1, k), top, ring(1, k + 1)], slot, flat);
            for j in 1..v - 1 {
                self.face(
                    vec![
                        ring(j + 1, k),
                        ring(j, k),
                        ring(j, k + 1),
                        ring(j + 1, k + 1),
                    ],
                    slot,
                    flat,
                );
            }
            self.face(vec![bottom, ring(v - 1, k), ring(v - 1, k + 1)], slot, flat);
        }
    }

    /// `create_cube`: corners of a `size` cube, vertex = 4 * (x > 0) + 2 * (y > 0) + (z > 0). Returns the first vertex.
    pub fn cube(&mut self, size: f64, m: DMat4, slot: usize, flat: bool) -> usize {
        let first = self.verts.len();
        for i in 0..8 {
            let s = |bit: usize| if i & bit != 0 { 0.5 } else { -0.5 } * size;
            self.vert(m.transform_point3(DVec3::new(s(4), s(2), s(1))));
        }
        for f in [
            [0, 1, 3, 2],
            [2, 3, 7, 6],
            [6, 7, 5, 4],
            [4, 5, 1, 0],
            [2, 6, 4, 0],
            [7, 3, 1, 5],
        ] {
            self.face(f.iter().map(|i| first + i).collect(), slot, flat);
        }
        first
    }

    /// `create_cone` with capped ends: vertex 2k is the bottom ring's (radius1, z = -depth / 2), 2k + 1 the top's. Returns the
    /// first vertex.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the reference function it ports"
    )]
    pub fn cone(
        &mut self,
        segments: usize,
        r1: f64,
        r2: f64,
        depth: f64,
        m: DMat4,
        slot: usize,
        flat: bool,
    ) -> usize {
        if segments < 3 {
            crate::bad_input(format!("a cone needs at least 3 segments, has {segments}"))
        }
        let first = self.verts.len();
        for k in 0..segments {
            let t = 2.0 * PI * k as f64 / segments as f64;
            for (r, z) in [(r1, -depth / 2.0), (r2, depth / 2.0)] {
                self.vert(m.transform_point3(DVec3::new(r * t.sin(), r * t.cos(), z)));
            }
        }
        let (b, t) = (
            |k: usize| first + 2 * (k % segments),
            |k: usize| first + 2 * (k % segments) + 1,
        );
        for k in 0..segments {
            self.face(vec![b(k), t(k), t(k + 1), b(k + 1)], slot, flat);
        }
        let mut cap: Vec<usize> = vec![t(1), t(0)];
        cap.extend((2..segments).rev().map(t));
        self.face(cap, slot, flat);
        self.face((0..segments).map(b).collect(), slot, flat);
        first
    }

    /// `props.lathe`: a closed solid spun round z from an (r, z) profile that starts and ends on the axis, each segment of
    /// the profile on the slot of its name. Returns the slot names in order of first use; faces smooth, wound outwards.
    pub fn lathe(sections: &[(String, Vec<(f64, f64)>)], segments: usize) -> (Soup, Vec<String>) {
        let (mut pts, mut names): (Vec<(f64, f64)>, Vec<&str>) = (vec![], vec![]);
        for (name, section) in sections {
            for &p in section {
                if let Some(&last) = pts.last() {
                    if ((last.0 - p.0).powi(2) + (last.1 - p.1).powi(2)).sqrt() < 1e-7 {
                        continue;
                    }
                    names.push(name);
                }
                pts.push(p);
            }
        }
        let mut slots: Vec<String> = vec![];
        for n in &names {
            if !slots.iter().any(|s| s == n) {
                slots.push(n.to_string());
            }
        }
        if segments < 3 {
            crate::bad_input(format!("a lathe needs at least 3 segments, has {segments}"))
        }
        bound_product(pts.len(), segments, "a lathe's profile points x segments");
        let mut s = Soup::default();
        let mut rings: Vec<Vec<usize>> = vec![];
        for &(r, z) in &pts {
            if r < 1e-7 {
                rings.push(vec![s.vert(DVec3::new(0.0, 0.0, z))]);
            } else {
                rings.push(
                    (0..segments)
                        .map(|k| {
                            let a = 2.0 * PI * k as f64 / segments as f64;
                            s.vert(DVec3::new(r * a.cos(), r * a.sin(), z))
                        })
                        .collect(),
                );
            }
        }
        for (w, name) in rings.windows(2).zip(&names) {
            let slot = slots.iter().position(|x| x == name).unwrap_or(0);
            let (a, b) = (&w[0], &w[1]);
            if a.len() == 1 && b.len() == 1 {
                continue; // two poles in a row bound no area (and `b[k]` would run past the pole)
            }
            for k in 0..segments {
                let k1 = (k + 1) % segments;
                let f = if a.len() == 1 {
                    vec![a[0], b[k], b[k1]]
                } else if b.len() == 1 {
                    vec![a[k], b[0], a[k1]]
                } else {
                    vec![a[k], b[k], b[k1], a[k1]]
                };
                s.face(f, slot, false);
            }
        }
        s.faces = crate::mesh::outward(&s.verts, &s.faces);
        (s, slots)
    }

    /// Faces wound out of each closed part (`recalc_face_normals`).
    pub fn outward(&mut self) {
        self.faces = crate::mesh::outward(&self.verts, &self.faces);
    }
}

/// A flat face's normal as the host computes it, in single precision (`normal_tri_v3`, `normal_quad_v3`: a cross product of two
/// edge or diagonal vectors, normalised): the exporter merges corners only when these bits are equal, so coplanar neighbours
/// that round differently stay apart there, and so here. Larger polygons: Newell in double.
fn host_flat_normal(verts: &[DVec3], f: &[usize]) -> DVec3 {
    let p = |i: usize| verts[f[i]].as_vec3();
    let (n1, n2) = match f.len() {
        3 => (p(0) - p(1), p(1) - p(2)),
        4 => (p(0) - p(2), p(1) - p(3)),
        _ => return crate::mesh::face_normal(verts, f),
    };
    let c = glam::Vec3::new(
        n1.y * n2.z - n1.z * n2.y,
        n1.z * n2.x - n1.x * n2.z,
        n1.x * n2.y - n1.y * n2.x,
    );
    let d = c.dot(c);
    if d > 1.0e-35 {
        (c * (1.0 / d.sqrt())).as_dvec3()
    } else {
        DVec3::ZERO
    }
}

/// The normal at each face corner the way the host splits them: a flat face's corners take its face normal, a smooth face's
/// the angle-weighted face normals of the smooth faces connected to it round the vertex across smooth, shared edges.
pub fn corner_normals(verts: &[DVec3], faces: &[Vec<usize>], flat: &[bool]) -> Vec<Vec<DVec3>> {
    use crate::mesh::face_normal;
    use std::collections::HashMap;
    let is_flat = |f: usize| flat.get(f).copied().unwrap_or(false);
    let fnorm: Vec<DVec3> = faces
        .iter()
        .enumerate()
        .map(|(i, f)| {
            if is_flat(i) {
                host_flat_normal(verts, f)
            } else {
                face_normal(verts, f)
            }
        })
        .collect();
    let mut base = vec![];
    let mut total = 0;
    for f in faces {
        base.push(total);
        total += f.len();
    }
    let mut parent: Vec<usize> = (0..total).collect();
    fn root(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut edges: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (fi, f) in faces.iter().enumerate() {
        for k in 0..f.len() {
            let (a, b) = (f[k], f[(k + 1) % f.len()]);
            edges.entry((a.min(b), a.max(b))).or_default().push(fi);
        }
    }
    for (&(a, b), fs) in &edges {
        if let [f, g] = fs[..] {
            if is_flat(f) || is_flat(g) {
                continue;
            }
            for v in [a, b] {
                let c = |h: usize| base[h] + faces[h].iter().position(|&x| x == v).unwrap_or(0);
                let (x, y) = (root(&mut parent, c(f)), root(&mut parent, c(g)));
                parent[x] = y;
            }
        }
    }
    let mut sum: HashMap<usize, DVec3> = HashMap::new();
    for (fi, f) in faces.iter().enumerate() {
        if is_flat(fi) {
            continue;
        }
        let m = f.len();
        for i in 0..m {
            let c = verts[f[i]];
            let e1 = (verts[f[(i + m - 1) % m]] - c).normalize_or_zero();
            let e2 = (verts[f[(i + 1) % m]] - c).normalize_or_zero();
            let r = root(&mut parent, base[fi] + i);
            *sum.entry(r).or_default() += fnorm[fi] * e1.dot(e2).clamp(-1.0, 1.0).acos();
        }
    }
    faces
        .iter()
        .enumerate()
        .map(|(fi, f)| {
            (0..f.len())
                .map(|i| {
                    if is_flat(fi) {
                        fnorm[fi]
                    } else {
                        sum[&root(&mut parent, base[fi] + i)].normalize_or_zero()
                    }
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_faces_keep_their_normal_and_smooth_ones_share_a_fan() {
        // a roof of two smooth quads beside a flat triangle: the ridge averages, the flat face does not leak in
        let v = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 1.0),
            DVec3::new(2.0, 0.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(1.0, 1.0, 1.0),
            DVec3::new(2.0, 1.0, 0.0),
        ];
        let faces = vec![vec![0, 3, 4, 1], vec![1, 4, 5, 2], vec![0, 1, 2]];
        let n = corner_normals(&v, &faces, &[false, false, true]);
        assert!(n[0][3].x.abs() < 1e-12 && (n[0][3] - n[1][0]).length() < 1e-12);
        assert!((n[2][0] - crate::mesh::face_normal(&v, &faces[2])).length() < 1e-12);
        assert!(n[0][0].x > 0.1 && n[0][0].z < -0.1);
    }

    fn volume(s: &Soup) -> f64 {
        s.faces
            .iter()
            .map(|f| {
                (1..f.len() - 1)
                    .map(|k| s.verts[f[0]].dot(s.verts[f[k]].cross(s.verts[f[k + 1]])) / 6.0)
                    .sum::<f64>()
            })
            .sum()
    }

    #[test]
    fn sphere_cube_cone_have_the_operators_counts_and_point_out() {
        let mut s = Soup::default();
        s.uvsphere(6, 4, 1.0, DMat4::IDENTITY, 0, false);
        assert_eq!((s.verts.len(), s.faces.len()), (20, 24));
        s.outward();
        assert!((volume(&s) - 2.9568).abs() < 1e-3);
        // the first meridian runs towards +y, as in the probe of the host's operator
        assert!(
            (s.verts[2]
                - DVec3::new(
                    0.0,
                    std::f64::consts::FRAC_1_SQRT_2,
                    std::f64::consts::FRAC_1_SQRT_2
                ))
            .length()
                < 1e-12
        );
        let mut c = Soup::default();
        c.cube(1.0, DMat4::IDENTITY, 0, true);
        assert_eq!((c.verts.len(), c.faces.len()), (8, 6));
        assert!((volume(&c) - 1.0).abs() < 1e-12);
        let mut k = Soup::default();
        k.cone(6, 1.0, 0.5, 2.0, DMat4::IDENTITY, 0, false);
        assert_eq!((k.verts.len(), k.faces.len()), (12, 8));
        assert_eq!(k.verts[1], DVec3::new(0.0, 0.5, 1.0));
        assert!(volume(&k) > 0.0);
    }

    #[test]
    fn lathe_merges_repeated_points_and_names_slots_by_first_use() {
        let sections = vec![
            ("a".to_string(), vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]),
            ("b".to_string(), vec![(1.0, 1.0), (0.0, 1.0)]),
        ];
        let (s, slots) = Soup::lathe(&sections, 8);
        assert_eq!(slots, ["a", "b"]);
        assert_eq!(s.verts.len(), 18);
        assert_eq!(s.faces.len(), 8 * 3);
        assert!(volume(&s) > 0.0);
        assert_eq!(s.slot.iter().filter(|&&x| x == 1).count(), 8);
    }
}
