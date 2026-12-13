//! The eyelids (skin and lash, four stages of closure) and the closed-eye arcs (flat ribbons with given normals).
use super::patch::{Faces, Surface};
use super::spec::{EyelidSpec, Spec};
use crate::fit::linspace;
use crate::mesh::face_normal;
use glam::DVec3;
use std::f64::consts::PI;

/// An eye as the face lays it: the point on the face under it, its normal and axes, and its radius.
#[derive(Clone, Copy)]
pub struct Eye {
    pub at: DVec3,
    pub n: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub r: f64,
}

/// The lid edge's angle down the dome from the eye's top (radians, pi / 2 = half shut) at closure f.
pub fn eyelid_angle(f: f64) -> f64 {
    (1.0 - f.clamp(0.0, 1.0)).acos()
}

/// One lid with its edge at `angle` on the eye dome: (points, faces, slots: 0 skin, 1 lash). Same topology at every angle
/// above 0.
pub fn eyelid_shape(p: &EyelidSpec, e: &Eye, angle: f64) -> (Vec<DVec3>, Faces, Vec<usize>) {
    let (right, up, n, at, r) = (e.right, e.up, e.n, e.at, e.r);
    let centre = at - n * r * p.eye_sink;
    let (rx, rz) = (r * (1.0 + p.gap), r * (p.eye_depth + p.gap));
    let (nu, nv) = p.grid;
    let point = |phi: f64, th: f64| -> DVec3 {
        centre
            + right * (rx * phi.sin() * th.cos())
            + up * (rx * phi.cos())
            + n * (rz * phi.sin() * th.sin())
    };
    let theta = linspace(0.0, PI, nu + 1, true);
    let mut points = vec![centre + up * rx];
    for i in 1..=nv {
        for &th in &theta {
            points.push(point(angle * i as f64 / nv as f64, th));
        }
    }
    let mut faces: Faces = vec![];
    let cols = nu + 1;
    for j in 0..nu {
        faces.push(vec![0, 1 + j + 1, 1 + j]);
    }
    for i in 0..nv - 1 {
        let (a, b) = (1 + i * cols, 1 + (i + 1) * cols);
        for j in 0..nu {
            faces.push(vec![a + j, a + j + 1, b + j + 1, b + j]);
        }
    }
    let mut slots = vec![0; faces.len()];
    // the lash: a tube along the edge, a little past the rim at both ends, so they sink into the face
    let th = linspace(-0.12, PI + 0.12, nu + 1, true);
    let edge: Vec<DVec3> = th.iter().map(|&t| point(angle, t)).collect();
    let ls = p.lash_sides;
    let rho = p.lash * r;
    let start = points.len();
    for (k, &t) in th.iter().enumerate() {
        let tangent =
            (right * (-rx * angle.sin() * t.sin()) + n * (rz * angle.sin() * t.cos())).normalize();
        let local = edge[k] - centre;
        let normal = (right * (local.dot(right) / (rx * rx))
            + up * (local.dot(up) / (rx * rx))
            + n * (local.dot(n) / (rz * rz)))
            .normalize();
        let side = normal.cross(tangent);
        for a in linspace(0.0, 2.0 * PI, ls, false) {
            points.push(edge[k] + normal * (rho * a.cos()) + side * (rho * a.sin()));
        }
    }
    for k in 0..nu {
        let (a, b) = (start + k * ls, start + (k + 1) * ls);
        for s in 0..ls {
            faces.push(vec![a + s, b + s, b + (s + 1) % ls, a + (s + 1) % ls]);
        }
    }
    slots.resize(faces.len(), 1);
    // facing out: the skin away from the dome's centre, the lash away from the edge it runs along
    for i in 0..faces.len() {
        let q: Vec<DVec3> = faces[i].iter().map(|&k| points[k]).collect();
        let normal = (q[1] - q[0]).cross(q[2] - q[0]);
        let mean = q.iter().copied().sum::<DVec3>() / q.len() as f64;
        let out = if slots[i] == 0 {
            mean - centre
        } else {
            let k = (faces[i][0] - start) / ls;
            mean - (edge[k] + edge[(k + 1).min(nu)]) / 2.0
        };
        if normal.dot(out) < 0.0 {
            faces[i].reverse();
        }
    }
    (points, faces, slots)
}

/// Every lid at stage k (0 = open and hidden .. stages = half shut): (points, faces, slots).
pub fn eyelid_stage(p: &EyelidSpec, eyes: &[Eye], k: usize) -> (Vec<DVec3>, Faces, Vec<usize>) {
    let (mut out, mut faces, mut slots): (Vec<DVec3>, Faces, Vec<usize>) = (vec![], vec![], vec![]);
    for e in eyes {
        let angle = (if k == 0 {
            p.rest
        } else {
            k as f64 / p.stages as f64
        }) * PI
            / 2.0;
        let (mut pts, f, s) = eyelid_shape(p, e, angle);
        if k == 0 {
            let top = e.at - e.n * e.r * p.eye_sink + e.up * (e.r * (1.0 + p.gap));
            for q in &mut pts {
                *q = top + (*q - top) * p.hide;
            }
        }
        let base = out.len();
        faces.extend(
            f.into_iter()
                .map(|f| f.into_iter().map(|i| i + base).collect()),
        );
        slots.extend(s);
        out.extend(pts);
    }
    (out, faces, slots)
}

/// Box-projected UVs per face corner, enough for a tiling grain that has no direction.
pub fn cube_uvs(verts: &[DVec3], faces: &Faces, tile: f64) -> Vec<Vec<[f64; 2]>> {
    faces
        .iter()
        .map(|f| {
            let n = face_normal(verts, f);
            let (ax, ay, az) = (n.x.abs(), n.y.abs(), n.z.abs());
            let axis = if ax >= ay && ax >= az {
                0
            } else if ay >= az {
                1
            } else {
                2
            };
            f.iter()
                .map(|&i| {
                    let p = verts[i] / tile;
                    match axis {
                        0 => [p.y, p.z],
                        1 => [p.x, p.z],
                        _ => [p.x, p.y],
                    }
                })
                .collect()
        })
        .collect()
}

/// A linear colour through an 8-bit sRGB colour attribute (what the host's BYTE_COLOR stores and the exporter reads back).
pub fn byte_colour(l: f64) -> f64 {
    let l = l.clamp(0.0, 1.0);
    let s = if l <= 0.0031308 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    let b = (s * 255.0 + 0.5).floor() / 255.0;
    if b <= 0.04045 {
        b / 12.92
    } else {
        ((b + 0.055) / 1.055).powf(2.4)
    }
}

/// A flat band of half-width `radius` along `points`, facing `normal`, with round ends; its vertex normals lean out at
/// the edges like a tube's. Appends to verts / faces / normals.
pub fn ribbon(
    points: &[DVec3],
    normal: DVec3,
    radius: f64,
    cap: usize,
    verts: &mut Vec<DVec3>,
    faces: &mut Faces,
    normals: &mut Vec<DVec3>,
) {
    let normal = normal.normalize();
    let mut vert = |p: DVec3, lean: DVec3, verts: &mut Vec<DVec3>| -> usize {
        normals.push((normal + lean).normalize());
        verts.push(p);
        verts.len() - 1
    };
    let face = |vs: &[usize], verts: &[DVec3], faces: &mut Faces| {
        let mut f = vs.to_vec();
        if face_normal(verts, &f).dot(normal) < 0.0 {
            f.reverse();
        }
        faces.push(f);
    };
    let last = points.len() - 1;
    let mut rows: Vec<(usize, usize)> = vec![];
    for (i, &p) in points.iter().enumerate() {
        let side = normal
            .cross(points[(i + 1).min(last)] - points[i.saturating_sub(1)])
            .normalize();
        let a = vert(p + side * radius, side, verts);
        let b = vert(p - side * radius, -side, verts);
        rows.push((a, b));
    }
    for w in rows.windows(2) {
        let ((a, b), (c, d)) = (w[0], w[1]);
        face(&[a, b, d, c], verts, faces);
    }
    let ends = [
        (rows[0], points[0], points[0] - points[1]),
        (rows[last], points[last], points[last] - points[last - 1]),
    ];
    for ((a, b), end, out) in ends {
        let side = (verts[a] - end).normalize();
        let out = out.normalize();
        let mut rim = vec![a];
        for t in linspace(0.0, PI, cap + 1, true)[1..cap].iter() {
            let dir = side * t.cos() + out * t.sin();
            rim.push(vert(end + dir * radius, dir, verts));
        }
        rim.push(b);
        let centre = vert(end, DVec3::ZERO, verts);
        for w in rim.windows(2) {
            face(&[centre, w[0], w[1]], verts, faces);
        }
    }
}

pub struct Lids {
    pub verts: Vec<DVec3>,
    pub faces: Faces,
    pub normals: Vec<DVec3>,
    /// (group name, first vertex, end vertex)
    pub groups: Vec<(String, usize, usize)>,
}

/// Closed-eye arcs on the face under each eye: a relaxed `lid` and a happy `^`, per side.
pub fn build_lids(spec: &Spec, eyes: &[(&str, Eye)], surf: &Surface) -> super::R<Lids> {
    let l = super::spec::get(&spec.doc, "lids")?;
    let radius = super::spec::num(&spec.doc, "lids.radius")?;
    let segments = crate::fit::size(
        super::spec::num(&spec.doc, "lids.segments")?,
        "lids.segments",
    )?;
    let cap = crate::fit::size(
        super::spec::num(&spec.doc, "lids.ribbon_cap")?,
        "lids.ribbon_cap",
    )?;
    let mut out = Lids {
        verts: vec![],
        faces: vec![],
        normals: vec![],
        groups: vec![],
    };
    for kind in l["kinds"].as_array().ok_or("face.json: lids.kinds")? {
        let k = crate::fit::need(
            super::spec::floats(
                &kind
                    .as_array()
                    .and_then(|a| a.get(1..))
                    .map(|a| serde_json::Value::from(a.to_vec()))
                    .ok_or("lids.kinds")?,
                "lids.kinds",
            )?,
            3,
            "lids.kinds",
        )?;
        let name = kind[0].as_str().ok_or("lids.kinds name")?;
        // a ribbon needs two points to have ends, and a cap ring of at least one step
        if segments < 2 || cap < 1 {
            return Err(format!(
                "face.json: lids.segments = {segments} needs >= 2 and lids.ribbon_cap = {cap} needs >= 1"
            ));
        }
        let (half, rise, ends) = (k[0], k[1], k[2]);
        for (side, e) in eyes {
            let (r, n) = (e.r, e.n);
            let mut pts = vec![];
            for s in linspace(-1.0, 1.0, segments, true) {
                let y = ends
                    + (rise - ends) * (1.0 - s.abs().powf(if name == "happy" { 1.3 } else { 2.0 }));
                let p = e.at + e.right * (s * half * r) + e.up * (y * r);
                let hit = surf.ray(p + n * spec.reach.0, -n, spec.reach.1);
                pts.push(hit.unwrap_or(p) + n * (radius * r * 0.55));
            }
            let start = out.verts.len();
            ribbon(
                &pts,
                n,
                radius * r,
                cap,
                &mut out.verts,
                &mut out.faces,
                &mut out.normals,
            );
            out.groups
                .push((format!("{name}_{side}"), start, out.verts.len()));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_colour_is_the_8_bit_srgb_round_trip() {
        assert_eq!(byte_colour(0.0), 0.0);
        assert!((byte_colour(1.0) - 1.0).abs() < 1e-12);
        // idempotent, and never far from the input
        for i in 0..=20 {
            let l = i as f64 / 20.0;
            assert!((byte_colour(byte_colour(l)) - byte_colour(l)).abs() < 1e-12);
            assert!((byte_colour(l) - l).abs() < 0.02);
        }
    }

    #[test]
    fn ribbon_faces_point_along_the_normal_and_are_closed() {
        let pts: Vec<DVec3> = (0..5)
            .map(|i| DVec3::new(i as f64 * 0.1, 0.0, (i as f64 * 0.5).sin() * 0.05))
            .collect();
        let (mut v, mut f, mut n) = (vec![], vec![], vec![]);
        ribbon(&pts, DVec3::Y, 0.03, 4, &mut v, &mut f, &mut n);
        assert_eq!(v.len(), n.len());
        assert!(f.iter().all(|q| face_normal(&v, q).dot(DVec3::Y) > 0.0));
        assert!(f.iter().flatten().all(|&i| i < v.len()));
    }

    #[test]
    fn cube_uvs_project_along_the_face_normal() {
        let v = [DVec3::ZERO, DVec3::X, DVec3::new(1.0, 0.0, 1.0), DVec3::Z];
        let uv = cube_uvs(&v, &vec![vec![0, 1, 2, 3]], 0.5);
        // a face in the xz plane (normal along y) takes (x, z)
        assert_eq!(uv[0][2], [2.0, 2.0]);
    }
}
