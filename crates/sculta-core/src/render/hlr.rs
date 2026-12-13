//! Exact analytical orthographic hidden-line removal for the blueprint isometric panel.
//!
//! Every mesh triangle (using the mesh's own face triangulation) is projected into view space
//! `(u, v, depth)`. Each candidate edge is clipped in the `(u, v)` plane against the triangles it
//! overlaps. Inside a triangle the edge's depth difference to the triangle plane is linear in the
//! edge parameter `t`, so the occluded sub-interval is solved exactly, not sampled. The visible
//! remainder of `[0, 1]` is emitted as 3D sub-segments.
//!
//! `OrthoCam::fwd` points from the camera into the scene, so a smaller depth is closer.

use super::{project_view_bounds, OrthoCam};
use crate::math::Vec3;
use crate::mesh::PolyMesh;

/// A projected, non-degenerate triangle with its depth plane `d = d0 + gu*(u-u0) + gv*(v-v0)`.
struct Tri {
    p: [(f64, f64); 3],
    d0: f64,
    gu: f64,
    gv: f64,
    sign: f64,
}

/// Uniform 2D grid over view space; each cell lists the triangles whose bounds touch it.
struct Grid {
    u0: f64,
    v0: f64,
    inv_cu: f64,
    inv_cv: f64,
    n: usize,
    cells: Vec<Vec<u32>>,
}

impl Grid {
    fn range(&self, lo: (f64, f64), hi: (f64, f64)) -> (usize, usize, usize, usize) {
        let cell = |x: f64, o: f64, inv: f64| (((x - o) * inv).floor().max(0.0) as usize).min(self.n - 1);
        (cell(lo.0, self.u0, self.inv_cu), cell(hi.0, self.u0, self.inv_cu), cell(lo.1, self.v0, self.inv_cv), cell(hi.1, self.v0, self.inv_cv))
    }
}

fn project_triangles(mesh: &PolyMesh, cam: &OrthoCam) -> Vec<Tri> {
    let proj = |p: Vec3| (p.dot(cam.right), p.dot(cam.up), p.dot(cam.fwd));
    let mut tris = Vec::new();
    for fi in 0..mesh.faces.len() {
        for [a, b, c] in mesh.triangulate_face(fi) {
            let (Some(&pa), Some(&pb), Some(&pc)) = (mesh.verts.get(a), mesh.verts.get(b), mesh.verts.get(c)) else {
                continue;
            };
            let ((u0, v0, d0), (u1, v1, d1), (u2, v2, d2)) = (proj(pa), proj(pb), proj(pc));
            let (e1u, e1v, e2u, e2v) = (u1 - u0, v1 - v0, u2 - u0, v2 - v0);
            let det = e1u * e2v - e1v * e2u;
            let e1_len = e1u.hypot(e1v);
            let e2_len = e2u.hypot(e2v);
            if !det.is_finite() || det.abs() <= (1e-10 * e1_len * e2_len).max(1e-24) {
                continue;
            }
            let (dd1, dd2) = (d1 - d0, d2 - d0);
            let gu = (dd1 * e2v - dd2 * e1v) / det;
            let gv = (e1u * dd2 - e2u * dd1) / det;
            if !(gu.is_finite() && gv.is_finite()) {
                continue;
            }
            tris.push(Tri {
                p: [(u0, v0), (u1, v1), (u2, v2)],
                d0,
                gu,
                gv,
                sign: det.signum(),
            });
        }
    }
    tris
}

fn bounds(p: &[(f64, f64)]) -> ((f64, f64), (f64, f64)) {
    p.iter().fold(((f64::INFINITY, f64::INFINITY), (f64::NEG_INFINITY, f64::NEG_INFINITY)), |(lo, hi), q| {
        ((lo.0.min(q.0), lo.1.min(q.1)), (hi.0.max(q.0), hi.1.max(q.1)))
    })
}

fn build_grid(tris: &[Tri]) -> Grid {
    let all: Vec<(f64, f64)> = tris.iter().flat_map(|t| t.p).collect();
    let (lo, hi) = bounds(&all);
    let n = (tris.len() as f64).sqrt().ceil().clamp(1.0, 128.0) as usize;
    let mut grid = Grid {
        u0: lo.0,
        v0: lo.1,
        inv_cu: n as f64 / (hi.0 - lo.0).max(1e-12),
        inv_cv: n as f64 / (hi.1 - lo.1).max(1e-12),
        n,
        cells: vec![Vec::new(); n * n],
    };
    for (ti, t) in tris.iter().enumerate() {
        let (tlo, thi) = bounds(&t.p);
        let (cu0, cu1, cv0, cv1) = grid.range(tlo, thi);
        for cv in cv0..=cv1 {
            for cu in cu0..=cu1 {
                grid.cells[cv * n + cu].push(ti as u32);
            }
        }
    }
    grid
}

/// The `t` sub-interval of segment `(a, b)` (view-space points) that lies behind `tri`.
fn occluded_interval(tri: &Tri, a: (f64, f64, f64), b: (f64, f64, f64), tol: f64, depth_eps: f64) -> Option<(f64, f64)> {
    let (du, dv) = (b.0 - a.0, b.1 - a.1);
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    // Inside the triangle: three half-planes, each linear in t (Cyrus-Beck).
    for i in 0..3 {
        let (p, q) = (tri.p[i], tri.p[(i + 1) % 3]);
        let (ex, ey) = (q.0 - p.0, q.1 - p.1);
        let c0 = tri.sign * (ex * (a.1 - p.1) - ey * (a.0 - p.0)) + tol;
        let c1 = tri.sign * (ex * dv - ey * du);
        if c1 == 0.0 {
            if c0 < 0.0 {
                return None;
            }
        } else if c1 > 0.0 {
            t0 = t0.max(-c0 / c1);
        } else {
            t1 = t1.min(-c0 / c1);
        }
        if t0 >= t1 {
            return None;
        }
    }
    // Edge is farther than the triangle plane by more than `depth_eps`: g(t) = g0 + g1 * t > eps.
    let g0 = a.2 - (tri.d0 + tri.gu * (a.0 - tri.p[0].0) + tri.gv * (a.1 - tri.p[0].1));
    let g1 = (b.2 - a.2) - (tri.gu * du + tri.gv * dv);
    if g1 == 0.0 {
        if g0 <= depth_eps {
            return None;
        }
    } else if g1 > 0.0 {
        t0 = t0.max((depth_eps - g0) / g1);
    } else {
        t1 = t1.min((depth_eps - g0) / g1);
    }
    (t1 - t0 > 1e-12).then_some((t0, t1))
}

/// Visible 3D sub-segments of `edges` as seen through `cam`. Output follows input order and, within
/// an edge, increasing parameter, so repeated calls give identical results.
pub(super) fn visible_segments(mesh: &PolyMesh, cam: &OrthoCam, edges: &[(Vec3, Vec3)]) -> Vec<(Vec3, Vec3)> {
    let (u_min, u_max, v_min, v_max, d_min, d_max) = project_view_bounds(&mesh.verts, cam);
    let uv_scale = (u_max - u_min).max(v_max - v_min);
    if !uv_scale.is_finite() || uv_scale <= 0.0 {
        return edges.to_vec();
    }
    let depth_scale = (d_max - d_min).max(uv_scale);
    if !depth_scale.is_finite() {
        return edges.to_vec();
    }
    let tris = project_triangles(mesh, cam);
    if tris.is_empty() {
        return edges.to_vec();
    }
    let grid = build_grid(&tris);
    let (depth_eps, tol) = (1e-6 * depth_scale, 1e-12 * uv_scale * uv_scale);
    let mut seen = vec![u32::MAX; tris.len()];
    let mut out = Vec::with_capacity(edges.len());
    let mut occluded: Vec<(f64, f64)> = Vec::new();

    'edge: for (ei, &(pa, pb)) in edges.iter().enumerate() {
        let a = (pa.dot(cam.right), pa.dot(cam.up), pa.dot(cam.fwd));
        let b = (pb.dot(cam.right), pb.dot(cam.up), pb.dot(cam.fwd));
        let (lo, hi) = ((a.0.min(b.0), a.1.min(b.1)), (a.0.max(b.0), a.1.max(b.1)));
        if !(lo.0.is_finite() && lo.1.is_finite() && hi.0.is_finite() && hi.1.is_finite()) {
            out.push((pa, pb));
            continue;
        }
        occluded.clear();
        let (cu0, cu1, cv0, cv1) = grid.range(lo, hi);
        for cv in cv0..=cv1 {
            for cu in cu0..=cu1 {
                for &ti in &grid.cells[cv * grid.n + cu] {
                    if seen[ti as usize] == ei as u32 {
                        continue;
                    }
                    seen[ti as usize] = ei as u32;
                    if let Some(iv) = occluded_interval(&tris[ti as usize], a, b, tol, depth_eps) {
                        if iv == (0.0, 1.0) {
                            continue 'edge;
                        }
                        occluded.push(iv);
                    }
                }
            }
        }
        if occluded.is_empty() {
            out.push((pa, pb));
            continue;
        }
        occluded.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
        let mut cur = 0.0f64;
        let mut emit = |s: f64, e: f64| {
            if e - s > 1e-9 {
                out.push((pa.lerp(pb, s), pa.lerp(pb, e)));
            }
        };
        for &(s, e) in &occluded {
            if s > cur {
                emit(cur, s);
            }
            cur = cur.max(e);
        }
        if cur < 1.0 {
            emit(cur, 1.0);
        }
    }
    out
}
