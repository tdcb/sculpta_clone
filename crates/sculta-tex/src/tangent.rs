//! Pure-Rust MikkTSpace-style tangent space generator for glTF 2.0 (`TANGENT` VEC4<f32>).
//!
//! Computes angle-weighted face-corner tangents in right-handed space, groups only corners
//! sharing identical position, normal, UV0, and handedness sign, and splits seam vertices
//! cleanly so tangent-space normal maps render consistently across Unreal, Unity, Godot,
//! Blender, and Sculta's PBR previewer.

use sculta_core::math::Vec3;
use sculta_core::PolyMesh;
use std::collections::HashMap;

/// An indexed, seam-split triangle mesh with per-vertex position, smooth normal, UV0,
/// tangent (`[tx, ty, tz, handedness]`), and per-vertex curvature & cavity attributes.
#[derive(Debug, Clone)]
pub struct RenderMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub tangents: Vec<[f32; 4]>,
    /// Convex edge-wear curvature in `[0.0, 1.0]` per vertex.
    pub edge_wear: Vec<f32>,
    /// Concave crevice cavity in `[0.0, 1.0]` per vertex.
    pub cavity: Vec<f32>,
    pub indices: Vec<u32>,
}

/// Build a seam-split `RenderMesh` in Sculta's native Z-up coordinates with smooth
/// crease-aware normals, MikkTSpace-style `TANGENT`s, and dihedral edge curvature/cavity.
pub fn build_render_mesh(mesh: &PolyMesh, smooth_angle_deg: f64) -> RenderMesh {
    let crease_cos = smooth_angle_deg.to_radians().cos();

    // 1. Compute per-face normals and per-edge dihedral curvature/cavity
    let nf = mesh.faces.len();
    let mut face_normals = Vec::with_capacity(nf);
    for fi in 0..nf {
        face_normals.push(mesh.face_normal(fi));
    }

    let (vert_edge_wear, vert_cavity) = compute_vertex_curvature(mesh, &face_normals);

    // 2. Build per-vertex incident face list for smooth crease-aware normals
    let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); mesh.verts.len()];
    for (fi, f) in mesh.faces.iter().enumerate() {
        for &vi in &f.verts {
            if vi < vert_faces.len() {
                vert_faces[vi].push(fi);
            }
        }
    }

    // 3. Emit unindexed triangle corners with position, smooth normal, UV0, curvature
    struct Corner {
        vi: usize,
        pos: Vec3,
        normal: Vec3,
        uv: [f32; 2],
        edge_wear: f32,
        cavity: f32,
        tangent_acc: Vec3,
        sign: f32,
    }

    let mut corners: Vec<Corner> = Vec::with_capacity(nf * 6);
    for (fi, face) in mesh.faces.iter().enumerate() {
        let fnrm = face_normals[fi];
        let has_uvs = face.uvs.len() == face.verts.len();
        let n = face.verts.len();
        if n < 3 {
            continue;
        }
        // Ear/fan triangulation preserving face-corner UV indices
        let tris = triangulate_face_corners(mesh, fi);
        for [c0, c1, c2] in tris {
            let tri_c = [c0, c1, c2];
            let mut tri_pos = [Vec3::ZERO; 3];
            let mut tri_uv = [[0.0f32; 2]; 3];
            let mut tri_nrm = [Vec3::ZERO; 3];
            let mut tri_vi = [0usize; 3];

            for k in 0..3 {
                let ci = tri_c[k];
                let vi = face.verts[ci];
                tri_vi[k] = vi;
                tri_pos[k] = mesh.verts[vi];
                tri_uv[k] = if has_uvs {
                    face.uvs[ci]
                } else {
                    fallback_box_uv(tri_pos[k], fnrm)
                };
                // Crease-aware smooth normal
                let mut acc = Vec3::ZERO;
                for &nfi in &vert_faces[vi] {
                    let nn = face_normals[nfi];
                    if nn.dot(fnrm) >= crease_cos {
                        acc += nn;
                    }
                }
                let l = acc.len();
                tri_nrm[k] = if l > 1e-12 { acc / l } else { fnrm };
            }

            let e1 = tri_pos[1] - tri_pos[0];
            let e2 = tri_pos[2] - tri_pos[0];
            let ds1 = (tri_uv[1][0] - tri_uv[0][0]) as f64;
            let dt1 = (tri_uv[1][1] - tri_uv[0][1]) as f64;
            let ds2 = (tri_uv[2][0] - tri_uv[0][0]) as f64;
            let dt2 = (tri_uv[2][1] - tri_uv[0][1]) as f64;
            let det = dt2 * ds1 - ds2 * dt1;

            let (tri_t, handedness) = if det.abs() > 1e-12 {
                let inv = 1.0 / det;
                let s = (e1 * dt2 - e2 * dt1) * inv;
                let sl = s.len();
                if sl > 1e-12 {
                    (s / sl, if det >= 0.0 { 1.0f32 } else { -1.0f32 })
                } else {
                    (orthonormal_tangent(fnrm), 1.0f32)
                }
            } else {
                (orthonormal_tangent(fnrm), 1.0f32)
            };

            // Angle weights at each triangle corner
            let edges = [
                (tri_pos[1] - tri_pos[0], tri_pos[2] - tri_pos[0]),
                (tri_pos[2] - tri_pos[1], tri_pos[0] - tri_pos[1]),
                (tri_pos[0] - tri_pos[2], tri_pos[1] - tri_pos[2]),
            ];
            for k in 0..3 {
                let (ea, eb) = edges[k];
                let la = ea.len();
                let lb = eb.len();
                let angle = if la > 1e-12 && lb > 1e-12 {
                    (ea.dot(eb) / (la * lb)).clamp(-1.0, 1.0).acos()
                } else {
                    std::f64::consts::FRAC_PI_3
                };
                let vi = tri_vi[k];
                corners.push(Corner {
                    vi,
                    pos: tri_pos[k],
                    normal: tri_nrm[k],
                    uv: tri_uv[k],
                    edge_wear: vert_edge_wear[vi],
                    cavity: vert_cavity[vi],
                    tangent_acc: tri_t * angle,
                    sign: handedness,
                });
            }
        }
    }

    // 4. Weld corners sharing (vi, quantized normal, quantized UV, handedness sign)
    //    and sum their angle-weighted tangents
    #[derive(Hash, PartialEq, Eq)]
    struct WeldKey {
        vi: usize,
        nx: i32,
        ny: i32,
        nz: i32,
        u: i32,
        v: i32,
        sign: i8,
    }

    let mut weld_map: HashMap<WeldKey, u32> = HashMap::with_capacity(corners.len());
    let mut positions = Vec::new();
    let mut normals_v = Vec::new();
    let mut uvs = Vec::new();
    let mut tangent_sums: Vec<Vec3> = Vec::new();
    let mut signs: Vec<f32> = Vec::new();
    let mut edge_wear = Vec::new();
    let mut cavity = Vec::new();
    let mut indices = Vec::with_capacity(corners.len());

    for c in &corners {
        let key = WeldKey {
            vi: c.vi,
            nx: (c.normal.x * 10_000.0).round() as i32,
            ny: (c.normal.y * 10_000.0).round() as i32,
            nz: (c.normal.z * 10_000.0).round() as i32,
            u: (c.uv[0] * 100_000.0).round() as i32,
            v: (c.uv[1] * 100_000.0).round() as i32,
            sign: if c.sign >= 0.0 { 1 } else { -1 },
        };
        if let Some(&idx) = weld_map.get(&key) {
            tangent_sums[idx as usize] += c.tangent_acc;
            indices.push(idx);
        } else {
            let idx = positions.len() as u32;
            weld_map.insert(key, idx);
            positions.push([c.pos.x as f32, c.pos.y as f32, c.pos.z as f32]);
            normals_v.push(c.normal);
            uvs.push(c.uv);
            tangent_sums.push(c.tangent_acc);
            signs.push(c.sign);
            edge_wear.push(c.edge_wear);
            cavity.push(c.cavity);
            indices.push(idx);
        }
    }

    // 5. Gram-Schmidt orthogonalize each tangent against its vertex normal
    let mut normals = Vec::with_capacity(normals_v.len());
    let mut tangents = Vec::with_capacity(normals_v.len());
    for ((&n, &ts), &w) in normals_v.iter().zip(&tangent_sums).zip(&signs) {
        let n_unit = n / n.len().max(1e-12);
        let t_orth = ts - n_unit * n_unit.dot(ts);
        let t_len = t_orth.len();
        let t_unit = if t_len > 1e-12 {
            t_orth / t_len
        } else {
            orthonormal_tangent(n_unit)
        };
        normals.push([n_unit.x as f32, n_unit.y as f32, n_unit.z as f32]);
        tangents.push([t_unit.x as f32, t_unit.y as f32, t_unit.z as f32, w]);
    }

    RenderMesh {
        positions,
        normals,
        uvs,
        tangents,
        edge_wear,
        cavity,
        indices,
    }
}

/// Compute per-vertex convex edge wear (`[0, 1]`) and concave cavity (`[0, 1]`)
/// directly from mesh dihedral angles (positive dihedral = sharp convex edge;
/// negative dihedral = concave crevice/corner).
fn compute_vertex_curvature(mesh: &PolyMesh, face_normals: &[Vec3]) -> (Vec<f32>, Vec<f32>) {
    let nv = mesh.verts.len();
    let mut wear = vec![0.0f32; nv];
    let mut cav = vec![0.0f32; nv];

    // Directed half-edge map: (u, v) -> face_idx
    let mut half_edges: HashMap<(usize, usize), usize> = HashMap::with_capacity(mesh.faces.len() * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let m = f.verts.len();
        for k in 0..m {
            let a = f.verts[k];
            let b = f.verts[(k + 1) % m];
            half_edges.insert((a, b), fi);
        }
    }

    for (&(a, b), &fa) in &half_edges {
        if a >= b {
            continue;
        }
        let Some(&fb) = half_edges.get(&(b, a)) else {
            continue;
        };
        let na = face_normals[fa];
        let nb = face_normals[fb];
        let dot = na.dot(nb).clamp(-1.0, 1.0);
        let angle = dot.acos(); // 0 = flat, PI/2 = 90deg edge
        if angle < 0.08 {
            continue;
        }
        // Determine convex vs concave using face centroids relative to edge normal
        let ca = mesh.face_centroid(fa);
        let cb = mesh.face_centroid(fb);
        let sign = (cb - ca).dot(na); // < 0 means convex outward corner, > 0 means concave fold
        let strength = ((angle - 0.12) / 1.25).clamp(0.0, 1.0) as f32;
        if sign < 0.0 {
            wear[a] = wear[a].max(strength);
            wear[b] = wear[b].max(strength);
        } else {
            cav[a] = cav[a].max(strength);
            cav[b] = cav[b].max(strength);
        }
    }

    (wear, cav)
}

/// Triangulate a face returning corner indices `(0..face.verts.len())` matching `Face::uvs`.
fn triangulate_face_corners(mesh: &PolyMesh, fi: usize) -> Vec<[usize; 3]> {
    let face = &mesh.faces[fi];
    let n = face.verts.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }
    if n == 4 {
        return vec![[0, 1, 2], [0, 2, 3]];
    }
    // Map triangulate_face vertex indices back to face-local corners
    let tris = mesh.triangulate_face(fi);
    let mut out = Vec::with_capacity(tris.len());
    for [va, vb, vc] in tris {
        let ca = face.verts.iter().position(|&v| v == va);
        let cb = face.verts.iter().position(|&v| v == vb);
        let cc = face.verts.iter().position(|&v| v == vc);
        if let (Some(a), Some(b), Some(c)) = (ca, cb, cc) {
            out.push([a, b, c]);
        }
    }
    if out.is_empty() {
        for k in 1..(n - 1) {
            out.push([0, k, k + 1]);
        }
    }
    out
}

#[inline]
fn orthonormal_tangent(n: Vec3) -> Vec3 {
    let up = if n.z.abs() < 0.9 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let c = up.cross(n);
    c / c.len().max(1e-12)
}

#[inline]
fn fallback_box_uv(p: Vec3, n: Vec3) -> [f32; 2] {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if az >= ax && az >= ay {
        [(p.x * 0.5 + 0.5) as f32, (p.y * 0.5 + 0.5) as f32]
    } else if ax >= ay {
        [(p.y * 0.5 + 0.5) as f32, (p.z * 0.5 + 0.5) as f32]
    } else {
        [(p.x * 0.5 + 0.5) as f32, (p.z * 0.5 + 0.5) as f32]
    }
}
