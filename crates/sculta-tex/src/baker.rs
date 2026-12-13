//! Pure-Rust UV-space geometry mesh-map baker.
//!
//! Rasterizes a mesh's UV0 atlas (`[0, 1]^2`) into dense per-texel geometry channels:
//! - Object-space 3D `position` (enables seamless 3D procedural texturing)
//! - Interpolated smooth `normal` and MikkTSpace `tangent` (`[tx, ty, tz, w]`)
//! - BVH hemisphere-raytraced Ambient Occlusion (`ao`)
//! - Exact 3D edge-distance convex `edge_wear` and concave `cavity` masks
//! - Normalized Z-height (`height_z`) for ground grime/mud and top dust
//! - Multi-pass UV island margin dilation (bleed padding) to prevent mipmap seam halos.

use crate::tangent::RenderMesh;
use sculta_core::math::{Aabb, Vec3};
use sculta_core::PolyMesh;
use std::collections::HashMap;

/// Configuration for the geometry map baker.
#[derive(Debug, Clone)]
pub struct BakeOptions {
    /// Square texture resolution in pixels (`64..=2048`, default `512`).
    pub resolution: u32,
    /// Number of hemisphere rays per covered texel for Ambient Occlusion (`0` disables raytraced AO).
    pub ao_samples: u32,
    /// Maximum ray distance for AO as a fraction of bounding-box diagonal (default `0.28`).
    pub ao_radius_frac: f32,
    /// Physical falloff width of convex edge-wear / concave cavity masks as a fraction of bbox diagonal.
    pub edge_width_frac: f32,
    /// Number of 1-pixel dilation passes outside UV islands (default `12`).
    pub dilation_px: u32,
    /// Smooth-normal crease angle in degrees (default `35.0`).
    pub smooth_angle_deg: f64,
}

impl Default for BakeOptions {
    fn default() -> Self {
        Self {
            resolution: 512,
            ao_samples: 16,
            ao_radius_frac: 0.28,
            edge_width_frac: 0.032,
            dilation_px: 12,
            smooth_angle_deg: 35.0,
        }
    }
}

/// Dense UV-space geometry maps baked from a `PolyMesh`.
#[derive(Debug, Clone)]
pub struct BakedMaps {
    pub width: u32,
    pub height: u32,
    /// Bounding box min/max in Z-up model coordinates.
    pub bbox_min: [f32; 3],
    pub bbox_max: [f32; 3],
    /// Characteristic scale (bounding box diagonal).
    pub diag: f32,
    /// Per-texel 3D object-space position.
    pub position: Vec<[f32; 3]>,
    /// Per-texel unit smooth normal.
    pub normal: Vec<[f32; 3]>,
    /// Per-texel unit tangent + bitangent handedness `w`.
    pub tangent: Vec<[f32; 4]>,
    /// Per-texel Ambient Occlusion in `[0.0, 1.0]` (`1.0` = unoccluded, `0.0` = deep crevice).
    pub ao: Vec<f32>,
    /// Per-texel convex sharp-edge wear mask in `[0.0, 1.0]`.
    pub edge_wear: Vec<f32>,
    /// Per-texel concave crease/cavity mask in `[0.0, 1.0]`.
    pub cavity: Vec<f32>,
    /// Per-texel normalized Z height in `[0.0, 1.0]`.
    pub height_z: Vec<f32>,
    /// True for texels inside a UV triangle before dilation.
    pub coverage: Vec<bool>,
    /// Fraction of texels inside UV islands (`0.0..=1.0`).
    pub uv_coverage_ratio: f32,
}

/// Combined multi-mesh triangle BVH occluder used to bake cross-part Ambient Occlusion
/// and contact-joint cavity shadows across an entire multi-part scene.
pub struct SceneOccluder {
    bvh: TriBvh,
    scene_diag: f32,
}

impl SceneOccluder {
    /// Build a single combined triangle BVH over all meshes in a scene.
    pub fn from_meshes<'a>(meshes: impl IntoIterator<Item = &'a PolyMesh>) -> Self {
        let mut collected = Vec::new();
        let mut min_v = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut max_v = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for m in meshes {
            if m.faces.is_empty() || m.verts.is_empty() {
                continue;
            }
            let bb = m.aabb();
            min_v = min_v.min(bb.min);
            max_v = max_v.max(bb.max);
            collected.push(m);
        }
        let scene_diag = if collected.is_empty() {
            0.0
        } else {
            let ext = max_v - min_v;
            (ext.x * ext.x + ext.y * ext.y + ext.z * ext.z).sqrt() as f32
        };
        Self {
            bvh: TriBvh::build_many(collected),
            scene_diag,
        }
    }

    /// Returns `true` when the occluder contains no triangles.
    pub fn is_empty(&self) -> bool {
        self.bvh.nodes.is_empty()
    }
}

/// Bake all geometry maps for `mesh` using its seam-split `render_mesh`.
pub fn bake_geometry_maps(
    mesh: &PolyMesh,
    render_mesh: &RenderMesh,
    opts: &BakeOptions,
) -> BakedMaps {
    bake_geometry_maps_with_occluder(mesh, render_mesh, opts, None)
}

/// Bake all geometry maps for `mesh`, optionally raytracing Ambient Occlusion and contact-joint
/// cavity against a shared multi-part [`SceneOccluder`].
pub fn bake_geometry_maps_with_occluder(
    mesh: &PolyMesh,
    render_mesh: &RenderMesh,
    opts: &BakeOptions,
    scene_occluder: Option<&SceneOccluder>,
) -> BakedMaps {
    let w = opts.resolution.clamp(64, 2048);
    let h = w;
    let total = (w as usize) * (h as usize);

    let bb = mesh.aabb();
    let bbox_min = [bb.min.x as f32, bb.min.y as f32, bb.min.z as f32];
    let bbox_max = [bb.max.x as f32, bb.max.y as f32, bb.max.z as f32];
    let dx = bbox_max[0] - bbox_min[0];
    let dy = bbox_max[1] - bbox_min[1];
    let dz = bbox_max[2] - bbox_min[2];
    let diag = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);
    let inv_z = if dz > 1e-5 { 1.0 / dz } else { 0.0 };

    let mut position = vec![[0.0f32; 3]; total];
    let mut normal = vec![[0.0f32, 0.0, 1.0]; total];
    let mut tangent = vec![[1.0f32, 0.0, 0.0, 1.0]; total];
    let mut ao = vec![1.0f32; total];
    let mut edge_wear = vec![0.0f32; total];
    let mut cavity = vec![0.0f32; total];
    let mut height_z = vec![0.5f32; total];
    let mut coverage = vec![false; total];

    // 1. Rasterize all UV triangles into geometry G-buffer
    let wf = (w - 1) as f32;
    let hf = (h - 1) as f32;
    for tri in render_mesh.indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let uv0 = render_mesh.uvs[i0];
        let uv1 = render_mesh.uvs[i1];
        let uv2 = render_mesh.uvs[i2];

        let sx0 = uv0[0] * wf;
        let sy0 = uv0[1] * hf;
        let sx1 = uv1[0] * wf;
        let sy1 = uv1[1] * hf;
        let sx2 = uv2[0] * wf;
        let sy2 = uv2[1] * hf;

        let area = (sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0);
        if area.abs() < 1e-6 {
            continue;
        }
        let inv_a = 1.0 / area;

        let min_x = sx0.min(sx1).min(sx2).floor().max(0.0) as usize;
        let max_x = sx0.max(sx1).max(sx2).ceil().min(wf) as usize;
        let min_y = sy0.min(sy1).min(sy2).floor().max(0.0) as usize;
        let max_y = sy0.max(sy1).max(sy2).ceil().min(hf) as usize;

        let p0 = render_mesh.positions[i0];
        let p1 = render_mesh.positions[i1];
        let p2 = render_mesh.positions[i2];
        let n0 = render_mesh.normals[i0];
        let n1 = render_mesh.normals[i1];
        let n2 = render_mesh.normals[i2];
        let t0 = render_mesh.tangents[i0];
        let t1 = render_mesh.tangents[i1];
        let t2 = render_mesh.tangents[i2];

        for py_i in min_y..=max_y {
            let py = py_i as f32 + 0.5;
            let row = py_i * (w as usize);
            for px_i in min_x..=max_x {
                let px = px_i as f32 + 0.5;
                let w0 = ((sx1 - px) * (sy2 - py) - (sx2 - px) * (sy1 - py)) * inv_a;
                let w1 = ((sx2 - px) * (sy0 - py) - (sx0 - px) * (sy2 - py)) * inv_a;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-3 || w1 < -1e-3 || w2 < -1e-3 {
                    continue;
                }
                let idx = row + px_i;
                let px3 = w0 * p0[0] + w1 * p1[0] + w2 * p2[0];
                let py3 = w0 * p0[1] + w1 * p1[1] + w2 * p2[1];
                let pz3 = w0 * p0[2] + w1 * p1[2] + w2 * p2[2];
                position[idx] = [px3, py3, pz3];

                let nx = w0 * n0[0] + w1 * n1[0] + w2 * n2[0];
                let ny = w0 * n0[1] + w1 * n1[1] + w2 * n2[1];
                let nz = w0 * n0[2] + w1 * n1[2] + w2 * n2[2];
                let nl = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-8);
                normal[idx] = [nx / nl, ny / nl, nz / nl];

                let tx = w0 * t0[0] + w1 * t1[0] + w2 * t2[0];
                let ty = w0 * t0[1] + w1 * t1[1] + w2 * t2[1];
                let tz = w0 * t0[2] + w1 * t1[2] + w2 * t2[2];
                let tl = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-8);
                tangent[idx] = [tx / tl, ty / tl, tz / tl, t0[3]];

                height_z[idx] = ((pz3 - bbox_min[2]) * inv_z).clamp(0.0, 1.0);
                coverage[idx] = true;
            }
        }
    }

    // 2. Extract sharp convex & concave edge segments + build edge BVH for crisp physical edge-wear & cavity
    let edge_radius = (diag * opts.edge_width_frac).max(1e-4);
    let (convex_edges, concave_edges) = extract_feature_edges(mesh);
    let convex_bvh = EdgeBvh::build(convex_edges);
    let concave_bvh = EdgeBvh::build(concave_edges);

    // 3. Build or reuse triangle BVH for hemisphere Ambient Occlusion & contact-joint raycasting
    let local_bvh = if opts.ao_samples > 0 && scene_occluder.is_none() {
        Some(TriBvh::build(mesh))
    } else {
        None
    };
    let tri_bvh = if opts.ao_samples > 0 {
        scene_occluder.map(|o| &o.bvh).or(local_bvh.as_ref())
    } else {
        None
    };
    let scene_diag = scene_occluder.map(|o| o.scene_diag).unwrap_or(diag);
    let ao_radius = (diag * opts.ao_radius_frac)
        .max(scene_diag * opts.ao_radius_frac * 0.45) as f64;
    let ao_bias = (diag * 1.5e-3).max(scene_diag * 5e-4) as f64;
    let contact_radius = (edge_radius * 2.5) as f64;
    let hemi_dirs = fibonacci_hemisphere_dirs(opts.ao_samples as usize);

    let mut covered_count = 0usize;
    for idx in 0..total {
        if !coverage[idx] {
            continue;
        }
        covered_count += 1;
        let p = position[idx];
        let n = normal[idx];

        // Exact 3D distance to nearest convex/concave feature edge
        if let Some((dist, strength)) = convex_bvh.nearest_within(p, edge_radius) {
            let t = (1.0 - dist / edge_radius).clamp(0.0, 1.0);
            edge_wear[idx] = (t * t * (3.0 - 2.0 * t) * strength).clamp(0.0, 1.0);
        }
        if let Some((dist, strength)) = concave_bvh.nearest_within(p, edge_radius * 1.35) {
            let t = (1.0 - dist / (edge_radius * 1.35)).clamp(0.0, 1.0);
            cavity[idx] = (t * t * (3.0 - 2.0 * t) * strength).clamp(0.0, 1.0);
        }

        // Hemisphere raytraced AO (supports both self-occlusion and multi-part scene contact shadows)
        if let Some(bvh) = tri_bvh {
            let origin = Vec3::new(
                p[0] as f64 + n[0] as f64 * ao_bias,
                p[1] as f64 + n[1] as f64 * ao_bias,
                p[2] as f64 + n[2] as f64 * ao_bias,
            );
            let nv = Vec3::new(n[0] as f64, n[1] as f64, n[2] as f64);
            let up = if nv.z.abs() < 0.9 {
                Vec3::new(0.0, 0.0, 1.0)
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            let t_raw = up.cross(nv);
            let t_ax = t_raw / t_raw.len().max(1e-12);
            let b_ax = nv.cross(t_ax);

            // Deterministic per-texel azimuthal jitter (R2 low-discrepancy rotation)
            let tx = (idx % (w as usize)) as u32;
            let ty = (idx / (w as usize)) as u32;
            let rot = ((tx.wrapping_mul(73_856_093) ^ ty.wrapping_mul(19_349_663)) & 0xFFFF) as f64
                * (std::f64::consts::TAU / 65536.0);
            let (sin_r, cos_r) = rot.sin_cos();

            let mut occluded = 0.0f32;
            let mut close_occluded = 0.0f32;
            for &[lx, ly, lz] in &hemi_dirs {
                let rx = lx * cos_r - ly * sin_r;
                let ry = lx * sin_r + ly * cos_r;
                let dir = t_ax * rx + b_ax * ry + nv * lz;
                if let Some(hit_t) = bvh.closest_hit_within(origin, dir, ao_radius) {
                    // Distance-weighted occlusion: close crevices darken much more than distant surfaces
                    let falloff = (1.0 - (hit_t / ao_radius) as f32).clamp(0.0, 1.0);
                    occluded += 0.35 + 0.65 * falloff;
                    if hit_t < contact_radius {
                        let c_falloff = (1.0 - (hit_t / contact_radius) as f32).clamp(0.0, 1.0);
                        close_occluded += 0.45 + 0.55 * c_falloff;
                    }
                }
            }
            let inv_n = 1.0 / (hemi_dirs.len().max(1) as f32);
            let raw_ao = 1.0 - (occluded * inv_n);
            let close_frac = close_occluded * inv_n;
            if close_frac > 0.12 {
                let ct = ((close_frac - 0.12) / (0.65 - 0.12)).clamp(0.0, 1.0);
                let contact_cav = ct * ct * (3.0 - 2.0 * ct);
                cavity[idx] = cavity[idx].max(contact_cav);
            }
            // Combine raytraced AO with geometric & contact cavity for crisp inner folds
            ao[idx] = (raw_ao * (1.0 - 0.32 * cavity[idx])).clamp(0.05, 1.0);
        }
    }

    // 4. Multi-pass UV island dilation (fills gutter pixels outside UV borders cleanly)
    let mut valid = coverage.clone();
    let mut next_valid = valid.clone();
    let wi = w as isize;
    let hi = h as isize;
    for _ in 0..opts.dilation_px {
        let mut changed = false;
        let prev_pos = position.clone();
        let prev_nrm = normal.clone();
        let prev_tan = tangent.clone();
        let prev_ao = ao.clone();
        let prev_wear = edge_wear.clone();
        let prev_cav = cavity.clone();
        let prev_hz = height_z.clone();

        for y in 0..hi {
            for x in 0..wi {
                let idx = (y * wi + x) as usize;
                if valid[idx] {
                    continue;
                }
                let mut cnt = 0.0f32;
                let mut sp = [0.0f32; 3];
                let mut sn = [0.0f32; 3];
                let mut st = [0.0f32; 3];
                let mut sw = 1.0f32;
                let mut sao = 0.0f32;
                let mut swear = 0.0f32;
                let mut scav = 0.0f32;
                let mut shz = 0.0f32;

                for dy in -1..=1 {
                    let ny = y + dy;
                    if ny < 0 || ny >= hi {
                        continue;
                    }
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x + dx;
                        if nx < 0 || nx >= wi {
                            continue;
                        }
                        let nidx = (ny * wi + nx) as usize;
                        if valid[nidx] {
                            sp[0] += prev_pos[nidx][0];
                            sp[1] += prev_pos[nidx][1];
                            sp[2] += prev_pos[nidx][2];
                            sn[0] += prev_nrm[nidx][0];
                            sn[1] += prev_nrm[nidx][1];
                            sn[2] += prev_nrm[nidx][2];
                            st[0] += prev_tan[nidx][0];
                            st[1] += prev_tan[nidx][1];
                            st[2] += prev_tan[nidx][2];
                            sw = prev_tan[nidx][3];
                            sao += prev_ao[nidx];
                            swear += prev_wear[nidx];
                            scav += prev_cav[nidx];
                            shz += prev_hz[nidx];
                            cnt += 1.0;
                        }
                    }
                }
                if cnt > 0.0 {
                    let inv = 1.0 / cnt;
                    position[idx] = [sp[0] * inv, sp[1] * inv, sp[2] * inv];
                    let nl = (sn[0] * sn[0] + sn[1] * sn[1] + sn[2] * sn[2]).sqrt().max(1e-8);
                    normal[idx] = [sn[0] / nl, sn[1] / nl, sn[2] / nl];
                    let tl = (st[0] * st[0] + st[1] * st[1] + st[2] * st[2]).sqrt().max(1e-8);
                    tangent[idx] = [st[0] / tl, st[1] / tl, st[2] / tl, sw];
                    ao[idx] = sao * inv;
                    edge_wear[idx] = swear * inv;
                    cavity[idx] = scav * inv;
                    height_z[idx] = shz * inv;
                    next_valid[idx] = true;
                    changed = true;
                }
            }
        }
        valid.copy_from_slice(&next_valid);
        if !changed {
            break;
        }
    }

    BakedMaps {
        width: w,
        height: h,
        bbox_min,
        bbox_max,
        diag,
        position,
        normal,
        tangent,
        ao,
        edge_wear,
        cavity,
        height_z,
        coverage,
        uv_coverage_ratio: covered_count as f32 / (total.max(1) as f32),
    }
}

/// Cosine-weighted Fibonacci hemisphere directions (`z > 0.08`).
fn fibonacci_hemisphere_dirs(n: usize) -> Vec<[f64; 3]> {
    if n == 0 {
        return Vec::new();
    }
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut dirs = Vec::with_capacity(n);
    for i in 0..n {
        let u = (i as f64 + 0.5) / (n as f64);
        let z = (1.0 - u * 0.92).sqrt();
        let r = (1.0 - z * z).max(0.0).sqrt();
        let theta = golden * (i as f64);
        dirs.push([r * theta.cos(), r * theta.sin(), z]);
    }
    dirs
}

// ---------- Feature Edge Extraction & Segment BVH ----------

#[derive(Clone, Copy)]
struct FeatureEdge {
    a: [f32; 3],
    b: [f32; 3],
    strength: f32,
    min: [f32; 3],
    max: [f32; 3],
    centroid: [f32; 3],
}

fn extract_feature_edges(mesh: &PolyMesh) -> (Vec<FeatureEdge>, Vec<FeatureEdge>) {
    let nf = mesh.faces.len();
    let face_n: Vec<Vec3> = (0..nf).map(|fi| mesh.face_normal(fi)).collect();
    let face_c: Vec<Vec3> = (0..nf).map(|fi| mesh.face_centroid(fi)).collect();

    let mut half_edges: HashMap<(usize, usize), usize> = HashMap::with_capacity(nf * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let m = f.verts.len();
        for k in 0..m {
            half_edges.insert((f.verts[k], f.verts[(k + 1) % m]), fi);
        }
    }

    let mut convex = Vec::new();
    let mut concave = Vec::new();
    for (&(va, vb), &fa) in &half_edges {
        if va >= vb {
            continue;
        }
        let Some(&fb) = half_edges.get(&(vb, va)) else {
            continue;
        };
        let na = face_n[fa];
        let nb = face_n[fb];
        let angle = na.dot(nb).clamp(-1.0, 1.0).acos();
        if angle < 0.24 {
            continue;
        }
        let strength = ((angle - 0.20) / 1.15).clamp(0.0, 1.0) as f32;
        let pa = mesh.verts[va];
        let pb = mesh.verts[vb];
        let a = [pa.x as f32, pa.y as f32, pa.z as f32];
        let b = [pb.x as f32, pb.y as f32, pb.z as f32];
        let fe = FeatureEdge {
            a,
            b,
            strength,
            min: [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])],
            max: [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])],
            centroid: [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5],
        };
        let sign = (face_c[fb] - face_c[fa]).dot(na);
        if sign < 0.0 {
            convex.push(fe);
        } else {
            concave.push(fe);
        }
    }
    (convex, concave)
}

#[derive(Clone, Copy)]
struct EdgeBvhNode {
    min: [f32; 3],
    max: [f32; 3],
    left: u32,
    right: u32,
    count: u32,
}

struct EdgeBvh {
    edges: Vec<FeatureEdge>,
    indices: Vec<u32>,
    nodes: Vec<EdgeBvhNode>,
}

impl EdgeBvh {
    fn build(edges: Vec<FeatureEdge>) -> Self {
        if edges.is_empty() {
            return Self {
                edges,
                indices: Vec::new(),
                nodes: Vec::new(),
            };
        }
        let mut indices: Vec<u32> = (0..edges.len() as u32).collect();
        let mut nodes = Vec::with_capacity(edges.len() * 2);
        Self::build_rec(&edges, &mut indices, &mut nodes, 0, edges.len());
        Self {
            edges,
            indices,
            nodes,
        }
    }

    fn build_rec(
        edges: &[FeatureEdge],
        indices: &mut [u32],
        nodes: &mut Vec<EdgeBvhNode>,
        start: usize,
        end: usize,
    ) -> u32 {
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for &ei in &indices[start..end] {
            let e = &edges[ei as usize];
            for k in 0..3 {
                mn[k] = mn[k].min(e.min[k]);
                mx[k] = mx[k].max(e.max[k]);
            }
        }
        let node_idx = nodes.len() as u32;
        let count = end - start;
        nodes.push(EdgeBvhNode {
            min: mn,
            max: mx,
            left: start as u32,
            right: 0,
            count: count as u32,
        });
        if count <= 4 {
            return node_idx;
        }
        let ex = [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]];
        let axis = if ex[0] >= ex[1] && ex[0] >= ex[2] {
            0
        } else if ex[1] >= ex[2] {
            1
        } else {
            2
        };
        let mid = start + count / 2;
        indices[start..end].select_nth_unstable_by(mid - start, |&ia, &ib| {
            edges[ia as usize].centroid[axis].total_cmp(&edges[ib as usize].centroid[axis])
        });
        let left = Self::build_rec(edges, indices, nodes, start, mid);
        let right = Self::build_rec(edges, indices, nodes, mid, end);
        nodes[node_idx as usize].left = left;
        nodes[node_idx as usize].right = right;
        nodes[node_idx as usize].count = 0;
        node_idx
    }

    fn nearest_within(&self, p: [f32; 3], max_r: f32) -> Option<(f32, f32)> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best_d2 = max_r * max_r;
        let mut best_strength = 0.0f32;
        let mut found = false;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if aabb_point_dist_sq(p, node.min, node.max) > best_d2 {
                continue;
            }
            if node.count > 0 {
                let s = node.left as usize;
                let e = s + node.count as usize;
                for &ei in &self.indices[s..e] {
                    let edge = &self.edges[ei as usize];
                    let d2 = segment_point_dist_sq(p, edge.a, edge.b);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_strength = edge.strength;
                        found = true;
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left;
                stack[sp + 1] = node.right;
                sp += 2;
            }
        }
        if found {
            Some((best_d2.sqrt(), best_strength))
        } else {
            None
        }
    }
}

#[inline]
fn aabb_point_dist_sq(p: [f32; 3], mn: [f32; 3], mx: [f32; 3]) -> f32 {
    let mut d2 = 0.0f32;
    for k in 0..3 {
        if p[k] < mn[k] {
            let d = mn[k] - p[k];
            d2 += d * d;
        } else if p[k] > mx[k] {
            let d = p[k] - mx[k];
            d2 += d * d;
        }
    }
    d2
}

#[inline]
fn segment_point_dist_sq(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if len2 > 1e-12 {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = p[0] - (a[0] + ab[0] * t);
    let dy = p[1] - (a[1] + ab[1] * t);
    let dz = p[2] - (a[2] + ab[2] * t);
    dx * dx + dy * dy + dz * dz
}

// ---------- Compact Triangle AABB BVH for AO Raycasting ----------

#[derive(Clone, Copy)]
struct Tri {
    v0: Vec3,
    e1: Vec3,
    e2: Vec3,
    aabb: Aabb,
    centroid: Vec3,
}

#[derive(Clone, Copy)]
struct TriNode {
    aabb: Aabb,
    left: u32,
    right: u32,
    count: u32,
}

struct TriBvh {
    tris: Vec<Tri>,
    indices: Vec<u32>,
    nodes: Vec<TriNode>,
}

impl TriBvh {
    fn build(mesh: &PolyMesh) -> Self {
        Self::build_many(std::iter::once(mesh))
    }

    fn build_many<'a>(meshes: impl IntoIterator<Item = &'a PolyMesh>) -> Self {
        let mut tris = Vec::new();
        for mesh in meshes {
            tris.reserve(mesh.faces.len() * 2);
            for fi in 0..mesh.faces.len() {
                for [ia, ib, ic] in mesh.triangulate_face(fi) {
                    let v0 = mesh.verts[ia];
                    let v1 = mesh.verts[ib];
                    let v2 = mesh.verts[ic];
                    let e1 = v1 - v0;
                    let e2 = v2 - v0;
                    if e1.cross(e2).len() < 1e-12 {
                        continue;
                    }
                    let aabb = Aabb {
                        min: v0.min(v1).min(v2),
                        max: v0.max(v1).max(v2),
                    };
                    tris.push(Tri {
                        v0,
                        e1,
                        e2,
                        aabb,
                        centroid: (v0 + v1 + v2) * (1.0 / 3.0),
                    });
                }
            }
        }
        if tris.is_empty() {
            return Self {
                tris,
                indices: Vec::new(),
                nodes: Vec::new(),
            };
        }
        let mut indices: Vec<u32> = (0..tris.len() as u32).collect();
        let mut nodes = Vec::with_capacity(tris.len() * 2);
        Self::build_rec(&tris, &mut indices, &mut nodes, 0, tris.len());
        Self {
            tris,
            indices,
            nodes,
        }
    }

    fn build_rec(
        tris: &[Tri],
        indices: &mut [u32],
        nodes: &mut Vec<TriNode>,
        start: usize,
        end: usize,
    ) -> u32 {
        let mut aabb = Aabb::empty();
        for &ti in &indices[start..end] {
            aabb.include(tris[ti as usize].aabb.min);
            aabb.include(tris[ti as usize].aabb.max);
        }
        let ni = nodes.len() as u32;
        let count = end - start;
        nodes.push(TriNode {
            aabb,
            left: start as u32,
            right: 0,
            count: count as u32,
        });
        if count <= 4 {
            return ni;
        }
        let ext = aabb.max - aabb.min;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let mid = start + count / 2;
        indices[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            let ca = tris[a as usize].centroid;
            let cb = tris[b as usize].centroid;
            let va = [ca.x, ca.y, ca.z][axis];
            let vb = [cb.x, cb.y, cb.z][axis];
            va.total_cmp(&vb)
        });
        let left = Self::build_rec(tris, indices, nodes, start, mid);
        let right = Self::build_rec(tris, indices, nodes, mid, end);
        nodes[ni as usize].left = left;
        nodes[ni as usize].right = right;
        nodes[ni as usize].count = 0;
        ni
    }

    fn closest_hit_within(&self, origin: Vec3, dir: Vec3, max_t: f64) -> Option<f64> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_d = Vec3::new(
            if dir.x.abs() > 1e-12 { 1.0 / dir.x } else { 1e12 },
            if dir.y.abs() > 1e-12 { 1.0 / dir.y } else { 1e12 },
            if dir.z.abs() > 1e-12 { 1.0 / dir.z } else { 1e12 },
        );
        let mut best_t = max_t;
        let mut hit = false;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !ray_aabb(origin, inv_d, &node.aabb, best_t) {
                continue;
            }
            if node.count > 0 {
                let s = node.left as usize;
                let e = s + node.count as usize;
                for &ti in &self.indices[s..e] {
                    if let Some(t) = ray_tri(origin, dir, &self.tris[ti as usize], best_t) {
                        best_t = t;
                        hit = true;
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left;
                stack[sp + 1] = node.right;
                sp += 2;
            }
        }
        if hit {
            Some(best_t)
        } else {
            None
        }
    }
}

#[inline]
fn ray_aabb(o: Vec3, inv_d: Vec3, bb: &Aabb, max_t: f64) -> bool {
    let tx1 = (bb.min.x - o.x) * inv_d.x;
    let tx2 = (bb.max.x - o.x) * inv_d.x;
    let tmin = tx1.min(tx2);
    let tmax = tx1.max(tx2);

    let ty1 = (bb.min.y - o.y) * inv_d.y;
    let ty2 = (bb.max.y - o.y) * inv_d.y;
    let tmin = tmin.max(ty1.min(ty2));
    let tmax = tmax.min(ty1.max(ty2));

    let tz1 = (bb.min.z - o.z) * inv_d.z;
    let tz2 = (bb.max.z - o.z) * inv_d.z;
    let tmin = tmin.max(tz1.min(tz2));
    let tmax = tmax.min(tz1.max(tz2));

    tmax >= tmin.max(0.0) && tmin <= max_t
}

#[inline]
fn ray_tri(o: Vec3, d: Vec3, tri: &Tri, max_t: f64) -> Option<f64> {
    let h = d.cross(tri.e2);
    let a = tri.e1.dot(h);
    if a.abs() < 1e-10 {
        return None;
    }
    let f = 1.0 / a;
    let s = o - tri.v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(tri.e1);
    let v = f * d.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * tri.e2.dot(q);
    if t > 1e-6 && t < max_t {
        Some(t)
    } else {
        None
    }
}
