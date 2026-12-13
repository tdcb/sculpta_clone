//! Rectilinear hexahedral meshing of a closed polyhedral solid.
//!
//! **Grid.** Along each axis, grid planes are placed on the part's bounding
//! box and on every axis-aligned planar face (plate faces, arm tops, steps,
//! pockets), and each interval between them is split into near-cubic cells
//! of about `longest / resolution`. Planar faces aligned with an axis are
//! therefore captured *exactly*, which covers most machined and printed
//! parts. Only curved or inclined surfaces fall between grid planes.
//!
//! **Cells.** Every cell records the fraction of its volume inside the solid
//! (from 4x4x4 sub-samples). Cells at least [`MIN_FILL`] full become elements,
//! and the study scales their stiffness and mass by that fraction, a light form
//! of the finite cell method, so stair steps on curved faces don't add or
//! remove stiffness wholesale. Inside-ness uses a signed crossing count
//! (winding number) along +X rays, so overlapping scene parts mesh as a union.
//!
//! The grid has only a few distinct cell sizes per axis, so elements fall
//! into a handful of brick *shapes* that share one stiffness matrix each.

use crate::element::NODE_OFFSETS;
use sculta_core::math::Vec3;
use sculta_core::PolyMesh;
use std::collections::HashMap;

pub const NONE: u32 = u32::MAX;

/// Sub-samples per cell edge used to measure each cell's solid volume fraction.
pub const SUB: usize = 4;

/// Cells less full than this are dropped (their stiffness would be negligible and
/// they only hurt conditioning).
pub const MIN_FILL: f64 = 0.1;

/// Feature planes closer than this fraction of the target cell size are merged,
/// so tiny steps don't create sliver cells (volume fractions handle them instead).
const PLANE_MERGE: f64 = 0.3;

/// Local node indices of the six cell faces, ordered `-x +x -y +y -z +z`.
pub const CELL_FACES: [[usize; 4]; 6] = [
    [0, 3, 7, 4],
    [1, 2, 6, 5],
    [0, 1, 5, 4],
    [3, 2, 6, 7],
    [0, 1, 2, 3],
    [4, 5, 6, 7],
];

/// Outward unit normals of [`CELL_FACES`].
pub const CELL_FACE_NORMALS: [[i32; 3]; 6] = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
];

/// One exposed (boundary) quad of the mesh.
#[derive(Debug, Clone, Copy)]
pub struct BoundaryQuad {
    pub cell: u32,
    pub side: u8,
    pub nodes: [u32; 4],
}

#[derive(Debug, Clone)]
pub struct VoxelMesh {
    /// Grid plane coordinates per axis (model units), `dims[a] + 1` each.
    pub coords: [Vec<f64>; 3],
    /// Number of cells along x, y, z.
    pub dims: [usize; 3],
    /// Target (nominal) cell edge in model units.
    pub h_target: f64,
    /// Grid cell index -> element index or [`NONE`].
    pub cell_of_grid: Vec<u32>,
    /// Element -> grid `(i, j, k)`.
    pub cell_ijk: Vec<[u32; 3]>,
    /// Element -> solid volume fraction in `(0, 1]` (finite-cell stiffness/mass scale).
    pub fill: Vec<f64>,
    /// Element -> brick shape id (index into `shapes`).
    pub shape_of: Vec<u16>,
    /// Distinct brick edge lengths `[dx, dy, dz]` (model units).
    pub shapes: Vec<[f64; 3]>,
    /// Element -> 8 compact node ids (VTK hexahedron order).
    pub cells: Vec<[u32; 8]>,
    /// Node -> position in model units.
    pub node_pos: Vec<Vec3>,
    /// Exposed boundary quads.
    pub boundary: Vec<BoundaryQuad>,
    /// Node -> number of boundary quads touching it (0 = interior node).
    pub node_boundary_count: Vec<u32>,
}

impl VoxelMesh {
    #[inline]
    pub fn grid_index(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.dims[1] + j) * self.dims[0] + i
    }

    pub fn n_nodes(&self) -> usize {
        self.node_pos.len()
    }

    pub fn n_cells(&self) -> usize {
        self.cells.len()
    }

    /// Edge lengths of element `c`.
    pub fn cell_size(&self, c: usize) -> [f64; 3] {
        self.shapes[self.shape_of[c] as usize]
    }

    /// Solid volume represented by the mesh (fill-weighted) in model units^3.
    pub fn volume(&self) -> f64 {
        (0..self.n_cells())
            .map(|c| {
                let s = self.cell_size(c);
                self.fill[c] * s[0] * s[1] * s[2]
            })
            .sum()
    }

    /// Smallest and largest cell edge in use.
    pub fn h_range(&self) -> (f64, f64) {
        self.shapes
            .iter()
            .flatten()
            .fold((f64::INFINITY, 0.0f64), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            })
    }

    /// Longest cell edge in use.
    pub fn h_max(&self) -> f64 {
        self.h_range().1
    }

    /// Element containing (or, outside the mesh, nearest to) `p`, plus the
    /// trilinear local coordinates of `p` in it clamped to `[0, 1]^3`.
    pub fn locate(&self, p: Vec3) -> Option<(usize, [f64; 3])> {
        let pa = [p.x, p.y, p.z];
        let mut base = [0i64; 3];
        for a in 0..3 {
            let c = &self.coords[a];
            let i = c.partition_point(|&v| v <= pa[a]) as i64 - 1;
            base[a] = i.clamp(0, self.dims[a] as i64 - 1);
        }
        let centre = |a: usize, i: usize| 0.5 * (self.coords[a][i] + self.coords[a][i + 1]);
        let mut best: Option<(f64, usize)> = None;
        for radius in 0..=3i64 {
            for dk in -radius..=radius {
                for dj in -radius..=radius {
                    for di in -radius..=radius {
                        if di.abs().max(dj.abs()).max(dk.abs()) != radius {
                            continue;
                        }
                        let (i, j, k) = (base[0] + di, base[1] + dj, base[2] + dk);
                        if i < 0 || j < 0 || k < 0 {
                            continue;
                        }
                        let (i, j, k) = (i as usize, j as usize, k as usize);
                        if i >= self.dims[0] || j >= self.dims[1] || k >= self.dims[2] {
                            continue;
                        }
                        let c = self.cell_of_grid[self.grid_index(i, j, k)];
                        if c == NONE {
                            continue;
                        }
                        let d = (pa[0] - centre(0, i)).powi(2)
                            + (pa[1] - centre(1, j)).powi(2)
                            + (pa[2] - centre(2, k)).powi(2);
                        if best.is_none_or(|(bd, _)| d < bd) {
                            best = Some((d, c as usize));
                        }
                    }
                }
            }
            if best.is_some() {
                break;
            }
        }
        best.map(|(_, c)| {
            let ijk = self.cell_ijk[c];
            let mut t = [0.0; 3];
            for a in 0..3 {
                let i = ijk[a] as usize;
                let (lo, hi) = (self.coords[a][i], self.coords[a][i + 1]);
                t[a] = ((pa[a] - lo) / (hi - lo)).clamp(0.0, 1.0);
            }
            (c, t)
        })
    }

    /// Trilinear weights of the 8 local nodes for local coordinates `t`.
    pub fn trilinear_weights(t: [f64; 3]) -> [f64; 8] {
        let mut w = [0.0; 8];
        for (a, o) in NODE_OFFSETS.iter().enumerate() {
            let f = |axis: usize| if o[axis] == 1 { t[axis] } else { 1.0 - t[axis] };
            w[a] = f(0) * f(1) * f(2);
        }
        w
    }

    /// Connected components of elements (face adjacency); returns component id per element.
    pub fn components(&self) -> (Vec<u32>, usize) {
        let n = self.cells.len();
        let mut comp = vec![NONE; n];
        let mut count = 0u32;
        let mut stack = Vec::new();
        for seed in 0..n {
            if comp[seed] != NONE {
                continue;
            }
            comp[seed] = count;
            stack.push(seed);
            while let Some(c) = stack.pop() {
                let [i, j, k] = self.cell_ijk[c];
                for n_dir in CELL_FACE_NORMALS {
                    let ni = i as i64 + n_dir[0] as i64;
                    let nj = j as i64 + n_dir[1] as i64;
                    let nk = k as i64 + n_dir[2] as i64;
                    if ni < 0 || nj < 0 || nk < 0 {
                        continue;
                    }
                    let (ni, nj, nk) = (ni as usize, nj as usize, nk as usize);
                    if ni >= self.dims[0] || nj >= self.dims[1] || nk >= self.dims[2] {
                        continue;
                    }
                    let nc = self.cell_of_grid[self.grid_index(ni, nj, nk)];
                    if nc != NONE && comp[nc as usize] == NONE {
                        comp[nc as usize] = count;
                        stack.push(nc as usize);
                    }
                }
            }
            count += 1;
        }
        (comp, count as usize)
    }
}

/// Grid planes along one axis: bbox ends + axis-aligned face planes, merged
/// when closer than `PLANE_MERGE * h0`, then each interval split into near-`h0` cells.
fn axis_coords(lo: f64, hi: f64, mut planes: Vec<f64>, h0: f64) -> Vec<f64> {
    let tol = PLANE_MERGE * h0;
    planes.retain(|&p| p > lo + tol && p < hi - tol);
    planes.sort_by(|a, b| a.total_cmp(b));
    let mut keys = vec![lo];
    for p in planes {
        if p - keys.last().expect("keys starts with lo") >= tol {
            keys.push(p);
        }
    }
    if hi - keys.last().expect("keys starts with lo") < tol && keys.len() > 1 {
        keys.pop();
    }
    keys.push(hi);
    let mut out = vec![lo];
    for w in keys.windows(2) {
        let n = ((w[1] - w[0]) / h0).round().max(1.0) as usize;
        for s in 1..=n {
            out.push(if s == n {
                w[1]
            } else {
                w[0] + (w[1] - w[0]) * s as f64 / n as f64
            });
        }
    }
    out
}

/// Mesh `mesh` with about `resolution` cells along its longest bounding-box axis.
pub fn voxelize(mesh: &PolyMesh, resolution: usize) -> Result<VoxelMesh, String> {
    if mesh.faces.is_empty() {
        return Err("cannot mesh an empty part".into());
    }
    let resolution = resolution.clamp(2, 400);
    let mut m = mesh.clone();
    m.ensure_outward_winding();
    let bb = m.aabb();
    let size = bb.size();
    let longest = size.x.max(size.y).max(size.z);
    if !(longest.is_finite() && longest > 0.0) {
        return Err("part has a degenerate bounding box".into());
    }
    let h0 = longest / resolution as f64;

    // Axis-aligned planar faces become grid planes.
    let mut planes: [Vec<f64>; 3] = Default::default();
    for fi in 0..m.faces.len() {
        let n = m.face_normal(fi);
        let c = m.face_centroid(fi);
        for (a, (na, ca)) in [(n.x, c.x), (n.y, c.y), (n.z, c.z)].into_iter().enumerate() {
            if na.abs() > 1.0 - 1e-6 {
                planes[a].push(ca);
            }
        }
    }
    let lo = [bb.min.x, bb.min.y, bb.min.z];
    let hi = [bb.max.x, bb.max.y, bb.max.z];
    let coords: [Vec<f64>; 3] =
        [0, 1, 2].map(|a| axis_coords(lo[a], hi[a], std::mem::take(&mut planes[a]), h0));
    let dims = [
        coords[0].len() - 1,
        coords[1].len() - 1,
        coords[2].len() - 1,
    ];
    let total = dims[0] * dims[1] * dims[2];
    if total > 16_000_000 {
        return Err(format!(
            "grid {}x{}x{} is too large; lower --res",
            dims[0], dims[1], dims[2]
        ));
    }

    // Fine sub-sample centres per axis.
    let fine: [Vec<f64>; 3] = [0, 1, 2].map(|a| {
        let c = &coords[a];
        (0..dims[a])
            .flat_map(|i| {
                (0..SUB).map(move |s| c[i] + (c[i + 1] - c[i]) * (s as f64 + 0.5) / SUB as f64)
            })
            .collect()
    });
    let fdims = [fine[0].len(), fine[1].len(), fine[2].len()];

    // Signed +X ray crossings per fine (j, k) row. A tiny irrational offset keeps
    // rays off mesh edges and vertices that sit exactly on sample lines.
    let (oy, oz) = (h0 * 1.618_033_988e-7, h0 * 2.718_281_828e-7);
    let mut rows: Vec<Vec<(f64, i32)>> = vec![Vec::new(); fdims[1] * fdims[2]];
    for fi in 0..m.faces.len() {
        for tri in m.triangulate_face(fi) {
            let (a, b, c) = (m.verts[tri[0]], m.verts[tri[1]], m.verts[tri[2]]);
            let det = (b.y - a.y) * (c.z - a.z) - (b.z - a.z) * (c.y - a.y);
            if det.abs() < 1e-300 {
                continue;
            }
            let (ymin, ymax) = (a.y.min(b.y).min(c.y) - oy, a.y.max(b.y).max(c.y) - oy);
            let (zmin, zmax) = (a.z.min(b.z).min(c.z) - oz, a.z.max(b.z).max(c.z) - oz);
            let j0 = fine[1].partition_point(|&v| v < ymin);
            let j1 = fine[1].partition_point(|&v| v <= ymax);
            let k0 = fine[2].partition_point(|&v| v < zmin);
            let k1 = fine[2].partition_point(|&v| v <= zmax);
            let contrib = if det < 0.0 { 1 } else { -1 };
            for k in k0..k1 {
                let pz = fine[2][k] + oz - a.z;
                for j in j0..j1 {
                    let py = fine[1][j] + oy - a.y;
                    let u = (py * (c.z - a.z) - pz * (c.y - a.y)) / det;
                    let v = ((b.y - a.y) * pz - (b.z - a.z) * py) / det;
                    if u < 0.0 || v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let x = a.x + u * (b.x - a.x) + v * (c.x - a.x);
                    rows[k * fdims[1] + j].push((x, contrib));
                }
            }
        }
    }

    let mut hits = vec![0u16; total];
    for kf in 0..fdims[2] {
        for jf in 0..fdims[1] {
            let row = &mut rows[kf * fdims[1] + jf];
            if row.is_empty() {
                continue;
            }
            row.sort_by(|p, q| p.0.total_cmp(&q.0));
            let base = ((kf / SUB) * dims[1] + jf / SUB) * dims[0];
            let mut w = 0i32;
            let mut ptr = 0;
            for (xf, &xc) in fine[0].iter().enumerate() {
                while ptr < row.len() && row[ptr].0 < xc {
                    w += row[ptr].1;
                    ptr += 1;
                }
                if w > 0 {
                    hits[base + xf / SUB] += 1;
                }
            }
            row.clear();
            row.shrink_to_fit();
        }
    }
    let full = (SUB * SUB * SUB) as f64;
    let fraction: Vec<f64> = hits.iter().map(|&n| n as f64 / full).collect();
    let inside: Vec<bool> = fraction.iter().map(|&f| f >= MIN_FILL).collect();

    // Brick shape classes: distinct (dx, dy, dz) combinations.
    let class_of = |c: &[f64]| -> (Vec<u16>, Vec<f64>) {
        let mut vals: Vec<f64> = Vec::new();
        let ids = c
            .windows(2)
            .map(|w| {
                let d = w[1] - w[0];
                match vals
                    .iter()
                    .position(|&v| (v - d).abs() <= 1e-9 * d.abs().max(1e-300))
                {
                    Some(i) => i as u16,
                    None => {
                        vals.push(d);
                        (vals.len() - 1) as u16
                    }
                }
            })
            .collect();
        (ids, vals)
    };
    let (cls, vals): (Vec<Vec<u16>>, Vec<Vec<f64>>) = coords.iter().map(|c| class_of(c)).unzip();
    let mut shape_ids: HashMap<[u16; 3], u16> = HashMap::new();
    let mut shapes: Vec<[f64; 3]> = Vec::new();

    // Number active cells and nodes.
    let ndims = [dims[0] + 1, dims[1] + 1, dims[2] + 1];
    let gnode = |i: usize, j: usize, k: usize| (k * ndims[1] + j) * ndims[0] + i;
    let mut node_of_grid = vec![NONE; ndims[0] * ndims[1] * ndims[2]];
    let mut cell_of_grid = vec![NONE; total];
    let mut cell_ijk = Vec::new();
    let mut fill = Vec::new();
    let mut shape_of = Vec::new();
    let mut cells = Vec::new();
    let mut node_pos = Vec::new();
    for k in 0..dims[2] {
        for j in 0..dims[1] {
            for i in 0..dims[0] {
                let g = (k * dims[1] + j) * dims[0] + i;
                if !inside[g] {
                    continue;
                }
                cell_of_grid[g] = cells.len() as u32;
                cell_ijk.push([i as u32, j as u32, k as u32]);
                fill.push(fraction[g]);
                let key = [cls[0][i], cls[1][j], cls[2][k]];
                let sid = *shape_ids.entry(key).or_insert_with(|| {
                    shapes.push([
                        vals[0][key[0] as usize],
                        vals[1][key[1] as usize],
                        vals[2][key[2] as usize],
                    ]);
                    (shapes.len() - 1) as u16
                });
                shape_of.push(sid);
                let mut nodes = [0u32; 8];
                for (a, o) in NODE_OFFSETS.iter().enumerate() {
                    let (ni, nj, nk) = (i + o[0], j + o[1], k + o[2]);
                    let gn = gnode(ni, nj, nk);
                    if node_of_grid[gn] == NONE {
                        node_of_grid[gn] = node_pos.len() as u32;
                        node_pos.push(Vec3::new(coords[0][ni], coords[1][nj], coords[2][nk]));
                    }
                    nodes[a] = node_of_grid[gn];
                }
                cells.push(nodes);
            }
        }
    }
    if cells.is_empty() {
        return Err(format!(
            "meshing produced no elements (is the part closed? h={h0:.4} model units); raise --res"
        ));
    }
    if shapes.len() > u16::MAX as usize {
        return Err("too many distinct cell shapes".into());
    }

    let mut boundary = Vec::new();
    let mut node_boundary_count = vec![0u32; node_pos.len()];
    for (c, ijk) in cell_ijk.iter().enumerate() {
        for (side, n_dir) in CELL_FACE_NORMALS.iter().enumerate() {
            let ni = ijk[0] as i64 + n_dir[0] as i64;
            let nj = ijk[1] as i64 + n_dir[1] as i64;
            let nk = ijk[2] as i64 + n_dir[2] as i64;
            let exposed = ni < 0
                || nj < 0
                || nk < 0
                || ni as usize >= dims[0]
                || nj as usize >= dims[1]
                || nk as usize >= dims[2]
                || !inside[(nk as usize * dims[1] + nj as usize) * dims[0] + ni as usize];
            if !exposed {
                continue;
            }
            let loc = CELL_FACES[side];
            let nodes = [
                cells[c][loc[0]],
                cells[c][loc[1]],
                cells[c][loc[2]],
                cells[c][loc[3]],
            ];
            for &n in &nodes {
                node_boundary_count[n as usize] += 1;
            }
            boundary.push(BoundaryQuad {
                cell: c as u32,
                side: side as u8,
                nodes,
            });
        }
    }

    Ok(VoxelMesh {
        coords,
        dims,
        h_target: h0,
        cell_of_grid,
        cell_ijk,
        fill,
        shape_of,
        shapes,
        cells,
        node_pos,
        boundary,
        node_boundary_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sculta_core::Scene;

    #[test]
    fn grid_aligned_box_is_exact() {
        let mut s = Scene::new();
        s.add_box("b", 1.0, 0.2, 0.1, Vec3::ZERO).unwrap();
        let m = s.get_part("b").unwrap();
        let v = voxelize(m, 50).unwrap();
        assert_eq!(v.dims, [50, 10, 5]);
        assert_eq!(v.n_cells(), 2500);
        assert_eq!(v.shapes.len(), 1);
        assert!((v.volume() - 0.02).abs() < 1e-12);
        assert_eq!(v.components().1, 1);
    }

    #[test]
    fn interior_planes_are_captured_exactly() {
        // Plate + offset arm: the arm's top/bottom (z = 0.0637, 0.1637) are not
        // multiples of the cell size but must still be grid planes.
        let mut s = Scene::new();
        s.add_box("p", 0.1, 0.4, 0.4, Vec3::new(0.05, 0.0, 0.0))
            .unwrap();
        s.add_box("a", 1.0, 0.1, 0.1, Vec3::new(0.6, 0.0, 0.0137))
            .unwrap();
        let mut m = (**s.get_part("p").unwrap()).clone();
        m.append_mesh(s.get_part("a").unwrap());
        let v = voxelize(&m, 44).unwrap();
        for z in [-0.0363, 0.0637] {
            assert!(
                v.coords[2].iter().any(|&c| (c - z).abs() < 1e-12),
                "missing plane z={z}"
            );
        }
        let exact = 0.1 * 0.4 * 0.4 + 1.0 * 0.1 * 0.1;
        assert!(
            (v.volume() / exact - 1.0).abs() < 1e-9,
            "ratio {}",
            v.volume() / exact
        );
        assert!(v.fill.iter().all(|&f| f == 1.0));
    }

    #[test]
    fn sphere_volume_converges() {
        let mut s = Scene::new();
        s.add_sphere("s", 1.0, 64, 32, Vec3::ZERO).unwrap();
        let m = s.get_part("s").unwrap();
        let exact = m.signed_volume().abs();
        let v = voxelize(m, 60).unwrap();
        assert!(
            (v.volume() / exact - 1.0).abs() < 0.03,
            "ratio {}",
            v.volume() / exact
        );
    }
}
