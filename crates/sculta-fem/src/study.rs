//! Linear static study: the FreeCAD "Analysis container" / SOLIDWORKS "Static
//! study" equivalent. Material + fixtures + loads on semantic face selectors →
//! voxel mesh → PCG solve → displacement, von Mises, factor of safety, reactions.

use crate::element::{b_compatible, centre_stress, d_matrix, hex8i_stiffness, von_mises};
use crate::material::FemMaterial;
use crate::solver::{SolveStats, System};
use crate::voxel::{voxelize, VoxelMesh, CELL_FACE_NORMALS};
use crate::FemError;
use sculta_core::math::Vec3;
use sculta_core::{FaceSelector, PolyMesh, Unit};
use serde::Serialize;
use std::collections::HashMap;
use std::time::Instant;

/// Standard gravity [m/s^2].
pub const STANDARD_GRAVITY: f64 = 9.806_65;

/// Zero-displacement boundary condition on the faces matched by `selector`.
/// `axes` selects which translational dofs are held (`[true; 3]` = fixed geometry).
#[derive(Debug, Clone)]
pub struct Fixture {
    pub selector: String,
    pub axes: [bool; 3],
}

impl Fixture {
    pub fn fixed(selector: &str) -> Self {
        Self {
            selector: selector.into(),
            axes: [true; 3],
        }
    }
}

#[derive(Debug, Clone)]
pub enum Load {
    /// Total force [N] spread over the selected faces in proportion to their area.
    Force { selector: String, force_n: Vec3 },
    /// Uniform pressure [Pa]; positive pushes into the surface (FreeCAD / SOLIDWORKS convention).
    Pressure { selector: String, pressure_pa: f64 },
}

impl Load {
    fn selector(&self) -> &str {
        match self {
            Load::Force { selector, .. } | Load::Pressure { selector, .. } => selector,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StaticStudy {
    pub material: FemMaterial,
    pub fixtures: Vec<Fixture>,
    pub loads: Vec<Load>,
    /// Body acceleration [m/s^2] for self-weight (e.g. `(0, 0, -9.81)`), if any.
    pub gravity: Option<Vec3>,
    /// Voxel cells along the part's longest bounding-box axis.
    pub resolution: usize,
    /// Length unit of the model coordinates.
    pub unit: Unit,
    pub tolerance: f64,
    pub max_iterations: usize,
}

impl StaticStudy {
    pub fn new(material: FemMaterial, unit: Unit) -> Self {
        Self {
            material,
            fixtures: Vec::new(),
            loads: Vec::new(),
            gravity: None,
            resolution: 48,
            unit,
            tolerance: 1e-8,
            max_iterations: 20_000,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BcSummary {
    pub kind: String,
    pub selector: String,
    pub faces: usize,
    pub nodes: usize,
    /// Fixed axes for fixtures (`"xyz"`, `"z"`, ...).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub axes: Option<String>,
    /// Resultant applied force [N] for loads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub force_n: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FemSummary {
    pub analysis: &'static str,
    pub element: &'static str,
    pub material: FemMaterial,
    pub unit: String,
    /// Smallest and largest brick edge `[min, max]` in model units.
    pub element_size: [f64; 2],
    pub element_size_mm: [f64; 2],
    /// Number of distinct brick shapes (one shared stiffness matrix each).
    pub element_shapes: usize,
    pub grid: [usize; 3],
    pub elements: usize,
    pub nodes: usize,
    pub dofs: usize,
    /// Voxel volume / exact part volume (1.0 = geometry captured exactly).
    pub volume_ratio: f64,
    pub mass_kg: f64,
    pub fixtures: Vec<BcSummary>,
    pub loads: Vec<BcSummary>,
    pub gravity_m_s2: Option<[f64; 3]>,
    /// Sum of all applied external forces, including self-weight [N].
    pub applied_force_n: [f64; 3],
    /// Sum of reaction forces at the fixtures [N]; should cancel `applied_force_n`.
    pub reaction_force_n: [f64; 3],
    pub equilibrium_error: f64,
    pub iterations: usize,
    pub relative_residual: f64,
    pub converged: bool,
    pub max_displacement_mm: f64,
    pub max_displacement_at: [f64; 3],
    /// Peak of the node-averaged von Mises field (what the plots show) [MPa].
    pub max_von_mises_mpa: f64,
    pub max_von_mises_at: [f64; 3],
    /// Peak element-centre von Mises (unaveraged, cells >= 50 % solid) [MPa].
    pub max_von_mises_element_mpa: f64,
    /// Yield strength / peak node-averaged von Mises.
    pub min_factor_of_safety: f64,
    pub passed: bool,
    pub solve_ms: f64,
    pub total_ms: f64,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct FemResult {
    pub mesh: VoxelMesh,
    /// Nodal displacement, 3 per node [m].
    pub displacement_m: Vec<f64>,
    /// Element-centre stress `[sxx, syy, szz, txy, tyz, tzx]` [Pa].
    pub element_stress_pa: Vec<[f64; 6]>,
    pub element_von_mises_pa: Vec<f64>,
    /// Node-averaged von Mises [Pa].
    pub node_von_mises_pa: Vec<f64>,
    pub summary: FemSummary,
}

impl FemResult {
    pub fn node_displacement_m(&self, n: usize) -> Vec3 {
        Vec3::new(
            self.displacement_m[3 * n],
            self.displacement_m[3 * n + 1],
            self.displacement_m[3 * n + 2],
        )
    }
}

// ---------------------------------------------------------------- geometry helpers

/// Closest point on triangle `abc` to `p` (Ericson, Real-Time Collision Detection 5.1.5).
fn closest_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

/// For every boundary node, the original surface faces within `radius` and their distances.
struct SurfaceProximity {
    /// node -> (distance to nearest face of any kind, [(face, dist)] within radius)
    near: HashMap<u32, (f64, Vec<(usize, f64)>)>,
}

impl SurfaceProximity {
    fn build(mesh: &PolyMesh, vox: &VoxelMesh, radius: f64) -> Self {
        let bin = 2.0 * vox.h_max();
        let ext = |a: usize| {
            (
                vox.coords[a][0],
                *vox.coords[a]
                    .last()
                    .expect("every axis has >= 2 grid planes"),
            )
        };
        let o = Vec3::new(ext(0).0, ext(1).0, ext(2).0) - Vec3::new(radius, radius, radius);
        let nb =
            [0, 1, 2].map(|a| ((ext(a).1 - ext(a).0 + 2.0 * radius) / bin).ceil() as usize + 1);
        let bin_of =
            |v: f64, o: f64, n: usize| (((v - o) / bin).floor().max(0.0) as usize).min(n - 1);
        let mut bins: HashMap<usize, Vec<(usize, [Vec3; 3])>> = HashMap::new();
        for fi in 0..mesh.faces.len() {
            for t in mesh.triangulate_face(fi) {
                let tri = [mesh.verts[t[0]], mesh.verts[t[1]], mesh.verts[t[2]]];
                let lo = tri[0].min(tri[1]).min(tri[2]) - Vec3::new(radius, radius, radius);
                let hi = tri[0].max(tri[1]).max(tri[2]) + Vec3::new(radius, radius, radius);
                for k in bin_of(lo.z, o.z, nb[2])..=bin_of(hi.z, o.z, nb[2]) {
                    for j in bin_of(lo.y, o.y, nb[1])..=bin_of(hi.y, o.y, nb[1]) {
                        for i in bin_of(lo.x, o.x, nb[0])..=bin_of(hi.x, o.x, nb[0]) {
                            bins.entry((k * nb[1] + j) * nb[0] + i)
                                .or_default()
                                .push((fi, tri));
                        }
                    }
                }
            }
        }
        let mut near = HashMap::new();
        for (n, &cnt) in vox.node_boundary_count.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let p = vox.node_pos[n];
            let key = (bin_of(p.z, o.z, nb[2]) * nb[1] + bin_of(p.y, o.y, nb[1])) * nb[0]
                + bin_of(p.x, o.x, nb[0]);
            let Some(cands) = bins.get(&key) else {
                continue;
            };
            let mut best = f64::INFINITY;
            let mut faces: Vec<(usize, f64)> = Vec::new();
            for (fi, tri) in cands {
                let d = (closest_on_tri(p, tri[0], tri[1], tri[2]) - p).len();
                best = best.min(d);
                if d <= radius {
                    match faces.iter_mut().find(|(f, _)| f == fi) {
                        Some(e) => e.1 = e.1.min(d),
                        None => faces.push((*fi, d)),
                    }
                }
            }
            if !faces.is_empty() {
                near.insert(n as u32, (best, faces));
            }
        }
        Self { near }
    }

    /// Boundary nodes that belong to the selected face set, each with its nearest selected face.
    fn select(&self, selected: &[bool], h: f64) -> Vec<(u32, usize)> {
        let mut out: Vec<(u32, usize)> = self
            .near
            .iter()
            .filter_map(|(&n, (d_all, faces))| {
                let (f, d) = faces
                    .iter()
                    .filter(|(f, _)| selected[*f])
                    .min_by(|a, b| a.1.total_cmp(&b.1))?;
                // Stair-stepped nodes may sit up to ~0.87h off a curved surface; a node
                // closer to an unselected face (e.g. past a corner) is not taken.
                (*d <= h && *d <= d_all + 0.5 * h).then_some((n, *f))
            })
            .collect();
        out.sort_unstable();
        out
    }
}

fn select_faces(mesh: &PolyMesh, selector: &str) -> Result<Vec<usize>, FemError> {
    let sel = FaceSelector::parse_simple(selector).map_err(FemError::Selector)?;
    let faces = sel.select(mesh);
    if faces.is_empty() {
        return Err(FemError::Selector(format!(
            "selector '{selector}' matched no faces"
        )));
    }
    Ok(faces)
}

fn axes_label(axes: [bool; 3]) -> String {
    ["x", "y", "z"]
        .iter()
        .zip(axes)
        .filter_map(|(l, a)| a.then_some(*l))
        .collect()
}

// ---------------------------------------------------------------- the study

impl StaticStudy {
    /// Mesh, solve and post-process `mesh` (coordinates in `self.unit`).
    pub fn run(&self, mesh: &PolyMesh) -> Result<FemResult, FemError> {
        let t0 = Instant::now();
        self.material.validate().map_err(FemError::Input)?;
        if self.fixtures.is_empty() {
            return Err(FemError::Input(
                "a static study needs at least one fixture (--fix)".into(),
            ));
        }
        if self.loads.is_empty() && self.gravity.is_none() {
            return Err(FemError::Input(
                "a static study needs at least one load (--force, --pressure or --gravity)".into(),
            ));
        }
        let mut warnings = Vec::new();
        let mpu = self.unit.meters_per_unit();
        let mut surface = mesh.clone();
        surface.ensure_outward_winding();

        let vox = voxelize(&surface, self.resolution).map_err(FemError::Mesh)?;
        let (h_min, h) = vox.h_range();
        let shapes_m: Vec<[f64; 3]> = vox
            .shapes
            .iter()
            .map(|s| [s[0] * mpu, s[1] * mpu, s[2] * mpu])
            .collect();
        let n_nodes = vox.n_nodes();
        let ndof = 3 * n_nodes;

        let exact_vol = surface.signed_volume().abs();
        let volume_ratio = if exact_vol > 0.0 {
            vox.volume() / exact_vol
        } else {
            f64::NAN
        };
        if !(0.9..=1.1).contains(&volume_ratio) {
            warnings.push(format!(
                "voxel volume is {:.1}% of the part volume: features are thin relative to h={h:.4}; raise --res",
                volume_ratio * 100.0
            ));
        }
        let min_dim = vox.dims.iter().copied().min().unwrap_or(0);
        if min_dim < 3 {
            warnings.push(format!(
                "only {min_dim} element(s) across the thinnest bounding-box axis; bending results need >= 3, raise --res"
            ));
        }

        // ---- boundary conditions
        let prox = SurfaceProximity::build(&surface, &vox, 1.5 * h);
        let mut fixed = vec![false; ndof];
        let mut fixture_summaries = Vec::new();
        for fx in &self.fixtures {
            let faces = select_faces(&surface, &fx.selector)?;
            let mut mask = vec![false; surface.faces.len()];
            faces.iter().for_each(|&f| mask[f] = true);
            let nodes = prox.select(&mask, h);
            if nodes.is_empty() {
                return Err(FemError::Selector(format!(
                    "fixture '{}' matched {} face(s) but no mesh nodes; raise --res",
                    fx.selector,
                    faces.len()
                )));
            }
            for &(n, _) in &nodes {
                for d in 0..3 {
                    if fx.axes[d] {
                        fixed[3 * n as usize + d] = true;
                    }
                }
            }
            fixture_summaries.push(BcSummary {
                kind: "fixed".into(),
                selector: fx.selector.clone(),
                faces: faces.len(),
                nodes: nodes.len(),
                axes: Some(axes_label(fx.axes)),
                force_n: None,
            });
        }

        let mut f = vec![0.0; ndof];
        let mut applied = Vec3::ZERO;
        let mut load_summaries = Vec::new();
        for load in &self.loads {
            let faces = select_faces(&surface, load.selector())?;
            let mut mask = vec![false; surface.faces.len()];
            faces.iter().for_each(|&fi| mask[fi] = true);
            let nodes = prox.select(&mask, h);
            if nodes.is_empty() {
                return Err(FemError::Selector(format!(
                    "load '{}' matched {} face(s) but no mesh nodes; raise --res",
                    load.selector(),
                    faces.len()
                )));
            }
            let area_m2 = |fi: usize| surface.face_area(fi) * mpu * mpu;
            let total_area: f64 = faces.iter().map(|&fi| area_m2(fi)).sum();
            let face_force = |fi: usize| -> Vec3 {
                match load {
                    Load::Force { force_n, .. } => {
                        *force_n * (area_m2(fi) / total_area.max(1e-300))
                    }
                    Load::Pressure { pressure_pa, .. } => {
                        surface.face_normal(fi) * (-pressure_pa * area_m2(fi))
                    }
                }
            };
            // Group nodes by their nearest selected face; weight by exposed-quad
            // incidence (1 corner / 2 edge / 4 interior = consistent bilinear loads).
            // Consistent nodal weights: count only exposed quads lying entirely in the selection.
            let mut in_sel = vec![false; n_nodes];
            nodes.iter().for_each(|&(n, _)| in_sel[n as usize] = true);
            let mut weight = vec![0u32; n_nodes];
            for q in &vox.boundary {
                if q.nodes.iter().all(|&n| in_sel[n as usize]) {
                    q.nodes.iter().for_each(|&n| weight[n as usize] += 1);
                }
            }
            let mut by_face: HashMap<usize, Vec<u32>> = HashMap::new();
            for &(n, fi) in &nodes {
                by_face.entry(fi).or_default().push(n);
            }
            let mut resultant = Vec3::ZERO;
            for &fi in &faces {
                let fv = face_force(fi);
                resultant += fv;
                let targets: Vec<u32> = match by_face.get(&fi) {
                    Some(v) => v.clone(),
                    None => {
                        // Face smaller than an element: give its load to the nearest selected node.
                        let c = surface.face_centroid(fi);
                        let n = nodes
                            .iter()
                            .min_by(|a, b| {
                                (vox.node_pos[a.0 as usize] - c)
                                    .len_sq()
                                    .total_cmp(&(vox.node_pos[b.0 as usize] - c).len_sq())
                            })
                            .map(|x| x.0)
                            .expect("selector resolved to >= 1 node above");
                        vec![n]
                    }
                };
                let wsum: f64 = targets
                    .iter()
                    .map(|&n| weight[n as usize].max(1) as f64)
                    .sum();
                for &n in &targets {
                    let w = weight[n as usize].max(1) as f64 / wsum;
                    let b = 3 * n as usize;
                    f[b] += fv.x * w;
                    f[b + 1] += fv.y * w;
                    f[b + 2] += fv.z * w;
                }
            }
            applied += resultant;
            let kind = match load {
                Load::Force { .. } => "force",
                Load::Pressure { .. } => "pressure",
            };
            load_summaries.push(BcSummary {
                kind: kind.into(),
                selector: load.selector().into(),
                faces: faces.len(),
                nodes: nodes.len(),
                axes: None,
                force_n: Some(resultant.to_array()),
            });
        }

        let mass_kg = vox.volume() * mpu.powi(3) * self.material.density_kg_m3;
        if let Some(g) = self.gravity {
            for ((nodes, &phi), &sid) in vox.cells.iter().zip(&vox.fill).zip(&vox.shape_of) {
                let s = shapes_m[sid as usize];
                let per_node = g * (self.material.density_kg_m3 * s[0] * s[1] * s[2] * phi / 8.0);
                for &n in nodes {
                    let b = 3 * n as usize;
                    f[b] += per_node.x;
                    f[b + 1] += per_node.y;
                    f[b + 2] += per_node.z;
                }
            }
            applied += g * mass_kg;
        }

        // ---- stability: every connected body needs a fixture in each axis
        let (comp, n_comp) = vox.components();
        let mut comp_fixed = vec![[false; 3]; n_comp];
        for (c, nodes) in vox.cells.iter().enumerate() {
            for &n in nodes {
                for d in 0..3 {
                    if fixed[3 * n as usize + d] {
                        comp_fixed[comp[c] as usize][d] = true;
                    }
                }
            }
        }
        for (ci, axes) in comp_fixed.iter().enumerate() {
            if axes.iter().any(|a| !a) {
                let missing: String = ["x", "y", "z"]
                    .iter()
                    .zip(axes)
                    .filter_map(|(l, a)| (!a).then_some(*l))
                    .collect();
                return Err(FemError::Unstable(format!(
                    "body {} of {n_comp} is not restrained along {missing}: the model can move as a rigid body; add a fixture on it",
                    ci + 1
                )));
            }
        }
        if n_comp > 1 {
            warnings.push(format!("{n_comp} disconnected bodies (parts only touch along edges/corners or are separate)"));
        }

        // ---- solve
        let e = self.material.youngs_modulus_pa;
        let nu = self.material.poisson_ratio;
        let ke: Vec<f64> = shapes_m
            .iter()
            .flat_map(|&s| hex8i_stiffness(e, nu, s))
            .collect();
        let sys = System {
            cells: &vox.cells,
            ke: &ke,
            shape_of: &vox.shape_of,
            scale: &vox.fill,
            ndof,
            fixed: &fixed,
        };
        let ts = Instant::now();
        let (u, stats): (Vec<f64>, SolveStats) = sys.pcg(&f, self.tolerance, self.max_iterations);
        let solve_ms = ts.elapsed().as_secs_f64() * 1e3;
        if !stats.converged {
            warnings.push(format!(
                "solver stopped after {} iterations at relative residual {:.2e}; results may be inaccurate (check fixtures, or raise max iterations)",
                stats.iterations, stats.relative_residual
            ));
        }

        // ---- reactions: R = K u - f on fixed dofs
        let mut ku = vec![0.0; ndof];
        sys.apply_full(&u, &mut ku, &mut Vec::new());
        let mut reaction = Vec3::ZERO;
        for n in 0..n_nodes {
            for d in 0..3 {
                let i = 3 * n + d;
                if fixed[i] {
                    let r = ku[i] - f[i];
                    match d {
                        0 => reaction.x += r,
                        1 => reaction.y += r,
                        _ => reaction.z += r,
                    }
                }
            }
        }
        let eq_err = (reaction + applied).len() / applied.len().max(1e-300);

        // ---- stresses
        let dm = d_matrix(e, nu);
        let b0: Vec<[[f64; 24]; 6]> = shapes_m
            .iter()
            .map(|&s| b_compatible([0.0; 3], s))
            .collect();
        let mut stress = Vec::with_capacity(vox.n_cells());
        let mut evm = Vec::with_capacity(vox.n_cells());
        // Node averages prefer cells that are at least half solid: sliver cells at the
        // surface are soft and over-report strain, so they only fill in nodes that
        // touch nothing else (and those nodes are excluded from the reported peak).
        const SOLID: f64 = 0.5;
        let mut sum_solid = vec![0.0; n_nodes];
        let mut w_solid = vec![0.0f64; n_nodes];
        let mut sum_any = vec![0.0; n_nodes];
        let mut w_any = vec![0.0f64; n_nodes];
        for ((nodes, &phi), &sid) in vox.cells.iter().zip(&vox.fill).zip(&vox.shape_of) {
            let mut ue = [0.0; 24];
            for (a, &n) in nodes.iter().enumerate() {
                for d in 0..3 {
                    ue[3 * a + d] = u[3 * n as usize + d];
                }
            }
            let s = centre_stress(&dm, &b0[sid as usize], &ue);
            let vm = von_mises(&s);
            for &n in nodes {
                let n = n as usize;
                sum_any[n] += phi * vm;
                w_any[n] += phi;
                if phi >= SOLID {
                    sum_solid[n] += phi * vm;
                    w_solid[n] += phi;
                }
            }
            stress.push(s);
            evm.push(vm);
        }
        let node_backed: Vec<bool> = w_solid.iter().map(|&w| w > 0.0).collect();
        let nvm: Vec<f64> = (0..n_nodes)
            .map(|n| {
                if node_backed[n] {
                    sum_solid[n] / w_solid[n]
                } else if w_any[n] > 0.0 {
                    sum_any[n] / w_any[n]
                } else {
                    0.0
                }
            })
            .collect();

        let (mut umax, mut umax_at) = (0.0f64, Vec3::ZERO);
        for n in 0..n_nodes {
            let m = Vec3::new(u[3 * n], u[3 * n + 1], u[3 * n + 2]).len();
            if m > umax {
                umax = m;
                umax_at = vox.node_pos[n];
            }
        }
        let (mut vmax, mut vmax_at) = (0.0f64, Vec3::ZERO);
        for (n, &v) in nvm.iter().enumerate() {
            if node_backed[n] && v > vmax {
                vmax = v;
                vmax_at = vox.node_pos[n];
            }
        }
        // Unaveraged peak over cells that are at least half solid (sliver cells are excluded).
        let emax = evm
            .iter()
            .zip(&vox.fill)
            .filter(|(_, &phi)| phi >= SOLID)
            .map(|(v, _)| *v)
            .fold(0.0, f64::max);
        let fos = if vmax > 0.0 {
            self.material.yield_strength_pa / vmax
        } else {
            f64::INFINITY
        };
        if fos < 1.0 {
            warnings.push(format!(
                "peak von Mises exceeds yield ({:.1} MPa > {:.1} MPa): FOS < 1",
                vmax / 1e6,
                self.material.yield_strength_pa / 1e6
            ));
        }

        let summary = FemSummary {
            analysis: "linear_static",
            element: "hex8_incompatible_modes",
            material: self.material.clone(),
            unit: self.unit.symbol().into(),
            element_size: [h_min, h],
            element_size_mm: [h_min * mpu * 1e3, h * mpu * 1e3],
            element_shapes: vox.shapes.len(),
            grid: vox.dims,
            elements: vox.n_cells(),
            nodes: n_nodes,
            dofs: ndof - fixed.iter().filter(|&&x| x).count(),
            volume_ratio,
            mass_kg,
            fixtures: fixture_summaries,
            loads: load_summaries,
            gravity_m_s2: self.gravity.map(|g| g.to_array()),
            applied_force_n: applied.to_array(),
            reaction_force_n: reaction.to_array(),
            equilibrium_error: eq_err,
            iterations: stats.iterations,
            relative_residual: stats.relative_residual,
            converged: stats.converged,
            max_displacement_mm: umax * 1e3,
            max_displacement_at: umax_at.to_array(),
            max_von_mises_mpa: vmax / 1e6,
            max_von_mises_at: vmax_at.to_array(),
            max_von_mises_element_mpa: emax / 1e6,
            min_factor_of_safety: fos,
            passed: fos >= 1.0 && stats.converged,
            solve_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1e3,
            warnings,
        };
        Ok(FemResult {
            mesh: vox,
            displacement_m: u,
            element_stress_pa: stress,
            element_von_mises_pa: evm,
            node_von_mises_pa: nvm,
            summary,
        })
    }
}

/// Outward normal of a boundary quad side, as a vector.
pub fn side_normal(side: u8) -> Vec3 {
    let n = CELL_FACE_NORMALS[side as usize];
    Vec3::new(n[0] as f64, n[1] as f64, n[2] as f64)
}
