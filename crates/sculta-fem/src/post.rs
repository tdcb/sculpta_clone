//! Post-processing: banded fringe plots on the original surface (optionally
//! deformed), 4-view PNG render through Sculta's zero-GPU renderer, coloured
//! `.glb`, and legacy-VTK export of the full hex mesh for ParaView.

use crate::study::FemResult;
use crate::voxel::VoxelMesh;
use sculta_core::math::Vec3;
use sculta_core::{Material, PolyMesh};
use serde::Serialize;
use std::collections::HashMap;
use std::fmt::Write as _;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlotField {
    VonMises,
    Displacement,
    FactorOfSafety,
}

impl PlotField {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vm" | "vonmises" | "von_mises" | "stress" => Ok(Self::VonMises),
            "disp" | "displacement" | "u" => Ok(Self::Displacement),
            "fos" | "factor_of_safety" | "safety" => Ok(Self::FactorOfSafety),
            o => Err(format!("unknown plot '{o}' (use vm, disp or fos)")),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::VonMises => "von Mises stress [MPa]",
            Self::Displacement => "displacement magnitude [mm]",
            Self::FactorOfSafety => "factor of safety [-]",
        }
    }
}

/// 12-band rainbow (blue = low, red = high), linear RGB.
const BANDS: [[f32; 3]; 12] = [
    [0.02, 0.05, 0.55],
    [0.02, 0.18, 0.85],
    [0.02, 0.42, 0.95],
    [0.02, 0.65, 0.90],
    [0.05, 0.80, 0.70],
    [0.15, 0.85, 0.35],
    [0.45, 0.90, 0.10],
    [0.75, 0.90, 0.05],
    [0.95, 0.80, 0.02],
    [0.98, 0.55, 0.02],
    [0.95, 0.28, 0.02],
    [0.80, 0.03, 0.03],
];

/// FOS bands: <1 red, 1–1.5 orange, 1.5–2 yellow, 2–3 light green, >=3 blue.
const FOS_EDGES: [f64; 4] = [1.0, 1.5, 2.0, 3.0];
const FOS_COLORS: [[f32; 3]; 5] = [
    [0.85, 0.05, 0.05],
    [0.98, 0.50, 0.05],
    [0.97, 0.85, 0.10],
    [0.45, 0.85, 0.30],
    [0.10, 0.35, 0.90],
];

#[derive(Debug, Clone, Serialize)]
pub struct LegendBand {
    pub min: f64,
    pub max: f64,
    pub color_hex: String,
}

fn hex(c: [f32; 3]) -> String {
    // linear -> sRGB for a faithful swatch
    let s = |v: f32| {
        let v = if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (v.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    format!("#{:02x}{:02x}{:02x}", s(c[0]), s(c[1]), s(c[2]))
}

/// Per-node scalar for `field` in display units (MPa, mm, or FOS).
pub fn node_field(res: &FemResult, field: PlotField) -> Vec<f64> {
    let sy = res.summary.material.yield_strength_pa;
    (0..res.mesh.n_nodes())
        .map(|n| match field {
            PlotField::VonMises => res.node_von_mises_pa[n] / 1e6,
            PlotField::Displacement => res.node_displacement_m(n).len() * 1e3,
            PlotField::FactorOfSafety => {
                let vm = res.node_von_mises_pa[n];
                if vm > 0.0 {
                    (sy / vm).min(1e6)
                } else {
                    1e6
                }
            }
        })
        .collect()
}

/// Band legend for `field`.
pub fn legend(res: &FemResult, field: PlotField) -> Vec<LegendBand> {
    match field {
        PlotField::FactorOfSafety => {
            let mut lo = 0.0;
            let mut out = Vec::new();
            for (i, c) in FOS_COLORS.iter().enumerate() {
                let hi = FOS_EDGES.get(i).copied().unwrap_or(f64::INFINITY);
                out.push(LegendBand {
                    min: lo,
                    max: hi,
                    color_hex: hex(*c),
                });
                lo = hi;
            }
            out
        }
        _ => {
            let vmax = node_field(res, field)
                .into_iter()
                .fold(0.0, f64::max)
                .max(1e-300);
            let step = vmax / BANDS.len() as f64;
            BANDS
                .iter()
                .enumerate()
                .map(|(i, c)| LegendBand {
                    min: step * i as f64,
                    max: step * (i + 1) as f64,
                    color_hex: hex(*c),
                })
                .collect()
        }
    }
}

fn band_of(field: PlotField, v: f64, vmax: f64) -> usize {
    match field {
        PlotField::FactorOfSafety => FOS_EDGES.iter().take_while(|&&e| v >= e).count(),
        _ => {
            if vmax <= 0.0 {
                0
            } else {
                ((v / vmax * BANDS.len() as f64) as usize).min(BANDS.len() - 1)
            }
        }
    }
}

fn band_materials(field: PlotField) -> Vec<Material> {
    let colors: &[[f32; 3]] = if field == PlotField::FactorOfSafety {
        &FOS_COLORS
    } else {
        &BANDS
    };
    colors
        .iter()
        .enumerate()
        .map(|(i, c)| Material {
            name: format!("fem_band_{i}"),
            color: [c[0], c[1], c[2], 1.0],
            metallic: 0.0,
            roughness: 0.7,
            ..Material::default()
        })
        .collect()
}

/// Adaptive conforming refinement of a triangulated copy of `mesh`: every edge
/// longer than `target` is split at its midpoint (shared between neighbours, so
/// no cracks), and each triangle is re-split by how many of its edges were
/// marked (1 → 2, 2 → 3, 3 → 4). Long boolean slivers get cut down without
/// over-refining already-small triangles. Bounded by `max_tris`.
pub fn refine_surface(mesh: &PolyMesh, target: f64, max_tris: usize) -> PolyMesh {
    let tri = mesh.triangulated();
    let mut verts = tri.verts.clone();
    let mut faces: Vec<[usize; 3]> = tri
        .faces
        .iter()
        .filter(|f| f.verts.len() == 3)
        .map(|f| [f.verts[0], f.verts[1], f.verts[2]])
        .collect();
    for _ in 0..16 {
        let key = |a: usize, b: usize| if a < b { (a, b) } else { (b, a) };
        let mut mid: HashMap<(usize, usize), usize> = HashMap::new();
        for f in &faces {
            for e in 0..3 {
                let (a, b) = (f[e], f[(e + 1) % 3]);
                if (verts[a] - verts[b]).len() > target && !mid.contains_key(&key(a, b)) {
                    verts.push((verts[a] + verts[b]) * 0.5);
                    mid.insert(key(a, b), verts.len() - 1);
                }
            }
        }
        if mid.is_empty() {
            break;
        }
        let mut next = Vec::with_capacity(faces.len() * 2);
        for f in &faces {
            let m = [
                mid.get(&key(f[0], f[1])).copied(),
                mid.get(&key(f[1], f[2])).copied(),
                mid.get(&key(f[2], f[0])).copied(),
            ];
            // Rotate the triangle by r so the split pattern is canonical.
            let rot = |r: usize| (f[r], f[(r + 1) % 3], f[(r + 2) % 3]);
            match m {
                [None, None, None] => next.push(*f),
                // one split edge, rotated to (v0, v1)
                [Some(mm), None, None] | [None, Some(mm), None] | [None, None, Some(mm)] => {
                    let r = m.iter().position(Option::is_some).unwrap_or(0);
                    let (v0, v1, v2) = rot(r);
                    next.push([v0, mm, v2]);
                    next.push([mm, v1, v2]);
                }
                // two split edges, rotated so the unsplit edge is (v2, v0)
                [Some(m01), Some(m12), None]
                | [None, Some(m01), Some(m12)]
                | [Some(m12), None, Some(m01)] => {
                    let r = (m.iter().position(Option::is_none).unwrap_or(0) + 1) % 3;
                    let (v0, v1, v2) = rot(r);
                    next.push([m01, v1, m12]);
                    next.push([v0, m01, m12]);
                    next.push([v0, m12, v2]);
                }
                [Some(ab), Some(bc), Some(ca)] => {
                    next.push([f[0], ab, ca]);
                    next.push([ab, f[1], bc]);
                    next.push([ca, bc, f[2]]);
                    next.push([ab, bc, ca]);
                }
            }
        }
        if next.len() > max_tris {
            break;
        }
        faces = next;
    }
    let mut out = PolyMesh::new();
    out.verts = verts;
    for f in faces {
        out.add_face(vec![f[0], f[1], f[2]], 0, None);
    }
    out.compact_unused_verts();
    out
}

/// Interpolate a nodal vector/scalar field at `p` from the voxel mesh.
fn sample<T: Copy + std::ops::Add<Output = T> + std::ops::Mul<f64, Output = T>>(
    vox: &VoxelMesh,
    p: Vec3,
    zero: T,
    value: impl Fn(usize) -> T,
) -> T {
    match vox.locate(p) {
        Some((c, t)) => {
            let w = VoxelMesh::trilinear_weights(t);
            vox.cells[c]
                .iter()
                .zip(w)
                .fold(zero, |acc, (&n, wi)| acc + value(n as usize) * wi)
        }
        None => zero,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PlotInfo {
    pub field: &'static str,
    pub deformation_scale: f64,
    pub legend: Vec<LegendBand>,
    pub triangles: usize,
}

/// Build a fringe-plot mesh of `field` on the (refined) original surface.
/// `deform`: `None` = auto scale (largest displacement drawn at 5% of the part
/// diagonal, like SOLIDWORKS' automatic deformation scale), `Some(0.0)` = undeformed.
pub fn plot_mesh(
    res: &FemResult,
    surface: &PolyMesh,
    field: PlotField,
    deform: Option<f64>,
) -> (PolyMesh, PlotInfo) {
    let vox = &res.mesh;
    let mut plot = refine_surface(surface, vox.h_max(), 400_000);
    let values = node_field(res, field);
    let vmax = values.iter().copied().fold(0.0, f64::max);
    let mpu = sculta_core::Unit::parse(&res.summary.unit)
        .map(|u| u.meters_per_unit())
        .unwrap_or(1.0);
    let umax_model = res.summary.max_displacement_mm * 1e-3 / mpu;
    let diag = surface.aabb().size().len();
    let scale = match deform {
        Some(s) => s.max(0.0),
        None if umax_model > 0.0 => 0.05 * diag / umax_model,
        None => 0.0,
    };

    // Colour from undeformed positions, then move vertices.
    let face_vals: Vec<f64> = (0..plot.faces.len())
        .map(|fi| sample(vox, plot.face_centroid(fi), 0.0, |n| values[n]))
        .collect();
    if scale > 0.0 {
        let disp: Vec<Vec3> = plot
            .verts
            .iter()
            .map(|&p| {
                sample(vox, p, Vec3::ZERO, |n| {
                    res.node_displacement_m(n) * (1.0 / mpu)
                })
            })
            .collect();
        for (v, d) in plot.verts.iter_mut().zip(disp) {
            *v += d * scale;
        }
    }
    plot.materials = band_materials(field);
    for (face, v) in plot.faces.iter_mut().zip(face_vals) {
        face.mat_id = band_of(field, v, vmax) as u16;
    }
    let info = PlotInfo {
        field: field.label(),
        deformation_scale: scale,
        legend: legend(res, field),
        triangles: plot.faces.len(),
    };
    (plot, info)
}

/// Legacy-VTK (ASCII) unstructured grid of the hex mesh with nodal displacement,
/// von Mises, and element stress tensors — opens directly in ParaView.
pub fn vtk_string(res: &FemResult) -> String {
    let vox = &res.mesh;
    let mut s = String::with_capacity(vox.n_nodes() * 64 + vox.n_cells() * 96);
    let _ = writeln!(s, "# vtk DataFile Version 3.0");
    let _ = writeln!(
        s,
        "sculta-fem linear static ({}; model unit {})",
        res.summary.material.id, res.summary.unit
    );
    let _ = writeln!(s, "ASCII\nDATASET UNSTRUCTURED_GRID");
    let _ = writeln!(s, "POINTS {} double", vox.n_nodes());
    for p in &vox.node_pos {
        let _ = writeln!(s, "{} {} {}", p.x, p.y, p.z);
    }
    let _ = writeln!(s, "CELLS {} {}", vox.n_cells(), vox.n_cells() * 9);
    for c in &vox.cells {
        let _ = writeln!(
            s,
            "8 {} {} {} {} {} {} {} {}",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]
        );
    }
    let _ = writeln!(s, "CELL_TYPES {}", vox.n_cells());
    for _ in 0..vox.n_cells() {
        s.push_str("12\n");
    }
    let _ = writeln!(s, "POINT_DATA {}", vox.n_nodes());
    let _ = writeln!(s, "VECTORS displacement_m double");
    for n in 0..vox.n_nodes() {
        let d = res.node_displacement_m(n);
        let _ = writeln!(s, "{:e} {:e} {:e}", d.x, d.y, d.z);
    }
    let _ = writeln!(s, "SCALARS von_mises_MPa double 1\nLOOKUP_TABLE default");
    for v in &res.node_von_mises_pa {
        let _ = writeln!(s, "{:e}", v / 1e6);
    }
    let _ = writeln!(s, "CELL_DATA {}", vox.n_cells());
    let _ = writeln!(
        s,
        "SCALARS von_mises_element_MPa double 1\nLOOKUP_TABLE default"
    );
    for v in &res.element_von_mises_pa {
        let _ = writeln!(s, "{:e}", v / 1e6);
    }
    let _ = writeln!(s, "TENSORS stress_MPa double");
    for t in &res.element_stress_pa {
        let m = |v: f64| v / 1e6;
        let _ = writeln!(
            s,
            "{:e} {:e} {:e}\n{:e} {:e} {:e}\n{:e} {:e} {:e}",
            m(t[0]),
            m(t[3]),
            m(t[5]),
            m(t[3]),
            m(t[1]),
            m(t[4]),
            m(t[5]),
            m(t[4]),
            m(t[2])
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use sculta_core::Scene;

    #[test]
    fn refinement_preserves_area_and_bounds_edges() {
        let mut s = Scene::new();
        s.add_cyl("c", 1.0, 0.2, 48, Vec3::ZERO, 'z').unwrap();
        let m = s.get_part("c").unwrap();
        let area = |m: &PolyMesh| (0..m.faces.len()).map(|f| m.face_area(f)).sum::<f64>();
        let r = refine_surface(m, 0.1, 1_000_000);
        assert!((area(&r) - area(m)).abs() / area(m) < 1e-9);
        for f in 0..r.faces.len() {
            let v = &r.faces[f].verts;
            for e in 0..3 {
                assert!((r.verts[v[e]] - r.verts[v[(e + 1) % 3]]).len() <= 0.1 + 1e-12);
            }
        }
        // Still closed: refinement must not open cracks.
        let mut rr = r;
        rr.weld_and_clean(1e-12);
        assert!((rr.signed_volume() - m.signed_volume()).abs() / m.signed_volume().abs() < 1e-9);
    }
}
