//! sculta-fem: opt-in basic FEM workbench for Sculta.
//!
//! Linear static structural analysis modelled on the FreeCAD FEM workbench and
//! SOLIDWORKS Simulation "Static study" workflow:
//!
//! 1. **Material** from a small library ([`material`]) or custom constants.
//! 2. **Fixtures** and **loads** (force, pressure, gravity) addressed with Sculta's
//!    semantic face selectors (`left`, `top`, `tag:mount`, `x<0.01`, ...).
//! 3. **Mesh**: feature-aligned rectilinear hexahedra with incompatible modes and
//!    volume-fraction weighting on curved faces ([`voxel`], [`element`]).
//! 4. **Solve**: matrix-free Jacobi-PCG ([`solver`]).
//! 5. **Results**: displacement, von Mises, factor of safety, reaction-force balance,
//!    banded fringe plots on the real surface and VTK for ParaView ([`post`]).
//!
//! Scope and limits (v0.1): small-strain linear elasticity, isotropic material,
//! single material per study, stair-stepped curved/inclined faces (stress peaks *on*
//! curved or sharp re-entrant surfaces are approximate: refine `--res` and
//! watch the trend, as you would run a mesh-convergence check in any FEA tool).

pub mod element;
pub mod material;
pub mod post;
pub mod solver;
pub mod study;
pub mod voxel;

pub use material::{get_material, list_materials, FemMaterial};
pub use post::{legend, plot_mesh, vtk_string, LegendBand, PlotField, PlotInfo};
pub use study::{FemResult, FemSummary, Fixture, Load, StaticStudy, STANDARD_GRAVITY};

use sculta_core::{PolyMesh, Scene, Unit};
use sculta_lang::{eval_script, Dialect};
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum FemError {
    #[error("invalid input: {0}")]
    Input(String),
    #[error("selector error: {0}")]
    Selector(String),
    #[error("meshing failed: {0}")]
    Mesh(String),
    #[error("unstable model: {0}")]
    Unstable(String),
    #[error("sculta-lang evaluation error: {0}")]
    Lang(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// A part ready for analysis: its surface and the unit of its coordinates.
#[derive(Debug, Clone)]
pub struct AnalysisInput {
    pub label: String,
    pub mesh: PolyMesh,
    pub unit: Unit,
    /// `true` when the unit came from the source (`units("mm")` in a `.sculta` script).
    pub unit_from_source: bool,
}

/// Which part(s) of a `.sculta` scene to analyse.
#[derive(Debug, Clone, Default)]
pub enum PartChoice {
    /// The last part defined in the script (Sculta's default export part).
    #[default]
    Last,
    Named(String),
    /// Every named part, unioned (overlaps are merged by the voxel mesher).
    AllParts,
}

/// Evaluate a Sculta-Pipe script and pick the part to analyse.
pub fn load_forma_source(
    src: &str,
    label: &str,
    part: &PartChoice,
) -> Result<AnalysisInput, FemError> {
    let mut scene = Scene::new();
    scene.strict_manifold = false;
    eval_script(&mut scene, Dialect::Pipe, src).map_err(FemError::Lang)?;
    if scene.part_names().is_empty() {
        return Err(FemError::Input("sculta script produced no parts".into()));
    }
    let mesh = match part {
        PartChoice::Last => scene.merged_mesh(None),
        PartChoice::Named(n) => scene.merged_mesh(Some(n)),
        PartChoice::AllParts => {
            let mut m = PolyMesh::new();
            for n in scene.part_names() {
                if let Ok(p) = scene.get_part(&n) {
                    m.append_mesh(p);
                }
            }
            Ok(m)
        }
    }
    .map_err(|e| FemError::Input(e.to_string()))?;
    Ok(AnalysisInput {
        label: label.into(),
        mesh,
        unit: scene.unit,
        unit_from_source: true,
    })
}

/// Load a `.sculta` script or an `.stl` / `.obj` / `.glb` mesh.
/// Mesh files carry no reliable unit; they default to millimetres (`unit` overrides).
pub fn load_input(path: &str, part: &PartChoice) -> Result<AnalysisInput, FemError> {
    let p = Path::new(path);
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let label = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("part")
        .to_string();
    match ext.as_str() {
        "sculta" => load_forma_source(&std::fs::read_to_string(p)?, &label, part),
        "stl" | "obj" | "glb" => {
            let bytes = std::fs::read(p)?;
            let mesh =
                sculta_core::import::import_mesh_bytes(&bytes, &ext).map_err(FemError::Input)?;
            Ok(AnalysisInput {
                label,
                mesh,
                unit: Unit::Millimeter,
                unit_from_source: false,
            })
        }
        _ => Err(FemError::Input(format!(
            "unsupported input '{path}' (use .sculta, .stl, .obj or .glb)"
        ))),
    }
}

/// Parse a force value like `0,0,-1000`, `0,0,-1.5kN` or `(0, 0, -100) N`.
pub fn parse_force(s: &str) -> Result<sculta_core::math::Vec3, String> {
    let t = s.trim().trim_start_matches('(').trim();
    let lower = t.to_ascii_lowercase();
    let (body, mult) = if let Some(b) = lower.strip_suffix("kn") {
        (b.to_string(), 1e3)
    } else if let Some(b) = lower.strip_suffix("mn") {
        (b.to_string(), 1e6)
    } else if let Some(b) = lower.strip_suffix('n') {
        (b.to_string(), 1.0)
    } else {
        (lower, 1.0)
    };
    let body = body.trim().trim_end_matches(')');
    let parts: Vec<f64> = body
        .split(',')
        .map(|v| v.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .map_err(|_| {
            format!("invalid force '{s}' (expected fx,fy,fz with optional N/kN suffix)")
        })?;
    if parts.len() != 3 || parts.iter().any(|v| !v.is_finite()) {
        return Err(format!("invalid force '{s}' (expected fx,fy,fz)"));
    }
    Ok(sculta_core::math::Vec3::new(
        parts[0] * mult,
        parts[1] * mult,
        parts[2] * mult,
    ))
}

/// Parse a pressure like `1e5`, `100kPa`, `2.5MPa`, `3bar` or `50psi` into Pa.
pub fn parse_pressure(s: &str) -> Result<f64, String> {
    let lower = s.trim().to_ascii_lowercase();
    let units = [
        ("gpa", 1e9),
        ("mpa", 1e6),
        ("kpa", 1e3),
        ("pa", 1.0),
        ("bar", 1e5),
        ("psi", 6_894.757),
    ];
    let (body, mult) = units
        .iter()
        .find_map(|(u, m)| lower.strip_suffix(u).map(|b| (b.trim().to_string(), *m)))
        .unwrap_or((lower.clone(), 1.0));
    body.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map(|v| v * mult)
        .ok_or_else(|| format!("invalid pressure '{s}' (e.g. 1e5, 100kPa, 2MPa, 3bar)"))
}

/// Split `selector[:suffix]` at the last `:` when the suffix parses with `parse`;
/// otherwise the whole string is the selector (so `tag:mount` still works).
pub fn split_selector<T>(
    s: &str,
    parse: impl Fn(&str) -> Result<T, String>,
) -> Option<(String, T)> {
    let (sel, rest) = s.rsplit_once(':')?;
    parse(rest).ok().map(|v| (sel.trim().to_string(), v))
}

/// Parse a fixture spec `selector` or `selector:axes` (axes ⊆ `xyz`).
pub fn parse_fixture(s: &str) -> Result<Fixture, String> {
    let parse_axes = |a: &str| -> Result<[bool; 3], String> {
        let a = a.trim().to_ascii_lowercase();
        if a.is_empty() || !a.chars().all(|c| matches!(c, 'x' | 'y' | 'z')) {
            return Err("not axes".into());
        }
        Ok([a.contains('x'), a.contains('y'), a.contains('z')])
    };
    match split_selector(s, parse_axes) {
        Some((sel, axes)) if !sel.is_empty() => Ok(Fixture {
            selector: sel,
            axes,
        }),
        _ if s.trim().is_empty() => Err("empty fixture selector".into()),
        _ => Ok(Fixture::fixed(s.trim())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parsers() {
        let f = parse_force("0,0,-1.5kN").unwrap();
        assert_eq!(f.z, -1500.0);
        assert_eq!(parse_pressure("2MPa").unwrap(), 2e6);
        assert_eq!(parse_pressure("3 bar").unwrap(), 3e5);
        let fx = parse_fixture("bottom:z").unwrap();
        assert_eq!(
            (fx.selector.as_str(), fx.axes),
            ("bottom", [false, false, true])
        );
        let fx = parse_fixture("tag:mount").unwrap();
        assert_eq!((fx.selector.as_str(), fx.axes), ("tag:mount", [true; 3]));
        let (sel, v) = split_selector("tag:lid:0,0,-5", parse_force).unwrap();
        assert_eq!((sel.as_str(), v.z), ("tag:lid", -5.0));
    }
}
