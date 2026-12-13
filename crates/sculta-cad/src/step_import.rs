//! Pure-Rust ISO 10303-21 STEP AP203/AP214/AP242 parser, inspector, and analytic importer.
//!
//! Reads STEP Part 21 files (including Sculta's own analytic B-Rep exports and external CAD
//! exports) to extract:
//! - Model length unit (`SI_UNIT` / `CONVERSION_BASED_UNIT`)
//! - `PRODUCT` & `NEXT_ASSEMBLY_USAGE_OCCURRENCE` assembly hierarchy
//! - `COLOUR_RGB` / `PRESENTATION_STYLE_ASSIGNMENT` / `STYLED_ITEM` materials
//! - Analytic surfaces (`PLANE`, `CYLINDRICAL_SURFACE`, `CONICAL_SURFACE`, `SPHERICAL_SURFACE`,
//!   `TOROIDAL_SURFACE`, `B_SPLINE_SURFACE_WITH_KNOTS`) and boundary curves (`LINE`, `CIRCLE`,
//!   `ELLIPSE`, `B_SPLINE_CURVE_WITH_KNOTS`)
//! - Reconstructed [`sculta_core::Scene`] with named parts, AP214 materials, and [`AnalyticSurface`]
//!   provenance preserved on tessellated faces.

use crate::nurbs::{NurbsSurface, NurbsTessOptions};
use crate::{CadError, Result};
use sculta_core::analytic::{AnalyticSurface, SurfaceRef};
use sculta_core::math::Vec3;
use sculta_core::mesh::Material;
use sculta_core::{PolyMesh, Scene, Unit};
use serde::Serialize;
use smallvec::SmallVec;
use std::collections::{BTreeMap, HashMap};

/// RGB color extracted from STEP AP214 `COLOUR_RGB` / `STYLED_ITEM`.
#[derive(Debug, Clone, Serialize)]
pub struct StepColor {
    pub name: String,
    pub rgb: [f64; 3],
}

/// One node in the STEP `PRODUCT` / `NEXT_ASSEMBLY_USAGE_OCCURRENCE` tree.
#[derive(Debug, Clone, Serialize)]
pub struct StepAssemblyNode {
    pub parent: String,
    pub child: String,
    pub instance_name: String,
}

/// Summary of one `MANIFOLD_SOLID_BREP` solid in a STEP file.
#[derive(Debug, Clone, Serialize)]
pub struct StepSolidSummary {
    pub name: String,
    pub face_count: usize,
    pub surfaces: BTreeMap<String, usize>,
    pub curves: BTreeMap<String, usize>,
    pub color: Option<StepColor>,
}

/// Complete structural summary returned by [`inspect_step_bytes`].
#[derive(Debug, Clone, Serialize)]
pub struct StepDocumentSummary {
    pub schema: String,
    pub unit: String,
    pub entity_count: usize,
    pub products: Vec<String>,
    pub assembly: Vec<StepAssemblyNode>,
    pub colors: Vec<StepColor>,
    pub solids: Vec<StepSolidSummary>,
    pub total_surfaces: BTreeMap<String, usize>,
    pub total_curves: BTreeMap<String, usize>,
}

/// Result of [`import_step_bytes`]: a ready-to-use Sculta [`Scene`] plus STEP metadata.
#[derive(Debug, Clone)]
pub struct StepImportedScene {
    pub summary: StepDocumentSummary,
    pub scene: Scene,
    /// Faces of `MANIFOLD_SOLID_BREP` shells that produced no geometry, counted by surface kind
    /// (e.g. `SURFACE_OF_LINEAR_EXTRUSION`). Non-empty means the import is incomplete.
    pub skipped_faces: BTreeMap<String, usize>,
    /// Names of `MANIFOLD_SOLID_BREP` parts with missing, empty or non-manifold geometry.
    pub open_parts: Vec<String>,
}

impl StepImportedScene {
    /// `true` when no face was skipped and every imported solid is a closed manifold.
    pub fn is_watertight(&self) -> bool {
        self.skipped_faces.is_empty() && self.open_parts.is_empty()
    }

    /// One-line description of skipped faces and open parts, `None` for a complete import.
    pub fn defect_summary(&self) -> Option<String> {
        let mut notes = Vec::new();
        if !self.skipped_faces.is_empty() {
            let kinds: Vec<String> = self
                .skipped_faces
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            notes.push(format!(
                "{} face(s) not tessellated ({})",
                self.skipped_faces.values().sum::<usize>(),
                kinds.join(", ")
            ));
        }
        if !self.open_parts.is_empty() {
            notes.push(format!(
                "non-watertight part(s): {}",
                self.open_parts.join(", ")
            ));
        }
        (!notes.is_empty()).then(|| notes.join("; "))
    }
}

type ParsedAdvancedFace = (Vec<(usize, bool)>, usize, bool);
type HoleLoop2D = (Vec<(f64, f64)>, Vec<usize>);

struct ConicFrame {
    center: Vec3,
    x_ax: Vec3,
    y_ax: Vec3,
    ra: f64,
    rb: f64,
}

#[derive(Debug, Clone)]
struct RawEntity {
    kind: String,
    args: String,
}

/// Inspect an ISO 10303-21 STEP file without tessellating geometry.
pub fn inspect_step_bytes(bytes: &[u8]) -> Result<StepDocumentSummary> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| CadError::StepParse(format!("STEP input is not valid UTF-8: {e}")))?;
    let doc = ParsedStep::parse(text)?;
    Ok(doc.summarize())
}

/// Import an ISO 10303-21 STEP file into a [`sculta_core::Scene`] with named parts, AP214 colors,
/// declared model units, and preserved [`AnalyticSurface`] tags.
pub fn import_step_bytes(bytes: &[u8]) -> Result<StepImportedScene> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| CadError::StepParse(format!("STEP input is not valid UTF-8: {e}")))?;
    let doc = ParsedStep::parse(text)?;
    let summary = doc.summarize();
    let mut skipped_faces = BTreeMap::new();
    let mut open_parts = Vec::new();
    let scene = doc.build_scene(&mut skipped_faces, &mut open_parts)?;
    Ok(StepImportedScene {
        summary,
        scene,
        skipped_faces,
        open_parts,
    })
}

struct ParsedStep {
    schema: String,
    unit: Unit,
    entities: BTreeMap<usize, RawEntity>,
}

impl ParsedStep {
    fn parse(text: &str) -> Result<Self> {
        let stripped = strip_step_comments(text);
        if !stripped.contains("ISO-10303-21") || !stripped.contains("DATA;") {
            return Err(CadError::StepParse(
                "missing ISO-10303-21 header or DATA section".into(),
            ));
        }

        let schema = extract_header_schema(&stripped).unwrap_or_else(|| "UNKNOWN".to_string());
        let data_start = stripped
            .find("DATA;")
            .ok_or_else(|| CadError::StepParse("missing DATA; section".into()))?
            + 5;
        let data_body = &stripped[data_start..];
        let data_end = data_body.find("ENDSEC;").unwrap_or(data_body.len());
        let data_section = &data_body[..data_end];

        let mut entities = BTreeMap::new();
        for stmt in split_step_statements(data_section) {
            let trimmed = stmt.trim();
            if !trimmed.starts_with('#') {
                continue;
            }
            let Some((lhs, rhs)) = trimmed.split_once('=') else {
                continue;
            };
            let Ok(id) = lhs.trim()[1..].parse::<usize>() else {
                continue;
            };
            let rhs = rhs.trim();
            if rhs.starts_with('(') {
                entities.insert(
                    id,
                    RawEntity {
                        kind: "COMPLEX".into(),
                        args: rhs.to_string(),
                    },
                );
            } else if let Some(open) = rhs.find('(') {
                let kind = rhs[..open].trim().to_ascii_uppercase();
                let args = rhs[open + 1..].trim();
                let args = args.strip_suffix(')').unwrap_or(args).to_string();
                entities.insert(id, RawEntity { kind, args });
            }
        }

        if entities.is_empty() {
            return Err(CadError::StepParse("no entities found in DATA section".into()));
        }

        let unit = detect_step_unit(&entities);
        Ok(Self {
            schema,
            unit,
            entities,
        })
    }

    fn summarize(&self) -> StepDocumentSummary {
        let mut products = Vec::new();
        let mut prod_by_id: HashMap<usize, String> = HashMap::new();
        let mut pdf_to_prod: HashMap<usize, usize> = HashMap::new();
        let mut pd_to_prod: HashMap<usize, usize> = HashMap::new();

        for (&id, ent) in &self.entities {
            if ent.kind == "PRODUCT" {
                let parts = split_top_level(&ent.args);
                let name = parts
                    .first()
                    .map(|s| unquote_step(s))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("product_{id}"));
                prod_by_id.insert(id, name.clone());
                products.push(name);
            }
        }
        for (&id, ent) in &self.entities {
            if ent.kind == "PRODUCT_DEFINITION_FORMATION"
                || ent.kind == "PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE"
            {
                let parts = split_top_level(&ent.args);
                if let Some(pid) = parts.get(2).and_then(|s| parse_ref(s)) {
                    pdf_to_prod.insert(id, pid);
                }
            }
        }
        for (&id, ent) in &self.entities {
            if ent.kind == "PRODUCT_DEFINITION" {
                let parts = split_top_level(&ent.args);
                if let Some(pdf_id) = parts.get(2).and_then(|s| parse_ref(s)) {
                    if let Some(&pid) = pdf_to_prod.get(&pdf_id) {
                        pd_to_prod.insert(id, pid);
                    }
                }
            }
        }

        let mut assembly = Vec::new();
        for ent in self.entities.values() {
            if ent.kind == "NEXT_ASSEMBLY_USAGE_OCCURRENCE" {
                let parts = split_top_level(&ent.args);
                let inst = parts
                    .get(1)
                    .or_else(|| parts.first())
                    .map(|s| unquote_step(s))
                    .unwrap_or_default();
                let parent_name = parts
                    .get(3)
                    .and_then(|s| parse_ref(s))
                    .and_then(|pd| pd_to_prod.get(&pd))
                    .and_then(|pid| prod_by_id.get(pid))
                    .cloned()
                    .unwrap_or_default();
                let child_name = parts
                    .get(4)
                    .and_then(|s| parse_ref(s))
                    .and_then(|pd| pd_to_prod.get(&pd))
                    .and_then(|pid| prod_by_id.get(pid))
                    .cloned()
                    .unwrap_or_default();
                assembly.push(StepAssemblyNode {
                    parent: parent_name,
                    child: child_name,
                    instance_name: inst,
                });
            }
        }

        let item_colors = self.extract_item_colors();
        let mut unique_colors: Vec<StepColor> = Vec::new();
        for c in item_colors.values() {
            if !unique_colors.iter().any(|u| {
                u.name == c.name
                    && (u.rgb[0] - c.rgb[0]).abs() < 1e-4
                    && (u.rgb[1] - c.rgb[1]).abs() < 1e-4
                    && (u.rgb[2] - c.rgb[2]).abs() < 1e-4
            }) {
                unique_colors.push(c.clone());
            }
        }

        let mut solids = Vec::new();
        let mut total_surfaces: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_curves: BTreeMap<String, usize> = BTreeMap::new();

        for (&id, ent) in &self.entities {
            if ent.kind != "MANIFOLD_SOLID_BREP" {
                continue;
            }
            let parts = split_top_level(&ent.args);
            let name = parts
                .first()
                .map(|s| unquote_step(s))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("solid_{id}"));
            let Some(shell_id) = parts.get(1).and_then(|s| parse_ref(s)) else {
                continue;
            };
            let face_ids = self.shell_faces(shell_id);
            let mut surfs: BTreeMap<String, usize> = BTreeMap::new();
            let mut curves: BTreeMap<String, usize> = BTreeMap::new();
            let mut seen_edges: HashMap<usize, ()> = HashMap::new();

            for &fid in &face_ids {
                if let Some((bounds, surf_id, _)) = self.parse_advanced_face(fid) {
                    let sname = self.surface_kind_name(surf_id);
                    *surfs.entry(sname.clone()).or_insert(0) += 1;
                    *total_surfaces.entry(sname).or_insert(0) += 1;
                    for (bid, _) in bounds {
                        for (ec_id, _) in self.bound_edges(bid) {
                            if seen_edges.insert(ec_id, ()).is_none() {
                                if let Some((_, _, cid)) = self.parse_edge_curve(ec_id) {
                                    let cname = self.curve_kind_name(cid);
                                    *curves.entry(cname.clone()).or_insert(0) += 1;
                                    *total_curves.entry(cname).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                }
            }
            let color = item_colors.get(&id).cloned().or_else(|| {
                face_ids
                    .first()
                    .and_then(|fid| item_colors.get(fid))
                    .cloned()
            });
            solids.push(StepSolidSummary {
                name,
                face_count: face_ids.len(),
                surfaces: surfs,
                curves,
                color,
            });
        }

        StepDocumentSummary {
            schema: self.schema.clone(),
            unit: self.unit.symbol().to_string(),
            entity_count: self.entities.len(),
            products,
            assembly,
            colors: unique_colors,
            solids,
            total_surfaces,
            total_curves,
        }
    }

    fn build_scene(
        &self,
        skipped_faces: &mut BTreeMap<String, usize>,
        open_parts: &mut Vec<String>,
    ) -> Result<Scene> {
        let item_colors = self.extract_item_colors();
        let mut scene = Scene::new();
        scene.strict_manifold = false;
        scene.unit = self.unit;

        let mut added = 0usize;
        for (&msb_id, ent) in &self.entities {
            if ent.kind != "MANIFOLD_SOLID_BREP" {
                continue;
            }
            let parts = split_top_level(&ent.args);
            let mut name = parts
                .first()
                .map(|s| unquote_step(s))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("solid_{msb_id}"));
            if scene.get_part(&name).is_ok() {
                name = format!("{name}_{msb_id}");
            }
            let Some(shell_id) = parts.get(1).and_then(|s| parse_ref(s)) else {
                open_parts.push(name);
                continue;
            };
            let mesh = self.tessellate_solid(msb_id, shell_id, &item_colors, skipped_faces)?;
            if mesh.faces.is_empty() {
                open_parts.push(name);
                continue;
            }
            if !scene.set_part(&name, mesh)?.is_valid_solid() {
                open_parts.push(name);
            }
            added += 1;
        }

        if added == 0 {
            for (&id, ent) in &self.entities {
                if ent.kind == "B_SPLINE_SURFACE_WITH_KNOTS"
                    || (ent.kind == "COMPLEX" && ent.args.contains("B_SPLINE_SURFACE_WITH_KNOTS"))
                {
                    if let Some(nurbs) = self.parse_nurbs_surface(id) {
                        let mesh = nurbs.tessellate(NurbsTessOptions::default())?;
                        scene.set_part(format!("nurbs_{id}"), mesh)?;
                        added += 1;
                    }
                }
            }
        }

        if added == 0 {
            return Err(CadError::StepParse(
                "STEP file contained no importable solids or surfaces".into(),
            ));
        }
        Ok(scene)
    }

    fn tessellate_solid(
        &self,
        msb_id: usize,
        shell_id: usize,
        item_colors: &HashMap<usize, StepColor>,
        skipped_faces: &mut BTreeMap<String, usize>,
    ) -> Result<PolyMesh> {
        let mut mesh = PolyMesh::new();
        let mut mat_cache: HashMap<String, u16> = HashMap::new();
        let solid_color = item_colors.get(&msb_id);

        let mut get_mat = |mesh: &mut PolyMesh, col: Option<&StepColor>| -> u16 {
            let Some(c) = col else { return 0 };
            let key = format!(
                "{}:{:.4},{:.4},{:.4}",
                c.name, c.rgb[0], c.rgb[1], c.rgb[2]
            );
            if let Some(&id) = mat_cache.get(&key) {
                return id;
            }
            let id = mesh.add_material(Material {
                name: if c.name.is_empty() {
                    format!("step_mat_{}", mat_cache.len())
                } else {
                    c.name.clone()
                },
                color: [c.rgb[0] as f32, c.rgb[1] as f32, c.rgb[2] as f32, 1.0],
                metallic: 0.25,
                roughness: 0.45,
                ..Default::default()
            });
            mat_cache.insert(key, id);
            id
        };

        if let Some(sc) = solid_color {
            let _ = get_mat(&mut mesh, Some(sc));
        }

        let face_ids = self.shell_faces(shell_id);
        for (fi_idx, &fid) in face_ids.iter().enumerate() {
            let Some((bounds, surf_id, same_sense)) = self.parse_advanced_face(fid) else {
                let kind = self
                    .entities
                    .get(&fid)
                    .map_or("Unknown", |e| e.kind.as_str());
                *skipped_faces.entry(kind.to_string()).or_insert(0) += 1;
                continue;
            };
            let faces_before = mesh.faces.len();
            let mat_id = get_mat(&mut mesh, item_colors.get(&fid).or(solid_color));
            let op_id = (fi_idx as u32) + 1;

            if let Some(surf) = self.parse_analytic_surface(surf_id) {
                let s_id = mesh.add_surface(surf);
                let sr = SurfaceRef::new(s_id, same_sense);
                let loops = self.collect_face_loops(&bounds);
                let band = |tag| StepBand {
                    sr,
                    mat_id,
                    op_id,
                    tag,
                };
                match surf {
                    AnalyticSurface::Plane { origin, normal, .. } => {
                        let eff_n = if same_sense { normal } else { -normal };
                        tessellate_planar_face(&mut mesh, origin, eff_n, &loops, sr, mat_id, op_id);
                    }
                    AnalyticSurface::Cylinder {
                        origin,
                        axis,
                        radius,
                        ..
                    } => {
                        tessellate_cylinder_face(
                            &mut mesh,
                            origin,
                            axis,
                            radius,
                            &loops,
                            band("step_cyl"),
                        );
                    }
                    AnalyticSurface::Cone {
                        origin,
                        axis,
                        base_radius,
                        semi_angle,
                        ..
                    } => {
                        tessellate_cone_face(
                            &mut mesh,
                            origin,
                            axis,
                            base_radius,
                            semi_angle,
                            &loops,
                            band("step_cone"),
                        );
                    }
                    AnalyticSurface::Sphere {
                        center,
                        axis,
                        ref_dir,
                        radius,
                    } => {
                        tessellate_sphere_face(
                            &mut mesh,
                            center,
                            axis,
                            ref_dir,
                            radius,
                            &loops,
                            band("step_sphere"),
                        );
                    }
                    AnalyticSurface::Torus {
                        center,
                        axis,
                        ref_dir,
                        major_radius,
                        minor_radius,
                    } => {
                        tessellate_torus_face(
                            &mut mesh,
                            center,
                            axis,
                            ref_dir,
                            major_radius,
                            minor_radius,
                            same_sense,
                            &loops,
                            sr,
                            mat_id,
                            op_id,
                        );
                    }
                }
            } else if let Some(nurbs) = self.parse_nurbs_surface(surf_id) {
                let patch = nurbs.tessellate(NurbsTessOptions {
                    u_segs: 16,
                    v_segs: 16,
                    op_id,
                })?;
                let v_off = mesh.verts.len();
                mesh.verts.extend_from_slice(&patch.verts);
                for f in patch.faces {
                    let mut verts: SmallVec<[usize; 4]> =
                        f.verts.into_iter().map(|v| v + v_off).collect();
                    if !same_sense {
                        verts.reverse();
                    }
                    let idx = mesh.add_face(verts, op_id, Some("nurbs"));
                    mesh.faces[idx].mat_id = mat_id;
                }
            }
            if mesh.faces.len() == faces_before {
                *skipped_faces
                    .entry(self.surface_kind_name(surf_id))
                    .or_insert(0) += 1;
            }
        }

        if !mesh.verts.is_empty() {
            let weld_eps = (mesh.aabb().size().len() * 1e-6).clamp(1e-9, 1e-4);
            mesh.weld_and_clean(weld_eps);
        }
        Ok(mesh)
    }

    fn extract_item_colors(&self) -> HashMap<usize, StepColor> {
        let mut colour_rgb: HashMap<usize, StepColor> = HashMap::new();
        for (&id, ent) in &self.entities {
            if ent.kind == "COLOUR_RGB" {
                let parts = split_top_level(&ent.args);
                if parts.len() >= 4 {
                    if let (Ok(r), Ok(g), Ok(b)) = (
                        parts[1].trim().parse::<f64>(),
                        parts[2].trim().parse::<f64>(),
                        parts[3].trim().parse::<f64>(),
                    ) {
                        colour_rgb.insert(
                            id,
                            StepColor {
                                name: unquote_step(parts[0]),
                                rgb: [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)],
                            },
                        );
                    }
                }
            }
        }

        // Shared across every lookup so each entity is searched at most once per depth.
        let mut no_color: HashMap<usize, usize> = HashMap::new();
        let mut psa_color: HashMap<usize, StepColor> = HashMap::new();
        for (&id, ent) in &self.entities {
            if ent.kind == "PRESENTATION_STYLE_ASSIGNMENT" {
                if let Some(col) = self.find_color_recursive(id, &colour_rgb, 0, &mut no_color) {
                    psa_color.insert(id, col);
                }
            }
        }

        let mut out = HashMap::new();
        for ent in self.entities.values() {
            if ent.kind == "STYLED_ITEM" {
                let parts = split_top_level(&ent.args);
                if parts.len() >= 3 {
                    let style_refs = parse_ref_list(parts[1]);
                    if let Some(target_id) = parse_ref(parts[2]) {
                        for sr in style_refs {
                            if let Some(col) = psa_color.get(&sr).cloned().or_else(|| {
                                self.find_color_recursive(sr, &colour_rgb, 0, &mut no_color)
                            }) {
                                out.insert(target_id, col);
                                break;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Depth-limited search for a `COLOUR_RGB` reachable from `id`.
    ///
    /// `no_color` records the shallowest depth at which an entity was searched without success,
    /// so repeated or shared references are not walked again.
    fn find_color_recursive(
        &self,
        id: usize,
        colours: &HashMap<usize, StepColor>,
        depth: usize,
        no_color: &mut HashMap<usize, usize>,
    ) -> Option<StepColor> {
        if depth > 8 {
            return None;
        }
        if let Some(c) = colours.get(&id) {
            return Some(c.clone());
        }
        if no_color.get(&id).is_some_and(|&d| d <= depth) {
            return None;
        }
        let ent = self.entities.get(&id)?;
        for child in extract_all_refs(&ent.args) {
            if let Some(c) = self.find_color_recursive(child, colours, depth + 1, no_color) {
                return Some(c);
            }
        }
        no_color.insert(id, depth);
        None
    }

    fn shell_faces(&self, shell_id: usize) -> Vec<usize> {
        let Some(ent) = self.entities.get(&shell_id) else {
            return Vec::new();
        };
        let parts = split_top_level(&ent.args);
        parts.get(1).map(|s| parse_ref_list(s)).unwrap_or_default()
    }

    fn parse_advanced_face(&self, fid: usize) -> Option<ParsedAdvancedFace> {
        let ent = self.entities.get(&fid)?;
        if ent.kind != "ADVANCED_FACE" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        if parts.len() < 4 {
            return None;
        }
        let bound_refs = parse_ref_list(parts[1]);
        let mut bounds = Vec::with_capacity(bound_refs.len());
        for bid in bound_refs {
            let is_outer = self
                .entities
                .get(&bid)
                .is_some_and(|e| e.kind == "FACE_OUTER_BOUND");
            bounds.push((bid, is_outer));
        }
        let surf_id = parse_ref(parts[2])?;
        let same_sense = parse_bool(parts[3]).unwrap_or(true);
        Some((bounds, surf_id, same_sense))
    }

    fn bound_edges(&self, bound_id: usize) -> Vec<(usize, bool)> {
        let Some(bent) = self.entities.get(&bound_id) else {
            return Vec::new();
        };
        let bparts = split_top_level(&bent.args);
        let Some(loop_id) = bparts.get(1).and_then(|s| parse_ref(s)) else {
            return Vec::new();
        };
        let bound_sense = bparts.get(2).and_then(|s| parse_bool(s)).unwrap_or(true);
        let Some(lent) = self.entities.get(&loop_id) else {
            return Vec::new();
        };
        if lent.kind != "EDGE_LOOP" {
            return Vec::new();
        }
        let lparts = split_top_level(&lent.args);
        let oe_refs = lparts.get(1).map(|s| parse_ref_list(s)).unwrap_or_default();
        let mut edges = Vec::with_capacity(oe_refs.len());
        for oe_id in oe_refs {
            if let Some(oent) = self.entities.get(&oe_id) {
                if oent.kind == "ORIENTED_EDGE" {
                    let op = split_top_level(&oent.args);
                    if let Some(ec_id) = op.get(3).and_then(|s| parse_ref(s)) {
                        let ss = op.get(4).and_then(|s| parse_bool(s)).unwrap_or(true);
                        edges.push((ec_id, ss == bound_sense));
                    }
                }
            }
        }
        if !bound_sense {
            edges.reverse();
        }
        edges
    }

    fn parse_edge_curve(&self, ec_id: usize) -> Option<(usize, usize, usize)> {
        let ent = self.entities.get(&ec_id)?;
        if ent.kind != "EDGE_CURVE" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        if parts.len() < 4 {
            return None;
        }
        Some((
            parse_ref(parts[1])?,
            parse_ref(parts[2])?,
            parse_ref(parts[3])?,
        ))
    }

    fn collect_face_loops(&self, bounds: &[(usize, bool)]) -> Vec<(Vec<Vec3>, bool)> {
        let mut out = Vec::new();
        for &(bid, is_outer) in bounds {
            let mut pts: Vec<Vec3> = Vec::new();
            for (ec_id, ss) in self.bound_edges(bid) {
                let seg = self.sample_edge_curve(ec_id, ss);
                for p in seg {
                    if pts.last().is_none_or(|&prev| (p - prev).len() > 1e-7) {
                        pts.push(p);
                    }
                }
            }
            if pts.len() >= 2 && pts.last().is_some_and(|&last| (pts[0] - last).len() <= 1e-7) {
                pts.pop();
            }
            if pts.len() >= 3 {
                out.push((pts, is_outer));
            }
        }
        out
    }

    fn sample_edge_curve(&self, ec_id: usize, same_sense: bool) -> Vec<Vec3> {
        let Some((vp0, vp1, cid)) = self.parse_edge_curve(ec_id) else {
            return Vec::new();
        };
        let (Some(p0), Some(p1)) = (self.vertex_point(vp0), self.vertex_point(vp1)) else {
            return Vec::new();
        };
        let (start, end) = if same_sense { (p0, p1) } else { (p1, p0) };
        let Some(cent) = self.entities.get(&cid) else {
            return vec![start, end];
        };
        match cent.kind.as_str() {
            "LINE" => vec![start, end],
            "CIRCLE" => {
                let parts = split_top_level(&cent.args);
                let Some(ax_id) = parts.get(1).and_then(|s| parse_ref(s)) else {
                    return vec![start, end];
                };
                let Ok(r) = parts.get(2).unwrap_or(&"").trim().parse::<f64>() else {
                    return vec![start, end];
                };
                let Some((c, z, x)) = self.axis2(ax_id) else {
                    return vec![start, end];
                };
                let y = z.cross(x).normalized();
                sample_conic_arc(
                    &ConicFrame {
                        center: c,
                        x_ax: x,
                        y_ax: y,
                        ra: r,
                        rb: r,
                    },
                    start,
                    end,
                    same_sense,
                    24,
                )
            }
            "ELLIPSE" => {
                let parts = split_top_level(&cent.args);
                let Some(ax_id) = parts.get(1).and_then(|s| parse_ref(s)) else {
                    return vec![start, end];
                };
                let (Ok(a), Ok(b)) = (
                    parts.get(2).unwrap_or(&"").trim().parse::<f64>(),
                    parts.get(3).unwrap_or(&"").trim().parse::<f64>(),
                ) else {
                    return vec![start, end];
                };
                let Some((c, z, x)) = self.axis2(ax_id) else {
                    return vec![start, end];
                };
                let y = z.cross(x).normalized();
                sample_conic_arc(
                    &ConicFrame {
                        center: c,
                        x_ax: x,
                        y_ax: y,
                        ra: a,
                        rb: b,
                    },
                    start,
                    end,
                    same_sense,
                    24,
                )
            }
            "B_SPLINE_CURVE_WITH_KNOTS" => {
                let parts = split_top_level(&cent.args);
                let ctrl_refs = parts.get(2).map(|s| parse_ref_list(s)).unwrap_or_default();
                let mut pts: Vec<Vec3> = ctrl_refs
                    .into_iter()
                    .filter_map(|id| self.cartesian_point(id))
                    .collect();
                if !same_sense {
                    pts.reverse();
                }
                if pts.len() >= 2 { pts } else { vec![start, end] }
            }
            _ => vec![start, end],
        }
    }

    fn surface_kind_name(&self, surf_id: usize) -> String {
        let Some(ent) = self.entities.get(&surf_id) else {
            return "Unknown".into();
        };
        if ent.kind == "COMPLEX" && ent.args.contains("B_SPLINE_SURFACE") {
            return "BSplineSurface".into();
        }
        match ent.kind.as_str() {
            "PLANE" => "Plane".into(),
            "CYLINDRICAL_SURFACE" => "Cylinder".into(),
            "CONICAL_SURFACE" => "Cone".into(),
            "SPHERICAL_SURFACE" => "Sphere".into(),
            "TOROIDAL_SURFACE" => "Torus".into(),
            "B_SPLINE_SURFACE_WITH_KNOTS" => "BSplineSurface".into(),
            other => other.to_string(),
        }
    }

    fn curve_kind_name(&self, cid: usize) -> String {
        let Some(ent) = self.entities.get(&cid) else {
            return "Unknown".into();
        };
        match ent.kind.as_str() {
            "LINE" => "Line".into(),
            "CIRCLE" => "Circle".into(),
            "ELLIPSE" => "Ellipse".into(),
            "B_SPLINE_CURVE_WITH_KNOTS" => "BSpline".into(),
            other => other.to_string(),
        }
    }

    fn parse_analytic_surface(&self, id: usize) -> Option<AnalyticSurface> {
        let ent = self.entities.get(&id)?;
        let parts = split_top_level(&ent.args);
        match ent.kind.as_str() {
            "PLANE" => {
                let (origin, normal, ref_dir) = self.axis2(parse_ref(parts.get(1)?)?)?;
                Some(AnalyticSurface::Plane {
                    origin,
                    normal,
                    ref_dir,
                })
            }
            "CYLINDRICAL_SURFACE" => {
                let (origin, axis, ref_dir) = self.axis2(parse_ref(parts.get(1)?)?)?;
                let radius = parts.get(2)?.trim().parse::<f64>().ok()?;
                Some(AnalyticSurface::Cylinder {
                    origin,
                    axis,
                    ref_dir,
                    radius,
                })
            }
            "CONICAL_SURFACE" => {
                let (origin, axis, ref_dir) = self.axis2(parse_ref(parts.get(1)?)?)?;
                let base_radius = parts.get(2)?.trim().parse::<f64>().ok()?;
                let semi_angle = parts.get(3)?.trim().parse::<f64>().ok()?;
                Some(AnalyticSurface::Cone {
                    origin,
                    axis,
                    ref_dir,
                    base_radius,
                    semi_angle,
                })
            }
            "SPHERICAL_SURFACE" => {
                let (center, axis, ref_dir) = self.axis2(parse_ref(parts.get(1)?)?)?;
                let radius = parts.get(2)?.trim().parse::<f64>().ok()?;
                Some(AnalyticSurface::Sphere {
                    center,
                    axis,
                    ref_dir,
                    radius,
                })
            }
            "TOROIDAL_SURFACE" => {
                let (center, axis, ref_dir) = self.axis2(parse_ref(parts.get(1)?)?)?;
                let major_radius = parts.get(2)?.trim().parse::<f64>().ok()?;
                let minor_radius = parts.get(3)?.trim().parse::<f64>().ok()?;
                Some(AnalyticSurface::Torus {
                    center,
                    axis,
                    ref_dir,
                    major_radius,
                    minor_radius,
                })
            }
            _ => None,
        }
    }

    fn parse_nurbs_surface(&self, id: usize) -> Option<NurbsSurface> {
        let ent = self.entities.get(&id)?;
        if ent.kind != "B_SPLINE_SURFACE_WITH_KNOTS" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        if parts.len() < 12 {
            return None;
        }
        let deg_u = parts[1].trim().parse::<usize>().ok()?;
        let deg_v = parts[2].trim().parse::<usize>().ok()?;
        let rows = parse_nested_ref_lists(parts[3]);
        let mut ctrl_pts = Vec::with_capacity(rows.len());
        for row in rows {
            let pts: Vec<Vec3> = row
                .into_iter()
                .filter_map(|pid| self.cartesian_point(pid))
                .collect();
            if pts.is_empty() {
                return None;
            }
            ctrl_pts.push(pts);
        }
        let mults_u = parse_usize_list(parts[8]);
        let mults_v = parse_usize_list(parts[9]);
        let knots_u = parse_f64_list(parts[10]);
        let knots_v = parse_f64_list(parts[11]);
        NurbsSurface::from_step_knots(
            deg_u, deg_v, &mults_u, &knots_u, &mults_v, &knots_v, ctrl_pts, None,
        )
        .ok()
    }

    fn cartesian_point(&self, id: usize) -> Option<Vec3> {
        let ent = self.entities.get(&id)?;
        if ent.kind != "CARTESIAN_POINT" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        let coords = parse_f64_list(parts.get(1)?);
        if coords.len() >= 3 {
            Some(Vec3::new(coords[0], coords[1], coords[2]))
        } else {
            None
        }
    }

    fn direction(&self, id: usize) -> Option<Vec3> {
        let ent = self.entities.get(&id)?;
        if ent.kind != "DIRECTION" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        let coords = parse_f64_list(parts.get(1)?);
        if coords.len() >= 3 {
            let v = Vec3::new(coords[0], coords[1], coords[2]);
            (v.len_sq() > 1e-24).then(|| v.normalized())
        } else {
            None
        }
    }

    fn vertex_point(&self, id: usize) -> Option<Vec3> {
        let ent = self.entities.get(&id)?;
        if ent.kind != "VERTEX_POINT" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        self.cartesian_point(parse_ref(parts.get(1)?)?)
    }

    fn axis2(&self, id: usize) -> Option<(Vec3, Vec3, Vec3)> {
        let ent = self.entities.get(&id)?;
        if ent.kind != "AXIS2_PLACEMENT_3D" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        let origin = self.cartesian_point(parse_ref(parts.get(1)?)?)?;
        let z = parts
            .get(2)
            .and_then(|s| parse_ref(s))
            .and_then(|d| self.direction(d))
            .unwrap_or(Vec3::Z);
        let x_raw = parts
            .get(3)
            .and_then(|s| parse_ref(s))
            .and_then(|d| self.direction(d))
            .unwrap_or_else(|| if z.x.abs() < 0.9 { Vec3::X } else { Vec3::Y });
        let ortho = x_raw - z * x_raw.dot(z);
        let x = if ortho.len_sq() > 1e-20 {
            ortho.normalized()
        } else {
            let fb = if z.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            z.cross(fb).normalized()
        };
        Some((origin, z, x))
    }
}

fn sample_conic_arc(
    frame: &ConicFrame,
    start: Vec3,
    end: Vec3,
    same_sense: bool,
    segs: usize,
) -> Vec<Vec3> {
    let ConicFrame {
        center,
        x_ax,
        y_ax,
        ra,
        rb,
    } = *frame;
    let ang = |p: Vec3| -> f64 {
        let d = p - center;
        (d.dot(y_ax) / rb.max(1e-12)).atan2(d.dot(x_ax) / ra.max(1e-12))
    };
    let a0 = ang(start);
    let closed = (start - end).len() <= 1e-6 * ra.max(rb).max(1.0);
    let sweep = if closed {
        if same_sense {
            std::f64::consts::TAU
        } else {
            -std::f64::consts::TAU
        }
    } else {
        let mut da = ang(end) - a0;
        if same_sense {
            while da <= 0.0 {
                da += std::f64::consts::TAU;
            }
        } else {
            while da >= 0.0 {
                da -= std::f64::consts::TAU;
            }
        }
        da
    };
    let steps = ((sweep.abs() / std::f64::consts::TAU * segs as f64).ceil() as usize).clamp(4, 64);
    (0..=steps)
        .map(|i| {
            let a = a0 + sweep * (i as f64 / steps as f64);
            let (sa, ca) = a.sin_cos();
            center + x_ax * (ra * ca) + y_ax * (rb * sa)
        })
        .collect()
}

fn tessellate_planar_face(
    mesh: &mut PolyMesh,
    origin: Vec3,
    normal: Vec3,
    loops: &[(Vec<Vec3>, bool)],
    sr: SurfaceRef,
    mat_id: u16,
    op_id: u32,
) {
    if loops.is_empty() {
        return;
    }
    let u = {
        let fb = if normal.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        normal.cross(fb).normalized()
    };
    let v = normal.cross(u).normalized();
    let proj = |p: Vec3| ((p - origin).dot(u), (p - origin).dot(v));

    let outer_idx = loops.iter().position(|&(_, is_out)| is_out).unwrap_or(0);
    let mut outer_2d: Vec<(f64, f64)> = loops[outer_idx].0.iter().map(|&p| proj(p)).collect();
    let mut outer_3d = loops[outer_idx].0.clone();
    if signed_area_2d(&outer_2d) < 0.0 {
        outer_2d.reverse();
        outer_3d.reverse();
    }
    let outer_vids: Vec<usize> = outer_3d.iter().map(|&p| mesh.add_vert(p)).collect();

    if loops.len() == 1 {
        for tri in ear_clip_simple(&outer_2d, &outer_vids) {
            let fi = mesh.add_face(SmallVec::from_slice(&tri), op_id, Some("step_plane"));
            mesh.faces[fi].surface = Some(sr);
            mesh.faces[fi].mat_id = mat_id;
        }
        return;
    }

    let mut stitched_2d = outer_2d;
    let mut stitched_v = outer_vids;
    let mut holes: Vec<HoleLoop2D> = Vec::new();
    for (li, (pts, _)) in loops.iter().enumerate() {
        if li == outer_idx {
            continue;
        }
        let mut h2: Vec<(f64, f64)> = pts.iter().map(|&p| proj(p)).collect();
        let mut h3 = pts.clone();
        if signed_area_2d(&h2) > 0.0 {
            h2.reverse();
            h3.reverse();
        }
        let hv: Vec<usize> = h3.iter().map(|&p| mesh.add_vert(p)).collect();
        holes.push((h2, hv));
    }
    holes.sort_by(|a, b| {
        let ma = a.0.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let mb = b.0.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        mb.total_cmp(&ma)
    });

    for (h2, hv) in holes {
        let Some((h_start, _)) = h2
            .iter()
            .enumerate()
            .max_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
        else {
            continue;
        };
        let hp = h2[h_start];
        let best_oi = stitched_2d
            .iter()
            .enumerate()
            .min_by(|a, b| {
                let da = (a.1 .0 - hp.0).hypot(a.1 .1 - hp.1);
                let db = (b.1 .0 - hp.0).hypot(b.1 .1 - hp.1);
                da.total_cmp(&db)
            })
            .map(|(i, _)| i)
            .unwrap_or(0);
        let mut next_2d = Vec::with_capacity(stitched_2d.len() + h2.len() + 2);
        let mut next_v = Vec::with_capacity(stitched_v.len() + hv.len() + 2);
        next_2d.extend_from_slice(&stitched_2d[..=best_oi]);
        next_v.extend_from_slice(&stitched_v[..=best_oi]);
        for k in 0..=h2.len() {
            let idx = (h_start + k) % h2.len();
            next_2d.push(h2[idx]);
            next_v.push(hv[idx]);
        }
        next_2d.push(stitched_2d[best_oi]);
        next_v.push(stitched_v[best_oi]);
        next_2d.extend_from_slice(&stitched_2d[best_oi + 1..]);
        next_v.extend_from_slice(&stitched_v[best_oi + 1..]);
        stitched_2d = next_2d;
        stitched_v = next_v;
    }

    for tri in ear_clip_simple(&stitched_2d, &stitched_v) {
        let fi = mesh.add_face(SmallVec::from_slice(&tri), op_id, Some("step_plane"));
        mesh.faces[fi].surface = Some(sr);
        mesh.faces[fi].mat_id = mat_id;
    }
}

// Measure around the axis, keeping the original samples so adjacent faces
// weld even when their local STEP frames and sampling densities differ.
fn ordered_rim(points: &[Vec3], origin: Vec3, axis: Vec3) -> Option<Vec<(f64, Vec3)>> {
    let u = axis
        .cross(if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y })
        .normalized();
    let v = axis.cross(u);
    let mut rim: Vec<_> = points
        .iter()
        .map(|&p| {
            let d = p - origin;
            (d.dot(v).atan2(d.dot(u)), p)
        })
        .collect();
    let start = rim
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.0.total_cmp(&b.0))?
        .0;
    rim.rotate_left(start);
    if rim.len() < 3 {
        return None;
    }
    if rim[1].0 > rim.last()?.0 {
        rim[1..].reverse();
    }
    // Only bridge trims that wind once around the axis. An interior
    // cutout on a partial face is not a second rim.
    for i in 0..rim.len() {
        let next = if i + 1 == rim.len() {
            rim[0].0 + std::f64::consts::TAU
        } else {
            rim[i + 1].0
        };
        if !(next > rim[i].0 && next - rim[i].0 < std::f64::consts::PI) {
            return None;
        }
    }
    Some(rim)
}

fn rim_center(points: &[Vec3]) -> Vec3 {
    // Weight by edge length because spline control points can cluster.
    let mut sum = Vec3::ZERO;
    let mut length = 0.0;
    for (&a, &b) in points.iter().zip(points.iter().cycle().skip(1)) {
        let edge = (b - a).len();
        sum += (a + b) * (0.5 * edge);
        length += edge;
    }
    sum / length
}

struct StepBand {
    sr: SurfaceRef,
    mat_id: u16,
    op_id: u32,
    tag: &'static str,
}

impl StepBand {
    fn face(&self, mesh: &mut PolyMesh, indices: &[usize]) {
        let mut verts = SmallVec::<[usize; 4]>::from_slice(indices);
        if !self.sr.same_sense {
            verts.reverse();
        }
        let fi = mesh.add_face(verts, self.op_id, Some(self.tag));
        mesh.faces[fi].surface = Some(self.sr);
        mesh.faces[fi].mat_id = self.mat_id;
    }

    fn add_rim(mesh: &mut PolyMesh, rim: &[(f64, Vec3)]) -> Vec<(f64, usize)> {
        rim.iter().map(|&(a, p)| (a, mesh.add_vert(p))).collect()
    }

    // Walk the two rims in angular order. Advance both for a quad, or
    // just one for a triangle when the two edges were sampled differently.
    fn stitch(&self, mesh: &mut PolyMesh, lower: &[(f64, usize)], upper: &[(f64, usize)]) {
        let mut l = lower[lower.len() - 1].1;
        let mut h = upper[upper.len() - 1].1;
        let (mut i, mut j) = (0, 0);
        while i < lower.len() || j < upper.len() {
            let lo = lower.get(i).map_or(f64::INFINITY, |p| p.0);
            let hi = upper.get(j).map_or(f64::INFINITY, |p| p.0);
            if (lo - hi).abs() < 1e-7 {
                self.face(mesh, &[l, lower[i].1, upper[j].1, h]);
                l = lower[i].1;
                h = upper[j].1;
                i += 1;
                j += 1;
            } else if lo < hi {
                self.face(mesh, &[l, lower[i].1, h]);
                l = lower[i].1;
                i += 1;
            } else {
                self.face(mesh, &[l, upper[j].1, h]);
                h = upper[j].1;
                j += 1;
            }
        }
    }

    fn bridge(
        &self,
        mesh: &mut PolyMesh,
        loops: &[(Vec<Vec3>, bool)],
        origin: Vec3,
        axis: Vec3,
    ) -> Option<()> {
        let [(a, _), (b, _)] = loops else { return None };
        let dz = (rim_center(b) - rim_center(a)).dot(axis);
        if dz.abs() <= 1e-9 {
            return None;
        }
        let (bottom, top) = if dz > 0.0 { (a, b) } else { (b, a) };
        let lower = ordered_rim(bottom, origin, axis)?;
        let upper = ordered_rim(top, origin, axis)?;
        let lower = Self::add_rim(mesh, &lower);
        let upper = Self::add_rim(mesh, &upper);
        self.stitch(mesh, &lower, &upper);
        Some(())
    }
}

// Parameterize from inside the bore. A sphere-centered sweep can follow
// the short arc across an offset hole and discard most of the sphere.
fn sphere_zone(
    mesh: &mut PolyMesh,
    band: &StepBand,
    loops: &[(Vec<Vec3>, bool)],
    center: Vec3,
    radius: f64,
) -> Option<()> {
    let [(a, _), (b, _)] = loops else { return None };
    let (ca, cb) = (rim_center(a), rim_center(b));
    let axis = (cb - ca).normalized();
    let origin = (ca + cb) * 0.5;
    let offset = origin - center;
    let radius_sq_remaining = radius * radius - offset.len_sq();
    if radius_sq_remaining <= 0.0 || axis == Vec3::ZERO {
        return None;
    }
    let lower = ordered_rim(a, origin, axis)?;
    let upper = ordered_rim(b, origin, axis)?;
    if a.iter().any(|&p| (p - origin).dot(axis) >= 0.0)
        || b.iter().any(|&p| (p - origin).dot(axis) <= 0.0)
    {
        return None;
    }
    // Move each rim towards a common equator and intersect each ray
    // with the sphere. Keep the measured end rings exactly as supplied.
    let row = |mesh: &mut PolyMesh, rim: &[(f64, Vec3)], t: f64| -> Vec<_> {
        rim.iter()
            .map(|&(angle, p)| {
                let d = p - origin;
                let z = d.dot(axis);
                let radial = d - axis * z;
                let (sin, cos) = (z.atan2(radial.len()) * t).sin_cos();
                let ray = radial.normalized() * cos + axis * sin;
                let h = offset.dot(ray);
                (
                    angle,
                    mesh.add_vert(origin + ray * ((h * h + radius_sq_remaining).sqrt() - h)),
                )
            })
            .collect()
    };
    const STEPS: i32 = 6;
    let mut prev = StepBand::add_rim(mesh, &lower);
    for i in (1 - STEPS)..STEPS {
        let next = row(
            mesh,
            if i <= 0 { &lower } else { &upper },
            f64::from(i.abs()) / f64::from(STEPS),
        );
        band.stitch(mesh, &prev, &next);
        prev = next;
    }
    let upper = StepBand::add_rim(mesh, &upper);
    band.stitch(mesh, &prev, &upper);
    Some(())
}

fn tessellate_cylinder_face(
    mesh: &mut PolyMesh,
    origin: Vec3,
    axis: Vec3,
    radius: f64,
    loops: &[(Vec<Vec3>, bool)],
    band: StepBand,
) {
    let ax = axis.normalized();
    if band.bridge(mesh, loops, origin, ax).is_some() {
        return;
    }
    let all_pts: Vec<Vec3> = loops.iter().flat_map(|(l, _)| l.iter().copied()).collect();
    if all_pts.is_empty() {
        return;
    }
    let u = {
        let fb = if ax.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        ax.cross(fb).normalized()
    };
    let v = ax.cross(u).normalized();
    let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut angles = Vec::with_capacity(all_pts.len());
    for &p in &all_pts {
        let d = p - origin;
        let z = d.dot(ax);
        z_min = z_min.min(z);
        z_max = z_max.max(z);
        angles.push(d.dot(v).atan2(d.dot(u)));
    }
    if z_max - z_min <= 1e-9 {
        return;
    }

    let (a_start, sweep, is_full) = angular_span(&angles);
    let segs = ((sweep / std::f64::consts::TAU * 24.0).ceil() as usize).clamp(6, 32);
    let mut ring0 = Vec::with_capacity(segs + 1);
    let mut ring1 = Vec::with_capacity(segs + 1);
    let count = if is_full { segs } else { segs + 1 };
    for i in 0..count {
        let a = a_start + sweep * (i as f64 / segs as f64);
        let (sa, ca) = a.sin_cos();
        let rad = u * (radius * ca) + v * (radius * sa);
        ring0.push(mesh.add_vert(origin + ax * z_min + rad));
        ring1.push(mesh.add_vert(origin + ax * z_max + rad));
    }
    for i in 0..segs {
        let ni = if is_full { (i + 1) % segs } else { i + 1 };
        band.face(mesh, &[ring0[i], ring0[ni], ring1[ni], ring1[i]]);
    }
}

fn tessellate_cone_face(
    mesh: &mut PolyMesh,
    origin: Vec3,
    axis: Vec3,
    base_radius: f64,
    semi_angle: f64,
    loops: &[(Vec<Vec3>, bool)],
    band: StepBand,
) {
    let ax = axis.normalized();
    if band.bridge(mesh, loops, origin, ax).is_some() {
        return;
    }
    let all_pts: Vec<Vec3> = loops.iter().flat_map(|(l, _)| l.iter().copied()).collect();
    if all_pts.is_empty() {
        return;
    }
    let u = {
        let fb = if ax.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        ax.cross(fb).normalized()
    };
    let v = ax.cross(u).normalized();
    let tan_a = semi_angle.tan();
    let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &p in &all_pts {
        let z = (p - origin).dot(ax);
        z_min = z_min.min(z);
        z_max = z_max.max(z);
    }
    if z_max - z_min <= 1e-6 && tan_a.abs() > 1e-9 {
        let z_apex = -base_radius / tan_a;
        // A cone ends at a VERTEX_LOOP, which has no sampled edges.
        // Fan to its apex from the actual base rim, including its phase.
        if let [(base, _)] = loops {
            if let Some(mut rim) = ordered_rim(base, origin, ax) {
                if z_apex < z_min {
                    rim.reverse();
                }
                let tip = mesh.add_vert(origin + ax * z_apex);
                let start = mesh.verts.len();
                for &(_, p) in &rim {
                    mesh.add_vert(p);
                }
                for i in 0..rim.len() {
                    band.face(mesh, &[start + i, start + (i + 1) % rim.len(), tip]);
                }
                return;
            }
        }
        z_min = z_min.min(z_apex);
        z_max = z_max.max(z_apex);
    }
    if z_max - z_min <= 1e-9 {
        return;
    }
    let r0 = (base_radius + z_min * tan_a).max(0.0);
    let r1 = (base_radius + z_max * tan_a).max(0.0);
    let segs = 24usize;
    let ring0: Vec<usize> = (0..segs)
        .map(|i| {
            let a = std::f64::consts::TAU * (i as f64 / segs as f64);
            let (sa, ca) = a.sin_cos();
            mesh.add_vert(origin + ax * z_min + u * (r0 * ca) + v * (r0 * sa))
        })
        .collect();
    let ring1: Vec<usize> = (0..segs)
        .map(|i| {
            let a = std::f64::consts::TAU * (i as f64 / segs as f64);
            let (sa, ca) = a.sin_cos();
            mesh.add_vert(origin + ax * z_max + u * (r1 * ca) + v * (r1 * sa))
        })
        .collect();
    for i in 0..segs {
        let ni = (i + 1) % segs;
        band.face(mesh, &[ring0[i], ring0[ni], ring1[ni], ring1[i]]);
    }
}

fn tessellate_sphere_face(
    mesh: &mut PolyMesh,
    center: Vec3,
    axis: Vec3,
    ref_dir: Vec3,
    radius: f64,
    loops: &[(Vec<Vec3>, bool)],
    band: StepBand,
) {
    if sphere_zone(mesh, &band, loops, center, radius).is_some() {
        return;
    }
    let z = axis.normalized();
    let x = (ref_dir - z * ref_dir.dot(z)).normalized();
    let y = z.cross(x).normalized();
    let (mut lat_min, mut lat_max) = (-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
    if let Some((lp, _)) = loops.first() {
        let avg_z: f64 =
            lp.iter().map(|&p| (p - center).dot(z)).sum::<f64>() / lp.len().max(1) as f64;
        if avg_z.abs() < 1e-4 * radius {
            let mut sweep = 0.0;
            for w in lp.windows(2) {
                sweep += (w[0] - center).cross(w[1] - center).dot(z);
            }
            if (sweep >= 0.0) == band.sr.same_sense {
                lat_min = 0.0;
            } else {
                lat_max = 0.0;
            }
        }
    }
    let u_segs = 24usize;
    let v_segs = 8usize;
    let mut rings = Vec::with_capacity(v_segs + 1);
    for j in 0..=v_segs {
        let phi = lat_min + (lat_max - lat_min) * (j as f64 / v_segs as f64);
        let (sp, cp) = phi.sin_cos();
        let mut ring = Vec::with_capacity(u_segs);
        for i in 0..u_segs {
            let theta = std::f64::consts::TAU * (i as f64 / u_segs as f64);
            let (st, ct) = theta.sin_cos();
            let p = center + (x * (cp * ct) + y * (cp * st) + z * sp) * radius;
            ring.push(mesh.add_vert(p));
        }
        rings.push(ring);
    }
    for j in 0..v_segs {
        for i in 0..u_segs {
            let ni = (i + 1) % u_segs;
            band.face(
                mesh,
                &[rings[j][i], rings[j][ni], rings[j + 1][ni], rings[j + 1][i]],
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "analytic STEP face tessellator takes surface frame, bounds, and target mesh metadata"
)]
fn tessellate_torus_face(
    mesh: &mut PolyMesh,
    center: Vec3,
    axis: Vec3,
    ref_dir: Vec3,
    major_r: f64,
    minor_r: f64,
    same_sense: bool,
    loops: &[(Vec<Vec3>, bool)],
    sr: SurfaceRef,
    mat_id: u16,
    op_id: u32,
) {
    let z = axis.normalized();
    let x = (ref_dir - z * ref_dir.dot(z)).normalized();
    let y = z.cross(x).normalized();
    // A torus can be split around either circle. Wrapping every patch
    // all the way around the tube duplicates the inner and outer halves.
    let mut u_angles = Vec::new();
    let mut v_angles = Vec::new();
    for &p in loops.iter().flat_map(|(l, _)| l) {
        let d = p - center;
        let (dx, dy) = (d.dot(x), d.dot(y));
        u_angles.push(dy.atan2(dx));
        v_angles.push(d.dot(z).atan2(dx.hypot(dy) - major_r));
    }
    let (u_start, u_sweep, u_full) = angular_span(&u_angles);
    let (v_start, v_sweep, v_full) = angular_span(&v_angles);
    let u_segs = ((u_sweep / std::f64::consts::TAU * 24.0).round() as usize).clamp(4, 32);
    let v_segs = ((v_sweep / std::f64::consts::TAU * 16.0).round() as usize).clamp(4, 32);
    let u_cnt = if u_full { u_segs } else { u_segs + 1 };
    let v_cnt = if v_full { v_segs } else { v_segs + 1 };
    let mut rings = Vec::with_capacity(u_cnt);
    for i in 0..u_cnt {
        let u = u_start + u_sweep * (i as f64 / u_segs as f64);
        let (su, cu) = u.sin_cos();
        let rad = x * cu + y * su;
        let rc = center + rad * major_r;
        let mut ring = Vec::with_capacity(v_cnt);
        for j in 0..v_cnt {
            let v = v_start + v_sweep * (j as f64 / v_segs as f64);
            let (sv, cv) = v.sin_cos();
            ring.push(mesh.add_vert(rc + rad * (minor_r * cv) + z * (minor_r * sv)));
        }
        rings.push(ring);
    }
    for i in 0..u_segs {
        let ni = if u_full { (i + 1) % u_segs } else { i + 1 };
        for j in 0..v_segs {
            let nj = if v_full { (j + 1) % v_segs } else { j + 1 };
            let quad = if same_sense {
                SmallVec::from_slice(&[rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]])
            } else {
                SmallVec::from_slice(&[rings[i][j], rings[i][nj], rings[ni][nj], rings[ni][j]])
            };
            let fi = mesh.add_face(quad, op_id, Some("step_torus"));
            mesh.faces[fi].surface = Some(sr);
            mesh.faces[fi].mat_id = mat_id;
        }
    }
}

fn angular_span(angles: &[f64]) -> (f64, f64, bool) {
    if angles.len() < 2 {
        return (0.0, std::f64::consts::TAU, true);
    }
    let mut sorted = angles.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mut max_gap = 0.0;
    let mut max_i = 0usize;
    for i in 0..sorted.len() {
        let gap = if i + 1 < sorted.len() {
            sorted[i + 1] - sorted[i]
        } else {
            std::f64::consts::TAU + sorted[0] - sorted[i]
        };
        if gap > max_gap {
            max_gap = gap;
            max_i = i;
        }
    }
    if max_gap < 0.7 {
        (0.0, std::f64::consts::TAU, true)
    } else {
        let start = sorted[(max_i + 1) % sorted.len()];
        let sweep = (std::f64::consts::TAU - max_gap).max(0.05);
        (start, sweep, false)
    }
}

fn signed_area_2d(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len();
    let mut a = 0.0;
    for i in 0..n {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % n];
        a += x0 * y1 - x1 * y0;
    }
    0.5 * a
}

fn cross2d(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn ear_clip_simple(poly: &[(f64, f64)], vids: &[usize]) -> Vec<[usize; 3]> {
    let mut rem: Vec<usize> = (0..poly.len()).collect();
    let mut tris = Vec::with_capacity(poly.len().saturating_sub(2));
    let mut guard = poly.len() * poly.len() + 16;
    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut clipped = false;
        for i in 0..m {
            let ip = rem[(i + m - 1) % m];
            let ic = rem[i];
            let inx = rem[(i + 1) % m];
            let (a, b, c) = (poly[ip], poly[ic], poly[inx]);
            if cross2d(a, b, c) <= 1e-11 {
                continue;
            }
            let any_in = rem.iter().any(|&k| {
                if k == ip || k == ic || k == inx {
                    return false;
                }
                let p = poly[k];
                if (p.0 - a.0).abs() < 1e-9 && (p.1 - a.1).abs() < 1e-9
                    || (p.0 - b.0).abs() < 1e-9 && (p.1 - b.1).abs() < 1e-9
                    || (p.0 - c.0).abs() < 1e-9 && (p.1 - c.1).abs() < 1e-9
                {
                    return false;
                }
                cross2d(a, b, p) >= -1e-10
                    && cross2d(b, c, p) >= -1e-10
                    && cross2d(c, a, p) >= -1e-10
            });
            if !any_in {
                if vids[ip] != vids[ic] && vids[ic] != vids[inx] && vids[inx] != vids[ip] {
                    tris.push([vids[ip], vids[ic], vids[inx]]);
                }
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            let best_i = (0..m)
                .max_by(|&i, &j| {
                    let ai = cross2d(
                        poly[rem[(i + m - 1) % m]],
                        poly[rem[i]],
                        poly[rem[(i + 1) % m]],
                    );
                    let aj = cross2d(
                        poly[rem[(j + m - 1) % m]],
                        poly[rem[j]],
                        poly[rem[(j + 1) % m]],
                    );
                    ai.total_cmp(&aj)
                })
                .unwrap_or(0);
            let (ip, ic, inx) = (
                rem[(best_i + m - 1) % m],
                rem[best_i],
                rem[(best_i + 1) % m],
            );
            if vids[ip] != vids[ic] && vids[ic] != vids[inx] && vids[inx] != vids[ip] {
                tris.push([vids[ip], vids[ic], vids[inx]]);
            }
            rem.remove(best_i);
        }
    }
    if rem.len() == 3 {
        let (a, b, c) = (vids[rem[0]], vids[rem[1]], vids[rem[2]]);
        if a != b && b != c && c != a {
            tris.push([a, b, c]);
        }
    }
    tris
}

fn strip_step_comments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    while i < bytes.len() {
        if !in_str && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        if ch == '\'' {
            in_str = !in_str;
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn split_step_statements(data: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut in_str = false;
    for (i, ch) in data.char_indices() {
        if ch == '\'' {
            in_str = !in_str;
        } else if ch == ';' && !in_str {
            out.push(&data[start..i]);
            start = i + 1;
        }
    }
    out
}

fn split_top_level(args: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut start = 0;
    for (i, ch) in args.char_indices() {
        if ch == '\'' {
            in_str = !in_str;
        } else if !in_str {
            match ch {
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    out.push(args[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            }
        }
    }
    if start <= args.len() {
        let tail = args[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

fn extract_header_schema(s: &str) -> Option<String> {
    let idx = s.find("FILE_SCHEMA")?;
    let rest = &s[idx..];
    let q1 = rest.find('\'')?;
    let after = &rest[q1 + 1..];
    let q2 = after.find('\'')?;
    Some(after[..q2].to_string())
}

fn detect_step_unit(entities: &BTreeMap<usize, RawEntity>) -> Unit {
    for ent in entities.values() {
        let upper = ent.args.to_ascii_uppercase();
        if upper.contains("CONVERSION_BASED_UNIT") && upper.contains("'INCH'") {
            return Unit::Inch;
        }
        if upper.contains("CONVERSION_BASED_UNIT") && upper.contains("'FOOT'") {
            return Unit::Foot;
        }
        if upper.contains("LENGTH_UNIT") && upper.contains("SI_UNIT") {
            if upper.contains(".MILLI.") {
                return Unit::Millimeter;
            }
            if upper.contains(".CENTI.") {
                return Unit::Centimeter;
            }
            if upper.contains(".MICRO.") {
                return Unit::Micrometer;
            }
            return Unit::Meter;
        }
    }
    Unit::Meter
}

fn unquote_step(s: &str) -> String {
    let t = s.trim();
    t.strip_prefix('\'')
        .and_then(|x| x.strip_suffix('\''))
        .unwrap_or(t)
        .replace("''", "'")
}

fn parse_ref(s: &str) -> Option<usize> {
    s.trim().strip_prefix('#')?.parse::<usize>().ok()
}

fn parse_bool(s: &str) -> Option<bool> {
    match s.trim().to_ascii_uppercase().as_str() {
        ".T." => Some(true),
        ".F." => Some(false),
        _ => None,
    }
}

fn parse_ref_list(s: &str) -> Vec<usize> {
    let inner = s
        .trim()
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(s);
    inner.split(',').filter_map(parse_ref).collect()
}

fn parse_nested_ref_lists(s: &str) -> Vec<Vec<usize>> {
    let inner = s
        .trim()
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(s);
    split_top_level(inner)
        .into_iter()
        .map(parse_ref_list)
        .collect()
}

fn parse_f64_list(s: &str) -> Vec<f64> {
    let inner = s
        .trim()
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(s);
    inner
        .split(',')
        .filter_map(|x| x.trim().parse::<f64>().ok())
        .collect()
}

fn parse_usize_list(s: &str) -> Vec<usize> {
    let inner = s
        .trim()
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(s);
    inner
        .split(',')
        .filter_map(|x| x.trim().parse::<usize>().ok())
        .collect()
}

fn extract_all_refs(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'#' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end > start {
                if let Ok(id) = s[start..end].parse::<usize>() {
                    out.push(id);
                }
            }
            i = end;
        } else {
            i += 1;
        }
    }
    out
}
