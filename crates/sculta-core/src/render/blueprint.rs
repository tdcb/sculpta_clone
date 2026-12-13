//! SVG technical blueprint: orthographic panels plus a hidden-line-removed isometric panel.

use super::{hlr, project_view_bounds, OrthoCam};
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Render a crisp vector 1200x900 orthographic + isometric SVG technical blueprint into a String
/// (using metres for dimension labels).
pub fn render_blueprint_svg_string(mesh: &PolyMesh, title: &str) -> Result<String, String> {
    render_blueprint_svg_string_with_unit(mesh, title, crate::units::Unit::Meter)
}

/// Render a crisp vector 1200x900 orthographic + isometric SVG technical blueprint into a String,
/// labeling dimensions and volume with `unit`.
pub fn render_blueprint_svg_string_with_unit(
    mesh: &PolyMesh,
    title: &str,
    unit: crate::units::Unit,
) -> Result<String, String> {
    let unit_sym = unit.symbol();
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot draw blueprint of empty mesh".into());
    }
    let inv = crate::invariants::MeshInvariants::compute(mesh);
    let bb = mesh.aabb();
    let sz = bb.size();

    // Collect crisp feature edges in deterministic lexicographic order (dihedral > 22 deg or boundary)
    let face_normals: Vec<Vec3> = (0..mesh.faces.len()).map(|fi| mesh.face_normal(fi)).collect();
    let mut edge_runs: Vec<(u64, u32)> = Vec::with_capacity(mesh.faces.len() * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                edge_runs.push(((lo << 32) | hi, fi as u32));
            }
        }
    }
    edge_runs.sort_unstable_by_key(|&(k, _)| k);
    let cos_thresh = 22.0f64.to_radians().cos();
    let mut feature_edges: Vec<(Vec3, Vec3)> = Vec::new();
    // Smooth manifold edges with their two face normals: drawn per view where they form the
    // outline (one face toward the viewer, one away), so spheres and cylinder sides show (#188).
    let mut smooth_edges: Vec<(Vec3, Vec3, Vec3, Vec3)> = Vec::new();
    let mut ei = 0usize;
    while ei < edge_runs.len() {
        let key = edge_runs[ei].0;
        let mut ej = ei + 1;
        while ej < edge_runs.len() && edge_runs[ej].0 == key {
            ej += 1;
        }
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        if ej - ei != 2 || face_normals[edge_runs[ei].1 as usize].dot(face_normals[edge_runs[ei + 1].1 as usize]) < cos_thresh {
            feature_edges.push((mesh.verts[u], mesh.verts[v]));
        } else {
            smooth_edges.push((
                mesh.verts[u],
                mesh.verts[v],
                face_normals[edge_runs[ei].1 as usize],
                face_normals[edge_runs[ei + 1].1 as usize],
            ));
        }
        ei = ej;
    }

    let w = 1200.0f64;
    let h = 900.0f64;
    let mut svg = String::with_capacity(feature_edges.len() * 140 + 4096);
    svg.push_str(&format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="1200" height="900">
<rect width="{w}" height="{h}" fill="#f8fafc"/>
<rect x="20" y="20" width="1160" height="860" fill="none" stroke="#1e293b" stroke-width="2"/>
<line x1="600" y1="20" x2="600" y2="880" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<line x1="20" y1="450" x2="1180" y2="450" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<defs><marker id="arr" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/></marker></defs>
"##
    ));

    type BlueprintView<'a> = (&'a str, OrthoCam, (f64, f64, f64, f64), Option<(f64, f64)>);
    let views: [BlueprintView<'_>; 4] = [
        ("FRONT (X-Z)", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), (20.0, 20.0, 580.0, 430.0), Some((sz.x, sz.z))),
        ("RIGHT (Y-Z)", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), (600.0, 20.0, 580.0, 430.0), Some((sz.y, sz.z))),
        ("TOP (X-Y)", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), (20.0, 450.0, 580.0, 430.0), Some((sz.x, sz.y))),
        ("ISOMETRIC 3/4", OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z), (600.0, 450.0, 580.0, 340.0), None),
    ];

    for (label, cam, (vx, vy, vw, vh), dims) in &views {
        let (u_min, u_max, v_min, v_max, _, _) = project_view_bounds(&mesh.verts, cam);
        let u_mid = 0.5 * (u_min + u_max);
        let v_mid = 0.5 * (v_min + v_max);
        let u_span = (u_max - u_min).max(1e-4);
        let v_span = (v_max - v_min).max(1e-4);
        let avail_w = if dims.is_some() { vw - 120.0 } else { vw - 50.0 };
        let avail_h = if dims.is_some() { vh - 105.0 } else { vh - 60.0 };
        let scale = (avail_w.max(40.0) / u_span).min(avail_h.max(40.0) / v_span);
        let cx = vx + if dims.is_some() { 0.46 * vw } else { 0.5 * vw };
        let cy = vy + if dims.is_some() { 0.48 * vh } else { 0.52 * vh };

        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-family="ui-monospace, Menlo, monospace" font-size="13" font-weight="700" fill="#475569">{label}</text>"##,
            vx + 16.0,
            vy + 26.0
        ));
        svg.push('\n');

        // Dimensions span the whole projected model, not only the lines drawn (#188).
        let min_x = cx + (u_min - u_mid) * scale;
        let max_x = cx + (u_max - u_mid) * scale;
        let min_y = cy - (v_max - v_mid) * scale;
        let max_y = cy - (v_min - v_mid) * scale;

        let silhouette = smooth_edges.iter().filter_map(|&(a, b, n1, n2)| {
            let (s1, s2) = (n1.dot(cam.fwd), n2.dot(cam.fwd));
            ((s1 > 1e-9 && s2 <= 1e-9) || (s2 > 1e-9 && s1 <= 1e-9) || (s1 < -1e-9 && s2 >= -1e-9) || (s2 < -1e-9 && s1 >= -1e-9))
                .then_some((a, b))
        });
        let view_edges: Vec<(Vec3, Vec3)> = feature_edges.iter().copied().chain(silhouette).collect();
        // The isometric panel hides edges behind the solid; orthographic panels stay wireframe.
        let view_edges = if dims.is_none() { hlr::visible_segments(mesh, cam, &view_edges) } else { view_edges };

        svg.push_str(r##"<g stroke="#0f172a" stroke-width="1.35" stroke-linecap="round">"##);
        for &(a, b) in &view_edges {
            let x0 = cx + (a.dot(cam.right) - u_mid) * scale;
            let y0 = cy - (a.dot(cam.up) - v_mid) * scale;
            let x1 = cx + (b.dot(cam.right) - u_mid) * scale;
            let y1 = cy - (b.dot(cam.up) - v_mid) * scale;
            if (x1 - x0).hypot(y1 - y0) > 0.3 {
                svg.push_str(&format!(
                    r#"<line x1="{x0:.2}" y1="{y0:.2}" x2="{x1:.2}" y2="{y1:.2}"/>"#
                ));
            }
        }
        svg.push_str("</g>\n");

        // Automatic engineering dimension callouts on orthographic views
        if let Some((dim_h, dim_v)) = dims {
            if min_x.is_finite() {
                let dy = max_y + 24.0;
                svg.push_str(&format!(
                    r##"<g stroke="#2563eb" stroke-width="1.1" fill="#2563eb" font-family="ui-monospace, Menlo, monospace" font-size="12">
<line x1="{min_x:.1}" y1="{max_y:.1}" x2="{min_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{max_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{min_x:.1}" y1="{dy:.1}" x2="{max_x:.1}" y2="{dy:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" text-anchor="middle" stroke="none">{dim_h:.3} {unit_sym}</text>
"##,
                    dy + 5.0, dy + 5.0, 0.5 * (min_x + max_x), dy + 16.0
                ));
                let dx = max_x + 24.0;
                svg.push_str(&format!(
                    r##"<line x1="{max_x:.1}" y1="{min_y:.1}" x2="{:.1}" y2="{min_y:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{:.1}" y2="{max_y:.1}" stroke-opacity="0.45"/>
<line x1="{dx:.1}" y1="{min_y:.1}" x2="{dx:.1}" y2="{max_y:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" stroke="none">{dim_v:.3} {unit_sym}</text>
</g>
"##,
                    dx + 5.0, dx + 5.0, dx + 8.0, 0.5 * (min_y + max_y) + 4.0
                ));
            }
        }
    }

    // ISO Engineering Title Block
    let wt_str = if inv.watertight && inv.non_manifold_edges == 0 { "WATERTIGHT (NM=0)" } else { "NON-MANIFOLD" };
    let esc_title = title.replace('&', "&amp;").replace('<', "&lt;");
    let version = env!("CARGO_PKG_VERSION");
    svg.push_str(&format!(
        r##"<g font-family="ui-monospace, Menlo, monospace">
<rect x="615" y="795" width="555" height="75" fill="#ffffff" stroke="#1e293b" stroke-width="1.5"/>
<line x1="615" y1="825" x2="1170" y2="825" stroke="#1e293b" stroke-width="1"/>
<line x1="900" y1="825" x2="900" y2="870" stroke="#1e293b" stroke-width="1"/>
<text x="628" y="815" font-size="14" font-weight="700" fill="#0f172a">PART: {esc_title}</text>
<text x="1158" y="815" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">SCULTA v{version} CAD</text>
<text x="628" y="844" font-size="11" fill="#334155">SIZE: {:.3} x {:.3} x {:.3} {unit_sym}</text>
<text x="628" y="861" font-size="11" fill="#334155">VOL:  {:.4} {unit_sym}^3  |  GENUS: {}</text>
<text x="912" y="844" font-size="11" fill="#334155">MESH: V={} F={}</text>
<text x="912" y="861" font-size="11" font-weight="700" fill="#059669">{wt_str}</text>
</g>
</svg>
"##,
        sz.x, sz.y, sz.z, inv.volume, inv.genus, inv.verts, inv.faces
    ));
    Ok(svg)
}

/// Export a crisp vector 1200x900 orthographic + isometric SVG technical blueprint to disk (in metres).
pub fn write_blueprint_svg(mesh: &PolyMesh, title: &str, path: &Path) -> Result<(), String> {
    write_blueprint_svg_with_unit(mesh, title, path, crate::units::Unit::Meter)
}

/// Export a crisp vector 1200x900 orthographic + isometric SVG technical blueprint to disk,
/// labeling dimensions and volume with `unit`.
pub fn write_blueprint_svg_with_unit(
    mesh: &PolyMesh,
    title: &str,
    path: &Path,
    unit: crate::units::Unit,
) -> Result<(), String> {
    let svg = render_blueprint_svg_string_with_unit(mesh, title, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut bw = BufWriter::new(f);
    bw.write_all(svg.as_bytes()).map_err(|e| e.to_string())?;
    bw.flush().map_err(|e| e.to_string())
}
