//! The blueprint ISOMETRIC 3/4 panel hides edges behind the solid (hidden-line removal).
//! Visibility is checked against an independent ray-casting oracle.
use sculta_core::curves::make_extrude_2d_with_holes;
use sculta_core::math::Vec3;
use sculta_core::mesh::PolyMesh;
use sculta_core::primitives::{make_box, make_cylinder, make_sphere};
use sculta_core::render::render_blueprint_svg_string;
use std::collections::HashMap;

type Seg = ((f64, f64), (f64, f64));

fn attr(tag: &str, name: &str) -> f64 {
    let key = format!(" {name}=\"");
    let rest = tag.split(&key).nth(1).unwrap_or_else(|| panic!("missing {name} in {tag}"));
    rest.split('"').next().unwrap_or("").parse().unwrap_or_else(|_| panic!("bad {name} in {tag}"))
}

/// `<line>` elements of the ISOMETRIC 3/4 panel (the fourth geometry group), checked to lie in
/// the panel rectangle x 600..1180, y 450..790.
fn iso_lines(svg: &str) -> Vec<Seg> {
    let group = svg.split(r##"<g stroke="#0f172a""##).nth(4).expect("four geometry groups");
    let group = group.split("</g>").next().unwrap_or("");
    let lines: Vec<Seg> = group
        .split("<line")
        .skip(1)
        .map(|t| ((attr(t, "x1"), attr(t, "y1")), (attr(t, "x2"), attr(t, "y2"))))
        .collect();
    for &(a, b) in &lines {
        for (x, y) in [a, b] {
            assert!((600.0..=1180.0).contains(&x) && (450.0..=790.0).contains(&y), "outside ISO panel: {x},{y}");
        }
    }
    lines
}

struct Cam {
    right: Vec3,
    up: Vec3,
    fwd: Vec3,
}

fn iso_cam() -> Cam {
    let fwd = Vec3::new(-1.0, 1.0, -0.78).normalized();
    let right = fwd.cross(Vec3::Z).normalized();
    Cam { right, up: right.cross(fwd).normalized(), fwd }
}

/// Maps a world point to ISO panel pixels, mirroring the blueprint layout (580x340 panel at 600,450).
fn pixel_map(mesh: &PolyMesh, cam: &Cam) -> impl Fn(Vec3) -> (f64, f64) {
    let (mut u0, mut u1, mut v0, mut v1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for p in &mesh.verts {
        let (u, v) = (p.dot(cam.right), p.dot(cam.up));
        (u0, u1, v0, v1) = (u0.min(u), u1.max(u), v0.min(v), v1.max(v));
    }
    let (um, vm) = (0.5 * (u0 + u1), 0.5 * (v0 + v1));
    let scale = (530.0 / (u1 - u0).max(1e-4)).min(280.0 / (v1 - v0).max(1e-4));
    let (cx, cy) = (600.0 + 0.5 * 580.0, 450.0 + 0.52 * 340.0);
    let (right, up) = (cam.right, cam.up);
    move |p: Vec3| (cx + (p.dot(right) - um) * scale, cy - (p.dot(up) - vm) * scale)
}

/// Edges drawn in the SVG: feature edges plus smooth manifold silhouette edges for `cam`.
fn blueprint_edges(mesh: &PolyMesh, cam: &Cam) -> Vec<(Vec3, Vec3)> {
    let mut runs: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for i in 0..f.verts.len() {
            let (a, b) = (f.verts[i], f.verts[(i + 1) % f.verts.len()]);
            if a != b {
                runs.entry((a.min(b), a.max(b))).or_default().push(fi);
            }
        }
    }
    let cos = 22.0f64.to_radians().cos();
    let mut keys: Vec<_> = runs.keys().copied().collect();
    keys.sort_unstable();
    keys.into_iter()
        .filter(|k| {
            let fs = &runs[k];
            if fs.len() != 2 {
                return true;
            }
            let (n1, n2) = (mesh.face_normal(fs[0]), mesh.face_normal(fs[1]));
            if n1.dot(n2) < cos {
                return true;
            }
            let (s1, s2) = (n1.dot(cam.fwd), n2.dot(cam.fwd));
            (s1 > 1e-9 && s2 <= 1e-9) || (s2 > 1e-9 && s1 <= 1e-9) || (s1 < -1e-9 && s2 >= -1e-9) || (s2 < -1e-9 && s1 >= -1e-9)
        })
        .map(|(a, b)| (mesh.verts[a], mesh.verts[b]))
        .collect()
}

/// True when a mesh triangle lies strictly between `p` and the camera (Moller-Trumbore).
fn occluded(mesh: &PolyMesh, cam: &Cam, p: Vec3, eps: f64) -> bool {
    let dir = -cam.fwd;
    (0..mesh.faces.len()).flat_map(|fi| mesh.triangulate_face(fi)).any(|[a, b, c]| {
        let (v0, e1, e2) = (mesh.verts[a], mesh.verts[b] - mesh.verts[a], mesh.verts[c] - mesh.verts[a]);
        let pv = dir.cross(e2);
        let det = e1.dot(pv);
        if det.abs() < 1e-12 {
            return false;
        }
        let tv = p - v0;
        let u = tv.dot(pv) / det;
        let qv = tv.cross(e1);
        let v = dir.dot(qv) / det;
        let t = e2.dot(qv) / det;
        u >= -1e-9 && v >= -1e-9 && u + v <= 1.0 + 1e-9 && t > eps
    })
}

fn seg_dist(p: (f64, f64), (a, b): Seg) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 { (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
    (p.0 - (a.0 + t * dx)).hypot(p.1 - (a.1 + t * dy))
}

/// Every visible edge sample lies on a drawn line; every hidden sample is not drawn, unless a
/// visible sample projects to the same place.
fn assert_matches_ray_oracle(mesh: &PolyMesh, label: &str) {
    assert_matches_ray_oracle_opts(mesh, label, true);
}

fn assert_matches_ray_oracle_opts(mesh: &PolyMesh, label: &str, expect_hidden: bool) {
    let svg = render_blueprint_svg_string(mesh, label).unwrap_or_else(|e| panic!("{label}: {e}"));
    let lines = iso_lines(&svg);
    let (cam, map) = (iso_cam(), pixel_map(mesh, &iso_cam()));
    let bb = mesh.aabb().size();
    let eps = 1e-5 * bb.x.max(bb.y).max(bb.z);
    let (mut visible, mut hidden) = (Vec::new(), Vec::new());
    for (a, b) in blueprint_edges(mesh, &cam) {
        for k in 0..48 {
            let p = a.lerp(b, (k as f64 + 0.5) / 48.0);
            if occluded(mesh, &cam, p, eps) { hidden.push(map(p)) } else { visible.push(map(p)) }
        }
    }
    let near = |p: (f64, f64), tol: f64, set: &[Seg]| set.iter().any(|&s| seg_dist(p, s) <= tol);
    for &p in &visible {
        assert!(near(p, 0.75, &lines), "{label}: visible sample {p:?} not drawn");
    }
    let vis_pts: Vec<Seg> = visible.iter().map(|&p| (p, p)).collect();
    for &p in &hidden {
        assert!(!near(p, 0.25, &lines) || near(p, 1.5, &vis_pts), "{label}: hidden sample {p:?} drawn");
    }
    if expect_hidden {
        assert!(!hidden.is_empty(), "{label}: oracle found nothing hidden");
    }
}

#[test]
fn unit_box_iso_draws_nine_front_facing_edges() {
    let mesh = make_box(1.0, 1.0, 1.0, 0);
    let lines = iso_lines(&render_blueprint_svg_string(&mesh, "box").unwrap());
    assert_eq!(lines.len(), 9, "{lines:?}");
    // Three edges meet at the nearest corner and three at the farthest; only the nearest is drawn.
    let (cam, map) = (iso_cam(), pixel_map(&mesh, &iso_cam()));
    let ends = |p: (f64, f64)| lines.iter().flat_map(|&(a, b)| [a, b]).filter(|q| (q.0 - p.0).hypot(q.1 - p.1) < 0.05).count();
    let depth = |p: &&Vec3| p.dot(cam.fwd);
    let near = mesh.verts.iter().min_by(|a, b| depth(a).total_cmp(&depth(b))).copied().unwrap();
    let far = mesh.verts.iter().max_by(|a, b| depth(a).total_cmp(&depth(b))).copied().unwrap();
    assert_eq!(ends(map(near)), 3, "{lines:?}");
    assert_eq!(ends(map(far)), 0, "hidden back corner must not be drawn: {lines:?}");
    assert_matches_ray_oracle(&mesh, "box");
}

#[test]
fn box_inside_box_is_fully_hidden_and_offset_box_is_clipped() {
    let big = make_box(2.0, 2.0, 2.0, 0);
    let alone = iso_lines(&render_blueprint_svg_string(&big, "a").unwrap());
    let mut nested = big.clone();
    nested.append_mesh(&make_box(0.5, 0.5, 0.5, 1));
    assert_eq!(iso_lines(&render_blueprint_svg_string(&nested, "a").unwrap()), alone);

    // Rear box pokes out past the silhouette: its far part shows, the part behind the front box does not.
    let mut rear = make_box(1.0, 1.0, 1.0, 1);
    for p in &mut rear.verts {
        *p += Vec3::new(-1.2, 1.2, 0.3);
    }
    let mut two = big;
    two.append_mesh(&rear);
    let lines = iso_lines(&render_blueprint_svg_string(&two, "b").unwrap());
    assert!(lines.len() > 9, "rear box contributes visible pieces: {}", lines.len());
    assert_matches_ray_oracle(&two, "two boxes");
}

#[test]
fn holed_plate_hides_far_wall_lines_but_keeps_through_hole_rims() {
    let outer = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)];
    let hole = vec![(-0.8, -0.8), (-0.8, 0.8), (0.8, 0.8), (0.8, -0.8)];
    let plate = make_extrude_2d_with_holes(&outer, &[hole], 0.0, 1.0, 1).unwrap();
    assert_matches_ray_oracle(&plate, "holed plate");
    let map = pixel_map(&plate, &iso_cam());
    let lines = iso_lines(&render_blueprint_svg_string(&plate, "p").unwrap());
    // Full top rim of the hole stays drawn.
    for (a, b) in [((-0.8, -0.8), (-0.8, 0.8)), ((-0.8, 0.8), (0.8, 0.8)), ((0.8, 0.8), (0.8, -0.8)), ((0.8, -0.8), (-0.8, -0.8))] {
        let (pa, pb) = (map(Vec3::new(a.0, a.1, 1.0)), map(Vec3::new(b.0, b.1, 1.0)));
        for k in 0..=8 {
            let t = k as f64 / 8.0;
            let p = (pa.0 + (pb.0 - pa.0) * t, pa.1 + (pb.1 - pa.1) * t);
            assert!(lines.iter().any(|&s| seg_dist(p, s) < 0.75), "top rim point {p:?} missing");
        }
    }
    // The +x bottom rim edge of the hole sits behind the front wall: no line reaches its midpoint.
    let hidden = map(Vec3::new(0.8, 0.0, 0.0));
    assert!(!lines.iter().any(|&s| seg_dist(hidden, s) < 1.0), "hidden bottom rim drawn at {hidden:?}");
}

#[test]
fn sphere_and_cylinder_iso_keep_visible_silhouettes_and_hide_back_edges() {
    let sphere = make_sphere(1.0, 32, 16, 1);
    let sphere_svg = render_blueprint_svg_string(&sphere, "s").unwrap();
    assert!(iso_lines(&sphere_svg).len() >= 16);
    assert_matches_ray_oracle_opts(&sphere, "sphere", false);

    let cyl = make_cylinder(0.5, 2.0, 32, 1);
    assert_matches_ray_oracle(&cyl, "cylinder");
}

fn add_open_tri(mesh: &mut PolyMesh, pts: [Vec3; 3]) {
    let base = [mesh.add_vert(pts[0]), mesh.add_vert(pts[1]), mesh.add_vert(pts[2])];
    mesh.add_face(base.as_slice(), 0, None);
}

#[test]
fn deep_depth_span_still_occludes_and_keeps_short_visible_segments() {
    let cam = iso_cam();
    let p_uv = |u: f64, v: f64, d: f64| cam.right * u + cam.up * v + cam.fwd * d;

    // Stacked open triangles with projected det ~ 20 front / 1 rear separated by 200,000 depth units:
    // rear triangle stays fully behind the front one and must not leak through.
    let mut stacked = PolyMesh::new();
    add_open_tri(&mut stacked, [p_uv(-2.0, -2.0, 0.0), p_uv(3.0, -2.0, 0.0), p_uv(-2.0, 3.0, 0.0)]);
    add_open_tri(&mut stacked, [p_uv(-0.5, -0.5, 200_000.0), p_uv(0.5, -0.5, 200_000.0), p_uv(-0.5, 0.5, 200_000.0)]);
    assert_eq!(iso_lines(&render_blueprint_svg_string(&stacked, "deep").unwrap()).len(), 3);

    // Front triangle width ~ 1.0, depth span 2,000, rear edge protrudes 0.1 beyond front edge:
    // the protruding 0.1 visible segment must still render cleanly.
    let mut protrude = PolyMesh::new();
    add_open_tri(&mut protrude, [p_uv(-0.5, -0.5, 0.0), p_uv(0.5, -0.5, 0.0), p_uv(-0.5, 0.5, 0.0)]);
    let edge_y = -0.25;
    let vis_a = p_uv(-0.6, edge_y, 2_000.0);
    let vis_b = p_uv(0.15, edge_y, 2_000.0);
    add_open_tri(&mut protrude, [vis_a, vis_b, p_uv(0.15, -0.05, 2_000.0)]);
    let lines = iso_lines(&render_blueprint_svg_string(&protrude, "short").unwrap());
    let map = pixel_map(&protrude, &cam);
    let mid_vis = map(p_uv(-0.55, edge_y, 2_000.0));
    assert!(lines.iter().any(|&s| seg_dist(mid_vis, s) < 0.75), "protruding visible sub-segment dropped: {lines:?}");
    let mid_hid = map(p_uv(-0.2, edge_y, 2_000.0));
    assert!(!lines.iter().any(|&s| seg_dist(mid_hid, s) < 0.5), "hidden portion still drawn: {lines:?}");
}

#[test]
fn edge_crossing_triangle_plane_splits_at_intersection() {
    let cam = iso_cam();
    let p_uv = |u: f64, v: f64, d: f64| cam.right * u + cam.up * v + cam.fwd * d;
    let mut m = PolyMesh::new();
    add_open_tri(&mut m, [p_uv(-2.0, -2.0, 0.0), p_uv(3.0, -2.0, 0.0), p_uv(-2.0, 3.0, 0.0)]);
    // This triangle passes diagonally through the first triangle's plane along u=0 (d = -v):
    // v > 0 has d < 0 (front, visible), v < 0 has d > 0 (behind, hidden).
    add_open_tri(&mut m, [p_uv(0.0, 0.8, -0.8), p_uv(0.0, -0.8, 0.8), p_uv(1.2, 0.0, -0.8)]);

    let lines = iso_lines(&render_blueprint_svg_string(&m, "cross").unwrap());
    let map = pixel_map(&m, &cam);
    let front_mid = map(p_uv(0.0, 0.4, -0.4));
    let back_mid = map(p_uv(0.0, -0.4, 0.4));
    assert!(lines.iter().any(|&s| seg_dist(front_mid, s) < 0.75), "in-front half missing: {lines:?}");
    assert!(!lines.iter().any(|&s| seg_dist(back_mid, s) < 0.5), "behind-plane half leaked: {lines:?}");
}

#[test]
fn iso_hlr_is_deterministic() {
    let mut m = make_box(2.0, 1.0, 1.0, 0);
    m.append_mesh(&make_sphere(0.7, 24, 12, 1));
    let first = render_blueprint_svg_string(&m, "d").unwrap();
    for _ in 0..3 {
        assert_eq!(render_blueprint_svg_string(&m, "d").unwrap(), first);
    }
}
