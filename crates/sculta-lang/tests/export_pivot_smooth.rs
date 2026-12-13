//! Production GLB export: node pivots (`pivot(...)`) and the scene auto-smooth default (`smooth(35)`).
use sculta_core::export_opts::ExportSettings;
use sculta_core::{Pivot, Scene};
use sculta_lang::{eval_script, Dialect};
use serde_json::Value;

fn glb_json(glb: &[u8]) -> Value {
    let len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    serde_json::from_slice(&glb[20..20 + len]).expect("test setup")
}

fn run(src: &str) -> Scene {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src).expect("script evaluates");
    s
}

fn node<'a>(json: &'a Value, name: &str) -> &'a Value {
    json["nodes"].as_array().expect("test setup").iter().find(|n| n["name"] == name).expect("node exists")
}

fn translation(n: &Value) -> [f64; 3] {
    match n.get("translation") {
        Some(t) => [t[0].as_f64().expect("test setup"), t[1].as_f64().expect("test setup"), t[2].as_f64().expect("test setup")],
        None => [0.0; 3],
    }
}

/// Local (node-space) POSITION bounds of a node's first primitive, glTF Y-up metres.
fn local_bounds(json: &Value, n: &Value) -> ([f64; 3], [f64; 3]) {
    let mesh = &json["meshes"][n["mesh"].as_u64().expect("test setup") as usize];
    let acc = &json["accessors"][mesh["primitives"][0]["attributes"]["POSITION"].as_u64().expect("test setup") as usize];
    let v = |k: &str, i: usize| acc[k][i].as_f64().expect("test setup");
    ([v("min", 0), v("min", 1), v("min", 2)], [v("max", 0), v("max", 1), v("max", 2)])
}

fn vertex_count(json: &Value, n: &Value) -> u64 {
    let mesh = &json["meshes"][n["mesh"].as_u64().expect("test setup") as usize];
    mesh["primitives"]
        .as_array()
        .expect("test setup")
        .iter()
        .map(|p| json["accessors"][p["attributes"]["POSITION"].as_u64().expect("test setup") as usize]["count"].as_u64().expect("test setup"))
        .sum()
}

fn close(a: [f64; 3], b: [f64; 3]) -> bool {
    (0..3).all(|i| (a[i] - b[i]).abs() < 1e-4)
}

#[test]
fn default_export_keeps_world_space_vertices_and_no_translation() {
    let s = run("crate = box(2, 1, 0.5) | move(3, 4, 5)\n");
    let json = glb_json(&s.export_scene_glb_bytes(true).unwrap());
    let n = node(&json, "crate");
    assert!(n.get("translation").is_none(), "legacy output must not gain a node translation");
    let bb = s.get_part("crate").unwrap().aabb();
    let (lo, _) = local_bounds(&json, n);
    // Y-up: (x, y, z) -> (x, z, -y)
    assert!(close(lo, [bb.min.x, bb.min.z, -bb.max.y]), "{lo:?}");
}

#[test]
fn scene_pivot_base_moves_node_origin_to_bottom_centre_without_moving_the_part() {
    let s = run("pivot(\"base\")\ncrate = box(2, 1, 0.5) | move(3, 4, 5)\n");
    let bb = s.get_part("crate").unwrap().aabb();
    let (cx, cy) = ((bb.min.x + bb.max.x) / 2.0, (bb.min.y + bb.max.y) / 2.0);
    let json = glb_json(&s.export_scene_glb_bytes(true).unwrap());
    let n = node(&json, "crate");
    let t = translation(n);
    assert!(close(t, [cx, bb.min.z, -cy]), "node translation {t:?} should be the bottom centre");
    let (lo, hi) = local_bounds(&json, n);
    assert!(lo[1].abs() < 1e-5, "geometry should sit on the node origin (local min y = {})", lo[1]);
    // World placement unchanged: local bounds + translation == original world bounds.
    let world_lo = [lo[0] + t[0], lo[1] + t[1], lo[2] + t[2]];
    let world_hi = [hi[0] + t[0], hi[1] + t[1], hi[2] + t[2]];
    assert!(close(world_lo, [bb.min.x, bb.min.z, -bb.max.y]), "{world_lo:?}");
    assert!(close(world_hi, [bb.max.x, bb.max.z, -bb.min.y]), "{world_hi:?}");
}

#[test]
fn part_pivot_overrides_scene_default_and_point_pivot_is_a_hinge() {
    let s = run(
        "pivot(\"center\")\n\
         door = box(1, 0.05, 2) | move(0.5, 0, 1) | pivot((0, 0, 0))\n\
         lamp = sphere(0.2) | move(0, 0, 3) | pivot(\"base\")\n\
         crate = box(1, 1, 1) | move(5, 0, 0)\n",
    );
    let json = glb_json(&s.export_scene_glb_bytes(true).unwrap());
    assert_eq!(translation(node(&json, "door")), [0.0; 3], "hinge at the origin");
    let lamp_bb = s.get_part("lamp").unwrap().aabb();
    assert!(close(translation(node(&json, "lamp")), [0.0, lamp_bb.min.z, 0.0]));
    let cb = s.get_part("crate").unwrap().aabb();
    let c = (cb.min + cb.max) * 0.5;
    assert!(close(translation(node(&json, "crate")), [c.x, c.z, -c.y]), "scene default applies");
}

#[test]
fn single_part_export_honours_pivot_and_units() {
    let s = run("units(\"mm\")\npivot(\"base\")\nbolt = cyl(5, 40) | move(100, 0, 20)\n");
    let bytes = s.export_mesh_bytes(s.get_part("bolt").unwrap(), "glb").unwrap();
    let json = glb_json(&bytes);
    let n = &json["nodes"][0];
    assert_eq!(n["name"], "sculta_mesh");
    let bb = s.get_part("bolt").unwrap().aabb();
    let want = [((bb.min.x + bb.max.x) / 2.0) * 1e-3, bb.min.z * 1e-3, 0.0];
    assert!(close(translation(n), want), "{:?} vs {want:?}", translation(n));
}

#[test]
fn scene_smooth_default_applies_to_untouched_parts_only() {
    let flat_ref = run("ball = sphere(1) | flat()\n");
    let flat_json = glb_json(&flat_ref.export_scene_glb_bytes(true).unwrap());
    let flat_verts = vertex_count(&flat_json, node(&flat_json, "ball"));

    // With no statement, parts are auto-smoothed at the built-in angle.
    let d = run("ball = sphere(1)\n");
    assert_eq!(d.export_settings.smooth_deg, None);
    let d_json = glb_json(&d.export_scene_glb_bytes(true).unwrap());
    assert!(vertex_count(&d_json, node(&d_json, "ball")) * 2 < flat_verts, "built-in default welds shared normals");

    // A bare smooth() sets the scene default; an explicit flat() on a part still wins.
    let s = run("smooth(50)\nball = sphere(1)\nfacet = sphere(1) | flat()\n");
    assert_eq!(s.export_settings.smooth_deg, Some(50.0));
    let json = glb_json(&s.export_scene_glb_bytes(true).unwrap());
    let smooth_verts = vertex_count(&json, node(&json, "ball"));
    assert!(
        smooth_verts * 2 < flat_verts,
        "smooth default should weld shared normals ({smooth_verts} vs flat {flat_verts})"
    );
    assert_eq!(vertex_count(&json, node(&json, "facet")), flat_verts, "explicit flat() wins over the default");
}

#[test]
fn bare_flat_makes_untouched_parts_flat_but_not_explicitly_smoothed_ones() {
    let flat_ref = run("ball = sphere(1) | flat()\n");
    let flat_json = glb_json(&flat_ref.export_scene_glb_bytes(true).unwrap());
    let flat_verts = vertex_count(&flat_json, node(&flat_json, "ball"));

    let s = run("smooth(40)\nflat()\nball = sphere(1)\nround = sphere(1) | smooth(60)\n");
    assert_eq!(s.export_settings.smooth_deg, Some(0.0));
    let json = glb_json(&s.export_scene_glb_bytes(true).unwrap());
    assert_eq!(vertex_count(&json, node(&json, "ball")), flat_verts, "untouched part follows the flat default");
    assert!(vertex_count(&json, node(&json, "round")) * 2 < flat_verts, "explicit smooth() wins over the default");
}

#[test]
fn export_settings_roll_back_with_the_scene() {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, "a = box(1, 1, 1)\n").unwrap();
    s.checkpoint("before");
    eval_script(&mut s, Dialect::Pipe, "pivot(\"base\")\nsmooth(30)\n").unwrap();
    assert_eq!(s.export_settings, ExportSettings { pivot: Pivot::Base, smooth_deg: Some(30.0), quantize: false });
    s.rollback("before").unwrap();
    assert_eq!(s.export_settings, ExportSettings::default());
}

#[test]
fn pivot_errors_are_clear() {
    let mut s = Scene::new();
    let e = eval_script(&mut s, Dialect::Pipe, "pivot(\"sideways\")\n").unwrap_err();
    assert!(e.contains("unknown pivot 'sideways'"), "{e}");
    let e = eval_script(&mut s, Dialect::Pipe, "pivot((1, 2, 3))\n").unwrap_err();
    assert!(e.contains("applies to one part"), "{e}");
    let e = eval_script(&mut s, Dialect::Pipe, "smooth(30, weighted=false)\n").unwrap_err();
    assert!(e.contains("only an angle"), "{e}");
}

#[test]
fn glb_carries_provenance_and_per_node_qa_extras() {
    let s = run("units(\"mm\")\npivot(\"base\")\nbolt = cyl(5, 40)\n");
    let json = glb_json(&s.export_scene_glb_bytes(true).unwrap());
    let asset = &json["asset"]["extras"];
    assert_eq!(asset["sculta_unit"], "mm");
    assert_eq!(asset["sculta_version"], env!("CARGO_PKG_VERSION"));
    assert!(json["asset"]["generator"].as_str().unwrap().starts_with("sculta-core "));
    let sculta = &node(&json, "bolt")["extras"]["sculta"];
    assert_eq!(sculta["watertight"], true);
    assert_eq!(sculta["non_manifold_edges"], 0);
    assert_eq!(sculta["components"], 1);
    assert_eq!(sculta["pivot"], "base");
    assert!((sculta["size"][2].as_f64().unwrap() - 40.0).abs() < 1e-9, "size is in model units");
}
