//! End-to-end integration tests for `sculta-cad`:
//! 1. Sculta -> analytic STEP AP214 -> `sculta-cad` STEP inspect & import roundtrip (units, assembly, colors, analytic tags)
//! 2. NURBS Coons & rational surface evaluation + tessellation
//! 3. Subtractive CNC DFM audit (machinable flange vs deep narrow bore + sharp corners)
//! 4. ISO 286 clearance/transition/interference fits + ISO metric fastener hardware table
//! 5. Parametric slider schema extraction, bounded overrides, drift diffs & re-evaluation
//! 6. Spatial grounding: point-at-the-part analytic surface probe + Named Spots rebuild survival
//! 7. JSON-RPC 2.0 MCP server tool dispatch

use sculta_cad::{
    apply_param_overrides, audit_cnc_scene, compute_iso_fit, eval_with_params, extract_params,
    import_step_bytes, inspect_step_bytes, list_metric_fasteners, lookup_metric_fastener, mcp,
    probe_scene_surface, verify_anchors, AnchorStatus, CncCheckStatus, CncMachine, CncMaterial,
    CncOptions, FitClass, NamedAnchor, NurbsSurface, NurbsTessOptions, ProbedSurfaceKind,
};
use sculta_core::math::Vec3;
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};
use serde_json::json;
use std::collections::BTreeMap;

#[test]
fn step_analytic_export_and_import_roundtrip_preserves_colors_and_assembly() {
    let script = r#"
units("mm")
base = box(40, 30, 10)
  | cut(cyl(5, 20, segs=32))
  | mat("steel", color=(0.55, 0.65, 0.78))
pin = cyl(4.5, 18, segs=32)
  | move(0, 0, 4)
  | mat("brass", color=(0.85, 0.72, 0.30))
"#;
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Pipe, script).expect("eval script");

    let step_bytes = scene.export_scene_bytes("step").expect("export STEP");
    let summary = inspect_step_bytes(&step_bytes).expect("inspect STEP");
    assert_eq!(summary.unit, "mm");
    assert_eq!(summary.solids.len(), 2);
    assert!(
        !summary.assembly.is_empty(),
        "multi-part STEP should contain assembly links"
    );
    assert!(
        summary.total_surfaces.get("Plane").copied().unwrap_or(0) >= 6,
        "expected analytic Plane faces in STEP, got {:?}",
        summary.total_surfaces
    );
    assert!(
        summary
            .total_surfaces
            .get("Cylinder")
            .copied()
            .unwrap_or(0)
            >= 2,
        "expected analytic Cylinder faces in STEP, got {:?}",
        summary.total_surfaces
    );
    assert!(
        summary.colors.len() >= 2,
        "expected AP214 COLOUR_RGB materials in STEP"
    );

    let imported = import_step_bytes(&step_bytes).expect("import STEP");
    assert_eq!(imported.scene.part_names().len(), 2);
    for name in imported.scene.part_names() {
        let mesh = imported.scene.get_part(&name).expect("part mesh");
        assert!(mesh.faces.len() >= 6, "imported part '{name}' has faces");
        assert!(
            !mesh.surfaces.is_empty(),
            "imported part '{name}' should preserve AnalyticSurface table"
        );
    }
}

#[test]
fn nurbs_coons_patch_evaluates_and_tessellates() {
    let patch = NurbsSurface::coons_patch(
        &[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 2.0),
            Vec3::new(10.0, 0.0, 0.0),
        ],
        &[
            Vec3::new(0.0, 10.0, 0.0),
            Vec3::new(5.0, 10.0, 2.0),
            Vec3::new(10.0, 10.0, 0.0),
        ],
        &[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 5.0, 1.0),
            Vec3::new(0.0, 10.0, 0.0),
        ],
        &[
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(10.0, 5.0, 1.0),
            Vec3::new(10.0, 10.0, 0.0),
        ],
    )
    .expect("build Coons NURBS patch");

    let (mid, n) = patch.eval_point_and_normal(0.5, 0.5);
    assert!((mid.x - 5.0).abs() < 1e-6);
    assert!((mid.y - 5.0).abs() < 1e-6);
    assert!(mid.z > 1.0, "dome midpoint should arch upward, got {}", mid.z);
    assert!(n.z.abs() > 0.9, "midpoint normal should point near ±Z");

    let mesh = patch
        .tessellate(NurbsTessOptions {
            u_segs: 8,
            v_segs: 8,
            ..Default::default()
        })
        .expect("tessellate NURBS patch");
    assert_eq!(mesh.verts.len(), 81);
    assert!(mesh.faces.len() == 64 || mesh.faces.len() == 128);
}

#[test]
fn cnc_dfm_audits_bore_aspect_ratio_and_clean_flange() {
    let clean_script = r#"
units("mm")
plate = box(60, 40, 10) | cut(cyl(5.0, 20, segs=32))
"#;
    let mut clean_scene = Scene::new();
    eval_script(&mut clean_scene, Dialect::Pipe, clean_script).expect("eval clean plate");
    let clean_reports = audit_cnc_scene(
        &clean_scene,
        CncOptions {
            machine: CncMachine::ThreeAxis,
            material: CncMaterial::Alu6061,
            min_endmill_radius_mm: 1.0,
            scale_to_mm: 1.0,
        },
    )
    .expect("audit clean");
    assert_eq!(clean_reports.len(), 1);
    assert_ne!(
        clean_reports[0].overall,
        CncCheckStatus::Fail,
        "clean 10 mm flange with O10 bore should pass"
    );

    let deep_bore_script = r#"
units("mm")
block = box(30, 30, 40) | cut(cyl(1.5, 50, segs=32))
"#;
    let mut deep_scene = Scene::new();
    eval_script(&mut deep_scene, Dialect::Pipe, deep_bore_script).expect("eval deep bore");
    let deep_reports = audit_cnc_scene(&deep_scene, CncOptions::default()).expect("audit deep");
    let bore_check = deep_reports[0]
        .checks
        .iter()
        .find(|c| c.id == "bore_depth_ratio")
        .expect("bore_depth_ratio check");
    assert_eq!(
        bore_check.status,
        CncCheckStatus::Fail,
        "40 mm deep O3 mm bore (L/D=13.3x) must fail bore_depth_ratio"
    );
    assert_eq!(deep_reports[0].overall, CncCheckStatus::Fail);
}

#[test]
fn iso_286_fits_and_metric_fasteners() {
    let clearance = compute_iso_fit(20.0, "H7", "g6").expect("H7/g6");
    assert_eq!(clearance.fit_class, FitClass::Clearance);
    assert!(clearance.min_clearance_um > 0.0);

    let transition = compute_iso_fit(20.0, "H7", "k6").expect("H7/k6");
    assert_eq!(transition.fit_class, FitClass::Transition);

    let interference = compute_iso_fit(20.0, "H7", "p6").expect("H7/p6");
    assert_eq!(interference.fit_class, FitClass::Interference);
    assert!(interference.max_clearance_um < 0.0);

    let m3 = lookup_metric_fastener("m3").expect("M3 spec");
    assert!((m3.tap_drill_mm - 2.5).abs() < 1e-6);
    assert!((m3.clearance_normal_mm - 3.4).abs() < 1e-6);
    assert!(list_metric_fasteners().len() >= 9);
}

#[test]
fn parametric_schema_extraction_bounds_and_override_eval() {
    let script = r#"
units("mm")
width = 50.0    # [20..120, step=1] mm: Outer flange width
bore_r = 6.0    # [2..20, step=0.5] mm: Center bore radius
thick = 8.0     # [4..25] mm: Plate thickness

flange = box(width, 30, thick) | cut(cyl(bore_r, thick * 2, segs=32))
"#;
    let schema = extract_params(script);
    assert_eq!(schema.params.len(), 3);
    assert_eq!(schema.params[0].name, "width");
    assert_eq!(schema.params[0].min, Some(20.0));
    assert_eq!(schema.params[0].max, Some(120.0));
    assert_eq!(schema.params[0].step, Some(1.0));
    assert_eq!(schema.params[0].unit.as_deref(), Some("mm"));

    // Out-of-bounds override must be rejected when enforce_bounds=true.
    let mut bad = BTreeMap::new();
    bad.insert("width".to_string(), 250.0);
    assert!(apply_param_overrides(script, &bad, true).is_err());

    // Valid override updates geometry dimensions accurately.
    let mut good = BTreeMap::new();
    good.insert("width".to_string(), 80.0);
    good.insert("bore_r".to_string(), 10.0);
    let res = eval_with_params(script, &good, true, true).expect("eval overrides");
    assert!(res.schema.params[0].drifted);
    let mesh = res.scene.get_part("flange").expect("flange part");
    let inv = sculta_core::MeshInvariants::compute(mesh);
    let dx = inv.bbox_max[0] - inv.bbox_min[0];
    assert!((dx - 80.0).abs() < 1e-3, "expected width 80.0, got {dx}");
}

#[test]
fn spatial_surface_probe_and_named_anchor_verification() {
    let v1_script = r#"
units("mm")
plate = box(40, 40, 10) | cut(cyl(8.0, 20, segs=32))
"#;
    let mut scene_v1 = Scene::new();
    eval_script(&mut scene_v1, Dialect::Pipe, v1_script).expect("eval v1");

    // Probe a point right next to the inner cylindrical bore wall at (+8, 0, 0).
    let bore_hit = probe_scene_surface(&scene_v1, [7.9, 0.0, 0.0], None).expect("probe bore");
    match bore_hit.surface {
        ProbedSurfaceKind::Cylinder {
            diameter,
            concave_bore,
            ..
        } => {
            assert!((diameter - 16.0).abs() < 1e-2, "expected O16 bore, got {diameter}");
            assert!(concave_bore, "inner hole should be classified as concave_bore");
        }
        other => panic!("expected Cylinder bore surface, got {other:?}"),
    }

    // Attach Named Spots on the top face (z=5) and bore wall (x=8, z=0), then rebuild thicker.
    let anchors = vec![
        NamedAnchor {
            name: "top_datum".into(),
            part: Some("plate".into()),
            point: [15.0, 0.0, 5.0],
            expected_normal: Some([0.0, 0.0, 1.0]),
        },
        NamedAnchor {
            name: "bore_wall".into(),
            part: Some("plate".into()),
            point: [8.0, 0.0, 0.0],
            expected_normal: None,
        },
    ];
    let v1_checks = verify_anchors(&scene_v1, &anchors, 0.25, 4.0, 10.0);
    assert_eq!(v1_checks[0].status, AnchorStatus::OnSurface);
    assert_eq!(v1_checks[1].status, AnchorStatus::OnSurface);

    // Rebuild with narrower plate (x spans -10..+10) and larger bore (r=9):
    // top_datum at x=15 is now 5 mm outside the plate (Detached); bore_wall moved 1 mm (Drifted)!
    let v2_script = r#"
units("mm")
plate = box(20, 40, 10) | cut(cyl(9.0, 20, segs=32))
"#;
    let mut scene_v2 = Scene::new();
    eval_script(&mut scene_v2, Dialect::Pipe, v2_script).expect("eval v2");
    let v2_checks = verify_anchors(&scene_v2, &anchors, 0.25, 4.5, 10.0);
    assert_eq!(v2_checks[0].status, AnchorStatus::Detached);
    assert_eq!(v2_checks[1].status, AnchorStatus::Drifted);
}

#[test]
fn mcp_jsonrpc_lists_tools_and_executes_cad_calls() {
    let list_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list"
    });
    let list_resp = mcp::handle_request(&list_req).expect("tools/list response");
    let tools = list_resp["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(tools.len(), 6);

    let fit_req = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "cad_iso_fit",
            "arguments": { "nominal_mm": 12.0, "hole": "H7", "shaft": "g6" }
        }
    });
    let fit_resp = mcp::handle_request(&fit_req).expect("cad_iso_fit response");
    assert_eq!(fit_resp["result"]["isError"], json!(false));
    let txt = fit_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("text content");
    assert!(txt.contains("H7/g6"));
    assert!(txt.contains("clearance"));
}

#[test]
fn cli_binary_fit_and_hardware_json_succeed() {
    let bin = env!("CARGO_BIN_EXE_sculta-cad");

    let fit_out = std::process::Command::new(bin)
        .args(["fit", "20", "H7", "g6", "--json"])
        .output()
        .expect("run sculta-cad fit");
    assert!(fit_out.status.success());
    let fit_json: serde_json::Value =
        serde_json::from_slice(&fit_out.stdout).expect("valid fit JSON");
    assert_eq!(fit_json["fit_class"], "clearance");

    let hw_out = std::process::Command::new(bin)
        .args(["hardware", "M4", "--json"])
        .output()
        .expect("run sculta-cad hardware");
    assert!(hw_out.status.success());
    let hw_json: serde_json::Value =
        serde_json::from_slice(&hw_out.stdout).expect("valid hardware JSON");
    assert_eq!(hw_json["size"], "M4");
    assert_eq!(hw_json["tap_drill_mm"], 3.3);
}

#[test]
fn step_import_reports_skipped_faces_and_open_solids() {
    let mut scene = Scene::new();
    eval_script(
        &mut scene,
        Dialect::Pipe,
        "units(\"mm\")\nb = box(20, 30, 40)",
    )
    .expect("eval script");
    let good = String::from_utf8(scene.export_scene_bytes("step").expect("export STEP")).unwrap();

    let clean = import_step_bytes(good.as_bytes()).expect("import STEP");
    assert!(clean.is_watertight(), "{:?}", clean.defect_summary());
    assert!(clean.skipped_faces.is_empty() && clean.open_parts.is_empty());

    // Swap one PLANE for a surface kind the importer cannot tessellate.
    let at = good.find("=PLANE(").expect("PLANE entity");
    let end = at + good[at..].find(';').expect("statement end");
    let bad = format!(
        "{}=SURFACE_OF_LINEAR_EXTRUSION('',#999998,#999999){}",
        &good[..at],
        &good[end..]
    );
    let lossy = import_step_bytes(bad.as_bytes()).expect("import STEP");
    assert!(!lossy.is_watertight());
    assert_eq!(
        lossy.skipped_faces,
        BTreeMap::from([("SURFACE_OF_LINEAR_EXTRUSION".to_string(), 1)])
    );
    assert_eq!(lossy.open_parts, lossy.scene.part_names());
    let note = lossy.defect_summary().expect("defect summary");
    assert!(note.contains("SURFACE_OF_LINEAR_EXTRUSION=1"), "{note}");

    // A second solid with a missing shell must not silently disappear from an assembly.
    let missing = good.replace(
        "ENDSEC;\nEND-ISO-10303-21;",
        "#999997=MANIFOLD_SOLID_BREP('lost',#999998);\nENDSEC;\nEND-ISO-10303-21;",
    );
    let partial = import_step_bytes(missing.as_bytes()).unwrap();
    assert_eq!(partial.open_parts, ["lost"]);
    assert!(!partial.is_watertight());

    // MCP reports the same defects.
    let req = json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": { "name": "cad_import_step", "arguments": { "input": bad } } });
    let resp = mcp::handle_request(&req).expect("cad_import_step response");
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let body: serde_json::Value = serde_json::from_str(text).expect("JSON result");
    assert_eq!(body["watertight"], json!(false), "{text}");
    assert_eq!(body["skipped_faces"]["SURFACE_OF_LINEAR_EXTRUSION"], 1);
    assert_eq!(body["open_parts"].as_array().map(Vec::len), Some(1));

    // CLI: strict by default (exit 3, nothing written); --no-strict warns and exports.
    let base = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("cad_step_skipped_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    std::fs::write(base.join("good.step"), &good).unwrap();
    std::fs::write(base.join("bad.step"), &bad).unwrap();
    let run = |step: &str, out: &str, extra: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_sculta-cad"))
            .arg("import-step")
            .arg(base.join(step))
            .arg("--out")
            .arg(base.join(out))
            .arg("--json")
            .args(extra)
            .output()
            .expect("run sculta-cad import-step")
    };

    let ok = run("good.step", "good.glb", &[]);
    assert_eq!(ok.status.code(), Some(0));
    assert!(base.join("good.glb").is_file());

    let strict = run("bad.step", "strict.glb", &[]);
    assert_eq!(strict.status.code(), Some(3));
    assert!(!base.join("strict.glb").exists());
    let stderr = String::from_utf8_lossy(&strict.stderr);
    assert!(stderr.contains("SURFACE_OF_LINEAR_EXTRUSION=1"), "{stderr}");
    let payload: serde_json::Value = serde_json::from_slice(&strict.stdout).expect("valid JSON");
    assert_eq!(payload["watertight"], json!(false));
    assert_eq!(payload["skipped_faces"]["SURFACE_OF_LINEAR_EXTRUSION"], 1);
    assert!(payload["exported"].is_null());

    let loose = run("bad.step", "loose.glb", &["--no-strict"]);
    assert_eq!(loose.status.code(), Some(0));
    assert!(base.join("loose.glb").is_file());
    assert!(String::from_utf8_lossy(&loose.stderr).contains("warning: incomplete STEP import"));
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn mcp_root_limits_reads_writes_and_load() {
    use std::path::PathBuf;
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("cad_mcp_root_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let root = base.join("root");
    let outside = base.join("outside");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    let tet = "v 0 0 0\nv 10 0 0\nv 0 10 0\nv 0 0 10\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n";
    std::fs::write(root.join("tet.obj"), tet).unwrap();
    std::fs::write(outside.join("tet.obj"), tet).unwrap();
    std::fs::write(outside.join("part.sculta"), "p = box(10, 10, 10)\n").unwrap();
    std::fs::write(
        outside.join("part.step"),
        "ISO-10303-21;\nEND-ISO-10303-21;\n",
    )
    .unwrap();
    let p = |d: &PathBuf, f: &str| d.join(f).to_str().unwrap().to_string();
    let roots = vec![std::fs::canonicalize(&root).unwrap()];
    let call = |name: &str, args: serde_json::Value| -> (bool, String) {
        let req = json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": { "name": name, "arguments": args } });
        let resp = mcp::handle_request_with_roots(&req, &roots).expect("response");
        (
            resp["result"]["isError"].as_bool().unwrap(),
            resp["result"]["content"][0]["text"]
                .as_str()
                .unwrap()
                .to_string(),
        )
    };
    let script = "p = box(10, 10, 10)";
    let refused = [
        call(
            "cad_params",
            json!({ "input": script, "out": p(&outside, "a.glb") }),
        ),
        call(
            "cad_params",
            json!({ "input": script, "out": p(&root, "../outside/b.glb") }),
        ),
        call(
            "cad_params",
            json!({ "input": p(&outside, "part.sculta"), "out": p(&root, "c.glb") }),
        ),
        call(
            "cad_import_step",
            json!({ "input": p(&outside, "part.step"), "out": p(&root, "d.glb") }),
        ),
        call(
            "cad_import_step",
            json!({ "input": "ISO-10303-21;\nEND-ISO-10303-21;", "out": p(&outside, "e.glb") }),
        ),
        call(
            "cad_inspect_step",
            json!({ "input": p(&outside, "part.step") }),
        ),
        call("cad_cnc_check", json!({ "input": p(&outside, "tet.obj") })),
        call(
            "cad_probe",
            json!({ "input": format!("p = load(\"{}\")", p(&outside, "tet.obj")), "point": [1, 1, 0] }),
        ),
        call(
            "cad_params",
            json!({ "input": format!("p = load(\"{}\")", p(&outside, "tet.obj")), "out": p(&root, "f.glb") }),
        ),
    ];
    for (i, (is_err, text)) in refused.iter().enumerate() {
        assert!(*is_err, "call {} should be refused: {text}", i + 1);
        assert!(
            text.contains("outside the allowed --root"),
            "call {}: {text}",
            i + 1
        );
    }
    let mut outside_files: Vec<_> = std::fs::read_dir(&outside)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    outside_files.sort();
    assert_eq!(
        outside_files,
        ["part.sculta", "part.step", "tet.obj"],
        "nothing may be written outside the root"
    );
    assert!(
        std::fs::read_dir(&root).unwrap().count() == 1,
        "refused calls must write nothing"
    );

    // Everything inside the root still works, load() included.
    let (is_err, text) = call(
        "cad_params",
        json!({ "input": format!("p = load(\"{}\")", p(&root, "tet.obj")), "out": p(&root, "g.glb") }),
    );
    assert!(!is_err, "{text}");
    assert!(root.join("g.glb").is_file());
    let (is_err, text) = call("cad_cnc_check", json!({ "input": p(&root, "tet.obj") }));
    assert!(!is_err, "{text}");

    // Without a root the server keeps its unrestricted behaviour.
    let req = json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": { "name": "cad_params", "arguments": { "input": script, "out": p(&outside, "h.glb") } } });
    let resp = mcp::handle_request(&req).unwrap();
    assert_eq!(resp["result"]["isError"], json!(false), "{resp}");
    assert!(outside.join("h.glb").is_file());

    // A mistyped flag must fail instead of starting an unrestricted server.
    let typo = std::process::Command::new(env!("CARGO_BIN_EXE_sculta-cad"))
        .args(["--mcp", "--roots", root.to_str().unwrap()])
        .env_remove("SCULTA_MCP_ROOT")
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    assert_eq!(typo.status.code(), Some(2));
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn curved_step_roundtrips_preserve_topology_and_volume() {
    for shape in [
        "torus(10, 3)",
        "torus(18, 5) | rot(11, 31, 21) | move(4, -1, 20)",
        "sphere(15) | cut(cyl(5, 40))",
        // The sphere center lies outside this bore. A short arc can
        // give a closed mesh with less than a fifth of the right volume.
        "sphere(15) | cut(cyl(5, 40), at=(7, 0, 0))",
        "box(30, 20, 8) | cut(cyl(4, 20)) | rot(15, 25, 0)",
        "cone(6, 3, 10) | rot(15, 25, 0)",
        "cone(6, 0, 10) | rot(15, 25, 0)",
        "pipe(6, 4, 10) | rot(15, 25, 0)",
    ] {
        let mut src = Scene::new();
        src.strict_manifold = true;
        let script = format!("units(\"mm\")\np = {shape}");
        eval_script(&mut src, Dialect::Pipe, &script).unwrap();
        let before = src.get_invariants("p").unwrap();
        let step = src.export_scene_bytes("step").unwrap();
        let imported = import_step_bytes(&step).unwrap();
        assert!(
            imported.is_watertight(),
            "{shape}: {:?}",
            imported.defect_summary()
        );
        let after = imported.scene.get_invariants("p").unwrap();
        assert_eq!(after.components, before.components, "{shape}");
        assert_eq!(after.genus, before.genus, "{shape}");
        let mesh = imported.scene.get_part("p").unwrap();
        assert!(!sculta_core::boolean::has_self_intersections(mesh), "{shape}");
        let drift = (after.volume / before.volume - 1.0).abs();
        assert!(drift < 0.02, "{shape}: volume drift {drift}");
    }
}

fn bspline_step_doc(mults_u: &str, mults_v: &str) -> String {
    format!(
        "ISO-10303-21;\n\
         HEADER;\n\
         FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\n\
         ENDSEC;\n\
         DATA;\n\
         #10=CARTESIAN_POINT('',(0.,0.,0.));\n\
         #11=CARTESIAN_POINT('',(0.,10.,0.));\n\
         #12=CARTESIAN_POINT('',(10.,0.,0.));\n\
         #13=CARTESIAN_POINT('',(10.,10.,0.));\n\
         #20=B_SPLINE_SURFACE_WITH_KNOTS('',1,1,((#10,#11),(#12,#13)),.UNSPECIFIED.,.F.,.F.,.F.,({mults_u}),({mults_v}),(0.0,1.0),(0.0,1.0),.UNSPECIFIED.);\n\
         ENDSEC;\n\
         END-ISO-10303-21;\n"
    )
}

#[test]
fn step_import_rejects_unbounded_bspline_knot_multiplicity() {
    // Valid 2x2 degree-(1,1) B-spline patch imports cleanly.
    let valid = bspline_step_doc("2,2", "2,2");
    let ok = import_step_bytes(valid.as_bytes()).expect("valid B-spline surface should import");
    assert_eq!(ok.scene.part_names(), ["nurbs_20"]);

    // Huge multiplicity (10^18) and overflowing sum (usize::MAX + 2) must be rejected without
    // panicking or attempting a huge allocation; 10^9 must likewise be rejected once bounded.
    for (label, mults_u, mults_v) in [
        ("huge_1e18_u", "1000000000000000000,2", "2,2"),
        ("overflow_usize_max_u", "18446744073709551615,2", "2,2"),
        ("huge_1e9_u", "1000000000,2", "2,2"),
        ("huge_1e9_v", "2,2", "2,1000000000"),
        ("unparseable_mult_u", "99999999999999999999999,2,2", "2,2"),
        ("negative_mult_u", "-1,2,2", "2,2"),
    ] {
        let step = bspline_step_doc(mults_u, mults_v);
        let err = import_step_bytes(step.as_bytes())
            .expect_err(&format!("{label}: crafted multiplicity must be rejected"));
        assert!(
            err.to_string().contains("no importable solids or surfaces"),
            "{label}: unexpected error: {err}"
        );
    }

    // Inside a MANIFOLD_SOLID_BREP with no other valid faces, it fails cleanly without OOM/panic.
    let single_face_solid = "\
        ISO-10303-21;\n\
        HEADER;\n\
        FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\n\
        ENDSEC;\n\
        DATA;\n\
        #10=CARTESIAN_POINT('',(0.,0.,0.));\n\
        #11=CARTESIAN_POINT('',(0.,10.,0.));\n\
        #12=CARTESIAN_POINT('',(10.,0.,0.));\n\
        #13=CARTESIAN_POINT('',(10.,10.,0.));\n\
        #20=B_SPLINE_SURFACE_WITH_KNOTS('',1,1,((#10,#11),(#12,#13)),.UNSPECIFIED.,.F.,.F.,.F.,(1000000000,2),(2,2),(0.0,1.0),(0.0,1.0),.UNSPECIFIED.);\n\
        #30=ADVANCED_FACE('',(),#20,.T.);\n\
        #40=CLOSED_SHELL('',(#30));\n\
        #50=MANIFOLD_SOLID_BREP('bad_nurbs',#40);\n\
        ENDSEC;\n\
        END-ISO-10303-21;\n";
    let err = import_step_bytes(single_face_solid.as_bytes())
        .expect_err("solid with only a malformed B-spline face must reject cleanly");
    assert!(err.to_string().contains("no importable solids or surfaces"));

    // Inside a multi-face MANIFOLD_SOLID_BREP, the malformed B-spline face is skipped cleanly.
    let mut box_scene = Scene::new();
    eval_script(
        &mut box_scene,
        Dialect::Pipe,
        "units(\"mm\")\nb = box(10, 10, 10)",
    )
    .unwrap();
    let box_step =
        String::from_utf8(box_scene.export_scene_bytes("step").unwrap()).expect("utf8 step");
    let at = box_step.find("=PLANE(").expect("PLANE entity");
    let end = at + box_step[at..].find(';').expect("statement end");
    let swapped = format!(
        "{}=B_SPLINE_SURFACE_WITH_KNOTS('',1,1,((#990001,#990002),(#990003,#990004)),.UNSPECIFIED.,.F.,.F.,.F.,(1000000000,2),(2,2),(0.0,1.0),(0.0,1.0),.UNSPECIFIED.){}",
        &box_step[..at],
        &box_step[end..]
    )
    .replace(
        "ENDSEC;\nEND-ISO-10303-21;",
        "#990001=CARTESIAN_POINT('',(0.,0.,0.));\n\
         #990002=CARTESIAN_POINT('',(0.,10.,0.));\n\
         #990003=CARTESIAN_POINT('',(10.,0.,0.));\n\
         #990004=CARTESIAN_POINT('',(10.,10.,0.));\n\
         ENDSEC;\nEND-ISO-10303-21;",
    );
    let imported = import_step_bytes(swapped.as_bytes())
        .expect("solid with one malformed B-spline face should skip only that face");
    assert!(!imported.is_watertight());
    assert_eq!(
        imported.skipped_faces,
        BTreeMap::from([("BSplineSurface".to_string(), 1)])
    );

    // Direct NurbsSurface::from_step_knots API must also reject huge/overflowing multiplicities.
    let ctrl = vec![
        vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)],
        vec![Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0)],
    ];
    assert!(NurbsSurface::from_step_knots(
        1,
        1,
        &[1_000_000_000, 2],
        &[0.0, 1.0],
        &[2, 2],
        &[0.0, 1.0],
        ctrl.clone(),
        None,
    )
    .is_err());
    assert!(NurbsSurface::from_step_knots(
        1,
        1,
        &[usize::MAX, 2],
        &[0.0, 1.0],
        &[2, 2],
        &[0.0, 1.0],
        ctrl,
        None,
    )
    .is_err());
}
