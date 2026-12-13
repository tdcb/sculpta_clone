//! Bakes a two-bone rig with one morph mesh end to end and checks the export semantics: one animation per clip, constant
//! channels as two STEP keys (weights LINEAR), moving channels sampled every frame with LINEAR, quaternions on one hemisphere,
//! Euler XYZ degrees composed with the rest rotation, and `sculta-rig diff --anim` calling the result equal to itself.
use sculta_rig::clips::{bake_into, export::to_bytes};
use sculta_rig::{diff, glb};
use serde_json::{json, Value};

fn static_glb() -> Vec<u8> {
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let g = glb::Glb {
        json: json!({
            "asset": {"version": "2.0"},
            "scene": 0, "scenes": [{"nodes": [0, 2]}],
            "nodes": [
                {"name": "root", "children": [1], "translation": [0.0, 1.0, 0.0]},
                {"name": "arm", "translation": [0.0, 0.5, 0.0], "rotation": [0.0, 0.0, h, h]},
                {"name": "face", "mesh": 0}
            ],
            "meshes": [{"name": "face", "primitives": [], "weights": [0.0, 0.25], "extras": {"targetNames": ["smile", "slim"]}}],
            "accessors": [], "bufferViews": [], "buffers": [{"byteLength": 0}]
        }),
        bin: vec![],
    };
    to_bytes(&g)
}

fn rig() -> Value {
    let id = |y: f64| json!([[1, 0, 0, 0], [0, 1, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]]);
    json!({"fps": 10, "hidden_scale": 0.001, "hidden_bones": [], "sim_step": 0.01, "loop_warmup": 2, "end_settle": 0.3,
           "bones": [{"name": "root", "parent": null, "matrix_local": id(1.0)}, {"name": "arm", "parent": "root", "matrix_local": id(1.5)}]})
}

fn recipes() -> Value {
    json!({
        "owners": [{"mesh": "face", "hold": ["slim"]}],
        "clips": [{"name": "nod", "seconds": 1.0, "loop": false, "defaults": {},
            "channels": [{"bone": "arm", "kind": "rot", "expr": {"op": "keys", "keys": [[0, [0, 0, 0]], [1.0, [0, 0, 90]]]}}],
            "morphs": [{"name": "smile", "expr": {"op": "keys", "keys": [[0, 0], [0.5, 1], [1, 0]]}}]}],
        "sidecar": {"units": "u"}
    })
}

#[test]
fn bake_exports_blender_style_animation() {
    let out = bake_into(&static_glb(), rig(), &recipes(), None, "m.glb", None).unwrap();
    let g = glb::parse(&out.glb).unwrap();
    let anims = g.json["animations"].as_array().unwrap();
    assert_eq!(anims.len(), 1);
    let a = &anims[0];
    assert_eq!(a["name"], "nod");
    // 2 bones x (translation, rotation, scale) + 1 weights channel
    assert_eq!(a["channels"].as_array().unwrap().len(), 7);
    let shape = |node: u64, path: &str| {
        let c = a["channels"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["target"]["node"] == node && c["target"]["path"] == path)
            .unwrap();
        let s = &a["samplers"][c["sampler"].as_u64().unwrap() as usize];
        let n = g.json["accessors"][s["input"].as_u64().unwrap() as usize]["count"]
            .as_u64()
            .unwrap();
        (s["interpolation"].as_str().unwrap().to_string(), n)
    };
    assert_eq!(shape(0, "translation"), ("STEP".to_string(), 2));
    assert_eq!(shape(1, "rotation"), ("LINEAR".to_string(), 11));
    assert_eq!(shape(2, "weights"), ("LINEAR".to_string(), 11));
    // the arm turns 90 degrees about z on top of its rest rotation (also 90 about z): 180 in all at the end
    let rot = &a["channels"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["target"]["node"] == 1 && c["target"]["path"] == "rotation")
        .unwrap();
    let s = &a["samplers"][rot["sampler"].as_u64().unwrap() as usize];
    let (vals, _) = diff::accessor(&g, s["output"].as_u64().unwrap() as usize).unwrap();
    let last = &vals[vals.len() - 4..];
    assert!(
        (last[2].abs() - 1.0).abs() < 1e-6 && last[3].abs() < 1e-6,
        "{last:?}"
    );
    // the unkeyed 'slim' keeps the static weight, the keyed 'smile' is the clip's last frame
    assert_eq!(g.json["meshes"][0]["weights"], json!([0.0, 0.25]));
    assert_eq!(
        diff::compare_anims(&g, &g, 10.0, None).unwrap(),
        Vec::<String>::new()
    );
    // a different clip is reported by name
    let mut h = glb::parse(&out.glb).unwrap();
    h.json["animations"][0]["name"] = json!("other");
    assert_eq!(diff::compare_anims(&g, &h, 10.0, None).unwrap().len(), 2);
}
