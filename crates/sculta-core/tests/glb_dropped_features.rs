//! Report each dropped feature once, and only for the primitives being imported.
use sculta_core::import::GlbImportWarnings;
use sculta_core::Scene;
use serde_json::{json, Value};

fn glb_with_json(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut json_bytes = serde_json::to_vec(doc).expect("test doc serializes");
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let mut out = Vec::new();
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&((12 + 8 + json_bytes.len() + 8 + bin.len()) as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(bin);
    out
}

fn warning(scene: &Scene, name: &str) -> Option<String> {
    let mut warnings = GlbImportWarnings::default();
    scene
        .load_asset_mesh_with_warnings(name, None, &mut warnings)
        .expect("load GLB");
    warnings.message()
}

#[test]
fn warn_once_when_importing_base_positions_instead_of_a_morphed_shape() {
    let bin: Vec<u8> = [0.0_f32, 0., 0., 1., 0., 0., 0., 1., 0.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut doc = json!({
        "asset":{"version":"2.0"},
        "scene":0,"scenes":[{"nodes":[0]},{"nodes":[1,2]}],
        "nodes":[{"mesh":0},{"mesh":1},{"mesh":1,"translation":[3,0,0]}],
        "buffers":[{"byteLength":36}],
        "bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
                      "min":[0,0,0],"max":[1,1,0]}],
        "meshes":[
            {"primitives":[{"attributes":{"POSITION":0}}]},
            {"primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":0}]}],
             "weights":[1.0]}
        ]
    });
    let mut scene = Scene::new();
    scene.insert_asset("inactive.glb", glb_with_json(&doc, &bin));
    assert_eq!(warning(&scene, "inactive.glb"), None);
    doc["scene"] = json!(1);
    scene.insert_asset("active.glb", glb_with_json(&doc, &bin));
    assert_eq!(
        warning(&scene, "active.glb").as_deref(),
        Some("GLB features not kept on import: position morph targets (base shape loaded, bake the pose before measuring)")
    );
}

#[test]
fn scene_warning_reports_dropped_features_for_assets() {
    // A plain exported box GLB carries no textures: silent.
    let mut s = Scene::new();
    s.add_box("b", 1.0, 1.0, 1.0, sculta_core::math::Vec3::ZERO)
        .expect("box fixture");
    let glb = s
        .export_mesh_bytes(s.get_part("b").expect("box fixture"), "glb")
        .expect("box fixture");
    s.insert_asset("plain.glb", glb.clone());
    assert_eq!(warning(&s, "plain.glb"), None);

    // Only primitives that reference the material should trigger its warnings.
    let json_len = u32::from_le_bytes(glb[12..16].try_into().expect("box fixture")) as usize;
    let mut doc: Value = serde_json::from_slice(&glb[20..20 + json_len]).expect("box fixture");
    let bin_off = 20 + json_len;
    let bin_len =
        u32::from_le_bytes(glb[bin_off..bin_off + 4].try_into().expect("box fixture")) as usize;
    let bin = &glb[bin_off + 8..bin_off + 8 + bin_len];
    doc["materials"] = json!([{
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0, "texCoord": 1},
            "metallicRoughnessTexture": {"index": 0}
        },
        "normalTexture": {"index": 0},
        "occlusionTexture": {"index": 0}
    }]);
    let prim = &mut doc["meshes"][0]["primitives"][0];
    prim.as_object_mut().expect("primitive").remove("material");
    s.insert_asset("unused.glb", glb_with_json(&doc, bin));
    assert_eq!(warning(&s, "unused.glb"), None);

    let prim = &mut doc["meshes"][0]["primitives"][0];
    prim["material"] = json!(0);
    prim["attributes"]["TEXCOORD_1"] = json!(0);
    let copy = prim.clone();
    doc["meshes"][0]["primitives"]
        .as_array_mut()
        .expect("primitives")
        .push(copy);
    s.insert_asset("dropped.glb", glb_with_json(&doc, bin));
    assert_eq!(
        warning(&s, "dropped.glb").as_deref(),
        Some("GLB features not kept on import: normal maps, occlusion maps, metallic-roughness maps, textures sampled from TEXCOORD_1+, extra UV sets TEXCOORD_1+")
    );
}
