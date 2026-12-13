//! Issue #473: opt-in `KHR_mesh_quantization` export makes web GLBs smaller, and the
//! dequantization transform stays on the node so the model imports back unchanged.

use sculta_core::export::{write_glb_bytes, write_scene_glb_bytes_with_options};
use sculta_core::export_opts::{write_glb_bytes_opts, ExportSettings, GlbOptions};
use sculta_core::glb_quantize::quantize_glb;
use sculta_core::import::read_glb_bytes;
use sculta_core::instancing::{GlbSceneOptions, SceneExportNode, Trs};
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::primitives::make_box;
use sculta_core::Unit;
use std::sync::Arc;

fn glb_json(bytes: &[u8]) -> serde_json::Value {
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().expect("4-byte json len")) as usize;
    serde_json::from_slice(&bytes[20..20 + json_len]).expect("valid glb json")
}

fn has_ext(doc: &serde_json::Value, key: &str, ext: &str) -> bool {
    doc[key]
        .as_array()
        .is_some_and(|a| a.iter().any(|v| v.as_str() == Some(ext)))
}

fn bounds(glb: &[u8]) -> (Vec<f64>, f64, bool) {
    let mesh = read_glb_bytes(glb).expect("GLB loads");
    let inv = MeshInvariants::compute(&mesh);
    (inv.size.to_vec(), inv.volume, inv.watertight)
}

#[test]
fn quantized_glb_is_smaller_and_declares_the_extension() {
    let mesh = make_box(1.0, 2.0, 3.0, 2);
    let plain = write_glb_bytes(&mesh, true).expect("plain GLB");
    let small = quantize_glb(&plain).expect("quantized GLB");

    assert!(
        small.len() < plain.len(),
        "quantized GLB {} bytes is not smaller than {}",
        small.len(),
        plain.len()
    );

    let doc = glb_json(&small);
    assert!(has_ext(&doc, "extensionsUsed", "KHR_mesh_quantization"));
    assert!(has_ext(&doc, "extensionsRequired", "KHR_mesh_quantization"));

    let pos_acc = doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        .as_u64()
        .expect("POSITION accessor") as usize;
    let acc = &doc["accessors"][pos_acc];
    assert_eq!(acc["componentType"].as_u64(), Some(5123), "POSITION is u16");
    assert_eq!(acc["normalized"].as_bool(), Some(true));
    assert_eq!(acc["type"].as_str(), Some("VEC3"));
    let bv = &doc["bufferViews"][acc["bufferView"].as_u64().expect("bufferView") as usize];
    assert_eq!(
        bv["byteStride"].as_u64(),
        Some(8),
        "VEC3 u16 pads to 4-byte elements"
    );

    let node = &doc["nodes"][0];
    assert!(node["scale"].is_array(), "dequantization scale on the node");
    assert!(
        node["translation"].is_array(),
        "dequantization offset on the node"
    );
}

#[test]
fn quantized_glb_round_trips_through_load() {
    let mesh = make_box(2.0, 4.0, 6.0, 3);
    let plain = write_glb_bytes(&mesh, true).expect("plain GLB");
    let small = quantize_glb(&plain).expect("quantized GLB");

    let (plain_size, plain_vol, plain_wt) = bounds(&plain);
    let (quant_size, quant_vol, quant_wt) = bounds(&small);
    assert!(plain_wt && quant_wt, "both GLBs stay watertight");
    for (a, b) in plain_size.iter().zip(&quant_size) {
        assert!(
            (a - b).abs() < 1e-3,
            "size {plain_size:?} vs {quant_size:?}"
        );
    }
    assert!(
        (plain_vol - quant_vol).abs() < plain_vol.abs().max(1.0) * 1e-3,
        "volume {plain_vol} vs {quant_vol}"
    );
}

#[test]
fn quantization_is_opt_in_through_export_settings() {
    let mesh = make_box(1.0, 1.0, 1.0, 1);
    let plain_opts = GlbOptions::new(true, Unit::Meter);
    assert!(!plain_opts.settings.quantize, "off by default");
    let plain = write_glb_bytes_opts(&mesh, &plain_opts).expect("plain GLB");
    assert!(
        !has_ext(
            &glb_json(&plain),
            "extensionsRequired",
            "KHR_mesh_quantization"
        ),
        "default export stays core glTF 2.0"
    );

    let opts = GlbOptions::new(true, Unit::Meter).with_settings(ExportSettings {
        quantize: true,
        ..Default::default()
    });
    let small = write_glb_bytes_opts(&mesh, &opts).expect("quantized GLB");
    assert!(small.len() < plain.len());
    assert!(has_ext(
        &glb_json(&small),
        "extensionsRequired",
        "KHR_mesh_quantization"
    ));
}

#[test]
fn quantized_scene_export_keeps_world_placement() {
    let a = Arc::new(make_box(1.0, 1.0, 1.0, 1));
    let b = Arc::new(make_box(2.0, 1.0, 1.0, 1));
    let nodes = [
        SceneExportNode {
            name: "a",
            group: None,
            mesh: &a,
            trs: Trs::IDENTITY,
        },
        SceneExportNode {
            name: "b",
            group: None,
            mesh: &b,
            trs: Trs::from_translation(Vec3::new(3.0, 0.0, 0.0)),
        },
    ];
    let plain = write_scene_glb_bytes_with_options(&nodes, Unit::Meter, GlbSceneOptions::default())
        .expect("plain scene GLB");
    let small = write_scene_glb_bytes_with_options(
        &nodes,
        Unit::Meter,
        GlbSceneOptions {
            quantize: true,
            ..Default::default()
        },
    )
    .expect("quantized scene GLB");

    assert!(small.len() < plain.len());
    let (plain_size, _, plain_wt) = bounds(&plain);
    let (quant_size, _, quant_wt) = bounds(&small);
    assert!(plain_wt && quant_wt);
    for (a, b) in plain_size.iter().zip(&quant_size) {
        assert!(
            (a - b).abs() < 1e-3,
            "scene bounds {plain_size:?} vs {quant_size:?}"
        );
    }
}

#[test]
fn quantized_scene_export_composes_rotation_and_scale() {
    let mesh = Arc::new(make_box(2.0, 1.0, 0.5, 2));
    let trs = Trs::from_translation_rot_deg_scale(
        Vec3::new(1.0, 2.0, 3.0),
        Vec3::new(30.0, 45.0, 60.0),
        Vec3::new(2.0, 1.0, 0.5),
    );
    let nodes = [SceneExportNode {
        name: "rotated",
        group: None,
        mesh: &mesh,
        trs,
    }];
    let plain = write_scene_glb_bytes_with_options(&nodes, Unit::Meter, GlbSceneOptions::default())
        .expect("plain scene GLB");
    let small = write_scene_glb_bytes_with_options(
        &nodes,
        Unit::Meter,
        GlbSceneOptions {
            quantize: true,
            ..Default::default()
        },
    )
    .expect("quantized scene GLB");

    let (plain_size, _, plain_wt) = bounds(&plain);
    let (quant_size, _, quant_wt) = bounds(&small);
    assert!(plain_wt && quant_wt);
    for (a, b) in plain_size.iter().zip(&quant_size) {
        assert!(
            (a - b).abs() < 1e-3,
            "rotated bounds {plain_size:?} vs {quant_size:?}"
        );
    }
}
