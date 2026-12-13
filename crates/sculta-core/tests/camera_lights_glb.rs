//! A script's camera and lights travel into GLB export as a glTF camera node and
//! `KHR_lights_punctual` lights; a scene without them exports exactly as before.

use sculta_core::primitives::make_box;
use sculta_core::{CameraSpec, LightKind, LightSpec, Scene};

fn gltf(glb: &[u8]) -> serde_json::Value {
    assert_eq!(&glb[0..4], b"glTF", "not a binary glTF");
    let len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    serde_json::from_slice(&glb[20..20 + len]).expect("glTF JSON chunk")
}

fn scene() -> Scene {
    let mut s = Scene::new();
    s.set_part("a", make_box(1.0, 1.0, 1.0, 1))
        .expect("a box is a valid part");
    s
}

fn camera() -> CameraSpec {
    CameraSpec {
        eye: [4.0, -5.0, 3.0],
        target: [1.0, 0.0, 0.3],
        up: [0.0, 0.0, 1.0],
        fov_y_degrees: Some(35.0),
        ortho_height: None,
        width: Some(800),
        height: Some(600),
    }
}

fn point_light() -> LightSpec {
    LightSpec {
        kind: LightKind::Point,
        position: [3.0, 2.0, 4.0],
        direction: [0.0, 0.0, -1.0],
        color: [1.0, 1.0, 1.0],
        intensity: 40.0,
        range: Some(10.0),
        inner_cone_angle: None,
        outer_cone_angle: None,
    }
}

fn shot_scene() -> Scene {
    let mut s = scene();
    s.set_camera(camera()).expect("valid camera");
    s.add_light(point_light()).expect("valid light");
    s
}

#[test]
fn a_script_camera_and_lights_appear_in_the_exported_glb() {
    let j = gltf(
        &shot_scene()
            .export_scene_glb_bytes(true)
            .expect("GLB export"),
    );
    assert_eq!(j["cameras"][0]["type"], "perspective");
    let yfov = j["cameras"][0]["perspective"]["yfov"]
        .as_f64()
        .expect("yfov");
    assert!((yfov - 35f64.to_radians()).abs() < 1e-12);
    assert_eq!(
        j["extensionsUsed"]
            .as_array()
            .expect("extensionsUsed")
            .iter()
            .filter(|e| e.as_str() == Some("KHR_lights_punctual"))
            .count(),
        1
    );
    assert_eq!(
        j["extensions"]["KHR_lights_punctual"]["lights"][0]["type"],
        "point"
    );
    assert_eq!(
        j["extensions"]["KHR_lights_punctual"]["lights"][0]["intensity"],
        40.0
    );

    let nodes = j["nodes"].as_array().expect("nodes");
    let camera_node = nodes
        .iter()
        .position(|n| n["name"] == "sculta_camera")
        .expect("camera node");
    assert_eq!(nodes[camera_node]["camera"], 0);
    let light_node = nodes
        .iter()
        .position(|n| n["name"] == "sculta_light")
        .expect("light node");
    assert_eq!(
        nodes[light_node]["extensions"]["KHR_lights_punctual"]["light"],
        0
    );

    // Both nodes are part of the default scene, otherwise a viewer never sees them.
    let scene_nodes: Vec<u64> = j["scenes"][0]["nodes"]
        .as_array()
        .expect("scene nodes")
        .iter()
        .map(|v| v.as_u64().expect("node index"))
        .collect();
    assert!(scene_nodes.contains(&(camera_node as u64)));
    assert!(scene_nodes.contains(&(light_node as u64)));
}

#[test]
fn a_scene_without_camera_or_lights_is_unchanged() {
    let j = gltf(&scene().export_scene_glb_bytes(true).expect("GLB export"));
    assert!(j.get("cameras").is_none(), "no camera array");
    assert!(
        j.get("extensions")
            .and_then(|e| e.get("KHR_lights_punctual"))
            .is_none(),
        "no lights extension"
    );
    assert!(
        !j["extensionsUsed"]
            .as_array()
            .is_some_and(|a| a.iter().any(|e| e.as_str() == Some("KHR_lights_punctual"))),
        "the extension is not advertised"
    );
    assert!(
        j["nodes"]
            .as_array()
            .expect("nodes")
            .iter()
            .all(|n| { n.get("camera").is_none() && n.get("extensions").is_none() }),
        "no camera or light nodes were added"
    );
}

#[test]
fn a_single_part_export_carries_the_shot_too() {
    let s = shot_scene();
    let j = gltf(&s.export_part_glb_bytes(Some("a")).expect("part GLB"));
    assert_eq!(j["cameras"][0]["type"], "perspective");
    assert_eq!(
        j["extensions"]["KHR_lights_punctual"]["lights"][0]["type"],
        "point"
    );
}

#[test]
fn clearing_the_shot_removes_it_again() {
    let mut s = shot_scene();
    s.clear_camera();
    s.clear_lights();
    let j = gltf(&s.export_scene_glb_bytes(true).expect("GLB export"));
    assert!(j.get("cameras").is_none());
    assert!(j.get("extensions").is_none());
}

#[test]
fn several_lights_keep_their_own_indexes() {
    let mut s = shot_scene();
    let mut sun = point_light();
    sun.kind = LightKind::Directional;
    sun.direction = [-1.0, -1.0, -2.0];
    sun.range = None;
    s.add_light(sun).expect("valid sun");
    let j = gltf(&s.export_scene_glb_bytes(true).expect("GLB export"));
    let lights = j["extensions"]["KHR_lights_punctual"]["lights"]
        .as_array()
        .expect("lights");
    assert_eq!(lights.len(), 2);
    assert_eq!(lights[0]["type"], "point");
    assert_eq!(lights[1]["type"], "directional");
    let nodes = j["nodes"].as_array().expect("nodes");
    let indices: Vec<u64> = nodes
        .iter()
        .filter(|n| {
            n["name"]
                .as_str()
                .is_some_and(|s| s.starts_with("sculta_light"))
        })
        .map(|n| {
            n["extensions"]["KHR_lights_punctual"]["light"]
                .as_u64()
                .expect("light index")
        })
        .collect();
    assert_eq!(indices, vec![0, 1]);
}
