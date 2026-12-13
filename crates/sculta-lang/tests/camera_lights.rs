//! `camera(...)` and `light(...)` declare the script's shot: one glTF camera and any number of
//! punctual lights, written into `.glb` exports.

use sculta_core::{LightKind, Scene};
use sculta_lang::{eval_script, Dialect, SPEC_PIPE};

fn scene(src: &str) -> Scene {
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(&mut s, Dialect::Pipe, src).expect("valid script");
    s
}

#[test]
fn a_script_camera_and_lights_reach_the_scene() {
    let s = scene(
        "p = box(1,1,1)\n\
         camera(eye=(4,-5,3), target=(1,0,0.3), fov=35, up=(0,0,1), width=800, height=600)\n\
         light(\"point\", at=(3,2,4), intensity=40, range=10)\n\
         light(\"sun\", dir=(-1,-1,-2), intensity=3)",
    );
    let c = s.camera.expect("camera");
    assert_eq!(c.eye, [4.0, -5.0, 3.0]);
    assert_eq!(c.target, [1.0, 0.0, 0.3]);
    assert_eq!(c.up, [0.0, 0.0, 1.0]);
    assert_eq!(c.fov_y_degrees, Some(35.0));
    assert_eq!(c.ortho_height, None);
    assert_eq!((c.width, c.height), (Some(800), Some(600)));

    assert_eq!(s.lights.len(), 2);
    assert_eq!(s.lights[0].kind, LightKind::Point);
    assert_eq!(s.lights[0].position, [3.0, 2.0, 4.0]);
    assert_eq!(s.lights[0].intensity, 40.0);
    assert_eq!(s.lights[0].range, Some(10.0));
    assert_eq!(s.lights[1].kind, LightKind::Directional);
    assert_eq!(s.lights[1].direction, [-1.0, -1.0, -2.0]);
}

#[test]
fn a_later_camera_replaces_the_earlier_one_and_lights_append() {
    let s = scene(
        "p = box(1,1,1)\n\
         camera(eye=(1,0,0), target=(0,0,0))\n\
         camera(eye=(0,1,0), target=(0,0,0), ortho_height=4)\n\
         light(\"point\")\n\
         light(\"spot\", at=(0,0,5), dir=(0,0,-1), inner=20, outer=40)",
    );
    let c = s.camera.expect("camera");
    assert_eq!(c.eye, [0.0, 1.0, 0.0]);
    assert_eq!(c.fov_y_degrees, None);
    assert_eq!(c.ortho_height, Some(4.0));
    assert_eq!(s.lights.len(), 2);
    assert_eq!(s.lights[1].kind, LightKind::Spot);
    assert_eq!(s.lights[1].inner_cone_angle, Some(20.0));
    assert_eq!(s.lights[1].outer_cone_angle, Some(40.0));
}

#[test]
fn camera_and_light_check_their_arguments() {
    for (src, want) in [
        ("camera()", "missing eye"),
        ("camera(eye=(1,2,3))", "missing target"),
        ("camera(eye=(1,2,3), target=(1,2,3))", "eye->target"),
        ("camera(eye=(1,2,3), target=(0,0,0), up=(0,0,0))", "up"),
        ("camera(eye=(1,2,3), target=(0,0,0), fov=200)", "fov"),
        (
            "camera(eye=(1,2,3), target=(0,0,0), fov=35, ortho_height=2)",
            "not both",
        ),
        (
            "camera(eye=(1,2,3), target=(0,0,0), width=800)",
            "width and height",
        ),
        ("light()", "missing light type"),
        ("light(\"laser\")", "unknown light type"),
        ("light(\"spot\", inner=60, outer=45)", "cone"),
        ("light(\"point\", intensity=-1)", "intensity"),
        ("light(\"point\", range=-2)", "range"),
    ] {
        let mut s = Scene::new();
        let e = eval_script(&mut s, Dialect::Pipe, src).expect_err(src);
        assert!(e.contains(want), "{src} -> {e}");
    }
}

#[test]
fn a_checkpoint_rollback_restores_the_shot() {
    let s = scene(
        "p = box(1,1,1)\n\
         checkpoint(\"before\")\n\
         camera(eye=(1,1,1), target=(0,0,0))\n\
         light(\"point\", intensity=2)\n\
         rollback(\"before\")",
    );
    assert!(s.camera.is_none(), "camera rolled back");
    assert!(s.lights.is_empty(), "lights rolled back");
}

#[test]
fn the_language_spec_advertises_the_shot_statements() {
    assert!(SPEC_PIPE.contains("camera(eye"), "{SPEC_PIPE}");
    assert!(SPEC_PIPE.contains("light(\"point\""), "{SPEC_PIPE}");
}
