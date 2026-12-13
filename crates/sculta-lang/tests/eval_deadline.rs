//! `Scene::eval_deadline`: an opt-in, cooperative wall-clock budget for script evaluation.

use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};
use std::time::{Duration, Instant};

#[test]
fn expired_deadline_stops_both_dialects_and_rolls_back() {
    for (dialect, script) in [
        (Dialect::Pipe, "a = box(1, 1, 1)\nb = box(2, 2, 2)"),
        (Dialect::Compact, "new a box 1 1 1\nnew b box 2 2 2"),
    ] {
        let mut scene = Scene::new();
        scene.eval_deadline = Some(Instant::now());
        let err = eval_script(&mut scene, dialect, script).unwrap_err();
        assert_eq!(err, "line 1: script exceeds evaluation time limit");
        assert!(
            scene.part_names().is_empty(),
            "failed script must roll back"
        );

        // No deadline (the default) and a distant one both leave evaluation alone.
        scene.eval_deadline = None;
        assert!(eval_script(&mut scene, dialect, script).unwrap().ok);
        scene.eval_deadline = Some(Instant::now() + Duration::from_secs(600));
        assert!(eval_script(&mut scene, dialect, script).unwrap().ok);
    }
}

#[test]
fn deadline_is_polled_inside_a_long_statement() {
    // One statement: the per-statement check passes, the per-expression checks must stop it.
    let mut scene = Scene::new();
    scene.eval_deadline = Some(Instant::now() + Duration::from_millis(30));
    let script =
        "p = [union([sphere(1, segs=48, at=(i*0.7, j*3, 0)) for i in range(12)]) for j in range(40)]";
    let err = eval_script(&mut scene, Dialect::Pipe, script).unwrap_err();
    assert!(
        err.contains("script exceeds evaluation time limit"),
        "err={err}"
    );
}
