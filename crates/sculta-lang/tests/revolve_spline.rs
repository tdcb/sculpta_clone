use sculta_core::{MeshInvariants, Scene};
use sculta_lang::{eval_script, Dialect};

fn strict_solid(expr: &str) -> MeshInvariants {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let observation = eval_script(&mut scene, Dialect::Pipe, &format!("part = {expr}"))
        .unwrap_or_else(|err| panic!("{expr}: {err}"));
    assert!(observation.ok, "{}", observation.text);
    let invariants = MeshInvariants::compute(scene.get_part("part").expect("part was created"));
    assert!(invariants.watertight, "{expr}: {invariants:?}");
    assert_eq!(invariants.non_manifold_edges, 0);
    assert_eq!(invariants.boundary_edges, 0);
    invariants
}

#[test]
fn issue_340_bottle_uses_sampled_spline_profile() {
    let points =
        "[(38,180),(37,200),(33,220),(26,238),(16,252),(14.5,262),(14.5,278),(16,284),(16,290)]";
    let spline = strict_solid(&format!("revolve(spline({points}))"));
    let polyline = strict_solid(&format!("revolve({points})"));
    // The issue's full bottle volume includes the cylindrical base below z=180.
    let base = strict_solid("cyl(38, 180)");
    assert!((1_050_000.0..1_110_000.0).contains(&(base.volume + spline.volume)));
    assert!(
        (255_000.0..258_000.0).contains(&spline.volume),
        "{}",
        spline.volume
    );
    assert!(
        (spline.volume - polyline.volume).abs() > 1_000.0,
        "spline={}, polyline={}",
        spline.volume,
        polyline.volume
    );
}

#[test]
fn revolve_accepts_xy_and_xz_curve_profiles() {
    let xy = strict_solid("revolve(bspline([(38,180,0),(33,220,0),(16,252,0),(16,290,0)]))");
    let xy_pairs = strict_solid("revolve(bspline([(38,180),(33,220),(16,252),(16,290)]))");
    assert!((xy.volume - xy_pairs.volume).abs() < 1e-6);

    let xz = strict_solid("revolve(bezier([(10,0,0),(15,0,10),(10,0,20)]))");
    let xz_pairs = strict_solid("revolve(bezier([(10,0),(15,10),(10,20)]))");
    assert!((xz.volume - xz_pairs.volume).abs() < 1e-6);

    let weighted = strict_solid(
        "revolve(profile=nurbs(pts=[(10,0),(15,10),(10,20)], deg=2, weights=[1,2,1]))",
    );
    assert!(weighted.volume > xz.volume);
}

#[test]
fn nonplanar_bspline_remains_usable_as_a_3d_path() {
    let path = "bspline([(0,0,0), (1,1,0), (2,0,1), (3,1,2)])";
    strict_solid(&format!("tube({path}, r=0.01)"));

    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let error = eval_script(
        &mut scene,
        Dialect::Pipe,
        &format!("part = revolve({path})"),
    )
    .expect_err("non-planar profile must fail");
    assert!(
        error.contains("expected 2D (r, z) pairs or a planar"),
        "{error}"
    );
}

#[test]
fn curves_reject_mixed_control_point_dimensions() {
    let mut scene = Scene::new();
    for (curve, points) in [
        ("spline", "[(10,0),(15,0,10),(10,20)]"),
        ("bezier", "[(10,0,0),(15,10),(10,0,20)]"),
    ] {
        let error = eval_script(
            &mut scene,
            Dialect::Pipe,
            &format!("part = revolve({curve}({points}))"),
        )
        .expect_err("mixed dimensions must fail");
        assert!(
            error.contains("cannot mix 2D and 3D control points"),
            "{error}"
        );
    }
}

#[test]
fn revolve_rejects_negative_radii_in_both_modes() {
    for strict in [true, false] {
        let mut scene = Scene::new();
        scene.strict_manifold = strict;
        let error = eval_script(
            &mut scene,
            Dialect::Pipe,
            "part = revolve(bspline([(-10,0,0),(15,10,0),(10,20,0)]))",
        )
        .expect_err("a projected negative radius must fail");
        assert!(error.contains("negative radius"), "{error}");
    }
}

#[test]
fn spline_2d_extrude2d_flat_profile_and_hint_parity() {
    let extr = strict_solid("extrude2d(spline([(0,0),(10,0),(10,10),(0,10)]), 0, 5)");
    assert!(extr.volume > 200.0, "{}", extr.volume);

    let mut strict_flat = Scene::new();
    strict_flat.strict_manifold = true;
    assert!(
        eval_script(
            &mut strict_flat,
            Dialect::Pipe,
            "part = revolve(bspline([(10,0,0),(15,0,0),(20,0,0)]))",
        )
        .is_err()
    );

    let mut bad = Scene::new();
    let err = eval_script(&mut bad, Dialect::Pipe, "pts = spline(123)")
        .expect_err("non-list points must fail");
    assert!(
        err.contains("expected list of 2D (x, y) or 3D (x, y, z) control points"),
        "{err}"
    );
    assert!(
        err.contains("(usage: nurbs(points2d_or_3d, degree=3, segs=32, weights=))"),
        "{err}"
    );

    let mut clamped = Scene::new();
    clamped.strict_manifold = true;
    let obs = eval_script(
        &mut clamped,
        Dialect::Pipe,
        "part = revolve(spline([(10,0),(15,10),(10,20)], segs=200))",
    )
    .unwrap();
    assert!(
        obs.warnings.iter().any(|w| w.contains("segs=200 clamped to 128")),
        "{:?}",
        obs.warnings
    );
}
