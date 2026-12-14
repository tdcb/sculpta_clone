use sculta_core::curves::make_extrude_2d_with_holes;
use sculta_core::MeshInvariants;

fn square(cx: f64, cy: f64, r: f64) -> Vec<(f64, f64)> {
    vec![
        (cx - r, cy - r),
        (cx + r, cy - r),
        (cx + r, cy + r),
        (cx - r, cy + r),
    ]
}

#[test]
fn invalid_hole_loops_are_rejected_instead_of_returning_corrupt_solids() {
    let outer = square(0.0, 0.0, 2.0);
    let cases = [
        ("outside", vec![square(3.0, 0.0, 0.5)]),
        (
            "overlapping",
            vec![square(-0.5, 0.0, 0.75), square(0.5, 0.0, 0.75)],
        ),
        ("touching outer", vec![square(1.5, 0.0, 0.5)]),
        (
            "nested",
            vec![square(0.0, 0.0, 1.0), square(0.0, 0.0, 0.25)],
        ),
        ("degenerate", vec![vec![(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]]),
        (
            "self-intersecting",
            vec![vec![(-0.5, -0.5), (0.5, 0.5), (-0.5, 0.5), (0.5, -0.5)]],
        ),
    ];
    for (name, holes) in cases {
        let result = make_extrude_2d_with_holes(&outer, &holes, 0.0, 1.0, 1);
        assert!(result.is_err(), "{name} must be rejected: {result:?}");
    }
}

#[test]
fn invalid_outer_loops_are_rejected() {
    let cases = [
        (
            "self-intersecting",
            vec![(0.0, 0.0), (3.0, 3.0), (0.0, 3.0), (2.0, 0.0), (3.0, 0.0)],
        ),
        ("degenerate", vec![(-1.0, -1.0), (1.0, 1.0), (2.0, 2.0)]),
        (
            "repeated",
            vec![(-1.0, -1.0), (1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)],
        ),
        (
            "non-finite",
            vec![(-1.0, -1.0), (1.0, -1.0), (f64::NAN, 1.0), (-1.0, 1.0)],
        ),
    ];
    for (name, outer) in cases {
        let result = make_extrude_2d_with_holes(&outer, &[], 0.0, 1.0, 1);
        assert!(result.is_err(), "{name} must be rejected: {result:?}");
    }
    assert!(make_extrude_2d_with_holes(&square(0.0, 0.0, 1.0), &[], f64::NAN, 1.0, 1).is_err());
}

#[test]
fn valid_concave_and_collinear_loops_still_produce_exact_solids() {
    let outer = vec![
        (0.0, 0.0),
        (3.0, 0.0),
        (3.0, 1.0),
        (1.0, 1.0),
        (1.0, 3.0),
        (0.0, 3.0),
    ];
    let hole = vec![(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)];
    let mesh = make_extrude_2d_with_holes(&outer, &[hole], 0.0, 2.0, 1).unwrap();
    let inv = MeshInvariants::compute(&mesh);
    assert!(inv.is_valid_solid(), "{inv:?}");
    assert!((inv.volume - 9.5).abs() < 1e-9, "{inv:?}");

    let collinear = vec![
        (-1.0, -1.0),
        (0.0, -1.0),
        (1.0, -1.0),
        (1.0, 1.0),
        (-1.0, 1.0),
    ];
    let mesh = make_extrude_2d_with_holes(&collinear, &[], 1.0, 0.0, 2).unwrap();
    let inv = MeshInvariants::compute(&mesh);
    assert!(inv.is_valid_solid(), "{inv:?}");
    assert!((inv.volume - 4.0).abs() < 1e-9, "{inv:?}");
}
