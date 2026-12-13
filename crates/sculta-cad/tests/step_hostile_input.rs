//! Regression tests for tiny STEP inputs that used to exhaust memory or CPU:
//! 1. `B_SPLINE_SURFACE_WITH_KNOTS` knot multiplicities are validated before the knot vector is expanded
//! 2. the styled-item colour search visits each entity once instead of once per reference path

use sculta_cad::{import_step_bytes, inspect_step_bytes, NurbsSurface};
use sculta_core::math::Vec3;
use std::time::{Duration, Instant};

/// Large enough that expanding it cannot be attempted: the allocation size overflows.
const HUGE_MULT: usize = 1 << 62;

fn bilinear_net() -> Vec<Vec<Vec3>> {
    vec![
        vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)],
        vec![Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0)],
    ]
}

fn step_file(data: &str) -> String {
    format!(
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n{data}ENDSEC;\nEND-ISO-10303-21;\n"
    )
}

#[test]
fn step_knot_multiplicities_are_validated_before_expansion() {
    let knots = [0.0, 1.0];
    let ok =
        NurbsSurface::from_step_knots(1, 1, &[2, 2], &knots, &[2, 2], &knots, bilinear_net(), None)
            .unwrap();
    assert_eq!(ok.knots_u, vec![0.0, 0.0, 1.0, 1.0]);
    assert_eq!(ok.knots_v, vec![0.0, 0.0, 1.0, 1.0]);

    for (mults_u, mults_v) in [
        // Oversized multiplicity in either direction.
        ([HUGE_MULT, 2], [2, 2]),
        ([2, 2], [2, HUGE_MULT]),
        // Sum matches the control net, but one multiplicity exceeds degree + 1.
        ([3, 1], [2, 2]),
        // Zero multiplicity.
        ([0, 2], [2, 2]),
        // Valid multiplicities whose sum does not match control points + degree + 1.
        ([2, 1], [2, 2]),
    ] {
        let err = NurbsSurface::from_step_knots(
            1,
            1,
            &mults_u,
            &knots,
            &mults_v,
            &knots,
            bilinear_net(),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("STEP knot multiplicities"),
            "unexpected error for {mults_u:?} / {mults_v:?}: {err}"
        );
    }

    // A degree taken from the file must not be able to justify a huge knot vector either.
    let err = NurbsSurface::from_step_knots(
        HUGE_MULT - 3,
        1,
        &[HUGE_MULT, 0],
        &knots,
        &[2, 2],
        &knots,
        bilinear_net(),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("invalid NURBS degree"), "{err}");
}

#[test]
fn step_import_rejects_oversized_knot_multiplicity_without_expanding_it() {
    let step = step_file(&format!(
        "#1=CARTESIAN_POINT('',(0.,0.,0.));\n\
         #2=CARTESIAN_POINT('',(0.,1.,0.));\n\
         #3=CARTESIAN_POINT('',(1.,0.,0.));\n\
         #4=CARTESIAN_POINT('',(1.,1.,0.));\n\
         #5=B_SPLINE_SURFACE_WITH_KNOTS('',1,1,((#1,#2),(#3,#4)),.UNSPECIFIED.,.F.,.F.,.F.,({HUGE_MULT},2),(2,2),(0.,1.),(0.,1.),.UNSPECIFIED.);\n"
    ));
    let err = import_step_bytes(step.as_bytes()).unwrap_err().to_string();
    assert!(err.contains("no importable solids or surfaces"), "{err}");

    // The same surface with sane multiplicities still imports.
    let valid = step.replace(&format!("({HUGE_MULT},2)"), "(2,2)");
    let imported = import_step_bytes(valid.as_bytes()).unwrap();
    assert_eq!(imported.scene.part_names(), vec!["nurbs_5".to_string()]);
}

#[test]
fn step_colour_search_does_not_revisit_repeated_references() {
    // Nine levels that each reference the next level ten times: 10^9 paths, ten entities.
    let fanout = 10;
    let mut data = format!(
        "#1=PRESENTATION_STYLE_ASSIGNMENT(({}));\n",
        vec!["#2"; fanout].join(",")
    );
    for id in 2..=9 {
        let refs = vec![format!("#{}", id + 1); fanout].join(",");
        data.push_str(&format!("#{id}=X(({refs}));\n"));
    }
    data.push_str("#20=STYLED_ITEM('',(#1),#30);\n");
    let step = step_file(&data);

    let start = Instant::now();
    let summary = inspect_step_bytes(step.as_bytes()).unwrap();
    assert!(summary.colors.is_empty());
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "colour search took {:?} on a {}-byte file",
        start.elapsed(),
        step.len()
    );
}

#[test]
fn step_colour_search_still_finds_colour_behind_a_shared_reference() {
    // #2 is first reached through the detour #10 -> #11 -> #2, from where the colour lies
    // beyond the depth limit; the direct reference #1 -> #2 must still resolve it.
    let mut data = String::from(
        "#1=PRESENTATION_STYLE_ASSIGNMENT((#10,#2));\n\
         #10=X(#11);\n\
         #11=X(#2);\n",
    );
    for id in 2..=7 {
        data.push_str(&format!("#{id}=X(#{});\n", id + 1));
    }
    data.push_str("#8=X(#9);\n#9=COLOUR_RGB('teal',0.1,0.5,0.5);\n");
    data.push_str("#20=STYLED_ITEM('',(#1),#30);\n#21=STYLED_ITEM('',(#1),#31);\n");
    let summary = inspect_step_bytes(step_file(&data).as_bytes()).unwrap();
    assert_eq!(summary.colors.len(), 1);
    assert_eq!(summary.colors[0].name, "teal");
    assert_eq!(summary.colors[0].rgb, [0.1, 0.5, 0.5]);
}
