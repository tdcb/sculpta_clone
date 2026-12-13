//! Tests for `make_helical_gear`: a spur gear profile turned along Z by its helix angle, with only
//! the tooth flanks split into layers.

use sculta_core::primitives::{make_gear, make_helical_gear};
use sculta_core::{MeshInvariants, PolyMesh};

fn has_vertex_near(m: &PolyMesh, x: f64, y: f64, z: f64) -> bool {
    m.verts
        .iter()
        .any(|v| (v.x - x).abs() < 1e-9 && (v.y - y).abs() < 1e-9 && (v.z - z).abs() < 1e-12)
}

#[test]
fn a_helical_gear_turns_its_teeth_by_the_helix_angle_at_the_pitch_circle() {
    // 20 teeth, module 2: pitch radius 20, tip radius 22. Height 10, helix 15 degrees.
    let m = make_helical_gear(20, 2.0, 10.0, 20.0, 0.0, 15.0, 1).expect("helical gear");
    let inv = MeshInvariants::compute(&m);
    assert!(inv.watertight && inv.consistent_winding, "{inv:?}");
    assert_eq!((inv.non_manifold_edges, inv.components, inv.genus), (0, 1, 0));

    // Across the face width the teeth turn by h * tan(helix) / r_pitch, centred on the mid-plane;
    // a positive helix is right-handed: the top face is turned counter-clockwise seen from +Z.
    let half_turn = 0.5 * 10.0 * 15f64.to_radians().tan() / 20.0;
    for (z, a) in [(5.0, half_turn), (-5.0, -half_turn)] {
        assert!(
            has_vertex_near(&m, 22.0 * a.cos(), 22.0 * a.sin(), z),
            "tooth 0 tip not at {a} rad on z = {z}"
        );
    }

    // The flanks are split into layers along Z only: far fewer triangles than deform("twist").
    let plain = MeshInvariants::compute(&make_gear(20, 2.0, 10.0, 20.0, 0.0, 1).expect("spur gear"));
    assert!(
        inv.tris > plain.tris && inv.tris <= 4 * plain.tris,
        "{} triangles, spur gear has {}",
        inv.tris,
        plain.tris
    );

    // Turning each cross-section does not change its area, so the volume stays the spur gear's.
    assert!(
        (inv.volume - plain.volume).abs() < 1e-3 * plain.volume,
        "{} vs {}",
        inv.volume,
        plain.volume
    );
}

#[test]
fn opposite_hands_and_a_bore() {
    let right = make_helical_gear(16, 1.5, 8.0, 20.0, 3.0, 20.0, 1).expect("right hand");
    let left = make_helical_gear(16, 1.5, 8.0, 20.0, 3.0, -20.0, 1).expect("left hand");
    for m in [&right, &left] {
        let inv = MeshInvariants::compute(m);
        assert!(inv.watertight && inv.consistent_winding, "{inv:?}");
        assert_eq!((inv.non_manifold_edges, inv.components, inv.genus), (0, 1, 1));
    }
    // The left-hand gear is the right-hand one mirrored in the XZ plane.
    for v in &right.verts {
        assert!(has_vertex_near(&left, v.x, -v.y, v.z), "no mirror of {v:?}");
    }
}

#[test]
fn helix_zero_is_the_spur_gear_and_bad_angles_are_errors() {
    let spur = make_gear(12, 1.0, 3.0, 20.0, 0.0, 1).expect("spur");
    let zero = make_helical_gear(12, 1.0, 3.0, 20.0, 0.0, 0.0, 1).expect("helix 0");
    assert_eq!(spur.verts, zero.verts);
    assert_eq!(spur.faces.len(), zero.faces.len());

    for (helix, msg) in [
        (60.0, "gear: helix must be in -45..=45 degrees (got 60)"),
        (f64::NAN, "gear: helix must be in -45..=45 degrees (got NaN)"),
    ] {
        assert_eq!(
            make_helical_gear(12, 1.0, 3.0, 20.0, 0.0, helix, 1).expect_err("bad helix"),
            msg
        );
    }
}
