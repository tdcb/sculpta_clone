//! `gear(..., helix=)` in Sculta-Pipe.

use sculta_core::{MeshInvariants, Scene};
use sculta_lang::{eval_script, Dialect};

#[test]
fn gear_takes_a_helix_angle() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(
        &mut s,
        Dialect::Pipe,
        "units(\"mm\")\ng = gear(20, module=2, h=10, helix=15)\nspur = gear(20, module=2, h=10, at=(60, 0, 0))",
    )
    .expect("helical gear in pipe");
    let g = MeshInvariants::compute(s.get_part("g").expect("g"));
    let spur = MeshInvariants::compute(s.get_part("spur").expect("spur"));
    assert!(g.watertight);
    assert!(
        g.tris > spur.tris && g.tris <= 4 * spur.tris,
        "{} vs {}",
        g.tris,
        spur.tris
    );

    let mut s = Scene::new();
    let e = eval_script(&mut s, Dialect::Pipe, "g = gear(20, module=2, h=10, helix=60)")
        .expect_err("helix 60");
    assert!(
        e.contains("gear: helix must be in -45..=45 degrees (got 60)"),
        "{e}"
    );
}
