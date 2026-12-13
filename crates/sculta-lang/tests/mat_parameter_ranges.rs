//! `mat()` parameter ranges. Every PBR field on `Material` documents a range, but `mat` used to
//! clamp out-of-range values without a word. The worst case was `emissive_strength=-7`: the clamp
//! made `has_emissive()` false, so the whole emissive channel was dropped and a script asking for
//! a red emissive part silently got a non-emissive one.
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

fn run(src: &str) -> Result<Scene, String> {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src)?;
    Ok(s)
}

fn err(src: &str) -> String {
    match run(src) {
        Ok(_) => panic!("expected an error from: {src}"),
        Err(e) => e,
    }
}

fn assert_ok(src: &str) {
    if let Err(e) = run(src) {
        panic!("{src}: {e}");
    }
}

#[test]
fn out_of_range_scalars_are_rejected() {
    assert_eq!(
        err(r#"box(1,1,1) | mat("m", roughness=-1)"#),
        "line 1: | mat(): mat: roughness must be finite and in 0..=1 (got -1)"
    );
    assert_eq!(
        err(r#"box(1,1,1) | mat("m", metallic=5)"#),
        "line 1: | mat(): mat: metallic must be finite and in 0..=1 (got 5)"
    );
    assert_eq!(
        err(r#"box(1,1,1) | mat("m", alpha=2)"#),
        "line 1: | mat(): mat: alpha must be finite and in 0..=1 (got 2)"
    );
    assert_eq!(
        err(r#"box(1,1,1) | mat("m", transmission=9)"#),
        "line 1: | mat(): mat: transmission must be finite and in 0..=1 (got 9)"
    );
    assert_eq!(
        err(r#"box(1,1,1) | mat("m", ior=0)"#),
        "line 1: | mat(): mat: ior must be finite and in 1..=3 (got 0)"
    );
}

#[test]
fn out_of_range_color_and_emissive_components_are_rejected() {
    assert_eq!(
        err(r#"box(1,1,1) | mat("m", color=(2,0,0))"#),
        "line 1: | mat(): mat: color components must be finite and in 0..=1 (r=2, g=0, b=0)"
    );
    assert_eq!(
        err(r#"box(1,1,1) | mat("m", emissive=(5,-3,0.5))"#),
        "line 1: | mat(): mat: emissive components must be finite and in 0..=1 (r=5, g=-3, b=0.5)"
    );
}

#[test]
fn a_negative_emissive_strength_is_rejected_rather_than_dropping_the_channel() {
    assert_eq!(
        err(r#"box(1,1,1) | mat("m", emissive=(1,0,0), emissive_strength=-7)"#),
        "line 1: | mat(): mat: emissive_strength must be finite and >= 0 (got -7)"
    );
}

#[test]
fn a_valid_emissive_material_still_reports_emissive() {
    let s = run(r#"lamp = box(1,1,1) | mat("lamp", emissive=(1,0,0), emissive_strength=2)"#)
        .unwrap_or_else(|e| panic!("{e}"));
    let mesh = s.get_part("lamp").unwrap_or_else(|e| panic!("{e}"));
    let mat = mesh.materials.first().unwrap_or_else(|| panic!("no material"));
    assert!(mat.has_emissive(), "emissive channel was dropped");
}

#[test]
fn range_endpoints_are_accepted() {
    assert_ok(r#"box(1,1,1) | mat("m", color=(0,0,0), metallic=0, roughness=0, alpha=0, ior=1, transmission=0, emissive_strength=0)"#);
    assert_ok(r#"box(1,1,1) | mat("m", color=(1,1,1), metallic=1, roughness=1, alpha=1, ior=3, transmission=1)"#);
}

#[test]
fn values_just_outside_a_range_are_rejected() {
    assert_eq!(
        err(r#"box(1,1,1) | mat("m", roughness=1.0001)"#),
        "line 1: | mat(): mat: roughness must be finite and in 0..=1 (got 1.0001)"
    );
    assert_eq!(
        err(r#"box(1,1,1) | mat("m", ior=3.001)"#),
        "line 1: | mat(): mat: ior must be finite and in 1..=3 (got 3.001)"
    );
}

#[test]
fn defaults_are_unchanged() {
    assert_ok(r#"box(1,1,1) | mat("m")"#);
}
