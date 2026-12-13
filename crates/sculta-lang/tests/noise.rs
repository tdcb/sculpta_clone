//! Smooth seeded `noise(x, y, z, seed)` in Sculta-Pipe expressions.
//!
//! The same seed and position always give the same number (there is no generator state), the value
//! stays in `[0, 1]`, and it changes smoothly with position instead of jumping like `rand`.
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

fn run(src: &str) -> Result<Scene, String> {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src)?;
    Ok(s)
}

/// Value of one expression, read back as the scalar `v`.
fn num(expr: &str) -> f64 {
    let s = run(&format!("v = {expr}")).unwrap_or_else(|e| panic!("{expr}: {e}"));
    s.get_scalar("v").unwrap_or_else(|| panic!("{expr}: no scalar"))
}

/// Compares bit patterns, so `-0.0` never passes for `0.0`.
fn assert_num(expr: &str, want: f64) {
    let got = num(expr);
    assert_eq!(got.to_bits(), want.to_bits(), "{expr} = {got:?}, want {want:?}");
}

fn err(src: &str) -> String {
    match run(src) {
        Ok(_) => panic!("expected an error from: {src}"),
        Err(e) => e,
    }
}

#[test]
fn noise_is_the_same_for_the_same_arguments() {
    for expr in ["noise(0.3, 0.7)", "noise(-2.5, 4.25, 8.125)", "noise(12.5, -3.5, 0.25, 99)"] {
        assert_num(expr, num(expr));
    }
    // No generator state: call order and unrelated work do not change the value.
    let a = run("a = noise(5.25, 3.5)\nb = noise(1.5, 2.5)").unwrap();
    let b = run("x = noise(9.5, 9.5)\nb = noise(1.5, 2.5)\na = noise(5.25, 3.5)").unwrap();
    assert_eq!(a.get_scalar("a").map(f64::to_bits), b.get_scalar("a").map(f64::to_bits));
    assert_eq!(a.get_scalar("b").map(f64::to_bits), b.get_scalar("b").map(f64::to_bits));
}

#[test]
fn noise_changes_with_the_seed() {
    let differs = (0..16)
        .filter(|i| {
            let x = *i as f64 * 0.37 - 2.0;
            num(&format!("noise({x}, 0.5, seed=1)")).to_bits()
                != num(&format!("noise({x}, 0.5, seed=2)")).to_bits()
        })
        .count();
    assert_eq!(differs, 16);
}

#[test]
fn noise_stays_within_the_unit_interval() {
    for seed in [0i64, 1, 7, -3, 4294967296] {
        for i in 0..40 {
            let x = i as f64 * 0.37 - 5.0;
            let y = i as f64 * -0.61 + 2.0;
            let z = i as f64 * 0.13;
            let v = num(&format!("noise({x}, {y}, {z}, {seed})"));
            assert!((0.0..=1.0).contains(&v), "noise({x}, {y}, {z}, {seed}) = {v}");
        }
    }
}

#[test]
fn noise_is_smooth_between_neighbours() {
    // A hundredth of a unit at a time: a smooth field moves by a small bounded amount, where rand
    // would jump across the whole interval. The bound holds on every target because noise uses
    // only + - * and floor.
    let step = 0.01;
    let mut prev = [
        num("noise(-3.0, 0.5, 0.25)"),
        num("noise(0.5, -3.0, 0.25)"),
        num("noise(0.5, 0.25, -3.0)"),
    ];
    for i in 0..600 {
        let t = -3.0 + (i + 1) as f64 * step;
        let now = [
            num(&format!("noise({t}, 0.5, 0.25)")),
            num(&format!("noise(0.5, {t}, 0.25)")),
            num(&format!("noise(0.5, 0.25, {t})")),
        ];
        for axis in 0..3 {
            let jump = (now[axis] - prev[axis]).abs();
            assert!(jump <= 0.05, "axis {axis} at {t}: jump {jump} over {step}");
        }
        prev = now;
    }
}

#[test]
fn noise_on_the_whole_number_grid_is_not_a_constant_half() {
    // Plain Perlin is exactly zero on lattice points, which maps to 0.5 everywhere. Fixed offsets
    // move the grid off the lattice.
    let values: Vec<f64> =
        (0..4).flat_map(|x| (0..4).map(move |y| num(&format!("noise({x}, {y})")))).collect();
    assert!(values.iter().any(|v| (v - 0.5).abs() > 0.01), "{values:?}");
    let first = values[0].to_bits();
    assert!(values.iter().any(|v| v.to_bits() != first), "{values:?}");
}

#[test]
fn noise_defaults_and_keywords_match_the_positional_form() {
    assert_num("noise(0.5)", num("noise(0.5, 0, 0, 0)"));
    assert_num("noise(0.5, 0.25)", num("noise(0.5, 0.25, 0)"));
    assert_num("noise(0.5, 0.25, 0.75)", num("noise(0.5, 0.25, 0.75, 0)"));
    assert_num("noise(x=0.5, y=0.25, z=0.75, seed=3)", num("noise(0.5, 0.25, 0.75, 3)"));
    assert_num("noise(0.5, seed=3)", num("noise(0.5, 0, 0, 3)"));
}

#[test]
fn the_language_spec_advertises_noise() {
    assert!(sculta_lang::SPEC_PIPE.contains("noise(x,y=0,z=0,seed=0)"));
}

#[test]
fn noise_is_reserved_and_checks_its_arguments_like_rand() {
    assert_eq!(err("def noise(x) = x"), "line 1: cannot redefine built-in 'noise'");
    // A variable or part can still be named noise; a call reaches the built-in.
    assert_eq!(run("noise = 2\nv = noise(noise) * 0 + noise").unwrap().get_scalar("v"), Some(2.0));
    assert_eq!(err("v = noise()"), "line 1: noise(): missing argument 'x' (pos 0)");
    assert_eq!(
        err("v = noise(1, 2, 3, 4, 5)"),
        "line 1: noise(): takes at most 4 positional argument(s), got 5; keywords: x, y, z, seed"
    );
    assert_eq!(
        err("v = noise(1, w=2)"),
        "line 1: noise(): unknown keyword argument 'w' — did you mean 'x'? (valid: x, y, z, seed)"
    );
    assert_eq!(err("v = noise(\"a\")"), "line 1: noise(): expected number");
    let rejected = "line 1: noise(): seed must be a whole number from -2^32 to 2^32, such as a loop index or a literal seed";
    assert_eq!(err("v = noise(0.5, seed=0.5)"), rejected);
    assert_eq!(err("v = noise(0.5, 0, 0, 4294967297)"), rejected);
    // Only the seed follows rand's whole-number rule; positions are any finite number.
    assert!((0.0..=1.0).contains(&num("noise(-0.5, 0.5, 0.25, 1)")));
    assert!((0.0..=1.0).contains(&num("noise(0.5, 0.5, 0.5, -4294967296)")));
}
