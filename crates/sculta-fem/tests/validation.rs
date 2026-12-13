//! Verification against closed-form solutions (the same benchmarks FreeCAD's
//! CalculiX cantilever example and SOLIDWORKS' verification problems use).

use sculta_core::math::Vec3;
use sculta_core::{PolyMesh, Scene, Unit};
use sculta_fem::*;

fn bar(lx: f64, ly: f64, lz: f64) -> PolyMesh {
    let mut s = Scene::new();
    s.add_box("b", lx, ly, lz, Vec3::ZERO)
        .expect("box is valid");
    (**s.get_part("b").expect("part was just added")).clone()
}

fn steel() -> FemMaterial {
    get_material("steel").expect("steel is in the library")
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

#[test]
fn axial_bar_matches_fl_over_ea() {
    // 100 x 10 x 10 mm steel bar, 10 kN tension.
    let mesh = bar(100.0, 10.0, 10.0);
    let mut st = StaticStudy::new(steel(), Unit::Millimeter);
    st.resolution = 40;
    st.fixtures.push(Fixture::fixed("left"));
    st.loads.push(Load::Force {
        selector: "right".into(),
        force_n: Vec3::new(10_000.0, 0.0, 0.0),
    });
    let r = st.run(&mesh).unwrap();
    let s = &r.summary;
    assert!(s.converged);
    let e = steel().youngs_modulus_pa;
    let area = 1e-4;
    let delta_mm = 10_000.0 * 0.1 / (e * area) * 1e3;
    // Fixed-end Poisson restraint stiffens slightly; tip displacement within 2 %.
    assert!(
        rel(s.max_displacement_mm, delta_mm) < 0.02,
        "u={} exact={}",
        s.max_displacement_mm,
        delta_mm
    );
    // Mid-span stress is the uniform F/A = 100 MPa.
    let mid = r.mesh.cell_ijk.iter().position(|c| c[0] == 20).unwrap();
    assert!(
        rel(r.element_stress_pa[mid][0], 100e6) < 0.01,
        "sxx={}",
        r.element_stress_pa[mid][0]
    );
    // Reactions balance the load.
    assert!(s.equilibrium_error < 1e-6);
    assert!(rel(s.reaction_force_n[0], -10_000.0) < 1e-6);
}

#[test]
fn cantilever_tip_deflection_matches_timoshenko() {
    // 1 m x 0.1 m x 0.1 m steel cantilever, 1 kN tip load in -Z.
    let mesh = bar(1.0, 0.1, 0.1);
    let mut st = StaticStudy::new(steel(), Unit::Meter);
    st.resolution = 40; // 4 elements through the depth
    st.fixtures.push(Fixture::fixed("left"));
    st.loads.push(Load::Force {
        selector: "right".into(),
        force_n: Vec3::new(0.0, 0.0, -1000.0),
    });
    let r = st.run(&mesh).unwrap();
    let m = steel();
    let i = 0.1f64.powi(4) / 12.0;
    let g = m.youngs_modulus_pa / (2.0 * (1.0 + m.poisson_ratio));
    let bending = 1000.0 / (3.0 * m.youngs_modulus_pa * i);
    let shear = 1000.0 / ((5.0 / 6.0) * g * 0.01);
    let exact_mm = (bending + shear) * 1e3;
    let tip = r.summary.max_displacement_mm;
    // Incompatible-mode hexes: a few % at 4 elements through thickness
    // (plain linear hexes/tets would be 20-40 % too stiff here).
    assert!(rel(tip, exact_mm) < 0.04, "tip={tip} exact={exact_mm}");
    // Bending stress at the extreme fibre mid-span: M c / I = 500 * 0.05 / I = 3 MPa.
    // Element centres sit 0.0375 m from the neutral axis -> 2.25 MPa.
    let mid_top = r
        .mesh
        .cell_ijk
        .iter()
        .position(|c| c[0] == 20 && c[2] == 3 && c[1] == 1)
        .unwrap();
    let sxx = r.element_stress_pa[mid_top][0];
    let expected = 1000.0 * (1.0 - 20.5 / 40.0) * 0.0375 / i;
    assert!(rel(sxx, expected) < 0.03, "sxx={sxx} expected={expected}");
}

#[test]
fn self_weight_reaction_equals_mass_times_g() {
    let mesh = bar(0.2, 0.05, 0.05);
    let mut st = StaticStudy::new(get_material("aluminum").unwrap(), Unit::Meter);
    st.resolution = 24;
    st.fixtures.push(Fixture::fixed("bottom"));
    st.gravity = Some(Vec3::new(0.0, 0.0, -STANDARD_GRAVITY));
    let r = st.run(&mesh).unwrap();
    let w = 0.2 * 0.05 * 0.05 * 2700.0 * STANDARD_GRAVITY;
    assert!(rel(r.summary.reaction_force_n[2], w) < 1e-6);
    assert!(rel(r.summary.mass_kg, 0.2 * 0.05 * 0.05 * 2700.0) < 1e-9);
}

#[test]
fn pressure_resultant_is_p_times_area_into_face() {
    let mesh = bar(0.1, 0.1, 0.02);
    let mut st = StaticStudy::new(steel(), Unit::Meter);
    st.resolution = 20;
    // Symmetry (roller) planes: exact uniaxial compression, lateral expansion free.
    st.fixtures.push(parse_fixture("bottom:z").unwrap());
    st.fixtures.push(parse_fixture("left:x").unwrap());
    st.fixtures.push(parse_fixture("front:y").unwrap());
    st.loads.push(Load::Pressure {
        selector: "top".into(),
        pressure_pa: 1e5,
    });
    let r = st.run(&mesh).unwrap();
    let f = r.summary.loads[0].force_n.unwrap();
    assert!(rel(f[2], -1000.0) < 1e-9, "{f:?}");
    let exact = -1e5 * 0.02 / steel().youngs_modulus_pa;
    let uz_top = (0..r.mesh.n_nodes())
        .filter(|&n| (r.mesh.node_pos[n].z - 0.02).abs() < 1e-9)
        .map(|n| r.node_displacement_m(n).z);
    for uz in uz_top {
        assert!(rel(uz, exact) < 1e-6, "uz={uz} exact={exact}");
    }
    assert!(rel(r.summary.max_von_mises_mpa, 0.1) < 1e-6);
}

#[test]
fn unrestrained_body_is_reported_not_solved() {
    let mut s = Scene::new();
    s.add_box("a", 1.0, 0.2, 0.2, Vec3::ZERO).unwrap();
    s.add_box("b", 1.0, 0.2, 0.2, Vec3::new(0.0, 1.0, 0.0))
        .unwrap();
    let mut mesh = (**s.get_part("a").unwrap()).clone();
    mesh.append_mesh(s.get_part("b").unwrap());
    let mut st = StaticStudy::new(steel(), Unit::Meter);
    st.resolution = 30;
    st.fixtures.push(Fixture::fixed("x<0.01"));
    // Fix only the left end faces of both bodies: fine.
    st.loads.push(Load::Force {
        selector: "right".into(),
        force_n: Vec3::new(0.0, 0.0, -10.0),
    });
    assert!(st.run(&mesh).is_ok());
    // A z-only roller leaves x/y rigid-body motion.
    st.fixtures = vec![Fixture {
        selector: "left".into(),
        axes: [false, false, true],
    }];
    match st.run(&mesh) {
        Err(FemError::Unstable(msg)) => assert!(msg.contains("xy"), "{msg}"),
        other => panic!(
            "expected unstable, got {:?}",
            other.map(|r| r.summary.max_displacement_mm)
        ),
    }
}

#[test]
fn script_tags_and_units_drive_the_study() {
    let src = r#"
units("mm")
bracket = box(120, 20, 10)
"#;
    let input = load_forma_source(src, "bracket", &PartChoice::Last).unwrap();
    assert_eq!(input.unit, Unit::Millimeter);
    let mut st = StaticStudy::new(get_material("pla").unwrap(), input.unit);
    st.resolution = 36;
    st.fixtures.push(parse_fixture("min_x").unwrap());
    st.loads.push(Load::Force {
        selector: "max_x".into(),
        force_n: Vec3::new(0.0, 0.0, -20.0),
    });
    let r = st.run(&input.mesh).unwrap();
    assert!(r.summary.converged);
    // PLA, I = 20*10^3/12 mm^4, F=20 N, L=120 mm -> ~6.6 mm bending.
    let i = 20.0 * 1000.0 / 12.0 * 1e-12;
    let exact_mm = 20.0 * 0.12f64.powi(3) / (3.0 * 3.5e9 * i) * 1e3;
    assert!(
        rel(r.summary.max_displacement_mm, exact_mm) < 0.05,
        "{} vs {exact_mm}",
        r.summary.max_displacement_mm
    );
    let (plot, info) = plot_mesh(&r, &input.mesh, PlotField::VonMises, None);
    assert!(info.deformation_scale > 0.0 && plot.faces.len() > 100);
    assert!(vtk_string(&r).contains("CELL_TYPES"));
}

#[test]
fn bending_is_stable_when_thickness_is_not_grid_aligned() {
    // Same cantilever, but resolutions where 0.1 m depth is not a whole number of
    // cells. Volume-fraction weighting must keep the tip deflection on target
    // instead of jumping with the captured voxel thickness.
    let mesh = bar(1.0, 0.1, 0.1);
    let m = steel();
    let i = 0.1f64.powi(4) / 12.0;
    let g = m.youngs_modulus_pa / (2.0 * (1.0 + m.poisson_ratio));
    let exact_mm =
        (1000.0 / (3.0 * m.youngs_modulus_pa * i) + 1000.0 / ((5.0 / 6.0) * g * 0.01)) * 1e3;
    for res in [33, 37, 45, 52] {
        let mut st = StaticStudy::new(m.clone(), Unit::Meter);
        st.resolution = res;
        st.fixtures.push(Fixture::fixed("left"));
        st.loads.push(Load::Force {
            selector: "right".into(),
            force_n: Vec3::new(0.0, 0.0, -1000.0),
        });
        let r = st.run(&mesh).unwrap();
        let tip = r.summary.max_displacement_mm;
        assert!(
            rel(tip, exact_mm) < 0.08,
            "res={res}: tip={tip} exact={exact_mm}"
        );
        assert!(
            (r.summary.volume_ratio - 1.0).abs() < 0.02,
            "res={res}: vol_ratio={}",
            r.summary.volume_ratio
        );
        eprintln!(
            "res={res} tip={tip:.5} exact={exact_mm:.5} err={:.2}%",
            100.0 * rel(tip, exact_mm)
        );
    }
}

#[test]
fn interior_feature_off_grid_converges() {
    // A 1 m x 0.1 m x 0.1 m arm cantilevered from a stiff block, offset in z so its
    // top/bottom faces are not multiples of the cell size: the mesher must still
    // put grid planes on them for the result to converge smoothly.
    let mut s = Scene::new();
    s.add_box("block", 0.1, 0.4, 0.4, Vec3::new(0.05, 0.0, 0.0))
        .unwrap();
    s.add_box("arm", 1.0, 0.1, 0.1, Vec3::new(0.6, 0.0, 0.0137))
        .unwrap();
    let mut mesh = (**s.get_part("block").unwrap()).clone();
    mesh.append_mesh(s.get_part("arm").unwrap());
    let m = steel();
    let i = 0.1f64.powi(4) / 12.0;
    let g = m.youngs_modulus_pa / (2.0 * (1.0 + m.poisson_ratio));
    let beam_mm =
        (1000.0 / (3.0 * m.youngs_modulus_pa * i) + 1000.0 / ((5.0 / 6.0) * g * 0.01)) * 1e3;
    let mut tips = Vec::new();
    for res in [40, 55, 70] {
        let mut st = StaticStudy::new(m.clone(), Unit::Meter);
        st.resolution = res;
        st.fixtures.push(Fixture::fixed("min_x"));
        st.loads.push(Load::Force {
            selector: "max_x".into(),
            force_n: Vec3::new(0.0, 0.0, -1000.0),
        });
        let tip = st.run(&mesh).unwrap().summary.max_displacement_mm;
        eprintln!(
            "res={res} tip={tip:.5} beam={beam_mm:.5} ratio={:.3}",
            tip / beam_mm
        );
        // The block/joint adds ~7 % root compliance on top of beam theory.
        assert!(
            tip / beam_mm > 1.0 && tip / beam_mm < 1.12,
            "res={res}: tip={tip} beam={beam_mm}"
        );
        tips.push(tip);
    }
    let spread = tips.iter().cloned().fold(f64::MIN, f64::max)
        / tips.iter().cloned().fold(f64::MAX, f64::min)
        - 1.0;
    // Feature planes are grid planes, so refinement converges smoothly.
    assert!(spread < 0.02, "tips {tips:?}");
}
