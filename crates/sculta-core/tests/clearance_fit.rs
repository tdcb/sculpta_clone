use sculta_core::{
    math::Vec3,
    primitives::make_box,
    spatial::{classify_contact, clearance, ContactKind},
    PolyMesh,
};

fn bar(x: f64, y: f64, z: f64, at: Vec3) -> PolyMesh {
    let mut mesh = make_box(x, y, z, 0);
    mesh.translate(at);
    mesh
}

#[test]
fn transverse_face_piercing_has_a_shared_witness() {
    let mut a = bar(1.0, 0.08, 0.10, Vec3::ZERO);
    let mut b = bar(0.08, 1.0, 0.06, Vec3::new(0.08, 0.10, 0.005));
    for rotation in [0.0, 17.0, 82.0] {
        a.rotate_deg(rotation, 7.0, 3.0);
        b.rotate_deg(rotation, 7.0, 3.0);
        for (p, q) in [(&a, &b), (&b, &a)] {
            let hit = clearance(p, q);
            assert!(hit.intersecting);
            assert_eq!(hit.min_distance, 0.0);
            assert_eq!(hit.closest_a, hit.closest_b);
        }
    }
}

#[test]
fn contact_coplanar_and_positive_gap() {
    let a = bar(1.0, 0.08, 0.10, Vec3::ZERO);
    for (z, gap) in [(0.08, 0.0), (0.081, 0.001), (0.09, 0.01)] {
        let b = bar(0.08, 1.0, 0.06, Vec3::new(0.08, 0.10, z));
        let hit = clearance(&a, &b);
        assert!(!hit.intersecting, "coplanar touch or positive gap must not report intersecting");
        assert_eq!(hit.flush_contact, gap == 0.0);
        assert!((hit.min_distance - gap).abs() < 1e-10);
    }
}

#[test]
fn issue_142_flush_stacked_parts_report_contact_not_intersecting() {
    let mut a = make_box(10.0, 10.0, 2.0, 1);
    a.translate(Vec3::new(0.0, 0.0, 1.0)); // z in [0, 2]
    let mut b = make_box(10.0, 10.0, 2.0, 2);
    b.translate(Vec3::new(0.0, 0.0, 3.0)); // z in [2, 4]

    let rep = clearance(&a, &b);
    assert!(!rep.intersecting, "flush stacked boxes must not report intersecting");
    assert!(rep.flush_contact, "flush stacked boxes must report flush_contact");
    assert_eq!(rep.min_distance, 0.0);
    let s = rep.summary("a", "b");
    assert!(s.contains("CONTACT") && !s.contains("INTERSECTING"), "summary={s}");

    // Cylinder placed flush on top via place_on_mesh (same as `cyl(2, 5) | on(a)`).
    let mut cyl = sculta_core::primitives::make_cylinder(2.0, 5.0, 32, 3);
    sculta_core::spatial::place_on_mesh(&mut cyl, &a, 0.0);
    let crep = clearance(&a, &cyl);
    assert!(!crep.intersecting, "on(a) cylinder must not report intersecting");
    assert!(crep.flush_contact, "on(a) cylinder must report flush_contact");
    assert_eq!(crep.min_distance, 0.0);
    let cs = crep.summary("a", "b");
    assert!(cs.contains("CONTACT") && !cs.contains("INTERSECTING"), "summary={cs}");

    // Actual penetration still reports INTERSECTING.
    let mut pen = make_box(10.0, 10.0, 2.0, 4);
    pen.translate(Vec3::new(0.0, 0.0, 2.5)); // z in [1.5, 3.5], overlaps [1.5, 2.0]
    let prep = clearance(&a, &pen);
    assert!(prep.intersecting, "overlapping boxes must report intersecting");
    assert!(!prep.flush_contact);
    assert!(prep.summary("a", "pen").contains("INTERSECTING"));
}

#[test]
fn contact_band_scales_with_part_size() {
    for (size, gap) in [(1e-3, 1e-6), (1.0, 1e-6), (1e6, 1e-3)] {
        let a = make_box(size, size, size, 0);
        let mut b = make_box(size, size, size, 1);
        b.translate(Vec3::new(size + gap, 0.0, 0.0));
        let hit = clearance(&a, &b);
        assert!(
            !hit.intersecting,
            "size={size}: a {gap} gap must stay clear"
        );
        let rel = (hit.min_distance - gap).abs() / gap;
        assert!(
            rel < 1e-6,
            "size={size}: distance {} vs gap {gap}",
            hit.min_distance
        );

        let mut touching = make_box(size, size, size, 2);
        touching.translate(Vec3::new(size, 0.0, 0.0));
        // Zero distance, not `intersecting`: flush contact may get its own contact kind.
        assert_eq!(
            clearance(&a, &touching).min_distance,
            0.0,
            "size={size}: exact contact must report zero distance"
        );
    }
}

#[test]
fn contained_islands_are_independent_of_order() {
    let outer = bar(0.5, 0.5, 0.5, Vec3::ZERO);
    let inner = bar(0.03, 0.08, 0.01, Vec3::new(0.1, 0.1, 0.1));
    let mut islands = bar(0.05, 0.05, 0.05, Vec3::new(1.0, 0.0, 0.0));
    assert!(!clearance(&islands, &outer).intersecting);
    islands.append_mesh(&inner);
    assert!(clearance(&islands, &outer).intersecting);
    assert!(clearance(&outer, &islands).intersecting);
}

#[test]
fn clearance_detects_a_shim_fully_inside_a_long_rail() {
    for scale in [0.001, 1.0, 1000.0] {
        let rail = bar(2400.0 * scale, 45.0 * scale, 36.0 * scale, Vec3::ZERO);
        let shim = bar(15.0 * scale, 12.0 * scale, 0.1 * scale, Vec3::ZERO);
        for (a, b) in [(&shim, &rail), (&rail, &shim)] {
            let hit = clearance(a, b);
            assert!(hit.intersecting, "scale={scale}: {hit:?}");
            assert!(!hit.flush_contact);
            assert_eq!(hit.min_distance, 0.0);
        }
    }
}

#[test]
fn lint_distinguishes_a_buried_shim_from_one_seated_on_the_rail() {
    let rail = bar(2400.0, 45.0, 36.0, Vec3::ZERO);
    for (z, want) in [
        (18.05, ContactKind::FlushContact),
        (18.15, ContactKind::NearGap),
        (17.9, ContactKind::Intersecting),
    ] {
        let shim = bar(15.0, 12.0, 0.1, Vec3::new(0.0, 0.0, z));
        for (a, b) in [(&shim, &rail), (&rail, &shim)] {
            let (kind, distance) = classify_contact(a, b, 0.0, Some(0.2));
            assert_eq!(kind, want, "z={z}");
            assert_eq!(distance == 0.0, want != ContactKind::NearGap);
        }
    }
}

#[test]
fn thin_part_in_an_open_slot_is_clear_despite_overlapping_bounds() {
    let mut rails = bar(2400.0, 8.0, 36.0, Vec3::new(0.0, -12.0, 0.0));
    rails.append_mesh(&bar(2400.0, 8.0, 36.0, Vec3::new(0.0, 12.0, 0.0)));
    let shim = bar(15.0, 12.0, 0.1, Vec3::ZERO);
    for (a, b) in [(&shim, &rails), (&rails, &shim)] {
        let hit = clearance(a, b);
        assert!(!hit.intersecting && !hit.flush_contact);
        assert!((hit.min_distance - 2.0).abs() < 1e-10);
        assert_eq!(classify_contact(a, b, 0.0, Some(0.2)).0, ContactKind::Disjoint);
    }
}

#[test]
fn tilting_a_seated_strip_does_not_turn_contact_into_penetration() {
    for length in [15.0, 1800.0] {
        for angle in [0.0, 23.0, 67.0, 90.0] {
            let mut rail = bar(2400.0, 45.0, 36.0, Vec3::ZERO);
            let mut strip = bar(length, 12.0, 0.1, Vec3::new(0.0, 0.0, 18.05));
            rail.rotate_deg(angle, 0.0, 0.0);
            strip.rotate_deg(angle, 0.0, 0.0);
            for (a, b) in [(&rail, &strip), (&strip, &rail)] {
                let hit = clearance(a, b);
                assert!(hit.flush_contact, "angle={angle}, length={length}: {hit:?}");
                assert_eq!(classify_contact(a, b, 0.0, None).0, ContactKind::FlushContact);
            }
        }
    }
}

#[test]
fn a_short_strip_penetrating_by_twenty_microns_is_not_flush() {
    for angle in [0.0, 23.0, 67.0, 90.0] {
        let mut rail = bar(2400.0, 45.0, 36.0, Vec3::ZERO);
        let mut strip = bar(15.0, 12.0, 0.1, Vec3::new(0.0, 0.0, 18.03));
        rail.rotate_deg(angle, 0.0, 0.0);
        strip.rotate_deg(angle, 0.0, 0.0);
        for (a, b) in [(&rail, &strip), (&strip, &rail)] {
            assert!(clearance(a, b).intersecting, "angle={angle}");
            assert_eq!(classify_contact(a, b, 0.0, None).0, ContactKind::Intersecting);
        }
    }
}

#[test]
fn long_strips_distinguish_small_penetrations_from_flush_contact() {
    for scale in [0.001, 1.0] {
        for width in [9.0, 600.0] {
            for z in [18.03, 18.05] {
                let mut bed = bar(2400.0 * scale, 900.0 * scale, 36.0 * scale, Vec3::ZERO);
                let mut strip = bar(
                    1800.0 * scale,
                    width * scale,
                    0.1 * scale,
                    Vec3::new(0.0, 0.0, z * scale),
                );
                let penetrates = z < 18.05;
                for angle in [0.0, 31.0] {
                    bed.rotate_deg(angle, angle, 0.0);
                    strip.rotate_deg(angle, angle, 0.0);
                    for (a, b) in [(&bed, &strip), (&strip, &bed)] {
                        let hit = clearance(a, b);
                        assert_eq!(hit.intersecting, penetrates, "{width} {z} {angle}");
                        assert_eq!(hit.flush_contact, !penetrates);
                        let kind = classify_contact(a, b, 0.0, None).0;
                        assert_eq!(kind == ContactKind::Intersecting, penetrates);
                    }
                }
            }
        }
    }
}

#[test]
fn coincident_boxes_still_intersect() {
    let part = bar(42.0, 36.0, 8.0, Vec3::ZERO);
    assert!(clearance(&part, &part).intersecting);
    assert_eq!(classify_contact(&part, &part, 0.0, None).0, ContactKind::Intersecting);
}

#[test]
fn empty_mesh_has_no_contact() {
    let empty = PolyMesh::new();
    let mesh = make_box(1.0, 1.0, 1.0, 0);
    for (a, b) in [(&empty, &mesh), (&mesh, &empty)] {
        let hit = clearance(a, b);
        assert!(!hit.intersecting);
        assert!(hit.min_distance.is_infinite());
    }
}

#[test]
fn translated_boxes_agree_with_analytical_distance() {
    let a = bar(0.9, 0.07, 0.11, Vec3::ZERO);
    for x in [-0.51_f64, -0.4, 0.0, 0.07, 0.49, 0.65] {
        for y in [-0.4_f64, 0.09, 0.6] {
            for z in [-0.16_f64, -0.02, 0.01, 0.09] {
                let b = bar(0.09, 0.83, 0.05, Vec3::new(x, y, z));
                let distance = Vec3::new(
                    (x.abs() - 0.495).max(0.0),
                    (y.abs() - 0.45).max(0.0),
                    (z.abs() - 0.08).max(0.0),
                )
                .len();
                let result = clearance(&a, &b);
                assert_eq!(result.intersecting, distance == 0.0);
                assert!((result.min_distance - distance).abs() < 1e-8);
            }
        }
    }
}
