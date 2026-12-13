//! Regression coverage for GLB round trips of thin but representable geometry.

use sculta_core::export::write_glb_bytes;
use sculta_core::import::read_glb_bytes;
use sculta_core::invariants::MeshInvariants;
use sculta_core::primitives::make_box;

fn glb_json(glb: &[u8]) -> serde_json::Value {
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    serde_json::from_slice(&glb[20..20 + json_len]).expect("valid GLB JSON")
}

#[test]
fn thin_box_glb_export_keeps_distinct_top_and_bottom_vertices() {
    for thickness in [1e-5, 1e-6, 1e-7] {
        let mesh = make_box(1.0, 1.0, thickness, 1);
        let glb = write_glb_bytes(&mesh, true).expect("export thin box");
        let json = glb_json(&glb);
        let position_accessor = json["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
            .as_u64()
            .expect("POSITION accessor") as usize;
        let count = json["accessors"][position_accessor]["count"]
            .as_u64()
            .expect("POSITION count") as usize;
        assert_eq!(
            count, 24,
            "thickness {thickness:e}: flat-shaded box must keep 24 distinct corner vertices"
        );
        let min = json["accessors"][position_accessor]["min"][1]
            .as_f64()
            .expect("min Y");
        let max = json["accessors"][position_accessor]["max"][1]
            .as_f64()
            .expect("max Y");
        assert!(max > min, "thickness {thickness:e}: GLB Y extent collapsed");
    }
}

#[test]
fn thin_box_glb_roundtrip_preserves_faces_and_volume() {
    for thickness in [1e-5, 1e-6, 1e-7] {
        let mesh = make_box(1.0, 1.0, thickness, 1);
        let glb = write_glb_bytes(&mesh, true).expect("export thin box");
        let imported = read_glb_bytes(&glb).expect("import thin box");
        let inv = MeshInvariants::compute(&imported);
        assert_eq!(imported.faces.len(), 12, "thickness {thickness:e}");
        assert!(inv.watertight, "thickness {thickness:e}: {inv:?}");
        assert!(
            ((inv.volume - thickness) / thickness).abs() < 1e-3,
            "thickness {thickness:e}: volume {:e}",
            inv.volume
        );
        assert!(
            ((inv.size[2] - thickness) / thickness).abs() < 1e-3,
            "thickness {thickness:e}: size {:?}",
            inv.size
        );
    }
}
