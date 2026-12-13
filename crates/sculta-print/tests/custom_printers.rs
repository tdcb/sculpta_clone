//! User printer profiles (JSON): base + overrides change the DFM verdict like a built-in profile does.
use sculta_print::custom_profiles::{load_printer_file, resolve_printer};
use sculta_print::{get_material, get_printer, load_sculta_script, DfmCheckStatus, DfmOptions};

#[test]
fn json_profile_drives_build_volume_check() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("custom_printers_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let small = dir.join("tiny_bed.json");
    std::fs::write(&small, r#"{"id": "tiny_bed", "name": "Tiny", "base": "bambu_a1", "build_volume_mm": [100, 100, 100]}"#).unwrap();
    let tiny = load_printer_file(&small).unwrap();
    assert_eq!(tiny.build_volume_mm, [100.0, 100.0, 100.0]);
    // loading again returns the same cached profile
    assert!(std::ptr::eq(tiny, load_printer_file(&small).unwrap()));
    // a path resolves too; an unknown id resolves to None (not an error)
    assert!(std::ptr::eq(tiny, resolve_printer(small.to_str().unwrap()).unwrap().unwrap()));
    assert!(resolve_printer("no_such_printer").unwrap().is_none());

    let pla = get_material("pla").unwrap();
    let part = load_sculta_script("p = box(0.150, 0.040, 0.020, z0=0)", "p").unwrap().scaled_to_mm(1000.0);
    let a1 = get_printer("bambu_a1").unwrap();
    assert_eq!(part.audit(a1, pla, &DfmOptions::default()).checks.get("build_volume").copied(), Some(DfmCheckStatus::Pass));
    assert_eq!(part.audit(tiny, pla, &DfmOptions::default()).checks.get("build_volume").copied(), Some(DfmCheckStatus::Fail));

    let bad = dir.join("bad.json");
    std::fs::write(&bad, r#"{"id": "bad", "build_volum_mm": [1, 1, 1]}"#).unwrap();
    assert!(resolve_printer(bad.to_str().unwrap()).unwrap_err().contains("unknown key 'build_volum_mm'"));
    let _ = std::fs::remove_dir_all(&dir);
}
