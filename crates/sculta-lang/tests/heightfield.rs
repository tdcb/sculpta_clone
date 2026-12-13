//! `heightfield()` in Sculta-Pipe: a closed relief from a grid of heights or an ESRI ASCII grid file,
//! read under the same file rules as `load()`.

use sculta_core::{MeshInvariants, Scene};
use sculta_lang::{eval_script, Dialect};

const ASC: &str = "ncols 3\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 10\nNODATA_value -9999\n150 200 250\n100 120 140\n";

fn scene() -> Scene {
    let mut s = Scene::new();
    s.strict_manifold = true;
    s
}

fn eval(s: &mut Scene, src: &str) -> Result<MeshInvariants, String> {
    eval_script(s, Dialect::Pipe, src)?;
    let part = s.get_part("t").map_err(|e| format!("{e:?}"))?;
    Ok(MeshInvariants::compute(part))
}

fn err(s: &mut Scene, src: &str) -> String {
    match eval_script(s, Dialect::Pipe, src) {
        Ok(_) => panic!("expected an error from: {src}"),
        Err(e) => e,
    }
}

#[test]
fn heightfield_from_a_list_of_rows() {
    let inv = eval(&mut scene(), "t = heightfield([[1, 2, 1], [1, 3, 1], [1, 1, 1]], size=(4, 6), base=0)").expect("list");
    assert!(inv.watertight, "{inv:?}");
    assert_eq!(inv.bbox_min, [-2.0, -3.0, 0.0]);
    assert_eq!(inv.bbox_max, [2.0, 3.0, 3.0]);

    // Without size=, neighbouring heights are 1 apart; without base=, the base is at 0.
    let inv = eval(&mut scene(), "t = heightfield([[1, 2, 1, 1], [1, 3, 1, 1]])").expect("defaults");
    assert_eq!(inv.bbox_min, [-1.5, -0.5, 0.0]);
    assert_eq!(inv.bbox_max, [1.5, 0.5, 3.0]);
}

#[test]
fn heightfield_reads_an_esri_ascii_grid_from_request_assets() {
    let mut s = scene();
    s.insert_asset("dem.asc", ASC.as_bytes().to_vec());
    // 3 x 2 cells of 10 units: 20 x 10, heights 100..250 scaled by 0.1 to 10..25.
    let inv = eval(&mut s, "t = heightfield(\"dem.asc\", z_scale=0.1, base=5)").expect("asc");
    assert!(inv.watertight);
    assert_eq!(inv.bbox_min, [-10.0, -5.0, 5.0]);
    assert_eq!(inv.bbox_max, [10.0, 5.0, 25.0]);

    // size= rescales the footprint, not the heights.
    let inv = eval(&mut s, "t = heightfield(\"dem.asc\", size=(40, 20), base=0)").expect("asc sized");
    assert_eq!(inv.bbox_min, [-20.0, -10.0, 0.0]);
    assert_eq!(inv.bbox_max, [20.0, 10.0, 250.0]);
}

#[test]
fn heightfield_files_follow_the_load_rules() {
    // Sandboxed: the same message as load().
    let mut s = scene();
    s.allow_fs_import = false;
    let e = err(&mut s, "t = heightfield(\"dem.asc\")");
    assert!(e.contains("filesystem import disabled in sandboxed mode; upload 'dem.asc' in request assets"), "{e}");

    // Outside the allowed folder: the same message as load().
    let dir = std::env::temp_dir().join(format!("sculta-heightfield-{}", std::process::id()));
    let inside = dir.join("inside");
    std::fs::create_dir_all(&inside).expect("temp dir");
    let outside = dir.join("outside.asc");
    std::fs::write(&outside, ASC).expect("write asc");
    std::fs::write(inside.join("dem.asc"), ASC).expect("write asc");
    let mut s = scene();
    s.fs_import_root = Some(inside.clone());
    let e = err(&mut s, &format!("t = heightfield(\"{}\")", outside.display()));
    assert!(e.contains("escapes allowed directory"), "{e}");
    let inv = eval(&mut s, &format!("t = heightfield(\"{}\", base=50)", inside.join("dem.asc").display())).expect("inside");
    assert!(inv.watertight);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn heightfield_explains_bad_input() {
    let mut s = scene();
    s.insert_asset("relief.png", vec![0x89, b'P', b'N', b'G']);
    let e = err(&mut s, "t = heightfield(\"relief.png\")");
    assert!(e.contains("heightfield(): reads ESRI ASCII grids (.asc); got '.png'"), "{e}");

    s.insert_asset("dem.asc", ASC.as_bytes().to_vec());
    let e = err(&mut s, "t = heightfield(\"dem.asc\", base=120)");
    assert!(e.contains("heightfield(): heightfield base (120) must be below the lowest height (100 at row 0, column 0)"), "{e}");

    let e = err(&mut s, "t = heightfield([1, 2, 3])");
    assert!(e.contains("heightfield(): expected a list of rows of heights, such as [[0, 1], [1, 2]], or an .asc file"), "{e}");
}
