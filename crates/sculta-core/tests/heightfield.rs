//! Tests for `make_heightfield` (a closed solid from a grid of heights) and the ESRI ASCII grid reader.

use sculta_core::import::parse_esri_ascii_grid;
use sculta_core::primitives::make_heightfield;
use sculta_core::MeshInvariants;

#[test]
fn heightfield_is_a_closed_solid_with_vertical_walls_and_a_flat_base() {
    // 3 rows x 4 columns of heights over a 6 x 4 footprint, base at z = 0.
    let h = vec![vec![1.0, 2.0, 1.5, 1.0], vec![1.0, 3.0, 2.5, 1.0], vec![1.0, 1.0, 1.0, 1.25]];
    let m = make_heightfield(&h, (6.0, 4.0), 0.0, 1).expect("heightfield");
    let inv = MeshInvariants::compute(&m);
    assert!(inv.watertight && inv.consistent_winding, "{inv:?}");
    assert_eq!((inv.non_manifold_edges, inv.boundary_edges, inv.components), (0, 0, 1));
    assert!(inv.volume > 0.0);
    assert_eq!(inv.bbox_min, [-3.0, -2.0, 0.0]);
    assert_eq!(inv.bbox_max, [3.0, 2.0, 3.0]);

    // Every height is a vertex, exactly where the grid puts it: column c at x = -3 + 2c, row r at y = -2 + 2r.
    for (r, row) in h.iter().enumerate() {
        for (c, &z) in row.iter().enumerate() {
            let want = [-3.0 + 2.0 * c as f64, -2.0 + 2.0 * r as f64, z];
            assert!(m.verts.iter().any(|v| [v.x, v.y, v.z] == want), "no vertex at {want:?}");
        }
    }

    // The base is flat and the walls are vertical: each wall face lies on one edge of the footprint.
    assert_eq!(inv.tags.get("top"), Some(&6));
    assert_eq!(inv.tags.get("bottom"), Some(&6));
    assert_eq!(inv.tags.get("side"), Some(&10));
    for f in &m.faces {
        let pts: Vec<_> = f.verts.iter().map(|&i| m.verts[i]).collect();
        if f.has_tag("bottom") {
            assert!(pts.iter().all(|p| p.z == 0.0), "bottom face off the base: {pts:?}");
        }
        if f.has_tag("side") {
            assert!(
                pts.iter().all(|p| p.x == pts[0].x) || pts.iter().all(|p| p.y == pts[0].y),
                "wall face is not vertical: {pts:?}"
            );
        }
    }
}

#[test]
fn a_flat_heightfield_has_the_volume_of_its_box() {
    let m = make_heightfield(&[vec![2.0; 5], vec![2.0; 5], vec![2.0; 5]], (4.0, 4.0), -1.0, 1).expect("flat");
    let inv = MeshInvariants::compute(&m);
    assert!(inv.watertight);
    assert!((inv.volume - 48.0).abs() < 1e-9, "4 x 4 x 3 box, got {}", inv.volume);
}

#[test]
fn heightfield_rejects_bad_grids() {
    let err = |h: Vec<Vec<f64>>, size: (f64, f64), base: f64| match make_heightfield(&h, size, base, 1) {
        Ok(_) => panic!("expected an error for {h:?}, size {size:?}, base {base}"),
        Err(e) => e,
    };
    assert_eq!(err(vec![vec![1.0, 1.0]], (1.0, 1.0), 0.0), "heightfield needs at least 2 rows and 2 columns of heights (got 1 x 2)");
    assert_eq!(err(vec![vec![1.0, 1.0], vec![1.0]], (1.0, 1.0), 0.0), "heightfield row 1 has 1 heights, expected 2 like row 0");
    assert_eq!(err(vec![vec![1.0, f64::NAN], vec![1.0, 1.0]], (1.0, 1.0), 0.0), "heightfield height at row 0, column 1 is not finite");
    assert_eq!(err(vec![vec![1.0, 1.0], vec![1.0, 1.0]], (0.0, 1.0), 0.0), "heightfield size must be finite and > 0 (got 0 x 1)");
    assert_eq!(
        err(vec![vec![1.0, 0.5], vec![1.0, 1.0]], (1.0, 1.0), 0.5),
        "heightfield base (0.5) must be below the lowest height (0.5 at row 0, column 1)"
    );
    let big = vec![vec![1.0; 257]; 256];
    assert_eq!(err(big, (1.0, 1.0), 0.0), "heightfield grid too large (256 x 257 > 65536 heights)");
}

const ASC: &str = "ncols 3\nNROWS 2\nxllcorner 100\nyllcorner 200\ncellsize 10\nNODATA_value -9999\n1 2 3\n4 5 6\n";

#[test]
fn esri_ascii_grid_reads_south_row_first_with_its_cell_size() {
    let g = parse_esri_ascii_grid(ASC).expect("asc");
    // The file lists the north row first; the grid starts from the south, as y grows.
    assert_eq!(g.heights, vec![vec![4.0, 5.0, 6.0], vec![1.0, 2.0, 3.0]]);
    assert_eq!(g.cellsize, 10.0);

    // Without a NODATA line, and with values spread over any whitespace.
    let g = parse_esri_ascii_grid("ncols 2\nnrows 2\nxllcenter 0\nyllcenter 0\ncellsize 0.5\n1 2\n3\t4\n").expect("asc");
    assert_eq!(g.heights, vec![vec![3.0, 4.0], vec![1.0, 2.0]]);
}

#[test]
fn esri_ascii_grid_rejects_what_it_cannot_place() {
    let err = |s: &str| parse_esri_ascii_grid(s).expect_err(s);
    assert_eq!(err(&ASC.replace("5 6", "-9999 6")), "ESRI ASCII grid: 1 cell is NODATA (-9999); fill it before building a heightfield");
    assert_eq!(err(&ASC.replace("4 5 6\n", "4 5\n")), "ESRI ASCII grid: expected 6 values (2 rows x 3 columns), found 5");
    assert_eq!(err(&ASC.replace("cellsize 10\n", "")), "ESRI ASCII grid: missing header 'cellsize'");
    assert_eq!(err(&ASC.replace("1 2 3", "1 x 3")), "ESRI ASCII grid: value 2 ('x') is not a number");
}
