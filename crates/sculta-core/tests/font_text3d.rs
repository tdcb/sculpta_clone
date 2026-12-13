//! Tests for custom `.ttf`/`.otf` font loading in `text3d`.
//! Uses a self-contained minimal TrueType font builder so tests are 100% deterministic
//! and do not depend on OS-installed system fonts.

use sculta_core::boolean::{boolean_op, BoolOp};
use sculta_core::math::Vec3;
use sculta_core::primitives::{make_box, make_text_3d_with_font};
use sculta_core::scene::MAX_ASSET_BYTES;
use sculta_core::{MeshInvariants, Scene};

/// A single TrueType contour point: `(x, y, on_curve)`.
type TtfPt = (i16, i16, bool);

struct SimpleGlyphSpec {
    ch: char,
    advance: u16,
    contours: Vec<Vec<TtfPt>>,
}

/// Build a valid, minimal TrueType (`.ttf`) font binary containing the given glyphs
/// (supporting BMP Unicode characters, quadratic Bezier curves, and multi-contour holes).
fn build_minimal_ttf(glyphs: &[SimpleGlyphSpec], map_space_to_notdef: bool) -> Vec<u8> {
    let upem: u16 = 1000;
    let num_glyphs = (1 + glyphs.len()) as u16; // glyph 0 = .notdef

    // Encode glyf entries + loca offsets (format 1 = u32 byte offsets).
    let mut glyf = Vec::<u8>::new();
    let mut loca_offsets = Vec::<u32>::with_capacity(num_glyphs as usize + 1);

    // Glyph 0: empty .notdef
    loca_offsets.push(0);
    // Glyphs 1..=N
    for spec in glyphs {
        loca_offsets.push(glyf.len() as u32);
        if spec.contours.is_empty() {
            continue;
        }
        let mut x_min = i16::MAX;
        let mut y_min = i16::MAX;
        let mut x_max = i16::MIN;
        let mut y_max = i16::MIN;
        let mut total_pts = 0usize;
        for c in &spec.contours {
            for &(x, y, _) in c {
                x_min = x_min.min(x);
                y_min = y_min.min(y);
                x_max = x_max.max(x);
                y_max = y_max.max(y);
                total_pts += 1;
            }
        }
        // Simple glyph header
        glyf.extend_from_slice(&(spec.contours.len() as i16).to_be_bytes());
        glyf.extend_from_slice(&x_min.to_be_bytes());
        glyf.extend_from_slice(&y_min.to_be_bytes());
        glyf.extend_from_slice(&x_max.to_be_bytes());
        glyf.extend_from_slice(&y_max.to_be_bytes());

        // endPtsOfContours
        let mut end_pt: i32 = -1;
        for c in &spec.contours {
            end_pt += c.len() as i32;
            glyf.extend_from_slice(&(end_pt as u16).to_be_bytes());
        }
        // instructionLength = 0
        glyf.extend_from_slice(&0u16.to_be_bytes());

        // Flags (1 byte per point: bit 0 = ON_CURVE_POINT; full 16-bit deltas for simplicity)
        for c in &spec.contours {
            for &(_, _, on_curve) in c {
                glyf.push(if on_curve { 0x01 } else { 0x00 });
            }
        }
        // xCoordinates (16-bit signed deltas)
        let mut prev_x = 0i16;
        for c in &spec.contours {
            for &(x, _, _) in c {
                let dx = x - prev_x;
                glyf.extend_from_slice(&dx.to_be_bytes());
                prev_x = x;
            }
        }
        // yCoordinates (16-bit signed deltas)
        let mut prev_y = 0i16;
        for c in &spec.contours {
            for &(_, y, _) in c {
                let dy = y - prev_y;
                glyf.extend_from_slice(&dy.to_be_bytes());
                prev_y = y;
            }
        }
        // 4-byte align each glyph record
        while glyf.len() % 4 != 0 {
            glyf.push(0);
        }
        let _ = total_pts;
    }
    loca_offsets.push(glyf.len() as u32);
    if glyf.is_empty() {
        glyf.extend_from_slice(&[0u8; 4]);
    }

    // loca (indexToLocFormat = 1 -> u32 offsets)
    let mut loca = Vec::with_capacity(loca_offsets.len() * 4);
    for off in &loca_offsets {
        loca.extend_from_slice(&off.to_be_bytes());
    }

    // head (54 bytes)
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // major/minor
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes()); // magicNumber
    head[18..20].copy_from_slice(&upem.to_be_bytes());
    head[36..38].copy_from_slice(&0i16.to_be_bytes()); // xMin
    head[38..40].copy_from_slice(&(-200i16).to_be_bytes()); // yMin
    head[40..42].copy_from_slice(&1000i16.to_be_bytes()); // xMax
    head[42..44].copy_from_slice(&1000i16.to_be_bytes()); // yMax
    head[50..52].copy_from_slice(&1i16.to_be_bytes()); // indexToLocFormat = 1 (long)

    // hhea (36 bytes)
    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    hhea[4..6].copy_from_slice(&800i16.to_be_bytes()); // ascender
    hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes()); // descender
    hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes()); // numberOfHMetrics

    // maxp (version 0.5 -> 6 bytes, or 1.0 -> 32 bytes)
    let mut maxp = vec![0u8; 32];
    maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());

    // hmtx (4 bytes per glyph: u16 advanceWidth + i16 lsb)
    let mut hmtx = Vec::with_capacity(num_glyphs as usize * 4);
    hmtx.extend_from_slice(&500u16.to_be_bytes());
    hmtx.extend_from_slice(&0i16.to_be_bytes());
    for spec in glyphs {
        hmtx.extend_from_slice(&spec.advance.to_be_bytes());
        hmtx.extend_from_slice(&0i16.to_be_bytes());
    }

    // OS/2 (version 2, 96 bytes) so capital_height = 700 is explicit
    let mut os2 = vec![0u8; 96];
    os2[0..2].copy_from_slice(&2u16.to_be_bytes()); // version 2
    os2[88..90].copy_from_slice(&700i16.to_be_bytes()); // sCapHeight

    // cmap (format 4 BMP mapping: one segment per char + 0xFFFF sentinel)
    let mut sorted: Vec<(u16, u16)> = glyphs
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let gid = if map_space_to_notdef && g.ch == ' ' {
                0
            } else {
                (i + 1) as u16
            };
            (g.ch as u16, gid)
        })
        .collect();
    sorted.sort_by_key(|&(cp, _)| cp);
    let seg_count = (sorted.len() + 1) as u16;
    let seg_count_x2 = seg_count * 2;
    let mut fmt4 = Vec::<u8>::new();
    fmt4.extend_from_slice(&4u16.to_be_bytes()); // format = 4
    let fmt4_len_pos = fmt4.len();
    fmt4.extend_from_slice(&0u16.to_be_bytes()); // length placeholder
    fmt4.extend_from_slice(&0u16.to_be_bytes()); // language
    fmt4.extend_from_slice(&seg_count_x2.to_be_bytes());
    fmt4.extend_from_slice(&2u16.to_be_bytes()); // searchRange
    fmt4.extend_from_slice(&0u16.to_be_bytes()); // entrySelector
    fmt4.extend_from_slice(&0u16.to_be_bytes()); // rangeShift
                                                 // endCode
    for &(cp, _) in &sorted {
        fmt4.extend_from_slice(&cp.to_be_bytes());
    }
    fmt4.extend_from_slice(&0xFFFFu16.to_be_bytes());
    // reservedPad
    fmt4.extend_from_slice(&0u16.to_be_bytes());
    // startCode
    for &(cp, _) in &sorted {
        fmt4.extend_from_slice(&cp.to_be_bytes());
    }
    fmt4.extend_from_slice(&0xFFFFu16.to_be_bytes());
    // idDelta
    for &(cp, gid) in &sorted {
        let delta = gid.wrapping_sub(cp) as i16;
        fmt4.extend_from_slice(&delta.to_be_bytes());
    }
    fmt4.extend_from_slice(&1i16.to_be_bytes());
    // idRangeOffset (all 0)
    for _ in 0..seg_count {
        fmt4.extend_from_slice(&0u16.to_be_bytes());
    }
    let fmt4_len = fmt4.len() as u16;
    fmt4[fmt4_len_pos..fmt4_len_pos + 2].copy_from_slice(&fmt4_len.to_be_bytes());

    let mut cmap = Vec::<u8>::new();
    cmap.extend_from_slice(&0u16.to_be_bytes()); // version
    cmap.extend_from_slice(&1u16.to_be_bytes()); // numTables
    cmap.extend_from_slice(&3u16.to_be_bytes()); // platformID = Windows
    cmap.extend_from_slice(&1u16.to_be_bytes()); // encodingID = Unicode BMP
    cmap.extend_from_slice(&12u32.to_be_bytes()); // offset to subtable
    cmap.extend_from_slice(&fmt4);

    // Assemble SFNT table directory (sorted by tag)
    let mut tables: Vec<([u8; 4], Vec<u8>)> = vec![
        (*b"OS/2", os2),
        (*b"cmap", cmap),
        (*b"glyf", glyf),
        (*b"head", head),
        (*b"hhea", hhea),
        (*b"hmtx", hmtx),
        (*b"loca", loca),
        (*b"maxp", maxp),
    ];
    tables.sort_by_key(|(tag, _)| *tag);

    let num_tables = tables.len() as u16;
    let header_size = 12 + 16 * tables.len();
    let mut out = Vec::<u8>::new();
    out.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // sfntVersion (TrueType)
    out.extend_from_slice(&num_tables.to_be_bytes());
    out.extend_from_slice(&128u16.to_be_bytes()); // searchRange
    out.extend_from_slice(&3u16.to_be_bytes()); // entrySelector
    out.extend_from_slice(&0u16.to_be_bytes()); // rangeShift

    let mut offset = header_size as u32;
    for (tag, data) in &tables {
        out.extend_from_slice(tag);
        out.extend_from_slice(&0u32.to_be_bytes()); // checksum (not checked by ttf-parser)
        out.extend_from_slice(&offset.to_be_bytes());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let padded = (data.len() + 3) & !3;
        offset += padded as u32;
    }
    for (_, data) in &tables {
        out.extend_from_slice(data);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }
    out
}

fn rect_cw(x0: i16, y0: i16, x1: i16, y1: i16) -> Vec<TtfPt> {
    vec![
        (x0, y0, true),
        (x0, y1, true),
        (x1, y1, true),
        (x1, y0, true),
    ]
}

fn rect_ccw(x0: i16, y0: i16, x1: i16, y1: i16) -> Vec<TtfPt> {
    vec![
        (x0, y0, true),
        (x1, y0, true),
        (x1, y1, true),
        (x0, y1, true),
    ]
}

/// Quadratic Bezier circle-like ring contour (8 points: 4 on-curve + 4 off-curve).
fn quad_circle(cx: i16, cy: i16, r: i16, cw: bool) -> Vec<TtfPt> {
    let mut pts = vec![
        (cx, cy + r, true),
        (cx + r, cy + r, false),
        (cx + r, cy, true),
        (cx + r, cy - r, false),
        (cx, cy - r, true),
        (cx - r, cy - r, false),
        (cx - r, cy, true),
        (cx - r, cy + r, false),
    ];
    if !cw {
        pts.reverse();
    }
    pts
}

fn test_font_glyphs() -> Vec<SimpleGlyphSpec> {
    vec![
        SimpleGlyphSpec {
            ch: ' ',
            advance: 300,
            contours: vec![],
        },
        // 'A' with triangular hole
        SimpleGlyphSpec {
            ch: 'A',
            advance: 700,
            contours: vec![
                vec![
                    (50, 0, true),
                    (320, 700, true),
                    (380, 700, true),
                    (650, 0, true),
                    (520, 0, true),
                    (460, 180, true),
                    (240, 180, true),
                    (180, 0, true),
                ],
                vec![(280, 290, true), (420, 290, true), (350, 520, true)],
            ],
        },
        // 'O' with quadratic Bezier outer & inner hole
        SimpleGlyphSpec {
            ch: 'O',
            advance: 760,
            contours: vec![
                quad_circle(380, 350, 340, true),
                quad_circle(380, 350, 190, false),
            ],
        },
        // 'H' simple polygon
        SimpleGlyphSpec {
            ch: 'H',
            advance: 700,
            contours: vec![vec![
                (80, 0, true),
                (80, 700, true),
                (200, 700, true),
                (200, 410, true),
                (500, 410, true),
                (500, 700, true),
                (620, 700, true),
                (620, 0, true),
                (500, 0, true),
                (500, 290, true),
                (200, 290, true),
                (200, 0, true),
            ]],
        },
        // Ukrainian Cyrillic "ПРИВІТ"
        SimpleGlyphSpec {
            ch: 'П',
            advance: 700,
            contours: vec![vec![
                (80, 0, true),
                (80, 700, true),
                (620, 700, true),
                (620, 0, true),
                (500, 0, true),
                (500, 580, true),
                (200, 580, true),
                (200, 0, true),
            ]],
        },
        SimpleGlyphSpec {
            ch: 'Р',
            advance: 680,
            contours: vec![
                vec![
                    (80, 0, true),
                    (80, 700, true),
                    (580, 700, true),
                    (580, 320, true),
                    (200, 320, true),
                    (200, 0, true),
                ],
                rect_ccw(200, 430, 460, 590),
            ],
        },
        SimpleGlyphSpec {
            ch: 'И',
            advance: 700,
            contours: vec![rect_cw(80, 0, 200, 700), rect_cw(500, 0, 620, 700)],
        },
        // 'В' with 2 holes
        SimpleGlyphSpec {
            ch: 'В',
            advance: 680,
            contours: vec![
                rect_cw(80, 0, 580, 700),
                rect_ccw(200, 420, 460, 590),
                rect_ccw(200, 110, 460, 300),
            ],
        },
        SimpleGlyphSpec {
            ch: 'І',
            advance: 320,
            contours: vec![rect_cw(100, 0, 220, 700)],
        },
        SimpleGlyphSpec {
            ch: 'Т',
            advance: 660,
            contours: vec![vec![
                (270, 0, true),
                (270, 580, true),
                (60, 580, true),
                (60, 700, true),
                (600, 700, true),
                (600, 580, true),
                (390, 580, true),
                (390, 0, true),
            ]],
        },
        // Nested island '◎': outer (depth 0) -> hole (depth 1) -> island (depth 2)
        SimpleGlyphSpec {
            ch: '◎',
            advance: 760,
            contours: vec![
                quad_circle(380, 350, 340, true),
                quad_circle(380, 350, 220, false),
                quad_circle(380, 350, 100, true),
            ],
        },
    ]
}

fn test_font_bytes() -> Vec<u8> {
    build_minimal_ttf(&test_font_glyphs(), false)
}

#[test]
fn custom_font_latin_and_curved_holes_are_watertight() {
    let font = test_font_bytes();
    let mesh = make_text_3d_with_font("A O H", 0.5, 0.1, &font, 1).expect("text3d with font");
    let inv = MeshInvariants::compute(&mesh);
    assert!(
        inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0,
        "expected watertight mesh, got {inv:?}"
    );
    assert!(
        inv.volume > 1e-4,
        "expected positive volume, got {}",
        inv.volume
    );
    // 'A' has 1 hole and 'O' has 1 hole => Euler genus across components >= 2.
    assert!(
        inv.genus >= 2,
        "expected holes in A and O, got genus {}",
        inv.genus
    );

    let bb = mesh.aabb();
    assert!(
        (bb.min.z).abs() < 1e-6 && (bb.max.z - 0.1).abs() < 1e-6,
        "z bounds: {:?}",
        bb
    );
    assert!(
        (bb.min.x + bb.max.x).abs() < 1e-6,
        "expected XY-centered X: {:?}",
        bb
    );
    assert!(
        (bb.min.y + bb.max.y).abs() < 1e-6,
        "expected XY-centered Y: {:?}",
        bb
    );
    let actual_h = bb.max.y - bb.min.y;
    assert!(
        (actual_h - 0.5).abs() < 0.02,
        "expected height ~0.5, got {actual_h}"
    );
}

#[test]
fn custom_font_cyrillic_ukrainian_is_watertight() {
    let font = test_font_bytes();
    let mesh = make_text_3d_with_font("ПРИВІТ", 0.6, 0.08, &font, 1).expect("Cyrillic text3d");
    let inv = MeshInvariants::compute(&mesh);
    assert!(
        inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0,
        "Cyrillic mesh must be watertight: {inv:?}"
    );
    assert!(inv.volume > 1e-4);
    // 'Р' (1 hole) + 'В' (2 holes) => genus >= 3.
    assert!(
        inv.genus >= 3,
        "expected >= 3 holes across ПРИВІТ, got genus {}",
        inv.genus
    );
}

#[test]
fn custom_font_nested_island_is_watertight() {
    let font = test_font_bytes();
    let mesh = make_text_3d_with_font("◎", 0.5, 0.1, &font, 1).expect("nested island glyph");
    let inv = MeshInvariants::compute(&mesh);
    assert!(
        inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0,
        "nested island must be watertight: {inv:?}"
    );
    assert!(
        inv.components == 2,
        "outer ring + inner island = 2 components, got {}",
        inv.components
    );
    assert!(inv.genus >= 1, "outer ring must have a hole: {inv:?}");
}

#[test]
fn custom_font_boolean_emboss_and_engrave_on_plaque() {
    let font = test_font_bytes();
    let mut plaque = make_box(2.0, 1.0, 0.2, 1);
    plaque.translate(Vec3::new(0.0, 0.0, -0.1));

    let mut letters = make_text_3d_with_font("AO", 0.4, 0.08, &font, 2).expect("AO");
    letters.translate(Vec3::new(0.0, 0.0, -0.02));

    let embossed = boolean_op(&plaque, &letters, BoolOp::Union, None, 3).expect("emboss union");
    let einv = MeshInvariants::compute(&embossed);
    assert!(
        einv.watertight && einv.non_manifold_edges == 0,
        "embossed inv={einv:?}"
    );

    let engraved =
        boolean_op(&plaque, &letters, BoolOp::Difference, None, 4).expect("engrave diff");
    let ginv = MeshInvariants::compute(&engraved);
    assert!(
        ginv.watertight && ginv.non_manifold_edges == 0,
        "engraved inv={ginv:?}"
    );
    assert!(ginv.volume < MeshInvariants::compute(&plaque).volume);
}

#[test]
fn custom_font_missing_glyph_and_invalid_bytes_errors() {
    let font = test_font_bytes();
    let err = make_text_3d_with_font("A?Z", 0.5, 0.1, &font, 1).unwrap_err();
    assert!(err.contains("font does not contain glyph"), "{err}");
    assert!(err.contains("'?'") && err.contains("'Z'"), "{err}");

    let bad = make_text_3d_with_font("A", 0.5, 0.1, b"not a font", 1).unwrap_err();
    assert!(bad.contains("failed to parse font"), "{bad}");
}

#[test]
fn custom_font_parser_handles_mutated_bytes_without_panicking() {
    let seed = test_font_bytes();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for case in 0..1_000 {
        let mut bytes = seed.clone();
        let mut next = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        match case % 4 {
            0 => bytes.truncate((next() as usize) % (bytes.len() + 1)),
            1 => {
                for _ in 0..(1 + next() % 8) {
                    let index = (next() as usize) % bytes.len().max(1);
                    if let Some(byte) = bytes.get_mut(index) {
                        *byte ^= (next() >> 56) as u8;
                    }
                }
            }
            2 => bytes.extend_from_slice(&(next() >> 32).to_le_bytes()),
            _ => {
                let start = (next() as usize) % (bytes.len() + 1);
                let end = start + (next() as usize) % (bytes.len() - start + 1);
                bytes.drain(start..end);
            }
        }
        let result = std::panic::catch_unwind(|| make_text_3d_with_font("A", 0.5, 0.1, &bytes, 1));
        assert!(result.is_ok(), "mutated font case {case} panicked");
    }
}

#[test]
fn scene_load_asset_bytes_supports_in_memory_and_respects_sandbox() {
    let font = test_font_bytes();
    let mut scene = Scene::new();
    scene.allow_fs_import = false;

    let err = scene.load_asset_bytes("missing.ttf").unwrap_err();
    assert!(err.contains("filesystem import disabled"), "{err}");

    scene.insert_asset("custom.ttf", font.clone());
    let loaded = scene
        .load_asset_bytes("custom.ttf")
        .expect("in-memory asset");
    assert_eq!(loaded, font);
}

#[test]
fn scene_load_asset_bytes_honors_primary_and_additional_roots() {
    let font = test_font_bytes();
    let base = std::env::temp_dir().join(format!("sculta-font-roots-{}", std::process::id()));
    let primary = base.join("primary");
    let extra = base.join("extra");
    let outside = base.join("outside");
    for dir in [&primary, &extra, &outside] {
        std::fs::create_dir_all(dir).expect("create font test directory");
    }
    let primary_font = primary.join("primary.ttf");
    let extra_font = extra.join("extra.ttf");
    let outside_font = outside.join("outside.ttf");
    std::fs::write(&primary_font, &font).expect("write primary font");
    std::fs::write(&extra_font, &font).expect("write extra font");
    std::fs::write(&outside_font, &font).expect("write outside font");

    let mut scene = Scene::new();
    scene.fs_import_root = Some(primary);
    scene.set_fs_import_roots(vec![extra]);
    assert_eq!(
        scene
            .load_asset_bytes(primary_font.to_str().unwrap())
            .unwrap(),
        font
    );
    assert_eq!(
        scene
            .load_asset_bytes(extra_font.to_str().unwrap())
            .unwrap(),
        font
    );

    let err = scene
        .load_asset_bytes(outside_font.to_str().unwrap())
        .unwrap_err();
    assert!(
        err.contains("outside the allowed --root folder(s)"),
        "{err}"
    );

    std::fs::remove_dir_all(base).expect("remove font test directory");
}

#[test]
fn scene_load_asset_bytes_rejects_disk_when_filesystem_imports_are_disabled() {
    let font = test_font_bytes();
    let path =
        std::env::temp_dir().join(format!("sculta-font-disabled-{}.ttf", std::process::id()));
    std::fs::write(&path, &font).expect("write font");
    let mut scene = Scene::new();
    scene.allow_fs_import = false;
    let err = scene.load_asset_bytes(path.to_str().unwrap()).unwrap_err();
    std::fs::remove_file(path).expect("remove font");
    assert!(err.contains("filesystem import disabled"), "{err}");
}

#[test]
fn whitespace_mapped_to_notdef_uses_spacing_advance() {
    let mut glyphs = test_font_glyphs();
    glyphs.push(SimpleGlyphSpec {
        ch: ' ',
        advance: 1234,
        contours: Vec::new(),
    });
    let font = build_minimal_ttf(&glyphs, true);
    let tight = make_text_3d_with_font("AA", 0.5, 0.1, &font, 1).unwrap();
    let spaced = make_text_3d_with_font("A A", 0.5, 0.1, &font, 1).unwrap();
    let tight_w = tight.aabb().size().x;
    let spaced_w = spaced.aabb().size().x;
    let expected = 250.0 / 700.0 * 0.5;
    assert!(
        (spaced_w - tight_w - expected).abs() < 1e-6,
        "space advance used {:.6}, expected {expected:.6}",
        spaced_w - tight_w
    );
}

#[test]
fn scene_load_asset_bytes_rejects_oversized_memory_and_disk_assets() {
    let mut scene = Scene::new();
    scene.insert_asset("large.bin", vec![0; MAX_ASSET_BYTES + 1]);
    let err = scene.load_asset_bytes("large.bin").unwrap_err();
    assert!(
        err.contains("too large") && err.contains("maximum"),
        "{err}"
    );

    let path = std::env::temp_dir().join(format!("sculta-large-asset-{}.bin", std::process::id()));
    let file = std::fs::File::create(&path).expect("create large asset");
    file.set_len(MAX_ASSET_BYTES as u64 + 1)
        .expect("size large asset");
    drop(file);
    let err = scene.load_asset_bytes(path.to_str().unwrap()).unwrap_err();
    std::fs::remove_file(path).expect("remove large asset");
    assert!(
        err.contains("too large") && err.contains("maximum"),
        "{err}"
    );
}
