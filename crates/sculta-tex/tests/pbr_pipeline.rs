use sculta_tex::{
    bake_scene_pbr, bake_scene_with_shaders, export_textured_glb_bytes,
    extract_sculta_tex_directives, load_input_or_inline_with_roots, mcp,
    render_pbr_preview_png_bytes, write_maps_directory, BakeOptions, MaterialPreset,
    PbrMaterialSpec, ShaderProgram,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const FLANGE_SCRIPT: &str = r#"
flange = box(4, 2, 0.4)
  | bevel(vertical, 0.12, segs=2)
  | cut(cyl(0.5, 1.0))
  | cut(cyl(0.22, 1.0), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
"#;

const L_BRACKET_SCRIPT: &str = r#"
bracket = box(2.0, 2.0, 0.3, z0=0)
  | add(box(0.3, 2.0, 1.8, at=(-0.85, 0, 0.9)))
"#;

#[test]
fn tangents_are_orthonormal_and_valid_handedness() {
    let loaded = load_input_or_inline_with_roots(FLANGE_SCRIPT, &[]).expect("load flange");
    let opts = BakeOptions {
        resolution: 128,
        ao_samples: 8,
        ..Default::default()
    };
    let spec = PbrMaterialSpec::from_preset(MaterialPreset::BrushedSteel);
    let bundle = bake_scene_pbr(&loaded, Some(&spec), &BTreeMap::new(), &opts).expect("bake");
    let rm = &bundle.textured_parts[0].mesh;
    assert!(!rm.positions.is_empty());
    assert_eq!(rm.positions.len(), rm.normals.len());
    assert_eq!(rm.positions.len(), rm.uvs.len());
    assert_eq!(rm.positions.len(), rm.tangents.len());

    for (n, t) in rm.normals.iter().zip(&rm.tangents) {
        let nlen = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let tlen = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        assert!((nlen - 1.0).abs() < 1e-3, "normal not unit: {nlen}");
        assert!((tlen - 1.0).abs() < 1e-3, "tangent not unit: {tlen}");
        let dot = (n[0] * t[0] + n[1] * t[1] + n[2] * t[2]).abs();
        assert!(dot < 1e-3, "tangent not orthogonal to normal: dot={dot}");
        assert!(
            (t[3].abs() - 1.0).abs() < 1e-5,
            "tangent handedness must be +/-1, got {}",
            t[3]
        );
    }
}

#[test]
fn baker_ao_darkens_concave_corner_and_detects_sharp_edges() {
    let loaded = load_input_or_inline_with_roots(L_BRACKET_SCRIPT, &[]).expect("load bracket");
    let opts = BakeOptions {
        resolution: 128,
        ao_samples: 16,
        ..Default::default()
    };
    let spec = PbrMaterialSpec::from_preset(MaterialPreset::RustedSteel);
    let bundle = bake_scene_pbr(&loaded, Some(&spec), &BTreeMap::new(), &opts).expect("bake");
    let (_, bm) = &bundle.baked_maps[0];

    let mut min_ao = 1.0f32;
    let mut max_ao = 0.0f32;
    let mut has_edge = false;
    let mut has_flat = false;
    for i in 0..bm.coverage.len() {
        if !bm.coverage[i] {
            continue;
        }
        min_ao = min_ao.min(bm.ao[i]);
        max_ao = max_ao.max(bm.ao[i]);
        if bm.edge_wear[i] > 0.5 {
            has_edge = true;
        }
        if bm.edge_wear[i] < 0.05 {
            has_flat = true;
        }
    }
    assert!(
        min_ao < 0.72 && max_ao > 0.90,
        "expected concave L-bracket AO contrast, got min={min_ao} max={max_ao}"
    );
    assert!(has_edge, "expected nonzero edge_wear along sharp convex corners");
    assert!(has_flat, "expected near-zero edge_wear in flat face interiors");
}

#[test]
fn rust_parameter_physically_shifts_metallic_and_roughness() {
    let loaded = load_input_or_inline_with_roots(FLANGE_SCRIPT, &[]).expect("load");
    let opts = BakeOptions {
        resolution: 128,
        ao_samples: 8,
        ..Default::default()
    };
    let mut clean_spec = PbrMaterialSpec::from_preset(MaterialPreset::RustedSteel);
    clean_spec.rust = Some(0.0);
    let clean = bake_scene_pbr(&loaded, Some(&clean_spec), &BTreeMap::new(), &opts).expect("clean");

    let mut rusty_spec = PbrMaterialSpec::from_preset(MaterialPreset::RustedSteel);
    rusty_spec.rust = Some(0.95);
    let rusty = bake_scene_pbr(&loaded, Some(&rusty_spec), &BTreeMap::new(), &opts).expect("rusty");

    let s_clean = &clean.summary.parts[0].stats;
    let s_rusty = &rusty.summary.parts[0].stats;
    assert!(
        s_clean.mean_metallic > 0.85,
        "clean steel should stay metallic: {}",
        s_clean.mean_metallic
    );
    assert!(
        s_rusty.mean_metallic < s_clean.mean_metallic - 0.35,
        "heavy rust should lower metallic: clean={} rusty={}",
        s_clean.mean_metallic,
        s_rusty.mean_metallic
    );
    assert!(
        s_rusty.mean_roughness > s_clean.mean_roughness + 0.25,
        "heavy rust should raise roughness: clean={} rusty={}",
        s_clean.mean_roughness,
        s_rusty.mean_roughness
    );
}

#[test]
fn glb_export_embeds_valid_gltf2_pbr_textures_and_tangents() {
    let script = r#"
plate = box(1.2, 0.8, 0.2, z0=0) | mat("painted", color=(0.75, 0.25, 0.15))
pin = cyl(0.15, 0.5, z0=0.2) | mat("steel", metallic=0.9, roughness=0.25)
"#;
    let loaded = load_input_or_inline_with_roots(script, &[]).expect("load multi-part");
    let opts = BakeOptions {
        resolution: 128,
        ao_samples: 8,
        ..Default::default()
    };
    // Auto mode infers per-part presets across both parts
    let bundle = bake_scene_pbr(&loaded, None, &BTreeMap::new(), &opts).expect("bake auto");
    assert_eq!(bundle.textured_parts.len(), 2);

    let glb = export_textured_glb_bytes(&bundle.textured_parts, bundle.unit).expect("export glb");
    assert_eq!(&glb[0..4], b"glTF");
    let version = u32::from_le_bytes(glb[4..8].try_into().expect("4 bytes"));
    let total_len = u32::from_le_bytes(glb[8..12].try_into().expect("4 bytes")) as usize;
    assert_eq!(version, 2);
    assert_eq!(total_len, glb.len());

    let jlen = u32::from_le_bytes(glb[12..16].try_into().expect("4 bytes")) as usize;
    assert_eq!(&glb[16..20], b"JSON");
    let gltf: Value = serde_json::from_slice(&glb[20..20 + jlen]).expect("parse glTF JSON");

    let b_off = 20 + jlen;
    assert_eq!(&glb[b_off + 4..b_off + 8], b"BIN\0");
    let bin = &glb[b_off + 8..];

    let meshes = gltf["meshes"].as_array().expect("meshes");
    assert_eq!(meshes.len(), 2);
    for m in meshes {
        let attrs = &m["primitives"][0]["attributes"];
        assert!(attrs.get("POSITION").is_some());
        assert!(attrs.get("NORMAL").is_some());
        assert!(attrs.get("TEXCOORD_0").is_some());
        assert!(attrs.get("TANGENT").is_some());
    }

    let mats = gltf["materials"].as_array().expect("materials");
    assert_eq!(mats.len(), 2);
    for mat in mats {
        assert!(mat["pbrMetallicRoughness"]["baseColorTexture"]["index"].is_u64());
        assert!(mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"].is_u64());
        assert!(mat["occlusionTexture"]["index"].is_u64());
        assert!(mat["normalTexture"]["index"].is_u64());
    }

    // Verify every embedded image bufferView starts with a valid PNG signature
    let imgs = gltf["images"].as_array().expect("images");
    let bvs = gltf["bufferViews"].as_array().expect("bufferViews");
    assert_eq!(imgs.len(), 6); // 3 textures (albedo, orm, normal) * 2 parts
    for img in imgs {
        let bv_i = img["bufferView"].as_u64().expect("bv idx") as usize;
        let off = bvs[bv_i]["byteOffset"].as_u64().expect("offset") as usize;
        let len = bvs[bv_i]["byteLength"].as_u64().expect("len") as usize;
        assert!(off + len <= bin.len());
        assert_eq!(&bin[off..off + 8], b"\x89PNG\r\n\x1a\n");
    }

    // Also verify GGX preview PNG renders cleanly
    let preview = render_pbr_preview_png_bytes(&bundle.textured_parts, 256, "quad").expect("preview");
    assert_eq!(&preview[0..8], b"\x89PNG\r\n\x1a\n");
    assert!(preview.len() > 2000);
}

#[test]
fn all_presets_roundtrip_and_maps_export_to_disk() {
    let loaded = load_input_or_inline_with_roots("b = box(1, 1, 1)", &[]).expect("load box");
    let opts = BakeOptions {
        resolution: 64,
        ao_samples: 4,
        ..Default::default()
    };
    for &preset in MaterialPreset::ALL {
        let parsed = MaterialPreset::parse(preset.id()).expect("parse id");
        assert_eq!(parsed, preset);
        let spec = PbrMaterialSpec::from_preset(preset);
        let bundle = bake_scene_pbr(&loaded, Some(&spec), &BTreeMap::new(), &opts).expect("bake");
        let tex = &bundle.textured_parts[0].textures;
        assert_eq!(tex.albedo_rgb.len(), 64 * 64 * 3);
        assert_eq!(tex.orm_rgb.len(), 64 * 64 * 3);
        assert_eq!(tex.normal_rgb.len(), 64 * 64 * 3);
    }

    // Verify maps directory output
    let tmp = std::env::temp_dir().join(format!("sculta_tex_test_{}", std::process::id()));
    let spec = PbrMaterialSpec::from_preset(MaterialPreset::WeatheredCopper);
    let bundle = bake_scene_pbr(&loaded, Some(&spec), &BTreeMap::new(), &opts).expect("bake");
    let paths = write_maps_directory(&bundle, &tmp).expect("write maps");
    assert_eq!(paths.len(), 5);
    for p in &paths {
        let bytes = std::fs::read(p).expect("read png");
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn mcp_dispatch_lists_presets_and_enforces_root_sandbox() {
    let presets = mcp::dispatch_tool("tex_presets", &json!({}), &[]).expect("presets");
    assert_eq!(
        presets["presets"].as_array().expect("array").len(),
        MaterialPreset::ALL.len()
    );

    let inspected = mcp::dispatch_tool(
        "tex_inspect",
        &json!({ "input": "housing = box(2, 1, 1) | mat(\"steel\", metallic=0.9)" }),
        &[],
    )
    .expect("inspect");
    assert_eq!(inspected["part_count"], 1);
    assert_eq!(inspected["parts"][0]["inferred_preset"], "brushed_steel");

    // Root sandbox blocks writes outside allowed root
    let root = std::env::temp_dir().join(format!("sculta_tex_root_{}", std::process::id()));
    std::fs::create_dir_all(&root).expect("mkdir");
    let err = mcp::dispatch_tool(
        "tex_bake",
        &json!({
            "input": "b = box(1, 1, 1)",
            "resolution": 64,
            "ao_samples": 4,
            "out": "/etc/evil.glb"
        }),
        std::slice::from_ref(&root),
    )
    .expect_err("must reject outside root");
    assert!(
        err.to_ascii_lowercase().contains("outside")
            || err.to_ascii_lowercase().contains("root"),
        "unexpected error: {err}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn tex_pipe_parses_and_evaluates_all_ops_expressions_and_noise() {
    let loaded = load_input_or_inline_with_roots(FLANGE_SCRIPT, &[]).expect("load flange");
    let opts = BakeOptions {
        resolution: 96,
        ao_samples: 4,
        ..Default::default()
    };

    // Exercises: comments, scalar & color vars, multi-line continuations, all math/noise funcs,
    // all builtin variables, stripe, weave, checker, bricks, hex, panel_lines, layer/coat, bump.
    let shader_src = r##"
# Scalar and color bindings
base_c = "#c84c20"
cream = (0.95, 0.92, 0.85)
w = 0.18

flange = pbr(
    color=base_c,
    rough=clamp(0.25 + 0.05 * fbm(8, 3) + 0.02 * perlin(6), 0.05, 0.95),
    metal=0.15,
    height=0.5 + 0.02 * sin(bx * 6.283) + 0.01 * cos(by * 6.283)
  )
  | stripe(axis=bx, pos=0.5, width=w, color=cream, rough=0.22, metal=0.05, bump=0.10, soft=0.01, mask=(nz > 0.2) and (ao >= 0.0))
  | stripe(axis=x, pos=0.0, width=0.2, color="#111111", mask=(by > 0.85) || (by < 0.15))
  | weave(scale=20, mask=(bx < 0.22) && (nz > 0.5))
  | checker(scale=6, bump=0.08, mask=(bx > 0.78) && (nz > 0.5))
  | bricks(scale=5, mortar=0.09, mask=(ny > 0.6))
  | hex(scale=10, gap=0.08, bump=0.14, mask=(ny < -0.6))
  | panel_lines(scale=3, width=0.03, depth=0.16, mask=!(nz < -0.8))
  | coat(
      color="#9aa2ac",
      rough=0.22,
      metal=0.95,
      bump=-0.12,
      mask=smoothstep(0.25, 0.55, edge_wear * (0.5 + 0.5 * ridged(12, 2)) + 0.1 * scratches(6))
    )
  | layer(
      color="#3a2c20",
      rough=mix(0.75, 0.94, worley(10)),
      metal=0.0,
      mask=clamp((1.0 - height_z) * 0.4 * warped(4, 0.5) + cavity * 0.2 * worley_edge(8), 0.0, 0.8)
    )
  | bump(amount=0.03 * brushed(2.0, 24.0, 12.0) + 0.005 * (abs(nx) + sqrt(abs(y)) + pow(u + 0.1, 2.0) + min(v, max(0.0, floor(z) + fract(z) + step(0.5, wear)))), mask=not (ao < 0.0))
"##;

    let prog = ShaderProgram::compile(shader_src).expect("compile comprehensive tex-pipe");
    assert!(prog.get_exact("flange").is_some());

    let bundle = bake_scene_with_shaders(&loaded, Some(&prog), None, &BTreeMap::new(), 1.0, 42, &opts)
        .expect("bake with comprehensive shader");
    assert_eq!(bundle.summary.parts[0].preset, "shader:flange");
    let tex = &bundle.textured_parts[0].textures;
    assert_eq!(tex.albedo_rgb.len(), 96 * 96 * 3);
    assert_eq!(tex.orm_rgb.len(), 96 * 96 * 3);
    assert_eq!(tex.normal_rgb.len(), 96 * 96 * 3);

    // Verify normal map has non-flat tangent-space perturbations from procedural bumps
    let perturbed = tex
        .normal_rgb
        .chunks_exact(3)
        .filter(|n| (n[0] as i32 - 128).abs() > 4 || (n[1] as i32 - 128).abs() > 4)
        .count();
    assert!(
        perturbed > 200,
        "expected procedural bumps to perturb tangent-space normals, got {perturbed} pixels"
    );
}

#[test]
fn tex_pipe_stripe_and_preset_layer_produce_expected_pbr_contrast() {
    let loaded = load_input_or_inline_with_roots("box1 = box(2, 2, 0.5)", &[]).expect("load box");
    let opts = BakeOptions {
        resolution: 96,
        ao_samples: 4,
        ..Default::default()
    };

    // Unnamed single-pipeline script defaults to "default" and starts from preset(...)
    let prog = ShaderProgram::compile(
        r##"
preset("rusted_steel", rust=0.0, wear=0.0)
  | stripe(axis=bx, pos=0.5, width=0.45, color="#f5f0e0", rough=0.88, metal=0.0, bump=0.15)
"##,
    )
    .expect("compile unnamed preset|stripe");
    assert!(prog.get_default().is_some());

    let bundle = bake_scene_with_shaders(&loaded, Some(&prog), None, &BTreeMap::new(), 1.2, 7, &opts)
        .expect("bake preset|stripe");
    assert_eq!(bundle.summary.parts[0].preset, "shader:default");

    let tex = &bundle.textured_parts[0].textures;
    let (_, bm) = &bundle.baked_maps[0];
    let mut nonmetal_bright = 0usize;
    let mut metal_steel = 0usize;
    for i in 0..bm.coverage.len() {
        if !bm.coverage[i] {
            continue;
        }
        let r = tex.albedo_rgb[i * 3];
        let m = tex.orm_rgb[i * 3 + 2];
        if r > 210 && m < 30 {
            nonmetal_bright += 1;
        } else if m > 200 {
            metal_steel += 1;
        }
    }
    assert!(
        nonmetal_bright > 100 && metal_steel > 100,
        "expected both painted non-metal stripe ({nonmetal_bright}) and metallic bare steel ({metal_steel})"
    );
}

#[test]
fn sculta_embedded_at_tex_directives_compile_and_bake_glb_and_preview() {
    let embedded_script = r##"
# Standard Sculta geometry with embedded Tex-Pipe PBR shader directives
# @tex body = pbr(color="#cc4418", rough=0.28, metal=0.12)
# @tex   | stripe(axis=by, pos=0.5, width=0.16, color="#f4eedb", rough=0.25)
# @tex   | weave(scale=24, mask=(bx > 0.65) && (nz > 0.4))
# @tex pin = preset("brushed_steel", wear=0.4) | hex(scale=16, bump=0.15)

body = box(2.0, 1.2, 0.4, z0=0) | bevel(vertical, 0.08, segs=2)
pin = cyl(0.25, 0.6, z0=0.4)
"##;

    let extracted = extract_sculta_tex_directives(embedded_script).expect("extract # @tex");
    assert!(extracted.contains("body = pbr("));
    assert!(extracted.contains("pin = preset("));
    assert!(extract_sculta_tex_directives("b = box(1,1,1)\n# regular comment").is_none());

    // Core sculta-lang ignores # @tex comments, while sculta-tex automatically compiles them!
    let loaded = load_input_or_inline_with_roots(embedded_script, &[]).expect("load embedded");
    assert!(loaded.embedded_shaders.is_some());

    let opts = BakeOptions {
        resolution: 96,
        ao_samples: 4,
        ..Default::default()
    };
    let bundle = bake_scene_pbr(&loaded, None, &BTreeMap::new(), &opts).expect("bake embedded");
    assert_eq!(bundle.summary.part_count, 2);
    let presets: Vec<&str> = bundle.summary.parts.iter().map(|p| p.preset.as_str()).collect();
    assert!(presets.contains(&"shader:body"), "got {presets:?}");
    assert!(presets.contains(&"shader:pin"), "got {presets:?}");

    // Export textured GLB & GGX studio preview PNG
    let glb = export_textured_glb_bytes(&bundle.textured_parts, bundle.unit).expect("export glb");
    assert_eq!(&glb[0..4], b"glTF");
    let preview = render_pbr_preview_png_bytes(&bundle.textured_parts, 256, "quad").expect("preview");
    assert_eq!(&preview[0..8], b"\x89PNG\r\n\x1a\n");
    assert!(preview.len() > 2000);
}

#[test]
fn tex_pipe_reports_clean_parse_errors() {
    let cases = [
        ("", "no material pipelines"),
        ("pbr(color=\"#zzzzzz\")", "invalid hex color"),
        ("pbr() | unknown_op()", "unknown pipeline operation"),
        ("pbr() | layer(bogus=1.0)", "unknown parameter"),
        ("pbr(rough=nope_var)", "unknown variable"),
        ("pbr(rough=unknown_fn(1.0))", "unknown function"),
        ("pbr(rough=sin(1.0, 2.0))", "expects 1 argument"),
        ("pbr() | stripe(axis=diag, pos=0.5)", "invalid stripe axis"),
        ("preset(\"not_a_real_preset\")", "unknown preset"),
        ("pbr(color=\"unterminated)", "unterminated string"),
    ];

    for (src, expected_substr) in cases {
        let err = ShaderProgram::compile(src).expect_err(&format!("must fail: {src}"));
        let msg = err.to_string().to_ascii_lowercase();
        assert!(
            msg.contains(expected_substr),
            "for `{src}` expected error containing `{expected_substr}`, got `{msg}`"
        );
        assert!(err.line >= 1 && err.col >= 1);
    }
}

#[test]
fn mcp_exposes_tex_pipe_syntax_and_bakes_inline_shader() {
    let presets = mcp::dispatch_tool("tex_presets", &json!({}), &[]).expect("presets");
    assert!(presets["tex_pipe_syntax"]["ops"].is_array());
    assert!(presets["tex_pipe_syntax"]["example"].is_string());

    let res = mcp::dispatch_tool(
        "tex_bake",
        &json!({
            "input": "part = box(1, 1, 1)",
            "shader": "part = pbr(color=\"#2255aa\", rough=0.3, metal=0.2) | weave(scale=16)",
            "resolution": 64,
            "ao_samples": 4
        }),
        &[],
    )
    .expect("mcp shader bake");
    assert_eq!(res["summary"]["parts"][0]["preset"], "shader:part");
}

#[test]
fn multi_part_scene_bakes_cross_part_contact_ao_and_cavity() {
    // Two separate convex primitives touching at z = 0.24:
    // individually each has mean_ao == 1.0 and zero cavity, but baked together as a scene
    // the upper box casts contact AO and crevice cavity onto the base (and vice versa).
    let single = load_input_or_inline_with_roots(
        "base = cyl(0.62, 0.24, segs=24, at=(0, 0, 0.12))",
        &[],
    )
    .expect("load single base");
    let multi = load_input_or_inline_with_roots(
        "base = cyl(0.62, 0.24, segs=24, at=(0, 0, 0.12))\n\
         housing = box(0.76, 0.56, 0.44, at=(0, 0, 0.46))",
        &[],
    )
    .expect("load multi scene");

    let opts = BakeOptions {
        resolution: 128,
        ao_samples: 12,
        ..Default::default()
    };
    let spec = PbrMaterialSpec::from_preset(MaterialPreset::PaintedMetal);

    let solo_bundle = bake_scene_pbr(&single, Some(&spec), &BTreeMap::new(), &opts).expect("solo");
    let multi_bundle = bake_scene_pbr(&multi, Some(&spec), &BTreeMap::new(), &opts).expect("multi");

    let solo_ao = solo_bundle.summary.parts[0].stats.mean_ao;
    let multi_base = multi_bundle
        .summary
        .parts
        .iter()
        .find(|p| p.part == "base")
        .expect("base summary");
    let multi_housing = multi_bundle
        .summary
        .parts
        .iter()
        .find(|p| p.part == "housing")
        .expect("housing summary");

    assert!(
        solo_ao > 0.99,
        "isolated convex cylinder should have ~1.0 AO, got {solo_ao}"
    );
    assert!(
        multi_base.stats.mean_ao < solo_ao - 0.10,
        "multi-part base should receive cross-part contact AO from housing (solo={solo_ao}, multi={})",
        multi_base.stats.mean_ao
    );
    assert!(
        multi_housing.stats.mean_ao < 0.96,
        "multi-part housing should receive cross-part contact AO from base (got {})",
        multi_housing.stats.mean_ao
    );

    // Also verify close-contact cavity is populated on the base around the housing seam
    let (_, base_maps) = multi_bundle
        .baked_maps
        .iter()
        .find(|(n, _)| n == "base")
        .expect("base maps");
    let contact_cav_texels = base_maps
        .coverage
        .iter()
        .zip(base_maps.cavity.iter())
        .filter(|(&cov, &c)| cov && c > 0.2)
        .count();
    assert!(
        contact_cav_texels > 100,
        "expected cross-part contact cavity texels on base, got {contact_cav_texels}"
    );
}
