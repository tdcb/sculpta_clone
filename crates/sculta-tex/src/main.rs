//! `sculta-tex`: CLI and opt-in stdio MCP binary for pure-Rust geometry map baking,
//! 3D procedural PBR material synthesis (metal, rust, chipped paint, edge wear, grime),
//! tangent-space ORM `.glb` export, and Cook-Torrance GGX studio preview rendering.

use sculta_tex::{
    bake_scene_with_shaders, load_input_or_inline_with_roots, load_shader_or_inline_with_roots,
    mcp, parse_color_rgb, write_maps_directory, write_pbr_preview_png, write_textured_glb,
    BakeOptions, MaterialPreset, PbrMaterialSpec,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use std::process;

fn print_help() {
    println!(
        "sculta-tex {} — pure-Rust geometry map baker & 3D procedural PBR texture pipeline\n\
         \n\
         USAGE:\n\
           sculta-tex bake <input.(sculta|glb|obj|stl)> [OPTIONS]\n\
           sculta-tex presets [--json]\n\
           sculta-tex --mcp [--root DIR]...   (or SCULTA_MCP_ROOT=DIR[:DIR]) limit MCP file access to DIR\n\
           sculta-tex --version\n\
           sculta-tex --help\n\
         \n\
         BAKE OPTIONS:\n\
           --preset <name|auto>     Material preset (default: rusted_steel, or auto when --shader is set)\n\
           --shader <file|inline>   Tex-Pipe programmable 3D PBR shader (.tex file or inline script)\n\
           --part <part>=<preset>   Per-part preset override (repeatable)\n\
           --color <#rrggbb|r,g,b>  Override base sRGB color\n\
           --rust <0..1>            Rust / oxidation patina intensity\n\
           --wear <0..1>            Convex edge-wear / paint chipping intensity\n\
           --grime <0..1>           Crevice & lower-Z grime intensity\n\
           --scratches <0..1>       Micro-scratch intensity\n\
           --scale <f32>            3D procedural noise scale multiplier (default: 1.0)\n\
           --normal-strength <f32>  Tangent-space normal strength (default: 1.0)\n\
           --seed <u32>             Deterministic noise seed (default: 42)\n\
           --res <px>               Square texture resolution 64..2048 (default: 512)\n\
           --ao-samples <n>         Hemisphere AO ray count per texel (default: 16)\n\
           --out <model_pbr.glb>    Export self-contained glTF 2.0 .glb with Albedo+ORM+Normal+TANGENT\n\
           --maps-dir <dir>         Export individual albedo/orm/normal/ao/edge_wear PNGs\n\
           --preview <preview.png>  Render zero-GPU Cook-Torrance GGX + studio IBL preview PNG\n\
           --view <quad|iso|front|back|right|left|top>  Preview camera view (default: quad)\n\
           --size <px>              Preview PNG resolution (default: 1024)\n\
           --json                   Emit machine-readable JSON summary",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return;
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("sculta-tex {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if args[0] == "--mcp" {
        let roots = match sculta_core::fs_roots::parse_mcp_root_args(
            &args[1..],
            std::env::var(sculta_core::fs_roots::ROOT_ENV).ok(),
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("error: {e}");
                process::exit(2);
            }
        };
        if let Err(e) = mcp::run_mcp_stdio(&roots) {
            eprintln!("error: {e}");
            process::exit(1);
        }
        return;
    }

    match args[0].as_str() {
        "presets" => {
            let as_json = args.iter().any(|a| a == "--json");
            if as_json {
                let list: Vec<_> = MaterialPreset::ALL
                    .iter()
                    .map(|p| json!({ "id": p.id(), "description": p.description() }))
                    .collect();
                println!("{}", json!({ "presets": list }));
            } else {
                for p in MaterialPreset::ALL {
                    println!("{:<18} {}", p.id(), p.description());
                }
            }
        }
        "bake" => {
            if let Err((code, msg)) = run_bake(&args[1..]) {
                eprintln!("error: {msg}");
                process::exit(code);
            }
        }
        other => {
            eprintln!("error: unknown subcommand '{other}' (run `sculta-tex --help`)");
            process::exit(2);
        }
    }
}

fn run_bake(args: &[String]) -> Result<(), (i32, String)> {
    if args.is_empty() {
        return Err((2, "missing input file or script after `bake`".into()));
    }
    let input = &args[0];
    let mut preset_name: Option<String> = None;
    let mut shader_input: Option<String> = None;
    let mut part_overrides: BTreeMap<String, PbrMaterialSpec> = BTreeMap::new();
    let mut base_color: Option<[f32; 3]> = None;
    let mut rust: Option<f32> = None;
    let mut edge_wear: Option<f32> = None;
    let mut grime: Option<f32> = None;
    let mut scratches: Option<f32> = None;
    let mut scale = 1.0f32;
    let mut normal_strength = 1.0f32;
    let mut seed = 42u32;
    let mut bake_opts = BakeOptions::default();
    let mut out_glb: Option<String> = None;
    let mut maps_dir: Option<String> = None;
    let mut preview_path: Option<String> = None;
    let mut view = "quad".to_string();
    let mut preview_size = 1024usize;
    let mut as_json = false;

    let mut i = 1usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<&str, (i32, String)> {
            *idx += 1;
            args.get(*idx)
                .map(|s| s.as_str())
                .ok_or_else(|| (2, format!("missing value for {name}")))
        };
        match flag {
            "--preset" => preset_name = Some(next_val(&mut i, "--preset")?.to_string()),
            "--shader" => shader_input = Some(next_val(&mut i, "--shader")?.to_string()),
            "--part" => {
                let raw = next_val(&mut i, "--part")?;
                let Some((pname, pspec)) = raw.split_once('=') else {
                    return Err((2, format!("--part expects <part>=<preset>, got '{raw}'")));
                };
                let p = MaterialPreset::parse(pspec).map_err(|e| (2, e))?;
                part_overrides.insert(pname.to_string(), PbrMaterialSpec::from_preset(p));
            }
            "--color" => {
                let raw = next_val(&mut i, "--color")?;
                base_color = Some(parse_color_rgb(raw).map_err(|e| (2, e.to_string()))?);
            }
            "--rust" => {
                rust = Some(
                    next_val(&mut i, "--rust")?
                        .parse()
                        .map_err(|_| (2, "invalid --rust float".into()))?,
                );
            }
            "--wear" | "--edge-wear" => {
                edge_wear = Some(
                    next_val(&mut i, flag)?
                        .parse()
                        .map_err(|_| (2, "invalid --wear float".into()))?,
                );
            }
            "--grime" => {
                grime = Some(
                    next_val(&mut i, "--grime")?
                        .parse()
                        .map_err(|_| (2, "invalid --grime float".into()))?,
                );
            }
            "--scratches" => {
                scratches = Some(
                    next_val(&mut i, "--scratches")?
                        .parse()
                        .map_err(|_| (2, "invalid --scratches float".into()))?,
                );
            }
            "--scale" => {
                scale = next_val(&mut i, "--scale")?
                    .parse()
                    .map_err(|_| (2, "invalid --scale float".into()))?;
            }
            "--normal-strength" => {
                normal_strength = next_val(&mut i, "--normal-strength")?
                    .parse()
                    .map_err(|_| (2, "invalid --normal-strength float".into()))?;
            }
            "--seed" => {
                seed = next_val(&mut i, "--seed")?
                    .parse()
                    .map_err(|_| (2, "invalid --seed integer".into()))?;
            }
            "--res" | "--resolution" => {
                bake_opts.resolution = next_val(&mut i, flag)?
                    .parse()
                    .map_err(|_| (2, "invalid --res integer".into()))?;
            }
            "--ao-samples" => {
                bake_opts.ao_samples = next_val(&mut i, "--ao-samples")?
                    .parse()
                    .map_err(|_| (2, "invalid --ao-samples integer".into()))?;
            }
            "--out" => out_glb = Some(next_val(&mut i, "--out")?.to_string()),
            "--maps-dir" => maps_dir = Some(next_val(&mut i, "--maps-dir")?.to_string()),
            "--preview" => preview_path = Some(next_val(&mut i, "--preview")?.to_string()),
            "--view" => view = next_val(&mut i, "--view")?.to_string(),
            "--size" => {
                preview_size = next_val(&mut i, "--size")?
                    .parse()
                    .map_err(|_| (2, "invalid --size integer".into()))?;
            }
            "--json" => as_json = true,
            other => return Err((2, format!("unknown option '{other}'"))),
        }
        i += 1;
    }

    let loaded = load_input_or_inline_with_roots(input, &[]).map_err(|e| (1, e.to_string()))?;
    let shader_prog = match shader_input {
        Some(ref s) => Some(load_shader_or_inline_with_roots(s, &[]).map_err(|e| (2, e.to_string()))?),
        None => None,
    };

    let effective_preset = match preset_name {
        Some(p) => p,
        None if shader_prog.is_some() || loaded.embedded_shaders.is_some() => "auto".to_string(),
        None => "rusted_steel".to_string(),
    };

    let default_spec = if effective_preset.eq_ignore_ascii_case("auto") {
        None
    } else {
        let preset = MaterialPreset::parse(&effective_preset).map_err(|e| (2, e))?;
        Some(PbrMaterialSpec {
            preset,
            base_color,
            rust,
            edge_wear,
            grime,
            scratches,
            scale,
            normal_strength,
            roughness_bias: 0.0,
            seed,
        })
    };

    let bundle = bake_scene_with_shaders(
        &loaded,
        shader_prog.as_ref(),
        default_spec.as_ref(),
        &part_overrides,
        normal_strength,
        seed,
        &bake_opts,
    )
    .map_err(|e| (1, e.to_string()))?;

    if let Some(ref p) = out_glb {
        write_textured_glb(&bundle.textured_parts, bundle.unit, Path::new(p))
            .map_err(|e| (1, e))?;
    }
    let mut maps_written = Vec::new();
    if let Some(ref d) = maps_dir {
        maps_written = write_maps_directory(&bundle, Path::new(d))
            .map_err(|e| (1, e.to_string()))?;
    }
    if let Some(ref p) = preview_path {
        write_pbr_preview_png(&bundle.textured_parts, Path::new(p), preview_size, &view)
            .map_err(|e| (1, e))?;
    }

    if as_json {
        println!(
            "{}",
            json!({
                "summary": bundle.summary,
                "out": out_glb,
                "maps_count": maps_written.len(),
                "preview": preview_path
            })
        );
    } else {
        println!(
            "OK baked {} part(s) @ {}px in {:.1}ms",
            bundle.summary.part_count, bundle.summary.resolution, bundle.summary.elapsed_ms
        );
        for ps in &bundle.summary.parts {
            println!(
                "  - {}: preset={} V={} T={} uv={:.1}% ao={:.2} rough={:.2} metal={:.2}",
                ps.part,
                ps.preset,
                ps.vertices,
                ps.triangles,
                ps.stats.uv_coverage * 100.0,
                ps.stats.mean_ao,
                ps.stats.mean_roughness,
                ps.stats.mean_metallic
            );
        }
        if let Some(ref p) = out_glb {
            println!("  glb: {p}");
        }
        if !maps_written.is_empty() {
            println!("  maps: {} PNGs", maps_written.len());
        }
        if let Some(ref p) = preview_path {
            println!("  preview: {p}");
        }
    }
    Ok(())
}
