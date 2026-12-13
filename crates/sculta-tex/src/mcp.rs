//! Opt-in JSON-RPC 2.0 stdio MCP server for `sculta-tex`.
//!
//! Exposes 3 compact tools without touching `sculta-mcp`'s core token budget:
//! - `tex_bake`: Bake geometry maps (AO, curvature, cavity) + 3D procedural PBR textures
//!   (metal, rust, chipped paint, edge wear, grime, copper patina, concrete, wood) onto a
//!   `.sculta`/`.glb`/`.obj`/`.stl` asset, exporting a textured `.glb`, individual PNG maps,
//!   and/or a Cook-Torrance GGX studio preview PNG.
//! - `tex_presets`: List all built-in procedural PBR smart material presets.
//! - `tex_inspect`: Inspect a mesh/script's UV coverage, triangle count, and auto-inferred PBR presets.

use crate::baker::BakeOptions;
use crate::export_glb::write_textured_glb;
use crate::materials::{MaterialPreset, PbrMaterialSpec};
use crate::preview::write_pbr_preview_png;
use crate::{
    bake_scene_with_shaders, load_input_or_inline_with_roots, load_shader_or_inline_with_roots,
    parse_color_rgb, write_maps_directory,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

pub fn tools_list_json() -> Value {
    json!([
        {
            "name": "tex_bake",
            "description": "Bake geometry maps (AO, edge-wear, cavity) + 3D procedural PBR textures (albedo, ORM, tangent-space normal) onto a .sculta/.glb/.obj/.stl or inline Sculta-Pipe script; export textured .glb, PNG maps, and/or GGX studio preview.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to .sculta/.glb/.obj/.stl or inline Sculta-Pipe script" },
                    "shader": { "type": "string", "description": "Optional Tex-Pipe 3D PBR shader script (inline or .tex file path); overrides matching parts or 'default'" },
                    "preset": { "type": "string", "description": "Preset name or 'auto' (default 'rusted_steel', or 'auto' when shader is set)" },
                    "color": { "type": "string", "description": "Optional base color override (#rrggbb or r,g,b)" },
                    "rust": { "type": "number", "description": "Rust/patina amount 0..1" },
                    "edge_wear": { "type": "number", "description": "Convex edge-wear / paint chipping 0..1" },
                    "grime": { "type": "number", "description": "Crevice & lower-Z grime 0..1" },
                    "scratches": { "type": "number", "description": "Micro-scratch intensity 0..1" },
                    "scale": { "type": "number", "description": "Noise frequency scale (default 1.0)" },
                    "normal_strength": { "type": "number", "description": "Tangent-space normal map strength (default 1.0)" },
                    "seed": { "type": "integer", "description": "Deterministic noise seed (default 42)" },
                    "resolution": { "type": "integer", "description": "Texture size in px (64..2048, default 512)" },
                    "ao_samples": { "type": "integer", "description": "Hemisphere AO rays per texel (default 16)" },
                    "out": { "type": "string", "description": "Output textured .glb path" },
                    "maps_dir": { "type": "string", "description": "Optional directory to write albedo/orm/normal/ao/edge_wear PNGs" },
                    "preview": { "type": "string", "description": "Optional GGX studio preview PNG path" },
                    "view": { "type": "string", "enum": ["quad", "iso", "front", "back", "right", "left", "top"] },
                    "size": { "type": "integer", "description": "Preview PNG size in px (default 768)" }
                },
                "required": ["input"]
            }
        },
        {
            "name": "tex_presets",
            "description": "List all built-in 3D procedural PBR smart material presets and their properties.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "tex_inspect",
            "description": "Inspect parts, vertex/face counts, UV presence, and auto-inferred PBR presets for a .sculta/.glb/.obj/.stl input without baking.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" }
                },
                "required": ["input"]
            }
        }
    ])
}

pub fn run_mcp_stdio(roots: &[PathBuf]) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                writeln!(out, "{err}")?;
                out.flush()?;
                continue;
            }
        };

        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        if method == "notifications/initialized" || id.is_null() && method.starts_with("notifications/") {
            continue;
        }

        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "sculta-tex",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tools_list_json() }
            }),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(Value::Null);
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                match dispatch_tool(name, &args, roots) {
                    Ok(payload) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": payload.to_string() }]
                        }
                    }),
                    Err(msg) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "isError": true,
                            "content": [{ "type": "text", "text": msg }]
                        }
                    }),
                }
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("method not found: {method}") }
            }),
        };

        writeln!(out, "{resp}")?;
        out.flush()?;
    }
    Ok(())
}

fn check_out_path(roots: &[PathBuf], p: &str, what: &str) -> Result<(), String> {
    sculta_core::fs_roots::check_inside_roots(roots, p, what)
}

pub fn dispatch_tool(name: &str, args: &Value, roots: &[PathBuf]) -> Result<Value, String> {
    match name {
        "tex_presets" => {
            let list: Vec<Value> = MaterialPreset::ALL
                .iter()
                .map(|p| json!({ "id": p.id(), "description": p.description() }))
                .collect();
            Ok(json!({
                "presets": list,
                "tex_pipe_syntax": {
                    "bases": ["pbr(color=#rrggbb|(r,g,b), rough=expr, metal=expr, height=expr)", "preset(\"name\", color=, rust=, wear=, grime=, scratches=, scale=, seed=)"],
                    "ops": [
                        "layer(color=, rough=, metal=, height=, bump=, mask=) [alias: coat]",
                        "bump(amount=expr, mask=expr)",
                        "stripe(axis=x|y|z|bx|by|bz, pos=, width=, color=, rough=, metal=, bump=, soft=0.008, mask=)",
                        "weave(scale=24, color_a=, color_b=, rough_a=0.22, rough_b=0.38, metal=0.12, bump=0.14, mask=)",
                        "checker(scale=8, color_a=, color_b=, rough=, metal=, bump=0, mask=)",
                        "bricks(scale=6, mortar=0.08, color=, mortar_color=, rough=0.84, bump=0.18, mask=)",
                        "hex(scale=12, gap=0.08, color=, gap_color=, rough=, metal=, bump=0.16, mask=)",
                        "panel_lines(scale=3, width=0.02, depth=0.18, color=, mask=)"
                    ],
                    "vars": "x, y, z, bx, by, bz (height_z), nx, ny, nz, ao, edge_wear (wear), cavity, u, v",
                    "funcs": "sin, cos, abs, sqrt, pow, min, max, clamp, lerp/mix, smoothstep, step, floor, fract, perlin, fbm, ridged, warped, worley, worley_edge, brushed, scratches",
                    "embed_in_sculta": "Prefix lines with '# @tex ' inside .sculta files",
                    "example": "body = pbr(color=\"#c84c24\", rough=0.26, metal=0.14) | stripe(axis=by, pos=0.62, width=0.08, color=\"#f4eedc\") | layer(color=\"#b8bec6\", rough=0.22, metal=0.95, bump=-0.12, mask=smoothstep(0.3, 0.5, edge_wear))"
                }
            }))
        }
        "tex_inspect" => {
            let input = args
                .get("input")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required 'input'".to_string())?;
            let loaded = load_input_or_inline_with_roots(input, roots).map_err(|e| e.to_string())?;
            let parts: Vec<Value> = loaded
                .parts
                .iter()
                .map(|(pname, m)| {
                    let mat = m.materials.first();
                    let (mname, met, rgh) = match mat {
                        Some(mt) => (mt.name.as_str(), mt.metallic, mt.roughness),
                        None => ("default", 0.0, 0.55),
                    };
                    let has_uvs = m.faces.iter().all(|f| f.uvs.len() == f.verts.len() && !f.uvs.is_empty());
                    json!({
                        "part": pname,
                        "vertices": m.verts.len(),
                        "faces": m.faces.len(),
                        "has_uvs": has_uvs,
                        "inferred_preset": MaterialPreset::infer(pname, mname, met, rgh).id()
                    })
                })
                .collect();
            Ok(json!({ "part_count": parts.len(), "parts": parts }))
        }
        "tex_bake" => {
            let input = args
                .get("input")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "missing required 'input'".to_string())?;
            let loaded = load_input_or_inline_with_roots(input, roots).map_err(|e| e.to_string())?;
            let shader_prog = match args.get("shader").and_then(|v| v.as_str()) {
                Some(s) => Some(
                    load_shader_or_inline_with_roots(s, roots).map_err(|e| e.to_string())?,
                ),
                None => None,
            };

            let normal_strength = args
                .get("normal_strength")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or(1.0);
            let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(42) as u32;

            let preset_opt = args.get("preset").and_then(|v| v.as_str());
            let preset_str = match preset_opt {
                Some(p) => p,
                None if shader_prog.is_some() || loaded.embedded_shaders.is_some() => "auto",
                None => "rusted_steel",
            };
            let default_spec = if preset_str.eq_ignore_ascii_case("auto") {
                None
            } else {
                let preset = MaterialPreset::parse(preset_str)?;
                let mut spec = PbrMaterialSpec::from_preset(preset);
                if let Some(c) = args.get("color").and_then(|v| v.as_str()) {
                    spec.base_color = Some(parse_color_rgb(c).map_err(|e| e.to_string())?);
                }
                spec.rust = args.get("rust").and_then(|v| v.as_f64()).map(|v| v as f32);
                spec.edge_wear = args.get("edge_wear").and_then(|v| v.as_f64()).map(|v| v as f32);
                spec.grime = args.get("grime").and_then(|v| v.as_f64()).map(|v| v as f32);
                spec.scratches = args.get("scratches").and_then(|v| v.as_f64()).map(|v| v as f32);
                if let Some(sc) = args.get("scale").and_then(|v| v.as_f64()) {
                    spec.scale = sc as f32;
                }
                spec.normal_strength = normal_strength;
                spec.seed = seed;
                Some(spec)
            };

            let mut bake_opts = BakeOptions::default();
            if let Some(res) = args.get("resolution").and_then(|v| v.as_u64()) {
                bake_opts.resolution = (res as u32).clamp(64, 2048);
            }
            if let Some(ao) = args.get("ao_samples").and_then(|v| v.as_u64()) {
                bake_opts.ao_samples = (ao as u32).min(64);
            }

            let bundle = bake_scene_with_shaders(
                &loaded,
                shader_prog.as_ref(),
                default_spec.as_ref(),
                &BTreeMap::new(),
                normal_strength,
                seed,
                &bake_opts,
            )
            .map_err(|e| e.to_string())?;

            let mut out_glb_written = None;
            if let Some(out_p) = args.get("out").and_then(|v| v.as_str()) {
                check_out_path(roots, out_p, "out path")?;
                write_textured_glb(&bundle.textured_parts, bundle.unit, Path::new(out_p))?;
                out_glb_written = Some(out_p.to_string());
            }

            let mut maps_written = Vec::new();
            if let Some(dir_p) = args.get("maps_dir").and_then(|v| v.as_str()) {
                check_out_path(roots, dir_p, "maps_dir path")?;
                let paths = write_maps_directory(&bundle, Path::new(dir_p)).map_err(|e| e.to_string())?;
                maps_written = paths.into_iter().map(|p| p.to_string_lossy().to_string()).collect();
            }

            let mut preview_written = None;
            if let Some(prev_p) = args.get("preview").and_then(|v| v.as_str()) {
                check_out_path(roots, prev_p, "preview path")?;
                let view = args.get("view").and_then(|v| v.as_str()).unwrap_or("quad");
                let size = args.get("size").and_then(|v| v.as_u64()).unwrap_or(768) as usize;
                write_pbr_preview_png(&bundle.textured_parts, Path::new(prev_p), size, view)?;
                preview_written = Some(prev_p.to_string());
            }

            Ok(json!({
                "summary": bundle.summary,
                "out": out_glb_written,
                "maps": maps_written,
                "preview": preview_written
            }))
        }
        other => Err(format!("unknown tool '{other}'")),
    }
}
