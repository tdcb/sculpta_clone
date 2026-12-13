//! `sculta-tex`: Opt-in pure-Rust geometry map baker, 3D procedural PBR material engine
//! (brushed steel, rust, chipped paint, edge wear, verdigris copper, grime, concrete, wood),
//! MikkTSpace tangent-space `.glb` exporter, and Cook-Torrance GGX studio previewer for Sculta.

pub mod baker;
pub mod dsl;
pub mod export_glb;
pub mod materials;
pub mod mcp;
pub mod noise;
pub mod png;
pub mod preview;
pub mod tangent;

pub use baker::{bake_geometry_maps, bake_geometry_maps_with_occluder, BakeOptions, BakedMaps, SceneOccluder};
pub use dsl::{extract_sculta_tex_directives, CompiledShader, ShaderParseError, ShaderProgram};
pub use export_glb::{export_textured_glb_bytes, write_textured_glb, TexturedPart};
pub use materials::{
    generate_pbr_from_shader, generate_pbr_textures, GeneratedTextures, MaterialPreset,
    PbrMaterialSpec, TextureStats,
};
pub use preview::{render_pbr_preview_png_bytes, write_pbr_preview_png};
pub use tangent::{build_render_mesh, RenderMesh};

use sculta_core::import::{import_mesh_bytes, read_glb_parts};
use sculta_core::uv::unwrap_lscm;
use sculta_core::{PolyMesh, Scene, Unit};
use sculta_lang::{eval_script, Dialect};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum TexError {
    #[error("invalid option: {0}")]
    InvalidOption(String),
    #[error("invalid or empty geometry: {0}")]
    InvalidGeometry(String),
    #[error("UV unwrap failed: {0}")]
    Uv(String),
    #[error("export error: {0}")]
    Export(String),
    #[error("sculta-lang evaluation error: {0}")]
    Lang(String),
    #[error("tex-pipe shader error: {0}")]
    Shader(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, TexError>;

/// Loaded geometry normalized into named parts plus scene unit.
#[derive(Debug, Clone)]
pub struct LoadedTexScene {
    pub parts: Vec<(String, PolyMesh)>,
    pub unit: Unit,
    /// Optional Tex-Pipe shader program extracted from `# @tex` directives inside `.sculta` scripts.
    pub embedded_shaders: Option<ShaderProgram>,
}

/// Summary report returned after baking a part or multi-part scene.
#[derive(Debug, Clone, Serialize)]
pub struct BakedPartSummary {
    pub part: String,
    pub preset: String,
    pub vertices: usize,
    pub triangles: usize,
    pub auto_unwrapped: bool,
    pub stats: TextureStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct BakeSceneResult {
    pub part_count: usize,
    pub resolution: u32,
    pub elapsed_ms: f64,
    pub parts: Vec<BakedPartSummary>,
}

/// Full output bundle from [`bake_scene_pbr`].
pub struct BakedSceneBundle {
    pub textured_parts: Vec<TexturedPart>,
    pub baked_maps: Vec<(String, BakedMaps)>,
    pub unit: Unit,
    pub summary: BakeSceneResult,
}

fn check_root(roots: &[PathBuf], p: &Path, what: &str) -> Result<()> {
    sculta_core::fs_roots::check_inside_roots(roots, &p.to_string_lossy(), what)
        .map_err(|e| TexError::Io(std::io::Error::new(std::io::ErrorKind::PermissionDenied, e)))
}

/// Load a `.sculta`, `.glb`, `.obj`, or `.stl` file (or inline `Sculta-Pipe` script).
pub fn load_input_or_inline_with_roots(input: &str, roots: &[PathBuf]) -> Result<LoadedTexScene> {
    let trimmed = input.trim();
    let looks_like_script = trimmed.contains('\n')
        || trimmed.contains('|')
        || trimmed.contains('=')
        || trimmed.starts_with("units(");
    if !looks_like_script {
        let p = Path::new(trimmed);
        if p.exists() {
            return load_path_with_roots(p, roots);
        }
        // If it looks like a file path with an extension, surface a clean I/O error
        if matches!(
            p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
            Some("sculta" | "glb" | "obj" | "stl")
        ) {
            return load_path_with_roots(p, roots);
        }
    }
    eval_sculta_input(input, roots)
}

/// Load a Tex-Pipe shader program from either a file path or an inline Tex-Pipe script.
pub fn load_shader_or_inline_with_roots(input: &str, roots: &[PathBuf]) -> Result<ShaderProgram> {
    let trimmed = input.trim();
    let looks_like_inline = trimmed.contains('\n')
        || trimmed.contains('|')
        || trimmed.contains('(')
        || trimmed.contains('=');
    if !looks_like_inline {
        let p = Path::new(trimmed);
        let has_shader_ext = matches!(
            p.extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
                .as_deref(),
            Some("tex" | "texpipe" | "shader" | "sculta" | "txt")
        );
        if p.exists() || has_shader_ext {
            check_root(roots, p, "shader path")?;
            let src = std::fs::read_to_string(p)?;
            if p.extension()
                .and_then(|e| e.to_str())
                .map(|s| s.eq_ignore_ascii_case("sculta"))
                .unwrap_or(false)
            {
                let extracted = extract_sculta_tex_directives(&src).ok_or_else(|| {
                    TexError::Shader(format!("no '# @tex' directives found in '{}'", p.display()))
                })?;
                return ShaderProgram::compile(&extracted)
                    .map_err(|e| TexError::Shader(e.to_string()));
            }
            return ShaderProgram::compile(&src).map_err(|e| TexError::Shader(e.to_string()));
        }
    }
    ShaderProgram::compile(input).map_err(|e| TexError::Shader(e.to_string()))
}

/// Load a `.sculta`, `.glb`, `.obj`, or `.stl` file from disk.
pub fn load_path_with_roots(path: &Path, roots: &[PathBuf]) -> Result<LoadedTexScene> {
    check_root(roots, path, "input path")?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let bytes = std::fs::read(path)?;
    match ext.as_str() {
        "glb" => {
            let parts = read_glb_parts(&bytes, None).map_err(TexError::InvalidGeometry)?;
            if parts.is_empty() {
                return Err(TexError::InvalidGeometry("GLB contained no mesh parts".into()));
            }
            Ok(LoadedTexScene {
                parts,
                unit: Unit::Meter,
                embedded_shaders: None,
            })
        }
        "obj" | "stl" => {
            let mesh = import_mesh_bytes(&bytes, &ext).map_err(TexError::InvalidGeometry)?;
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("part")
                .to_string();
            Ok(LoadedTexScene {
                parts: vec![(name, mesh)],
                unit: Unit::Meter,
                embedded_shaders: None,
            })
        }
        "sculta" | "" => {
            let src = std::str::from_utf8(&bytes)
                .map_err(|e| TexError::Lang(format!("non-UTF8 Sculta script: {e}")))?;
            eval_sculta_input(src, roots)
        }
        other => Err(TexError::InvalidOption(format!(
            "unsupported input extension '.{other}' (expected .sculta, .glb, .obj, .stl)"
        ))),
    }
}

fn eval_sculta_input(src: &str, roots: &[PathBuf]) -> Result<LoadedTexScene> {
    let mut scene = Scene::new();
    if !roots.is_empty() {
        scene.set_fs_import_roots(roots.to_vec());
    }
    eval_script(&mut scene, Dialect::Pipe, src).map_err(TexError::Lang)?;
    let mut parts = Vec::new();
    for name in scene.part_names() {
        if let Ok(m) = scene.get_part(&name) {
            if !m.faces.is_empty() {
                parts.push((name, (**m).clone()));
            }
        }
    }
    if parts.is_empty() {
        return Err(TexError::InvalidGeometry(
            "Sculta script produced no named geometry parts".into(),
        ));
    }
    let embedded_shaders = match extract_sculta_tex_directives(src) {
        Some(tex_src) => Some(
            ShaderProgram::compile(&tex_src).map_err(|e| TexError::Shader(e.to_string()))?,
        ),
        None => None,
    };
    Ok(LoadedTexScene {
        parts,
        unit: scene.unit,
        embedded_shaders,
    })
}

/// Bake procedural PBR textures across a single `PolyMesh`.
pub fn bake_mesh_pbr(
    name: &str,
    mesh: &PolyMesh,
    spec: &PbrMaterialSpec,
    bake_opts: &BakeOptions,
) -> Result<(TexturedPart, BakedMaps, BakedPartSummary)> {
    bake_mesh_pbr_inner(name, mesh, spec, bake_opts, None)
}

fn bake_mesh_pbr_inner(
    name: &str,
    mesh: &PolyMesh,
    spec: &PbrMaterialSpec,
    bake_opts: &BakeOptions,
    occluder: Option<&SceneOccluder>,
) -> Result<(TexturedPart, BakedMaps, BakedPartSummary)> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err(TexError::InvalidGeometry(format!(
            "part '{name}' has no geometry"
        )));
    }
    let mut work = mesh.clone();
    let has_uvs = work
        .faces
        .iter()
        .all(|f| f.uvs.len() == f.verts.len() && !f.uvs.is_empty());
    let auto_unwrapped = if !has_uvs {
        unwrap_lscm(&mut work, 45.0, 0.015).map_err(TexError::Uv)?;
        true
    } else {
        false
    };

    let render_mesh = build_render_mesh(&work, bake_opts.smooth_angle_deg);
    let baked = bake_geometry_maps_with_occluder(&work, &render_mesh, bake_opts, occluder);
    let textures = generate_pbr_textures(&baked, spec);
    let summary = BakedPartSummary {
        part: name.to_string(),
        preset: spec.preset.id().to_string(),
        vertices: render_mesh.positions.len(),
        triangles: render_mesh.indices.len() / 3,
        auto_unwrapped,
        stats: textures.stats.clone(),
    };
    let part = TexturedPart {
        name: name.to_string(),
        material_name: format!("{}_{}", name, spec.preset.id()),
        mesh: render_mesh,
        textures,
    };
    Ok((part, baked, summary))
}

/// Bake procedural PBR textures across a single `PolyMesh` using a compiled Tex-Pipe shader.
pub fn bake_mesh_with_shader(
    name: &str,
    mesh: &PolyMesh,
    shader: &CompiledShader,
    normal_strength: f32,
    seed: u32,
    bake_opts: &BakeOptions,
) -> Result<(TexturedPart, BakedMaps, BakedPartSummary)> {
    bake_mesh_with_shader_inner(name, mesh, shader, normal_strength, seed, bake_opts, None)
}

fn bake_mesh_with_shader_inner(
    name: &str,
    mesh: &PolyMesh,
    shader: &CompiledShader,
    normal_strength: f32,
    seed: u32,
    bake_opts: &BakeOptions,
    occluder: Option<&SceneOccluder>,
) -> Result<(TexturedPart, BakedMaps, BakedPartSummary)> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err(TexError::InvalidGeometry(format!(
            "part '{name}' has no geometry"
        )));
    }
    let mut work = mesh.clone();
    let has_uvs = work
        .faces
        .iter()
        .all(|f| f.uvs.len() == f.verts.len() && !f.uvs.is_empty());
    let auto_unwrapped = if !has_uvs {
        unwrap_lscm(&mut work, 45.0, 0.015).map_err(TexError::Uv)?;
        true
    } else {
        false
    };

    let render_mesh = build_render_mesh(&work, bake_opts.smooth_angle_deg);
    let baked = bake_geometry_maps_with_occluder(&work, &render_mesh, bake_opts, occluder);
    let textures = generate_pbr_from_shader(&baked, shader, normal_strength, seed);
    let summary = BakedPartSummary {
        part: name.to_string(),
        preset: format!("shader:{}", shader.name),
        vertices: render_mesh.positions.len(),
        triangles: render_mesh.indices.len() / 3,
        auto_unwrapped,
        stats: textures.stats.clone(),
    };
    let part = TexturedPart {
        name: name.to_string(),
        material_name: format!("{}_shader_{}", name, shader.name),
        mesh: render_mesh,
        textures,
    };
    Ok((part, baked, summary))
}

/// Bake procedural PBR textures for every part in `loaded`.
///
/// When `default_spec` is `None` (`auto` mode), each part's preset is inferred from its
/// part/material name and its Sculta `Material::color` is preserved as `base_color` unless
/// overridden in `part_overrides` or `# @tex` embedded directives.
pub fn bake_scene_pbr(
    loaded: &LoadedTexScene,
    default_spec: Option<&PbrMaterialSpec>,
    part_overrides: &BTreeMap<String, PbrMaterialSpec>,
    bake_opts: &BakeOptions,
) -> Result<BakedSceneBundle> {
    let normal_strength = default_spec.map(|s| s.normal_strength).unwrap_or(1.0);
    let seed = default_spec.map(|s| s.seed).unwrap_or(42);
    bake_scene_with_shaders(
        loaded,
        None,
        default_spec,
        part_overrides,
        normal_strength,
        seed,
        bake_opts,
    )
}

/// Bake procedural PBR textures for every part in `loaded`, resolving per-part Tex-Pipe shaders
/// from `shaders` (e.g. `--shader`) or `loaded.embedded_shaders` (`# @tex` directives) before
/// falling back to `part_overrides`, `default_spec`, or automatic preset inference.
pub fn bake_scene_with_shaders(
    loaded: &LoadedTexScene,
    shaders: Option<&ShaderProgram>,
    default_spec: Option<&PbrMaterialSpec>,
    part_overrides: &BTreeMap<String, PbrMaterialSpec>,
    normal_strength: f32,
    seed: u32,
    bake_opts: &BakeOptions,
) -> Result<BakedSceneBundle> {
    let t0 = std::time::Instant::now();
    let mut textured_parts = Vec::with_capacity(loaded.parts.len());
    let mut baked_maps = Vec::with_capacity(loaded.parts.len());
    let mut summaries = Vec::with_capacity(loaded.parts.len());
    let embedded = loaded.embedded_shaders.as_ref();

    // Build one combined scene BVH for multi-part scenes so adjacent/touching parts cast
    // realistic cross-part ambient occlusion and contact-joint cavity shadows onto each other.
    let scene_occluder = if bake_opts.ao_samples > 0 && loaded.parts.len() > 1 {
        let occ = SceneOccluder::from_meshes(loaded.parts.iter().map(|(_, m)| m));
        if occ.is_empty() {
            None
        } else {
            Some(occ)
        }
    } else {
        None
    };

    for (name, mesh) in &loaded.parts {
        // Priority:
        // 1. Explicit named shader in `--shader`
        // 2. Named shader in embedded `# @tex`
        // 3. Explicit `--part <name>=<preset>` override
        // 4. Default unnamed shader in `--shader`
        // 5. Default unnamed shader in embedded `# @tex`
        // 6. `--preset` default_spec or auto-inferred preset
        let exact_shader = shaders
            .and_then(|p| p.get_exact(name))
            .or_else(|| embedded.and_then(|p| p.get_exact(name)));

        let chosen_shader = if exact_shader.is_some() {
            exact_shader
        } else if part_overrides.contains_key(name) {
            None
        } else {
            shaders
                .and_then(|p| p.get_default())
                .or_else(|| embedded.and_then(|p| p.get_default()))
        };

        let (tp, bm, sum) = if let Some(shader) = chosen_shader {
            bake_mesh_with_shader_inner(
                name,
                mesh,
                shader,
                normal_strength,
                seed,
                bake_opts,
                scene_occluder.as_ref(),
            )?
        } else {
            let resolved_spec = if let Some(ov) = part_overrides.get(name) {
                ov.clone()
            } else if let Some(def) = default_spec {
                def.clone()
            } else {
                infer_part_spec(name, mesh, normal_strength, seed)
            };
            bake_mesh_pbr_inner(name, mesh, &resolved_spec, bake_opts, scene_occluder.as_ref())?
        };
        textured_parts.push(tp);
        baked_maps.push((name.clone(), bm));
        summaries.push(sum);
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let summary = BakeSceneResult {
        part_count: summaries.len(),
        resolution: bake_opts.resolution,
        elapsed_ms,
        parts: summaries,
    };
    Ok(BakedSceneBundle {
        textured_parts,
        baked_maps,
        unit: loaded.unit,
        summary,
    })
}

fn infer_part_spec(
    name: &str,
    mesh: &PolyMesh,
    normal_strength: f32,
    seed: u32,
) -> PbrMaterialSpec {
    let mat = mesh.materials.first();
    let (mat_name, color, metallic, roughness) = match mat {
        Some(m) => (
            m.name.as_str(),
            Some([m.color[0], m.color[1], m.color[2]]),
            m.metallic,
            m.roughness,
        ),
        None => ("default", None, 0.0, 0.55),
    };
    let preset = MaterialPreset::infer(name, mat_name, metallic, roughness);
    let mut s = PbrMaterialSpec::from_preset(preset);
    s.normal_strength = normal_strength;
    s.seed = seed;
    let lower_tag = format!("{} {}", name, mat_name).to_ascii_lowercase();
    if lower_tag.contains("glass")
        || lower_tag.contains("window")
        || lower_tag.contains("lens")
        || lower_tag.contains("headlight")
        || lower_tag.contains("signal")
    {
        s.edge_wear = Some(0.0);
        s.rust = Some(0.0);
        s.grime = Some(0.04);
        s.scratches = Some(0.0);
        s.roughness_bias = -0.22;
    }
    // Keep author's color when it differs from generic gray default
    if let Some(c) = color {
        let is_default_gray = (c[0] - 0.78).abs() < 0.02
            && (c[1] - 0.80).abs() < 0.02
            && (c[2] - 0.84).abs() < 0.02;
        if !is_default_gray {
            s.base_color = Some(c);
        }
    }
    s
}

/// Write individual PNG maps (`<part>_albedo.png`, `<part>_orm.png`, `<part>_normal.png`,
/// `<part>_ao.png`, `<part>_edge_wear.png`) into `dir`.
pub fn write_maps_directory(bundle: &BakedSceneBundle, dir: &Path) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(dir)?;
    let mut written = Vec::new();
    for (tp, (_, bm)) in bundle.textured_parts.iter().zip(bundle.baked_maps.iter()) {
        let stem = sanitize_filename(&tp.name);
        let w = tp.textures.width;
        let h = tp.textures.height;

        let p_alb = dir.join(format!("{stem}_albedo.png"));
        std::fs::write(&p_alb, png::encode_png_rgb(w, h, &tp.textures.albedo_rgb))?;
        written.push(p_alb);

        let p_orm = dir.join(format!("{stem}_orm.png"));
        std::fs::write(&p_orm, png::encode_png_rgb(w, h, &tp.textures.orm_rgb))?;
        written.push(p_orm);

        let p_nor = dir.join(format!("{stem}_normal.png"));
        std::fs::write(&p_nor, png::encode_png_rgb(w, h, &tp.textures.normal_rgb))?;
        written.push(p_nor);

        let p_ao = dir.join(format!("{stem}_ao.png"));
        std::fs::write(&p_ao, png::encode_grayscale_png(w, h, &bm.ao))?;
        written.push(p_ao);

        let p_wear = dir.join(format!("{stem}_edge_wear.png"));
        std::fs::write(&p_wear, png::encode_grayscale_png(w, h, &bm.edge_wear))?;
        written.push(p_wear);
    }
    Ok(written)
}

/// Parse an sRGB color string (`#rrggbb` hex or `r,g,b` floats in `0..=1`).
pub fn parse_color_rgb(s: &str) -> Result<[f32; 3]> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix('#') {
        if hex.len() == 6 {
            let r = u8::from_str_radix(&hex[0..2], 16)
                .map_err(|_| TexError::InvalidOption(format!("invalid hex color '{s}'")))?;
            let g = u8::from_str_radix(&hex[2..4], 16)
                .map_err(|_| TexError::InvalidOption(format!("invalid hex color '{s}'")))?;
            let b = u8::from_str_radix(&hex[4..6], 16)
                .map_err(|_| TexError::InvalidOption(format!("invalid hex color '{s}'")))?;
            return Ok([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]);
        }
        return Err(TexError::InvalidOption(format!(
            "hex color must be #rrggbb, got '{s}'"
        )));
    }
    let comps: Vec<&str> = t.split(',').collect();
    if comps.len() == 3 {
        let mut out = [0.0f32; 3];
        for (i, c) in comps.iter().enumerate() {
            let v: f32 = c
                .trim()
                .parse()
                .map_err(|_| TexError::InvalidOption(format!("invalid RGB float '{c}'")))?;
            out[i] = v.clamp(0.0, 1.0);
        }
        return Ok(out);
    }
    Err(TexError::InvalidOption(format!(
        "invalid color '{s}' (expected #rrggbb or r,g,b)"
    )))
}

fn sanitize_filename(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "part".into()
    } else {
        out
    }
}
