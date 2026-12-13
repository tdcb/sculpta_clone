//! Pure-Rust 3D procedural PBR material engine.
//!
//! Evaluates seamless 3D object-space procedural materials conditioned on baked
//! geometry maps (`position`, `normal`, `tangent`, `ao`, `edge_wear`, `cavity`, `height_z`)
//! to synthesize full glTF 2.0 / game-engine PBR texture sets:
//! - `albedo_rgb`: sRGB base color
//! - `orm_rgb`: packed `R = Ambient Occlusion`, `G = Roughness`, `B = Metallic`
//! - `normal_rgb`: tangent-space normal map (`[0.5, 0.5, 1.0]` flat) derived from
//!   3D heightfield gradients projected into the mesh's MikkTSpace `(T, B, N)` basis.

use crate::baker::BakedMaps;
use crate::dsl::{CompiledShader, EvalCtx};
use crate::noise::{brushed3, fbm3, ridged3, scratches3, smoothstep, warped_fbm3, worley3};
use serde::{Deserialize, Serialize};

/// Built-in 3D procedural PBR smart material presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialPreset {
    /// Raw machined steel with deep iron-oxide rust blooming from cavities and pitted Worley corrosion.
    RustedSteel,
    /// Satin industrial/automotive painted metal with chipped convex edges revealing bare steel underneath.
    PaintedMetal,
    /// Anisotropic brushed stainless steel with micro-scratches and oiled crevices.
    BrushedSteel,
    /// Metallic copper/bronze with matte teal-green verdigris patina collecting in crevices.
    WeatheredCopper,
    /// Fine bead-blasted anodized aluminum with subtle metallic edge scuffs.
    AnodizedAluminum,
    /// Satin automotive rally paint with subtle clearcoat orange-peel, wheel-arch road grime, and chipped edges.
    RallyPaint,
    /// Rough dark sand-cast iron with pitted grain, subtle rust specks, and burnished highlights on sharp edges.
    CastIron,
    /// Poured architectural concrete with multi-scale aggregate pores, formwork mottling, and crevice grime.
    Concrete,
    /// 3D growth-ring timber grain with anisotropic fiber bump and subtle satin varnish.
    OakWood,
    /// Matte vulcanized rubber with micro-pebble grain and ground-contact dust.
    RubberTire,
}

impl MaterialPreset {
    pub const ALL: &'static [MaterialPreset] = &[
        Self::RustedSteel,
        Self::PaintedMetal,
        Self::BrushedSteel,
        Self::WeatheredCopper,
        Self::AnodizedAluminum,
        Self::RallyPaint,
        Self::CastIron,
        Self::Concrete,
        Self::OakWood,
        Self::RubberTire,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::RustedSteel => "rusted_steel",
            Self::PaintedMetal => "painted_metal",
            Self::BrushedSteel => "brushed_steel",
            Self::WeatheredCopper => "weathered_copper",
            Self::AnodizedAluminum => "anodized_aluminum",
            Self::RallyPaint => "rally_paint",
            Self::CastIron => "cast_iron",
            Self::Concrete => "concrete",
            Self::OakWood => "oak_wood",
            Self::RubberTire => "rubber_tire",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::RustedSteel => "Brushed steel with cavity-driven pitted iron-oxide rust (M=1->0, R=0.28->0.90)",
            Self::PaintedMetal => "Satin painted metal with edge-wear chips revealing bare scratched steel",
            Self::BrushedSteel => "Anisotropic brushed stainless steel with micro-scratches and oiled crevices",
            Self::WeatheredCopper => "Metallic copper/bronze with matte verdigris patina in cavities",
            Self::AnodizedAluminum => "Bead-blasted anodized aluminum with bright metallic edge scuffs",
            Self::RallyPaint => "Automotive satin paint with subtle clearcoat grain, road grime, and edge chips",
            Self::CastIron => "Rough sand-cast iron with pitted normal grain and burnished edges",
            Self::Concrete => "Poured concrete with aggregate pores, mottling, and mossy crevice grime",
            Self::OakWood => "3D growth-ring oak timber with anisotropic fiber normal bump",
            Self::RubberTire => "Matte vulcanized dark rubber with fine grain and lower-Z road dust",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "rusted_steel" | "rust" | "rusty_steel" | "rusty_metal" => Ok(Self::RustedSteel),
            "painted_metal" | "paint" | "chipped_paint" => Ok(Self::PaintedMetal),
            "brushed_steel" | "steel" | "metal" | "brushed_metal" => Ok(Self::BrushedSteel),
            "weathered_copper" | "copper" | "bronze" | "patina" => Ok(Self::WeatheredCopper),
            "anodized_aluminum" | "anodized" | "aluminum" | "aluminium" => Ok(Self::AnodizedAluminum),
            "rally_paint" | "car_paint" | "automotive" => Ok(Self::RallyPaint),
            "cast_iron" | "iron" => Ok(Self::CastIron),
            "concrete" | "stone" => Ok(Self::Concrete),
            "oak_wood" | "wood" | "oak" | "timber" => Ok(Self::OakWood),
            "rubber_tire" | "rubber" | "tire" => Ok(Self::RubberTire),
            other => Err(format!(
                "unknown preset '{other}' (available: {})",
                Self::ALL.iter().map(|p| p.id()).collect::<Vec<_>>().join(", ")
            )),
        }
    }

    /// Infer a sensible PBR preset automatically from a Sculta part/material name and properties.
    pub fn infer(part_name: &str, mat_name: &str, metallic: f32, roughness: f32) -> Self {
        let joined = format!("{} {}", part_name, mat_name).to_ascii_lowercase();
        if joined.contains("rust") {
            Self::RustedSteel
        } else if joined.contains("copper") || joined.contains("bronze") || joined.contains("brass") {
            Self::WeatheredCopper
        } else if joined.contains("tire") || joined.contains("rubber") {
            Self::RubberTire
        } else if joined.contains("wood") || joined.contains("oak") || joined.contains("timber") {
            Self::OakWood
        } else if joined.contains("concrete") || joined.contains("stone") {
            Self::Concrete
        } else if joined.contains("iron") || joined.contains("cast") {
            Self::CastIron
        } else if joined.contains("anod") || joined.contains("alu") {
            Self::AnodizedAluminum
        } else if joined.contains("body") || joined.contains("car") || joined.contains("rally") {
            Self::RallyPaint
        } else if joined.contains("rim") || joined.contains("steel") || joined.contains("alloy") || metallic > 0.65 {
            Self::BrushedSteel
        } else if roughness > 0.72 {
            Self::CastIron
        } else {
            Self::PaintedMetal
        }
    }
}

/// Composable procedural PBR material recipe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PbrMaterialSpec {
    pub preset: MaterialPreset,
    /// Optional sRGB `[r, g, b]` in `0.0..=1.0` overriding the preset's primary color.
    #[serde(default)]
    pub base_color: Option<[f32; 3]>,
    /// Rust / patina oxidation amount (`0.0..=1.0`).
    #[serde(default = "default_none_opt")]
    pub rust: Option<f32>,
    /// Convex edge-wear / paint chipping intensity (`0.0..=1.0`).
    #[serde(default = "default_none_opt")]
    pub edge_wear: Option<f32>,
    /// Crevice / ground grime intensity (`0.0..=1.0`).
    #[serde(default = "default_none_opt")]
    pub grime: Option<f32>,
    /// Micro-scratch intensity (`0.0..=1.0`).
    #[serde(default = "default_none_opt")]
    pub scratches: Option<f32>,
    /// Pattern spatial frequency multiplier (default `1.0`).
    #[serde(default = "default_one")]
    pub scale: f32,
    /// Tangent-space normal bump intensity multiplier (default `1.0`).
    #[serde(default = "default_one")]
    pub normal_strength: f32,
    /// Additive roughness bias in `[-0.5, 0.5]`.
    #[serde(default)]
    pub roughness_bias: f32,
    /// Deterministic noise seed (default `42`).
    #[serde(default = "default_seed")]
    pub seed: u32,
}

fn default_none_opt() -> Option<f32> {
    None
}
fn default_one() -> f32 {
    1.0
}
fn default_seed() -> u32 {
    42
}

impl PbrMaterialSpec {
    pub fn from_preset(preset: MaterialPreset) -> Self {
        Self {
            preset,
            base_color: None,
            rust: None,
            edge_wear: None,
            grime: None,
            scratches: None,
            scale: 1.0,
            normal_strength: 1.0,
            roughness_bias: 0.0,
            seed: 42,
        }
    }
}

/// Complete synthesized PBR texture set ready for glTF 2.0 `.glb` embedding or disk export.
#[derive(Debug, Clone)]
pub struct GeneratedTextures {
    pub width: u32,
    pub height: u32,
    /// sRGB base color (`w * h * 3`).
    pub albedo_rgb: Vec<u8>,
    /// Packed glTF ORM (`w * h * 3`): `R = AO`, `G = Roughness`, `B = Metallic`.
    pub orm_rgb: Vec<u8>,
    /// Tangent-space normal map (`w * h * 3`): `RGB = (n * 0.5 + 0.5) * 255`.
    pub normal_rgb: Vec<u8>,
    /// Mean metallic/roughness/AO summary stats for diagnostics & tests.
    pub stats: TextureStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct TextureStats {
    pub resolution: u32,
    pub uv_coverage: f32,
    pub mean_ao: f32,
    pub mean_roughness: f32,
    pub mean_metallic: f32,
    pub edge_wear_fraction: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct SurfaceSample {
    pub(crate) albedo: [f32; 3], // sRGB 0..1
    pub(crate) roughness: f32,
    pub(crate) metallic: f32,
    pub(crate) height: f32, // procedural micro-height for tangent-space normal map
}

/// Evaluate a compiled Tex-Pipe 3D procedural PBR shader across every texel of `baked`.
///
/// Computes tangent-space normals automatically via central finite differences along the mesh's
/// MikkTSpace `(T, B)` tangent frame.
pub fn generate_pbr_from_shader(
    baked: &BakedMaps,
    shader: &CompiledShader,
    normal_strength: f32,
    seed: u32,
) -> GeneratedTextures {
    let w = baked.width;
    let h = baked.height;
    let total = (w as usize) * (h as usize);

    let mut albedo_rgb = vec![0u8; total * 3];
    let mut orm_rgb = vec![0u8; total * 3];
    let mut normal_rgb = vec![0u8; total * 3];

    let inv_diag = 1.0 / baked.diag.max(1e-4);
    let eps = baked.diag * 0.0022;
    let norm_gain = 2.6 * normal_strength.clamp(0.0, 5.0);

    let bbox_min = baked.bbox_min;
    let inv_bbox_ext = [
        if baked.bbox_max[0] - baked.bbox_min[0] > 1e-5 {
            1.0 / (baked.bbox_max[0] - baked.bbox_min[0])
        } else {
            0.0
        },
        if baked.bbox_max[1] - baked.bbox_min[1] > 1e-5 {
            1.0 / (baked.bbox_max[1] - baked.bbox_min[1])
        } else {
            0.0
        },
        if baked.bbox_max[2] - baked.bbox_min[2] > 1e-5 {
            1.0 / (baked.bbox_max[2] - baked.bbox_min[2])
        } else {
            0.0
        },
    ];
    let inv_wm1 = 1.0 / (w.saturating_sub(1)).max(1) as f32;
    let inv_hm1 = 1.0 / (h.saturating_sub(1)).max(1) as f32;
    let w_usize = w as usize;

    let mut sum_ao = 0.0f64;
    let mut sum_r = 0.0f64;
    let mut sum_m = 0.0f64;
    let mut wear_px = 0usize;
    let mut cov_px = 0usize;

    for idx in 0..total {
        let p = baked.position[idx];
        let n = baked.normal[idx];
        let t4 = baked.tangent[idx];
        let t = [t4[0], t4[1], t4[2]];
        let handed = t4[3];
        let b = [
            (n[1] * t[2] - n[2] * t[1]) * handed,
            (n[2] * t[0] - n[0] * t[2]) * handed,
            (n[0] * t[1] - n[1] * t[0]) * handed,
        ];

        let ao_val = baked.ao[idx];
        let wear_val = baked.edge_wear[idx];
        let cav_val = baked.cavity[idx];

        let u = (idx % w_usize) as f32 * inv_wm1;
        let v = (idx / w_usize) as f32 * inv_hm1;

        let base_ctx = EvalCtx {
            pos: p,
            q: [p[0] * inv_diag, p[1] * inv_diag, p[2] * inv_diag],
            bbox_pos: [
                if inv_bbox_ext[0] > 0.0 {
                    (p[0] - bbox_min[0]) * inv_bbox_ext[0]
                } else {
                    0.5
                },
                if inv_bbox_ext[1] > 0.0 {
                    (p[1] - bbox_min[1]) * inv_bbox_ext[1]
                } else {
                    0.5
                },
                if inv_bbox_ext[2] > 0.0 {
                    (p[2] - bbox_min[2]) * inv_bbox_ext[2]
                } else {
                    0.5
                },
            ],
            normal: n,
            ao: ao_val,
            edge_wear: wear_val,
            cavity: cav_val,
            u,
            v,
            inv_diag,
            seed,
        };

        let s = shader.eval(&base_ctx);

        let p_tp = [p[0] + t[0] * eps, p[1] + t[1] * eps, p[2] + t[2] * eps];
        let p_tm = [p[0] - t[0] * eps, p[1] - t[1] * eps, p[2] - t[2] * eps];
        let p_bp = [p[0] + b[0] * eps, p[1] + b[1] * eps, p[2] + b[2] * eps];
        let p_bm = [p[0] - b[0] * eps, p[1] - b[1] * eps, p[2] - b[2] * eps];

        let h_tp = shader.eval_height(&base_ctx.with_offset_pos(p_tp, bbox_min, inv_bbox_ext));
        let h_tm = shader.eval_height(&base_ctx.with_offset_pos(p_tm, bbox_min, inv_bbox_ext));
        let h_bp = shader.eval_height(&base_ctx.with_offset_pos(p_bp, bbox_min, inv_bbox_ext));
        let h_bm = shader.eval_height(&base_ctx.with_offset_pos(p_bm, bbox_min, inv_bbox_ext));

        let dh_dt = (h_tp - h_tm) * norm_gain;
        let dh_db = (h_bp - h_bm) * norm_gain;
        let n_ts = normalize3([-dh_dt, -dh_db, 1.0]);

        let final_r = s.roughness.clamp(0.04, 1.0);
        let final_m = s.metallic.clamp(0.0, 1.0);
        let final_ao = ao_val.clamp(0.0, 1.0);

        let o = idx * 3;
        albedo_rgb[o] = to_u8(s.albedo[0]);
        albedo_rgb[o + 1] = to_u8(s.albedo[1]);
        albedo_rgb[o + 2] = to_u8(s.albedo[2]);

        orm_rgb[o] = to_u8(final_ao);
        orm_rgb[o + 1] = to_u8(final_r);
        orm_rgb[o + 2] = to_u8(final_m);

        normal_rgb[o] = to_u8(n_ts[0] * 0.5 + 0.5);
        normal_rgb[o + 1] = to_u8(n_ts[1] * 0.5 + 0.5);
        normal_rgb[o + 2] = to_u8(n_ts[2] * 0.5 + 0.5);

        if baked.coverage[idx] {
            cov_px += 1;
            sum_ao += final_ao as f64;
            sum_r += final_r as f64;
            sum_m += final_m as f64;
            if wear_val > 0.25 {
                wear_px += 1;
            }
        }
    }

    let denom = cov_px.max(1) as f64;
    GeneratedTextures {
        width: w,
        height: h,
        albedo_rgb,
        orm_rgb,
        normal_rgb,
        stats: TextureStats {
            resolution: w,
            uv_coverage: baked.uv_coverage_ratio,
            mean_ao: (sum_ao / denom) as f32,
            mean_roughness: (sum_r / denom) as f32,
            mean_metallic: (sum_m / denom) as f32,
            edge_wear_fraction: wear_px as f32 / (cov_px.max(1) as f32),
        },
    }
}

/// Evaluate a procedural 3D PBR material across every texel of `baked`.
pub fn generate_pbr_textures(baked: &BakedMaps, spec: &PbrMaterialSpec) -> GeneratedTextures {
    let w = baked.width;
    let h = baked.height;
    let total = (w as usize) * (h as usize);

    let mut albedo_rgb = vec![0u8; total * 3];
    let mut orm_rgb = vec![0u8; total * 3];
    let mut normal_rgb = vec![0u8; total * 3];

    // Normalized spatial scale so pattern density stays visually consistent across mm and m models
    let inv_diag = (1.0 / baked.diag.max(1e-4)) * spec.scale.clamp(0.1, 20.0);
    let eps = baked.diag * 0.0022 / spec.scale.clamp(0.25, 10.0);
    let norm_gain = 2.6 * spec.normal_strength.clamp(0.0, 5.0);

    let mut sum_ao = 0.0f64;
    let mut sum_r = 0.0f64;
    let mut sum_m = 0.0f64;
    let mut wear_px = 0usize;
    let mut cov_px = 0usize;

    for idx in 0..total {
        let p = baked.position[idx];
        let n = baked.normal[idx];
        let t4 = baked.tangent[idx];
        let t = [t4[0], t4[1], t4[2]];
        let handed = t4[3];
        // Bitangent B = cross(N, T) * handedness (glTF 2.0 right-handed convention)
        let b = [
            (n[1] * t[2] - n[2] * t[1]) * handed,
            (n[2] * t[0] - n[0] * t[2]) * handed,
            (n[0] * t[1] - n[1] * t[0]) * handed,
        ];

        let ao_val = baked.ao[idx];
        let wear_val = baked.edge_wear[idx];
        let cav_val = baked.cavity[idx];
        let hz = baked.height_z[idx];

        let s = eval_preset_surface(p, n, ao_val, wear_val, cav_val, hz, inv_diag, spec);

        // Compute tangent-space normal perturbation by central finite differences along T and B
        let p_tp = [p[0] + t[0] * eps, p[1] + t[1] * eps, p[2] + t[2] * eps];
        let p_tm = [p[0] - t[0] * eps, p[1] - t[1] * eps, p[2] - t[2] * eps];
        let p_bp = [p[0] + b[0] * eps, p[1] + b[1] * eps, p[2] + b[2] * eps];
        let p_bm = [p[0] - b[0] * eps, p[1] - b[1] * eps, p[2] - b[2] * eps];

        let h_tp = eval_preset_surface(p_tp, n, ao_val, wear_val, cav_val, hz, inv_diag, spec).height;
        let h_tm = eval_preset_surface(p_tm, n, ao_val, wear_val, cav_val, hz, inv_diag, spec).height;
        let h_bp = eval_preset_surface(p_bp, n, ao_val, wear_val, cav_val, hz, inv_diag, spec).height;
        let h_bm = eval_preset_surface(p_bm, n, ao_val, wear_val, cav_val, hz, inv_diag, spec).height;

        let dh_dt = (h_tp - h_tm) * norm_gain;
        let dh_db = (h_bp - h_bm) * norm_gain;
        let n_ts = normalize3([-dh_dt, -dh_db, 1.0]);

        let final_r = (s.roughness + spec.roughness_bias).clamp(0.04, 1.0);
        let final_m = s.metallic.clamp(0.0, 1.0);
        let final_ao = ao_val.clamp(0.0, 1.0);

        let o = idx * 3;
        albedo_rgb[o] = to_u8(s.albedo[0]);
        albedo_rgb[o + 1] = to_u8(s.albedo[1]);
        albedo_rgb[o + 2] = to_u8(s.albedo[2]);

        // glTF ORM packing: R = AO, G = Roughness, B = Metallic
        orm_rgb[o] = to_u8(final_ao);
        orm_rgb[o + 1] = to_u8(final_r);
        orm_rgb[o + 2] = to_u8(final_m);

        normal_rgb[o] = to_u8(n_ts[0] * 0.5 + 0.5);
        normal_rgb[o + 1] = to_u8(n_ts[1] * 0.5 + 0.5);
        normal_rgb[o + 2] = to_u8(n_ts[2] * 0.5 + 0.5);

        if baked.coverage[idx] {
            cov_px += 1;
            sum_ao += final_ao as f64;
            sum_r += final_r as f64;
            sum_m += final_m as f64;
            if wear_val > 0.25 {
                wear_px += 1;
            }
        }
    }

    let denom = cov_px.max(1) as f64;
    GeneratedTextures {
        width: w,
        height: h,
        albedo_rgb,
        orm_rgb,
        normal_rgb,
        stats: TextureStats {
            resolution: w,
            uv_coverage: baked.uv_coverage_ratio,
            mean_ao: (sum_ao / denom) as f32,
            mean_roughness: (sum_r / denom) as f32,
            mean_metallic: (sum_m / denom) as f32,
            edge_wear_fraction: wear_px as f32 / (cov_px.max(1) as f32),
        },
    }
}

#[expect(clippy::too_many_arguments, reason = "hot per-texel surface evaluator takes unpacked baked geometry scalars directly")]
pub(crate) fn eval_preset_surface(
    pos: [f32; 3],
    normal: [f32; 3],
    ao: f32,
    edge_wear: f32,
    cavity: f32,
    height_z: f32,
    inv_diag: f32,
    spec: &PbrMaterialSpec,
) -> SurfaceSample {
    let q = [pos[0] * inv_diag, pos[1] * inv_diag, pos[2] * inv_diag];
    let seed = spec.seed;

    match spec.preset {
        MaterialPreset::RustedSteel => {
            let rust_amt = spec.rust.unwrap_or(0.62).clamp(0.0, 1.0);
            let wear_amt = spec.edge_wear.unwrap_or(0.45).clamp(0.0, 1.0);
            let scratch_amt = spec.scratches.unwrap_or(0.55).clamp(0.0, 1.0);

            // Base brushed raw steel
            let brush = brushed3(q, [3.0, 38.0, 18.0], seed);
            let scr = scratches3(q, 6.5, seed.wrapping_add(17)) * scratch_amt;
            let steel_base = spec.base_color.unwrap_or([0.52, 0.55, 0.59]);
            let steel_col = scale_rgb(steel_base, 0.86 + 0.24 * brush + 0.16 * scr);
            let steel_r = (0.30 + 0.14 * (1.0 - brush) - 0.08 * scr).clamp(0.12, 0.65);
            let steel_h = 0.50 + 0.06 * brush - 0.14 * scr;

            // Cavity + warped FBM + Worley pitted rust
            let warp = warped_fbm3([q[0] * 4.2, q[1] * 4.2, q[2] * 4.2], 4, 0.75, seed.wrapping_add(101));
            let (pits, _) = worley3([q[0] * 26.0, q[1] * 26.0, q[2] * 26.0], seed.wrapping_add(311));
            let fine = fbm3([q[0] * 18.0, q[1] * 18.0, q[2] * 18.0], 3, 2.1, 0.52, seed.wrapping_add(509));
            let crevice_bias = (1.0 - ao) * 0.55 + cavity * 0.45;
            let rust_field = warp * 0.72 + crevice_bias * 0.68 + fine * 0.18 - edge_wear * wear_amt * 0.55;
            let threshold = 1.08 - rust_amt * 0.85;
            let rust_mask = smoothstep(threshold - 0.12, threshold + 0.10, rust_field);

            // Multi-tone iron oxide palette (deep umber -> burnt rust -> bright orange oxide)
            let dark_rust = [0.22, 0.09, 0.04];
            let mid_rust = [0.46, 0.17, 0.06];
            let bright_rust = [0.64, 0.28, 0.09];
            let rust_col = if fine < 0.55 {
                mix_rgb(dark_rust, mid_rust, fine / 0.55)
            } else {
                mix_rgb(mid_rust, bright_rust, (fine - 0.55) / 0.45)
            };
            let rust_h = 0.42 + 0.28 * fine - 0.26 * (1.0 - pits);
            let rust_r = (0.78 + 0.18 * (1.0 - pits)).clamp(0.70, 0.98);

            let mut col = mix_rgb(steel_col, rust_col, rust_mask);
            let mut r = lerp(steel_r, rust_r, rust_mask);
            let mut m = lerp(0.95, 0.04, rust_mask);
            let mut h = lerp(steel_h, rust_h, rust_mask);

            // Burnished bright metal glint along sharpest convex edges
            let edge_shine = edge_wear * wear_amt * (1.0 - rust_mask * 0.65);
            col = mix_rgb(col, [0.76, 0.79, 0.83], edge_shine * 0.55);
            r = lerp(r, 0.20, edge_shine * 0.6);
            m = lerp(m, 0.98, edge_shine * 0.6);
            h += edge_shine * 0.04;

            SurfaceSample { albedo: col, roughness: r, metallic: m, height: h }
        }

        MaterialPreset::PaintedMetal | MaterialPreset::RallyPaint => {
            let is_rally = spec.preset == MaterialPreset::RallyPaint;
            let wear_amt = spec.edge_wear.unwrap_or(if is_rally { 0.35 } else { 0.62 }).clamp(0.0, 1.0);
            let grime_amt = spec.grime.unwrap_or(if is_rally { 0.42 } else { 0.35 }).clamp(0.0, 1.0);
            let rust_amt = spec.rust.unwrap_or(if is_rally { 0.08 } else { 0.22 }).clamp(0.0, 1.0);
            let scratch_amt = spec.scratches.unwrap_or(0.35).clamp(0.0, 1.0);

            let paint_base = spec.base_color.unwrap_or(if is_rally {
                [0.78, 0.30, 0.14] // Matte burnt-orange rally paint
            } else {
                [0.24, 0.44, 0.52] // Industrial enamel teal-slate
            });

            // Subtle clearcoat orange-peel micro-texture
            let peel = fbm3([q[0] * 32.0, q[1] * 32.0, q[2] * 32.0], 2, 2.0, 0.5, seed.wrapping_add(13));
            let mottle = fbm3([q[0] * 4.0, q[1] * 4.0, q[2] * 4.0], 3, 2.0, 0.5, seed.wrapping_add(29));
            let mut col = scale_rgb(paint_base, 0.94 + 0.12 * mottle);
            let mut r = if is_rally { 0.26 + 0.08 * peel } else { 0.36 + 0.10 * peel };
            let mut m = if is_rally { 0.16 } else { 0.08 };
            let mut h = 0.62 + 0.025 * peel;

            // Edge-wear paint chipping (reveals bright bare steel underneath!)
            let chip_noise = ridged3([q[0] * 14.0, q[1] * 14.0, q[2] * 14.0], 3, seed.wrapping_add(73));
            let scr = scratches3(q, 8.0, seed.wrapping_add(97)) * scratch_amt;
            let chip_field = edge_wear * (0.55 + 0.75 * chip_noise) * wear_amt + scr * 0.35;
            let chip_mask = smoothstep(0.30, 0.46, chip_field);

            let bare_steel = [0.68, 0.71, 0.75];
            col = mix_rgb(col, bare_steel, chip_mask);
            r = lerp(r, 0.24, chip_mask);
            m = lerp(m, 0.96, chip_mask);
            h -= chip_mask * 0.14; // chipped paint sits visibly recessed

            // Optional rust peeking inside exposed chips & cavities
            if rust_amt > 0.01 {
                let rn = warped_fbm3([q[0] * 7.5, q[1] * 7.5, q[2] * 7.5], 3, 0.5, seed.wrapping_add(157));
                let r_mask = smoothstep(0.75 - rust_amt * 0.55, 0.85 - rust_amt * 0.45, rn * 0.6 + cavity * 0.5 + (1.0 - ao) * 0.4 + chip_mask * 0.25);
                col = mix_rgb(col, [0.42, 0.16, 0.06], r_mask);
                r = lerp(r, 0.88, r_mask);
                m = lerp(m, 0.04, r_mask);
                h += r_mask * 0.08 * rn;
            }

            // Road grime near bottom (height_z < 0.25) + crevice dirt
            if grime_amt > 0.01 {
                let gn = fbm3([q[0] * 10.0, q[1] * 10.0, q[2] * 10.0], 3, 2.1, 0.55, seed.wrapping_add(233));
                let lower_splash = smoothstep(0.32, 0.02, height_z) * (0.45 + 0.75 * gn);
                let crevice_dirt = ((1.0 - ao) * 0.65 + cavity * 0.55) * (0.5 + 0.5 * gn);
                let g_mask = ((lower_splash * 0.75 + crevice_dirt * 0.85) * grime_amt).clamp(0.0, 0.88);
                let grime_col = [0.16, 0.14, 0.12];
                col = mix_rgb(col, grime_col, g_mask);
                r = lerp(r, 0.90, g_mask);
                m = lerp(m, 0.0, g_mask);
                h += g_mask * 0.04 * gn;
            }

            SurfaceSample { albedo: col, roughness: r, metallic: m, height: h }
        }

        MaterialPreset::BrushedSteel => {
            let grime_amt = spec.grime.unwrap_or(0.28).clamp(0.0, 1.0);
            let scratch_amt = spec.scratches.unwrap_or(0.50).clamp(0.0, 1.0);
            let base = spec.base_color.unwrap_or([0.66, 0.69, 0.73]);
            let brush = brushed3(q, [2.5, 46.0, 46.0], seed);
            let fine = fbm3([q[0] * 24.0, q[1] * 24.0, q[2] * 24.0], 2, 2.0, 0.5, seed.wrapping_add(41));
            let scr = scratches3(q, 7.0, seed.wrapping_add(89)) * scratch_amt;

            let mut col = scale_rgb(base, 0.84 + 0.26 * brush + 0.14 * scr);
            let mut r = (0.22 + 0.16 * (1.0 - brush) + 0.05 * fine - 0.07 * scr).clamp(0.10, 0.55);
            let mut m = 0.96;
            let h = 0.5 + 0.08 * brush - 0.15 * scr;

            // Dark machined oil in crevices
            let oil = ((1.0 - ao) * 0.7 + cavity * 0.6) * grime_amt;
            col = mix_rgb(col, [0.14, 0.15, 0.16], oil.clamp(0.0, 0.75));
            r = lerp(r, 0.62, oil.clamp(0.0, 0.75));
            m = lerp(m, 0.25, oil.clamp(0.0, 0.75));

            SurfaceSample { albedo: col, roughness: r, metallic: m, height: h }
        }

        MaterialPreset::WeatheredCopper => {
            let patina_amt = spec.rust.unwrap_or(0.58).clamp(0.0, 1.0);
            let wear_amt = spec.edge_wear.unwrap_or(0.55).clamp(0.0, 1.0);
            let base = spec.base_color.unwrap_or([0.78, 0.44, 0.28]);
            let grain = fbm3([q[0] * 14.0, q[1] * 14.0, q[2] * 14.0], 3, 2.1, 0.5, seed);
            let copper_col = scale_rgb(base, 0.86 + 0.26 * grain);

            // Verdigris teal-green oxidation pooling in cavities & top-facing areas
            let warp = warped_fbm3([q[0] * 4.5, q[1] * 4.5, q[2] * 4.5], 4, 0.65, seed.wrapping_add(131));
            let up_rain = smoothstep(0.1, 0.85, normal[2]) * 0.25;
            let field = warp * 0.65 + (1.0 - ao) * 0.55 + cavity * 0.50 + up_rain - edge_wear * wear_amt * 0.65;
            let th = 1.05 - patina_amt * 0.80;
            let patina_mask = smoothstep(th - 0.12, th + 0.12, field);

            let patina_col = mix_rgb([0.16, 0.42, 0.36], [0.34, 0.64, 0.54], grain);
            let col = mix_rgb(copper_col, patina_col, patina_mask);
            let r = lerp(0.28 + 0.12 * grain, 0.84 + 0.10 * (1.0 - grain), patina_mask);
            let m = lerp(0.95, 0.05, patina_mask);
            let h = 0.5 + 0.05 * grain + 0.14 * patina_mask * grain;

            SurfaceSample { albedo: col, roughness: r, metallic: m, height: h }
        }

        MaterialPreset::AnodizedAluminum => {
            let wear_amt = spec.edge_wear.unwrap_or(0.45).clamp(0.0, 1.0);
            let base = spec.base_color.unwrap_or([0.18, 0.48, 0.56]);
            let bead = fbm3([q[0] * 48.0, q[1] * 48.0, q[2] * 48.0], 2, 2.0, 0.5, seed);
            let scr = scratches3(q, 9.0, seed.wrapping_add(55)) * spec.scratches.unwrap_or(0.25);
            let scuff = (edge_wear * wear_amt * (0.6 + 0.4 * bead) + scr * 0.5).clamp(0.0, 1.0);

            let col = mix_rgb(scale_rgb(base, 0.93 + 0.12 * bead), [0.80, 0.83, 0.86], scuff * 0.72);
            let r = lerp(0.32 + 0.07 * bead, 0.18, scuff);
            let m = lerp(0.82, 0.98, scuff);
            let h = 0.5 + 0.03 * bead - 0.09 * scr;
            SurfaceSample { albedo: col, roughness: r, metallic: m, height: h }
        }

        MaterialPreset::CastIron => {
            let rust_amt = spec.rust.unwrap_or(0.22).clamp(0.0, 1.0);
            let wear_amt = spec.edge_wear.unwrap_or(0.45).clamp(0.0, 1.0);
            let base = spec.base_color.unwrap_or([0.17, 0.18, 0.19]);
            let (pit, _) = worley3([q[0] * 34.0, q[1] * 34.0, q[2] * 34.0], seed);
            let grain = fbm3([q[0] * 22.0, q[1] * 22.0, q[2] * 22.0], 3, 2.1, 0.55, seed.wrapping_add(71));

            let mut col = scale_rgb(base, 0.80 + 0.35 * grain);
            let mut r = (0.64 + 0.24 * (1.0 - pit)).clamp(0.42, 0.94);
            let mut m = 0.78;
            let h = 0.5 + 0.18 * pit + 0.10 * grain;

            // Burnished dark metallic sheen on sharp raised edges
            let burnish = edge_wear * wear_amt;
            col = mix_rgb(col, [0.42, 0.44, 0.47], burnish * 0.55);
            r = lerp(r, 0.30, burnish * 0.7);
            m = lerp(m, 0.94, burnish * 0.6);

            // Subtle rust dust inside pits/cavities
            let rm = smoothstep(0.78 - rust_amt * 0.5, 0.92 - rust_amt * 0.4, (1.0 - pit) * 0.5 + cavity * 0.5 + grain * 0.3);
            col = mix_rgb(col, [0.38, 0.15, 0.06], rm);
            r = lerp(r, 0.92, rm);
            m = lerp(m, 0.05, rm);

            SurfaceSample { albedo: col, roughness: r, metallic: m, height: h }
        }

        MaterialPreset::Concrete => {
            let grime_amt = spec.grime.unwrap_or(0.45).clamp(0.0, 1.0);
            let base = spec.base_color.unwrap_or([0.56, 0.55, 0.52]);
            let macro_n = fbm3([q[0] * 3.5, q[1] * 3.5, q[2] * 3.5], 4, 2.05, 0.55, seed);
            let micro_n = fbm3([q[0] * 28.0, q[1] * 28.0, q[2] * 28.0], 3, 2.1, 0.5, seed.wrapping_add(47));
            let (pores, cracks) = worley3([q[0] * 18.0, q[1] * 18.0, q[2] * 18.0], seed.wrapping_add(93));
            let pore_pit = smoothstep(0.24, 0.04, pores);

            let mut col = scale_rgb(base, 0.78 + 0.34 * macro_n + 0.10 * micro_n);
            col = mix_rgb(col, [0.24, 0.24, 0.22], pore_pit * 0.55);
            // Crevice grime & damp dark bottom staining
            let damp = ((1.0 - ao) * 0.6 + cavity * 0.5 + smoothstep(0.22, 0.0, height_z) * 0.5) * grime_amt;
            col = mix_rgb(col, [0.22, 0.23, 0.19], damp.clamp(0.0, 0.75));
            // Lighter chipped concrete edges
            col = mix_rgb(col, [0.74, 0.73, 0.70], edge_wear * 0.35);

            let r = (0.82 + 0.14 * micro_n + 0.08 * pore_pit).clamp(0.68, 0.98);
            let h = 0.55 + 0.12 * macro_n + 0.14 * micro_n - 0.24 * pore_pit - 0.06 * smoothstep(0.12, 0.0, cracks);
            SurfaceSample { albedo: col, roughness: r, metallic: 0.0, height: h }
        }

        MaterialPreset::OakWood => {
            let base = spec.base_color.unwrap_or([0.52, 0.34, 0.19]);
            let warp = fbm3([q[0] * 2.5, q[1] * 2.5, q[2] * 2.5], 3, 2.0, 0.5, seed);
            let radial = ((q[1] * 5.0 + warp * 1.4).hypot(q[2] * 5.0 + warp * 1.1) * 4.5).sin() * 0.5 + 0.5;
            let ring = smoothstep(0.15, 0.85, radial);
            let fiber = brushed3(q, [2.0, 34.0, 34.0], seed.wrapping_add(61));

            let dark_grain = scale_rgb(base, 0.62);
            let light_grain = scale_rgb(base, 1.18);
            let mut col = mix_rgb(dark_grain, light_grain, ring * 0.72 + fiber * 0.28);
            // Slightly worn lighter edges
            col = mix_rgb(col, scale_rgb(base, 1.25), edge_wear * spec.edge_wear.unwrap_or(0.3) * 0.45);
            let r = (0.48 + 0.26 * (1.0 - ring) + 0.10 * fiber).clamp(0.28, 0.88);
            let h = 0.5 + 0.12 * ring + 0.10 * fiber;
            SurfaceSample { albedo: col, roughness: r, metallic: 0.0, height: h }
        }

        MaterialPreset::RubberTire => {
            let grime_amt = spec.grime.unwrap_or(0.35).clamp(0.0, 1.0);
            let base = spec.base_color.unwrap_or([0.11, 0.115, 0.125]);
            let pebble = fbm3([q[0] * 42.0, q[1] * 42.0, q[2] * 42.0], 3, 2.2, 0.55, seed);
            let dust = (smoothstep(0.30, 0.0, height_z) * 0.65 + (1.0 - ao) * 0.45) * grime_amt;
            let col = mix_rgb(scale_rgb(base, 0.85 + 0.30 * pebble), [0.28, 0.25, 0.21], dust.clamp(0.0, 0.6));
            let r = (0.82 + 0.12 * pebble + 0.06 * dust).clamp(0.70, 0.98);
            let h = 0.5 + 0.12 * pebble;
            SurfaceSample { albedo: col, roughness: r, metallic: 0.0, height: h }
        }
    }
}

#[inline]
pub(crate) fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
pub(crate) fn mix_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]
}

#[inline]
pub(crate) fn scale_rgb(c: [f32; 3], s: f32) -> [f32; 3] {
    [
        (c[0] * s).clamp(0.0, 1.0),
        (c[1] * s).clamp(0.0, 1.0),
        (c[2] * s).clamp(0.0, 1.0),
    ]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-8);
    [v[0] / l, v[1] / l, v[2] / l]
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}
