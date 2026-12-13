//! Tex-Pipe: fast AST-compiled, zero-allocation-per-texel programmable 3D PBR material DSL.
//!
//! Syntax mirrors Sculta-Pipe (`#` comments, scalar/color bindings, named material pipelines,
//! multi-line `|` continuations, and optional unnamed single-pipeline scripts).
//!
//! Standard `.sculta` geometry files may also embed Tex-Pipe shaders via `# @tex ...` comment
//! directives extracted by [`extract_sculta_tex_directives`], keeping `.sculta` files 100% valid
//! for core `sculta`.

use crate::materials::{eval_preset_surface, lerp, mix_rgb, scale_rgb, MaterialPreset, PbrMaterialSpec, SurfaceSample};
use crate::noise::{brushed3, fbm3, perlin3_01, ridged3, scratches3, smoothstep, warped_fbm3, worley3};
use crate::parse_color_rgb;
use std::collections::{BTreeMap, HashMap};

/// Parse error with 1-based line and column diagnostics.
#[derive(Debug, Clone, thiserror::Error)]
#[error("tex-pipe parse error at line {line}, col {col}: {message}")]
pub struct ShaderParseError {
    pub line: usize,
    pub col: usize,
    pub message: String,
}

impl ShaderParseError {
    fn new(line: usize, col: usize, message: impl Into<String>) -> Self {
        Self {
            line,
            col,
            message: message.into(),
        }
    }
}

/// Collection of named compiled Tex-Pipe material shaders.
#[derive(Debug, Clone, Default)]
pub struct ShaderProgram {
    pub shaders: BTreeMap<String, CompiledShader>,
}

impl ShaderProgram {
    /// Parse and compile a Tex-Pipe script into an executable zero-alloc AST program.
    pub fn compile(src: &str) -> Result<Self, ShaderParseError> {
        let tokens = tokenize(src)?;
        let mut parser = Parser::new(tokens);
        parser.parse_program()
    }

    /// Look up a shader matching `part_name` exactly (or case-insensitively), without falling back
    /// to `"default"` unless `part_name` itself is `"default"`.
    pub fn get_exact(&self, part_name: &str) -> Option<&CompiledShader> {
        if let Some(s) = self.shaders.get(part_name) {
            return Some(s);
        }
        self.shaders
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(part_name))
            .map(|(_, v)| v)
    }

    /// Return the `"default"` unnamed/fallback shader, if present.
    pub fn get_default(&self) -> Option<&CompiledShader> {
        self.shaders.get("default")
    }

    /// Resolve a shader for `part_name`, falling back to `"default"` when present.
    pub fn resolve(&self, part_name: &str) -> Option<&CompiledShader> {
        self.get_exact(part_name).or_else(|| self.get_default())
    }

    pub fn is_empty(&self) -> bool {
        self.shaders.is_empty()
    }
}

/// Extract `# @tex ...` directive lines from a `.sculta` script so one file can embed both
/// geometry and programmable PBR shaders while remaining 100% valid for core `sculta`.
pub fn extract_sculta_tex_directives(sculta_src: &str) -> Option<String> {
    let mut extracted = Vec::new();
    for line in sculta_src.lines() {
        let trimmed = line.trim_start();
        let Some(after_hash) = trimmed.strip_prefix('#') else {
            continue;
        };
        let after_ws = after_hash.trim_start();
        let Some(rest) = after_ws.strip_prefix("@tex") else {
            continue;
        };
        if rest.is_empty() {
            extracted.push(String::new());
        } else if let Some(first) = rest.chars().next() {
            if first.is_whitespace() {
                let body = rest.strip_prefix(' ').unwrap_or(rest.trim_start());
                extracted.push(body.to_string());
            }
        }
    }
    if extracted.iter().all(|l| l.trim().is_empty()) {
        None
    } else {
        Some(extracted.join("\n"))
    }
}

/// Per-texel evaluation context passed by reference with zero heap allocations.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EvalCtx {
    pub pos: [f32; 3],
    pub q: [f32; 3],
    pub bbox_pos: [f32; 3],
    pub normal: [f32; 3],
    pub ao: f32,
    pub edge_wear: f32,
    pub cavity: f32,
    pub u: f32,
    pub v: f32,
    pub inv_diag: f32,
    pub seed: u32,
}

impl EvalCtx {
    #[inline]
    pub(crate) fn with_offset_pos(
        &self,
        pos: [f32; 3],
        bbox_min: [f32; 3],
        inv_bbox_ext: [f32; 3],
    ) -> Self {
        Self {
            pos,
            q: [
                pos[0] * self.inv_diag,
                pos[1] * self.inv_diag,
                pos[2] * self.inv_diag,
            ],
            bbox_pos: [
                if inv_bbox_ext[0] > 0.0 {
                    (pos[0] - bbox_min[0]) * inv_bbox_ext[0]
                } else {
                    0.5
                },
                if inv_bbox_ext[1] > 0.0 {
                    (pos[1] - bbox_min[1]) * inv_bbox_ext[1]
                } else {
                    0.5
                },
                if inv_bbox_ext[2] > 0.0 {
                    (pos[2] - bbox_min[2]) * inv_bbox_ext[2]
                } else {
                    0.5
                },
            ],
            ..*self
        }
    }
}

/// Single compiled material pipeline (e.g. `body = pbr(...) | stripe(...) | layer(...)`).
#[derive(Debug, Clone)]
pub struct CompiledShader {
    pub name: String,
    pub base: BaseOp,
    pub ops: Vec<PipeOp>,
}

impl CompiledShader {
    /// Evaluate full PBR surface sample `(albedo, roughness, metallic, height)` at `ctx`.
    pub(crate) fn eval(&self, ctx: &EvalCtx) -> SurfaceSample {
        let mut s = match &self.base {
            BaseOp::Pbr {
                color,
                rough,
                metal,
                height,
            } => SurfaceSample {
                albedo: color.eval(ctx),
                roughness: rough.eval(ctx).clamp(0.04, 1.0),
                metallic: metal.eval(ctx).clamp(0.0, 1.0),
                height: height.eval(ctx),
            },
            BaseOp::Preset {
                spec,
                explicit_seed,
            } => {
                let mut eff = spec.clone();
                if !explicit_seed {
                    eff.seed = ctx.seed;
                }
                let scaled_inv = ctx.inv_diag * eff.scale.clamp(0.1, 20.0);
                eval_preset_surface(
                    ctx.pos,
                    ctx.normal,
                    ctx.ao,
                    ctx.edge_wear,
                    ctx.cavity,
                    ctx.bbox_pos[2].clamp(0.0, 1.0),
                    scaled_inv,
                    &eff,
                )
            }
        };

        for op in &self.ops {
            op.apply(ctx, &mut s);
        }
        s
    }

    /// Fast height-only evaluator used during central finite-difference normal generation.
    pub(crate) fn eval_height(&self, ctx: &EvalCtx) -> f32 {
        let mut h = match &self.base {
            BaseOp::Pbr { height, .. } => height.eval(ctx),
            BaseOp::Preset {
                spec,
                explicit_seed,
            } => {
                let mut eff = spec.clone();
                if !explicit_seed {
                    eff.seed = ctx.seed;
                }
                let scaled_inv = ctx.inv_diag * eff.scale.clamp(0.1, 20.0);
                eval_preset_surface(
                    ctx.pos,
                    ctx.normal,
                    ctx.ao,
                    ctx.edge_wear,
                    ctx.cavity,
                    ctx.bbox_pos[2].clamp(0.0, 1.0),
                    scaled_inv,
                    &eff,
                )
                .height
            }
        };

        for op in &self.ops {
            op.apply_height(ctx, &mut h);
        }
        h
    }
}

/// Pipeline base constructor.
#[derive(Debug, Clone)]
pub enum BaseOp {
    Pbr {
        color: ColorExpr,
        rough: Expr,
        metal: Expr,
        height: Expr,
    },
    Preset {
        spec: PbrMaterialSpec,
        explicit_seed: bool,
    },
}

/// Pipeline stage applied sequentially after [`BaseOp`].
#[derive(Debug, Clone)]
pub enum PipeOp {
    Layer {
        color: Option<ColorExpr>,
        rough: Option<Expr>,
        metal: Option<Expr>,
        height: Option<Expr>,
        bump: Option<Expr>,
        mask: Expr,
    },
    Bump {
        amount: Expr,
        mask: Expr,
    },
    Stripe {
        axis: Axis,
        pos: Expr,
        width: Expr,
        color: Option<ColorExpr>,
        rough: Option<Expr>,
        metal: Option<Expr>,
        bump: Option<Expr>,
        soft: Expr,
        mask: Expr,
    },
    Weave {
        scale: Expr,
        color_a: ColorExpr,
        color_b: ColorExpr,
        rough_a: Expr,
        rough_b: Expr,
        metal: Expr,
        bump: Expr,
        mask: Expr,
    },
    Checker {
        scale: Expr,
        color_a: ColorExpr,
        color_b: ColorExpr,
        rough: Option<Expr>,
        metal: Option<Expr>,
        bump: Expr,
        mask: Expr,
    },
    Bricks {
        scale: Expr,
        mortar: Expr,
        color: ColorExpr,
        mortar_color: ColorExpr,
        rough: Expr,
        metal: Option<Expr>,
        bump: Expr,
        mask: Expr,
    },
    Hex {
        scale: Expr,
        gap: Expr,
        color: Option<ColorExpr>,
        gap_color: Option<ColorExpr>,
        rough: Option<Expr>,
        metal: Option<Expr>,
        bump: Expr,
        mask: Expr,
    },
    PanelLines {
        scale: Expr,
        width: Expr,
        depth: Expr,
        color: Option<ColorExpr>,
        mask: Expr,
    },
}

impl PipeOp {
    fn apply(&self, ctx: &EvalCtx, s: &mut SurfaceSample) {
        match self {
            PipeOp::Layer {
                color,
                rough,
                metal,
                height,
                bump,
                mask,
            } => {
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m <= 1e-6 {
                    return;
                }
                if let Some(c) = color {
                    s.albedo = mix_rgb(s.albedo, c.eval(ctx), m);
                }
                if let Some(r) = rough {
                    s.roughness = lerp(s.roughness, r.eval(ctx).clamp(0.04, 1.0), m);
                }
                if let Some(met) = metal {
                    s.metallic = lerp(s.metallic, met.eval(ctx).clamp(0.0, 1.0), m);
                }
                if let Some(h) = height {
                    s.height = lerp(s.height, h.eval(ctx), m);
                }
                if let Some(b) = bump {
                    s.height += b.eval(ctx) * m;
                }
            }
            PipeOp::Bump { amount, mask } => {
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m > 1e-6 {
                    s.height += amount.eval(ctx) * m;
                }
            }
            PipeOp::Stripe {
                axis,
                pos,
                width,
                color,
                rough,
                metal,
                bump,
                soft,
                mask,
            } => {
                let m = stripe_mask(ctx, *axis, pos, width, soft, mask);
                if m <= 1e-6 {
                    return;
                }
                if let Some(c) = color {
                    s.albedo = mix_rgb(s.albedo, c.eval(ctx), m);
                }
                if let Some(r) = rough {
                    s.roughness = lerp(s.roughness, r.eval(ctx).clamp(0.04, 1.0), m);
                }
                if let Some(met) = metal {
                    s.metallic = lerp(s.metallic, met.eval(ctx).clamp(0.0, 1.0), m);
                }
                if let Some(b) = bump {
                    s.height += b.eval(ctx) * m;
                }
            }
            PipeOp::Weave {
                scale,
                color_a,
                color_b,
                rough_a,
                rough_b,
                metal,
                bump,
                mask,
            } => {
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m <= 1e-6 {
                    return;
                }
                let sc = scale.eval(ctx).max(0.1);
                let (b_w, h_w) = eval_weave_triplanar(ctx.q, ctx.normal, sc);
                let ca = color_a.eval(ctx);
                let cb = color_b.eval(ctx);
                let shade = 0.78 + 0.34 * (h_w + 0.35).clamp(0.0, 1.0);
                let w_col = scale_rgb(mix_rgb(ca, cb, b_w), shade);
                let w_r = lerp(rough_a.eval(ctx), rough_b.eval(ctx), b_w).clamp(0.04, 1.0);
                let w_m = metal.eval(ctx).clamp(0.0, 1.0);
                s.albedo = mix_rgb(s.albedo, w_col, m);
                s.roughness = lerp(s.roughness, w_r, m);
                s.metallic = lerp(s.metallic, w_m, m);
                s.height += h_w * bump.eval(ctx) * m;
            }
            PipeOp::Checker {
                scale,
                color_a,
                color_b,
                rough,
                metal,
                bump,
                mask,
            } => {
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m <= 1e-6 {
                    return;
                }
                let sc = scale.eval(ctx).max(0.01);
                let is_b = eval_checker_3d(ctx.q, sc);
                let c = if is_b {
                    color_b.eval(ctx)
                } else {
                    color_a.eval(ctx)
                };
                s.albedo = mix_rgb(s.albedo, c, m);
                if let Some(r) = rough {
                    s.roughness = lerp(s.roughness, r.eval(ctx).clamp(0.04, 1.0), m);
                }
                if let Some(met) = metal {
                    s.metallic = lerp(s.metallic, met.eval(ctx).clamp(0.0, 1.0), m);
                }
                let b = bump.eval(ctx);
                if b.abs() > 1e-6 {
                    s.height += (if is_b { 0.5 } else { -0.5 }) * b * m;
                }
            }
            PipeOp::Bricks {
                scale,
                mortar,
                color,
                mortar_color,
                rough,
                metal,
                bump,
                mask,
            } => {
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m <= 1e-6 {
                    return;
                }
                let sc = scale.eval(ctx).max(0.1);
                let mort = mortar.eval(ctx).clamp(0.005, 0.45);
                let (in_brick, tone) = eval_bricks_triplanar(ctx.q, ctx.normal, sc, mort);
                let b_col = scale_rgb(color.eval(ctx), tone);
                let m_col = mortar_color.eval(ctx);
                let final_col = mix_rgb(m_col, b_col, in_brick);
                let b_r = rough.eval(ctx).clamp(0.04, 1.0);
                let final_r = lerp(0.95, b_r, in_brick);
                s.albedo = mix_rgb(s.albedo, final_col, m);
                s.roughness = lerp(s.roughness, final_r, m);
                let target_m = metal
                    .as_ref()
                    .map(|me| me.eval(ctx).clamp(0.0, 1.0) * in_brick)
                    .unwrap_or(0.0);
                s.metallic = lerp(s.metallic, target_m, m);
                s.height += (in_brick - 1.0) * bump.eval(ctx) * m;
            }
            PipeOp::Hex {
                scale,
                gap,
                color,
                gap_color,
                rough,
                metal,
                bump,
                mask,
            } => {
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m <= 1e-6 {
                    return;
                }
                let sc = scale.eval(ctx).max(0.1);
                let g = gap.eval(ctx).clamp(0.005, 0.45);
                let panel = eval_hex_triplanar(ctx.q, ctx.normal, sc, g);
                let face_col = color.as_ref().map(|c| c.eval(ctx)).unwrap_or(s.albedo);
                let g_col = gap_color
                    .as_ref()
                    .map(|c| c.eval(ctx))
                    .unwrap_or_else(|| scale_rgb(face_col, 0.30));
                let hex_col = mix_rgb(g_col, face_col, panel);
                s.albedo = mix_rgb(s.albedo, hex_col, m);
                if let Some(r) = rough {
                    let hr = lerp(0.84, r.eval(ctx).clamp(0.04, 1.0), panel);
                    s.roughness = lerp(s.roughness, hr, m);
                } else {
                    s.roughness = lerp(s.roughness, 0.84, (1.0 - panel) * m * 0.6);
                }
                if let Some(met) = metal {
                    let hm = met.eval(ctx).clamp(0.0, 1.0) * panel;
                    s.metallic = lerp(s.metallic, hm, m);
                }
                s.height += (panel - 1.0) * bump.eval(ctx) * m;
            }
            PipeOp::PanelLines {
                scale,
                width,
                depth,
                color,
                mask,
            } => {
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m <= 1e-6 {
                    return;
                }
                let sc = scale.eval(ctx).max(0.1);
                let w = width.eval(ctx).clamp(0.002, 0.45);
                let seam = (eval_panel_lines_triplanar(ctx.q, ctx.normal, sc, w) * m).clamp(0.0, 1.0);
                if seam <= 1e-6 {
                    return;
                }
                let seam_col = color
                    .as_ref()
                    .map(|c| c.eval(ctx))
                    .unwrap_or_else(|| scale_rgb(s.albedo, 0.22));
                s.albedo = mix_rgb(s.albedo, seam_col, seam);
                s.roughness = lerp(s.roughness, 0.85, seam * 0.65);
                s.height -= depth.eval(ctx) * seam;
            }
        }
    }

    fn apply_height(&self, ctx: &EvalCtx, h: &mut f32) {
        match self {
            PipeOp::Layer {
                height: None,
                bump: None,
                ..
            } => {}
            PipeOp::Layer {
                height, bump, mask, ..
            } => {
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m <= 1e-6 {
                    return;
                }
                if let Some(he) = height {
                    *h = lerp(*h, he.eval(ctx), m);
                }
                if let Some(b) = bump {
                    *h += b.eval(ctx) * m;
                }
            }
            PipeOp::Bump { amount, mask } => {
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m > 1e-6 {
                    *h += amount.eval(ctx) * m;
                }
            }
            PipeOp::Stripe { bump: None, .. } => {}
            PipeOp::Stripe {
                axis,
                pos,
                width,
                bump: Some(b),
                soft,
                mask,
                ..
            } => {
                let m = stripe_mask(ctx, *axis, pos, width, soft, mask);
                if m > 1e-6 {
                    *h += b.eval(ctx) * m;
                }
            }
            PipeOp::Weave {
                scale, bump, mask, ..
            } => {
                if bump.is_zero_const() {
                    return;
                }
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m <= 1e-6 {
                    return;
                }
                let sc = scale.eval(ctx).max(0.1);
                let (_, h_w) = eval_weave_triplanar(ctx.q, ctx.normal, sc);
                *h += h_w * bump.eval(ctx) * m;
            }
            PipeOp::Checker {
                scale, bump, mask, ..
            } => {
                if bump.is_zero_const() {
                    return;
                }
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m <= 1e-6 {
                    return;
                }
                let b = bump.eval(ctx);
                if b.abs() > 1e-6 {
                    let is_b = eval_checker_3d(ctx.q, scale.eval(ctx).max(0.01));
                    *h += (if is_b { 0.5 } else { -0.5 }) * b * m;
                }
            }
            PipeOp::Bricks {
                scale,
                mortar,
                bump,
                mask,
                ..
            } => {
                if bump.is_zero_const() {
                    return;
                }
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m <= 1e-6 {
                    return;
                }
                let sc = scale.eval(ctx).max(0.1);
                let mort = mortar.eval(ctx).clamp(0.005, 0.45);
                let (in_brick, _) = eval_bricks_triplanar(ctx.q, ctx.normal, sc, mort);
                *h += (in_brick - 1.0) * bump.eval(ctx) * m;
            }
            PipeOp::Hex {
                scale,
                gap,
                bump,
                mask,
                ..
            } => {
                if bump.is_zero_const() {
                    return;
                }
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m <= 1e-6 {
                    return;
                }
                let sc = scale.eval(ctx).max(0.1);
                let g = gap.eval(ctx).clamp(0.005, 0.45);
                let panel = eval_hex_triplanar(ctx.q, ctx.normal, sc, g);
                *h += (panel - 1.0) * bump.eval(ctx) * m;
            }
            PipeOp::PanelLines {
                scale,
                width,
                depth,
                mask,
                ..
            } => {
                if depth.is_zero_const() {
                    return;
                }
                let m = mask.eval(ctx).clamp(0.0, 1.0);
                if m <= 1e-6 {
                    return;
                }
                let sc = scale.eval(ctx).max(0.1);
                let w = width.eval(ctx).clamp(0.002, 0.45);
                let seam = (eval_panel_lines_triplanar(ctx.q, ctx.normal, sc, w) * m).clamp(0.0, 1.0);
                *h -= depth.eval(ctx) * seam;
            }
        }
    }
}

#[inline]
fn stripe_mask(
    ctx: &EvalCtx,
    axis: Axis,
    pos: &Expr,
    width: &Expr,
    soft: &Expr,
    mask: &Expr,
) -> f32 {
    let m_ext = mask.eval(ctx).clamp(0.0, 1.0);
    if m_ext <= 1e-6 {
        return 0.0;
    }
    let coord = match axis {
        Axis::X => ctx.pos[0],
        Axis::Y => ctx.pos[1],
        Axis::Z => ctx.pos[2],
        Axis::Bx => ctx.bbox_pos[0],
        Axis::By => ctx.bbox_pos[1],
        Axis::Bz => ctx.bbox_pos[2],
    };
    let center = pos.eval(ctx);
    let half_w = (width.eval(ctx) * 0.5).max(0.0);
    let sf = soft.eval(ctx).max(1e-5);
    let dist = (coord - center).abs();
    let e0 = (half_w - sf * 0.5).max(0.0);
    let e1 = half_w + sf * 0.5;
    let band = 1.0 - smoothstep(e0, e1, dist);
    band * m_ext
}

#[inline]
fn triplanar_weights(n: [f32; 3]) -> [f32; 3] {
    let wx = n[0].abs().powi(4);
    let wy = n[1].abs().powi(4);
    let wz = n[2].abs().powi(4);
    let sum = (wx + wy + wz).max(1e-6);
    [wx / sum, wy / sum, wz / sum]
}

#[inline]
fn eval_twill_2d(u: f32, v: f32) -> (f32, f32) {
    let ix = u.floor() as i32;
    let iy = v.floor() as i32;
    let fx = u - ix as f32;
    let fy = v - iy as f32;
    let is_b = ix.wrapping_add(iy).rem_euclid(4) >= 2;
    let (along, across) = if is_b { (fy, fx) } else { (fx, fy) };

    let arch = (across * std::f32::consts::PI).sin().max(0.0);
    let crest = 0.65 + 0.35 * (along * std::f32::consts::PI).sin().max(0.0);
    let micro = 0.90 + 0.10 * (across * std::f32::consts::PI * 5.0).sin();
    let gap = smoothstep(0.04, 0.16, across) * smoothstep(0.04, 0.16, 1.0 - across);
    let h = arch * crest * micro * gap - 0.35;
    (if is_b { 1.0 } else { 0.0 }, h)
}

fn eval_weave_triplanar(q: [f32; 3], n: [f32; 3], scale: f32) -> (f32, f32) {
    let [wx, wy, wz] = triplanar_weights(n);
    let mut b_acc = 0.0f32;
    let mut h_acc = 0.0f32;
    if wx > 1e-4 {
        let (b, h) = eval_twill_2d(q[1] * scale, q[2] * scale);
        b_acc += wx * b;
        h_acc += wx * h;
    }
    if wy > 1e-4 {
        let (b, h) = eval_twill_2d(q[0] * scale, q[2] * scale);
        b_acc += wy * b;
        h_acc += wy * h;
    }
    if wz > 1e-4 {
        let (b, h) = eval_twill_2d(q[0] * scale, q[1] * scale);
        b_acc += wz * b;
        h_acc += wz * h;
    }
    (b_acc, h_acc)
}

#[inline]
fn eval_checker_3d(q: [f32; 3], scale: f32) -> bool {
    let ix = (q[0] * scale + 0.0013).floor() as i32;
    let iy = (q[1] * scale + 0.0013).floor() as i32;
    let iz = (q[2] * scale + 0.0013).floor() as i32;
    (ix.wrapping_add(iy).wrapping_add(iz) & 1) != 0
}

#[inline]
fn eval_bricks_2d(u: f32, v: f32, mortar: f32) -> (f32, f32) {
    let bv = v * 2.0;
    let row = bv.floor() as i32;
    let stagger = if (row & 1) != 0 { 0.5 } else { 0.0 };
    let su = u + stagger;
    let col_i = su.floor() as i32;
    let fx = su - col_i as f32;
    let fy = bv - row as f32;

    let half_m = (mortar * 0.5).clamp(0.005, 0.45);
    let du = fx.min(1.0 - fx) * 2.0;
    let dv = fy.min(1.0 - fy);
    let in_u = smoothstep(half_m * 0.65, half_m * 1.15 + 0.005, du);
    let in_v = smoothstep(half_m * 0.65, half_m * 1.15 + 0.005, dv);
    let in_brick = in_u * in_v;

    let h = ((col_i as u32).wrapping_mul(374_761_393) ^ (row as u32).wrapping_mul(668_265_263))
        .wrapping_mul(1_274_126_177);
    let tone = 0.86 + 0.28 * (((h ^ (h >> 16)) & 0xFFFF) as f32 / 65535.0);
    (in_brick, tone)
}

fn eval_bricks_triplanar(q: [f32; 3], n: [f32; 3], scale: f32, mortar: f32) -> (f32, f32) {
    let [wx, wy, wz] = triplanar_weights(n);
    let mut b_acc = 0.0f32;
    let mut t_acc = 0.0f32;
    if wx > 1e-4 {
        let (b, t) = eval_bricks_2d(q[1] * scale, q[2] * scale, mortar);
        b_acc += wx * b;
        t_acc += wx * t;
    }
    if wy > 1e-4 {
        let (b, t) = eval_bricks_2d(q[0] * scale, q[2] * scale, mortar);
        b_acc += wy * b;
        t_acc += wy * t;
    }
    if wz > 1e-4 {
        let (b, t) = eval_bricks_2d(q[0] * scale, q[1] * scale, mortar);
        b_acc += wz * b;
        t_acc += wz * t;
    }
    (b_acc, t_acc)
}

#[inline]
fn eval_hex_2d(u: f32, v: f32, gap: f32) -> f32 {
    const SQRT3: f32 = 1.732_050_8;
    const HALF_SQRT3: f32 = 0.866_025_4;
    let sx = 1.0f32;
    let sy = SQRT3;
    let hx = 0.5f32;
    let hy = HALF_SQRT3;

    let ax = (u - (u / sx).floor() * sx) - hx;
    let ay = (v - (v / sy).floor() * sy) - hy;
    let bx = ((u - hx) - ((u - hx) / sx).floor() * sx) - hx;
    let by = ((v - hy) - ((v - hy) / sy).floor() * sy) - hy;

    let (gx, gy) = if ax * ax + ay * ay < bx * bx + by * by {
        (ax, ay)
    } else {
        (bx, by)
    };
    let agx = gx.abs();
    let agy = gy.abs();
    let hex_d = agx.max(agx * 0.5 + agy * HALF_SQRT3);
    let edge_dist = (0.5 - hex_d).max(0.0);
    smoothstep(gap * 0.35, gap * 0.75 + 0.012, edge_dist)
}

fn eval_hex_triplanar(q: [f32; 3], n: [f32; 3], scale: f32, gap: f32) -> f32 {
    let [wx, wy, wz] = triplanar_weights(n);
    let mut acc = 0.0f32;
    if wx > 1e-4 {
        acc += wx * eval_hex_2d(q[1] * scale, q[2] * scale, gap);
    }
    if wy > 1e-4 {
        acc += wy * eval_hex_2d(q[0] * scale, q[2] * scale, gap);
    }
    if wz > 1e-4 {
        acc += wz * eval_hex_2d(q[0] * scale, q[1] * scale, gap);
    }
    acc
}

#[inline]
fn eval_panel_seam_2d(u: f32, v: f32, width: f32) -> f32 {
    let su = u + 0.0013;
    let sv = v + 0.0013;
    let fx = su - su.floor();
    let fy = sv - sv.floor();
    let d = fx.min(1.0 - fx).min(fy.min(1.0 - fy));
    1.0 - smoothstep(width * 0.35, width * 0.75 + 0.004, d)
}

fn eval_panel_lines_triplanar(q: [f32; 3], n: [f32; 3], scale: f32, width: f32) -> f32 {
    let [wx, wy, wz] = triplanar_weights(n);
    let mut acc = 0.0f32;
    if wx > 1e-4 {
        acc += wx * eval_panel_seam_2d(q[1] * scale, q[2] * scale, width);
    }
    if wy > 1e-4 {
        acc += wy * eval_panel_seam_2d(q[0] * scale, q[2] * scale, width);
    }
    if wz > 1e-4 {
        acc += wz * eval_panel_seam_2d(q[0] * scale, q[1] * scale, width);
    }
    acc
}

/// Built-in per-texel variables available in Tex-Pipe expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinVar {
    X,
    Y,
    Z,
    Bx,
    By,
    Bz,
    Nx,
    Ny,
    Nz,
    Ao,
    EdgeWear,
    Cavity,
    U,
    V,
}

/// Coordinate axis selector for [`PipeOp::Stripe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
    Bx,
    By,
    Bz,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
}

/// RGB color expression evaluated per texel in sRGB `[0.0, 1.0]`.
#[derive(Debug, Clone)]
pub struct ColorExpr {
    pub r: Expr,
    pub g: Expr,
    pub b: Expr,
}

impl ColorExpr {
    pub fn from_rgb(rgb: [f32; 3]) -> Self {
        Self {
            r: Expr::Const(rgb[0]),
            g: Expr::Const(rgb[1]),
            b: Expr::Const(rgb[2]),
        }
    }

    #[inline]
    pub(crate) fn eval(&self, ctx: &EvalCtx) -> [f32; 3] {
        [
            self.r.eval(ctx).clamp(0.0, 1.0),
            self.g.eval(ctx).clamp(0.0, 1.0),
            self.b.eval(ctx).clamp(0.0, 1.0),
        ]
    }

    pub fn eval_const(&self) -> Option<[f32; 3]> {
        Some([
            self.r.eval_const()?.clamp(0.0, 1.0),
            self.g.eval_const()?.clamp(0.0, 1.0),
            self.b.eval_const()?.clamp(0.0, 1.0),
        ])
    }
}

/// Compiled scalar expression AST.
#[derive(Debug, Clone)]
pub enum Expr {
    Const(f32),
    Var(BuiltinVar),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Sin(Box<Expr>),
    Cos(Box<Expr>),
    Abs(Box<Expr>),
    Sqrt(Box<Expr>),
    Floor(Box<Expr>),
    Fract(Box<Expr>),
    Pow(Box<Expr>, Box<Expr>),
    Min(Box<Expr>, Box<Expr>),
    Max(Box<Expr>, Box<Expr>),
    Step(Box<Expr>, Box<Expr>),
    Clamp(Box<Expr>, Box<Expr>, Box<Expr>),
    Lerp(Box<Expr>, Box<Expr>, Box<Expr>),
    Smoothstep(Box<Expr>, Box<Expr>, Box<Expr>),
    Perlin(Box<Expr>),
    Fbm { scale: Box<Expr>, octaves: u32 },
    Ridged { scale: Box<Expr>, octaves: u32 },
    Warped { scale: Box<Expr>, warp: Box<Expr> },
    Worley(Box<Expr>),
    WorleyEdge(Box<Expr>),
    Brushed(Box<Expr>, Box<Expr>, Box<Expr>),
    Scratches(Box<Expr>),
}

impl Expr {
    #[inline]
    fn is_zero_const(&self) -> bool {
        matches!(self, Expr::Const(v) if v.abs() <= 1e-6)
    }

    /// Evaluate if this expression has no texel-dependent terms.
    pub fn eval_const(&self) -> Option<f32> {
        match self {
            Expr::Const(v) => Some(*v),
            Expr::Unary(op, a) => {
                let av = a.eval_const()?;
                Some(eval_unary(*op, av))
            }
            Expr::Binary(op, a, b) => {
                let av = a.eval_const()?;
                let bv = b.eval_const()?;
                Some(eval_binary(*op, av, bv))
            }
            Expr::Sin(a) => Some(a.eval_const()?.sin()),
            Expr::Cos(a) => Some(a.eval_const()?.cos()),
            Expr::Abs(a) => Some(a.eval_const()?.abs()),
            Expr::Sqrt(a) => Some(a.eval_const()?.max(0.0).sqrt()),
            Expr::Floor(a) => Some(a.eval_const()?.floor()),
            Expr::Fract(a) => {
                let v = a.eval_const()?;
                Some(v - v.floor())
            }
            Expr::Pow(a, b) => Some(a.eval_const()?.max(0.0).powf(b.eval_const()?)),
            Expr::Min(a, b) => Some(a.eval_const()?.min(b.eval_const()?)),
            Expr::Max(a, b) => Some(a.eval_const()?.max(b.eval_const()?)),
            Expr::Step(e, x) => {
                let ev = e.eval_const()?;
                let xv = x.eval_const()?;
                Some(if xv >= ev { 1.0 } else { 0.0 })
            }
            Expr::Clamp(x, lo, hi) => {
                let xv = x.eval_const()?;
                let lv = lo.eval_const()?;
                let hv = hi.eval_const()?;
                Some(xv.clamp(lv.min(hv), lv.max(hv)))
            }
            Expr::Lerp(a, b, t) => Some(lerp(a.eval_const()?, b.eval_const()?, t.eval_const()?)),
            Expr::Smoothstep(e0, e1, x) => {
                Some(smoothstep(e0.eval_const()?, e1.eval_const()?, x.eval_const()?))
            }
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn eval(&self, ctx: &EvalCtx) -> f32 {
        match self {
            Expr::Const(v) => *v,
            Expr::Var(v) => match v {
                BuiltinVar::X => ctx.pos[0],
                BuiltinVar::Y => ctx.pos[1],
                BuiltinVar::Z => ctx.pos[2],
                BuiltinVar::Bx => ctx.bbox_pos[0],
                BuiltinVar::By => ctx.bbox_pos[1],
                BuiltinVar::Bz => ctx.bbox_pos[2],
                BuiltinVar::Nx => ctx.normal[0],
                BuiltinVar::Ny => ctx.normal[1],
                BuiltinVar::Nz => ctx.normal[2],
                BuiltinVar::Ao => ctx.ao,
                BuiltinVar::EdgeWear => ctx.edge_wear,
                BuiltinVar::Cavity => ctx.cavity,
                BuiltinVar::U => ctx.u,
                BuiltinVar::V => ctx.v,
            },
            Expr::Unary(op, a) => eval_unary(*op, a.eval(ctx)),
            Expr::Binary(op, a, b) => eval_binary(*op, a.eval(ctx), b.eval(ctx)),
            Expr::Sin(a) => a.eval(ctx).sin(),
            Expr::Cos(a) => a.eval(ctx).cos(),
            Expr::Abs(a) => a.eval(ctx).abs(),
            Expr::Sqrt(a) => a.eval(ctx).max(0.0).sqrt(),
            Expr::Floor(a) => a.eval(ctx).floor(),
            Expr::Fract(a) => {
                let v = a.eval(ctx);
                v - v.floor()
            }
            Expr::Pow(a, b) => a.eval(ctx).max(0.0).powf(b.eval(ctx)),
            Expr::Min(a, b) => a.eval(ctx).min(b.eval(ctx)),
            Expr::Max(a, b) => a.eval(ctx).max(b.eval(ctx)),
            Expr::Step(e, x) => {
                if x.eval(ctx) >= e.eval(ctx) {
                    1.0
                } else {
                    0.0
                }
            }
            Expr::Clamp(x, lo, hi) => {
                let lv = lo.eval(ctx);
                let hv = hi.eval(ctx);
                x.eval(ctx).clamp(lv.min(hv), lv.max(hv))
            }
            Expr::Lerp(a, b, t) => lerp(a.eval(ctx), b.eval(ctx), t.eval(ctx)),
            Expr::Smoothstep(e0, e1, x) => smoothstep(e0.eval(ctx), e1.eval(ctx), x.eval(ctx)),
            Expr::Perlin(scale) => {
                let s = scale.eval(ctx);
                perlin3_01([ctx.q[0] * s, ctx.q[1] * s, ctx.q[2] * s], ctx.seed)
            }
            Expr::Fbm { scale, octaves } => {
                let s = scale.eval(ctx);
                fbm3(
                    [ctx.q[0] * s, ctx.q[1] * s, ctx.q[2] * s],
                    *octaves,
                    2.05,
                    0.5,
                    ctx.seed,
                )
            }
            Expr::Ridged { scale, octaves } => {
                let s = scale.eval(ctx);
                ridged3([ctx.q[0] * s, ctx.q[1] * s, ctx.q[2] * s], *octaves, ctx.seed)
            }
            Expr::Warped { scale, warp } => {
                let s = scale.eval(ctx);
                let w = warp.eval(ctx);
                warped_fbm3([ctx.q[0] * s, ctx.q[1] * s, ctx.q[2] * s], 4, w, ctx.seed)
            }
            Expr::Worley(scale) => {
                let s = scale.eval(ctx);
                worley3([ctx.q[0] * s, ctx.q[1] * s, ctx.q[2] * s], ctx.seed).0
            }
            Expr::WorleyEdge(scale) => {
                let s = scale.eval(ctx);
                worley3([ctx.q[0] * s, ctx.q[1] * s, ctx.q[2] * s], ctx.seed).1
            }
            Expr::Brushed(sx, sy, sz) => {
                brushed3(ctx.q, [sx.eval(ctx), sy.eval(ctx), sz.eval(ctx)], ctx.seed)
            }
            Expr::Scratches(scale) => scratches3(ctx.q, scale.eval(ctx), ctx.seed),
        }
    }
}

#[inline]
fn eval_unary(op: UnaryOp, v: f32) -> f32 {
    match op {
        UnaryOp::Neg => -v,
        UnaryOp::Not => {
            if v > 0.0 {
                0.0
            } else {
                1.0
            }
        }
    }
}

#[inline]
fn eval_binary(op: BinOp, a: f32, b: f32) -> f32 {
    match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => {
            if b.abs() < 1e-8 {
                0.0
            } else {
                a / b
            }
        }
        BinOp::Lt => {
            if a < b {
                1.0
            } else {
                0.0
            }
        }
        BinOp::Le => {
            if a <= b {
                1.0
            } else {
                0.0
            }
        }
        BinOp::Gt => {
            if a > b {
                1.0
            } else {
                0.0
            }
        }
        BinOp::Ge => {
            if a >= b {
                1.0
            } else {
                0.0
            }
        }
        BinOp::Eq => {
            if (a - b).abs() < 1e-6 {
                1.0
            } else {
                0.0
            }
        }
        BinOp::Ne => {
            if (a - b).abs() >= 1e-6 {
                1.0
            } else {
                0.0
            }
        }
        BinOp::And => {
            if a > 0.0 && b > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        BinOp::Or => {
            if a > 0.0 || b > 0.0 {
                1.0
            } else {
                0.0
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum TokenKind {
    Ident(String),
    Number(f32),
    Str(String),
    Pipe,
    OrOr,
    AndAnd,
    LParen,
    RParen,
    Comma,
    Eq,
    EqEq,
    BangEq,
    Bang,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Star,
    Slash,
    Newline,
    Eof,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokenKind,
    line: usize,
    col: usize,
}

fn tokenize(src: &str) -> Result<Vec<Token>, ShaderParseError> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut paren_depth = 0usize;
    let mut tokens = Vec::new();

    while i < len {
        let ch = bytes[i] as char;
        match ch {
            ' ' | '\t' | '\r' => {
                i += 1;
                col += 1;
            }
            '\n' => {
                if paren_depth == 0 {
                    tokens.push(Token {
                        kind: TokenKind::Newline,
                        line,
                        col,
                    });
                }
                i += 1;
                line += 1;
                col = 1;
            }
            '#' => {
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                    col += 1;
                }
            }
            '"' => {
                let start_line = line;
                let start_col = col;
                i += 1;
                col += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < len {
                    let c = bytes[i] as char;
                    if c == '\\' && i + 1 < len {
                        let next = bytes[i + 1] as char;
                        match next {
                            '"' => s.push('"'),
                            '\\' => s.push('\\'),
                            'n' => s.push('\n'),
                            other => {
                                s.push('\\');
                                s.push(other);
                            }
                        }
                        i += 2;
                        col += 2;
                    } else if c == '"' {
                        i += 1;
                        col += 1;
                        closed = true;
                        break;
                    } else if c == '\n' {
                        return Err(ShaderParseError::new(
                            start_line,
                            start_col,
                            "unterminated string literal",
                        ));
                    } else {
                        s.push(c);
                        i += 1;
                        col += 1;
                    }
                }
                if !closed {
                    return Err(ShaderParseError::new(
                        start_line,
                        start_col,
                        "unterminated string literal",
                    ));
                }
                tokens.push(Token {
                    kind: TokenKind::Str(s),
                    line: start_line,
                    col: start_col,
                });
            }
            '|' => {
                if i + 1 < len && bytes[i + 1] == b'|' {
                    tokens.push(Token {
                        kind: TokenKind::OrOr,
                        line,
                        col,
                    });
                    i += 2;
                    col += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Pipe,
                        line,
                        col,
                    });
                    i += 1;
                    col += 1;
                }
            }
            '&' => {
                if i + 1 < len && bytes[i + 1] == b'&' {
                    tokens.push(Token {
                        kind: TokenKind::AndAnd,
                        line,
                        col,
                    });
                    i += 2;
                    col += 2;
                } else {
                    return Err(ShaderParseError::new(
                        line,
                        col,
                        "expected '&&' for logical AND",
                    ));
                }
            }
            '(' => {
                paren_depth += 1;
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            ')' => {
                paren_depth = paren_depth.saturating_sub(1);
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            ',' => {
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '=' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    tokens.push(Token {
                        kind: TokenKind::EqEq,
                        line,
                        col,
                    });
                    i += 2;
                    col += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Eq,
                        line,
                        col,
                    });
                    i += 1;
                    col += 1;
                }
            }
            '!' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    tokens.push(Token {
                        kind: TokenKind::BangEq,
                        line,
                        col,
                    });
                    i += 2;
                    col += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Bang,
                        line,
                        col,
                    });
                    i += 1;
                    col += 1;
                }
            }
            '<' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    tokens.push(Token {
                        kind: TokenKind::Le,
                        line,
                        col,
                    });
                    i += 2;
                    col += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Lt,
                        line,
                        col,
                    });
                    i += 1;
                    col += 1;
                }
            }
            '>' => {
                if i + 1 < len && bytes[i + 1] == b'=' {
                    tokens.push(Token {
                        kind: TokenKind::Ge,
                        line,
                        col,
                    });
                    i += 2;
                    col += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Gt,
                        line,
                        col,
                    });
                    i += 1;
                    col += 1;
                }
            }
            '+' => {
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '-' => {
                tokens.push(Token {
                    kind: TokenKind::Minus,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '*' => {
                tokens.push(Token {
                    kind: TokenKind::Star,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '/' => {
                tokens.push(Token {
                    kind: TokenKind::Slash,
                    line,
                    col,
                });
                i += 1;
                col += 1;
            }
            '0'..='9' | '.' => {
                let start = i;
                let start_col = col;
                let mut has_dot = ch == '.';
                i += 1;
                col += 1;
                while i < len {
                    let c = bytes[i] as char;
                    if c.is_ascii_digit() {
                        i += 1;
                        col += 1;
                    } else if c == '.' && !has_dot {
                        has_dot = true;
                        i += 1;
                        col += 1;
                    } else {
                        break;
                    }
                }
                if i < len && matches!(bytes[i], b'e' | b'E') {
                    i += 1;
                    col += 1;
                    if i < len && matches!(bytes[i], b'+' | b'-') {
                        i += 1;
                        col += 1;
                    }
                    while i < len && (bytes[i] as char).is_ascii_digit() {
                        i += 1;
                        col += 1;
                    }
                }
                let slice = &src[start..i];
                let val: f32 = slice.parse().map_err(|_| {
                    ShaderParseError::new(line, start_col, format!("invalid number '{slice}'"))
                })?;
                tokens.push(Token {
                    kind: TokenKind::Number(val),
                    line,
                    col: start_col,
                });
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                let start_col = col;
                i += 1;
                col += 1;
                while i < len {
                    let nc = bytes[i] as char;
                    if nc.is_ascii_alphanumeric() || nc == '_' {
                        i += 1;
                        col += 1;
                    } else {
                        break;
                    }
                }
                tokens.push(Token {
                    kind: TokenKind::Ident(src[start..i].to_string()),
                    line,
                    col: start_col,
                });
            }
            other => {
                return Err(ShaderParseError::new(
                    line,
                    col,
                    format!("unexpected character '{other}'"),
                ));
            }
        }
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        line,
        col,
    });
    Ok(tokens)
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

enum ArgVal {
    Str(String),
    Color(ColorExpr),
    IdentExpr {
        raw: String,
        expr: Option<Expr>,
        color: Option<ColorExpr>,
    },
    Expr(Expr),
}

struct ParsedArg {
    name: Option<String>,
    val: ArgVal,
    line: usize,
    col: usize,
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    scalar_vars: HashMap<String, Expr>,
    color_vars: HashMap<String, ColorExpr>,
    shaders: BTreeMap<String, CompiledShader>,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            scalar_vars: HashMap::new(),
            color_vars: HashMap::new(),
            shaders: BTreeMap::new(),
        }
    }

    fn cur(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| &self.tokens[self.tokens.len() - 1])
    }

    fn peek_kind(&self, offset: usize) -> &TokenKind {
        self.tokens
            .get(self.pos + offset)
            .map(|t| &t.kind)
            .unwrap_or(&TokenKind::Eof)
    }

    fn advance(&mut self) -> Token {
        let tok = self.cur().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn skip_newlines(&mut self) {
        while matches!(self.cur().kind, TokenKind::Newline) {
            self.advance();
        }
    }

    fn parse_program(&mut self) -> Result<ShaderProgram, ShaderParseError> {
        loop {
            self.skip_newlines();
            if matches!(self.cur().kind, TokenKind::Eof) {
                break;
            }

            // Check for `<name> = <rhs>` assignment
            if let TokenKind::Ident(lhs_name) = self.cur().kind.clone() {
                if matches!(self.peek_kind(1), TokenKind::Eq) {
                    self.advance(); // ident
                    self.advance(); // '='
                    self.skip_newlines();
                    self.parse_assignment(lhs_name)?;
                    continue;
                }
            }

            // Unnamed single-pipeline script -> defaults to "default"
            let shader = self.parse_pipeline("default".to_string())?;
            self.shaders.insert(shader.name.clone(), shader);
        }

        if self.shaders.is_empty() {
            return Err(ShaderParseError::new(
                1,
                1,
                "tex-pipe script defines no material pipelines (expected pbr(...) or preset(...))",
            ));
        }

        Ok(ShaderProgram {
            shaders: std::mem::take(&mut self.shaders),
        })
    }

    fn parse_assignment(&mut self, name: String) -> Result<(), ShaderParseError> {
        let tok = self.cur().clone();
        match &tok.kind {
            TokenKind::Ident(rhs_id)
                if (rhs_id == "pbr" || rhs_id == "preset")
                    && matches!(self.peek_kind(1), TokenKind::LParen) =>
            {
                let shader = self.parse_pipeline(name)?;
                self.shaders.insert(shader.name.clone(), shader);
                Ok(())
            }
            TokenKind::Ident(rhs_id) if self.shaders.contains_key(rhs_id) => {
                let shader = self.parse_pipeline(name)?;
                self.shaders.insert(shader.name.clone(), shader);
                Ok(())
            }
            TokenKind::Str(s) => {
                let rgb = parse_color_rgb(s)
                    .map_err(|e| ShaderParseError::new(tok.line, tok.col, e.to_string()))?;
                self.advance();
                self.color_vars.insert(name, ColorExpr::from_rgb(rgb));
                self.expect_stmt_end()?;
                Ok(())
            }
            TokenKind::LParen => {
                if let Some(color) = self.try_parse_color_tuple()? {
                    self.color_vars.insert(name, color);
                    self.expect_stmt_end()?;
                    return Ok(());
                }
                let expr = self.parse_expr()?;
                self.scalar_vars.insert(name, expr);
                self.expect_stmt_end()?;
                Ok(())
            }
            _ => {
                let expr = self.parse_expr()?;
                self.scalar_vars.insert(name, expr);
                self.expect_stmt_end()?;
                Ok(())
            }
        }
    }

    fn expect_stmt_end(&mut self) -> Result<(), ShaderParseError> {
        match self.cur().kind {
            TokenKind::Newline | TokenKind::Eof => Ok(()),
            _ => Err(ShaderParseError::new(
                self.cur().line,
                self.cur().col,
                format!("unexpected token {:?} at end of statement", self.cur().kind),
            )),
        }
    }

    fn parse_pipeline(&mut self, name: String) -> Result<CompiledShader, ShaderParseError> {
        let tok = self.cur().clone();
        let (base, mut ops) = match &tok.kind {
            TokenKind::Ident(id) if id == "pbr" => {
                self.advance();
                let args = self.parse_call_args()?;
                (self.build_pbr_base(args, tok.line, tok.col)?, Vec::new())
            }
            TokenKind::Ident(id) if id == "preset" => {
                self.advance();
                let args = self.parse_call_args()?;
                (self.build_preset_base(args, tok.line, tok.col)?, Vec::new())
            }
            TokenKind::Ident(id) => {
                if let Some(existing) = self.shaders.get(id).cloned() {
                    self.advance();
                    (existing.base, existing.ops)
                } else {
                    return Err(ShaderParseError::new(
                        tok.line,
                        tok.col,
                        format!(
                            "expected pipeline base 'pbr(...)' or 'preset(...)', found '{id}'"
                        ),
                    ));
                }
            }
            other => {
                return Err(ShaderParseError::new(
                    tok.line,
                    tok.col,
                    format!("expected pipeline base 'pbr(...)' or 'preset(...)', found {other:?}"),
                ));
            }
        };

        loop {
            let saved = self.pos;
            self.skip_newlines();
            if matches!(self.cur().kind, TokenKind::Pipe) {
                self.advance();
                self.skip_newlines();
                let op = self.parse_pipe_op()?;
                ops.push(op);
            } else {
                self.pos = saved;
                break;
            }
        }

        self.expect_stmt_end()?;
        Ok(CompiledShader { name, base, ops })
    }

    fn parse_pipe_op(&mut self) -> Result<PipeOp, ShaderParseError> {
        let tok = self.advance();
        let TokenKind::Ident(op_name) = tok.kind else {
            return Err(ShaderParseError::new(
                tok.line,
                tok.col,
                format!("expected pipeline operation name after '|', found {:?}", tok.kind),
            ));
        };
        let args = self.parse_call_args()?;
        match op_name.as_str() {
            "layer" | "coat" => self.build_layer_op(args, tok.line, tok.col),
            "bump" => self.build_bump_op(args, tok.line, tok.col),
            "stripe" => self.build_stripe_op(args, tok.line, tok.col),
            "weave" => self.build_weave_op(args, tok.line, tok.col),
            "checker" => self.build_checker_op(args, tok.line, tok.col),
            "bricks" => self.build_bricks_op(args, tok.line, tok.col),
            "hex" => self.build_hex_op(args, tok.line, tok.col),
            "panel_lines" => self.build_panel_lines_op(args, tok.line, tok.col),
            other => Err(ShaderParseError::new(
                tok.line,
                tok.col,
                format!(
                    "unknown pipeline operation '{other}' (expected layer, coat, bump, stripe, weave, checker, bricks, hex, panel_lines)"
                ),
            )),
        }
    }

    fn parse_call_args(&mut self) -> Result<Vec<ParsedArg>, ShaderParseError> {
        let open = self.advance();
        if !matches!(open.kind, TokenKind::LParen) {
            return Err(ShaderParseError::new(
                open.line,
                open.col,
                format!("expected '(' to start argument list, found {:?}", open.kind),
            ));
        }
        let mut args = Vec::new();
        if matches!(self.cur().kind, TokenKind::RParen) {
            self.advance();
            return Ok(args);
        }
        loop {
            let line = self.cur().line;
            let col = self.cur().col;
            let name = if let TokenKind::Ident(k) = self.cur().kind.clone() {
                if matches!(self.peek_kind(1), TokenKind::Eq) {
                    self.advance();
                    self.advance();
                    Some(k)
                } else {
                    None
                }
            } else {
                None
            };
            let val = self.parse_arg_val()?;
            args.push(ParsedArg {
                name,
                val,
                line,
                col,
            });
            match self.cur().kind {
                TokenKind::Comma => {
                    self.advance();
                    if matches!(self.cur().kind, TokenKind::RParen) {
                        self.advance();
                        break;
                    }
                }
                TokenKind::RParen => {
                    self.advance();
                    break;
                }
                _ => {
                    return Err(ShaderParseError::new(
                        self.cur().line,
                        self.cur().col,
                        format!("expected ',' or ')' in argument list, found {:?}", self.cur().kind),
                    ));
                }
            }
        }
        Ok(args)
    }

    fn parse_arg_val(&mut self) -> Result<ArgVal, ShaderParseError> {
        match self.cur().kind.clone() {
            TokenKind::Str(s) => {
                self.advance();
                Ok(ArgVal::Str(s))
            }
            TokenKind::LParen => {
                if let Some(col) = self.try_parse_color_tuple()? {
                    return Ok(ArgVal::Color(col));
                }
                Ok(ArgVal::Expr(self.parse_expr()?))
            }
            TokenKind::Ident(raw)
                if matches!(self.peek_kind(1), TokenKind::Comma | TokenKind::RParen) =>
            {
                self.advance();
                let color = self.color_vars.get(&raw).cloned();
                let expr = self.resolve_ident_expr(&raw);
                Ok(ArgVal::IdentExpr { raw, expr, color })
            }
            _ => Ok(ArgVal::Expr(self.parse_expr()?)),
        }
    }

    /// Attempt to parse a 3-component color tuple `(r, g, b)`. Restores cursor if not a tuple.
    fn try_parse_color_tuple(&mut self) -> Result<Option<ColorExpr>, ShaderParseError> {
        let saved = self.pos;
        if !matches!(self.cur().kind, TokenKind::LParen) {
            return Ok(None);
        }
        self.advance(); // '('
        let Ok(r) = self.parse_expr() else {
            self.pos = saved;
            return Ok(None);
        };
        if !matches!(self.cur().kind, TokenKind::Comma) {
            self.pos = saved;
            return Ok(None);
        }
        self.advance(); // ','
        let g = self.parse_expr()?;
        if !matches!(self.cur().kind, TokenKind::Comma) {
            return Err(ShaderParseError::new(
                self.cur().line,
                self.cur().col,
                "expected 3 components (r, g, b) in color tuple",
            ));
        }
        self.advance(); // ','
        let b = self.parse_expr()?;
        if !matches!(self.cur().kind, TokenKind::RParen) {
            return Err(ShaderParseError::new(
                self.cur().line,
                self.cur().col,
                "expected ')' closing (r, g, b) color tuple",
            ));
        }
        self.advance(); // ')'
        Ok(Some(ColorExpr { r, g, b }))
    }

    fn resolve_ident_expr(&self, name: &str) -> Option<Expr> {
        if let Some(e) = self.scalar_vars.get(name) {
            return Some(e.clone());
        }
        match name {
            "x" => Some(Expr::Var(BuiltinVar::X)),
            "y" => Some(Expr::Var(BuiltinVar::Y)),
            "z" => Some(Expr::Var(BuiltinVar::Z)),
            "bx" => Some(Expr::Var(BuiltinVar::Bx)),
            "by" => Some(Expr::Var(BuiltinVar::By)),
            "bz" | "height_z" => Some(Expr::Var(BuiltinVar::Bz)),
            "nx" => Some(Expr::Var(BuiltinVar::Nx)),
            "ny" => Some(Expr::Var(BuiltinVar::Ny)),
            "nz" => Some(Expr::Var(BuiltinVar::Nz)),
            "ao" => Some(Expr::Var(BuiltinVar::Ao)),
            "edge_wear" | "wear" => Some(Expr::Var(BuiltinVar::EdgeWear)),
            "cavity" => Some(Expr::Var(BuiltinVar::Cavity)),
            "u" => Some(Expr::Var(BuiltinVar::U)),
            "v" => Some(Expr::Var(BuiltinVar::V)),
            _ => None,
        }
    }

    // --- Base & Op builders ---

    fn build_pbr_base(
        &self,
        args: Vec<ParsedArg>,
        _line: usize,
        _col: usize,
    ) -> Result<BaseOp, ShaderParseError> {
        let mut color = ColorExpr::from_rgb([0.72, 0.72, 0.72]);
        let mut rough = Expr::Const(0.5);
        let mut metal = Expr::Const(0.0);
        let mut height = Expr::Const(0.5);

        for (idx, arg) in args.into_iter().enumerate() {
            match arg.name.as_deref() {
                Some("color") => color = arg_into_color(arg.val, arg.line, arg.col)?,
                None if idx == 0 => color = arg_into_color(arg.val, arg.line, arg.col)?,
                Some("rough" | "roughness") => rough = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("metal" | "metallic") => metal = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("height") => height = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some(other) => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        format!("unknown parameter '{other}' for pbr(...)"),
                    ));
                }
                None => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        "unexpected positional argument in pbr(...) (use color=, rough=, metal=, height=)",
                    ));
                }
            }
        }
        Ok(BaseOp::Pbr {
            color,
            rough,
            metal,
            height,
        })
    }

    fn build_preset_base(
        &self,
        args: Vec<ParsedArg>,
        line: usize,
        col: usize,
    ) -> Result<BaseOp, ShaderParseError> {
        let mut preset_name: Option<String> = None;
        let mut base_color: Option<[f32; 3]> = None;
        let mut rust: Option<f32> = None;
        let mut wear: Option<f32> = None;
        let mut grime: Option<f32> = None;
        let mut scratches: Option<f32> = None;
        let mut scale = 1.0f32;
        let mut seed = 42u32;
        let mut explicit_seed = false;
        let mut roughness_bias = 0.0f32;

        for (idx, arg) in args.into_iter().enumerate() {
            match arg.name.as_deref() {
                None if idx == 0 => {
                    preset_name = Some(arg_into_ident_or_str(arg.val, arg.line, arg.col)?);
                }
                Some("name" | "preset") => {
                    preset_name = Some(arg_into_ident_or_str(arg.val, arg.line, arg.col)?);
                }
                Some("color") => {
                    let c = arg_into_color(arg.val, arg.line, arg.col)?;
                    let rgb = c.eval_const().ok_or_else(|| {
                        ShaderParseError::new(
                            arg.line,
                            arg.col,
                            "preset(...) color= must be a constant color",
                        )
                    })?;
                    base_color = Some(rgb);
                }
                Some("rust") => rust = Some(arg_into_const_f32(arg.val, arg.line, arg.col)?),
                Some("wear" | "edge_wear") => {
                    wear = Some(arg_into_const_f32(arg.val, arg.line, arg.col)?);
                }
                Some("grime") => grime = Some(arg_into_const_f32(arg.val, arg.line, arg.col)?),
                Some("scratches") => {
                    scratches = Some(arg_into_const_f32(arg.val, arg.line, arg.col)?);
                }
                Some("scale") => scale = arg_into_const_f32(arg.val, arg.line, arg.col)?,
                Some("roughness_bias") => {
                    roughness_bias = arg_into_const_f32(arg.val, arg.line, arg.col)?;
                }
                Some("seed") => {
                    let v = arg_into_const_f32(arg.val, arg.line, arg.col)?;
                    seed = v.max(0.0) as u32;
                    explicit_seed = true;
                }
                Some(other) => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        format!("unknown parameter '{other}' for preset(...)"),
                    ));
                }
                None => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        "unexpected positional argument in preset(...)",
                    ));
                }
            }
        }

        let name = preset_name.ok_or_else(|| {
            ShaderParseError::new(line, col, "preset(...) requires a preset name string")
        })?;
        let preset = MaterialPreset::parse(&name)
            .map_err(|e| ShaderParseError::new(line, col, e))?;

        let mut spec = PbrMaterialSpec::from_preset(preset);
        spec.base_color = base_color;
        spec.rust = rust;
        spec.edge_wear = wear;
        spec.grime = grime;
        spec.scratches = scratches;
        spec.scale = scale;
        spec.seed = seed;
        spec.roughness_bias = roughness_bias;

        Ok(BaseOp::Preset {
            spec,
            explicit_seed,
        })
    }

    fn build_layer_op(
        &self,
        args: Vec<ParsedArg>,
        _line: usize,
        _col: usize,
    ) -> Result<PipeOp, ShaderParseError> {
        let mut color = None;
        let mut rough = None;
        let mut metal = None;
        let mut height = None;
        let mut bump = None;
        let mut mask = Expr::Const(1.0);

        for arg in args {
            match arg.name.as_deref() {
                Some("color") => color = Some(arg_into_color(arg.val, arg.line, arg.col)?),
                Some("rough" | "roughness") => rough = Some(arg_into_expr(arg.val, arg.line, arg.col)?),
                Some("metal" | "metallic") => metal = Some(arg_into_expr(arg.val, arg.line, arg.col)?),
                Some("height") => height = Some(arg_into_expr(arg.val, arg.line, arg.col)?),
                Some("bump") => bump = Some(arg_into_expr(arg.val, arg.line, arg.col)?),
                Some("mask") => mask = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some(other) => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        format!("unknown parameter '{other}' for layer(...)"),
                    ));
                }
                None => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        "layer(...) requires named parameters (color=, rough=, metal=, height=, bump=, mask=)",
                    ));
                }
            }
        }

        Ok(PipeOp::Layer {
            color,
            rough,
            metal,
            height,
            bump,
            mask,
        })
    }

    fn build_bump_op(
        &self,
        args: Vec<ParsedArg>,
        _line: usize,
        _col: usize,
    ) -> Result<PipeOp, ShaderParseError> {
        let mut amount = Expr::Const(0.1);
        let mut mask = Expr::Const(1.0);
        for (idx, arg) in args.into_iter().enumerate() {
            match arg.name.as_deref() {
                None if idx == 0 => amount = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("amount") => amount = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("mask") => mask = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some(other) => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        format!("unknown parameter '{other}' for bump(...)"),
                    ));
                }
                None => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        "unexpected positional argument in bump(...)",
                    ));
                }
            }
        }
        Ok(PipeOp::Bump { amount, mask })
    }

    fn build_stripe_op(
        &self,
        args: Vec<ParsedArg>,
        _line: usize,
        _col: usize,
    ) -> Result<PipeOp, ShaderParseError> {
        let mut axis = Axis::By;
        let mut pos = Expr::Const(0.5);
        let mut width = Expr::Const(0.1);
        let mut color = None;
        let mut rough = None;
        let mut metal = None;
        let mut bump = None;
        let mut soft = Expr::Const(0.008);
        let mut mask = Expr::Const(1.0);

        for arg in args {
            match arg.name.as_deref() {
                Some("axis") => axis = arg_into_axis(arg.val, arg.line, arg.col)?,
                Some("pos") => pos = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("width") => width = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("color") => color = Some(arg_into_color(arg.val, arg.line, arg.col)?),
                Some("rough" | "roughness") => rough = Some(arg_into_expr(arg.val, arg.line, arg.col)?),
                Some("metal" | "metallic") => metal = Some(arg_into_expr(arg.val, arg.line, arg.col)?),
                Some("bump") => bump = Some(arg_into_expr(arg.val, arg.line, arg.col)?),
                Some("soft") => soft = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("mask") => mask = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some(other) => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        format!("unknown parameter '{other}' for stripe(...)"),
                    ));
                }
                None => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        "stripe(...) requires named parameters (axis=, pos=, width=, color=, ...)",
                    ));
                }
            }
        }

        Ok(PipeOp::Stripe {
            axis,
            pos,
            width,
            color,
            rough,
            metal,
            bump,
            soft,
            mask,
        })
    }

    fn build_weave_op(
        &self,
        args: Vec<ParsedArg>,
        _line: usize,
        _col: usize,
    ) -> Result<PipeOp, ShaderParseError> {
        let mut scale = Expr::Const(24.0);
        let mut color_a = ColorExpr::from_rgb([0.06, 0.065, 0.075]);
        let mut color_b = ColorExpr::from_rgb([0.16, 0.17, 0.19]);
        let mut rough_a = Expr::Const(0.22);
        let mut rough_b = Expr::Const(0.38);
        let mut metal = Expr::Const(0.12);
        let mut bump = Expr::Const(0.14);
        let mut mask = Expr::Const(1.0);

        for arg in args {
            match arg.name.as_deref() {
                Some("scale") => scale = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("color_a") => color_a = arg_into_color(arg.val, arg.line, arg.col)?,
                Some("color_b") => color_b = arg_into_color(arg.val, arg.line, arg.col)?,
                Some("rough_a") => rough_a = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("rough_b") => rough_b = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("metal" | "metallic") => metal = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("bump") => bump = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("mask") => mask = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some(other) => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        format!("unknown parameter '{other}' for weave(...)"),
                    ));
                }
                None => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        "weave(...) requires named parameters (scale=, color_a=, color_b=, ...)",
                    ));
                }
            }
        }

        Ok(PipeOp::Weave {
            scale,
            color_a,
            color_b,
            rough_a,
            rough_b,
            metal,
            bump,
            mask,
        })
    }

    fn build_checker_op(
        &self,
        args: Vec<ParsedArg>,
        _line: usize,
        _col: usize,
    ) -> Result<PipeOp, ShaderParseError> {
        let mut scale = Expr::Const(8.0);
        let mut color_a = ColorExpr::from_rgb([0.92, 0.92, 0.92]);
        let mut color_b = ColorExpr::from_rgb([0.10, 0.10, 0.10]);
        let mut rough = None;
        let mut metal = None;
        let mut bump = Expr::Const(0.0);
        let mut mask = Expr::Const(1.0);

        for arg in args {
            match arg.name.as_deref() {
                Some("scale") => scale = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("color_a") => color_a = arg_into_color(arg.val, arg.line, arg.col)?,
                Some("color_b") => color_b = arg_into_color(arg.val, arg.line, arg.col)?,
                Some("rough" | "roughness") => rough = Some(arg_into_expr(arg.val, arg.line, arg.col)?),
                Some("metal" | "metallic") => metal = Some(arg_into_expr(arg.val, arg.line, arg.col)?),
                Some("bump") => bump = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("mask") => mask = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some(other) => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        format!("unknown parameter '{other}' for checker(...)"),
                    ));
                }
                None => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        "checker(...) requires named parameters (scale=, color_a=, color_b=, ...)",
                    ));
                }
            }
        }

        Ok(PipeOp::Checker {
            scale,
            color_a,
            color_b,
            rough,
            metal,
            bump,
            mask,
        })
    }

    fn build_bricks_op(
        &self,
        args: Vec<ParsedArg>,
        _line: usize,
        _col: usize,
    ) -> Result<PipeOp, ShaderParseError> {
        let mut scale = Expr::Const(6.0);
        let mut mortar = Expr::Const(0.08);
        let mut color = ColorExpr::from_rgb([0.58, 0.24, 0.16]);
        let mut mortar_color = ColorExpr::from_rgb([0.66, 0.64, 0.59]);
        let mut rough = Expr::Const(0.84);
        let mut metal = None;
        let mut bump = Expr::Const(0.18);
        let mut mask = Expr::Const(1.0);

        for arg in args {
            match arg.name.as_deref() {
                Some("scale") => scale = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("mortar") => mortar = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("color") => color = arg_into_color(arg.val, arg.line, arg.col)?,
                Some("mortar_color") => mortar_color = arg_into_color(arg.val, arg.line, arg.col)?,
                Some("rough" | "roughness") => rough = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("metal" | "metallic") => metal = Some(arg_into_expr(arg.val, arg.line, arg.col)?),
                Some("bump") => bump = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("mask") => mask = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some(other) => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        format!("unknown parameter '{other}' for bricks(...)"),
                    ));
                }
                None => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        "bricks(...) requires named parameters (scale=, mortar=, color=, ...)",
                    ));
                }
            }
        }

        Ok(PipeOp::Bricks {
            scale,
            mortar,
            color,
            mortar_color,
            rough,
            metal,
            bump,
            mask,
        })
    }

    fn build_hex_op(
        &self,
        args: Vec<ParsedArg>,
        _line: usize,
        _col: usize,
    ) -> Result<PipeOp, ShaderParseError> {
        let mut scale = Expr::Const(12.0);
        let mut gap = Expr::Const(0.08);
        let mut color = None;
        let mut gap_color = None;
        let mut rough = None;
        let mut metal = None;
        let mut bump = Expr::Const(0.16);
        let mut mask = Expr::Const(1.0);

        for arg in args {
            match arg.name.as_deref() {
                Some("scale") => scale = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("gap") => gap = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("color") => color = Some(arg_into_color(arg.val, arg.line, arg.col)?),
                Some("gap_color") => gap_color = Some(arg_into_color(arg.val, arg.line, arg.col)?),
                Some("rough" | "roughness") => rough = Some(arg_into_expr(arg.val, arg.line, arg.col)?),
                Some("metal" | "metallic") => metal = Some(arg_into_expr(arg.val, arg.line, arg.col)?),
                Some("bump") => bump = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("mask") => mask = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some(other) => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        format!("unknown parameter '{other}' for hex(...)"),
                    ));
                }
                None => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        "hex(...) requires named parameters (scale=, gap=, color=, ...)",
                    ));
                }
            }
        }

        Ok(PipeOp::Hex {
            scale,
            gap,
            color,
            gap_color,
            rough,
            metal,
            bump,
            mask,
        })
    }

    fn build_panel_lines_op(
        &self,
        args: Vec<ParsedArg>,
        _line: usize,
        _col: usize,
    ) -> Result<PipeOp, ShaderParseError> {
        let mut scale = Expr::Const(3.0);
        let mut width = Expr::Const(0.02);
        let mut depth = Expr::Const(0.18);
        let mut color = None;
        let mut mask = Expr::Const(1.0);

        for arg in args {
            match arg.name.as_deref() {
                Some("scale") => scale = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("width") => width = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("depth") => depth = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some("color") => color = Some(arg_into_color(arg.val, arg.line, arg.col)?),
                Some("mask") => mask = arg_into_expr(arg.val, arg.line, arg.col)?,
                Some(other) => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        format!("unknown parameter '{other}' for panel_lines(...)"),
                    ));
                }
                None => {
                    return Err(ShaderParseError::new(
                        arg.line,
                        arg.col,
                        "panel_lines(...) requires named parameters (scale=, width=, depth=, ...)",
                    ));
                }
            }
        }

        Ok(PipeOp::PanelLines {
            scale,
            width,
            depth,
            color,
            mask,
        })
    }

    // --- Expression Recursive Descent Parser ---

    fn parse_expr(&mut self) -> Result<Expr, ShaderParseError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, ShaderParseError> {
        let mut lhs = self.parse_and()?;
        loop {
            let is_or = match &self.cur().kind {
                TokenKind::OrOr => true,
                TokenKind::Ident(s) if s == "or" => true,
                _ => false,
            };
            if is_or {
                self.advance();
                let rhs = self.parse_and()?;
                lhs = fold_binary(BinOp::Or, lhs, rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, ShaderParseError> {
        let mut lhs = self.parse_cmp()?;
        loop {
            let is_and = match &self.cur().kind {
                TokenKind::AndAnd => true,
                TokenKind::Ident(s) if s == "and" => true,
                _ => false,
            };
            if is_and {
                self.advance();
                let rhs = self.parse_cmp()?;
                lhs = fold_binary(BinOp::And, lhs, rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, ShaderParseError> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.cur().kind {
                TokenKind::Lt => BinOp::Lt,
                TokenKind::Le => BinOp::Le,
                TokenKind::Gt => BinOp::Gt,
                TokenKind::Ge => BinOp::Ge,
                TokenKind::EqEq => BinOp::Eq,
                TokenKind::BangEq => BinOp::Ne,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_add()?;
            lhs = fold_binary(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, ShaderParseError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.cur().kind {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_mul()?;
            lhs = fold_binary(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, ShaderParseError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.cur().kind {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_unary()?;
            lhs = fold_binary(op, lhs, rhs);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, ShaderParseError> {
        match &self.cur().kind {
            TokenKind::Minus => {
                self.advance();
                let e = self.parse_unary()?;
                Ok(fold_unary(UnaryOp::Neg, e))
            }
            TokenKind::Plus => {
                self.advance();
                self.parse_unary()
            }
            TokenKind::Bang => {
                self.advance();
                let e = self.parse_unary()?;
                Ok(fold_unary(UnaryOp::Not, e))
            }
            TokenKind::Ident(s) if s == "not" => {
                self.advance();
                let e = self.parse_unary()?;
                Ok(fold_unary(UnaryOp::Not, e))
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, ShaderParseError> {
        let tok = self.advance();
        match tok.kind {
            TokenKind::Number(v) => Ok(Expr::Const(v)),
            TokenKind::LParen => {
                let inner = self.parse_expr()?;
                let close = self.advance();
                if !matches!(close.kind, TokenKind::RParen) {
                    return Err(ShaderParseError::new(
                        close.line,
                        close.col,
                        format!("expected ')', found {:?}", close.kind),
                    ));
                }
                Ok(inner)
            }
            TokenKind::Ident(name) => {
                if matches!(self.cur().kind, TokenKind::LParen) {
                    self.parse_fn_call(&name, tok.line, tok.col)
                } else {
                    self.resolve_ident_expr(&name).ok_or_else(|| {
                        ShaderParseError::new(
                            tok.line,
                            tok.col,
                            format!("unknown variable '{name}'"),
                        )
                    })
                }
            }
            other => Err(ShaderParseError::new(
                tok.line,
                tok.col,
                format!("unexpected token {other:?} in expression"),
            )),
        }
    }

    fn parse_fn_call(
        &mut self,
        name: &str,
        line: usize,
        col: usize,
    ) -> Result<Expr, ShaderParseError> {
        self.advance(); // '('
        let mut args = Vec::new();
        if !matches!(self.cur().kind, TokenKind::RParen) {
            loop {
                args.push(self.parse_expr()?);
                match self.cur().kind {
                    TokenKind::Comma => {
                        self.advance();
                    }
                    TokenKind::RParen => break,
                    _ => {
                        return Err(ShaderParseError::new(
                            self.cur().line,
                            self.cur().col,
                            format!(
                                "expected ',' or ')' in call to '{name}(...)', found {:?}",
                                self.cur().kind
                            ),
                        ));
                    }
                }
            }
        }
        self.advance(); // ')'

        let mut it = args.into_iter();
        let arity_err = |expected: &str, got: usize| {
            ShaderParseError::new(
                line,
                col,
                format!("function '{name}' expects {expected} argument(s), got {got}"),
            )
        };
        let got = it.len();
        let mut next = || it.next();

        let expr = match name {
            "sin" if got == 1 => Expr::Sin(Box::new(next().ok_or_else(|| arity_err("1", got))?)),
            "cos" if got == 1 => Expr::Cos(Box::new(next().ok_or_else(|| arity_err("1", got))?)),
            "abs" if got == 1 => Expr::Abs(Box::new(next().ok_or_else(|| arity_err("1", got))?)),
            "sqrt" if got == 1 => Expr::Sqrt(Box::new(next().ok_or_else(|| arity_err("1", got))?)),
            "floor" if got == 1 => Expr::Floor(Box::new(next().ok_or_else(|| arity_err("1", got))?)),
            "fract" if got == 1 => Expr::Fract(Box::new(next().ok_or_else(|| arity_err("1", got))?)),
            "pow" if got == 2 => Expr::Pow(
                Box::new(next().ok_or_else(|| arity_err("2", got))?),
                Box::new(next().ok_or_else(|| arity_err("2", got))?),
            ),
            "min" if got == 2 => Expr::Min(
                Box::new(next().ok_or_else(|| arity_err("2", got))?),
                Box::new(next().ok_or_else(|| arity_err("2", got))?),
            ),
            "max" if got == 2 => Expr::Max(
                Box::new(next().ok_or_else(|| arity_err("2", got))?),
                Box::new(next().ok_or_else(|| arity_err("2", got))?),
            ),
            "step" if got == 2 => Expr::Step(
                Box::new(next().ok_or_else(|| arity_err("2", got))?),
                Box::new(next().ok_or_else(|| arity_err("2", got))?),
            ),
            "clamp" if got == 3 => Expr::Clamp(
                Box::new(next().ok_or_else(|| arity_err("3", got))?),
                Box::new(next().ok_or_else(|| arity_err("3", got))?),
                Box::new(next().ok_or_else(|| arity_err("3", got))?),
            ),
            "lerp" | "mix" if got == 3 => Expr::Lerp(
                Box::new(next().ok_or_else(|| arity_err("3", got))?),
                Box::new(next().ok_or_else(|| arity_err("3", got))?),
                Box::new(next().ok_or_else(|| arity_err("3", got))?),
            ),
            "smoothstep" if got == 3 => Expr::Smoothstep(
                Box::new(next().ok_or_else(|| arity_err("3", got))?),
                Box::new(next().ok_or_else(|| arity_err("3", got))?),
                Box::new(next().ok_or_else(|| arity_err("3", got))?),
            ),
            "perlin" if got == 1 => Expr::Perlin(Box::new(next().ok_or_else(|| arity_err("1", got))?)),
            "fbm" if got == 1 || got == 2 => {
                let scale = Box::new(next().ok_or_else(|| arity_err("1 or 2", got))?);
                let octaves = if let Some(oct_e) = next() {
                    let v = oct_e.eval_const().ok_or_else(|| {
                        ShaderParseError::new(line, col, "fbm() octaves must be a constant integer")
                    })?;
                    (v.round() as i32).clamp(1, 8) as u32
                } else {
                    4
                };
                Expr::Fbm { scale, octaves }
            }
            "ridged" if got == 1 || got == 2 => {
                let scale = Box::new(next().ok_or_else(|| arity_err("1 or 2", got))?);
                let octaves = if let Some(oct_e) = next() {
                    let v = oct_e.eval_const().ok_or_else(|| {
                        ShaderParseError::new(
                            line,
                            col,
                            "ridged() octaves must be a constant integer",
                        )
                    })?;
                    (v.round() as i32).clamp(1, 8) as u32
                } else {
                    3
                };
                Expr::Ridged { scale, octaves }
            }
            "warped" if got == 1 || got == 2 => {
                let scale = Box::new(next().ok_or_else(|| arity_err("1 or 2", got))?);
                let warp = Box::new(next().unwrap_or(Expr::Const(0.65)));
                Expr::Warped { scale, warp }
            }
            "worley" if got == 1 => Expr::Worley(Box::new(next().ok_or_else(|| arity_err("1", got))?)),
            "worley_edge" if got == 1 => {
                Expr::WorleyEdge(Box::new(next().ok_or_else(|| arity_err("1", got))?))
            }
            "brushed" if got == 3 => Expr::Brushed(
                Box::new(next().ok_or_else(|| arity_err("3", got))?),
                Box::new(next().ok_or_else(|| arity_err("3", got))?),
                Box::new(next().ok_or_else(|| arity_err("3", got))?),
            ),
            "scratches" if got == 1 => {
                Expr::Scratches(Box::new(next().ok_or_else(|| arity_err("1", got))?))
            }
            "sin" | "cos" | "abs" | "sqrt" | "floor" | "fract" | "perlin" | "worley"
            | "worley_edge" | "scratches" => return Err(arity_err("1", got)),
            "pow" | "min" | "max" | "step" => return Err(arity_err("2", got)),
            "clamp" | "lerp" | "mix" | "smoothstep" | "brushed" => return Err(arity_err("3", got)),
            "fbm" | "ridged" | "warped" => return Err(arity_err("1 or 2", got)),
            other => {
                return Err(ShaderParseError::new(
                    line,
                    col,
                    format!("unknown function '{other}'"),
                ));
            }
        };

        if let Some(c) = expr.eval_const() {
            Ok(Expr::Const(c))
        } else {
            Ok(expr)
        }
    }
}

fn fold_unary(op: UnaryOp, e: Expr) -> Expr {
    if let Expr::Const(v) = e {
        Expr::Const(eval_unary(op, v))
    } else {
        Expr::Unary(op, Box::new(e))
    }
}

fn fold_binary(op: BinOp, a: Expr, b: Expr) -> Expr {
    if let (Expr::Const(av), Expr::Const(bv)) = (&a, &b) {
        Expr::Const(eval_binary(op, *av, *bv))
    } else {
        Expr::Binary(op, Box::new(a), Box::new(b))
    }
}

fn arg_into_expr(val: ArgVal, line: usize, col: usize) -> Result<Expr, ShaderParseError> {
    match val {
        ArgVal::Expr(e) => Ok(e),
        ArgVal::IdentExpr {
            expr: Some(e), ..
        } => Ok(e),
        ArgVal::IdentExpr { raw, expr: None, .. } => Err(ShaderParseError::new(
            line,
            col,
            format!("unknown variable '{raw}'"),
        )),
        ArgVal::Color(_) => Err(ShaderParseError::new(
            line,
            col,
            "expected scalar expression, got RGB color tuple",
        )),
        ArgVal::Str(s) => Err(ShaderParseError::new(
            line,
            col,
            format!("expected scalar expression, got string \"{s}\""),
        )),
    }
}

fn arg_into_const_f32(val: ArgVal, line: usize, col: usize) -> Result<f32, ShaderParseError> {
    let e = arg_into_expr(val, line, col)?;
    e.eval_const().ok_or_else(|| {
        ShaderParseError::new(line, col, "expected constant numeric expression")
    })
}

fn arg_into_color(val: ArgVal, line: usize, col: usize) -> Result<ColorExpr, ShaderParseError> {
    match val {
        ArgVal::Color(c) => Ok(c),
        ArgVal::Str(s) => {
            let rgb = parse_color_rgb(&s)
                .map_err(|e| ShaderParseError::new(line, col, e.to_string()))?;
            Ok(ColorExpr::from_rgb(rgb))
        }
        ArgVal::IdentExpr {
            color: Some(c), ..
        } => Ok(c),
        ArgVal::IdentExpr { raw, .. } => Err(ShaderParseError::new(
            line,
            col,
            format!("expected color (r,g,b) or \"#rrggbb\", got identifier '{raw}'"),
        )),
        ArgVal::Expr(_) => Err(ShaderParseError::new(
            line,
            col,
            "expected color (r,g,b) or \"#rrggbb\", got scalar expression",
        )),
    }
}

fn arg_into_ident_or_str(val: ArgVal, line: usize, col: usize) -> Result<String, ShaderParseError> {
    match val {
        ArgVal::Str(s) => Ok(s),
        ArgVal::IdentExpr { raw, .. } => Ok(raw),
        _ => Err(ShaderParseError::new(
            line,
            col,
            "expected string or identifier",
        )),
    }
}

fn arg_into_axis(val: ArgVal, line: usize, col: usize) -> Result<Axis, ShaderParseError> {
    let raw = arg_into_ident_or_str(val, line, col)?;
    match raw.to_ascii_lowercase().as_str() {
        "x" => Ok(Axis::X),
        "y" => Ok(Axis::Y),
        "z" => Ok(Axis::Z),
        "bx" => Ok(Axis::Bx),
        "by" => Ok(Axis::By),
        "bz" => Ok(Axis::Bz),
        other => Err(ShaderParseError::new(
            line,
            col,
            format!("invalid stripe axis '{other}' (expected x, y, z, bx, by, bz)"),
        )),
    }
}
