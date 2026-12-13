//! The arms: both as one mesh melted into a shoulder lump (`arms_field`, with the sitting shoulder as a second shape),
//! meshed with both targets' shapes so each has its vertices, then moved onto the basis (round mittens, tight shoulder) and
//! shaded (`build_arms`, `onto_mittens`, `onto_tight_shoulder`, `set_mitten_basis`), and the two hand targets.
use super::body::{cube_uv, f32v, shade_colour, MIRROR};
use super::{num, nums, R};
use crate::sdf::{
    armless_field, body_distance, crease_shade, gradient, left_arm, par_eval, sd_round_cone, smax,
    smin, snap_to_field, surface_nets, Hands, Shape,
};
use crate::tex::smoothstep;
use glam::DVec3;
use serde_json::Value;

pub struct HandTarget {
    pub tip: f64,
    pub across: f64,
    pub depth: f64,
    pub lift: f64,
    pub ramp: (f64, f64),
}

pub struct ArmsCfg {
    pub shoulder_lump: f64,
    pub lump_inset: f64,
    pub lump_round: f64,
    pub top_blend: f64,
    pub top_lump: f64,
    pub top_inset: f64,
    pub top_round: f64,
    pub top_span: (f64, f64),
    pub bounds: [(f64, f64); 3],
    pub step: f64,
    pub lifting_crease: f64,
    pub shade_fade: (f64, f64),
    pub finger_hands: Hands,
    pub pull_rounds: usize,
    pub lump_softness: f64,
    pub member_softness: f64,
    pub wave: HandTarget,
    pub clap: HandTarget,
    pub wrist_at: f64,
    pub palm_at: f64,
}

fn pair(v: &Value, k: &str) -> R<(f64, f64)> {
    let a = crate::fit::need(nums(v, k)?, 2, "a")?;
    Ok((a[0], a[1]))
}

fn hand_target(v: &Value) -> R<HandTarget> {
    Ok(HandTarget {
        tip: num(v, "tip")?,
        across: num(v, "across")?,
        depth: num(v, "depth")?,
        lift: num(v, "lift")?,
        ramp: pair(v, "ramp")?,
    })
}

impl ArmsCfg {
    pub fn from_json(v: &Value) -> R<ArmsCfg> {
        let b = v["bounds"]
            .as_array()
            .filter(|b| b.len() >= 3)
            .ok_or("arms.bounds: want 3 [lo, hi] pairs")?;
        let r = |i: usize| -> R<(f64, f64)> {
            let a = b[i]
                .as_array()
                .filter(|a| a.len() >= 2)
                .ok_or("arms.bounds")?;
            Ok((
                a[0].as_f64().ok_or("arms.bounds")?,
                a[1].as_f64().ok_or("arms.bounds")?,
            ))
        };
        Ok(ArmsCfg {
            shoulder_lump: num(v, "shoulder_lump")?,
            lump_inset: num(v, "lump_inset")?,
            lump_round: num(v, "lump_round")?,
            top_blend: num(v, "top_blend")?,
            top_lump: num(v, "top_lump")?,
            top_inset: num(v, "top_inset")?,
            top_round: num(v, "top_round")?,
            top_span: pair(v, "top_span")?,
            bounds: [r(0)?, r(1)?, r(2)?],
            step: num(v, "step")?,
            lifting_crease: num(v, "lifting_crease")?,
            shade_fade: pair(v, "shade_fade")?,
            finger_hands: match v["finger_hands"].as_str() {
                Some("mitten") => Hands::Mitten,
                Some("soft") => Hands::Soft,
                Some("fingers") => Hands::Fingers,
                _ if v["finger_hands"].is_null() => Hands::Fingers,
                _ => return Err("arms.finger_hands is not mitten, soft or fingers".into()),
            },
            pull_rounds: crate::fit::size(num(v, "pull_rounds")?, "pull_rounds")?,
            lump_softness: num(v, "lump_softness")?,
            member_softness: num(v, "member_softness")?,
            wave: hand_target(&v["hand_targets"]["wave"])?,
            clap: hand_target(&v["hand_targets"]["clap"])?,
            wrist_at: num(v, "wrist_at")?,
            palm_at: num(v, "palm_at")?,
        })
    }
}

/// The arms' field at one hand shape and one shoulder (`sit`: the sitting shoulder, the `sit_shoulder` target).
pub struct ArmsField<'a> {
    pub shape: Shape,
    pub cfg: &'a ArmsCfg,
    pub sit: bool,
}

impl<'a> ArmsField<'a> {
    pub fn new(shape: &Shape, hands: Hands, cfg: &'a ArmsCfg, sit: bool) -> Self {
        ArmsField {
            shape: shape.with_hands(hands),
            cfg,
            sit,
        }
    }

    /// The sitting shoulder's share: 0 below the shoulder joint, 1 above it; 0 on the basis.
    fn top(&self, z: f64) -> f64 {
        if self.sit {
            smoothstep(
                z - self.shape.arm[0].0.z,
                self.cfg.top_span.0,
                self.cfg.top_span.1,
            )
        } else {
            0.0
        }
    }

    /// The arm tube and mitten's lump of body at the shoulder.
    pub fn design_lump(&self, p: &[DVec3]) -> Vec<f64> {
        let (c, s) = (self.cfg, &self.shape);
        let shoulder = s.arm[0].0;
        let body = body_distance(s, p, 1e-4);
        p.iter()
            .zip(&body)
            .map(|(&p, &b)| {
                let t = self.top(p.z);
                smax(
                    b + c.lump_inset + c.top_inset * t,
                    (p - shoulder).length() - c.shoulder_lump - c.top_lump * t,
                    c.lump_round + c.top_round * t,
                )
            })
            .collect()
    }

    fn left_piece(&self, p: &[DVec3]) -> Vec<f64> {
        let arm = left_arm(&self.shape, p);
        let lump = self.design_lump(p);
        let k = self.shape.pose.arm_blend;
        (0..p.len())
            .map(|i| {
                let t = self.top(p[i].z);
                smin(arm[i], lump[i], k * (1.0 - t) + self.cfg.top_blend * t)
            })
            .collect()
    }

    pub fn eval(&self, p: &[DVec3]) -> Vec<f64> {
        let m: Vec<DVec3> = p.iter().map(|&p| p * MIRROR).collect();
        let (a, b) = (self.left_piece(p), self.left_piece(&m));
        a.iter()
            .zip(&b)
            .map(|(&a, &b)| if b < a { b } else { a })
            .collect()
    }
}

/// Unique edges of a quad mesh.
pub fn quad_edges(q: &[[u32; 4]]) -> Vec<(usize, usize)> {
    let mut e: Vec<(usize, usize)> = q
        .iter()
        .flat_map(|q| (0..4).map(move |k| (q[k] as usize, q[(k + 1) % 4] as usize)))
        .map(|(a, b)| (a.min(b), a.max(b)))
        .collect();
    e.sort_unstable();
    e.dedup();
    e
}

/// Unique edges of triangles.
pub fn tri_edges(t: &[[usize; 3]]) -> Vec<(usize, usize)> {
    let mut e: Vec<(usize, usize)> = t
        .iter()
        .flat_map(|t| (0..3).map(move |k| (t[k], t[(k + 1) % 3])))
        .map(|(a, b)| (a.min(b), a.max(b)))
        .collect();
    e.sort_unstable();
    e.dedup();
    e
}

/// Average of each vertex's edge neighbours.
pub fn edge_mean(values: &[DVec3], edges: &[(usize, usize)]) -> Vec<DVec3> {
    let mut total = vec![DVec3::ZERO; values.len()];
    let mut degree = vec![0.0; values.len()];
    for &(a, b) in edges {
        total[a] += values[b];
        total[b] += values[a];
        degree[a] += 1.0;
        degree[b] += 1.0;
    }
    total
        .iter()
        .zip(&degree)
        .map(|(t, d)| *t / f64::max(*d, 1.0))
        .collect()
}

/// `pulled_onto_field`: the `moving` vertices and two rings round them pulled onto the field's surface, the spacing evened out
/// between pulls.
pub fn pulled_onto_field(
    f: &ArmsField,
    verts: &[DVec3],
    edges: &[(usize, usize)],
    moving: Vec<bool>,
) -> Vec<DVec3> {
    let mut moving = moving;
    for _ in 0..2 {
        let mut grow = moving.clone();
        for &(a, b) in edges {
            if moving[b] {
                grow[a] = true;
            }
            if moving[a] {
                grow[b] = true;
            }
        }
        moving = grow;
    }
    let idx: Vec<usize> = (0..verts.len()).filter(|&i| moving[i]).collect();
    let field = |p: &[DVec3]| f.eval(p);
    let mut q = verts.to_vec();
    let rounds = f.cfg.pull_rounds;
    for r in 0..rounds {
        for _ in 0..4 {
            let pts: Vec<DVec3> = idx.iter().map(|&i| q[i]).collect();
            let g = gradient(&field, &pts, 5e-4);
            let d = par_eval(&field, &pts);
            for (k, &i) in idx.iter().enumerate() {
                q[i] -= g[k] * (d[k] / f64::max(g[k].dot(g[k]), 1e-12));
            }
        }
        if r + 1 < rounds {
            let m = edge_mean(&q, edges);
            for &i in &idx {
                let d = (m[i] - q[i]) * 0.5;
                q[i] += d;
            }
        }
    }
    q
}

/// The fingered arms' vertices moved onto the round mittens, where the two fields differ.
pub fn onto_mittens(
    shape: &Shape,
    cfg: &ArmsCfg,
    verts: &[DVec3],
    edges: &[(usize, usize)],
    sit: bool,
) -> Vec<DVec3> {
    let fingered = par_eval(
        &|p| ArmsField::new(shape, cfg.finger_hands, cfg, sit).eval(p),
        verts,
    );
    let mitten = ArmsField::new(shape, Hands::Mitten, cfg, sit);
    let a = par_eval(&|p| mitten.eval(p), verts);
    let moving = a
        .iter()
        .zip(&fingered)
        .map(|(a, b)| (a - b).abs() > 1e-6)
        .collect();
    pulled_onto_field(&mitten, verts, edges, moving)
}

/// The round-mitten arms with the sitting shoulder moved onto the basis (tight) shoulder.
pub fn onto_tight_shoulder(
    shape: &Shape,
    cfg: &ArmsCfg,
    verts: &[DVec3],
    edges: &[(usize, usize)],
) -> Vec<DVec3> {
    let wide = par_eval(
        &|p| ArmsField::new(shape, Hands::Mitten, cfg, true).eval(p),
        verts,
    );
    let tight = ArmsField::new(shape, Hands::Mitten, cfg, false);
    let a = par_eval(&|p| tight.eval(p), verts);
    let moving = a
        .iter()
        .zip(&wide)
        .map(|(a, b)| (a - b).abs() > 1e-6)
        .collect();
    pulled_onto_field(&tight, verts, edges, moving)
}

/// The arms as meshed (both targets' shapes in design units, double precision) with the basis' crease shade and UVs.
pub struct ArmsMesh {
    pub meshed: Vec<DVec3>,
    /// The same vertices moved onto the basis (round mittens, tight shoulder), design units.
    pub basis: Vec<DVec3>,
    pub quads: Vec<[u32; 4]>,
    /// Shade colour per vertex (linear, as a byte colour keeps it), worked out on the basis.
    pub colour: Vec<[f64; 3]>,
    /// UV per quad corner.
    pub uv: Vec<[[f64; 2]; 4]>,
}

/// `build_arms`, in design units. `body_armless` is the armless field the arms shade against.
pub fn build(shape: &Shape, cfg: &ArmsCfg, tint: &[f64; 3], felt_tile: f64) -> ArmsMesh {
    let both = ArmsField::new(shape, cfg.finger_hands, cfg, true);
    let f = |p: &[DVec3]| both.eval(p);
    let (v, quads) = surface_nets(&f, cfg.bounds, cfg.step);
    let meshed = snap_to_field(&v, &quads, &f, 3);
    let edges = quad_edges(&quads);
    let seated = onto_mittens(shape, cfg, &meshed, &edges, true);
    let basis = onto_tight_shoulder(shape, cfg, &seated, &edges);
    // crease shading: next to the body the arm darkens where it presses in; buried in the belly it only shades itself
    let tight = ArmsField::new(shape, Hands::Mitten, cfg, false);
    let own_f = |p: &[DVec3]| tight.eval(p);
    let full_f = |p: &[DVec3]| -> Vec<f64> {
        let a = tight.eval(p);
        let b = armless_field(shape, p);
        a.iter()
            .zip(&b)
            .map(|(a, b)| if b < a { *b } else { *a })
            .collect()
    };
    let full = crease_shade(shape, &full_f, &basis, &quads);
    let own = crease_shade(shape, &own_f, &basis, &quads);
    let armless = armless_field(shape, &basis);
    // both arms as the image-left one
    let q: Vec<DVec3> = basis
        .iter()
        .map(|p| DVec3::new(-p.x.abs(), p.y, p.z))
        .collect();
    let (a, b) = (shape.arm[0], shape.arm[1]);
    let left = left_arm(shape, &q);
    let lump = tight.design_lump(&q);
    let shade: Vec<f64> = (0..basis.len())
        .map(|i| {
            let outside = smoothstep(armless[i], -0.004, 0.012);
            let upper = smoothstep(sd_round_cone(q[i], a.0, b.0, a.1, b.1) - left[i], 0.03, 0.0);
            let away = smoothstep((q[i] - a.0).length(), cfg.shade_fade.0, cfg.shade_fade.1);
            let keep = cfg.lifting_crease
                + (1.0 - cfg.lifting_crease)
                    * upper.max(smoothstep(left[i] - lump[i], -0.01, 0.01));
            let outside = outside * keep * (1.0 - away * upper);
            own[i] + (full[i] - own[i]) * outside
        })
        .collect();
    // UVs: the box projection of the basis positions, the axis chosen by the meshed polygon's normal (single precision)
    let m32: Vec<DVec3> = meshed.iter().map(|&p| f32v(p)).collect();
    let uv = quads
        .iter()
        .map(|q| {
            let n = crate::mesh::face_normal(&m32, &q.map(|i| i as usize));
            q.map(|i| cube_uv(n, basis[i as usize], felt_tile))
        })
        .collect();
    ArmsMesh {
        meshed,
        basis,
        quads,
        colour: shade_colour(&shade, tint),
        uv,
    }
}

/// `set_mitten_basis` after the decimation: `fingered` (model units, as meshed) is moved onto the round mittens and then the
/// tight shoulder, both in design units. Returns (basis, `fingers` target, `sit_shoulder` target), model units.
pub fn mitten_basis(
    shape: &Shape,
    cfg: &ArmsCfg,
    fingered: &[DVec3],
    edges: &[(usize, usize)],
    to_design: &dyn Fn(DVec3) -> DVec3,
    to_model: &dyn Fn(DVec3) -> DVec3,
) -> (Vec<DVec3>, Vec<DVec3>, Vec<DVec3>) {
    let d: Vec<DVec3> = fingered.iter().map(|&p| to_design(p)).collect();
    let seated: Vec<DVec3> = onto_mittens(shape, cfg, &d, edges, true)
        .into_iter()
        .map(to_model)
        .collect();
    let d: Vec<DVec3> = seated.iter().map(|&p| to_design(p)).collect();
    let base: Vec<DVec3> = onto_tight_shoulder(shape, cfg, &d, edges)
        .into_iter()
        .map(|p| f32v(to_model(p)))
        .collect();
    let fingers = (0..base.len())
        .map(|i| base[i] + (fingered[i] - seated[i]))
        .collect();
    (base, fingers, seated)
}

/// `wave_hand_points`: the greeting hand's longer paddle palm; `p` are design points, `share` the hand's weight.
pub fn wave_points(shape: &Shape, t: &HandTarget, p: &[DVec3], share: &[f64]) -> Vec<DVec3> {
    let centre = shape.hand.0;
    let tip = shape.pose.finger_tip;
    let across = DVec3::X;
    let depth = tip.cross(across);
    (0..p.len())
        .map(|i| {
            let delta = p[i] - centre;
            let k = smoothstep(share[i], t.ramp.0, t.ramp.1) * if p[i].x < 0.0 { 1.0 } else { 0.0 };
            let mv = tip * (t.tip * delta.dot(tip))
                - across * (t.across * delta.dot(across))
                - depth * (t.depth * delta.dot(depth))
                + tip * t.lift;
            p[i] + mv * k
        })
        .collect()
}

/// `clap_hand_points`: both soft open palms.
pub fn clap_points(shape: &Shape, t: &HandTarget, p: &[DVec3], share: &[f64]) -> Vec<DVec3> {
    let centre = shape.hand.0;
    let tip = shape.pose.finger_tip;
    let across = DVec3::X;
    let depth = tip.cross(across);
    (0..p.len())
        .map(|i| {
            let right = p[i].x >= 0.0;
            let q = if right {
                DVec3::new(-p[i].x, p[i].y, p[i].z)
            } else {
                p[i]
            };
            let delta = q - centre;
            let mut mv = tip * (t.tip * delta.dot(tip))
                - across * (t.across * delta.dot(across))
                - depth * (t.depth * delta.dot(depth))
                + tip * t.lift;
            if right {
                mv.x = -mv.x;
            }
            p[i] + mv * smoothstep(share[i], t.ramp.0, t.ramp.1)
        })
        .collect()
}
