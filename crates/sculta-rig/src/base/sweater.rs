//! The striped tee and its sleeves: every piece (shirt, collar, hem band, two sleeves, two cuffs) is its own cloth volume, a
//! distance field meshed like the body, standing off the body and the arms; faces buried in the body, an arm or another piece
//! are dropped. Contact shadows (ambient occlusion from the body, the arms and every cloth piece) go to COLOR_0; UV0 is the
//! knit's (round the trunk or the arm, up it or along it), UV1 the stripes' (a band column for the ribbed pieces). Material
//! slot 0 is the stripes with the grain, slot 1 the ribbed bands; each slot collapses to its own ratio (meshopt). Skin weights
//! are carried from the body and arm surfaces under them; the `slim` and `chubby` targets snap the cloth onto the new shape.
use super::arms::{ArmsCfg, ArmsField};
use super::body::{f32v, shade_colour, BodyCfg};
use super::scene::Part;
use super::weights::{self, Frame, WeightsCfg};
use super::{decimate_with, hausdorff, num, nums, R};
use crate::mesh::{triangulate, triangulate_short};
use crate::sdf::Part as SkinPart;
use crate::sdf::{
    along_path, armless_field, body_distance, field, gradient, neighbour_mean, par_eval, smax,
    snap_to_field, surface_nets, tube, weight_snap, Field, Hands, Limb, Shape,
};
use crate::tex::{fmod, hex_linear, normal_image, png_rgb, smoothstep};
use glam::DVec3;
use serde_json::{json, Value};
use std::f64::consts::PI;

const MIRROR: DVec3 = DVec3::new(-1.0, 1.0, 1.0);

/// The sweater table of the pose (design units).
struct Spec {
    thick: f64,
    straight: f64,
    bulge: f64,
    bulge_at: f64,
    bulge_spread: f64,
    hem: f64,
    hem_band: f64,
    hem_out: f64,
    neck: (f64, f64, (f64, f64)),
    collar: (f64, f64),
    sleeve: [f64; 3],
    sleeve_drop: Option<f64>,
    sleeve_start: f64,
    sleeve_len: Option<f64>,
    sleeve_elbow: Option<f64>,
    cuff: (f64, f64),
    cream: f64,
    sleeve_cream: f64,
}

impl Spec {
    fn from_json(v: &Value, sleeve_cream: f64) -> R<Spec> {
        let pair = |k: &str| -> R<(f64, f64)> {
            let a = crate::fit::need(nums(v, k)?, 2, "a")?;
            Ok((a[0], a[1]))
        };
        // absent or null: not set; anything else must be a number
        let opt = |k: &str| -> R<Option<f64>> {
            match v.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(x) => x
                    .as_f64()
                    .map(Some)
                    .ok_or_else(|| format!("spec.{k} is not a number")),
            }
        };
        let neck = &v["neck"];
        let (turn0, turn1) = (
            neck[2][0].as_f64().ok_or("spec.neck turn")?,
            neck[2][1].as_f64().ok_or("spec.neck turn")?,
        );
        let s = crate::fit::need(nums(v, "sleeve")?, 3, "sleeve")?;
        Ok(Spec {
            thick: num(v, "thick")?,
            straight: num(v, "straight")?,
            bulge: num(v, "bulge")?,
            bulge_at: num(v, "bulge_at")?,
            bulge_spread: num(v, "bulge_spread")?,
            hem: num(v, "hem")?,
            hem_band: num(v, "hem_band")?,
            hem_out: num(v, "hem_out")?,
            neck: (
                neck[0].as_f64().ok_or("spec.neck")?,
                neck[1].as_f64().ok_or("spec.neck")?,
                (turn0, turn1),
            ),
            collar: pair("collar")?,
            sleeve: [s[0], s[1], s[2]],
            sleeve_drop: opt("sleeve_drop")?,
            sleeve_start: opt("sleeve_start")?.unwrap_or(0.0),
            sleeve_len: opt("sleeve_len")?,
            sleeve_elbow: opt("sleeve_elbow")?,
            cuff: pair("cuff")?,
            cream: num(v, "cream")?,
            sleeve_cream,
        })
    }
}

pub struct Knit {
    tile: f64,
    px: usize,
    grain: Vec<f64>,
    grain_height: f64,
    grain_strength: f64,
    ribs: f64,
    rib_height: f64,
    rib_strength: f64,
}

pub struct Cfg {
    spec: Spec,
    step: f64,
    round: f64,
    roll: f64,
    hidden: f64,
    ao: (Vec<f64>, f64, usize),
    shoulder_shade: f64,
    stripe: f64,
    colours: [String; 2],
    exposure: f64,
    stripe_px: usize,
    knit: Knit,
    roughness: f64,
    specular: f64,
    mat_names: [String; 2],
    image_names: [String; 3],
    ratios: [Vec<f64>; 2],
    names: [String; 2],
    seat: String,
    sleeve_bones: Vec<String>,
}

fn strings<const N: usize>(v: &Value, what: &str) -> R<[String; N]> {
    let a = super::strs(v, &format!("sweater.{what}"))?;
    a.try_into()
        .map_err(|_| format!("sweater.{what}: {N} names"))
}

impl Cfg {
    pub fn from_json(v: &Value) -> R<Cfg> {
        let k = &v["knit"];
        let ao = &v["ao"];
        let ratio = |name: &str| -> R<Vec<f64>> {
            let r = &v["decimate"][name];
            match r {
                Value::Array(_) => nums(&v["decimate"], name),
                _ => Ok(vec![r.as_f64().ok_or("sweater.decimate")?]),
            }
        };
        let names = &v["names"];
        let nm = |k: &str| -> R<String> {
            names[k]
                .as_str()
                .map(String::from)
                .ok_or_else(|| format!("sweater.names.{k}"))
        };
        let imgs = &v["images"];
        let img = |k: &str| -> R<String> {
            imgs[k]
                .as_str()
                .map(String::from)
                .ok_or_else(|| format!("sweater.images.{k}"))
        };
        let stripe_px = crate::fit::size(num(v, "stripe_px")?, "stripe_px")?;
        if stripe_px == 0 {
            return Err("sweater.stripe_px: needs at least 1".into());
        }
        crate::tex::pixels(4, stripe_px, "sweater.stripe_px")?;
        let knit_px = crate::fit::size(num(k, "px")?, "px")?;
        crate::tex::pixels(knit_px, knit_px, "sweater.knit.px")?;
        Ok(Cfg {
            spec: Spec::from_json(&v["spec"], num(v, "sleeve_cream")?)?,
            step: num(v, "step")?,
            round: num(v, "round")?,
            roll: num(v, "roll")?,
            hidden: num(v, "hidden")?,
            ao: (
                nums(ao, "steps")?,
                num(ao, "strength")?,
                crate::fit::size(num(ao, "blur")?, "blur")?,
            ),
            shoulder_shade: num(v, "shoulder_shade")?,
            stripe: num(v, "stripe")?,
            colours: strings::<2>(&v["colours"], "colours")?,
            exposure: num(v, "exposure")?,
            stripe_px,
            knit: Knit {
                tile: num(k, "tile")?,
                px: knit_px,
                grain: nums(k, "grain")?,
                grain_height: num(k, "grain_height")?,
                grain_strength: num(k, "grain_strength")?,
                ribs: num(k, "ribs")?,
                rib_height: num(k, "rib_height")?,
                rib_strength: num(k, "rib_strength")?,
            },
            roughness: num(&v["material"], "roughness")?,
            specular: num(&v["material"], "specular")?,
            mat_names: strings::<2>(&v["material"]["names"], "material.names")?,
            image_names: [img("grain")?, img("stripes")?, img("rib")?],
            ratios: [ratio(&nm("tee")?)?, ratio(&nm("sleeves")?)?],
            names: [nm("tee")?, nm("sleeves")?],
            seat: nm("seat")?,
            sleeve_bones: super::strs(&v["names"]["sleeve_bones"], "sweater.names.sleeve_bones")?,
        })
    }
}

/// The cloth fields of one pose (design units), as the reference's module functions.
pub struct Fields<'a> {
    c: &'a Cfg,
    shape: &'a Shape,
    arms: ArmsField<'a>,
    axis: [f64; 2],
    line: Vec<DVec3>,
    radii: Vec<f64>,
    lump_round: f64,
}

fn rolled(n: f64, h: f64, half_n: f64, half_h: f64, roll: f64) -> f64 {
    let (qn, qh) = (n.abs() - (half_n - roll), h.abs() - (half_h - roll));
    let outside = (qn.max(0.0).powi(2) + qh.max(0.0).powi(2)).sqrt();
    outside + qn.max(qh).min(0.0) - roll
}

fn left_side(p: DVec3) -> DVec3 {
    DVec3::new(-p.x.abs(), p.y, p.z)
}

impl<'a> Fields<'a> {
    pub fn new(c: &'a Cfg, shape: &'a Shape, arms_cfg: &'a ArmsCfg, axis: [f64; 2]) -> Fields<'a> {
        Fields {
            c,
            shape,
            arms: ArmsField::new(shape, Hands::Mitten, arms_cfg, false),
            axis,
            line: shape.arm.iter().map(|a| a.0).collect(),
            radii: shape.arm.iter().map(|a| a.1).collect(),
            lump_round: arms_cfg.lump_round,
        }
    }

    fn body(&self, p: &[DVec3]) -> Vec<f64> {
        body_distance(self.shape, p, 1e-4)
    }

    fn armless(&self, p: &[DVec3]) -> Vec<f64> {
        armless_field(self.shape, p)
    }

    /// Design z of the neckline at each point's place round the body.
    fn neck_height(&self, p: DVec3) -> f64 {
        let (front, side, turn) = self.c.spec.neck;
        let axis = self.axis[0] + self.axis[1] * p.z;
        let around = p.x.abs().atan2(axis - p.y).to_degrees();
        front + (side - front) * smoothstep(around, turn.0, turn.1)
    }

    fn boxy_body(&self, p: &[DVec3]) -> Vec<f64> {
        let s = &self.c.spec;
        let q: Vec<DVec3> = p
            .iter()
            .map(|p| DVec3::new(p.x, p.y, p.z.max(s.straight)))
            .collect();
        let d = self.body(&q);
        p.iter()
            .zip(&d)
            .map(|(p, d)| d - s.bulge * (-((p.z - s.bulge_at) / s.bulge_spread).powi(2)).exp())
            .collect()
    }

    fn shirt_top(&self, p: DVec3) -> f64 {
        self.neck_height(p) - 0.5 * self.c.spec.collar.0
    }

    pub fn shirt(&self, p: &[DVec3]) -> Vec<f64> {
        let (s, k) = (&self.c.spec, self.c.round);
        let b = self.boxy_body(p);
        p.iter()
            .zip(&b)
            .map(|(p, b)| {
                let d = smax(b - s.thick, s.hem + 0.5 * s.hem_band - p.z, k);
                smax(d, p.z - self.shirt_top(*p), k)
            })
            .collect()
    }

    pub fn collar(&self, p: &[DVec3]) -> Vec<f64> {
        let (s, roll) = (&self.c.spec, self.c.roll);
        let (height, out) = s.collar;
        let half_n = out.max(0.02);
        let b = self.body(p);
        p.iter()
            .zip(&b)
            .map(|(p, b)| {
                rolled(
                    b - out + half_n,
                    p.z - (self.neck_height(*p) - 0.5 * height),
                    half_n,
                    0.5 * height,
                    roll,
                )
            })
            .collect()
    }

    pub fn hem(&self, p: &[DVec3]) -> Vec<f64> {
        let (s, roll) = (&self.c.spec, self.c.roll);
        let outer = s.thick + s.hem_out;
        let half_n = 0.03;
        let b = self.boxy_body(p);
        p.iter()
            .zip(&b)
            .map(|(p, b)| {
                rolled(
                    b - outer + half_n,
                    p.z - (s.hem + 0.5 * s.hem_band),
                    half_n,
                    0.5 * s.hem_band,
                    roll,
                )
            })
            .collect()
    }

    /// The sleeve's end (`sleeve_len` along the path from the shoulder), the path's direction and the radius there.
    fn sleeve_frame(&self) -> (DVec3, DVec3, f64) {
        let (line, radii, s) = (&self.line, &self.radii, &self.c.spec);
        let lengths: Vec<f64> = line.windows(2).map(|w| (w[1] - w[0]).length()).collect();
        let extra = s.sleeve;
        if let Some(elbow) = s.sleeve_elbow {
            let u1 = (line[1] - line[0]) / lengths[0];
            let u2 = (line[2] - line[1]) / lengths[1];
            let axis = (u1 + u2) / (u1 + u2).length();
            return (line[1] + axis * elbow, axis, radii[1] + extra[1]);
        }
        let at = s.sleeve_len.unwrap_or(0.0);
        let mut cum = vec![0.0];
        for l in &lengths {
            cum.push(cum.last().expect("starts with 0") + l);
        }
        // np.searchsorted(cumsum(lengths), at) (left), clamped to the last segment
        let i = cum[1..]
            .iter()
            .position(|&c| c >= at)
            .unwrap_or(lengths.len())
            .min(lengths.len() - 1);
        let t = ((at - cum[i]) / lengths[i]).clamp(0.0, 1.0);
        let axis = (line[i + 1] - line[i]) / lengths[i];
        let (r0, r1) = (radii[i] + extra[i], radii[i + 1] + extra[i + 1]);
        (
            line[i] + (line[i + 1] - line[i]) * t,
            axis,
            r0 + t * (r1 - r0),
        )
    }

    /// Distance along the arm's path from the shoulder, for the sleeves' stripes.
    fn along_arm(&self, p: &[DVec3]) -> Vec<f64> {
        let q: Vec<DVec3> = p.iter().map(|&p| left_side(p)).collect();
        let (seg, t) = along_path(&q, &self.line);
        let lengths: Vec<f64> = self
            .line
            .windows(2)
            .map(|w| (w[1] - w[0]).length())
            .collect();
        let mut cum = vec![0.0];
        for l in &lengths {
            cum.push(cum.last().expect("starts with 0") + l);
        }
        (0..p.len())
            .map(|i| cum[seg[i]] + t[i] * lengths[seg[i]])
            .collect()
    }

    pub fn sleeve(&self, p: &[DVec3]) -> Vec<f64> {
        let (s, k) = (&self.c.spec, self.c.round);
        let q: Vec<DVec3> = p.iter().map(|&p| left_side(p)).collect();
        let line = &self.line;
        let first = (line[1] - line[0]) / (line[1] - line[0]).length();
        let mut path = line.clone();
        let mut widths: Vec<f64> = self
            .radii
            .iter()
            .zip(&s.sleeve)
            .map(|(r, e)| r + e)
            .collect();
        path[0] = line[0] + first * s.sleeve_start;
        widths[0] += (widths[1] - widths[0]) * s.sleeve_start / (line[1] - line[0]).length();
        let limb: Limb = path.into_iter().zip(widths).collect();
        let d = tube(&q, &limb);
        let (end, axis, _) = self.sleeve_frame();
        let mut d: Vec<f64> = q
            .iter()
            .zip(&d)
            .map(|(q, d)| smax(*d, (*q - end).dot(axis), k))
            .collect();
        let Some(drop) = s.sleeve_drop else {
            return d;
        };
        let along = self.along_arm(&q);
        let side = s.neck.1 - 0.5 * s.collar.0;
        let half = 0.5 * (line[1] - line[0]).length();
        for i in 0..q.len() {
            d[i] = smax(d[i], (line[0] - q[i]).dot(first), k);
            let top = side - drop + 3.0 * (along[i] - half).max(0.0);
            d[i] = smax(d[i], q[i].z - top, 0.04);
        }
        d
    }

    pub fn cuff(&self, p: &[DVec3]) -> Vec<f64> {
        let (s, roll) = (&self.c.spec, self.c.roll);
        let (width, out) = s.cuff;
        let (end, axis, radius) = self.sleeve_frame();
        let half_n = 0.5 * (out + 0.03);
        p.iter()
            .map(|&p| {
                let q = left_side(p) - end;
                let along = q.dot(axis);
                let radial = (q - axis * along).length();
                rolled(
                    radial - (radius + out - half_n),
                    along + 0.5 * width - 0.004,
                    half_n,
                    0.5 * width,
                    roll,
                )
            })
            .collect()
    }

    /// `near_shoulders(field, radius)`: `f` cut to `radius` round either shoulder joint.
    fn near_shoulders(&self, f: &[f64], p: &[DVec3], radius: f64) -> Vec<f64> {
        let shoulder = self.line[0];
        p.iter()
            .zip(f)
            .map(|(p, f)| {
                let near = (*p - shoulder)
                    .length()
                    .min((*p * MIRROR - shoulder).length());
                smax(*f, near - radius, self.lump_round)
            })
            .collect()
    }

    fn knit_uv(&self, v: &[DVec3], round_arm: bool) -> (Vec<[f64; 2]>, f64) {
        let tile = self.c.knit.tile;
        if !round_arm {
            let period = (2.0 * PI * 0.45 / tile).round_ties_even().max(1.0);
            let uv = v
                .iter()
                .map(|p| {
                    let theta = p.x.atan2(-p.y);
                    [fmod(theta / (2.0 * PI), 1.0) * period, p.z / tile]
                })
                .collect();
            return (uv, period);
        }
        let q: Vec<DVec3> = v.iter().map(|&p| left_side(p)).collect();
        let (seg, par) = along_path(&q, &self.line);
        let along = self.along_arm(v);
        let mean_r = self.radii.iter().sum::<f64>() / self.radii.len() as f64;
        let max_s = self.c.spec.sleeve.iter().cloned().fold(f64::MIN, f64::max);
        let period = (2.0 * PI * (mean_r + max_s) / tile)
            .round_ties_even()
            .max(1.0);
        let uv = (0..q.len())
            .map(|i| {
                let (a, b) = (self.line[seg[i]], self.line[seg[i] + 1]);
                let axis = (b - a) / (b - a).length();
                let mut r = q[i] - (a + (b - a) * par[i]);
                r -= axis * r.dot(axis);
                let up = DVec3::Z - axis * axis.z;
                let up = up / up.length().max(1e-9);
                let side = axis.cross(up);
                let theta = r.dot(side).atan2(r.dot(up));
                [fmod(theta / (2.0 * PI), 1.0) * period, along[i] / tile]
            })
            .collect();
        (uv, period)
    }
}

/// One meshed cloth volume.
struct Cloth {
    v: Vec<DVec3>,
    q: Vec<[u32; 4]>,
    shade: Vec<f64>,
    /// The stripes' v of each vertex, or None for a ribbed band (the band column).
    stripe_v: Option<Vec<f64>>,
    round_arm: bool,
}

type Bounds = [(f64, f64); 3];

/// `cloth_piece`: a field meshed (design units), less the faces whose corners are all hidden by `hidden`.
fn cloth_piece(
    c: &Cfg,
    f: &Field,
    bounds: Bounds,
    hidden: &dyn Fn(&[DVec3]) -> Vec<f64>,
) -> (Vec<DVec3>, Vec<[u32; 4]>) {
    let (v, q) = surface_nets(f, bounds, c.step);
    let v = snap_to_field(&v, &q, f, 3);
    let hid = hidden(&v);
    let kept: Vec<[u32; 4]> = q
        .into_iter()
        .filter(|q| !q.iter().all(|&i| hid[i as usize] < -c.hidden))
        .collect();
    let mut used: Vec<usize> = kept.iter().flatten().map(|&i| i as usize).collect();
    used.sort_unstable();
    used.dedup();
    let mut remap = vec![u32::MAX; v.len()];
    for (n, &i) in used.iter().enumerate() {
        remap[i] = n as u32;
    }
    (
        used.iter().map(|&i| v[i]).collect(),
        kept.iter().map(|q| q.map(|i| remap[i as usize])).collect(),
    )
}

/// `cloth_shade`: ambient occlusion of the cloth from every surface round it.
fn cloth_shade(
    c: &Cfg,
    lift: f64,
    ground: f64,
    verts: &[DVec3],
    faces: &[[u32; 4]],
    own: &Field,
    scene: &Field,
) -> Vec<f64> {
    let normals: Vec<DVec3> = gradient(own, verts, 5e-4)
        .iter()
        .map(|g| *g / g.length().max(1e-9))
        .collect();
    let mut occ = vec![0.0; verts.len()];
    for (i, &step) in c.ao.0.iter().enumerate() {
        let q: Vec<DVec3> = verts
            .iter()
            .zip(&normals)
            .map(|(v, n)| *v + *n * step)
            .collect();
        let d = par_eval(scene, &q);
        let w = 0.5f64.powi(i as i32);
        for j in 0..q.len() {
            let d = d[j].min((q[j].z + lift) / ground);
            occ[j] += (step - d).max(0.0) / step * w;
        }
    }
    for _ in 0..c.ao.2 {
        let m = neighbour_mean(&occ, faces);
        for j in 0..occ.len() {
            occ[j] = 0.5 * (occ[j] + m[j]);
        }
    }
    occ.iter()
        .map(|o| (1.0 - c.ao.1 * o / 2.0).clamp(0.0, 1.0))
        .collect()
}

/// Everything the cloth needs of the rest of the build.
pub struct In<'a> {
    pub doc: &'a Value,
    pub shape: &'a Shape,
    pub frame: &'a Frame,
    pub arms: &'a ArmsCfg,
    pub body: &'a BodyCfg,
    pub weights: &'a WeightsCfg,
    /// The body's vertices (model units) and faces as they are written, and the soft weight table of its vertices.
    pub body_model: &'a [DVec3],
    pub body_faces: &'a [Vec<usize>],
    pub body_table: &'a [Vec<f64>],
    /// The arms on their basis, their faces and their full weight table (trunk + arm bones).
    pub arm_model: &'a [DVec3],
    pub arm_faces: &'a [Vec<usize>],
    pub arm_table: &'a [Vec<f64>],
    pub decimate: bool,
    pub first_material: usize,
    pub first_image: usize,
    /// The skin material the weight targets keep (unused here: cloth has its own).
    pub report: &'a mut Vec<String>,
}

pub struct Out {
    pub parts: Vec<Part>,
    pub materials: Vec<Value>,
    pub images: Vec<(String, Vec<u8>)>,
}

/// `knit_loops` for one face: a face across u's wrap gets its low corners moved up one period.
fn knit_corners(uv: &[[f64; 2]], period: f64) -> Vec<[f64; 2]> {
    let mut c = uv.to_vec();
    let (lo, hi) = c
        .iter()
        .fold((f64::MAX, f64::MIN), |(l, h), p| (l.min(p[0]), h.max(p[0])));
    if hi - lo > period / 2.0 {
        for p in c.iter_mut() {
            if p[0] < period / 2.0 {
                p[0] += period;
            }
        }
    }
    c
}

/// A slot's vertices after decimation, with their values.
struct Sampled {
    pos: Vec<DVec3>,
    knit: Vec<[f64; 2]>,
    period: Vec<f64>,
    stripe: Vec<[f64; 2]>,
    shade: Vec<f64>,
    normals: Vec<DVec3>,
}

/// A slot's values at its decimated vertices (`keep`, now at `at`): one that kept its place keeps its own, a moved one takes
/// them from the triangle under it on the full piece it came from (the pieces lie close together, so the search stays on
/// the vertex's own piece). The knit's u wraps around the piece, so a triangle's corners are unwrapped before they blend.
fn sample(
    sl: &Slot,
    m: &[DVec3],
    tris: &[[usize; 3]],
    normals: &[DVec3],
    keep: &[usize],
    at: Vec<DVec3>,
) -> Sampled {
    let mut s = Sampled {
        knit: keep.iter().map(|&k| sl.knit[k]).collect(),
        period: keep.iter().map(|&k| sl.period[k]).collect(),
        stripe: keep.iter().map(|&k| sl.stripe[k]).collect(),
        shade: keep.iter().map(|&k| sl.shade[k]).collect(),
        normals: keep.iter().map(|&k| normals[k]).collect(),
        pos: at,
    };
    for (p, &lo) in sl.starts.iter().enumerate() {
        let hi = sl.starts.get(p + 1).copied().unwrap_or(m.len());
        let own: Vec<[u32; 3]> = tris
            .iter()
            .filter(|t| (lo..hi).contains(&t[0]))
            .map(|t| t.map(|v| v as u32))
            .collect();
        let moved: Vec<usize> = (0..keep.len())
            .filter(|&j| (lo..hi).contains(&keep[j]) && s.pos[j] != m[keep[j]])
            .collect();
        let points: Vec<DVec3> = moved.iter().map(|&j| s.pos[j]).collect();
        for (&j, hit) in moved.iter().zip(weights::surface_hits(m, &own, &points)) {
            let Some((t, b)) = hit else { continue };
            let c = own[t].map(|v| v as usize);
            let period = s.period[j];
            let knit = knit_corners(&c.map(|v| sl.knit[v]), period);
            let mix = |f: &dyn Fn(usize) -> f64| (0..3).map(|q| b[q] * f(q)).sum::<f64>();
            s.knit[j] = [
                mix(&|q| knit[q][0]).rem_euclid(period),
                mix(&|q| knit[q][1]),
            ];
            s.stripe[j] = [mix(&|q| sl.stripe[c[q]][0]), mix(&|q| sl.stripe[c[q]][1])];
            s.shade[j] = mix(&|q| sl.shade[c[q]]);
            s.normals[j] = (0..3)
                .map(|q| normals[c[q]] * b[q])
                .sum::<DVec3>()
                .normalize();
        }
    }
    s
}

/// A slot's meshes joined: vertices with their per-vertex attributes, faces.
#[derive(Default)]
struct Slot {
    /// Where each piece's vertices start.
    starts: Vec<usize>,
    design: Vec<DVec3>,
    knit: Vec<[f64; 2]>,
    period: Vec<f64>,
    stripe: Vec<[f64; 2]>,
    shade: Vec<f64>,
    quads: Vec<Vec<usize>>,
}

struct Piece<'a> {
    name: &'a str,
    field: Box<Field<'a>>,
    bounds: Bounds,
    hidden: Box<Field<'a>>,
    ribbed: bool,
    round_arm: bool,
}

pub fn build(i: &mut In) -> R<Out> {
    let c = Cfg::from_json(&i.doc["sweater"])?;
    check(i, &c)?;
    let axis = i.shape.common.body_axis_y;
    let f = Fields::new(&c, i.shape, i.arms, axis);
    let (lift, ground) = (i.shape.pose.lift, i.shape.common.ao_ground);
    let s = &c.spec;
    let [(x0, x1), (y0, y1), _] = i.shape.pose.grid_bounds;
    let top = s.neck.1 + 0.06;
    let trunk_b: Bounds = [(x0, x1), (y0, y1), (s.hem - 0.03, top)];
    let armless: &Field = &|p| f.armless(p);
    let shirt: &Field = &|p| f.shirt(p);
    let collar: &Field = &|p| f.collar(p);
    let hem: &Field = &|p| f.hem(p);
    let sleeve: &Field = &|p| f.sleeve(p);
    let cuff: &Field = &|p| f.cuff(p);
    let arms: &Field = &|p| f.arms.eval(p);
    let min_of = |fs: &[&Field], p: &[DVec3]| -> Vec<f64> {
        let mut out = fs[0](p);
        for g in &fs[1..] {
            let v = g(p);
            for (o, v) in out.iter_mut().zip(&v) {
                *o = o.min(*v);
            }
        }
        out
    };

    // ---- the tee's pieces and the contact shadows' scene: the body without the arms, the pieces, and the arms and sleeves
    // within the shoulder lump
    let tee_scene: Box<Field> = Box::new(|p| {
        let mut v = min_of(&[armless, shirt, collar, hem], p);
        if c.shoulder_shade != 0.0 {
            let a = f.near_shoulders(&arms(p), p, c.shoulder_shade);
            let b = f.near_shoulders(&sleeve(p), p, c.shoulder_shade);
            for k in 0..v.len() {
                v[k] = v[k].min(a[k]).min(b[k]);
            }
        }
        v
    });
    let tee_pieces = vec![
        Piece {
            name: "shirt",
            field: Box::new(|p| shirt(p)),
            bounds: trunk_b,
            hidden: Box::new(|p| min_of(&[armless, collar, hem], p)),
            ribbed: false,
            round_arm: false,
        },
        Piece {
            name: "collar",
            field: Box::new(|p| collar(p)),
            bounds: [(x0, x1), (y0, y1), (s.neck.0 - s.collar.0 - 0.04, top)],
            hidden: Box::new(|p| min_of(&[armless, shirt, hem], p)),
            ribbed: true,
            round_arm: false,
        },
        Piece {
            name: "hem",
            field: Box::new(|p| hem(p)),
            bounds: [
                (x0, x1),
                (y0, y1),
                (s.hem - 0.03, s.hem + s.hem_band + 0.03),
            ],
            hidden: Box::new(|p| min_of(&[armless, shirt, collar], p)),
            ribbed: true,
            round_arm: false,
        },
    ];
    // ---- the sleeves' pieces: one box round each arm
    let reach = f.radii.iter().cloned().fold(f64::MIN, f64::max)
        + s.sleeve.iter().cloned().fold(f64::MIN, f64::max)
        + s.cuff.1
        + 0.06;
    let lo = f.line.iter().fold(DVec3::splat(f64::MAX), |a, b| a.min(*b)) - DVec3::splat(reach);
    let hi = f.line.iter().fold(DVec3::splat(f64::MIN), |a, b| a.max(*b)) + DVec3::splat(reach);
    let sleeve_b: [Bounds; 2] = [
        [(lo.x, hi.x), (lo.y, hi.y), (lo.z, hi.z)],
        [(-hi.x, -lo.x), (lo.y, hi.y), (lo.z, hi.z)],
    ];
    let fused: &Field = &|p| field(i.shape, p);
    let sleeve_scene: Box<Field> =
        Box::new(|p| min_of(&[fused, shirt, collar, hem, sleeve, cuff], p));
    let mut sleeve_pieces = vec![];
    for b in sleeve_b {
        sleeve_pieces.push(Piece {
            name: "sleeve",
            field: Box::new(|p| sleeve(p)),
            bounds: b,
            hidden: Box::new(|p| min_of(&[arms, cuff], p)),
            ribbed: false,
            round_arm: true,
        });
    }
    for b in sleeve_b {
        sleeve_pieces.push(Piece {
            name: "cuff",
            field: Box::new(|p| cuff(p)),
            bounds: b,
            hidden: Box::new(|p| {
                let a = arms(p);
                let s = sleeve(p);
                a.iter().zip(&s).map(|(a, s)| a.min(*s)).collect()
            }),
            ribbed: true,
            round_arm: true,
        });
    }

    let mut parts = vec![];
    let jobs: [(&str, Vec<Piece>, &Field); 2] = [
        (&c.names[0], tee_pieces, &*tee_scene),
        (&c.names[1], sleeve_pieces, &*sleeve_scene),
    ];
    let skin_parts = [SkinPart::Body, SkinPart::FootL, SkinPart::FootR];
    let shoulder = i.shape.arm[0].0;
    for (ji, (name, pieces, scene)) in jobs.into_iter().enumerate() {
        // ---- mesh every piece
        let mut cloths = vec![];
        for p in &pieces {
            let (v, q) = cloth_piece(&c, &*p.field, p.bounds, &*p.hidden);
            let shade = cloth_shade(&c, lift, ground, &v, &q, &*p.field, scene);
            let stripe_v = if p.ribbed {
                None
            } else if p.round_arm {
                let a = f.along_arm(&v);
                Some(
                    a.iter()
                        .map(|a| 0.75 + (a - s.sleeve_cream) / (2.0 * c.stripe))
                        .collect(),
                )
            } else {
                Some(
                    v.iter()
                        .map(|p| 0.75 + (p.z - s.cream) / (2.0 * c.stripe))
                        .collect(),
                )
            };
            cloths.push(Cloth {
                v,
                q,
                shade,
                stripe_v,
                round_arm: p.round_arm,
            });
        }
        // ---- the slots: slot 0 the stripes, slot 1 the ribbed bands, each its pieces in order
        let mut slots: [Slot; 2] = [Slot::default(), Slot::default()];
        for (p, cl) in pieces.iter().zip(&cloths) {
            let sl = &mut slots[usize::from(p.ribbed)];
            let base = sl.design.len();
            let (knit, period) = f.knit_uv(&cl.v, cl.round_arm);
            sl.starts.push(base);
            sl.design.extend(&cl.v);
            sl.knit.extend(knit);
            sl.period.extend(vec![period; cl.v.len()]);
            sl.shade.extend(&cl.shade);
            match &cl.stripe_v {
                Some(v) => sl.stripe.extend(v.iter().map(|v| [0.125, *v])),
                None => sl.stripe.extend(vec![[0.875, 0.5]; cl.v.len()]),
            }
            sl.quads.extend(
                cl.q.iter()
                    .map(|q| q.iter().map(|&i| base + i as usize).collect::<Vec<_>>()),
            );
            let _ = p.name;
        }
        // ---- to model units, decimated per slot, then joined
        let mut part = Part {
            name: name.to_string(),
            slots: vec![i.first_material, i.first_material + 1],
            ..Default::default()
        };
        let mut model: Vec<DVec3> = vec![];
        for (si, sl) in slots.iter().enumerate() {
            let m: Vec<DVec3> = sl
                .design
                .iter()
                .map(|&p| f32v(i.frame.to_model(p)))
                .collect();
            let (s, faces): (Sampled, Vec<Vec<usize>>) = if i.decimate {
                let ratio = *c.ratios[ji]
                    .get(si)
                    .or(c.ratios[ji].first())
                    .unwrap_or(&1.0);
                let d = decimate_with(
                    &m,
                    &sl.quads,
                    ratio,
                    triangulate_short,
                    false,
                    meshopt::SimplifyOptions::None,
                );
                let full = tri_list(&m, &sl.quads);
                let hd = hausdorff(&m, &full, &d.verts, &d.tris);
                i.report.push(format!(
                    "{name} slot {si}: {} -> {} triangles ({} -> {} vertices), Hausdorff {hd:.3e} model units",
                    full.len(),
                    d.tris.len(),
                    m.len(),
                    d.verts.len()
                ));
                // the survivors shade with the full piece's normals (see Part::normals)
                let normals = crate::mesh::vertex_normals(&m, &sl.quads);
                let s = sample(sl, &m, &full, &normals, &d.keep, d.verts);
                part.normals.extend(&s.normals);
                (s, d.tris.iter().map(|t| t.to_vec()).collect())
            } else {
                let s = Sampled {
                    pos: m,
                    knit: sl.knit.clone(),
                    period: sl.period.clone(),
                    stripe: sl.stripe.clone(),
                    shade: sl.shade.clone(),
                    normals: vec![],
                };
                (s, sl.quads.clone())
            };
            let base = model.len();
            model.extend(&s.pos);
            for f in faces {
                let corners: Vec<[f64; 2]> = f.iter().map(|&v| s.knit[v]).collect();
                part.uv.push(knit_corners(&corners, s.period[f[0]]));
                part.uv1.push(f.iter().map(|&v| s.stripe[v]).collect());
                part.faces.push(f.iter().map(|&v| base + v).collect());
                part.face_slot.push(si);
            }
            part.colour
                .extend(shade_colour(&s.shade, &i.body.crease_tint));
        }
        part.verts = model;
        // ---- weights: carried from the body (the tee) or the arms (the sleeves) under each vertex
        let (bones, table) = if ji == 0 {
            let tris: Vec<[u32; 3]> = tri_list(i.body_model, i.body_faces)
                .iter()
                .map(|t| t.map(|v| v as u32))
                .collect();
            let carried = weights::surface_weights(i.body_model, &tris, i.body_table, &part.verts);
            let follow = weights::shoulder_follow(i.weights, i.frame, shoulder, &part.verts, true);
            let names: Vec<String> = i
                .weights
                .trunk
                .iter()
                .chain(&i.weights.arm_names)
                .map(|n| {
                    if *n == "seat" {
                        c.seat.clone()
                    } else {
                        n.clone()
                    }
                })
                .collect();
            let n = i.weights.trunk.len();
            short_rows(&carried, n, "body")?;
            let upper: Vec<usize> = ["upper_l", "upper_r"]
                .iter()
                .map(|u| {
                    i.weights
                        .arm_names
                        .iter()
                        .position(|a| a == u)
                        .map(|p| p + n)
                        .ok_or_else(|| format!("weights: no bone {u}"))
                })
                .collect::<R<_>>()?;
            let table = carried
                .iter()
                .zip(&follow)
                .map(|(row, fo)| {
                    let k = 1.0 - fo[0] - fo[1];
                    let mut t = vec![0.0; names.len()];
                    for j in 0..n {
                        t[j] = row[j] * k;
                    }
                    t[upper[0]] = fo[0];
                    t[upper[1]] = fo[1];
                    t
                })
                .collect::<Vec<_>>();
            (names, table)
        } else {
            let tris: Vec<[u32; 3]> = tri_list(i.arm_model, i.arm_faces)
                .iter()
                .map(|t| t.map(|v| v as u32))
                .collect();
            let carried = weights::surface_weights(i.arm_model, &tris, i.arm_table, &part.verts);
            let mut names: Vec<String> = i
                .weights
                .trunk
                .iter()
                .chain(&i.weights.arm_names)
                .cloned()
                .collect();
            let fore: Vec<usize> = ["fore_l", "fore_r"]
                .iter()
                .map(|u| {
                    names
                        .iter()
                        .position(|a| a == u)
                        .ok_or_else(|| format!("weights: no bone {u}"))
                })
                .collect::<R<_>>()?;
            short_rows(&carried, names.len(), "arm")?;
            names.extend(c.sleeve_bones.iter().cloned());
            let table = carried
                .into_iter()
                .map(|mut row| {
                    let extra = [row[fore[0]], row[fore[1]]];
                    row[fore[0]] = 0.0;
                    row[fore[1]] = 0.0;
                    row.extend(extra);
                    row
                })
                .collect::<Vec<_>>();
            (names, table)
        };
        part.bones = bones;
        part.weights = weights::limit(&table, i.weights.max_influences);
        // ---- the body-weight targets: the cloth snapped onto the new shape
        for (tn, w) in [("slim", -1.0), ("chubby", 1.0)] {
            let d: Vec<DVec3> = part.verts.iter().map(|&p| i.frame.to_design(p)).collect();
            let q = if ji == 0 {
                weight_snap(i.shape, &d, w, &|s, p| armless_field(s, p), &skin_parts)
            } else {
                weight_snap(
                    i.shape,
                    &d,
                    w,
                    &|s, p| ArmsField::new(s, Hands::Mitten, i.arms, false).eval(p),
                    &SkinPart::ALL,
                )
            };
            part.targets.push((
                tn.to_string(),
                q.into_iter().map(|p| f32v(i.frame.to_model(p))).collect(),
            ));
        }
        parts.push(part);
    }
    let (materials, images) = materials(&c, i.first_material, i.first_image)?;
    Ok(Out {
        parts,
        materials,
        images,
    })
}

/// Triangles of faces as the host's loop triangles make them.
fn tri_list(v: &[DVec3], faces: &[Vec<usize>]) -> Vec<[usize; 3]> {
    faces.iter().flat_map(|f| triangulate(v, f)).collect()
}

/// The stripe texture (4 columns: two for the stripes, two for the ribbed bands; bottom row first), the grain's and the
/// ribs' normal maps, and the two glTF materials.
type Pngs = Vec<(String, Vec<u8>)>;

fn materials(c: &Cfg, m0: usize, i0: usize) -> R<(Vec<Value>, Pngs)> {
    let k = &c.knit;
    if k.grain.len() < k.px * k.px {
        return Err(format!(
            "sweater.knit: grain has {} values for a {}² tile",
            k.grain.len(),
            k.px
        ));
    }
    let gh = k.grain_height * 0.35;
    let grain_h: Vec<f64> = k.grain.iter().map(|g| g * gh).collect();
    let rib_height: Vec<f64> = (0..k.px * k.px)
        .map(|i| {
            let u = ((i % k.px) as f64 + 0.5) / k.px as f64;
            let r = (2.0 * PI * k.ribs * u).cos();
            r.signum() * r.abs().powf(0.6) * k.rib_height * 1.6 + grain_h[i] * 0.5
        })
        .collect();
    let colours: Vec<[f64; 3]> = c
        .colours
        .iter()
        .map(|h| hex_linear(h).map(|l| l.map(|x| x * c.exposure)))
        .collect::<R<_>>()?;
    let n = c.stripe_px;
    let srgb = |l: f64| {
        if l <= 0.003_130_8 {
            l * 12.92
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        }
    };
    let mix: Vec<f64> = (0..n)
        .map(|j| {
            let v = (j as f64 + 0.5) / n as f64;
            smoothstep(
                (v - 0.25).abs().min((v - 1.25).abs()),
                0.25 - 0.03,
                0.25 + 0.03,
            )
        })
        .collect();
    let rows: Vec<[f64; 3]> = mix
        .iter()
        .map(|&m| [0, 1, 2].map(|c3| srgb(colours[0][c3] + (colours[1][c3] - colours[0][c3]) * m)))
        .collect();
    let first_min = mix
        .iter()
        .enumerate()
        .fold(0, |b, (j, &m)| if m < mix[b] { j } else { b });
    let band = rows[first_min];
    let byte = |v: f64| ((v as f32).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let mut px = vec![];
    for row in &rows {
        for col in [row, row, &band, &band] {
            px.extend(col.map(byte));
        }
    }
    let images = vec![
        (
            c.image_names[0].clone(),
            normal_image(k.px, k.px, &grain_h, 1.0)?,
        ),
        (c.image_names[1].clone(), png_rgb(4, n, &px)?),
        (
            c.image_names[2].clone(),
            normal_image(k.px, k.px, &rib_height, 1.0)?,
        ),
    ];
    let mat = |name: &str, normal: usize, strength: f64| {
        let mut nt = json!({"index": i0 + normal});
        if strength != 1.0 {
            nt["scale"] = json!(strength as f32);
        }
        json!({
            "name": name, "doubleSided": true,
            "pbrMetallicRoughness": {"baseColorTexture": {"index": i0 + 1, "texCoord": 1}, "metallicFactor": 0.0, "roughnessFactor": c.roughness as f32},
            "normalTexture": nt,
            "extensions": {"KHR_materials_specular": {"specularFactor": (c.specular * 2.0) as f32}},
        })
    };
    let _ = m0;
    Ok((
        vec![
            mat(&c.mat_names[0], 0, k.grain_strength),
            mat(&c.mat_names[1], 2, k.rib_strength),
        ],
        images,
    ))
}

/// A JSON list of lists of numbers, flattened.
fn grid(v: &Value) -> Vec<f64> {
    v.as_array()
        .into_iter()
        .flatten()
        .flat_map(|r| r.as_array().into_iter().flatten().filter_map(Value::as_f64))
        .collect()
}

/// Refuse to run when the ported fields drift from the dump's samples.
fn check(i: &In, c: &Cfg) -> R<()> {
    let f = Fields::new(c, i.shape, i.arms, i.shape.common.body_axis_y);
    for t in i.doc["sweater"]["tripwires"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let name = t["f"].as_str().unwrap_or("");
        let p: Vec<DVec3> = t["p"]
            .as_array()
            .ok_or("sweater tripwire without points")?
            .iter()
            .map(super::v3)
            .collect::<R<_>>()?;
        let got: Vec<f64> = match name {
            "neck_height" => p.iter().map(|&p| f.neck_height(p)).collect(),
            "boxy_body" => f.boxy_body(&p),
            "shirt_field" => f.shirt(&p),
            "collar_field" => f.collar(&p),
            "hem_field" => f.hem(&p),
            "sleeve_field" => f.sleeve(&p),
            "cuff_field" => f.cuff(&p),
            "along_arm" => f.along_arm(&p),
            "near_shoulders_arms" => f.near_shoulders(&f.arms.eval(&p), &p, c.shoulder_shade),
            "knit_uv" => {
                let (uv, period) = f.knit_uv(&p, false);
                let (ua, pa) = f.knit_uv(&p, true);
                if (period - num(t, "period")?).abs() > 0.0
                    || (pa - num(t, "period_arm")?).abs() > 0.0
                {
                    return Err("tripwire knit_uv: periods differ".into());
                }
                let flat = |v: &[[f64; 2]]| -> Vec<f64> { v.iter().flatten().copied().collect() };
                let want = grid(&t["v"]);
                let want_arm = grid(&t["v_arm"]);
                let bad = |a: &[f64], b: &[f64]| {
                    a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-6) || a.len() != b.len()
                };
                if bad(&flat(&uv), &want) || bad(&flat(&ua), &want_arm) {
                    return Err("tripwire knit_uv differs: the base.json dump and sculta-rig's knit_uv are out of step".into());
                }
                continue;
            }
            _ => return Err(format!("sweater tripwire: unknown '{name}'")),
        };
        let want = nums(t, "v")?;
        if got.iter().zip(&want).any(|(g, w)| (g - w).abs() > 1e-9) {
            return Err(format!("tripwire {name} differs: the base.json dump and sculta-rig's {name} are out of step"));
        }
    }
    Ok(())
}

/// Weights carried from a surface must have a column per bone (an empty or broken mesh carries none).
fn short_rows(rows: &[Vec<f64>], n: usize, what: &str) -> R<()> {
    match rows.iter().find(|r| r.len() < n) {
        Some(r) => Err(format!(
            "weights: the {what} surface carries {} weights per vertex, {n} bones need one each (an empty {what} mesh?)",
            r.len()
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    /// A moved vertex takes its knit from the triangle under it, unwrapped first: halfway across the seam where u wraps
    /// it lands on the seam, not across the piece.
    #[test]
    fn a_moved_vertex_blends_the_knit_across_the_wrap() {
        let period = 4.0;
        let sl = Slot {
            starts: vec![0],
            design: vec![],
            knit: vec![
                [period - 0.25, 0.0],
                [0.25, 0.0],
                [0.25, 1.0],
                [period - 0.25, 1.0],
            ],
            period: vec![period; 4],
            stripe: vec![[0.125, 0.0], [0.125, 1.0], [0.125, 1.0], [0.125, 0.0]],
            shade: vec![0.0, 1.0, 1.0, 0.0],
            quads: vec![vec![0, 1, 2, 3]],
        };
        let m = [DVec3::ZERO, DVec3::X, DVec3::new(1.0, 1.0, 0.0), DVec3::Y];
        let tris = tri_list(&m, &sl.quads);
        let s = sample(
            &sl,
            &m,
            &tris,
            &[DVec3::Z; 4],
            &[0],
            vec![DVec3::new(0.5, 0.5, 0.0)],
        );
        let u = s.knit[0][0];
        assert!(u.min(period - u) < 1e-9, "u {u}");
        assert!((s.knit[0][1] - 0.5).abs() < 1e-9 && (s.shade[0] - 0.5).abs() < 1e-9);
        assert_eq!(s.period[0], period);
    }

    use super::*;

    #[test]
    fn a_rolled_section_is_a_rounded_rectangle() {
        // inside the flat part: minus the roll; on the flat side: zero at the half height
        assert!(
            (rolled(0.0, 0.0, 0.1, 0.1, 0.02) + 0.1).abs() < 1e-12
                || rolled(0.0, 0.0, 0.1, 0.1, 0.02) < 0.0
        );
        assert!(rolled(0.1, 0.0, 0.1, 0.1, 0.02).abs() < 1e-12);
        assert!(rolled(0.2, 0.0, 0.1, 0.1, 0.02) > 0.0);
    }

    #[test]
    fn a_face_across_the_wrap_moves_its_low_corners_up_a_period() {
        let c = knit_corners(&[[0.2, 0.0], [11.8, 0.0], [11.9, 1.0], [0.1, 1.0]], 12.0);
        assert_eq!(
            (c[0][0], c[1][0], c[2][0], c[3][0]),
            (12.2, 11.8, 11.9, 12.1)
        );
        let c = knit_corners(&[[3.0, 0.0], [4.0, 0.0], [4.0, 1.0]], 12.0);
        assert_eq!(c[0][0], 3.0);
    }

    #[test]
    fn the_stripe_columns_are_two_colours_and_the_orange_band() {
        let c = Cfg {
            spec: Spec {
                thick: 0.0,
                straight: 0.0,
                bulge: 0.0,
                bulge_at: 0.0,
                bulge_spread: 1.0,
                hem: 0.0,
                hem_band: 0.0,
                hem_out: 0.0,
                neck: (0.0, 0.0, (0.0, 1.0)),
                collar: (0.0, 0.0),
                sleeve: [0.0; 3],
                sleeve_drop: None,
                sleeve_start: 0.0,
                sleeve_len: None,
                sleeve_elbow: None,
                cuff: (0.0, 0.0),
                cream: 0.0,
                sleeve_cream: 0.0,
            },
            step: 1.0,
            round: 0.0,
            roll: 0.0,
            hidden: 0.0,
            ao: (vec![], 0.0, 0),
            shoulder_shade: 0.0,
            stripe: 1.0,
            colours: ["#ff0000".into(), "#0000ff".into()],
            exposure: 1.0,
            stripe_px: 16,
            knit: Knit {
                tile: 1.0,
                px: 4,
                grain: vec![0.0; 16],
                grain_height: 1.0,
                grain_strength: 1.0,
                ribs: 1.0,
                rib_height: 1.0,
                rib_strength: 0.9,
            },
            roughness: 0.8,
            specular: 0.075,
            mat_names: ["a".into(), "b".into()],
            image_names: ["g".into(), "s".into(), "r".into()],
            ratios: [vec![1.0], vec![1.0]],
            names: ["t".into(), "s".into()],
            seat: "x".into(),
            sleeve_bones: vec![],
        };
        let (m, imgs) = materials(&c, 2, 1).unwrap();
        assert_eq!(imgs.len(), 3);
        assert_eq!(m[0]["normalTexture"]["index"], 1);
        assert_eq!(m[1]["normalTexture"]["index"], 3);
        assert!(m[0]["normalTexture"].get("scale").is_none());
        assert!((m[1]["normalTexture"]["scale"].as_f64().unwrap() - 0.9).abs() < 1e-6);
        assert_eq!(
            m[0]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"],
            1
        );
    }
}
