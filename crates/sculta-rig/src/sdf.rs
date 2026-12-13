//! Blended signed-distance bodies: a torso with an arm pair and a leg/foot pair, each part melted into the next with
//! smooth min/max, at a pose and a body weight (a slim .. chubby morph). Ported from a numpy implementation with
//! exact (f64, same-operation-order) numeric parity; every function keeps the source's name and finite-difference
//! epsilons. The source steers its shapes through module globals; here a [`Shape`] value (pose + weight + hand style)
//! is passed instead, and a *field* is any `Fn(&[DVec3]) -> Vec<f64>`, so callers compose fields with closures
//! (for example `|p| smin_v(&field(&shape, p), &garment(p), 0.01)`).
//!
//! All pose data comes in as JSON (see [`Shape::from_json`]); nothing here knows a particular character.
use glam::DVec3;
use serde_json::Value;
use std::sync::Arc;

/// A signed-distance field over a point slice. `Sync` so big grids can be split across threads.
pub type Field<'a> = dyn Fn(&[DVec3]) -> Vec<f64> + Sync + 'a;
/// A field that reads the shape it is evaluated at (the source's globals), for functions that evaluate at several weights.
pub type ShapeField<'a> = dyn Fn(&Shape, &[DVec3]) -> Vec<f64> + Sync + 'a;

// ---------------------------------------------------------------- numpy-compatible scalars

/// `np.minimum`: NaN propagates.
#[inline]
fn nmin(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b < a {
        b
    } else {
        a
    }
}

/// `np.maximum`: NaN propagates.
#[inline]
fn nmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b > a {
        b
    } else {
        a
    }
}

#[inline]
fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    nmin(nmax(x, lo), hi)
}

/// `np.sign`
#[inline]
fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x // 0 and NaN
    }
}

pub fn smin(a: f64, b: f64, k: f64) -> f64 {
    let h = nmax(k - (a - b).abs(), 0.0) / k;
    nmin(a, b) - h * h * k * 0.25
}

pub fn smax(a: f64, b: f64, k: f64) -> f64 {
    -smin(-a, -b, k)
}

/// Elementwise `smin` over two equally long slices with one fillet width.
pub fn smin_v(a: &[f64], b: &[f64], k: f64) -> Vec<f64> {
    a.iter().zip(b).map(|(&a, &b)| smin(a, b, k)).collect()
}

/// Elementwise `smax` over two equally long slices with one fillet width.
pub fn smax_v(a: &[f64], b: &[f64], k: f64) -> Vec<f64> {
    a.iter().zip(b).map(|(&a, &b)| smax(a, b, k)).collect()
}

fn polyval(c: &[f64], x: f64) -> f64 {
    c.iter().fold(0.0, |y, &c| y * x + c)
}

/// numpy's `arange(start, stop, step)` for floats: length ceil((stop-start)/step), values start + i*((start+step)-start).
pub fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let n = ((stop - start) / step).ceil().max(0.0);
    if n > crate::fit::MAX_COUNT {
        crate::bad_input(format!(
            "arange({start}, {stop}, {step}) would make {n:.0} points (over {})",
            crate::fit::MAX_COUNT
        ));
    }
    let n = n as usize;
    let delta = (start + step) - start;
    (0..n)
        .map(|i| {
            if i == 0 {
                start
            } else {
                start + i as f64 * delta
            }
        })
        .collect()
}

// ---------------------------------------------------------------- threads

fn threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(16)
}

/// Evaluate `f` over `p`, split across threads when the slice is big (every field is elementwise, so the result is the
/// same as one call).
pub fn par_eval(f: &Field, p: &[DVec3]) -> Vec<f64> {
    let n = threads();
    if p.len() < 4096 || n < 2 {
        return f(p);
    }
    let chunk = p.len().div_ceil(n);
    std::thread::scope(|s| {
        let hs: Vec<_> = p.chunks(chunk).map(|c| s.spawn(move || f(c))).collect();
        hs.into_iter()
            .flat_map(|h| h.join().expect("field thread panicked"))
            .collect()
    })
}

// ---------------------------------------------------------------- shape data

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Part {
    Body,
    ArmL,
    ArmR,
    FootL,
    FootR,
}

impl Part {
    pub const ALL: [Part; 5] = [Part::Body, Part::ArmL, Part::ArmR, Part::FootL, Part::FootR];
    pub fn name(self) -> &'static str {
        ["body", "arm_l", "arm_r", "foot_l", "foot_r"][self as usize]
    }
    pub fn from_name(s: &str) -> Option<Part> {
        Part::ALL.into_iter().find(|p| p.name() == s)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Hands {
    /// Mitten with plush finger lobes (the source's default).
    Fingers,
    /// Round mitten with a soft thumb swelling.
    Mitten,
    /// Mitten with the thumb melted in and shallow finger creases.
    Soft,
}

#[derive(Clone, Copy, Debug)]
pub struct Sole {
    pub normal: DVec3,
    pub point: DVec3,
    pub round: f64,
}

pub type Limb = Vec<(DVec3, f64)>;
pub type Blob = (DVec3, DVec3);

#[derive(Clone, Debug)]
pub struct WeightShape {
    pub width: [f64; 3],
    pub depth: [f64; 3],
    pub front: f64,
    pub arm: f64,
    pub hand: f64,
    pub leg: f64,
}

#[derive(Clone, Debug)]
pub struct FingerSpec {
    pub size: f64,
    pub out: f64,
    pub across: f64,
    pub middle: f64,
    pub blend: f64,
    pub thumb: f64,
    pub thumb_blend: f64,
    pub side_back: f64,
}

#[derive(Clone, Debug)]
pub struct SoftFingers {
    pub creases: usize,
    pub depth: f64,
    pub width: f64,
    pub spacing: f64,
    pub roll: f64,
    pub start: f64,
    pub full: f64,
    pub thumb: f64,
    pub thumb_blend: f64,
}

/// Constants shared by all poses.
#[derive(Clone, Debug)]
pub struct Common {
    pub slim: WeightShape,
    pub chubby: WeightShape,
    pub weight_bumps: [(f64, f64); 2],
    pub weight_softness: f64,
    pub forearm_sink: f64,
    pub fingers: FingerSpec,
    pub soft_fingers: SoftFingers,
    pub mitten_thumb: (f64, f64), // size, blend
    pub ao_steps: Vec<f64>,
    pub ao_strength: f64,
    pub ao_ground: f64,
    pub ao_blur: usize,
    pub grid_step: f64,
    pub body_depth_ratio: [f64; 2],
    pub body_axis_y: [f64; 2],
}

/// One pose's constants (the limbs at weight 0).
#[derive(Clone, Debug)]
pub struct Pose {
    pub lift: f64,
    pub grid_bounds: [(f64, f64); 3],
    pub body_top: f64,
    pub body_base: f64,
    pub body_floor: f64,
    pub floor_round: f64,
    pub arm: Limb,
    pub hand: Blob,
    pub thumb: Blob,
    pub arm_reach: Option<f64>,
    pub arm_blend: f64,
    pub hand_blend: f64,
    pub leg: Limb,
    pub foot: Blob,
    pub sole: Option<Sole>,
    pub foot_yaw: f64,
    pub foot_blend: f64,
    pub leg_blend: f64,
    pub floor_soft: f64,
    pub body_k: Vec<f64>,
    pub finger_tip: DVec3,
    /// The forearm rests on the foot (set_weight keeps the gap between them).
    pub forearm_rest: bool,
}

/// A pose at a body weight: the source's module globals as a value.
#[derive(Clone, Debug)]
pub struct Shape {
    pub pose: Arc<Pose>,
    pub common: Arc<Common>,
    pub weight: f64,
    pub arm: Limb,
    pub hand: Blob,
    pub thumb: Blob,
    pub leg: Limb,
    pub foot: Blob,
    pub sole: Option<Sole>,
    pub hands: Hands,
}

fn num(v: &Value, what: &str) -> Result<f64, String> {
    v.as_f64().ok_or_else(|| format!("{what}: not a number"))
}
fn key<'a>(v: &'a Value, k: &str) -> Result<&'a Value, String> {
    v.get(k).ok_or_else(|| format!("missing key '{k}'"))
}
fn knum(v: &Value, k: &str) -> Result<f64, String> {
    num(key(v, k)?, k)
}
fn nums<const N: usize>(v: &Value, what: &str) -> Result<[f64; N], String> {
    let a = v
        .as_array()
        .filter(|a| a.len() == N)
        .ok_or_else(|| format!("{what}: want {N} numbers"))?;
    let mut o = [0.0; N];
    for (o, x) in o.iter_mut().zip(a) {
        *o = num(x, what)?;
    }
    Ok(o)
}
fn v3(v: &Value, what: &str) -> Result<DVec3, String> {
    nums::<3>(v, what).map(DVec3::from_array)
}
fn blob(v: &Value, what: &str) -> Result<Blob, String> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or_else(|| format!("{what}: want [centre, radii]"))?;
    Ok((v3(&a[0], what)?, v3(&a[1], what)?))
}
/// A chain of at least `min` [centre, radius] spheres (callers index the first `min`).
fn limb(v: &Value, what: &str, min: usize) -> Result<Limb, String> {
    let a = v
        .as_array()
        .filter(|a| a.len() >= min)
        .ok_or_else(|| format!("{what}: want a list of at least {min} [centre, radius]"))?;
    a.iter()
        .map(|e| {
            let e = e
                .as_array()
                .filter(|e| e.len() == 2)
                .ok_or_else(|| format!("{what}: want [centre, radius]"))?;
            Ok((v3(&e[0], what)?, num(&e[1], what)?))
        })
        .collect()
}
fn sole(v: &Value) -> Result<Option<Sole>, String> {
    if v.is_null() {
        return Ok(None);
    }
    let a = v
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or("sole: want [normal, point, round]")?;
    Ok(Some(Sole {
        normal: v3(&a[0], "sole")?,
        point: v3(&a[1], "sole")?,
        round: num(&a[2], "sole")?,
    }))
}
fn weight_shape(v: &Value) -> Result<WeightShape, String> {
    Ok(WeightShape {
        width: nums(key(v, "WIDTH")?, "WIDTH")?,
        depth: nums(key(v, "DEPTH")?, "DEPTH")?,
        front: knum(v, "FRONT")?,
        arm: knum(v, "ARM")?,
        hand: knum(v, "HAND")?,
        leg: knum(v, "LEG")?,
    })
}
fn bounds(v: &Value) -> Result<[(f64, f64); 3], String> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or("grid_bounds: want 3 ranges")?;
    let mut o = [(0.0, 0.0); 3];
    for (o, r) in o.iter_mut().zip(a) {
        let [lo, hi] = nums(r, "grid_bounds")?;
        *o = (lo, hi);
    }
    Ok(o)
}

impl Common {
    pub fn from_json(v: &Value) -> Result<Common, String> {
        let ws = key(v, "weight_shapes")?;
        let bumps = key(v, "weight_bumps")?
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or("weight_bumps: want 2")?;
        let f = key(v, "fingers")?;
        let s = key(v, "soft_fingers")?;
        let m = key(v, "mitten_thumb")?;
        Ok(Common {
            slim: weight_shape(key(ws, "slim")?)?,
            chubby: weight_shape(key(ws, "chubby")?)?,
            weight_bumps: [
                nums(&bumps[0], "bump")?.into(),
                nums(&bumps[1], "bump")?.into(),
            ],
            weight_softness: knum(v, "weight_softness")?,
            forearm_sink: knum(v, "forearm_sink")?,
            fingers: FingerSpec {
                size: knum(f, "size")?,
                out: knum(f, "out")?,
                across: knum(f, "across")?,
                middle: knum(f, "middle")?,
                blend: knum(f, "blend")?,
                thumb: knum(f, "thumb")?,
                thumb_blend: knum(f, "thumb_blend")?,
                side_back: knum(f, "side_back")?,
            },
            soft_fingers: SoftFingers {
                creases: crate::fit::size(knum(s, "creases")?, "soft_fingers.creases")?,
                depth: knum(s, "depth")?,
                width: knum(s, "width")?,
                spacing: knum(s, "spacing")?,
                roll: knum(s, "roll")?,
                start: knum(s, "start")?,
                full: knum(s, "full")?,
                thumb: knum(s, "thumb")?,
                thumb_blend: knum(s, "thumb_blend")?,
            },
            mitten_thumb: (knum(m, "size")?, knum(m, "blend")?),
            ao_steps: key(v, "ao_steps")?
                .as_array()
                .ok_or("ao_steps: not a list")?
                .iter()
                .map(|x| num(x, "ao_steps"))
                .collect::<Result<_, _>>()?,
            ao_strength: knum(v, "ao_strength")?,
            ao_ground: knum(v, "ao_ground")?,
            ao_blur: crate::fit::size(knum(v, "ao_blur")?, "ao_blur")?,
            grid_step: knum(v, "grid_step")?,
            body_depth_ratio: nums(key(v, "body_depth_ratio")?, "body_depth_ratio")?,
            body_axis_y: nums(key(v, "body_axis_y")?, "body_axis_y")?,
        })
    }
}

impl Pose {
    pub fn from_json(v: &Value) -> Result<Pose, String> {
        let reach = key(v, "arm_reach")?;
        let (body_top, body_base) = (knum(v, "body_top")?, knum(v, "body_base")?);
        // the narrowest margin any top clamps design z with (the raincoat's); the hoodie checks its own
        if !(body_top >= 0.0 && body_base + 1e-6 <= body_top - 1e-6) {
            return Err(format!(
                "body_base {body_base} must be below body_top {body_top}, and body_top not below 0"
            ));
        }
        Ok(Pose {
            lift: knum(v, "lift")?,
            grid_bounds: bounds(key(v, "grid_bounds")?)?,
            body_top,
            body_base,
            body_floor: knum(v, "body_floor")?,
            floor_round: knum(v, "floor_round")?,
            arm: limb(key(v, "arm")?, "arm", 3)?,
            hand: blob(key(v, "hand")?, "hand")?,
            thumb: blob(key(v, "thumb")?, "thumb")?,
            arm_reach: if reach.is_null() {
                None
            } else {
                Some(num(reach, "arm_reach")?)
            },
            arm_blend: knum(v, "arm_blend")?,
            hand_blend: knum(v, "hand_blend")?,
            leg: limb(key(v, "leg")?, "leg", 1)?,
            foot: blob(key(v, "foot")?, "foot")?,
            sole: sole(key(v, "sole")?)?,
            foot_yaw: knum(v, "foot_yaw")?,
            foot_blend: knum(v, "foot_blend")?,
            leg_blend: knum(v, "leg_blend")?,
            floor_soft: knum(v, "floor_soft")?,
            body_k: key(v, "body_k")?
                .as_array()
                .ok_or("body_k: not a list")?
                .iter()
                .map(|x| num(x, "body_k"))
                .collect::<Result<_, _>>()?,
            finger_tip: v3(key(v, "finger_tip")?, "finger_tip")?,
            forearm_rest: key(v, "forearm_rest")?
                .as_bool()
                .ok_or("forearm_rest: not a bool")?,
        })
    }
}

impl Shape {
    /// The pose `name` of a constants document `{ "common": {...}, "poses": { name: {...} } }` at weight 0, fingers style.
    pub fn from_json(doc: &Value, name: &str) -> Result<Shape, String> {
        let common = Common::from_json(key(doc, "common")?)?;
        let pose = Pose::from_json(key(key(doc, "poses")?, name)?)?;
        Ok(Shape::new(Arc::new(pose), Arc::new(common)))
    }

    pub fn new(pose: Arc<Pose>, common: Arc<Common>) -> Shape {
        Shape {
            weight: 0.0,
            arm: pose.arm.clone(),
            hand: pose.hand,
            thumb: pose.thumb,
            leg: pose.leg.clone(),
            foot: pose.foot,
            sole: pose.sole,
            hands: Hands::Fingers,
            pose,
            common,
        }
    }

    pub fn with_hands(&self, hands: Hands) -> Shape {
        Shape {
            hands,
            ..self.clone()
        }
    }

    fn weight_shape(&self, w: f64) -> &WeightShape {
        if w > 0.0 {
            &self.common.chubby
        } else {
            &self.common.slim
        }
    }

    /// `set_weight`: this pose at body weight `w` (limbs keep their place on the body; see the source's docstring).
    pub fn with_weight(&self, w: f64) -> Shape {
        let base = Shape {
            hands: self.hands,
            ..Shape::new(Arc::clone(&self.pose), Arc::clone(&self.common))
        };
        if w == 0.0 {
            return base;
        }
        let pose = &*self.pose;
        let (shape, a) = (self.weight_shape(w), w.abs());
        let k_arm = 1.0 + a * (shape.arm - 1.0);
        let k_hand = 1.0 + a * (shape.hand - 1.0);
        let k_leg = 1.0 + a * (shape.leg - 1.0);
        let mut arm: Vec<DVec3> = pose
            .arm
            .iter()
            .map(|&(c, _)| c)
            .chain([pose.hand.0])
            .collect();
        let mut leg: Vec<DVec3> = pose
            .leg
            .iter()
            .map(|&(c, _)| c)
            .chain([pose.foot.0])
            .collect();
        let arm_k: Vec<f64> = pose.arm.iter().map(|_| k_arm).chain([k_hand]).collect();
        let foot_k = DVec3::new(k_leg, k_leg, k_leg.sqrt());
        let leg_r: Vec<f64> = pose
            .leg
            .iter()
            .map(|&(_, r)| r * (k_leg - 1.0))
            .chain([pose.foot.1.z * (foot_k.z - 1.0)])
            .collect();
        let arm_depth: Vec<f64> = body_distance(&base, &arm, 1e-4)
            .iter()
            .zip(&arm_k)
            .map(|(d, k)| d * k)
            .collect();
        let leg_depth: Vec<f64> = body_distance(&base, &leg, 1e-4)
            .iter()
            .map(|d| d * k_leg)
            .collect();
        arm = section_map(&base, &arm, w);
        leg = section_map(&base, &leg, w);
        let leg_z: Vec<f64> = pose
            .leg
            .iter()
            .map(|&(c, _)| c.z)
            .chain([pose.foot.0.z])
            .collect();
        for ((l, z), r) in leg.iter_mut().zip(&leg_z).zip(&leg_r) {
            l.z = z + r;
        }
        let mut cur = Shape {
            weight: w,
            ..base.clone()
        };
        let bd = |p: &[DVec3]| body_distance(&cur, p, 1e-4);
        arm = settle_on(&arm, &bd, &arm_depth, [true; 3], 10);
        if pose.lift == 0.0 {
            // seated feet sit in front of the body; standing legs hang under it and follow the hips' width
            leg = settle_on(&leg, &bd, &leg_depth, [true, true, false], 10);
        }
        let (hand, foot) = (arm[arm.len() - 1], leg[leg.len() - 1]);
        let new_sole = pose.sole.map(|s| Sole {
            point: s.point
                + (foot - pose.foot.0)
                + s.normal * s.normal.dot(s.point - pose.foot.0) * (k_leg - 1.0),
            ..s
        });
        let base_gap = pose.forearm_rest.then(|| forearm_gap(&base));
        let thumb = hand + (pose.thumb.0 - pose.hand.0) * k_hand;
        cur.arm = arm[..arm.len() - 1]
            .iter()
            .zip(&pose.arm)
            .map(|(&c, &(_, r))| (c, r * k_arm))
            .collect();
        cur.hand = (hand, pose.hand.1 * k_hand);
        cur.thumb = (thumb, pose.thumb.1 * k_hand);
        cur.leg = leg[..leg.len() - 1]
            .iter()
            .zip(&pose.leg)
            .map(|(&c, &(_, r))| (c, r * k_leg))
            .collect();
        cur.foot = (foot, pose.foot.1 * foot_k);
        cur.sole = new_sole;
        if let Some(base_gap) = base_gap {
            let gap = forearm_gap(&cur);
            if !(base_gap - self.common.forearm_sink <= gap && gap <= base_gap) {
                // Seated, the forearm rests on the foot: slim, with smaller feet, it would float over it; chubby, it may
                // sink a little into the bigger foot. The forearm (half at the elbow) and the mitten move until the gap is
                // what it was (or FOREARM_SINK less).
                let target = if gap > base_gap {
                    base_gap
                } else {
                    base_gap - self.common.forearm_sink
                };
                let placed = (cur.arm.clone(), cur.hand, cur.thumb);
                let (mut lo, mut hi) = (-0.1, 0.1);
                for _ in 0..30 {
                    let dz = (lo + hi) / 2.0;
                    lift_forearm(&mut cur, &placed, dz);
                    if forearm_gap(&cur) < target {
                        lo = dz;
                    } else {
                        hi = dz;
                    }
                }
                lift_forearm(&mut cur, &placed, (lo + hi) / 2.0);
            }
        }
        cur
    }
}

/// Closest the image-left forearm and mitten (tube surfaces, the mitten as a ball) come to the foot.
pub fn forearm_gap(s: &Shape) -> f64 {
    assert!(s.arm.len() >= 3, "forearm_gap needs shoulder, elbow, wrist");
    let ((e, re), (w, rw)) = (s.arm[1], s.arm[2]);
    let (h, rh) = (s.hand.0, nmin(nmin(s.hand.1.x, s.hand.1.y), s.hand.1.z));
    // np.linspace(0, 1, 24)
    let t: Vec<f64> = (0..24)
        .map(|i| {
            if i == 23 {
                1.0
            } else {
                i as f64 * (1.0 / 23.0)
            }
        })
        .collect();
    let mut pts: Vec<DVec3> = t.iter().map(|&t| e + (w - e) * t).collect();
    pts.extend(t.iter().map(|&t| w + (h - w) * t));
    let mut radii: Vec<f64> = t.iter().map(|&t| re + t * (rw - re)).collect();
    radii.extend(t.iter().map(|&t| rw + t * (rh - rw)));
    let d = left_foot(s, &pts);
    d.iter()
        .zip(&radii)
        .map(|(d, r)| d - r)
        .fold(f64::INFINITY, nmin)
}

fn lift_forearm(s: &mut Shape, placed: &(Limb, Blob, Blob), dz: f64) {
    let (arm, hand, thumb) = placed;
    let up = DVec3::new(0.0, 0.0, dz);
    s.arm = vec![
        arm[0],
        (arm[1].0 + up / 2.0, arm[1].1),
        (arm[2].0 + up, arm[2].1),
    ];
    s.hand = (hand.0 + up, hand.1);
    s.thumb = (thumb.0 + up, thumb.1);
}

// ---------------------------------------------------------------- primitives

pub fn sd_ellipsoid(p: DVec3, centre: DVec3, radii: DVec3) -> f64 {
    let q = (p - centre) / radii;
    let k0 = q.length();
    let k1 = (q / radii).length();
    k0 * (k0 - 1.0) / nmax(k1, 1e-9)
}

/// Exact distance to a cone capped by spheres of radius `ra` at `a` and `rb` at `b` (Inigo Quilez).
pub fn sd_round_cone(p: DVec3, a: DVec3, b: DVec3, ra: f64, rb: f64) -> f64 {
    let ba = b - a;
    let l2 = ba.dot(ba);
    let rr = ra - rb;
    let a2 = l2 - rr * rr;
    let pa = p - a;
    let y = pa.dot(ba);
    let z = y - l2;
    let x2 = (pa * l2 - ba * y).length_squared();
    let (y2, z2) = (y * y * l2, z * z * l2);
    let k = sign(rr) * rr * rr * x2;
    let side = ((x2 * a2 / l2).sqrt() + y * rr) / l2 - ra;
    let out = if sign(y) * a2 * y2 < k {
        (x2 + y2).sqrt() / l2 - ra
    } else {
        side
    };
    if sign(z) * a2 * z2 > k {
        (x2 + z2).sqrt() / l2 - rb
    } else {
        out
    }
}

pub fn tube_pt(p: DVec3, points: &Limb) -> f64 {
    points.windows(2).fold(f64::INFINITY, |d, w| {
        nmin(d, sd_round_cone(p, w[0].0, w[1].0, w[0].1, w[1].1))
    })
}

pub fn tube(p: &[DVec3], points: &Limb) -> Vec<f64> {
    p.iter().map(|&p| tube_pt(p, points)).collect()
}

// ---------------------------------------------------------------- body

/// Width and depth factors of the body's sections at height `z` (clipped to the body) for weight `w`, and the
/// sections' centre y as modelled and at that weight: `(fx, fy, yc, yc_w)`.
pub fn weight_section_pt(s: &Shape, z: f64, w: f64) -> (f64, f64, f64, f64) {
    let (pose, c) = (&*s.pose, &*s.common);
    let zc = clip(z, 0.0, pose.body_top);
    let yc = c.body_axis_y[0] + c.body_axis_y[1] * zc;
    if w == 0.0 {
        return (1.0, 1.0, yc, yc);
    }
    let (shape, a) = (s.weight_shape(w), w.abs());
    let bump = |(h, sp): (f64, f64)| {
        let t = (zc - h * pose.body_top) / (sp * pose.body_top);
        (-(t * t)).exp()
    };
    let bumps = [bump(c.weight_bumps[0]), bump(c.weight_bumps[1])];
    let f = |sh: &[f64; 3]| 1.0 + a * (sh[0] - 1.0 + sh[1] * bumps[0] + sh[2] * bumps[1]);
    let (fx, fy) = (f(&shape.width), f(&shape.depth));
    let half_depth = nmax(
        polyval(&pose.body_k, zc) * (zc - pose.body_base) * (pose.body_top - zc),
        0.0,
    )
    .sqrt()
        * (c.body_depth_ratio[0] + c.body_depth_ratio[1] * zc);
    let front = shape.front * (1.0 - bumps[1]); // at the face, the front stays where it is
    (
        fx,
        fy,
        yc,
        yc - (2.0 * front - 1.0) * (fy - 1.0) * half_depth,
    )
}

/// `weight_section` over heights: `(fx, fy, yc, yc_w)`.
pub fn weight_section(s: &Shape, z: &[f64], w: f64) -> [Vec<f64>; 4] {
    let r: Vec<_> = z.iter().map(|&z| weight_section_pt(s, z, w)).collect();
    [
        r.iter().map(|t| t.0).collect(),
        r.iter().map(|t| t.1).collect(),
        r.iter().map(|t| t.2).collect(),
        r.iter().map(|t| t.3).collect(),
    ]
}

pub fn body_implicit_pt(s: &Shape, p: DVec3) -> f64 {
    let (pose, c) = (&*s.pose, &*s.common);
    let zc = clip(p.z, 0.0, pose.body_top);
    let mut kx = polyval(&pose.body_k, zc);
    let r = c.body_depth_ratio[0] + c.body_depth_ratio[1] * zc;
    let mut ky = kx * (r * r);
    let mut yc = c.body_axis_y[0] + c.body_axis_y[1] * zc;
    if s.weight != 0.0 {
        let (fx, fy, _, y) = weight_section_pt(s, zc, s.weight);
        (kx, ky, yc) = (kx * fx * fx, ky * fy * fy, y);
    }
    let dy = p.y - yc;
    p.x * p.x / kx + dy * dy / ky - (p.z - pose.body_base) * (pose.body_top - p.z)
}

pub fn body_implicit(s: &Shape, p: &[DVec3]) -> Vec<f64> {
    p.iter().map(|&p| body_implicit_pt(s, p)).collect()
}

pub fn body_distance_pt(s: &Shape, p: DVec3, eps: f64) -> f64 {
    let f = body_implicit_pt(s, p);
    let g = |d: DVec3| (body_implicit_pt(s, p + d) - body_implicit_pt(s, p - d)) / (2.0 * eps);
    let grad = DVec3::new(g(DVec3::X * eps), g(DVec3::Y * eps), g(DVec3::Z * eps));
    let d = f / nmax(grad.length(), 1e-9);
    smax(d, s.pose.body_floor - p.z, s.pose.floor_round)
}

/// The body's distance (the implicit surface over its gradient length, floored); `eps` the finite-difference step (1e-4).
pub fn body_distance(s: &Shape, p: &[DVec3], eps: f64) -> Vec<f64> {
    p.iter().map(|&p| body_distance_pt(s, p, eps)).collect()
}

// ---------------------------------------------------------------- hands, arms, feet

struct Tip {
    centre: DVec3,
    tip: DVec3,
    across: DVec3,
    r: f64,
    w: f64,
}

/// The mitten's frame: the tip direction, the thumb's side, and the mitten's radii along the tip and across.
fn tip_frame(s: &Shape, roll_deg: f64) -> Tip {
    let (centre, radii) = s.hand;
    let tip = s.pose.finger_tip;
    let mut palm = s.thumb.0 - centre; // the thumb sits on the palm's side
    palm -= tip * palm.dot(tip);
    palm /= palm.length();
    let mut across = tip.cross(palm);
    if roll_deg != 0.0 {
        let a = roll_deg.to_radians();
        across = across * a.cos() + tip.cross(across) * a.sin();
    }
    let r = radii.dot(tip.abs()).abs();
    let w = radii.dot(across.abs()).abs();
    Tip {
        centre,
        tip,
        across,
        r,
        w,
    }
}

/// `(centre, radius)` of each finger lobe of the image-left mitten (`spec`: the shape's fingers by default).
pub fn finger_lobes(s: &Shape, spec: Option<&FingerSpec>) -> Vec<(DVec3, f64)> {
    let spec = spec.unwrap_or(&s.common.fingers);
    let t = tip_frame(s, 0.0);
    [-1.0f64, 0.0, 1.0]
        .iter()
        .map(|&k| {
            let out =
                spec.out + if k == 0.0 { spec.middle } else { 0.0 } - spec.side_back * k.abs();
            (
                t.centre + t.tip * t.r * out + t.across * t.w * spec.across * k,
                spec.size * t.r,
            )
        })
        .collect()
}

/// Soft finger creases' dents (added to the mitten's distance, so the surface sinks in by up to `depth`).
pub fn finger_creases(s: &Shape, p: &[DVec3]) -> Vec<f64> {
    let sf = &s.common.soft_fingers;
    let t = tip_frame(s, sf.roll);
    p.iter().map(|&p| crease_pt(sf, &t, p)).collect()
}

fn crease_pt(sf: &SoftFingers, t: &Tip, p: DVec3) -> f64 {
    let q = p - t.centre;
    let along = q.dot(t.tip) / t.r;
    let mut fade = clip((along - sf.start) / (sf.full - sf.start), 0.0, 1.0);
    fade = fade * fade * (3.0 - 2.0 * fade);
    let n = sf.creases as f64;
    let mut dent = 0.0;
    for k in 0..sf.creases {
        let offset = (k as f64 - (n - 1.0) / 2.0) * sf.spacing * t.w;
        let x = (q.dot(t.across) - offset) / sf.width;
        dent += (-(x * x)).exp();
    }
    sf.depth * dent * fade
}

/// Per-call constants of `left_hand`.
struct HandKit {
    lobes: Vec<(DVec3, f64)>,
    thumb_radii: DVec3,
    thumb_blend: f64,
    creases: Option<Tip>,
}

fn hand_kit(s: &Shape) -> HandKit {
    let c = &*s.common;
    match s.hands {
        Hands::Fingers => HandKit {
            lobes: finger_lobes(s, None),
            thumb_radii: s.thumb.1 * c.fingers.thumb,
            thumb_blend: c.fingers.thumb_blend,
            creases: None,
        },
        Hands::Mitten => HandKit {
            lobes: Vec::new(),
            thumb_radii: s.thumb.1 * c.mitten_thumb.0,
            thumb_blend: c.mitten_thumb.1,
            creases: None,
        },
        Hands::Soft => HandKit {
            lobes: Vec::new(),
            thumb_radii: s.thumb.1 * c.soft_fingers.thumb,
            thumb_blend: c.soft_fingers.thumb_blend,
            creases: Some(tip_frame(s, c.soft_fingers.roll)),
        },
    }
}

fn left_hand_pt(s: &Shape, k: &HandKit, p: DVec3) -> f64 {
    let mut mitten = sd_ellipsoid(p, s.hand.0, s.hand.1);
    for &(centre, radius) in &k.lobes {
        mitten = smin(
            mitten,
            (p - centre).length() - radius,
            s.common.fingers.blend,
        );
    }
    let m = smin(
        mitten,
        sd_ellipsoid(p, s.thumb.0, k.thumb_radii),
        k.thumb_blend,
    );
    match &k.creases {
        Some(t) => m + crease_pt(&s.common.soft_fingers, t, p),
        None => m,
    }
}

/// The mitten with its thumb and, per `Shape::hands`, finger lobes, a soft thumb swelling, or soft creases.
pub fn left_hand(s: &Shape, p: &[DVec3]) -> Vec<f64> {
    let k = hand_kit(s);
    p.iter().map(|&p| left_hand_pt(s, &k, p)).collect()
}

fn left_arm_pt(s: &Shape, k: &HandKit, p: DVec3) -> f64 {
    smin(tube_pt(p, &s.arm), left_hand_pt(s, k, p), s.pose.hand_blend)
}

pub fn left_arm(s: &Shape, p: &[DVec3]) -> Vec<f64> {
    let k = hand_kit(s);
    p.iter().map(|&p| left_arm_pt(s, &k, p)).collect()
}

pub fn left_foot_pt(s: &Shape, p: DVec3) -> f64 {
    let (centre, radii) = s.foot;
    let mut foot = if s.pose.foot_yaw != 0.0 {
        // the toes turned out by foot_yaw degrees: the foot's own frame
        let a = s.pose.foot_yaw.to_radians();
        let q = p - centre;
        let q = DVec3::new(
            q.x * a.cos() - q.y * a.sin(),
            q.x * a.sin() + q.y * a.cos(),
            q.z,
        );
        sd_ellipsoid(q, DVec3::ZERO, radii)
    } else {
        sd_ellipsoid(p, centre, radii)
    };
    if let Some(so) = &s.sole {
        foot = smax(foot, (p - so.point).dot(so.normal), so.round);
    }
    smin(tube_pt(p, &s.leg), foot, s.pose.leg_blend)
}

pub fn left_foot(s: &Shape, p: &[DVec3]) -> Vec<f64> {
    p.iter().map(|&p| left_foot_pt(s, p)).collect()
}

const MIRROR: DVec3 = DVec3::new(-1.0, 1.0, 1.0);

/// The five part distances (any subset), each as a vector over `p`.
pub fn part_distances(s: &Shape, p: &[DVec3], parts: &[Part]) -> Vec<Vec<f64>> {
    let k = hand_kit(s);
    parts
        .iter()
        .map(|part| {
            p.iter()
                .map(|&p| match part {
                    Part::Body => body_distance_pt(s, p, 1e-4),
                    Part::ArmL => left_arm_pt(s, &k, p),
                    Part::ArmR => left_arm_pt(s, &k, p * MIRROR),
                    Part::FootL => left_foot_pt(s, p),
                    Part::FootR => left_foot_pt(s, p * MIRROR),
                })
                .collect()
        })
        .collect()
}

/// Fillet width between arm and body: everywhere, or fading out away from the shoulder (`arm_reach`).
pub fn arm_blend_pt(s: &Shape, p: DVec3) -> f64 {
    let pose = &*s.pose;
    let Some(reach) = pose.arm_reach else {
        return pose.arm_blend;
    };
    let q = DVec3::new(-p.x.abs(), p.y, p.z); // both sides as the image-left one
    let t = clip((q - s.arm[0].0).length() / reach, 0.0, 1.0);
    pose.arm_blend * (1.0 - t * t * (3.0 - 2.0 * t)) + 1e-4
}

pub fn arm_blend(s: &Shape, p: &[DVec3]) -> Vec<f64> {
    p.iter().map(|&p| arm_blend_pt(s, p)).collect()
}

/// Body, arms and feet, each melted into the body.
pub fn field(s: &Shape, p: &[DVec3]) -> Vec<f64> {
    let (pose, k) = (&*s.pose, hand_kit(s));
    p.iter()
        .map(|&p| {
            let m = p * MIRROR;
            let arms = nmin(left_arm_pt(s, &k, p), left_arm_pt(s, &k, m));
            let feet = nmin(left_foot_pt(s, p), left_foot_pt(s, m));
            let f = smin(body_distance_pt(s, p, 1e-4), arms, arm_blend_pt(s, p));
            let f = smin(f, feet, pose.foot_blend);
            smax(f, -(p.z + pose.lift), pose.floor_soft)
        })
        .collect()
}

/// `field` without the arms: the whole belly.
pub fn armless_field(s: &Shape, p: &[DVec3]) -> Vec<f64> {
    let pose = &*s.pose;
    p.iter()
        .map(|&p| {
            let feet = nmin(left_foot_pt(s, p), left_foot_pt(s, p * MIRROR));
            let f = smin(body_distance_pt(s, p, 1e-4), feet, pose.foot_blend);
            smax(f, -(p.z + pose.lift), pose.floor_soft)
        })
        .collect()
}

// ---------------------------------------------------------------- weight

/// Points moved with the body's sections from weight 0 to `w`: x and the depth about the section's centre scaled.
pub fn section_map(s: &Shape, p: &[DVec3], w: f64) -> Vec<DVec3> {
    p.iter()
        .map(|&p| {
            let (fx, fy, yc, yc_w) = weight_section_pt(s, p.z, w);
            DVec3::new(p.x * fx, yc_w + (p.y - yc) * fy, p.z)
        })
        .collect()
}

/// `f` over `p` shifted by +-eps along each axis: `(f(p+d) - f(p-d)) / (2 eps)` (the source's `gradient`, eps 5e-4).
pub fn gradient(f: &Field, p: &[DVec3], eps: f64) -> Vec<DVec3> {
    let axis = |d: DVec3| {
        let (a, b): (Vec<DVec3>, Vec<DVec3>) = p.iter().map(|&p| (p + d, p - d)).unzip();
        let (fa, fb) = (par_eval(f, &a), par_eval(f, &b));
        fa.iter()
            .zip(&fb)
            .map(|(a, b)| (a - b) / (2.0 * eps))
            .collect::<Vec<f64>>()
    };
    let (gx, gy, gz) = (
        axis(DVec3::X * eps),
        axis(DVec3::Y * eps),
        axis(DVec3::Z * eps),
    );
    (0..p.len())
        .map(|i| DVec3::new(gx[i], gy[i], gz[i]))
        .collect()
}

/// Newton steps along `f`'s gradient (only along `axes`) until `f(points) = level` (eps 2e-4).
pub fn settle_on(
    points: &[DVec3],
    f: &Field,
    level: &[f64],
    axes: [bool; 3],
    steps: usize,
) -> Vec<DVec3> {
    let mask = DVec3::new(
        axes[0] as u8 as f64,
        axes[1] as u8 as f64,
        axes[2] as u8 as f64,
    );
    let mut p = points.to_vec();
    for _ in 0..steps {
        let g = gradient(f, &p, 2e-4);
        let v = par_eval(f, &p);
        for i in 0..p.len() {
            let g = g[i] * mask;
            p[i] -= g * ((v[i] - level[i]) / nmax(g.dot(g), 1e-12));
        }
    }
    p
}

/// An arm or leg path at some weight, with each point's thickness factor.
pub struct LimbPath {
    pub points: Vec<DVec3>,
    pub k: Vec<f64>,
}

pub struct Limbs {
    pub arm: LimbPath,
    pub foot: LimbPath,
}

/// The image-left arm (shoulder, elbow, wrist, mitten centre) and leg (hip, knee, foot centre) at weight `w`.
pub fn limb_paths(s: &Shape, w: f64) -> Limbs {
    let sw = s.with_weight(w);
    let (shape, a) = (s.weight_shape(w), w.abs());
    let k = |f: f64| if w != 0.0 { 1.0 + a * (f - 1.0) } else { 1.0 };
    let (k_arm, k_hand, k_leg) = (k(shape.arm), k(shape.hand), k(shape.leg));
    Limbs {
        arm: LimbPath {
            points: sw.arm.iter().map(|&(c, _)| c).chain([sw.hand.0]).collect(),
            k: sw.arm.iter().map(|_| k_arm).chain([k_hand]).collect(),
        },
        foot: LimbPath {
            points: sw.leg.iter().map(|&(c, _)| c).chain([sw.foot.0]).collect(),
            k: vec![k_leg; sw.leg.len() + 1],
        },
    }
}

/// For each point, the segment of the polyline nearest to it and where on it (0..1).
pub fn along_path(q: &[DVec3], line: &[DVec3]) -> (Vec<usize>, Vec<f64>) {
    let (mut best, mut seg, mut par) = (
        vec![f64::INFINITY; q.len()],
        vec![0; q.len()],
        vec![0.0; q.len()],
    );
    for (i, w) in line.windows(2).enumerate() {
        let ab = w[1] - w[0];
        for (j, &q) in q.iter().enumerate() {
            let t = clip((q - w[0]).dot(ab) / ab.dot(ab), 0.0, 1.0);
            let d = (q - (w[0] + ab * t)).length();
            if d < best[j] {
                (best[j], seg[j], par[j]) = (d, i, t);
            }
        }
    }
    (seg, par)
}

/// Where points of the surface (weight 0) go at weight `w`, before snapping onto it: with the body's sections, or
/// with the nearest limb's path, blended by the parts' shares (softer than the vertex groups', so the move is smooth).
pub fn weight_prewarp(s: &Shape, p: &[DVec3], w: f64, parts: &[Part]) -> Vec<DVec3> {
    let s0 = s.with_weight(0.0);
    let d = part_distances(&s0, p, parts);
    let nearest: Vec<f64> = (0..p.len())
        .map(|i| d.iter().fold(f64::INFINITY, |m, d| nmin(m, d[i])))
        .collect();
    let soft = s.common.weight_softness;
    let share: Vec<Vec<f64>> = d
        .iter()
        .map(|d| {
            d.iter()
                .zip(&nearest)
                .map(|(d, n)| (-(d - n) / soft).exp())
                .collect()
        })
        .collect();
    let (before, after) = (limb_paths(s, 0.0), limb_paths(s, w));
    let moved: Vec<Vec<DVec3>> = parts
        .iter()
        .map(|&part| {
            if part == Part::Body {
                return section_map(&s0, p, w);
            }
            let (b, a) = if matches!(part, Part::ArmL | Part::ArmR) {
                (&before.arm, &after.arm)
            } else {
                (&before.foot, &after.foot)
            };
            let mirror = if matches!(part, Part::ArmR | Part::FootR) {
                MIRROR
            } else {
                DVec3::ONE
            };
            let q: Vec<DVec3> = p.iter().map(|&p| p * mirror).collect();
            let (seg, t) = along_path(&q, &b.points);
            (0..p.len())
                .map(|i| {
                    let (g, t) = (seg[i], t[i]);
                    let c0 = b.points[g] + (b.points[g + 1] - b.points[g]) * t;
                    let c1 = a.points[g] + (a.points[g + 1] - a.points[g]) * t;
                    let scale = a.k[g] + t * (a.k[g + 1] - a.k[g]);
                    (c1 + (q[i] - c0) * scale) * mirror
                })
                .collect()
        })
        .collect();
    (0..p.len())
        .map(|i| {
            let total = share.iter().fold(0.0, |t, s| t + s[i]);
            let mut acc = DVec3::ZERO;
            for (m, s) in moved.iter().zip(&share) {
                acc += m[i] * (s[i] / total);
            }
            acc
        })
        .collect()
}

/// Points on the surface `f = 0`, or on a level of it (a shell), where they are at weight `w`: `weight_prewarp`, then
/// along `f`'s gradient back to the level they had. `f` reads the shape it is given, so it is evaluated at weight 0
/// first and at `w` after.
pub fn weight_snap(s: &Shape, p: &[DVec3], w: f64, f: &ShapeField, parts: &[Part]) -> Vec<DVec3> {
    let s0 = s.with_weight(0.0);
    let level = f(&s0, p);
    let q = weight_prewarp(s, p, w, parts);
    let sw = s.with_weight(w);
    settle_on(&q, &|p| f(&sw, p), &level, [true; 3], 6)
}

/// y of the front surface of `f` seen along +y at (x, z), by bisection from in front of the body to its axis.
pub fn front_y(s: &Shape, x: &[f64], z: &[f64], f: &ShapeField, steps: usize) -> Vec<f64> {
    let c = &*s.common;
    let mut lo = vec![-1.0; x.len()];
    let mut hi: Vec<f64> = z
        .iter()
        .map(|&z| c.body_axis_y[0] + c.body_axis_y[1] * clip(z, 0.0, s.pose.body_top))
        .collect();
    for _ in 0..steps {
        let mid: Vec<f64> = lo.iter().zip(&hi).map(|(l, h)| (l + h) / 2.0).collect();
        let pts: Vec<DVec3> = (0..x.len())
            .map(|i| DVec3::new(x[i], mid[i], z[i]))
            .collect();
        let v = par_eval(&|p| f(s, p), &pts);
        for i in 0..x.len() {
            if v[i] < 0.0 {
                hi[i] = mid[i];
            } else {
                lo[i] = mid[i];
            }
        }
    }
    lo.iter().zip(&hi).map(|(l, h)| (l + h) / 2.0).collect()
}

/// Face parts (stickers, eye domes) at weight `w`: seen from the front they stay where they are, at their size, moved in
/// depth by as much as the face in front of them moved. With `cheeks` they also ride on the cheeks, moving out or in with
/// the face's width. `f` is the field the front surface is read from (the source's default is `field`).
pub fn face_shift(s: &Shape, p: &[DVec3], w: f64, cheeks: bool, f: &ShapeField) -> Vec<DVec3> {
    let (mut x, z): (Vec<f64>, Vec<f64>) = p.iter().map(|p| (p.x, p.z)).unzip();
    let s0 = s.with_weight(0.0);
    let y0 = front_y(&s0, &x, &z, f, 40);
    if cheeks {
        for (x, &z) in x.iter_mut().zip(&z) {
            *x *= weight_section_pt(&s0, z, w).0;
        }
    }
    let y1 = front_y(&s.with_weight(w), &x, &z, f, 40);
    (0..p.len())
        .map(|i| DVec3::new(x[i], p[i].y + y1[i] - y0[i], z[i]))
        .collect()
}

// ---------------------------------------------------------------- surface extraction

/// The most grid points surface_nets meshes (~4 GB of values, index and sign); the largest real grid has ~10M.
const MAX_GRID: f64 = 3e8;

/// Quad mesh of `f`'s zero set over a grid of `step` spacing: one vertex per sign-changing cell, one quad per crossing
/// edge (quads face the outside). The grid is `arange(lo, hi + step, step)` per axis, as numpy builds it.
pub fn surface_nets(f: &Field, bounds: [(f64, f64); 3], step: f64) -> (Vec<DVec3>, Vec<[u32; 4]>) {
    // the point counts arange will make, checked before anything is allocated
    let counts = bounds.map(|(lo, hi)| (((hi + step) - lo) / step).ceil());
    if !step.is_finite() || step <= 0.0 || counts.iter().any(|n| !n.is_finite() || *n < 2.0) {
        crate::bad_input(format!(
            "surface_nets: no grid from bounds {bounds:?} and step {step}"
        ));
    }
    if counts.iter().product::<f64>() > MAX_GRID {
        crate::bad_input(format!(
            "surface_nets: a grid of {:.0} points (bounds {bounds:?}, step {step}) is over the {MAX_GRID:.0} limit",
            counts.iter().product::<f64>()
        ));
    }
    let axes = bounds.map(|(lo, hi)| arange(lo, hi + step, step));
    let [nx, ny, nz] = [axes[0].len(), axes[1].len(), axes[2].len()];
    let at = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    // evaluated a slab of x planes (~1M points) at a time: the field is pointwise, so the values are the same as one
    // batch, but the grid's points and the field's temporaries never all exist at once
    let slab = ((1 << 20) / (ny * nz)).max(1);
    let mut values = Vec::with_capacity(nx * ny * nz);
    for xs in axes[0].chunks(slab) {
        let mut grid = Vec::with_capacity(xs.len() * ny * nz);
        for &x in xs {
            for &y in &axes[1] {
                for &z in &axes[2] {
                    grid.push(DVec3::new(x, y, z));
                }
            }
        }
        values.extend(par_eval(f, &grid));
    }
    let inside: Vec<bool> = values.iter().map(|&v| v < 0.0).collect();
    // corner c of a cell: (c & 1, c >> 1 & 1, c >> 2)
    let corner = |c: usize| [c & 1, c >> 1 & 1, c >> 2];
    let cell_at = |i: usize, j: usize, k: usize| (i * (ny - 1) + j) * (nz - 1) + k;
    let mut cell_index = vec![-1i32; (nx - 1) * (ny - 1) * (nz - 1)];
    let mut verts = Vec::new();
    let lo = DVec3::new(bounds[0].0, bounds[1].0, bounds[2].0);
    let as_vec = |c: [usize; 3]| DVec3::new(c[0] as f64, c[1] as f64, c[2] as f64);
    for i in 0..nx - 1 {
        for j in 0..ny - 1 {
            for k in 0..nz - 1 {
                let count = (0..8)
                    .filter(|&c| {
                        let o = corner(c);
                        inside[at(i + o[0], j + o[1], k + o[2])]
                    })
                    .count();
                if count == 0 || count == 8 {
                    continue;
                }
                cell_index[cell_at(i, j, k)] = verts.len() as i32;
                let vals: [f64; 8] = std::array::from_fn(|c| {
                    let o = corner(c);
                    values[at(i + o[0], j + o[1], k + o[2])]
                });
                let (mut total, mut hits) = (DVec3::ZERO, 0.0);
                for a in 0..8 {
                    for b in a + 1..8 {
                        let (ca, cb) = (corner(a), corner(b));
                        if (0..3).map(|d| ca[d].abs_diff(cb[d])).sum::<usize>() != 1 {
                            continue;
                        }
                        let (va, vb) = (vals[a], vals[b]);
                        if (va < 0.0) != (vb < 0.0) {
                            let t = va / (va - vb);
                            let (pa, pb) = (as_vec(ca), as_vec(cb));
                            total += pa + (pb - pa) * t;
                            hits += 1.0;
                        }
                    }
                }
                verts.push(lo + step * (as_vec([i, j, k]) + total / hits));
            }
        }
    }
    // For an edge along axis a, the four cells around it, ordered so the quad faces +a.
    const RINGS: [[[i64; 3]; 4]; 3] = [
        [[0, -1, -1], [0, 0, -1], [0, 0, 0], [0, -1, 0]],
        [[-1, 0, -1], [-1, 0, 0], [0, 0, 0], [0, 0, -1]],
        [[-1, -1, 0], [0, -1, 0], [0, 0, 0], [-1, 0, 0]],
    ];
    let shape = [nx, ny, nz];
    let mut quads = Vec::new();
    for (axis, ring) in RINGS.iter().enumerate() {
        let range = |a: usize| {
            if a == axis {
                0..shape[a] - 1
            } else {
                1..shape[a] - 1
            }
        };
        for i in range(0) {
            for j in range(1) {
                for k in range(2) {
                    let mut up = [i, j, k];
                    up[axis] += 1;
                    let (lo_in, hi_in) = (inside[at(i, j, k)], inside[at(up[0], up[1], up[2])]);
                    if lo_in == hi_in {
                        continue;
                    }
                    let mut q = [0u32; 4];
                    for (c, off) in ring.iter().enumerate() {
                        let id = cell_index[cell_at(
                            (i as i64 + off[0]) as usize,
                            (j as i64 + off[1]) as usize,
                            (k as i64 + off[2]) as usize,
                        )];
                        assert!(id >= 0, "surface_nets: edge without a surface cell");
                        q[c] = id as u32;
                    }
                    if !lo_in {
                        q.reverse();
                    }
                    quads.push(q);
                }
            }
        }
    }
    (verts, quads)
}

/// Sum of each vertex's edge neighbours' values and the neighbour counts, in the source's `np.add.at` order.
fn neighbour_sums<T: Copy + std::ops::AddAssign>(
    values: &[T],
    faces: &[[u32; 4]],
    zero: T,
) -> (Vec<T>, Vec<f64>) {
    let mut total = vec![zero; values.len()];
    let mut degree = vec![0.0; values.len()];
    for i in 0..4 {
        for f in faces {
            let (a, b) = (f[i] as usize, f[(i + 1) % 4] as usize);
            total[a] += values[b];
            degree[a] += 1.0;
        }
        for f in faces {
            let (a, b) = (f[i] as usize, f[(i + 1) % 4] as usize);
            total[b] += values[a];
            degree[b] += 1.0;
        }
    }
    (total, degree)
}

/// Average of each vertex's edge neighbours on a quad mesh, for per-vertex vectors.
pub fn neighbour_mean_v3(values: &[DVec3], faces: &[[u32; 4]]) -> Vec<DVec3> {
    let (t, d) = neighbour_sums(values, faces, DVec3::ZERO);
    t.iter().zip(&d).map(|(t, d)| *t / *d).collect()
}

/// Average of each vertex's edge neighbours on a quad mesh, for per-vertex scalars.
pub fn neighbour_mean(values: &[f64], faces: &[[u32; 4]]) -> Vec<f64> {
    let (t, d) = neighbour_sums(values, faces, 0.0);
    t.iter().zip(&d).map(|(t, d)| t / d).collect()
}

/// Pull vertices onto the exact surface, evening out the spacing between pulls.
pub fn snap_to_field(verts: &[DVec3], faces: &[[u32; 4]], f: &Field, rounds: usize) -> Vec<DVec3> {
    let mut v = verts.to_vec();
    for r in 0..rounds {
        for _ in 0..3 {
            let g = gradient(f, &v, 5e-4);
            let d = par_eval(f, &v);
            for i in 0..v.len() {
                v[i] -= g[i] * (d[i] / nmax(g[i].dot(g[i]), 1e-12));
            }
        }
        if r + 1 < rounds {
            let m = neighbour_mean_v3(&v, faces);
            for i in 0..v.len() {
                v[i] = v[i] + (m[i] - v[i]) * 0.5;
            }
        }
    }
    v
}

/// Ambient occlusion from the field itself: how much the surface around a point closes in (1 = open, 0 = closed).
pub fn crease_shade(s: &Shape, f: &Field, verts: &[DVec3], faces: &[[u32; 4]]) -> Vec<f64> {
    let c = &*s.common;
    let normals: Vec<DVec3> = gradient(f, verts, 5e-4)
        .iter()
        .map(|g| *g / g.length())
        .collect();
    let mut occ = vec![0.0; verts.len()];
    for (i, &step) in c.ao_steps.iter().enumerate() {
        let q: Vec<DVec3> = verts
            .iter()
            .zip(&normals)
            .map(|(v, n)| *v + *n * step)
            .collect();
        let d = par_eval(f, &q);
        let w = 0.5f64.powi(i as i32);
        for j in 0..q.len() {
            let d = nmin(d[j], (q[j].z + s.pose.lift) / c.ao_ground);
            occ[j] += nmax(step - d, 0.0) / step * w;
        }
    }
    for _ in 0..c.ao_blur {
        let m = neighbour_mean(&occ, faces);
        for j in 0..occ.len() {
            occ[j] = 0.5 * (occ[j] + m[j]);
        }
    }
    occ.iter()
        .map(|o| clip(1.0 - c.ao_strength * o / 2.0, 0.0, 1.0))
        .collect()
}
