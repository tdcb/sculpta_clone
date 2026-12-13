//! Props that ride a rig's hands: bones placed every frame from where the hands, the head and the root are (a bowl and a
//! spoon in two fists, a capsule in one, a cookie pinched or broken in two, crumbs that fall to a lap, a pill tossed and
//! caught). A clip lists its props as `props: [{kind, ...}]`; each carries its own time expressions (visibility keys,
//! directions) and numbers, the recipes' `prop_rig` names the bones every prop reads. The crate knows no prop by name.
//!
//! Kinds: `meal` (a holder, a utensil and a bite on its tip), `capsule` (one long part at a hand, along a direction key; with
//! `at`: its centre `at` from the palm; with `toss`: it leaves the hand on a ballistic arc to a catch), `snack` (a flat disc held
//! at a rim, and crumbs that fall to a body part, settle, are swept and drop away), `share` (a disc between the palms and two
//! halves, one per hand).
use super::clip::Clip;
use super::expr::{self, Val};
use super::rig::{Pose, Rig};
use super::sim::to_euler_compat;
use glam::{DMat3, DMat4, DQuat, DVec3};
use serde_json::Value;
use std::collections::HashMap;

/// The bones every prop reads, and the palm points of the two hands (rig.json `palms`).
pub struct Ctx {
    root: usize,
    head: usize,
    hand: [usize; 2],
    palm: [DVec3; 2],
    leg: Option<usize>,
}

impl Ctx {
    pub fn parse(rig: &Rig, v: &Value) -> Result<Ctx, String> {
        let s = |k: &str| v[k].as_str().ok_or_else(|| format!("recipes prop_rig.{k}"));
        let hands = [s("hand_l")?, s("hand_r")?];
        let palm = |h: &str| -> Result<DVec3, String> {
            let p = rig.json["palms"][h]
                .as_array()
                .filter(|a| a.len() == 3 && a.iter().all(Value::is_number))
                .ok_or_else(|| format!("rig.json: no 3-number palm for {h}"))?;
            Ok(DVec3::new(
                p[0].as_f64().unwrap_or(0.0),
                p[1].as_f64().unwrap_or(0.0),
                p[2].as_f64().unwrap_or(0.0),
            ))
        };
        Ok(Ctx {
            root: rig.bone(s("root")?)?,
            head: rig.bone(s("head")?)?,
            hand: [rig.bone(hands[0])?, rig.bone(hands[1])?],
            palm: [palm(hands[0])?, palm(hands[1])?],
            leg: match v["leg"].as_str() {
                Some(l) => Some(rig.bone(l)?),
                None => None,
            },
        })
    }
}

/// What placing a clip's props found out: beats to merge into the clip's info (`beats.<name>`), the moment crumbs lie still.
#[derive(Default)]
pub struct Placed {
    pub beats: Vec<(String, f64)>,
    pub settled: Option<f64>,
}

type World = HashMap<usize, DMat4>;

fn vec3(a: &[f64]) -> DVec3 {
    DVec3::new(a[0], a[1], a[2])
}

fn num(v: &Value, k: &str) -> Result<f64, String> {
    v[k].as_f64()
        .ok_or_else(|| format!("prop: no number '{k}'"))
}

fn num3(v: &Value, k: &str) -> Result<DVec3, String> {
    let a = v[k]
        .as_array()
        .filter(|a| a.len() == 3 && a.iter().all(Value::is_number));
    a.map(|a| {
        DVec3::new(
            a[0].as_f64().unwrap_or(0.0),
            a[1].as_f64().unwrap_or(0.0),
            a[2].as_f64().unwrap_or(0.0),
        )
    })
    .ok_or_else(|| format!("prop: no 3-vector '{k}'"))
}

fn bone(rig: &Rig, v: &Value, k: &str) -> Result<usize, String> {
    rig.bone(
        v[k].as_str()
            .ok_or_else(|| format!("prop: no bone name '{k}'"))?,
    )
}

fn ex(v: &Value, k: &str, t: &[f64]) -> Result<Val, String> {
    match v.get(k) {
        Some(e) => expr::eval(e, t),
        None => Err(format!("prop: no expression '{k}'")),
    }
}

/// A per-sample vector: `vec3` reads three components of every row.
fn ex3(v: &Value, k: &str, t: &[f64]) -> Result<Val, String> {
    let x = ex(v, k, t)?;
    if x.d < 3 {
        return Err(format!("prop: '{k}' needs 3 components, has {}", x.d));
    }
    Ok(x)
}

/// Matrix3 @ v with the head's (or the root's) turn, scale and all.
fn turn_of(rig: &Rig, world: &World, b: usize) -> DMat3 {
    DMat3::from_mat4(world[&b] * rig.bones[b].rest_inv)
}

/// Writes the bones: the matrix of a part (columns: right, up, face; scaled by `s`) into a bone's local keys.
struct Putter<'a> {
    rig: &'a Rig,
    root: usize,
    previous: HashMap<usize, [f64; 3]>,
}

impl Putter<'_> {
    /// `local` decomposed as Blender's `Matrix.decompose`, the Euler angles near the last frame's of this bone.
    fn set(&mut self, pose: &mut Pose, b: usize, i: usize, local: DMat4) {
        let cols = [0, 1, 2].map(|j| local.col(j).truncate());
        let scale = cols.map(|c| c.length());
        let q = DQuat::from_mat3(&DMat3::from_cols(
            cols[0] / scale[0],
            cols[1] / scale[1],
            cols[2] / scale[2],
        ))
        .normalize();
        let e = to_euler_compat(q, self.previous.get(&b).copied());
        self.previous.insert(b, e);
        let bp = &mut pose.bones[b];
        bp.loc[i] = local.w_axis.truncate().to_array();
        bp.rot[i] = e.map(f64::to_degrees);
        bp.scale[i] = scale;
    }

    fn to_local(&self, world: &World, b: usize, m: DMat4) -> DMat4 {
        (world[&self.root] * self.rig.bones[self.root].rest_inv * self.rig.bones[b].rest).inverse()
            * m
    }

    /// A part standing along `up`, its face towards `hint` (made square to `up`), at `origin`, scaled `s`.
    /// Returns the part's matrix (as Python's `put`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the reference function it ports"
    )]
    fn put(
        &mut self,
        world: &World,
        pose: &mut Pose,
        i: usize,
        b: usize,
        origin: DVec3,
        up: DVec3,
        hint: DVec3,
        s: f64,
        fallback: Option<DVec3>,
    ) -> DMat4 {
        let up = up.normalize();
        let mut face = hint - up * hint.dot(up);
        face = if fallback.is_none() || face.length() > 1e-4 {
            face.normalize()
        } else {
            fallback.unwrap_or(DVec3::Z).normalize()
        };
        let m = DMat4::from_cols(
            (up.cross(face) * s).extend(0.0),
            (up * s).extend(0.0),
            (face * s).extend(0.0),
            origin.extend(1.0),
        );
        let local = self.to_local(world, b, m);
        self.set(pose, b, i, local);
        m
    }
}

fn hold_place(pose: &mut Pose, b: usize, lo: usize, hi: usize, from: usize, kinds: &[usize]) {
    // frames lo..hi take the keys of frame `from` (loc = 0, rot = 1)
    for &k in kinds {
        let bp = &mut pose.bones[b];
        for i in lo..hi {
            if k == 0 {
                bp.loc[i] = bp.loc[from];
            } else {
                bp.rot[i] = bp.rot[from];
            }
        }
    }
}

/// Place every prop of `clip` on `pose` at the frames `t`.
pub fn place(
    clip: &Clip,
    rig: &Rig,
    ctx: &Ctx,
    pose: &mut Pose,
    t: &[f64],
) -> Result<Placed, String> {
    let mut out = Placed::default();
    for p in &clip.props {
        let r = match p["kind"].as_str() {
            Some("meal") => meal(rig, ctx, p, pose, t),
            Some("capsule") => capsule(rig, ctx, p, pose, t, &mut out),
            Some("snack") => snack(rig, ctx, p, pose, t, &mut out),
            Some("share") => share(rig, ctx, p, pose, t),
            k => Err(format!("prop kind {k:?}")),
        };
        r.map_err(|e| format!("clip {}: {e}", clip.name))?;
    }
    Ok(out)
}

fn putter<'a>(rig: &'a Rig, ctx: &Ctx) -> Putter<'a> {
    Putter {
        rig,
        root: ctx.root,
        previous: HashMap::new(),
    }
}

fn all_bones(rig: &Rig) -> Vec<usize> {
    (0..rig.bones.len()).collect()
}

/// A bowl at one palm, a utensil gripped at the other along a direction key, a bite on the utensil's tip (or falling off).
fn meal(rig: &Rig, ctx: &Ctx, p: &Value, pose: &mut Pose, t: &[f64]) -> Result<(), String> {
    let (holder, tool, tip_bone) = (
        bone(rig, p, "holder")?,
        bone(rig, p, "tool")?,
        bone(rig, p, "tip")?,
    );
    let (show, holder_at, holder_up, dir, bite) = (
        ex(p, "show", t)?,
        ex3(p, "holder_at", t)?,
        ex3(p, "holder_up", t)?,
        ex3(p, "dir", t)?,
        ex(p, "bite", t)?,
    );
    // the tip's offset from the tool's origin in the tool bone's axes
    let tip = num3(p, "tip_at")?;
    let drop = p.get("drop").filter(|d| !d.is_null());
    let all = all_bones(rig);
    let mut put = putter(rig, ctx);
    for i in 0..t.len() {
        let world = rig.forward(pose, i, &all);
        let turn = turn_of(rig, &world, ctx.head);
        let s = show.row(i)[0];
        let back = turn * DVec3::new(0.0, -1.0, 0.0);
        let palm_l = world[&ctx.hand[0]].transform_point3(ctx.palm[0]);
        let palm_r = world[&ctx.hand[1]].transform_point3(ctx.palm[1]);
        put.put(
            &world,
            pose,
            i,
            holder,
            palm_l + turn * vec3(holder_at.row(i)),
            turn * vec3(holder_up.row(i)),
            back,
            s,
            Some(back),
        );
        let m = put.put(
            &world,
            pose,
            i,
            tool,
            palm_r,
            turn * vec3(dir.row(i)),
            turn * DVec3::Z,
            s,
            Some(back),
        );
        let fall = match drop {
            Some(d) => {
                let (at, g) = (num(d, "at")?, num(d, "g")?);
                let z = if t[i] < at + 0.2 {
                    -0.5 * g * (t[i] - at).max(0.0).powi(2)
                } else if t[i] < at + 0.25 {
                    -0.5 * g * 0.04
                } else {
                    0.0
                };
                turn * DVec3::new(0.0, 0.0, z)
            }
            None => DVec3::ZERO,
        };
        let m3 = DMat3::from_mat4(m);
        put.put(
            &world,
            pose,
            i,
            tip_bone,
            m.transform_point3(tip) + fall,
            m3.col(1),
            m3.col(2),
            bite.row(i)[0],
            None,
        );
    }
    Ok(())
}

/// A long part at one hand, along `dir`; plain (a fixed offset beyond the palm), `at` (its centre `at(t)` from the palm), or
/// tossed (`toss`: from the release frame on, a ballistic arc to a catch at a head-frame point).
fn capsule(
    rig: &Rig,
    ctx: &Ctx,
    p: &Value,
    pose: &mut Pose,
    t: &[f64],
    out: &mut Placed,
) -> Result<(), String> {
    let b = bone(rig, p, "bone")?;
    let hidden = rig.hidden_scale;
    let (show, dir) = (ex(p, "show", t)?, ex3(p, "dir", t)?);
    let at = if p.get("at").is_some() {
        Some(ex3(p, "at", t)?)
    } else {
        None
    };
    let (hold, front) = if at.is_some() {
        (0.0, 0.0)
    } else {
        (num(p, "hold")?, num(p, "front")?)
    };
    let all = all_bones(rig);
    let n = t.len();
    let mut put = putter(rig, ctx);
    let mut shown = vec![false; n];
    for i in 0..n {
        let world = rig.forward(pose, i, &all);
        let turn = turn_of(rig, &world, ctx.head);
        let up = (turn * vec3(dir.row(i))).normalize();
        let hint = turn
            * if at.is_some() {
                DVec3::Z
            } else {
                DVec3::new(0.0, -1.0, 0.0)
            };
        let s = show.row(i)[0];
        let palm = world[&ctx.hand[1]].transform_point3(ctx.palm[1]);
        let origin = match &at {
            Some(a) => palm + turn * vec3(a.row(i)),
            None => palm + up * hold + turn * DVec3::new(0.0, -front, 0.0),
        };
        put.put(&world, pose, i, b, origin, up, hint, s, None);
        shown[i] = s > hidden * 1.01;
    }
    let seen: Vec<usize> = (0..n).filter(|&i| shown[i]).collect();
    let (Some(&first), Some(&last)) = (seen.first(), seen.last()) else {
        return Ok(());
    };
    if at.is_some() {
        // a hidden part holds still: before and after, the first and last shown place
        hold_place(pose, b, 0, first, first, &[0, 1]);
        hold_place(pose, b, last + 1, n, last, &[0, 1]);
    } else {
        // hidden it holds still (scale stays hidden), the first and last frames at rest
        hold_place(pose, b, 1, first, first, &[0, 1]);
        hold_place(pose, b, last + 1, n - 1, last, &[0, 1]);
        let bp = &mut pose.bones[b];
        for k in [0, n - 1] {
            bp.loc[k] = [0.0; 3];
            bp.rot[k] = [0.0; 3];
        }
        for i in 0..n {
            if !shown[i] {
                bp.scale[i] = [hidden; 3];
            }
        }
    }
    if let Some(f) = p.get("toss").filter(|f| !f.is_null()) {
        toss(rig, ctx, p, f, pose, t, &dir, out)?;
    }
    Ok(())
}

/// After the capsule is in her hand: from the release frame it flies a parabola to its leading end at the catch point on the
/// `tip_in` frame, turning to the catch axis plus whole turns; hidden after that, it holds one place just inside.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the reference function it ports"
)]
fn toss(
    rig: &Rig,
    ctx: &Ctx,
    p: &Value,
    f: &Value,
    pose: &mut Pose,
    t: &[f64],
    dir: &Val,
    out: &mut Placed,
) -> Result<(), String> {
    let b = bone(rig, p, "bone")?;
    let (fps, hidden) = (rig.fps, rig.hidden_scale);
    let (rel, tip_in) = (num(f, "release")?, num(f, "tip_in")?);
    if !(rel.is_finite() && rel >= 0.0 && tip_in.is_finite() && tip_in >= 0.0) {
        return Err(format!(
            "prop toss: release {rel} and tip_in {tip_in} must be times of zero or more"
        ));
    }
    let (i0, i1) = (
        (rel * fps).round() as usize,
        (tip_in * fps).round() as usize,
    );
    if i0 >= i1 || i1 >= t.len() {
        return Err(format!(
            "prop toss: release {rel} s (frame {i0}) must come before tip_in {tip_in} s (frame {i1}), inside the clip ({} frames)",
            t.len()
        ));
    }
    let (hold, front, length, g_mag, turns) = (
        num(p, "hold")?,
        num(p, "front")?,
        num(f, "length")?,
        num(f, "g")?,
        num(f, "turns")?,
    );
    let all = all_bones(rig);
    let w0 = rig.forward(pose, i0, &all);
    let turn0 = turn_of(rig, &w0, ctx.head);
    let up0 = (turn0 * vec3(dir.row(i0))).normalize();
    let hint = turn0 * DVec3::new(0.0, -1.0, 0.0);
    let face0 = (hint - up0 * hint.dot(up0)).normalize();
    let r0 = DMat3::from_cols(up0.cross(face0), up0, face0);
    let p0 = w0[&ctx.hand[1]].transform_point3(ctx.palm[1])
        + up0 * hold
        + turn0 * DVec3::new(0.0, -front, 0.0);
    let w1 = rig.forward(pose, i1, &all);
    let head1 = w1[&ctx.head] * rig.bones[ctx.head].rest_inv;
    let axis = (DMat3::from_mat4(head1) * num3(f, "axis")?).normalize();
    let c1 = head1.transform_point3(num3(f, "tip")?) + axis * length / 2.0;
    let tf = (i1 - i0) as f64 / fps;
    let g = DVec3::new(0.0, 0.0, -g_mag);
    let v = (c1 - p0) / tf - g * (tf / 2.0);
    let align = DQuat::from_rotation_arc(up0, axis);
    let (e0, scale0) = (pose.bones[b].rot[i0], pose.bones[b].scale[i0]);
    let mut put = putter(rig, ctx);
    put.previous.insert(b, e0.map(f64::to_radians));
    out.beats.push((
        "peak".into(),
        crate::clips::bake::round_to(rel + v.z / g_mag, 3),
    ));
    for i in i0 + 1..t.len() - 1 {
        let dt = (t[i] - t[i0]).min(tf + 1.0 / fps); // hidden after the catch: one step on, still
        let u = dt / tf;
        let spin = DQuat::from_axis_angle(DVec3::Y, -2.0 * std::f64::consts::PI * turns * u);
        let rot = spin * DQuat::IDENTITY.slerp(align, u.min(1.0));
        let mut m = DMat4::from_mat3(DMat3::from_quat(rot) * r0);
        m.w_axis = (p0 + v * dt + g * (dt * dt / 2.0)).extend(1.0);
        let world = rig.forward(pose, i, &all);
        let local = put.to_local(&world, b, m);
        put.set(pose, b, i, local);
        pose.bones[b].scale[i] = if i <= i1 { scale0 } else { [hidden; 3] };
    }
    Ok(())
}

fn min_jerk(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x.powi(3) * (10.0 - 15.0 * x + 6.0 * x * x)
}

/// A disc pinched at its rim by the first hand (`holder`), crumbs that leave its bitten rim, fall to a spot on a body part,
/// bounce, ride it, are swept inwards and drop away.
fn snack(
    rig: &Rig,
    ctx: &Ctx,
    p: &Value,
    pose: &mut Pose,
    t: &[f64],
    out: &mut Placed,
) -> Result<(), String> {
    let (disc, bits) = (bone(rig, p, "disc")?, bone(rig, p, "bits")?);
    let leg = ctx.leg.ok_or("snack: prop_rig.leg")?;
    let hidden = rig.hidden_scale;
    let (show, tilt) = (ex(p, "show", t)?, ex(p, "tilt", t)?);
    let (palm_gap, grip, front, d, thick) = (
        num(p, "palm_gap")?,
        num(p, "grip")?,
        num(p, "front")?,
        num(p, "d")?,
        num(p, "thick")?,
    );
    let bite0 = num(p, "bite_deg")?.to_radians();
    let (drop, swept) = (num(p, "drop")?, num(p, "brush1")?);
    let brush0 = num(p, "brush0")?;
    let (g, lap_at, ahead_k, fall) = (
        num(p, "g")?,
        num3(p, "lap")?,
        num(p, "ahead")?,
        num(p, "fall")?,
    );
    let sweep = num3(p, "sweep")?;
    let bounces: Vec<(f64, f64)> = p["bounce"]
        .as_array()
        .ok_or("snack: bounce")?
        .iter()
        .map(|b| Some((b.get(0)?.as_f64()?, b.get(1)?.as_f64()?)))
        .collect::<Option<_>>()
        .ok_or("snack: bounce needs [a, b] number pairs")?;
    let gone = swept + fall;
    let fps = rig.fps;
    let n = t.len();
    let all = all_bones(rig);
    let mut put = putter(rig, ctx);
    let mut last_rim = DVec3::ZERO;
    // (start, v0, ahead, lap in the leg's frame, land)
    let mut flight: Option<(DVec3, DVec3, DVec3, DVec3, f64)> = None;
    for i in 0..n {
        let world = rig.forward(pose, i, &all);
        let pl = world[&ctx.hand[0]].transform_point3(ctx.palm[0]);
        let head = turn_of(rig, &world, ctx.head);
        let a = tilt.row(i)[0].to_radians();
        let up = (head * DVec3::new(0.0, -a.sin(), a.cos())).normalize();
        let across = (head * DVec3::X).normalize();
        let face = across.cross(up);
        let centre = pl + across * palm_gap + up * grip + face * front;
        put.put(
            &world,
            pose,
            i,
            disc,
            centre,
            up,
            face,
            show.row(i)[0],
            None,
        );
        let rim = centre + (across * bite0.sin() + up * bite0.cos()) * d / 2.0 + face * thick / 2.0;
        if t[i] < drop {
            last_rim = rim;
            continue;
        }
        let rt = turn_of(rig, &world, ctx.root);
        let turn = DMat3::from_cols(
            rt.col(0).normalize(),
            rt.col(1).normalize(),
            rt.col(2).normalize(),
        );
        let legm = world[&leg] * rig.bones[leg].rest_inv;
        if flight.is_none() {
            // they leave the bitten rim with its speed, a little ahead of it
            let start = rim + face * 0.004;
            let v0 = (rim - last_rim) * fps;
            let lap = legm.inverse().transform_point3(lap_at);
            let land =
                drop + (v0.z + (v0.z * v0.z + 2.0 * g * (start.z - lap_at.z).max(1e-4)).sqrt()) / g;
            out.settled = Some(land + bounces.iter().map(|b| b.0).sum::<f64>());
            flight = Some((start, v0, face, lap, land));
        }
        last_rim = rim;
        let Some((start, v0, ahead, lap, land)) = flight else {
            continue;
        };
        let on_lap = legm.transform_point3(lap);
        let mut at;
        if t[i] < land {
            // flying: the disc's swing across, gravity down, eased onto the spot
            let (tau, tt) = (t[i] - drop, land - drop);
            at = start + v0 * tau + (on_lap - start - v0 * tt) * (tau / tt).powi(2);
            let u = tau / tt;
            at += ahead
                * ahead_k
                * (std::f64::consts::FRAC_PI_2 * (u / 0.25).min(1.0)).sin()
                * (1.0 - u.powi(8));
            at.z = start.z + v0.z * tau - 0.5 * g * tau * tau;
        } else {
            at = on_lap;
            let mut hop0 = land;
            for &(dur, h) in &bounces {
                let v = (t[i] - hop0) / dur;
                if 0.0 < v && v < 1.0 {
                    at.z += h * 4.0 * v * (1.0 - v);
                }
                hop0 += dur;
            }
            at += turn * (sweep * min_jerk((t[i] - brush0) / (swept - brush0)));
            if t[i] > swept {
                at.z -= 0.5 * g * (t[i] - swept) * (t[i] - swept);
            }
        }
        let size = if t[i] > swept {
            hidden.max(1.0 - (t[i] - swept) / fall)
        } else {
            1.0
        };
        put.put(
            &world,
            pose,
            i,
            bits,
            at,
            turn.col(2),
            -turn.col(1),
            size,
            None,
        );
    }
    // a hidden prop holds the place where it shows next to: no keys while nobody sees it
    for (b, shown) in [
        (
            disc,
            (0..n)
                .map(|i| show.row(i)[0] > hidden * 1.01)
                .collect::<Vec<_>>(),
        ),
        (bits, (0..n).map(|i| t[i] >= drop && t[i] < gone).collect()),
    ] {
        let (Some(first), Some(last)) = (
            shown.iter().position(|&s| s),
            shown.iter().rposition(|&s| s),
        ) else {
            continue;
        };
        hold_place(pose, b, 0, first, first, &[0, 1]);
        hold_place(pose, b, last + 1, n, last, &[0, 1]);
        for i in 0..n {
            if !shown[i] {
                pose.bones[b].scale[i] = [hidden; 3];
            }
        }
    }
    Ok(())
}

/// A disc between the palms and one half in each hand, held by its rim and turned by the clip's `up` / `face` keys.
fn share(rig: &Rig, ctx: &Ctx, p: &Value, pose: &mut Pose, t: &[f64]) -> Result<(), String> {
    let hidden = rig.hidden_scale;
    let (g, front) = (num(p, "grip")?, num(p, "front")?);
    let all = all_bones(rig);
    let n = t.len();
    let whole = (bone(rig, p, "whole")?, ex(&p["show"], "whole", t)?);
    let halves = [bone(rig, p, "half_l")?, bone(rig, p, "half_r")?];
    let show_half = [ex(&p["show"], "half_l", t)?, ex(&p["show"], "half_r", t)?];
    let up_keys = [ex3(&p["up"], "l", t)?, ex3(&p["up"], "r", t)?];
    let face_keys = [ex3(&p["face"], "l", t)?, ex3(&p["face"], "r", t)?];
    let mut put = putter(rig, ctx);
    let mut shown: Vec<(usize, Vec<bool>)> = vec![
        (whole.0, vec![false; n]),
        (halves[0], vec![false; n]),
        (halves[1], vec![false; n]),
    ];
    for i in 0..n {
        let world = rig.forward(pose, i, &all);
        let turn = turn_of(rig, &world, ctx.head);
        let pl = world[&ctx.hand[0]].transform_point3(ctx.palm[0]);
        let pr = world[&ctx.hand[1]].transform_point3(ctx.palm[1]);
        let across = (pr - pl).normalize();
        let fr = turn * DVec3::new(0.0, -1.0, 0.0);
        let face = (fr - across * fr.dot(across)).normalize();
        let s = whole.1.row(i)[0];
        put.put(
            &world,
            pose,
            i,
            whole.0,
            (pl + pr) / 2.0 + face * front,
            face.cross(across),
            face,
            s,
            None,
        );
        shown[0].1[i] = s > hidden * 1.01;
        for (k, palm) in [pl, pr].into_iter().enumerate() {
            let up = (turn * vec3(up_keys[k].row(i))).normalize();
            let mut face = turn * vec3(face_keys[k].row(i));
            face = (face - up * face.dot(up)).normalize();
            let s = show_half[k].row(i)[0];
            let sign = if k == 1 { g } else { -g };
            put.put(
                &world,
                pose,
                i,
                halves[k],
                palm + (face * front - up.cross(face) * sign) * s,
                up,
                face,
                s,
                None,
            );
            shown[k + 1].1[i] = s > hidden * 1.01;
        }
    }
    // hidden: held where it shows next (or last showed)
    for (b, vis) in &shown {
        let seen: Vec<usize> = (0..n).filter(|&i| vis[i]).collect();
        if seen.is_empty() || seen.len() == n {
            continue;
        }
        for i in (0..n).filter(|&i| !vis[i]) {
            let near = seen[seen.partition_point(|&s| s < i).min(seen.len() - 1)];
            hold_place(pose, *b, i, i + 1, near, &[0, 1]);
        }
    }
    Ok(())
}
