//! Baking one clip: sample every bone and morph weight at the frame rate, add the secondary motion, derive the
//! shoulder-blend weights. What the host's rig and recipes say; nothing here is specific to one character.
use super::clip::Clip;
use super::rig::{BonePose, Rig};
use super::sim;
use glam::{DMat3, DVec3};
use serde_json::Value;
use std::collections::HashMap;

/// Derived morph weights that follow the pose (shoulders that reshape as an arm swings up or the body sits).
pub struct Shoulders {
    pub seat_bone: usize,
    pub seat_scale: f64,
    pub arm_l: usize,
    pub arm_r: usize,
    pub swing: (f64, f64),
    /// target names: sitting, raised left, raised right
    pub targets: [String; 3],
    /// Seated, an arm turned this many degrees (smoothstep range) from its seated rest swaps the seated shoulder for the
    /// raised one; the rest is the image-left upper arm's angles (degrees), the right arm's mirror.
    pub sit_rest: Option<[f64; 3]>,
    pub sit_raise: (f64, f64),
}

impl Shoulders {
    pub fn parse(rig: &Rig, v: &Value) -> Result<Shoulders, String> {
        let s = |k: &str| {
            v[k].as_str()
                .map(String::from)
                .ok_or_else(|| format!("recipes shoulders.{k}"))
        };
        let pair = |k: &str| -> Result<(f64, f64), String> {
            let a = v[k].as_array().filter(|a| a.len() == 2);
            match a.and_then(|a| Some((a[0].as_f64()?, a[1].as_f64()?))) {
                Some(p) => Ok(p),
                None => Err(format!("recipes shoulders.{k}")),
            }
        };
        Ok(Shoulders {
            seat_bone: rig.bone(&s("seat_bone")?)?,
            seat_scale: v["seat_scale"]
                .as_f64()
                .ok_or("recipes shoulders.seat_scale")?,
            arm_l: rig.bone(&s("arm_l")?)?,
            arm_r: rig.bone(&s("arm_r")?)?,
            swing: pair("swing")?,
            targets: [s("sit")?, s("raise_l")?, s("raise_r")?],
            sit_rest: match v.get("sit_rest") {
                None | Some(Value::Null) => None,
                Some(Value::Array(a)) if a.len() == 3 && a.iter().all(Value::is_number) => {
                    Some(std::array::from_fn(|i| a[i].as_f64().unwrap_or(0.0)))
                }
                Some(_) => return Err("recipes shoulders.sit_rest needs 3 numbers".into()),
            },
            sit_raise: if v.get("sit_raise").is_some() {
                pair("sit_raise")?
            } else {
                (88.0, 100.0)
            },
        })
    }
}

pub struct Baked {
    pub name: String,
    pub seconds: f64,
    pub looped: bool,
    pub frames: usize,
    pub times: Vec<f64>,
    /// all bones, rig order
    pub bones: Vec<BonePose>,
    /// morph weights by name; `mesh:target` for one mesh's
    pub morph: HashMap<String, Vec<f64>>,
    /// what placing the clip's held props found out (beats, when crumbs settle)
    pub placed: super::held::Placed,
}

/// 0..1 per frame: how far the upper arm has turned from its seated rest into a raised arm.
fn seated_raise(rot: &[[f64; 3]], rest: [f64; 3], range: (f64, f64)) -> Vec<f64> {
    let home = DMat3::from_quat(super::rig::euler_xyz(rest)).col(1);
    rot.iter()
        .map(|r| {
            let y = DMat3::from_quat(super::rig::euler_xyz(*r)).col(1);
            let turn = y.dot(home).clamp(-1.0, 1.0).acos().to_degrees();
            super::expr::smoothstep(turn, range.0, range.1)
        })
        .collect()
}

fn upper_swing(rot: &[[f64; 3]]) -> Vec<f64> {
    rot.iter()
        .map(|r| {
            let m = DMat3::from_quat(super::rig::euler_xyz(*r));
            m.col(1)[1].clamp(-1.0, 1.0).acos().to_degrees()
        })
        .collect()
}

/// Bake `clip`. `grip_default` is the weight a hand-grip target holds when the clip keys none.
pub struct Extras<'a> {
    pub shoulders: Option<&'a Shoulders>,
    pub cup: Option<&'a super::props::Cup>,
    pub held: Option<&'a super::held::Ctx>,
    pub clamp01: &'a [String],
    pub defaults: &'a HashMap<String, f64>,
}

pub fn bake(clip: &mut Clip, rig: &Rig, ex: &Extras) -> Result<Baked, String> {
    let (shoulders, clamp01, defaults) = (ex.shoulders, ex.clamp01, ex.defaults);
    // every clip's neutral lean, and the springs' bones lean with it
    if rig.face_tilt != 0.0 {
        let face = rig.bone("face")?;
        clip.add_rot(face, [0.0, 0.0, rig.face_tilt]);
        if let Some(sp) = &rig.spring {
            for (name, _) in &sp.bones {
                clip.add_rot(rig.bone(name)?, [0.0, 0.0, rig.face_tilt]);
            }
        }
    }
    let n = crate::fit::size(
        (clip.seconds * rig.fps).round_ties_even(),
        &format!("{} frames", clip.name),
    )? + 1;
    let times: Vec<f64> = (0..n).map(|i| i as f64 / rig.fps).collect();
    let all: Vec<usize> = (0..rig.bones.len()).collect();
    let mut pose = clip.evaluate(rig, &times, &all)?;
    for (b, p) in pose.bones.iter().enumerate() {
        let finite = [&p.loc, &p.rot, &p.scale]
            .iter()
            .all(|a| a.iter().all(|r| r.iter().all(|x| x.is_finite())));
        if !finite {
            return Err(format!(
                "{}: non-finite keys on {} (two keys at one time?)",
                clip.name, rig.bones[b].name
            ));
        }
    }
    for (bone, extra) in sim::leaf_springs(clip, rig, &times)?
        .into_iter()
        .chain(sim::lag_followers(clip, rig, &times)?)
    {
        for i in 0..n {
            for c in 0..3 {
                pose.bones[bone].rot[i][c] += extra[i][c];
            }
        }
    }
    if let Some((bones, lo, hi)) = &clip.hold_outside {
        // a part the host hides outside a window holds frame 0 there (python: t < a - margin or t > b + margin)
        for &b in bones {
            let p = &mut pose.bones[b];
            let first = (p.loc[0], p.rot[0], p.scale[0]);
            for (i, &t) in times.iter().enumerate() {
                if t < *lo || t > *hi {
                    (p.loc[i], p.rot[i], p.scale[i]) = first;
                }
            }
        }
    }
    if let Some(cup) = ex.cup {
        cup.place(clip, rig, &mut pose, &times)?;
    }
    let mut placed = super::held::Placed::default();
    if !clip.props.is_empty() {
        let ctx = ex
            .held
            .ok_or_else(|| format!("{}: props need recipes prop_rig", clip.name))?;
        placed = super::held::place(clip, rig, ctx, &mut pose, &times)?;
    }
    let mut morph = clip.morph(&times)?;
    if let Some(sh) = shoulders {
        let seat: Vec<f64> = if sh.seat_scale != 1.0 {
            pose.bones[sh.seat_bone]
                .scale
                .iter()
                .map(|s| s[0])
                .collect()
        } else {
            vec![1.0; n]
        };
        let sitting: Vec<f64> = seat
            .iter()
            .map(|s| ((s - 1.0) / (sh.seat_scale - 1.0)).clamp(0.0, 1.0))
            .collect();
        let seated = sitting.iter().any(|&s| s > 1e-6);
        // a clip that sits at all keeps the swing-raised shoulders at 0
        let standing = if seated { 0.0 } else { 1.0 };
        let mut up = [vec![0.0; n], vec![0.0; n]];
        if seated {
            let rest = sh.sit_rest.ok_or_else(|| {
                format!(
                    "{}: a seated clip needs recipes shoulders.sit_rest",
                    clip.name
                )
            })?;
            for (k, arm) in [sh.arm_l, sh.arm_r].into_iter().enumerate() {
                let r = if k == 0 {
                    rest
                } else {
                    [rest[0], -rest[1], -rest[2]]
                };
                for (i, w) in seated_raise(&pose.bones[arm].rot, r, sh.sit_raise)
                    .iter()
                    .enumerate()
                {
                    up[k][i] = w * sitting[i];
                }
            }
        }
        // shortcut: one sit_shoulder for both shoulders (as the Python), so raising one arm only would flatten both
        let sit: Vec<f64> = (0..n)
            .map(|i| sitting[i] * (1.0 - up[0][i].max(up[1][i])))
            .collect();
        morph.insert(sh.targets[0].clone(), sit);
        for (k, (arm, target)) in [(sh.arm_l, &sh.targets[1]), (sh.arm_r, &sh.targets[2])]
            .into_iter()
            .enumerate()
        {
            let w = upper_swing(&pose.bones[arm].rot)
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    super::expr::smoothstep(d, sh.swing.0, sh.swing.1) * standing + up[k][i]
                })
                .collect();
            morph.insert(target.clone(), w);
        }
    }
    for (k, v) in morph.iter_mut() {
        if clamp01.iter().any(|c| c == k) {
            v.iter_mut().for_each(|x| *x = x.clamp(0.0, 1.0));
        }
    }
    for (k, d) in defaults {
        morph.entry(k.clone()).or_insert_with(|| vec![*d; n]);
    }
    Ok(Baked {
        name: clip.name.clone(),
        seconds: clip.seconds,
        looped: clip.looped,
        frames: n,
        times,
        bones: pose.bones,
        morph,
        placed,
    })
}

/// Python's `round(x, nd)` on the printed value.
pub fn round_to(x: f64, nd: usize) -> f64 {
    format!("{x:.nd$}").parse().unwrap_or(x)
}

/// Distance helper kept for the diff tool's sampling checks.
pub fn dist(a: DVec3, b: DVec3) -> f64 {
    (a - b).length()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn rig() -> Rig {
        let at = |y: f64| json!([[1, 0, 0, 0], [0, 1, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]]);
        let names = ["root", "seat", "upper_l", "upper_r", "leaf"];
        let bones: Vec<Value> = names
            .iter()
            .enumerate()
            .map(|(i, n)| json!({"name": n, "parent": if i == 0 { Value::Null } else { json!("root") }, "matrix_local": at(i as f64 * 0.1)}))
            .collect();
        Rig::parse(json!({"fps": 10, "hidden_scale": 0.001, "sim_step": 0.01, "loop_warmup": 2, "end_settle": 0.3, "bones": bones}))
            .unwrap()
    }

    fn baked(clip: Value) -> Baked {
        let rig = rig();
        let sh = Shoulders::parse(
            &rig,
            &json!({"seat_bone": "seat", "seat_scale": 1.5, "arm_l": "upper_l", "arm_r": "upper_r", "swing": [20, 60],
                    "sit": "sit", "raise_l": "rl", "raise_r": "rr", "sit_rest": [-60, 0, 0], "sit_raise": [10, 30]}),
        )
        .unwrap();
        let mut c = Clip::parse(&rig, None, &clip, &mut vec![]).unwrap();
        let extras = Extras {
            shoulders: Some(&sh),
            cup: None,
            held: None,
            clamp01: &[],
            defaults: &HashMap::new(),
        };
        bake(&mut c, &rig, &extras).unwrap()
    }

    #[test]
    fn a_seated_arm_turned_from_its_rest_swaps_the_seated_shoulder_for_the_raised_one() {
        // sitting throughout (seat scale 1.5); the left arm rests at -60 degrees pitch and turns 40 more by t = 1
        let b = baked(json!({"name": "c", "seconds": 1.0, "channels": [
            {"bone": "seat", "kind": "scale", "expr": [1.5, 1.5, 1.5]},
            {"bone": "upper_l", "kind": "rot", "expr": {"op": "keys", "keys": [[0, [-60, 0, 0]], [1, [-100, 0, 0]]]}},
            {"bone": "upper_r", "kind": "rot", "expr": [-60, 0, 0]}]}));
        let (sit, rl, rr) = (&b.morph["sit"], &b.morph["rl"], &b.morph["rr"]);
        assert_eq!(
            (sit[0], rl[0], rr[0]),
            (1.0, 0.0, 0.0),
            "at the seated rest"
        );
        // one sit_shoulder for both shoulders: the raised left arm flattens it
        assert!(sit[10].abs() < 1e-12 && (rl[10] - 1.0).abs() < 1e-12 && rr[10] == 0.0);
    }

    #[test]
    fn standing_swing_raises_the_shoulder_and_a_held_part_keeps_frame_zero_outside_its_window() {
        let b = baked(
            json!({"name": "c", "seconds": 1.0, "hold_outside": {"bones": ["leaf"], "window": [0.4, 0.6], "margin": 0.1},
            "channels": [
            {"bone": "upper_r", "kind": "rot", "expr": [0, 0, -90]},
            {"bone": "leaf", "kind": "rot", "expr": {"op": "keys", "keys": [[0, [0, 0, 5]], [1, [0, 0, 25]]]}}]}),
        );
        assert_eq!(
            (b.morph["sit"][3], b.morph["rl"][3], b.morph["rr"][3]),
            (0.0, 0.0, 1.0)
        );
        let leaf = &b.bones[4].rot;
        assert_eq!(leaf[1], leaf[0], "before the window (t < 0.3)");
        assert!(leaf[4][2] > leaf[0][2] + 1.0, "inside the window");
        assert_eq!(leaf[8], leaf[0], "after the window (t > 0.7)");
    }

    #[test]
    fn a_spliced_clip_continues_with_the_source_clip_shifted_earlier() {
        let src = json!({"name": "s", "seconds": 2.0, "channels": [
            {"bone": "leaf", "kind": "rot", "expr": {"op": "keys", "keys": [[0, [0, 0, 0]], [2, [0, 0, 40]]]}}]});
        let b = baked(json!({"name": "c", "seconds": 2.0,
            "channels": [{"bone": "leaf", "kind": "rot", "expr": [0, 0, 5]}],
            "splice": {"clip": src, "at": 1.0, "shift": 0.5}}));
        let z = |i: usize| b.bones[4].rot[i][2];
        assert!((z(5) - 5.0).abs() < 1e-9, "own keys before the splice");
        // frame 10 (t = 1) shows the source at t = 0.5, frame 20 at t = 1.5: linear 20 degrees per second (Bezier-free keys)
        assert!(
            z(10) > 5.0 && z(20) > z(10) + 5.0,
            "source keys after it: {} {}",
            z(10),
            z(20)
        );
    }
}
