//! Arm IK for holds: Gauss-Newton with a finite-difference Jacobian on nine Euler angles (upper arm, forearm, hand), so a palm
//! reaches a point (or holds a cup at a tilt) in the head's rest frame, with the elbow steered to a target and the shoulder
//! reaching. A 1:1 f64 port of the Python solver: steps clipped to 15 degrees, stop at 1e-3, damped normal equations.
//!
//! A recipe names its solves (`solves` on the clip: holds, start, the number of channels already added, which sets the
//! trunk motion the holds are solved against) and refers to a result from any key value as
//! `{"ik": name, "at": index, "part": 0|1|2, "mirror": bool}`; `Clip::parse` substitutes the angles.
use super::clip::Clip;
use super::rig::{BonePose, Pose, Rig};
use glam::{DMat3, DVec3};
use serde_json::Value;
use std::collections::HashMap;

pub struct Ik {
    trunk: Vec<usize>,
    chain: Vec<usize>,
    head: usize,
    arm: [usize; 3],
    palm: DVec3,
    rest_pull: f64,
    elbow_pull: f64,
    gap: f64,
}

/// Where a solve starts, the angles the arms are pulled towards, and an elbow pull overriding the recipe's.
pub struct From {
    pub start: [f64; 9],
    pub rest_x: [f64; 9],
    pub pull: Option<f64>,
}

pub struct Hold {
    grip: DVec3,
    tilt: Option<f64>,
    elbow: DVec3,
    reach: DVec3,
    wrist: Option<DVec3>,
    palm_normal: Option<DVec3>,
    elbow_pull: Option<f64>,
}

fn v3(v: &Value, k: &str) -> Result<DVec3, String> {
    let a = v[k]
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("hold needs a 3-vector '{k}'"))?;
    let n = |i: usize| {
        a[i].as_f64()
            .ok_or_else(|| format!("hold '{k}' needs 3 numbers"))
    };
    Ok(DVec3::new(n(0)?, n(1)?, n(2)?))
}

/// An optional number: `None` when absent or null, an error when present but not a number.
fn opt_f64(v: &Value, k: &str) -> Result<Option<f64>, String> {
    match &v[k] {
        Value::Null => Ok(None),
        x => x
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("ik: '{k}' = {x} is not a number")),
    }
}

/// An optional flag: `None` when absent or null, an error when present but not a bool.
fn opt_bool(v: Option<&Value>, what: &str) -> Result<Option<bool>, String> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(x) => x
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("{what} = {x} is not true or false")),
    }
}

/// An optional index: `None` when absent or null, an error unless a whole non-negative number.
fn opt_index(v: Option<&Value>, what: &str) -> Result<Option<usize>, String> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(x) => x
            .as_f64()
            .filter(|f| (0.0..=crate::fit::MAX_COUNT).contains(f) && f.fract() == 0.0)
            .map(|f| Some(f as usize))
            .ok_or_else(|| format!("{what} = {x} is not a whole non-negative number")),
    }
}

fn opt3(v: &Value, k: &str) -> Result<Option<DVec3>, String> {
    if v.get(k).is_none_or(Value::is_null) {
        Ok(None)
    } else {
        v3(v, k).map(Some)
    }
}

impl Hold {
    pub fn parse(v: &Value) -> Result<Hold, String> {
        Ok(Hold {
            grip: v3(v, "grip")?,
            tilt: opt_f64(v, "tilt")?,
            elbow: v3(v, "elbow")?,
            reach: v3(v, "reach")?,
            wrist: opt3(v, "wrist")?,
            palm_normal: opt3(v, "palm_normal")?,
            elbow_pull: opt_f64(v, "elbow_pull")?,
        })
    }
}

impl Ik {
    pub fn parse(rig: &Rig, v: &Value) -> Result<Ik, String> {
        let names = |k: &str| -> Result<Vec<usize>, String> {
            v[k].as_array()
                .ok_or_else(|| format!("recipes ik.{k}"))?
                .iter()
                .map(|n| rig.bone(n.as_str().unwrap_or("")))
                .collect()
        };
        let trunk = names("trunk")?;
        let arm = names("arm")?;
        if trunk.len() != 3 || arm.len() != 3 {
            return Err(
                "recipes ik: trunk and arm are 3 bones each (root, body, head / upper, fore, hand)"
                    .into(),
            );
        }
        let hand_name = &rig.bones[arm[2]].name;
        let p = rig.json["palms"][hand_name]
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| format!("rig.json: no palm for {hand_name}"))?;
        let mut chain = trunk.clone();
        chain.extend(arm.iter().copied());
        // `Rig::forward` needs each bone's parent earlier in the chain
        for (i, &b) in chain.iter().enumerate() {
            if let Some(p) = rig.bones[b].parent {
                if !chain[..i].contains(&p) {
                    return Err(format!(
                        "recipes ik: {} needs its parent {} earlier in trunk, arm",
                        rig.bones[b].name, rig.bones[p].name
                    ));
                }
            }
        }
        // a divisor in the error residual
        let rest_pull = opt_f64(v, "rest_pull")?.unwrap_or(160.0);
        if rest_pull <= 0.0 {
            return Err(format!(
                "recipes ik.rest_pull = {rest_pull} must be above 0"
            ));
        }
        Ok(Ik {
            head: trunk[2],
            arm: [arm[0], arm[1], arm[2]],
            chain,
            trunk,
            palm: {
                let n = |i: usize| {
                    p[i].as_f64()
                        .ok_or_else(|| format!("rig.json: palm for {hand_name} needs 3 numbers"))
                };
                DVec3::new(n(0)?, n(1)?, n(2)?)
            },
            rest_pull,
            elbow_pull: opt_f64(v, "elbow_pull")?.unwrap_or(6.0),
            gap: opt_f64(v, "gap")?.unwrap_or(0.0),
        })
    }

    /// The trunk bones' channels of `clip` mirrored left to right (rotations: pitch kept, yaw and roll flipped; locations: x flipped).
    fn mirrored(&self, clip: &Clip) -> Clip {
        let mut m = clip.prefix(0);
        for (b, kind, e) in &clip.channels {
            if !self.trunk.contains(b) {
                continue;
            }
            let flip = match kind {
                super::clip::Kind::Rot => [1.0, -1.0, -1.0],
                super::clip::Kind::Loc => [-1.0, 1.0, 1.0],
                super::clip::Kind::Scale => [1.0, 1.0, 1.0],
            };
            m.channels.push((
                *b,
                *kind,
                serde_json::json!({"op": "mul", "args": [e, flip]}),
            ));
        }
        m
    }

    fn error(
        &self,
        rig: &Rig,
        x: &[f64; 9],
        trunk: &Pose,
        hold: &Hold,
        rest_x: &[f64; 9],
        pull: f64,
    ) -> Vec<f64> {
        let mut pose = Pose {
            bones: trunk.bones.clone(),
            n: 1,
        };
        for k in 0..3 {
            let mut bp = BonePose::rest(1, 1.0);
            if k == 0 {
                bp.loc[0] = hold.reach.to_array();
            }
            bp.rot[0] = [x[3 * k], x[3 * k + 1], x[3 * k + 2]];
            pose.bones[self.arm[k]] = bp;
        }
        let world = rig.forward(&pose, 0, &self.chain);
        let frame = (world[&self.head] * rig.bones[self.head].rest_inv).inverse();
        let hand = world[&self.arm[2]];
        let palm = frame.transform_point3(hand.transform_point3(self.palm));
        let elbow = frame.transform_point3(world[&self.arm[1]].w_axis.truncate());
        let f3 = DMat3::from_mat4(frame);
        let up = (f3 * hand.col(1).truncate()).normalize();
        let pitch = (-up.y).atan2(up.z).to_degrees();
        let stay = (0..9).map(|i| (x[i] - rest_x[i]) / self.rest_pull);
        let mut r = Vec::new();
        let Some(tilt) = hold.tilt else {
            // no glass: the palm goes to the point itself
            let mut extra = Vec::new();
            if let Some(w) = hold.wrist {
                // and the wrist too (it sets the mitten's lie)
                extra.extend(
                    ((frame.transform_point3(hand.w_axis.truncate()) - w) * 12.0).to_array(),
                );
            }
            if let Some(pn) = hold.palm_normal {
                // clap only: broad palms face each other, not the camera
                let normal = (f3 * hand.col(2).truncate()).normalize();
                extra.extend(((normal - pn) * 0.9).to_array());
            }
            let gain = if hold.palm_normal.is_some() {
                40.0
            } else {
                20.0
            };
            r.extend(((palm - hold.grip) * gain).to_array());
            r.extend(((elbow - hold.elbow) * pull).to_array());
            r.extend(extra);
            r.extend(stay);
            return r;
        };
        r.extend([
            (palm.x + self.gap / 2.0) * 20.0,
            (palm.y - hold.grip.y) * 20.0,
            (palm.z - hold.grip.z) * 20.0,
        ]);
        r.push((pitch - tilt) / 5.0);
        r.push(up.x * 2.0);
        r.extend(((elbow - hold.elbow) * hold.elbow_pull.unwrap_or(pull)).to_array());
        r.extend(stay);
        r
    }

    /// Solve one hold at time `t` against the trunk motion of `clip`, from `start`. Returns the nine angles.
    pub fn solve(
        &self,
        rig: &Rig,
        clip: &Clip,
        t: f64,
        hold: &Hold,
        from: &From,
        log: &mut Vec<String>,
    ) -> Result<[f64; 9], String> {
        let trunk = clip.evaluate(rig, &[t], &self.trunk)?;
        let pull = from.pull.unwrap_or(self.elbow_pull);
        let rest_x = from.rest_x;
        let mut x = from.start;
        for _ in 0..80 {
            let r = self.error(rig, &x, &trunk, hold, &rest_x, pull);
            let m = r.len();
            let mut jac = vec![[0.0; 9]; m];
            for j in 0..9 {
                let mut xd = x;
                xd[j] += 0.05;
                let rj = self.error(rig, &xd, &trunk, hold, &rest_x, pull);
                for i in 0..m {
                    jac[i][j] = (rj[i] - r[i]) / 0.05;
                }
            }
            // (J^T J + 1e-3 I) step = -J^T r
            let mut a = [[0.0f64; 10]; 9];
            for p in 0..9 {
                for q in 0..9 {
                    a[p][q] = (0..m).map(|i| jac[i][p] * jac[i][q]).sum::<f64>()
                        + if p == q { 1e-3 } else { 0.0 };
                }
                a[p][9] = -(0..m).map(|i| jac[i][p] * r[i]).sum::<f64>();
            }
            let step = gauss(a)?;
            let mut biggest: f64 = 0.0;
            for i in 0..9 {
                let s = step[i].clamp(-15.0, 15.0);
                x[i] += s;
                biggest = biggest.max(s.abs());
            }
            if biggest < 1e-3 {
                break;
            }
        }
        let err = self.error(rig, &x, &trunk, hold, &rest_x, pull);
        let div = if hold.palm_normal.is_some() {
            40.0
        } else {
            20.0
        };
        let miss = err[..3].iter().fold(0.0f64, |m, e| m.max(e.abs())) / div;
        if miss > 0.01 {
            log.push(format!("HOLD at {t:.2} s: palm {miss:.3} off its grip"));
        }
        Ok(x)
    }
}

/// Gaussian elimination with partial pivoting on an augmented 9x10 system.
fn gauss(mut a: [[f64; 10]; 9]) -> Result<[f64; 9], String> {
    for c in 0..9 {
        let p = (c..9)
            .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
            .unwrap_or(c);
        if a[p][c].abs() < 1e-300 {
            return Err("ik: singular normal equations".into());
        }
        a.swap(c, p);
        for r in c + 1..9 {
            let f = a[r][c] / a[c][c];
            for k in c..10 {
                a[r][k] -= f * a[c][k];
            }
        }
    }
    let mut x = [0.0; 9];
    for r in (0..9).rev() {
        let s: f64 = (r + 1..9).map(|k| a[r][k] * x[k]).sum();
        x[r] = (a[r][9] - s) / a[r][r];
    }
    Ok(x)
}

/// Solve every named solve of a clip recipe; keys are `name` -> the nine angles of each hold.
pub fn solve_all(
    rig: &Rig,
    ik: Option<&Ik>,
    clip: &Clip,
    solves: &Value,
    log: &mut Vec<String>,
) -> Result<HashMap<String, Vec<[f64; 9]>>, String> {
    let mut out = HashMap::new();
    let Some(obj) = solves.as_object() else {
        return Ok(out);
    };
    let ik = ik.ok_or("the clip has solves but the recipes have no `ik`")?;
    // absent or null: zeros; supplied: up to nine numbers, the rest zero
    let arr9 = |v: &Value, key: &str, solve: &str| -> Result<[f64; 9], String> {
        let mut a = [0.0; 9];
        if v.is_null() {
            return Ok(a);
        }
        let bad = || format!("solve {solve}: '{key}' needs up to nine numbers");
        let s = v.as_array().filter(|s| s.len() <= 9).ok_or_else(bad)?;
        for (i, x) in s.iter().enumerate() {
            a[i] = x.as_f64().ok_or_else(bad)?;
        }
        Ok(a)
    };
    for (name, s) in obj {
        let after = opt_index(s.get("after"), &format!("solve {name}: after"))?.unwrap_or(0);
        let part = clip.prefix(after);
        // a hold may name its own trunk: `[time, hold, after, mirror]` solves it against the channels before `after` (null: the
        // solve's own), the trunk turned left to right if `mirror` (an image-right arm solved as the image-left one)
        let rest_x = arr9(&s["rest_x"], "rest_x", name)?;
        let pull = opt_f64(s, "elbow_pull")?;
        let start = arr9(&s["start"], "start", name)?;
        let mut x = start;
        let chain = opt_bool(s.get("chain"), &format!("solve {name}: chain"))?;
        let mut sols = Vec::new();
        for h in s["holds"].as_array().ok_or("solve without holds")? {
            let t = h[0]
                .as_f64()
                .filter(|t| t.is_finite())
                .ok_or_else(|| format!("solve {name}: a hold without a finite time"))?;
            let hold = Hold::parse(&h[1])?;
            let upto = opt_index(h.get(2), &format!("solve {name}: hold upto"))?.unwrap_or(after);
            let mirrored = opt_bool(h.get(3), &format!("solve {name}: hold mirror"))? == Some(true);
            let own = (upto != after || mirrored).then(|| {
                let c = clip.prefix(upto);
                if mirrored {
                    ik.mirrored(&c)
                } else {
                    c
                }
            });
            x = ik.solve(
                rig,
                own.as_ref().unwrap_or(&part),
                t,
                &hold,
                &From {
                    start: x,
                    rest_x,
                    pull,
                },
                log,
            )?;
            sols.push(x);
            if chain == Some(false) {
                x = start;
            }
        }
        out.insert(name.clone(), sols);
    }
    Ok(out)
}

/// Replace `{"ik": ...}` references in an expression by the solved angles.
pub fn substitute(e: &mut Value, solved: &HashMap<String, Vec<[f64; 9]>>) -> Result<(), String> {
    match e {
        Value::Object(o) if o.contains_key("ik") => {
            let get = |k: &str| o.get(k);
            let name = get("ik").and_then(Value::as_str).unwrap_or("");
            let at = opt_index(get("at"), &format!("ik reference {name}: at"))?.unwrap_or(0);
            let part = match get("part") {
                None => 0,
                Some(v) => match v.as_u64() {
                    Some(p @ 0..=2) => p as usize,
                    _ => {
                        return Err(format!(
                            "ik reference {name}[{at}]: part {v} is not 0, 1 or 2"
                        ))
                    }
                },
            };
            let x = solved
                .get(name)
                .and_then(|s| s.get(at))
                .ok_or_else(|| format!("ik reference {name}[{at}] is not solved"))?;
            let (p, y, r) = (x[3 * part], x[3 * part + 1], x[3 * part + 2]);
            let mirror = opt_bool(get("mirror"), &format!("ik reference {name}[{at}]: mirror"))?;
            *e = if mirror == Some(true) {
                serde_json::json!([p, -y, -r])
            } else {
                serde_json::json!([p, y, r])
            };
        }
        Value::Object(o) => o.values_mut().try_for_each(|v| substitute(v, solved))?,
        Value::Array(a) => a.iter_mut().try_for_each(|v| substitute(v, solved))?,
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn gauss_solves_a_system() {
        let mut a = [[0.0; 10]; 9];
        for i in 0..9 {
            a[i][i] = 2.0 + i as f64;
            a[i][9] = (2.0 + i as f64) * (i as f64 + 1.0);
        }
        let x = gauss(a).unwrap();
        assert!((0..9).all(|i| (x[i] - (i as f64 + 1.0)).abs() < 1e-12));
    }

    #[test]
    fn palm_reaches_a_point_with_the_elbow_steered() {
        let at = |y: f64| json!([[1, 0, 0, 0], [0, 1, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]]);
        let names = ["root", "body", "head", "upper_l", "fore_l", "hand_l"];
        let bones: Vec<Value> = names
            .iter()
            .enumerate()
            .map(|(i, n)| json!({"name": n, "parent": if i == 0 { Value::Null } else { json!(names[i - 1]) }, "matrix_local": at(i as f64 * 0.3)}))
            .collect();
        let rig = Rig::parse(json!({"fps": 30, "hidden_scale": 0.001, "sim_step": 0.01, "loop_warmup": 2, "end_settle": 0.3,
            "bones": bones, "palms": {"hand_l": [0.0, 0.1, 0.0]}}))
        .unwrap();
        let ik = Ik::parse(
            &rig,
            &json!({"trunk": ["root", "body", "head"], "arm": ["upper_l", "fore_l", "hand_l"]}),
        )
        .unwrap();
        let clip = Clip::parse(
            &rig,
            None,
            &json!({"name": "c", "seconds": 1.0}),
            &mut vec![],
        )
        .unwrap();
        // a hold the straight arm can reach by swinging at the shoulder
        let hold = Hold::parse(&json!({"grip": [-0.35, 0.45, 0.0], "tilt": null, "elbow": [-0.19, 0.46, 0.0], "reach": [0, 0, 0]})).unwrap();
        let from = From {
            start: [0.0; 9],
            rest_x: [0.0; 9],
            pull: None,
        };
        let mut log = vec![];
        let x = ik.solve(&rig, &clip, 0.0, &hold, &from, &mut log).unwrap();
        assert!(
            x.iter().all(|v| v.is_finite()) && x[2].abs() > 10.0,
            "{x:?}"
        );
    }
}
