//! The rig a clip is baked on: bones in armature space (rest matrices, parents first), forward kinematics with the
//! same conventions as Blender's pose evaluation (Euler XYZ in degrees, scale applied in the bone's own axes), and the
//! secondary-motion constants. Read from a rig.json the host's script dumps; nothing here knows a bone by name.
use glam::{DMat4, DQuat, DVec3, EulerRot};
use serde_json::Value;
use std::collections::HashMap;

pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    pub rest: DMat4,
    pub rest_inv: DMat4,
}

pub struct Spring {
    pub carrier: String,
    pub hz: f64,
    pub damping: f64,
    pub gain: f64,
    /// (bone, rest angle in radians)
    pub bones: Vec<(String, f64)>,
}

pub struct Follower {
    pub bone: String,
    pub carrier: String,
    pub lag: f64,
    pub damping: f64,
    pub most_deg: f64,
}

pub struct Rig {
    pub fps: f64,
    pub bones: Vec<Bone>,
    pub index: HashMap<String, usize>,
    pub hidden_scale: f64,
    pub hidden_bones: Vec<String>,
    pub sim_step: f64,
    pub loop_warmup: f64,
    pub end_settle: f64,
    pub spring: Option<Spring>,
    pub followers: Vec<Follower>,
    pub face_tilt: f64,
    pub json: Value,
}

fn f(v: &Value, k: &str) -> Result<f64, String> {
    v.get(k)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("rig.json: missing number '{k}'"))
}

/// A rig.json number that must be finite and `ok(x)`; `want` says what is wanted.
fn num(v: &Value, k: &str, ok: impl Fn(f64) -> bool, want: &str) -> Result<f64, String> {
    let x = f(v, k)?;
    if x.is_finite() && ok(x) {
        Ok(x)
    } else {
        Err(format!("rig.json: {k} = {x} must be {want}"))
    }
}

/// Blender's `Matrix` iterates rows.
fn mat(v: &Value) -> Result<DMat4, String> {
    let rows = v
        .as_array()
        .filter(|r| r.len() == 4)
        .ok_or("rig.json: bad matrix")?;
    let mut c = [0.0; 16];
    for (i, r) in rows.iter().enumerate() {
        let r = r
            .as_array()
            .filter(|r| r.len() == 4)
            .ok_or("rig.json: bad matrix row")?;
        for (j, x) in r.iter().enumerate() {
            c[j * 4 + i] = x.as_f64().ok_or("rig.json: bad matrix value")?;
        }
    }
    Ok(DMat4::from_cols_array(&c))
}

impl Rig {
    pub fn parse(json: Value) -> Result<Rig, String> {
        let list = json["bones"].as_array().ok_or("rig.json: no bones")?;
        let names: Vec<&str> = list
            .iter()
            .map(|b| b["name"].as_str().ok_or("rig.json: a bone without a name"))
            .collect::<Result<_, _>>()?;
        let index: HashMap<String, usize> = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.to_string(), i))
            .collect();
        let mut bones = Vec::new();
        for (i, b) in list.iter().enumerate() {
            let parent = match b["parent"].as_str() {
                Some(p) => {
                    let pi = *index
                        .get(p)
                        .ok_or_else(|| format!("rig.json: parent {p} of {}", names[i]))?;
                    if pi >= i {
                        return Err(format!("rig.json: bone {} before its parent {p}", names[i]));
                    }
                    Some(pi)
                }
                None => None,
            };
            let rest = mat(&b["matrix_local"])?;
            bones.push(Bone {
                name: names[i].to_string(),
                parent,
                rest,
                rest_inv: rest.inverse(),
            });
        }
        let spring = match json.get("springs") {
            Some(s) => Some(Spring {
                carrier: s["carrier"].as_str().ok_or("springs.carrier")?.to_string(),
                hz: num(s, "hz", |x| x > 0.0, "above 0 (springs.hz)")?,
                damping: num(s, "damping", |x| x >= 0.0, "zero or more (springs.damping)")?,
                gain: num(s, "gain", |_| true, "finite (springs.gain)")?,
                bones: s["bones"]
                    .as_object()
                    .ok_or("springs.bones")?
                    .iter()
                    .map(|(k, v)| {
                        v.as_f64()
                            .map(|a| (k.clone(), a))
                            .ok_or_else(|| format!("springs.bones.{k} is not a number"))
                    })
                    .collect::<Result<_, _>>()?,
            }),
            None => None,
        };
        let followers = json["lag_followers"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|v| {
                let bone = v["bone"].as_str().ok_or("lag_followers.bone")?.to_string();
                let at = |e: String| format!("{e} (lag_followers '{bone}')");
                Ok(Follower {
                    carrier: v["carrier"]
                        .as_str()
                        .ok_or("lag_followers.carrier")?
                        .to_string(),
                    lag: num(v, "lag", |x| x > 0.0, "above 0").map_err(at)?,
                    damping: num(v, "damping", |x| x >= 0.0, "zero or more").map_err(at)?,
                    most_deg: num(v, "most_deg", |x| x > 0.0, "above 0").map_err(at)?,
                    bone,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let fps = f(&json, "fps")?;
        if !(fps.is_finite() && fps > 0.0) {
            return Err(format!("rig.json: fps = {fps} must be a positive number"));
        }
        let sim_step = f(&json, "sim_step")?;
        if !(sim_step.is_finite() && sim_step > 0.0) {
            return Err(format!(
                "rig.json: sim_step = {sim_step} must be a positive number"
            ));
        }
        // sim.rs steps semi-implicit Euler, which stays stable while (w h)^2 + 4 zeta (w h) < 4
        let stable = |what: String, w: f64, zeta: f64| {
            let wh = w * sim_step;
            if wh * wh + 4.0 * zeta * wh < 4.0 {
                Ok(())
            } else {
                Err(format!(
                    "rig.json: {what} would blow up at sim_step {sim_step}: lower its frequency or sim_step"
                ))
            }
        };
        if let Some(s) = &spring {
            stable(
                "springs".into(),
                2.0 * std::f64::consts::PI * s.hz,
                s.damping,
            )?;
        }
        for fo in &followers {
            let w = 2.0 * fo.damping / fo.lag;
            stable(format!("lag_followers '{}'", fo.bone), w, fo.damping)?;
        }
        let loop_warmup = f(&json, "loop_warmup")?;
        if !(loop_warmup.is_finite() && loop_warmup >= 0.0) {
            return Err(format!(
                "rig.json: loop_warmup = {loop_warmup} must be zero or more"
            ));
        }
        Ok(Rig {
            fps,
            bones,
            index,
            hidden_scale: num(&json, "hidden_scale", |x| x > 0.0 && x <= 1.0, "in (0, 1]")?,
            hidden_bones: json["hidden_bones"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|v| {
                    v.as_str()
                        .map(String::from)
                        .ok_or("rig.json: hidden_bones holds a non-string")
                })
                .collect::<Result<_, _>>()?,
            sim_step,
            loop_warmup,
            // the divisor of the one-shot ease-out
            end_settle: num(&json, "end_settle", |x| x > 0.0, "above 0")?,
            spring,
            followers,
            face_tilt: match &json["face_tilt"] {
                Value::Null => 0.0,
                x => x
                    .as_f64()
                    .filter(|x| x.is_finite())
                    .ok_or("rig.json: face_tilt is not a number")?,
            },
            json,
        })
    }

    pub fn bone(&self, name: &str) -> Result<usize, String> {
        self.index
            .get(name)
            .copied()
            .ok_or_else(|| format!("no bone '{name}' in the rig"))
    }

    /// Armature-space matrices of the posed bones in `chain` (parents first, each parent in the chain) for sample `i`.
    pub fn forward(&self, pose: &Pose, i: usize, chain: &[usize]) -> HashMap<usize, DMat4> {
        let mut world: HashMap<usize, DMat4> = HashMap::new();
        for &b in chain {
            let basis = pose.bones[b].basis(i);
            let bone = &self.bones[b];
            let base = match bone.parent {
                None => bone.rest,
                Some(p) => world[&p] * self.bones[p].rest_inv * bone.rest,
            };
            world.insert(b, base * basis);
        }
        world
    }
}

/// One bone's channels per sample: location, rotation (Euler XYZ degrees), scale.
#[derive(Clone)]
pub struct BonePose {
    pub loc: Vec<[f64; 3]>,
    pub rot: Vec<[f64; 3]>,
    pub scale: Vec<[f64; 3]>,
}

pub fn euler_xyz(deg: [f64; 3]) -> DQuat {
    DQuat::from_euler(
        EulerRot::ZYX,
        deg[2].to_radians(),
        deg[1].to_radians(),
        deg[0].to_radians(),
    )
}

impl BonePose {
    pub fn rest(n: usize, scale: f64) -> BonePose {
        BonePose {
            loc: vec![[0.0; 3]; n],
            rot: vec![[0.0; 3]; n],
            scale: vec![[scale; 3]; n],
        }
    }
    pub fn basis(&self, i: usize) -> DMat4 {
        DMat4::from_scale_rotation_translation(
            DVec3::from(self.scale[i]),
            euler_xyz(self.rot[i]),
            DVec3::from(self.loc[i]),
        )
    }
}

/// Every bone of the rig, in rig order.
pub struct Pose {
    pub bones: Vec<BonePose>,
    pub n: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn rig() -> Rig {
        let id = json!([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]);
        let up = json!([[1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]]);
        Rig::parse(json!({"fps":30,"hidden_scale":0.001,"sim_step":0.01,"loop_warmup":2,"end_settle":0.3,
            "bones":[{"name":"a","parent":null,"matrix_local":id},{"name":"b","parent":"a","matrix_local":up}]}))
        .unwrap()
    }

    #[test]
    fn forward_follows_blender_conventions() {
        let r = rig();
        let mut pose = Pose {
            n: 1,
            bones: vec![BonePose::rest(1, 1.0), BonePose::rest(1, 1.0)],
        };
        // rest: b sits one unit up
        let w = r.forward(&pose, 0, &[0, 1]);
        assert!((w[&1].w_axis.y - 1.0).abs() < 1e-12);
        // a rolled 90 degrees about z (Euler XYZ, degrees): b's offset swings to -x
        pose.bones[0].rot[0] = [0.0, 0.0, 90.0];
        let w = r.forward(&pose, 0, &[0, 1]);
        assert!((w[&1].w_axis.x + 1.0).abs() < 1e-12 && w[&1].w_axis.y.abs() < 1e-12);
        // Euler XYZ is Rz * Ry * Rx: x first, then z
        let q = euler_xyz([90.0, 0.0, 90.0]);
        let v = q * DVec3::Y; // x 90: y -> z; z 90: z stays
        assert!((v - DVec3::Z).length() < 1e-12);
    }

    #[test]
    fn a_spring_too_stiff_for_the_step_is_refused() {
        let id = json!([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]);
        let doc = |hz: f64| {
            json!({"fps":30,"hidden_scale":0.001,"sim_step":0.01,"loop_warmup":2,"end_settle":0.3,
                "bones":[{"name":"a","parent":null,"matrix_local":id}],
                "springs":{"carrier":"a","hz":hz,"damping":0.4,"gain":1.0,"bones":{}}})
        };
        // 3.4 Hz (the real rig) is well inside the bound; 30 Hz is past it at a 0.01 s step
        assert!(Rig::parse(doc(3.4)).is_ok());
        assert!(Rig::parse(doc(30.0)).is_err_and(|e| e.contains("blow up")));
    }
}
