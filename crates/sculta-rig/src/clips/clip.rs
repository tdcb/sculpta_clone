//! A clip recipe: channels (bone, kind, expression) and morph keys, evaluated over time.
//! Rotations (degrees) and locations add up in the order they were added; scales multiply (a hidden bone's scales take
//! the maximum with its hidden scale instead, so a part shows while any of its keys show it).
use super::expr::{self, Val};
use super::ik::{self, Ik};
use super::rig::{BonePose, Pose, Rig};
use serde_json::Value;
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Loc,
    Rot,
    Scale,
}

pub struct Clip {
    pub name: String,
    pub seconds: f64,
    pub looped: bool,
    pub channels: Vec<(usize, Kind, Value)>,
    pub morphs: Vec<(String, Value)>,
    /// visibility (scale) keys of a held cup and the liquid level in it; None: hidden, full
    pub glass: Option<Value>,
    pub water: Option<Value>,
    /// bones held at their frame-0 pose (after the secondary motion) outside a window: (bones, start, end) in seconds,
    /// already widened by the recipe's margin
    pub hold_outside: Option<(Vec<usize>, f64, f64)>,
    /// props that ride the hands (see `held`), as the recipe wrote them
    pub props: Vec<Value>,
    /// from `at` seconds on, another clip's keys played `shift` seconds later (its time `t - shift`): `{clip, at, shift}`
    pub splice: Option<Box<(Clip, f64, f64)>>,
    /// Everything else the recipe says about the clip (copied to clips.json by the host's recipe, not read here).
    pub raw: Value,
}

impl Clip {
    pub fn parse(
        rig: &Rig,
        ik: Option<&Ik>,
        v: &Value,
        log: &mut Vec<String>,
    ) -> Result<Clip, String> {
        let name = v["name"].as_str().ok_or("clip without a name")?.to_string();
        let ctx = |e: String| format!("clip {name}: {e}");
        let seconds = v["seconds"]
            .as_f64()
            .ok_or_else(|| ctx("no seconds".into()))?;
        if !(seconds.is_finite() && seconds >= 0.0) {
            return Err(ctx(format!("seconds = {seconds} must be zero or more")));
        }
        let mut channels = Vec::new();
        for c in v["channels"].as_array().into_iter().flatten() {
            let bone = c["bone"]
                .as_str()
                .ok_or_else(|| ctx("channel without a bone".into()))?;
            let kind = match c["kind"].as_str() {
                Some("loc") => Kind::Loc,
                Some("rot") => Kind::Rot,
                Some("scale") => Kind::Scale,
                k => return Err(ctx(format!("channel kind {k:?}"))),
            };
            channels.push((rig.bone(bone).map_err(ctx)?, kind, c["expr"].clone()));
        }
        // arm IK solves: against the trunk motion of the channels added before each one, then substituted into the keys
        let solves = &v["solves"];
        if solves.as_object().is_some_and(|o| !o.is_empty()) {
            let trunk = Clip {
                name: name.clone(),
                seconds,
                looped: false,
                channels: channels.clone(),
                morphs: vec![],
                glass: None,
                water: None,
                hold_outside: None,
                props: vec![],
                splice: None,
                raw: Value::Null,
            };
            let solved = ik::solve_all(rig, ik, &trunk, solves, log)
                .map_err(|e| format!("clip {name}: {e}"))?;
            for (_, _, e) in channels.iter_mut() {
                ik::substitute(e, &solved).map_err(|e| format!("clip {name}: {e}"))?;
            }
        }
        let morphs = v["morphs"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|m| {
                Ok((
                    m["name"]
                        .as_str()
                        .ok_or("morph without a name")?
                        .to_string(),
                    m["expr"].clone(),
                ))
            })
            .collect::<Result<Vec<_>, String>>()
            .map_err(ctx)?;
        let hold_outside = match v.get("hold_outside") {
            Some(h) => {
                let bones = h["bones"]
                    .as_array()
                    .ok_or_else(|| ctx("hold_outside.bones".into()))?
                    .iter()
                    .map(|b| {
                        rig.bone(b.as_str().ok_or("hold_outside.bones needs names")?)
                            .map_err(ctx)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let w = h["window"].as_array().filter(|w| w.len() == 2);
                let (a, b) = match w.and_then(|w| Some((w[0].as_f64()?, w[1].as_f64()?))) {
                    Some(p) => p,
                    None => return Err(ctx("hold_outside.window".into())),
                };
                let m = match &h["margin"] {
                    Value::Null => 0.0,
                    x => x
                        .as_f64()
                        .ok_or_else(|| ctx("hold_outside.margin is not a number".into()))?,
                };
                Some((bones, a - m, b + m))
            }
            None => None,
        };
        let splice = match v.get("splice") {
            Some(s) => {
                let src = Clip::parse(rig, ik, &s["clip"], log).map_err(ctx)?;
                let at = s["at"].as_f64().ok_or_else(|| ctx("splice.at".into()))?;
                let shift = s["shift"]
                    .as_f64()
                    .ok_or_else(|| ctx("splice.shift".into()))?;
                Some(Box::new((src, at, shift)))
            }
            None => None,
        };
        let looped = match &v["loop"] {
            Value::Null => false,
            x => x
                .as_bool()
                .ok_or_else(|| ctx("loop is not true or false".into()))?,
        };
        let props = match &v["props"] {
            Value::Null => vec![],
            x => x
                .as_array()
                .cloned()
                .ok_or_else(|| ctx("props is not a list".into()))?,
        };
        Ok(Clip {
            name,
            seconds,
            looped,
            channels,
            morphs,
            glass: v.get("glass").cloned(),
            water: v.get("water").cloned(),
            hold_outside,
            props,
            splice,
            raw: v.clone(),
        })
    }

    /// The clip as it was after its first `n` channels (what an IK solve sees of the trunk).
    pub fn prefix(&self, n: usize) -> Clip {
        Clip {
            name: self.name.clone(),
            seconds: self.seconds,
            looped: self.looped,
            channels: self.channels[..n.min(self.channels.len())].to_vec(),
            morphs: vec![],
            glass: None,
            water: None,
            hold_outside: None,
            props: vec![],
            splice: None,
            raw: Value::Null,
        }
    }

    /// Add a constant rotation (degrees) to a bone, after the recipe's own channels.
    pub fn add_rot(&mut self, bone: usize, deg: [f64; 3]) {
        self.channels
            .push((bone, Kind::Rot, serde_json::json!(deg)));
    }

    /// Channels of `bones` at times `t` (other bones of the returned pose are left empty).
    pub fn evaluate(&self, rig: &Rig, t: &[f64], bones: &[usize]) -> Result<Pose, String> {
        let mut pose = self.evaluate_own(rig, t, bones)?;
        if let Some(sp) = &self.splice {
            let (src, at, shift) = (&sp.0, sp.1, sp.2);
            let later: Vec<f64> = t.iter().map(|x| x - shift).collect();
            let theirs = src.evaluate(rig, &later, bones)?;
            for &b in bones {
                for (i, &x) in t.iter().enumerate() {
                    if x >= at {
                        pose.bones[b].loc[i] = theirs.bones[b].loc[i];
                        pose.bones[b].rot[i] = theirs.bones[b].rot[i];
                        pose.bones[b].scale[i] = theirs.bones[b].scale[i];
                    }
                }
            }
        }
        Ok(pose)
    }

    fn evaluate_own(&self, rig: &Rig, t: &[f64], bones: &[usize]) -> Result<Pose, String> {
        let n = t.len();
        let mut out: Vec<BonePose> = (0..rig.bones.len())
            .map(|_| BonePose {
                loc: vec![],
                rot: vec![],
                scale: vec![],
            })
            .collect();
        for &b in bones {
            let hidden = rig.hidden_bones.iter().any(|h| *h == rig.bones[b].name);
            let mut bp = BonePose::rest(n, if hidden { rig.hidden_scale } else { 1.0 });
            for (cb, kind, e) in &self.channels {
                if *cb != b {
                    continue;
                }
                let val = expr::eval(e, t).map_err(|e| format!("clip {}: {e}", self.name))?;
                if val.d != 3 && val.d != 1 {
                    return Err(format!(
                        "clip {}: a bone channel needs 1 or 3 components",
                        self.name
                    ));
                }
                for i in 0..n {
                    // a scalar broadcasts over x, y, z (numpy's (n, 1) against (n, 3))
                    let r: [f64; 3] =
                        std::array::from_fn(|c| val.row(i)[if val.d == 1 { 0 } else { c }]);
                    match kind {
                        Kind::Loc => (0..3).for_each(|c| bp.loc[i][c] += r[c]),
                        Kind::Rot => (0..3).for_each(|c| bp.rot[i][c] += r[c]),
                        Kind::Scale if hidden => {
                            (0..3).for_each(|c| bp.scale[i][c] = bp.scale[i][c].max(r[c]))
                        }
                        Kind::Scale => (0..3).for_each(|c| bp.scale[i][c] *= r[c]),
                    }
                }
            }
            out[b] = bp;
        }
        Ok(Pose { bones: out, n })
    }

    /// Morph weights by name: the sum of the clip's keys, clipped to 0..1 (the shape-key slider range Blender exports; its own 1.25 clip never shows).
    pub fn morph(&self, t: &[f64]) -> Result<HashMap<String, Vec<f64>>, String> {
        let mut out = self.morph_sum(t)?;
        out.values_mut()
            .for_each(|v| v.iter_mut().for_each(|x| *x = x.clamp(0.0, 1.0)));
        Ok(out)
    }

    fn morph_sum(&self, t: &[f64]) -> Result<HashMap<String, Vec<f64>>, String> {
        let mut out: HashMap<String, Vec<f64>> = HashMap::new();
        for (name, e) in &self.morphs {
            let val: Val = expr::eval(e, t).map_err(|e| format!("clip {}: {e}", self.name))?;
            let acc = out
                .entry(name.clone())
                .or_insert_with(|| vec![0.0; t.len()]);
            for i in 0..t.len() {
                acc[i] += val.row(i)[0];
            }
        }
        if let Some(sp) = &self.splice {
            let (src, at, shift) = (&sp.0, sp.1, sp.2);
            let later: Vec<f64> = t.iter().map(|x| x - shift).collect();
            let theirs = src.morph_sum(&later)?;
            for (name, w) in &theirs {
                out.entry(name.clone())
                    .or_insert_with(|| vec![0.0; t.len()]);
                let mine = out.get_mut(name).ok_or("morph")?;
                for i in 0..t.len() {
                    if t[i] >= at {
                        mine[i] = w[i];
                    }
                }
            }
            for (name, mine) in out.iter_mut() {
                if !theirs.contains_key(name) {
                    for i in 0..t.len() {
                        if t[i] >= at {
                            mine[i] = 0.0;
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}
