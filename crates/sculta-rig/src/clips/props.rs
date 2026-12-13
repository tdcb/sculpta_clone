//! A tapered cup held between two hands: the cup bone follows the palms every frame (tilted with the hands, scaled by
//! the clip's own `glass` visibility keys) and a liquid bone inside it scales with the clip's `water` level. The recipe
//! names the bones and gives the cup's profile.
use super::clip::Clip;
use super::expr::{self, Val};
use super::rig::{Pose, Rig};
use super::sim::to_euler_compat;
use glam::{DMat3, DMat4, DQuat, DVec3};
use serde_json::Value;

pub struct Cup {
    bone: usize,
    liquid: usize,
    hands: [usize; 2],
    palms: [DVec3; 2],
    grip: f64,
    height: f64,
    base: f64,
    bottom_r: f64,
    top_r: f64,
    wall: f64,
    inner_fillet: f64,
    full_level: f64,
}

impl Cup {
    pub fn parse(rig: &Rig, v: &Value) -> Result<Cup, String> {
        let n = |k: &str| {
            v[k].as_f64()
                .ok_or_else(|| format!("recipes cup.{k}: not a number"))
        };
        let s = |k: &str| v[k].as_str().ok_or_else(|| format!("recipes cup.{k}"));
        let hands = [s("hand_a")?.to_string(), s("hand_b")?.to_string()];
        let palm = |h: &str| -> Result<DVec3, String> {
            let p = rig.json["palms"][h]
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or_else(|| format!("rig.json: no palm for {h}"))?;
            if !p.iter().all(Value::is_number) {
                return Err(format!("rig.json: palm for {h} needs 3 numbers"));
            }
            Ok(DVec3::new(
                p[0].as_f64().unwrap_or(0.0),
                p[1].as_f64().unwrap_or(0.0),
                p[2].as_f64().unwrap_or(0.0),
            ))
        };
        Ok(Cup {
            bone: rig.bone(s("bone")?)?,
            liquid: rig.bone(s("liquid")?)?,
            hands: [rig.bone(&hands[0])?, rig.bone(&hands[1])?],
            palms: [palm(&hands[0])?, palm(&hands[1])?],
            grip: n("grip")?,
            height: n("height")?,
            base: n("base")?,
            bottom_r: n("bottom_r")?,
            top_r: n("top_r")?,
            wall: n("wall")?,
            inner_fillet: n("inner_fillet")?,
            full_level: n("full_level")?,
        })
    }

    fn outer_r(&self, z: f64) -> f64 {
        self.bottom_r + (self.top_r - self.bottom_r) * z / self.height
    }

    fn inner_r(&self, z: f64) -> f64 {
        let corner = self.base + self.inner_fillet;
        if z >= corner {
            return self.outer_r(z) - self.wall;
        }
        let cx = self.outer_r(corner) - self.wall - self.inner_fillet;
        cx + (self.inner_fillet.powi(2) - (corner - z).powi(2))
            .max(0.0)
            .sqrt()
    }

    /// Place the cup and its liquid on every frame of `pose`; clip.glass / clip.water are the clip's own keys.
    pub fn place(&self, clip: &Clip, rig: &Rig, pose: &mut Pose, t: &[f64]) -> Result<(), String> {
        let n = t.len();
        let glass = clip_val(clip.glass.as_ref(), t, rig.hidden_scale)?;
        let water = clip_val(clip.water.as_ref(), t, self.full_level)?;
        let all: Vec<usize> = (0..rig.bones.len()).collect();
        let parent = rig.bones[self.bone]
            .parent
            .ok_or("the cup bone needs a parent")?;
        let mut previous: Option<[f64; 3]> = None;
        let base_h = self.base / self.height;
        for i in 0..n {
            let world = rig.forward(pose, i, &all);
            let pl = world[&self.hands[0]].transform_point3(self.palms[0]);
            let pr = world[&self.hands[1]].transform_point3(self.palms[1]);
            let col1 = |b: usize| {
                let c = world[&b].col(1).truncate();
                c / c.length()
            };
            let up = (col1(self.hands[0]) + col1(self.hands[1])).normalize();
            let mut across = pr - pl;
            across = (across - up * across.dot(up)).normalize();
            let s = glass[i];
            let m = DMat4::from_cols(
                (across * s).extend(0.0),
                (up * s).extend(0.0),
                (across.cross(up) * s).extend(0.0),
                (((pl + pr) / 2.0) - up * self.grip * s).extend(1.0),
            );
            let local = (world[&parent] * rig.bones[parent].rest_inv * rig.bones[self.bone].rest)
                .inverse()
                * m;
            let cols = [0, 1, 2].map(|j| local.col(j).truncate());
            let scale = cols.map(|c| c.length());
            let q = DQuat::from_mat3(&DMat3::from_cols(
                cols[0] / scale[0],
                cols[1] / scale[1],
                cols[2] / scale[2],
            ))
            .normalize();
            let e = to_euler_compat(q, previous);
            previous = Some(e);
            let bp = &mut pose.bones[self.bone];
            bp.loc[i] = local.w_axis.truncate().to_array();
            bp.rot[i] = e.map(f64::to_degrees);
            bp.scale[i] = scale;
            let level = water[i];
            let height = (level - base_h) / (self.full_level - base_h);
            let radius =
                self.inner_r(level * self.height) / self.inner_r(self.full_level * self.height);
            pose.bones[self.liquid].scale[i] = [radius, height, radius];
        }
        // a cup nobody sees holds frame 0's place: per-frame keys on a hidden part only cost bytes
        if !glass.iter().any(|&g| g > rig.hidden_scale * 1.01) {
            let b = &mut pose.bones[self.bone];
            for i in 1..n {
                b.loc[i] = b.loc[0];
                b.rot[i] = b.rot[0];
                b.scale[i] = b.scale[0];
            }
        }
        Ok(())
    }
}

fn clip_val(e: Option<&Value>, t: &[f64], default: f64) -> Result<Vec<f64>, String> {
    match e {
        Some(e) => {
            let v: Val = expr::eval(e, t)?;
            Ok((0..t.len()).map(|i| v.row(i)[0]).collect())
        }
        None => Ok(vec![default; t.len()]),
    }
}
