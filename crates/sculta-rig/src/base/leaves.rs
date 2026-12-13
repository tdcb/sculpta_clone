//! The leaves: two sheets (top and bottom) of a grid, welded along the rim, with a baked tint. Ported from `leaf_points` and
//! `build_leaf` (`remove_doubles`, `recalc_face_normals`); the wilted copy has the same vertices in the same order.
use super::{num, nums, R};
use crate::mesh::outward;
use glam::DVec3;
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct LeafSpec {
    pub name: String,
    pub base: DVec3,
    pub angle: f64,
    pub lean: f64,
    pub length: f64,
    pub width: f64,
    pub roll: f64,
}

#[derive(Clone, Debug)]
pub struct LeafCfg {
    pub specs: Vec<LeafSpec>,
    pub seated: Vec<LeafSpec>,
    pub steps: (usize, usize),
    pub thickness: f64,
    pub curl: f64,
    pub groove: f64,
    pub shape: (f64, f64),
    pub facing: f64,
    pub wilt: (f64, f64, f64, f64), // curl, fold, sag, narrow
    pub dark: [f64; 3],
    pub light: [f64; 3],
    pub merge: f64,
}

fn spec(v: &Value) -> R<LeafSpec> {
    let b = crate::fit::need(nums(v, "base")?, 3, "base")?;
    Ok(LeafSpec {
        name: v["name"].as_str().ok_or("leaf without name")?.to_string(),
        base: DVec3::new(b[0], b[1], b[2]),
        angle: num(v, "angle")?,
        lean: num(v, "lean")?,
        length: num(v, "length")?,
        width: num(v, "width")?,
        roll: num(v, "roll")?,
    })
}

impl LeafCfg {
    pub fn from_json(v: &Value) -> R<LeafCfg> {
        let list = |k: &str| -> R<Vec<LeafSpec>> {
            v[k].as_array()
                .ok_or_else(|| format!("leaves.{k}: not a list"))?
                .iter()
                .map(spec)
                .collect()
        };
        let steps = crate::fit::need(nums(v, "steps")?, 2, "steps")?;
        let shape = crate::fit::need(nums(v, "shape")?, 2, "shape")?;
        let (ns, nt) = (
            crate::fit::size(steps[0], "leaves.steps[0]")?,
            crate::fit::size(steps[1], "leaves.steps[1]")?,
        );
        // a zero axis divides by zero in the grid; the product is the vertex count of both sheets
        if ns == 0 || nt == 0 {
            return Err("leaves.steps: both counts must be at least 1".into());
        }
        crate::fit::size((ns * nt) as f64, "leaves.steps[0] x steps[1]")?;
        let w = &v["wilt"];
        let rgb = |k: &str| -> R<[f64; 3]> {
            let c = crate::fit::need(nums(v, k)?, 3, "c")?;
            Ok([c[0], c[1], c[2]])
        };
        Ok(LeafCfg {
            specs: list("specs")?,
            seated: list("seated")?,
            steps: (ns, nt),
            thickness: num(v, "thickness")?,
            curl: num(v, "curl")?,
            groove: num(v, "groove")?,
            shape: (shape[0], shape[1]),
            facing: num(v, "facing")?,
            wilt: (
                num(w, "CURL")?,
                num(w, "FOLD")?,
                num(w, "SAG")?,
                num(w, "NARROW")?,
            ),
            dark: rgb("dark")?,
            light: rgb("light")?,
            merge: num(v, "merge")?,
        })
    }

    /// `leaf_frame`: along, across and up of the blade.
    fn frame(&self, s: &LeafSpec) -> (DVec3, DVec3, DVec3) {
        let (a, l) = (s.angle.to_radians(), s.lean.to_radians());
        let along = DVec3::new(a.cos() * l.cos(), -l.sin(), a.sin() * l.cos());
        let up = DVec3::new(0.0, -1.0, self.facing);
        let up = (up - along * up.dot(along)).normalize();
        let r = s.roll.to_radians();
        let up =
            up * r.cos() + along.cross(up) * r.sin() + along * (along.dot(up) * (1.0 - r.cos()));
        (along, along.cross(up).normalize(), up)
    }

    /// Half-width profile along the leaf, peak 1.
    fn outline(&self, s: f64) -> f64 {
        let (a, b) = self.shape;
        let peak = a / (a + b);
        s.powf(a) * (1.0 - s).powf(b) / (peak.powf(a) * (1.0 - peak).powf(b))
    }

    /// `leaf_points`: the two sheets (top, bottom) as (ns+1)*(nt+1) points, row i (along) major, and the `s` of each row.
    pub fn points(
        &self,
        s: &LeafSpec,
        steps: (usize, usize),
        wilt: f64,
        vein: bool,
    ) -> ([Vec<DVec3>; 2], Vec<f64>) {
        let (along, across, up) = self.frame(s);
        let (ns, nt) = steps;
        let half = s.width / 2.0;
        let ss: Vec<f64> = (0..=ns).map(|i| i as f64 / ns as f64).collect();
        // `vein`: the points across crowd at the midrib as well as at the rims, so a coarser grid keeps the groove sharp
        let tt: Vec<f64> = (0..=nt)
            .map(|j| {
                if vein {
                    let u = -1.0 + 2.0 * j as f64 / nt as f64; // numpy linspace(-1, 1, nt + 1)
                    u.signum_or_zero() * (1.0 - (std::f64::consts::PI * u.abs()).cos()) / 2.0
                } else {
                    -(std::f64::consts::PI * j as f64 / nt as f64).cos()
                }
            })
            .collect();
        let (wc, wf, wsag, wn) = self.wilt;
        let curl = self.curl + wilt * (wc - self.curl);
        let fold = 0.12 + wilt * (wf - 0.12);
        let mut sheets = [vec![], vec![]];
        for &sv in &ss {
            for &t in &tt {
                let width = self.outline(sv) * half * (1.0 - wilt * wn);
                let puff = self.thickness
                    * self.outline(sv).powf(0.6)
                    * (1.0 - t * t).clamp(0.0, 1.0).sqrt();
                let vein = 1.0 - self.groove * (-(t / 0.12).powi(2)).exp() * (1.0 - sv).powf(0.5);
                let mid = curl * s.length * sv * sv + fold * t.abs() * width;
                let sag = DVec3::new(0.0, 0.0, -1.0) * (wilt * wsag * s.length * sv * sv);
                let at =
                    |h: f64| s.base + along * (sv * s.length) + across * (t * width) + up * h + sag;
                sheets[0].push(at(mid + puff * vein * 0.65));
                sheets[1].push(at(mid - puff * 0.35));
            }
        }
        (sheets, ss)
    }

    /// The `s` of the tallest point of the seated leaves, over both sheets: 1 / the design scale of every pose.
    pub fn seated_top(&self) -> f64 {
        self.seated
            .iter()
            .flat_map(|s| {
                let (sheets, _) = self.points(s, (40, 24), 0.0, false);
                sheets.into_iter().flatten().map(|p| p.z)
            })
            .fold(f64::MIN, f64::max)
    }

    /// `build_leaf`: welded vertices (first of a cluster kept), the faces' winding outward, a baked tint per vertex.
    pub fn build(&self, s: &LeafSpec, wilt: f64) -> LeafMesh {
        let (ns, nt) = self.steps;
        let (sheets, rows) = self.points(s, self.steps, wilt, true);
        let (mut v, mut tint) = (vec![], vec![]);
        let mut grid = [
            vec![0usize; (ns + 1) * (nt + 1)],
            vec![0usize; (ns + 1) * (nt + 1)],
        ];
        for side in 0..2 {
            for i in 0..=ns {
                for j in 0..=nt {
                    let k = i * (nt + 1) + j;
                    if side == 1 && (j == 0 || j == nt) {
                        grid[1][k] = grid[0][k]; // the two sheets share the rim
                        continue;
                    }
                    grid[side][k] = v.len();
                    v.push(sheets[side][k]);
                    let glow = (0.25 + 0.85 * rows[i].powf(0.8)).min(1.0)
                        * if side == 0 { 1.0 } else { 0.55 };
                    tint.push(
                        [0, 1, 2].map(|c| self.dark[c] + (self.light[c] - self.dark[c]) * glow),
                    );
                }
            }
        }
        let mut faces: Vec<Vec<usize>> = vec![];
        for side in 0..2 {
            for i in 0..ns {
                for j in 0..nt {
                    let g = |a: usize, b: usize| grid[side][a * (nt + 1) + b];
                    let q = [g(i, j), g(i + 1, j), g(i + 1, j + 1), g(i, j + 1)];
                    faces.push(if side == 0 {
                        q.to_vec()
                    } else {
                        q.iter().rev().copied().collect()
                    });
                }
            }
        }
        // remove_doubles: every vertex within `merge` of an earlier one takes its place
        let (keep, remap) = weld(&v, self.merge);
        let faces: Vec<Vec<usize>> = faces
            .into_iter()
            .filter_map(|f| {
                let mut f: Vec<usize> = f.iter().map(|&i| remap[i]).collect();
                f.dedup();
                while f.len() > 1 && f[0] == f[f.len() - 1] {
                    f.pop();
                }
                (f.len() >= 3).then_some(f)
            })
            .collect();
        let verts: Vec<DVec3> = keep.iter().map(|&i| v[i]).collect();
        let index: Vec<usize> = {
            let mut m = vec![usize::MAX; v.len()];
            for (n, &i) in keep.iter().enumerate() {
                m[i] = n;
            }
            m
        };
        let faces: Vec<Vec<usize>> = faces
            .into_iter()
            .map(|f| f.into_iter().map(|i| index[i]).collect())
            .collect();
        let faces = outward(&verts, &faces);
        LeafMesh {
            tint: keep.iter().map(|&i| tint[i]).collect(),
            verts,
            faces,
            source: keep,
        }
    }
}

/// Positions within `eps` of an earlier one are merged into it: (the indices kept, in order; old index -> kept old index).
fn weld(v: &[DVec3], eps: f64) -> (Vec<usize>, Vec<usize>) {
    let (mut keep, mut flat) = (vec![], vec![0usize; v.len()]);
    for i in 0..v.len() {
        let twin = keep
            .iter()
            .copied()
            .find(|&j: &usize| (v[i] - v[j]).abs().max_element() <= eps);
        flat[i] = twin.unwrap_or(i);
        if twin.is_none() {
            keep.push(i);
        }
    }
    (keep, flat)
}

trait SignumOrZero {
    fn signum_or_zero(self) -> f64;
}
impl SignumOrZero for f64 {
    fn signum_or_zero(self) -> f64 {
        if self > 0.0 {
            1.0
        } else if self < 0.0 {
            -1.0
        } else {
            0.0
        }
    }
}

/// A built leaf: vertices (design units), faces and the baked tint (linear RGB) per vertex; `source[i]` is the vertex of the
/// unwelded grid that vertex `i` is (so a wilted copy, built the same way, lines up index for index).
pub struct LeafMesh {
    pub verts: Vec<DVec3>,
    pub faces: Vec<Vec<usize>>,
    pub tint: Vec<[f64; 3]>,
    pub source: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cfg() -> LeafCfg {
        let l = json!({"name": "leaf_l", "base": [0.03, 0.035, 0.8], "angle": 131, "lean": 12, "length": 0.255, "width": 0.185, "roll": -8});
        LeafCfg::from_json(&json!({
            "specs": [l], "seated": [l], "steps": [28, 14], "thickness": 0.03, "curl": 0.05, "groove": 0.5, "shape": [0.85, 0.85],
            "facing": 0.5, "wilt": {"CURL": -0.3, "FOLD": 0.42, "SAG": 0.2, "NARROW": 0.1}, "dark": [0.1, 0.2, 0.0],
            "light": [0.2, 0.3, 0.0], "merge": 1e-6
        }))
        .unwrap()
    }

    #[test]
    fn a_leaf_welds_at_its_two_tips_and_keeps_the_wilted_copy_in_step() {
        let c = cfg();
        let (fresh, wilted) = (c.build(&c.specs[0], 0.0), c.build(&c.specs[0], 1.0));
        // 784 quads, the 14 + 14 at the stalk and at the tip of each sheet become triangles: 1512 triangles
        let tris: usize = fresh.faces.iter().map(|f| f.len() - 2).sum();
        assert_eq!(tris, 1512);
        assert_eq!(fresh.verts.len(), wilted.verts.len());
        assert_eq!(fresh.source, wilted.source);
        assert!(fresh
            .verts
            .iter()
            .zip(&wilted.verts)
            .any(|(a, b)| a.distance(*b) > 0.01));
    }
}
