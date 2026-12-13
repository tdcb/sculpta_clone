//! Skin weights: the trunk's table (body, head, feet, seat, face), the arms' table (the lump takes the body's weights, then
//! upper arm / forearm / hand), the shoulders' follow, surface carry for garments, and `skin` (at most four influences).
use super::arms::ArmsField;
use super::{num, nums, R};
use crate::geom::Bvh;
use crate::sdf::{left_arm, left_hand, sd_round_cone, Shape};
use crate::tex::smoothstep;
use glam::{DVec3, Vec3};
use serde_json::Value;

pub struct WeightsCfg {
    pub trunk: Vec<String>,
    pub arm_names: Vec<String>,
    pub smooth_body: usize,
    pub smooth_arm: usize,
    pub smooth_leg: usize,
    pub leg_back_fade: (f64, f64),
    pub leg_back_above: (f64, f64),
    pub head_blend: (f64, f64),
    pub seat_blend: (f64, f64),
    pub face_blend: (f64, f64),
    pub face_sides: (f64, f64),
    pub face_pivot_z: f64, // model units: the `face` bone's pivot
    pub max_influences: usize,
    pub follow: Follow,
}

pub struct Follow {
    pub near: f64,
    pub far: f64,
    pub share: f64,
    pub body_z: (f64, f64),
    pub below: (f64, f64),
    pub front: (f64, f64),
}

fn pair(v: &Value, k: &str) -> R<(f64, f64)> {
    let a = crate::fit::need(nums(v, k)?, 2, "a")?;
    Ok((a[0], a[1]))
}

fn names(v: &Value, k: &str) -> R<Vec<String>> {
    v[k].as_array()
        .ok_or_else(|| format!("weights.{k}"))?
        .iter()
        .enumerate()
        .map(|(i, s)| {
            s.as_str()
                .map(String::from)
                .ok_or_else(|| format!("weights.{k}[{i}]: not a string"))
        })
        .collect()
}

impl WeightsCfg {
    pub fn from_json(v: &Value) -> R<WeightsCfg> {
        let s = &v["smooth"];
        let f = &v["shirt_shoulder"];
        let trunk = names(v, "trunk")?;
        // `trunk_table` builds six columns and `arm_tables` offsets the arm columns by this length
        if trunk.len() != 6 {
            return Err("weights.trunk: needs exactly 6 names".into());
        }
        let arm_names = names(v, "arm_names")?;
        // `arm_tables` writes upper, fore and hand columns for each side
        if arm_names.len() != 6 {
            return Err("weights.arm_names: needs exactly 6 names".into());
        }
        Ok(WeightsCfg {
            trunk,
            arm_names,
            smooth_body: crate::fit::size(num(s, "body")?, "body")?,
            smooth_arm: crate::fit::size(num(s, "arm")?, "arm")?,
            smooth_leg: crate::fit::size(num(s, "leg")?, "leg")?,
            leg_back_fade: pair(v, "leg_back_fade")?,
            leg_back_above: pair(v, "leg_back_above")?,
            head_blend: pair(v, "head_blend")?,
            seat_blend: pair(v, "seat_blend")?,
            face_blend: pair(v, "face_blend")?,
            face_sides: pair(v, "face_sides")?,
            face_pivot_z: num(v, "face_pivot_z")?,
            max_influences: crate::fit::size(num(v, "max_influences")?, "max_influences")?,
            follow: Follow {
                near: num(f, "near")?,
                far: num(f, "far")?,
                share: num(f, "share")?,
                body_z: pair(f, "body_z")?,
                below: pair(f, "below")?,
                front: pair(f, "front")?,
            },
        })
    }
}

/// `smooth`: each pass averages a row with the mean of its edge neighbours (half and half).
pub fn smooth(table: &[Vec<f64>], edges: &[(usize, usize)], passes: usize) -> Vec<Vec<f64>> {
    let n = table.len();
    let mut degree = vec![0.0f64; n];
    for &(a, b) in edges {
        degree[a] += 1.0;
        degree[b] += 1.0;
    }
    let mut t = table.to_vec();
    for _ in 0..passes {
        let mut total = vec![vec![0.0; t.first().map_or(0, Vec::len)]; n];
        for &(a, b) in edges {
            for k in 0..total[a].len() {
                total[a][k] += t[b][k];
                total[b][k] += t[a][k];
            }
        }
        for i in 0..n {
            for k in 0..t[i].len() {
                t[i][k] = 0.5 * t[i][k] + 0.5 * total[i][k] / degree[i].max(1.0);
            }
        }
    }
    t
}

/// What the weights need of the model's frame.
pub struct Frame {
    pub scale: f64,
    pub offset: DVec3,
    pub lift: f64,
}

impl Frame {
    pub fn to_model(&self, p: DVec3) -> DVec3 {
        p * self.scale + self.offset
    }
    pub fn to_design(&self, p: DVec3) -> DVec3 {
        (p - self.offset) / self.scale
    }
}

/// The `face` bone's share of the head at model points: 0 below the neck band, 1 from just under the pivot, fading out
/// towards her sides.
pub fn face_share(c: &WeightsCfg, co: DVec3) -> f64 {
    let p = c.face_pivot_z;
    smoothstep(co.z, p - c.face_blend.0, p - c.face_blend.1)
        * (1.0 - smoothstep(co.x.abs(), c.face_sides.0, c.face_sides.1))
}

/// `trunk_table`: columns body, head, foot_l, foot_r, seat, face (the order of `cfg.trunk`). `groups` are the soft
/// body / foot_l / foot_r shares per vertex, `model` the vertices in model units, `edges` the mesh's.
pub fn trunk_table(
    c: &WeightsCfg,
    frame: &Frame,
    body_base: f64,
    groups: &[Vec<f64>],
    model: &[DVec3],
    edges: &[(usize, usize)],
) -> Vec<Vec<f64>> {
    let table: Vec<Vec<f64>> = (0..model.len())
        .map(|i| {
            let head = smoothstep(model[i].z - frame.lift, c.head_blend.0, c.head_blend.1);
            let g = &groups[i];
            vec![g[0] * (1.0 - head), g[0] * head, g[1], g[2]]
        })
        .collect();
    let mut table = smooth(&table, edges, c.smooth_body);
    if c.smooth_leg > 0 {
        // the legs' share is spread over a wider band of the bottom so the skin there shears evenly
        let feet = smooth(
            &table.iter().map(|r| r[2..4].to_vec()).collect::<Vec<_>>(),
            edges,
            c.smooth_leg,
        );
        table = (0..model.len())
            .map(|i| {
                let design = frame.to_design(model[i]);
                let k = 1.0
                    - smoothstep(design.y, c.leg_back_fade.0, c.leg_back_fade.1)
                        * smoothstep(design.z, c.leg_back_above.0, c.leg_back_above.1);
                let f = [feet[i][0] * k, feet[i][1] * k];
                let tr = table[i][0] + table[i][1];
                let (b, h) = (table[i][0] / tr.max(1e-9), table[i][1] / tr.max(1e-9));
                let rest = 1.0 - (f[0] + f[1]);
                vec![b * rest, h * rest, f[0], f[1]]
            })
            .collect();
    }
    (0..model.len())
        .map(|i| {
            let r = &table[i];
            let seat = 1.0
                - smoothstep(
                    model[i].z - frame.lift - body_base,
                    c.seat_blend.0,
                    c.seat_blend.1,
                );
            let face = face_share(c, model[i]);
            vec![
                r[0] * (1.0 - seat),
                r[1] * (1.0 - face),
                r[2],
                r[3],
                r[0] * seat,
                r[1] * face,
            ]
        })
        .collect()
}

/// The nearest of `source` to each point (first of equals).
pub fn nearest(source: &[DVec3], points: &[DVec3]) -> Vec<usize> {
    crate::geom::par_map(points.len(), |i| {
        let p = points[i];
        let (mut best, mut bd) = (0, f64::MAX);
        for (j, s) in source.iter().enumerate() {
            let d = (*s - p).length_squared();
            if d < bd {
                (best, bd) = (j, d);
            }
        }
        best
    })
}

/// `arm_tables`: columns `trunk` + upper/fore/hand of each side; the lump takes the body's own weights. Returns the table,
/// the lump share and the left hand's share (the `hand_share` of the hand targets).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the reference function it ports"
)]
pub fn arm_tables(
    c: &WeightsCfg,
    frame: &Frame,
    shape: &Shape,
    arms_field: &ArmsField,
    member_softness: f64,
    lump_softness: f64,
    arms_model: &[DVec3],
    edges: &[(usize, usize)],
    body_model: &[DVec3],
    body_table: &[Vec<f64>],
) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
    let n = arms_model.len();
    let left: Vec<bool> = arms_model.iter().map(|p| p.x < 0.0).collect();
    let p: Vec<DVec3> = arms_model
        .iter()
        .zip(&left)
        .map(|(&m, &l)| {
            let d = frame.to_design(m);
            if l {
                d
            } else {
                DVec3::new(-d.x, d.y, d.z)
            }
        })
        .collect();
    let ((a, ra), (b, rb), (cc, rc)) = (shape.arm[0], shape.arm[1], shape.arm[2]);
    let hand = left_hand(shape, &p);
    let arm = left_arm(shape, &p);
    let lump = arms_field.design_lump(&p);
    let rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let d = [
                sd_round_cone(p[i], a, b, ra, rb),
                sd_round_cone(p[i], b, cc, rb, rc),
                hand[i],
            ];
            let m = d.iter().copied().fold(f64::INFINITY, f64::min);
            let w: Vec<f64> = d
                .iter()
                .map(|d| (-(d - m) / member_softness).exp())
                .collect();
            let s: f64 = w.iter().sum();
            let share = 1.0
                / (1.0
                    + ((arm[i] - lump[i]) / lump_softness)
                        .clamp(-50.0, 50.0)
                        .exp());
            vec![
                1.0 - share,
                w[0] / s * share,
                w[1] / s * share,
                w[2] / s * share,
            ]
        })
        .collect();
    let table = smooth(&rows, edges, c.smooth_arm);
    let near = nearest(body_model, arms_model);
    let nt = c.trunk.len();
    let out = (0..n)
        .map(|i| {
            let mut r = vec![0.0; nt + 6];
            for k in 0..nt {
                r[k] = body_table[near[i]][k] * table[i][0];
            }
            let off = if left[i] { nt } else { nt + 3 };
            r[off..off + 3].copy_from_slice(&table[i][1..4]);
            r
        })
        .collect();
    let lump_share = table.iter().map(|r| r[0]).collect();
    let hand_share = table.iter().map(|r| r[3]).collect();
    (out, lump_share, hand_share)
}

/// `shoulder_follow`: shares of upper_l / upper_r for model points near the shoulders; with `under_collar` only below the
/// collar, so the collar, the neck and the face never follow an arm.
pub fn shoulder_follow(
    c: &WeightsCfg,
    frame: &Frame,
    shoulder: DVec3,
    co: &[DVec3],
    under_collar: bool,
) -> Vec<[f64; 2]> {
    let f = &c.follow;
    co.iter()
        .map(|&m| {
            let p = frame.to_design(m);
            let mut out = [0.0; 2];
            for (j, side) in [1.0, -1.0].into_iter().enumerate() {
                let rel = p - shoulder * DVec3::new(side, 1.0, 1.0);
                let d = rel.length();
                let side_below = smoothstep(-rel.z, f.below.0, f.below.1)
                    * smoothstep(rel.y, f.front.0, f.front.1);
                out[j] = f.share * (1.0 - smoothstep(d, f.near, f.far)) * (1.0 - side_below);
            }
            if under_collar {
                let k = 1.0 - smoothstep(p.z, f.body_z.0, f.body_z.1);
                out = [out[0] * k, out[1] * k];
            }
            out
        })
        .collect()
}

/// `skin`'s table: at most `max` influences per vertex above 1e-3, renormalised.
pub fn limit(table: &[Vec<f64>], max: usize) -> Vec<Vec<f64>> {
    table
        .iter()
        .map(|row| {
            let mut order: Vec<usize> = (0..row.len()).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            let mut out = vec![0.0; row.len()];
            for &k in order.iter().take(max) {
                if row[k] > 1e-3 {
                    out[k] = row[k];
                }
            }
            let s: f64 = out.iter().sum();
            out.iter().map(|x| x / s).collect()
        })
        .collect()
}

/// The triangle of the surface under each point (its index in `tris`) and the point's barycentric weights in it, summing to 1
/// (None: no triangles).
pub fn surface_hits(
    verts: &[DVec3],
    tris: &[[u32; 3]],
    points: &[DVec3],
) -> Vec<Option<(usize, [f64; 3])>> {
    let v32: Vec<Vec3> = verts.iter().map(|p| p.as_vec3()).collect();
    let bvh = Bvh::new(&v32, tris);
    crate::geom::par_map(points.len(), |i| {
        let h = bvh.nearest(points[i].as_vec3(), f32::INFINITY)?;
        let t = tris[h.tri];
        let (a, b, c) = (
            verts[t[0] as usize],
            verts[t[1] as usize],
            verts[t[2] as usize],
        );
        let (v0, v1, v2) = (b - a, c - a, h.point.as_dvec3() - a);
        let (d00, d01, d11, d20, d21) =
            (v0.dot(v0), v0.dot(v1), v1.dot(v1), v2.dot(v0), v2.dot(v1));
        let den = d00 * d11 - d01 * d01;
        // a zero-area triangle: its first corner (dividing would give NaN)
        let (u, w) = if den.abs() < 1e-18 {
            (0.0, 0.0)
        } else {
            ((d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den)
        };
        let bary = [
            (1.0 - u - w).clamp(0.0, 1.0),
            u.clamp(0.0, 1.0),
            w.clamp(0.0, 1.0),
        ];
        let sum: f64 = bary.iter().sum();
        Some((h.tri, bary.map(|x| x / sum)))
    })
}

/// Weights of the source surface under each point, blended across the triangle it lies over, so a garment bends exactly like
/// the skin below it.
pub fn surface_weights(
    verts: &[DVec3],
    tris: &[[u32; 3]],
    table: &[Vec<f64>],
    points: &[DVec3],
) -> Vec<Vec<f64>> {
    let k = table.first().map_or(0, Vec::len);
    surface_hits(verts, tris, points)
        .into_iter()
        .map(|h| match h {
            None => vec![0.0; k],
            Some((t, bary)) => (0..k)
                .map(|j| {
                    (0..3)
                        .map(|m| bary[m] * table[tris[t][m] as usize][j])
                        .sum()
                })
                .collect(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothing_averages_with_the_neighbours_and_keeps_a_constant() {
        let edges = [(0, 1), (1, 2)];
        let t = smooth(&[vec![1.0], vec![0.0], vec![0.0]], &edges, 1);
        assert_eq!(t, vec![vec![0.5], vec![0.25], vec![0.0]]);
        let c = smooth(&[vec![0.7], vec![0.7], vec![0.7]], &edges, 5);
        assert!(c.iter().all(|r| (r[0] - 0.7).abs() < 1e-12));
    }

    #[test]
    fn skin_keeps_the_four_strongest_and_renormalises() {
        let t = limit(&[vec![0.4, 0.3, 0.2, 0.05, 0.05, 0.0005]], 4);
        assert_eq!(t[0][5], 0.0);
        assert!((t[0].iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(t[0][0] > t[0][1] && t[0][3] > 0.0 && t[0][4] == 0.0 || t[0][3] == 0.0);
    }

    #[test]
    fn surface_weights_blend_across_the_triangle() {
        let v = [DVec3::ZERO, DVec3::X, DVec3::Y];
        let w = surface_weights(
            &v,
            &[[0, 1, 2]],
            &[vec![1.0, 0.0], vec![0.0, 1.0], vec![0.0, 0.0]],
            &[DVec3::new(0.25, 0.25, 0.1)],
        );
        assert!((w[0][0] - 0.5).abs() < 1e-6 && (w[0][1] - 0.25).abs() < 1e-6);
        // a triangle collapsed to a point gives its first corner's weights, not NaN
        let p = DVec3::new(0.5, 0.5, 0.0);
        let w = surface_weights(
            &[p, p, p],
            &[[0, 1, 2]],
            &[vec![1.0, 0.0], vec![0.0, 1.0], vec![0.0, 0.0]],
            &[DVec3::new(0.5, 0.5, 0.1)],
        );
        assert_eq!(w[0], vec![1.0, 0.0]);
    }
}
