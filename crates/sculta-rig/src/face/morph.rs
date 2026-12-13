//! The face parts' body-weight morph targets (`weight_points`' face kinds) and the lift that keeps a turned pupil clear of
//! the eye white at its slim and chubby shapes.
use super::lids::Eye;
use crate::sdf::{self, Shape};
use glam::DVec3;

/// How a part of the face follows the body's weight.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Seen from the front it keeps its place and moves in depth with the face (eye, pupil, glint).
    Face,
    /// ... and rides on the cheeks (freckles, blush, bags, sweat).
    Cheeks,
    /// The mouth's layers: one depth move per column (slim: measured at the front layer, chubby: at the mean height).
    MouthStack,
    /// The closed-eye arcs: each rides with its own eye.
    Lid,
    /// The tired lids: with whichever of the eye's centre and top comes further forward.
    Eyelid,
}

pub struct Frame<'a> {
    pub shape: &'a Shape,
    pub scale: f64,
    pub offset: DVec3,
    /// The eyes of the build's design-space ray cast, in model units (the lids' frames).
    pub eyes: &'a [Eye],
}

impl Frame<'_> {
    pub fn to_design(&self, p: DVec3) -> DVec3 {
        (p - self.offset) / self.scale
    }
    pub fn to_model(&self, p: DVec3) -> DVec3 {
        self.offset + p * self.scale
    }
}

fn face_shift(f: &Frame, p: &[DVec3], w: f64, cheeks: bool) -> Vec<DVec3> {
    sdf::face_shift(f.shape, p, w, cheeks, &|s, p| sdf::field(s, p))
}

/// Where points of a part of this kind (model units) are at body weight `w`.
pub fn weight_points(f: &Frame, kind: Kind, co: &[DVec3], w: f64) -> Vec<DVec3> {
    let p: Vec<DVec3> = co.iter().map(|&c| f.to_design(c)).collect();
    let q: Vec<DVec3> = match kind {
        Kind::Face => face_shift(f, &p, w, false),
        Kind::Cheeks => face_shift(f, &p, w, true),
        Kind::MouthStack => {
            let z = if w < 0.0 {
                p.iter().map(|q| q.z).fold(f64::MIN, f64::max)
            } else {
                // numpy mean: pairwise sums in blocks, close enough to a plain one at this size (the tripwire is 1e-9)
                p.iter().map(|q| q.z).sum::<f64>() / p.len() as f64
            };
            let r: Vec<DVec3> = p.iter().map(|q| DVec3::new(q.x, q.y, z)).collect();
            let moved = face_shift(f, &r, w, false);
            p.iter()
                .zip(r.iter().zip(&moved))
                .map(|(q, (r, m))| *q + (*m - *r))
                .collect()
        }
        Kind::Lid | Kind::Eyelid => {
            let eyes: Vec<DVec3> = f.eyes.iter().map(|e| f.to_design(e.at)).collect();
            let mut moved: Vec<DVec3> = face_shift(f, &eyes, w, false)
                .iter()
                .zip(&eyes)
                .map(|(a, b)| *a - *b)
                .collect();
            if kind == Kind::Eyelid {
                // the tired lid covers the eye's upper half, which the weight tips more than the eye's centre
                let tops: Vec<DVec3> = f
                    .eyes
                    .iter()
                    .map(|e| f.to_design(e.at + e.up * e.r))
                    .collect();
                let normals: Vec<DVec3> = f
                    .eyes
                    .iter()
                    .zip(&eyes)
                    .map(|(e, c)| f.to_design(e.at + e.n) - *c)
                    .collect();
                let top_moved: Vec<DVec3> = face_shift(f, &tops, w, false)
                    .iter()
                    .zip(&tops)
                    .map(|(a, b)| *a - *b)
                    .collect();
                for k in 0..moved.len() {
                    if (top_moved[k] - moved[k]).dot(normals[k]) > 0.0 {
                        moved[k] = top_moved[k];
                    }
                }
            }
            let mid = (eyes[0].x + eyes[1].x) / 2.0;
            let first_left = eyes[0].x < eyes[1].x;
            p.iter()
                .map(|q| {
                    *q + if (q.x < mid) == first_left {
                        moved[0]
                    } else {
                        moved[1]
                    }
                })
                .collect()
        }
    };
    q.into_iter().map(|q| f.to_model(q)).collect()
}

/// Lift the pupils' and glints' slim and chubby targets out from the pupil bone's head, each point just as far as it must so
/// the turned pupil stays `gap` above the eye white at every turn up to `turn` (pitch, yaw degrees). `white` is the eye's
/// polygons at the target (absolute positions); `pivots`: the pupil bone heads. `part`: (positions of this target, lift in gaps).
pub struct Clear<'a> {
    pub eyes: &'a [Eye],
    pub pivots: &'a [DVec3],
    pub turn: (f64, f64),
    pub gap: f64,
}

/// One side's planes: (centroid, outward normal) of each polygon of the white whose centroid is on that side. The host reads
/// the white's shape key as float32 and takes centroids and cross products in float32; the planes are rounded the same way.
fn planes(white: &[DVec3], faces: &[Vec<usize>], left: bool) -> Vec<(DVec3, DVec3)> {
    let at = |i: usize| -> [f32; 3] { [white[i].x as f32, white[i].y as f32, white[i].z as f32] };
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let wide = |a: [f32; 3]| DVec3::new(a[0] as f64, a[1] as f64, a[2] as f64);
    let mut out: Vec<(DVec3, DVec3)> = vec![];
    for f in faces {
        let corners: Vec<[f32; 3]> = f.iter().map(|&i| at(i)).collect();
        let mut sum = [0f32; 3];
        for c in &corners {
            for k in 0..3 {
                sum[k] += c[k];
            }
        }
        let n = f.len() as f32;
        let q = [sum[0] / n, sum[1] / n, sum[2] / n];
        if (q[0] < 0.0) != left {
            continue;
        }
        out.push((
            wide(q),
            wide(cross(
                sub(corners[1], corners[0]),
                sub(corners[2], corners[0]),
            )),
        ));
    }
    let centre = out.iter().map(|p| p.0).sum::<DVec3>() / out.len() as f64;
    for (q, n) in &mut out {
        let s = n.dot(*q - centre);
        *n *= if s > 0.0 {
            1.0
        } else if s < 0.0 {
            -1.0
        } else {
            0.0
        };
    }
    out
}

/// Per point: the least distance from `c` that clears the white at every turn.
fn need(
    c: &Clear,
    e: &Eye,
    pivot: DVec3,
    planes: &[(DVec3, DVec3)],
    points: &[DVec3],
    extra: f64,
) -> Vec<(f64, f64, DVec3)> {
    let (right, up) = (e.right, e.up);
    let normal = right.cross(up);
    let pitch = turns(c.turn.0);
    let yaw = turns(c.turn.1);
    points
        .iter()
        .map(|&pt| {
            let d = pt - pivot;
            let rad = d.length();
            let u = DVec3::new(d.dot(right), d.dot(up), d.dot(normal)) / rad;
            let mut worst = 0.0f64;
            for &p in &pitch {
                let (sp, cp) = p.sin_cos();
                let (y1, z1) = (u.y * cp - u.z * sp, u.y * sp + u.z * cp);
                for &y in &yaw {
                    let (sy, cy) = y.sin_cos();
                    let (x2, z2) = (u.x * cy + z1 * sy, -u.x * sy + z1 * cy);
                    let ru = right * x2 + up * y1 + normal * z2;
                    let (mut out, mut into) = (f64::INFINITY, f64::NEG_INFINITY);
                    for &(q, n) in planes {
                        let nu = ru.dot(n);
                        let t = (q - pivot).dot(n) / if nu.abs() < 1e-12 { 1e-12 } else { nu };
                        if nu > 0.0 {
                            out = out.min(t);
                        }
                        if nu < 0.0 {
                            into = into.max(t);
                        }
                    }
                    if into < out {
                        worst = worst.max(out);
                    }
                }
            }
            (worst + c.gap + (extra - 1.0) * c.gap, rad, d / rad)
        })
        .collect()
}

fn turns(a: f64) -> Vec<f64> {
    let n = 2 * (a.round_ties_even() as usize) + 1;
    crate::fit::linspace(-a, a, n, true)
        .into_iter()
        .map(f64::to_radians)
        .collect()
}

/// Lifts `target` (absolute positions of a pupil or glint mesh at one weight; `extra` 1 for the pupil, 2 for the glint)
/// out from each eye's pivot where a turned pupil would meet the white (`white`, `faces`: the eye mesh at that weight).
/// Returns the number of points lifted and the largest lift.
pub fn clear_turned(
    c: &Clear,
    white: &[DVec3],
    faces: &[Vec<usize>],
    target: &mut [DVec3],
    extra: f64,
) -> (usize, f64) {
    let (mut lifted, mut most) = (0, 0.0f64);
    for (k, (e, &pivot)) in c.eyes.iter().zip(c.pivots).enumerate() {
        let left = k == 0;
        let pl = planes(white, faces, left);
        let mine: Vec<usize> = (0..target.len())
            .filter(|&i| (target[i].x < 0.0) == left)
            .collect();
        let pts: Vec<DVec3> = mine
            .iter()
            .map(|&i| target[i].as_vec3().as_dvec3())
            .collect();
        for ((&i, &pt), (req, rad, along)) in mine
            .iter()
            .zip(&pts)
            .zip(need(c, e, pivot, &pl, &pts, extra))
        {
            let lift = (req - rad).max(0.0);
            if req > rad {
                lifted += 1;
            }
            most = most.max(lift);
            target[i] = pt + along * lift;
        }
    }
    (lifted, most)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cube of faces for the eye white, centred at x = -3 (the left side), the pupil's pivot at its centre.
    fn cube() -> (Vec<DVec3>, Vec<Vec<usize>>) {
        let c = |x: f64, y: f64, z: f64| DVec3::new(x - 3.0, y, z);
        let v = vec![
            c(-1.0, -1.0, -1.0),
            c(1.0, -1.0, -1.0),
            c(1.0, 1.0, -1.0),
            c(-1.0, 1.0, -1.0),
            c(-1.0, -1.0, 1.0),
            c(1.0, -1.0, 1.0),
            c(1.0, 1.0, 1.0),
            c(-1.0, 1.0, 1.0),
        ];
        let f = vec![
            vec![0, 3, 2, 1],
            vec![4, 5, 6, 7],
            vec![0, 1, 5, 4],
            vec![2, 3, 7, 6],
            vec![1, 2, 6, 5],
            vec![0, 4, 7, 3],
        ];
        (v, f)
    }

    #[test]
    fn a_point_inside_the_white_is_lifted_to_clear_it_and_one_outside_stays() {
        let (white, faces) = cube();
        let e = Eye {
            at: DVec3::new(-3.0, 0.0, 1.0),
            n: DVec3::Z,
            right: DVec3::X,
            up: DVec3::Y,
            r: 1.0,
        };
        let pivots = [DVec3::new(-3.0, 0.0, 0.0)];
        let c = Clear {
            eyes: std::slice::from_ref(&e),
            pivots: &pivots,
            turn: (0.0, 0.0),
            gap: 0.1,
        };
        // one point short of the front face (inside), one beyond it
        let mut t = vec![DVec3::new(-3.0, 0.0, 0.5), DVec3::new(-3.0, 0.0, 1.5)];
        let (lifted, most) = clear_turned(&c, &white, &faces, &mut t, 1.0);
        assert_eq!(lifted, 1);
        assert!((most - 0.6).abs() < 1e-6, "{most}");
        assert!((t[0].z - 1.1).abs() < 1e-6, "{}", t[0].z);
        assert_eq!(t[1].z, 1.5);
    }
}
