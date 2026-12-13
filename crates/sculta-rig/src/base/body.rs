//! The body: the armless "underlay" belly (`build_body` with no arms, `reshade_body`), its soft part groups, its crease-shade
//! colour and box-projected UVs; and the fused body's extent that frames the model (`normalise`).
use super::{num, nums, R};
use crate::sdf::{
    armless_field, crease_shade, field, left_arm, part_distances, smax, snap_to_field,
    surface_nets, Part, Shape,
};
use crate::tex::smoothstep;
use glam::DVec3;
use serde_json::Value;

pub const MIRROR: DVec3 = DVec3::new(-1.0, 1.0, 1.0);

/// Rounded to single precision, as a Blender mesh keeps its vertices.
pub fn f32v(p: DVec3) -> DVec3 {
    DVec3::new(p.x as f32 as f64, p.y as f32 as f64, p.z as f32 as f64)
}

/// A linear colour stored the way a byte colour attribute keeps it (sRGB, 8 bits) and read back linear.
pub fn byte_colour(l: f64) -> f64 {
    let l = l.clamp(0.0, 1.0);
    let s = if l <= 0.0031308 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    let b = ((s as f32 * 255.0 + 0.5).floor() / 255.0) as f64;
    if b <= 0.04045 {
        b / 12.92
    } else {
        ((b + 0.055) / 1.055).powf(2.4)
    }
}

pub struct BodyCfg {
    pub part_softness: f64,
    pub group_min: f64,
    pub crease_tint: [f64; 3],
    pub felt_tile: f64,
    pub low_crease: Option<(f64, f64, f64)>, // low, high, kept
    pub group_names: Vec<String>,
}

impl BodyCfg {
    pub fn from_json(v: &Value) -> R<BodyCfg> {
        let t = crate::fit::need(nums(v, "crease_tint")?, 3, "crease_tint")?;
        let lc = &v["low_crease"];
        Ok(BodyCfg {
            part_softness: num(v, "part_softness")?,
            group_min: num(v, "group_min")?,
            crease_tint: [t[0], t[1], t[2]],
            felt_tile: num(v, "felt_tile")?,
            low_crease: if lc.is_null() {
                None
            } else {
                Some((num(lc, "low")?, num(lc, "high")?, num(lc, "kept")?))
            },
            group_names: super::strs(&v["group_names"], "body.group_names")?,
        })
    }
}

/// Min and max of a point set.
pub fn extent(p: impl IntoIterator<Item = DVec3>) -> (DVec3, DVec3) {
    p.into_iter().fold(
        (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)),
        |(lo, hi), p| (lo.min(p), hi.max(p)),
    )
}

/// The fused body's surface vertices (single precision), whose bounds, with the leaves' and the face's, centre the model.
pub fn fused_extent(shape: &Shape) -> (DVec3, DVec3) {
    let f = |p: &[DVec3]| field(shape, p);
    let (v, q) = surface_nets(&f, shape.pose.grid_bounds, shape.common.grid_step);
    let v = snap_to_field(&v, &q, &f, 3);
    extent(v.into_iter().map(f32v))
}

/// The belly without arms, in design units, as `build_body` leaves it.
pub struct Underlay {
    pub verts: Vec<DVec3>, // as the field was snapped (double precision)
    pub quads: Vec<[u32; 4]>,
    /// Soft share of each of `group_names` (body, foot_l, foot_r) per vertex: the vertex groups after the 2 % cut, renormalised.
    pub groups: Vec<Vec<f64>>,
}

pub fn underlay(shape: &Shape, cfg: &BodyCfg) -> Underlay {
    let f = |p: &[DVec3]| armless_field(shape, p);
    let (v, q) = surface_nets(&f, shape.pose.grid_bounds, shape.common.grid_step);
    let verts = snap_to_field(&v, &q, &f, 3);
    // part_distances with the arms out of reach (their distance is 1, the source patches `left_arm` to ones)
    let d = part_distances(shape, &verts, &[Part::Body, Part::FootL, Part::FootR]);
    let groups = (0..verts.len())
        .map(|i| {
            let ds = [d[0][i], d[1][i], d[2][i], 1.0, 1.0];
            let nearest = ds.iter().copied().fold(f64::INFINITY, f64::min);
            let w: Vec<f64> = ds
                .iter()
                .map(|d| (-(d - nearest) / cfg.part_softness).exp())
                .collect();
            let total: f64 = w.iter().sum();
            let kept: Vec<f64> = (0..3)
                .map(|k| {
                    let s = w[k] / total;
                    if s > cfg.group_min {
                        s
                    } else {
                        0.0
                    }
                })
                .collect();
            let sum = kept.iter().sum::<f64>().max(1e-9);
            kept.iter().map(|k| k / sum).collect()
        })
        .collect();
    Underlay {
        verts,
        quads: q,
        groups,
    }
}

/// `shoulder_arms` of the reshade: the arms within the shoulder lump (which they never leave), both sides.
pub fn shoulder_arms(shape: &Shape, p: &[DVec3], lump: f64, round: f64) -> Vec<f64> {
    let shoulder = shape.arm[0].0;
    let side = |q: &[DVec3]| -> Vec<f64> {
        let arm = left_arm(shape, q);
        q.iter()
            .zip(&arm)
            .map(|(q, a)| smax(*a, (*q - shoulder).length() - lump, round))
            .collect()
    };
    let m: Vec<DVec3> = p.iter().map(|&p| p * MIRROR).collect();
    side(p)
        .iter()
        .zip(side(&m))
        .map(|(a, b)| if b < *a { b } else { *a })
        .collect()
}

/// `reshade_body`: the belly's crease shade with the shoulders (arms within their lumps) in the field, the lower body
/// faded, as a linear colour per vertex stored as a byte colour. `design` are the vertices as the model holds them.
pub fn reshade(
    shape: &Shape,
    cfg: &BodyCfg,
    design: &[DVec3],
    quads: &[[u32; 4]],
    lump: (f64, f64),
) -> Vec<[f64; 3]> {
    let f = |p: &[DVec3]| -> Vec<f64> {
        let a = armless_field(shape, p);
        let s = shoulder_arms(shape, p, lump.0, lump.1);
        a.iter()
            .zip(&s)
            .map(|(a, b)| if b < a { *b } else { *a })
            .collect()
    };
    let mut shade = crease_shade(shape, &f, design, quads);
    if let Some((low, high, kept)) = cfg.low_crease {
        for (s, v) in shade.iter_mut().zip(design) {
            let k = kept + (1.0 - kept) * smoothstep(v.z, low, high);
            *s = 1.0 - (1.0 - *s) * k;
        }
    }
    shade_colour(&shade, &cfg.crease_tint)
}

/// Shade 0..1 to the baked tint colour: `tint + (1 - tint) * shade`, kept as a byte colour keeps it.
pub fn shade_colour(shade: &[f64], tint: &[f64; 3]) -> Vec<[f64; 3]> {
    shade
        .iter()
        .map(|&s| [0, 1, 2].map(|c| byte_colour(tint[c] + (1.0 - tint[c]) * s)))
        .collect()
}

/// `cube_uvs`: the UV of a corner at design point `p` of a polygon whose normal is `n`: the plane its dominant axis leaves.
pub fn cube_uv(n: DVec3, p: DVec3, tile: f64) -> [f64; 2] {
    let a = n.abs();
    let axis = if a.x >= a.y && a.x >= a.z {
        0
    } else if a.y >= a.z {
        1
    } else {
        2
    };
    let q = p / tile;
    match axis {
        0 => [q.y, q.z],
        1 => [q.x, q.z],
        _ => [q.x, q.y],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_colours_round_trip_to_the_nearest_of_256_steps() {
        assert_eq!(byte_colour(0.0), 0.0);
        assert!((byte_colour(1.0) - 1.0).abs() < 1e-12);
        let v = byte_colour(0.5);
        assert!((v - 0.5).abs() < 0.003 && byte_colour(v) == v);
    }

    #[test]
    fn cube_uv_picks_the_dominant_axis() {
        let p = DVec3::new(0.11, 0.22, 0.33);
        assert_eq!(cube_uv(DVec3::X, p, 0.11), [2.0, 3.0]);
        assert_eq!(cube_uv(-DVec3::Y, p, 0.11), [1.0, 3.0]);
        assert_eq!(cube_uv(DVec3::new(0.1, 0.1, -1.0), p, 0.11), [1.0, 2.0]);
    }
}
