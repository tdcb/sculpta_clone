//! Hoodie: a fleece top built from level sets of nine analytic fields (torso, hood roll, collar, ribbed hem, kangaroo pocket,
//! leaf emblem, sleeves, cuffs), each meshed at its own grid step, with a baked contact shade (vertex colour), knit UVs and
//! skin weights carried from the body and arm meshes. Nothing is decimated: it is the detailed build. Every number comes from
//! `wear.hoodie` of the tops.json and the item's `params`.
use crate::fit::{linspace, num, nums, R};
use crate::mesh::Piece;
use crate::sdf::{
    along_path, armless_field, body_distance, field, gradient, neighbour_mean, smax, snap_to_field,
    surface_nets, tube, Field,
};
use crate::tex::{hex_linear, normal_image, smoothstep};
use crate::tops::{r32, Ctx, Images, MIRROR};
use glam::{DVec2, DVec3};
use serde_json::Value;
use std::f64::consts::PI;

type F<'a> = Box<dyn Fn(&[DVec3]) -> Vec<f64> + Sync + 'a>;

fn ss(x: f64, lo: f64, hi: f64) -> f64 {
    smoothstep(x, lo, hi)
}

/// Signed distance (negative inside) from 2D points to a closed polygon.
fn poly_sdf(pts: &[DVec2], poly: &[DVec2]) -> Vec<f64> {
    pts.iter()
        .map(|&p| {
            let (mut best, mut inside) = (f64::INFINITY, false);
            for i in 0..poly.len() {
                let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                let (e, w) = (b - a, p - a);
                let t = ((w.x * e.x + w.y * e.y) / (e.x * e.x + e.y * e.y)).clamp(0.0, 1.0);
                best = best.min((w - e * t).length());
                if e.y != 0.0 && ((a.y > p.y) != (b.y > p.y)) && p.x < a.x + (p.y - a.y) * e.x / e.y
                {
                    inside = !inside;
                }
            }
            if inside {
                -best
            } else {
                best
            }
        })
        .collect()
}

fn segment_distance(p: DVec2, segs: &[(DVec2, DVec2)]) -> f64 {
    segs.iter().fold(f64::INFINITY, |d, &(a, b)| {
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.dot(ab)).clamp(0.0, 1.0);
        d.min((p - (a + ab * t)).length())
    })
}

/// A pointed leaf outline turned `angle` degrees up from level and pointing away from x = 0: (ring, base, tip).
fn leaf_outline(
    c: DVec2,
    half_len: f64,
    half_w: f64,
    angle: f64,
    n: usize,
) -> (Vec<DVec2>, DVec2, DVec2) {
    let t = linspace(-1.0, 1.0, n / 2 + 1, true);
    let upper: Vec<DVec2> = t
        .iter()
        .map(|&t| {
            DVec2::new(
                t * half_len,
                half_w * (1.0 - t * t).clamp(0.0, 1.0).sqrt() * (1.0 - 0.15 * t),
            )
        })
        .collect();
    let mut ring = upper.clone();
    ring.extend(
        upper
            .iter()
            .rev()
            .skip(1)
            .take(upper.len() - 2)
            .map(|p| DVec2::new(p.x, -p.y)),
    );
    let a = if c.x >= 0.0 {
        angle.to_radians()
    } else {
        PI - angle.to_radians()
    };
    let (co, si) = (a.cos(), a.sin());
    let ring: Vec<DVec2> = ring
        .iter()
        .map(|p| DVec2::new(p.x * co - p.y * si, p.x * si + p.y * co) + c)
        .collect();
    (ring.clone(), ring[0], ring[n / 2])
}

fn v2(v: &Value) -> R<DVec2> {
    let a = v
        .as_array()
        .filter(|a| a.len() >= 2)
        .ok_or("hoodie: a point wants [x, y]")?;
    let n = |i: usize| a[i].as_f64().ok_or("hoodie: a point has a non-number");
    Ok(DVec2::new(n(0)?, n(1)?))
}

fn fnum(v: &Value) -> R<f64> {
    v.as_f64()
        .ok_or_else(|| "hoodie: a leaf or stem entry is not a number".to_string())
}

/// `table[name]` where a name left out takes `default`; one that is there must be a number (no Result in reach).
fn keyed(table: &Value, name: &str, default: f64) -> f64 {
    match table.get(name) {
        None | Some(Value::Null) => default,
        Some(x) => x
            .as_f64()
            .unwrap_or_else(|| crate::bad_input(format!("hoodie: '{name}' is not a number"))),
    }
}

fn xz(p: &[DVec3]) -> Vec<DVec2> {
    p.iter().map(|p| DVec2::new(p.x, p.z)).collect()
}

/// `f` cut to `radius` round either shoulder joint: the part of an arm or sleeve that stays on the shirt.
fn near_shoulders<'a>(f: F<'a>, radius: f64, shoulder: DVec3, round: f64) -> F<'a> {
    Box::new(move |p: &[DVec3]| {
        let d = f(p);
        p.iter()
            .zip(&d)
            .map(|(&p, &d)| {
                let near = (p - shoulder)
                    .length()
                    .min((p * MIRROR - shoulder).length());
                smax(d, near - radius, round)
            })
            .collect()
    })
}

fn min_of(a: Vec<f64>, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a.min(*b)).collect()
}

/// The hoodie's numbers and the body constants its fields read.
struct Hd<'a> {
    c: &'a Ctx,
    thick: f64,
    straight: f64,
    bulge: (f64, f64, f64),
    hem: f64,
    hem_band: f64,
    hem_out: f64,
    hem_round: f64,
    hem_cut: f64,
    neck: (f64, f64, f64, f64), // v, side, back, side_at
    collar_h: [f64; 3],
    collar_out: [f64; 3],
    collar_round: f64,
    collar_peak: f64,
    collar_top: f64,
    hood: (f64, f64, f64, f64, f64), // depth, width, puff, top, seam
    sround: f64,
    axis: [f64; 2],
    base: f64,
    top: f64,
    k: Vec<f64>,
}

fn arr3(v: &Value) -> R<[f64; 3]> {
    let a = crate::fit::need(nums(&serde_json::json!({ "a": v }), "a")?, 3, "collar")?;
    Ok([a[0], a[1], a[2]])
}

impl Hd<'_> {
    fn around(&self, p: DVec3) -> f64 {
        p.x.abs()
            .atan2(self.axis[0] + self.axis[1] * p.z - p.y)
            .to_degrees()
    }

    /// The body's half width at design z.
    fn girth(&self, z: f64) -> f64 {
        let zc = z.clamp(self.base + 1e-3, self.top - 1e-3);
        (crate::fit::polyval(&self.k, zc) * (zc - self.base) * (self.top - zc))
            .max(1e-6)
            .sqrt()
    }

    fn round_her(&self, a: f64, front: f64, side: f64, back: f64) -> f64 {
        front + (side - front) * ss(a, 0.0, self.neck.3) + (back - side) * ss(a, 100.0, 180.0)
    }

    fn neck_z(&self, a: f64) -> f64 {
        let (v, side, back, side_at) = self.neck;
        let rise = a.min(90.0).to_radians().sin() / side_at.to_radians().sin();
        let knee = if rise < 0.8 {
            rise
        } else {
            1.0 - 0.2 * (-(rise - 0.8) / 0.2).exp()
        };
        v + (side - v) * knee.min(1.0) + (back - side) * ss(a, 100.0, 180.0)
    }

    fn neck_slope(&self, p: DVec3) -> f64 {
        let a = self.around(p);
        let dz = self.neck_z((a + 0.5).min(180.0)) - self.neck_z((a - 0.5).max(0.0));
        let arc = self.girth(p.z) * PI / 180.0;
        1.0 / (1.0 + (dz / arc.max(1e-4)).powi(2)).sqrt()
    }

    /// Distance off her section carried straight down below `straight`, less the soft bulge.
    fn body_off(&self, p: &[DVec3]) -> Vec<f64> {
        let q: Vec<DVec3> = p
            .iter()
            .map(|&p| DVec3::new(p.x, p.y, p.z.max(self.straight)))
            .collect();
        let d = body_distance(&self.c.shape, &q, 1e-4);
        let (amp, at, spread) = self.bulge;
        d.iter()
            .zip(p)
            .map(|(d, p)| d - amp * (-((p.z - at) / spread).powi(2)).exp())
            .collect()
    }

    fn cloth(&self, p: &[DVec3]) -> Vec<f64> {
        self.body_off(p).iter().map(|d| d - self.thick).collect()
    }

    fn neck_dist(&self, p: DVec3) -> f64 {
        (p.z - self.neck_z(self.around(p))) * self.neck_slope(p)
    }

    fn shirt(&self, p: &[DVec3]) -> Vec<f64> {
        let cl = self.cloth(p);
        p.iter()
            .zip(&cl)
            .map(|(&p, &c)| {
                let d = smax(
                    c,
                    self.hem + self.hem_cut * self.hem_band - p.z,
                    self.hem_round,
                );
                smax(d, self.neck_dist(p), self.sround)
            })
            .collect()
    }

    fn collar(&self, p: &[DVec3]) -> Vec<f64> {
        let cl = self.cloth(p);
        p.iter()
            .zip(&cl)
            .map(|(&p, &c)| {
                let a = self.around(p);
                let [h0, h1, h2] = self.collar_h;
                let half_h = 0.5 * self.round_her(a, h0, h1, h2);
                let h = self.neck_dist(p);
                let u = (h / half_h).clamp(-1.0, 1.0);
                let [o0, o1, o2] = self.collar_out;
                let (peak, top) = (self.collar_peak, self.collar_top);
                let t = self.round_her(a, o0, o1, o2)
                    * (top
                        + (1.0 - top)
                            * (1.0 - ((u - peak) / (1.0 - peak)).powi(2)).clamp(0.0, 1.0));
                smax(c - t, h.abs() - half_h, self.collar_round)
            })
            .collect()
    }

    fn hood(&self, p: &[DVec3]) -> Vec<f64> {
        let (depth, width, puff, top, seam) = self.hood;
        let cl = self.cloth(p);
        p.iter()
            .zip(&cl)
            .map(|(&p, &c)| {
                let arc = (180.0 - self.around(p)) * PI / 180.0 * self.girth(p.z);
                let rel = (arc / width).powi(2)
                    + ((top - p.z).max(0.0) / depth).powi(2)
                    + ((p.z - top).max(0.0) / 0.08).powi(2);
                let bump = puff * (1.0 - rel).clamp(0.0, 1.0).sqrt()
                    - seam * (-(arc / 0.012).powi(2)).exp();
                smax(c + 0.004 - bump, (rel.sqrt() - 1.0) * 0.1, 0.01)
            })
            .collect()
    }

    /// The ribbed band: a rounded section round her, a little in from the body above it (gathered).
    fn hem(&self, p: &[DVec3]) -> Vec<f64> {
        let (out, half_n, half_h, r) =
            (self.thick + self.hem_out, 0.03, 0.5 * self.hem_band, 0.022);
        let bo = self.body_off(p);
        p.iter()
            .zip(&bo)
            .map(|(&p, &b)| {
                let qn = (b - out + half_n).abs() - (half_n - r);
                let qh = (p.z - (self.hem + half_h)).abs() - (half_h - r);
                (qn.max(0.0).powi(2) + qh.max(0.0).powi(2)).sqrt() + qn.max(qh).min(0.0) - r
            })
            .collect()
    }

    fn front(&self, p: DVec3) -> bool {
        self.around(p) < 80.0
    }

    /// A patch raised off the cloth by `raise` inside the outline (d2 < 0), rounded, buried `depth` into the cloth.
    fn slab(&self, p: &[DVec3], d2: &[f64], raise: &[f64], rnd: f64, depth: f64) -> Vec<f64> {
        let cl = self.cloth(p);
        (0..p.len())
            .map(|i| {
                if self.front(p[i]) {
                    let s = smax(cl[i] - raise[i], d2[i], rnd);
                    smax(s, -cl[i] - depth, 0.004)
                } else {
                    1.0
                }
            })
            .collect()
    }
}

/// Per-vertex rows averaged over the cloth's own edges (`passes` times, half and half).
fn smooth_rows(rows: &mut [Vec<f64>], faces: &[[u32; 4]], passes: usize) {
    let cols = rows.first().map_or(0, Vec::len);
    for _ in 0..passes {
        for k in 0..cols {
            let col: Vec<f64> = rows.iter().map(|r| r[k]).collect();
            let m = neighbour_mean(&col, faces);
            for (r, (c, m)) in rows.iter_mut().zip(col.iter().zip(&m)) {
                r[k] = 0.5 * c + 0.5 * m;
            }
        }
    }
}

/// A linear colour stored the way a byte colour attribute keeps it (sRGB, 8 bits) and read back linear.
pub(crate) fn byte_colour(l: f64) -> f64 {
    let l = l.clamp(0.0, 1.0);
    let s = if l <= 0.0031308 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    let b = (s as f32 * 255.0 + 0.5).floor() / 255.0;
    let b = b as f64;
    if b <= 0.04045 {
        b / 12.92
    } else {
        ((b + 0.055) / 1.055).powf(2.4)
    }
}

pub fn build(c: &Ctx, p: &Value) -> R<(Vec<Piece>, Images)> {
    let w = &c.wear;
    let hv = &w["hoodie"];
    let g = |k: &str| num(hv, k);
    let n = &hv["neck"];
    let (cv, hd, pk, lg) = (&hv["collar"], &hv["hood"], &hv["pocket"], &hv["logo"]);
    let shape = &c.shape;
    let (pb, pt) = (shape.pose.body_base, shape.pose.body_top);
    // girth clamps design z into (body_base + 1e-3, body_top - 1e-3), which panics when that is inverted
    if pb + 1e-3 > pt - 1e-3 {
        return Err(format!(
            "hoodie: body_base {pb} and body_top {pt} must be at least 0.002 apart"
        ));
    }
    let sround = num(p, "sweater_round")?;
    let h = Hd {
        c,
        thick: g("thick")?,
        straight: g("straight")?,
        bulge: (g("bulge")?, g("bulge_at")?, g("bulge_spread")?),
        hem: g("hem")?,
        hem_band: g("hem_band")?,
        hem_out: g("hem_out")?,
        hem_round: g("hem_round")?,
        hem_cut: g("hem_cut")?,
        neck: (
            num(n, "v")?,
            num(n, "side")?,
            num(n, "back")?,
            num(n, "side_at")?,
        ),
        collar_h: arr3(&cv["h"])?,
        collar_out: arr3(&cv["out"])?,
        collar_round: num(cv, "round")?,
        collar_peak: num(cv, "peak")?,
        collar_top: num(cv, "top")?,
        hood: (
            num(hd, "depth")?,
            num(hd, "width")?,
            num(hd, "puff")?,
            num(hd, "top")?,
            num(hd, "seam")?,
        ),
        sround,
        axis: shape.common.body_axis_y,
        base: shape.pose.body_base,
        top: shape.pose.body_top,
        k: shape.pose.body_k.clone(),
    };
    let hr = &h;

    // ---------------------------------------------------------------- pocket and emblem outlines
    let (pt, pb, ptw, pbw, pmouth) = (
        num(pk, "top")?,
        num(pk, "bottom")?,
        num(pk, "top_w")?,
        num(pk, "bottom_w")?,
        num(pk, "mouth")?,
    );
    let phi = linspace(0.0, PI / 2.0, 16, true);
    let mouth_l: Vec<DVec2> = phi
        .iter()
        .map(|&f| DVec2::new(-(pbw - (pbw - ptw) * f.cos()), pt - pmouth * f.sin()))
        .collect();
    let mut pocket_poly = mouth_l.clone();
    pocket_poly.push(DVec2::new(-pbw, pb));
    pocket_poly.push(DVec2::new(pbw, pb));
    pocket_poly.extend(mouth_l.iter().rev().map(|p| DVec2::new(-p.x, p.y)));
    let mut mouths: Vec<(DVec2, DVec2)> = mouth_l.windows(2).map(|w| (w[0], w[1])).collect();
    mouths.extend(
        mouth_l
            .windows(2)
            .map(|w| (DVec2::new(-w[0].x, w[0].y), DVec2::new(-w[1].x, w[1].y))),
    );
    let (lip, lip_w, raise, pround) = (
        num(pk, "lip")?,
        num(pk, "lip_w")?,
        num(pk, "raise_")?,
        num(pk, "round")?,
    );
    let leaves: Vec<(Vec<DVec2>, DVec2, DVec2)> = lg["leaves"]
        .as_array()
        .ok_or("hoodie: no leaves")?
        .iter()
        .map(|l| {
            let a = l
                .as_array()
                .filter(|a| a.len() >= 4)
                .ok_or("hoodie: a leaf wants [point, a, b, c]")?;
            Ok(leaf_outline(
                v2(&a[0])?,
                fnum(&a[1])?,
                fnum(&a[2])?,
                fnum(&a[3])?,
                40,
            ))
        })
        .collect::<R<_>>()?;
    let stem = lg["stem"]
        .as_array()
        .filter(|s| s.len() >= 3)
        .ok_or("hoodie: the stem wants [from, to, width]")?;
    let (s0, s1, sw) = (v2(&stem[0])?, v2(&stem[1])?, fnum(&stem[2])?);
    let stem_poly = [
        DVec2::new(s0.x - sw / 2.0, s0.y),
        DVec2::new(s0.x + sw / 2.0, s0.y),
        DVec2::new(s1.x + sw / 2.0, s1.y),
        DVec2::new(s1.x - sw / 2.0, s1.y),
    ];
    let veins: Vec<(DVec2, DVec2)> = leaves
        .iter()
        .map(|(_, e0, e1)| {
            let (base, tip) = if e0.x.abs() < e1.x.abs() {
                (*e0, *e1)
            } else {
                (*e1, *e0)
            };
            (base + (tip - base) * 0.15, base + (tip - base) * 0.8)
        })
        .collect();
    let (l_raise, l_vein, l_groove) = (num(lg, "raise_")?, num(lg, "vein")?, num(lg, "groove")?);
    let vein = |p: &[DVec3]| -> Vec<f64> {
        xz(p)
            .iter()
            .map(|&q| (-(segment_distance(q, &veins) / l_vein).powi(2)).exp())
            .collect()
    };

    // ---------------------------------------------------------------- the sleeves' path
    let line: Vec<DVec3> = shape.pose.arm.iter().map(|(c, _)| *c).collect();
    let radii: Vec<f64> = shape.pose.arm.iter().map(|(_, r)| *r).collect();
    let seg_len: Vec<f64> = line.windows(2).map(|w| (w[1] - w[0]).length()).collect();
    let mut cum = vec![0.0];
    for l in &seg_len {
        cum.push(cum[cum.len() - 1] + l);
    }
    let at_length = |s: f64| -> (DVec3, DVec3, f64) {
        let i = (cum.partition_point(|&x| x < s) as i64 - 1).clamp(0, seg_len.len() as i64 - 1)
            as usize;
        let u = ((s - cum[i]) / seg_len[i]).clamp(0.0, 1.0);
        (
            line[i] + (line[i + 1] - line[i]) * u,
            (line[i + 1] - line[i]) / seg_len[i],
            radii[i] + u * (radii[i + 1] - radii[i]),
        )
    };
    let sleeve_extra = crate::fit::need(nums(hv, "sleeve")?, line.len(), "hoodie.sleeve")?; // one per arm-line point
    let (cuff_w, cuff_out) = {
        let a = crate::fit::need(nums(hv, "cuff")?, 2, "cuff")?;
        (a[0], a[1])
    };
    let (c_end, c_axis, c_r) = at_length(g("cuff_end")?);
    let (s_end, s_axis, _) = at_length(g("cuff_end")? - cuff_w + g("blouse")?);
    let first = (line[1] - line[0]) / seg_len[0];
    let left_side = |q: DVec3| DVec3::new(-q.x.abs(), q.y, q.z);
    let sleeve_limb: Vec<(DVec3, f64)> = line
        .iter()
        .zip(&radii)
        .enumerate()
        .map(|(i, (l, r))| (*l, r + sleeve_extra[i]))
        .collect();
    let sleeve = |p: &[DVec3]| -> Vec<f64> {
        let q: Vec<DVec3> = p.iter().map(|&p| left_side(p)).collect();
        let d = tube(&q, &sleeve_limb);
        q.iter()
            .zip(&d)
            .map(|(q, d)| {
                let d = smax(*d, (*q - s_end).dot(s_axis), 0.03);
                smax(d, (line[0] - *q).dot(first), sround)
            })
            .collect()
    };
    let cuff = |p: &[DVec3]| -> Vec<f64> {
        p.iter()
            .map(|&p| {
                let q = left_side(p);
                let al = (q - c_end).dot(c_axis);
                let radial = ((q - c_end) - c_axis * al).length();
                let (half_n, r) = (0.5 * (cuff_out + 0.03), 0.014);
                let qn = (radial - (c_r + cuff_out - half_n)).abs() - (half_n - r);
                let qh = (al + 0.5 * cuff_w).abs() - (0.5 * cuff_w - r);
                (qn.max(0.0).powi(2) + qh.max(0.0).powi(2)).sqrt() + qn.max(qh).min(0.0) - r
            })
            .collect()
    };

    // ---------------------------------------------------------------- the fields
    let arms_field: F = Box::new(|p| c.arms_field(shape, p));
    let skin: F = Box::new(|p| armless_field(shape, p));
    let shoulder = shape.pose.arm[0].0;
    let trunk: Vec<(&str, F)> = vec![
        ("torso", Box::new(|p| hr.shirt(p))),
        ("collar", Box::new(|p| hr.collar(p))),
        ("hood", Box::new(|p| hr.hood(p))),
        ("hem", Box::new(|p| hr.hem(p))),
        (
            "pocket",
            Box::new(|p| {
                let lips: Vec<f64> = xz(p)
                    .iter()
                    .map(|&q| lip * (-(segment_distance(q, &mouths) / lip_w).powi(2)).exp())
                    .collect();
                let raised: Vec<f64> = lips.iter().map(|l| raise + l).collect();
                hr.slab(p, &poly_sdf(&xz(p), &pocket_poly), &raised, pround, 0.012)
            }),
        ),
        (
            "logo",
            Box::new(|p| {
                let q = xz(p);
                let mut d2 = poly_sdf(&q, &stem_poly);
                for (ring, _, _) in &leaves {
                    d2 = min_of(d2, &poly_sdf(&q, ring));
                }
                let v = vein(p);
                let raised: Vec<f64> = v.iter().map(|v| l_raise - l_groove * v).collect();
                hr.slab(p, &d2, &raised, 0.0025, 0.01)
            }),
        ),
    ];
    let arms: Vec<(&str, F)> = vec![("sleeves", Box::new(sleeve)), ("cuffs", Box::new(cuff))];
    let shade_r = g("shade")?;
    let fused: F = Box::new(|p| field(shape, p));
    let min_all = |fs: Vec<&F>, p: &[DVec3]| -> Vec<f64> {
        let mut out = fs[0](p);
        for f in &fs[1..] {
            out = min_of(out, &f(p));
        }
        out
    };
    let round = c.arms.lump_round;
    let near_arms = near_shoulders(
        Box::new(|p| c.arms_field(shape, p)),
        shade_r,
        shoulder,
        round,
    );
    let near_sleeve = near_shoulders(Box::new(|p| arms[0].1(p)), shade_r, shoulder, round);
    let trunk_scene = |own: usize, q: &[DVec3]| -> Vec<f64> {
        let mut fs: Vec<&F> = vec![&skin];
        fs.extend(
            trunk
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != own)
                .map(|(_, (_, f))| f),
        );
        fs.push(&near_arms);
        fs.push(&near_sleeve);
        min_all(fs, q)
    };
    let arm_scene = |own: usize, q: &[DVec3]| -> Vec<f64> {
        let mut fs: Vec<&F> = vec![&fused];
        fs.extend(trunk.iter().map(|(_, f)| f));
        fs.extend(
            arms.iter()
                .enumerate()
                .filter(|(i, _)| *i != own)
                .map(|(_, (_, f))| f),
        );
        min_all(fs, q)
    };

    // ---------------------------------------------------------------- meshes, shade, colour
    let ao_steps = nums(p, "ao_steps")?;
    let (ao_strength, ao_ground, lift) = (
        num(p, "ao_strength")?,
        num(p, "ao_ground")?,
        num(p, "lift")?,
    );
    let (ao_reach, ao_blur) = (
        g("ao_reach")?,
        crate::fit::size(g("ao_blur")?, "wear.hoodie.ao_blur")?,
    );
    let hoodie_shade = |verts: &[DVec3],
                        faces: &[[u32; 4]],
                        own: &Field,
                        others: &dyn Fn(&[DVec3]) -> Vec<f64>,
                        strength: f64|
     -> Vec<f64> {
        let normals: Vec<DVec3> = gradient(own, verts, 5e-4)
            .iter()
            .map(|g| *g / g.length().max(1e-9))
            .collect();
        let mut occ = vec![0.0; verts.len()];
        for (i, step) in ao_steps.iter().map(|s| s * ao_reach).enumerate() {
            let q: Vec<DVec3> = verts
                .iter()
                .zip(&normals)
                .map(|(v, n)| *v + *n * step)
                .collect();
            let (own_q, gq, oq) = (own(&q), gradient(own, &q, 5e-4), others(&q));
            for j in 0..q.len() {
                let mine = own_q[j] / gq[j].length().max(1e-6);
                let d = mine.min(oq[j]).min((q[j].z + lift) / ao_ground);
                occ[j] += (step - d).max(0.0) / step * 0.5f64.powi(i as i32);
            }
        }
        for _ in 0..ao_blur {
            let m = neighbour_mean(&occ, faces);
            for j in 0..occ.len() {
                occ[j] = 0.5 * (occ[j] + m[j]);
            }
        }
        occ.iter()
            .map(|o| (1.0 - strength * ao_strength * o / 2.0).clamp(0.0, 1.0))
            .collect()
    };
    let mesh = |f: &Field,
                bounds: [(f64, f64); 3],
                step: f64,
                hidden: &dyn Fn(&[DVec3]) -> Vec<f64>|
     -> (Vec<DVec3>, Vec<[u32; 4]>) {
        let (v, q) = surface_nets(f, bounds, step);
        let v = snap_to_field(&v, &q, f, 3);
        let hid = hidden(&v);
        let hide = keyed(hv, "hidden", 0.004);
        let kept: Vec<[u32; 4]> = q
            .into_iter()
            .filter(|q| !q.iter().all(|&i| hid[i as usize] < -hide))
            .collect();
        let mut used = vec![u32::MAX; v.len()];
        let mut keep: Vec<usize> = kept.iter().flatten().map(|&i| i as usize).collect();
        keep.sort_unstable();
        keep.dedup();
        for (n, &i) in keep.iter().enumerate() {
            used[i] = n as u32;
        }
        (
            keep.iter().map(|&i| v[i]).collect(),
            kept.iter().map(|q| q.map(|i| used[i as usize])).collect(),
        )
    };
    let cols = &hv["colours"];
    let exposure = num(w, "exposure")?;
    let tint = crate::fit::need(nums(p, "crease_tint")?, 3, "crease_tint")?;
    let colour_of = |hex: &str, shade: &[f64], exposure: f64, lift: &[f64]| -> R<Vec<[f64; 3]>> {
        let l = hex_linear(hex)?;
        Ok(shade
            .iter()
            .zip(lift)
            .map(|(s, f)| [0, 1, 2].map(|k| l[k] * exposure * (tint[k] + (1.0 - tint[k]) * s) * f))
            .collect())
    };
    let fill_of = |f: &Field, verts: &[DVec3], name: &str, shade: &[f64]| -> Vec<f64> {
        let fl = keyed(&hv["fill"], name, 0.0);
        gradient(f, verts, 5e-4)
            .iter()
            .zip(shade)
            .map(|(g, s)| {
                let n = *g / g.length().max(1e-9);
                1.0 + fl * (-n.z).max(0.0) * s
            })
            .collect()
    };
    let ln = |name: &str| keyed(&hv["line"], name, 1.0);
    let ao_of = |name: &str| keyed(&hv["ao"], name, 1.0);
    // knit UVs: u round the trunk (or the arm), v up it (along it), KNIT_TILE per repeat
    let knit = &p["knit"];
    let tile = num(knit, "tile")?;
    let trunk_uv = |v: &[DVec3]| -> Vec<[f64; 2]> {
        let period = ((2.0 * PI * 0.45 / tile).round_ties_even()).max(1.0);
        v.iter()
            .map(|p| {
                let theta = p.x.atan2(-p.y);
                [
                    crate::tex::fmod(theta / (2.0 * PI), 1.0) * period,
                    p.z / tile,
                ]
            })
            .collect()
    };
    let arm_uv = |v: &[DVec3]| -> Vec<[f64; 2]> {
        let q: Vec<DVec3> = v.iter().map(|&p| left_side(p)).collect();
        let (seg, par) = along_path(&q, &line);
        let mean_r = radii.iter().sum::<f64>() / radii.len() as f64;
        let max_s = sleeve_extra.iter().cloned().fold(f64::MIN, f64::max);
        let period = ((2.0 * PI * (mean_r + max_s) / tile).round_ties_even()).max(1.0);
        q.iter()
            .enumerate()
            .map(|(i, q)| {
                let (a, b) = (line[seg[i]], line[seg[i] + 1]);
                let axis = (b - a) / (b - a).length();
                let mut r = *q - (a + (b - a) * par[i]);
                r -= axis * r.dot(axis);
                let up = DVec3::Z - axis * axis.z;
                let up = up / up.length().max(1e-9);
                let side = axis.cross(up);
                let theta = r.dot(side).atan2(r.dot(up));
                let along = cum[seg[i]] + par[i] * seg_len[seg[i]];
                [
                    crate::tex::fmod(theta / (2.0 * PI), 1.0) * period,
                    along / tile,
                ]
            })
            .collect()
    };

    let (x, y) = (c.grid_bounds[0], c.grid_bounds[1]);
    let top_z = h.neck.1 + 0.5 * h.collar_h[1] + 0.08;
    let (hdep, htop) = (h.hood.0, h.hood.3);
    let bounds = |name: &str| -> [(f64, f64); 3] {
        match name {
            "torso" => [x, y, (h.hem - 0.03, top_z)],
            "collar" => [x, y, (h.neck.0 - 0.12, top_z)],
            "hood" => [(-0.45, 0.45), y, (htop - hdep - 0.04, top_z)],
            "hem" => [x, y, (h.hem - 0.03, h.hem + h.hem_band + 0.03)],
            "pocket" => [
                (-pbw - 0.03, pbw + 0.03),
                (y.0, 0.0),
                (pb - 0.03, pt + 0.03),
            ],
            _ => [(-0.16, 0.16), (y.0, 0.0), (s1.y - 0.02, 0.46)],
        }
    };
    let step_of = |name: &str| -> R<f64> {
        Ok(match name {
            "pocket" => g("fine")?,
            "logo" => 0.0025,
            "cuffs" => 0.008,
            _ => g("step")?,
        })
    };
    let tee_names: Vec<String> = c
        .body
        .names
        .iter()
        .map(|n| {
            if n == "seat" {
                "tee_seat".to_string()
            } else {
                n.clone()
            }
        })
        .collect();
    let legs: Vec<usize> = (0..tee_names.len())
        .filter(|&j| tee_names[j].starts_with("foot_"))
        .collect();
    let seat = tee_names.iter().position(|n| n == "tee_seat");
    let mut pieces = vec![];
    for (ti, (name, f)) in trunk.iter().enumerate() {
        let hidden = |q: &[DVec3]| -> Vec<f64> {
            let mut fs: Vec<&F> = vec![&skin];
            fs.extend(
                trunk
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != ti)
                    .map(|(_, (_, f))| f),
            );
            min_all(fs, q)
        };
        let (v, q) = mesh(f, bounds(name), step_of(name)?, &hidden);
        let sh = hoodie_shade(&v, &q, f, &|p| trunk_scene(ti, p), ao_of(name));
        let line = ln(name);
        let shade: Vec<f64> = sh.iter().map(|s| 1.0 - line * (1.0 - s)).collect();
        let lift_f = fill_of(f, &v, name, &shade);
        let rgb = if *name == "logo" {
            let vv = vein(&v);
            let a = colour_of(
                cols["logo"].as_str().unwrap_or(""),
                &shade,
                1.0,
                &vec![1.0; v.len()],
            )?;
            let b = colour_of(
                cols["vein"].as_str().unwrap_or(""),
                &shade,
                1.0,
                &vec![1.0; v.len()],
            )?;
            (0..v.len())
                .map(|i| [0, 1, 2].map(|k| a[i][k] * (1.0 - vv[i]) + b[i][k] * vv[i]))
                .collect()
        } else {
            let hex = cols[if *name == "hem" { "rib" } else { "fleece" }]
                .as_str()
                .unwrap_or("");
            colour_of(hex, &shade, exposure, &lift_f)?
        };
        let co = c.models(&v);
        let mut table = c.body.carry(&co);
        if let Some(s) = seat {
            for r in table.iter_mut() {
                r[s] += legs.iter().map(|&l| r[l]).sum::<f64>();
                for &l in &legs {
                    r[l] = 0.0;
                }
            }
        }
        smooth_rows(
            &mut table,
            &q,
            crate::fit::size(g("smooth")?, "wear.hoodie.smooth")?,
        );
        for r in table.iter_mut() {
            let s = r.iter().sum::<f64>().max(1e-9);
            r.iter_mut().for_each(|x| *x /= s);
        }
        let faces: Vec<Vec<usize>> = q
            .iter()
            .map(|q| q.iter().map(|&i| i as usize).collect())
            .collect();
        let mat = match *name {
            "hem" => 1,
            "logo" => 2,
            _ => 0,
        };
        let mut piece = Piece::new(
            name,
            co.iter().map(|&p| r32(p)).collect(),
            faces,
            "root",
            mat,
        );
        piece.uv = Some(trunk_uv(&v));
        piece.skin = crate::mesh::Skin::Blend(tee_names.clone(), table);
        piece.colour = Some(rgb.iter().map(|c| c.map(byte_colour)).collect());
        pieces.push(piece);
    }
    // the arms: both sleeves (and both cuffs) in boxes round their arm
    let reach = radii.iter().cloned().fold(f64::MIN, f64::max)
        + sleeve_extra.iter().cloned().fold(f64::MIN, f64::max)
        + cuff_out
        + 0.06;
    let lo = line.iter().fold(DVec3::splat(f64::MAX), |a, b| a.min(*b)) - DVec3::splat(reach);
    let hi = line.iter().fold(DVec3::splat(f64::MIN), |a, b| a.max(*b)) + DVec3::splat(reach);
    let arm_bounds = [
        [(lo.x, hi.x), (lo.y, hi.y), (lo.z, hi.z)],
        [(-hi.x, -lo.x), (lo.y, hi.y), (lo.z, hi.z)],
    ];
    let fore: Vec<usize> = ["fore_l", "fore_r"]
        .iter()
        .map(|n| {
            c.arm
                .names
                .iter()
                .position(|x| x == n)
                .ok_or_else(|| format!("hoodie: no bone {n}"))
        })
        .collect::<R<_>>()?;
    let mut arm_names = c.arm.names.clone();
    arm_names.extend(["sleeve_l".to_string(), "sleeve_r".to_string()]);
    let floor = |name: &str| keyed(&hv["floor"], name, 0.0);
    for (ai, (name, f)) in arms.iter().enumerate() {
        let hidden = |q: &[DVec3]| -> Vec<f64> {
            let mut out = arms_field(q);
            for (i, (_, f)) in arms.iter().enumerate() {
                if i != ai {
                    out = min_of(out, &f(q));
                }
            }
            out
        };
        for bnd in &arm_bounds {
            let (v, q) = mesh(f, *bnd, step_of(name)?, &hidden);
            let mut shade = hoodie_shade(&v, &q, f, &|p| arm_scene(ai, p), ao_of(name));
            let mut buried: Vec<f64> = {
                let mut m = skin(&v);
                for (_, f) in &trunk {
                    m = min_of(m, &f(&v));
                }
                m.iter().map(|d| if *d < 0.0 { 1.0 } else { 0.0 }).collect()
            };
            for _ in 0..2 {
                let m = neighbour_mean(&buried, &q);
                buried = buried.iter().zip(&m).map(|(b, m)| 0.5 * (b + m)).collect();
            }
            let fl = floor(name);
            for (s, b) in shade.iter_mut().zip(&buried) {
                *s += b * (fl - *s).max(0.0);
            }
            let line_k = ln(name);
            let shade: Vec<f64> = shade.iter().map(|s| 1.0 - line_k * (1.0 - s)).collect();
            let lift_f = fill_of(f, &v, name, &shade);
            let hex = cols[if *name == "cuffs" { "rib" } else { "fleece" }]
                .as_str()
                .unwrap_or("");
            let rgb = colour_of(hex, &shade, exposure, &lift_f)?;
            let co = c.models(&v);
            let mut table = c.arm.carry(&co);
            for r in table.iter_mut() {
                let extra = [r[fore[0]], r[fore[1]]];
                r.extend(extra);
                r[fore[0]] = 0.0;
                r[fore[1]] = 0.0;
            }
            let faces: Vec<Vec<usize>> = q
                .iter()
                .map(|q| q.iter().map(|&i| i as usize).collect())
                .collect();
            let mut piece = Piece::new(
                name,
                co.iter().map(|&p| r32(p)).collect(),
                faces,
                "root",
                usize::from(*name == "cuffs"),
            );
            piece.uv = Some(arm_uv(&v));
            piece.skin = crate::mesh::Skin::Blend(arm_names.clone(), table);
            piece.colour = Some(rgb.iter().map(|c| c.map(byte_colour)).collect());
            pieces.push(piece);
        }
    }

    // ---------------------------------------------------------------- the fabric's normal maps
    let px = crate::fit::size(num(knit, "px")?, "px")?;
    crate::tex::pixels(px, px, "wear.hoodie.knit.px")?;
    let grain = crate::fit::need(nums(knit, "grain")?, px * px, "knit.grain")?; // one per texel
    let gh = num(knit, "grain_height")? * 0.35;
    let grain_h: Vec<f64> = grain.iter().map(|g| g * gh).collect();
    let (ribs, rib_h) = (num(knit, "ribs")?, num(knit, "rib_height")?);
    let rib_height: Vec<f64> = (0..px * px)
        .map(|i| {
            let u = ((i % px) as f64 + 0.5) / px as f64;
            let r = (2.0 * PI * ribs * u).cos();
            r.signum() * r.abs().powf(0.6) * rib_h * 1.6 + grain_h[i] * 0.5
        })
        .collect();
    let images: Images = vec![
        ("knit", normal_image(px, px, &grain_h, 1.0)?),
        ("rib", normal_image(px, px, &rib_height, 1.0)?),
    ];
    Ok((pieces, images))
}
