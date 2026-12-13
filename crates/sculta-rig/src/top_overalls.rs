//! Overalls: denim bib overalls with shorts over a tee, built from sixteen level sets (tee, collar, short sleeves and their
//! hems, the tee under the sleeve, shorts, a lining, cuffs, a rolled waistband, belt loops, bib, patch pocket, two straps
//! over the shoulders, back pockets, a back panel, a gusset), each meshed at its own grid step with the faces hidden inside
//! her or inside another piece dropped. A colour atlas (UV1) carries the denim with painted stitches and seams over blocks of
//! solid colour; a denim twill and the tee's jersey are normal maps on the tiling set (UV0); contact shade is the vertex colour.
//! Nothing is decimated. Every number comes from `wear.overalls` of the tops.json and the item's `params`.
use crate::atlas::Atlas;
use crate::cloth::{Poly, Soup};
use crate::fit::{num, nums, R};
use crate::mesh::{Piece, Skin};
use crate::sdf::{
    armless_field, body_distance, body_distance_pt, field, gradient, neighbour_mean, par_eval,
    smax, smin, snap_to_field, surface_nets, Field,
};
use crate::tex::{fmod, hex_linear, normal_image, par_map, smoothstep as ss};
use crate::top_hoodie::byte_colour;
use crate::top_raincoat::dome;
use crate::tops::{r32, Ctx, Images};
use glam::DVec3;
use serde_json::Value;
use std::cell::RefCell;
use std::f64::consts::PI;

type F<'a> = Box<dyn Fn(&[DVec3]) -> Vec<f64> + Sync + 'a>;

fn lift<'a>(f: impl Fn(DVec3) -> f64 + Sync + 'a) -> F<'a> {
    Box::new(move |p| p.iter().map(|&q| f(q)).collect())
}

/// A rounded box's 2D distance (negative inside): `n` across (centred) and `h` up.
fn rolled(n: f64, h: f64, half_n: f64, half_h: f64, r: f64) -> f64 {
    let (qn, qh) = (n.abs() - (half_n - r), h.abs() - (half_h - r));
    (qn.max(0.0).powi(2) + qh.max(0.0).powi(2)).sqrt() + qn.max(qh).min(0.0) - r
}

fn round_box(x: f64, z: f64, half_x: f64, z_lo: f64, z_hi: f64, r: f64) -> f64 {
    let qx = x.abs() - (half_x - r);
    let (zc, hz) = (0.5 * (z_lo + z_hi), 0.5 * (z_hi - z_lo));
    let qz = (z - zc).abs() - (hz - r);
    (qx.max(0.0).powi(2) + qz.max(0.0).powi(2)).sqrt() + qx.max(qz).min(0.0) - r
}

fn polyline_distance(p: DVec3, line: &[DVec3]) -> f64 {
    line.windows(2).fold(f64::INFINITY, |best, w| {
        let ab = w[1] - w[0];
        let t = ((p - w[0]).dot(ab) / ab.dot(ab).max(1e-12)).clamp(0.0, 1.0);
        best.min((p - (w[0] + ab * t)).length())
    })
}

fn min_into(a: &mut [f64], b: &[f64]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a = a.min(*b);
    }
}

/// The surface of `f` over a grid, less the faces whose corners are all deeper than `hide` inside `hidden`; vertices renumbered.
fn mesh(
    f: &Field,
    bounds: [(f64, f64); 3],
    step: f64,
    hidden: &Field,
    hide: f64,
) -> (Vec<DVec3>, Vec<[u32; 4]>) {
    let (v, q) = surface_nets(f, bounds, step);
    let v = snap_to_field(&v, &q, f, 3);
    let hid = par_eval(hidden, &v);
    if std::env::var("SCULTA_RIG_TRACE").is_ok() {
        let gone = q
            .iter()
            .filter(|q| q.iter().all(|&i| hid[i as usize] < -hide))
            .count();
        eprintln!(
            "  surface {} verts {} quads, {gone} hidden",
            v.len(),
            q.len()
        );
    }
    let kept: Vec<[u32; 4]> = q
        .into_iter()
        .filter(|q| !q.iter().all(|&i| hid[i as usize] < -hide))
        .collect();
    let mut keep: Vec<usize> = kept.iter().flatten().map(|&i| i as usize).collect();
    keep.sort_unstable();
    keep.dedup();
    let mut used = vec![u32::MAX; v.len()];
    for (n, &i) in keep.iter().enumerate() {
        used[i] = n as u32;
    }
    (
        keep.iter().map(|&i| v[i]).collect(),
        kept.iter().map(|q| q.map(|i| used[i as usize])).collect(),
    )
}

/// Catmull-Rom through (theta, z) controls, each point laid on the surface by a ray from the body's axis.
fn surface_path(
    controls: &[(f64, f64)],
    steps: usize,
    ray_to: &dyn Fn(f64, f64) -> Option<DVec3>,
) -> Vec<DVec3> {
    let mut c = vec![controls[0]];
    c.extend_from_slice(controls);
    c.push(controls[controls.len() - 1]);
    let mut out: Vec<(f64, f64)> = vec![];
    for i in 1..c.len() - 2 {
        let (p0, p1, p2, p3) = (c[i - 1], c[i], c[i + 1], c[i + 2]);
        for k in 0..steps {
            let t = k as f64 / steps as f64;
            let f = |a: f64, b: f64, c: f64, d: f64| {
                0.5 * ((2.0 * b)
                    + (-a + c) * t
                    + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t
                    + (-a + 3.0 * b - 3.0 * c + d) * t * t * t)
            };
            out.push((f(p0.0, p1.0, p2.0, p3.0), f(p0.1, p1.1, p2.1, p3.1)));
        }
    }
    out.push(c[c.len() - 2]);
    out.iter().filter_map(|&(th, z)| ray_to(th, z)).collect()
}

/// Rows averaged over the piece's own edges, `passes` times, where `k` (per vertex) lets the average in.
fn smooth_rows(rows: &mut [Vec<f64>], faces: &[[u32; 4]], passes: usize, k: &[f64]) {
    let cols = rows.first().map_or(0, Vec::len);
    for _ in 0..passes {
        for j in 0..cols {
            let col: Vec<f64> = rows.iter().map(|r| r[j]).collect();
            let m = neighbour_mean(&col, faces);
            for (i, r) in rows.iter_mut().enumerate() {
                r[j] = col[i] + k[i] * (m[i] - col[i]);
            }
        }
    }
    for r in rows.iter_mut() {
        let s = r.iter().sum::<f64>().max(1e-9);
        r.iter_mut().for_each(|x| *x /= s);
    }
}

pub fn build(c: &Ctx, p: &Value) -> R<(Vec<Piece>, Images)> {
    let m = &c.wear["overalls"];
    let miss = RefCell::new(None::<String>);
    let k = |path: &str| -> f64 {
        m.pointer(path).and_then(Value::as_f64).unwrap_or_else(|| {
            miss.borrow_mut().get_or_insert(path.to_string());
            0.0
        })
    };
    let kv = |path: &str| -> Vec<f64> {
        m.pointer(path)
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .enumerate()
                    .filter_map(|(i, x)| {
                        x.as_f64().or_else(|| {
                            miss.borrow_mut().get_or_insert(format!("{path}/{i}"));
                            None
                        })
                    })
                    .collect()
            })
            .unwrap_or_else(|| {
                miss.borrow_mut().get_or_insert(path.to_string());
                vec![0.0; 8]
            })
    };
    // `kv` then `need`: an entry that is not a number is reported before the list is found short
    let kn = |path: &str, n: usize, what: &str| -> R<Vec<f64>> {
        let v = kv(path);
        if let Some(bad) = miss.borrow().as_ref() {
            return Err(format!("tops.json: wear.overalls has no number at '{bad}'"));
        }
        crate::fit::need(v, n, what)
    };
    let hex = |path: &str| -> String {
        m.pointer(path)
            .and_then(Value::as_str)
            .unwrap_or_else(|| {
                miss.borrow_mut().get_or_insert(path.to_string());
                "#000000"
            })
            .to_string()
    };
    let shape = &c.shape;
    let s = c.scale;
    let d = |z: f64| c.design_z(z);
    let (to_d, to_m) = (|p: DVec3| c.to_design(p), |p: DVec3| c.to_model(p));
    let axis = shape.common.body_axis_y;
    let body_top = shape.pose.body_top;
    let axis_y = |zd: f64| axis[0] + axis[1] * zd.clamp(0.0, body_top);
    let front_of = |p: DVec3| axis_y(p.z) - p.y;
    let body = |p: DVec3| body_distance_pt(shape, p, 1e-4);
    let armless = |p: DVec3| armless_field(shape, &[p])[0];
    let arms = |p: DVec3| c.arms_field(shape, &[p])[0];
    let body_f: &Field = &|q| body_distance(shape, q, 1e-4);

    let (gap_t, gap_d, bgap) = (k("/tee_gap") / s, k("/denim_gap") / s, k("/bib_gap") / s);
    let step = k("/step") / s;
    let hidden_eps = k("/hidden") / s;
    let depth = k("/depth") / s;
    let t_cloth = k("/cloth") / s;

    // ---- the shorts
    let zs = d(k("/shorts/straight"));
    let (hug_z, hug_f0, hug_f1, hug_share) = (
        k("/shorts/hug/0"),
        k("/shorts/hug/1"),
        k("/shorts/hug/2"),
        k("/shorts/hug/3"),
    );
    let taper = k("/shorts/taper");
    let boxy = |p: DVec3| {
        let below = (zs - p.z).max(0.0);
        let q = DVec3::new(p.x, p.y, p.z.max(zs));
        let dd = body(q) + taper * below;
        let r = DVec3::new(p.x, p.y, p.z.max(d(hug_z)));
        let w = hug_share * ss(front_of(p) * s, hug_f0, hug_f1);
        dd + w * (body(r) + taper * below - dd).max(0.0)
    };
    let (crotch, notch) = (d(k("/shorts/crotch")), k("/shorts/notch") / s);
    let notch_v = k("/shorts/v");
    let notch_half = |p: DVec3| notch + notch_v * (crotch - p.z).max(0.0);
    let notch_d = |p: DVec3| smax(p.x.abs() - notch_half(p), p.z - crotch, 0.012);
    let leg_x = k("/shorts/leg") / s;
    let (rise_in, rise_out) = (k("/shorts/rise/0"), k("/shorts/rise/1"));
    let bottom = d(k("/shorts/bottom"));
    let leg_bottom = |p: DVec3| {
        let u = ((p.x.abs() - leg_x) / leg_x).clamp(-1.0, 1.0);
        bottom + (if u < 0.0 { rise_in } else { rise_out }) / s * u * u
    };
    let (sh_ease, notch_round, sh_round) = (
        k("/shorts/ease"),
        k("/shorts/notch_round"),
        k("/shorts/round"),
    );
    let shorts_skin = |p: DVec3| {
        let dd = smax(boxy(p) - gap_d - sh_ease / s, -notch_d(p), notch_round / s);
        smax(dd, leg_bottom(p) - p.z, sh_round / s)
    };
    let ceiling = d(k("/shorts/ceiling"));
    let (w_low, w_top) = (k("/waist/low"), k("/waist/top"));
    let (w_lo, w_hi) = (d(w_low), d(w_top));
    let shorts_field = |p: DVec3| {
        let hollow = (boxy(p) - gap_d + t_cloth)
            .max(notch_half(p) - p.x.abs() + t_cloth)
            .max(p.z - ceiling);
        let dd = smax(shorts_skin(p), -hollow, 0.006);
        let dd = smax(dd, p.z - d(w_low + 0.02), 0.01);
        smax(dd, leg_bottom(p) - p.z, 0.004)
    };
    let (lining_d, lining_top) = (k("/shorts/lining"), k("/shorts/lining_top"));
    let (y_front, x_mid) = (k("/shorts/lining_keep/0"), k("/shorts/lining_keep/1"));
    let lining_field = |p: DVec3| {
        let q = to_m(p);
        let keep = (y_front - q.y).min(q.x.abs() - x_mid) / s;
        let dd = smax(shorts_field(p) + lining_d / s, p.z - d(lining_top), 0.01);
        smax(dd, keep, 0.01)
    };
    let (c_top, c_out, c_bulge, c_in, c_roll) = (
        d(k("/cuff/top")),
        k("/cuff/out"),
        k("/cuff/bulge"),
        k("/cuff/in"),
        k("/cuff/roll"),
    );
    let cuff_field = |p: DVec3| {
        let lo = leg_bottom(p);
        let (zc, hh) = (0.5 * (lo + c_top), 0.5 * (c_top - lo));
        let t = ((p.z - zc) / hh.max(1e-6)).clamp(-1.0, 1.0);
        let skin = shorts_skin(p);
        let dd = (skin - (c_out + c_bulge * (1.0 - t * t).sqrt()) / s).max(-(skin + c_in / s));
        let dd = smax(dd, (p.z - zc).abs() - hh, c_roll / s);
        smax(dd, -notch_d(p), notch_round / s)
    };
    let (w_out, w_roll) = (k("/waist/out"), k("/waist/roll"));
    let waist_field = |p: DVec3| {
        let half_n = 0.5 * (w_out + 0.025) / s;
        rolled(
            body(p) - gap_d - w_out / s + half_n,
            p.z - 0.5 * (w_lo + w_hi),
            half_n,
            0.5 * (w_hi - w_lo),
            w_roll / s,
        )
    };

    // ---- the tee
    let (nf, ns) = (k("/neck/0"), k("/neck/1"));
    let turn = (k("/neck/2/0"), k("/neck/2/1"));
    let neck_h = |p: DVec3| {
        let around = p.x.abs().atan2(front_of(p)).to_degrees();
        d(nf) + (d(ns) - d(nf)) * ss(around, turn.0, turn.1)
    };
    let (ch, cout) = (k("/collar/0"), k("/collar/1"));
    let tee_field = |p: DVec3| {
        let dd = smax(body(p) - gap_t, p.z - (neck_h(p) - 0.5 * ch / s), 0.01);
        smax(dd, d(w_low - 0.02) - p.z, 0.01)
    };
    let collar_field = |p: DVec3| {
        let half_n = 0.5 * (cout + 0.02) / s;
        rolled(
            body(p) - cout / s + half_n,
            p.z - (neck_h(p) - 0.5 * ch / s),
            half_n,
            0.5 * ch / s,
            0.007 / s,
        )
    };
    let line: Vec<DVec3> = shape.pose.arm.iter().map(|(c, _)| *c).collect();
    let radii: Vec<f64> = shape.pose.arm.iter().map(|(_, r)| *r).collect();
    let (sl_len, sl_ramp, sl_inner) = (k("/sleeve/len"), k("/sleeve/ramp"), k("/sleeve/inner"));
    let sl_ease = kn("/sleeve/ease", 3, "wear.overalls.sleeve.ease")?;
    let (first, upper) = ((line[1] - line[0]).normalize(), 0.0);
    let _ = upper;
    let sleeve_end = line[0] + first * sl_len / s;
    let left = |p: DVec3| DVec3::new(-p.x.abs(), p.y, p.z);
    let sleeve_ease = |q: DVec3| {
        let along = (q - line[0]).dot(first) * s;
        let e = sl_ease[0]
            + (sl_ease[1] - sl_ease[0]) * ss(along, 0.0, sl_ramp)
            + (sl_ease[2] - sl_ease[1]) * ss(along, sl_ramp, sl_len);
        e / s
    };
    let sleeve_field = |p: DVec3| {
        let q = left(p);
        let a = arms(p);
        let dd = smax(a - sleeve_ease(q), -(a + sl_inner / s), 0.002);
        let dd = smax(dd, (q - sleeve_end).dot(first), 0.008);
        smax(dd, (line[0] - q).dot(first), 0.012)
    };
    let (u_gap, u_back, u_short) = (
        k("/sleeve/under/0"),
        k("/sleeve/under/1"),
        k("/sleeve/under/2"),
    );
    let underarm_field = |p: DVec3| {
        let q = left(p);
        let dd = smax(
            arms(p) - u_gap / s,
            (q - sleeve_end).dot(first) + u_short / s,
            0.008,
        );
        smax(dd, (line[0] - q).dot(first) - u_back / s, 0.012)
    };
    let (hem_h, hem_out) = (k("/sleeve/hem/0"), k("/sleeve/hem/1"));
    let hem_field = |p: DVec3| {
        let q = left(p);
        let along = (q - sleeve_end).dot(first);
        let half_n = 0.5 * (hem_out + 0.02) / s;
        rolled(
            arms(p) - sl_ease[2] / s - hem_out / s + half_n,
            along + 0.5 * hem_h / s - 0.002,
            half_n,
            0.5 * hem_h / s,
            0.006 / s,
        )
    };

    // ---- straps: centre lines on her skin from the bib's top corner over the shoulder to the back waistband
    let head_top = s * body_top + c.offset.z;
    let probe = c.level_object(
        body_f,
        (0.0, head_top),
        Some([(-0.6, 0.6), (-0.5, 0.5), (-0.2, 0.9)]),
        Some(0.012),
    );
    let probe_bvh = Soup::new(&probe);
    let front_theta = |x: f64, z: f64| -> f64 {
        let hit = probe_bvh
            .ray(DVec3::new(x, -2.0, z), DVec3::new(0.0, 1.0, 0.0), 4.0)
            .unwrap_or(DVec3::new(x, -0.3, z));
        c.theta(hit)
    };
    let ray_to = |theta: f64, z: f64| -> Option<DVec3> {
        let a = theta.to_radians();
        probe_bvh.ray(
            DVec3::new(0.0, c.axis_y(z), z),
            DVec3::new(a.sin(), -a.cos(), 0.0),
            2.0,
        )
    };
    let (st_w, st_lift, st_tab, st_inner, st_edge, st_step, st_blend, st_ride) = (
        k("/strap/w"),
        k("/strap/lift"),
        k("/strap/tab"),
        k("/strap/inner"),
        k("/strap/edge"),
        k("/strap/step"),
        k("/strap/blend"),
        k("/strap/ride"),
    );
    let (bx, bz) = (k("/button/at/0"), k("/button/at/1"));
    let mut path = vec![];
    for i in 0.. {
        let (th, z) = (
            m.pointer(&format!("/strap/path/{i}/0"))
                .and_then(Value::as_f64),
            m.pointer(&format!("/strap/path/{i}/1"))
                .and_then(Value::as_f64),
        );
        match (th, z) {
            (Some(t), Some(z)) => path.push((t, z)),
            _ => break,
        }
    }
    // a path entry that is not a pair of numbers would end the path silently
    if m.pointer("/strap/path")
        .and_then(Value::as_array)
        .map(Vec::len)
        != Some(path.len())
    {
        return Err(format!(
            "tops.json: wear.overalls.strap.path entry {} is not a [theta, z] pair of numbers",
            path.len()
        ));
    }
    let mut straps: Vec<Vec<DVec3>> = vec![];
    for sign in [-1.0, 1.0] {
        let mut controls = vec![
            (sign * front_theta(bx, bz - st_tab), bz - st_tab),
            (sign * front_theta(bx, bz), bz),
        ];
        controls.extend(path.iter().map(|&(th, z)| (sign * th, z)));
        straps.push(surface_path(&controls, 20, &ray_to));
    }
    if straps.iter().any(|l| l.len() < 2) {
        return Err("overalls: fewer than 2 rays from strap.path or button.at hit her body".into());
    }
    let strap_lines_d: Vec<Vec<DVec3>> = straps
        .iter()
        .map(|l| l.iter().map(|&p| to_d(p)).collect())
        .collect();
    let half_w = 0.5 * st_w / s;
    // her body's surface under a point: two Newton steps along the field's gradient
    let footprint = |p: DVec3| {
        let mut q = p;
        for _ in 0..2 {
            let e = 5e-4;
            let g = DVec3::new(
                (body(q + DVec3::X * e) - body(q - DVec3::X * e)) / (2.0 * e),
                (body(q + DVec3::Y * e) - body(q - DVec3::Y * e)) / (2.0 * e),
                (body(q + DVec3::Z * e) - body(q - DVec3::Z * e)) / (2.0 * e),
            );
            q -= g * (body(q) / g.dot(g).max(1e-12));
        }
        q
    };
    let strap_field = |p: DVec3| {
        let f = footprint(p);
        let inside = (half_w - polyline_distance(f, &strap_lines_d[0]))
            .max(half_w - polyline_distance(f, &strap_lines_d[1]));
        let sd = smin(body(p), arms(p), st_blend / s);
        let slab = smax(sd - (bgap + st_lift / s), st_inner / s - sd, 0.002 / s);
        smax(slab, -inside, st_edge / s)
    };
    let plate = |skin_d: f64, outer: f64, region: f64| {
        smax(
            smax(skin_d - outer, -(skin_d + depth), 0.004),
            -region,
            0.004,
        )
    };

    // ---- bib, back panel, pockets, loops, gusset
    let (bib_top, bib_half0, bib_half_low, bib_flare, bib_corner) = (
        k("/bib/top"),
        k("/bib/half"),
        k("/bib/half_low"),
        k("/bib/flare"),
        k("/bib/corner"),
    );
    let (bib_wrap_back, bib_wrap_from) = (k("/bib/wrap/0"), k("/bib/wrap/1"));
    let bib_half = |zd: f64| {
        let u = ((d(bib_top) - zd) / (d(bib_top) - w_hi).max(1e-6)).clamp(0.0, 1.0);
        (bib_half0 + (bib_half_low - bib_half0) * u.powf(bib_flare)) / s
    };
    let (bb_top, bb_half0, bb_half_low, bb_flare, bb_corner) = (
        k("/back_bib/top"),
        k("/back_bib/half"),
        k("/back_bib/half_low"),
        k("/back_bib/flare"),
        k("/back_bib/corner"),
    );
    let (bb_wrap_back, bb_wrap_from) = (k("/back_bib/wrap/0"), k("/back_bib/wrap/1"));
    let back_bib_region = |p: DVec3| {
        let u = ((d(bb_top) - p.z) / (d(bb_top) - w_hi).max(1e-6)).clamp(0.0, 1.0);
        let half = (bb_half0 + (bb_half_low - bb_half0) * u.powf(bb_flare)) / s;
        let dd = round_box(p.x, p.z, half, d(w_low + 0.006), d(bb_top), bb_corner / s);
        let wrap = bb_wrap_back / s * (1.0 - ss(p.z, w_hi, d(bb_wrap_from)));
        (-dd).min(-front_of(p) + wrap)
    };
    let (sd_x, sd_top, sd_corner, sd_back, sd_overlap) = (
        k("/side/x"),
        k("/side/top"),
        k("/side/corner"),
        k("/side/back"),
        k("/side/overlap"),
    );
    let (sd_r0, sd_r1, sd_close) = (k("/side/rise/0"), k("/side/rise/1"), k("/side/close_from"));
    let bib_region = |p: DVec3| {
        let dd = round_box(
            p.x,
            p.z,
            bib_half(p.z),
            d(w_low + 0.006),
            d(bib_top),
            bib_corner / s,
        );
        let wrap = bib_wrap_back / s * (1.0 - ss(p.z, w_hi, d(bib_wrap_from)));
        let side_x = bib_half(p.z) - sd_overlap / s;
        let side_x = side_x + (sd_x / s - side_x) * ss(p.z, d(bib_top + sd_r0), d(bib_top + sd_r1));
        let side_x =
            sd_x / s + (side_x - sd_x / s) * ss(p.z, d(sd_close - 0.01), d(sd_close + 0.01));
        let side = -smax(
            p.z - d(sd_top),
            side_x.min(sd_x / s) - p.x.abs(),
            sd_corner / s,
        );
        let side = side
            .min(p.z - d(w_low + 0.006))
            .min(front_of(p) + sd_back / s)
            .min(-back_bib_region(p));
        (-dd).min(front_of(p) + wrap).max(side)
    };
    let bib_field = |p: DVec3| plate(body(p), bgap, bib_region(p));
    let back_bib_field = |p: DVec3| plate(body(p), bgap, back_bib_region(p));
    let (pk_top, pk_low, pk_half, pk_corner, pk_lift, pk_hem) = (
        k("/pocket/top"),
        k("/pocket/low"),
        k("/pocket/half"),
        k("/pocket/corner"),
        k("/pocket/lift"),
        k("/pocket/hem"),
    );
    let pocket_region = |p: DVec3| {
        let dd = round_box(p.x, p.z, pk_half / s, d(pk_low), d(pk_top), pk_corner / s);
        let d_top = round_box(p.x, p.z, pk_half / s, d(pk_low), d(pk_top), 0.006 / s);
        let dd = if p.z > 0.5 * (d(pk_low) + d(pk_top)) {
            d_top
        } else {
            dd
        };
        (-dd).min(front_of(p))
    };
    let pocket_field = |p: DVec3| plate(body(p), bgap + pk_lift / s, pocket_region(p));
    let (bp_x, bp_half, bp_top, bp_side_low, bp_point, bp_lift) = (
        k("/back_pocket/x"),
        k("/back_pocket/half"),
        k("/back_pocket/top"),
        k("/back_pocket/side_low"),
        k("/back_pocket/point"),
        k("/back_pocket/lift"),
    );
    let back_pocket_region = |p: DVec3| {
        let x = p.x.abs() - bp_x / s;
        let (top, side_lo, point) = (d(bp_top), d(bp_side_low), d(bp_point));
        let half = bp_half / s;
        let bottom = side_lo + (point - side_lo) * (1.0 - (x.abs() / half).clamp(0.0, 1.0));
        let dd = (x.abs() - half).max(p.z - top).max(bottom - p.z);
        (-dd).min(-front_of(p))
    };
    let back_pocket_field = |p: DVec3| plate(boxy(p), gap_d + bp_lift / s, back_pocket_region(p));
    let (gu_half, gu_lo, gu_hi, gu_gap, gu_shade) = (
        k("/shorts/gusset/half"),
        k("/shorts/gusset/lo"),
        k("/shorts/gusset/hi"),
        k("/shorts/gusset/gap"),
        k("/shorts/gusset/shade"),
    );
    let gusset_field = |p: DVec3| {
        let region = (gu_half / s - p.x.abs())
            .min(p.z - d(gu_lo))
            .min(d(gu_hi) - p.z);
        plate(armless(p), gu_gap / s, region)
    };
    let (lp_x, lp_back, lp_w, lp_h, lp_lift) = (
        k("/loops/x"),
        k("/loops/back"),
        k("/loops/w"),
        k("/loops/h"),
        k("/loops/lift"),
    );
    let lt = front_theta(lp_x, 0.5 * (w_low + w_top));
    let loop_thetas = [-lt, lt, -(180.0 - lp_back), 180.0 - lp_back];
    let loop_region = |p: DVec3| {
        let th = c.theta(to_m(p));
        let rho = p.x.hypot(p.y - axis_y(p.z));
        let mut out = -1.0f64;
        for t0 in loop_thetas {
            let across =
                (fmod(th - t0 + 180.0, 360.0) - 180.0).to_radians().abs() * rho - 0.5 * lp_w / s;
            let dd = across.max((p.z - 0.5 * (w_lo + w_hi)).abs() - 0.5 * lp_h / s);
            out = out.max(-dd);
        }
        out
    };
    let loops_field = |p: DVec3| plate(body(p), gap_d + lp_lift / s, loop_region(p));
    if let Some(path) = miss.take() {
        return Err(format!("tops.json: wear.overalls has no '{path}'"));
    }

    // ---- mesh every piece
    let names = [
        "tee",
        "collar",
        "sleeves",
        "hems",
        "underarm",
        "shorts",
        "lining",
        "cuffs",
        "waist",
        "loops",
        "bib",
        "pocket",
        "straps",
        "back_pockets",
        "back_bib",
        "gusset",
    ];
    let fields: Vec<F> = vec![
        lift(tee_field),
        lift(collar_field),
        lift(sleeve_field),
        lift(hem_field),
        lift(underarm_field),
        lift(shorts_field),
        lift(lining_field),
        lift(cuff_field),
        lift(waist_field),
        lift(loops_field),
        lift(bib_field),
        lift(pocket_field),
        lift(strap_field),
        lift(back_pocket_field),
        lift(back_bib_field),
        lift(gusset_field),
    ];
    let idx = |n: &str| names.iter().position(|x| *x == n).unwrap_or(0);
    let hide_of = |n: &str| -> &[&str] {
        match n {
            "tee" => &["collar", "shorts", "waist", "bib", "straps", "back_bib"],
            "back_bib" => &["waist", "straps", "bib"],
            "collar" => &["tee"],
            "sleeves" => &["hems"],
            "underarm" => &["bib", "back_bib"],
            "shorts" => &["cuffs", "waist", "bib", "back_pockets"],
            "cuffs" => &["shorts"],
            "waist" => &["shorts", "loops", "bib"],
            "loops" => &["waist"],
            "bib" => &["waist", "pocket", "straps", "tee"],
            "pocket" => &["bib", "waist"],
            "straps" => &["tee", "bib", "waist", "shorts", "underarm", "back_bib"],
            "back_pockets" => &["shorts", "waist"],
            _ => &[],
        }
    };
    let arm_pieces = ["sleeves", "hems", "underarm"];
    let [(x0, x1), (y0, y1), _] = c.grid_bounds;
    let zb = |n: &str| -> (f64, f64) {
        match n {
            "tee" => (w_low - 0.05, ns + 0.03),
            "collar" => (nf - ch - 0.04, ns + 0.03),
            "shorts" => (k("/shorts/bottom") - 0.02, w_low + 0.04),
            "lining" => (k("/shorts/bottom") - 0.02, lining_top + 0.03),
            "cuffs" => (k("/shorts/bottom") - 0.03, k("/cuff/top") + 0.03),
            "waist" | "loops" => (w_low - 0.03, w_top + 0.03),
            "bib" => (w_low - 0.05, bib_top.max(sd_top) + 0.03),
            "pocket" => (pk_low - 0.03, pk_top + 0.03),
            "straps" => (w_low - 0.05, ns + 0.15),
            "back_pockets" => (bp_point - 0.03, bp_top + 0.03),
            "back_bib" => (w_low - 0.05, bb_top + 0.03),
            _ => (k("/shorts/gusset/lo") - 0.02, gu_hi + 0.02),
        }
    };
    let reach = radii.iter().cloned().fold(f64::MIN, f64::max)
        + sl_ease.iter().cloned().fold(f64::MIN, f64::max) / s
        + 0.06;
    let lo_a = line[0].min(line[1]) - DVec3::splat(reach);
    let hi_a = line[0].max(line[1]) + DVec3::splat(reach);
    let arm_bounds = [
        [(lo_a.x, hi_a.x), (lo_a.y, hi_a.y), (lo_a.z, hi_a.z)],
        [(-hi_a.x, -lo_a.x), (lo_a.y, hi_a.y), (lo_a.z, hi_a.z)],
    ];
    let crease = k("/sleeve/crease");
    let armless_f: &Field = &|q| armless_field(shape, q);
    let arms_f: &Field = &|q| c.arms_field(shape, q);
    let mut meshes: Vec<(Vec<DVec3>, Vec<[u32; 4]>)> = vec![];
    for (i, name) in names.iter().enumerate() {
        let others: Vec<&str> = hide_of(name).to_vec();
        let is_arm = arm_pieces.contains(name);
        let hidden: &Field = &|q: &[DVec3]| {
            let mut out = if is_arm {
                par_eval(arms_f, q)
            } else {
                par_eval(armless_f, q)
            };
            for o in &others {
                min_into(&mut out, &par_eval(&*fields[idx(o)], q));
            }
            if *name == "underarm" {
                let a = par_eval(armless_f, q);
                let a: Vec<f64> = a.iter().map(|a| a + crease / s).collect();
                min_into(&mut out, &a);
            }
            out
        };
        let boxes: Vec<[(f64, f64); 3]> = if is_arm {
            arm_bounds.to_vec()
        } else {
            let (a, b) = zb(name);
            vec![[(x0, x1), (y0, y1), (d(a), d(b))]]
        };
        let g = if matches!(*name, "straps" | "sleeves" | "hems") {
            st_step / s
        } else {
            step
        };
        let (mut vs, mut fs): (Vec<DVec3>, Vec<[u32; 4]>) = (vec![], vec![]);
        for b in boxes {
            let (v, q) = mesh(&*fields[i], b, g, hidden, hidden_eps);
            let off = vs.len() as u32;
            fs.extend(q.iter().map(|q| q.map(|x| x + off)));
            vs.extend(v);
        }
        if std::env::var("SCULTA_RIG_TRACE").is_ok() {
            eprintln!(
                "overalls piece {name} {} verts {} quads",
                vs.len(),
                fs.len()
            );
        }
        meshes.push((vs, fs));
    }

    // ---- contact shade from her body and every piece
    let ao_steps = kv("/ao/steps");
    let (ao_strength, ao_blur) = (
        k("/ao/strength"),
        crate::fit::size(k("/ao/blur"), "wear.overalls.ao.blur")?,
    );
    let (ao_ground, lift_z) = (num(p, "ao_ground")?, num(p, "lift")?);
    let fused: &Field = &|q| field(shape, q);
    let scene = |q: &[DVec3], skip: &[&str]| -> Vec<f64> {
        let mut out = par_eval(fused, q);
        for (i, f) in fields.iter().enumerate() {
            if !skip.contains(&names[i]) {
                min_into(&mut out, &par_eval(&**f, q));
            }
        }
        out
    };
    let mut shade: Vec<Vec<f64>> = vec![];
    for (i, name) in names.iter().enumerate() {
        let (v, q) = &meshes[i];
        let nrm: Vec<DVec3> = gradient(&*fields[i], v, 5e-4)
            .iter()
            .map(|g| *g / g.length().max(1e-9))
            .collect();
        let mut occ = vec![0.0; v.len()];
        for (n, &st) in ao_steps.iter().enumerate() {
            let pts: Vec<DVec3> = v.iter().zip(&nrm).map(|(v, n)| *v + *n * st).collect();
            let dd = if *name == "underarm" {
                scene(&pts, &["sleeves", "hems", "tee", "collar", "straps"])
            } else {
                scene(&pts, &[])
            };
            for j in 0..pts.len() {
                let e = dd[j].min((pts[j].z + lift_z) / ao_ground);
                occ[j] += (st - e).max(0.0) / st * 0.5f64.powi(n as i32);
            }
        }
        for _ in 0..ao_blur {
            let mn = neighbour_mean(&occ, q);
            for j in 0..occ.len() {
                occ[j] = 0.5 * (occ[j] + mn[j]);
            }
        }
        shade.push(
            occ.iter()
                .map(|o| (1.0 - ao_strength * o / 2.0).clamp(0.0, 1.0))
                .collect(),
        );
    }

    // ---- the colour atlas
    let (hex_cuff, hex_tee, hex_seam) = (
        hex("/colours/cuff"),
        hex("/colours/tee"),
        hex("/colours/seam"),
    );
    let (hex_denim, hex_shorts, hex_stitch, hex_button) = (
        hex("/colours/denim"),
        hex("/colours/shorts"),
        hex("/colours/stitch"),
        hex("/colours/button"),
    );
    let lift_c = c.lift;
    let seat_lo = k("/shorts/bottom") - 0.01 - lift_c;
    let seat_hi = ns + 0.10 - lift_c;
    let size = crate::fit::need(nums(m, "atlas")?, 2, "atlas")?;
    let size = (
        crate::fit::size(size[0], "atlas width")?,
        crate::fit::size(size[1], "atlas height")?,
    );
    let (lin_cuff, lin_tee, lin_seam) = (
        hex_linear(&hex_cuff)?,
        hex_linear(&hex_tee)?,
        hex_linear(&hex_seam)?,
    );
    let (lin_stitch, lin_shorts) = (hex_linear(&hex_stitch)?, hex_linear(&hex_shorts)?);
    let mut atlas = Atlas::new(
        &[lin_cuff, lin_tee, lin_seam],
        size,
        hex_linear(&hex_denim)?,
        (seat_lo, seat_hi),
        8,
    )?;
    let denim = [
        "shorts",
        "waist",
        "loops",
        "bib",
        "pocket",
        "straps",
        "back_pockets",
        "back_bib",
    ];
    let (mut dv, mut df): (Vec<DVec3>, Vec<Vec<usize>>) = (vec![], vec![]);
    for n in denim {
        let (v, q) = &meshes[idx(n)];
        df.extend(
            q.iter()
                .map(|q| q.iter().map(|&i| i as usize + dv.len()).collect()),
        );
        dv.extend(v.iter().map(|&p| to_m(p)));
    }
    let denim_bvh = Soup::new(&Poly { v: dv, f: df });
    let (rows, cols, theta, zs_grid) = atlas.texels();
    let hits: Vec<Vec<Option<DVec3>>> = par_map(rows, |r| {
        let z = zs_grid[r * cols] + lift_c;
        let origin = DVec3::new(0.0, c.axis_y(z), z);
        (0..cols)
            .map(|j| {
                let a = theta[r * cols + j].to_radians();
                denim_bvh.ray(origin, DVec3::new(a.sin(), -a.cos(), 0.0), 2.0)
            })
            .collect()
    });
    let ok: Vec<bool> = hits.iter().flatten().map(Option::is_some).collect();
    let flat: Vec<DVec3> = hits.iter().flatten().flatten().copied().collect();
    drop(hits); // a texel-sized buffer: free it before the atlas layers
    let flat_d: Vec<DVec3> = flat.iter().map(|&p| to_d(p)).collect();
    let foot_d: Vec<DVec3> = crate::tex::par_map(flat_d.len(), |i| footprint(flat_d[i]));
    let zt: Vec<f64> = flat.iter().map(|p| p.z).collect();
    let in_front: Vec<bool> = flat_d.iter().map(|&p| front_of(p) > 0.0).collect();
    let rho: Vec<f64> = flat_d
        .iter()
        .map(|p| p.x.hypot(p.y - axis_y(p.z)) * s)
        .collect();
    let th: Vec<f64> = flat.iter().map(|&p| c.theta(p)).collect();
    // the stitches' arc length: theta times the model radius (0.35 where no cloth)
    let mut arc = vec![0.0; rows * cols];
    let mut kk = 0;
    for i in 0..rows * cols {
        let r = if ok[i] {
            let p = flat[kk];
            kk += 1;
            p.x.hypot(p.y - c.axis_y(p.z))
        } else {
            0.35
        };
        arc[i] = theta[i].to_radians() * r;
    }
    let sw = |n: &str| k(&format!("/stitch/{n}"));
    let (sw_width, sw_dash, sw_gap, sw_inset, sw_seam, sw_pline) = (
        sw("width"),
        sw("dash"),
        sw("gap"),
        sw("inset"),
        sw("seam"),
        sw("pocket_line"),
    );
    let tone: Vec<f64> = {
        let mut t = vec![0.0; rows * cols];
        let mut kk = 0;
        for i in 0..rows * cols {
            if ok[i] {
                t[i] = ss(w_low - zt[kk], -0.004, 0.004);
                kk += 1;
            }
        }
        t
    };
    atlas.blend(&tone, lin_shorts);
    let stitch = |atlas: &mut Atlas, lines: Vec<(Vec<f64>, f64)>| {
        for (reg, inset) in lines {
            let d_ok: Vec<f64> = reg.iter().map(|r| r - inset).collect();
            atlas.stitch(&ok, &d_ok, &arc, lin_stitch, sw_width, sw_dash, sw_gap);
        }
    };
    let in_pocket: Vec<f64> = flat_d.iter().map(|&p| pocket_region(p)).collect();
    stitch(
        &mut atlas,
        vec![
            (
                flat_d.iter().map(|&p| bib_region(p) * s).collect(),
                sw_inset,
            ),
            (
                flat_d.iter().map(|&p| back_bib_region(p) * s).collect(),
                sw_inset,
            ),
            (in_pocket.iter().map(|r| r * s).collect(), sw_inset),
            (
                (0..flat_d.len())
                    .map(|i| {
                        if in_pocket[i] > 0.0 {
                            (d(pk_top) - flat_d[i].z) * s
                        } else {
                            -1.0
                        }
                    })
                    .collect(),
                pk_hem,
            ),
            (
                zt.iter().map(|z| (z - w_low).min(w_top - z)).collect(),
                sw_inset,
            ),
            (
                flat_d.iter().map(|&p| back_pocket_region(p) * s).collect(),
                sw_inset,
            ),
            (flat_d.iter().map(|&p| loop_region(p) * s).collect(), 0.0035),
        ],
    );
    for line in &strap_lines_d {
        stitch(
            &mut atlas,
            vec![(
                foot_d
                    .iter()
                    .map(|&p| (half_w - polyline_distance(p, line)) * s)
                    .collect(),
                sw_inset,
            )],
        );
    }
    let (sp_x, sp_z, sp_r) = (
        k("/side_pocket/centre/0"),
        k("/side_pocket/centre/1"),
        k("/side_pocket/r"),
    );
    let side: Vec<f64> = (0..flat.len())
        .map(|i| {
            if in_front[i] && zt[i] < w_low + 0.004 {
                sp_r - (flat[i].x.abs() - sp_x).hypot(zt[i] - sp_z)
            } else {
                -1.0
            }
        })
        .collect();
    stitch(&mut atlas, vec![(side.clone(), sw_inset)]);
    let (fl_x, fl_low, fl_r) = (k("/fly/x"), k("/fly/low"), k("/fly/r"));
    stitch(
        &mut atlas,
        vec![(
            (0..flat.len())
                .map(|i| {
                    let fly_box = round_box(
                        flat[i].x - 0.5 * (fl_x - 0.06),
                        zt[i],
                        0.5 * (fl_x + 0.06),
                        fl_low,
                        w_top,
                        fl_r,
                    );
                    if in_front[i] && flat[i].x > 0.0 && zt[i] < w_low - 0.003 {
                        -fly_box
                    } else {
                        -1.0
                    }
                })
                .collect(),
            0.0,
        )],
    );
    let crotch_m = k("/shorts/crotch");
    let cuff_top_m = k("/cuff/top");
    // a seam where `dist` is set on the cloth's texels (1.0 elsewhere)
    let seam = |atlas: &mut Atlas, dist: Vec<f64>, width: f64, strength: f64| {
        let mut full = vec![1.0; rows * cols];
        let mut kk = 0;
        for i in 0..rows * cols {
            if ok[i] {
                full[i] = dist[kk];
                kk += 1;
            }
        }
        atlas.seam(&full, width, strength, lin_seam);
    };
    let below = |i: usize| zt[i] < w_low;
    let n = flat.len();
    seam(
        &mut atlas,
        (0..n)
            .map(|i| {
                if below(i) && zt[i] > crotch_m && in_front[i] {
                    flat[i].x
                } else {
                    1.0
                }
            })
            .collect(),
        sw_seam,
        0.7,
    );
    seam(
        &mut atlas,
        (0..n)
            .map(|i| {
                if below(i) && zt[i] > crotch_m && !in_front[i] {
                    flat[i].x
                } else {
                    1.0
                }
            })
            .collect(),
        sw_seam,
        0.6,
    );
    seam(
        &mut atlas,
        (0..n)
            .map(|i| {
                if below(i) && zt[i] > cuff_top_m {
                    (th[i].abs() - 90.0).abs().to_radians() * rho[i]
                } else {
                    1.0
                }
            })
            .collect(),
        sw_seam,
        0.6,
    );
    seam(
        &mut atlas,
        (0..n)
            .map(|i| if below(i) { side[i] } else { 1.0 })
            .collect(),
        sw_pline,
        0.85,
    );
    let exposure = num(&c.wear, "exposure")?;
    let atlas_png = atlas.image(exposure)?;

    // ---- UVs: UV1 the atlas (band or a block), UV0 the fabric repeat
    let (tile, girth) = (k("/tile"), k("/girth"));
    let period = ((2.0 * PI * girth / tile).round_ties_even()).max(1.0);
    let torso_fabric = |q: DVec3| [(c.theta(q) / 360.0 + 0.5) * period, q.z / tile];
    let arm_period =
        ((2.0 * PI * (radii[0] + sl_ease.iter().cloned().fold(f64::MIN, f64::max)) * s / tile)
            .round_ties_even())
        .max(1.0);
    let arm_fabric = |q: DVec3| {
        let dd = left(to_d(q));
        let (a, b) = (line[0], line[1]);
        let ax = (b - a).normalize();
        let r = dd - a - ax * (dd - a).dot(ax);
        let up = (DVec3::Z - ax * ax.z).normalize();
        let side = ax.cross(up);
        let t = r.dot(side).atan2(r.dot(up)).to_degrees();
        [(t / 360.0 + 0.5) * arm_period, (dd - a).dot(ax) * s / tile]
    };

    // ---- skin weights
    let body_names = c.body.names.clone();
    let arm_names = c.arm.names.clone();
    let hip_z = to_m(shape.pose.leg[0].0).z;
    let col_of = |names: &[String], n: &str| names.iter().position(|x| x == n);
    let shorts_weights = |vm: &[DVec3], legs: bool| -> (Vec<String>, Vec<Vec<f64>>) {
        let mut names = body_names.clone();
        names.push("tee_seat".to_string());
        let mut table: Vec<Vec<f64>> = c
            .body
            .carry(vm)
            .into_iter()
            .map(|mut r| {
                r.push(0.0);
                r
            })
            .collect();
        let (above, below, most) = (
            k("/shorts/ride/0"),
            k("/shorts/ride/1"),
            k("/shorts/ride/2"),
        );
        let last = names.len() - 1;
        for (r, p) in table.iter_mut().zip(vm) {
            let share = ss(hip_z + above - p.z, 0.0, above + below) * most;
            r.iter_mut().for_each(|x| *x *= 1.0 - share);
            r[last] = share;
        }
        if !legs {
            return (names, table);
        }
        let (top, low, mix0) = (
            k("/shorts/legs/0"),
            k("/shorts/legs/1"),
            k("/shorts/legs/2"),
        );
        let (mid, m0, m1) = (
            k("/shorts/legs_mid/0"),
            k("/shorts/legs_mid/1"),
            k("/shorts/legs_mid/2"),
        );
        let (ax, o0, o1, keep) = (
            k("/shorts/legs_outer/0"),
            k("/shorts/legs_outer/1"),
            k("/shorts/legs_outer/2"),
            k("/shorts/legs_outer/3"),
        );
        let split = k("/shorts/legs_split");
        let (fl, fr) = (
            col_of(&names, "foot_l").unwrap_or(0),
            col_of(&names, "foot_r").unwrap_or(0),
        );
        for (r, p) in table.iter_mut().zip(vm) {
            let mut mix = mid + (mix0 - mid) * ss(p.x.abs(), m0, m1);
            mix *= 1.0 - (1.0 - keep) * ss(p.x.abs() - ax, o0, o1);
            let rr = ss(top - p.z, 0.0, top - low);
            let left_share = 1.0 - ss(p.x, -split, split);
            r.iter_mut().for_each(|x| *x *= 1.0 - rr);
            r[fl] += rr * mix * left_share;
            r[fr] += rr * mix * (1.0 - left_share);
            r[last] += rr * (1.0 - mix);
        }
        (names, table)
    };
    let first_dir = first;
    let sleeve_weights = |vm: &[DVec3]| -> (Vec<String>, Vec<Vec<f64>>) {
        let mut table = c.arm.carry(vm);
        let (f0, f1) = (k("/sleeve/follow/0"), k("/sleeve/follow/1"));
        let limb: Vec<bool> = arm_names
            .iter()
            .map(|n| matches!(n.split('_').next(), Some("upper" | "fore" | "hand")))
            .collect();
        let (ul, ur) = (
            col_of(&arm_names, "upper_l").unwrap_or(0),
            col_of(&arm_names, "upper_r").unwrap_or(0),
        );
        for (r, p) in table.iter_mut().zip(vm) {
            let along = (left(to_d(*p)) - line[0]).dot(first_dir) * s;
            let share = ss(along, f0, f1);
            let mut moved = 0.0;
            for (j, x) in r.iter_mut().enumerate() {
                if !limb[j] {
                    let mv = *x * share;
                    *x -= mv;
                    moved += mv;
                }
            }
            r[if p.x < 0.0 { ul } else { ur }] += moved;
        }
        (arm_names.clone(), table)
    };
    let strap_weights = |vm: &[DVec3]| -> (Vec<String>, Vec<Vec<f64>>) {
        let mut names = body_names.clone();
        for n in &arm_names {
            if !names.contains(n) {
                names.push(n.clone());
            }
        }
        let bt = c.body.carry(vm);
        let at = c.arm.carry(vm);
        let (az0, az1) = (k("/strap/arm_z/0"), k("/strap/arm_z/1"));
        let table = (0..vm.len())
            .map(|i| {
                let pd = to_d(vm[i]);
                let w = ss(body(pd) - arms(pd), -st_ride / s, st_ride / s) * ss(vm[i].z, az0, az1);
                let mut row = vec![0.0; names.len()];
                for (j, n) in body_names.iter().enumerate() {
                    row[col_of(&names, n).unwrap_or(0)] += bt[i][j] * (1.0 - w);
                }
                for (j, n) in arm_names.iter().enumerate() {
                    row[col_of(&names, n).unwrap_or(0)] += at[i][j] * w;
                }
                row
            })
            .collect();
        (names, table)
    };
    let smoothed = |(names, mut table): (Vec<String>, Vec<Vec<f64>>),
                    vm: &[DVec3],
                    faces: &[[u32; 4]],
                    spec: &str|
     -> R<(Vec<String>, Vec<Vec<f64>>)> {
        let what = format!("wear.overalls{}", spec.replace('/', "."));
        let sp = kn(spec, 5, &what)?;
        let passes = crate::fit::size(sp[0], &what)?;
        let kmix: Vec<f64> = vm
            .iter()
            .map(|p| ss(p.z, sp[1], sp[2]) * ss(p.x.abs(), sp[3], sp[4]))
            .collect();
        smooth_rows(&mut table, faces, passes, &kmix);
        Ok((names, table))
    };

    // ---- the pieces
    let tint_of = |mat: &str| {
        kn(
            &format!("/tint/{mat}"),
            3,
            &format!("wear.overalls.tint.{mat}"),
        )
    };
    let mut pieces = vec![];
    for (i, name) in names.iter().enumerate() {
        let (v, q) = &meshes[i];
        let vm: Vec<DVec3> = v.iter().map(|&p| to_m(p)).collect();
        let is_arm = arm_pieces.contains(name);
        let mat_name = if matches!(*name, "tee" | "collar" | "sleeves" | "hems" | "underarm") {
            "tee"
        } else {
            "denim"
        };
        let mat = usize::from(mat_name == "tee");
        let uv: Vec<[f64; 2]> = if *name == "cuffs" {
            vec![atlas.block(0); vm.len()]
        } else if mat_name == "tee" {
            vec![atlas.block(1); vm.len()]
        } else {
            vm.iter()
                .map(|&p| atlas.band_uv(c.theta(p), p.z - lift_c))
                .collect()
        };
        let faces: Vec<Vec<usize>> = q
            .iter()
            .map(|q| q.iter().map(|&i| i as usize).collect())
            .collect();
        let (names_s, table) = match *name {
            "sleeves" | "hems" => sleeve_weights(&vm),
            "shorts" | "cuffs" | "back_pockets" => shorts_weights(&vm, true),
            "lining" => shorts_weights(&vm, false),
            "straps" => smoothed(strap_weights(&vm), &vm, q, "/strap/smooth")?,
            "bib" => smoothed(
                (body_names.clone(), c.body.carry(&vm)),
                &vm,
                q,
                "/side/smooth",
            )?,
            _ if is_arm => (arm_names.clone(), c.arm.carry(&vm)),
            _ => (body_names.clone(), c.body.carry(&vm)),
        };
        let mut sh = shade[i].clone();
        if *name == "lining" {
            sh = vec![k("/shorts/lining_shade"); vm.len()];
        } else if *name == "gusset" {
            sh = vec![gu_shade; vm.len()];
        }
        let tint = tint_of(mat_name)?;
        let colour: Vec<[f64; 3]> = sh
            .iter()
            .map(|s| [0, 1, 2].map(|j| byte_colour(tint[j] + (1.0 - tint[j]) * s)))
            .collect();
        let fabric: Vec<[f64; 2]> = vm
            .iter()
            .map(|&p| {
                if is_arm {
                    arm_fabric(p)
                } else {
                    torso_fabric(p)
                }
            })
            .collect();
        let mut pc = Piece::new(
            name,
            vm.iter().map(|&p| r32(p)).collect(),
            faces,
            "root",
            mat,
        );
        pc.uv = Some(uv);
        pc.fabric = Some((fabric, if is_arm { arm_period } else { period }));
        pc.skin = Skin::Blend(names_s, table);
        pc.colour = Some(colour);
        c.morph(&mut pc, is_arm);
        pieces.push(pc);
    }
    // glossy domes on the strap tabs
    let (b_r, b_h, b_seg) = (
        k("/button/r"),
        k("/button/h"),
        crate::fit::size(k("/button/segments"), "wear.overalls.button.segments")?,
    );
    for line in &straps {
        let at = line.iter().fold(line[0], |b, &p| {
            if (p.z - bz).abs() < (b.z - bz).abs() {
                p
            } else {
                b
            }
        });
        let n = c.field_normals(body_f, &[at])[0];
        let at = at + n * (k("/bib_gap") + st_lift);
        let (bv, bf) = dome(at, n, b_r, b_h, b_seg);
        let mut pc = Piece::new(
            "button",
            bv.iter().map(|&p| r32(p)).collect(),
            bf,
            "root",
            2,
        )
        .recalc();
        pc.uv = Some(vec![[0.5, 0.5]; bv.len()]);
        pc.fabric = Some((vec![[0.0, 0.0]; bv.len()], 1.0));
        let table = c.body.carry(&bv);
        pc.skin = Skin::Blend(body_names.clone(), table);
        pc.colour = Some(vec![[1.0; 3]; bv.len()]);
        c.morph(&mut pc, false);
        pieces.push(pc);
    }
    if let Some(path) = miss.take() {
        return Err(format!("tops.json: wear.overalls has no '{path}'"));
    }

    // ---- the fabric's normal maps: denim twill and the tee's jersey
    let px = crate::fit::size(num(&m["twill"], "px")?, "twill")?;
    crate::tex::pixels(px, px, "wear.overalls.twill.px")?;
    let (lines, floats) = (k("/twill/lines"), k("/twill/floats"));
    let (tw_noise, tw_strength) = (k("/twill/noise"), k("/twill/strength"));
    let noise = crate::fit::need(nums(p, "twill_noise")?, px * px, "twill_noise")?; // one per texel
    let height: Vec<f64> = (0..px * px)
        .map(|i| {
            let (u, v) = (
                ((i % px) as f64 + 0.5) / px as f64,
                ((i / px) as f64 + 0.5) / px as f64,
            );
            let phase = (u + v) * lines;
            let rib = 0.5 - (fmod(phase, 1.0) - 0.5).abs();
            let h = ss(rib, 0.04, 0.3);
            let along = (u - v) * lines * floats;
            h * (0.75 + 0.25 * (2.0 * PI * along).cos()) + tw_noise * noise[i]
        })
        .collect();
    let knit = &p["knit"];
    let kpx = crate::fit::size(num(knit, "px")?, "px")?;
    let gh = num(knit, "grain_height")? * 0.35;
    crate::tex::pixels(kpx, kpx, "knit.px")?;
    let grain: Vec<f64> = crate::fit::need(nums(knit, "grain")?, kpx * kpx, "knit.grain")? // one per texel
        .iter()
        .map(|g| g * gh)
        .collect();
    let images: Images = vec![
        ("atlas", atlas_png),
        ("twill", normal_image(px, px, &height, tw_strength)?),
        ("knit", normal_image(kpx, kpx, &grain, 1.0)?),
    ];
    let _ = hex_button;
    Ok((pieces, images))
}
