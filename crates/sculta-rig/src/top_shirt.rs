//! Striped shirt: the tee's cut (neckline, hem, short sleeves) in two-colour stripes, ribbed neck and cuffs. The torso is the
//! armless body's level surface `offset` out (looser at the hips and shoulders), cut under the neckline and over the hem;
//! the sleeves are the arms' level surface cut across the upper arm; both thinned along their edges, collapsed to a
//! triangle budget and folded under the skin.
use crate::cloth::{resample_loop, rim_tube, Poly};
use crate::fit::{num, R};
use crate::mesh::Piece;
use crate::sdf::{armless_field, Field};
use crate::tex::{hex_linear, save_image, smoothstep};
use crate::tops::{r32, Ctx, Images};
use glam::DVec3;
use serde_json::Value;

type Tube = (Vec<DVec3>, Vec<Vec<usize>>);

fn round32(o: &mut Poly) {
    for p in o.v.iter_mut() {
        *p = r32(*p);
    }
}

/// Positive on the shoulder's side of the sleeve hem (design cut across the upper arm), for points of either arm.
fn sleeve_side(c: &Ctx, p: &[DVec3]) -> Vec<f64> {
    let a = &c.shape.pose.arm;
    let (shoulder, elbow, wrist) = (a[0].0, a[1].0, a[2].0);
    let (up, down) = (shoulder - elbow, wrist - elbow);
    let n = down / down.length() - up / up.length();
    let n = n / n.length();
    p.iter()
        .map(|&p| {
            let mut q = c.to_design(p);
            q.x = -q.x.abs();
            c.sleeve_hem - (q - elbow).dot(n)
        })
        .collect()
}

pub fn build(c: &Ctx, p: &Value) -> R<(Vec<Piece>, Images)> {
    let w = &c.wear;
    let (s, off) = (c.scale, num(p, "offset")?);
    let (edge, rib_sp, tuck) = (
        num(w, "edge_spacing")?,
        num(w, "rib_spacing")?,
        num(w, "hem_tuck")?,
    );
    let stripe = num(p, "stripe")?;
    let budget = |k: &str| num(&w["budget"], k).map(|b| b as usize);

    // ---------------------------------------------------------------- torso
    let loose = c.ease(&w["ease"], 1.0, false);
    let armless: &Field = &|q| armless_field(&c.shape, q);
    let level: &Field = &|q| {
        let (a, e) = (armless(q), loose(&c.models(q)));
        a.iter().zip(&e).map(|(a, e)| a - (off + e) / s).collect()
    };
    let mut obj = c.level_object(
        level,
        (c.lift + c.hem - 0.04, c.lift + c.neck_side + 0.04),
        None,
        None,
    );
    let (nk, bo) = (c.neckline(&obj.v), c.body_only(&obj.v));
    let region: Vec<f64> = obj
        .v
        .iter()
        .enumerate()
        .map(|(i, p)| (nk[i] - p.z).min(c.seat(*p) - c.hem).min(bo[i]))
        .collect();
    obj = obj.clip(&region);
    round32(&mut obj);
    obj.drop_islands(0.03);
    obj.thin_edges(edge);
    obj.decimate_to(budget("torso")?);
    let neck = |pts: &[DVec3]| {
        pts.iter().map(|p| c.seat(*p)).sum::<f64>() / pts.len() as f64 > c.hem + 0.1
    };
    let ribs = c.ribs_along(
        &obj,
        armless,
        num(p, "neck_rib")?,
        num(p, "neck_flatten")?,
        rib_sp,
        &neck,
    );
    let depth = |q: &[DVec3]| -> Vec<f64> {
        let f = armless(&c.designs(q));
        f.iter().map(|f| s * f + tuck).collect()
    };
    let (sharp, shell) = obj.fold_hem(&depth);
    round32(&mut obj);
    let uv =
        |v: &[DVec3]| -> Vec<[f64; 2]> { v.iter().map(|p| [0.5, p.z / (2.0 * stripe)]).collect() };
    let mut pieces = vec![];
    let mut torso = c.skinned("torso", obj.v.clone(), obj.f.clone(), false, 0);
    torso.uv = Some(uv(&obj.v));
    torso.sharp = sharp;
    torso.shell = shell;
    pieces.push(torso);

    // ---------------------------------------------------------------- sleeves
    let (seam, cuff) = (num(w, "sleeve_seam")?, c.sleeve_cuff);
    let eased = c.ease(&w["ease"], 1.0, true);
    let arms: &Field = &|q| c.arms_field(&c.shape, q);
    let level: &Field = &|q| {
        let (a, e) = (arms(q), eased(&c.models(q)));
        a.iter().zip(&e).map(|(a, e)| a - (off + e) / s).collect()
    };
    let mut sl = c.level_object(level, (-1.0, 3.0), Some(c.arm_bounds), None);
    let rows = c.arm.carry(&sl.v);
    let trunk = c.arm.share(&rows, &["body", "head", "foot_l", "foot_r"]);
    let hand = c.arm.share(&rows, &["hand_l", "hand_r"]);
    let side = sleeve_side(c, &sl.v);
    let vals: Vec<f64> = (0..sl.v.len())
        .map(|i| (seam - trunk[i]).min(cuff - hand[i]).min(side[i]))
        .collect();
    sl = sl.clip(&vals);
    round32(&mut sl);
    sl.drop_islands(0.03);
    sl.thin_edges(edge);
    sl.decimate_to(budget("sleeves")?);
    let rib = num(p, "cuff_rib")?;
    let mut cuffs: Vec<Tube> = vec![];
    let loops = sl.boundary_loops();
    for (sd, sign) in [(0usize, -1.0f64), (1, 1.0)] {
        let mine: Vec<&Vec<usize>> = loops
            .iter()
            .filter(|lp| {
                let m = lp.iter().map(|&i| sl.v[i].x).sum::<f64>() / lp.len() as f64;
                m.signum() == sign && m != 0.0
            })
            .collect();
        let far = mine
            .iter()
            .copied()
            .fold(None::<(f64, &Vec<usize>)>, |best, lp| {
                let m = lp.iter().map(|&i| sl.v[i]).sum::<DVec3>() / lp.len() as f64;
                let d = (m - c.shoulders[sd]).length();
                if best.is_none_or(|(b, _)| d > b) {
                    Some((d, lp))
                } else {
                    best
                }
            });
        if let Some((_, lp)) = far {
            let pts: Vec<DVec3> = lp.iter().map(|&i| sl.v[i]).collect();
            let pts = resample_loop(&pts, rib_sp, 4);
            let n = c.field_normals(arms, &pts);
            cuffs.push(rim_tube(
                &pts,
                &n,
                rib,
                6,
                num(p, "cuff_flatten")?,
                0.35,
                true,
            ));
        }
    }
    let depth = |q: &[DVec3]| -> Vec<f64> {
        let f = arms(&c.designs(q));
        f.iter().map(|f| s * f + tuck).collect()
    };
    let (sharp, shell) = sl.fold_hem(&depth);
    round32(&mut sl);
    let mut sleeves = c.skinned("sleeves", sl.v.clone(), sl.f.clone(), true, 0);
    sleeves.uv = Some(uv(&sl.v));
    sleeves.sharp = sharp;
    sleeves.shell = shell;
    pieces.push(sleeves);

    // ---------------------------------------------------------------- ribs (plain orange)
    let orange = crate::fit::need(crate::fit::nums(p, "orange_uv")?, 2, "orange_uv")?;
    for (arms_kind, name, tubes) in [(false, "neck_rib", ribs), (true, "cuff_rib", cuffs)] {
        for (v, f) in tubes {
            let v: Vec<DVec3> = v.into_iter().map(r32).collect();
            let mut t = c.skinned(name, v.clone(), f, arms_kind, 0).recalc();
            t.uv = Some(vec![[orange[0], orange[1]]; v.len()]);
            pieces.push(t);
        }
    }

    // ---------------------------------------------------------------- the stripe texture: two colours, 2 px wide
    let names = &p["colours"];
    let col = |i: usize| -> R<[f64; 3]> {
        let n = names[i].as_str().ok_or("striped shirt: two colours")?;
        hex_linear(w["colours"][n].as_str().unwrap_or(n))
    };
    let (a, b) = (col(0)?, col(1)?);
    let px = crate::fit::size(num(p, "tex_px")?, "tex_px")?;
    crate::tex::pixels(2, px, "tex_px")?;
    let mut rgb = vec![];
    for j in 0..px {
        let v = (j as f64 + 0.5) / px as f64;
        let m = smoothstep((v - 0.25).abs().min((v - 1.25).abs()), 0.22, 0.28);
        let row = [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * m);
        rgb.extend([row, row]);
    }
    let png = save_image(2, px, &rgb, num(w, "exposure")?)?;
    Ok((pieces, vec![("stripe", png)]))
}
