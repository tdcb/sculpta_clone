//! Wizard (cone) hat recipe: a tall cone along a bent centre line whose tip is blended onto its own bone, a wide wavy brim,
//! puffy stars on the cone and small stars resting hidden in the tip on bones of their own. Mesh and skin tables only.
use crate::fit::{interp, linspace, num, nums, Head, R};
use crate::hats::{count, hat_piece, product, turns, Ctx};
use crate::mesh::{lathe, ring_indices, star_prism, Piece, Skin};
use crate::tex::smoothstep;
use glam::DVec3;
use serde_json::{json, Value};
use std::f64::consts::PI;

pub struct Wizard {
    pub pieces: Vec<Piece>,
    pub rig_layout: Value,
}

/// A point riding on the brim: squeezed and tipped as the brim's own points were, then moved by the brim's first ring's shift.
fn ride(head: &Head, tilt: f64, shift: DVec3, p: DVec3) -> DVec3 {
    head.squeeze_tilt(p, tilt) + shift
}

pub fn build(cx: &Ctx, k: &Value) -> R<Wizard> {
    let (head, tilt) = (cx.head, cx.tilt);
    let (b, r) = (head.band, head.band_r);
    let t = num(k, "t")?;
    let base = r + head.gap + num(k, "base_pad")?;
    let brim_out = r + num(k, "brim_reach")?;
    let flat = nums(k, "ctrl")?;
    if flat.len() % 3 != 0 || flat.len() < 6 {
        return Err("wizard: 'ctrl' needs at least 2 points of 3 numbers".into());
    }
    let ctrl: Vec<DVec3> = flat
        .chunks_exact(3)
        .map(|c| DVec3::new(c[0], c[1], b + c[2]))
        .collect();
    let mut s_ctrl = vec![0.0];
    for w in ctrl.windows(2) {
        s_ctrl.push(s_ctrl[s_ctrl.len() - 1] + (w[1] - w[0]).length());
    }
    let (rings, sides) = (count(k, "rings")?, turns(k, "sides")?);
    if rings < 2 {
        return Err(format!("wizard: 'rings' = {rings} needs at least 2"));
    }
    product(rings, sides, "wizard rings x sides")?;
    let s_end = s_ctrl[s_ctrl.len() - 1];
    let s_ = linspace(0.0, s_end, rings, true);
    let col = |c: usize| -> Vec<f64> { ctrl.iter().map(|p| p[c]).collect() };
    let (cx_, cy_, cz_) = (col(0), col(1), col(2));
    let mut centre: Vec<DVec3> = s_
        .iter()
        .map(|&s| {
            DVec3::new(
                interp(s, &s_ctrl, &cx_),
                interp(s, &s_ctrl, &cy_),
                interp(s, &s_ctrl, &cz_),
            )
        })
        .collect();
    let passes = count(k, "smooth_passes")?;
    product(passes, rings, "wizard smooth_passes x rings")?;
    for _ in 0..passes {
        let old = centre.clone();
        for i in 1..rings - 1 {
            centre[i] = 0.5 * old[i] + 0.25 * (old[i - 1] + old[i + 1]);
        }
    }
    let (rpow, radd) = (num(k, "radius_pow")?, num(k, "radius_add")?);
    let radius: Vec<f64> = s_
        .iter()
        .map(|&s| base * (1.0 - s / s_[rings - 1]).powf(rpow) + radd)
        .collect();
    let (mut verts, mut faces, mut frames) = (vec![], vec![], vec![]);
    let mut ex_prev = DVec3::X;
    for i in 0..rings {
        let tang = (centre[(i + 1).min(rings - 1)] - centre[i.saturating_sub(1)]).normalize();
        let ex = (ex_prev - tang * ex_prev.dot(tang)).normalize();
        let ey = tang.cross(ex);
        frames.push((ex, ey));
        for kk in 0..sides {
            let a = 2.0 * PI * kk as f64 / sides as f64;
            verts.push(centre[i] + radius[i] * (a.sin() * ex - a.cos() * ey));
        }
        ex_prev = ex;
    }
    let apex = verts.len();
    let tip = centre[rings - 1] - centre[rings - 2];
    verts.push(centre[rings - 1] + tip / tip.length() * num(k, "apex")?);
    for i in 0..rings - 1 {
        for kk in 0..sides {
            let k2 = (kk + 1) % sides;
            faces.push(vec![
                i * sides + kk,
                i * sides + k2,
                (i + 1) * sides + k2,
                (i + 1) * sides + kk,
            ]);
        }
    }
    let last = (rings - 1) * sides;
    faces.extend((0..sides).map(|kk| vec![last + kk, last + (kk + 1) % sides, apex]));
    let cone = verts;
    // the brim: from the cone's foot out to a wavy edge, back underneath to the head, and a short skirt inside
    let (bsteps, drop, bpow) = (
        count(k, "brim_steps")?,
        num(k, "brim_drop")?,
        num(k, "brim_pow")?,
    );
    let mut prof: Vec<(f64, f64)> = vec![];
    for x in linspace(base, brim_out, bsteps, true) {
        let q = (x - base) / (brim_out - base);
        prof.push((x, b + t / 2.0 - drop * q.powf(bpow)));
    }
    for a in linspace(0.0, PI, count(k, "edge_steps")?, true)
        .into_iter()
        .skip(1)
    {
        prof.push((brim_out + t / 2.0 * a.sin(), b - drop + t / 2.0 * a.cos()));
    }
    for x in linspace(brim_out, r + head.gap, bsteps, true)
        .into_iter()
        .skip(1)
    {
        let q = (x - base) / (brim_out - base);
        prof.push((x, b - t / 2.0 - drop * q.max(0.0).powf(bpow)));
    }
    let first = prof.len();
    for z in linspace(
        b - t / 2.0,
        b + num(k, "skirt_top")?,
        count(k, "skirt_steps")?,
        true,
    )
    .into_iter()
    .skip(1)
    {
        prof.push((head.radius(z) + head.gap, z));
    }
    // the first and last rings are read below as `segments` vertices each, so neither may be missing or collapse to a pole
    if [prof.first(), prof.last()]
        .iter()
        .any(|p| p.is_none_or(|p| p.0 <= 1e-9))
    {
        return Err(
            "wizard: the brim's first or last ring is empty or a point (check brim_steps, skirt_steps, base_pad)"
                .into(),
        );
    }
    let wv = crate::fit::need(nums(k, "wave")?, 3, "wave")?;
    let wv2 = wv.clone();
    let wave = move |angles: &[f64], rr: f64, h: f64| {
        let q = ((rr - base) / (brim_out - base)).clamp(0.0, 1.0);
        (
            vec![rr; angles.len()],
            angles
                .iter()
                .map(|a| h + wv2[0] * q * q * (wv2[1] * a + wv2[2]).sin())
                .collect(),
        )
    };
    let segments = turns(k, "segments")?;
    product(prof.len(), segments, "wizard brim rows x segments")?;
    let (mut bv, bf) = lathe(&prof, segments, Some(&wave));
    // the brim's droop and wave are taken back in front, over the glasses' rims
    let (lift, fpow) = (num(k, "front_lift")?, num(k, "front_pow")?);
    for v in bv.iter_mut() {
        let radial = v.x.hypot(v.y);
        let out = ((radial - base) / (brim_out - base)).clamp(0.0, 1.0);
        let front = (-v.y / radial.max(1e-9)).clamp(0.0, 1.0).powf(fpow);
        v.z += (drop * out.powf(bpow) + wv[0] * out * out) * lift * front;
    }
    let inner = ring_indices(&prof, segments, first);
    let brim = hat_piece(head, "brim", &bv, bf, &inner, tilt, head.gap);
    // cone and stars ride on the brim: mapped like it (its first ring's centre before and after)
    let ring0 = bv[..segments].iter().sum::<DVec3>() / segments as f64;
    let placed_centre = brim.verts[..segments].iter().sum::<DVec3>() / segments as f64;
    let shift = placed_centre - head.squeeze_tilt(ring0, tilt);
    let ride = |p: DVec3| ride(head, tilt, shift, p);
    let placed: Vec<DVec3> = cone.iter().map(|&p| ride(p)).collect();
    let blend = crate::fit::need(nums(k, "tip_blend")?, 2, "tip_blend")?;
    let mut table: Vec<Vec<f64>> = vec![];
    for &s in &s_ {
        let share = smoothstep(s, blend[0], blend[1]);
        table.extend(std::iter::repeat_n(vec![1.0 - share, share], sides));
    }
    table.push(vec![0.0, 1.0]);
    let mut cone_piece = Piece::new("cone", placed, faces, "hat", 0).recalc();
    cone_piece.skin = Skin::Blend(vec!["hat".into(), "hat_tip".into()], table);
    // a lining across the opening, inside the head while worn
    // the last `segments` vertices: poles earlier in the profile are one vertex, not a ring
    let top: Vec<DVec3> = brim.verts[brim.verts.len() - segments..].to_vec();
    let lining_drop = num(k, "lining_drop")?;
    let under: Vec<DVec3> = top
        .iter()
        .map(|p| *p - DVec3::new(0.0, 0.0, lining_drop))
        .collect();
    let mean = |v: &[DVec3]| v.iter().sum::<DVec3>() / v.len() as f64;
    let mut lining_v = top.clone();
    lining_v.push(mean(&top));
    lining_v.extend(under.iter().copied());
    lining_v.push(mean(&under));
    let n1 = segments + 1;
    let mut lining_f: Vec<Vec<usize>> = (0..segments)
        .map(|j| vec![j, (j + 1) % segments, segments])
        .collect();
    lining_f.extend((0..segments).map(|j| vec![n1 + (j + 1) % segments, n1 + j, n1 + segments]));
    let lining = Piece::new("lining", lining_v, lining_f, "hat", 0);
    let mut pieces = vec![cone_piece, brim, lining];
    // the hat's pattern: puffy stars on the cone
    let (fracs, angles) = (nums(k, "star_fracs")?, nums(k, "star_angles")?);
    if fracs.len() != angles.len() {
        return Err("wizard: 'star_fracs' and 'star_angles' differ in length".into());
    }
    let (ssize, sthick, sbase) = (
        num(k, "star_size")?,
        num(k, "star_thick")?,
        num(k, "star_base")?,
    );
    for (frac, deg) in fracs.iter().zip(&angles) {
        let i = (frac / s_[rings - 1] * (rings - 1) as f64) as usize;
        if frac.is_nan() || *frac < 0.0 || i >= rings - 1 {
            // a star on the last ring has no next ring to point its prism along
            return Err(format!(
                "wizard: star_fracs entry {frac} is before the foot or at or past the tip"
            ));
        }
        let a = deg.to_radians();
        let (ex, ey) = frames[i];
        let n = a.sin() * ex - a.cos() * ey;
        let p0 = centre[i] + radius[i] * n;
        let (sv, sf) = star_prism(
            p0,
            n,
            centre[i + 1] - centre[i],
            ssize,
            sthick,
            5,
            0.45,
            sbase,
        );
        let sv: Vec<DVec3> = sv.iter().map(|&p| ride(p)).collect();
        pieces.push(Piece::new("star", sv, sf, "hat", 1).recalc());
    }
    // sparkles rest hidden inside the tip, each on a bone of its own
    let sp = k.get("spark").ok_or("wizard: no 'spark' table")?;
    let rest = s_[rings - 1] - num(sp, "rest_in")?;
    let ki = s_.partition_point(|&s| s < rest);
    let at = ride(
        *centre
            .get(ki)
            .ok_or("wizard: spark.rest_in puts the sparkles past the tip")?,
    );
    let pivot = ride(DVec3::from_array([0, 1, 2].map(|axis| {
        let coords: Vec<_> = centre.iter().map(|p| p[axis]).collect();
        interp(blend[0], &s_, &coords)
    })));
    let mut bones = vec![json!({"name": "hat_tip", "parent": "hat", "model": pivot.to_array()})];
    let (sparks, points) = (count(sp, "n")?, count(sp, "points")?);
    if points < 3 {
        return Err(format!(
            "wizard: spark 'points' = {points} needs at least 3"
        ));
    }
    product(sparks, points, "wizard spark n x points")?;
    for i in 0..sparks {
        let name = format!("hat_spark_{i}");
        bones.push(json!({"name": name, "parent": "hat_tip", "model": at.to_array()}));
        let size = num(sp, "size")?;
        let (sv, sf) = star_prism(
            at,
            DVec3::new(0.0, -1.0, 0.0),
            DVec3::Z,
            size,
            size * num(sp, "thick_share")?,
            points,
            num(sp, "inner")?,
            sbase,
        );
        pieces.push(Piece::new("spark", sv, sf, &name, 2).recalc());
    }
    let local = |p: DVec3| {
        let d = p - pivot;
        [d.x, d.z, -d.y]
    };
    let rig_layout = json!({
        "bones": bones,
        "swirl": {"rest": local(at), "brim": local(placed_centre), "apex": local(ride(centre[rings - 1])), "radius": base}
    });
    Ok(Wizard { pieces, rig_layout })
}
