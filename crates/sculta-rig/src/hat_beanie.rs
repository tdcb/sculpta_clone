//! Knit beanie recipe: a folded cuff and a round crown on a lathe of knit columns, pulled down over the head and conformed to
//! it by rays from the head's centre, a pom-pom of yarn loops; knit shade and twist textures.
use crate::fit::{interp, linspace, num, Head, R};
use crate::hats::{count, pairs, product, Ctx};
use crate::mesh::{lathe, ring_indices, Piece};
use crate::tex::{fmod, hex_linear, normal_image, save_image};
use glam::DVec3;
use serde_json::Value;
use std::f64::consts::PI;

pub struct Beanie {
    pub pieces: Vec<Piece>,
    pub images: Vec<(&'static str, Vec<u8>)>,
}

/// Height 0..1 of chunky stockinette: `x` across a column in column widths (0 at its middle), `y` up it, a stitch `a` tall.
fn braid(x: f64, y: f64, a: f64, k: &Value) -> R<f64> {
    let t = num(k, "lean")?.to_radians();
    let (loop_at, loop_len, loop_wide) = (
        num(k, "loop_at")?,
        num(k, "loop_len")?,
        num(k, "loop_wide")?,
    );
    let phase = fmod(y / a, 1.0) * a;
    let mut h = 0.0f64;
    for side in [-1.0, 1.0] {
        let d = [side * t.sin(), t.cos()];
        let n = [d[1], -d[0]];
        for shift in [-1.0, 0.0, 1.0] {
            let (px, py) = (x - side * loop_at, phase - a * (0.5 + shift));
            let (along, across) = (px * d[0] + py * d[1], px * n[0] + py * n[1]);
            let q = (along / loop_len).powi(2) + (across / loop_wide).powi(2);
            h = h.max((1.0 - q).clamp(0.0, 1.0).sqrt());
        }
    }
    let edge = ((0.5 - x.abs()) / num(k, "groove_w")?).clamp(0.0, 1.0);
    h = h * edge * edge * (3.0 - 2.0 * edge);
    let tube = (1.0 - (2.0 * x).powi(2)).clamp(0.0, 1.0).sqrt();
    let share = num(k, "loop_share")?;
    Ok(tube * (1.0 - share + share * h))
}

/// Fine twist of the yarn across each loop (0..1).
fn ply(x: f64, y: f64, a: f64, k: &Value) -> R<f64> {
    let t = num(k, "lean")?.to_radians();
    let phase = fmod(y / a, 1.0) * a;
    let side = if x < 0.0 { -1.0 } else { 1.0 };
    let along = (x - side * num(k, "loop_at")?) * side * t.sin() + (phase - a / 2.0) * t.cos();
    Ok(0.5 + 0.5 * (2.0 * PI * along / num(k, "ply")?).sin())
}

/// Area-weighted vertex normals (sum of unnormalised face cross products), normalised.
fn area_normals(verts: &[DVec3], faces: &[Vec<usize>]) -> Vec<DVec3> {
    let mut n = vec![DVec3::ZERO; verts.len()];
    for f in faces {
        let c = (verts[f[1]] - verts[f[0]]).cross(verts[f[2]] - verts[f[0]]);
        for &i in f {
            n[i] += c;
        }
    }
    n.into_iter().map(|v| v / v.length().max(1e-12)).collect()
}

/// The rows of the outside scaled sideways about the head's vertical axis so the front view's outline meets a reference
/// silhouette at each height, smoothed over `silhouette_smooth`; no point comes closer to the head than the gap.
fn fit_silhouette(
    verts: &mut [DVec3],
    outer_n: usize,
    first: usize,
    segments: usize,
    head: &Head,
    k: &Value,
    gap: f64,
) -> R<()> {
    let sil = &k["silhouette"];
    let pts = sil["silhouette"]
        .as_array()
        .ok_or("beanie: silhouette without points")?;
    let (mut zs, mut ws): (Vec<f64>, Vec<f64>) = pts
        .iter()
        .rev()
        .map(|p| {
            Ok((
                p[0].as_f64().ok_or("bad silhouette")?,
                p[1].as_f64().ok_or("bad silhouette")?,
            ))
        })
        .collect::<R<Vec<_>>>()?
        .into_iter()
        .unzip();
    let shift = head.eye_z - num(sil, "eyes_z")?;
    let (fade, smooth, knit_depth) = (
        num(k, "silhouette_fade")?,
        num(k, "silhouette_smooth")?,
        num(k, "knit_depth")?,
    );
    zs.iter_mut().for_each(|z| *z += shift);
    ws.iter_mut().for_each(|w| *w -= knit_depth);
    let rows = first - 1;
    let pivot = head.pivot;
    let z_of: Vec<f64> = (0..rows)
        .map(|i| {
            let ring = &verts[1 + i * segments..1 + (i + 1) * segments];
            let j = ring.iter().enumerate().fold(0, |b, (j, v)| {
                if (v.x - pivot.x).abs() > (ring[b].x - pivot.x).abs() {
                    j
                } else {
                    b
                }
            });
            ring[j].z
        })
        .collect();
    let half: Vec<f64> = (0..rows)
        .map(|i| {
            let ring = &verts[1 + i * segments..1 + (i + 1) * segments];
            let (lo, hi) = ring
                .iter()
                .fold((f64::MAX, f64::MIN), |(l, h), v| (l.min(v.x), h.max(v.x)));
            (hi - lo) / 2.0
        })
        .collect();
    let scale0: Vec<f64> = (0..rows)
        .map(|i| interp(z_of[i], &zs, &ws) / half[i].max(1e-3))
        .collect();
    let top = num(sil, "neck_z")? + shift - fade;
    let weight: Vec<f64> = z_of
        .iter()
        .map(|&z| ((top + fade - z) / fade).clamp(0.0, 1.0) * if z >= zs[0] { 1.0 } else { 0.0 })
        .collect();
    let mut scale = vec![1.0; rows];
    for i in 0..rows {
        let (mut support, mut acc) = (0.0, 0.0);
        for j in 0..rows {
            if weight[j] > 0.0 {
                let g = (-((z_of[i] - z_of[j]) / smooth).powi(2)).exp();
                support += g;
                acc += g * scale0[j];
            }
        }
        let s = if support > 1e-6 {
            acc / support.max(1e-9)
        } else {
            1.0
        };
        scale[i] = 1.0 + (s - 1.0) * ((top - z_of[i]) / fade + 1.0).clamp(0.0, 1.0);
    }
    for i in 0..rows {
        for v in &mut verts[1 + i * segments..1 + (i + 1) * segments] {
            v.x = pivot.x + (v.x - pivot.x) * scale[i];
        }
    }
    for v in verts[1..outer_n].iter_mut() {
        let d = *v - pivot;
        let length = d.length();
        let hit = head.fit.ray_cast(pivot, d / length, 2.0).unwrap_or(0.0);
        let least = hit + gap + head.skin;
        if length < least {
            *v = pivot + d / length * least;
        }
    }
    Ok(())
}

fn nan_mean(vals: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = vals
        .filter(|v| v.is_finite())
        .fold((0.0, 0), |(s, n), v| (s + v, n + 1));
    if n == 0 {
        f64::NAN
    } else {
        s / n as f64
    }
}

pub fn build(cx: &Ctx, k: &Value) -> R<Beanie> {
    let (head, fit, tilt, gap, colour, exposure, rng) = (
        cx.head,
        cx.fit,
        cx.tilt,
        cx.gap,
        cx.colour,
        cx.exposure,
        cx.rng,
    );
    let b = head.band;
    let root = head.radius(b) + gap;
    let cuff_t = num(k, "cuff_t")?;
    let (cuff_h, cuff_r) = (num(k, "cuff_h")?, root + cuff_t);
    let top = b + num(k, "height")?;
    let mut outer: Vec<(f64, f64)> = vec![(0.0, top)];
    let outline = pairs(k, "outline")?;
    outer.extend(
        outline
            .get(1..)
            .ok_or("beanie: 'outline' needs at least 1 point")?
            .iter()
            .rev()
            .filter(|&&(h, _)| h > cuff_h)
            .map(|&(h, r)| (r, b + h)),
    );
    if outer.len() < 2 {
        return Err(format!("beanie: cuff_h {cuff_h} is above every outline height: raise the outline's crown points too"));
    }
    let roll = num(k, "roll")?;
    let (fold_in, cuff_bulge, hem) = (num(k, "fold_in")?, num(k, "cuff_bulge")?, num(k, "hem")?);
    outer.push((
        outer[outer.len() - 1].0 - fold_in,
        b + cuff_h + num(k, "fold_top")?,
    ));
    for a in linspace(0.0, PI / 2.0, 4, true).into_iter().skip(1) {
        outer.push((
            cuff_r - roll + roll * a.sin(),
            b + cuff_h - roll + roll * a.cos(),
        ));
    }
    let fold = outer.len() - 1;
    for t in linspace(0.0, 1.0, 7, true).into_iter().skip(1).take(5) {
        outer.push((
            cuff_r + cuff_bulge * (PI * t).sin(),
            b + cuff_h - roll - t * (cuff_h - 2.0 * roll),
        ));
    }
    outer.push((cuff_r, b + hem));
    for a in linspace(0.0, PI / 2.0, 4, true).into_iter().skip(1) {
        outer.push((cuff_r - hem + hem * a.cos(), b + hem - hem * a.sin()));
    }
    outer.push((root + num(k, "tuck_in")?, b - num(k, "tuck_drop")?));
    let (px, pz): (Vec<f64>, Vec<f64>) = outer.iter().copied().unzip();
    let mut arc = vec![0.0];
    for i in 1..outer.len() {
        arc.push(arc[i - 1] + (px[i] - px[i - 1]).hypot(pz[i] - pz[i - 1]));
    }
    let row = num(k, "row")?;
    let total = arc[arc.len() - 1];
    // a zero 'row' is infinity here, which `as usize` would turn into usize::MAX rows
    let n_rows = crate::fit::size((total / row).ceil(), "beanie profile length / row")?;
    let mut rows: Vec<f64> = (0..n_rows).map(|i| i as f64 * row).collect();
    rows.push(arc[fold]);
    rows.push(total);
    rows.sort_by(f64::total_cmp);
    rows.dedup();
    let mut prof: Vec<(f64, f64)> = rows
        .iter()
        .map(|&t| (interp(t, &arc, &px), interp(t, &arc, &pz)))
        .collect();
    prof[0] = (0.0, top);
    // the lathe turns a row with no radius into one vertex, but the code below counts a full ring for every outer row
    if prof[1..].iter().any(|p| p.0 <= 1e-9) {
        return Err(
            "beanie: an outer row has no radius (check cuff_t, outline, fold_in, roll, hem)".into(),
        );
    }
    let (aspect, columns) = (num(k, "aspect")?, count(k, "columns")?);
    let per_column = count(k, "per_column")?;
    if columns == 0 || per_column == 0 {
        return Err(format!(
            "beanie: 'columns' = {columns} and 'per_column' = {per_column} need at least 1"
        ));
    }
    let segments = product(columns, per_column, "beanie columns x per_column")?;
    if segments < 3 {
        return Err(format!(
            "beanie: columns x per_column = {segments} needs at least 3"
        ));
    }
    let crease = num(k, "crease")?;
    let knit: Vec<f64> = rows
        .iter()
        .map(|&r| {
            let a = ((rows[rows.len() - 1] - hem * 1.6 - r) / (hem * 0.8)).clamp(0.0, 1.0);
            a * ((r - arc[fold]).abs() / crease).clamp(0.0, 1.0)
        })
        .collect();
    let first = prof.len();
    prof.extend(head.inside(b - num(k, "inside_from")?, num(k, "inside_step")?, gap)?);
    product(
        prof.len(),
        segments,
        "beanie profile rows x columns x per_column",
    )?;
    let (mut verts, faces) = lathe(&prof, segments, None);
    // pulled down over the head: the edge drops toward the sides and back
    let (pull, pull_back, pull_ease) =
        (num(k, "pull")?, num(k, "pull_back")?, num(k, "pull_ease")?);
    let row_of: Vec<usize> = std::iter::once(0)
        .chain((1..first).flat_map(|i| std::iter::repeat_n(i, segments)))
        .collect();
    let outer_n = row_of.len();
    for (n, v) in verts.iter_mut().enumerate() {
        let theta = v.x.atan2(-v.y);
        let lift = if n < outer_n {
            (rows[row_of[n]] / arc[fold])
                .clamp(0.0, 1.0)
                .powf(pull_ease)
        } else {
            1.0
        };
        let c = theta.cos();
        v.z -=
            pull * if c >= 0.0 {
                1.0 - c * c
            } else {
                1.0 - (1.0 - pull_back) * c * c
            } * lift;
    }
    let thetas: Vec<f64> = verts.iter().map(|v| v.x.atan2(-v.y)).collect();
    let lathe_verts = verts.clone();
    let inner = ring_indices(&prof, segments, first);
    let mut verts = head.place(&verts, &inner, tilt, gap);
    // conform: every point of the cuff sits its thickness off the head along a ray; the crown keeps its dome where higher
    let is_cuff: Vec<bool> = (0..outer_n)
        .map(|n| rows[row_of[n]] >= arc[fold - 3] - 1e-9)
        .collect();
    let thick: Vec<f64> = (0..outer_n)
        .map(|n| (prof[row_of[n]].0 - root).max(0.004))
        .collect();
    let conform_drop = num(k, "conform_drop")?;
    let origin = DVec3::new(head.pivot.x, head.pivot.y, b - conform_drop);
    let (mut dist, mut lengths) = (vec![f64::NAN; outer_n], vec![0.0; outer_n]);
    for n in 1..outer_n {
        let d = verts[n] - origin;
        lengths[n] = d.length();
        if let Some(h) = fit.ray_cast(origin, d / lengths[n].max(1e-9), 2.0) {
            if lengths[n] > 1e-6 {
                dist[n] = h;
            }
        }
    }
    let grows = first - 1;
    let mut over: Vec<f64> = (0..grows)
        .map(|r| {
            let idx = |j: usize| 1 + r * segments + j;
            let side = |j: usize| (thetas[idx(j)].abs() - PI / 2.0).abs();
            let m = (0..segments).map(side).fold(f64::MAX, f64::min);
            nan_mean(
                (0..segments)
                    .filter(|&j| side(j) <= m + 1e-6)
                    .map(|j| lengths[idx(j)] - dist[idx(j)]),
            )
        })
        .collect();
    let good: Vec<usize> = (0..grows).filter(|&i| !over[i].is_nan()).collect();
    if !good.is_empty() && good.len() < grows {
        let (xs, ys): (Vec<f64>, Vec<f64>) = good.iter().map(|&i| (i as f64, over[i])).unzip();
        for i in 0..grows {
            if over[i].is_nan() {
                over[i] = interp(i as f64, &xs, &ys);
            }
        }
    }
    let crease_at = arc[fold - 3];
    let (tuck_rise, crown_t) = (num(k, "tuck_rise")?, num(k, "crown_t")?);
    let tuck = |i: usize| gap + cuff_t - fold_in + (crease_at - rows[1 + i]) * tuck_rise;
    for i in 0..grows {
        if rows[1 + i] < crease_at {
            over[i] = over[i].min(tuck(i));
        }
    }
    let cuff_stand = num(k, "cuff_stand")?;
    let want: Vec<f64> = (0..outer_n)
        .map(|n| {
            let ov = if n == 0 { 0.0 } else { over[row_of[n] - 1] };
            if is_cuff[n] {
                let hug = dist[n] + gap + thick[n];
                hug + cuff_stand * (lengths[n] - hug).max(0.0) * knit[row_of[n]]
            } else {
                dist[n] + ov.max(gap + head.skin + crown_t)
            }
        })
        .collect();
    let z_lathe: Vec<f64> = verts[..outer_n].iter().map(|v| v.z).collect();
    for n in 1..outer_n {
        if !dist[n].is_nan() {
            verts[n] = origin + (verts[n] - origin) / lengths[n] * want[n];
        }
    }
    let keep_fade = num(k, "keep_fade")?;
    for n in 1..outer_n {
        let keep = (1.0 - (arc[fold - 3] - rows[row_of[n]]) / keep_fade).clamp(0.0, 1.0);
        verts[n].z += (z_lathe[n] - verts[n].z) * keep;
    }
    // each column keeps going down from the pole to the hem
    for i in 1..grows {
        for j in 0..segments {
            let above = verts[1 + (i - 1) * segments + j].z;
            let v = &mut verts[1 + i * segments + j];
            v.z = v.z.min(above - 2e-4);
        }
    }
    if k.get("silhouette").is_some_and(|s| !s.is_null()) {
        fit_silhouette(&mut verts, outer_n, first, segments, head, k, gap)?;
    }
    // the knit: the outside displaced by the braid along its normals; stitches counted on the surface as it now lies
    let nrm = area_normals(&verts, &faces);
    let grid = |r: usize, j: usize| verts[1 + r * segments + j];
    let ring_w: Vec<f64> = (0..grows)
        .map(|r| {
            (0..segments)
                .map(|j| (grid(r, j) - grid(r, (j + segments - 1) % segments)).length())
                .sum::<f64>()
                / columns as f64
        })
        .collect();
    let mut down = vec![vec![0.0; segments]; grows];
    for r in 1..grows {
        for j in 0..segments {
            down[r][j] = down[r - 1][j] + (grid(r, j) - grid(r - 1, j)).length();
        }
    }
    let fold_row = rows
        .partition_point(|&r| r < arc[fold] - 1e-9)
        .checked_sub(1)
        .ok_or("beanie: the profile has no length above the fold (check height, cuff_h, fold_top, outline)")?;
    let mut cnt = vec![vec![0.0; segments]; grows];
    for r in 1..grows {
        let width = (ring_w[r - 1] + ring_w[r]) / 2.0;
        for j in 0..segments {
            cnt[r][j] = cnt[r - 1][j] + (down[r][j] - down[r - 1][j]) / (aspect * width);
        }
    }
    let stitch_at = |r: usize, j: usize| cnt[fold_row][j] - cnt[r][j];
    let u_col: Vec<f64> = (0..segments)
        .map(|j| j as f64 * columns as f64 / segments as f64)
        .collect();
    let geo_loops = num(k, "geo_loops")? != 0.0;
    let (knit_depth, mut uv) = (num(k, "knit_depth")?, vec![[0.5, 0.0]]);
    for i in 1..first {
        let w = ring_w[i - 1];
        let fade = ((w * columns as f64 / (2.0 * PI) - 0.04) / 0.08).clamp(0.0, 1.0) * knit[i];
        for j in 0..segments {
            let x = fmod(u_col[j] + 0.5, 1.0) - 0.5;
            let hgt = if geo_loops {
                braid(x, stitch_at(i - 1, j) * aspect, aspect, k)?
            } else {
                (1.0 - (2.0 * x).powi(2)).clamp(0.0, 1.0).sqrt()
            };
            let n = 1 + (i - 1) * segments + j;
            verts[n] += nrm[n] * (knit_depth * (w / 0.05).min(1.0) * fade * hgt);
            uv.push([u_col[j] + 0.5, stitch_at(i - 1, j)]);
        }
    }
    for &(r, _) in &prof[first..] {
        if r <= 1e-9 {
            uv.push([0.5, 0.0]);
        } else {
            uv.extend(u_col.iter().map(|&u| [u + 0.5, 0.0]));
        }
    }
    let mut shell = Piece::new("beanie", verts, faces, "hat", 0).recalc();
    shell.uv = Some(uv);
    // the pom-pom: a dense ball covered in curls of yarn, in rings round a knot that faces the viewer
    // the pom-pom's unit sphere mesh is the host's own icosphere (positions of its grid fill are not a closed formula): `pom_ico`
    let ico = &k["pom_ico"];
    let flat = crate::fit::nums(ico, "verts")?;
    let ico_idx = crate::fit::nums(ico, "tris")?;
    if flat.len() % 3 != 0 || ico_idx.len() % 3 != 0 {
        return Err("beanie: pom_ico arrays are not triples".into());
    }
    crate::fit::whole_indices(&ico_idx, "pom_ico.tris")?;
    let ico_v: Vec<DVec3> = flat
        .chunks_exact(3)
        .map(|c| DVec3::new(c[0], c[1], c[2]))
        .collect();
    let ico_f: Vec<[usize; 3]> = ico_idx
        .chunks_exact(3)
        .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
        .collect();
    if ico_f.iter().flatten().any(|&i| i >= ico_v.len()) {
        return Err("beanie: pom_ico triangle index out of range".into());
    }
    let kept: Vec<usize> = (0..ico_v.len()).filter(|&i| ico_v[i].z > -0.6).collect();
    let mut index = vec![usize::MAX; ico_v.len()];
    kept.iter().enumerate().for_each(|(n, &i)| index[i] = n);
    let pv: Vec<DVec3> = kept.iter().map(|&i| ico_v[i]).collect();
    let pf: Vec<Vec<usize>> = ico_f
        .iter()
        .filter(|f| f.iter().all(|&i| index[i] != usize::MAX))
        .map(|f| f.iter().map(|&i| index[i]).collect())
        .collect();
    let face = num(k, "pom_face")?.to_radians();
    let pole = DVec3::new(0.0, -face.sin(), face.cos());
    let refv = pole.cross(DVec3::X);
    let refv = refv / refv.length();
    let side = pole.cross(refv);
    let (strand, plen, swirl, jitter) = (
        num(k, "pom_strand")?,
        num(k, "pom_len")?,
        num(k, "pom_swirl")?,
        num(k, "pom_jitter")?,
    );
    let alpha: Vec<f64> = pv
        .iter()
        .map(|p| p.dot(pole).clamp(-1.0, 1.0).acos())
        .collect();
    let beta: Vec<f64> = pv.iter().map(|p| p.dot(side).atan2(p.dot(refv))).collect();
    let mut loops: Vec<f64> = alpha
        .iter()
        .map(|a| (-(a / (0.5 * strand)).powi(2)).exp())
        .collect();
    let n_rings = ((PI - plen * 0.7) / (plen * 0.75)).ceil().max(0.0) as usize;
    if rng.len() < n_rings {
        return Err(format!(
            "fit.json: rng11 has {} draws, the pom-pom needs {n_rings}",
            rng.len()
        ));
    }
    for i in 0..n_rings {
        let c = plen * 0.7 + i as f64 * plen * 0.75;
        let n = (((2.0 * PI * c.sin() / strand).round_ties_even()) as i64).max(5) as f64;
        let draw = -0.5 + rng[i];
        for (v, l) in loops.iter_mut().enumerate() {
            let turn = (beta[v] + swirl * (alpha[v] - c)) * n / (2.0 * PI)
                + 0.5 * (i % 2) as f64
                + jitter * draw;
            let db = fmod(turn, 1.0) - 0.5;
            let size = 1.0 + jitter * 0.5 * (turn.floor() * 12.9898 + i as f64 * 78.233).sin();
            let q = ((alpha[v] - c) / (0.5 * plen * size)).powi(2) + (db / 0.42).powi(2);
            *l = l.max((1.0 - q).clamp(0.0, 1.0).sqrt());
        }
    }
    let (pom_depth, pom_r, pom_at) = (num(k, "pom_depth")?, num(k, "pom_r")?, num(k, "pom_at")?);
    let mut pom: Vec<DVec3> = pv
        .iter()
        .zip(&loops)
        .map(|(p, l)| *p * (1.0 + pom_depth * l) * pom_r + DVec3::new(0.0, 0.0, b + pom_at))
        .collect();
    // ride the hat as its own points did: the same squeeze, tilt and drop, taken from the top pole before and after placing
    let pole_sq = head.squeeze_tilt(lathe_verts[0], tilt);
    let shift = shell.verts[0] - pole_sq;
    for p in pom.iter_mut() {
        *p = head.squeeze_tilt(*p, tilt) + shift;
    }
    let mut pom_piece = Piece::new("pompom", pom, pf, "hat", 1).recalc();
    pom_piece.uv = Some(loops.iter().map(|l| [0.5, 0.04 + 0.92 * l]).collect());
    // textures: one stitch of one column; shade in the grooves and the yarn's twist (the bumps themselves are geometry)
    let tpx = count(k, "tex_px")?;
    crate::tex::pixels(tpx, tpx, "tex_px")?;
    let (groove, normal_loops) = (num(k, "groove")?, num(k, "normal_loops")?);
    let base = hex_linear(colour)?;
    let (mut shade, mut height) = (Vec::with_capacity(tpx * tpx), Vec::with_capacity(tpx * tpx));
    for gy in 0..tpx {
        for gx in 0..tpx {
            let (gu, gv) = (
                (gx as f64 + 0.5) / tpx as f64,
                (gy as f64 + 0.5) / tpx as f64,
            );
            let h = braid(gu - 0.5, gv * aspect, aspect, k)?;
            let tw = if h > 0.05 {
                ply(gu - 0.5, gv * aspect, aspect, k)?
            } else {
                0.0
            };
            let cavity = groove + (1.0 - groove) * h.powf(0.6);
            shade.push(base.map(|c| c * (cavity * (0.93 + 0.07 * tw))));
            height.push(normal_loops * h + 0.08 * tw);
        }
    }
    let ramp_n = count(k, "pom_ramp")?;
    crate::tex::pixels(4, ramp_n, "pom_ramp")?;
    let ramp: Vec<[f64; 3]> = linspace(0.0, 1.0, ramp_n, true)
        .iter()
        .flat_map(|t| {
            std::iter::repeat_n(base.map(|c| c * (groove + (1.0 - groove) * t.powf(0.7))), 4)
        })
        .collect();
    let images = vec![
        ("knit", save_image(tpx, tpx, &shade, exposure)?),
        (
            "knit_normal",
            normal_image(tpx, tpx, &height, num(k, "normal_strength")?)?,
        ),
        ("pom", save_image(4, ramp_n, &ramp, exposure)?),
    ];
    Ok(Beanie {
        pieces: vec![shell, pom_piece],
        images,
    })
}
