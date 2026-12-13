//! Baseball cap recipe: a superellipse crown with raised welts along six seams and a button, a thick rolled-edge bill curved
//! down; painted crown / bill maps (dashed stitching, shade) and a welt normal map.
use crate::fit::{interp, linspace, num, nums, R};
use crate::hats::{count, hat_piece, product, turns, Ctx};
use crate::mesh::{lathe, ring_indices, Piece, Skin};
use crate::tex::{fmod, hex_linear, normal_image, par_map, save_image};
use glam::{DVec2, DVec3};
use serde_json::Value;
use std::f64::consts::PI;

pub struct Cap {
    pub pieces: Vec<Piece>,
    pub images: Vec<(&'static str, Vec<u8>)>,
}

/// Coverage (0..1) of dashes along a length: `duty` of each period is thread, ends softened by a pixel.
fn dashes(x: f64, period: f64, duty: f64, px: f64) -> f64 {
    let pos = fmod(x, period);
    ((duty * period - pos) / px + 0.5).clamp(0.0, 1.0) * (pos / px + 0.5).clamp(0.0, 1.0)
}

fn gradient(a: &[DVec3], i: usize) -> DVec3 {
    let n = a.len();
    if i == 0 {
        a[1] - a[0]
    } else if i == n - 1 {
        a[n - 1] - a[n - 2]
    } else {
        (a[i + 1] - a[i - 1]) / 2.0
    }
}

struct Maps<'a> {
    k: &'a Value,
    base: [f64; 3],
    exposure: f64,
}

impl Maps<'_> {
    /// The crown's colour map (u: the turn from the front, v: arc length up the outside from the rim over max(arc)) and its welt relief.
    fn crown(&self, arc: &[f64], radius: &[f64]) -> R<(Vec<u8>, Vec<f64>)> {
        let k = self.k;
        let (w, h) = (count(k, "tex_w_crown")?, count(k, "tex_h_crown")?);
        crate::tex::pixels(w, h, "tex_w_crown x tex_h_crown")?;
        let span = arc.iter().copied().fold(f64::MIN, f64::max);
        let mut order: Vec<usize> = (0..arc.len()).collect();
        order.sort_by(|&a, &b| arc[a].total_cmp(&arc[b]));
        let (xa, fr): (Vec<f64>, Vec<f64>) = order.iter().map(|&i| (arc[i], radius[i])).unzip();
        let (stitch_at, thread_w, dash, duty) = (
            num(k, "stitch_at")?,
            num(k, "thread_w")?,
            num(k, "dash")?,
            num(k, "duty")?,
        );
        let (panel, welt, crease) = (num(k, "panel")?, num(k, "welt")?, num(k, "crease")?);
        let away_r = crate::fit::need(nums(k, "crown_away")?, 2, "crown_away")?;
        let (shade_amt, shade_w, seam_w, groove) = (
            num(k, "crown_stitch_shade")?,
            num(k, "crown_stitch_width")?,
            num(k, "seam_width")?,
            num(k, "ridge_groove")?,
        );
        let rim_rows = nums(k, "rim_rows")?;
        let thread_k = num(k, "thread")?;
        let s_of = |iy: usize| (iy as f64 + 0.5) / h as f64 * span;
        let r0 = interp(s_of(0), &xa, &fr);
        let px_u0 = 2.0 * PI * r0.max(1e-3) / w as f64;
        let rows = par_map(h, |iy| {
            let s = s_of(iy);
            let r = interp(s, &xa, &fr);
            let circ = 2.0 * PI * r.max(1e-3);
            let (px_u, px_s) = (circ / w as f64, span / h as f64);
            let away = ((r - away_r[0]) / away_r[1]).clamp(0.0, 1.0);
            let dash_s = dashes(s, dash, duty, px_s);
            (0..w)
                .map(|ix| {
                    let u = (ix as f64 + 0.5) / w as f64;
                    let (mut shade, mut thread, mut rel) = (1.0f64, 0.0f64, 0.0f64);
                    for n in 0..6 {
                        let d =
                            (fmod(u - (n as f64 * 60.0 + panel) / 360.0 + 0.5, 1.0) - 0.5) * circ;
                        for side in [-1.0, 1.0] {
                            let off = (d - side * stitch_at).abs();
                            let line = ((thread_w - off) / px_u + 0.5).clamp(0.0, 1.0) * dash_s;
                            thread = thread.max(line * away);
                        }
                        shade *= 1.0
                            - shade_amt
                                * (-(((d.abs() - stitch_at) / shade_w).powi(2))).exp()
                                * away;
                        shade *= 1.0 - crease * (-((d / seam_w).powi(2))).exp() * away;
                        let ridge = 0.5 * (1.0 + (PI * (d.abs() / welt).clamp(0.0, 1.0)).cos())
                            - groove * (-((d / seam_w).powi(2))).exp();
                        rel = rel.max(ridge * away);
                    }
                    let pos = u * 2.0 * PI * r0;
                    for &at in &rim_rows {
                        let line = ((thread_w - (s - at).abs()) / px_s + 0.5).clamp(0.0, 1.0)
                            * dashes(pos, dash, duty, px_u0);
                        thread = thread.max(line);
                    }
                    let c: [f64; 3] = std::array::from_fn(|i| {
                        self.base[i] * shade * (1.0 - thread) + self.base[i] * thread_k * thread
                    });
                    (c, rel)
                })
                .collect::<Vec<_>>()
        });
        let (rgb, relief): (Vec<[f64; 3]>, Vec<f64>) = rows.into_iter().flatten().unzip();
        Ok((save_image(w, h, &rgb, self.exposure)?, relief))
    }

    /// The bill's colour map, laid out as the bill seen from above (box lo..hi): dashed rows a fixed distance in from the edge.
    fn bill(&self, edge: &[DVec2], lo: DVec2, hi: DVec2) -> R<Vec<u8>> {
        let k = self.k;
        let (w, h) = (count(k, "tex_w_bill")?, count(k, "tex_h_bill")?);
        crate::tex::pixels(w, h, "tex_w_bill x tex_h_bill")?;
        let mut ahead = vec![0.0];
        for p in edge.windows(2) {
            ahead.push(ahead[ahead.len() - 1] + (p[1] - p[0]).length());
        }
        let total = ahead[ahead.len() - 1];
        let spacing = num(k, "bill_dense")?;
        let n_dense = crate::fit::size(total / spacing, "bill edge / bill_dense")?;
        if n_dense == 0 {
            return Err("cap: 'bill_dense' is larger than the bill's edge".into());
        }
        let dense = linspace(0.0, total, n_dense, true);
        let (ex, ey): (Vec<f64>, Vec<f64>) = edge.iter().map(|p| (p.x, p.y)).unzip();
        let pts: Vec<DVec2> = dense
            .iter()
            .map(|&t| DVec2::new(interp(t, &ahead, &ex), interp(t, &ahead, &ey)))
            .collect();
        let cell = 0.01;
        let span = (hi - lo).max_element();
        // the texel search below costs about (span / cell)^2 per texel: 200 cells is over 3x the real bill (0.58)
        if !span.is_finite() || span / cell > 200.0 || hi.cmple(lo).any() {
            return Err(format!(
                "cap: the bill's UV box is {span} wide; check uv_pad, t and reach"
            ));
        }
        // the neighbour search below walks rings of cells out to the nearest edge point: one far outside the box (or NaN) makes it walk them all
        if pts
            .iter()
            .any(|p| !(p.cmpge(lo - cell).all() && p.cmple(hi + cell).all()))
        {
            return Err("cap: the bill's edge leaves its UV box (check uv_pad)".into());
        }
        let key = |p: DVec2| ((p.x / cell).floor() as i64, (p.y / cell).floor() as i64);
        let mut grid: std::collections::HashMap<(i64, i64), Vec<usize>> =
            std::collections::HashMap::new();
        for (i, p) in pts.iter().enumerate() {
            grid.entry(key(*p)).or_default().push(i);
        }
        let nearest = |q: DVec2| -> (f64, usize) {
            let (cx, cy) = key(q);
            let found = std::cell::Cell::new((f64::MAX, 0));
            let scan = |gx: i64, gy: i64| {
                for &i in grid.get(&(gx, gy)).map_or(&[][..], Vec::as_slice) {
                    let d = pts[i].distance(q);
                    if d < found.get().0 {
                        found.set((d, i));
                    }
                }
            };
            for ring in 0..2000i64 {
                if ring == 0 {
                    scan(cx, cy);
                } else {
                    // saturating: a texel far from the edge points keys at the i64 limits
                    for g in -ring..=ring {
                        scan(cx.saturating_add(g), cy.saturating_sub(ring));
                        scan(cx.saturating_add(g), cy.saturating_add(ring));
                        if g > -ring && g < ring {
                            scan(cx.saturating_sub(ring), cy.saturating_add(g));
                            scan(cx.saturating_add(ring), cy.saturating_add(g));
                        }
                    }
                }
                if found.get().0 <= ring as f64 * cell {
                    break;
                }
            }
            found.get()
        };
        let px = (hi.x - lo.x) / w as f64;
        let (rows, shade_k) = (
            nums(k, "rows")?,
            crate::fit::need(nums(k, "bill_shade")?, 2, "bill_shade")?,
        );
        let (thread_w, dash, duty, thread_k) = (
            num(k, "thread_w")?,
            num(k, "dash")?,
            num(k, "duty")?,
            num(k, "thread")?,
        );
        let rgb: Vec<[f64; 3]> = par_map(h, |iy| {
            let y = lo.y + (iy as f64 + 0.5) / h as f64 * (hi.y - lo.y);
            (0..w)
                .map(|ix| {
                    let x = lo.x + (ix as f64 + 0.5) / w as f64 * (hi.x - lo.x);
                    let (dist, i) = nearest(DVec2::new(x, y));
                    let along = dense[i];
                    let thread = rows
                        .iter()
                        .map(|&at| {
                            ((thread_w - (dist - at).abs()) / px + 0.5).clamp(0.0, 1.0)
                                * dashes(along, dash, duty, px)
                        })
                        .fold(0.0, f64::max);
                    let shade = 1.0 - shade_k[0] * (-((dist / shade_k[1]).powi(2))).exp();
                    std::array::from_fn(|c| {
                        self.base[c] * shade * (1.0 - thread) + self.base[c] * thread_k * thread
                    })
                })
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect();
        save_image(w, h, &rgb, self.exposure)
    }
}

pub fn build(cx: &Ctx, k: &Value) -> R<Cap> {
    let (head, tilt, gap, colour, exposure) = (cx.head, cx.tilt, cx.gap, cx.colour, cx.exposure);
    if num(k, "grain")? != 0.0 {
        return Err(
            "cap: grain != 0 needs the host's random stream, which fit.json does not carry".into(),
        );
    }
    let b = head.band;
    let t = num(k, "t")?;
    let segments = turns(k, "segments")?;
    let (wall, round) = (num(k, "wall")?, num(k, "round")?);
    let height = head.top - b + gap + t + num(k, "top_ease")?;
    let width = head.radius(b) + gap + t + num(k, "ease")?;
    let top = b + height;
    let (a_w, h_e) = (width, height - wall);
    let (bw, rc, bh) = (
        num(k, "button_r")?,
        num(k, "button_round")?,
        num(k, "button_h")?,
    );
    let mut prof = vec![(0.0, top + bh)];
    for psi in linspace(0.0, PI / 2.0, count(k, "button_steps")?, true) {
        prof.push((bw - rc + rc * psi.sin(), top + bh - rc + rc * psi.cos()));
    }
    for th in linspace(PI / 2.0, 0.0, count(k, "shoulder_steps")?, true)
        .into_iter()
        .skip(1)
    {
        let (r, z) = (
            a_w * th.cos().powf(2.0 / round),
            b + wall + h_e * th.sin().powf(2.0 / round),
        );
        if r > bw + num(k, "button_margin")? {
            prof.push((r, z));
        }
    }
    let rim = crate::fit::need(nums(k, "rim")?, 4, "rim")?; // [out, drop, in share of t, drop]
    prof.push((a_w - rim[0], b + wall - rim[1]));
    prof.push((a_w - t * rim[2], b + wall - rim[3]));
    let first = prof.len();
    prof.extend(head.inside(b - num(k, "inside_from")?, num(k, "inside_step")?, gap)?);
    product(prof.len(), segments, "cap profile rows x segments")?;
    let (mut verts, faces) = lathe(&prof, segments, None);
    // raised welts along the six seams, standing out along the surface normal
    let mut nrm = vec![DVec3::ZERO; verts.len()];
    for f in &faces {
        let c = (verts[f[1]] - verts[f[0]]).cross(verts[f[2]] - verts[f[0]]);
        for &i in f {
            nrm[i] += c;
        }
    }
    let outer_n: usize = prof[..first]
        .iter()
        .map(|&(r, _)| if r <= 1e-9 { 1 } else { segments })
        .sum();
    let fade_r = crate::fit::need(nums(k, "fade_r")?, 2, "fade_r")?;
    let fade_z = crate::fit::need(nums(k, "fade_z")?, 2, "fade_z")?;
    if num(k, "welt_map")? == 0.0 {
        for i in 0..outer_n {
            let n = nrm[i] / nrm[i].length().max(1e-12);
            let v = verts[i];
            let rr = v.x.hypot(v.y);
            let ang = v.x.atan2(-v.y) - num(k, "panel")?.to_radians();
            let seam_d = (fmod(ang + PI / 6.0, PI / 3.0) - PI / 6.0).abs() * rr;
            let welt = 0.5 * (1.0 + (PI * (seam_d / num(k, "welt")?).clamp(0.0, 1.0)).cos());
            let fade = ((rr - bw - fade_r[0]) / fade_r[1]).clamp(0.0, 1.0)
                * ((v.z - (b + wall - fade_z[0])) / fade_z[1]).clamp(0.0, 1.0);
            verts[i] += n * (num(k, "welt_h")? * welt * fade);
        }
    }
    // UV: u the turn round the cap from the front, v the arc length up the outside from the rim (0 for the inside)
    let row_r: Vec<f64> = prof[..first].iter().map(|p| p.0).collect();
    let row_z: Vec<f64> = prof[..first].iter().map(|p| p.1).collect();
    let mut from_top = vec![0.0];
    for i in 1..first {
        from_top.push(from_top[i - 1] + (row_r[i] - row_r[i - 1]).hypot(row_z[i] - row_z[i - 1]));
    }
    let last = from_top[first - 1];
    let arc: Vec<f64> = from_top.iter().map(|a| last - a).collect();
    let mut uv: Vec<[f64; 2]> = vec![];
    for (i, &(r, _)) in prof.iter().enumerate() {
        let v = if i < first { arc[i] / arc[0] } else { 0.0 };
        if r <= 1e-9 {
            uv.push([0.5, v]);
        } else {
            uv.extend((0..segments).map(|j| [j as f64 / segments as f64, v]));
        }
    }
    let roll = num(k, "roll")?.to_radians();
    let (rs, rc_) = roll.sin_cos();
    for v in verts.iter_mut() {
        let p = *v - DVec3::new(0.0, 0.0, b);
        *v = DVec3::new(rc_ * p.x + rs * p.z, p.y, -rs * p.x + rc_ * p.z) + DVec3::new(0.0, 0.0, b);
    }
    let inner = ring_indices(&prof, segments, first);
    let mut cap = hat_piece(head, "cap", &verts, faces, &inner, tilt, gap);
    cap.uv = Some(uv);
    // the bill: grown from the PLACED crown's bottom ring so it starts on the crown whatever place() did to it
    let (reach, half, n_a, n_s) = (
        num(k, "reach")?,
        num(k, "half")?.to_radians(),
        count(k, "bill_a")?,
        count(k, "bill_s")?,
    );
    if n_a == 0 || n_s == 0 {
        return Err(format!(
            "cap: 'bill_a' = {n_a} and 'bill_s' = {n_s} need at least 1"
        ));
    }
    product(n_a + 1, n_s + 1, "cap (bill_a + 1) x (bill_s + 1)")?;
    let yaw = num(k, "yaw")?.to_radians();
    // a pole there would make the slice below take the pole plus the next ring's first vertices
    if prof[first - 1].0 <= 1e-9 {
        return Err(
            "cap: the crown's bottom ring is a single point (check rim, t and the profile)".into(),
        );
    }
    let ring: Vec<DVec3> = ring_indices(&prof, segments, first - 1)
        .get(..segments)
        .ok_or("cap: the crown's bottom ring is a single point (check gap and the profile)")?
        .iter()
        .map(|&i| cap.verts[i])
        .collect();
    let root = |a: f64| {
        let f = fmod(a, 2.0 * PI) / (2.0 * PI) * segments as f64;
        let j0 = f as usize % segments;
        ring[j0] + (ring[(j0 + 1) % segments] - ring[j0]) * (f - f.trunc())
    };
    let centre = DVec3::new(head.pivot.x, head.pivot.y, 0.0);
    let (m, nv) = (n_s + 1, (n_a + 1) * (n_s + 1));
    let mut mid = vec![DVec3::ZERO; nv];
    let (tp, ep, bp) = (num(k, "taper")?, num(k, "end")?, num(k, "bend")?);
    let (pitch, cpow, lean) = (num(k, "pitch")?, num(k, "curl_pow")?, num(k, "lean")?);
    for i in 0..=n_a {
        let a = -half + 2.0 * half * i as f64 / n_a as f64;
        let p0 = root(a + yaw);
        let mut out = (p0 - centre) * DVec3::new(1.0, 1.0, 0.0);
        out /= out.length();
        for j in 0..m {
            let s = j as f64 / n_s as f64;
            let taper = (a / half * PI / 2.0).cos().powf(tp);
            let mut p = p0 + out * (reach * s * taper - num(k, "bill_root_in")?);
            let side = if a < 0.0 {
                num(k, "curl")?
            } else {
                num(k, "curl_r")?
            };
            p.z -= (pitch + side * (a / half).abs().powf(cpow) + lean * (p.x - centre.x))
                * s.powf(bp)
                * taper.powf(ep);
            mid[i * m + j] = p;
        }
    }
    // thickness along the surface's normal, and the edge rolled round as a half circle across `bill_t`
    let mut flat_n = vec![DVec3::ZERO; nv];
    for i in 0..=n_a {
        for j in 0..m {
            let col: Vec<DVec3> = (0..=n_a).map(|ii| mid[ii * m + j]).collect();
            let row = &mid[i * m..(i + 1) * m];
            let n = gradient(row, j).cross(gradient(&col, i));
            flat_n[i * m + j] = n / n.length();
        }
    }
    let half_t = num(k, "bill_t")? / 2.0;
    let mut rim_v: Vec<usize> = (0..=n_a).map(|i| i * m + n_s).collect();
    rim_v.extend((0..n_s).rev().map(|j| n_a * m + j));
    rim_v.extend((0..n_a).rev().map(|i| i * m));
    rim_v.extend(1..n_s);
    let middle = mid.iter().sum::<DVec3>() / nv as f64;
    let nr = rim_v.len();
    let edge_v: Vec<DVec3> = (0..nr)
        .map(|q| {
            let v = rim_v[q];
            let tang = mid[rim_v[(q + 1) % nr]] - mid[rim_v[(q + nr - 1) % nr]];
            let e = tang.cross(flat_n[v]);
            let e = e / e.length();
            let out = mid[v] - middle;
            if e.x * out.x + e.y * out.y >= 0.0 {
                e
            } else {
                -e
            }
        })
        .collect();
    let rolls = count(k, "bill_roll")?;
    product(nr, rolls, "cap bill rim points x bill_roll")?;
    let mut bv: Vec<DVec3> = (0..nv).map(|i| mid[i] + flat_n[i] * half_t).collect();
    bv.extend((0..nv).map(|i| mid[i] - flat_n[i] * half_t));
    for (q, &v) in rim_v.iter().enumerate() {
        for ph in linspace(0.0, PI, rolls + 2, true)
            .into_iter()
            .skip(1)
            .take(rolls)
        {
            bv.push(mid[v] + flat_n[v] * (half_t * ph.cos()) + edge_v[q] * (half_t * ph.sin()));
        }
    }
    let mut bf: Vec<Vec<usize>> = vec![];
    for i in 0..n_a {
        for j in 0..n_s {
            let (a0, a1, b0, b1) = (
                i * m + j,
                i * m + j + 1,
                (i + 1) * m + j,
                (i + 1) * m + j + 1,
            );
            bf.push(vec![a0, a1, b1, b0]);
            bf.push(vec![nv + a0, nv + b0, nv + b1, nv + a1]);
        }
    }
    let layer = |q: usize, l: usize| {
        if l == 0 {
            rim_v[q]
        } else if l == rolls + 1 {
            nv + rim_v[q]
        } else {
            2 * nv + q * rolls + l - 1
        }
    };
    for q in 0..nr {
        let q1 = (q + 1) % nr;
        for l in 0..=rolls {
            bf.push(vec![
                layer(q, l),
                layer(q1, l),
                layer(q1, l + 1),
                layer(q, l + 1),
            ]);
        }
    }
    let pad = num(k, "uv_pad")?;
    let (mut lo, mut hi) = (DVec2::splat(f64::MAX), DVec2::splat(f64::MIN));
    for p in &bv {
        lo = lo.min(p.truncate());
        hi = hi.max(p.truncate());
    }
    let (lo, hi) = (lo - pad, hi + pad);
    if hi.cmple(lo).any() || !lo.is_finite() || !hi.is_finite() {
        return Err("cap: the bill's UV box is empty or not finite (check uv_pad)".into());
    }
    let bill_uv: Vec<[f64; 2]> = bv
        .iter()
        .map(|p| [(p.x - lo.x) / (hi.x - lo.x), (p.y - lo.y) / (hi.y - lo.y)])
        .collect();
    let mut edge: Vec<DVec2> = (0..m).map(|j| mid[j].truncate()).collect();
    edge.extend((1..=n_a).map(|i| mid[i * m + n_s].truncate()));
    edge.extend((0..n_s).rev().map(|j| mid[n_a * m + j].truncate()));
    let base = hex_linear(colour)?;
    let maps = Maps { k, base, exposure };
    let bill_png = maps.bill(&edge, lo, hi)?;
    let (crown_png, relief) = maps.crown(&arc, &row_r)?;
    let (cw, ch) = (count(k, "tex_w_crown")?, count(k, "tex_h_crown")?);
    let welts = normal_image(cw, ch, &relief, num(k, "welt_strength")?)?;
    let mut bill = Piece::new("bill", bv, bf, "hat", 1).recalc();
    bill.uv = Some(bill_uv);
    bill.skin = Skin::Bone("hat".into());
    let mut images = vec![("crown", crown_png), ("bill", bill_png)];
    if num(k, "welt_map")? != 0.0 {
        images.push(("crown_normal", welts));
    }
    Ok(Cap {
        pieces: vec![cap, bill],
        images,
    })
}
