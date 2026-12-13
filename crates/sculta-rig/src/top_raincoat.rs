//! Raincoat: one glossy shell from a hood over the head down to an A-line skirt just above the feet (the armless body's level
//! surface out, the hood further, the skirt hanging from the belly), cut round a face opening and over a hem, with a lining
//! and an apron inside the skirt, a seat cover, long sleeves, rolled rims (face opening, hem, cuffs), seams, flap pockets
//! and buttons. The shell and the inside layers collapse to triangle budgets (meshoptimizer, borders and the band round the
//! face opening locked), the long slivers that leaves are split back onto the dense surface. Every number comes from
//! `wear.raincoat` of the tops.json (its `lite` table is the shipped build; `null` is the detailed one).
use crate::cloth::{resample_loop, rim_tube, roll_tube, Poly, Soup};
use crate::fit::{interp, linspace, num, nums, polyval, R};
use crate::mesh::{lathe, Piece, Skin};
use crate::sdf::{armless_field, gradient, smax, smin, Field};
use crate::tex::{hex_linear, save_image, smoothstep as ss};
use crate::tops::{r32, Ctx, Images};
use glam::DVec3;
use serde_json::Value;

type Tube = (Vec<DVec3>, Vec<Vec<usize>>, Vec<DVec3>, Option<usize>, bool);
/// A cut patch: name, cloth, hard edges, cloth face count.
type Patch = (String, Poly, Vec<(usize, usize)>, usize);

fn round32(o: &mut Poly) {
    for p in o.v.iter_mut() {
        *p = r32(*p);
    }
}

fn pair(v: &Value, k: &str) -> R<(f64, f64)> {
    let a = crate::fit::need(nums(v, k)?, 2, "a")?;
    Ok((a[0], a[1]))
}

fn mean(p: &[DVec3]) -> DVec3 {
    p.iter().sum::<DVec3>() / p.len() as f64
}

/// Closed vertex loops from edges (index pairs in the host's edge order): the walk of wearables.py's edge_loops.
fn edge_loops(pairs: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = vec![];
    let mut nbr: std::collections::HashMap<usize, Vec<usize>> = Default::default();
    for &(a, b) in pairs {
        for (x, y) in [(a, b), (b, a)] {
            if !nbr.contains_key(&x) {
                order.push(x);
            }
            nbr.entry(x).or_default().push(y);
        }
    }
    let (mut loops, mut seen) = (vec![], std::collections::HashSet::new());
    for &start in &order {
        if seen.contains(&start) {
            continue;
        }
        let (mut lp, mut prev, mut cur) = (vec![start], usize::MAX, start);
        seen.insert(start);
        while let Some(&next) = nbr[&cur].iter().find(|&&n| n != prev && !seen.contains(&n)) {
            prev = cur;
            cur = next;
            lp.push(cur);
            seen.insert(cur);
        }
        if lp.len() > 8 {
            loops.push(lp);
        }
    }
    loops
}

/// A low round button on the surface at `at`, facing `normal`, its rim a little under the surface.
pub(crate) fn dome(
    at: DVec3,
    normal: DVec3,
    radius: f64,
    height: f64,
    segments: usize,
) -> (Vec<DVec3>, Vec<Vec<usize>>) {
    let n = normal / normal.length();
    let x = if n.z.abs() < 0.9 {
        n.cross(DVec3::Z)
    } else {
        n.cross(DVec3::X)
    };
    let x = x / x.length();
    let y = n.cross(x);
    let profile = [
        (0.0, height),
        (0.45 * radius, 0.93 * height),
        (0.8 * radius, 0.7 * height),
        (radius, 0.3 * height),
        (radius * 0.97, -0.004),
        (0.0, -0.004),
    ];
    let (v, f) = lathe(&profile, segments, None);
    (
        v.iter().map(|p| at + x * p.x - y * p.y + n * p.z).collect(),
        f,
    )
}

pub fn build(c: &Ctx, p: &Value) -> R<(Vec<Piece>, Images)> {
    let w = &c.wear;
    let rc = &w["raincoat"];
    let g = |k: &str| num(rc, k);
    let s = c.scale;
    // null picks the detailed build, the list-valued options their "none": a value of another type is a mistake
    for (k, ok) in [
        ("lite", rc["lite"].is_object()),
        ("apron", rc["apron"].is_array()),
        ("seat_cover", rc["seat_cover"].is_array()),
    ] {
        if !ok && !rc[k].is_null() {
            return Err(format!(
                "raincoat.{k}: wrong type (null, or {})",
                if k == "lite" { "a table" } else { "a list" }
            ));
        }
    }
    let lite = rc["lite"].is_object().then(|| &rc["lite"]);
    // the shipped build's numbers, the detailed build's where `lite` is null
    let lt = |k: &str, detailed: f64| -> R<f64> { lite.map_or(Ok(detailed), |l| num(l, k)) };
    let count = |k: &str, detailed: f64| -> R<usize> {
        crate::fit::size(lt(k, detailed)?, &format!("raincoat.lite.{k}"))
    };
    // a round tube or dome needs 3 sides at least (fewer divide by zero or fold flat)
    let sides = |k: &str, detailed: f64| -> R<usize> {
        let n = count(k, detailed)?;
        if n < 3 {
            return Err(format!("raincoat.lite.{k} = {n}: needs at least 3 sides"));
        }
        Ok(n)
    };
    let budget = |k: &str| -> R<usize> {
        lite.map_or(Ok(usize::MAX), |l| {
            crate::fit::size(num(l, k)?, &format!("raincoat.lite.{k}"))
        })
    };
    let (edge, tuck) = (num(w, "edge_spacing")?, num(w, "hem_tuck")?);
    let step = g("step")?;
    let (lining_d, hood_seam) = (g("lining")?, g("hood_seam")?);
    let (zs_top, hem) = (g("skirt_top")?, g("hem")?);
    let (hem_rise, hem_line) = (g("hem_rise")?, g("hem_line")?);
    let (hem_half, hem_depth, hem_back, hem_round) = (
        g("hem_half")?,
        g("hem_depth")?,
        g("hem_back")?,
        g("hem_round")?,
    );
    let (off0, hood0, hood_top) = (g("off")?, g("hood")?, g("hood_top")?);
    let (hood_z, hood_back, hood_step) = (pair(rc, "hood_z")?, g("hood_back")?, g("hood_step")?);
    let pk_v = crate::fit::need(nums(rc, "placket")?, 3, "placket")?;
    let (x0, x1, plk) = (pk_v[0], pk_v[1], pk_v[2]);
    let opening: Vec<(f64, f64)> = rc["opening"]
        .as_array()
        .ok_or("raincoat: no opening")?
        .iter()
        .map(|r| -> R<(f64, f64)> {
            let a = r.as_array().filter(|a| a.len() >= 2);
            match a.map(|a| (a[0].as_f64(), a[1].as_f64())) {
                Some((Some(z), Some(h))) => Ok((z, h)),
                _ => Err("raincoat: an 'opening' entry wants [z, half width]".into()),
            }
        })
        .collect::<R<_>>()?;
    // one entry bounds no opening, and the half width is interpolated over z in increasing order
    if opening.len() < 2 || opening.windows(2).any(|w| w[0].0 >= w[1].0) {
        return Err("raincoat: 'opening' needs at least 2 entries with increasing z".into());
    }
    let rim = g("rim")?;
    let (opz, oph): (Vec<f64>, Vec<f64>) = opening.iter().map(|&(z, h)| (z, h + rim)).unzip();
    let (v_z, _top_z) = (opening[0].0, opening[opening.len() - 1].0);
    let opening_half = |z: f64| -> f64 {
        if z < opz[0] || z > opz[opz.len() - 1] {
            -1.0
        } else {
            interp(z, &opz, &oph)
        }
    };
    let front = |q: DVec3| c.axis_y(q.z) - q.y; // > 0 in front of her centre line
    let loose = c.ease(&w["ease"], 1.0, false);

    // ---------------------------------------------------------------- the fields
    let off = |q: &[DVec3]| -> Vec<f64> {
        let l = loose(q);
        q.iter()
            .zip(&l)
            .map(|(&q, &l)| {
                let z = q.z;
                let hood_w = ss(z, hood_z.0, hood_z.1);
                let crown = ss(z, 0.92, 1.06);
                let hood = hood0 + (hood_top - hood0) * crown;
                let mut o = off0 + l + (hood - off0) * hood_w;
                let behind = ss(-front(q), 0.0, 0.2);
                o += hood_back * behind * ss(z, 0.66, 0.8) * (1.0 - ss(z, 0.98, 1.08));
                o += hood_step
                    * behind
                    * ss(z, hood_seam - 0.004, hood_seam + 0.012)
                    * (1.0 - hood_w);
                let mut strip = ss(q.x, x0 - 0.03, x0) * (1.0 - ss(q.x, x1 - 0.003, x1 + 0.003));
                strip *= f64::from(z < v_z + 0.01) * ss(front(q), 0.1, 0.2);
                o + plk * strip
            })
            .collect()
    };
    let hem_at = |q: DVec3| hem + hem_rise * c.theta(q).to_radians().sin().powi(2);
    // her section's half width and depth at a model height
    let section = |z: f64| -> (f64, f64) {
        let pose = &c.shape.pose;
        let zd = c
            .design_z(z)
            .clamp(pose.body_base + 1e-6, pose.body_top - 1e-6);
        let wd = (polyval(&pose.body_k, zd) * (zd - pose.body_base) * (pose.body_top - zd))
            .max(0.0)
            .sqrt();
        let dr = c.shape.common.body_depth_ratio;
        (s * wd, s * wd * (dr[0] + dr[1] * zd))
    };
    let (a_top, d_top) = {
        let (a, d) = section(zs_top);
        (a + off0, d + off0)
    };
    let skirt = |q: &[DVec3]| -> Vec<f64> {
        q.iter()
            .map(|&q| {
                let z = q.z;
                let u = ((zs_top - z) / (zs_top - hem)).clamp(0.0, 1.3);
                let round_in = 1.0 - hem_round * ss(z, hem + hem_rise + 0.07, hem);
                let a = (a_top + (hem_half - a_top) * u) * round_in;
                let d = d_top * (1.0 + (hem_half / a_top * hem_depth - 1.0) * u) * round_in;
                let r = ((q.x / a).powi(2)
                    + ((q.y - c.axis_y(z.clamp(0.1, 1.2)) - hem_back * u) / d).powi(2))
                .sqrt();
                smax((r - 1.0) * a.min(d), z - zs_top, 0.05)
            })
            .collect()
    };
    let coat: &Field = &|pd| {
        let q = c.models(pd);
        let a = armless_field(&c.shape, &c.designs(&q));
        let (o, sk) = (off(&q), skirt(&q));
        (0..q.len())
            .map(|i| smin(s * a[i] - o[i], sk[i], 0.04) / s)
            .collect()
    };
    let armless: &Field = &|q| armless_field(&c.shape, q);
    let arms: &Field = &|q| c.arms_field(&c.shape, q);
    let skin_s = |q: &[DVec3]| -> Vec<f64> {
        armless_field(&c.shape, &c.designs(q))
            .iter()
            .map(|a| s * a)
            .collect()
    };
    let cut = |o: Poly, value: &dyn Fn(&[DVec3]) -> Vec<f64>| -> Poly {
        let mut o = o.clip(&value(&o.v));
        round32(&mut o);
        o.drop_islands(0.03);
        o
    };

    // ---------------------------------------------------------------- the coat
    let head_top = s * c.shape.pose.body_top + c.offset.z;
    let obj = c.level_object(coat, (hem - 0.04, head_top + 0.08), None, Some(step));
    let keep = |q: &[DVec3]| -> Vec<f64> {
        q.iter()
            .map(|&q| {
                let hole = (q.x.abs() - opening_half(q.z)).max(-front(q));
                hole.min(q.z - hem_at(q))
            })
            .collect()
    };
    let mut obj = cut(obj, &keep);
    obj.thin_edges(edge * 0.6);
    if let Some(l) = lite {
        // the face opening's band as built: collapsed with it locked, the rim's underside shaded 1 px off at her face
        let ring: Vec<DVec3> = obj
            .boundary_loops()
            .iter()
            .filter(|lp| lp.iter().map(|&i| obj.v[i].z).sum::<f64>() / lp.len() as f64 > zs_top)
            .flat_map(|lp| lp.iter().map(|&i| obj.v[i]).collect::<Vec<_>>())
            .collect();
        let near = num(l, "keep_opening")?;
        let lock: Vec<bool> = obj
            .v
            .iter()
            .map(|p| ring.iter().any(|r| r.distance(*p) < near))
            .collect();
        let dense = Soup::new(&obj);
        let before = obj.tris();
        obj.decimate_locked(budget("coat")?, &lock);
        let mid = obj.tris();
        obj.even_out(&dense, num(l, "coat_edge")?);
        if std::env::var("SCULTA_RIG_TRACE").is_ok() {
            eprintln!("coat tris {before} -> {mid} -> {}", obj.tris());
        }
        round32(&mut obj);
    }
    let spacing = lt("spacing", 0.008)?;
    let rim_sides = sides("rim_sides", 12.0)?;
    let bvh = Soup::new(&obj);
    let ray_to = |theta: f64, z: f64| -> Option<DVec3> {
        let a = theta.to_radians();
        bvh.ray(
            DVec3::new(0.0, c.axis_y(z), z),
            DVec3::new(a.sin(), -a.cos(), 0.0),
            2.0,
        )
    };
    // the face opening's rolled rim and the hem roll, on the shell's two open loops
    let mut rims: Vec<Tube> = vec![];
    let (hr, ht) = pair(rc, "hem_roll")?;
    for lp in obj.boundary_loops() {
        let ring: Vec<DVec3> = lp.iter().map(|&i| obj.v[i]).collect();
        let opening = mean(&ring).z > zs_top;
        let pts = if opening {
            // from the V's tip, smoothed over ~6 mm whatever the mesh density
            let k = ring
                .iter()
                .enumerate()
                .fold(0, |b, (i, p)| if p.z < ring[b].z { i } else { b });
            let mut rolled = ring;
            rolled.rotate_left(k);
            let r = resample_loop(&rolled, 0.003, 0);
            resample_loop(&r, lt("rim_spacing", spacing)?, 8)
        } else {
            resample_loop(&ring, lt("roll_spacing", spacing)?, 4)
        };
        let nrm = c.field_normals(coat, &pts);
        if opening {
            let (v, f) = rim_tube(&pts, &nrm, rim, rim_sides, g("rim_flatten")?, 0.45, true);
            rims.push((v, f, pts, Some(rim_sides), true));
        } else {
            let sides = sides("roll_sides", rim_sides as f64)?;
            let (v, f) = roll_tube(
                &pts,
                &nrm,
                hr,
                ht + lining_d / 2.0,
                ht * 0.55 - lining_d / 2.0,
                sides,
                2.6,
            );
            rims.push((v, f, pts, Some(sides), true));
        }
    }
    let depth = |q: &[DVec3]| -> Vec<f64> {
        let a = skin_s(q);
        q.iter()
            .zip(&a)
            .map(|(p, a)| if p.z > zs_top { a + tuck } else { lining_d })
            .collect()
    };
    let (sharp, shell) = obj.fold_hem(&depth);
    round32(&mut obj);

    // ---------------------------------------------------------------- the inside layers: lining, apron, seat cover
    let lining_keep = |q: &[DVec3]| -> Vec<f64> {
        let a = skin_s(q);
        q.iter()
            .zip(&a)
            .map(|(&q, a)| (q.z - hem_at(q)).min(zs_top + 0.03 - q.z).min(a - 0.002))
            .collect()
    };
    let lin_f: &Field = &|p| coat(p).iter().map(|v| v + lining_d / s).collect();
    let lin = c.level_object(lin_f, (hem - 0.04, zs_top + 0.06), None, Some(step));
    let mut lin = cut(lin, &lining_keep);
    lin.decimate_to(budget("lining")?);
    let lin_faces: Vec<Vec<usize>> = lin
        .f
        .iter()
        .map(|f| f.iter().rev().copied().collect())
        .collect();
    let apron = if rc["apron"].is_array() {
        crate::fit::need(nums(rc, "apron")?, 4, "apron")?
    } else {
        vec![0.0; 4]
    };
    let (a_lift, a_tall, a_inset, a_ahead) = (apron[0], apron[1], apron[2], apron[3]);
    let (mut apr, mut apr_root) = (None, vec![]);
    if rc["apron"].is_array() {
        let keep_a = |q: &[DVec3]| -> Vec<f64> {
            q.iter()
                .map(|&q| {
                    let low = hem_at(q) + a_lift;
                    (q.z - low).min(low + a_tall - q.z).min(front(q) - a_ahead)
                })
                .collect()
        };
        let f: &Field = &|p| coat(p).iter().map(|v| v + a_inset / s).collect();
        let o = c.level_object(
            f,
            (hem + a_lift - 0.04, hem + a_lift + a_tall + 0.06),
            None,
            Some(step),
        );
        let mut o = cut(o, &keep_a);
        o.decimate_to(budget("apron")?);
        apr_root =
            o.v.iter()
                .map(|&q| ss(hem_at(q) + a_lift + a_tall - q.z, 0.0, a_tall))
                .collect();
        apr = Some(o);
    }
    let legs: Vec<usize> = c
        .body
        .names
        .iter()
        .enumerate()
        .filter(|(_, n)| n.starts_with("foot"))
        .map(|(i, _)| i)
        .collect();
    let mut cov = None;
    let sc = &rc["seat_cover"];
    if sc.is_array() {
        let bad = || "raincoat: 'seat_cover' wants [offset, [low, high], back, leg]".to_string();
        let a = sc.as_array().filter(|a| a.len() >= 4).ok_or_else(bad)?;
        let f = |x: &Value| x.as_f64().ok_or_else(bad);
        let pair = a[1].as_array().filter(|p| p.len() >= 2).ok_or_else(bad)?;
        let c_off = f(&a[0])?;
        let (c_lo, c_hi) = (f(&pair[0])?, f(&pair[1])?);
        let (c_back, c_leg) = (f(&a[2])?, f(&a[3])?);
        let keep_c = |q: &[DVec3]| -> Vec<f64> {
            let rows = c.body.carry(q);
            q.iter()
                .zip(&rows)
                .map(|(&q, r)| {
                    let foot: f64 = legs.iter().map(|&l| r[l]).sum();
                    (q.z - hem_at(q) - c_lo)
                        .min(c_hi - q.z)
                        .min(-front(q) - c_back)
                        .min(c_leg - foot)
                })
                .collect()
        };
        let f: &Field = &|p| armless(p).iter().map(|v| v - c_off / s).collect();
        let o = c.level_object(f, (hem + c_lo - 0.04, c_hi + 0.04), None, Some(step));
        let mut o = cut(o, &keep_c);
        o.decimate_to(budget("cover")?);
        cov = Some(o);
    }

    // ---------------------------------------------------------------- sleeves: roomy, to the wrist, a turned-back cuff over the end
    let eased = c.ease(&w["ease"], 1.0, true);
    let sleeve_off = g("sleeve")?;
    let level: &Field = &|q| {
        let (a, e) = (arms(q), eased(&c.models(q)));
        a.iter()
            .zip(&e)
            .map(|(a, e)| a - (sleeve_off + e) / s)
            .collect()
    };
    let mut sl = c.level_object(
        level,
        (-1.0, 3.0),
        Some(c.arm_bounds),
        Some(lt("sleeve_step", step)?),
    );
    let rows = c.arm.carry(&sl.v);
    let trunk = c.arm.share(&rows, &["body", "head", "foot_l", "foot_r"]);
    let hand = c.arm.share(&rows, &["hand_l", "hand_r"]);
    let (seam_k, cuff_k) = (num(w, "sleeve_seam")?, g("sleeve_end")?);
    let vals: Vec<f64> = (0..sl.v.len())
        .map(|i| (seam_k - trunk[i]).min(cuff_k - hand[i]))
        .collect();
    sl = sl.clip(&vals);
    round32(&mut sl);
    sl.drop_islands(0.03);
    sl.thin_edges(edge);
    sl.decimate_to(budget("sleeves")?.min(100000));
    let sdepth = |q: &[DVec3]| -> Vec<f64> {
        let f = arms(&c.designs(q));
        f.iter().map(|f| s * f + tuck).collect()
    };
    // the fold's open edges, in the order the faces run them: where each loop starts (a cuff tube's first ring) follows it
    let (s_sharp, s_shell) = sl.fold_hem(&sdepth);
    round32(&mut sl);
    let mut cuffs: Vec<Tube> = vec![];
    let (ca, ct) = pair(rc, "cuff")?;
    for lp in edge_loops(&s_sharp) {
        let pts: Vec<DVec3> = lp.iter().map(|&i| sl.v[i]).collect();
        let m = mean(&pts);
        let shoulder = c.shoulders[usize::from(m.x >= 0.0)];
        if (m - shoulder).length() < 0.12 {
            continue; // the top of the sleeve, under the coat
        }
        let pts = resample_loop(&pts, spacing, 4);
        let nrm = c.field_normals(arms, &pts);
        let axis = shoulder - mean(&pts);
        let axis = axis / axis.length();
        let sides = sides("cuff_sides", 16.0)?;
        let at: Vec<DVec3> = pts.iter().map(|&p| p + axis * ca * 0.8).collect();
        let (v, f) = roll_tube(&at, &nrm, ca, ct, ct * 0.55, sides, 3.0);
        cuffs.push((v, f, at, Some(sides), true));
    }

    // ---------------------------------------------------------------- seams: the front strip's, the hem's, over the hood
    let line_on = |pts: &[DVec3], spacing: f64| -> Vec<DVec3> {
        let mut p = pts.to_vec();
        for _ in 0..4 {
            let d = c.designs(&p);
            let (gr, v) = (gradient(coat, &d, 5e-4), coat(&d));
            p = (0..d.len())
                .map(|i| c.to_model(d[i] - gr[i] * (v[i] / gr[i].length_squared().max(1e-12))))
                .collect();
        }
        let mut sc = vec![0.0];
        for i in 1..p.len() {
            sc.push(sc[i - 1] + p[i].distance(p[i - 1]));
        }
        let total = sc[sc.len() - 1];
        let want = (total / spacing).round_ties_even();
        // the endpoint is one more sample; a negative spacing would cast to 0
        if !(spacing > 0.0 && want < crate::fit::MAX_COUNT) {
            crate::bad_input(format!(
                "raincoat.lite.seam_spacing {spacing} gives {want} samples on a seam {total} long"
            ));
        }
        let n = ((want as usize) + 1).max(3);
        linspace(0.0, total, n, true)
            .iter()
            .map(|&t| {
                DVec3::new(
                    interp(t, &sc, &p.iter().map(|q| q.x).collect::<Vec<_>>()),
                    interp(t, &sc, &p.iter().map(|q| q.y).collect::<Vec<_>>()),
                    interp(t, &sc, &p.iter().map(|q| q.z).collect::<Vec<_>>()),
                )
            })
            .collect()
    };
    let sr = g("seam_r")?;
    let ss_sides = sides("seam_sides", 6.0)?;
    let ss_sp = lt("seam_spacing", 0.008)?;
    let mut seams: Vec<Tube> = vec![];
    let tube = |pts: Vec<DVec3>, r: f64, sink: f64, closed: bool| -> Tube {
        let n = c.field_normals(coat, &pts);
        let (v, f) = rim_tube(&pts, &n, r, ss_sides, 0.8, sink, closed);
        (v, f, pts, Some(ss_sides), closed)
    };
    let hem_roll_h = hr;
    let zs_line = linspace(v_z - 0.01, hem + hem_roll_h * 1.6, 40, true);
    let a_pl = x1.atan2(0.3).to_degrees();
    let mut run: Vec<DVec3> = zs_line.iter().filter_map(|&z| ray_to(a_pl, z)).collect();
    if run.len() > 3 {
        run.iter_mut().for_each(|p| p.x = x1);
        seams.push(tube(line_on(&run, ss_sp), sr, 0.45, false));
    }
    let ring: Vec<DVec3> = crate::sdf::arange(-180.0, 180.0, 3.0)
        .iter()
        .filter_map(|&th| {
            ray_to(
                th,
                hem + hem_rise * th.to_radians().sin().powi(2) + hem_line,
            )
        })
        .collect();
    if !ring.is_empty() {
        let mut closed = ring.clone();
        closed.push(ring[0]);
        let mut r = line_on(&closed, ss_sp);
        r.pop();
        seams.push(tube(r, sr, 0.45, true));
    }
    // over the crown from the rim's top to the hood's back edge, and that edge round her back
    let head_c = DVec3::new(0.0, c.axis_y(0.72), 0.72);
    let mut arc: Vec<DVec3> = vec![];
    for b in linspace(40f64.to_radians(), 200f64.to_radians(), 90, true) {
        if let Some(h) = bvh.ray(head_c, DVec3::new(0.0, -b.cos(), b.sin()), 2.0) {
            if h.z > hood_seam && (!arc.is_empty() || h.z > 0.95) {
                arc.push(h);
            }
        }
    }
    if arc.len() > 3 {
        seams.push(tube(line_on(&arc, ss_sp), sr, 0.45, false));
    }
    let back: Vec<DVec3> = linspace(118.0, 242.0, 50, true)
        .iter()
        .filter_map(|&th| ray_to(th, hood_seam))
        .collect();
    if back.len() > 3 {
        seams.push(tube(line_on(&back, ss_sp), sr * 1.2, 0.4, false));
    }

    // ---------------------------------------------------------------- pockets: a raised slab with a piped rim, a flap over its top
    let pk = &rc["pockets"];
    let (pkx, pkz) = (pair(pk, "x")?, pair(pk, "z")?);
    let (corner, flap_z) = (num(pk, "corner")?, num(pk, "flap")?);
    let pipe_r = pair(pk, "pipe")?;
    let mut patches: Vec<Patch> = vec![];
    let mut pipes: Vec<Tube> = vec![];
    let rounded = |q: DVec3, xa: f64, xb: f64, za: f64, zb: f64, r: f64| -> f64 {
        let (cx, cz) = ((xa + xb) / 2.0, (za + zb) / 2.0);
        let (hx, hz) = ((xb - xa) / 2.0 - r, (zb - za) / 2.0 - r);
        let dx = ((q.x - cx).abs() - hx).max(0.0);
        let dz = ((q.z - cz).abs() - hz).max(0.0);
        r - dx.hypot(dz)
    };
    for sign in [-1.0f64, 1.0] {
        let (xa, xb) = if sign * pkx.0 < sign * pkx.1 {
            (sign * pkx.0, sign * pkx.1)
        } else {
            (sign * pkx.1, sign * pkx.0)
        };
        for (name, bx, lift) in [
            ("pocket", (xa, xb, pkz.0, pkz.1), num(pk, "raise_")?),
            (
                "flap",
                (xa - 0.004, xb + 0.004, flap_z, pkz.1 + 0.004),
                num(pk, "flap_raise")?,
            ),
        ] {
            let region = |q: &[DVec3]| -> Vec<f64> {
                q.iter()
                    .map(|&q| rounded(q, bx.0, bx.1, bx.2, bx.3, corner).min(front(q) - 0.05))
                    .collect()
            };
            let f: &Field = &|p| coat(p).iter().map(|v| v - lift / s).collect();
            let o = c.level_object(
                f,
                (bx.2 - 0.04, bx.3 + 0.04),
                None,
                Some(c.grid_step * lt("patch_step", 0.5)?),
            );
            let mut o = cut(o, &region);
            o.thin_edges(edge * 0.5);
            let (p_sharp, p_shell) = o.fold_hem(&|q: &[DVec3]| vec![lift + 0.0015; q.len()]);
            round32(&mut o);
            for lp in o.boundary_loops() {
                let r_p = if name == "pocket" { pipe_r.0 } else { pipe_r.1 };
                let ps = sides("pipe_sides", 8.0)?;
                let pts: Vec<DVec3> = lp.iter().map(|&i| o.v[i]).collect();
                let pts = resample_loop(&pts, lt("pipe_spacing", 0.006)?, 4);
                let n = c.field_normals(coat, &pts);
                let (v, fc) = rim_tube(&pts, &n, r_p, ps, 0.8, 1.0 - (lift + 0.0015) / r_p, true);
                pipes.push((v, fc, pts, Some(ps), true));
            }
            patches.push((
                format!("raincoat_{name}_{}", sign as i32),
                o,
                p_sharp,
                p_shell,
            ));
        }
    }
    let mut buttons: Vec<Tube> = vec![];
    let (b_r, b_h) = pair(rc, "button")?;
    for zb in nums(rc, "buttons")? {
        if let Some(at) = ray_to(0.0, zb) {
            let n = c.field_normals(coat, &[at])[0];
            let (v, f) = dome(at + n * (plk + 0.0005), n, b_r, b_h, sides("button", 28.0)?);
            buttons.push((v, f, vec![at], None, true));
        }
    }

    // ---------------------------------------------------------------- the atlas: a block of each colour, so one material
    let names = &p["colours"];
    let hexes: Vec<[f64; 3]> = (0..2)
        .map(|i| hex_linear(names[i].as_str().ok_or("raincoat: two colours")?))
        .collect::<R<_>>()?;
    let mut rgb = vec![];
    for _ in 0..16 {
        rgb.extend((0..32).map(|x| hexes[x / 16]));
    }
    let png = save_image(32, 16, &rgb, num(w, "exposure")?)?;
    let yellow = [0.25, 0.5];
    let blue = [0.75, 0.5];

    // ---------------------------------------------------------------- the skin under the coat
    let body_names: Vec<String> = c
        .body
        .names
        .iter()
        .cloned()
        .chain(["tee_seat".to_string()])
        .collect();
    let find = |n: &str| body_names.iter().position(|x| x == n);
    let feet: Vec<usize> = ["foot_l", "foot_r"]
        .iter()
        .filter_map(|n| find(n))
        .collect();
    let (seat, tee) = (
        find("seat").ok_or("raincoat: no seat bone")?,
        find("tee_seat").ok_or("raincoat: no tee_seat")?,
    );
    let (feet_off, ride) = (g("skirt_feet_off")?, pair(rc, "sit_ride")?);
    // the skin under the coat (as carried), the legs' share taken off the skirt: it hangs from her bottom (`seat`) and, seated,
    // rides on the shirt's own seat bone (`tee_seat`); `to_root` is a share (one a vertex) on `root` instead (the apron)
    let coat_skin = |verts: &[DVec3],
                     skirt_top: f64,
                     to_root: Option<&[f64]>|
     -> (Vec<String>, Vec<Vec<f64>>) {
        let mut names = body_names.clone();
        let mut table = c.body.carry(verts);
        for (row, v) in table.iter_mut().zip(verts) {
            row.push(0.0);
            let skirt = ss(skirt_top + 0.02 - v.z, 0.0, 0.08);
            let u = skirt * feet_off;
            let moved: f64 = feet.iter().map(|&f| row[f]).sum::<f64>() * u;
            for &f in &feet {
                row[f] *= 1.0 - u;
            }
            row[seat] += moved;
            let ahead = ss(c.axis_y(v.z) - v.y, -0.05, 0.2);
            let r = skirt * (ride.1 + (ride.0 - ride.1) * ahead);
            row[tee] = row[seat] * r;
            row[seat] *= 1.0 - r;
        }
        if let Some(root) = to_root {
            for (row, r) in table.iter_mut().zip(root) {
                row.iter_mut().for_each(|x| *x *= 1.0 - r);
                row.push(*r);
            }
            names.push("root".to_string());
        }
        (names, table)
    };

    // ---------------------------------------------------------------- pieces
    let uv_of = |n: usize, at: [f64; 2]| Some(vec![at; n]);
    let mut pieces: Vec<Piece> = vec![];
    let body_piece = |name: &str,
                      o: &Poly,
                      faces: Vec<Vec<usize>>,
                      skirt_top: f64,
                      root: Option<&[f64]>|
     -> Piece {
        let mut pc = Piece::new(name, o.v.clone(), faces, "root", 0);
        pc.uv = uv_of(o.v.len(), yellow);
        let (n, t) = coat_skin(&o.v, skirt_top, root);
        pc.skin = Skin::Blend(n, t);
        pc
    };
    let mut coat_pc = body_piece("coat", &obj, obj.f.clone(), zs_top, None);
    coat_pc.sharp = sharp;
    coat_pc.shell = shell;
    pieces.push(coat_pc);
    pieces.push(body_piece("lining", &lin, lin_faces, zs_top, None));
    if let Some(o) = &apr {
        pieces.push(body_piece("apron", o, o.f.clone(), zs_top, Some(&apr_root)));
    }
    if let Some(o) = &cov {
        pieces.push(body_piece("seat_cover", o, o.f.clone(), -1.0, None));
    }
    let mut sleeves = c.skinned("sleeves", sl.v.clone(), sl.f.clone(), true, 0);
    sleeves.uv = uv_of(sl.v.len(), yellow);
    sleeves.sharp = s_sharp;
    sleeves.shell = s_shell;
    pieces.push(sleeves);
    for (name, o, sh, shell) in &patches {
        let mut pc = body_piece(name, o, o.f.clone(), zs_top, None);
        pc.sharp = sh.clone();
        pc.shell = *shell;
        pieces.push(pc);
    }
    // a tube or button skinned as the coat (or the sleeve) under its centre line, ring by ring
    for (group, arms_kind, name, uv) in [
        (rims, false, "rim", yellow),
        (cuffs, true, "cuff", yellow),
        ([seams, pipes].concat(), false, "seam", yellow),
        (buttons, false, "button", blue),
    ] {
        for (v, f, centre, sides, closed) in group {
            let v: Vec<DVec3> = v.into_iter().map(r32).collect();
            let (names, t) = if arms_kind {
                (c.arm.names.clone(), c.arm.carry(&centre))
            } else {
                coat_skin(&centre, zs_top, None)
            };
            let table: Vec<Vec<f64>> = match sides {
                None => vec![t[0].clone(); v.len()],
                Some(k) => {
                    let mut w: Vec<Vec<f64>> = t.iter().flat_map(|r| vec![r.clone(); k]).collect();
                    if !closed {
                        w.push(t[0].clone());
                        w.push(t[t.len() - 1].clone());
                    }
                    w
                }
            };
            let mut pc = Piece::new(name, v.clone(), f, "root", 0).recalc();
            pc.uv = uv_of(v.len(), uv);
            pc.skin = Skin::Blend(names, table);
            pieces.push(pc);
        }
    }
    Ok((pieces, vec![("atlas", png)]))
}
