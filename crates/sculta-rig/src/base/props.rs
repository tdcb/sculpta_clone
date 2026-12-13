//! The held props (a glass and its water, a bowl with food, utensils and a bite, a vitamin capsule, a cookie with its crumbs
//! and its halves), each built upright round its bone from the document's constants: bmesh-style primitives (`prim.rs`), lathes,
//! the cookie's profile and the halves' ragged outlines with their bite cuts. A prop that is hidden has its basis shrunk to a
//! thousandth of its size round its centre and a `show` target that restores it; every prop has the body weight's `slim` and
//! `chubby` targets (it rides its palm: the palms' prewarp moves it), some a bite target on top.
use super::body::f32v;
use super::prim::{euler, scale, translate, Soup};
use super::scene::Part;
use super::weights::Frame;
use super::{num, nums, v3, R};
use crate::sdf::{weight_prewarp, Part as BodyPart, Shape};
use glam::{DMat3, DVec2, DVec3};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::f64::consts::PI;

pub struct Out {
    pub parts: Vec<Part>,
    /// glTF materials; a part's slots refer to them from `first_material` on.
    pub materials: Vec<Value>,
}

type Profile = Vec<(String, Vec<(f64, f64)>)>;
type Outline = (Vec<DVec2>, Vec<bool>);

fn arc(cx: f64, cz: f64, rx: f64, rz: f64, start: f64, end: f64, steps: usize) -> Vec<(f64, f64)> {
    (0..=steps)
        .map(|i| {
            let a = (start + (end - start) * i as f64 / steps as f64).to_radians();
            (cx + rx * a.cos(), cz + rz * a.sin())
        })
        .collect()
}

fn span(a: f64, b: f64, steps: usize) -> Vec<f64> {
    (0..=steps)
        .map(|i| a + (b - a) * i as f64 / steps as f64)
        .collect()
}

fn named(n: &str, p: Vec<(f64, f64)>) -> (String, Vec<(f64, f64)>) {
    (n.to_string(), p)
}

/// The glass's profile sections (cup, water): `glass_cup` and `water`.
fn glass_profiles(g: &Value) -> R<(Profile, Profile)> {
    let (h, rt, rb, t) = (
        num(g, "height")?,
        num(g, "top_r")?,
        num(g, "bottom_r")?,
        num(g, "wall")?,
    );
    let (base, f, fi, gap) = (
        num(g, "base")?,
        num(g, "fillet")?,
        num(g, "inner_fillet")?,
        num(g, "gap")?,
    );
    let (steps, wsteps) = (
        crate::fit::size(num(g, "arc_steps")?, "arc_steps")?,
        crate::fit::size(num(g, "water_steps")?, "water_steps")?,
    );
    let outer = |z: f64| rb + (rt - rb) * z / h;
    let inner = |z: f64| {
        let corner = base + fi;
        if z >= corner {
            outer(z) - t
        } else {
            let cx = outer(corner) - t - fi;
            cx + (fi * fi - (corner - z).powi(2)).max(0.0).sqrt()
        }
    };
    let (lip, corner) = (h - t / 2.0, base + fi);
    let mut b = vec![(0.0, 0.0)];
    b.extend(arc(outer(0.0) - f, f, f, f, -90.0, 0.0, steps));
    b.push((outer(base), base));
    let mut i: Vec<(f64, f64)> = span(lip, corner, steps)
        .into_iter()
        .map(|z| (inner(z), z))
        .collect();
    i.extend(arc(
        outer(corner) - t - fi,
        corner,
        fi,
        fi,
        0.0,
        -90.0,
        steps,
    ));
    i.push((0.0, base));
    let cup = vec![
        named("glass_base", b),
        named(
            "glass",
            span(base, lip, steps)
                .into_iter()
                .map(|z| (outer(z), z))
                .collect(),
        ),
        named(
            "glass_rim",
            arc(
                outer(lip) - t / 2.0,
                lip,
                t / 2.0,
                t / 2.0,
                0.0,
                180.0,
                steps,
            ),
        ),
        named("glass_inner", i),
    ];
    let (top, bottom) = (h * num(g, "level")?, base + gap);
    let mut w = vec![(0.0, bottom)];
    w.extend(
        span(bottom, top, wsteps)
            .into_iter()
            .map(|z| (inner(z) - gap, z)),
    );
    Ok((
        cup,
        vec![named("water", w), named("water_top", vec![(0.0, top)])],
    ))
}

fn bowl_profile(b: &Value) -> R<Profile> {
    let (foot, rim, h, wall) = (
        num(b, "foot")?,
        num(b, "rim")?,
        num(b, "height")?,
        num(b, "wall")?,
    );
    let (base, q) = (
        num(b, "base")?,
        crate::fit::size(num(b, "quarter_steps")?, "quarter_steps")?,
    );
    let quarter: Vec<f64> = (0..=q)
        .map(|k| (90.0 * k as f64 / q as f64).to_radians())
        .collect();
    let mut outer = vec![
        (0.0, 0.0),
        (foot - num(b, "foot_skirt")?, 0.0),
        (foot, num(b, "foot_lip")?),
    ];
    outer.extend(quarter.iter().map(|a| {
        (
            foot + (rim - foot) * a.sin(),
            base + (h - base) * (1.0 - a.cos()),
        )
    }));
    let mut inner: Vec<(f64, f64)> = quarter
        .iter()
        .rev()
        .map(|a| {
            (
                foot - wall + (rim - foot) * a.sin(),
                base + wall + (h - base - wall) * (1.0 - a.cos()),
            )
        })
        .collect();
    inner.push((0.0, base + wall));
    Ok(vec![
        named("bowl", outer),
        named(
            "bowl_rim",
            arc(
                rim - wall / 2.0,
                h,
                wall / 2.0,
                wall / 2.0,
                0.0,
                180.0,
                crate::fit::size(num(b, "rim_arc_steps")?, "rim_arc_steps")?,
            ),
        ),
        named("bowl_inner", inner),
    ])
}

fn vitamin_profile(v: &Value) -> R<Profile> {
    let (r, b, h, rings) = (
        num(v, "r")?,
        num(v, "band")?,
        num(v, "band_h")?,
        crate::fit::size(num(v, "cap_rings")?, "cap_rings")?,
    );
    let cap = num(v, "length")? / 2.0 - r;
    let mut orange = arc(0.0, -cap, r, r, -90.0, 0.0, rings);
    orange.push((r, -h));
    let mut yellow = vec![(r, h)];
    yellow.extend(arc(0.0, cap, r, r, 0.0, 90.0, rings));
    Ok(vec![
        named("vitamin_orange", orange),
        named(
            "vitamin_band",
            vec![(r, -h), (r + b, -h * 0.5), (r + b, h * 0.5), (r, h)],
        ),
        named("vitamin_yellow", yellow),
    ])
}

/// The captured profile named `what`, or `<prefix>_<what>` (the dump names profiles by the part that owns them).
fn profile<'a>(tw: &'a Value, what: &str) -> &'a Value {
    let p = &tw["profiles"];
    p.as_object()
        .and_then(|o| {
            o.iter()
                .find(|(k, _)| *k == what || k.ends_with(&format!("_{what}")))
        })
        .map_or(&Value::Null, |(_, v)| v)
}

fn same_profile(got: &Profile, want: &Value, what: &str) -> R<()> {
    let w = want
        .as_array()
        .ok_or_else(|| format!("props.tripwires.profiles.{what} missing"))?;
    let ok = w.len() == got.len()
        && w.iter().zip(got).all(|(w, (name, pts))| {
            w[0].as_str() == Some(name)
                && w[1].as_array().is_some_and(|a| {
                    a.len() == pts.len()
                        && a.iter().zip(pts).all(|(q, p)| {
                            let q: Vec<f64> = q
                                .as_array()
                                .map(|q| q.iter().filter_map(Value::as_f64).collect())
                                .unwrap_or_default();
                            q.len() == 2 && (q[0] - p.0).abs() < 1e-9 && (q[1] - p.1).abs() < 1e-9
                        })
                })
        });
    if ok {
        Ok(())
    } else {
        Err(format!("tripwire: the {what} profile differs from the dump's: the dump and sculta-rig's props are out of step"))
    }
}

// ---------------------------------------------------------------- the cookie's halves

struct Share {
    r: f64,
    h: f64,
    crust: f64,
    segments: usize,
    rings: Vec<f64>,
    chip: (f64, f64, f64),
    chips: Vec<(f64, f64)>,
    chip_u: usize,
    chip_v: usize,
    chip_in: f64,
}

fn pt(v: &Value) -> R<DVec2> {
    let a = crate::fit::need(nums(&json!({"p": v}), "p")?, 2, "p")?;
    Ok(DVec2::new(a[0], a[1]))
}

/// The first `N` entries of a list of numbers: a short list or a non-number is an error, not a zero.
fn triple<const N: usize>(t: &Value, what: &str) -> R<[f64; N]> {
    let a = t
        .as_array()
        .filter(|a| a.len() >= N)
        .ok_or_else(|| format!("props.{what}: an entry needs {N} numbers"))?;
    let mut o = [0.0; N];
    for (o, x) in o.iter_mut().zip(a) {
        *o = x
            .as_f64()
            .ok_or_else(|| format!("props.{what}: an entry has a non-number"))?;
    }
    Ok(o)
}

fn outline_of(v: &Value) -> R<Outline> {
    let pts = v[0]
        .as_array()
        .ok_or("props: outline points")?
        .iter()
        .map(pt)
        .collect::<R<Vec<_>>>()?;
    let flags = v[1]
        .as_array()
        .ok_or("props: outline flags")?
        .iter()
        .map(|b| {
            b.as_bool()
                .ok_or("props: an outline flag is not true or false")
        })
        .collect::<Result<_, _>>()?;
    Ok((pts, flags))
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
        .collect()
}

/// `share_outlines`: the right and left halves' outlines (points, crust flags).
fn share_outlines(s: &Value) -> R<(Outline, Outline)> {
    let c = &s["cookie"];
    let (r, seg) = (
        num(c, "r")?,
        crate::fit::size(num(c, "segments")?, "segments")?,
    );
    let brk = &s["break_"];
    let (top, bottom, jag) = (
        brk[0].as_f64().ok_or("share.break_")?,
        brk[1].as_f64().ok_or("share.break_")?,
        nums(&json!({"j": brk[2]}), "j")?,
    );
    let arc = |a0: f64, a1: f64| -> R<Vec<DVec2>> {
        let n = 2.max(
            crate::fit::size(
                ((a1 - a0).abs() / (360.0 / seg as f64)).ceil(),
                "share.break_ arc points",
            )? + 1,
        );
        Ok(linspace(a0, a1, n)
            .into_iter()
            .map(|a| DVec2::new(r * a.to_radians().cos(), r * a.to_radians().sin()))
            .collect())
    };
    let (pt, pb) = (arc(top, top)?[0], arc(bottom, bottom)?[0]);
    let d = pb - pt;
    let across = DVec2::new(-d.y, d.x) / d.length();
    let ragged: Vec<DVec2> = jag
        .iter()
        .enumerate()
        .map(|(j, dj)| pt + d * (j + 1) as f64 / (jag.len() + 1) as f64 + across * r * dj)
        .collect();
    let right = arc(bottom, top + 360.0)?;
    let left = arc(top, bottom)?;
    let flags = |a: usize, b: usize| [vec![true; a], vec![false; b]].concat();
    let mut rp = right.clone();
    rp.extend(&ragged);
    let mut lp = left.clone();
    lp.extend(ragged.iter().rev());
    Ok((
        (rp, flags(right.len(), ragged.len())),
        (lp, flags(left.len(), ragged.len())),
    ))
}

fn inside_outline(p: DVec2, outline: &[DVec2]) -> bool {
    let mut hit = false;
    for i in 0..outline.len() {
        let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
        if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y) {
            hit = !hit;
        }
    }
    hit
}

/// `bite_outline`: an outline cut by a round bite, (what is left, the bitten piece).
fn bite_outline(o: &Outline, centre: DVec2, radius: f64, s: &Value) -> R<(Outline, Outline)> {
    let (teeth, deg, gap, reach) = (
        num(s, "teeth")?,
        num(s, "arc_deg")?,
        num(s, "bite_gap")?,
        num(&s["cookie"], "crust")?,
    );
    let (p, crust) = (&o.0, &o.1);
    let n = p.len();
    let inside: Vec<bool> = p.iter().map(|q| (*q - centre).length() < radius).collect();
    let start = inside
        .iter()
        .position(|&x| !x)
        .ok_or("bite: it swallows the outline")?;
    let order: Vec<usize> = (0..n).map(|i| (start + i) % n).collect();
    let i_in = (0..n)
        .find(|&i| inside[order[i]])
        .ok_or("bite: it misses the outline")?;
    let i_out = (i_in..n)
        .find(|&i| !inside[order[i]])
        .ok_or("bite: it never leaves the outline")?;
    if (i_out..n).any(|i| inside[order[i]]) {
        return Err("the bite crosses the outline more than twice".into());
    }
    let cross = |a: DVec2, b: DVec2| -> R<DVec2> {
        let (d, f) = (b - a, a - centre);
        let (qa, qb, qc) = (d.dot(d), 2.0 * f.dot(d), f.dot(f) - radius * radius);
        let disc = (qb * qb - 4.0 * qa * qc).sqrt();
        [-1.0, 1.0]
            .iter()
            .map(|s| (-qb + s * disc) / (2.0 * qa))
            .find(|r| (-1e-9..=1.0 + 1e-9).contains(r))
            .map(|r| a + d * r)
            .ok_or_else(|| "bite: no crossing".to_string())
    };
    let a = cross(p[order[i_in - 1]], p[order[i_in]])?;
    let b = cross(p[order[i_out - 1]], p[order[i_out]])?;
    let ang = |q: DVec2| (q - centre).y.atan2((q - centre).x);
    let (ta, tb) = (ang(a), ang(b));
    let modp = |x: f64| x.rem_euclid(2.0 * PI);
    if deg.is_nan() || deg <= 0.0 {
        return Err("share.arc_deg: needs a positive angle".into());
    }
    let arcs: Vec<Vec<DVec2>> = [1.0, -1.0]
        .iter()
        .map(|&dir| -> R<Vec<DVec2>> {
            let sp = if dir > 0.0 {
                modp(tb - ta)
            } else {
                -modp(ta - tb)
            };
            let k = 3.max(crate::fit::size(
                sp.abs() / deg.to_radians(),
                "share.arc_deg bite points",
            )?);
            Ok((1..k)
                .map(|i| {
                    let u = i as f64 / k as f64;
                    let r = radius * (1.0 - 0.06 * (u * PI * teeth).sin().abs());
                    centre + DVec2::new((ta + sp * u).cos(), (ta + sp * u).sin()) * r
                })
                .collect())
        })
        .collect::<R<_>>()?;
    let edge = if inside_outline(arcs[0][arcs[0].len() / 2], p) {
        &arcs[0]
    } else {
        &arcs[1]
    };
    let out_run: Vec<usize> = order[i_out..]
        .iter()
        .chain(&order[..i_in])
        .copied()
        .collect();
    let in_run = &order[i_in..i_out];
    let mut rest = (
        out_run.iter().map(|&i| p[i]).collect::<Vec<_>>(),
        out_run.iter().map(|&i| crust[i]).collect::<Vec<_>>(),
    );
    rest.0.push(a);
    rest.0.extend(edge);
    rest.0.push(b);
    rest.1.extend(vec![false; edge.len() + 2]);
    let off = |q: DVec2| q + (centre - q) / (centre - q).length() * gap;
    let mut bit = (vec![off(a)], vec![false]);
    bit.0.extend(in_run.iter().map(|&i| p[i]));
    bit.1.extend(in_run.iter().map(|&i| crust[i]));
    bit.0.push(off(b));
    bit.0.extend(edge.iter().rev().map(|&q| off(q)));
    bit.1.extend(vec![false; edge.len() + 2]);
    // a rim point nearer to where the bite meets the rim than the rim's rounding is deep stands for the corner
    let near = |q: DVec2| (q - a).length().min((q - b).length()) < reach;
    let keep = |piece: Outline| -> Outline {
        let k: Vec<usize> = (0..piece.0.len())
            .filter(|&i| !(piece.1[i] && near(piece.0[i])))
            .collect();
        (
            k.iter().map(|&i| piece.0[i]).collect(),
            k.iter().map(|&i| piece.1[i]).collect(),
        )
    };
    Ok((keep(rest), keep(bit)))
}

fn same_outline(got: &Outline, want: &Value, what: &str) -> R<()> {
    let w = outline_of(want)?;
    if w.0.len() == got.0.len()
        && w.1 == got.1
        && w.0
            .iter()
            .zip(&got.0)
            .all(|(a, b)| (*a - *b).length() < 1e-9)
    {
        Ok(())
    } else {
        Err(format!("tripwire: the cookie's {what} differs from the dump's: the dump and sculta-rig's props are out of step"))
    }
}

/// `cookie_slab`: a slab of cookie from an outline (x, z), slots 0 face, 1 round rim, 2 broken wall, 3 chips. Returns its verts.
fn slab(soup: &mut Soup, o: &Outline, k: &Share, caps: &Value) -> R<Vec<usize>> {
    let (p, crust) = (&o.0, &o.1);
    let n = p.len();
    let inward: Vec<DVec2> = (0..n)
        .map(|i| {
            let t = (p[(i + 1) % n] - p[(i + n - 1) % n]).normalize();
            DVec2::new(-t.y, t.x)
        })
        .collect();
    let mut rings: Vec<Vec<usize>> = vec![];
    for a in k.rings.iter().map(|a| a.to_radians()) {
        rings.push(
            (0..n)
                .map(|i| {
                    let d = if crust[i] {
                        k.crust * (1.0 - a.cos())
                    } else {
                        0.0
                    };
                    let q = p[i] + inward[i] * d;
                    soup.vert(DVec3::new(q.x, k.h / 2.0 * a.sin(), q.y))
                })
                .collect(),
        );
    }
    for j in 0..rings.len() - 1 {
        for i in 0..n {
            let i2 = (i + 1) % n;
            let wall = !(crust[i] && crust[i2]);
            soup.face(
                vec![rings[j][i], rings[j + 1][i], rings[j + 1][i2], rings[j][i2]],
                if wall { 2 } else { 1 },
                wall,
            );
        }
    }
    // the caps are the host's own triangles (`bmesh.ops.triangulate`), some wound the other way on the concave outlines
    for (side, ring) in [("front", &rings[0]), ("back", &rings[rings.len() - 1])] {
        let tris = caps[side].as_array().ok_or("props.caps: no triangles")?;
        if tris.len() + 2 != n {
            return Err("props.caps: a cap needs n - 2 triangles".into());
        }
        for t in tris {
            let i = |j: usize| {
                t[j].as_u64()
                    .map(|x| x as usize)
                    .filter(|&x| x < n)
                    .ok_or("props.caps: bad index")
            };
            soup.face(vec![ring[i(0)?], ring[i(1)?], ring[i(2)?]], 0, false);
        }
    }
    let mut made: Vec<usize> = rings.concat();
    let (rx, rz, out) = k.chip;
    for &(cx, cz) in &k.chips {
        let (x, z) = (cx * k.r, cz * k.r);
        if inside_outline(DVec2::new(x, z), p) {
            let first = soup.verts.len();
            soup.uvsphere(
                k.chip_u,
                k.chip_v,
                1.0,
                translate(DVec3::new(x, -k.h / 2.0 + k.chip_in, z))
                    * scale(DVec3::new(rx, out, rz)),
                3,
                false,
            );
            made.extend(first..soup.verts.len());
        }
    }
    Ok(made)
}

/// `cookie_bitten`: cookie points (round its centre, full size) with its first `n` bites taken.
fn cookie_bitten(c: &Value, co: &[DVec3], n: usize) -> R<Vec<DVec3>> {
    let (d, thick, edge, out_by) = (
        num(c, "d")?,
        num(c, "thick")?,
        num(c, "edge")?,
        num(c, "bite_out")?,
    );
    let r = d / 2.0;
    let half = |x: f64| {
        thick / 2.0
            * (1.0 - (x / r).clamp(0.0, 1.0).powf(edge))
                .clamp(0.0, 1.0)
                .powf(1.0 / edge)
    };
    let mut out = co.to_vec();
    for b in c["bites"]
        .as_array()
        .ok_or("props.cookie.bites")?
        .iter()
        .take(n)
    {
        let (angle, radius) = (
            b[0].as_f64().ok_or("bite angle")?,
            b[1].as_f64().ok_or("bite radius")?,
        );
        let a = angle.to_radians();
        let centre = DVec2::new(a.sin(), a.cos()) * (r + out_by);
        let zero = (-centre.y).atan2(-centre.x);
        for p in out.iter_mut() {
            let dv = DVec2::new(p.x, p.z) - centre;
            let dist = dv.length().max(1e-9);
            let turn = dv.y.atan2(dv.x) - zero;
            let e = radius * (1.0 - 0.07 * (2.5 * turn).cos().abs());
            if dist < e {
                let xz = centre + dv / dist * e;
                let h = half(xz.length());
                (p.x, p.z) = (xz.x, xz.y);
                p.y = p.y.clamp(-h, h);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- assembly

struct Build<'a> {
    doc: &'a Value,
    /// global material index by name
    mats: HashMap<String, usize>,
    /// body weight (-1, +1) x palm (0, 1): how far the palm's joint moves, model units
    moves: [[DVec3; 2]; 2],
    at: DVec3,
}

impl Build<'_> {
    /// The mesh as a part: positions moved by `at` (single precision, as the host stores them), basis shrunk when the part is
    /// hidden, `slim` / `chubby` after the palm's move, then `show` and the `extra` targets (absolute positions from `full`).
    fn part(
        &self,
        key: &str,
        soup: Soup,
        slots: &[String],
        extra: impl Fn(&[DVec3]) -> Vec<(String, Vec<DVec3>)>,
    ) -> R<Part> {
        let p = &self.doc["props"]["parts"][key];
        let name = p["name"]
            .as_str()
            .ok_or_else(|| format!("props.parts.{key}.name"))?;
        let bone = p["bone"]
            .as_str()
            .ok_or_else(|| format!("props.parts.{key}.bone"))?;
        let show = match &p["show"] {
            Value::Null => true,
            s => s
                .as_bool()
                .ok_or_else(|| format!("props.parts.{key}.show is not true or false"))?,
        };
        let full: Vec<DVec3> = soup
            .verts
            .iter()
            .map(|&v| f32v(f32v(v) + self.at))
            .collect();
        let hidden = num(&self.doc["props"], "hidden")?;
        let basis: Vec<DVec3> = if show {
            let c = full.iter().sum::<DVec3>() / full.len() as f64;
            full.iter().map(|&v| f32v(c + (v - c) * hidden)).collect()
        } else {
            full.clone()
        };
        match &p["hand"] {
            Value::Number(n) if !matches!(n.as_u64(), Some(0 | 1)) => {
                return Err(format!("props: hand {n} is not 0 or 1"))
            }
            Value::Number(_) | Value::Null => {}
            Value::String(s) if s == "both" || s == "none" => {}
            h => {
                return Err(format!(
                    "props.parts.{key}.hand {h} is not 0, 1, \"both\" or \"none\""
                ))
            }
        }
        let hand = |w: usize| -> DVec3 {
            match &p["hand"] {
                Value::Number(n) => self.moves[w][n.as_u64().unwrap_or(0) as usize],
                Value::String(s) if s == "both" => (self.moves[w][0] + self.moves[w][1]) / 2.0,
                _ => DVec3::ZERO,
            }
        };
        let mut targets: Vec<(String, Vec<DVec3>)> = ["slim", "chubby"]
            .iter()
            .enumerate()
            .map(|(w, n)| {
                (
                    n.to_string(),
                    basis.iter().map(|&v| f32v(v + hand(w))).collect(),
                )
            })
            .collect();
        if show {
            targets.push(("show".into(), full.clone()));
        }
        for (n, abs) in extra(&full) {
            // a target is the basis moved by what it moves the full-size mesh
            targets.push((
                n,
                basis
                    .iter()
                    .zip(&abs)
                    .zip(&full)
                    .map(|((&b, &a), &f)| f32v(b + (a - f)))
                    .collect(),
            ));
        }
        let slot_ids = slots
            .iter()
            .map(|s| {
                self.mats
                    .get(s)
                    .copied()
                    .ok_or_else(|| format!("props: no material '{s}'"))
            })
            .collect::<R<Vec<_>>>()?;
        Ok(Part {
            name: name.to_string(),
            weights: vec![vec![1.0]; basis.len()],
            verts: basis,
            faces: soup.faces,
            bones: vec![bone.to_string()],
            targets,
            material: slot_ids[0],
            slots: slot_ids,
            face_slot: soup.slot,
            flat: soup.flat,
            ..Default::default()
        })
    }
}

fn material_json(m: &Value) -> R<Value> {
    let c = crate::fit::need(nums(m, "colour")?, 3, "colour")?;
    let (alpha, glow) = (num(m, "alpha")?, num(m, "glow")?);
    let mut pbr = serde_json::Map::new();
    if c.iter().any(|x| (x - 1.0).abs() > 1e-6) || alpha != 1.0 {
        pbr.insert(
            "baseColorFactor".into(),
            json!([c[0] as f32, c[1] as f32, c[2] as f32, alpha as f32]),
        );
    }
    pbr.insert("metallicFactor".into(), json!(0));
    pbr.insert("roughnessFactor".into(), json!(num(m, "roughness")? as f32));
    let mut out = json!({"name": m["name"], "pbrMetallicRoughness": pbr});
    if alpha < 1.0 {
        out["alphaMode"] = json!(if alpha == 0.0 { "MASK" } else { "BLEND" });
    }
    if glow > 0.0 {
        out["emissiveFactor"] = json!([
            (c[0] * glow) as f32,
            (c[1] * glow) as f32,
            (c[2] * glow) as f32
        ]);
    }
    Ok(out)
}

/// Builds the props of `doc["props"]` (nothing when it is empty).
pub fn build(doc: &Value, shape: &Shape, frame: &Frame, first_material: usize) -> R<Out> {
    let d = &doc["props"];
    if d.is_null() || d.as_object().is_some_and(|o| o.is_empty()) {
        return Ok(Out {
            parts: vec![],
            materials: vec![],
        });
    }
    let list = d["materials"].as_array().ok_or("props.materials")?;
    let materials = list.iter().map(material_json).collect::<R<Vec<_>>>()?;
    let mats: HashMap<String, usize> = list
        .iter()
        .enumerate()
        .map(|(i, m)| {
            (
                m["name"].as_str().unwrap_or("").to_string(),
                first_material + i,
            )
        })
        .collect();
    let tw = &d["tripwires"];
    let strs = |names: &[&str]| -> Vec<String> { names.iter().map(|s| s.to_string()).collect() };

    // ---- where the palms are, and how far they move with the body's weight
    let palms = [v3(&d["palms"]["l"])?, v3(&d["palms"]["r"])?];
    let mut moves = [[DVec3::ZERO; 2]; 2];
    for (wi, w) in [-1.0, 1.0].into_iter().enumerate() {
        let moved = weight_prewarp(shape, &palms, w, &BodyPart::ALL);
        for h in 0..2 {
            moves[wi][h] = (moved[h] - palms[h]) * frame.scale;
        }
    }
    let g = &d["glass"];
    let (gscale, grip, gh) = (num(g, "scale")?, num(g, "grip")?, num(g, "height")?);
    let at =
        f32v(f32v(frame.to_model(v3(&d["mid"])?)) - f32v(DVec3::new(0.0, 0.0, grip * gh * gscale)));
    let b = Build {
        doc,
        mats,
        moves,
        at,
    };
    let none = |_: &[DVec3]| -> Vec<(String, Vec<DVec3>)> { vec![] };
    let mut parts = vec![];

    // ---- the glass and its water: scaled, resting between the palms
    let (cup, water) = glass_profiles(g)?;
    same_profile(&cup, profile(tw, "glass"), "glass")?;
    same_profile(&water, profile(tw, "water"), "water")?;
    let seg = crate::fit::size(num(g, "segments")?, "segments")?;
    for (key, prof) in [("glass", &cup), ("water", &water)] {
        let (mut soup, slots) = Soup::lathe(prof, seg);
        for v in soup.verts.iter_mut() {
            *v *= gscale;
        }
        parts.push(b.part(key, soup, &slots, none)?);
    }

    // ---- the meal: bowl with its food, spoon, chopsticks, a bite
    let bw = &d["bowl"];
    let sections = bowl_profile(bw)?;
    same_profile(&sections, profile(tw, "bowl"), "bowl")?;
    let (mut soup, mut slots) = Soup::lathe(
        &sections,
        crate::fit::size(num(bw, "segments")?, "segments")?,
    );
    slots.extend(strs(&["rice", "chicken", "broccoli", "carrot"]));
    let (rim, wall, h) = (num(bw, "rim")?, num(bw, "wall")?, num(bw, "height")?);
    let f = &bw["food"];
    let mound = (
        rim - wall - num(f, "inset")?,
        num(f, "height")?,
        h - num(f, "centre_below_rim")?,
    );
    let on_rice = |x: f64, y: f64, lift: f64| {
        let r2 = ((x * x + y * y) / (mound.0 * mound.0)).min(1.0);
        translate(DVec3::new(
            x,
            y,
            mound.2 + mound.1 * (1.0 - r2).sqrt() + lift,
        ))
    };
    soup.uvsphere(
        crate::fit::size(num(f, "u")?, "u")?,
        crate::fit::size(num(f, "v")?, "v")?,
        1.0,
        translate(DVec3::new(0.0, 0.0, mound.2)) * scale(DVec3::new(mound.0, mound.0, mound.1)),
        3,
        false,
    );
    let cs = crate::fit::need(nums(f, "chicken_scale")?, 3, "chicken_scale")?;
    for t in f["chicken"].as_array().ok_or("food.chicken")? {
        let [x, y, turn] = triple(t, "food.chicken")?;
        let m = on_rice(x, y, num(f, "chicken_lift")?)
            * euler(num(f, "chicken_euler")?, 0.0, turn.to_radians())
            * scale(DVec3::new(cs[0], cs[1], cs[2]));
        soup.cube(1.0, m, 4, true);
    }
    for t in f["broccoli"].as_array().ok_or("food.broccoli")? {
        let [x, y, r] = triple(t, "food.broccoli")?;
        let m = on_rice(x, y, r * num(f, "broccoli_lift")?)
            * scale(DVec3::new(r, r, r * num(f, "broccoli_squash")?));
        soup.uvsphere(
            crate::fit::size(num(f, "broccoli_u")?, "broccoli_u")?,
            crate::fit::size(num(f, "broccoli_v")?, "broccoli_v")?,
            1.0,
            m,
            5,
            false,
        );
    }
    let ce = crate::fit::need(nums(f, "carrot_euler")?, 2, "carrot_euler")?;
    for t in f["carrot"].as_array().ok_or("food.carrot")? {
        let [x, y, turn] = triple(t, "food.carrot")?;
        soup.cube(
            num(f, "carrot_size")?,
            on_rice(x, y, num(f, "carrot_lift")?) * euler(ce[0], ce[1], turn.to_radians()),
            6,
            true,
        );
    }
    parts.push(b.part("bowl", soup, &slots, none)?);

    let sp = &d["spoon"];
    let (hr, head, grip_at) = (
        num(sp, "handle_r")?,
        crate::fit::need(nums(sp, "head")?, 3, "spoon.head")?,
        num(sp, "grip")?,
    );
    let head_z = num(sp, "length")? - grip_at - head[2];
    let handle = head_z - head[2] * num(sp, "head_back")? + grip_at;
    let mut soup = Soup::default();
    soup.cone(
        crate::fit::size(num(sp, "cone_segments")?, "cone_segments")?,
        hr,
        hr * num(sp, "handle_end")?,
        handle,
        translate(DVec3::new(0.0, 0.0, -grip_at + handle / 2.0)),
        0,
        false,
    );
    soup.uvsphere(
        crate::fit::size(num(sp, "ball_u")?, "ball_u")?,
        crate::fit::size(num(sp, "ball_v")?, "ball_v")?,
        hr,
        translate(DVec3::new(0.0, 0.0, -grip_at)),
        0,
        false,
    );
    soup.uvsphere(
        crate::fit::size(num(sp, "head_u")?, "head_u")?,
        crate::fit::size(num(sp, "head_v")?, "head_v")?,
        1.0,
        translate(DVec3::new(0.0, 0.0, head_z)) * scale(DVec3::new(head[0], head[1], head[2])),
        0,
        false,
    );
    parts.push(b.part("spoon", soup, &strs(&["spoon"]), none)?);

    let ch = &d["chopsticks"];
    let (len, cgrip, cr, spread) = (
        num(ch, "length")?,
        num(ch, "grip")?,
        crate::fit::need(nums(ch, "r")?, 2, "chopsticks.r")?,
        crate::fit::need(nums(ch, "spread")?, 2, "chopsticks.spread")?,
    );
    let tip_z = len - cgrip;
    let mut soup = Soup::default();
    for side in [-1.0, 1.0] {
        let first = soup.cone(
            crate::fit::size(num(ch, "segments")?, "segments")?,
            cr[0],
            cr[1],
            len,
            translate(DVec3::new(0.0, 0.0, (tip_z - cgrip) / 2.0)),
            0,
            false,
        );
        for v in first..soup.verts.len() {
            let share = (soup.verts[v].z + cgrip) / len;
            soup.verts[v].x += side * (spread[0] + (spread[1] - spread[0]) * share) / 2.0;
        }
    }
    parts.push(b.part("chopsticks", soup, &strs(&["chopsticks"]), none)?);

    let bt = &d["bite"];
    let (r, s3, at3, e3) = (
        num(bt, "r")?,
        crate::fit::need(nums(bt, "sphere_scale")?, 3, "bite.sphere_scale")?,
        crate::fit::need(nums(bt, "cube_at")?, 3, "bite.cube_at")?,
        crate::fit::need(nums(bt, "cube_euler")?, 3, "bite.cube_euler")?,
    );
    let mut soup = Soup::default();
    soup.uvsphere(
        crate::fit::size(num(bt, "sphere_u")?, "sphere_u")?,
        crate::fit::size(num(bt, "sphere_v")?, "sphere_v")?,
        1.0,
        scale(DVec3::new(r * s3[0], r * s3[1], r * s3[2])),
        0,
        false,
    );
    soup.cube(
        num(bt, "cube_size")?,
        translate(DVec3::new(at3[0], at3[1], at3[2])) * euler(e3[0], e3[1], e3[2]),
        1,
        true,
    );
    parts.push(b.part("bite", soup, &strs(&["rice", "carrot"]), none)?);

    // ---- the vitamin
    let vit = &d["vitamin"];
    let sections = vitamin_profile(vit)?;
    same_profile(&sections, profile(tw, "vitamin"), "vitamin")?;
    let (soup, slots) = Soup::lathe(
        &sections,
        crate::fit::size(num(vit, "segments")?, "segments")?,
    );
    parts.push(b.part("vitamin", soup, &slots, none)?);

    // ---- the cookie, its bites and its crumbs
    let ck = &d["cookie"];
    let (cd, thick, edge, seg) = (
        num(ck, "d")?,
        num(ck, "thick")?,
        num(ck, "edge")?,
        crate::fit::size(num(ck, "segments")?, "segments")?,
    );
    let rc = cd / 2.0;
    if seg < 3 {
        return Err("props.cookie.segments: needs at least 3".into());
    }
    // a negative thickness inverts the bite's clamp bounds
    if thick.is_nan() || thick < 0.0 {
        return Err("props.cookie.thick: must not be negative".into());
    }
    let phis = nums(ck, "phis")?;
    if phis.len() < 3 {
        return Err("props.cookie.phis: needs at least 3 angles".into());
    }
    let ring: Vec<(f64, f64)> = phis
        .iter()
        .map(|p| {
            let (s, c) = (p.to_radians().sin(), p.to_radians().cos());
            (
                rc * s.powf(2.0 / edge),
                -thick / 2.0 * c.abs().powf(2.0 / edge).copysign(c),
            )
        })
        .collect();
    let want = nums(
        &json!({"r": tw["ring"].as_array().map(|a| a.iter().flat_map(|p| p.as_array().cloned().unwrap_or_default()).collect::<Vec<_>>())}),
        "r",
    )?;
    if ring
        .iter()
        .flat_map(|p| [p.0, p.1])
        .zip(&want)
        .any(|(a, b)| (a - b).abs() > 1e-9)
        || want.len() != ring.len() * 2
    {
        return Err("tripwire: the cookie's profile differs from the dump's: the dump and sculta-rig's props are out of step".into());
    }
    // the rim slot's rows: 3 and 7 when the key is left out
    let (rim_lo, rim_hi) = if ck["rim_rows"].is_null() {
        (3, 7)
    } else {
        let r = triple::<2>(&ck["rim_rows"], "cookie.rim_rows")?;
        (
            crate::fit::size(r[0], "cookie.rim_rows")?,
            crate::fit::size(r[1], "cookie.rim_rows")?,
        )
    };

    let mut soup = Soup::default();
    let mut rows: Vec<Vec<usize>> = vec![];
    for (k, &(r, y)) in ring.iter().enumerate() {
        if k == 0 || k == ring.len() - 1 {
            rows.push(vec![soup.vert(DVec3::new(0.0, y, 0.0))]);
        } else {
            rows.push(
                (0..seg)
                    .map(|j| {
                        let a = 2.0 * PI * j as f64 / seg as f64;
                        soup.vert(DVec3::new(r * a.sin(), y, r * a.cos()))
                    })
                    .collect(),
            );
        }
    }
    for k in 0..rows.len() - 1 {
        let (a, bb) = (&rows[k], &rows[k + 1]);
        let slot = usize::from((rim_lo..=rim_hi).contains(&k));
        for j in 0..seg {
            let j1 = (j + 1) % seg;
            let f = if a.len() == 1 {
                vec![a[0], bb[j1], bb[j]]
            } else if bb.len() == 1 {
                vec![a[j], a[j1], bb[0]]
            } else {
                vec![a[j], a[j1], bb[j1], bb[j]]
            };
            soup.face(f, slot, false);
        }
    }
    let chip = crate::fit::need(nums(ck, "chip")?, 3, "chip")?;
    for c in ck["chips"].as_array().ok_or("cookie.chips")? {
        let [x, z] = triple(c, "cookie.chips")?;
        soup.uvsphere(
            crate::fit::size(num(ck, "chip_u")?, "chip_u")?,
            crate::fit::size(num(ck, "chip_v")?, "chip_v")?,
            1.0,
            translate(DVec3::new(x * rc, -thick / 2.0, z * rc))
                * scale(DVec3::new(chip[0], chip[2], chip[1])),
            2,
            false,
        );
    }
    soup.outward();
    // `bites` below drops errors, so a malformed bite fails here instead
    cookie_bitten(ck, &[], ck["bites"].as_array().map_or(0, Vec::len))?;
    let at_c = at;
    let bites = move |full: &[DVec3]| -> Vec<(String, Vec<DVec3>)> {
        let rel: Vec<DVec3> = full.iter().map(|&p| p - at_c).collect();
        (1..=ck["bites"].as_array().map_or(0, Vec::len))
            .filter_map(|k| {
                cookie_bitten(ck, &rel, k).ok().map(|v| {
                    (
                        format!("bite_{k}"),
                        v.into_iter().map(|p| p + at_c).collect(),
                    )
                })
            })
            .collect()
    };
    let (sample, want): (Vec<DVec3>, &Value) = (
        tw["bitten_sample"]["p"]
            .as_array()
            .ok_or("tripwire bitten_sample")?
            .iter()
            .map(v3)
            .collect::<R<_>>()?,
        &tw["bitten_sample"]["v"],
    );
    for (k, w) in want
        .as_array()
        .ok_or("tripwire bitten_sample.v")?
        .iter()
        .enumerate()
    {
        let got = cookie_bitten(ck, &sample, k + 1)?;
        let w: Vec<DVec3> = w
            .as_array()
            .ok_or("tripwire bitten row")?
            .iter()
            .map(v3)
            .collect::<R<_>>()?;
        if got
            .iter()
            .zip(&w)
            .any(|(a, b)| (*a - *b).abs().max_element() > 1e-9)
        {
            return Err("tripwire: cookie_bitten differs from the dump's: the dump and sculta-rig's props are out of step".into());
        }
    }
    parts.push(b.part(
        "cookie",
        soup,
        &strs(&["cookie", "cookie_rim", "cookie_chip"]),
        bites,
    )?);

    let crumb_shape = &ck["crumb_shape"];
    let sq = v3(&crumb_shape["squash"])?;
    let chip_k = crate::fit::size(num(crumb_shape, "chip_index")?, "chip_index")?;
    let mut soup = Soup::default();
    for (k, c) in ck["crumbs"]
        .as_array()
        .ok_or("cookie.crumbs")?
        .iter()
        .enumerate()
    {
        let e = v3(&c["euler"])?;
        let size = num(c, "size")?;
        let xy = crate::fit::need(nums(c, "at")?, 2, "at")?;
        if xy.len() < 2 {
            return Err("props: a crumb's 'at' needs two numbers".into());
        }
        let shape = euler(e.x, e.y, e.z) * scale(sq);
        let m3 = DMat3::from_mat4(shape);
        let low = (0..8)
            .map(|i| {
                (m3 * (DVec3::new(
                    if i & 4 != 0 { 1.0 } else { -1.0 },
                    if i & 2 != 0 { 1.0 } else { -1.0 },
                    if i & 1 != 0 { 1.0 } else { -1.0 },
                ) * size
                    / 2.0))
                    .z
            })
            .fold(f64::INFINITY, f64::min);
        soup.cube(
            size,
            translate(DVec3::new(xy[0], xy[1], -low)) * shape,
            usize::from(k == chip_k),
            true,
        );
    }
    parts.push(b.part("crumbs", soup, &strs(&["cookie", "cookie_chip"]), none)?);

    // ---- the halves of the cookie broken in two, the offered one with a bite taken
    let sh = &d["share"];
    let sc = &sh["cookie"];
    let chips: Vec<(f64, f64)> = sh["chips"]
        .as_array()
        .ok_or("share.chips")?
        .iter()
        .map(|c| triple(c, "share.chips").map(|[x, z]| (x, z)))
        .collect::<R<_>>()?;
    let ch3 = crate::fit::need(nums(sh, "chip")?, 3, "chip")?;
    let share = Share {
        r: num(sc, "r")?,
        h: num(sc, "h")?,
        crust: num(sc, "crust")?,
        segments: crate::fit::size(num(sc, "segments")?, "segments")?,
        rings: crate::fit::need(nums(sh, "rings")?, 1, "share.rings")?,
        chip: (ch3[0], ch3[1], ch3[2]),
        chips,
        chip_u: crate::fit::size(num(sh, "chip_u")?, "chip_u")?,
        chip_v: crate::fit::size(num(sh, "chip_v")?, "chip_v")?,
        chip_in: num(sh, "chip_in")?,
    };
    let _ = share.segments;
    let (right, left) = share_outlines(sh)?;
    same_outline(&right, &tw["outlines"]["r"], "right outline")?;
    same_outline(&left, &tw["outlines"]["l"], "left outline")?;
    let bc = crate::fit::need(nums(&json!({"c": sh["bite"][0]}), "c")?, 2, "c")?;
    let (rest, bitten) = bite_outline(
        &right,
        DVec2::new(bc[0] * share.r, bc[1] * share.r),
        num(&json!({"r": sh["bite"][1]}), "r")? * share.r,
        &json!({
            "teeth": num(sh, "teeth")?, "arc_deg": num(sh, "arc_deg")?, "bite_gap": num(sh, "bite_gap")?, "cookie": sc,
        }),
    )?;
    same_outline(&rest, &tw["rest"], "bite cut")?;
    same_outline(&bitten, &tw["bitten"], "bitten piece")?;
    let half_slots = strs(&["cookie", "cookie_rim", "cookie_crumb", "cookie_chip"]);
    let mut soup = Soup::default();
    slab(&mut soup, &left, &share, &d["caps"]["l"])?;
    parts.push(b.part("half_l", soup, &half_slots, none)?);
    let mut soup = Soup::default();
    slab(&mut soup, &rest, &share, &d["caps"]["rest"])?;
    let gone = slab(&mut soup, &bitten, &share, &d["caps"]["bitten"])?;
    let centre = DVec3::new(bc[0] * share.r, 0.0, bc[1] * share.r);
    let raw: Vec<DVec3> = soup.verts.iter().map(|&v| f32v(v)).collect();
    let mut bite = raw;
    for i in gone {
        bite[i] = centre;
    }
    let bite: Vec<DVec3> = bite.into_iter().map(|p| p + at).collect();
    parts.push(b.part("half_r", soup, &half_slots, move |_| {
        vec![("bite".to_string(), bite.clone())]
    })?);
    Ok(Out { parts, materials })
}
