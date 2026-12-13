//! Hat recipes: parametric solids of revolution fitted to a head (see `fit::Head`). Every number comes from the `items`
//! entry of the fit.json (`kind`, `params`, `materials`, `clear`, `gap`, `tilt`); this file holds only the geometry.
use crate::fit::{linspace, num, nums, Fit, Head, R};
use crate::item::{Built, Image, Mat};
use crate::mesh::{lathe, ring_indices, Piece};
use crate::tex::hex_linear;
use glam::DVec3;
use serde_json::Value;
use std::f64::consts::PI;

pub fn hat_piece(
    head: &Head,
    name: &str,
    verts: &[DVec3],
    faces: Vec<Vec<usize>>,
    inner: &[usize],
    tilt: f64,
    gap: f64,
) -> Piece {
    Piece::new(name, head.place(verts, inner, tilt, gap), faces, "hat", 0).recalc()
}

/// What every recipe is built from: the head, the item's tilt and inside gap, its colour (a `#rrggbb` string), the texture
/// exposure and the host's recorded random draws.
pub struct Ctx<'a> {
    pub head: &'a Head<'a>,
    pub fit: &'a Fit,
    pub tilt: f64,
    pub gap: f64,
    pub colour: &'a str,
    pub exposure: f64,
    pub rng: &'a [f64],
}

pub(crate) fn pairs(p: &Value, k: &str) -> R<Vec<(f64, f64)>> {
    p.get(k)
        .and_then(Value::as_array)
        .and_then(|a| {
            a.iter()
                .map(|e| {
                    let e = e.as_array()?;
                    Some((e.first()?.as_f64()?, e.get(1)?.as_f64()?))
                })
                .collect()
        })
        .ok_or_else(|| format!("fit.json: '{k}' needs a list of pairs"))
}

pub(crate) fn count(p: &Value, k: &str) -> R<usize> {
    crate::fit::size(num(p, k)?, k)
}

/// `a * b` when it is a usable count: two counts each within bounds can still multiply into a huge mesh.
pub(crate) fn product(a: usize, b: usize, what: &str) -> R<usize> {
    crate::fit::size(a as f64 * b as f64, what)?;
    Ok(a * b)
}

/// A lathe's turn count: fewer than 3 segments is a flat or empty solid.
pub(crate) fn turns(p: &Value, k: &str) -> R<usize> {
    let n = count(p, k)?;
    if n < 3 {
        return Err(format!("'{k}' = {n} needs at least 3"));
    }
    Ok(n)
}

/// An optional string: None when absent or null, an error when present with the wrong type.
fn opt_str<'a>(m: &'a Value, k: &str) -> R<Option<&'a str>> {
    match m.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| format!("fit.json: '{k}' needs a string")),
    }
}

/// An optional field: `default` when absent or null, an error when present with the wrong type.
fn opt<T>(m: &Value, k: &str, default: T, get: fn(&Value) -> Option<T>) -> R<T> {
    match m.get(k) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => get(v).ok_or_else(|| format!("fit.json: material '{k}' has the wrong type")),
    }
}

/// A bucket hat: a tall crown rounding into a soft dome with a button, a wide brim sloping down with stitched rings; the brim's
/// front slopes less (`front_lift`).
fn bucket(cx: &Ctx, p: &Value) -> R<Vec<Piece>> {
    let (head, tilt, gap) = (cx.head, cx.tilt, cx.gap);
    let (b, r) = (head.band, head.band_r);
    let t = num(p, "t")?;
    let root = r + gap + t;
    let crown_top = head.top + num(p, "crown_lift")?;
    let top_r = root * num(p, "top_share")?;
    let corner = root * num(p, "corner_share")?;
    let (brim_w, drop) = (num(p, "brim")?, num(p, "drop")?);
    let edge = root + brim_w;
    let segs = turns(p, "segments")?;
    let mut prof: Vec<(f64, f64)> = pairs(p, "button")?
        .iter()
        .map(|&(r, dz)| (r, crown_top + dz))
        .collect();
    let steps = count(p, "shoulder_steps")?;
    for a in linspace(PI / 2.0, 0.0, steps, true).into_iter().skip(1) {
        prof.push((
            top_r - corner + corner * a.cos(),
            crown_top - corner + corner * a.sin(),
        ));
    }
    let ripple = num(p, "ripple")?;
    for z in linspace(
        crown_top - corner,
        b + num(p, "wall_top_gap")?,
        count(p, "wall_steps")?,
        true,
    )
    .into_iter()
    .skip(1)
    {
        let k = (crown_top - corner - z) / (crown_top - corner - b);
        prof.push((top_r + (root - top_r) * k + ripple * (PI * k).sin(), z));
    }
    let dpow = num(p, "drop_pow")?;
    let brim = |s: f64| (root + (edge - root) * s, b - drop * s.powf(dpow));
    let rings = nums(p, "ring_at")?;
    let pad = num(p, "ring_pad")?;
    let mut ss: Vec<f64> = vec![num(p, "ring_first")?];
    ss.extend(rings.iter().copied());
    for &x in &rings {
        for d in [-pad, pad] {
            ss.push(x + d);
        }
    }
    ss.sort_by(f64::total_cmp);
    ss.dedup();
    let (depth, width) = (num(p, "ring_depth")?, num(p, "ring_width")?);
    for s in ss {
        let (x, z) = brim(s);
        let ring = depth
            * rings
                .iter()
                .map(|c| (-((s - c) / width).powi(2)).exp())
                .sum::<f64>();
        prof.push((x, z + t / 2.0 - ring));
    }
    let (x, z) = brim(1.0);
    for a in linspace(0.0, PI, count(p, "edge_steps")?, true) {
        prof.push((x + t / 2.0 * a.sin(), z + t / 2.0 * a.cos()));
    }
    for s in linspace(1.0, 0.0, count(p, "under_steps")?, true)
        .into_iter()
        .skip(1)
    {
        let (x, z) = brim(s);
        prof.push((x, z - t / 2.0));
    }
    let first = prof.len();
    prof.extend(head.inside(
        b - t / 2.0 - num(p, "inside_gap")?,
        num(p, "inside_step")?,
        gap,
    )?);
    product(prof.len(), segs, "bucket profile rows x segments")?;
    let (mut verts, faces) = lathe(&prof, segs, None);
    let (lift, fpow) = (num(p, "front_lift")?, num(p, "front_pow")?);
    for v in verts.iter_mut() {
        let radial = v.x.hypot(v.y);
        let out = ((radial - root) / (edge - root)).clamp(0.0, 1.0);
        let front = (-v.y / radial.max(1e-9)).clamp(0.0, 1.0).powf(fpow);
        v.z += drop * out.powf(dpow) * lift * front;
    }
    let inner = ring_indices(&prof, segs, first);
    Ok(vec![hat_piece(
        head, "bucket", &verts, faces, &inner, tilt, gap,
    )])
}

pub(crate) fn materials(entry: &Value, exposure: f64, ids: &[&str]) -> R<Vec<Mat>> {
    let find = |id: Option<&str>| -> R<Option<usize>> {
        match id {
            None => Ok(None),
            Some(i) => ids
                .iter()
                .position(|x| *x == i)
                .map(Some)
                .ok_or_else(|| format!("fit.json: no texture '{i}' in this recipe")),
        }
    };
    entry["materials"]
        .as_array()
        .ok_or("fit.json: item without materials")?
        .iter()
        .map(|m| {
            let colour = opt_str(m, "colour")?.map(hex_linear).transpose()?;
            let glow = num(m, "glow")?;
            Ok(Mat {
                name: m["name"]
                    .as_str()
                    .ok_or("material without name")?
                    .to_string(),
                colour: colour.map(|c| [c[0] * exposure, c[1] * exposure, c[2] * exposure]),
                tex: find(opt_str(m, "tex")?)?,
                normal: find(opt_str(m, "normal")?)?
                    .map(|i| Ok::<_, String>((i, opt(m, "normal_strength", 1.0, Value::as_f64)?)))
                    .transpose()?,
                roughness: num(m, "roughness")?,
                specular: num(m, "specular")?,
                metallic: num(m, "metallic")?,
                emissive: if glow > 0.0 {
                    colour.map(|c| (c, glow))
                } else {
                    None
                },
                emissive_tex: false,
                uv_set: 0,
                double_sided: opt(m, "double_sided", false, Value::as_bool)?,
                alpha: opt(m, "alpha", 1.0, Value::as_f64)?,
                blend: opt(m, "blend", false, Value::as_bool)?,
            })
        })
        .collect()
}

/// The item `id` (e.g. `hat/cap`) of a fit.json, built on its head.
pub fn build(fit: &Fit, doc: &Value, id: &str) -> R<Built> {
    let entry = doc
        .pointer(&format!("/items/{}", id.replace('/', "~1")))
        .ok_or_else(|| {
            let known: Vec<&str> = doc["items"]
                .as_object()
                .map(|o| o.keys().map(String::as_str).collect())
                .unwrap_or_default();
            format!("fit.json has no item '{id}' (has: {})", known.join(", "))
        })?;
    let hat = doc.get("hat").ok_or("fit.json: no 'hat' table")?;
    let head = Head::new(
        fit,
        num(entry, "clear")?,
        num(hat, "gap")?,
        num(hat, "skin")?,
    );
    if head.band.partial_cmp(&head.top) != Some(std::cmp::Ordering::Less) {
        return Err(format!(
            "the hat band ({:.3} = eye_z_max + clear) is not below the head's top ({:.3})",
            head.band, head.top
        ));
    }
    let (tilt, gap) = (num(entry, "tilt")?, num(entry, "gap")?);
    let p = entry.get("params").ok_or("fit.json: item without params")?;
    let draws = nums(hat, "rng11")?;
    let cx = Ctx {
        head: &head,
        fit,
        tilt,
        gap,
        colour: opt_str(entry, "colour")?.unwrap_or("#808080"),
        exposure: num(hat, "exposure")?,
        rng: &draws,
    };
    let mut rig_layout = Value::Null;
    let (pieces, images): (Vec<Piece>, Vec<(&str, Vec<u8>)>) =
        match entry["kind"].as_str().unwrap_or("") {
            "bucket" => (bucket(&cx, p)?, vec![]),
            "beanie" => {
                let b = crate::hat_beanie::build(&cx, p)?;
                (b.pieces, b.images)
            }
            "wizard" => {
                let wizard = crate::hat_wizard::build(&cx, p)?;
                rig_layout = wizard.rig_layout;
                (wizard.pieces, vec![])
            }
            "cap" => {
                let c = crate::hat_cap::build(&cx, p)?;
                (c.pieces, c.images)
            }
            k => return Err(format!("fit.json: unknown recipe kind '{k}'")),
        };
    let ids: Vec<&str> = images.iter().map(|(i, _)| *i).collect();
    let names = &entry["images"];
    let images = images
        .into_iter()
        .map(|(i, png)| Image {
            name: names[i].as_str().unwrap_or(i).to_string(),
            png,
        })
        .collect();
    Ok(Built {
        node: entry["node"]
            .as_str()
            .ok_or("fit.json: item without node name")?
            .to_string(),
        pieces,
        rig_layout,
        mats: materials(entry, num(hat, "exposure")?, &ids)?,
        images,
    })
}
