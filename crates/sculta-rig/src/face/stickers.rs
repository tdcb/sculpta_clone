//! See-through stickers on the face with a painted texture: the cheeks' blush, the tired eyes' bags, the sweat drops.
//! Bags and sweat start collapsed to a point per spot (their basis) and grow to full size by their one morph target.
use super::out::{png_rgba, Image};
use super::patch::{disc, dome_lift, face_frame, in_drop, polar_patch, Faces, Surface, P2};
use super::spec::{floats, get, num, nums, Spec};
use crate::fit::R;
use glam::DVec3;
use serde_json::Value;

/// One sticker mesh over several spots.
pub struct Sticker {
    /// Basis positions (collapsed for bags / sweat; full size for the blush).
    pub verts: Vec<DVec3>,
    /// Full-size positions.
    pub full: Vec<DVec3>,
    pub faces: Faces,
    pub uv: Vec<[f64; 2]>,
    pub image: Image,
}

/// What lays a spot: where it is on the face (its anchor and frame).
pub struct Spot {
    pub at: DVec3,
    pub n: DVec3,
    pub axes: (DVec3, DVec3),
}

/// A size x size RGBA image from `paint(x, y)` over the -1..1 square (row 0 at the bottom).
pub fn sticker_texture(
    name: &str,
    size: usize,
    paint: &dyn Fn(f64, f64) -> ([f64; 3], f64),
) -> R<Image> {
    crate::tex::pixels(size, size, name)?;
    let q: Vec<f64> = (0..size)
        .map(|i| (i as f64 + 0.5) / size as f64 * 2.0 - 1.0)
        .collect();
    let mut px = Vec::with_capacity(size * size);
    for &y in &q {
        for &x in &q {
            let (c, a) = paint(x, y);
            px.push([c[0] as f32, c[1] as f32, c[2] as f32, a as f32]);
        }
    }
    Ok(Image {
        name: name.into(),
        png: png_rgba(size, size, &px)?,
    })
}

fn hex_rgb(hex: &str) -> R<[f64; 3]> {
    let h = hex.strip_prefix('#').unwrap_or(hex);
    let c = |i: usize| -> R<f64> {
        // from_str_radix would take a leading '+'
        (h.len() == 6 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| u8::from_str_radix(&h[i..i + 2], 16).ok())
            .flatten()
            .map(|v| v as f64 / 255.0)
            .ok_or_else(|| format!("bad colour '{hex}'"))
    };
    Ok([c(0)?, c(2)?, c(4)?])
}

fn text(v: &Value, k: &str) -> R<String> {
    v[k].as_str()
        .map(String::from)
        .ok_or_else(|| format!("face.json: '{k}' is not a string"))
}

/// Both cheeks' blush: a polar disc under each freckle group, uv-mapped from its square, lifted one sticker gap.
/// Returns the sticker and each side's (anchor, normal, right, up) (the blush bones' frames).
pub fn build_blush(
    spec: &Spec,
    point: &dyn Fn(f64, f64) -> (DVec3, DVec3),
    surf: &Surface,
    width: f64,
    gap: f64,
) -> R<(Sticker, Vec<Spot>)> {
    let b = get(&spec.doc, "blush")?;
    let (drop, radius, opacity, px) = (
        num(b, "drop")?,
        num(b, "radius")?,
        num(b, "opacity")?,
        crate::fit::size(num(b, "px")?, "px")?,
    );
    let (rings, segments) = (
        crate::fit::size(num(&spec.doc, "recipe.blush.rings")?, "recipe.blush.rings")?,
        crate::fit::size(
            num(&spec.doc, "recipe.blush.segments")?,
            "recipe.blush.segments",
        )?,
    );
    crate::fit::size((rings * segments) as f64, "recipe.blush rings x segments")?;
    let (flat, faces) = polar_patch(&disc, [0.0, 0.0], rings, segments, true);
    let (mut verts, mut uvs, mut all_faces, mut spots) = (vec![], vec![], vec![], vec![]);
    let half = spec.freckles.len() / 2;
    for group in [&spec.freckles[..half], &spec.freckles[half..]] {
        let mean = |k: usize| {
            let mut s = group[0][k];
            for p in &group[1..] {
                s += p[k];
            }
            s / group.len() as f64
        };
        let (at, n) = point(mean(0), mean(1) + drop);
        let axes = face_frame(n, spec.head_tilt);
        let r = radius * width;
        let base = verts.len();
        for &[x, y] in &flat {
            let p = at + axes.0 * (x * r) + axes.1 * (y * r);
            let hit = surf.ray(p + n * spec.reach.0, -n, spec.reach.1);
            verts.push(hit.unwrap_or(p) + n * gap);
            uvs.push([0.5 + 0.5 * x, 0.5 + 0.5 * y]);
        }
        all_faces.extend(
            faces
                .iter()
                .map(|f| f.iter().map(|&i| i + base).collect::<Vec<_>>()),
        );
        spots.push(Spot { at, n, axes });
    }
    let colour = hex_rgb(&text(b, "colour")?)?;
    let image = sticker_texture(&spec.name("blush"), px, &|x, y| {
        let d2 = x * x + y * y;
        (colour, opacity * (1.0 - d2).clamp(0.0, 1.0).powf(1.6))
    })?;
    Ok((
        Sticker {
            full: verts.clone(),
            verts,
            faces: all_faces,
            uv: uvs,
            image,
        },
        spots,
    ))
}

/// One sticker spot: (u, v) on the face box, (half x, half y) in box widths, tilt in degrees.
type SpotAt = ((f64, f64), (f64, f64), f64);

/// A sticker over several spots.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the reference function it ports"
)]
fn build_sticker(
    spec: &Spec,
    point: &dyn Fn(f64, f64) -> (DVec3, DVec3),
    surf: &Surface,
    width: f64,
    gap: f64,
    spots: &[SpotAt],
    inside: &dyn Fn(f64, f64) -> bool,
    centre: P2,
    image: Image,
    puff: f64,
) -> R<Sticker> {
    let (rings, segments) = (
        crate::fit::size(
            num(&spec.doc, "recipe.sticker.rings")?,
            "recipe.sticker.rings",
        )?,
        crate::fit::size(
            num(&spec.doc, "recipe.sticker.segments")?,
            "recipe.sticker.segments",
        )?,
    );
    crate::fit::size((rings * segments) as f64, "recipe.sticker rings x segments")?;
    let (flat, faces) = polar_patch(inside, centre, rings, segments, true);
    let lo = [
        flat.iter().map(|p| p[0]).fold(f64::MAX, f64::min),
        flat.iter().map(|p| p[1]).fold(f64::MAX, f64::min),
    ];
    let hi = [
        flat.iter().map(|p| p[0]).fold(f64::MIN, f64::max),
        flat.iter().map(|p| p[1]).fold(f64::MIN, f64::max),
    ];
    let lift = dome_lift(rings, segments, true);
    let (mut verts, mut rest, mut uvs, mut all_faces) = (vec![], vec![], vec![], vec![]);
    for &((u, v), (hx, hy), tilt) in spots {
        let (at, n) = point(u, v);
        let (right, up) = face_frame(n, tilt);
        let base = verts.len();
        for (&[x, y], h) in flat.iter().zip(&lift) {
            let (sx, sy) = ((x - centre[0]) * hx * width, (y - centre[1]) * hy * width);
            let p = at + right * sx + up * sy;
            let hit = surf.ray(p + n * spec.reach.0, -n, spec.reach.1);
            verts.push(hit.unwrap_or(p) + n * (gap + puff * h * hx * width));
            rest.push(at + n * gap);
        }
        uvs.extend(
            flat.iter()
                .map(|&[x, y]| [(x - lo[0]) / (hi[0] - lo[0]), (y - lo[1]) / (hi[1] - lo[1])]),
        );
        all_faces.extend(
            faces
                .iter()
                .map(|f| f.iter().map(|&i| i + base).collect::<Vec<_>>()),
        );
    }
    Ok(Sticker {
        verts: rest,
        full: verts,
        faces: all_faces,
        uv: uvs,
        image,
    })
}

/// The tired eyes' dark bags: a soft crescent under each eye white, darkest just under the eye's rim.
pub fn build_eye_bags(
    spec: &Spec,
    point: &dyn Fn(f64, f64) -> (DVec3, DVec3),
    surf: &Surface,
    width: f64,
    gap: f64,
) -> R<Sticker> {
    let b = get(&spec.doc, "bags")?;
    let (drop, opacity, px) = (
        num(b, "drop")?,
        num(b, "opacity")?,
        crate::fit::size(num(b, "px")?, "px")?,
    );
    let half = crate::fit::need(nums(b, "half")?, 2, "half")?;
    let colour = hex_rgb(&text(b, "colour")?)?;
    let image = sticker_texture(&spec.name("eye_bags"), px, &|x, y| {
        let d = x * x + y * y;
        let fade = (1.0 - d).clamp(0.0, 1.0).powf(1.3) * (0.25 + 0.45 * (y + 1.0)).clamp(0.0, 1.0);
        (colour, opacity * fade)
    })?;
    let spots: Vec<_> = spec
        .eye_whites
        .iter()
        .map(|&[u, v]| ((u, v + drop), (half[0], half[1]), 0.0))
        .collect();
    build_sticker(
        spec,
        point,
        surf,
        width,
        gap,
        &spots,
        &disc,
        [0.0, 0.0],
        image,
        0.0,
    )
}

/// Two sweat drops, point up: a pale fill, a deeper rim and a white glint on the bulb.
pub fn build_sweat(
    spec: &Spec,
    point: &dyn Fn(f64, f64) -> (DVec3, DVec3),
    surf: &Surface,
    width: f64,
    gap: f64,
) -> R<Sticker> {
    let s = get(&spec.doc, "sweat")?;
    let (opacity, puff, px) = (
        num(s, "opacity")?,
        num(s, "puff")?,
        crate::fit::size(num(s, "px")?, "px")?,
    );
    let tip = num(&spec.doc, "recipe.drop_tip")?;
    let centre = crate::fit::need(
        nums(&spec.doc, "recipe.drop_centre")?,
        2,
        "recipe.drop_centre",
    )?;
    let (fill, rim) = (hex_rgb(&text(s, "colour")?)?, hex_rgb(&text(s, "rim")?)?);
    let image = sticker_texture(&spec.name("sweat"), px, &|x, y| {
        // the patch's uv square spans the drop's bounds (row 0 at the bottom): x -1..1, y from the bulb's bottom to the point
        let (dx, dy) = (x, (y + 1.0) / 2.0 * (tip + 1.0) - 1.0);
        let inside = in_drop(tip, dx, dy);
        let edge = (((dx * dx + dy.min(0.0).powi(2)).sqrt() - 0.62) / 0.38).clamp(0.0, 1.0);
        let glint = (dx + 0.35).powi(2) / 0.05 + (dy - 0.15).powi(2) / 0.14 <= 1.0;
        let rgb = if glint {
            [1.0; 3]
        } else {
            [0, 1, 2].map(|k| fill[k] * (1.0 - edge) + rim[k] * edge)
        };
        (
            rgb,
            if inside {
                opacity + 0.18 * f64::from(u8::from(glint))
            } else {
                0.0
            },
        )
    })?;
    let drops = get(&spec.doc, "sweat.drops")?
        .as_array()
        .ok_or("face.json: sweat.drops")?;
    let mut spots = vec![];
    for d in drops {
        let uv = crate::fit::need(floats(&d[0], "sweat.drops")?, 2, "sweat.drops")?;
        let (r, tilt) = (
            d[1].as_f64().ok_or("sweat drop radius")?,
            d[2].as_f64().ok_or("sweat drop tilt")?,
        );
        spots.push(((uv[0], uv[1]), (r, r), tilt));
    }
    let inside = |x: f64, y: f64| in_drop(tip, x, y);
    build_sticker(
        spec,
        point,
        surf,
        width,
        gap,
        &spots,
        &inside,
        [centre[0], centre[1]],
        image,
        puff,
    )
}
