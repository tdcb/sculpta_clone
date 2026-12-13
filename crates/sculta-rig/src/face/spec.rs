//! The face's constants, read from the host's `face.json` (qa/face_json.py): nothing here knows a particular character.
use super::patch::{MouthShape, P2};
use crate::fit::R;
use crate::sdf::{Hands, Shape};
use glam::DVec3;
use serde_json::Value;
use std::collections::BTreeMap;

pub fn get<'a>(v: &'a Value, path: &str) -> R<&'a Value> {
    v.pointer(&format!("/{}", path.replace('.', "/")))
        .ok_or_else(|| format!("face.json: missing '{path}'"))
}

pub fn num(v: &Value, path: &str) -> R<f64> {
    get(v, path)?
        .as_f64()
        .ok_or_else(|| format!("face.json: '{path}' is not a number"))
}

pub fn nums(v: &Value, path: &str) -> R<Vec<f64>> {
    floats(get(v, path)?, path)
}

pub fn floats(v: &Value, what: &str) -> R<Vec<f64>> {
    v.as_array()
        .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
        .ok_or_else(|| format!("face.json: '{what}' is not a list of numbers"))
}

fn rows(v: &Value, path: &str) -> R<Vec<Vec<f64>>> {
    get(v, path)?
        .as_array()
        .ok_or_else(|| format!("face.json: '{path}' is not a list"))?
        .iter()
        .map(|r| floats(r, path))
        .collect()
}

pub fn pairs(v: &Value, path: &str) -> R<Vec<P2>> {
    rows(v, path)?
        .into_iter()
        .map(|r| <[f64; 2]>::try_from(r).map_err(|_| format!("face.json: '{path}' needs pairs")))
        .collect()
}

pub fn string(v: &Value, path: &str) -> R<String> {
    get(v, path)?
        .as_str()
        .map(String::from)
        .ok_or_else(|| format!("face.json: '{path}' is not a string"))
}

/// One mouth shape key: per-kind (x, y) scales about the top edge, and the frown arch.
#[derive(Clone, Default)]
pub struct MouthSpec {
    pub scales: BTreeMap<String, P2>,
    pub frown: Option<f64>,
    pub lower: f64,
}

fn mouth_spec(v: &Value) -> R<MouthSpec> {
    let mut m = MouthSpec::default();
    for (k, x) in v
        .as_object()
        .ok_or("face.json: a mouth shape is not an object")?
    {
        match k.as_str() {
            "frown" if x.is_null() => {}
            "frown" => {
                m.frown = Some(
                    x.as_f64()
                        .ok_or("face.json: a mouth shape's 'frown' is not a number")?,
                )
            }
            "lower" if x.is_null() => {}
            "lower" => {
                m.lower = x
                    .as_f64()
                    .ok_or("face.json: a mouth shape's 'lower' is not a number")?
            }
            _ => {
                let a = crate::fit::need(floats(x, k)?, 2, k)?;
                m.scales.insert(k.clone(), [a[0], a[1]]);
            }
        }
    }
    Ok(m)
}

fn named(v: &Value, path: &str) -> R<Vec<(String, Value)>> {
    get(v, path)?
        .as_array()
        .ok_or_else(|| format!("face.json: '{path}' is not a list"))?
        .iter()
        .map(|e| match e.as_array().map(Vec::as_slice) {
            Some([n, x]) => Ok((
                n.as_str()
                    .ok_or_else(|| format!("face.json: '{path}' has a name that is not a string"))?
                    .to_string(),
                x.clone(),
            )),
            _ => Err(format!("face.json: '{path}' needs [name, value] pairs")),
        })
        .collect()
}

pub struct Spec {
    pub doc: Value,
    /// The body at weight 0 (the field the face is laid on).
    pub shape: Shape,
    pub scale: f64,
    pub box_: [f64; 4],
    pub eye_whites: Vec<P2>,
    pub pupils: Vec<P2>,
    pub eye_radius: f64,
    pub pupil_radius: f64,
    pub glint_radius: f64,
    pub glint_offset: P2,
    pub glint_mirror: bool,
    pub mouth: [f64; 4],
    pub head_tilt: f64,
    pub teeth: Vec<[f64; 3]>,
    pub freckles: Vec<P2>,
    pub freckle_radius: f64,
    pub freckle_segments: usize,
    pub gap: f64,
    pub eye_depth: f64,
    pub eye_sink: f64,
    pub reach: (f64, f64),
    pub mouth_outline: MouthShape,
    pub mouth_shapes: Vec<(String, MouthSpec)>,
    pub mouth_extra: Vec<(String, MouthSpec)>,
    pub weight_targets: Vec<(String, f64)>,
    pub colours: BTreeMap<String, String>,
    pub eyelid: EyelidSpec,
}

#[derive(Clone)]
pub struct EyelidSpec {
    pub gap: f64,
    pub lash: f64,
    pub grid: (usize, usize),
    pub stages: usize,
    pub rest: f64,
    pub hide: f64,
    pub shade: f64,
    pub lash_sides: usize,
    pub eye_depth: f64,
    pub eye_sink: f64,
}

impl Spec {
    /// The character's name for a node or image (its prefix is in the file).
    pub fn name(&self, tail: &str) -> String {
        format!(
            "{}{tail}",
            string(&self.doc, "names.prefix").unwrap_or_default()
        )
    }

    pub fn from_json(doc: Value) -> R<Spec> {
        if string(&doc, "pose")? != "standing" || string(&doc, "face.mouth_style")? != "open" {
            return Err("face.json: only the standing pose with the open mouth is ported".into());
        }
        let shape = Shape::from_json(get(&doc, "sdf")?, "standing")?.with_hands(Hands::Mitten);
        let b = crate::fit::need(nums(&doc, "face.face_box")?, 4, "face.face_box")?;
        let reach = crate::fit::need(nums(&doc, "recipe.reach")?, 2, "recipe.reach")?;
        let m = get(&doc, "recipe.mouth")?;
        let tongue = crate::fit::need(nums(m, "tongue_ellipse")?, 3, "tongue_ellipse")?;
        let fang = crate::fit::need(nums(m, "fang_tip")?, 2, "fang_tip")?;
        let el = get(&doc, "eyelid")?;
        let grid = crate::fit::need(nums(el, "eyelid_grid")?, 2, "eyelid_grid")?;
        if grid[0] < 1.0 || grid[1] < 1.0 {
            return Err(format!(
                "face.json: 'eyelid_grid' = {grid:?} needs both counts >= 1"
            ));
        }
        let (eye_depth, eye_sink) = (num(&doc, "face.eye_depth")?, num(&doc, "face.eye_sink")?);
        let spec = Spec {
            shape,
            scale: num(&doc, "frame.scale")?,
            box_: [b[0], b[1], b[2], b[3]],
            eye_whites: pairs(&doc, "face.eye_whites")?,
            pupils: pairs(&doc, "face.pupils")?,
            eye_radius: num(&doc, "face.eye_radius")?,
            pupil_radius: num(&doc, "face.pupil_radius")?,
            glint_radius: num(&doc, "face.glint_radius")?,
            glint_offset: {
                let g = crate::fit::need(nums(&doc, "face.glint_offset")?, 2, "face.glint_offset")?;
                [g[0], g[1]]
            },
            glint_mirror: get(&doc, "face.glint_mirror")?
                .as_bool()
                .ok_or("face.json: 'face.glint_mirror' is not a boolean")?,
            mouth: {
                let g = crate::fit::need(nums(&doc, "face.mouth")?, 4, "face.mouth")?;
                [g[0], g[1], g[2], g[3]]
            },
            head_tilt: num(&doc, "face.head_tilt")?,
            teeth: rows(&doc, "face.teeth")?
                .into_iter()
                .map(|t| crate::fit::need(t, 3, "face.teeth").map(|t| [t[0], t[1], t[2]]))
                .collect::<R<_>>()?,
            freckles: {
                // the blush averages each half of the list: both halves need a freckle
                let f = pairs(&doc, "face.freckles")?;
                if f.len() < 2 {
                    return Err(format!(
                        "face.json: 'face.freckles' needs 2 pairs, has {}",
                        f.len()
                    ));
                }
                f
            },
            freckle_radius: num(&doc, "face.freckle_radius")?,
            freckle_segments: crate::fit::size(
                num(&doc, "face.freckle_segments")?,
                "face.freckle_segments",
            )?,
            gap: num(&doc, "face.sticker_gap")?,
            eye_depth,
            eye_sink,
            reach: (reach[0], reach[1]),
            mouth_outline: MouthShape {
                top: num(m, "top")?,
                exponent: num(m, "exponent")?,
                tongue: [tongue[0], tongue[1], tongue[2]],
                fang_tip: [fang[0], fang[1]],
            },
            mouth_shapes: named(&doc, "mouth.shapes")?
                .into_iter()
                .map(|(n, v)| Ok((n, mouth_spec(&v)?)))
                .collect::<R<_>>()?,
            mouth_extra: named(&doc, "mouth.extra")?
                .into_iter()
                .map(|(n, v)| Ok((n, mouth_spec(&v)?)))
                .collect::<R<_>>()?,
            weight_targets: named(&doc, "weight_targets")?
                .into_iter()
                .map(|(n, v)| {
                    v.as_f64()
                        .map(|w| (n.clone(), w))
                        .ok_or_else(|| format!("face.json: weight_targets '{n}' is not a number"))
                })
                .collect::<R<_>>()?,
            colours: get(&doc, "bb.colours")?
                .as_object()
                .ok_or("face.json: bb.colours")?
                .iter()
                .map(|(k, v)| {
                    v.as_str()
                        .map(|c| (k.clone(), c.to_string()))
                        .ok_or_else(|| format!("face.json: bb.colours '{k}' is not a string"))
                })
                .collect::<R<_>>()?,
            eyelid: EyelidSpec {
                gap: num(el, "eyelid_gap")?,
                lash: num(el, "eyelid_lash")?,
                grid: (
                    crate::fit::size(grid[0], "eyelid_grid")?,
                    crate::fit::size(grid[1], "eyelid_grid")?,
                ),
                stages: crate::fit::size(num(el, "eyelid_stages")?, "eyelid_stages")?,
                rest: num(el, "eyelid_rest")?,
                hide: num(el, "eyelid_hide")?,
                shade: num(el, "eyelid_shade")?,
                lash_sides: crate::fit::size(
                    num(&doc, "recipe.eyelid_lash_sides")?,
                    "recipe.eyelid_lash_sides",
                )?,
                eye_depth,
                eye_sink,
            },
            doc,
        };
        if spec.eye_whites.len() != 2 || spec.pupils.len() != 2 {
            return Err("face.json: two eyes expected".into());
        }
        Ok(spec)
    }

    pub fn colour(&self, name: &str) -> R<[f64; 3]> {
        let hex = self
            .colours
            .get(name)
            .ok_or_else(|| format!("face.json: no colour '{name}'"))?;
        linear(hex)
    }

    /// Design (build script) units -> model units.
    pub fn width(&self) -> f64 {
        self.box_[1] - self.box_[0]
    }

    pub fn height(&self) -> f64 {
        self.box_[3] - self.box_[2]
    }
}

/// The host's `linear(hex)`: sRGB `#rrggbb` to linear RGB.
pub fn linear(hex: &str) -> R<[f64; 3]> {
    let h = hex.strip_prefix('#').unwrap_or(hex);
    let c = |i: usize| -> R<f64> {
        // from_str_radix would take a leading '+'
        let v = (h.len() == 6 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| u8::from_str_radix(&h[i..i + 2], 16).ok())
            .flatten()
            .ok_or_else(|| format!("bad colour '{hex}'"))?;
        let x = v as f64 / 255.0;
        Ok(if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        })
    };
    Ok([c(0)?, c(2)?, c(4)?])
}

/// Which side of x = 0 a point is on, for the per-side bones.
pub fn left(p: DVec3) -> bool {
    p.x < 0.0
}
