//! The body frame a garment is fitted to, read from a `fit.json` (a dump of the host pipeline's own numbers): elliptical
//! body sections round a centre line, the head band hats sit on, ray casts against the body mesh, the slim / chubby morph
//! resize, and tripwires that refuse to run when this module's formulas drift from the dump's samples.
use glam::DVec3;
use serde_json::Value;

pub type R<T> = Result<T, String>;

pub fn num(v: &Value, k: &str) -> R<f64> {
    v.get(k)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("fit.json: missing number '{k}'"))
}

pub fn nums(v: &Value, k: &str) -> R<Vec<f64>> {
    v.get(k)
        .and_then(Value::as_array)
        .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
        .ok_or_else(|| format!("fit.json: missing number list '{k}'"))
}

/// The most a count in a document may be (segments, texels, steps, indices): far above any real one, low enough that a
/// typo fails here instead of in an allocation.
pub const MAX_COUNT: f64 = 1e7;

/// A count from a document: a whole, finite number in `0..=MAX_COUNT` (truncated like `as usize`).
pub fn size(x: f64, what: &str) -> R<usize> {
    if !(0.0..=MAX_COUNT).contains(&x) {
        return Err(format!(
            "'{what}' = {x} is not a usable count (0..={MAX_COUNT})"
        ));
    }
    Ok(x as usize)
}

/// `list` when it has at least `n` numbers: callers index fixed positions, so a short list from a hand-edited document is an
/// error here instead of a panic there.
pub fn need(list: Vec<f64>, n: usize, what: &str) -> R<Vec<f64>> {
    if list.len() < n {
        return Err(format!("'{what}' needs {n} numbers, has {}", list.len()));
    }
    Ok(list)
}

/// Ok when every entry is a whole, non-negative number: `as usize` would turn -1 or 0.5 into a valid-looking index.
pub fn whole_indices(idx: &[f64], what: &str) -> R<()> {
    if idx.iter().any(|&i| !(i >= 0.0 && i.fract() == 0.0)) {
        return Err(format!("'{what}' needs whole non-negative indices"));
    }
    Ok(())
}

/// `numpy.polyval` (Horner, highest power first).
pub fn polyval(c: &[f64], x: f64) -> f64 {
    c.iter().fold(0.0, |acc, &k| acc * x + k)
}

/// `numpy.linspace`.
pub fn linspace(a: f64, b: f64, n: usize, endpoint: bool) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    let div = if endpoint { n.max(2) - 1 } else { n } as f64;
    let step = (b - a) / div;
    let mut v: Vec<f64> = (0..n).map(|i| i as f64 * step + a).collect();
    if endpoint && n > 1 {
        v[n - 1] = b;
    }
    v
}

/// `numpy.interp` for an increasing `xp`.
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if n == 0 || fp.len() < n {
        crate::bad_input(format!(
            "an interpolation table of {n} positions has {} values",
            fp.len()
        ))
    }
    if x.is_nan() {
        return x;
    }
    if x < xp[0] {
        return fp[0];
    }
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    let j = xp.partition_point(|&p| p <= x).saturating_sub(1).min(n - 1);
    if j == n - 1 || x == xp[j] {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    slope * (x - xp[j]) + fp[j]
}

pub struct Shape {
    width: [f64; 3],
    depth: [f64; 3],
    front: f64,
}

pub struct Fit {
    pub pose: String,
    pub scale: f64,
    pub offset: DVec3,
    pub lift: f64,
    body_top: f64,
    body_base: f64,
    body_k: Vec<f64>,
    depth_ratio: [f64; 2],
    axis_y_c: [f64; 2],
    hat_band: f64,
    shapes: [(String, Shape); 2],
    bumps: [[f64; 2]; 2],
    pub targets: Vec<(String, f64)>,
    pub eye_z: (f64, f64),
    pub head_top: f64,
    verts: Vec<DVec3>,
    tris: Vec<[usize; 3]>,
}

fn pair(v: &Value, k: &str) -> R<[f64; 2]> {
    let a = nums(v, k)?;
    a.get(..2)
        .map(|s| [s[0], s[1]])
        .ok_or_else(|| format!("fit.json: '{k}' needs 2 numbers"))
}

fn arr2(v: &Value) -> R<[f64; 2]> {
    let a: Option<Vec<f64>> = v
        .as_array()
        .and_then(|a| a.iter().map(Value::as_f64).collect());
    match a.as_deref() {
        Some([x, y]) => Ok([*x, *y]),
        _ => Err("fit.json: weight.bumps entries need 2 numbers".into()),
    }
}

fn triple(v: &Value, k: &str) -> R<[f64; 3]> {
    let a = nums(v, k)?;
    a.get(..3)
        .map(|s| [s[0], s[1], s[2]])
        .ok_or_else(|| format!("fit.json: '{k}' needs 3 numbers"))
}

impl Fit {
    pub fn from_json(doc: &Value) -> R<Fit> {
        let f = doc.get("frame").ok_or("fit.json: no 'frame'")?;
        let w = doc.get("weight").ok_or("fit.json: no 'weight'")?;
        let o = triple(f, "offset")?;
        let shape = |name: &str| -> R<(String, Shape)> {
            let s = w
                .pointer(&format!("/shapes/{name}"))
                .ok_or_else(|| format!("fit.json: no weight shape '{name}'"))?;
            Ok((
                name.to_string(),
                Shape {
                    width: triple(s, "WIDTH")?,
                    depth: triple(s, "DEPTH")?,
                    front: num(s, "FRONT")?,
                },
            ))
        };
        let bumps = w
            .get("bumps")
            .and_then(Value::as_array)
            .filter(|b| b.len() == 2)
            .ok_or("fit.json: weight.bumps needs 2 entries")?;
        let mut targets = w
            .get("targets")
            .and_then(Value::as_object)
            .ok_or("fit.json: no weight.targets")?
            .iter()
            .map(|(k, v)| Ok((k.clone(), v.as_f64().ok_or("bad weight target")?)))
            .collect::<R<Vec<_>>>()?;
        targets.sort_by(|a, b| a.1.total_cmp(&b.1)); // slim (-1) before chubby (+1), as the host orders its morph targets
        let body = doc.get("body").ok_or("fit.json: no 'body'")?;
        let flat = nums(body, "verts")?;
        let idx = nums(body, "tris")?;
        if flat.len() % 3 != 0 || idx.len() % 3 != 0 {
            return Err("fit.json: body arrays are not triples".into());
        }
        whole_indices(&idx, "body.tris")?;
        let verts: Vec<DVec3> = flat
            .chunks_exact(3)
            .map(|c| DVec3::new(c[0], c[1], c[2]))
            .collect();
        let tris: Vec<[usize; 3]> = idx
            .chunks_exact(3)
            .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
            .collect();
        if tris.iter().flatten().any(|&i| i >= verts.len()) {
            return Err("fit.json: body triangle index out of range".into());
        }
        let head = doc.get("head").ok_or("fit.json: no 'head'")?;
        let mut fit = Fit {
            pose: match f.get("pose") {
                None | Some(Value::Null) => String::new(),
                Some(v) => v
                    .as_str()
                    .ok_or("fit.json: frame.pose needs a string")?
                    .to_string(),
            },
            scale: num(f, "scale")?,
            offset: DVec3::new(o[0], o[1], o[2]),
            lift: num(f, "lift")?,
            body_top: num(f, "body_top")?,
            body_base: num(f, "body_base")?,
            body_k: nums(f, "body_k")?,
            depth_ratio: pair(f, "depth_ratio")?,
            axis_y_c: pair(f, "axis_y")?,
            hat_band: num(f, "hat_band")?,
            shapes: [shape("slim")?, shape("chubby")?],
            bumps: [arr2(&bumps[0])?, arr2(&bumps[1])?],
            targets,
            eye_z: (num(head, "eye_z_min")?, num(head, "eye_z_max")?),
            head_top: 0.0,
            verts,
            tris,
        };
        if fit.scale.is_nan() || fit.scale <= 0.0 {
            return Err(format!(
                "fit.json: frame.scale {} must be above 0",
                fit.scale
            ));
        }
        // the body's sections clamp design z into (body_base, body_top)
        if !(fit.body_top >= 0.0 && fit.body_base + 1e-6 <= fit.body_top - 1e-6) {
            return Err(format!(
                "fit.json: body_base {} must be below body_top {}, and body_top not below 0",
                fit.body_base, fit.body_top
            ));
        }
        fit.head_top = fit.model_z(fit.body_top);
        fit.tripwires(doc)?;
        Ok(fit)
    }

    pub fn design_z(&self, z: f64) -> f64 {
        (z - self.offset.z) / self.scale
    }

    pub fn model_z(&self, z: f64) -> f64 {
        self.scale * z + self.offset.z
    }

    /// y of the body's centre line at model height z.
    pub fn axis_y(&self, z: f64) -> f64 {
        let zd = self.design_z(z).clamp(0.0, self.body_top);
        self.scale * (self.axis_y_c[0] + self.axis_y_c[1] * zd) + self.offset.y
    }

    /// Half width and half depth of the body's elliptical section at model height z.
    pub fn section(&self, z: f64) -> (f64, f64) {
        let zd = self
            .design_z(z)
            .clamp(self.body_base + 1e-6, self.body_top - 1e-6);
        let w = (polyval(&self.body_k, zd) * (zd - self.body_base) * (self.body_top - zd))
            .max(0.0)
            .sqrt();
        (
            self.scale * w,
            self.scale * w * (self.depth_ratio[0] + self.depth_ratio[1] * zd),
        )
    }

    /// Width and depth factors of the body's sections at design height z for weight w, and the sections' centre y as
    /// modelled and at that weight.
    pub fn weight_section(&self, z: f64, w: f64) -> (f64, f64, f64, f64) {
        let zc = z.clamp(0.0, self.body_top);
        let yc = self.axis_y_c[0] + self.axis_y_c[1] * zc;
        if w == 0.0 {
            return (1.0, 1.0, yc, yc);
        }
        let shape = &self.shapes[usize::from(w > 0.0)].1;
        let a = w.abs();
        let bump =
            |b: &[f64; 2]| (-((zc - b[0] * self.body_top) / (b[1] * self.body_top)).powi(2)).exp();
        let (b0, b1) = (bump(&self.bumps[0]), bump(&self.bumps[1]));
        let fac = |s: &[f64; 3]| 1.0 + a * (s[0] - 1.0 + s[1] * b0 + s[2] * b1);
        let (fx, fy) = (fac(&shape.width), fac(&shape.depth));
        let half_depth = (polyval(&self.body_k, zc) * (zc - self.body_base) * (self.body_top - zc))
            .max(0.0)
            .sqrt()
            * (self.depth_ratio[0] + self.depth_ratio[1] * zc);
        let front = shape.front * (1.0 - b1);
        (
            fx,
            fy,
            yc,
            yc - (2.0 * front - 1.0) * (fy - 1.0) * half_depth,
        )
    }

    /// Where a point on a hat (model units) is at body weight `w`: resized round the head with the head's section at the band.
    pub fn hat_morph(&self, p: DVec3, w: f64) -> DVec3 {
        let d = (p - self.offset) / self.scale;
        let band = self.design_z(self.hat_band + self.lift);
        let (fx, fy, yc, yc_w) = self.weight_section(band, w);
        let q = DVec3::new(d.x * fx, yc_w + (d.y - yc) * fy, d.z);
        q * self.scale + self.offset
    }

    fn tripwires(&self, doc: &Value) -> R<()> {
        let tw = doc
            .get("tripwires")
            .and_then(Value::as_array)
            .filter(|t| !t.is_empty())
            .ok_or("fit.json: no tripwires (rebuild it with qa/fit_json.py)")?;
        for t in tw {
            let (name, a) = (
                t.get("f").and_then(Value::as_str).unwrap_or(""),
                num(t, "a")?,
            );
            let want = nums(t, "v")?;
            let got: Vec<f64> = match name {
                "section" => {
                    let (w, d) = self.section(a);
                    vec![w, d]
                }
                "axis_y" => vec![self.axis_y(a)],
                "weight_section" => {
                    let (fx, fy, yc, yw) = self.weight_section(a, num(t, "w")?);
                    vec![fx, fy, yc, yw]
                }
                _ => return Err(format!("fit.json: unknown tripwire '{name}'")),
            };
            if got.len() != want.len() || got.iter().zip(&want).any(|(g, w)| (g - w).abs() > 1e-9) {
                return Err(format!(
                    "tripwire {name}({a}) differs: fit.json {want:?}, sculta-rig {got:?}; the dump and the formulas are out of step"
                ));
            }
        }
        Ok(())
    }

    /// The body's vertices and triangles, model units.
    pub fn body_mesh(&self) -> (&[DVec3], &[[usize; 3]]) {
        (&self.verts, &self.tris)
    }

    /// Distance along the unit ray `dir` from `origin` to the nearest body triangle within `max`, or None.
    pub fn ray_cast(&self, origin: DVec3, dir: DVec3, max: f64) -> Option<f64> {
        let mut best: Option<f64> = None;
        for t in &self.tris {
            let (a, b, c) = (self.verts[t[0]], self.verts[t[1]], self.verts[t[2]]);
            let (e1, e2) = (b - a, c - a);
            let p = dir.cross(e2);
            let det = e1.dot(p);
            if det.abs() < 1e-18 {
                continue;
            }
            let inv = 1.0 / det;
            let s = origin - a;
            let u = s.dot(p) * inv;
            if !(-1e-12..=1.0 + 1e-12).contains(&u) {
                continue;
            }
            let q = s.cross(e1);
            let v = dir.dot(q) * inv;
            if v < -1e-12 || u + v > 1.0 + 1e-12 {
                continue;
            }
            let d = e2.dot(q) * inv;
            if d > 0.0 && d <= max && best.is_none_or(|b| d < b) {
                best = Some(d);
            }
        }
        best
    }
}

/// The head as hats see it: the band a hat sits on (`clear` above the eye domes' tops) and the dome's centre (the hat's pivot).
pub struct Head<'a> {
    pub fit: &'a Fit,
    pub eye_top: f64,
    pub eye_z: f64,
    pub band: f64,
    pub top: f64,
    pub band_r: f64,
    pub pivot: DVec3,
    pub gap: f64,
    pub skin: f64,
}

impl<'a> Head<'a> {
    pub fn new(fit: &'a Fit, clear: f64, gap: f64, skin: f64) -> Head<'a> {
        let eye_top = fit.eye_z.1;
        let band = eye_top + clear;
        let top = fit.head_top;
        let band_r = fit.section(band).0;
        let dome_z = (top * top - band_r * band_r - band * band) / (2.0 * (top - band));
        Head {
            fit,
            eye_top,
            eye_z: (fit.eye_z.1 + fit.eye_z.0) / 2.0,
            band,
            top,
            band_r,
            pivot: DVec3::new(0.0, fit.axis_y(dome_z), dome_z),
            gap,
            skin,
        }
    }

    pub fn radius(&self, z: f64) -> f64 {
        self.fit.section(z.min(self.top - 1e-5)).0
    }

    pub fn ratio(&self, z: f64) -> f64 {
        let (w, d) = self.fit.section(z.clamp(self.band - 0.05, self.top - 0.01));
        d / w
    }

    /// (r, z) profile of a hat's inside, from `z_from` up the head to a pole, `gap` off it.
    pub fn inside(&self, z_from: f64, step: f64, gap: f64) -> R<Vec<(f64, f64)>> {
        let stop = self.top - 0.015;
        // a zero step is infinity here and a negative one walks away from the pole
        if step.is_nan() || step <= 0.0 {
            return Err(format!("'inside_step' = {step} must be above 0"));
        }
        let n = size(((stop - z_from) / step).ceil().max(0.0), "inside_step")?;
        let mut zs: Vec<f64> = (0..n).map(|i| z_from + i as f64 * step).collect();
        zs.push(self.top - 0.006);
        let mut out: Vec<(f64, f64)> = zs.iter().map(|&z| (self.radius(z) + gap, z)).collect();
        out.push((0.0, self.top + gap));
        Ok(out)
    }

    /// Squeeze a hat made round about the z axis (y < 0 in front) to the head's sections and centre it on the body's
    /// centre line, then tip it back by `tilt` degrees about the pivot (the front rises).
    pub fn squeeze_tilt(&self, v: DVec3, tilt: f64) -> DVec3 {
        let y = self.fit.axis_y(v.z.clamp(self.band - 0.1, self.top)) + v.y * self.ratio(v.z);
        tip(DVec3::new(v.x, y, v.z), self.pivot, tilt)
    }

    /// A hat put on the head: squeezed, tipped, its front lowered or raised onto the band, then its inside (vertex indices
    /// `inner`) laid on the head `gap` off and every other point kept `gap + skin` off it, along rays from the pivot.
    pub fn place(&self, verts: &[DVec3], inner: &[usize], tilt: f64, gap: f64) -> Vec<DVec3> {
        let mut v: Vec<DVec3> = verts.iter().map(|&p| self.squeeze_tilt(p, tilt)).collect();
        if !inner.is_empty() {
            let front = inner
                .iter()
                .copied()
                .fold(inner[0], |b, i| if v[i].y < v[b].y { i } else { b });
            let dz = self.band - v[front].z;
            v.iter_mut().for_each(|p| p.z += dz);
        }
        let is_inner: std::collections::HashSet<usize> = inner.iter().copied().collect();
        for (i, p) in v.iter_mut().enumerate() {
            let d = *p - self.pivot;
            let length = d.length();
            let Some(head) = self.fit.ray_cast(self.pivot, d / length, 2.0) else {
                continue;
            };
            let want = if is_inner.contains(&i) {
                head + gap
            } else {
                length.max(head + gap + self.skin)
            };
            *p = self.pivot + d / length * want;
        }
        v
    }
}

/// Rotate `p` about the x axis through `pivot` by `-tilt` degrees (Blender `Matrix.Rotation(-tilt, 3, 'X')`).
pub fn tip(p: DVec3, pivot: DVec3, tilt: f64) -> DVec3 {
    let (s, c) = (-tilt).to_radians().sin_cos();
    let d = p - pivot;
    DVec3::new(d.x, c * d.y - s * d.z, s * d.y + c * d.z) + pivot
}
