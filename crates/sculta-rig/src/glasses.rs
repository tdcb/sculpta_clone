//! Glasses recipes: frames lofted along a lens outline in front of a pair of eye domes. Every number comes from the `items`
//! entry of the fit.json (`kind` frame | heart | aviator, `params`, `materials`) and from its `glasses_env` (the eye domes,
//! the slim keys of the domes and the skin, the glasses' slim / chubby shift) and `sdf` (the body field that shift and the
//! temples' skin morph are read from); this file holds only the geometry.
use crate::fit::{interp, linspace, num, nums, Fit, R};
use crate::geom::{tri_normal, Bvh};
use crate::glasses_tex::{lens_png, wire_png};
use crate::hats::{materials, pairs};
use crate::item::{Built, Image};
use crate::mesh::Piece;
use crate::sdf::{self, Part, Shape};
use crate::tex::{fmod, smoothstep};
use glam::{DVec2, DVec3, Vec3};
use serde_json::Value;
use std::f64::consts::PI;

const HEAD: &str = "head";

fn opt(p: &Value, k: &str) -> Option<f64> {
    p.get(k).and_then(Value::as_f64)
}

fn vec3s(flat: &[f64]) -> Vec<DVec3> {
    flat.chunks_exact(3)
        .map(|c| DVec3::new(c[0], c[1], c[2]))
        .collect()
}

fn f32s(v: &[DVec3]) -> Vec<Vec3> {
    v.iter().map(|p| p.as_vec3()).collect()
}

fn u32s(t: &[[usize; 3]]) -> Vec<[u32; 3]> {
    t.iter().map(|t| t.map(|i| i as u32)).collect()
}

/// numpy's median.
fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

fn unit(v: DVec3) -> DVec3 {
    v / v.length()
}

/// `Matrix.Rotation(deg, 3, axis) @ v`.
fn rotate(v: DVec3, axis: DVec3, deg: f64) -> DVec3 {
    let (k, a) = (unit(axis), deg.to_radians());
    v * a.cos() + k.cross(v) * a.sin() + k * (k.dot(v) * (1.0 - a.cos()))
}

// ---------------------------------------------------------------- the toolkit: curves, tubes, rings

/// n points evenly spaced along the closed polyline p.
fn evenly(p: &[DVec2], n: usize) -> Vec<DVec2> {
    let mut s = vec![0.0];
    for i in 0..p.len() {
        s.push(s[i] + (p[(i + 1) % p.len()] - p[i]).length());
    }
    let total = *s.last().unwrap_or(&0.0);
    let (xs, ys): (Vec<f64>, Vec<f64>) = p.iter().chain(p.first()).map(|q| (q.x, q.y)).unzip();
    linspace(0.0, total, n, false)
        .into_iter()
        .map(|w| DVec2::new(interp(w, &s, &xs), interp(w, &s, &ys)))
        .collect()
}

/// The image-right lens's rim, closed and counter-clockwise, as (across, up) offsets in eye radii; the nose is towards -across.
/// Only the round outline: it is the one a shipped pair uses.
fn lens_curve(shape: &str, size: (f64, f64), n: usize) -> R<Vec<DVec2>> {
    if shape != "round" {
        return Err(format!("glasses: lens outline '{shape}' is not ported"));
    }
    let p: Vec<DVec2> = linspace(0.0, 2.0 * PI, n * 8, false)
        .into_iter()
        .map(|t| DVec2::new(size.0 * t.cos(), size.1 * t.sin()))
        .collect();
    Ok(evenly(&p, n))
}

type Mesh = (Vec<DVec3>, Vec<Vec<usize>>);

/// An open tube with flat-ish caps along points (bridges, temples).
fn bar(points: &[DVec3], hw: f64, hd: f64, normal: DVec3, sides: usize) -> Mesh {
    let n = points.len();
    let (mut verts, mut faces) = (vec![], vec![]);
    let tangent = |i: usize| points[(i + 1).min(n - 1)] - points[i.saturating_sub(1)];
    for (i, &p) in points.iter().enumerate() {
        let t = unit(tangent(i));
        let side = unit(t.cross(normal));
        let up = side.cross(t);
        for k in 0..sides {
            let a = 2.0 * PI * k as f64 / sides as f64;
            verts.push(p + side * (hw * a.cos()) + up * (hd * a.sin()));
        }
    }
    for i in 0..n - 1 {
        for k in 0..sides {
            let k2 = (k + 1) % sides;
            faces.push(vec![
                i * sides + k,
                i * sides + k2,
                (i + 1) * sides + k2,
                (i + 1) * sides + k,
            ]);
        }
    }
    for (end, dir) in [(0, -1.0), (n - 1, 1.0)] {
        let c = verts.len();
        verts.push(points[end] + unit(tangent(end)) * (dir * hw * 0.6));
        for k in 0..sides {
            let (a, b) = (end * sides + k, end * sides + (k + 1) % sides);
            faces.push(if dir < 0.0 {
                vec![a, c, b]
            } else {
                vec![b, c, a]
            });
        }
    }
    (verts, faces)
}

/// A rim tube with an elliptical section along a closed curve lying in a plane with the given normal.
fn sweep(curve: &[DVec3], normal: DVec3, hw: f64, hd: f64, sides: usize) -> Mesh {
    let n = curve.len();
    let centre = curve.iter().sum::<DVec3>() / n as f64;
    let mut verts = vec![];
    for i in 0..n {
        let t = unit(curve[(i + 1) % n] - curve[(i + n - 1) % n]);
        let mut out = t.cross(normal);
        if out.dot(curve[i] - centre) < 0.0 {
            out = -out;
        }
        for k in 0..sides {
            let a = 2.0 * PI * k as f64 / sides as f64;
            verts.push(curve[i] + out * (hw * a.cos()) + normal * (hd * a.sin()));
        }
    }
    let faces = (0..n)
        .flat_map(|i| {
            (0..sides).map(move |k| {
                let j = (i + 1) % n;
                vec![
                    i * sides + k,
                    j * sides + k,
                    j * sides + (k + 1) % sides,
                    i * sides + (k + 1) % sides,
                ]
            })
        })
        .collect();
    (verts, faces)
}

/// Quads between consecutive rings: a closed loop, or an open tube whose ends must be buried.
fn rings_mesh(rings: &[Vec<DVec3>], looped: bool) -> Mesh {
    let (s, k) = (rings.len(), rings[0].len());
    let mut faces = vec![];
    for i in 0..(if looped { s } else { s - 1 }) {
        for j in 0..k {
            let (i2, j2) = ((i + 1) % s, (j + 1) % k);
            faces.push(vec![i * k + j, i * k + j2, i2 * k + j2, i2 * k + j]);
        }
    }
    (rings.concat(), faces)
}

/// Faces wound so they face `dir` (a flat lens).
fn facing(verts: &[DVec3], faces: Vec<Vec<usize>>, dir: DVec3) -> Vec<Vec<usize>> {
    let f = &faces[0];
    let (a, b, c) = (verts[f[0]], verts[f[1]], verts[f[2]]);
    if (b - a).cross(c - a).dot(dir) > 0.0 {
        faces
    } else {
        faces
            .into_iter()
            .map(|f| f.into_iter().rev().collect())
            .collect()
    }
}

/// A closed ellipsoid (pads): `axes` are its unit axes, `radii` the half sizes along them.
fn ellipsoid(centre: DVec3, axes: [DVec3; 3], radii: [f64; 3]) -> Mesh {
    let (rings, segs) = (6usize, 10usize);
    let mut verts = vec![centre - axes[2] * radii[2]];
    for i in 1..rings {
        let t = PI * i as f64 / rings as f64;
        for j in 0..segs {
            let u = 2.0 * PI * j as f64 / segs as f64;
            verts.push(
                centre
                    + axes[0] * (radii[0] * t.sin() * u.cos())
                    + axes[1] * (radii[1] * t.sin() * u.sin())
                    - axes[2] * (radii[2] * t.cos()),
            );
        }
    }
    verts.push(centre + axes[2] * radii[2]);
    let mut faces: Vec<Vec<usize>> = (0..segs)
        .map(|j| vec![0, 1 + (j + 1) % segs, 1 + j])
        .collect();
    for i in 0..rings - 2 {
        for j in 0..segs {
            let (a, b) = (1 + i * segs + j, 1 + i * segs + (j + 1) % segs);
            faces.push(vec![a, b, b + segs, a + segs]);
        }
    }
    let top = verts.len() - 1;
    let last = 1 + (rings - 2) * segs;
    faces.extend((0..segs).map(|j| vec![top, last + j, last + (j + 1) % segs]));
    (verts, faces)
}

/// (u 0.5, v = (1 + n . light) / 2) per vertex with n the vertex normal of the faces (wound outward).
fn lit_uv(verts: &[DVec3], faces: &[Vec<usize>], light: DVec3) -> Vec<[f64; 2]> {
    let l = unit(light);
    let mut n = vec![DVec3::ZERO; verts.len()];
    for f in faces {
        let fnorm = (verts[f[1]] - verts[f[0]]).cross(verts[f[2]] - verts[f[0]]);
        let fnorm = fnorm / fnorm.length().max(1e-12);
        for &i in f {
            n[i] += fnorm;
        }
    }
    n.into_iter()
        .map(|n| {
            let n = n / n.length().max(1e-12);
            [0.5, (1.0 + n.dot(l)) / 2.0]
        })
        .collect()
}

// ---------------------------------------------------------------- the art's tables

/// (n, 2) points (x to the temple, y up, from the pupils' midpoint) of a polar table about `centre`, 0.5 degrees apart, times `scale`.
fn art_curve(centre: &[f64], step: f64, radii: &[f64], scale: f64, n: usize) -> R<Vec<DVec2>> {
    if radii.is_empty() || !step.is_finite() || step <= 0.0 || centre.len() < 2 {
        return Err("glasses: an art curve needs radii, a positive step and a centre".into());
    }
    let mut tab: Vec<f64> = sdf::arange(0.0, 360.0, step)
        .iter()
        .map(|d| d.to_radians())
        .collect();
    tab.push(2.0 * PI);
    let mut r = radii.to_vec();
    r.push(radii[0]);
    if r.len() != tab.len() {
        return Err(format!("glasses: {} radii for a {step}° step", radii.len()));
    }
    Ok(linspace(0.0, 2.0 * PI, n, false)
        .into_iter()
        .map(|a| {
            let rr = interp(a, &tab, &r);
            DVec2::new(centre[0] + rr * a.cos(), centre[1] + rr * a.sin()) * scale
        })
        .collect())
}

/// Per-sample cost of walking closed polylines sampled alike: their mean length plus `turn` units per radian of turning.
fn step_costs(curves: &[&[DVec2]], turn: f64) -> Vec<f64> {
    let mut step = vec![0.0; curves[0].len()];
    for p in curves {
        let n = p.len();
        let seg: Vec<DVec2> = (0..n).map(|i| p[(i + 1) % n] - p[i]).collect();
        let hdg: Vec<f64> = seg.iter().map(|s| s.y.atan2(s.x)).collect();
        for i in 0..n {
            step[i] += seg[i].length()
                + turn * (fmod(hdg[(i + 1) % n] - hdg[i] + PI, 2.0 * PI) - PI).abs();
        }
    }
    step
}

/// Indices of `count` samples spaced by `step_costs` (np.unique(np.searchsorted(cost, linspace(...)))).
fn pick_samples(curves: &[&[DVec2]], count: usize, turn: f64) -> Vec<usize> {
    let step = step_costs(curves, turn);
    pick_by(&step, count)
}

fn pick_by(step: &[f64], count: usize) -> Vec<usize> {
    let mut cost = vec![0.0; step.len()];
    let mut acc = 0.0;
    for (c, s) in cost.iter_mut().zip(step) {
        acc += s;
        *c = acc - s;
    }
    let total = cost[cost.len() - 1] + step[step.len() - 1];
    let mut at: Vec<usize> = linspace(0.0, total, count, false)
        .into_iter()
        .map(|v| cost.partition_point(|&c| c < v).min(cost.len() - 1))
        .collect();
    at.dedup();
    at
}

// ---------------------------------------------------------------- the eyes and what the glasses rest on

struct Eye {
    centre: DVec3,
    radius: f64,
    front: f64,
}

/// Centres, radius and front of the eye domes (l = image left), from the dome mesh.
fn eye_centres(verts: &[DVec3]) -> R<[Eye; 2]> {
    let side = |left: bool| -> R<Eye> {
        let pts: Vec<&DVec3> = verts.iter().filter(|p| (p.x < 0.0) == left).collect();
        if pts.is_empty() {
            return Err("glasses_env: an eye dome without vertices".into());
        }
        let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
        for p in pts {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        Ok(Eye {
            centre: (lo + hi) / 2.0,
            radius: (hi.x - lo.x) / 2.0,
            front: lo.y,
        })
    };
    Ok([side(true)?, side(false)?])
}

/// What the glasses are fitted to: the eye domes, the skin, and the slim ones of both.
struct Env<'a> {
    fit: &'a Fit,
    eyes: [Eye; 2],
    eye_bvh: Bvh,
    body_bvh: Bvh,
    slim: Vec<Bvh>,
    shape: Shape,
    eye_at: Vec<DVec3>, // design units
    ws: Vec<f64>,       // the item's morph weights
}

impl<'a> Env<'a> {
    fn new(fit: &'a Fit, doc: &Value) -> R<Env<'a>> {
        let e = doc.get("glasses_env").ok_or("fit.json: no 'glasses_env'")?;
        let eye_v = vec3s(&nums(&e["eye"], "verts")?);
        let eye_t: Vec<[usize; 3]> = nums(&e["eye"], "tris")?
            .chunks_exact(3)
            .map(|c| [c[0] as usize, c[1] as usize, c[2] as usize])
            .collect();
        let (bv, bt) = fit.body_mesh();
        let fits = |n: usize, t: &[[usize; 3]], what: &str| -> R<()> {
            match t.iter().flatten().any(|&i| i >= n) {
                true => Err(format!(
                    "glasses_env: {what} triangles index past its {n} vertices"
                )),
                false => Ok(()),
            }
        };
        fits(eye_v.len(), &eye_t, "eye")?;
        // the slim keys exist when the host's build made them (a missing one is left out, as the host does)
        let mut slim = vec![];
        for (holder, k, tris) in [(&e["eye"], "slim", &eye_t[..]), (e, "body_slim", bt)] {
            if holder.get(k).is_some_and(Value::is_array) {
                let pts = vec3s(&nums(holder, k)?);
                fits(pts.len(), tris, k)?;
                slim.push(Bvh::new(&f32s(&pts), &u32s(tris)));
            }
        }
        let shape = Shape::from_json(doc.get("sdf").ok_or("fit.json: no 'sdf'")?, &fit.pose)?;
        let eye_at: Vec<DVec3> = vec3s(
            &e["eye_at"]
                .as_array()
                .ok_or("glasses_env: no eye_at")?
                .iter()
                .flat_map(|p| p.as_array().into_iter().flatten().filter_map(Value::as_f64))
                .collect::<Vec<f64>>(),
        );
        let env = Env {
            fit,
            eyes: eye_centres(&eye_v)?,
            eye_bvh: Bvh::new(&f32s(&eye_v), &u32s(&eye_t)),
            body_bvh: Bvh::new(&f32s(bv), &u32s(bt)),
            slim,
            shape,
            eye_at: eye_at
                .iter()
                .map(|&p| (p - fit.offset) / fit.scale)
                .collect(),
            ws: fit.targets.iter().map(|t| t.1).collect(),
        };
        // the tripwire: the shift recomputed here against the one the host dumped
        for (name, w) in &fit.targets {
            let want = nums(&e["morph"], name)?;
            let got = env.shift(*w);
            if want.len() != 3 || (0..3).any(|k| (got[k] - want[k]).abs() > 1e-8) {
                return Err(format!(
                    "glasses_env.morph.{name} differs: fit.json {want:?}, sculta-rig {got:?}; the dump and the body field are out of step"
                ));
            }
        }
        Ok(env)
    }

    /// weight_points('glasses'): every part moves by the mean shift of her eyes' centres (model units).
    fn shift(&self, w: f64) -> DVec3 {
        let moved = sdf::face_shift(&self.shape, &self.eye_at, w, false, &sdf::field);
        let n = self.eye_at.len() as f64;
        moved
            .iter()
            .zip(&self.eye_at)
            .map(|(m, e)| *m - *e)
            .sum::<DVec3>()
            / n
            * self.fit.scale
    }

    /// weight_points('body') of model-unit points: onto the skin's field at weight w.
    fn skin_at(&self, p: &[DVec3], w: f64) -> Vec<DVec3> {
        let (s, o) = (self.fit.scale, self.fit.offset);
        let d: Vec<DVec3> = p.iter().map(|&q| (q - o) / s).collect();
        let parts = [Part::Body, Part::FootL, Part::FootR];
        sdf::weight_snap(&self.shape, &d, w, &sdf::armless_field, &parts)
            .into_iter()
            .map(|q| q * s + o)
            .collect()
    }
}

/// y of the first hit of the ray from `o` along +y within `max` (the host's float32 BVH: its origin and hit are float32).
fn ray_up(b: &Bvh, o: DVec3, max: f64) -> Option<f64> {
    let o32 = o.as_vec3();
    b.ray(o32, Vec3::Y, max as f32)
        .map(|(t, _)| (o32.y + t) as f64)
}

/// The piece's slim / chubby shapes (model units): the frame's shift, and for `mix` > 0 towards the skin's.
struct Pieces {
    pieces: Vec<Piece>,
    mix: Vec<Option<Vec<f64>>>,
}

impl Pieces {
    fn push(&mut self, name: &str, mesh: Mesh, mat: usize, recalc: bool) -> usize {
        let orig = if recalc { mesh.1.clone() } else { vec![] };
        let mut p = Piece::new(name, mesh.0, mesh.1, HEAD, mat);
        if recalc {
            p = p.recalc();
            // the host flips a face keeping its first corner ([a,b,c,d] -> [a,d,c,b]), which decides the corners a
            // quad's first-three-corners normal reads
            for (f, o) in p.faces.iter_mut().zip(&orig) {
                if f != o {
                    *f = std::iter::once(o[0])
                        .chain(o[1..].iter().rev().copied())
                        .collect();
                }
            }
        }
        self.pieces.push(p);
        self.mix.push(None);
        self.pieces.len() - 1
    }

    fn finish(mut self, env: &Env) -> Vec<Piece> {
        let shifts: Vec<DVec3> = env.ws.iter().map(|&w| env.shift(w)).collect();
        for (p, mix) in self.pieces.iter_mut().zip(&self.mix) {
            let mut all = vec![];
            for (&w, &shift) in env.ws.iter().zip(&shifts) {
                let mut moved: Vec<DVec3> = p.verts.iter().map(|&v| v + shift).collect();
                if let Some(mix) = mix {
                    let skin = env.skin_at(&p.verts, w);
                    for (i, m) in moved.iter_mut().enumerate() {
                        *m += (skin[i] - *m) * mix[i];
                    }
                }
                all.push(moved);
            }
            p.morph = Some(all);
        }
        self.pieces
    }
}

/// A temple bar along `path` whose slim / chubby shapes go from the frame's (at its start) to her skin's (at its end).
fn temple(
    out: &mut Pieces,
    path: &[DVec3],
    radius: f64,
    depth: f64,
    sides: usize,
    name: &str,
    ys: Option<(f64, f64)>,
) {
    let mesh = bar(path, radius, depth, DVec3::Z, sides);
    let (y0, y1) = ys.unwrap_or((path[0].y, path[path.len() - 1].y));
    let mix = mesh.0.iter().map(|v| smoothstep(v.y, y0, y1)).collect();
    let i = out.push(name, mesh, 0, true);
    out.mix[i] = Some(mix);
}

// ---------------------------------------------------------------- where a pair sits

/// Her eye domes' middle, the across / up / view axes, and per side the lens plane turned `wrap` degrees (outer side back
/// towards her); `to3` maps the art's xy (x to that side's temple, from her pupils' midpoint) onto that plane.
struct Frame<'a> {
    env: &'a Env<'a>,
    across: DVec3,
    up: DVec3,
    view: DVec3,
    mid: DVec3,
    plane_y: f64,
    wrap: f64,
    shift: f64,
    inner_x: f64,
    pivot_x: f64,
    lift: f64,
    slim_shift: DVec3,
}

fn axes_of(eyes: &[Eye; 2]) -> (DVec3, DVec3) {
    let (cl, cr) = (eyes[0].centre, eyes[1].centre);
    let across = unit(DVec3::new(cr.x - cl.x, 0.0, cr.z - cl.z));
    let up = DVec3::new(0.0, -1.0, 0.0).cross(across);
    (across, if up.z < 0.0 { -up } else { up })
}

impl<'a> Frame<'a> {
    fn new(env: &'a Env, wrap: f64, spec: &Value, gap: f64) -> R<Frame<'a>> {
        let eyes = &env.eyes;
        let (across, up) = axes_of(eyes);
        let sc = num(spec, "scale")?;
        let art_cx = nums(spec, "centre")?[0] * sc;
        let half = (eyes[1].centre - eyes[0].centre).length() / 2.0;
        let shift = opt(spec, "pupil").map_or(0.0, |p| half - p * sc);
        let inner_x = num(spec, "inner_x")? * sc;
        Ok(Frame {
            env,
            across,
            up,
            view: DVec3::new(0.0, -1.0, 0.0),
            mid: (eyes[0].centre + eyes[1].centre) / 2.0,
            plane_y: eyes[0].front.min(eyes[1].front) - gap,
            wrap,
            shift,
            inner_x,
            pivot_x: art_cx + shift,
            lift: opt(spec, "lift").unwrap_or(0.0),
            slim_shift: env.shift(-1.0),
        })
    }

    fn axes(&self, sign: f64) -> (DVec3, DVec3) {
        (
            rotate(self.across * sign, self.up, self.wrap * sign),
            rotate(self.view, self.up, self.wrap * sign),
        )
    }

    fn mapx(&self, x: f64) -> f64 {
        if x >= self.inner_x {
            x + self.shift
        } else {
            x * (self.inner_x + self.shift) / self.inner_x
        }
    }

    fn to3(&self, sign: f64, xy: &[DVec2], depth: &dyn Fn(usize) -> f64) -> Vec<DVec3> {
        let (ax, normal) = self.axes(sign);
        let p = self.mid + self.across * sign * self.pivot_x;
        let pivot = DVec3::new(p.x, self.plane_y, p.z);
        xy.iter()
            .enumerate()
            .map(|(i, q)| {
                pivot
                    + ax * (self.mapx(q.x) - self.pivot_x)
                    + self.up * (q.y + self.lift)
                    + normal * depth(i)
            })
            .collect()
    }

    fn to3_at(&self, sign: f64, xy: DVec2, depth: f64) -> DVec3 {
        self.to3(sign, &[xy], &|_| depth)[0]
    }

    /// How far behind a point (+y) her eye domes or skin start (negative: it is inside her); at her slim weight too.
    fn clearance(&self, p: DVec3) -> f64 {
        let mut best: f64 = 1.0;
        let mut cast = |b: &Bvh, q: DVec3| {
            if let Some(y) = ray_up(b, q - DVec3::new(0.0, 0.5, 0.0), 2.0) {
                best = best.min(y - q.y);
            }
        };
        cast(&self.env.eye_bvh, p);
        cast(&self.env.body_bvh, p);
        for b in &self.env.slim {
            cast(b, p + self.slim_shift);
        }
        best
    }

    /// The distance to her eye domes or skin, whichever is nearer (negative: behind the surface it faces).
    fn surface_gap(&self, p: DVec3) -> f64 {
        let mut best: f64 = 1.0;
        for b in [&self.env.eye_bvh, &self.env.body_bvh] {
            if let Some(n) = b.nearest(p.as_vec3(), f32::INFINITY) {
                let [a, bb, c] = b.tri_pts(n.tri);
                let nor = tri_normal(a, bb, c);
                let d = n.dist as f64;
                best = best.min(if (p.as_vec3() - n.point).dot(nor) >= 0.0 {
                    d
                } else {
                    -d
                });
            }
        }
        best
    }

    /// (nearest point on her skin, outward normal) for p.
    fn skin(&self, p: DVec3) -> (DVec3, DVec3) {
        let b = &self.env.body_bvh;
        let Some(n) = b.nearest(p.as_vec3(), f32::INFINITY) else {
            return (p, DVec3::Y);
        };
        let [a, bb, c] = b.tri_pts(n.tri);
        let nor = tri_normal(a, bb, c).as_dvec3();
        let loc = n.point.as_dvec3();
        let centre = DVec3::new(0.0, self.env.fit.axis_y(p.z), p.z);
        (
            loc,
            if (loc - centre).dot(nor) > 0.0 {
                nor
            } else {
                -nor
            },
        )
    }

    /// A temple's path: from `start` straight back, level, until it rests on her skin (its end sunk 30 % of its radius) or
    /// `length` runs out.
    fn hug_head(&self, start: DVec3, length: f64, radius: f64, step: f64) -> R<Vec<DVec3>> {
        if step.is_nan() || step <= 0.0 {
            return Err(format!("temple_step must be > 0, got {step}"));
        }
        let (mut pts, mut p) = (vec![start], start);
        while (p - pts[0]).length() < length {
            let q = p + DVec3::new(0.0, step, 0.0);
            let (loc, nor) = self.skin(q);
            if (q - loc).dot(nor) < radius * 0.7 {
                pts.push(loc + nor * (radius * 0.7));
                break;
            }
            pts.push(q);
            p = q;
        }
        Ok(pts)
    }

    /// Moves the pieces `idx` towards the viewer until their back clears her eye domes and skin by `gap`; returns the distance.
    fn push_forward(&mut self, out: &mut Pieces, idx: &[usize], gap: f64) -> f64 {
        let mut least = f64::MAX;
        for &i in idx {
            let p = &out.pieces[i];
            for f in &p.faces {
                let (a, b, c) = (p.verts[f[0]], p.verts[f[1]], p.verts[f[2]]);
                for u in 0..5usize {
                    for v in 0..5 - u {
                        let w = 4 - u - v;
                        let q = (a * u as f64 + b * v as f64 + c * w as f64) / 4.0;
                        least = least.min(self.clearance(q));
                    }
                }
            }
        }
        let need = gap - least;
        if need > 0.0 {
            for &i in idx {
                out.pieces[i].verts.iter_mut().for_each(|v| v.y -= need);
            }
            self.plane_y -= need;
        }
        need.max(0.0)
    }
}

// ---------------------------------------------------------------- round and black glasses

/// The black glasses' front in eye radii (x towards the temple, y up, from the opening's centre): the lens opening and the
/// frame's outline from the item art's tables, matched point for point along rays, `samples` of them spaced by length and turning.
struct Front {
    inner: Vec<DVec2>,
    outer: Vec<DVec2>,
    flat: Vec<f64>,
    spread: f64,
    bridge_end: DVec2,
    bridge_edge: DVec2,
    hinge: DVec2,
}

fn acetate_outline(spec: &Value) -> R<Front> {
    let (k, art, way) = (num(spec, "scale")?, &spec["art_front"], &spec["wayfarer"]);
    let (step, spread, clamp) = (num(art, "step")?, num(art, "spread")?, num(art, "clamp")?);
    let rays = 1440;
    let ang = linspace(0.0, 2.0 * PI, rays, false);
    let mut tab: Vec<f64> = sdf::arange(0.0, 360.0, step)
        .iter()
        .map(|d| d.to_radians())
        .collect();
    tab.push(2.0 * PI);
    let at = |radii: Vec<f64>| -> Vec<DVec2> {
        let mut r = radii.clone();
        r.push(radii[0]);
        ang.iter()
            .map(|&a| {
                let rr = interp(a, &tab, &r) * k;
                DVec2::new(rr * a.cos(), rr * a.sin())
            })
            .collect()
    };
    let (pi, po) = (at(nums(art, "inner")?), at(nums(art, "outer")?));
    let turn = num(way, "turn")?;
    let turning = |p: &[DVec2]| -> Vec<f64> {
        let n = p.len();
        let h: Vec<f64> = (0..n)
            .map(|i| {
                let s = p[(i + 1) % n] - p[i];
                s.y.atan2(s.x)
            })
            .collect();
        (0..n)
            .map(|i| (fmod(h[(i + 1) % n] - h[i] + PI, 2.0 * PI) - PI).abs())
            .collect()
    };
    let n = rays;
    let (ti, to) = (turning(&pi), turning(&po));
    let step_c: Vec<f64> = (0..n)
        .map(|i| {
            let j = (i + 1) % n;
            ((pi[j] - pi[i]).length() + (po[j] - po[i]).length()) / 2.0
                + turn * (ti[i] + to[i]) / 2.0
        })
        .collect();
    let pick = pick_by(&step_c, crate::fit::size(num(way, "samples")?, "samples")?);
    let x_stop = -(spread - clamp) * k;
    let y_b = nums(spec, "bridge")?[1] * k;
    let ear = crate::fit::need(nums(art, "ear")?, 2, "ear")?;
    Ok(Front {
        inner: pick.iter().map(|&i| pi[i]).collect(),
        outer: pick.iter().map(|&i| po[i]).collect(),
        flat: pick
            .iter()
            .map(|&i| 1.0 - smoothstep(po[i].x - x_stop, 0.0, 0.3 * k))
            .collect(),
        spread: spread * k,
        bridge_end: DVec2::new(x_stop + 0.12 * k, y_b),
        bridge_edge: DVec2::new(x_stop, y_b),
        hinge: DVec2::new(ear[0] - 0.12, ear[1]) * k,
    })
}

/// (4, 2) offsets (across from the inner edge, depth towards the viewer) of the bar's section, the profile scaled to `width`
/// and `half_depth`; `flat` eases the front's slope off so it is level where two parts meet.
fn acetate_section(
    width: f64,
    half_depth: f64,
    flat: f64,
    profile: &[(f64, f64)],
    ease: bool,
) -> Vec<DVec2> {
    let mut sec = profile.to_vec();
    if ease {
        sec[2].1 += (1.0 - sec[2].1) * flat;
    }
    sec.iter()
        .map(|&(a, b)| DVec2::new(a * width, b * half_depth))
        .collect()
}

fn frame_item(env: &Env, p: &Value) -> R<Vec<Piece>> {
    let eyes = &env.eyes;
    let r = (eyes[0].radius + eyes[1].radius) / 2.0;
    let rim = crate::fit::need(nums(p, "rim")?, 2, "rim")?;
    let (hw, hd) = (rim[0] * r, rim[1] * r);
    let gap = opt(p, "gap").map_or(num(p, "gap_glasses"), Ok)?;
    let front = eyes[0].front.min(eyes[1].front) - gap - hd;
    let (cl, cr) = (eyes[0].centre, eyes[1].centre);
    let (across, up) = axes_of(eyes);
    let shape = p["shape"].as_str().unwrap_or("");
    let acetate = shape == "wayfarer";
    let (front2d, curve, spread);
    if acetate {
        let f = acetate_outline(p)?;
        spread = ((cr - cl).length() / 2.0).max(f.spread * r);
        front2d = Some(f);
        curve = vec![];
    } else {
        let size = crate::fit::need(nums(p, "size")?, 2, "size")?;
        let c = lens_curve(
            shape,
            (size[0], size[1]),
            crate::fit::size(num(p, "rim_samples")?, "rim_samples")?,
        )?;
        let lo = c.iter().map(|q| q.x).fold(f64::MAX, f64::min);
        spread = ((cr - cl).length() / 2.0).max(-lo * r + hw + 0.012 / 2.0);
        front2d = None;
        curve = c;
    }
    let wrap = num(p, "wrap")?;
    let mut middle = (cl + cr) / 2.0 + up * (opt(p, "lift").unwrap_or(0.0) * r);
    middle.y = front;
    let view = DVec3::new(0.0, -1.0, 0.0);
    let mut out = Pieces {
        pieces: vec![],
        mix: vec![],
    };
    let (mut inner, mut outer, mut tops) = ([DVec3::ZERO; 2], [DVec3::ZERO; 2], [DVec3::ZERO; 2]);
    for (si, sign) in [-1.0f64, 1.0].into_iter().enumerate() {
        let centre = middle + across * sign * spread;
        let normal = rotate(view, up, wrap * sign);
        let ax = rotate(across * sign, up, wrap * sign);
        if let Some(f) = &front2d {
            let to3 = |xy: DVec2, depth: f64| centre + (ax * xy.x + up * xy.y) * r + normal * depth;
            let way = &p["wayfarer"];
            let prof = pairs(way, "profile")?;
            let p_in: Vec<DVec3> = f.inner.iter().map(|&q| to3(q, 0.0)).collect();
            let p_out: Vec<DVec3> = f.outer.iter().map(|&q| to3(q, 0.0)).collect();
            let rings: Vec<Vec<DVec3>> = (0..p_in.len())
                .map(|i| {
                    let w = (p_out[i] - p_in[i]).length();
                    let d = (p_out[i] - p_in[i]) / w;
                    acetate_section(w, hd, f.flat[i], &prof, true)
                        .iter()
                        .map(|s| p_in[i] + d * s.x + normal * s.y)
                        .collect()
                })
                .collect();
            out.push("rim", rings_mesh(&rings, true), 0, true);
            inner[si] = to3(f.bridge_end, 0.0);
            outer[si] = to3(f.hinge, -hd * 0.5);
            tops[si] = to3(f.bridge_edge, 0.0);
            continue;
        }
        let mut pts: Vec<DVec3> = curve
            .iter()
            .map(|q| centre + ax * (q.x * r) + up * (q.y * r))
            .collect();
        if sign < 0.0 {
            pts.reverse();
        }
        out.push(
            "rim",
            sweep(
                &pts,
                normal,
                hw,
                hd,
                crate::fit::size(num(p, "rim_sides")?, "rim_sides")?,
            ),
            0,
            true,
        );
        let score = |f: &dyn Fn(f64, f64) -> f64, best_max: bool| -> DVec3 {
            let mut best = (pts[0], f64::NAN);
            for &q in &pts {
                let (along, upv) = ((q - centre).dot(ax), (q - centre).dot(up));
                let s = f(along, upv);
                if best.1.is_nan() || (best_max && s > best.1) || (!best_max && s < best.1) {
                    best = (q, s);
                }
            }
            best.0
        };
        inner[si] = score(&|a, u| a + 0.3 * u.abs(), false);
        outer[si] = score(&|a, u| a - 0.3 * u.abs(), true);
        tops[si] = score(&|a, u| u - 0.5 * a.abs(), true);
    }
    if acetate {
        let way = &p["wayfarer"];
        let half = nums(p, "bridge")?[0] * num(p, "scale")? * r / 2.0;
        let sec = acetate_section(
            2.0 * half,
            hd * 0.97,
            0.0,
            &pairs(way, "bridge_profile")?,
            false,
        );
        let rings: Vec<Vec<DVec3>> = [inner[0], tops[0], tops[1], inner[1]]
            .iter()
            .map(|&q| {
                sec.iter()
                    .map(|s| q + up * (s.x - half) + view * s.y)
                    .collect()
            })
            .collect();
        out.push("bridge", rings_mesh(&rings, false), 0, true);
    } else {
        let (a, c) = (inner[0], inner[1]);
        let mid = (a + c) / 2.0 + up * 0.012;
        let bridge = [
            a,
            a * 0.5 + mid * 0.5 + up * 0.002,
            mid,
            c * 0.5 + mid * 0.5 + up * 0.002,
            c,
        ];
        out.push(
            "bridge",
            bar(&bridge, hw * 0.75, hd * 0.8, view, 6),
            0,
            true,
        );
    }
    // short temples back from the outer rims, stopping short of the face
    for (si, sign) in [-1.0f64, 1.0].into_iter().enumerate() {
        let q = outer[si];
        let face_y = ray_up(&env.body_bvh, q + view * 0.2, 1.0).unwrap_or(q.y + 0.05);
        let back = (q.y + 0.01).max((q.y + 0.045).min(face_y - 0.012));
        let tip = DVec3::new(
            q.x + sign * hw * if acetate { -0.5 } else { 0.5 },
            back,
            q.z,
        );
        let (tr, td) = ((hw * 0.7).max(0.0035), (hd * 0.7).max(0.0035));
        out.push(
            "temple",
            bar(&[q, (q + tip) / 2.0, tip], tr, td, DVec3::Z, 6),
            0,
            true,
        );
    }
    Ok(out.finish(env))
}

// ---------------------------------------------------------------- heart sunglasses

fn heart_item(env: &Env, p: &Value) -> R<Vec<Piece>> {
    let sc = num(p, "scale")?;
    let centre = crate::fit::need(nums(p, "centre")?, 1, "centre")?;
    let (step, inner_t, outer_t) = (num(p, "step")?, nums(p, "inner")?, nums(p, "outer")?);
    let mut frame = Frame::new(env, num(p, "wrap")?, p, num(p, "gap_glasses")?)?;
    let pi = art_curve(&centre, step, &inner_t, sc, 720)?;
    let po = art_curve(&centre, step, &outer_t, sc, 720)?;
    let pick = pick_samples(
        &[&pi, &po],
        crate::fit::size(num(p, "samples")?, "samples")?,
        num(p, "turn")?,
    );
    let pi: Vec<DVec2> = pick.iter().map(|&i| pi[i]).collect();
    let po: Vec<DVec2> = pick.iter().map(|&i| po[i]).collect();
    let dense_o = art_curve(&centre, step, &outer_t, sc, 2880)?;
    let half: Vec<f64> = pi
        .iter()
        .map(|q| {
            dense_o
                .iter()
                .map(|d| (*d - *q).length())
                .fold(f64::MAX, f64::min)
                / 2.0
        })
        .collect();
    let sides = crate::fit::size(num(p, "sides")?, "sides")?;
    let depth = num(p, "depth")?;
    let a: Vec<f64> = linspace(0.0, 2.0 * PI, sides, false);
    let view = frame.view;
    let (mut out, mut lens) = (
        Pieces {
            pieces: vec![],
            mix: vec![],
        },
        vec![],
    );
    for sign in [-1.0f64, 1.0] {
        let (mut xi, mut xo) = (pi.clone(), po.clone());
        let mut hw = half.clone();
        if sign < 0.0 {
            xi.reverse();
            xo.reverse();
            hw.reverse();
        }
        let across2: Vec<DVec2> = xi
            .iter()
            .zip(&xo)
            .map(|(i, o)| (*o - *i) / (*o - *i).length())
            .collect();
        let rings: Vec<Vec<DVec3>> = (0..xi.len())
            .map(|j| {
                let c = (xi[j] + xo[j]) / 2.0;
                let w = (xo[j] - xi[j]).length() / 2.0;
                let ring2: Vec<DVec2> = a.iter().map(|t| c + across2[j] * (t.cos() * w)).collect();
                frame.to3(sign, &ring2, &|k| a[k].sin() * hw[j] * depth)
            })
            .collect();
        out.push("rim", rings_mesh(&rings, true), 0, true);
        let edge: Vec<DVec2> = (0..xi.len())
            .map(|j| xi[j] + across2[j] * (hw[j] * 0.9))
            .collect();
        let mean = edge.iter().sum::<DVec2>() / edge.len() as f64;
        let mut fan = vec![mean];
        fan.extend(&edge);
        let lv = frame.to3(sign, &fan, &|_| 0.0);
        let n = edge.len();
        let lf = facing(
            &lv,
            (0..n).map(|j| vec![0, 1 + j, 1 + (j + 1) % n]).collect(),
            view,
        );
        lens.push((lv, lf));
    }
    // the bridge: a block from inside one rim to inside the other at the art's height
    let br = crate::fit::need(nums(p, "bridge")?, 2, "bridge")?;
    let (yb, hb) = (br[0] * sc, br[1] * sc);
    let med = median(&half);
    let cx = centre[0] * sc;
    let x_in = dense_o
        .iter()
        .filter(|q| (q.y - yb).abs() < 0.004 && q.x < cx)
        .map(|q| q.x)
        .fold(f64::MAX, f64::min)
        + med * 1.2;
    let ends: Vec<DVec3> = [-1.0, 1.0]
        .iter()
        .map(|&s| frame.to3_at(s, DVec2::new(x_in, yb), 0.0))
        .collect();
    let hd = med * depth * 0.9;
    let bridge = [
        ends[0],
        ends[0] * 0.66 + ends[1] * 0.34,
        ends[0] * 0.34 + ends[1] * 0.66,
        ends[1],
    ];
    out.push("bridge", bar(&bridge, hb, hd, view, 12), 0, true);
    // lugs: short blocks out of the outer lobes, the temples start behind them
    let lug = crate::fit::need(nums(p, "lug")?, 3, "lug")?;
    let (ly, reach, lr) = (lug[0] * sc, lug[1], lug[2]);
    let x_out = dense_o
        .iter()
        .filter(|q| (q.y - ly).abs() < 0.004 && q.x > cx)
        .map(|q| q.x)
        .fold(f64::MIN, f64::max);
    let mut lugs = [DVec3::ZERO; 2];
    for (k, s) in [-1.0f64, 1.0].into_iter().enumerate() {
        let p0 = frame.to3_at(s, DVec2::new(x_out - med, ly), 0.0);
        let p1 = frame.to3_at(s, DVec2::new(x_out + reach * 0.5, ly), -med * depth * 0.5);
        out.push("lug", bar(&[p0, p1], lr, lr * 0.8, DVec3::Z, 8), 0, true);
        lugs[k] = p1;
    }
    for (lv, lf) in lens {
        out.push("lens", (lv, lf), 1, false);
    }
    let idx: Vec<usize> = (0..out.pieces.len()).collect();
    let moved = frame.push_forward(&mut out, &idx, num(p, "gap")?);
    for (k, _) in [-1.0f64, 1.0].into_iter().enumerate() {
        let start = lugs[k] + DVec3::new(0.0, -moved, 0.0);
        let path = frame.hug_head(
            start,
            num(p, "temple")?,
            num(p, "temple_r")?,
            opt(p, "temple_step").unwrap_or(0.005),
        )?;
        let tr = num(p, "temple_r")?;
        temple(&mut out, &path, tr, tr * 0.8, 8, "temple", None);
    }
    Ok(out.finish(env))
}

// ---------------------------------------------------------------- aviators

fn aviator_item(
    env: &Env,
    p: &Value,
    images: &mut Vec<(&'static str, Vec<u8>)>,
    exposure: f64,
) -> R<Vec<Piece>> {
    let sc = num(p, "scale")?;
    let centre = crate::fit::need(nums(p, "centre")?, 2, "centre")?;
    let cx = centre[0] * sc;
    let mut frame = Frame::new(env, num(p, "wrap")?, p, num(p, "gap_glasses")?)?;
    let rim2 = art_curve(&centre, num(p, "step")?, &nums(p, "radius")?, sc, 2880)?;
    let pick = pick_samples(
        &[&rim2],
        crate::fit::size(num(p, "samples")?, "samples")?,
        0.01,
    );
    let rim2s: Vec<DVec2> = pick.iter().map(|&i| rim2[i]).collect();
    let (wire, sides) = (
        num(p, "wire")?,
        crate::fit::size(num(p, "sides")?, "sides")?,
    );
    let view = frame.view;
    let mut out = Pieces {
        pieces: vec![],
        mix: vec![],
    };
    for sign in [-1.0f64, 1.0] {
        let xy: Vec<DVec2> = if sign < 0.0 {
            rim2s.iter().rev().copied().collect()
        } else {
            rim2s.clone()
        };
        let pts = frame.to3(sign, &xy, &|_| 0.0);
        let (_, normal) = frame.axes(sign);
        out.push("rim", sweep(&pts, normal, wire, wire, sides), 0, true);
    }
    let lo = rim2s.iter().fold(DVec2::splat(f64::MAX), |a, &b| a.min(b));
    let hi = rim2s.iter().fold(DVec2::splat(f64::MIN), |a, &b| a.max(b));
    let mean = rim2s.iter().sum::<DVec2>() / rim2s.len() as f64;
    let mut fan2 = vec![mean];
    fan2.extend(&rim2s);
    let lens_uv: Vec<[f64; 2]> = fan2
        .iter()
        .map(|q| [(q.x - lo.x) / (hi.x - lo.x), (q.y - lo.y) / (hi.y - lo.y)])
        .collect();
    let n = rim2s.len();
    for sign in [-1.0f64, 1.0] {
        let lv = frame.to3(sign, &fan2, &|_| 0.0);
        let lf = facing(
            &lv,
            (0..n).map(|j| vec![0, 1 + j, 1 + (j + 1) % n]).collect(),
            view,
        );
        let i = out.push("lens", (lv, lf), 1, false);
        out.pieces[i].uv = Some(lens_uv.clone());
    }
    let on_rim = |x: f64, upper: bool| -> DVec2 {
        let mut best: Option<(DVec2, f64)> = None;
        for q in rim2.iter().filter(|q| (q.y > centre[1] * sc) == upper) {
            let d = (q.x - x).abs();
            if best.is_none_or(|b| d < b.1) {
                best = Some((*q, d));
            }
        }
        best.map_or(DVec2::ZERO, |b| b.0)
    };
    // top bar: level a little above the rims, its ends bending down onto the rims' tops
    let tb = crate::fit::need(nums(p, "top_bar")?, 2, "top_bar")?;
    let (yt, xt) = (tb[0] * sc, tb[1] * sc);
    let path2 = [
        on_rim(xt, true),
        DVec2::new(xt * 0.93, yt),
        DVec2::new(xt * 0.5, yt + 0.001),
        DVec2::new(0.0, yt + 0.0015),
    ];
    let left = frame.to3(-1.0, &path2, &|_| 0.0);
    let right = frame.to3(1.0, &path2, &|_| 0.0);
    let mut top = left;
    top.extend(right.iter().rev().skip(1));
    out.push("top_bar", bar(&top, wire, wire, view, sides), 0, true);
    // lower bridge: an arch between the rims' inner sides
    let bg = crate::fit::need(nums(p, "bridge")?, 2, "bridge")?;
    let (yb, arch) = (bg[0] * sc, bg[1] * sc);
    let xb = rim2
        .iter()
        .filter(|q| (q.y - yb).abs() < 0.003 && q.x < cx)
        .map(|q| q.x)
        .fold(f64::MAX, f64::min);
    let b2 = [
        DVec2::new(xb, yb),
        DVec2::new(xb * 0.55, yb + arch * 0.8),
        DVec2::new(0.0, yb + arch),
    ];
    let bl = frame.to3(-1.0, &b2, &|_| 0.0);
    let br = frame.to3(1.0, &b2, &|_| 0.0);
    let mut both = bl;
    both.extend(br.iter().rev().skip(1));
    out.push("bridge", bar(&both, wire, wire, view, sides), 0, true);
    // end pieces at the rims' outer side
    let hg = crate::fit::need(nums(p, "hinge")?, 3, "hinge")?;
    let (hy, reach, hr) = (hg[0] * sc + centre[1] * sc, hg[1], hg[2]);
    let xo = rim2
        .iter()
        .filter(|q| (q.y - hy).abs() < 0.003 && q.x > cx)
        .map(|q| q.x)
        .fold(f64::MIN, f64::max);
    let mut hinges = [DVec3::ZERO; 2];
    for (k, s) in [-1.0f64, 1.0].into_iter().enumerate() {
        let p0 = frame.to3_at(s, DVec2::new(xo - wire, hy), 0.0);
        let p1 = frame.to3_at(s, DVec2::new(xo + reach * 0.4, hy), -reach * 0.6);
        out.push("hinge", bar(&[p0, p1], hr, hr * 0.8, DVec3::Z, 8), 0, true);
        hinges[k] = p1;
    }
    let idx: Vec<usize> = (0..out.pieces.len()).collect();
    let moved = frame.push_forward(&mut out, &idx, num(p, "gap")?);
    let (temple_len, tip) = (num(p, "temple")?, num(p, "tip")?);
    for k in 0..2 {
        let path = frame.hug_head(
            hinges[k] + DVec3::new(0.0, -moved, 0.0),
            temple_len,
            wire * 1.6,
            opt(p, "temple_step").unwrap_or(0.005),
        )?;
        let cut = (path.len() as f64 * (1.0 - tip)) as usize;
        let ys = Some((path[0].y, path[path.len() - 1].y));
        temple(&mut out, &path[..=cut], wire, wire, sides, "temple", ys);
        temple(
            &mut out,
            &path[cut..],
            wire * 1.6,
            wire * 1.4,
            sides,
            "temple_tip",
            ys,
        );
    }
    // nose pads: on her face below the inner corners of the lenses, each on a short arm from the rim
    let pads = crate::fit::need(nums(p, "pads")?, 5, "pads")?;
    let (px, py, ra, rd, rt) = (pads[0], pads[1], pads[2], pads[3], pads[4]);
    let pad_uv = [1.5 / 64.0, 1.5 / 64.0];
    for s in [-1.0f64, 1.0] {
        let front = frame.to3_at(s, DVec2::new(px * sc, py * sc), 0.0);
        let mut hit: Option<DVec3> = None;
        for b in [&env.eye_bvh, &env.body_bvh] {
            let o = (front - DVec3::new(0.0, 0.3, 0.0)).as_vec3();
            if let Some((t, _)) = b.ray(o, Vec3::Y, 1.0) {
                let h = (o + Vec3::Y * t).as_dvec3();
                if hit.is_none_or(|q| h.y < q.y) {
                    hit = Some(h);
                }
            }
        }
        let hit = hit.ok_or("glasses: a nose pad finds no face to rest on")?;
        let mut centre_p = hit - DVec3::new(0.0, rd + 0.001, 0.0);
        let tilt = unit(DVec3::new(s * 0.35, 0.0, 1.0));
        let side = unit(DVec3::Y.cross(tilt));
        let depth_ax = tilt.cross(side);
        let (mut v, f) = ellipsoid(centre_p, [side, depth_ax, tilt], [ra, rd, rt]);
        for _ in 0..40 {
            if v.iter()
                .map(|&q| frame.surface_gap(q))
                .fold(f64::MAX, f64::min)
                >= 0.0025
            {
                break;
            }
            v.iter_mut().for_each(|q| q.y -= 0.0005);
            centre_p.y -= 0.0005;
        }
        let nv = v.len();
        let i = out.push("pad", (v, f), 1, true);
        out.pieces[i].uv = Some(vec![pad_uv; nv]);
        out.mix[i] = Some(vec![1.0; nv]);
        let ay = py * sc + 0.006;
        let ax = rim2
            .iter()
            .filter(|q| (q.y - ay).abs() < 0.003 && q.x < cx)
            .map(|q| q.x)
            .fold(f64::MAX, f64::min);
        let anchor = frame.to3_at(s, DVec2::new(ax, ay), 0.0);
        let arm = [
            anchor,
            anchor * 0.5 + (centre_p + tilt * (rt * 0.5)) * 0.5 + DVec3::new(0.0, 0.002, 0.0),
            centre_p + tilt * (rt * 0.6),
        ];
        temple(&mut out, &arm, wire * 0.7, wire * 0.7, 6, "pad_arm", None);
    }
    // the wire painted as the art: every metal part reads its light along v
    let ramp = p["ramp"]
        .as_array()
        .ok_or("fit.json: aviator without ramp")?;
    let light = crate::fit::need(nums(p, "light")?, 3, "light")?;
    for pc in out.pieces.iter_mut().filter(|pc| pc.mat == 0) {
        pc.uv = Some(lit_uv(
            &pc.verts,
            &pc.faces,
            DVec3::new(light[0], light[1], light[2]),
        ));
    }
    let stops: Vec<(f64, String)> = ramp
        .iter()
        .map(|e| {
            Ok((
                e[0].as_f64().ok_or("ramp stop without v")?,
                e[1].as_str().ok_or("ramp stop without colour")?.to_string(),
            ))
        })
        .collect::<R<_>>()?;
    images.push(("wire", wire_png(&stops, exposure)?));
    let outline: Vec<DVec2> = rim2s
        .iter()
        .map(|q| DVec2::new((q.x - lo.x) / (hi.x - lo.x), (q.y - lo.y) / (hi.y - lo.y)))
        .collect();
    images.push(("lens", lens_png(p, &outline, exposure)?));
    Ok(out.finish(env))
}

/// The item `id` (e.g. `glasses/sunglasses_heart`) of a fit.json.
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
    let p = entry.get("params").ok_or("fit.json: item without params")?;
    let exposure = num(
        doc.get("hat").ok_or("fit.json: no 'hat' table")?,
        "exposure",
    )?;
    let env = Env::new(fit, doc)?;
    let mut images: Vec<(&'static str, Vec<u8>)> = vec![];
    let pieces = match entry["kind"].as_str().unwrap_or("") {
        "frame" => frame_item(&env, p)?,
        "heart" => heart_item(&env, p)?,
        "aviator" => aviator_item(&env, p, &mut images, exposure)?,
        k => return Err(format!("fit.json: unknown glasses recipe kind '{k}'")),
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
        rig_layout: Value::Null,
        node: entry["node"]
            .as_str()
            .ok_or("fit.json: item without node name")?
            .to_string(),
        pieces,
        mats: materials(entry, exposure, &ids)?,
        images,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_follows_the_right_hand_rule() {
        let r = rotate(DVec3::X, DVec3::Z, 90.0);
        assert!((r - DVec3::Y).length() < 1e-12);
    }

    #[test]
    fn bar_is_a_capped_tube() {
        let pts = [DVec3::ZERO, DVec3::X * 0.1, DVec3::X * 0.2];
        let (v, f) = bar(&pts, 0.01, 0.01, DVec3::Z, 6);
        assert_eq!((v.len(), f.len()), (3 * 6 + 2, 2 * 6 + 2 * 6));
    }

    #[test]
    fn evenly_spaces_a_square_by_length() {
        let sq = [DVec2::ZERO, DVec2::X, DVec2::ONE, DVec2::Y];
        let p = evenly(&sq, 8);
        assert!((p[1] - DVec2::new(0.5, 0.0)).length() < 1e-12);
        assert!((p[2] - DVec2::X).length() < 1e-12);
    }
}
