//! Item-against-body checks (`item-clip`, `item-gap`, `item-inside`) and the mesh health check (`mesh`).
use crate::check::{inside_parity, percentile, pyf, world, world_over, Args, CliErr, Out, CR};
use crate::geom::{barycentric, tri_normal, Bvh, Rng};
use crate::glb::base_name;
use crate::rig::Rig;
use glam::{DVec3, Vec3};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

pub fn valued(name: &str) -> Option<Vec<&'static str>> {
    Some(match name {
        "item-clip" => vec![
            "--node",
            "--points",
            "--clips",
            "--step",
            "--weights",
            "--keys",
            "--out",
            "--fps",
            "--touch",
            "--cover-reach",
            "--edge-clear",
            "--max-points",
        ],
        "item-gap" => vec![
            "--node",
            "--body",
            "--poses",
            "--sectors",
            "--edge",
            "--weights",
            "--keys",
            "--out",
            "--fps",
            "--samples",
            "--reach",
        ],
        "item-inside" => vec![
            "--node",
            "--body",
            "--clips",
            "--step",
            "--weights",
            "--keys",
            "--skip",
            "--out",
            "--fps",
        ],
        "mesh" => vec!["--prefix", "--open", "--baseline", "--out"],
        _ => return None,
    })
}

pub fn run(name: &str, rig: &Rig, a: &Args) -> CR<(Out, i32)> {
    let (out, code) = match name {
        "item-clip" => (item_clip(rig, a)?, 0),
        "item-gap" => (item_gap(rig, a)?, 0),
        "item-inside" => (item_inside(rig, a)?, 0),
        _ => mesh(rig, a)?,
    };
    if let Some(p) = a.str("--out") {
        std::fs::write(
            p,
            serde_json::to_string_pretty(&out.json).unwrap_or_default(),
        )
        .map_err(|e| format!("{p}: {e}"))?;
    }
    Ok((out, code))
}

/// Clips to run: `all` or a list, in name order.
fn clip_set(rig: &Rig, a: &Args, skip: &str) -> CR<Vec<usize>> {
    let want = a.req("--clips")?;
    let names: Vec<String> = want.split(',').map(String::from).collect();
    // a misspelt name would otherwise check nothing and still pass
    if want != "all" {
        if let Some(n) = names
            .iter()
            .find(|n| !rig.clips.iter().any(|c| &c.name == *n))
        {
            return Err(format!("--clips: no clip '{n}' in the GLB").into());
        }
    }
    let mut v: Vec<usize> = (0..rig.clips.len())
        .filter(|&i| {
            (want == "all" || names.contains(&rig.clips[i].name))
                && (skip.is_empty() || !rig.clips[i].name.starts_with(skip))
        })
        .collect();
    v.sort_by(|&x, &y| rig.clips[x].name.cmp(&rig.clips[y].name));
    Ok(v)
}

/// `set_weight`: negative key = max(-w, 0), positive key = max(w, 0).
fn keys(a: &Args) -> CR<(String, String)> {
    let k = a.req_list("--keys")?;
    match k.as_slice() {
        [n, p] => Ok((n.clone(), p.clone())),
        _ => Err(CliErr::Usage(
            "--keys takes two target names: negative,positive".into(),
        )),
    }
}

fn over(k: &(String, String), w: f64) -> [(&str, f32); 2] {
    [(&k.0, (-w).max(0.0) as f32), (&k.1, w.max(0.0) as f32)]
}

fn wlabel(w: f64, prec: usize) -> String {
    format!("{w:+.prec$}")
}

// ---------------------------------------------------------------- item-clip

/// A layer (the item) and the points under it (a body mesh): which points it covers at rest, and in later poses whether
/// each point stays on its side of its own patch of the layer.
struct Pair {
    tris: Vec<[u32; 3]>,
    covered: Vec<usize>,
    sign: Vec<f64>,
    tri: Vec<usize>,
    bary: Vec<[f64; 3]>,
}

struct Consts {
    touch: f64,
    cover: f32,
    edge: f32,
    max_points: usize,
}

fn boundary_points(pos: &[Vec3], tris: &[[u32; 3]]) -> Vec<Vec3> {
    let mut count: HashMap<(u32, u32), u32> = HashMap::new();
    for t in tris {
        for k in 0..3 {
            let (p, q) = (t[k], t[(k + 1) % 3]);
            *count.entry((p.min(q), p.max(q))).or_insert(0) += 1;
        }
    }
    let mut ids: Vec<u32> = count
        .iter()
        .filter(|(_, &c)| c == 1)
        .flat_map(|(e, _)| [e.0, e.1])
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids.into_iter().map(|i| pos[i as usize]).collect()
}

impl Pair {
    /// Returns the pair and how many points the layer covers (before the even pick of `max_points`).
    fn setup(layer: &[Vec3], tris: &[[u32; 3]], pts: &[Vec3], c: &Consts) -> (Pair, usize) {
        let bvh = Bvh::new(layer, tris);
        let edge = boundary_points(layer, tris);
        let (mut keep, mut sign, mut tri, mut bary) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, &p) in pts.iter().enumerate() {
            let Some(h) = bvh.nearest(p, c.cover) else {
                continue;
            };
            if edge.iter().any(|e| e.distance(h.point) < c.edge) {
                continue;
            }
            let [a, b, cc] = bvh.tri_pts(h.tri);
            let n = (b - a)
                .as_dvec3()
                .cross((cc - a).as_dvec3())
                .normalize_or_zero();
            let d = (p - h.point).as_dvec3().dot(n);
            if d.abs() < c.touch {
                continue;
            }
            keep.push(i);
            sign.push(d.signum());
            tri.push(h.tri);
            bary.push(barycentric(h.point, a, b, cc));
        }
        let n = keep.len();
        let pick: Vec<usize> = if n > c.max_points {
            // numpy.linspace(0, n - 1, max_points).astype(int)
            let step = (n - 1) as f64 / (c.max_points - 1) as f64;
            (0..c.max_points)
                .map(|k| {
                    if k == c.max_points - 1 {
                        n - 1
                    } else {
                        (k as f64 * step) as usize
                    }
                })
                .collect()
        } else {
            (0..n).collect()
        };
        let p = Pair {
            tris: tris.to_vec(),
            covered: pick.iter().map(|&k| keep[k]).collect(),
            sign: pick.iter().map(|&k| sign[k]).collect(),
            tri: pick.iter().map(|&k| tri[k]).collect(),
            bary: pick.iter().map(|&k| bary[k]).collect(),
        };
        (p, n)
    }

    /// Points through (or within `touch` of) the layer, and how deep the worst one is.
    fn measure(&self, layer: &[Vec3], pts: &[Vec3], touch: f64) -> (usize, f64) {
        let (mut bad, mut worst) = (0, f64::MAX);
        for k in 0..self.covered.len() {
            let t = self.tris[self.tri[k]];
            let [a, b, c] = t.map(|i| layer[i as usize].as_dvec3());
            let at = a * self.bary[k][0] + b * self.bary[k][1] + c * self.bary[k][2];
            let cr = (b - a).cross(c - a);
            let n = cr / cr.length().max(1e-12);
            let d = (pts[self.covered[k]].as_dvec3() - at).dot(n) * self.sign[k];
            if d < touch {
                bad += 1;
                worst = worst.min(d);
            }
        }
        (bad, if bad == 0 { 0.0 } else { touch - worst })
    }
}

/// The most poses one clip may be sampled at (each costs a BVH build; real clips need about a hundred).
const MAX_POSES: usize = 10_000;

fn item_clip(rig: &Rig, a: &Args) -> CR<Out> {
    let fps: f64 = a.rate("--fps", 24.0)?;
    let step: usize = a.num("--step", 2)?;
    let weights = a.nums("--weights", &[-1.0, 0.0, 1.0])?;
    let k = keys(a)?;
    let c = Consts {
        touch: a.num("--touch", 0.0003)?,
        cover: a.num("--cover-reach", 0.03)?,
        edge: a.num("--edge-clear", 0.012)?,
        max_points: a.num("--max-points", 1500)?,
    };
    let item = rig.mesh(a.req("--node")?)?;
    let points: Vec<usize> = a
        .req_list("--points")?
        .iter()
        .map(|n| rig.mesh(n))
        .collect::<Result<_, _>>()?;
    let clips = clip_set(rig, a, "")?;
    let (mut lines, mut rep) = (Vec::new(), Map::new());
    for &w in &weights {
        let ov = over(&k, w);
        for &ci in &clips {
            let cl = &rig.clips[ci];
            let (f0, f1) = (cl.t0 * fps, cl.t1 * fps);
            // a long span is fine when --step samples it sparsely: bound the poses sampled, not the span
            let span = f1 - f0;
            if !(0.0..1e15).contains(&span) {
                return Err(
                    format!("clip {} has an unusable span of {span} frames", cl.name).into(),
                );
            }
            let n = span as usize + 1;
            let stride = if n < 90 { step } else { step.saturating_mul(6) };
            // the poses the stride picks, and the last frame when the stride misses it
            let stride = stride.max(1);
            if (n - 1) / stride + 1 + usize::from((n - 1) % stride != 0) > MAX_POSES {
                return Err(format!(
                    "clip {} would sample over {MAX_POSES} poses with --step {step}: raise --step",
                    cl.name
                )
                .into());
            }
            let p0 = rig.pose(Some(ci), 0.0);
            let layer0 = world_over(rig, item, &p0, &ov);
            let (mut pairs, mut cov) = (Vec::new(), 0);
            for &pm in &points {
                let (p, n) = Pair::setup(
                    &layer0,
                    &rig.meshes[item].tris,
                    &world_over(rig, pm, &p0, &ov),
                    &c,
                );
                cov += n;
                pairs.push((pm, p));
            }
            let mut frames: Vec<usize> = (0..n).step_by(stride.max(1)).collect();
            frames.push(n - 1);
            frames.sort_unstable();
            frames.dedup();
            let mut worst = (0usize, 0.0f64, 0usize);
            for f in frames {
                let pose = rig.pose(Some(ci), (f0.trunc() + f as f64) / fps);
                let layer = world_over(rig, item, &pose, &ov);
                for (pm, p) in &pairs {
                    let (bad, deep) = p.measure(&layer, &world_over(rig, *pm, &pose, &ov), c.touch);
                    if deep > worst.1 || (deep == worst.1 && bad > worst.0) {
                        worst = (bad, deep, f);
                    }
                }
            }
            let key = format!("{} w{}", cl.name, wlabel(w, 2));
            let deep = (worst.1 * 1000.0 * 1000.0).round() / 1000.0;
            lines.push(format!(
                "CLIP {} {} {{'points': {}, 'deepest_mm': {}, 'frame': {}, 'covered': {cov}}}",
                cl.name,
                pyf(w),
                worst.0,
                pyf(deep),
                worst.2
            ));
            rep.insert(
                key,
                json!({"points": worst.0, "deepest_mm": deep, "frame": worst.2, "covered": cov}),
            );
        }
    }
    Ok(Out {
        lines,
        json: Value::Object(rep),
    })
}

// ---------------------------------------------------------------- item-gap

fn stats(g: &[f64]) -> (String, Value) {
    if g.is_empty() {
        return ("{'n': 0}".into(), json!({"n": 0}));
    }
    let mut s: Vec<f64> = g.iter().map(|x| x * 1000.0).collect();
    s.sort_by(f64::total_cmp);
    let r = |x: f64| (x * 100.0).round() / 100.0;
    let v = [
        s[0],
        percentile(&s, 5.0),
        percentile(&s, 25.0),
        percentile(&s, 50.0),
        s[s.len() - 1],
    ]
    .map(r);
    (
        format!(
            "{{'n': {}, 'min': {}, 'p5': {}, 'p25': {}, 'median': {}, 'max': {}}}",
            s.len(),
            pyf(v[0]),
            pyf(v[1]),
            pyf(v[2]),
            pyf(v[3]),
            pyf(v[4])
        ),
        json!({"n": s.len(), "min": v[0], "p5": v[1], "p25": v[2], "median": v[3], "max": v[4]}),
    )
}

fn item_gap(rig: &Rig, a: &Args) -> CR<Out> {
    let fps: f64 = a.rate("--fps", 24.0)?;
    let sectors: usize = a.num("--sectors", 8)?;
    let edge_share: f64 = a.num("--edge", 0.08)?;
    let samples: usize = a.num("--samples", 8000)?;
    let reach: f32 = a.num("--reach", 0.035)?;
    let weights = a.nums("--weights", &[-1.0, 0.0, 1.0])?;
    let k = keys(a)?;
    if sectors == 0 || sectors > 3600 {
        return Err(CliErr::Usage("--sectors must be 1 to 3600".into()));
    }
    let (item, body) = (rig.mesh(a.req("--node")?)?, rig.mesh(a.req("--body")?)?);
    let names: Vec<String> = if sectors == 8 {
        [
            "front",
            "front_left",
            "left",
            "back_left",
            "back",
            "back_right",
            "right",
            "front_right",
        ]
        .map(String::from)
        .to_vec()
    } else {
        (0..sectors).map(|i| format!("sector{i}")).collect()
    };
    let (mut lines, mut res) = (Vec::new(), Map::new());
    for spec in a.req_list("--poses")? {
        let (clip, label) = spec
            .split_once(':')
            .ok_or_else(|| CliErr::Usage(format!("bad pose '{spec}' (clip:label)")))?;
        let Ok(ci) = rig.clip(clip) else { continue };
        for &w in &weights {
            let ov = over(&k, w);
            let pose = rig.pose(Some(ci), (rig.clips[ci].t0 * fps).trunc() / fps);
            let bv = world_over(rig, body, &pose, &ov);
            let bvh = Bvh::new(&bv, &rig.meshes[body].tris);
            let iv = world_over(rig, item, &pose, &ov);
            let tris = &rig.meshes[item].tris;
            // points picked by area on the item's triangles, so a differently tessellated level reads the same;
            // numpy's stream (default_rng(1): choice by cdf, then barycentric pairs) draws the same points as the script
            let dv = |i: u32| iv[i as usize].as_dvec3();
            let cr: Vec<DVec3> = tris
                .iter()
                .map(|t| (dv(t[1]) - dv(t[0])).cross(dv(t[2]) - dv(t[0])))
                .collect();
            let area: Vec<f64> = cr.iter().map(|c| c.length()).collect();
            let total: f64 = area.iter().sum();
            if total <= 0.0 {
                return Err("the item has no area".to_string().into());
            }
            let mut cdf = Vec::with_capacity(area.len());
            let mut acc = 0.0;
            for x in &area {
                acc += x / total;
                cdf.push(acc);
            }
            let last = cdf[cdf.len() - 1];
            cdf.iter_mut().for_each(|c| *c /= last);
            let mut rng = Rng::numpy(1);
            let picks: Vec<usize> = (0..samples)
                .map(|_| {
                    let u = rng.next_f64();
                    cdf.partition_point(|&c| c <= u).min(tris.len() - 1)
                })
                .collect();
            let (mut gap, mut pts) = (Vec::new(), Vec::new());
            for &pick in &picks {
                let (mut r1, mut r2) = (rng.next_f64(), rng.next_f64());
                if r1 + r2 > 1.0 {
                    (r1, r2) = (1.0 - r1, 1.0 - r2);
                }
                let t = tris[pick];
                let (p0, p1, p2) = (dv(t[0]), dv(t[1]), dv(t[2]));
                let p = p0 + (p1 - p0) * r1 + (p2 - p0) * r2;
                let fnorm = cr[pick] / area[pick].max(1e-12);
                let Some(h) = bvh.nearest(p.as_vec3(), reach) else {
                    continue;
                };
                if (h.point.as_dvec3() - p).dot(fnorm) <= 0.0 {
                    continue; // inside only: the item's face looks at the body
                }
                let [x, y, z] = bvh.tri_pts(h.tri);
                let d = f64::from(h.dist);
                gap.push(if (p.as_vec3() - h.point).dot(tri_normal(x, y, z)) >= 0.0 {
                    d
                } else {
                    -d
                });
                pts.push(p);
            }
            let (mn, mx) = iv.iter().fold(
                (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)),
                |(a, b), p| (a.min(p.as_dvec3()), b.max(p.as_dvec3())),
            );
            let centre = (mn + mx) / 2.0;
            let width = 360.0 / sectors as f64;
            let bin = |p: &DVec3| {
                let d = *p - centre;
                let az = d.x.atan2(d.z).to_degrees(); // 0 = front (+Z), + toward +X
                (((az + width / 2.0).rem_euclid(360.0) / width).floor() as usize) % sectors
            };
            let edge_limit = mn.y + edge_share * (mx.y - mn.y);
            let pick = |f: &dyn Fn(&DVec3) -> bool| -> Vec<f64> {
                pts.iter()
                    .zip(&gap)
                    .filter(|(p, _)| f(p))
                    .map(|(_, g)| *g)
                    .collect()
            };
            let (all_s, all_j) = stats(&gap);
            let (edge_s, edge_j) = stats(&pick(&|p| p.y < edge_limit));
            let mut entry = Map::new();
            entry.insert("all".into(), all_j);
            entry.insert("edge".into(), edge_j);
            for (s, n) in names.iter().enumerate() {
                entry.insert(n.clone(), stats(&pick(&|p| bin(p) == s)).1);
            }
            lines.push(format!("GAP {label} {} {all_s} {edge_s}", pyf(w)));
            res.insert(format!("{label} w{}", wlabel(w, 2)), Value::Object(entry));
        }
    }
    Ok(Out {
        lines,
        json: Value::Object(res),
    })
}

// ---------------------------------------------------------------- item-inside

fn item_inside(rig: &Rig, a: &Args) -> CR<Out> {
    let fps: f64 = a.rate("--fps", 24.0)?;
    let step: usize = a.num("--step", 3)?;
    let weights = a.nums("--weights", &[-1.0, 0.0, 1.0])?;
    let k = keys(a)?;
    let (item, body) = (rig.mesh(a.req("--node")?)?, rig.mesh(a.req("--body")?)?);
    let tris = &rig.meshes[item].tris;
    // closed? every edge, welded by position (a UV or normal seam splits vertices), must be shared by two triangles
    let rest = rig.pose(None, 0.0);
    let v0 = world(rig, item, &rest);
    let mut key: HashMap<[i64; 3], usize> = HashMap::new();
    let rep: Vec<usize> = v0
        .iter()
        .enumerate()
        .map(|(i, p)| {
            *key.entry([p.x, p.y, p.z].map(|x| (f64::from(x) * 1e5).round_ties_even() as i64))
                .or_insert(i)
        })
        .collect();
    let mut edges: HashMap<(usize, usize), u32> = HashMap::new();
    for t in tris {
        let [x, y, z] = t.map(|i| rep[i as usize]);
        for (p, q) in [(x, y), (y, z), (z, x)] {
            *edges.entry((p.min(q), p.max(q))).or_insert(0) += 1;
        }
    }
    let open = edges.values().filter(|&&n| n == 1).count();
    if open > 0 {
        return Ok(Out {
            lines: vec![format!("INSIDE not closed: {open} open edges")],
            json: json!({"closed": false, "open_edges": open}),
        });
    }
    let rays = [
        Vec3::new(1.0, 0.007, -0.013),
        Vec3::new(-0.011, 0.017, -1.0),
    ];
    let skip = a.str("--skip").unwrap_or("");
    let (mut lines, mut runs) = (Vec::new(), Map::new());
    for &w in &weights {
        let ov = over(&k, w);
        for &ci in &clip_set(rig, a, skip)? {
            let cl = &rig.clips[ci];
            let (f0, f1) = ((cl.t0 * fps) as i64, (cl.t1 * fps) as i64);
            let span = f1
                .checked_sub(f0)
                .ok_or_else(|| format!("clip {} is too long to sample", cl.name))?;
            let stride = if span < 120 {
                step
            } else {
                step.saturating_mul(4)
            };
            // bound the poses sampled after --step, not the span
            if (span.max(0) as u64) / (stride.max(1) as u64) + 1 > MAX_POSES as u64 {
                return Err(format!(
                    "clip {} would sample over {MAX_POSES} poses with --step {step}: raise --step",
                    cl.name
                )
                .into());
            }
            let mut worst = (0usize, 0.0f64, None::<i64>);
            for f in (f0..=f1).step_by(stride.max(1)) {
                let pose = rig.pose(Some(ci), f as f64 / fps);
                let bvh = Bvh::new(&world_over(rig, item, &pose, &ov), tris);
                let bv = world_over(rig, body, &pose, &ov);
                let hits = crate::geom::par_map(bv.len(), |i| {
                    let h = bvh.nearest(bv[i], 0.04)?;
                    rays.iter()
                        .all(|&r| inside_parity(&bvh, bv[i], r, 3.0, 1e-6))
                        .then_some(f64::from(h.dist))
                });
                let (n, deep) = hits
                    .iter()
                    .flatten()
                    .fold((0usize, 0.0f64), |(n, d), &x| (n + 1, d.max(x)));
                if deep > worst.1 || (n > worst.0 && deep >= worst.1) {
                    worst = (n, deep, Some(f));
                }
            }
            let deep = (worst.1 * 1000.0 * 100.0).round() / 100.0;
            let frame = worst.2.map_or("None".to_string(), |f| f.to_string());
            lines.push(format!(
                "INSIDE {} {} {{'points': {}, 'deepest_mm': {}, 'frame': {frame}}}",
                cl.name,
                pyf(w),
                worst.0,
                pyf(deep)
            ));
            runs.insert(
                format!("{} w{}", cl.name, wlabel(w, 0)),
                json!({"points": worst.0, "deepest_mm": deep, "frame": worst.2}),
            );
        }
    }
    Ok(Out {
        lines,
        json: json!({"closed": true, "runs": runs}),
    })
}

// ---------------------------------------------------------------- mesh

const PROBLEMS: [&str; 5] = [
    "non_manifold",
    "loose",
    "degenerate",
    "flipped",
    "intersect",
];
const WELD: f32 = 1e-5;
const MIN_AREA: f64 = 1e-10;

/// Merge vertices closer than `WELD`; returns the representative of each vertex.
fn weld(pos: &[Vec3]) -> Vec<usize> {
    let cell = |p: Vec3| [p.x, p.y, p.z].map(|x| (x / WELD).floor() as i64);
    let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    let mut rep = vec![0; pos.len()];
    for (i, &p) in pos.iter().enumerate() {
        let c = cell(p);
        let mut found: Option<usize> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    for &j in grid
                        .get(&[
                            c[0].saturating_add(dx),
                            c[1].saturating_add(dy),
                            c[2].saturating_add(dz),
                        ])
                        .into_iter()
                        .flatten()
                    {
                        if pos[j].distance(p) <= WELD && found.is_none_or(|f| j < f) {
                            found = Some(j);
                        }
                    }
                }
            }
        }
        rep[i] = found.map_or(i, |j| rep[j]);
        if found.is_none() {
            grid.entry(c).or_default().push(i);
        }
    }
    rep
}

fn health(pos: &[Vec3], tris: &[[u32; 3]]) -> Value {
    let rep = weld(pos);
    let mut used: Vec<usize> = rep.clone();
    used.sort_unstable();
    used.dedup();
    // faces the weld makes identical (parts stacked at rest) are one face, as BMesh's remove_doubles leaves them
    let mut seen = std::collections::HashSet::new();
    let faces: Vec<[u32; 3]> = tris
        .iter()
        .map(|t| t.map(|i| rep[i as usize] as u32))
        .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
        .filter(|t| {
            let mut k = *t;
            k.sort_unstable();
            seen.insert(k)
        })
        .collect();
    // directed edges per undirected edge: (face count, how many run low -> high)
    let mut edges: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    let mut linked = vec![false; pos.len()];
    for t in &faces {
        for k in 0..3 {
            let (p, q) = (t[k], t[(k + 1) % 3]);
            linked[p as usize] = true;
            let e = edges.entry((p.min(q), p.max(q))).or_insert((0, 0));
            e.0 += 1;
            e.1 += u32::from(p < q);
        }
    }
    let degenerate = faces
        .iter()
        .filter(|t| {
            let [a, b, c] = t.map(|i| pos[i as usize].as_dvec3());
            (b - a).cross(c - a).length() / 2.0 < MIN_AREA
        })
        .count();
    let wp: Vec<Vec3> = pos.to_vec();
    let intersect = Bvh::new(&wp, &faces).self_cuts();
    json!({
        "verts": used.len(), "tris": faces.len(), "seams": pos.len() - used.len(),
        "non_manifold": edges.values().filter(|e| e.0 > 2).count(),
        "open": edges.values().filter(|e| e.0 == 1).count(),
        "loose": used.iter().filter(|&&v| !linked[v]).count(),
        "degenerate": degenerate,
        "flipped": edges.values().filter(|e| e.0 == 2 && e.1 != 1).count(),
        "intersect": intersect,
    })
}

fn mesh(rig: &Rig, a: &Args) -> CR<(Out, i32)> {
    let prefix = a.str("--prefix").unwrap_or("");
    let open = a.list("--open");
    let rest = rig.pose(None, 0.0);
    let mut idx: Vec<usize> = (0..rig.meshes.len())
        .filter(|&i| rig.meshes[i].name.starts_with(prefix))
        .collect();
    idx.sort_by(|&x, &y| rig.meshes[x].name.cmp(&rig.meshes[y].name));
    let mut report = Map::new();
    for i in idx {
        let m = &rig.meshes[i];
        let pos = rig.eval(i, &rest, &rig.open_weights(i, &open), false);
        report.insert(base_name(&m.name).to_string(), health(&pos, &m.tris));
    }
    let cols = [
        "verts",
        "tris",
        "seams",
        "open",
        "non_manifold",
        "loose",
        "degenerate",
        "flipped",
        "intersect",
    ];
    let mut lines = vec![format!(
        "{:34}{}",
        "mesh",
        cols.iter().map(|c| format!("{c:>13}")).collect::<String>()
    )];
    for (n, row) in &report {
        lines.push(format!(
            "{n:34}{}",
            cols.iter()
                .map(|c| format!("{:>13}", row[c].to_string()))
                .collect::<String>()
        ));
    }
    let Some(bp) = a.str("--baseline") else {
        lines.push("MESH REPORT (no baseline given: nothing compared)".into());
        return Ok((
            Out {
                lines,
                json: Value::Object(report),
            },
            0,
        ));
    };
    let base: Value = serde_json::from_slice(&std::fs::read(bp).map_err(|e| format!("{bp}: {e}"))?)
        .map_err(|e| format!("{bp}: {e}"))?;
    let mut worse = Vec::new();
    for (n, row) in &report {
        for k in PROBLEMS {
            let (was, now) = (
                base[n][k].as_u64().unwrap_or(0),
                row[k].as_u64().unwrap_or(0),
            );
            if now > was {
                worse.push(format!("WORSE {n}.{k}: {was} -> {now}"));
            }
        }
    }
    lines.extend(worse.iter().cloned());
    lines.push(if worse.is_empty() {
        "MESH OK (no mesh got worse than the baseline)".into()
    } else {
        format!("MESH WORSE in {} counts", worse.len())
    });
    Ok((
        Out {
            lines,
            json: Value::Object(report),
        },
        i32::from(!worse.is_empty()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weld_and_health_of_a_split_cube() {
        // a unit cube whose vertices are all duplicated per face (UV-seam style): welds back to 8 verts, 12 tris, closed
        let corner =
            |i: usize| Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32);
        let quads = [
            [0, 1, 3, 2],
            [4, 6, 7, 5],
            [0, 4, 5, 1],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 5, 7, 3],
        ];
        let (mut pos, mut tris) = (Vec::new(), Vec::new());
        for q in quads {
            let b = pos.len() as u32;
            pos.extend(q.iter().map(|&i| corner(i)));
            tris.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]]);
        }
        let h = health(&pos, &tris);
        assert_eq!(
            (h["verts"].as_u64(), h["tris"].as_u64(), h["seams"].as_u64()),
            (Some(8), Some(12), Some(16))
        );
        assert_eq!(h["open"].as_u64(), Some(0));
        assert_eq!(h["non_manifold"].as_u64(), Some(0));
        assert_eq!(h["intersect"].as_u64(), Some(0));
        // a second cube stacked on the first (copies at rest): its faces weld onto the first's and drop out
        let mut stacked = (pos.clone(), tris.clone());
        stacked.0.extend(pos.iter().copied());
        stacked
            .1
            .extend(tris.iter().map(|t| t.map(|i| i + pos.len() as u32)));
        let h2 = health(&stacked.0, &stacked.1);
        assert_eq!(
            (h2["tris"].as_u64(), h2["non_manifold"].as_u64()),
            (Some(12), Some(0))
        );
        // faces of the first quad wind the other way: edges shared with neighbours stop being contiguous
        let mut flipped = tris.clone();
        flipped[0].swap(1, 2);
        flipped[1].swap(1, 2);
        assert!(health(&pos, &flipped)["flipped"].as_u64().unwrap() > 0);
    }
}
