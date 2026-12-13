//! `sculta-rig check <name> <glb> ...` and `sculta-rig clips <glb>`: geometric QA of a rigged GLB posed by its clips.
//!
//! Generic over node names and sets (all passed as flags). Work happens in glTF space (Y up, +Z front); the
//! directions below are written in Blender's Z-up frame, as the scripts these checks replace wrote them, and
//! converted with `gl`.
use crate::geom::{par_map, Bvh};
use crate::glb;
use crate::item_check;
use crate::rig::{Pose, Rig};
use glam::Vec3;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

pub enum CliErr {
    Usage(String),
    Fail(String),
}

impl From<String> for CliErr {
    fn from(s: String) -> Self {
        CliErr::Fail(s)
    }
}

pub type CR<T> = Result<T, CliErr>;

pub struct Out {
    pub lines: Vec<String>,
    pub json: Value,
}

pub struct Args {
    pub pos: Vec<String>,
    opt: HashMap<String, String>,
    flags: HashSet<String>,
}

/// Rejects a number option that is not finite or past ±`fit::MAX_COUNT`.
fn bounded(v: &str, k: &str) -> CR<()> {
    match v.trim().parse::<f64>() {
        Ok(x) if !x.is_finite() || x.abs() > crate::fit::MAX_COUNT => Err(CliErr::Usage(format!(
            "bad number '{v}' for {k}: not within ±{}",
            crate::fit::MAX_COUNT
        ))),
        _ => Ok(()),
    }
}

impl Args {
    pub fn parse(a: &[String], valued: &[&str], bools: &[&str]) -> CR<Args> {
        let mut r = Args {
            pos: Vec::new(),
            opt: HashMap::new(),
            flags: HashSet::new(),
        };
        let mut it = a.iter();
        while let Some(x) = it.next() {
            if bools.contains(&x.as_str()) {
                r.flags.insert(x.clone());
            } else if valued.contains(&x.as_str()) {
                let v = it
                    .next()
                    .ok_or_else(|| CliErr::Usage(format!("{x} needs a value")))?;
                r.opt.insert(x.clone(), v.clone());
            } else if x.starts_with("--") {
                return Err(CliErr::Usage(format!("unknown option {x}")));
            } else {
                r.pos.push(x.clone());
            }
        }
        Ok(r)
    }

    pub fn str(&self, k: &str) -> Option<&str> {
        self.opt.get(k).map(String::as_str)
    }

    pub fn req(&self, k: &str) -> CR<&str> {
        self.str(k)
            .ok_or_else(|| CliErr::Usage(format!("{k} is required")))
    }

    pub fn flag(&self, k: &str) -> bool {
        self.flags.contains(k)
    }

    pub fn list(&self, k: &str) -> Vec<String> {
        self.str(k).map(split_list).unwrap_or_default()
    }

    pub fn req_list(&self, k: &str) -> CR<Vec<String>> {
        self.req(k).map(split_list)
    }

    /// A number option: finite and within ±`fit::MAX_COUNT` (no option needs more; `inf` or a typo like 1e300 stops here).
    pub fn num<T: std::str::FromStr>(&self, k: &str, def: T) -> CR<T> {
        match self.str(k) {
            None => Ok(def),
            Some(v) => {
                bounded(v, k)?;
                v.parse()
                    .map_err(|_| CliErr::Usage(format!("bad number '{v}' for {k}")))
            }
        }
    }

    /// A frame rate option: in (0, 1000].
    pub fn rate(&self, k: &str, def: f64) -> CR<f64> {
        let x: f64 = self.num(k, def)?;
        if x > 0.0 && x <= 1000.0 {
            Ok(x)
        } else {
            Err(CliErr::Usage(format!("{k} {x}: want a rate in (0, 1000]")))
        }
    }

    /// Weights `-1,0,1` style list.
    pub fn nums(&self, k: &str, def: &[f64]) -> CR<Vec<f64>> {
        match self.str(k) {
            None => Ok(def.to_vec()),
            Some(v) => v
                .split(',')
                .map(|x| {
                    bounded(x, k)?;
                    x.trim()
                        .parse()
                        .map_err(|_| CliErr::Usage(format!("bad number '{x}' for {k}")))
                })
                .collect(),
        }
    }
}

fn split_list(s: &str) -> Vec<String> {
    s.split(',')
        .filter(|x| !x.is_empty())
        .map(String::from)
        .collect()
}

/// Blender (x, y, z) -> glTF (x, z, -y).
pub fn gl(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, z, -y)
}

/// Python's repr of a float.
pub fn pyf(x: f64) -> String {
    format!("{x:?}")
}

pub fn pydict(items: &[(String, String)]) -> String {
    let body: Vec<String> = items.iter().map(|(k, v)| format!("'{k}': {v}")).collect();
    format!("{{{}}}", body.join(", "))
}

pub fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// numpy.arange for floats.
pub fn arange(start: f64, stop: f64, step: f64) -> Result<Vec<f64>, String> {
    let n = crate::fit::size(((stop - start) / step).ceil().max(0.0), "sample count")?;
    Ok((0..n).map(|i| start + i as f64 * step).collect())
}

/// Blender's `scene.frame_set(int(round(t * fps)))`: the pose lands on a whole frame.
pub fn on_frame(t: f64, fps: f64) -> f64 {
    (t * fps).round_ties_even() / fps
}

/// World-space vertices of a mesh in `pose`, morph weights from the pose.
pub fn world(rig: &Rig, mesh: usize, pose: &Pose) -> Vec<Vec3> {
    world_over(rig, mesh, pose, &[])
}

pub fn world_over(rig: &Rig, mesh: usize, pose: &Pose, over: &[(&str, f32)]) -> Vec<Vec3> {
    rig.eval(mesh, pose, &rig.morph_weights(mesh, pose, over), true)
}

pub fn meshes(rig: &Rig, names: &[String]) -> CR<Vec<usize>> {
    Ok(names
        .iter()
        .map(|n| rig.mesh(n))
        .collect::<Result<_, _>>()?)
}

fn tree(rig: &Rig, mesh: usize, pose: &Pose) -> Bvh {
    Bvh::new(&world(rig, mesh, pose), &rig.meshes[mesh].tris)
}

/// Odd number of surface crossings along `r` from `p`: inside a closed surface.
pub fn inside_parity(tr: &Bvh, p: Vec3, r: Vec3, reach: f32, step: f32) -> bool {
    let (mut n, mut o) = (0, p);
    while n < 40 {
        let Some((d, _)) = tr.ray(o, r, reach) else {
            break;
        };
        n += 1;
        o += r.normalize() * (d + step);
    }
    n % 2 == 1
}

fn short(rig: &Rig, mesh: usize) -> String {
    glb::base_name(&rig.meshes[mesh].name).to_string()
}

fn argmax(v: &[f64]) -> usize {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[b] {
            b = i;
        }
    }
    b
}

// ---------------------------------------------------------------- clash

/// `--morphs <clip>|first`: morph weights from that clip whatever clip is posed (see `Rig::pose_morphs`).
fn morph_clip(rig: &Rig, a: &Args) -> CR<Option<usize>> {
    Ok(match a.str("--morphs") {
        None => None,
        Some("first") => (!rig.clips.is_empty()).then_some(0),
        Some(n) => Some(rig.clip(n)?),
    })
}

fn clash(rig: &Rig, a: &Args) -> CR<Out> {
    let mc = morph_clip(rig, a)?;
    let (fps, sfps): (f64, f64) = (a.rate("--fps", 24.0)?, a.rate("--sample-fps", 15.0)?);
    let (outside, through): (f64, f64) = (a.num("--outside", 0.002)?, a.num("--through", 0.006)?);
    let parts = a.req_list("--parts")?;
    let movers: Vec<usize> = a
        .req_list("--movers")?
        .iter()
        .filter_map(|n| rig.mesh(n).ok())
        .collect();
    let mut targets: Vec<usize> = a
        .req_list("--targets")?
        .iter()
        .filter_map(|n| rig.mesh(n).ok())
        .collect();
    if movers.is_empty() {
        return Err("none of the --movers meshes exist".to_string().into());
    }
    let extra = a.list("--with");
    let missing: Vec<&String> = extra.iter().filter(|n| rig.mesh(n).is_err()).collect();
    if !missing.is_empty() {
        return Err(format!("no mesh {missing:?}").into());
    }
    targets.extend(meshes(rig, &extra)?);
    let want: Option<Vec<String>> = a.pos.get(1).map(|s| split_list(s));
    let dom: Vec<Vec<&str>> = movers.iter().map(|&m| rig.dominant_joints(m)).collect();
    let rays = [
        gl(1.0, 0.13, 0.07).normalize(),
        gl(-0.11, 0.05, 1.0).normalize(),
    ];
    let depths = |clip: usize, t: f64| -> Vec<Vec<f64>> {
        let pose = rig.pose_morphs(Some(clip), t, mc);
        let trees: Vec<Bvh> = targets.iter().map(|&m| tree(rig, m, &pose)).collect();
        movers
            .iter()
            .map(|&m| {
                let vs = world(rig, m, &pose);
                par_map(vs.len(), |i| {
                    let mut d = 0.0f64;
                    for tr in &trees {
                        if let Some(h) = tr.nearest(vs[i], 0.2) {
                            if f64::from(h.dist) > d
                                && rays.iter().all(|&r| inside_parity(tr, vs[i], r, 1.0, 1e-5))
                            {
                                d = f64::from(h.dist);
                            }
                        }
                    }
                    d
                })
            })
            .collect()
    };
    let mut order: Vec<usize> = (0..rig.clips.len()).collect();
    order.sort_by(|&x, &y| rig.clips[x].name.cmp(&rig.clips[y].name));
    let (mut lines, mut rows) = (Vec::new(), Vec::new());
    for ci in order {
        let c = &rig.clips[ci];
        if want.as_ref().is_some_and(|w| !w.contains(&c.name)) {
            continue;
        }
        let (f0, f1) = (c.t0 * fps, c.t1 * fps);
        let ends: Vec<_> = [f0, f1]
            .iter()
            .map(|f| depths(ci, f.trunc() / fps))
            .collect();
        let base: Vec<Vec<f64>> = (0..movers.len())
            .map(|k| {
                ends[0][k]
                    .iter()
                    .zip(&ends[1][k])
                    .map(|(x, y)| x.min(*y))
                    .collect()
            })
            .collect();
        let mut worst = (0.0f64, 0.0f64, String::new(), String::new());
        let mut per: Vec<(String, (f64, f64))> = Vec::new();
        for t in arange(f0 / fps, f1 / fps + 1e-6, 1.0 / sfps)? {
            let ds = depths(ci, on_frame(t, fps));
            let mut fw = (0.0f64, t, String::new(), String::new());
            for (k, d) in ds.iter().enumerate() {
                let extra: Vec<f64> = (0..d.len())
                    .map(|i| {
                        let ok = parts.iter().any(|p| dom[k][i].split('_').next() == Some(p));
                        if base[k][i] < outside && ok {
                            d[i] - base[k][i]
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let i = argmax(&extra);
                for key in &parts {
                    let m: Vec<f64> = (0..d.len())
                        .map(|v| {
                            if dom[k][v].starts_with(key.as_str()) {
                                extra[v]
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let j = argmax(&m);
                    let cur = per.iter().find(|(n, _)| n == key).map_or(0.0, |(_, v)| v.0);
                    if m[j] > cur {
                        match per.iter_mut().find(|(n, _)| n == key) {
                            Some(e) => e.1 = (m[j], t),
                            None => per.push((key.clone(), (m[j], t))),
                        }
                    }
                }
                if extra[i] > fw.0 {
                    fw = (extra[i], t, dom[k][i].to_string(), short(rig, movers[k]));
                }
            }
            if a.flag("--frames") && fw.0 > through {
                lines.push(format!(
                    "   {} t={:.2} {:.0} mm {} {}",
                    c.name,
                    fw.1,
                    fw.0 * 1000.0,
                    fw.2,
                    fw.3
                ));
            }
            if fw.0 > worst.0 {
                worst = fw;
            }
        }
        let flag = worst.0 > through;
        lines.push(format!(
            "CLASH {:<20} {:5.1} mm  t={:.2}  {:<8} {}{}",
            c.name,
            worst.0 * 1000.0,
            worst.1,
            worst.2,
            worst.3,
            if flag { "  <-- through" } else { "" }
        ));
        lines.push(format!(
            "      {}",
            per.iter()
                .map(|(k, v)| format!("{k} {:.0}mm@{:.2}", v.0 * 1000.0, v.1))
                .collect::<Vec<_>>()
                .join("  ")
        ));
        rows.push(json!({"clip": c.name, "mm": worst.0 * 1000.0, "t": worst.1, "part": worst.2, "node": worst.3, "through": flag,
            "per": per.iter().map(|(k, v)| (k.clone(), json!([v.0 * 1000.0, v.1]))).collect::<serde_json::Map<_, _>>()}));
    }
    Ok(Out {
        lines,
        json: json!(rows),
    })
}

// ---------------------------------------------------------------- poke

/// First mesh (index into `trees`) a ray meets, either face.
fn first_hit(trees: &[Bvh], o: Vec3, d: Vec3, reach: f32) -> Option<usize> {
    let mut best: Option<(f32, usize)> = None;
    for (k, tr) in trees.iter().enumerate() {
        if let Some((t, _)) = tr.ray(o, d, reach) {
            if best.is_none_or(|b| t < b.0) {
                best = Some((t, k));
            }
        }
    }
    best.map(|b| b.1)
}

/// Trees, skin-mesh vertices, and per view and skin mesh the first-hit state of each vertex.
type PokeState = (Vec<Bvh>, Vec<Vec<Vec3>>, Vec<Vec<Vec<i8>>>);

const AXES: [Vec3; 6] = [
    Vec3::X,
    Vec3::NEG_X,
    Vec3::Y,
    Vec3::NEG_Y,
    Vec3::Z,
    Vec3::NEG_Z,
];

fn poke(rig: &Rig, a: &Args) -> CR<Out> {
    let mc = morph_clip(rig, a)?;
    let fps: f64 = a.rate("--fps", 24.0)?;
    let sfps: f64 = a.rate("--sample-fps", 15.0)?;
    let reach: f32 = a.num("--wrap-reach", 0.08)?;
    let skin_names = a.req_list("--skin")?;
    let cloth_names = a.req_list("--cloth")?;
    if skin_names.len() != 2 {
        return Err(CliErr::Usage(
            "--skin takes two meshes: the body and the limbs".into(),
        ));
    }
    let wrap_name = a.req("--wrap")?;
    let spec = a
        .pos
        .get(1)
        .ok_or_else(|| CliErr::Usage("poke needs 'clip@t1/t2,clip,...' after the glb".into()))?;
    let mut views = Vec::new();
    for v in a.req_list("--views")? {
        let p: Vec<&str> = v.split(':').collect();
        let n = |i: usize| p.get(i).and_then(|x| x.parse::<f32>().ok());
        let (Some(az), Some(el)) = (n(1), n(2)) else {
            return Err(CliErr::Usage(format!(
                "bad view '{v}' (name:azimuth:elevation)"
            )));
        };
        let (az, el) = (az.to_radians(), el.to_radians());
        views.push((
            p[0].to_string(),
            gl(-az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()),
        ));
    }
    let mut vis = meshes(rig, &skin_names)?;
    vis.extend(meshes(rig, &cloth_names)?);
    let wrap = vis[2..]
        .iter()
        .position(|&m| m == rig.mesh(wrap_name).unwrap_or(usize::MAX))
        .map(|p| p + 2)
        .ok_or_else(|| CliErr::Usage("--wrap must be one of --cloth".into()))?;
    let n_skin = 2;
    let cloth: Vec<usize> = (2..vis.len()).collect();
    let state = |pose: &Pose| -> PokeState {
        let trees: Vec<Bvh> = vis.iter().map(|&m| tree(rig, m, pose)).collect();
        let cos: Vec<Vec<Vec3>> = vis[..n_skin].iter().map(|&m| world(rig, m, pose)).collect();
        let st = views
            .iter()
            .map(|(_, d)| {
                cos.iter()
                    .map(|co| {
                        par_map(co.len(), |i| {
                            match first_hit(&trees, co[i] + *d * 0.004, *d, 1e9) {
                                None => 0i8,
                                Some(k) if cloth.contains(&k) => 1,
                                Some(_) => -1,
                            }
                        })
                    })
                    .collect()
            })
            .collect();
        (trees, cos, st)
    };
    let (mut lines, mut rows) = (Vec::new(), Vec::new());
    let rest_pose = rig.pose_morphs(None, 0.0, mc);
    let (_, _, rest) = state(&rest_pose);
    let covered: Vec<(String, String)> = views
        .iter()
        .enumerate()
        .map(|(vi, (n, _))| {
            (
                n.clone(),
                rest[vi]
                    .iter()
                    .map(|s| s.iter().filter(|&&x| x == 1).count())
                    .sum::<usize>()
                    .to_string(),
            )
        })
        .collect();
    lines.push(format!("covered at rest: {}", pydict(&covered)));
    let arm_joints = rig.dominant_joints(vis[1]);
    for c in split_list(spec) {
        let (name, times) = c
            .split_once('@')
            .map_or((c.as_str(), None), |(n, t)| (n, Some(t)));
        let Ok(ci) = rig.clip(name) else {
            lines.push(format!("no action {name}"));
            continue;
        };
        let clip = &rig.clips[ci];
        let frames: Vec<f64> = match times {
            Some(ts) => ts
                .split('/')
                .map(|x| {
                    x.parse::<f64>()
                        .ok()
                        .filter(|s| s.is_finite())
                        .map(|s| s * fps)
                        .ok_or_else(|| CliErr::Usage(format!("bad time '{x}'")))
                })
                .collect::<CR<_>>()?,
            None => arange(clip.t0 * fps, clip.t1 * fps + 1e-6, fps / sfps)?,
        };
        let (mut total, mut worst) = (0usize, (0usize, None::<f64>, None::<Vec<(String, String)>>));
        for f in frames {
            let pose = rig.pose_morphs(Some(ci), f / fps, mc);
            let (trees, cos, st) = state(&pose);
            let seen: Vec<bool> = (0..cos[1].len())
                .map(|i| st.iter().any(|v| v[1][i] == 0))
                .collect();
            let wrapped: Vec<bool> = par_map(cos[1].len(), |i| {
                seen[i]
                    && AXES
                        .iter()
                        .filter(|&&d| {
                            first_hit(&trees, cos[1][i] + d * 0.002, d, reach) == Some(wrap)
                        })
                        .count()
                        >= 4
            });
            let per: Vec<[usize; 2]> = (0..views.len())
                .map(|vi| {
                    [
                        (0..st[vi][0].len())
                            .filter(|&i| rest[vi][0][i] == 1 && st[vi][0][i] == 0)
                            .count(),
                        (0..wrapped.len())
                            .filter(|&i| wrapped[i] && st[vi][1][i] == 0)
                            .count(),
                    ]
                })
                .collect();
            let n: usize = per.iter().map(|p| p[0] + p[1]).sum();
            total += n;
            if n > worst.0 {
                let r2 = (f / fps * 100.0).round() / 100.0;
                let d = views
                    .iter()
                    .zip(&per)
                    .map(|((vn, _), p)| (vn.clone(), format!("[{}, {}]", p[0], p[1])))
                    .collect();
                worst = (n, Some(r2), Some(d));
            }
            if a.flag("--why") {
                let mut by: Vec<(String, usize)> = Vec::new();
                for i in (0..wrapped.len()).filter(|&i| wrapped[i]) {
                    let g = arm_joints[i];
                    match by.iter_mut().find(|(k, _)| k == g) {
                        Some(e) => e.1 += 1,
                        None => by.push((g.to_string(), 1)),
                    }
                }
                let n_bad = wrapped.iter().filter(|&&x| x).count();
                let d: Vec<(String, String)> =
                    by.into_iter().map(|(k, v)| (k, v.to_string())).collect();
                lines.push(format!(
                    "  t={:.2} arm verts seen through: {n_bad} by bone {}",
                    f / fps,
                    pydict(&d)
                ));
            }
        }
        lines.push(format!(
            "POKE {name}: total {total} | worst t={}s n={} {}",
            worst.1.map_or("None".into(), pyf),
            worst.0,
            worst.2.as_ref().map_or("None".into(), |d| pydict(d))
        ));
        rows.push(json!({"clip": name, "total": total, "worst_t": worst.1, "worst_n": worst.0,
            "worst": worst.2.as_ref().map(|d| d.iter().map(|(k, v)| (k.clone(), serde_json::from_str::<Value>(v).unwrap_or(Value::Null))).collect::<serde_json::Map<_, _>>())}));
    }
    Ok(Out {
        lines,
        json: json!({"covered_at_rest": covered.iter().map(|(k, v)| (k.clone(), json!(v.parse::<usize>().unwrap_or(0)))).collect::<serde_json::Map<_, _>>(), "clips": rows}),
    })
}

// ---------------------------------------------------------------- sink

fn sink(rig: &Rig, a: &Args) -> CR<Out> {
    let mc = morph_clip(rig, a)?;
    let fps: f64 = a.rate("--fps", 24.0)?;
    let reach: f32 = a.num("--reach", 0.25)?;
    let probe_names = a.req_list("--probe")?;
    let cloth_name = a.req("--cloth")?;
    let spec = a
        .pos
        .get(1)
        .ok_or_else(|| CliErr::Usage("sink needs 'clip@t1/t2,...' after the glb".into()))?;
    let mut vis = meshes(rig, &probe_names)?;
    let cloth = rig.mesh(cloth_name)?;
    let cloth_k = vis.iter().position(|&m| m == cloth).unwrap_or_else(|| {
        vis.push(cloth);
        vis.len() - 1
    });
    let probes: Vec<usize> = (0..probe_names.len()).collect();
    let joints: Vec<Vec<&str>> = probes
        .iter()
        .map(|&k| rig.dominant_joints(vis[k]))
        .collect();
    let (mut lines, mut rows) = (Vec::new(), Vec::new());
    for job in split_list(spec) {
        let (clip, ts) = job
            .split_once('@')
            .ok_or_else(|| CliErr::Usage(format!("'{job}' needs clip@t1/t2")))?;
        let ci = rig.clip(clip)?;
        for t in ts.split('/') {
            let secs: f64 = t
                .parse()
                .ok()
                .filter(|s: &f64| s.is_finite())
                .ok_or_else(|| CliErr::Usage(format!("bad time '{t}'")))?;
            let pose = rig.pose_morphs(Some(ci), secs, mc);
            let trees: Vec<Bvh> = vis.iter().map(|&m| tree(rig, m, &pose)).collect();
            let mut parts = Vec::new();
            let mut js = serde_json::Map::new();
            for &k in &probes {
                let co = world(rig, vis[k], &pose);
                let hits = par_map(co.len().div_ceil(2), |h| {
                    let p = co[h * 2];
                    AXES.iter()
                        .filter(|&&d| first_hit(&trees, p + d * 0.001, d, reach) == Some(cloth_k))
                        .count()
                        >= 5
                });
                let mut by: Vec<(String, usize)> = Vec::new();
                for (h, _) in hits.iter().enumerate().filter(|(_, &x)| x) {
                    let g = joints[k][h * 2];
                    match by.iter_mut().find(|(n, _)| n == g) {
                        Some(e) => e.1 += 2,
                        None => by.push((g.to_string(), 2)),
                    }
                }
                let label = short(rig, vis[k]);
                let label = label.split('_').nth(1).unwrap_or(&label).to_string();
                let tot: usize = by.iter().map(|e| e.1).sum();
                parts.push(format!(
                    "{label} {tot} {}",
                    pydict(
                        &by.iter()
                            .map(|(n, v)| (n.clone(), v.to_string()))
                            .collect::<Vec<_>>()
                    )
                ));
                js.insert(
                    label,
                    json!({"count": tot, "by_bone": by.iter().cloned().collect::<HashMap<_, _>>()}),
                );
            }
            lines.push(format!("SINK {clip} t={t}: {}", parts.join(" | ")));
            rows.push(json!({"clip": clip, "t": secs, "parts": js}));
        }
    }
    let _ = fps;
    Ok(Out {
        lines,
        json: json!(rows),
    })
}

// ---------------------------------------------------------------- gap

pub fn percentile(sorted: &[f64], q: f64) -> f64 {
    let pos = q / 100.0 * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

fn gap(rig: &Rig, a: &Args) -> CR<Out> {
    let mc = morph_clip(rig, a)?;
    let (clip, secs) = (
        a.pos
            .get(1)
            .ok_or_else(|| CliErr::Usage("gap needs <clip> <seconds> after the glb".into()))?,
        a.pos
            .get(2)
            .ok_or_else(|| CliErr::Usage("gap needs <clip> <seconds> after the glb".into()))?,
    );
    let t: f64 = secs
        .parse()
        .ok()
        .filter(|t: &f64| t.is_finite())
        .ok_or_else(|| CliErr::Usage(format!("bad time '{secs}'")))?;
    let ci = rig.clip(clip)?;
    let (body, tee) = (rig.mesh(a.req("--body")?)?, rig.mesh(a.req("--layer")?)?);
    let pose = rig.pose_morphs(Some(ci), t, mc);
    let bvh = tree(rig, body, &pose);
    let tco = world(rig, tee, &pose);
    let z: Vec<f64> = tco.iter().map(|p| f64::from(p.y)).collect();
    let g: Vec<f64> = par_map(tco.len(), |i| {
        let p = tco[i];
        bvh.nearest(p, f32::INFINITY).map_or(f64::NAN, |h| {
            let [x, y, w] = bvh.tri_pts(h.tri);
            let n = crate::geom::tri_normal(x, y, w);
            let d = f64::from(h.dist);
            if (p - h.point).dot(n) > 0.0 {
                d
            } else {
                -d
            }
        })
    });
    if let Some(p) = a.str("--dump") {
        let rows: Vec<Value> = g.iter().zip(&z).map(|(g, z)| json!([g, z])).collect();
        std::fs::write(p, Value::Array(rows).to_string()).map_err(|e| format!("{p}: {e}"))?;
    }
    let (z0, z1) = (
        z.iter().copied().fold(f64::MAX, f64::min),
        z.iter().copied().fold(f64::MIN, f64::max),
    );
    let mut lines = vec![format!("GAP {clip} t={}: tee z {z0:.3}..{z1:.3}", pyf(t))];
    let mut rows = Vec::new();
    for k in 0..10 {
        let (lo, hi) = (
            z0 + (z1 - z0) * k as f64 / 10.0,
            z0 + (z1 - z0) * (k + 1) as f64 / 10.0,
        );
        let mut sel: Vec<f64> = (0..z.len())
            .filter(|&i| z[i] >= lo && z[i] < hi + 1e-9)
            .map(|i| g[i])
            .collect();
        if sel.is_empty() {
            return Err(format!("no layer vertex in the {}-{}% band", k * 10, k * 10 + 10).into());
        }
        sel.sort_by(f64::total_cmp);
        let (med, p90, min) = (percentile(&sel, 50.0), percentile(&sel, 90.0), sel[0]);
        lines.push(format!(
            "  {:3}-{:3}% z {lo:.3}: gap median {med:.3} p90 {p90:.3} min {min:.3}",
            k * 10,
            k * 10 + 10
        ));
        rows.push(json!({"from_pct": k * 10, "to_pct": k * 10 + 10, "z": lo, "median": med, "p90": p90, "min": min}));
    }
    Ok(Out {
        lines,
        json: json!({"clip": clip, "t": t, "z0": z0, "z1": z1, "bands": rows}),
    })
}

// ---------------------------------------------------------------- dispatch

pub const USAGE: &str = "usage: sculta-rig clips <glb> [--json]\n       sculta-rig check <name> <glb> [options] [--json]\n  names: clash poke sink gap item-clip item-gap item-inside mesh\n  clash  <glb> [clip,..] --movers a,b --targets a,b --parts p,q [--with a,b] [--frames] [--fps 24] [--sample-fps 15]\n  poke   <glb> clip@t1/t2,.. --skin body,limbs --cloth a,b --wrap b --views name:az:el,.. [--why]\n  sink   <glb> clip@t1/t2,.. --probe a,b --cloth c [--reach 0.25]\n  gap    <glb> <clip> <seconds> --body a --layer b\n  item-clip   <glb> --node n --points a,b --clips c,..|all [--step 2] [--weights -1,0,1 --keys neg,pos] [--out f.json]\n  item-gap    <glb> --node n --body b --poses clip:label,.. [--sectors 8] [--edge 0.08] [--weights ..] [--out f.json]\n  item-inside <glb> --node n --body b --clips c,..|all [--step 3] [--weights ..] [--skip prefix] [--out f.json]\n  mesh   <glb> [--prefix p] [--open k,..] [--baseline base.json] [--out f.json]";

const COMMON: &[&str] = &["--fps", "--sample-fps", "--morphs"];

fn load(path: &str) -> CR<Rig> {
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(Rig::new(&glb::parse(&data)?)?)
}

fn finish(out: Out, json_out: bool) -> i32 {
    if json_out {
        println!("{}", out.json);
    } else {
        for l in &out.lines {
            println!("{l}");
        }
    }
    0
}

fn run_inner(args: &[String]) -> CR<i32> {
    let cmd = args.first().map(String::as_str).unwrap_or("");
    if cmd == "clips" {
        let a = Args::parse(&args[1..], &[], &["--json"])?;
        let rig = load(a.pos.first().ok_or_else(|| CliErr::Usage(USAGE.into()))?)?;
        let mut lines = Vec::new();
        let mut rows = Vec::new();
        for c in &rig.clips {
            lines.push(format!("{} {:.3}s {}ch", c.name, c.t1 - c.t0, c.channels()));
            rows.push(json!({"name": c.name, "start": c.t0, "end": c.t1, "duration": c.t1 - c.t0, "channels": c.channels()}));
        }
        return Ok(finish(
            Out {
                lines,
                json: json!(rows),
            },
            a.flag("--json"),
        ));
    }
    if cmd == "pose" {
        // pose dump: world vertices of meshes at a clip time (the parity probe against Blender's importer)
        let a = Args::parse(
            &args[1..],
            &["--clip", "--time", "--mesh", "--out", "--weight", "--keys"],
            &[],
        )?;
        let rig = load(a.pos.first().ok_or_else(|| CliErr::Usage(USAGE.into()))?)?;
        let ci = a.str("--clip").map(|c| rig.clip(c)).transpose()?;
        let pose = rig.pose(ci, a.num("--time", 0.0)?);
        let mut m = serde_json::Map::new();
        for n in a.req_list("--mesh")? {
            let w: f64 = a.num("--weight", 0.0)?;
            let (neg, pos) = match (a.str("--keys"), a.list("--keys").as_slice()) {
                (None, _) => ("slim".to_string(), "chubby".to_string()),
                (_, [n, p]) => (n.clone(), p.clone()),
                _ => {
                    return Err(CliErr::Usage(
                        "--keys takes two target names: negative,positive".into(),
                    ))
                }
            };
            let ov = [
                (neg.as_str(), (-w).max(0.0) as f32),
                (pos.as_str(), w.max(0.0) as f32),
            ];
            let v = world_over(&rig, rig.mesh(&n)?, &pose, &ov);
            m.insert(
                n,
                json!(v.iter().map(|p| [p.x, p.y, p.z]).collect::<Vec<_>>()),
            );
        }
        let text = Value::Object(m).to_string();
        match a.str("--out") {
            Some(p) => std::fs::write(p, text).map_err(|e| format!("{p}: {e}"))?,
            None => println!("{text}"),
        }
        return Ok(0);
    }
    if cmd != "check" {
        return Err(CliErr::Usage(USAGE.into()));
    }
    let name = args
        .get(1)
        .ok_or_else(|| CliErr::Usage(USAGE.into()))?
        .as_str();
    let rest = &args[2..];
    let valued: Vec<&str> = match name {
        "clash" => [
            COMMON,
            &[
                "--movers",
                "--targets",
                "--with",
                "--parts",
                "--outside",
                "--through",
            ],
        ]
        .concat(),
        "poke" => [
            COMMON,
            &["--skin", "--cloth", "--wrap", "--views", "--wrap-reach"],
        ]
        .concat(),
        "sink" => [COMMON, &["--probe", "--cloth", "--reach"]].concat(),
        "gap" => vec!["--body", "--layer", "--morphs", "--dump"],
        _ => item_check::valued(name)
            .ok_or_else(|| CliErr::Usage(format!("unknown check '{name}'\n{USAGE}")))?,
    };
    let a = Args::parse(rest, &valued, &["--json", "--frames", "--why"])?;
    let rig = load(a.pos.first().ok_or_else(|| CliErr::Usage(USAGE.into()))?)?;
    let (out, code) = match name {
        "clash" => (clash(&rig, &a)?, 0),
        "poke" => (poke(&rig, &a)?, 0),
        "sink" => (sink(&rig, &a)?, 0),
        "gap" => (gap(&rig, &a)?, 0),
        _ => item_check::run(name, &rig, &a)?,
    };
    finish(out, a.flag("--json"));
    Ok(code)
}

/// Entry for `sculta-rig clips` and `sculta-rig check`: exit 0 ok, 1 failed, 2 bad arguments.
pub fn run(args: &[String]) -> i32 {
    match run_inner(args) {
        Ok(c) => c,
        Err(CliErr::Usage(m)) => {
            eprintln!("{m}");
            2
        }
        Err(CliErr::Fail(m)) => {
            eprintln!("check failed: {m}");
            1
        }
    }
}
