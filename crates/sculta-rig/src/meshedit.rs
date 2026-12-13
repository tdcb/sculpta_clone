//! Shoulder fixes on a skinned arms mesh: smooth the skin where an arm swings on a skin made hanging (sitting; both arms
//! raised), fill the junction of a raised arm with the body, and store each correction, un-skinned, in its morph target
//! (position and normal deltas) so it comes and goes with the pose. The same four steps as the Python's relax_sit_shoulder,
//! relax_raised_shoulders, fill_raised_shoulders and raise_normals; the host names the clips, bones and meshes (`mesh_edits`
//! in the recipes) and passes what a GLB cannot carry (Blender's polygons and edges, vertex groups, the model's scale and the
//! step constants) as a JSON dump. Everything is computed in Blender's axes (z up) and written back in glTF's.
use crate::clips::clip::Clip;
use crate::clips::expr::smoothstep;
use crate::clips::ik::Ik;
use crate::clips::rig::{BonePose, Rig};
use crate::geom::{tri_normal, Bvh};
use crate::glb::Glb;
use crate::mesh::vertex_normals;
use crate::sdf::smin;
use glam::{DMat3, DMat4, DVec3, Vec3};
use serde_json::Value;
use std::collections::HashMap;

type R<T> = Result<T, String>;

fn to_bl(v: [f64; 3]) -> DVec3 {
    DVec3::new(v[0], -v[2], v[1])
}

fn to_gl(v: DVec3) -> [f64; 3] {
    [v.x, v.z, -v.y]
}

fn num(v: &Value, k: &str) -> R<f64> {
    v[k].as_f64()
        .ok_or_else(|| format!("mesh edits: missing number '{k}'"))
}

/// `default` only when `k` is absent (or null); a value that is there but not a number is an error.
fn num_or(v: &Value, k: &str, default: f64) -> R<f64> {
    match &v[k] {
        Value::Null => Ok(default),
        x => x
            .as_f64()
            .ok_or_else(|| format!("mesh edits: '{k}' is not a number")),
    }
}

fn text<'a>(v: &'a Value, k: &str) -> R<&'a str> {
    v[k].as_str()
        .ok_or_else(|| format!("mesh edits: missing '{k}'"))
}

fn vec3(v: &Value) -> R<DVec3> {
    let a = v.as_array().filter(|a| a.len() == 3).ok_or("a 3-vector")?;
    let n = |i: usize| {
        a[i].as_f64()
            .ok_or_else(|| format!("a 3-vector: entry {i} is not a number"))
    };
    Ok(DVec3::new(n(0)?, n(1)?, n(2)?))
}

/// A Blender mesh as dumped by the host: vertices, polygons, edges and (bone index, weight) vertex groups.
struct BMesh {
    co: Vec<DVec3>,
    polys: Vec<Vec<usize>>,
    edges: Vec<[usize; 2]>,
    weights: Vec<Vec<(usize, f64)>>,
}

fn index(v: &Value) -> R<usize> {
    v.as_u64()
        .map(|i| i as usize)
        .ok_or_else(|| "mesh dump: an index is not an unsigned integer".to_string())
}

fn load_mesh(rig: &Rig, v: &Value) -> R<BMesh> {
    let co = v["co"]
        .as_array()
        .ok_or("mesh dump without co")?
        .iter()
        .map(vec3)
        .collect::<R<Vec<_>>>()?;
    let polys = v["polys"]
        .as_array()
        .ok_or("mesh dump without polys")?
        .iter()
        .map(|p| {
            p.as_array()
                .ok_or_else(|| "a polygon".to_string())?
                .iter()
                .map(index)
                .collect()
        })
        .collect::<R<Vec<Vec<usize>>>>()?;
    if !(v["edges"].is_null() || v["edges"].is_array()) {
        return Err("mesh dump: edges is not a list".into());
    }
    let edges: Vec<[usize; 2]> = v["edges"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|e| match e.as_array().map(Vec::as_slice) {
            Some([a, b]) => Ok([index(a)?, index(b)?]),
            _ => Err("mesh dump: an edge needs two indices".to_string()),
        })
        .collect::<R<_>>()?;
    if v["weights"].as_array().map_or(0, Vec::len) != co.len() {
        return Err("mesh dump: weights and co differ in length".into());
    }
    if polys
        .iter()
        .flatten()
        .chain(edges.iter().flatten())
        .any(|&i| i >= co.len())
    {
        return Err("mesh dump: a polygon or edge index past the vertices".into());
    }
    let bones: Vec<Option<usize>> = v["groups"]
        .as_array()
        .ok_or("mesh dump without groups")?
        .iter()
        .map(|n| n.as_str().and_then(|n| rig.index.get(n).copied()))
        .collect();
    let weights = v["weights"]
        .as_array()
        .ok_or("mesh dump without weights")?
        .iter()
        .map(|vw| {
            let mut out = vec![];
            for gw in vw
                .as_array()
                .ok_or("mesh dump: a vertex's weights are not a list")?
            {
                let (Some(g), Some(w)) = (gw[0].as_u64(), gw[1].as_f64()) else {
                    return Err("mesh dump: a weight is not [group index, number]".to_string());
                };
                let bone = bones
                    .get(g as usize)
                    .ok_or("mesh dump: a weight names a group past the groups")?;
                // a group that is not a bone of the rig carries no skin weight
                if let Some(b) = bone {
                    out.push((*b, w));
                }
            }
            Ok(out)
        })
        .collect::<R<_>>()?;
    Ok(BMesh {
        co,
        polys,
        edges,
        weights,
    })
}

/// Blender's armature deform on `pts` (the mesh's vertices, possibly with shape keys applied): the weighted sum of the bones'
/// rest-to-pose matrices over the vertex's total weight.
fn deform(m: &BMesh, mats: &[DMat4], pts: &[DVec3]) -> Vec<DVec3> {
    pts.iter()
        .zip(&m.weights)
        .map(|(&p, ws)| {
            let total: f64 = ws.iter().map(|w| w.1).sum();
            if total <= 1e-4 {
                return p;
            }
            ws.iter()
                .map(|&(b, w)| mats[b].transform_point3(p) * w)
                .sum::<DVec3>()
                / total
        })
        .collect()
}

/// The reference's skin_linear: the vertex's skinning matrix (linear part), the plain weighted sum.
fn linear(m: &BMesh, mats: &[DMat4]) -> Vec<DMat3> {
    m.weights
        .iter()
        .map(|ws| {
            ws.iter().fold(DMat3::ZERO, |acc, &(b, w)| {
                acc + DMat3::from_mat4(mats[b]) * w
            })
        })
        .collect()
}

/// The reference's edge_mean: the average of each vertex's edge neighbours (summed in the numpy order).
fn edge_mean(v: &[DVec3], edges: &[[usize; 2]]) -> Vec<DVec3> {
    let mut total = vec![DVec3::ZERO; v.len()];
    let mut degree = vec![0.0f64; v.len()];
    for pass in 0..2 {
        for e in edges {
            let (a, b) = if pass == 0 {
                (e[0], e[1])
            } else {
                (e[1], e[0])
            };
            total[a] += v[b];
            degree[a] += 1.0;
        }
    }
    total
        .into_iter()
        .zip(degree)
        .map(|(t, d)| t / d.max(1.0))
        .collect()
}

/// Taubin smoothing (shrink-free) weighted by `near`: `rounds` of a grow step and a shrink step.
fn taubin(q: &mut [DVec3], near: &[f64], edges: &[[usize; 2]], rounds: usize, steps: [f64; 2]) {
    for _ in 0..rounds {
        for f in steps {
            let mean = edge_mean(q, edges);
            for i in 0..q.len() {
                q[i] += (mean[i] - q[i]) * (f * near[i]);
            }
        }
    }
}

struct Ctx<'a> {
    rig: &'a Rig,
    scale: f64,
    offset: DVec3,
    /// bb.ARM[0][0]: the image-left shoulder joint, design units
    shoulder: DVec3,
}

impl Ctx<'_> {
    fn design(&self, p: DVec3) -> DVec3 {
        (p - self.offset) / self.scale
    }

    /// 1 at the shoulder joint, fading out between `lo` and `hi` design units (both arms as the image-left one).
    fn near(&self, co: &[DVec3], lo: f64, hi: f64) -> Vec<f64> {
        co.iter()
            .map(|&c| {
                let mut p = self.design(c);
                p.x = -p.x.abs();
                1.0 - smoothstep((p - self.shoulder).length(), lo, hi)
            })
            .collect()
    }

    /// The `_l` arm's vertices (the bone's side of the body).
    fn left(&self, co: &[DVec3]) -> Vec<bool> {
        let sign = self.shoulder.x.signum();
        co.iter().map(|&c| self.design(c).x * sign > 0.0).collect()
    }

    /// The bones' rest-to-pose matrices (armature space) and their posed matrices for a clip at `t`; bones outside `only`
    /// (when given) stay at rest.
    fn pose(&self, clip: &Clip, t: f64, only: Option<&[usize]>) -> R<(Vec<DMat4>, Vec<DMat4>)> {
        let all: Vec<usize> = (0..self.rig.bones.len()).collect();
        let mut pose = clip.evaluate(self.rig, &[t], &all)?;
        if let Some(only) = only {
            for b in 0..all.len() {
                if !only.contains(&b) {
                    pose.bones[b] = BonePose::rest(1, 1.0);
                }
            }
        }
        let world = self.rig.forward(&pose, 0, &all);
        let posed: Vec<DMat4> = all.iter().map(|b| world[b]).collect();
        let skin = all
            .iter()
            .map(|&b| posed[b] * self.rig.bones[b].rest_inv)
            .collect();
        Ok((skin, posed))
    }
}

fn unskin(lin: &[DMat3]) -> Vec<DMat3> {
    lin.iter()
        .map(|m| (*m + DMat3::IDENTITY * 1e-9).inverse())
        .collect()
}

struct Prim {
    pos: usize,
    nor: usize,
    /// per target name: (POSITION accessor, NORMAL accessor)
    targets: Vec<(String, usize, usize)>,
}

fn find_prim(g: &Glb, node: &str) -> R<Prim> {
    let nodes = g.json["nodes"].as_array().ok_or("no nodes")?;
    let n = nodes
        .iter()
        .find(|n| n["name"].as_str() == Some(node) && n.get("mesh").is_some())
        .ok_or_else(|| format!("mesh edits: no mesh node '{node}'"))?;
    let mesh_i = crate::glb::idx(&n["mesh"])
        .ok_or_else(|| format!("mesh edits: node '{node}' has a mesh that is not an index"))?;
    let mesh = &g.json["meshes"][mesh_i];
    let prims = mesh["primitives"].as_array().ok_or("no primitives")?;
    if prims.len() != 1 {
        return Err(format!("mesh edits: {node} has {} primitives", prims.len()));
    }
    let p = &prims[0];
    let acc = |v: &Value| crate::glb::idx(v);
    let names: Vec<&str> = mesh["extras"]["targetNames"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let mut targets = Vec::new();
    for (k, t) in p["targets"].as_array().into_iter().flatten().enumerate() {
        if let (Some(pos), Some(nor)) = (acc(&t["POSITION"]), acc(&t["NORMAL"])) {
            targets.push((names.get(k).copied().unwrap_or("").to_string(), pos, nor));
        }
    }
    Ok(Prim {
        pos: acc(&p["attributes"]["POSITION"]).ok_or("no POSITION")?,
        nor: acc(&p["attributes"]["NORMAL"]).ok_or("no NORMAL")?,
        targets,
    })
}

fn read3(g: &Glb, acc: usize) -> R<Vec<DVec3>> {
    let (d, n) = g.read(acc)?;
    if n != 3 {
        return Err("expected a VEC3 accessor".into());
    }
    Ok(d.chunks_exact(3)
        .map(|c| to_bl([c[0], c[1], c[2]]))
        .collect())
}

fn write3(g: &mut Glb, acc: usize, v: &[DVec3]) -> R<()> {
    let flat: Vec<f64> = v.iter().flat_map(|&p| to_gl(p)).collect();
    g.write_f32(acc, &flat)
}

fn clip_of(
    rig: &Rig,
    ik: Option<&Ik>,
    recipes: &Value,
    name: &str,
    log: &mut Vec<String>,
) -> R<Clip> {
    let cv = recipes["clips"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(recipes["pose_clips"].as_array().into_iter().flatten())
        .find(|c| c["name"].as_str() == Some(name))
        .ok_or_else(|| format!("mesh edits: no clip '{name}' in the recipes"))?;
    Clip::parse(rig, ik, cv, log)
}

fn bones_of(rig: &Rig, v: &Value) -> R<Vec<usize>> {
    v.as_array()
        .ok_or("mesh edits: raise.only is not a list")?
        .iter()
        .map(|b| {
            rig.bone(
                b.as_str()
                    .ok_or("mesh edits: raise.only needs bone names")?,
            )
        })
        .collect()
}

fn identity(v: &Value) -> bool {
    v.as_array().is_some_and(|rows| {
        rows.iter().enumerate().all(|(i, r)| {
            r.as_array().is_some_and(|r| {
                r.iter().enumerate().all(|(j, x)| {
                    (x.as_f64().unwrap_or(f64::NAN) - if i == j { 1.0 } else { 0.0 }).abs() < 1e-9
                })
            })
        })
    })
}

/// Run the edits named by `recipes["mesh_edits"]` on the GLB's arms mesh. `data`: the host's dump (see the module docs).
pub fn apply(
    g: &mut Glb,
    rig: &Rig,
    ik: Option<&Ik>,
    recipes: &Value,
    data: &Value,
    log: &mut Vec<String>,
) -> R<()> {
    let spec = &recipes["mesh_edits"];
    let ctx = Ctx {
        rig,
        scale: num(&data["model"], "scale")?,
        offset: vec3(&data["model"]["offset"])?,
        shoulder: vec3(&data["shoulder"])?,
    };
    let consts = &data["consts"];
    for m in [&data["arms"], &data["body"]] {
        if !identity(&m["matrix_world"]) {
            return Err("mesh edits: the meshes' object transforms are not identity".into());
        }
    }
    if !identity(&data["arm_matrix_world"]) {
        return Err("mesh edits: the armature's object transform is not identity".into());
    }
    let arms = load_mesh(rig, &data["arms"])?;
    let prim = find_prim(g, text(spec, "arms")?)?;
    // the GLB splits vertices along seams: each GLB vertex is one of Blender's, found by its position
    let bits = |p: DVec3| [p.x, p.y, p.z].map(|x| (x as f32 + 0.0).to_bits());
    let by_pos: HashMap<[u32; 3], usize> = arms
        .co
        .iter()
        .enumerate()
        .map(|(b, &c)| (bits(c), b))
        .collect();
    let map: Vec<usize> = read3(g, prim.pos)?
        .iter()
        .map(|&p| {
            by_pos
                .get(&bits(p))
                .copied()
                .ok_or("mesh edits: a GLB vertex of the arms is not in the dump's arms")
        })
        .collect::<Result<_, _>>()?;
    if map.iter().collect::<std::collections::HashSet<_>>().len() != arms.co.len() {
        return Err("mesh edits: the GLB's arms lack some of the dump's vertices".into());
    }
    let basis = arms.co.clone();
    let target = |name: &str| -> R<usize> {
        prim.targets
            .iter()
            .position(|t| t.0 == name)
            .ok_or_else(|| format!("mesh edits: no morph target '{name}' on the arms"))
    };
    // the targets' current deltas (Blender axes)
    let mut delta: Vec<Vec<DVec3>> = Vec::new();
    for t in &prim.targets {
        let mut d = vec![DVec3::ZERO; basis.len()];
        for (&b, v) in map.iter().zip(read3(g, t.1)?) {
            d[b] = v;
        }
        delta.push(d);
    }
    let shape = |d: &[DVec3]| -> Vec<DVec3> { basis.iter().zip(d).map(|(b, d)| *b + *d).collect() };

    // ---- sitting: smooth the shoulder skin in the sitting pose
    let sit = &spec["sit"];
    let sit_clip = clip_of(rig, ik, recipes, text(sit, "clip")?, log)?;
    let k_sit = target(text(sit, "target")?)?;
    let relax = &consts["SIT_RELAX"];
    {
        let (mats, _) = ctx.pose(&sit_clip, num(sit, "t")?, None)?;
        let near = ctx.near(&basis, num(relax, "near")?, num(relax, "far")?);
        let posed = deform(&arms, &mats, &shape(&delta[k_sit]));
        let lin = linear(&arms, &mats);
        let mut q = posed.clone();
        taubin(
            &mut q,
            &near,
            &arms.edges,
            crate::fit::size(num(relax, "rounds")?, "rounds")?,
            [num(relax, "grow")?, num(relax, "shrink")?],
        );
        let inv = unskin(&lin);
        for i in 0..q.len() {
            delta[k_sit][i] += inv[i] * (q[i] - posed[i]);
        }
        let moved = near.iter().filter(|&&n| n > 1e-3).count();
        log.push(format!("SIT_RELAX {moved} vertices"));
    }

    // ---- raised arms: smooth the skin in the raised pose, then fill the junction with the body
    let raise = &spec["raise"];
    let raise_clip = clip_of(rig, ik, recipes, text(raise, "clip")?, log)?;
    let only = bones_of(rig, &raise["only"])?;
    let (raise_mats, raise_posed) = ctx.pose(&raise_clip, num(raise, "t")?, Some(&only))?;
    let tnames: Vec<&str> = raise["targets"]
        .as_array()
        .ok_or("mesh edits: raise.targets")?
        .iter()
        .map(|t| t.as_str().ok_or("mesh edits: raise.targets needs names"))
        .collect::<Result<_, _>>()?;
    if tnames.len() != 2 {
        return Err("mesh edits: raise.targets are the image-left and image-right targets".into());
    }
    let (k_l, k_r) = (target(tnames[0])?, target(tnames[1])?);
    let left = ctx.left(&basis);
    let lin = linear(&arms, &raise_mats);
    let inv = unskin(&lin);
    {
        let rr = &consts["RAISE_RELAX"];
        let near = ctx.near(&basis, num(rr, "near")?, num(rr, "far")?);
        let posed = deform(&arms, &raise_mats, &basis);
        let mut q = posed.clone();
        taubin(
            &mut q,
            &near,
            &arms.edges,
            crate::fit::size(num(rr, "rounds")?, "rounds")?,
            [num(rr, "grow")?, num(rr, "shrink")?],
        );
        for i in 0..q.len() {
            let mv = inv[i] * (q[i] - posed[i]);
            delta[if left[i] { k_l } else { k_r }][i] += mv;
        }
        log.push(format!(
            "RAISE_RELAX {} vertices",
            near.iter().filter(|&&n| n > 1e-3).count()
        ));
    }
    let want_normals = fill(
        &ctx,
        &arms,
        &basis,
        &mut delta,
        (k_l, k_r),
        &left,
        &inv,
        (&raise_mats, &raise_posed),
        spec,
        data,
        rig,
        log,
    )?;

    // ---- write the targets: positions and the normals the exporter would have written
    let polys = &arms.polys;
    let basis_n = vertex_normals(&basis, polys);
    for k in [k_sit, k_l, k_r] {
        let t = &prim.targets[k];
        write3(
            g,
            t.1,
            &map.iter().map(|&b| delta[k][b]).collect::<Vec<_>>(),
        )?;
        let ns = vertex_normals(&shape(&delta[k]), polys);
        let dn: Vec<DVec3> = ns.iter().zip(&basis_n).map(|(s, b)| *s - *b).collect();
        let mut dn_gl: Vec<DVec3> = map.iter().map(|&b| DVec3::from(to_gl(dn[b]))).collect();
        if k != k_sit {
            // raise_normals: lean the raised arm's normals to the body's near the junction
            let side = if k == k_l { 0 } else { 1 };
            let want = &want_normals[side];
            let base_n = read3(g, prim.nor)?;
            if base_n.len() != map.len() {
                return Err(format!(
                    "the base NORMAL accessor has {} vectors, POSITION has {}",
                    base_n.len(),
                    map.len()
                ));
            }
            let base_gl: Vec<DVec3> = base_n.iter().map(|&v| DVec3::from(to_gl(v))).collect();
            let mut matched = 0;
            for i in 0..base_gl.len() {
                let Some(&(w_n, w)) = want.get(&map[i]) else {
                    continue;
                };
                matched += 1;
                let mut n = base_gl[i] + dn_gl[i];
                n = n.normalize() * (1.0 - w) + DVec3::from(to_gl(w_n)) * w;
                dn_gl[i] = n.normalize() - base_gl[i];
            }
            if matched < want.len() {
                return Err(format!(
                    "raise_normals: {} matched {matched} of {}",
                    t.0,
                    want.len()
                ));
            }
            log.push(format!("RAISE_NORMAL written {} {matched}", t.0));
        }
        let flat: Vec<f64> = dn_gl.iter().flat_map(|v| v.to_array()).collect();
        g.write_f32(t.2, &flat)?;
    }
    Ok(())
}

/// Per arms vertex (Blender's index): the normal it should lean to (Blender axes) and the blend weight.
type Want = HashMap<usize, (DVec3, f64)>;

/// fill_raised_shoulders: a small fillet where each raised arm meets the body. Adds to the raise targets' deltas and returns,
/// per side, the normals the arm should lean to (rest coordinates, normal in Blender axes, blend weight).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the reference function it ports"
)]
fn fill(
    ctx: &Ctx,
    arms: &BMesh,
    basis: &[DVec3],
    delta: &mut [Vec<DVec3>],
    ks: (usize, usize),
    left: &[bool],
    inv: &[DMat3],
    (mats, posed_bones): (&[DMat4], &[DMat4]),
    spec: &Value,
    data: &Value,
    rig: &Rig,
    log: &mut Vec<String>,
) -> R<[Want; 2]> {
    let consts = &data["consts"];
    let (cf, cn) = (&consts["RAISE_FILL"], &consts["RAISE_NORMAL"]);
    let inset = num(consts, "LUMP_INSET")?;
    let body = load_mesh(rig, &data["body"])?;
    // the arms with both raise targets on, and the body, skinned in the raised pose, in design units
    let on: Vec<DVec3> = (0..basis.len())
        .map(|i| basis[i] + delta[ks.0][i] + delta[ks.1][i])
        .collect();
    let posed = deform(arms, mats, &on);
    let body_posed: Vec<DVec3> = deform(&body, mats, &body.co)
        .into_iter()
        .map(|p| ctx.design(p))
        .collect();
    let body_normals = vertex_normals(&deform(&body, mats, &body.co), &body.polys);
    let (mut tris, mut owner) = (Vec::new(), Vec::new());
    for (pi, f) in body.polys.iter().enumerate() {
        // Blender's BVHTree.FromPolygons splits a quad along its 1-3 diagonal (found by matching its distances to 1e-7)
        let ts: Vec<[usize; 3]> = if f.len() == 4 {
            vec![[f[0], f[1], f[3]], [f[1], f[2], f[3]]]
        } else {
            crate::mesh::triangulate(&body_posed, f)
        };
        for t in ts {
            tris.push([t[0] as u32, t[1] as u32, t[2] as u32]);
            owner.push(pi);
        }
    }
    if tris.is_empty() {
        return Err("mesh edits: the body has no faces".into());
    }
    let v32: Vec<Vec3> = body_posed.iter().map(|p| p.as_vec3()).collect();
    // checked in f32, where the BVH works: a huge f64 coordinate overflows there
    if v32.iter().any(|p| !p.is_finite()) || posed.iter().any(|p| !p.as_vec3().is_finite()) {
        return Err("mesh edits: a posed vertex is not finite".into());
    }
    let bvh = Bvh::new(&v32, &tris);
    // (signed distance to the body's surface (+ outside), nearest hit, its triangle)
    let probe = |x: DVec3| -> (f64, Vec3, usize) {
        let p = x.as_vec3();
        // None only when a squared distance overflows f32 (coordinates beyond ~1e19); the closure has no Result in reach
        let Some(n) = bvh.nearest(p, f32::INFINITY) else {
            crate::bad_input(
                "mesh edits: body coordinates are too large to measure the distance to the body surface"
                    .into(),
            )
        };
        let [a, b, c] = bvh.tri_pts(n.tri);
        let out = (p - n.point).dot(tri_normal(a, b, c)) > 0.0;
        (
            if out {
                f64::from(n.dist)
            } else {
                -f64::from(n.dist)
            },
            n.point,
            n.tri,
        )
    };
    let signed = |x: DVec3| probe(x).0;
    let mean = body_posed.iter().fold(DVec3::ZERO, |a, p| a + *p) / body_posed.len() as f64;
    let (zmin, zmax) = body_posed
        .iter()
        .fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p.z), a.1.max(p.z)));
    let inside = DVec3::new(0.0, mean.y, mean.z);
    let outside = inside + DVec3::new(0.0, 0.0, (zmax - zmin) * 2.0);
    let flip = if signed(inside) > 0.0 { -1.0 } else { 1.0 };
    if !(flip * signed(outside) > 0.0 && 0.0 > flip * signed(inside)) {
        return Err("fill_raised_shoulders: body inside/outside sign unclear".into());
    }
    let p: Vec<DVec3> = posed.iter().map(|&x| ctx.design(x)).collect();
    let mut q = p.clone();
    let mut weight = vec![0.0f64; p.len()];
    let k = num(cf, "blend")?;
    let arm = &spec["raise"]["arm"];
    let mut sides = Vec::new();
    for (side, mine_of_left) in [("l", true), ("r", false)] {
        let mine: Vec<bool> = left.iter().map(|&l| l == mine_of_left).collect();
        let head = |bone: &Value| -> R<DVec3> {
            let b = rig.bone(bone.as_str().ok_or("raise.arm bones")?)?;
            Ok(ctx.design(posed_bones[b].w_axis.truncate()))
        };
        let (joint, elbow) = (head(&arm[side][0])?, head(&arm[side][1])?);
        let axis = (elbow - joint).normalize();
        let s: Vec<f64> = p.iter().map(|&x| (x - joint).dot(axis)).collect();
        let mut radii: Vec<f64> = (0..p.len())
            .filter(|&i| mine[i] && s[i] > 0.05 && s[i] < 0.13)
            .map(|i| ((p[i] - joint) - axis * s[i]).length())
            .collect();
        radii.sort_by(f64::total_cmp);
        let radius = match radii.len() {
            0 => return Err("fill_raised_shoulders: no arm vertices to fit the tube".into()),
            n if n % 2 == 1 => radii[n / 2],
            n => (radii[n / 2 - 1] + radii[n / 2]) / 2.0,
        };
        let length = (elbow - joint).length();
        let tube = |x: DVec3| {
            let t = ((x - joint).dot(axis)).clamp(-0.2, length);
            (x - joint - axis * t).length() - radius
        };
        let field = |x: DVec3| smin(flip * signed(x) + inset, tube(x), k);
        let reach = num(cf, "reach")?;
        let deep = num_or(cf, "deep", 0.03)?;
        let idx: Vec<usize> = (0..p.len())
            .filter(|&i| mine[i] && (p[i] - joint).length() < reach)
            .filter(|&i| flip * signed(p[i]) > -deep)
            .collect();
        let mut gmax = 0.0f64;
        let mut moved = 0;
        for &i in &idx {
            let x = p[i];
            let gain = (k - (flip * signed(x) + inset - tube(x)).abs())
                .max(0.0)
                .powi(2)
                / (4.0 * k);
            let mut g = DVec3::ZERO;
            for (c, e) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
                g[c] = (field(x + e * 1e-3) - field(x - e * 1e-3)) / 2e-3;
            }
            q[i] = x + g / g.length().max(1e-9) * gain;
            weight[i] = (gain / (k / 16.0)).min(1.0);
            gmax = gmax.max(gain);
            moved += usize::from(gain > 1e-5);
        }
        let band = num(cf, "band")?;
        for &i in &idx {
            if (flip * signed(q[i])).abs() < band {
                let w = 1.0 - smoothstep((p[i] - joint).length(), 0.12, 0.22);
                weight[i] = weight[i].max(w);
            }
        }
        log.push(format!(
            "RAISE_FILL {side} radius {radius:.4} moved {moved} at most {gmax:.4}"
        ));
        sides.push((joint, mine));
    }
    // even out one ring beyond the moved skin too, then Taubin so it does not shrink
    let mut near = weight.clone();
    for _ in 0..2 {
        let em = edge_mean_scalar(&near, &arms.edges);
        for i in 0..near.len() {
            near[i] = near[i].max(em[i]);
        }
    }
    taubin(
        &mut q,
        &near,
        &arms.edges,
        crate::fit::size(num(cf, "smooth")?, "smooth")?,
        [0.5, -0.53],
    );
    let reach = num(cf, "reach")?;
    let nreach = num(cn, "reach")?;
    let mut wants: Vec<Want> = Vec::new();
    for (joint, mine) in &sides {
        let mut want = Want::new();
        for i in 0..p.len() {
            if !mine[i] || (q[i] - *joint).length() >= reach {
                continue;
            }
            // The nearest triangle. A point whose nearest point is on an edge or vertex shared by polygons is a tie that
            // Blender settles with the first triangle its BVH visits, which no simple rule reproduces (it is the only
            // source of the raised arms' normal differences): the lowest polygon index decides here.
            let p = q[i].as_vec3();
            let near: Vec<(usize, Vec3, f32)> = (0..tris.len())
                .map(|t| {
                    let [a, b, c] = bvh.tri_pts(t);
                    let h = crate::geom::closest_on_tri(p, a, b, c);
                    (t, h, (h - p).length())
                })
                .collect();
            let dmin = near.iter().map(|n| n.2).fold(f32::MAX, f32::min);
            let &(tri, hit, dist) = near
                .iter()
                .filter(|n| n.2 <= dmin + 1e-6)
                .min_by_key(|n| (owner[n.0], n.0))
                .expect("a triangle");
            let dist = f64::from(dist);
            let verts = &body.polys[owner[tri]];
            let nw: Vec<f64> = verts
                .iter()
                .map(|&v| 1.0 / ((body_posed[v] - hit.as_dvec3()).length() + 1e-6))
                .collect();
            let n = verts
                .iter()
                .zip(&nw)
                .fold(DVec3::ZERO, |a, (&v, &w)| a + body_normals[v] * w);
            let w_i = {
                let [a, b, c] = bvh.tri_pts(tri);
                let outside = if (q[i].as_vec3() - hit).dot(tri_normal(a, b, c)) as f64 * flip > 0.0
                {
                    dist.abs()
                } else {
                    0.0
                };
                1.0 - smoothstep(outside, 0.0, nreach)
            };
            let w = (inv[i] * (n / n.length())).normalize();
            if w_i > 1e-3 {
                want.insert(i, (w, w_i));
            }
        }
        log.push(format!(
            "RAISE_NORMAL {} vertices, full blend {}",
            want.len(),
            want.values().filter(|v| v.1 > 0.99).count()
        ));
        wants.push(want);
    }
    for i in 0..p.len() {
        let side = if left[i] { ks.0 } else { ks.1 };
        let mv = inv[i] * ((q[i] - p[i]) * ctx.scale);
        delta[side][i] += mv;
    }
    let (a, b) = (wants.remove(0), wants.remove(0));
    Ok([a, b])
}

fn edge_mean_scalar(v: &[f64], edges: &[[usize; 2]]) -> Vec<f64> {
    let as3: Vec<DVec3> = v.iter().map(|&x| DVec3::new(x, 0.0, 0.0)).collect();
    edge_mean(&as3, edges).into_iter().map(|p| p.x).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taubin_smooths_a_spike_without_shrinking_the_line() {
        // five points on a line with the middle one pushed out: smoothing flattens it, and the ends' mean stays
        let edges = [[0, 1], [1, 2], [2, 3], [3, 4]];
        let mut q: Vec<DVec3> = (0..5)
            .map(|i| DVec3::new(i as f64, if i == 2 { 1.0 } else { 0.0 }, 0.0))
            .collect();
        let near = vec![1.0; 5];
        taubin(&mut q, &near, &edges, 20, [0.5, -0.53]);
        assert!(q[2].y < 0.5, "the spike came down: {}", q[2].y);
        let mean_x: f64 = q.iter().map(|p| p.x).sum::<f64>() / 5.0;
        assert!((mean_x - 2.0).abs() < 0.2);
        // a vertex with weight 0 does not move
        let mut r = vec![DVec3::X, DVec3::Y, DVec3::Z];
        taubin(&mut r, &[0.0; 3], &[[0, 1], [1, 2]], 5, [0.5, -0.53]);
        assert_eq!(r, vec![DVec3::X, DVec3::Y, DVec3::Z]);
    }

    #[test]
    fn deform_is_the_weighted_sum_over_the_total_weight() {
        let m = BMesh {
            co: vec![DVec3::ZERO],
            polys: vec![],
            edges: vec![],
            weights: vec![vec![(0, 0.5), (1, 0.25)]],
        };
        let mats = [
            DMat4::from_translation(DVec3::X),
            DMat4::from_translation(DVec3::Z),
        ];
        // (0.5 * (1, 0, 0) + 0.25 * (0, 0, 1)) / 0.75
        let p = deform(&m, &mats, &m.co)[0];
        assert!((p - DVec3::new(2.0 / 3.0, 0.0, 1.0 / 3.0)).length() < 1e-12);
        // the skinning matrix is the plain (unnormalised) sum
        let l = linear(&m, &mats)[0];
        assert!((l - DMat3::IDENTITY * 0.75)
            .to_cols_array()
            .iter()
            .all(|x| x.abs() < 1e-12));
    }

    #[test]
    fn blender_and_gltf_axes_round_trip() {
        let v = DVec3::new(1.0, 2.0, 3.0);
        assert_eq!(to_bl(to_gl(v)), v);
        assert_eq!(to_gl(v), [1.0, 3.0, -2.0]);
    }
}
