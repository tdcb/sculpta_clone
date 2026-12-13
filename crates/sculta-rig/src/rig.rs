//! Node hierarchy, animation clips and posed meshes of a GLB: samples every channel (LINEAR, STEP, CUBICSPLINE,
//! quaternion slerp, morph weights) at a time, poses the nodes, then morphs and skins the meshes.
use crate::glb::{base_name, Glb};
use glam::{Mat4, Quat, Vec3};
use serde_json::Value;
use std::collections::HashMap;

type R<T> = Result<T, String>;

fn u(v: &Value, k: &str) -> Option<usize> {
    v.get(k).and_then(crate::glb::idx)
}

fn nums(v: &Value, k: &str) -> Option<Vec<f32>> {
    v.get(k)?
        .as_array()?
        .iter()
        .map(|x| x.as_f64().map(|f| f as f32))
        .collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Path {
    T,
    R,
    S,
    W,
}

#[derive(Clone, Copy, PartialEq)]
enum Interp {
    Linear,
    Step,
    Cubic,
}

struct Channel {
    node: usize,
    path: Path,
    interp: Interp,
    times: Vec<f64>,
    values: Vec<f32>,
    ncomp: usize, // components of one key (3, 4, or the morph target count)
}

pub struct Clip {
    pub name: String,
    pub t0: f64,
    pub t1: f64,
    channels: Vec<Channel>,
}

impl Clip {
    pub fn channels(&self) -> usize {
        self.channels.len()
    }
}

#[derive(Clone, Copy)]
struct Trs {
    t: Vec3,
    r: Quat,
    s: Vec3,
}

pub struct Node {
    pub name: String,
    pub parent: Option<usize>,
    rest_mat: Mat4,
    rest: Trs,
    mesh: Option<usize>,
}

struct Skin {
    joints: Vec<usize>,
    ibm: Vec<Mat4>,
}

/// Posed node world matrices, skin matrices and morph weights.
pub struct Pose {
    pub world: Vec<Mat4>,
    /// Per node: the morph weights (empty when the node has no morph target).
    pub weights: Vec<Vec<f32>>,
    /// Per node: the clip animates its morph weights.
    pub animated: Vec<bool>,
    skin: Vec<Vec<Mat4>>,
}

pub struct MeshData {
    pub node: usize,
    pub name: String,
    pos: Vec<Vec3>,
    joints: Vec<[u16; 4]>,
    wts: Vec<[f32; 4]>,
    skin: Option<usize>,
    pub tris: Vec<[u32; 3]>,
    targets: Vec<Vec<Vec3>>,
    pub target_names: Vec<String>,
    default_w: Vec<f32>,
}

pub struct Rig {
    pub nodes: Vec<Node>,
    order: Vec<usize>,
    skins: Vec<Skin>,
    pub clips: Vec<Clip>,
    pub meshes: Vec<MeshData>,
    by_base: HashMap<String, usize>,
}

impl Rig {
    pub fn new(g: &Glb) -> R<Rig> {
        let jn = g.json["nodes"].as_array().ok_or("no nodes")?;
        let mut nodes: Vec<Node> = jn
            .iter()
            .map(|n| {
                let (s, r, t) = match nums(n, "matrix").filter(|m| m.len() == 16) {
                    Some(m) => Mat4::from_cols_array(&m.try_into().expect("filtered to 16"))
                        .to_scale_rotation_translation(),
                    None => (
                        nums(n, "scale")
                            .filter(|v| v.len() == 3)
                            .map_or(Vec3::ONE, |v| Vec3::new(v[0], v[1], v[2])),
                        nums(n, "rotation")
                            .filter(|v| v.len() == 4)
                            .map_or(Quat::IDENTITY, |v| {
                                Quat::from_xyzw(v[0], v[1], v[2], v[3]).normalize()
                            }),
                        nums(n, "translation")
                            .filter(|v| v.len() == 3)
                            .map_or(Vec3::ZERO, |v| Vec3::new(v[0], v[1], v[2])),
                    ),
                };
                let rest = Trs { t, r, s };
                let rest_mat = match nums(n, "matrix").filter(|m| m.len() == 16) {
                    Some(m) => Mat4::from_cols_array(&m.try_into().expect("filtered to 16")),
                    None => Mat4::from_scale_rotation_translation(s, r, t),
                };
                Node {
                    name: n["name"].as_str().unwrap_or("").to_string(),
                    parent: None,
                    rest_mat,
                    rest,
                    mesh: None,
                }
            })
            .collect();
        for (i, n) in jn.iter().enumerate() {
            for c in n["children"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_u64)
            {
                nodes
                    .get_mut(c as usize)
                    .ok_or("child index out of range")?
                    .parent = Some(i);
            }
        }
        // parents before children
        let mut order = Vec::with_capacity(nodes.len());
        let mut done = vec![false; nodes.len()];
        for i in 0..nodes.len() {
            let mut chain = vec![i];
            while let Some(p) = nodes[*chain.last().expect("starts with i")]
                .parent
                .filter(|&p| !done[p])
            {
                if chain.len() > nodes.len() {
                    return Err("node hierarchy cycle".into());
                }
                chain.push(p);
            }
            for &k in chain.iter().rev() {
                if !done[k] {
                    done[k] = true;
                    order.push(k);
                }
            }
        }
        let mut skins = Vec::new();
        for s in g.json["skins"].as_array().into_iter().flatten() {
            let joints = crate::glb::skin_joints(s, nodes.len())?;
            let ibm = crate::glb::skin_ibm(g, s, joints.len())?;
            skins.push(Skin { joints, ibm });
        }
        let mut rig = Rig {
            nodes,
            order,
            skins,
            clips: Vec::new(),
            meshes: Vec::new(),
            by_base: HashMap::new(),
        };
        rig.load_meshes(g, jn)?;
        rig.load_clips(g)?;
        Ok(rig)
    }

    fn load_meshes(&mut self, g: &Glb, jn: &[Value]) -> R<()> {
        for (ni, n) in jn.iter().enumerate() {
            let Some(mi) = u(n, "mesh") else { continue };
            let mesh = g.arr("meshes", mi)?;
            let mut md = MeshData {
                node: ni,
                name: self.nodes[ni].name.clone(),
                pos: Vec::new(),
                joints: Vec::new(),
                wts: Vec::new(),
                skin: u(n, "skin"),
                tris: Vec::new(),
                targets: Vec::new(),
                target_names: mesh
                    .pointer("/extras/targetNames")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .map(|x| x.as_str().unwrap_or("").to_string())
                            .collect()
                    })
                    .unwrap_or_default(),
                default_w: nums(n, "weights")
                    .or_else(|| nums(mesh, "weights"))
                    .unwrap_or_default(),
            };
            if md.skin.is_some_and(|s| s >= self.skins.len()) {
                return Err(format!("mesh {}: skin index out of range", md.name));
            }
            for prim in mesh["primitives"]
                .as_array()
                .ok_or("mesh without primitives")?
            {
                if u(prim, "mode").unwrap_or(4) != 4 {
                    return Err(format!(
                        "mesh {}: only triangle lists are supported",
                        md.name
                    ));
                }
                if prim
                    .pointer("/extensions/KHR_draco_mesh_compression")
                    .is_some()
                {
                    return Err("unsupported extension KHR_draco_mesh_compression".into());
                }
                let at = |k: &str| u(&prim["attributes"], k);
                let base = md.pos.len();
                let pos = g.vec3s(at("POSITION").ok_or("primitive without POSITION")?)?;
                let n = pos.len();
                md.pos.extend(pos);
                let idx = g
                    .indices(prim, n)
                    .map_err(|e| format!("mesh {}: {e}", md.name))?;
                md.tris.extend(
                    idx.chunks_exact(3)
                        .map(|t| [t[0] + base as u32, t[1] + base as u32, t[2] + base as u32]),
                );
                if md.skin.is_some() {
                    match (at("JOINTS_0"), at("WEIGHTS_0")) {
                        (Some(j), Some(w)) => {
                            let (j, w) = g
                                .skin_attrs(j, w, n)
                                .map_err(|e| format!("mesh {}: {e}", md.name))?;
                            let nj = md.skin.map_or(0, |s| self.skins[s].joints.len());
                            if (0..n * 4).any(|k| w[k] > 0.0 && j[k] as usize >= nj) {
                                return Err(format!(
                                    "mesh {}: a weighted joint lane is not one of the skin's {nj} joints",
                                    md.name
                                ));
                            }
                            for v in 0..n {
                                md.joints.push(std::array::from_fn(|k| j[v * 4 + k] as u16));
                                md.wts.push(std::array::from_fn(|k| w[v * 4 + k] as f32));
                            }
                        }
                        _ => {
                            md.joints.extend(std::iter::repeat_n([0; 4], n));
                            md.wts.extend(std::iter::repeat_n([0.0; 4], n));
                        }
                    }
                }
                for (k, t) in prim["targets"].as_array().into_iter().flatten().enumerate() {
                    while md.targets.len() <= k {
                        md.targets.push(vec![Vec3::ZERO; base]);
                    }
                    if let Some(a) = u(t, "POSITION") {
                        md.targets[k].extend(g.vec3s(a)?);
                    }
                }
                let total = md.pos.len();
                for t in md.targets.iter_mut() {
                    t.resize(total, Vec3::ZERO);
                }
            }
            self.nodes[ni].mesh = Some(self.meshes.len());
            self.by_base
                .insert(base_name(&md.name).to_string(), self.meshes.len());
            self.meshes.push(md);
        }
        Ok(())
    }

    fn load_clips(&mut self, g: &Glb) -> R<()> {
        for (ai, a) in g.json["animations"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            let samplers = a["samplers"]
                .as_array()
                .ok_or("animation without samplers")?;
            let mut clip = Clip {
                name: a["name"]
                    .as_str()
                    .map_or_else(|| format!("animation_{ai}"), String::from),
                t0: f64::MAX,
                t1: f64::MIN,
                channels: Vec::new(),
            };
            for ch in a["channels"].as_array().into_iter().flatten() {
                // no node (KHR_animation_pointer) is not ours; a node that is not there is an error
                let Some(node) = crate::glb::opt_u(&ch["target"], "node")? else {
                    continue;
                };
                if node >= self.nodes.len() {
                    return Err(format!(
                        "animation {}: a channel targets node {node} of {}",
                        clip.name,
                        self.nodes.len()
                    ));
                }
                let path = match ch["target"]["path"].as_str() {
                    Some("translation") => Path::T,
                    Some("rotation") => Path::R,
                    Some("scale") => Path::S,
                    Some("weights") => Path::W,
                    _ => continue,
                };
                let s = samplers
                    .get(u(ch, "sampler").ok_or("channel without sampler")?)
                    .ok_or("sampler out of range")?;
                let interp = match s["interpolation"].as_str().unwrap_or("LINEAR") {
                    "STEP" => Interp::Step,
                    "CUBICSPLINE" => Interp::Cubic,
                    _ => Interp::Linear,
                };
                let times = g.read(u(s, "input").ok_or("sampler without input")?)?.0;
                let (out, out_n) = g.read(u(s, "output").ok_or("sampler without output")?)?;
                let values: Vec<f32> = out.into_iter().map(|x| x as f32).collect();
                if times.is_empty() {
                    continue;
                }
                if !times.iter().all(|t| t.is_finite())
                    || times[0] < 0.0
                    || times.windows(2).any(|w| w[0] >= w[1])
                {
                    return Err(format!(
                        "animation {}: key times must be finite, not negative and strictly increasing",
                        clip.name
                    ));
                }
                let per_key = if interp == Interp::Cubic { 3 } else { 1 };
                let ncomp = match path {
                    Path::T | Path::S => 3,
                    Path::R => 4,
                    // one scalar per morph target of the node's mesh, per key
                    Path::W => self.nodes[node].mesh.map_or(0, |m| {
                        let m = &self.meshes[m];
                        if m.targets.is_empty() {
                            m.default_w.len()
                        } else {
                            m.targets.len()
                        }
                    }),
                };
                if ncomp == 0
                    || values.len() != times.len() * per_key * ncomp
                    || (path == Path::W && out_n != 1)
                {
                    return Err(format!(
                        "animation {}: channel output does not match its input",
                        clip.name
                    ));
                }
                clip.t0 = clip.t0.min(times[0]);
                clip.t1 = clip.t1.max(times[times.len() - 1]);
                clip.channels.push(Channel {
                    node,
                    path,
                    interp,
                    times,
                    values,
                    ncomp,
                });
            }
            if clip.channels.is_empty() {
                clip.t0 = 0.0;
                clip.t1 = 0.0;
            }
            self.clips.push(clip);
        }
        Ok(())
    }

    pub fn clip(&self, name: &str) -> R<usize> {
        self.clips
            .iter()
            .position(|c| c.name == name)
            .ok_or_else(|| format!("no clip '{name}'"))
    }

    /// Mesh by node name; a Blender-style `.001` suffix is ignored, the last of equal base names wins.
    pub fn mesh(&self, name: &str) -> R<usize> {
        self.by_base
            .get(base_name(name))
            .copied()
            .ok_or_else(|| format!("no mesh '{name}'"))
    }

    /// `pose`, with the morph weights of clip `morphs` at the same time instead of the clip's own (Blender's glTF
    /// importer leaves the first action on every shape key, so scripts that only switch the armature's action
    /// see the other clip's morphs).
    pub fn pose_morphs(&self, clip: Option<usize>, t: f64, morphs: Option<usize>) -> Pose {
        let mut p = self.pose(clip, t);
        if let Some(m) = morphs {
            let q = self.pose(Some(m), t);
            p.weights = q.weights;
            p.animated = q.animated;
        }
        p
    }

    /// Node transforms at time `t` of a clip (rest pose without one).
    pub fn pose(&self, clip: Option<usize>, t: f64) -> Pose {
        let mut trs: Vec<Trs> = self.nodes.iter().map(|n| n.rest).collect();
        let mut touched = vec![false; self.nodes.len()];
        let mut weights: Vec<Vec<f32>> = self
            .nodes
            .iter()
            .map(|n| {
                n.mesh
                    .map_or(Vec::new(), |m| self.meshes[m].default_w.clone())
            })
            .collect();
        let mut animated = vec![false; self.nodes.len()];
        if let Some(c) = clip.and_then(|c| self.clips.get(c)) {
            let mut buf = [0.0f32; 4];
            for ch in &c.channels {
                match ch.path {
                    Path::W => {
                        let mut w = vec![0.0; ch.ncomp];
                        ch.sample(t, &mut w);
                        weights[ch.node] = w;
                        animated[ch.node] = true;
                    }
                    p => {
                        ch.sample(t, &mut buf[..ch.ncomp]);
                        touched[ch.node] = true;
                        let tr = &mut trs[ch.node];
                        match p {
                            Path::T => tr.t = Vec3::new(buf[0], buf[1], buf[2]),
                            Path::S => tr.s = Vec3::new(buf[0], buf[1], buf[2]),
                            _ => tr.r = Quat::from_xyzw(buf[0], buf[1], buf[2], buf[3]).normalize(),
                        }
                    }
                }
            }
        }
        let mut world = vec![Mat4::IDENTITY; self.nodes.len()];
        for &i in &self.order {
            let local = if touched[i] {
                Mat4::from_scale_rotation_translation(trs[i].s, trs[i].r, trs[i].t)
            } else {
                self.nodes[i].rest_mat
            };
            world[i] = self.nodes[i].parent.map_or(local, |p| world[p] * local);
        }
        let skin = self
            .skins
            .iter()
            .map(|s| {
                s.joints
                    .iter()
                    .zip(&s.ibm)
                    .map(|(&j, ibm)| world.get(j).copied().unwrap_or(Mat4::IDENTITY) * *ibm)
                    .collect()
            })
            .collect();
        Pose {
            world,
            weights,
            animated,
            skin,
        }
    }

    /// Morph weights of a mesh: the pose's, with `over` (target name, weight) applied unless the clip animates the mesh.
    pub fn morph_weights(&self, mesh: usize, pose: &Pose, over: &[(&str, f32)]) -> Vec<f32> {
        let m = &self.meshes[mesh];
        let mut w = pose.weights[m.node].clone();
        w.resize(m.targets.len(), 0.0);
        if !pose.animated[m.node] {
            for (k, name) in m.target_names.iter().enumerate() {
                if let Some(&(_, v)) = over.iter().find(|(n, _)| n == name) {
                    if k < w.len() {
                        w[k] = v;
                    }
                }
            }
        }
        w
    }

    /// Weights with every target 0 except those named in `open` (1): the "show / bags / sweat" opened rest shape.
    pub fn open_weights(&self, mesh: usize, open: &[String]) -> Vec<f32> {
        let m = &self.meshes[mesh];
        (0..m.targets.len())
            .map(|k| f32::from(m.target_names.get(k).is_some_and(|n| open.contains(n))))
            .collect()
    }

    /// World-space vertices: morphed, then skinned (`skinned` false: the bind shape, as Blender's REST pose shows it).
    pub fn eval(&self, mesh: usize, pose: &Pose, w: &[f32], skinned: bool) -> Vec<Vec3> {
        let m = &self.meshes[mesh];
        let mut pos = m.pos.clone();
        for (t, &wk) in m.targets.iter().zip(w) {
            if wk != 0.0 {
                for (p, d) in pos.iter_mut().zip(t) {
                    *p += *d * wk;
                }
            }
        }
        match m.skin {
            Some(si) if skinned => {
                let mats = &pose.skin[si];
                for (v, p) in pos.iter_mut().enumerate() {
                    let (mut acc, mut sum) = (Mat4::ZERO, 0.0);
                    for k in 0..4 {
                        let wt = m.wts[v][k];
                        if wt > 0.0 {
                            if let Some(jm) = mats.get(m.joints[v][k] as usize) {
                                acc += *jm * wt;
                                sum += wt;
                            }
                        }
                    }
                    if sum > 0.0 {
                        *p = (acc * (1.0 / sum)).transform_point3(*p);
                    }
                }
            }
            Some(_) => {}
            None => {
                let wm = pose.world[m.node];
                pos.iter_mut().for_each(|p| *p = wm.transform_point3(*p));
            }
        }
        pos
    }

    /// The skin matrix (posed joint world x inverse bind) of the joint node named `node`, in the first skin that has it.
    pub fn skin_matrix(&self, pose: &Pose, node: &str) -> Option<Mat4> {
        let ni = self.nodes.iter().position(|n| n.name == node)?;
        self.skins.iter().enumerate().find_map(|(si, s)| {
            let k = s.joints.iter().position(|&j| j == ni)?;
            pose.skin.get(si)?.get(k).copied()
        })
    }

    /// Name of the joint that carries most of each vertex's weight (`?` for an unweighted vertex).
    pub fn dominant_joints(&self, mesh: usize) -> Vec<&str> {
        let m = &self.meshes[mesh];
        let Some(si) = m.skin else {
            return vec!["?"; m.pos.len()];
        };
        (0..m.pos.len())
            .map(|v| {
                let mut best: Option<usize> = None;
                for k in 0..4 {
                    if m.wts[v][k] > 0.0 && best.is_none_or(|b| m.wts[v][k] > m.wts[v][b]) {
                        best = Some(k);
                    }
                }
                best.and_then(|k| self.skins[si].joints.get(m.joints[v][k] as usize))
                    .map_or("?", |&j| self.nodes[j].name.as_str())
            })
            .collect()
    }
}

/// As `render_glb`, in the pose of clip `clip` at `t` seconds.
pub fn render_posed(
    g: &Glb,
    show: &[String],
    mask: Option<&str>,
    view: &crate::View,
    clip: &str,
    t: f64,
) -> R<crate::raster::Out> {
    let rig = Rig::new(g)?;
    let ci = rig.clip(clip)?;
    let c = &rig.clips[ci];
    if t < c.t0 - 1e-9 || t > c.t1 + 1e-9 {
        return Err(format!(
            "time {t} is outside clip '{clip}' ({:.3}..{:.3}s)",
            c.t0, c.t1
        ));
    }
    let pose = rig.pose(Some(ci), t);
    let classify = |n: &str| {
        if mask == Some(n) {
            Some(true)
        } else if show.iter().any(|s| s == n) {
            Some(false)
        } else {
            None
        }
    };
    let prims = crate::glb::load_posed(g, &classify, Some(&pose))?;
    if let Some(m) = mask {
        if !prims.iter().any(|p| p.mask) {
            return Err(format!("no mesh node named '{m}'"));
        }
    }
    Ok(crate::raster::render(
        &prims,
        &crate::camera(view),
        &crate::default_lights(),
        mask.is_some(),
    ))
}

impl MeshData {
    pub fn vertex_count(&self) -> usize {
        self.pos.len()
    }
}

impl Channel {
    fn sample(&self, t: f64, out: &mut [f32]) {
        let n = self.ncomp;
        let key = |k: usize| -> &[f32] {
            let per = if self.interp == Interp::Cubic {
                3 * n
            } else {
                n
            };
            let o = k * per + if self.interp == Interp::Cubic { n } else { 0 };
            &self.values[o..o + n]
        };
        let last = self.times.len() - 1;
        if t.is_nan() || t <= self.times[0] || last == 0 {
            out.copy_from_slice(key(0));
        } else if t >= self.times[last] {
            out.copy_from_slice(key(last));
        } else {
            let k = self.times.partition_point(|&x| x <= t) - 1;
            let td = self.times[k + 1] - self.times[k];
            let s = ((t - self.times[k]) / td) as f32;
            match self.interp {
                Interp::Step => out.copy_from_slice(key(k)),
                Interp::Linear if self.path == Path::R => {
                    let (a, b) = (key(k), key(k + 1));
                    let q = Quat::from_xyzw(a[0], a[1], a[2], a[3])
                        .normalize()
                        .slerp(Quat::from_xyzw(b[0], b[1], b[2], b[3]).normalize(), s);
                    out.copy_from_slice(&q.to_array());
                }
                Interp::Linear => {
                    let (a, b) = (key(k), key(k + 1));
                    for i in 0..n {
                        out[i] = a[i] + (b[i] - a[i]) * s;
                    }
                }
                Interp::Cubic => {
                    let (v0, v1) = (key(k), key(k + 1));
                    let per = 3 * n;
                    let out_tan = &self.values[k * per + 2 * n..k * per + 3 * n];
                    let in_tan = &self.values[(k + 1) * per..(k + 1) * per + n];
                    let (s2, s3, td) = (s * s, s * s * s, td as f32);
                    for i in 0..n {
                        out[i] = (2.0 * s3 - 3.0 * s2 + 1.0) * v0[i]
                            + td * (s3 - 2.0 * s2 + s) * out_tan[i]
                            + (-2.0 * s3 + 3.0 * s2) * v1[i]
                            + td * (s3 - s2) * in_tan[i];
                    }
                    if self.path == Path::R {
                        let q = Quat::from_xyzw(out[0], out[1], out[2], out[3]).normalize();
                        out.copy_from_slice(&q.to_array());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chan(
        path: Path,
        interp: Interp,
        times: Vec<f64>,
        values: Vec<f32>,
        ncomp: usize,
    ) -> Channel {
        Channel {
            node: 0,
            path,
            interp,
            times,
            values,
            ncomp,
        }
    }

    #[test]
    fn samples_linear_step_cubic_and_slerp() {
        let mut o = [0.0f32; 3];
        let lin = chan(
            Path::T,
            Interp::Linear,
            vec![0.0, 2.0],
            vec![0., 0., 0., 2., 4., 6.],
            3,
        );
        lin.sample(0.5, &mut o);
        assert_eq!(o, [0.5, 1.0, 1.5]);
        lin.sample(-1.0, &mut o);
        assert_eq!(o, [0.0; 3]);
        lin.sample(9.0, &mut o);
        assert_eq!(o, [2.0, 4.0, 6.0]);
        let step = chan(
            Path::T,
            Interp::Step,
            vec![0.0, 1.0],
            vec![1., 1., 1., 5., 5., 5.],
            3,
        );
        step.sample(0.99, &mut o);
        assert_eq!(o, [1.0; 3]);
        step.sample(1.0, &mut o);
        assert_eq!(o, [5.0; 3]);
        // zero tangents: smoothstep, 0.5 at the middle (key layout: in tangent, value, out tangent)
        let mut vals = vec![0.0; 9];
        vals.extend([0., 0., 0., 1., 1., 1., 0., 0., 0.]);
        let cub = chan(Path::T, Interp::Cubic, vec![0.0, 1.0], vals, 3);
        cub.sample(0.5, &mut o);
        assert!((o[0] - 0.5).abs() < 1e-6);
        // slerp: a quarter turn about Z at the half way point is an eighth of a turn
        let q = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let mut v = Quat::IDENTITY.to_array().to_vec();
        v.extend(q.to_array());
        let rot = chan(Path::R, Interp::Linear, vec![0.0, 1.0], v, 4);
        let mut r = [0.0f32; 4];
        rot.sample(0.5, &mut r);
        let ang = Quat::from_xyzw(r[0], r[1], r[2], r[3]).to_axis_angle().1;
        assert!((ang - std::f32::consts::FRAC_PI_4).abs() < 1e-5);
    }
}
