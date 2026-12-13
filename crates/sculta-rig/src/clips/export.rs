//! Baked clips into a GLB, with the animation semantics of Blender's glTF exporter (NLA tracks, force sampling, frame step 1,
//! optimized size): one animation per clip; a channel that never changes is two keys (first and last frame; STEP for
//! translation, rotation and scale, LINEAR for weights), any other is sampled at every frame with LINEAR; bone Euler XYZ
//! turns into a quaternion composed with the rest rotation, quaternions kept on one hemisphere from key to key.
use super::bake::Baked;
use super::rig::{euler_xyz, Rig};
use crate::glb::Glb;
use glam::{DQuat, DVec3};
use serde_json::{json, Value};
use std::collections::HashMap;

/// Rest-pose local transform of a node as the static GLB stores it.
#[derive(Clone, Copy)]
pub struct Rest {
    pub t: DVec3,
    pub q: DQuat,
    pub s: DVec3,
}

/// `n[k]` as `len` numbers: `d` when absent, an error when present but not that.
fn nums<const L: usize>(n: &Value, k: &str, d: [f64; L]) -> Result<[f64; L], String> {
    if n.get(k).is_none() {
        return Ok(d);
    }
    let bad = || {
        format!(
            "node '{}': {k} needs {L} numbers",
            n["name"].as_str().unwrap_or("?")
        )
    };
    let a = n[k].as_array().filter(|a| a.len() == L).ok_or_else(bad)?;
    let mut out = d;
    for (o, x) in out.iter_mut().zip(a) {
        *o = x.as_f64().ok_or_else(bad)?;
    }
    Ok(out)
}

pub fn node_rest(n: &Value) -> Result<Rest, String> {
    if n.get("matrix").is_some() {
        return Err(format!(
            "node '{}' has a matrix: only translation, rotation and scale are read",
            n["name"].as_str().unwrap_or("?")
        ));
    }
    let [x, y, z, w] = nums(n, "rotation", [0.0, 0.0, 0.0, 1.0])?;
    Ok(Rest {
        t: DVec3::from(nums(n, "translation", [0.0; 3])?),
        q: DQuat::from_xyzw(x, y, z, w).normalize(),
        s: DVec3::from(nums(n, "scale", [1.0; 3])?),
    })
}

/// Appends accessors to a GLB's binary chunk, sharing identical data.
pub struct Writer<'a> {
    pub glb: &'a mut Glb,
    dedup: HashMap<(Vec<u8>, &'static str), usize>,
}

impl<'a> Writer<'a> {
    pub fn new(glb: &'a mut Glb) -> Result<Self, String> {
        for key in ["bufferViews", "accessors"] {
            if !glb.json[key].is_array() {
                glb.json[key] = json!([]);
            }
        }
        // accessor() keeps buffers[0].byteLength in step: buffer 0 must be an object
        match glb.json["buffers"].as_array() {
            Some(b) if !b.is_empty() => {
                if !b[0].is_object() {
                    return Err("buffers[0] is not an object".into());
                }
            }
            _ => glb.json["buffers"] = json!([{"byteLength": glb.bin.len()}]),
        }
        Ok(Writer {
            glb,
            dedup: HashMap::new(),
        })
    }

    fn accessor(&mut self, data: &[f32], ty: &'static str, comps: usize, minmax: bool) -> usize {
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        if let Some(&i) = self.dedup.get(&(bytes.clone(), ty)) {
            return i;
        }
        while self.glb.bin.len() % 4 != 0 {
            self.glb.bin.push(0);
        }
        let offset = self.glb.bin.len();
        self.glb.bin.extend_from_slice(&bytes);
        let j = &mut self.glb.json;
        // glb.rs bounds every bufferView by buffers[0].byteLength: keep it in step (to_bytes writes it again)
        if let Some(buf) = j["buffers"].get_mut(0) {
            buf["byteLength"] = json!(self.glb.bin.len());
        }
        let views = j["bufferViews"].as_array_mut().expect("made in new()");
        views.push(json!({"buffer":0,"byteOffset":offset,"byteLength":bytes.len()}));
        let view = views.len() - 1;
        let count = data.len() / comps;
        let mut acc = json!({"bufferView":view,"componentType":5126,"count":count,"type":ty});
        if minmax {
            let (mut lo, mut hi) = (vec![f32::MAX; comps], vec![f32::MIN; comps]);
            for r in data.chunks(comps) {
                for c in 0..comps {
                    lo[c] = lo[c].min(r[c]);
                    hi[c] = hi[c].max(r[c]);
                }
            }
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        let accs = j["accessors"].as_array_mut().expect("made in new()");
        accs.push(acc);
        let i = accs.len() - 1;
        self.dedup.insert((bytes, ty), i);
        i
    }
}

/// Is every row of the channel bit-equal (as f32) to the first?
fn is_static(rows: &[Vec<f32>]) -> bool {
    rows.iter().all(|r| r == &rows[0])
}

struct Channel {
    node: usize,
    path: &'static str,
    rows: Vec<Vec<f32>>,
}

/// Add `baked` as one animation. `bone_nodes[i]` is the node of rig bone i, `rest[i]` its rest transform;
/// `weights` lists (mesh node, per-sample weights rows in the mesh's target order).
pub fn add_animation(
    w: &mut Writer,
    rig: &Rig,
    baked: &Baked,
    bone_nodes: &[usize],
    rest: &[Rest],
    weights: &[(usize, Vec<Vec<f32>>)],
) -> Result<(), String> {
    let n = baked.frames;
    let mut chans: Vec<Channel> = Vec::new();
    for (b, bp) in baked.bones.iter().enumerate() {
        let r = rest[b];
        let (mut tr, mut ro, mut sc) = (Vec::new(), Vec::new(), Vec::new());
        let mut prev: Option<DQuat> = None;
        for i in 0..n {
            let t = r.t + r.q * (r.s * DVec3::from(bp.loc[i]));
            let mut q = r.q * euler_xyz(bp.rot[i]);
            if let Some(p) = prev {
                if p.dot(q) < 0.0 {
                    q = -q;
                }
            }
            prev = Some(q);
            let s = r.s * DVec3::from(bp.scale[i]);
            tr.push(vec![t.x as f32, t.y as f32, t.z as f32]);
            ro.push(vec![q.x as f32, q.y as f32, q.z as f32, q.w as f32]);
            sc.push(vec![s.x as f32, s.y as f32, s.z as f32]);
        }
        let node = bone_nodes[b];
        chans.push(Channel {
            node,
            path: "translation",
            rows: tr,
        });
        chans.push(Channel {
            node,
            path: "rotation",
            rows: ro,
        });
        chans.push(Channel {
            node,
            path: "scale",
            rows: sc,
        });
    }
    for (node, rows) in weights {
        chans.push(Channel {
            node: *node,
            path: "weights",
            rows: rows.clone(),
        });
    }
    let times: Vec<f32> = baked.times.iter().map(|&t| t as f32).collect();
    let last = *times.last().ok_or("clip without frames")?;
    let t_full = w.accessor(&times, "SCALAR", 1, true);
    // a one-frame clip has one key, not two at the same time
    let one = times.len() == 1;
    let t_static = if one {
        t_full
    } else {
        w.accessor(&[times[0], last], "SCALAR", 1, true)
    };
    let (mut samplers, mut channels) = (Vec::new(), Vec::new());
    for c in chans {
        let comps = c.rows[0].len();
        if comps == 0 {
            return Err(format!("a {} channel without values", c.path));
        }
        let ty = match comps {
            _ if c.path == "weights" => "SCALAR",
            3 => "VEC3",
            4 => "VEC4",
            k => return Err(format!("channel of {k} components")),
        };
        let (input, rows, interp) = if is_static(&c.rows) {
            let r = c.rows[0].clone();
            let rows = if one { r } else { [r.clone(), r].concat() };
            (
                t_static,
                rows,
                if c.path == "weights" {
                    "LINEAR"
                } else {
                    "STEP"
                },
            )
        } else {
            (t_full, c.rows.concat(), "LINEAR")
        };
        let out = w.accessor(&rows, ty, if ty == "SCALAR" { 1 } else { comps }, false);
        samplers.push(json!({"input":input,"interpolation":interp,"output":out}));
        channels.push(json!({"sampler":samplers.len()-1,"target":{"node":c.node,"path":c.path}}));
    }
    let _ = rig;
    let anims = w.glb.json["animations"].as_array_mut();
    let entry = json!({"name":baked.name,"samplers":samplers,"channels":channels});
    match anims {
        Some(a) => a.push(entry),
        None => w.glb.json["animations"] = json!([entry]),
    }
    Ok(())
}

/// GLB bytes: JSON chunk padded with spaces, BIN chunk with zeros.
pub fn to_bytes(glb: &Glb) -> Vec<u8> {
    let mut json = glb.json.clone();
    json["buffers"] = json!([{"byteLength": glb.bin.len().div_ceil(4) * 4}]);
    let mut text = serde_json::to_vec(&json).expect("json");
    while text.len() % 4 != 0 {
        text.push(b' ');
    }
    let mut bin = glb.bin.clone();
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let total = 12 + 8 + text.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&text);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    out
}
