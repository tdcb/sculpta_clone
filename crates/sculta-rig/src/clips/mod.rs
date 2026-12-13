//! Clip baking: a rig (bones, secondary-motion constants) plus recipes (time expressions per bone channel and morph
//! target) baked at the frame rate into glTF animations on a static GLB, with a clips.json sidecar.
//!
//! The crate knows no character: bone and mesh names, constants and the choreography itself come in as JSON (see
//! `expr` for the expression language and `rig` for the rig file). `sculta-rig clips bake` is the command.
pub mod bake;
pub mod clip;
pub mod export;
pub mod expr;
pub mod held;
pub mod ik;
pub mod props;
pub mod rig;
pub mod sim;

use crate::glb::{self, Glb};
use bake::{round_to, Shoulders};
use clip::Clip;
use rig::Rig;
use serde_json::{json, Value};
use std::collections::HashMap;

pub struct Output {
    pub glb: Vec<u8>,
    pub clips_json: Value,
    pub log: Vec<String>,
}

/// A list of strings: empty when absent or null, an error when present but not all strings.
fn names(v: &Value, what: &str) -> Result<Vec<String>, String> {
    match v {
        Value::Null => Ok(vec![]),
        Value::Array(a) => a
            .iter()
            .map(|x| {
                x.as_str()
                    .map(String::from)
                    .ok_or_else(|| format!("recipes: {what} must hold only strings"))
            })
            .collect(),
        _ => Err(format!("recipes: {what} must be a list of strings")),
    }
}

/// The mesh of a mesh node (`node` is its index in `nodes`): its index must name a mesh of the GLB.
fn mesh_of<'a>(g: &'a Glb, nodes: &[Value], node: usize) -> Result<(usize, &'a Value), String> {
    let n = &nodes[node];
    glb::idx(&n["mesh"])
        .and_then(|i| Some((i, g.json["meshes"].get(i)?)))
        .ok_or_else(|| {
            format!(
                "node '{}' has no usable mesh index",
                n["name"].as_str().unwrap_or("?")
            )
        })
}

/// The silhouette of a clip's first frame, in glTF axes and model units: the highest point (`height`), the width and how far
/// it reaches towards the camera (`front`), over every skinned or plain mesh the recipe does not exclude.
/// `spec`: `{clip, exclude: [mesh names], exclude_prefix: [...], weights: "clip" | "default"}`.
fn sit_bounds(glb_bytes: &[u8], spec: &Value) -> Result<Value, String> {
    let g = glb::parse(glb_bytes)?;
    let rig = crate::rig::Rig::new(&g)?;
    let clip = rig.clip(spec["clip"].as_str().ok_or("sit_bounds.clip")?)?;
    let pose = rig.pose(Some(clip), 0.0);
    let rest = rig.pose(None, 0.0);
    let (exclude, prefixes) = (
        names(&spec["exclude"], "sit_bounds.exclude")?,
        names(&spec["exclude_prefix"], "sit_bounds.exclude_prefix")?,
    );
    let own = match spec["weights"].as_str() {
        None | Some("clip") => true,
        Some("default") => false,
        _ => return Err("recipes: sit_bounds.weights must be \"clip\" or \"default\"".into()),
    };
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for (i, m) in rig.meshes.iter().enumerate() {
        let base = glb::base_name(&m.name);
        if exclude.iter().any(|e| e == base)
            || prefixes.iter().any(|p| base.starts_with(p.as_str()))
        {
            continue;
        }
        let w = rig.morph_weights(i, if own { &pose } else { &rest }, &[]);
        for p in rig.eval(i, &pose, &w, true) {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    let r4 = |x: f32| round_to(f64::from(x), 4);
    Ok(json!({"height": r4(hi[1]), "width": r4(hi[0] - lo[0]), "front": r4(hi[2])}))
}

/// Bake the recipes' clips (all, or the named ones) into the static GLB.
pub fn bake_into(
    static_glb: &[u8],
    rig_json: Value,
    recipes: &Value,
    only: Option<&[String]>,
    model_name: &str,
    mesh_edit_data: Option<&Value>,
) -> Result<Output, String> {
    let rig = Rig::parse(rig_json)?;
    let mut g: Glb = glb::parse(static_glb)?;
    let mut log = Vec::new();
    // bone and mesh nodes by name
    let nodes = g.json["nodes"].as_array().ok_or("no nodes")?.clone();
    let mut bone_nodes = Vec::new();
    let mut rest = Vec::new();
    for b in &rig.bones {
        let ni = nodes
            .iter()
            .position(|n| n["name"].as_str() == Some(&b.name) && n.get("mesh").is_none())
            .ok_or_else(|| format!("no node for bone '{}' in the GLB", b.name))?;
        bone_nodes.push(ni);
        rest.push(export::node_rest(&nodes[ni])?);
    }
    struct Owner {
        node: usize,
        name: String,
        targets: Vec<String>,
        default: Vec<f64>,
        /// targets the clips never key: they keep the static GLB's weight
        hold: Vec<String>,
    }
    impl Owner {
        fn weight(&self, k: usize, found: Option<f64>) -> f64 {
            found.unwrap_or_else(|| {
                if self.hold.contains(&self.targets[k]) {
                    self.default.get(k).copied().unwrap_or(0.0)
                } else {
                    0.0
                }
            })
        }
    }
    let mut owners: Vec<Owner> = Vec::new();
    let no_owners = Vec::new();
    let owner_list = match &recipes["owners"] {
        Value::Null => &no_owners,
        Value::Array(a) => a,
        _ => return Err("recipes: owners must be a list".into()),
    };
    for ov in owner_list {
        let name = ov["mesh"]
            .as_str()
            .ok_or("recipes: owner without a mesh")?
            .to_string();
        let hold = names(&ov["hold"], "owners.hold")?;
        let node = nodes
            .iter()
            .position(|n| n["name"].as_str() == Some(&name) && n.get("mesh").is_some())
            .ok_or_else(|| format!("no mesh node '{name}' in the GLB"))?;
        let (_, mesh) = mesh_of(&g, &nodes, node)?;
        let targets = names(&mesh["extras"]["targetNames"], "mesh extras.targetNames")?;
        // the weights channel needs one weight per morph target
        let morphs = mesh["primitives"]
            .get(0)
            .map(|p| p["targets"].as_array().map_or(0, Vec::len));
        if targets.is_empty() || morphs.is_some_and(|m| m != targets.len()) {
            return Err(format!(
                "owner mesh '{name}': extras.targetNames has {} names, the mesh {} morph targets",
                targets.len(),
                morphs.map_or("needs".into(), |m| format!("has {m}"))
            ));
        }
        let default: Vec<f64> = match mesh["weights"].as_array() {
            Some(w) => w
                .iter()
                .map(|x| {
                    x.as_f64()
                        .ok_or_else(|| format!("mesh '{name}': a weight that is not a number"))
                })
                .collect::<Result<_, _>>()?,
            None => vec![0.0; targets.len()],
        };
        owners.push(Owner {
            node,
            name,
            targets,
            default,
            hold,
        });
    }
    owners.sort_by_key(|o| o.node);
    let shoulders = match recipes.get("shoulders") {
        Some(s) => Some(Shoulders::parse(&rig, s)?),
        None => None,
    };
    let ik = match recipes.get("ik") {
        Some(i) => Some(ik::Ik::parse(&rig, i)?),
        None => None,
    };
    let cup = match recipes.get("cup") {
        Some(c) => Some(props::Cup::parse(&rig, c)?),
        None => None,
    };
    let held = match recipes.get("prop_rig") {
        Some(c) => Some(held::Ctx::parse(&rig, c)?),
        None => None,
    };
    if let (Some(data), Some(_)) = (mesh_edit_data, recipes.get("mesh_edits")) {
        crate::meshedit::apply(&mut g, &rig, ik.as_ref(), recipes, data, &mut log)?;
    }
    let clamp01 = names(&recipes["clamp01"], "clamp01")?;
    let grip_target = match &recipes["sidecar"]["grip_target"] {
        Value::Null => None,
        v => Some(
            v.as_str()
                .ok_or("recipes: sidecar.grip_target must be a name")?
                .to_string(),
        ),
    };
    let mut info = serde_json::Map::new();
    let mut last: Option<HashMap<String, f64>> = None;
    // the clip whose props let crumbs settle, and when (the host's crumbs spec seats them `plus` s later)
    let mut settled: Option<(String, f64)> = None;
    let mut writer = export::Writer::new(&mut g)?;
    for cv in recipes["clips"].as_array().ok_or("recipes: no clips")? {
        let cname = cv["name"].as_str().unwrap_or("?");
        if only.is_some_and(|o| !o.iter().any(|x| x == cname)) {
            continue;
        }
        let mut c = Clip::parse(&rig, ik.as_ref(), cv, &mut log)?;
        let defaults: HashMap<String, f64> = cv["defaults"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, v)| {
                v.as_f64()
                    .map(|x| (k.clone(), x))
                    .ok_or_else(|| format!("clip {cname}: defaults.{k} is not a number"))
            })
            .collect::<Result<_, _>>()?;
        let baked = bake::bake(
            &mut c,
            &rig,
            &bake::Extras {
                shoulders: shoulders.as_ref(),
                cup: cup.as_ref(),
                held: held.as_ref(),
                clamp01: &clamp01,
                defaults: &defaults,
            },
        )?;
        let mut rows_by_owner = Vec::new();
        for o in &owners {
            let rows: Vec<Vec<f32>> = (0..baked.frames)
                .map(|i| {
                    o.targets
                        .iter()
                        .enumerate()
                        .map(|(k, t)| {
                            let found = baked
                                .morph
                                .get(&format!("{}:{t}", o.name))
                                .or_else(|| baked.morph.get(t))
                                .map(|v| v[i]);
                            o.weight(k, found) as f32
                        })
                        .collect()
                })
                .collect();
            rows_by_owner.push((o.node, rows));
        }
        export::add_animation(
            &mut writer,
            &rig,
            &baked,
            &bone_nodes,
            &rest,
            &rows_by_owner,
        )?;
        let mut entry = serde_json::Map::new();
        entry.insert(
            "duration".into(),
            json!(round_to(
                (c.seconds * rig.fps).round_ties_even() / rig.fps,
                6
            )),
        );
        entry.insert("loop".into(), json!(c.looped));
        if let Some(gt) = &grip_target {
            if let Some(grip) = baked.morph.get(gt) {
                let (lo, hi) = grip
                    .iter()
                    .fold((f64::MAX, f64::MIN), |a, &x| (a.0.min(x), a.1.max(x)));
                entry.insert(
                    "fingers".into(),
                    json!([round_to(grip[0], 3), round_to(grip[grip.len() - 1], 3)]),
                );
                if hi - lo > 1e-3 {
                    entry.insert("fingersKeyed".into(), json!(true));
                }
            }
        }
        if let Some(extra) = cv["info"].as_object() {
            entry.extend(extra.clone());
        }
        for (k, v) in &baked.placed.beats {
            entry
                .entry("beats")
                .or_insert_with(|| json!({}))
                .as_object_mut()
                .map(|b| b.insert(k.clone(), json!(v)));
        }
        if let Some(s) = baked.placed.settled {
            settled = Some((c.name.clone(), s));
        }
        info.insert(c.name.clone(), Value::Object(entry));
        log.push(format!(
            "CLIP {} {:.2} s {} frames",
            c.name, c.seconds, baked.frames
        ));
        last = Some(
            baked
                .morph
                .iter()
                .map(|(k, v)| (k.clone(), *v.last().unwrap_or(&0.0)))
                .collect(),
        );
    }
    drop(writer);
    // crumbs that fell onto her lap lie still on it: seated on the baked clip (the host names the clip and the moment)
    if let Some(c) = recipes["mesh_edits"].get("crumbs") {
        let baked = g.json["animations"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|a| a["name"].as_str() == c["clip"].as_str());
        if baked {
            let mut spec = c.clone();
            if !c["after_settled"].is_null() && c["after_settled"].as_f64().is_none() {
                return Err("recipes: mesh_edits.crumbs.after_settled is not a number".into());
            }
            if let (Some((_, s)), Some(plus)) = (&settled, c["after_settled"].as_f64()) {
                spec["t"] = json!((((s + plus) * rig.fps).round_ties_even()) / rig.fps);
            }
            let line = crate::crumbs::seat(&mut g, &spec)?;
            log.push(line);
        }
    }
    // mesh default weights: the last baked frame's (what the exporter leaves), the host's props switched off
    let zero = names(&recipes["zero_default"], "zero_default")?;
    if let Some(last) = last {
        for o in &owners {
            let mi = mesh_of(&g, &nodes, o.node)?.0;
            if g.json["meshes"][mi].get("weights").is_none() {
                continue;
            }
            let w: Vec<f64> = o
                .targets
                .iter()
                .enumerate()
                .map(|(k, t)| {
                    if zero.contains(&o.name) {
                        0.0
                    } else {
                        let found = last
                            .get(&format!("{}:{t}", o.name))
                            .or_else(|| last.get(t))
                            .copied();
                        o.weight(k, found)
                    }
                })
                .collect();
            g.json["meshes"][mi]["weights"] = json!(w);
        }
    }
    let sit_bounds = match recipes.get("sit_bounds") {
        Some(spec) => {
            let clip = spec["clip"].as_str().ok_or("recipes: sit_bounds.clip")?;
            if info.contains_key(clip) {
                Some(sit_bounds(&export::to_bytes(&g), spec)?)
            } else {
                None
            }
        }
        None => None,
    };
    let side = &recipes["sidecar"];
    let mut morph_targets = serde_json::Map::new();
    for m in names(&side["morph_target_meshes"], "sidecar.morph_target_meshes")? {
        let ni = nodes
            .iter()
            .position(|n| n["name"].as_str() == Some(&m) && n.get("mesh").is_some())
            .ok_or_else(|| format!("sidecar.morph_target_meshes: no mesh node '{m}' in the GLB"))?;
        let target_names = &mesh_of(&g, &nodes, ni)?.1["extras"]["targetNames"];
        if !target_names.is_array() {
            return Err(format!(
                "mesh '{m}' has no extras.targetNames for the sidecar"
            ));
        }
        morph_targets.insert(m, target_names.clone());
    }
    let always = names(&side["notes_always"], "sidecar.notes_always")?;
    let notes: serde_json::Map<String, Value> = side["notes"]
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(k, _)| info.contains_key(*k) || always.contains(k))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let mut clips_json = json!({
        "model": model_name,
        "units": side["units"],
        "fps": rig.fps,
        "morphTargets": morph_targets,
        "clips": info,
        "notes": notes,
    });
    if let Some(b) = sit_bounds {
        clips_json["sitBounds"] = b;
    }
    if let Some(s) = rig.json["sidecar"].as_object() {
        for (k, v) in s {
            clips_json[k] = v.clone();
        }
    }
    Ok(Output {
        glb: export::to_bytes(&g),
        clips_json,
        log,
    })
}
