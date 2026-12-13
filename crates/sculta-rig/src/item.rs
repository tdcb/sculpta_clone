//! A skinned item (pieces + materials + textures) as GLB primitives, and the item file: the base's skeleton nodes, skin and
//! inverse-bind bytes plus the item's mesh node (`--with-base`: the whole base scene plus the item).
use crate::cloth::corner_normals;
use crate::fit::{Fit, R};
use crate::glb::Glb;
use crate::mesh::{triangulate, vertex_normals, Piece, Skin};
use glam::DVec3;
use serde_json::{json, Map, Value};
use std::collections::HashMap;

/// Most bone influences a vertex keeps (glTF JOINTS_0 / WEIGHTS_0).
const MAX_INFLUENCES: usize = 4;

pub struct Image {
    pub name: String,
    pub png: Vec<u8>,
}

/// A PBR material: factor colour or a texture, optional normal map, emissive glow.
pub struct Mat {
    pub name: String,
    pub colour: Option<[f64; 3]>, // linear base colour factor
    pub tex: Option<usize>,
    pub normal: Option<(usize, f64)>,
    pub roughness: f64,
    pub specular: f64,
    pub metallic: f64,
    pub emissive: Option<([f64; 3], f64)>, // linear colour, strength
    pub emissive_tex: bool, // the emission is the base colour texture times the factor (emissiveTexture)
    pub double_sided: bool,
    pub uv_set: usize, // the UV set (TEXCOORD_n) of the base colour texture
    pub alpha: f64,    // base colour alpha (below 1: alphaMode BLEND)
    pub blend: bool,   // see-through through the texture's alpha (alphaMode BLEND)
}

pub struct Built {
    pub node: String,
    pub pieces: Vec<Piece>,
    pub mats: Vec<Mat>,
    pub images: Vec<Image>,
    pub rig_layout: Value,
}

struct Prim {
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    uv1: Vec<[f32; 2]>, // TEXCOORD_1 (empty: none)
    joints: Vec<[u8; 4]>,
    weights: Vec<[f32; 4]>,
    idx: Vec<u32>,
    morphs: Vec<Vec<[f32; 3]>>,
    colour: Vec<[f32; 3]>, // COLOR_0 (empty: none)
    mat: usize,
}

/// Blender (x, y, z) -> glTF (x, z, -y)
fn gl(v: DVec3) -> [f32; 3] {
    [v.x as f32, v.z as f32, -v.y as f32]
}

/// Bone influences of every vertex: the top MAX_INFLUENCES above 1e-3, renormalised, strongest first.
fn influences(
    names: &[String],
    table: &[Vec<f64>],
    joint_of: &dyn Fn(&str) -> R<usize>,
) -> R<Vec<([u8; 4], [f32; 4])>> {
    let cols: Vec<usize> = names.iter().map(|n| joint_of(n)).collect::<R<_>>()?;
    table
        .iter()
        .map(|row| {
            let mut order: Vec<usize> = (0..row.len()).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            let keep: Vec<usize> = order
                .into_iter()
                .take(MAX_INFLUENCES)
                .filter(|&k| row[k] > 1e-3)
                .collect();
            let sum: f64 = keep.iter().map(|&k| row[k]).sum();
            if sum <= 0.0 {
                return Err("a vertex has no bone weight".to_string());
            }
            let (mut j, mut w) = ([0u8; 4], [0f32; 4]);
            for (slot, &k) in keep.iter().enumerate() {
                j[slot] = u8::try_from(cols[k]).map_err(|_| "joint index above 255".to_string())?;
                w[slot] = (row[k] / sum) as f32;
            }
            Ok((j, w))
        })
        .collect()
}

/// The pieces as one primitive per material: smooth normals, UVs with the back-seam fix, morph targets, skin.
fn primitives(
    fit: &Fit,
    pieces: &[Piece],
    n_mats: usize,
    joint_of: &dyn Fn(&str) -> R<usize>,
) -> R<(Vec<Prim>, Vec<String>)> {
    let (mut verts, mut faces, mut mats, mut corner_uvs) = (vec![], vec![], vec![], vec![]);
    let mut fabric_uvs: Vec<[f64; 2]> = vec![]; // per face corner, the tiling set (UV0 when any piece has one)
    let two_sets = pieces.iter().any(|p| p.fabric.is_some());
    let mut sharp: Vec<(usize, usize)> = vec![];
    let mut colours: Vec<[f64; 3]> = vec![];
    let any_colour = pieces.iter().any(|p| p.colour.is_some());
    let mut bones: Vec<String> = vec![];
    let mut tables: Vec<(Vec<String>, Vec<Vec<f64>>)> = vec![];
    for p in pieces {
        let base = verts.len();
        let per_vertex: Vec<[f64; 2]> =
            p.uv.clone()
                .unwrap_or_else(|| vec![[0.5, 0.5]; p.verts.len()]);
        if per_vertex.len() != p.verts.len() {
            return Err(format!(
                "piece {}: {} uvs for {} vertices",
                p.name,
                per_vertex.len(),
                p.verts.len()
            ));
        }
        verts.extend(p.verts.iter().copied());
        if any_colour {
            colours.extend(
                p.colour
                    .clone()
                    .unwrap_or_else(|| vec![[1.0; 3]; p.verts.len()]),
            );
        }
        sharp.extend(p.sharp.iter().map(|&(a, b)| (a + base, b + base)));
        for f in &p.faces {
            if f.iter().any(|&i| i >= p.verts.len()) {
                return Err(format!("piece {}: face index out of range", p.name));
            }
            let mut c: Vec<[f64; 2]> = f.iter().map(|&i| per_vertex[i]).collect();
            let (lo, hi) = c
                .iter()
                .fold((f64::MAX, f64::MIN), |(l, h), q| (l.min(q[0]), h.max(q[0])));
            if hi - lo > 0.5 {
                // a face across the back seam of a band
                if hi <= 1.0 {
                    c.iter_mut()
                        .filter(|q| q[0] < 0.5)
                        .for_each(|q| q[0] += 1.0);
                } else {
                    // a tiled band (u counts repeats): add whole turns
                    for q in c.iter_mut().filter(|q| q[0] < hi - 0.5) {
                        q[0] += (hi - q[0]).round_ties_even();
                    }
                }
            }
            if two_sets {
                // a face across the seam of a tiled tube: the low corners go a whole period up
                let (fu, per) = p
                    .fabric
                    .as_ref()
                    .map_or((None, 1.0), |(u, per)| (Some(u), *per));
                let mut fc: Vec<[f64; 2]> =
                    f.iter().map(|&i| fu.map_or([0.0, 0.0], |u| u[i])).collect();
                let (lo, hi) = fc
                    .iter()
                    .fold((f64::MAX, f64::MIN), |(l, h), q| (l.min(q[0]), h.max(q[0])));
                if hi - lo > per / 2.0 {
                    fc.iter_mut()
                        .filter(|q| q[0] < per / 2.0)
                        .for_each(|q| q[0] += per);
                }
                fabric_uvs.extend(fc);
            }
            faces.push(f.iter().map(|&i| i + base).collect::<Vec<_>>());
            mats.push(p.mat);
            corner_uvs.push(c);
        }
        let (names, table) = match &p.skin {
            Skin::Bone(b) => (vec![b.clone()], vec![vec![1.0]; p.verts.len()]),
            Skin::Blend(n, t) => (n.clone(), t.clone()),
        };
        for n in &names {
            if !bones.contains(n) {
                bones.push(n.clone());
            }
        }
        tables.push((names, table));
    }
    // smooth normals; with hard edges, one per fan of faces between them (a vertex splits where its fans differ)
    let split = Some(corner_normals(&verts, &faces, &sharp));
    let normals = vertex_normals(&verts, &faces);
    let mut infl = vec![];
    for (names, table) in &tables {
        infl.extend(influences(names, table, joint_of)?);
    }
    let morph_pos: Vec<Vec<DVec3>> = fit
        .targets
        .iter()
        .enumerate()
        .map(|(t, (_, w))| {
            pieces
                .iter()
                .flat_map(|p| match &p.morph {
                    Some(m) => m[t].clone(),
                    None => p.verts.iter().map(|&q| fit.hat_morph(q, *w)).collect(),
                })
                .collect()
        })
        .collect();
    let first_corner: Vec<usize> = faces
        .iter()
        .scan(0, |at, f| {
            let r = *at;
            *at += f.len();
            Some(r)
        })
        .collect();
    let mut prims = vec![];
    for slot in 0..n_mats {
        let mut p = Prim {
            pos: vec![],
            nrm: vec![],
            uv: vec![],
            uv1: vec![],
            joints: vec![],
            weights: vec![],
            idx: vec![],
            morphs: vec![vec![]; fit.targets.len()],
            colour: vec![],
            mat: slot,
        };
        let mut seen: HashMap<(usize, [u32; 4], usize), u32> = HashMap::new();
        for (fi, f) in faces.iter().enumerate().filter(|(fi, _)| mats[*fi] == slot) {
            for tri in triangulate(&verts, f) {
                for vi in tri {
                    let k = f.iter().position(|&x| x == vi).unwrap_or(0);
                    let uv = corner_uvs[fi][k];
                    let fan = split.as_ref().map_or(0, |s| s.0[fi][k]);
                    let f0 = if two_sets {
                        fabric_uvs[first_corner[fi] + k]
                    } else {
                        [0.0, 0.0]
                    };
                    let key = (
                        vi,
                        [
                            (uv[0] as f32).to_bits(),
                            (uv[1] as f32).to_bits(),
                            (f0[0] as f32).to_bits(),
                            (f0[1] as f32).to_bits(),
                        ],
                        fan,
                    );
                    let id = *seen.entry(key).or_insert_with(|| {
                        let n = p.pos.len() as u32;
                        p.pos.push(gl(verts[vi]));
                        p.nrm
                            .push(gl(split.as_ref().map_or(normals[vi], |s| s.1[fan])));
                        if two_sets {
                            p.uv.push([f0[0] as f32, (1.0 - f0[1]) as f32]);
                            p.uv1.push([uv[0] as f32, (1.0 - uv[1]) as f32]);
                        } else {
                            p.uv.push([uv[0] as f32, (1.0 - uv[1]) as f32]);
                        }
                        p.joints.push(infl[vi].0);
                        p.weights.push(infl[vi].1);
                        if any_colour {
                            p.colour.push(colours[vi].map(|x| x as f32));
                        }
                        for (m, pos) in p.morphs.iter_mut().zip(&morph_pos) {
                            m.push(gl(pos[vi] - verts[vi]));
                        }
                        n
                    });
                    p.idx.push(id);
                }
            }
        }
        if !p.idx.is_empty() {
            prims.push(p);
        }
    }
    Ok((prims, bones))
}

struct Bin {
    data: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Bin {
    fn view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        while self.data.len() % 4 != 0 {
            self.data.push(0);
        }
        let mut v = json!({"buffer": 0, "byteOffset": self.data.len(), "byteLength": bytes.len()});
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        self.data.extend_from_slice(bytes);
        self.views.push(v);
        self.views.len() - 1
    }

    fn accessor(
        &mut self,
        bytes: &[u8],
        target: Option<u32>,
        ct: u32,
        ty: &str,
        count: usize,
        minmax: Option<([f32; 3], [f32; 3])>,
    ) -> usize {
        let bv = self.view(bytes, target);
        let mut a = json!({"bufferView": bv, "componentType": ct, "count": count, "type": ty});
        if let Some((lo, hi)) = minmax {
            a["min"] = json!(lo);
            a["max"] = json!(hi);
        }
        self.accessors.push(a);
        self.accessors.len() - 1
    }
}

fn bytes_of<T: Copy, const N: usize>(v: &[[T; N]], f: impl Fn(T) -> Vec<u8>) -> Vec<u8> {
    v.iter().flatten().flat_map(|&x| f(x)).collect()
}

fn bounds(v: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in v {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}

fn joint_names(g: &Glb) -> R<Vec<String>> {
    let skin = g.json["skins"].get(0).ok_or("the base has no skin")?;
    skin["joints"]
        .as_array()
        .ok_or("the base skin has no joints")?
        .iter()
        .map(|j| {
            crate::glb::idx(j)
                .and_then(|j| g.json["nodes"].get(j))
                .and_then(|n| n["name"].as_str())
                .map(String::from)
                .ok_or_else(|| "a skin joint without a node name".to_string())
        })
        .collect()
}

/// The base GLB as an item file (see module docs). Returns the GLB bytes, triangle and vertex counts.
pub fn write_item(
    fit: &Fit,
    base: &Glb,
    built: &Built,
    with_base: bool,
) -> R<(Vec<u8>, usize, usize)> {
    let names = joint_names(base)?;
    let joint_of = |n: &str| {
        names
            .iter()
            .position(|x| x == n)
            .ok_or_else(|| format!("the base skeleton has no bone '{n}'"))
    };
    let (prims, _) = primitives(fit, &built.pieces, built.mats.len(), &joint_of)?;
    let mut doc: Value = base.json.clone();
    // nodes: every mesh gone (with_base: only the same-named one)
    for n in doc["nodes"].as_array_mut().into_iter().flatten() {
        let same = n["name"].as_str() == Some(built.node.as_str());
        if (!with_base || same) && n.get("mesh").is_some() {
            if let Some(o) = n.as_object_mut() {
                o.remove("mesh");
                o.remove("skin");
            }
        }
    }
    let mut bin = Bin {
        data: vec![],
        views: vec![],
        accessors: vec![],
    };
    if with_base {
        bin.data = base.bin.clone();
        bin.views = doc["bufferViews"].as_array().cloned().unwrap_or_default();
        bin.accessors = doc["accessors"].as_array().cloned().unwrap_or_default();
    } else {
        // only the skin's inverse-bind matrices survive, byte for byte
        let ibm = crate::glb::idx(&doc["skins"][0]["inverseBindMatrices"])
            .ok_or("the base skin has no inverseBindMatrices")?;
        let (raw, count) = crate::glb::ibm_bytes(base, ibm)?;
        let i = bin.accessor(&raw, None, 5126, "MAT4", count, None);
        doc["skins"] = json!([doc["skins"][0].clone()]);
        doc["skins"][0]["inverseBindMatrices"] = json!(i);
        for k in [
            "meshes",
            "materials",
            "textures",
            "images",
            "samplers",
            "animations",
        ] {
            if let Some(o) = doc.as_object_mut() {
                o.remove(k);
            }
        }
    }
    let take = |doc: &Value, k: &str| doc[k].as_array().cloned().unwrap_or_default();
    let (mut images, mut textures, mut materials, mut meshes, mut samplers) = (
        take(&doc, "images"),
        take(&doc, "textures"),
        take(&doc, "materials"),
        take(&doc, "meshes"),
        take(&doc, "samplers"),
    );
    if samplers.is_empty() {
        samplers.push(json!({"magFilter": 9729, "minFilter": 9987}));
    }
    let sampler = samplers.len() - 1;
    let mat_base = materials.len();
    let mut ext_used: Vec<&str> = vec!["KHR_materials_specular"];
    for m in &built.mats {
        let mut tex_of = |bin: &mut Bin, i: usize| -> (usize, usize) {
            let bv = bin.view(&built.images[i].png, None);
            images.push(
                json!({"bufferView": bv, "mimeType": "image/png", "name": built.images[i].name}),
            );
            textures.push(json!({"sampler": sampler, "source": images.len() - 1}));
            (textures.len() - 1, images.len() - 1)
        };
        let mut pbr = Map::new();
        let mut base_source = None;
        if let Some(t) = m.tex {
            let (tex, src) = tex_of(&mut bin, t);
            let mut bt = json!({"index": tex});
            if m.uv_set != 0 {
                bt["texCoord"] = json!(m.uv_set);
            }
            pbr.insert("baseColorTexture".into(), bt);
            base_source = Some(src);
        } else if let Some(c) = m.colour {
            pbr.insert(
                "baseColorFactor".into(),
                json!([c[0] as f32, c[1] as f32, c[2] as f32, m.alpha as f32]),
            );
        }
        pbr.insert("metallicFactor".into(), json!(m.metallic as f32));
        pbr.insert("roughnessFactor".into(), json!(m.roughness as f32));
        let mut mat = json!({"name": m.name, "pbrMetallicRoughness": Value::Object(pbr)});
        // as the host's exporter: IOR level 0.5 is the default (nothing written), below it a specularFactor, above it a colour factor
        let s2 = (m.specular * 2.0) as f32;
        if s2 < 1.0 {
            mat["extensions"] = json!({"KHR_materials_specular": {"specularFactor": s2}});
        } else if s2 > 1.0 {
            mat["extensions"] =
                json!({"KHR_materials_specular": {"specularColorFactor": [s2, s2, s2]}});
        }
        if m.blend || m.alpha < 1.0 {
            mat["alphaMode"] = json!("BLEND");
        }
        if let Some((n, s)) = m.normal {
            let mut nt = json!({"index": tex_of(&mut bin, n).0});
            if s != 1.0 {
                nt["scale"] = json!(s as f32);
            }
            mat["normalTexture"] = nt;
        }
        if let Some((c, s)) = m.emissive {
            let k = if s > 1.0 { 1.0 } else { s };
            mat["emissiveFactor"] =
                json!([(c[0] * k) as f32, (c[1] * k) as f32, (c[2] * k) as f32]);
            if let (true, Some(src)) = (m.emissive_tex, base_source) {
                textures.push(json!({"sampler": sampler, "source": src}));
                mat["emissiveTexture"] = json!({"index": textures.len() - 1});
            }
            if s > 1.0 {
                mat["extensions"]["KHR_materials_emissive_strength"] =
                    json!({"emissiveStrength": s as f32});
                ext_used.push("KHR_materials_emissive_strength");
            }
        }
        if m.double_sided {
            mat["doubleSided"] = json!(true);
        }
        materials.push(mat);
    }
    let (mut tris, mut nverts) = (0, 0);
    let mut jprims = vec![];
    for p in &prims {
        tris += p.idx.len() / 3;
        nverts += p.pos.len();
        let n = p.pos.len();
        let f32b = |x: f32| x.to_le_bytes().to_vec();
        let t = Some(34962);
        let pos = bin.accessor(
            &bytes_of(&p.pos, f32b),
            t,
            5126,
            "VEC3",
            n,
            Some(bounds(&p.pos)),
        );
        let nrm = bin.accessor(&bytes_of(&p.nrm, f32b), t, 5126, "VEC3", n, None);
        let uv = bin.accessor(&bytes_of(&p.uv, f32b), t, 5126, "VEC2", n, None);
        let jb: Vec<u8> = p.joints.iter().flatten().copied().collect();
        let joints = bin.accessor(&jb, t, 5121, "VEC4", n, None);
        let wts = bin.accessor(&bytes_of(&p.weights, f32b), t, 5126, "VEC4", n, None);
        let small = n <= 65535;
        let ib: Vec<u8> = if small {
            p.idx
                .iter()
                .flat_map(|&i| (i as u16).to_le_bytes())
                .collect()
        } else {
            p.idx.iter().flat_map(|i| i.to_le_bytes()).collect()
        };
        let idx = bin.accessor(
            &ib,
            Some(34963),
            if small { 5123 } else { 5125 },
            "SCALAR",
            p.idx.len(),
            None,
        );
        let targets: Vec<Value> = p
            .morphs
            .iter()
            .map(|m| json!({"POSITION": bin.accessor(&bytes_of(m, f32b), t, 5126, "VEC3", n, Some(bounds(m)))}))
            .collect();
        let mut attrs = json!({"POSITION": pos, "NORMAL": nrm, "TEXCOORD_0": uv, "JOINTS_0": joints, "WEIGHTS_0": wts});
        if !p.uv1.is_empty() {
            attrs["TEXCOORD_1"] =
                json!(bin.accessor(&bytes_of(&p.uv1, f32b), t, 5126, "VEC2", n, None));
        }
        if !p.colour.is_empty() {
            attrs["COLOR_0"] =
                json!(bin.accessor(&bytes_of(&p.colour, f32b), t, 5126, "VEC3", n, None));
        }
        jprims.push(json!({
            "attributes": attrs,
            "indices": idx, "material": mat_base + p.mat, "targets": targets,
        }));
    }
    let target_names: Vec<&str> = fit.targets.iter().map(|(n, _)| n.as_str()).collect();
    meshes.push(json!({
        "name": built.node, "primitives": jprims,
        "weights": vec![0; fit.targets.len()], "extras": {"targetNames": target_names},
    }));
    // the item node, a child of whichever node holds the base's mesh nodes
    let item_node = doc["nodes"].as_array().map_or(0, Vec::len);
    let parent = doc["nodes"].as_array().into_iter().flatten().position(|n| {
        n["children"].as_array().is_some_and(|c| {
            c.iter().any(|x| {
                x.as_u64()
                    .is_some_and(|i| doc["nodes"][i as usize]["mesh"].is_u64())
            })
        })
    });
    doc["nodes"]
        .as_array_mut()
        .ok_or("the base has no nodes")?
        .push(json!({"mesh": meshes.len() - 1, "name": built.node, "skin": 0}));
    let list = match parent {
        Some(p) => doc["nodes"][p]["children"].as_array_mut(),
        None => doc
            .get_mut("scenes")
            .and_then(|s| s.get_mut(0))
            .and_then(|s| s.get_mut("nodes"))
            .and_then(Value::as_array_mut),
    };
    list.ok_or("no node to hang the item on")?
        .push(json!(item_node));
    let obj = doc.as_object_mut().ok_or("bad base json")?;
    obj.insert("accessors".into(), Value::Array(bin.accessors));
    obj.insert("bufferViews".into(), Value::Array(bin.views));
    obj.insert("buffers".into(), json!([{"byteLength": bin.data.len()}]));
    obj.insert("meshes".into(), Value::Array(meshes));
    obj.insert("materials".into(), Value::Array(materials));
    if !images.is_empty() {
        obj.insert("images".into(), Value::Array(images));
        obj.insert("textures".into(), Value::Array(textures));
    }
    obj.insert("samplers".into(), Value::Array(samplers));
    let mut used: Vec<Value> = if with_base {
        obj.get("extensionsUsed")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    } else {
        obj.remove("extensionsRequired");
        vec![]
    };
    for e in ext_used {
        if !used.iter().any(|u| u == e) {
            used.push(json!(e));
        }
    }
    obj.insert("extensionsUsed".into(), Value::Array(used));
    Ok((pack_glb(&doc, &bin.data)?, tris, nverts))
}

fn pack_glb(doc: &Value, bin: &[u8]) -> R<Vec<u8>> {
    let mut j = serde_json::to_vec(doc).map_err(|e| e.to_string())?;
    while j.len() % 4 != 0 {
        j.push(b' ');
    }
    let mut b = bin.to_vec();
    while b.len() % 4 != 0 {
        b.push(0);
    }
    let total = 12 + 8 + j.len() + 8 + b.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(j.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&j);
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&b);
    Ok(out)
}
