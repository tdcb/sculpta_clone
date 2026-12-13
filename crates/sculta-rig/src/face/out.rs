//! The face meshes as GLB nodes on a base's skeleton: one node per mesh, vertices split where a face corner differs
//! (UV), smooth or given normals, COLOR_0, skin, dense morph targets, PBR materials (sheen, specular, blend), PNG textures.
use crate::fit::R;
use crate::glb::Glb;
use crate::mesh::{face_normal, triangulate, vertex_normals, Skin};
use glam::DVec3;
use serde_json::{json, Map, Value};
use std::collections::HashMap;

const MAX_INFLUENCES: usize = 4;

pub struct Image {
    pub name: String,
    pub png: Vec<u8>,
}

/// A PBR material as the host's exporter writes the face's.
#[derive(Clone, Default)]
pub struct MatSpec {
    pub name: String,
    pub colour: Option<[f64; 3]>, // linear base colour factor (None: white, nothing written)
    pub tex: Option<usize>,       // base colour texture (an image index)
    pub normal: Option<(usize, f64)>,
    pub roughness: f64,
    pub specular: f64, // Principled IOR level (0.5 is the default: nothing written)
    pub sheen: Option<([f64; 3], f64)>, // colour, roughness
    pub blend: bool,
}

pub enum Normals {
    Smooth,
    /// One unit normal per vertex, as given (custom split normals).
    Given(Vec<DVec3>),
}

pub struct Mesh {
    pub name: String,
    pub verts: Vec<DVec3>,
    pub faces: Vec<Vec<usize>>,
    pub normals: Normals,
    /// Per-vertex UVs, or per face corner (a box projection): row per face.
    pub uv: Option<Vec<[f64; 2]>>,
    pub corner_uv: Option<Vec<Vec<[f64; 2]>>>,
    pub colour: Option<Vec<[f64; 3]>>,
    pub skin: Skin,
    /// Morph targets in the host's order: absolute positions.
    pub targets: Vec<(String, Vec<DVec3>)>,
    pub mat: MatSpec,
}

impl Mesh {
    pub fn new(
        name: &str,
        verts: Vec<DVec3>,
        faces: Vec<Vec<usize>>,
        skin: Skin,
        mat: MatSpec,
    ) -> Mesh {
        Mesh {
            name: name.into(),
            verts,
            faces,
            normals: Normals::Smooth,
            uv: None,
            corner_uv: None,
            colour: None,
            skin,
            targets: vec![],
            mat,
        }
    }
}

/// Smooth vertex normals as the host's mesh gives them: a vertex of only degenerate faces has the normal +z.
pub fn smooth_normals(verts: &[DVec3], faces: &[Vec<usize>]) -> Vec<DVec3> {
    vertex_normals(verts, faces)
        .into_iter()
        .map(|n| if n == DVec3::ZERO { DVec3::Z } else { n })
        .collect()
}

/// Blender (x, y, z) -> glTF (x, z, -y)
fn gl(v: [f32; 3]) -> [f32; 3] {
    [v[0], v[2], -v[1]]
}

fn f32v(v: DVec3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

struct Prim {
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    joints: Vec<[u8; 4]>,
    weights: Vec<[f32; 4]>,
    colour: Vec<[f32; 3]>,
    idx: Vec<u32>,
    morphs: Vec<Vec<[f32; 3]>>,
}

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

fn prim(m: &Mesh, joint_of: &dyn Fn(&str) -> R<usize>) -> R<Prim> {
    let n = m.verts.len();
    if m.faces.iter().flatten().any(|&i| i >= n) {
        return Err(format!("{}: face index out of range", m.name));
    }
    let normals = match &m.normals {
        Normals::Smooth => smooth_normals(&m.verts, &m.faces),
        Normals::Given(g) => g.clone(),
    };
    let (names, table) = match &m.skin {
        Skin::Bone(b) => (vec![b.clone()], vec![vec![1.0]; n]),
        Skin::Blend(nm, t) => (nm.clone(), t.clone()),
    };
    let infl = influences(&names, &table, joint_of)?;
    let mut p = Prim {
        pos: vec![],
        nrm: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
        colour: vec![],
        idx: vec![],
        morphs: vec![vec![]; m.targets.len()],
    };
    let mut seen: HashMap<(usize, u32, u32), u32> = HashMap::new();
    for (fi, f) in m.faces.iter().enumerate() {
        for tri in triangulate(&m.verts, f) {
            for vi in tri {
                let k = f.iter().position(|&x| x == vi).unwrap_or(0);
                let uv = match (&m.corner_uv, &m.uv) {
                    (Some(c), _) => c[fi][k],
                    (None, Some(u)) => u[vi],
                    _ => [0.0, 0.0],
                };
                let key = (vi, (uv[0] as f32).to_bits(), (uv[1] as f32).to_bits());
                let id = *seen.entry(key).or_insert_with(|| {
                    let id = p.pos.len() as u32;
                    p.pos.push(gl(f32v(m.verts[vi])));
                    p.nrm.push(gl(f32v(normals[vi])));
                    p.uv.push([uv[0] as f32, (1.0 - uv[1]) as f32]);
                    p.joints.push(infl[vi].0);
                    p.weights.push(infl[vi].1);
                    if let Some(c) = &m.colour {
                        p.colour.push(c[vi].map(|x| x as f32));
                    }
                    for (mo, (_, t)) in p.morphs.iter_mut().zip(&m.targets) {
                        let (a, b) = (f32v(m.verts[vi]), f32v(t[vi]));
                        mo.push(gl([b[0] - a[0], b[1] - a[1], b[2] - a[2]]));
                    }
                    id
                });
                p.idx.push(id);
            }
        }
    }
    Ok(p)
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

/// A float image as an 8-bit RGBA PNG (rows listed from the bottom, as the host's image API holds them).
pub fn png_rgba(w: usize, h: usize, rows_bottom_up: &[[f32; 4]]) -> R<Vec<u8>> {
    let mut top_down = Vec::with_capacity(w * h * 4);
    for y in (0..h).rev() {
        for px in &rows_bottom_up[y * w..(y + 1) * w] {
            top_down.extend(px.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8));
        }
    }
    let mut out = vec![];
    let mut enc = png::Encoder::new(&mut out, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().map_err(|e| e.to_string())?;
    wr.write_image_data(&top_down).map_err(|e| e.to_string())?;
    wr.finish().map_err(|e| e.to_string())?;
    Ok(out)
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

/// The image of the base with this name, as a PNG (for a texture the base shares with the face): None when the base has no
/// such image (or it has no bufferView), an error when it has one that cannot be read.
pub fn base_image(base: &Glb, name: &str) -> R<Option<Image>> {
    let Some(im) = base.json["images"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|i| i["name"].as_str() == Some(name))
    else {
        return Ok(None);
    };
    // no bufferView (a data URI, say): not a texture to share, so none
    let Some(bv) = im.get("bufferView") else {
        return Ok(None);
    };
    let bv =
        crate::glb::idx(bv).ok_or_else(|| format!("base image '{name}' has a bad bufferView"))?;
    Ok(Some(Image {
        name: name.into(),
        png: base.view_bytes(bv)?.to_vec(),
    }))
}

pub fn pack_glb(doc: &Value, bin: &[u8]) -> R<Vec<u8>> {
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

fn material_json(
    m: &MatSpec,
    tex_of: &mut dyn FnMut(usize) -> usize,
) -> (Value, Vec<&'static str>) {
    let mut pbr = Map::new();
    if let Some(t) = m.tex {
        pbr.insert("baseColorTexture".into(), json!({"index": tex_of(t)}));
    } else if let Some(c) = m.colour {
        let (c32, white) = ([c[0] as f32, c[1] as f32, c[2] as f32], c == [1.0; 3]);
        if !white {
            pbr.insert(
                "baseColorFactor".into(),
                json!([c32[0], c32[1], c32[2], 1.0]),
            );
        }
    }
    pbr.insert("metallicFactor".into(), json!(0.0));
    pbr.insert("roughnessFactor".into(), json!(m.roughness as f32));
    let mut mat = json!({"name": m.name, "pbrMetallicRoughness": Value::Object(pbr)});
    let mut used = vec![];
    let s2 = (m.specular * 2.0) as f32;
    let mut ext = Map::new();
    if m.specular != 0.5 && s2 < 1.0 {
        ext.insert(
            "KHR_materials_specular".into(),
            json!({"specularFactor": s2}),
        );
        used.push("KHR_materials_specular");
    } else if s2 > 1.0 {
        ext.insert(
            "KHR_materials_specular".into(),
            json!({"specularColorFactor": [s2, s2, s2]}),
        );
        used.push("KHR_materials_specular");
    }
    if let Some((c, r)) = m.sheen {
        ext.insert(
            "KHR_materials_sheen".into(),
            json!({"sheenColorFactor": [c[0] as f32, c[1] as f32, c[2] as f32], "sheenRoughnessFactor": r as f32}),
        );
        used.push("KHR_materials_sheen");
    }
    if !ext.is_empty() {
        mat["extensions"] = Value::Object(ext);
    }
    if m.blend {
        mat["alphaMode"] = json!("BLEND");
    }
    if let Some((i, s)) = m.normal {
        mat["normalTexture"] = json!({"index": tex_of(i), "scale": s as f32});
    }
    (mat, used)
}

/// The face as a GLB: the base's nodes and skin (meshes dropped), one node per mesh hung where the base's mesh nodes were.
pub fn write(base: &Glb, meshes: &[Mesh], images: &[Image]) -> R<Vec<u8>> {
    write_scene(base, meshes, images, false)
}

pub fn write_scene(base: &Glb, meshes: &[Mesh], images: &[Image], with_base: bool) -> R<Vec<u8>> {
    let names = joint_names(base)?;
    let joint_of = |n: &str| {
        names
            .iter()
            .position(|x| x == n)
            .ok_or_else(|| format!("the base skeleton has no bone '{n}'"))
    };
    let mut doc: Value = base.json.clone();
    let ibm = crate::glb::idx(&doc["skins"][0]["inverseBindMatrices"])
        .ok_or("the base skin has no inverseBindMatrices")?;
    let take = |key: &str| base.json[key].as_array().cloned().unwrap_or_default();
    let mut bin = Bin {
        data: vec![],
        views: vec![],
        accessors: vec![],
    };
    // the parent of the base's mesh nodes, found before the meshes are dropped
    let parent = base.json["nodes"]
        .as_array()
        .into_iter()
        .flatten()
        .position(|n| {
            n["children"].as_array().is_some_and(|c| {
                c.iter().any(|x| {
                    crate::glb::idx(x)
                        .is_some_and(|i| crate::glb::idx(&base.json["nodes"][i]["mesh"]).is_some())
                })
            })
        });
    if with_base {
        bin.data = base.bin.clone();
        bin.views = take("bufferViews");
        bin.accessors = take("accessors");
    } else {
        for n in doc["nodes"].as_array_mut().into_iter().flatten() {
            if let Some(o) = n.as_object_mut() {
                o.remove("mesh");
                o.remove("skin");
            }
        }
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
            doc.as_object_mut().ok_or("bad base json")?.remove(k);
        }
    }
    let array = |key: &str| if with_base { take(key) } else { vec![] };
    let mut samplers = array("samplers");
    if samplers.is_empty() {
        samplers.push(json!({"magFilter": 9729, "minFilter": 9987}));
    }
    let (mut jimages, mut textures, mut materials, mut jmeshes) = (
        array("images"),
        array("textures"),
        array("materials"),
        array("meshes"),
    );
    let mut image_at: HashMap<usize, usize> = HashMap::new(); // image index -> texture index
    let mut used_ext = array("extensionsUsed");
    let mut new_nodes: Vec<Value> = vec![];
    let first_node = doc["nodes"].as_array().map_or(0, Vec::len);
    for m in meshes {
        let (mat, used) = {
            let mut tex_of = |i: usize| -> usize {
                *image_at.entry(i).or_insert_with(|| {
                    let bv = bin.view(&images[i].png, None);
                    jimages.push(
                        json!({"bufferView": bv, "mimeType": "image/png", "name": images[i].name}),
                    );
                    textures.push(json!({"sampler": 0, "source": jimages.len() - 1}));
                    textures.len() - 1
                })
            };
            material_json(&m.mat, &mut tex_of)
        };
        for e in used {
            if !used_ext.iter().any(|v| v == e) {
                used_ext.push(json!(e));
            }
        }
        materials.push(mat);
        let p = prim(m, &joint_of)?;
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
        let jb: Vec<u8> = p.joints.iter().flatten().copied().collect();
        let joints = bin.accessor(&jb, t, 5121, "VEC4", n, None);
        let wts = bin.accessor(&bytes_of(&p.weights, f32b), t, 5126, "VEC4", n, None);
        let ib: Vec<u8> = if n <= 65535 {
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
            if n <= 65535 { 5123 } else { 5125 },
            "SCALAR",
            p.idx.len(),
            None,
        );
        let targets: Vec<Value> = p
            .morphs
            .iter()
            .map(|mo| json!({"POSITION": bin.accessor(&bytes_of(mo, f32b), t, 5126, "VEC3", n, Some(bounds(mo)))}))
            .collect();
        let mut attrs =
            json!({"POSITION": pos, "NORMAL": nrm, "JOINTS_0": joints, "WEIGHTS_0": wts});
        if m.uv.is_some() || m.corner_uv.is_some() {
            attrs["TEXCOORD_0"] =
                json!(bin.accessor(&bytes_of(&p.uv, f32b), t, 5126, "VEC2", n, None));
        }
        if m.colour.is_some() {
            attrs["COLOR_0"] =
                json!(bin.accessor(&bytes_of(&p.colour, f32b), t, 5126, "VEC3", n, None));
        }
        let names: Vec<&str> = m.targets.iter().map(|(n, _)| n.as_str()).collect();
        jmeshes.push(json!({
            "name": m.name,
            "primitives": [{"attributes": attrs, "indices": idx, "material": materials.len() - 1, "targets": targets}],
            "weights": vec![0; m.targets.len()], "extras": {"targetNames": names},
        }));
        new_nodes.push(json!({"mesh": jmeshes.len() - 1, "name": m.name, "skin": 0}));
    }
    let nodes = doc["nodes"].as_array_mut().ok_or("the base has no nodes")?;
    nodes.extend(new_nodes);
    let ids: Vec<Value> = (first_node..nodes.len()).map(|i| json!(i)).collect();
    let list = match parent {
        Some(p) => doc["nodes"]
            .get_mut(p)
            .and_then(|n| n.get_mut("children"))
            .and_then(Value::as_array_mut),
        None => doc
            .get_mut("scenes")
            .and_then(|s| s.get_mut(0))
            .and_then(|s| s.get_mut("nodes"))
            .and_then(Value::as_array_mut),
    };
    list.ok_or("no node to hang the face on")?.extend(ids);
    let obj = doc.as_object_mut().ok_or("bad base json")?;
    obj.insert("accessors".into(), Value::Array(bin.accessors));
    obj.insert("bufferViews".into(), Value::Array(bin.views));
    obj.insert("buffers".into(), json!([{"byteLength": bin.data.len()}]));
    obj.insert("meshes".into(), Value::Array(jmeshes));
    obj.insert("materials".into(), Value::Array(materials));
    if !jimages.is_empty() {
        obj.insert("images".into(), Value::Array(jimages));
        obj.insert("textures".into(), Value::Array(textures));
    }
    obj.insert("samplers".into(), Value::Array(samplers));
    if !with_base {
        obj.remove("extensionsRequired");
    }
    obj.insert("extensionsUsed".into(), json!(used_ext));
    pack_glb(&doc, &bin.data)
}

/// Newell normal check used by the tests: every polygon of a mesh faces outward from its centroid.
pub fn faces_out(m: &Mesh) -> bool {
    let c = m.verts.iter().copied().sum::<DVec3>() / m.verts.len() as f64;
    m.faces.iter().all(|f| {
        let fc = f.iter().map(|&i| m.verts[i]).sum::<DVec3>() / f.len() as f64;
        face_normal(&m.verts, f).dot(fc - c) > 0.0
    })
}
