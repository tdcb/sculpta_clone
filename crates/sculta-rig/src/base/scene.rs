//! The scene writer: skinned parts and a skeleton as a GLB laid out the way the Blender exporter lays the static base out:
//! bone nodes (children first), one mesh node per part (by name) under the armature node with the root bone, one skin,
//! split vertices where a corner's UV differs, dense morph targets with `extras.targetNames` and default weights 0,
//! morph normals only on parts that keep them.
use super::prim::corner_normals;
use super::skeleton::Skeleton;
use super::R;
use crate::mesh::{triangulate, vertex_normals};
use glam::DVec3;
use serde_json::{json, Value};
use std::collections::HashMap;

/// A skinned mesh in model units (Blender space: z up, facing -y).
#[derive(Default)]
pub struct Part {
    pub name: String,
    pub verts: Vec<DVec3>,
    pub faces: Vec<Vec<usize>>,
    /// UV per face corner (Blender's convention, v up); empty: none.
    pub uv: Vec<Vec<[f64; 2]>>,
    /// Per-vertex colour (linear, glTF COLOR_0); empty: none.
    pub colour: Vec<[f64; 3]>,
    /// Bone names of the columns of `weights`; one row per vertex.
    pub bones: Vec<String>,
    pub weights: Vec<Vec<f64>>,
    pub targets: Vec<(String, Vec<DVec3>)>,
    /// Write each target's NORMAL deltas too.
    pub target_normals: bool,
    pub material: usize,
    /// A second UV layer per face corner (TEXCOORD_1); empty: none.
    pub uv1: Vec<Vec<[f64; 2]>>,
    /// Material slots: the glTF material of each slot, and each face's slot (the exporter writes one primitive per used
    /// slot, in slot order). Empty `face_slot`: every face is on `material`.
    pub slots: Vec<usize>,
    pub face_slot: Vec<usize>,
    /// Faces shaded flat (their corners take the face normal and are never shared); empty: all smooth.
    pub flat: Vec<bool>,
    /// Smooth normal per vertex; empty: from the faces. A decimated part passes its full mesh's normals at the survivors,
    /// so the coarse triangles shade like the surface they stand for.
    pub normals: Vec<DVec3>,
}

pub struct SceneIn<'a> {
    pub parts: &'a [Part],
    pub skeleton: &'a Skeleton,
    /// glTF materials; a texture is `{"index": i}` for `images[i]`.
    pub materials: Vec<Value>,
    pub images: Vec<(String, Vec<u8>)>,
    pub extensions: Vec<String>,
    pub armature: &'a str,
    pub skin: &'a str,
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

fn gl(v: DVec3) -> [f32; 3] {
    [v.x as f32, v.z as f32, -v.y as f32]
}

fn bytes<const N: usize>(v: &[[f32; N]]) -> Vec<u8> {
    v.iter().flatten().flat_map(|x| x.to_le_bytes()).collect()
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

/// One primitive's arrays: exported vertices are the (vertex, UV) pairs the triangles use.
struct Prim {
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    uv1: Vec<[f32; 2]>,
    col: Vec<[f32; 3]>,
    joints: Vec<[u8; 4]>,
    weights: Vec<[f32; 4]>,
    idx: Vec<u32>,
    moves: Vec<Vec<[f32; 3]>>,
    move_nrm: Vec<Vec<[f32; 3]>>,
}

fn influences(row: &[f64], joint: &[usize]) -> ([u8; 4], [f32; 4]) {
    let mut order: Vec<usize> = (0..row.len()).filter(|&k| row[k] > 0.0).collect();
    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
    order.truncate(4);
    let sum: f64 = order.iter().map(|&k| row[k]).sum();
    let (mut j, mut w) = ([0u8; 4], [0f32; 4]);
    for (s, &k) in order.iter().enumerate() {
        j[s] = joint[k] as u8;
        w[s] = (row[k] / sum) as f32;
    }
    (j, w)
}

fn prim(
    p: &Part,
    joint: &[usize],
    nrm: &[DVec3],
    cn: Option<&[Vec<DVec3>]>,
    faces: &[usize],
) -> R<Prim> {
    // morph normal deltas stay relative to the faces' own normals: added to given `normals` they keep that shading
    let from_faces = if p.target_normals && !p.normals.is_empty() {
        vertex_normals(&p.verts, &p.faces)
    } else {
        vec![]
    };
    let tn: Vec<Vec<DVec3>> = if p.target_normals {
        p.targets
            .iter()
            .map(|(_, t)| vertex_normals(t, &p.faces))
            .collect()
    } else {
        vec![]
    };
    let mut out = Prim {
        pos: vec![],
        nrm: vec![],
        uv: vec![],
        uv1: vec![],
        col: vec![],
        joints: vec![],
        weights: vec![],
        idx: vec![],
        moves: vec![vec![]; p.targets.len()],
        move_nrm: vec![vec![]; tn.len()],
    };
    if let Some(r) = p.weights.iter().find(|r| r.len() > joint.len()) {
        return Err(format!(
            "{}: a weight row has {} columns for {} bones",
            p.name,
            r.len(),
            joint.len()
        ));
    }
    let infl: Vec<([u8; 4], [f32; 4])> = p.weights.iter().map(|r| influences(r, joint)).collect();
    let mut seen: HashMap<(usize, [u32; 4], [u32; 3]), u32> = HashMap::new();
    for &fi in faces {
        let f = &p.faces[fi];
        for tri in triangulate(&p.verts, f) {
            for vi in tri {
                let k = f.iter().position(|&x| x == vi).unwrap_or(0);
                let corner = |l: &Vec<Vec<[f64; 2]>>| l.get(fi).map_or([0.0, 0.0], |c| c[k]);
                let (uv, uv1) = (corner(&p.uv), corner(&p.uv1));
                let key = (
                    vi,
                    [uv[0], uv[1], uv1[0], uv1[1]].map(|x| (x as f32).to_bits()),
                    if p.flat.get(fi).copied().unwrap_or(false) {
                        [u32::MAX, fi as u32, 0]
                    } else {
                        cn.map_or([0; 3], |c| gl(c[fi][k]).map(f32::to_bits))
                    },
                );
                let id = *seen.entry(key).or_insert_with(|| {
                    let n = out.pos.len() as u32;
                    out.pos.push(gl(p.verts[vi]));
                    out.nrm.push(gl(cn.map_or(nrm[vi], |c| c[fi][k])));
                    if !p.uv.is_empty() {
                        out.uv.push([uv[0] as f32, (1.0 - uv[1]) as f32]);
                    }
                    if !p.uv1.is_empty() {
                        out.uv1.push([uv1[0] as f32, (1.0 - uv1[1]) as f32]);
                    }
                    if !p.colour.is_empty() {
                        out.col.push(p.colour[vi].map(|x| x as f32));
                    }
                    out.joints.push(infl[vi].0);
                    out.weights.push(infl[vi].1);
                    for (m, (_, t)) in out.moves.iter_mut().zip(&p.targets) {
                        m.push(gl(t[vi] - p.verts[vi]));
                    }
                    for (m, t) in out.move_nrm.iter_mut().zip(&tn) {
                        m.push(gl(t[vi] - from_faces.get(vi).copied().unwrap_or(nrm[vi])));
                    }
                    n
                });
                out.idx.push(id);
            }
        }
    }
    if out.pos.len() > u16::MAX as usize {
        return Err(format!(
            "{}: {} vertices do not fit 16-bit indices",
            p.name,
            out.pos.len()
        ));
    }
    Ok(out)
}

/// The GLB bytes, with the triangle and exported vertex counts.
pub fn write(s: &SceneIn) -> R<(Vec<u8>, usize, usize)> {
    let sk = s.skeleton;
    let bone_joint = |n: &str| -> R<usize> {
        let b = sk.index(n).ok_or_else(|| format!("no bone '{n}'"))?;
        sk.joints
            .iter()
            .position(|&j| j == b)
            .ok_or_else(|| format!("bone '{n}' is not a joint"))
    };
    let mut bin = Bin {
        data: vec![],
        views: vec![],
        accessors: vec![],
    };
    // nodes: bones children first, then the parts by name, then the armature node
    let mut node_of_bone = vec![0usize; sk.bones.len()];
    for (n, &b) in sk.nodes.iter().enumerate() {
        node_of_bone[b] = n;
    }
    let mut nodes: Vec<Value> = sk
        .nodes
        .iter()
        .map(|&b| {
            let (t, r, sc) = sk.trs(b);
            let mut n = json!({"name": sk.bones[b].name});
            let kids: Vec<usize> = (0..sk.bones.len())
                .filter(|&c| sk.bones[c].parent == Some(b))
                .map(|c| node_of_bone[c])
                .collect();
            let mut kids = kids;
            kids.sort_by_key(|&k| sk.bones[sk.nodes[k]].name.clone());
            if !kids.is_empty() {
                n["children"] = json!(kids);
            }
            let eps = 1e-12;
            if (r.x * r.x + r.y * r.y + r.z * r.z) > eps {
                n["rotation"] = json!([r.x as f32, r.y as f32, r.z as f32, r.w as f32]);
            }
            if (sc - DVec3::ONE).abs().max_element() > eps {
                n["scale"] = json!([sc.x as f32, sc.y as f32, sc.z as f32]);
            }
            if t.length_squared() > eps * eps {
                n["translation"] = json!([t.x as f32, t.y as f32, t.z as f32]);
            }
            n
        })
        .collect();
    let joint_of: Vec<Vec<usize>> = s
        .parts
        .iter()
        .map(|p| p.bones.iter().map(|b| bone_joint(b)).collect::<R<Vec<_>>>())
        .collect::<R<_>>()?;
    let mut order: Vec<usize> = (0..s.parts.len()).collect();
    order.sort_by(|&a, &b| s.parts[a].name.cmp(&s.parts[b].name));
    let (mut meshes, mut tris, mut nverts) = (vec![], 0, 0);
    let first_part = nodes.len();
    for &pi in &order {
        let p = &s.parts[pi];
        let nrm = if p.normals.is_empty() {
            vertex_normals(&p.verts, &p.faces)
        } else if p.normals.len() == p.verts.len() {
            p.normals.clone()
        } else {
            return Err(format!(
                "{}: {} normals for {} vertices",
                p.name,
                p.normals.len(),
                p.verts.len()
            ));
        };
        let cn = p
            .flat
            .iter()
            .any(|&f| f)
            .then(|| corner_normals(&p.verts, &p.faces, &p.flat));
        let slot_of = |f: usize| p.face_slot.get(f).copied().unwrap_or(0);
        let mut used: Vec<usize> = (0..p.faces.len()).map(slot_of).collect();
        used.sort_unstable();
        used.dedup();
        let mut primitives = vec![];
        for slot in used {
            let faces: Vec<usize> = (0..p.faces.len()).filter(|&f| slot_of(f) == slot).collect();
            let material = p.slots.get(slot).copied().unwrap_or(p.material);
            let pr = prim(p, &joint_of[pi], &nrm, cn.as_deref(), &faces)?;
            tris += pr.idx.len() / 3;
            nverts += pr.pos.len();
            let n = pr.pos.len();
            let t = Some(34962);
            let mut attrs = serde_json::Map::new();
            attrs.insert(
                "POSITION".into(),
                json!(bin.accessor(&bytes(&pr.pos), t, 5126, "VEC3", n, Some(bounds(&pr.pos)))),
            );
            attrs.insert(
                "NORMAL".into(),
                json!(bin.accessor(&bytes(&pr.nrm), t, 5126, "VEC3", n, None)),
            );
            if !pr.uv.is_empty() {
                attrs.insert(
                    "TEXCOORD_0".into(),
                    json!(bin.accessor(&bytes(&pr.uv), t, 5126, "VEC2", n, None)),
                );
            }
            if !pr.uv1.is_empty() {
                attrs.insert(
                    "TEXCOORD_1".into(),
                    json!(bin.accessor(&bytes(&pr.uv1), t, 5126, "VEC2", n, None)),
                );
            }
            if !pr.col.is_empty() {
                attrs.insert(
                    "COLOR_0".into(),
                    json!(bin.accessor(&bytes(&pr.col), t, 5126, "VEC3", n, None)),
                );
            }
            let jb: Vec<u8> = pr.joints.iter().flatten().copied().collect();
            attrs.insert(
                "JOINTS_0".into(),
                json!(bin.accessor(&jb, t, 5121, "VEC4", n, None)),
            );
            attrs.insert(
                "WEIGHTS_0".into(),
                json!(bin.accessor(&bytes(&pr.weights), t, 5126, "VEC4", n, None)),
            );
            let ib: Vec<u8> = pr
                .idx
                .iter()
                .flat_map(|&i| (i as u16).to_le_bytes())
                .collect();
            let idx = bin.accessor(&ib, Some(34963), 5123, "SCALAR", pr.idx.len(), None);
            let targets: Vec<Value> = (0..pr.moves.len())
                .map(|k| {
                    let mut o = serde_json::Map::new();
                    o.insert(
                        "POSITION".into(),
                        json!(bin.accessor(
                            &bytes(&pr.moves[k]),
                            t,
                            5126,
                            "VEC3",
                            n,
                            Some(bounds(&pr.moves[k]))
                        )),
                    );
                    if let Some(m) = pr.move_nrm.get(k) {
                        o.insert(
                            "NORMAL".into(),
                            json!(bin.accessor(&bytes(m), t, 5126, "VEC3", n, None)),
                        );
                    }
                    Value::Object(o)
                })
                .collect();
            primitives.push(json!({"attributes": Value::Object(attrs), "indices": idx, "material": material, "targets": targets}));
        }
        let names: Vec<&str> = p.targets.iter().map(|(n, _)| n.as_str()).collect();
        let mut mesh = json!({"name": p.name, "primitives": primitives});
        if !names.is_empty() {
            mesh["weights"] = json!(vec![0; names.len()]);
            mesh["extras"] = json!({"targetNames": names});
        }
        meshes.push(mesh);
        nodes.push(json!({"mesh": meshes.len() - 1, "name": p.name, "skin": 0}));
    }
    // skin: joints in the exporter's order, their inverse-bind matrices
    let ibm: Vec<u8> = sk
        .joints
        .iter()
        .flat_map(|&b| {
            sk.inverse_bind(b)
                .to_cols_array()
                .map(|x| (x as f32).to_le_bytes())
        })
        .flatten()
        .collect();
    let ibm_acc = bin.accessor(&ibm, None, 5126, "MAT4", sk.joints.len(), None);
    let roots: Vec<usize> = (0..sk.bones.len())
        .filter(|&b| sk.bones[b].parent.is_none())
        .collect();
    let mut kids: Vec<usize> = (first_part..nodes.len()).collect();
    kids.extend(roots.iter().map(|&b| node_of_bone[b]));
    let armature = nodes.len();
    nodes.push(json!({"name": s.armature, "children": kids}));
    let joint_nodes: Vec<usize> = sk.joints.iter().map(|&b| node_of_bone[b]).collect();
    let skins = json!([{"inverseBindMatrices": ibm_acc, "joints": joint_nodes, "name": s.skin}]);
    let mut images = vec![];
    for (name, png) in &s.images {
        let bv = bin.view(png, None);
        images.push(json!({"bufferView": bv, "mimeType": "image/png", "name": name}));
    }
    let textures: Vec<Value> = (0..images.len())
        .map(|i| json!({"sampler": 0, "source": i}))
        .collect();
    let mut doc = json!({
        "asset": {"generator": "sculta-rig base", "version": "2.0"},
        "extensionsUsed": s.extensions, "scene": 0, "scenes": [{"name": "Scene", "nodes": [armature]}],
        "nodes": nodes, "skins": skins, "meshes": meshes, "materials": s.materials,
        "accessors": bin.accessors, "bufferViews": bin.views, "buffers": [{"byteLength": bin.data.len()}],
    });
    if !images.is_empty() {
        doc["images"] = json!(images);
        doc["textures"] = json!(textures);
        doc["samplers"] = json!([{"magFilter": 9729, "minFilter": 9987}]);
    }
    Ok((pack(&doc, &bin.data)?, tris, nverts))
}

fn pack(doc: &Value, bin: &[u8]) -> R<Vec<u8>> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::weights::Frame;
    use crate::glb;

    #[test]
    fn a_skinned_triangle_with_a_target_round_trips_through_the_reader() {
        let doc = json!({"bones": [{"name": "root", "parent": null, "model": [0, 0, 0]}, {"name": "arm", "parent": "root", "model": [0, 0, 1]}]});
        let sk = Skeleton::from_json(
            &doc,
            &Frame {
                scale: 1.0,
                offset: DVec3::ZERO,
                lift: 0.0,
            },
        )
        .unwrap();
        let verts = vec![DVec3::ZERO, DVec3::X, DVec3::Y];
        let part = Part {
            name: "tri".into(),
            verts: verts.clone(),
            faces: vec![vec![0, 1, 2]],
            uv: vec![vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]],
            colour: vec![],
            bones: vec!["root".into(), "arm".into()],
            weights: vec![vec![1.0, 0.0], vec![0.5, 0.5], vec![0.0, 1.0]],
            targets: vec![("slim".into(), verts.iter().map(|v| *v + DVec3::Z).collect())],
            target_normals: true,
            material: 0,
            ..Default::default()
        };
        let (bytes, tris, n) = write(&SceneIn {
            parts: &[part],
            skeleton: &sk,
            materials: vec![json!({"name": "m", "pbrMetallicRoughness": {}})],
            images: vec![],
            extensions: vec![],
            armature: "rig",
            skin: "rig",
        })
        .unwrap();
        assert_eq!((tris, n), (1, 3));
        let g = glb::parse(&bytes).unwrap();
        assert_eq!(g.json["meshes"][0]["extras"]["targetNames"][0], "slim");
        assert_eq!(g.json["meshes"][0]["weights"][0], 0);
        assert_eq!(g.json["skins"][0]["joints"].as_array().unwrap().len(), 2);
        assert!(g.json["meshes"][0]["primitives"][0]["targets"][0]["NORMAL"].is_u64());
    }

    #[test]
    fn slots_make_primitives_flat_faces_split_and_a_second_uv_layer_is_written() {
        let doc = json!({"bones": [{"name": "root", "parent": null, "model": [0, 0, 0]}]});
        let sk = Skeleton::from_json(
            &doc,
            &Frame {
                scale: 1.0,
                offset: DVec3::ZERO,
                lift: 0.0,
            },
        )
        .unwrap();
        // two quads sharing an edge: the first smooth on slot 1, the second flat on slot 0
        let verts = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 1.0),
            DVec3::new(0.0, 0.0, 1.0),
            DVec3::new(1.0, 1.0, 1.0),
            DVec3::new(0.0, 1.0, 1.0),
        ];
        let uv = vec![[0.0, 0.0]; 4];
        let part = Part {
            name: "two".into(),
            verts,
            faces: vec![vec![0, 1, 2, 3], vec![3, 2, 4, 5]],
            uv: vec![uv.clone(), uv.clone()],
            uv1: vec![uv.clone(), uv],
            bones: vec!["root".into()],
            weights: vec![vec![1.0]; 6],
            slots: vec![7, 8],
            face_slot: vec![1, 0],
            flat: vec![false, true],
            ..Default::default()
        };
        let (bytes, tris, n) = write(&SceneIn {
            parts: &[part],
            skeleton: &sk,
            materials: vec![json!({}); 9],
            images: vec![],
            extensions: vec![],
            armature: "rig",
            skin: "rig",
        })
        .unwrap();
        let g = glb::parse(&bytes).unwrap();
        let prims = g.json["meshes"][0]["primitives"].as_array().unwrap();
        // one primitive per used slot, in slot order: the flat quad (slot 0, material 7) then the smooth one (material 8)
        assert_eq!(prims.len(), 2);
        assert_eq!(
            (prims[0]["material"].as_u64(), prims[1]["material"].as_u64()),
            (Some(7), Some(8))
        );
        assert!(prims[0]["attributes"]["TEXCOORD_1"].is_u64());
        // the flat quad keeps its four corners to itself (its edge is not shared with the smooth one): 4 + 4 vertices
        assert_eq!((tris, n), (4, 8));
    }

    #[test]
    fn given_normals_are_written_and_morph_normal_deltas_stay_on_the_faces() {
        let doc = json!({"bones": [{"name": "root", "parent": null, "model": [0, 0, 0]}]});
        let frame = Frame {
            scale: 1.0,
            offset: DVec3::ZERO,
            lift: 0.0,
        };
        let sk = Skeleton::from_json(&doc, &frame).unwrap();
        let verts = vec![DVec3::ZERO, DVec3::X, DVec3::Y];
        // the target only lifts the flat triangle, so its face normals do not change: deltas 0 whatever `normals` says
        let part = |normals: Vec<DVec3>| Part {
            name: "tri".into(),
            verts: verts.clone(),
            faces: vec![vec![0, 1, 2]],
            bones: vec!["root".into()],
            weights: vec![vec![1.0]; 3],
            targets: vec![("lift".into(), verts.iter().map(|v| *v + DVec3::Z).collect())],
            target_normals: true,
            normals,
            ..Default::default()
        };
        let scene = |p: Part| {
            write(&SceneIn {
                parts: &[p],
                skeleton: &sk,
                materials: vec![json!({})],
                images: vec![],
                extensions: vec![],
                armature: "rig",
                skin: "rig",
            })
        };
        let tilted = DVec3::new(0.0, 0.6, 0.8);
        let (bytes, _, _) = scene(part(vec![tilted; 3])).unwrap();
        let g = glb::parse(&bytes).unwrap();
        let prim = &g.json["meshes"][0]["primitives"][0];
        let at = |v: &Value| v.as_u64().unwrap() as usize;
        let written = g.vec3s(at(&prim["attributes"]["NORMAL"])).unwrap();
        let gl_tilted = gl(tilted);
        assert!(written
            .iter()
            .all(|n| (*n - glam::Vec3::from(gl_tilted)).length() < 1e-6));
        let deltas = g.vec3s(at(&prim["targets"][0]["NORMAL"])).unwrap();
        assert!(deltas.iter().all(|d| d.length() < 1e-6));
        assert!(scene(part(vec![tilted; 2])).is_err());
    }
}
