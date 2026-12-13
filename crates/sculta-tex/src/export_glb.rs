//! Full glTF 2.0 binary `.glb` exporter with MikkTSpace `TANGENT` attributes and
//! embedded PNG PBR texture sets (`baseColorTexture`, packed `ORM` for
//! `occlusionTexture` + `metallicRoughnessTexture`, and tangent-space `normalTexture`).
//!
//! Coordinates are converted from Sculta's Z-up model space to Khronos glTF 2.0 Y-up
//! metres: `(x, y, z)_Zup -> (x, z, -y)_Yup * scale_to_m`.

use crate::materials::GeneratedTextures;
use crate::png::encode_png_rgb;
use crate::tangent::RenderMesh;
use sculta_core::units::Unit;
use serde_json::{json, Value};
use std::path::Path;

/// A single textured mesh part ready for multi-node glTF 2.0 `.glb` export or PBR rendering.
#[derive(Debug, Clone)]
pub struct TexturedPart {
    pub name: String,
    pub material_name: String,
    pub mesh: RenderMesh,
    pub textures: GeneratedTextures,
}

/// Convert Z-up `(x, y, z)` to right-handed glTF 2.0 Y-up `(x, z, -y)`.
#[inline]
fn zup_to_yup_pos(p: [f32; 3], scale: f32) -> [f32; 3] {
    [p[0] * scale, p[2] * scale, -p[1] * scale]
}

#[inline]
fn zup_to_yup_dir(d: [f32; 3]) -> [f32; 3] {
    let v = [d[0], d[2], -d[1]];
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-8);
    [v[0] / l, v[1] / l, v[2] / l]
}

/// Export one or more `TexturedPart`s into a self-contained binary glTF 2.0 `.glb` buffer.
pub fn export_textured_glb_bytes(parts: &[TexturedPart], unit: Unit) -> Result<Vec<u8>, String> {
    if parts.is_empty() {
        return Err("cannot export empty textured scene".into());
    }
    let scale = unit.meters_per_unit() as f32;

    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut images: Vec<Value> = Vec::new();
    let mut textures: Vec<Value> = Vec::new();
    let mut materials: Vec<Value> = Vec::new();
    let mut meshes: Vec<Value> = Vec::new();
    let mut nodes: Vec<Value> = Vec::new();

    let push_bv = |bin: &mut Vec<u8>, bvs: &mut Vec<Value>, bytes: &[u8], target: Option<u32>| -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(bytes);
        let idx = bvs.len();
        let mut obj = json!({
            "buffer": 0,
            "byteOffset": off,
            "byteLength": bytes.len(),
        });
        if let Some(t) = target {
            obj["target"] = json!(t);
        }
        bvs.push(obj);
        idx
    };

    for part in parts {
        let rm = &part.mesh;
        if rm.positions.is_empty() || rm.indices.is_empty() {
            continue;
        }
        let nv = rm.positions.len();

        // 1. Pack vertex attributes in glTF Y-up metres
        let mut pos_bytes = Vec::with_capacity(nv * 12);
        let mut nrm_bytes = Vec::with_capacity(nv * 12);
        let mut uv_bytes = Vec::with_capacity(nv * 8);
        let mut tan_bytes = Vec::with_capacity(nv * 16);
        let mut pmin = [f32::INFINITY; 3];
        let mut pmax = [f32::NEG_INFINITY; 3];

        for i in 0..nv {
            let p = zup_to_yup_pos(rm.positions[i], scale);
            for k in 0..3 {
                pmin[k] = pmin[k].min(p[k]);
                pmax[k] = pmax[k].max(p[k]);
                pos_bytes.extend_from_slice(&p[k].to_le_bytes());
            }
            let n = zup_to_yup_dir(rm.normals[i]);
            for c in n {
                nrm_bytes.extend_from_slice(&c.to_le_bytes());
            }
            let uv = rm.uvs[i];
            uv_bytes.extend_from_slice(&uv[0].to_le_bytes());
            uv_bytes.extend_from_slice(&uv[1].to_le_bytes());

            // (x, y, z) -> (x, z, -y) is a proper rotation (+90 deg around X, det = +1),
            // so tangent handedness `w` is preserved!
            let t_src = rm.tangents[i];
            let t_dir = zup_to_yup_dir([t_src[0], t_src[1], t_src[2]]);
            for c in t_dir {
                tan_bytes.extend_from_slice(&c.to_le_bytes());
            }
            tan_bytes.extend_from_slice(&t_src[3].to_le_bytes());
        }

        let mut idx_bytes = Vec::with_capacity(rm.indices.len() * 4);
        for &idx in &rm.indices {
            idx_bytes.extend_from_slice(&idx.to_le_bytes());
        }

        let bv_pos = push_bv(&mut bin, &mut buffer_views, &pos_bytes, Some(34962));
        let bv_nrm = push_bv(&mut bin, &mut buffer_views, &nrm_bytes, Some(34962));
        let bv_uv = push_bv(&mut bin, &mut buffer_views, &uv_bytes, Some(34962));
        let bv_tan = push_bv(&mut bin, &mut buffer_views, &tan_bytes, Some(34962));
        let bv_idx = push_bv(&mut bin, &mut buffer_views, &idx_bytes, Some(34963));

        let acc_pos = accessors.len();
        accessors.push(json!({
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": nv,
            "type": "VEC3",
            "min": pmin,
            "max": pmax
        }));
        let acc_nrm = accessors.len();
        accessors.push(json!({
            "bufferView": bv_nrm,
            "componentType": 5126,
            "count": nv,
            "type": "VEC3"
        }));
        let acc_uv = accessors.len();
        accessors.push(json!({
            "bufferView": bv_uv,
            "componentType": 5126,
            "count": nv,
            "type": "VEC2"
        }));
        let acc_tan = accessors.len();
        accessors.push(json!({
            "bufferView": bv_tan,
            "componentType": 5126,
            "count": nv,
            "type": "VEC4"
        }));
        let acc_idx = accessors.len();
        accessors.push(json!({
            "bufferView": bv_idx,
            "componentType": 5125,
            "count": rm.indices.len(),
            "type": "SCALAR"
        }));

        // 2. Encode and embed Albedo, ORM (AO+Roughness+Metallic), and Normal PNGs
        let tex = &part.textures;
        let albedo_png = encode_png_rgb(tex.width, tex.height, &tex.albedo_rgb);
        let orm_png = encode_png_rgb(tex.width, tex.height, &tex.orm_rgb);
        let normal_png = encode_png_rgb(tex.width, tex.height, &tex.normal_rgb);

        let bv_alb = push_bv(&mut bin, &mut buffer_views, &albedo_png, None);
        let bv_orm = push_bv(&mut bin, &mut buffer_views, &orm_png, None);
        let bv_nor = push_bv(&mut bin, &mut buffer_views, &normal_png, None);

        let img_alb = images.len();
        images.push(json!({
            "name": format!("{}_albedo", part.name),
            "mimeType": "image/png",
            "bufferView": bv_alb
        }));
        let img_orm = images.len();
        images.push(json!({
            "name": format!("{}_orm", part.name),
            "mimeType": "image/png",
            "bufferView": bv_orm
        }));
        let img_nor = images.len();
        images.push(json!({
            "name": format!("{}_normal", part.name),
            "mimeType": "image/png",
            "bufferView": bv_nor
        }));

        let tex_alb = textures.len();
        textures.push(json!({ "sampler": 0, "source": img_alb }));
        let tex_orm = textures.len();
        textures.push(json!({ "sampler": 0, "source": img_orm }));
        let tex_nor = textures.len();
        textures.push(json!({ "sampler": 0, "source": img_nor }));

        let mat_idx = materials.len();
        materials.push(json!({
            "name": part.material_name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": { "index": tex_alb },
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
                "metallicRoughnessTexture": { "index": tex_orm }
            },
            "occlusionTexture": { "index": tex_orm, "strength": 1.0 },
            "normalTexture": { "index": tex_nor, "scale": 1.0 }
        }));

        let mesh_idx = meshes.len();
        meshes.push(json!({
            "name": part.name,
            "primitives": [{
                "attributes": {
                    "POSITION": acc_pos,
                    "NORMAL": acc_nrm,
                    "TEXCOORD_0": acc_uv,
                    "TANGENT": acc_tan
                },
                "indices": acc_idx,
                "material": mat_idx
            }]
        }));

        nodes.push(json!({
            "name": part.name,
            "mesh": mesh_idx
        }));
    }

    if nodes.is_empty() {
        return Err("no non-empty geometry to export".into());
    }

    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let node_indices: Vec<usize> = (0..nodes.len()).collect();
    let gltf = json!({
        "asset": {
            "version": "2.0",
            "generator": format!("sculta-tex {}", env!("CARGO_PKG_VERSION"))
        },
        "scene": 0,
        "scenes": [{ "nodes": node_indices }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "samplers": [{
            "magFilter": 9729,
            "minFilter": 9987,
            "wrapS": 33071,
            "wrapT": 33071
        }],
        "textures": textures,
        "images": images,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": bin.len() }]
    });

    let mut json_bytes = serde_json::to_vec(&gltf).map_err(|e| e.to_string())?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());

    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);

    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Write a textured `.glb` directly to disk.
pub fn write_textured_glb(parts: &[TexturedPart], unit: Unit, path: &Path) -> Result<(), String> {
    let bytes = export_textured_glb_bytes(parts, unit)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    std::fs::write(path, bytes).map_err(|e| e.to_string())
}
