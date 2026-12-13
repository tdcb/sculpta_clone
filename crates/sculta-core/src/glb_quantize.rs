//! Opt-in `KHR_mesh_quantization` packaging for exported GLBs.
//!
//! Quantization stores the same geometry in smaller vertex attributes: positions
//! as normalized `UNSIGNED_SHORT`, normals and tangents as normalized `BYTE`.
//! The position dequantization transform (offset + scale) is folded into the
//! transform of every node that references the mesh, so the decoded model is
//! unchanged. Texture coordinates stay `FLOAT`: dequantizing them needs
//! `KHR_texture_transform` on every material that samples them.

use std::collections::{HashMap, HashSet};

use serde_json::{json, Value};

use crate::instancing::Trs;

const EXTENSION: &str = "KHR_mesh_quantization";

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Attribute {
    Position,
    Normal,
    Tangent,
}

#[derive(Clone, Copy, Debug)]
struct Target {
    accessor: usize,
    buffer_view: usize,
    attribute: Attribute,
    mesh: usize,
}

/// Rewrite a binary glTF with `KHR_mesh_quantization` attributes and return the
/// smaller GLB. Meshes whose layout cannot be rewritten safely are left as they
/// are; a GLB with nothing to quantize is returned unchanged.
pub fn quantize_glb(glb: &[u8]) -> Result<Vec<u8>, String> {
    let (mut doc, bin) = split_glb(glb)?;
    let meshes = doc
        .get("meshes")
        .and_then(Value::as_array)
        .ok_or("GLB missing meshes")?
        .clone();
    let accessors = doc
        .get("accessors")
        .and_then(Value::as_array)
        .ok_or("GLB missing accessors")?
        .clone();
    let buffer_views = doc
        .get("bufferViews")
        .and_then(Value::as_array)
        .ok_or("GLB missing bufferViews")?
        .clone();
    let nodes = doc
        .get("nodes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    // A bufferView shared by several accessors cannot be rewritten for one of them.
    let mut buffer_view_users: HashMap<usize, usize> = HashMap::new();
    for accessor in &accessors {
        if let Some(view) = accessor.get("bufferView").and_then(Value::as_u64) {
            *buffer_view_users.entry(view as usize).or_default() += 1;
        }
    }

    // A node transform reaches its children too, so a mesh on a node with children
    // cannot get a dequantization transform there without moving the children.
    let mut meshes_with_child_nodes: HashSet<usize> = HashSet::new();
    for node in &nodes {
        if node
            .get("children")
            .and_then(Value::as_array)
            .is_some_and(|children| !children.is_empty())
        {
            if let Some(mesh) = node.get("mesh").and_then(Value::as_u64) {
                meshes_with_child_nodes.insert(mesh as usize);
            }
        }
    }

    let mut mesh_transform: Vec<Option<([f64; 3], [f64; 3])>> = vec![None; meshes.len()];
    let mut targets: Vec<Target> = Vec::new();
    let mut seen: HashSet<(usize, Attribute)> = HashSet::new();

    for (mesh_index, mesh) in meshes.iter().enumerate() {
        if meshes_with_child_nodes.contains(&mesh_index) {
            continue;
        }
        let Some(primitives) = mesh.get("primitives").and_then(Value::as_array) else {
            continue;
        };

        // One dequantization transform per mesh: its primitives share the mesh node.
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut positions_ok = true;
        for primitive in primitives {
            let Some(accessor) = primitive
                .pointer("/attributes/POSITION")
                .and_then(Value::as_u64)
            else {
                continue;
            };
            match read_floats(&accessors, &buffer_views, &bin, accessor as usize, 3) {
                Ok(values) => {
                    for p in values {
                        for (axis, v) in p.iter().enumerate() {
                            lo[axis] = lo[axis].min(*v);
                            hi[axis] = hi[axis].max(*v);
                        }
                    }
                }
                Err(_) => {
                    positions_ok = false;
                    break;
                }
            }
        }
        if !positions_ok || !lo.iter().all(|v| v.is_finite()) {
            continue;
        }
        let extent = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let scale = extent.map(|e| if e > 0.0 { e } else { 1.0 });
        mesh_transform[mesh_index] = Some((lo, scale));

        for primitive in primitives {
            for (attribute, key) in [
                (Attribute::Position, "POSITION"),
                (Attribute::Normal, "NORMAL"),
                (Attribute::Tangent, "TANGENT"),
            ] {
                let Some(accessor) = primitive
                    .pointer(&format!("/attributes/{key}"))
                    .and_then(Value::as_u64)
                else {
                    continue;
                };
                let accessor = accessor as usize;
                if !seen.insert((accessor, attribute)) {
                    continue;
                }
                if let Some(target) = target_for(
                    &accessors,
                    &buffer_views,
                    &buffer_view_users,
                    accessor,
                    attribute,
                    mesh_index,
                ) {
                    targets.push(target);
                }
            }
        }
    }

    if targets.is_empty() {
        return Ok(glb.to_vec());
    }

    let target_by_view: HashMap<usize, Target> = targets
        .iter()
        .map(|target| (target.buffer_view, *target))
        .collect();

    // Rebuild the binary chunk in bufferView order, quantizing the targeted views.
    let mut new_bin: Vec<u8> = Vec::with_capacity(bin.len());
    let mut view_offsets = vec![0usize; buffer_views.len()];
    let mut view_lengths = vec![0usize; buffer_views.len()];
    let mut quantized_bounds: HashMap<usize, ([f64; 3], [f64; 3])> = HashMap::new();
    for (index, view) in buffer_views.iter().enumerate() {
        while new_bin.len() % 4 != 0 {
            new_bin.push(0);
        }
        let offset = new_bin.len();
        if let Some(target) = target_by_view.get(&index) {
            let transform = mesh_transform
                .get(target.mesh)
                .copied()
                .flatten()
                .ok_or("GLB mesh lost its quantization transform")?;
            let (bytes, bounds) =
                quantized_view(*target, &accessors, &buffer_views, &bin, transform)?;
            if let Some(bounds) = bounds {
                quantized_bounds.insert(target.accessor, bounds);
            }
            new_bin.extend_from_slice(&bytes);
        } else {
            let source = view.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
            let length = view.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
            let end = source
                .checked_add(length)
                .ok_or("GLB bufferView offset overflow")?;
            if end > bin.len() {
                return Err("GLB bufferView out of bounds".into());
            }
            new_bin.extend_from_slice(&bin[source..end]);
        }
        view_offsets[index] = offset;
        view_lengths[index] = new_bin.len() - offset;
    }
    while new_bin.len() % 4 != 0 {
        new_bin.push(0);
    }

    for index in 0..buffer_views.len() {
        let out = &mut doc["bufferViews"][index];
        out["byteOffset"] = json!(view_offsets[index]);
        out["byteLength"] = json!(view_lengths[index]);
        if let Some(target) = target_by_view.get(&index) {
            out["byteStride"] = match target.attribute {
                Attribute::Position => json!(8),
                Attribute::Normal | Attribute::Tangent => json!(4),
            };
        }
    }

    for target in &targets {
        let out = &mut doc["accessors"][target.accessor];
        match target.attribute {
            Attribute::Position => {
                let (min, max) = quantized_bounds
                    .get(&target.accessor)
                    .copied()
                    .ok_or("GLB position accessor was not quantized")?;
                out["componentType"] = json!(5123);
                out["normalized"] = json!(true);
                out["min"] = json!(min);
                out["max"] = json!(max);
            }
            Attribute::Normal | Attribute::Tangent => {
                out["componentType"] = json!(5120);
                out["normalized"] = json!(true);
            }
        }
    }

    doc["buffers"][0]["byteLength"] = json!(new_bin.len());

    if let Some(nodes) = doc.get_mut("nodes").and_then(Value::as_array_mut) {
        for node in nodes {
            let Some(mesh) = node.get("mesh").and_then(Value::as_u64) else {
                continue;
            };
            let Some((offset, scale)) = mesh_transform.get(mesh as usize).copied().flatten() else {
                continue;
            };
            apply_dequant_transform(node, offset, scale)?;
        }
    }

    add_extension(&mut doc, "extensionsUsed");
    add_extension(&mut doc, "extensionsRequired");
    assemble_glb(&doc, &new_bin)
}

fn target_for(
    accessors: &[Value],
    buffer_views: &[Value],
    buffer_view_users: &HashMap<usize, usize>,
    accessor: usize,
    attribute: Attribute,
    mesh: usize,
) -> Option<Target> {
    let acc = accessors.get(accessor)?;
    if acc.get("componentType").and_then(Value::as_u64) != Some(5126) {
        return None;
    }
    if acc.get("sparse").is_some() {
        return None;
    }
    let ty = match attribute {
        Attribute::Position | Attribute::Normal => "VEC3",
        Attribute::Tangent => "VEC4",
    };
    if acc.get("type").and_then(Value::as_str) != Some(ty) {
        return None;
    }
    if acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) != 0 {
        return None;
    }
    let buffer_view = acc.get("bufferView").and_then(Value::as_u64)? as usize;
    if buffer_view_users.get(&buffer_view) != Some(&1) {
        return None;
    }
    let view = buffer_views.get(buffer_view)?;
    if view.get("buffer").and_then(Value::as_u64) != Some(0) {
        return None;
    }
    let components = match attribute {
        Attribute::Position | Attribute::Normal => 3,
        Attribute::Tangent => 4,
    };
    let element = components * 4;
    let count = acc.get("count").and_then(Value::as_u64)? as usize;
    let length = view.get("byteLength").and_then(Value::as_u64)? as usize;
    let stride = view
        .get("byteStride")
        .and_then(Value::as_u64)
        .unwrap_or(element as u64) as usize;
    if stride != element || length != count.checked_mul(element)? {
        return None;
    }
    Some(Target {
        accessor,
        buffer_view,
        attribute,
        mesh,
    })
}

fn quantized_view(
    target: Target,
    accessors: &[Value],
    buffer_views: &[Value],
    bin: &[u8],
    transform: ([f64; 3], [f64; 3]),
) -> Result<(Vec<u8>, Option<([f64; 3], [f64; 3])>), String> {
    match target.attribute {
        Attribute::Position => {
            let (offset, scale) = transform;
            let values = read_floats(accessors, buffer_views, bin, target.accessor, 3)?;
            let mut out = Vec::with_capacity(values.len() * 8);
            let mut min = [f64::INFINITY; 3];
            let mut max = [f64::NEG_INFINITY; 3];
            for p in &values {
                for axis in 0..3 {
                    let q = (((p[axis] - offset[axis]) / scale[axis]) * 65535.0)
                        .round()
                        .clamp(0.0, 65535.0);
                    min[axis] = min[axis].min(q);
                    max[axis] = max[axis].max(q);
                    out.extend_from_slice(&(q as u16).to_le_bytes());
                }
                out.extend_from_slice(&[0, 0]);
            }
            Ok((out, Some((min, max))))
        }
        Attribute::Normal => {
            let values = read_floats(accessors, buffer_views, bin, target.accessor, 3)?;
            let mut out = Vec::with_capacity(values.len() * 4);
            for n in &values {
                out.extend_from_slice(&[byte(n[0]), byte(n[1]), byte(n[2]), 0]);
            }
            Ok((out, None))
        }
        Attribute::Tangent => {
            let values = read_floats(accessors, buffer_views, bin, target.accessor, 4)?;
            let mut out = Vec::with_capacity(values.len() * 4);
            for t in &values {
                let w = if t[3] < 0.0 { -127i8 } else { 127i8 };
                out.extend_from_slice(&[byte(t[0]), byte(t[1]), byte(t[2]), w as u8]);
            }
            Ok((out, None))
        }
    }
}

fn byte(v: f64) -> u8 {
    ((v.clamp(-1.0, 1.0) * 127.0).round() as i32).clamp(-127, 127) as i8 as u8
}

fn read_floats(
    accessors: &[Value],
    buffer_views: &[Value],
    bin: &[u8],
    accessor: usize,
    components: usize,
) -> Result<Vec<Vec<f64>>, String> {
    let acc = accessors
        .get(accessor)
        .ok_or("GLB accessor out of bounds")?;
    let view_index = acc
        .get("bufferView")
        .and_then(Value::as_u64)
        .ok_or("GLB accessor missing bufferView")? as usize;
    let view = buffer_views
        .get(view_index)
        .ok_or("GLB bufferView out of bounds")?;
    if view.get("buffer").and_then(Value::as_u64) != Some(0) {
        return Err("GLB bufferView is not in buffer 0".into());
    }
    let count = usize::try_from(acc.get("count").and_then(Value::as_u64).unwrap_or(0))
        .map_err(|_| "GLB accessor count overflow")?;
    let element = components
        .checked_mul(4)
        .ok_or("GLB element size overflow")?;
    let accessor_offset =
        usize::try_from(acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0))
            .map_err(|_| "GLB accessor offset overflow")?;
    let view_offset = usize::try_from(view.get("byteOffset").and_then(Value::as_u64).unwrap_or(0))
        .map_err(|_| "GLB bufferView offset overflow")?;
    let offset = view_offset
        .checked_add(accessor_offset)
        .ok_or("GLB accessor offset overflow")?;
    let stride = usize::try_from(
        view.get("byteStride")
            .and_then(Value::as_u64)
            .unwrap_or(element as u64),
    )
    .map_err(|_| "GLB accessor stride overflow")?;
    if stride < element {
        return Err("GLB accessor stride is smaller than its element".into());
    }
    let end = count
        .checked_sub(1)
        .and_then(|last| last.checked_mul(stride))
        .and_then(|span| offset.checked_add(span))
        .and_then(|last| last.checked_add(element));
    if count == 0 || end.is_none_or(|end| end > bin.len()) {
        return Err("GLB accessor slice out of bounds".into());
    }
    let mut values = Vec::with_capacity(count);
    for i in 0..count {
        let base = offset + i * stride;
        let mut value = Vec::with_capacity(components);
        for c in 0..components {
            let o = base + c * 4;
            value.push(f32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]) as f64);
        }
        values.push(value);
    }
    Ok(values)
}

fn apply_dequant_transform(
    node: &mut Value,
    offset: [f64; 3],
    scale: [f64; 3],
) -> Result<(), String> {
    if let Some(matrix) = node.get("matrix").and_then(Value::as_array) {
        if matrix.len() != 16 {
            return Err("GLB node matrix must have 16 values".into());
        }
        let m: Vec<f64> = matrix.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect();
        // Column-major M * Q with Q = translate(offset) * scale(scale).
        let q = [
            [scale[0], 0.0, 0.0, 0.0],
            [0.0, scale[1], 0.0, 0.0],
            [0.0, 0.0, scale[2], 0.0],
            [offset[0], offset[1], offset[2], 1.0],
        ];
        let mut out = [0.0f64; 16];
        for column in 0..4 {
            for row in 0..4 {
                out[column * 4 + row] = (0..4).map(|k| m[k * 4 + row] * q[column][k]).sum();
            }
        }
        node["matrix"] = json!(out.map(|v| v as f32));
        return Ok(());
    }

    let read3 = |key: &str, default: [f64; 3]| -> [f64; 3] {
        let mut out = default;
        if let Some(values) = node.get(key).and_then(Value::as_array) {
            for axis in 0..3 {
                out[axis] = values
                    .get(axis)
                    .and_then(Value::as_f64)
                    .unwrap_or(default[axis]);
            }
        }
        out
    };
    let translation = read3("translation", [0.0; 3]);
    let node_scale = read3("scale", [1.0; 3]);
    let mut rotation = [0.0f64, 0.0, 0.0, 1.0];
    if let Some(values) = node.get("rotation").and_then(Value::as_array) {
        for (axis, value) in rotation.iter_mut().enumerate() {
            *value = values.get(axis).and_then(Value::as_f64).unwrap_or(*value);
        }
    }
    let trs = Trs {
        translation,
        rotation,
        scale: node_scale,
    };
    let r = trs.rotation_mat3();
    let mut new_translation = [0.0f64; 3];
    let mut new_scale = [0.0f64; 3];
    for axis in 0..3 {
        new_translation[axis] = translation[axis]
            + (0..3)
                .map(|k| r[axis][k] * node_scale[k] * offset[k])
                .sum::<f64>();
        new_scale[axis] = node_scale[axis] * scale[axis];
    }
    node["translation"] = json!(new_translation.map(|v| v as f32));
    node["scale"] = json!(new_scale.map(|v| v as f32));
    Ok(())
}

fn add_extension(doc: &mut Value, key: &str) {
    let list = doc[key].as_array_mut().map(|list| {
        if !list.iter().any(|v| v.as_str() == Some(EXTENSION)) {
            list.push(json!(EXTENSION));
        }
    });
    if list.is_none() {
        doc[key] = json!([EXTENSION]);
    }
}

fn split_glb(glb: &[u8]) -> Result<(Value, Vec<u8>), String> {
    if glb.len() < 20 || &glb[0..4] != b"glTF" {
        return Err("not a binary glTF file".into());
    }
    let version = u32::from_le_bytes([glb[4], glb[5], glb[6], glb[7]]);
    if version != 2 {
        return Err(format!("unsupported GLB version {version} (expected 2)"));
    }
    let mut offset = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    while glb.len().saturating_sub(offset) >= 8 {
        let length = u32::from_le_bytes([
            glb[offset],
            glb[offset + 1],
            glb[offset + 2],
            glb[offset + 3],
        ]) as usize;
        let kind = u32::from_le_bytes([
            glb[offset + 4],
            glb[offset + 5],
            glb[offset + 6],
            glb[offset + 7],
        ]);
        offset += 8;
        let end = offset
            .checked_add(length)
            .ok_or("GLB chunk length overflow")?;
        if end > glb.len() {
            return Err("GLB chunk length out of bounds".into());
        }
        match kind {
            0x4E4F_534A => json_chunk = Some(&glb[offset..end]),
            0x004E_4942 => bin_chunk = Some(&glb[offset..end]),
            _ => {}
        }
        offset = end;
    }
    let json = serde_json::from_slice(json_chunk.ok_or("GLB missing JSON chunk")?)
        .map_err(|e| format!("GLB JSON parse: {e}"))?;
    let bin = bin_chunk.ok_or("GLB missing BIN chunk")?.to_vec();
    Ok((json, bin))
}

fn assemble_glb(doc: &Value, bin: &[u8]) -> Result<Vec<u8>, String> {
    let mut json = serde_json::to_vec(doc).map_err(|e| format!("GLB JSON: {e}"))?;
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let mut bin = bin.to_vec();
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    Ok(out)
}
