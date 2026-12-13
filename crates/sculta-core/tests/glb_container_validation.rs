use sculta_core::import::read_glb_bytes;
use serde_json::{json, Value};

fn triangle_doc_and_bin() -> (Value, Vec<u8>) {
    let doc = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 6}
        ],
        "buffers": [{"byteLength": 42}]
    });
    let mut bin = Vec::new();
    for value in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        bin.extend_from_slice(&value.to_le_bytes());
    }
    for value in [0u16, 1, 2] {
        bin.extend_from_slice(&value.to_le_bytes());
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    (doc, bin)
}

fn triangle_glb() -> Vec<u8> {
    let (doc, bin) = triangle_doc_and_bin();
    assemble_glb(&doc, &bin)
}

fn assemble_glb(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut json = serde_json::to_vec(doc).expect("serialize glTF JSON");
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&u32::try_from(total).expect("GLB length").to_le_bytes());
    out.extend_from_slice(
        &u32::try_from(json.len())
            .expect("JSON length")
            .to_le_bytes(),
    );
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(&u32::try_from(bin.len()).expect("BIN length").to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(bin);
    out
}

fn set_declared_len(bytes: &mut [u8], len: u32) {
    bytes[8..12].copy_from_slice(&len.to_le_bytes());
}

#[test]
fn valid_triangle_glb_is_the_control() {
    let mesh = read_glb_bytes(&triangle_glb()).expect("valid control GLB");
    assert_eq!(mesh.faces.len(), 1);
}

#[test]
fn rejects_declared_length_smaller_than_file() {
    let mut bytes = triangle_glb();
    let actual = bytes.len() as u32;
    set_declared_len(&mut bytes, actual - 4);
    let error = read_glb_bytes(&bytes).expect_err("truncated declared length must be rejected");
    assert!(error.contains("length"), "{error}");
}

#[test]
fn rejects_declared_length_larger_than_file() {
    let mut bytes = triangle_glb();
    let actual = bytes.len() as u32;
    set_declared_len(&mut bytes, actual + 4);
    let error = read_glb_bytes(&bytes).expect_err("oversized declared length must be rejected");
    assert!(error.contains("length"), "{error}");
}

#[test]
fn rejects_trailing_bytes_outside_chunks() {
    let mut bytes = triangle_glb();
    bytes.extend_from_slice(&[0, 0, 0]);
    let len = bytes.len() as u32;
    set_declared_len(&mut bytes, len);
    let error = read_glb_bytes(&bytes).expect_err("trailing partial chunk header must be rejected");
    assert!(error.contains("trailing"), "{error}");
}

#[test]
fn rejects_non_scalar_index_accessor() {
    let (mut doc, bin) = triangle_doc_and_bin();
    doc["accessors"][1]["type"] = json!("VEC2");
    let error = read_glb_bytes(&assemble_glb(&doc, &bin))
        .expect_err("a VEC2 index accessor must not be read as packed scalars");
    assert!(error.contains("SCALAR"), "{error}");
}

#[test]
fn rejects_non_vec3_position_accessor() {
    let (mut doc, bin) = triangle_doc_and_bin();
    doc["accessors"][0]["type"] = json!("VEC4");
    let error = read_glb_bytes(&assemble_glb(&doc, &bin))
        .expect_err("a VEC4 POSITION accessor must not be read as VEC3");
    assert!(error.contains("VEC3"), "{error}");
}

#[test]
fn rejects_triangle_index_count_not_divisible_by_three() {
    let (mut doc, mut bin) = triangle_doc_and_bin();
    doc["accessors"][1]["count"] = json!(4);
    doc["bufferViews"][1]["byteLength"] = json!(8);
    doc["buffers"][0]["byteLength"] = json!(44);
    bin.extend_from_slice(&0u16.to_le_bytes());
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let error = read_glb_bytes(&assemble_glb(&doc, &bin))
        .expect_err("a partial triangle must not be silently dropped");
    assert!(error.contains("multiple of 3"), "{error}");
}

#[test]
fn rejects_non_indexed_triangle_with_partial_vertex_triplet() {
    let (mut doc, bin) = triangle_doc_and_bin();
    doc["meshes"][0]["primitives"][0]
        .as_object_mut()
        .expect("primitive")
        .remove("indices");
    doc["accessors"][0]["count"] = json!(4);
    doc["bufferViews"][0]["byteLength"] = json!(48);
    doc["buffers"][0]["byteLength"] = json!(54);
    let mut bin = bin;
    bin.extend_from_slice(&[0.0f32, 0.0, 0.0].map(f32::to_le_bytes).concat());
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let error = read_glb_bytes(&assemble_glb(&doc, &bin))
        .expect_err("a partial non-indexed triangle must not be silently dropped");
    assert!(error.contains("multiple of 3"), "{error}");
}
