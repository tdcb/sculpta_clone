use sculta_core::import::read_obj_bytes;

const MAX_IMPORT_VERTS: usize = 200_000 * 3;

fn obj_with_vertex_records(count: usize) -> String {
    let mut input = String::new();
    for i in 0..count {
        match i {
            0 => input.push_str("v 0 0 0\n"),
            1 => input.push_str("v 1 0 0\n"),
            2 => input.push_str("v 0 1 0\n"),
            _ => input.push_str("v 0 0 0\n"),
        }
    }
    input.push_str("f 1 2 3\n");
    input
}

#[test]
fn obj_accepts_the_vertex_budget_boundary() {
    let mesh = read_obj_bytes(obj_with_vertex_records(MAX_IMPORT_VERTS).as_bytes())
        .expect("OBJ at the vertex budget boundary");
    assert_eq!(mesh.faces.len(), 1);
}

#[test]
fn obj_rejects_vertex_records_over_budget_even_when_unreferenced() {
    let input = obj_with_vertex_records(MAX_IMPORT_VERTS + 1);
    let error = read_obj_bytes(input.as_bytes()).expect_err("over-budget OBJ vertex records");
    assert!(error.contains("max vertex budget"), "{error}");
    assert!(error.contains(&MAX_IMPORT_VERTS.to_string()), "{error}");
}
