use sculta_core::import::read_obj_bytes;

const VALID_TRIANGLE: &str = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";

#[test]
fn valid_triangle_is_the_control() {
    let mesh = read_obj_bytes(VALID_TRIANGLE.as_bytes()).expect("valid OBJ triangle");
    assert_eq!(mesh.faces.len(), 1);
}

#[test]
fn rejects_incomplete_faces_instead_of_silently_dropping_them() {
    let mut silently_accepted = Vec::new();
    for malformed in [
        "f\n",
        "f 1\n",
        "f 1 2\n",
        "f 1 2 # truncated by comment\n",
        "f / 1 2\n",
    ] {
        let input = format!("{VALID_TRIANGLE}{malformed}");
        match read_obj_bytes(input.as_bytes()) {
            Ok(_) => silently_accepted.push(malformed),
            Err(error) => assert!(error.contains("at least 3"), "{malformed:?}: {error}"),
        }
    }
    assert!(
        silently_accepted.is_empty(),
        "malformed OBJ faces were silently accepted: {silently_accepted:?}"
    );
}

#[test]
fn face_arity_structured_cases_match_the_obj_grammar() {
    for arity in 0..=8 {
        let mut input = VALID_TRIANGLE.to_owned();
        input.push('f');
        for i in 0..arity {
            let index = i % 3 + 1;
            match i % 3 {
                0 => input.push_str(&format!(" {index}")),
                1 => input.push_str(&format!(" {index}/1/1")),
                _ => input.push_str(&format!(" {index}//1")),
            }
        }
        input.push('\n');
        let result = read_obj_bytes(input.as_bytes());
        if arity < 3 {
            assert!(result.is_err(), "face arity {arity} must be rejected");
        } else {
            assert!(result.is_ok(), "face arity {arity} should remain valid");
        }
    }
}
