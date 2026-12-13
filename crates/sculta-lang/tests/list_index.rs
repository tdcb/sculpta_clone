//! `xs[i]` reads one element of a list or tuple, counting from 0, with negative indices from
//! the end, and names the problem when the index or the value is wrong.
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

fn run(src: &str) -> Result<Scene, String> {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src)?;
    Ok(s)
}

fn scalar(src: &str) -> f64 {
    run(src)
        .unwrap_or_else(|e| panic!("{src}: {e}"))
        .get_scalar("v")
        .unwrap_or_else(|| panic!("{src}: no scalar v"))
}

fn err(src: &str) -> String {
    match run(src) {
        Ok(_) => panic!("expected an error for: {src}"),
        Err(e) => e,
    }
}

#[test]
fn reads_elements_of_lists_and_tuples() {
    for (src, want) in [
        ("xs = [10, 20, 30]\nv = xs[0]", 10.0),
        ("xs = [10, 20, 30]\nv = xs[2]", 30.0),
        ("xs = [10, 20, 30]\nv = xs[-1]", 30.0),
        ("xs = [10, 20, 30]\nv = xs[-3]", 10.0),
        ("xs = [10, 20, 30]\nv = xs[1 + 1] * 2", 60.0),
        ("xs = [10, 20, 30]\nv = -xs[1]", -20.0),
        ("p = (1, 2, 3)\nv = p[1]", 2.0),
        ("pts = [(0, 1), (2, 3)]\nv = pts[1][0]", 2.0),
        ("v = [(0, 1), (2, 3)][0][1]", 1.0),
        ("v = [i * i for i in range(5)][3]", 9.0),
        ("def second(xs) = xs[1]\nv = second([4, 5, 6])", 5.0),
    ] {
        assert_eq!(scalar(src), want, "{src}");
    }
}

#[test]
fn an_element_can_be_a_point_or_a_mesh() {
    let s = run("pts = [(0, 0, 0), (5, 0, 0)]\nb = box(1, 1, 1, at=pts[1])").unwrap();
    let bb = s.get_part("b").unwrap().aabb();
    assert_eq!((bb.min.x, bb.max.x), (4.5, 5.5));
    let s = run("parts = [box(1, 1, 1), sphere(1)]\nb = parts[0]").unwrap();
    assert_eq!(s.get_part("b").unwrap().aabb().max.x, 0.5);
}

#[test]
fn bad_indices_name_the_problem() {
    for (src, want) in [
        (
            "xs = [1, 2]\nv = xs[2]",
            "line 2: index: 2 is out of range for 2 items",
        ),
        (
            "xs = [1, 2]\nv = xs[-3]",
            "line 2: index: -3 is out of range for 2 items",
        ),
        ("v = [][0]", "line 1: index: 0 is out of range for 0 items"),
        (
            "xs = [1, 2]\nv = xs[0.5]",
            "line 2: index: expected a whole number, got 0.5",
        ),
        (
            "xs = [1, 2]\nv = xs[\"a\"]",
            "line 2: index: expected number",
        ),
        (
            "n = 3\nv = n[0]",
            "line 2: index: expected a list or tuple before '['",
        ),
    ] {
        assert_eq!(err(src), want, "{src}");
    }
}
