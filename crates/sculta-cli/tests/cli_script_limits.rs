//! `--script-limit` sets the deterministic Sculta-Pipe count budgets for one eval.

use std::io::Write;
use std::process::{Command, Stdio};

fn run(args: &[&str], stdin_data: &str) -> (i32, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sculta");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(stdin_data.as_bytes())
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait for sculta");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn script_limit_lowers_and_raises_count_budgets() {
    let (code, _, stderr) = run(
        &["eval", "--script-limit", "range=4", "-"],
        "[i for i in range(5)]\n",
    );
    assert_eq!(code, 1, "{stderr}");
    assert!(
        stderr.contains("range count (5) exceeds limit (4)"),
        "{stderr}"
    );

    // The same script passes once the local budget is raised past the default 512.
    let (code, _, stderr) = run(
        &["eval", "--script-limit", "range=600", "-"],
        "[i for i in range(600)]\n",
    );
    assert_eq!(code, 0, "{stderr}");

    // ... and the default still rejects it.
    let (code, _, stderr) = run(&["eval", "-"], "[i for i in range(600)]\n");
    assert_eq!(code, 1, "{stderr}");
    assert!(stderr.contains("exceeds limit (512)"), "{stderr}");
}

#[test]
fn script_limit_rejects_bad_keys_and_values() {
    let (code, _, stderr) = run(&["eval", "--script-limit", "bogus=1", "-"], "x = 1\n");
    assert_eq!(code, 2, "{stderr}");
    assert!(stderr.contains("unknown key 'bogus'"), "{stderr}");

    let (code, _, stderr) = run(&["eval", "--script-limit", "range=0", "-"], "x = 1\n");
    assert_eq!(code, 2, "{stderr}");
    assert!(stderr.contains("at least 1"), "{stderr}");

    let (code, _, stderr) = run(&["eval", "--script-limit", "range", "-"], "x = 1\n");
    assert_eq!(code, 2, "{stderr}");
    assert!(stderr.contains("expects KEY=N"), "{stderr}");
}
