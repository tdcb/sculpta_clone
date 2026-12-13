//! Integration tests for `sculta render --camera-path <path.json> --out-dir <dir>`.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "sculta_camera_path_{tag}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_sculta(args: &[&str], stdin_data: &str) -> (i32, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sculta binary");
    if let Some(mut stdin) = child.stdin.take() {
        match stdin.write_all(stdin_data.as_bytes()) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
            Err(e) => panic!("write stdin to sculta: {e}"),
        }
    }
    let out = child.wait_with_output().expect("wait for sculta");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn png_dimensions(bytes: &[u8]) -> (u32, u32) {
    assert!(bytes.len() >= 24, "PNG too short: {}", bytes.len());
    assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n", "invalid PNG signature");
    assert_eq!(&bytes[12..16], b"IHDR", "missing IHDR chunk");
    let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    (w, h)
}

#[test]
fn three_frame_orbit_path_renders_distinct_valid_pngs_and_json_output() {
    let tmp = TempDir::new("orbit");
    let cam_path = tmp.path().join("path.json");
    let out_dir = tmp.path().join("frames");

    let frames_json = serde_json::json!([
        {"eye": [0.0, -5.0, 1.5], "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "width": 160, "height": 120, "fov_y_degrees": 45.0},
        {"eye": [4.0, -3.0, 2.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "width": 160, "height": 120, "fov_y_degrees": 45.0},
        {"eye": [2.0,  4.0, 3.0], "target": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "width": 160, "height": 120, "fov_y_degrees": 45.0}
    ]);
    fs::write(
        &cam_path,
        serde_json::to_vec(&frames_json).expect("serialize path"),
    )
    .expect("write path.json");

    let script = "a = box(2, 1, 1) | move(0.5, 0, 0)\n";
    let (code, stdout, stderr) = run_sculta(
        &[
            "render",
            "--camera-path",
            cam_path.to_str().expect("path str"),
            "--out-dir",
            out_dir.to_str().expect("out_dir str"),
            "-",
        ],
        script,
    );
    assert_eq!(code, 0, "stderr={stderr}");
    assert!(stderr.is_empty(), "unexpected stderr: {stderr}");
    assert!(stdout.contains("OK ["), "expected obs.text in stdout: {stdout}");
    assert!(
        stdout.contains("3 frame") && stdout.contains(out_dir.to_str().expect("out_dir str")),
        "expected frame count and output dir in stdout: {stdout}"
    );

    let f0 = fs::read(out_dir.join("frame_0000.png")).expect("read frame 0");
    let f1 = fs::read(out_dir.join("frame_0001.png")).expect("read frame 1");
    let f2 = fs::read(out_dir.join("frame_0002.png")).expect("read frame 2");
    assert!(!out_dir.join("frame_0003.png").exists());

    assert_eq!(png_dimensions(&f0), (160, 120));
    assert_eq!(png_dimensions(&f1), (160, 120));
    assert_eq!(png_dimensions(&f2), (160, 120));
    assert_ne!(f0, f1, "orbiting views must produce distinct PNG bytes");
    assert_ne!(f1, f2, "panning views must produce distinct PNG bytes");
    assert_ne!(f0, f2, "first and third views must produce distinct PNG bytes");

    let out_dir_json = tmp.path().join("frames_json");
    let (code_j, stdout_j, stderr_j) = run_sculta(
        &[
            "render",
            "--json",
            "--camera-path",
            cam_path.to_str().expect("path str"),
            "--out-dir",
            out_dir_json.to_str().expect("out_dir_json str"),
            "-",
        ],
        script,
    );
    assert_eq!(code_j, 0, "stderr={stderr_j}");
    assert!(stderr_j.is_empty(), "unexpected stderr: {stderr_j}");
    let val: serde_json::Value = serde_json::from_str(&stdout_j).expect("valid JSON stdout");
    assert_eq!(val["ok"], true);
    assert_eq!(val["frames"], 3);
    assert_eq!(val["out_dir"], out_dir_json.to_str().expect("out_dir_json str"));
    assert!(val["text"].as_str().is_some_and(|s| s.contains("OK [")));
    assert_eq!(
        png_dimensions(&fs::read(out_dir_json.join("frame_0002.png")).expect("json frame 2")),
        (160, 120)
    );

    // Shorter rerender into an existing populated frames dir must fail without overwriting or leaving stale frames.
    let single_path = tmp.path().join("single.json");
    let single_json = serde_json::json!([
        {"eye": [1.0, -5.0, 2.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "width": 160, "height": 120, "fov_y_degrees": 45.0}
    ]);
    fs::write(
        &single_path,
        serde_json::to_vec(&single_json).expect("serialize single"),
    )
    .expect("write single.json");
    let (code_stale, _, stderr_stale) = run_sculta(
        &[
            "render",
            "--camera-path",
            single_path.to_str().expect("single_path str"),
            "--out-dir",
            out_dir.to_str().expect("out_dir str"),
            "-",
        ],
        script,
    );
    assert_eq!(code_stale, 1, "expected exit 1 on existing frames dir");
    assert!(
        stderr_stale.contains("numbered frames"),
        "expected numbered frames error: {stderr_stale}"
    );
    assert_eq!(fs::read(out_dir.join("frame_0000.png")).expect("f0 intact"), f0);
    assert_eq!(fs::read(out_dir.join("frame_0002.png")).expect("f2 intact"), f2);
}

#[test]
fn multipart_scene_flag_renders_all_parts_across_frames() {
    let tmp = TempDir::new("scene");
    let cam_path = tmp.path().join("path.json");
    let single_dir = tmp.path().join("single");
    let scene_dir = tmp.path().join("scene");

    let frames_json = serde_json::json!([
        {"eye": [0.0, -6.0, 2.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "width": 128, "height": 128, "ortho_height": 6.0},
        {"eye": [6.0, -2.0, 2.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "width": 128, "height": 128, "ortho_height": 6.0}
    ]);
    fs::write(
        &cam_path,
        serde_json::to_vec(&frames_json).expect("serialize path"),
    )
    .expect("write path.json");

    let script = "\
        base = box(3, 3, 0.5) | move(-1.5, 0, 0)\n\
        pin = box(0.4, 0.4, 1.0) | move(1.5, 0, 0)\n\
    ";

    let (code_single, _, stderr_single) = run_sculta(
        &[
            "render",
            "--camera-path",
            cam_path.to_str().expect("path str"),
            "--out-dir",
            single_dir.to_str().expect("single dir"),
            "-",
        ],
        script,
    );
    assert_eq!(code_single, 0, "stderr={stderr_single}");
    assert!(
        stderr_single.contains("NOTE:") && stderr_single.contains("--scene"),
        "expected multi-part hint without --scene: {stderr_single}"
    );

    let (code_scene, _, stderr_scene) = run_sculta(
        &[
            "render",
            "--scene",
            "--camera-path",
            cam_path.to_str().expect("path str"),
            "--out-dir",
            scene_dir.to_str().expect("scene dir"),
            "-",
        ],
        script,
    );
    assert_eq!(code_scene, 0, "stderr={stderr_scene}");
    assert!(stderr_scene.is_empty(), "unexpected stderr: {stderr_scene}");

    for idx in ["frame_0000.png", "frame_0001.png"] {
        let s_bytes = fs::read(single_dir.join(idx)).expect("single frame");
        let a_bytes = fs::read(scene_dir.join(idx)).expect("scene frame");
        assert_eq!(png_dimensions(&s_bytes), (128, 128));
        assert_eq!(png_dimensions(&a_bytes), (128, 128));
        assert_ne!(
            s_bytes, a_bytes,
            "--scene must include all parts in {idx}"
        );
    }
}

#[test]
fn invalid_camera_paths_fail_atomically_without_creating_partial_frames() {
    let tmp = TempDir::new("invalid");
    let script = "a = box(1, 1, 1)\n";

    let valid_frame = serde_json::json!({
        "eye": [0.0, -5.0, 1.0],
        "target": [0.0, 0.0, 0.0],
        "up": [0.0, 0.0, 1.0],
        "width": 120,
        "height": 120,
        "fov_y_degrees": 45.0
    });

    let too_many: Vec<serde_json::Value> = std::iter::repeat_n(valid_frame.clone(), 1001).collect();
    let cases: Vec<(&str, String)> = vec![
        ("bad_json", "{not valid json".into()),
        ("empty_array", "[]".into()),
        (
            "invalid_second_frame",
            serde_json::json!([
                valid_frame,
                {
                    "eye": [3.0, -4.0, 2.0],
                    "target": [0.0, 0.0, 0.0],
                    "up": [0.0, 0.0, 1.0],
                    "width": 120,
                    "height": 120,
                    "fov_y_degrees": 0.0
                }
            ])
            .to_string(),
        ),
        (
            "unknown_field",
            serde_json::json!([
                {
                    "eye": [3.0, -4.0, 2.0],
                    "target": [0.0, 0.0, 0.0],
                    "up": [0.0, 0.0, 1.0],
                    "width": 120,
                    "height": 120,
                    "fov_y_degrees": 45.0,
                    "extra": 1
                }
            ])
            .to_string(),
        ),
        (
            "too_many_frames",
            serde_json::Value::Array(too_many).to_string(),
        ),
    ];

    for (name, payload) in cases {
        let cam_path = tmp.path().join(format!("{name}.json"));
        fs::write(&cam_path, payload).expect("write bad camera path");

        // Fresh existing output dir must remain empty (no partial frame_0000.png).
        let existing_out = tmp.path().join(format!("existing_{name}"));
        fs::create_dir_all(&existing_out).expect("create fresh out dir");
        let (code, _, stderr) = run_sculta(
            &[
                "render",
                "--camera-path",
                cam_path.to_str().expect("cam_path"),
                "--out-dir",
                existing_out.to_str().expect("existing_out"),
                "-",
            ],
            script,
        );
        assert_eq!(code, 1, "{name}: expected exit 1, stderr={stderr}");
        assert!(
            !existing_out.join("frame_0000.png").exists(),
            "{name}: must not leave partial frame_0000.png"
        );
        assert_eq!(
            fs::read_dir(&existing_out).expect("read_dir").count(),
            0,
            "{name}: output dir must stay empty"
        );

        // Non-existent output dir must not even be created on preflight failure.
        let uncreated_out = tmp.path().join(format!("uncreated_{name}"));
        let (code2, _, stderr2) = run_sculta(
            &[
                "render",
                "--camera-path",
                cam_path.to_str().expect("cam_path"),
                "--out-dir",
                uncreated_out.to_str().expect("uncreated_out"),
                "-",
            ],
            script,
        );
        assert_eq!(code2, 1, "{name}: expected exit 1, stderr={stderr2}");
        assert!(
            !uncreated_out.exists(),
            "{name}: must not create output dir on preflight failure"
        );
    }
}

#[test]
fn conflicting_and_misplaced_flags_exit_2() {
    let tmp = TempDir::new("flags");
    let cam = tmp.path().join("cam.json");
    let path = tmp.path().join("path.json");
    let out_dir = tmp.path().join("frames");
    let out_png = tmp.path().join("preview.png");
    let cam_s = cam.to_str().expect("cam str");
    let path_s = path.to_str().expect("path str");
    let dir_s = out_dir.to_str().expect("dir str");
    let png_s = out_png.to_str().expect("png str");

    let cases: &[&[&str]] = &[
        &["render", "--camera", cam_s, "--camera-path", path_s, "--out-dir", dir_s, "-"],
        &["render", "--camera-path", path_s, "-"],
        &["render", "--out-dir", dir_s, "-"],
        &["render", "--camera-path", path_s, "--out-dir", dir_s, "--out", png_s, "-"],
        &["render", "--camera-path", path_s, "--out-dir", dir_s, "--view", "iso", "-"],
        &["render", "--camera-path", path_s, "--out-dir", dir_s, "--size", "256", "-"],
        &["render", "--camera-path"],
        &["render", "--out-dir"],
        &["render", "--camera-path", "--scene", "--out-dir", dir_s, "-"],
        &["render", "--camera-path", path_s, "--out-dir", "--scene", "-"],
        &["eval", "--camera-path", path_s, "--out-dir", dir_s, "-"],
        &["eval", "--out-dir", dir_s, "-"],
    ];

    for args in cases {
        let (code, _, stderr) = run_sculta(args, "a = box(1, 1, 1)\n");
        assert_eq!(code, 2, "{args:?} should exit 2, stderr={stderr}");
    }
}
