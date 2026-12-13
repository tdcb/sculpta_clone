//! Integration tests for `sculta-animate` (PNG sequences, raw RGB24 determinism,
//! atomic MP4 replacement & mock FFmpeg error handling, strict mode, and CLI validation).
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn run_bin_bytes(args: &[&str], stdin_data: &str) -> (i32, Vec<u8>, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_sculta-animate"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sculta-animate binary");
    if let Err(e) = child.stdin.as_mut().expect("stdin").write_all(stdin_data.as_bytes()) {
        assert_eq!(e.kind(), std::io::ErrorKind::BrokenPipe, "{e}");
    }
    let out = child.wait_with_output().expect("wait output");
    (
        out.status.code().unwrap_or(-1),
        out.stdout,
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn run_bin(args: &[&str], stdin_data: &str) -> (i32, String, String) {
    let (code, stdout, stderr) = run_bin_bytes(args, stdin_data);
    (code, String::from_utf8_lossy(&stdout).into_owned(), stderr)
}

fn tmp_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "sculta_animate_test_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn write_file(path: &Path, body: &str) {
    fs::write(path, body).expect("write test file");
}

#[test]
fn render_png_range_and_orbit_dry_run_reports_planned_and_zero_rendered() {
    let root = tmp_dir("png_dry");
    let script = "base = box(1, 1, 1)\narm = box(0.2, 1.0, 0.2) | move(0, 0.5, 0.5)\n";
    let kf_json = root.join("kf.json");
    let frames_dir = root.join("frames");
    write_file(
        &kf_json,
        r#"{
            "fps": 24,
            "frames": 5,
            "width": 96,
            "height": 64,
            "ssaa": 1,
            "camera": {
                "path": "catmull_rom",
                "keyframes": [
                    { "frame": 0, "eye": [3, -4, 2], "target": [0, 0, 0.3], "fov_y_degrees": 40, "ease": "smooth" },
                    { "frame": 2, "eye": [0, -4.5, 2.2], "target": [0, 0, 0.3], "ease": "smooth" },
                    { "frame": 4, "eye": [-3, -4, 2], "target": [0, 0, 0.3] }
                ]
            },
            "tracks": {
                "arm": {
                    "pivot": [0, 0, 0.5],
                    "keyframes": [
                        { "frame": 0, "rotate_deg": [0, 0, -30] },
                        { "frame": 4, "rotate_deg": [0, 0, 30] }
                    ]
                }
            }
        }"#,
    );

    let (code, stdout, stderr) = run_bin(
        &[
            "render",
            "--anim",
            kf_json.to_str().expect("utf8"),
            "--frames-dir",
            frames_dir.to_str().expect("utf8"),
            "--range",
            "1..=3",
            "--jobs",
            "2",
            "--json",
            "-",
        ],
        script,
    );
    assert_eq!(code, 0, "stderr: {stderr}\nstdout: {stdout}");
    let val: serde_json::Value = serde_json::from_str(&stdout).expect("parse json");
    assert_eq!(val["ok"], true);
    assert_eq!(val["planned_frames"], 3);
    assert_eq!(val["rendered_frames"], 3);
    assert_eq!(val["range"], serde_json::json!([1, 4]));
    assert_eq!(val["boolean_approximate"], false);

    for idx in 1..=3 {
        let png = fs::read(frames_dir.join(format!("frame_{idx:06}.png"))).expect("read png");
        assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png[16..24], &[0, 0, 0, 96, 0, 0, 0, 64]);
    }
    assert!(!frames_dir.join("frame_000000.png").exists());
    assert!(!frames_dir.join("frame_000004.png").exists());

    // Dry-run must report rendered_frames = 0 and planned_frames = 60.
    let orbit_json = root.join("orbit.json");
    write_file(
        &orbit_json,
        r#"{
            "fps": 30,
            "frames": 60,
            "width": 1280,
            "height": 720,
            "camera": {
                "orbit": {
                    "center": [0, 0, 0.3],
                    "radius": 5.0,
                    "azimuth_start_deg": 0,
                    "azimuth_end_deg": 360,
                    "elevation_deg": 24,
                    "loop_seamless": true,
                    "fov_y_degrees": 38
                }
            }
        }"#,
    );
    let (code, stdout, stderr) = run_bin(
        &[
            "render",
            "--anim",
            orbit_json.to_str().expect("utf8"),
            "--dry-run",
            "--json",
            "-",
        ],
        script,
    );
    assert_eq!(code, 0, "stderr: {stderr}\nstdout: {stdout}");
    let val: serde_json::Value = serde_json::from_str(&stdout).expect("parse json");
    assert_eq!(val["dry_run"], true);
    assert_eq!(val["total_frames"], 60);
    assert_eq!(val["planned_frames"], 60);
    assert_eq!(val["rendered_frames"], 0);
    assert_eq!(val["parts"], 2);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn raw_stdout_determinism_across_worker_counts_and_ranged_slice_equivalence() {
    let root = tmp_dir("det");
    let script = "base = box(1, 1, 1)\narm = box(0.2, 1.0, 0.2) | move(0, 0.5, 0.5)\n";
    let anim_json = root.join("anim.json");
    write_file(
        &anim_json,
        r#"{
            "fps": 24,
            "frames": 6,
            "width": 64,
            "height": 48,
            "ssaa": 2,
            "camera": {
                "keyframes": [
                    { "frame": 0, "eye": [2, -5, 1], "target": [0, 0, 0], "fov_y_degrees": 40, "ease": "smooth" },
                    { "frame": 2, "eye": [0, -5, 1.5], "target": [0, 0, 0], "ease": "hold" },
                    { "frame": 3, "eye": [-3, -6, 2], "target": [0, 0, 0], "fov_y_degrees": 50, "ease": "smooth" },
                    { "frame": 5, "eye": [-1, -6, 2], "target": [0, 0, 0] }
                ]
            },
            "tracks": {
                "arm": {
                    "pivot": [0, 0, 0.5],
                    "keyframes": [
                        { "frame": 0, "rotate_deg": [0, 0, 0], "ease": "smooth" },
                        { "frame": 3, "rotate_deg": [0, 0, 45], "ease": "smooth" },
                        { "frame": 5, "rotate_deg": [0, 0, 90] }
                    ]
                }
            }
        }"#,
    );

    let (c1, bytes_j1, err1) = run_bin_bytes(
        &[
            "render",
            "--anim",
            anim_json.to_str().expect("utf8"),
            "--raw-stdout",
            "--jobs",
            "1",
            "-",
        ],
        script,
    );
    assert_eq!(c1, 0, "j1 err: {err1}");
    let frame_bytes = 64 * 48 * 3;
    assert_eq!(bytes_j1.len(), 6 * frame_bytes);

    let (c4, bytes_j4, err4) = run_bin_bytes(
        &[
            "render",
            "--anim",
            anim_json.to_str().expect("utf8"),
            "--raw-stdout",
            "--jobs",
            "4",
            "-",
        ],
        script,
    );
    assert_eq!(c4, 0, "j4 err: {err4}");
    assert_eq!(bytes_j1, bytes_j4, "persistent multi-worker render must match single-worker bit-for-bit");

    let (cr, bytes_slice, err_r) = run_bin_bytes(
        &[
            "render",
            "--anim",
            anim_json.to_str().expect("utf8"),
            "--raw-stdout",
            "--range",
            "2..5",
            "--jobs",
            "2",
            "-",
        ],
        script,
    );
    assert_eq!(cr, 0, "range err: {err_r}");
    assert_eq!(bytes_slice, &bytes_j1[2 * frame_bytes..5 * frame_bytes]);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn cli_usage_validation_json_consistency_and_encoder_flag_conflicts() {
    let (code, stdout, stderr) = run_bin(&["render", "--help"], "");
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("sculta-animate render"), "{stdout}");
    assert!(stdout.contains("33177600"), "{stdout}");

    let root = tmp_dir("val");
    let script = "base = box(1, 1, 1)\n";
    let anim_json = root.join("anim.json");
    write_file(
        &anim_json,
        r#"{
            "fps": 24, "frames": 4, "width": 64, "height": 64,
            "camera": { "orbit": { "center": [0, 0, 0], "radius": 4, "fov_y_degrees": 40 } }
        }"#,
    );
    let anim = anim_json.to_str().expect("utf8");
    let mp4 = root.join("out.mp4");
    let mp4_s = mp4.to_str().expect("utf8");

    let cases: &[(&[&str], &str)] = &[
        (&["render", "--json", "-"], "requires `--anim"),
        (&["render", "--anim", anim, "--width", "0", "--dry-run", "--json", "-"], "invalid --width"),
        (&["render", "--anim", anim, "--width", "4097", "--dry-run", "--json", "-"], "invalid --width"),
        (&["render", "--anim", anim, "--ssaa", "3", "--dry-run", "--json", "-"], "invalid --ssaa"),
        (&["render", "--anim", anim, "--jobs", "0", "--dry-run", "--json", "-"], "invalid --jobs"),
        (&["render", "--anim", anim, "--out", mp4_s, "--codec", "vp9", "--dry-run", "--json", "-"], "unknown --codec"),
        (&["render", "--anim", anim, "--range", "10..12", "--dry-run", "--json", "-"], "outside 0..4"),
        (&["render", "--anim", anim, "--width", "65", "--out", mp4_s, "--dry-run", "--json", "-"], "even width"),
        (&["render", "--anim", anim, "--out", mp4_s, "--crf", "18", "--bitrate", "10M", "--dry-run", "--json", "-"], "cannot be combined"),
        (&["render", "--anim", anim, "--out", mp4_s, "--codec", "h264_videotoolbox", "--preset", "fast", "--dry-run", "--json", "-"], "only supported with --codec libx264"),
        (&["render", "--anim", anim, "--crf", "18", "--dry-run", "--json", "-"], "require `--out"),
        (&["render", "--anim", anim, "--frames-dir", "", "--dry-run", "--json", "-"], "non-empty"),
        (&["render", "--anim", anim, "--out", "bad.avi", "--dry-run", "--json", "-"], "expects a .mp4"),
        (&["render", "--anim", anim, "--out", mp4_s, "--preset", "not_a_preset", "--dry-run", "--json", "-"], "invalid --preset"),
        (&["render", "--anim", anim, "--out", mp4_s, "--bitrate", "-10M", "--dry-run", "--json", "-"], "invalid --bitrate"),
    ];

    for (args, needle) in cases {
        let (code, stdout, stderr) = run_bin(args, script);
        assert_eq!(code, 2, "args={args:?} stderr={stderr} stdout={stdout}");
        let val: serde_json::Value =
            serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("args={args:?} non-json stdout '{stdout}': {e}"));
        assert_eq!(val["ok"], false, "args={args:?}");
        let err_msg = val["error"].as_str().unwrap_or("");
        assert!(err_msg.contains(needle), "args={args:?} expected '{needle}' in '{err_msg}'");
    }

    // --raw-stdout cannot combine with --json.
    let (code, _, _) = run_bin(&["render", "--anim", anim, "--raw-stdout", "--json", "-"], script);
    assert_eq!(code, 2);

    // Partial override (--ssaa 2) and full override (--width 4096 --height 2160 --ssaa 2) both exit 2.
    let wide_json = root.join("wide4k.json");
    write_file(
        &wide_json,
        r#"{
            "fps": 24, "frames": 2, "width": 4096, "height": 2160, "ssaa": 1,
            "camera": { "orbit": { "center": [0, 0, 0], "radius": 4, "fov_y_degrees": 40 } }
        }"#,
    );
    let wide = wide_json.to_str().expect("utf8");
    for args in [
        vec!["render", "--anim", wide, "--ssaa", "2", "--dry-run", "--json", "-"],
        vec![
            "render", "--anim", wide, "--width", "4096", "--height", "2160", "--ssaa", "2",
            "--dry-run", "--json", "-",
        ],
    ] {
        let (code, stdout, stderr) = run_bin(&args, script);
        assert_eq!(code, 2, "args={args:?} stderr={stderr} stdout={stdout}");
        let val: serde_json::Value = serde_json::from_str(&stdout).expect("parse json");
        assert_eq!(val["ok"], false);
        assert!(val["error"].as_str().unwrap_or("").contains("render budget"));
    }

    // Missing explicit --ffmpeg binary exits 1 with JSON.
    let (code, stdout, _) = run_bin(
        &[
            "render",
            "--anim",
            anim,
            "--out",
            mp4_s,
            "--ffmpeg",
            "sculta_nonexistent_ffmpeg_xyz",
            "--json",
            "-",
        ],
        script,
    );
    assert_eq!(code, 1, "stdout: {stdout}");
    let val: serde_json::Value = serde_json::from_str(&stdout).expect("parse json");
    assert_eq!(val["ok"], false);
    assert!(val["error"].as_str().unwrap_or("").contains("was not found"));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn strict_failure_writes_nothing_and_consumed_helpers_emit_note() {
    let root = tmp_dir("strict");
    let anim_json = root.join("anim.json");
    let frames_dir = root.join("should_not_exist");
    write_file(
        &anim_json,
        r#"{
            "fps": 24, "frames": 2, "width": 32, "height": 32,
            "camera": { "orbit": { "center": [0, 0, 0], "radius": 4, "fov_y_degrees": 40 } }
        }"#,
    );
    let anim = anim_json.to_str().expect("utf8");

    // Perturbed Boolean rejected under default --strict with exit 3 and zero outputs written.
    const PERTURBED_CORNER: &str =
        "p=box(2,2,2)|add(box(1,1,1)|rot(0,0,0.0000001),at=(1.499999,1,1.5))\n";
    let (code, stdout, _) = run_bin(
        &[
            "render",
            "--anim",
            anim,
            "--frames-dir",
            frames_dir.to_str().expect("utf8"),
            "--json",
            "-",
        ],
        PERTURBED_CORNER,
    );
    assert_eq!(code, 3, "strict perturbed Boolean must exit 3: {stdout}");
    assert!(!frames_dir.exists(), "must not create output dir when strict fails");
    let val: serde_json::Value = serde_json::from_str(&stdout).expect("parse strict json");
    assert_eq!(val["ok"], false);
    assert!(
        val["error"]
            .as_str()
            .is_some_and(|e| e.contains("SCULTA_BOOLEAN_APPROXIMATE")),
        "{val}"
    );

    // Permissive --no-strict preserves boolean_approximate and SCULTA_BOOLEAN_APPROXIMATE warning.
    let (code, stdout, stderr) = run_bin(
        &["render", "--no-strict", "--anim", anim, "--dry-run", "--json", "-"],
        PERTURBED_CORNER,
    );
    assert_eq!(code, 0, "stderr: {stderr}\nstdout: {stdout}");
    let val: serde_json::Value = serde_json::from_str(&stdout).expect("parse permissive json");
    assert_eq!(val["ok"], true);
    assert_eq!(val["boolean_approximate"], true);
    assert!(
        val["warnings"]
            .as_array()
            .is_some_and(|w| w.iter().any(|s| s.as_str().is_some_and(|m| m.contains("SCULTA_BOOLEAN_APPROXIMATE")))),
        "{val}"
    );

    // Consumed helper part emits NOTE on stderr.
    let helper_script = "cutter = box(0.4, 0.4, 2)\nbody = box(1, 1, 1) | sub(cutter)\n";
    let (code, stdout, stderr) = run_bin(
        &["render", "--anim", anim, "--dry-run", "--json", "-"],
        helper_script,
    );
    assert_eq!(code, 0, "stderr: {stderr}\nstdout: {stdout}");
    assert!(stderr.contains("consumed helper"), "expected helper NOTE, got: {stderr}");
    let _ = fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn atomic_mp4_preserves_existing_file_on_failure_and_handles_dash_output_and_stderr_tail() {
    use std::os::unix::fs::PermissionsExt;

    let root = tmp_dir("ffmpeg_mock");
    let script = "base = box(1, 1, 1)\n";
    let anim_json = root.join("anim.json");
    write_file(
        &anim_json,
        r#"{
            "fps": 24, "frames": 3, "width": 64, "height": 48,
            "camera": { "orbit": { "center": [0, 0, 0], "radius": 4, "fov_y_degrees": 40 } }
        }"#,
    );

    // 1. Failing mock ffmpeg emits >24 KiB including invalid UTF-8 bytes and exits 1 early.
    let fail_ff = root.join("mock_fail_ffmpeg.sh");
    write_file(
        &fail_ff,
        r#"#!/bin/sh
# Emit >24 KiB of noise plus invalid UTF-8 bytes and a recognizable tail marker.
i=0
while [ "$i" -lt 400 ]; do
  printf 'noise line %04d padding padding padding padding padding padding\n' "$i" >&2
  i=$((i + 1))
done
printf 'bad-utf8-\377\376-marker\nFINAL_MOCK_STDERR_TAIL\n' >&2
exit 1
"#,
    );
    let mut perms = fs::metadata(&fail_ff).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&fail_ff, perms).unwrap();

    let existing_mp4 = root.join("existing.mp4");
    fs::write(&existing_mp4, b"KEEP_EXISTING_MP4_BYTES").expect("seed existing mp4");

    let (code, stdout, stderr) = run_bin(
        &[
            "render",
            "--anim",
            anim_json.to_str().unwrap(),
            "--out",
            existing_mp4.to_str().unwrap(),
            "--ffmpeg",
            fail_ff.to_str().unwrap(),
            "--json",
            "-",
        ],
        script,
    );
    assert_eq!(code, 1, "expected exit 1: stdout={stdout} stderr={stderr}");
    let val: serde_json::Value = serde_json::from_str(&stdout).expect("parse error json");
    let err = val["error"].as_str().unwrap_or("");
    assert!(
        err.contains("FINAL_MOCK_STDERR_TAIL"),
        "expected bounded lossy stderr tail in error: {err}"
    );
    assert_eq!(
        fs::read(&existing_mp4).unwrap(),
        b"KEEP_EXISTING_MP4_BYTES",
        "existing MP4 must remain untouched after encoder failure"
    );
    let leftovers: Vec<_> = fs::read_dir(&root)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".sculta_animate_tmp_"))
        .collect();
    assert!(leftovers.is_empty(), "temp files leaked: {leftovers:?}");

    // 2. Succeeding mock ffmpeg verifies exact stdin byte count and writes to a dash-prefixed path.
    let ok_ff = root.join("mock_ok_ffmpeg.sh");
    let count_file = root.join("stdin_bytes.txt");
    write_file(
        &ok_ff,
        &format!(
            r#"#!/bin/sh
out=""
for arg in "$@"; do
  out="$arg"
done
case "$out" in
  -*) echo "ERROR: output path started with dash: $out" >&2; exit 2 ;;
esac
wc -c > "{}"
printf 'FAKE_MP4_PAYLOAD' > "$out"
exit 0
"#,
            count_file.display()
        ),
    );
    let mut perms = fs::metadata(&ok_ff).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&ok_ff, perms).unwrap();

    let dash_mp4 = root.join("-dash-output.mp4");
    let (code, stdout, stderr) = run_bin(
        &[
            "render",
            "--anim",
            anim_json.to_str().unwrap(),
            "--out",
            dash_mp4.to_str().unwrap(),
            "--ffmpeg",
            ok_ff.to_str().unwrap(),
            "--json",
            "-",
        ],
        script,
    );
    assert_eq!(code, 0, "stdout={stdout} stderr={stderr}");
    assert_eq!(fs::read(&dash_mp4).unwrap(), b"FAKE_MP4_PAYLOAD");
    let received: usize = fs::read_to_string(&count_file)
        .unwrap()
        .trim()
        .parse()
        .expect("parse byte count");
    assert_eq!(received, 3 * 64 * 48 * 3, "ffmpeg received wrong stdin byte count");

    let _ = fs::remove_dir_all(&root);
}
