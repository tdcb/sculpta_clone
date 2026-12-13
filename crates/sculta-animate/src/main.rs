//! sculta-animate: Opt-in camera-path, orbit, and hierarchical rigid-body animation renderer.

use sculta_animate::{
    run, validate_bitrate, validate_preset, AnimateError, AnimateOptions, VideoCodec,
    MAX_ANIMATION_FRAMES, MAX_WORKERS,
};
use sculta_core::render::{MAX_CAMERA_DIM, MAX_RENDER_PIXELS};
use sculta_core::{Pivot, Scene, Unit};
use sculta_lang::{eval_script_typed, Dialect};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn write_stdout_line(line: &str) -> bool {
    let mut out = io::stdout().lock();
    match writeln!(out, "{line}").and_then(|()| out.flush()) {
        Ok(()) => true,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => false,
        Err(e) => {
            eprintln!("ERR: stdout write failed: {e}");
            process::exit(1);
        }
    }
}

fn fail(as_json: bool, code: i32, msg: impl AsRef<str>) -> ! {
    let msg = msg.as_ref();
    if as_json {
        write_stdout_line(&serde_json::json!({ "ok": false, "error": msg }).to_string());
    } else {
        eprintln!("ERR: {msg}");
    }
    process::exit(code);
}

fn print_help() {
    write_stdout_line(&format!(
        "sculta-animate {VERSION} — opt-in camera-path, orbit & rigid-body animation renderer for Sculta\n\n\
         USAGE:\n\
           sculta-animate render --anim clip.anim.json [OPTIONS] [file|-]\n\
           sculta-animate help [render]\n\
           sculta-animate --version\n\
           sculta-animate --help\n\n\
         Run `sculta-animate render --help` for full option details.\n\n\
         EXIT CODES:\n\
           0  Success\n\
           1  Script, manifest, I/O, or encoder error\n\
           2  Invalid CLI usage, flag conflict, or unsupported dimension/option\n\
           3  Strict manifold/invariant check failed"
    ));
}

fn print_render_help() {
    write_stdout_line(&format!(
        "USAGE:\n\
           sculta-animate render --anim FILE [--out|-o VIDEO.mp4] [--frames-dir DIR] [--raw-stdout]\n\
                                 [--width PX] [--height PX] [--ssaa 1|2] [--range SPEC] [--jobs|-j N]\n\
                                 [--codec libx264|h264_videotoolbox] [--crf 0..51] [--preset NAME]\n\
                                 [--bitrate RATE] [--ffmpeg PATH] [--dry-run] [--json]\n\
                                 [--dialect|-d pipe|compact] [--unit|-u UNIT] [--strict|--no-strict]\n\
                                 [--no-fs] [--allow-import-dir|--fs-root DIR] [--pivot MODE] [--smooth DEG]\n\
                                 [file|-]\n\n\
         OUTPUT SINKS (supply at least one of --out, --frames-dir, --raw-stdout, or --dry-run):\n\
           --anim FILE           Animation JSON manifest (up to {MAX_ANIMATION_FRAMES} frames)\n\
           --out, -o VIDEO.mp4   Encode MP4 via ffmpeg rgb24 pipe (atomic temp-file replace; even dimensions required)\n\
           --frames-dir DIR      Write frame_000000.png sequence using absolute frame indices\n\
           --raw-stdout          Stream tightly packed RGB24 frames to stdout (summary moves to stderr; incompatible with --json)\n\
           --dry-run             Validate scene, manifest, cameras, and transforms without rendering frames\n\n\
         RENDER & PERFORMANCE OPTIONS:\n\
           --width PX            Override manifest width (1..={MAX_CAMERA_DIM}; internal w*ssaa*h*ssaa <= {MAX_RENDER_PIXELS} px)\n\
           --height PX           Override manifest height (1..={MAX_CAMERA_DIM})\n\
           --ssaa 1|2            Override supersampling factor (2x2 box-filtered antialiasing)\n\
           --range SPEC          Subset of frames: START..END, START..=END, or single FRAME (0-based)\n\
           --jobs, -j N          Persistent render worker count (1..={MAX_WORKERS}; default auto-sized to CPU & ~1 GiB RAM)\n\n\
         ENCODER OPTIONS (require --out VIDEO.mp4):\n\
           --codec NAME          libx264 (default) or h264_videotoolbox\n\
           --crf N               libx264 CRF quality 0..=51 (default: 18; conflicts with --bitrate and h264_videotoolbox)\n\
           --preset NAME         libx264 preset (ultrafast..placebo, default: medium; conflicts with h264_videotoolbox)\n\
           --bitrate RATE        Target bitrate e.g. 12M or 8000k (default 12M for h264_videotoolbox; conflicts with --crf)\n\
           --ffmpeg PATH         Path to ffmpeg binary (overrides FFMPEG_BIN and PATH)\n\n\
         SCENE EVALUATION OPTIONS:\n\
           --dialect, -d NAME    pipe (default) or compact\n\
           --unit, -u UNIT       m|cm|mm|um|in|ft (default: m)\n\
           --strict/--no-strict  Enforce strict watertight manifold checks and unperturbed Booleans (default: --strict)\n\
           --no-fs               Disable load() filesystem imports\n\
           --allow-import-dir D  Restrict load() imports to directory D (alias: --fs-root)\n\
           --pivot MODE          Default node pivot for tracks without explicit pivot: origin|center|base\n\
           --smooth DEG          Default auto-smooth angle for parts without explicit smooth()/flat()\n\
           --json                Emit machine-readable JSON summary/errors to stdout"
    ));
}

fn option_value(args: &[String], i: usize) -> Option<&str> {
    let value = args.get(i + 1)?;
    if value.starts_with("--") || matches!(value.as_bytes(), [b'-', c] if c.is_ascii_alphabetic()) {
        return None;
    }
    Some(value)
}

fn is_help(arg: &str) -> bool {
    matches!(arg, "--help" | "-h")
}

fn has_json_flag(args: &[String]) -> bool {
    args.iter()
        .take_while(|a| a.as_str() != "--")
        .any(|a| a == "--json")
}

fn require_mp4_extension(path: &Path, as_json: bool) {
    if !path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
    {
        fail(
            as_json,
            2,
            format!("--out expects a .mp4 path (got '{}')", path.display()),
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_help();
        return;
    };
    if is_help(cmd)
        || (cmd == "help" && args.get(1).is_none_or(|a| is_help(a) || a == "help"))
    {
        print_help();
        return;
    }
    if matches!(cmd, "version" | "--version" | "-V") {
        write_stdout_line(&format!("sculta-animate {VERSION}"));
        return;
    }
    if cmd == "help" {
        match args.get(1).map(String::as_str) {
            Some("render") => {
                print_render_help();
                return;
            }
            Some(other) => {
                eprintln!("ERR: unknown subcommand '{other}'. Run `sculta-animate --help`.");
                process::exit(2);
            }
            None => {
                print_help();
                return;
            }
        }
    }
    if cmd != "render" {
        let as_json = has_json_flag(&args);
        fail(
            as_json,
            2,
            format!("unknown subcommand '{cmd}'. Expected `sculta-animate render ...` or `sculta-animate --help`."),
        );
    }
    if args[1..]
        .iter()
        .take_while(|a| a.as_str() != "--")
        .any(|a| is_help(a))
    {
        print_render_help();
        return;
    }

    let as_json = has_json_flag(&args[1..]);
    let mut dialect = Dialect::Pipe;
    let mut unit: Option<Unit> = None;
    let mut export_settings = sculta_core::ExportSettings::default();
    let mut strict = true;
    let mut allow_fs_import = true;
    let mut fs_import_root: Option<PathBuf> = None;
    let mut anim_path: Option<PathBuf> = None;
    let mut out_mp4: Option<PathBuf> = None;
    let mut frames_dir: Option<PathBuf> = None;
    let mut raw_stdout = false;
    let mut anim_width: Option<usize> = None;
    let mut anim_height: Option<usize> = None;
    let mut anim_ssaa: Option<usize> = None;
    let mut anim_range: Option<String> = None;
    let mut anim_jobs: Option<usize> = None;
    let mut anim_codec = VideoCodec::Libx264;
    let mut codec_explicit = false;
    let mut anim_crf: u8 = 18;
    let mut crf_explicit = false;
    let mut anim_preset = "medium".to_string();
    let mut preset_explicit = false;
    let mut anim_bitrate: Option<String> = None;
    let mut ffmpeg_bin: Option<PathBuf> = None;
    let mut dry_run = false;
    let mut in_file: Option<String> = None;
    let mut options_ended = false;

    let set_input = |input: &mut Option<String>, arg: &str| {
        if input.is_some() {
            fail(
                as_json,
                2,
                format!("unexpected extra input file '{arg}' (only one script file is accepted)"),
            );
        }
        *input = Some(arg.to_string());
    };

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--" if !options_ended => {
                options_ended = true;
                i += 1;
            }
            arg if options_ended => {
                set_input(&mut in_file, arg);
                i += 1;
            }
            "--anim" => {
                let raw = option_value(&args, i)
                    .unwrap_or_else(|| fail(as_json, 2, "--anim requires an animation JSON file"));
                if raw.is_empty() {
                    fail(as_json, 2, "--anim path must not be empty");
                }
                anim_path = Some(PathBuf::from(raw));
                i += 2;
            }
            "--out" | "-o" => {
                let raw = option_value(&args, i)
                    .unwrap_or_else(|| fail(as_json, 2, "--out requires a .mp4 output path"));
                if raw.is_empty() {
                    fail(as_json, 2, "--out path must not be empty");
                }
                out_mp4 = Some(PathBuf::from(raw));
                i += 2;
            }
            "--frames-dir" => {
                let raw = option_value(&args, i)
                    .unwrap_or_else(|| fail(as_json, 2, "--frames-dir requires a directory path"));
                if raw.is_empty() {
                    fail(as_json, 2, "--frames-dir must be a non-empty directory path");
                }
                frames_dir = Some(PathBuf::from(raw));
                i += 2;
            }
            "--raw-stdout" => {
                raw_stdout = true;
                i += 1;
            }
            "--width" => {
                let raw = option_value(&args, i)
                    .unwrap_or_else(|| fail(as_json, 2, "--width requires a positive integer"));
                match raw.parse::<usize>() {
                    Ok(w) if (1..=MAX_CAMERA_DIM).contains(&w) => anim_width = Some(w),
                    _ => fail(
                        as_json,
                        2,
                        format!("invalid --width '{raw}': expected integer in 1..={MAX_CAMERA_DIM}"),
                    ),
                }
                i += 2;
            }
            "--height" => {
                let raw = option_value(&args, i)
                    .unwrap_or_else(|| fail(as_json, 2, "--height requires a positive integer"));
                match raw.parse::<usize>() {
                    Ok(h) if (1..=MAX_CAMERA_DIM).contains(&h) => anim_height = Some(h),
                    _ => fail(
                        as_json,
                        2,
                        format!("invalid --height '{raw}': expected integer in 1..={MAX_CAMERA_DIM}"),
                    ),
                }
                i += 2;
            }
            "--ssaa" => {
                let raw = option_value(&args, i)
                    .unwrap_or_else(|| fail(as_json, 2, "--ssaa requires 1 or 2"));
                match raw.parse::<usize>() {
                    Ok(s) if s == 1 || s == 2 => anim_ssaa = Some(s),
                    _ => fail(as_json, 2, format!("invalid --ssaa '{raw}': expected 1 or 2")),
                }
                i += 2;
            }
            "--range" => {
                let raw = option_value(&args, i).unwrap_or_else(|| {
                    fail(as_json, 2, "--range requires START..END, START..=END, or FRAME")
                });
                anim_range = Some(raw.to_string());
                i += 2;
            }
            "--jobs" | "-j" => {
                let raw = option_value(&args, i)
                    .unwrap_or_else(|| fail(as_json, 2, format!("{} requires a positive integer", args[i])));
                match raw.parse::<usize>() {
                    Ok(n) if (1..=MAX_WORKERS).contains(&n) => anim_jobs = Some(n),
                    _ => fail(
                        as_json,
                        2,
                        format!("invalid --jobs '{raw}': expected integer in 1..={MAX_WORKERS}"),
                    ),
                }
                i += 2;
            }
            "--codec" => {
                let raw = option_value(&args, i).unwrap_or_else(|| {
                    fail(as_json, 2, "--codec requires libx264 or h264_videotoolbox")
                });
                anim_codec = VideoCodec::parse(raw).unwrap_or_else(|e| fail(as_json, 2, e));
                codec_explicit = true;
                i += 2;
            }
            "--crf" => {
                let raw = option_value(&args, i)
                    .unwrap_or_else(|| fail(as_json, 2, "--crf requires an integer in 0..=51"));
                match raw.parse::<u8>() {
                    Ok(v) if v <= 51 => {
                        anim_crf = v;
                        crf_explicit = true;
                    }
                    _ => fail(
                        as_json,
                        2,
                        format!("invalid --crf '{raw}': expected integer in 0..=51"),
                    ),
                }
                i += 2;
            }
            "--preset" => {
                let raw = option_value(&args, i).unwrap_or_else(|| {
                    fail(as_json, 2, "--preset requires a libx264 preset name (e.g. fast, medium, slow)")
                });
                validate_preset(raw).unwrap_or_else(|e| fail(as_json, 2, e));
                anim_preset = raw.to_string();
                preset_explicit = true;
                i += 2;
            }
            "--bitrate" => {
                let raw = option_value(&args, i)
                    .unwrap_or_else(|| fail(as_json, 2, "--bitrate requires a rate string (e.g. 12M)"));
                validate_bitrate(raw).unwrap_or_else(|e| fail(as_json, 2, e));
                anim_bitrate = Some(raw.to_string());
                i += 2;
            }
            "--ffmpeg" => {
                let raw = option_value(&args, i)
                    .unwrap_or_else(|| fail(as_json, 2, "--ffmpeg requires an executable path"));
                if raw.is_empty() {
                    fail(as_json, 2, "--ffmpeg path must not be empty");
                }
                ffmpeg_bin = Some(PathBuf::from(raw));
                i += 2;
            }
            "--dry-run" => {
                dry_run = true;
                i += 1;
            }
            "--json" => {
                i += 1;
            }
            "--dialect" | "-d" => {
                let raw = option_value(&args, i)
                    .unwrap_or_else(|| fail(as_json, 2, "--dialect requires value (pipe|compact)"));
                dialect = Dialect::parse_name(raw).unwrap_or_else(|e| fail(as_json, 2, e));
                i += 2;
            }
            "--unit" | "-u" => {
                let raw = option_value(&args, i).unwrap_or_else(|| {
                    fail(as_json, 2, "--unit requires value (m|cm|mm|um|in|ft)")
                });
                unit = Some(Unit::parse(raw).unwrap_or_else(|e| fail(as_json, 2, e)));
                i += 2;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--no-strict" => {
                strict = false;
                i += 1;
            }
            "--no-fs" => {
                allow_fs_import = false;
                i += 1;
            }
            "--allow-import-dir" | "--fs-root" => {
                let raw = option_value(&args, i)
                    .unwrap_or_else(|| fail(as_json, 2, format!("{} requires a directory path", args[i])));
                if raw.is_empty() {
                    fail(as_json, 2, format!("{} path must not be empty", args[i]));
                }
                fs_import_root = Some(PathBuf::from(raw));
                i += 2;
            }
            "--pivot" => {
                let raw = option_value(&args, i).unwrap_or_else(|| {
                    fail(as_json, 2, "--pivot requires value (origin|center|base)")
                });
                export_settings.pivot = Pivot::parse(raw).unwrap_or_else(|e| fail(as_json, 2, e));
                i += 2;
            }
            "--smooth" => {
                let deg = args
                    .get(i + 1)
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|d| d.is_finite() && *d >= 0.0);
                let Some(deg) = deg else {
                    fail(
                        as_json,
                        2,
                        "--smooth requires an angle in degrees (e.g. 35; 0 = flat)",
                    );
                };
                export_settings.smooth_deg = Some(deg.min(180.0));
                i += 2;
            }
            arg if arg.starts_with('-') && arg != "-" => {
                fail(
                    as_json,
                    2,
                    format!("unknown flag '{arg}'. Run `sculta-animate render --help`."),
                );
            }
            arg => {
                set_input(&mut in_file, arg);
                i += 1;
            }
        }
    }

    if anim_path.is_none() {
        fail(as_json, 2, "`sculta-animate render` requires `--anim clip.anim.json`");
    }
    if !dry_run && out_mp4.is_none() && frames_dir.is_none() && !raw_stdout {
        fail(
            as_json,
            2,
            "`sculta-animate render` requires `--out video.mp4`, `--frames-dir DIR`, `--raw-stdout`, or `--dry-run`",
        );
    }
    if raw_stdout && as_json {
        // Cannot write JSON to stdout when --raw-stdout is requested.
        eprintln!("ERR: --raw-stdout writes binary RGB24 to stdout and cannot be combined with --json");
        process::exit(2);
    }
    if let Some(ref mp4) = out_mp4 {
        require_mp4_extension(mp4, as_json);
    } else if codec_explicit || crf_explicit || preset_explicit || anim_bitrate.is_some() || ffmpeg_bin.is_some() {
        fail(
            as_json,
            2,
            "--codec, --crf, --preset, --bitrate, and --ffmpeg require `--out video.mp4`",
        );
    }
    if crf_explicit && anim_bitrate.is_some() {
        fail(as_json, 2, "--crf and --bitrate cannot be combined");
    }
    if anim_codec == VideoCodec::H264Videotoolbox && (crf_explicit || preset_explicit) {
        fail(
            as_json,
            2,
            "--crf and --preset are only supported with --codec libx264 (use --bitrate with h264_videotoolbox)",
        );
    }
    if let (Some(w), Some(h)) = (anim_width, anim_height) {
        let ssaa = anim_ssaa.unwrap_or(1);
        let px = w
            .checked_mul(ssaa)
            .and_then(|sw| h.checked_mul(ssaa).and_then(|sh| sw.checked_mul(sh)));
        if px.is_none_or(|p| p > MAX_RENDER_PIXELS) {
            fail(
                as_json,
                2,
                format!(
                    "{w}x{h} with ssaa={ssaa} exceeds maximum internal render budget ({MAX_RENDER_PIXELS} px)"
                ),
            );
        }
    }

    let src = match in_file.as_deref() {
        None | Some("-") => {
            let mut buf = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut buf) {
                fail(as_json, 1, format!("stdin read failed: {e}"));
            }
            buf
        }
        Some(path) => match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => fail(as_json, 1, format!("cannot read '{path}': {e}")),
        },
    };

    let mut scene = Scene::new();
    scene.strict_manifold = strict;
    scene.allow_fs_import = allow_fs_import;
    scene.fs_import_root = fs_import_root;
    scene.export_settings = export_settings;
    if let Some(u) = unit {
        scene.unit = u;
    }

    let obs = match eval_script_typed(&mut scene, dialect, &src) {
        Ok(obs) => obs,
        Err(e) => {
            let code = if strict && e.is_invariant_violation() { 3 } else { 1 };
            fail(as_json, code, e.to_string());
        }
    };

    if strict && !obs.ok {
        fail(
            as_json,
            3,
            "strict manifold/invariant check failed (re-run with --no-strict to render non-manifold preview geometry)",
        );
    }

    let helpers = scene.consumed_helper_names();
    if !helpers.is_empty() {
        eprintln!(
            "NOTE: scene includes {} consumed helper part(s) [{}]; prefix helpers with '_' or call del() to omit them from animated renders.",
            helpers.len(),
            helpers.join(", ")
        );
    }

    let opts = AnimateOptions {
        anim_path: anim_path.expect("validated anim_path above"),
        out_mp4,
        frames_dir,
        raw_stdout,
        width_override: anim_width,
        height_override: anim_height,
        ssaa_override: anim_ssaa,
        range: anim_range,
        jobs: anim_jobs,
        codec: anim_codec,
        crf: anim_crf,
        preset: anim_preset,
        bitrate: anim_bitrate,
        ffmpeg_bin,
        dry_run,
        as_json,
        eval_warnings: obs.warnings,
        boolean_approximate: obs.boolean_approximate,
    };

    match run(&scene, &opts) {
        Ok(summary) => {
            if raw_stdout {
                eprintln!("{}", summary.to_compact_text());
            } else if as_json {
                write_stdout_line(&summary.to_json_string());
            } else {
                write_stdout_line(&summary.to_compact_text());
                for w in &summary.warnings {
                    eprintln!("WARN: {w}");
                }
            }
        }
        Err(AnimateError::Usage(msg)) => fail(as_json, 2, msg),
        Err(AnimateError::Runtime(msg)) => fail(as_json, 1, msg),
    }
}
