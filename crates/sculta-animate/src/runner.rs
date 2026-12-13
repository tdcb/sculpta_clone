//! Multi-threaded persistent-worker animation runner, atomic MP4 `ffmpeg` pipe,
//! PNG sequence writer, and raw RGB24 stdout streamer.

use crate::engine::{AnimationSpec, PreparedScene};
use sculta_core::render::{encode_rgb_png, MAX_CAMERA_DIM, MAX_RENDER_PIXELS};
use sculta_core::Scene;
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Maximum explicit worker thread count accepted by `--jobs`.
pub const MAX_WORKERS: usize = 64;

/// Target automatic RAM budget across worker framebuffers and in-flight RGB frames (~1 GiB).
const DEFAULT_MEMORY_BUDGET_BYTES: usize = 1024 * 1024 * 1024;

/// Maximum raw stderr bytes retained from `ffmpeg` for error diagnostics.
const STDERR_TAIL_LIMIT: usize = 16 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    Libx264,
    H264Videotoolbox,
}

impl VideoCodec {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "libx264" | "x264" => Ok(Self::Libx264),
            "h264_videotoolbox" | "videotoolbox" => Ok(Self::H264Videotoolbox),
            other => Err(format!(
                "unknown --codec '{other}' (expected libx264 or h264_videotoolbox)"
            )),
        }
    }

    pub fn ffmpeg_name(self) -> &'static str {
        match self {
            Self::Libx264 => "libx264",
            Self::H264Videotoolbox => "h264_videotoolbox",
        }
    }
}

/// Validate a `libx264` encoder preset name.
pub fn validate_preset(preset: &str) -> Result<(), String> {
    const VALID: &[&str] = &[
        "ultrafast",
        "superfast",
        "veryfast",
        "faster",
        "fast",
        "medium",
        "slow",
        "slower",
        "veryslow",
        "placebo",
    ];
    if VALID.contains(&preset) {
        Ok(())
    } else {
        Err(format!(
            "invalid --preset '{preset}' (expected one of: {})",
            VALID.join(", ")
        ))
    }
}

/// Parse and normalize an FFmpeg video bitrate string such as `12M`, `8500k`, or `12000000`
/// into a canonical positive integer bits-per-second string so lowercase/uppercase suffixes
/// cannot trigger incompatible FFmpeg unit semantics (such as `m` = milli-bit/s).
pub fn normalize_bitrate(rate: &str) -> Result<String, String> {
    const MIN_BPS: u64 = 1_000;
    const MAX_BPS: u64 = 10_000_000_000;
    let trimmed = rate.trim();
    if trimmed.is_empty() {
        return Err("invalid --bitrate '': expected a positive rate such as 12M or 8000k".into());
    }
    let (num_part, mult) = if let Some(n) = trimmed.strip_suffix(['k', 'K']) {
        (n, 1_000.0)
    } else if let Some(n) = trimmed.strip_suffix(['m', 'M']) {
        (n, 1_000_000.0)
    } else if let Some(n) = trimmed.strip_suffix(['g', 'G']) {
        (n, 1_000_000_000.0)
    } else {
        (trimmed, 1.0)
    };
    let valid_chars = !num_part.is_empty()
        && !num_part.starts_with(['+', '-'])
        && num_part.bytes().all(|b| b.is_ascii_digit() || b == b'.');
    if !valid_chars {
        return Err(format!(
            "invalid --bitrate '{rate}': expected a positive number with optional k/M/G suffix (e.g. 12M)"
        ));
    }
    let val: f64 = num_part.parse().map_err(|_| {
        format!("invalid --bitrate '{rate}': expected a positive number with optional k/M/G suffix")
    })?;
    let bps_f = val * mult;
    if !val.is_finite() || val <= 0.0 || !bps_f.is_finite() || bps_f < MIN_BPS as f64 || bps_f > MAX_BPS as f64 {
        return Err(format!(
            "invalid --bitrate '{rate}': resolved bitrate must be between 1k and 10G bits/s"
        ));
    }
    let bps = bps_f.round() as u64;
    Ok(bps.to_string())
}

/// Validate an FFmpeg video bitrate string such as `12M`, `8500k`, or `12000000`.
pub fn validate_bitrate(rate: &str) -> Result<(), String> {
    normalize_bitrate(rate).map(|_| ())
}

pub struct AnimateOptions {
    pub anim_path: PathBuf,
    pub out_mp4: Option<PathBuf>,
    pub frames_dir: Option<PathBuf>,
    pub raw_stdout: bool,
    pub width_override: Option<usize>,
    pub height_override: Option<usize>,
    pub ssaa_override: Option<usize>,
    pub range: Option<String>,
    pub jobs: Option<usize>,
    pub codec: VideoCodec,
    pub crf: u8,
    pub preset: String,
    pub bitrate: Option<String>,
    pub ffmpeg_bin: Option<PathBuf>,
    pub dry_run: bool,
    pub as_json: bool,
    pub eval_warnings: Vec<String>,
    pub boolean_approximate: bool,
}

pub struct AnimateSummary {
    pub fps: f64,
    pub total_frames: u32,
    pub planned_frames: usize,
    pub rendered_frames: usize,
    pub start_frame: u32,
    pub end_frame_exclusive: u32,
    pub width: usize,
    pub height: usize,
    pub ssaa: usize,
    pub jobs: usize,
    pub depth_range: (f64, f64),
    pub shot_depth_ranges: Vec<(u32, u32, f64, f64)>,
    pub parts: usize,
    pub instances: usize,
    pub tracks: usize,
    pub out_mp4: Option<PathBuf>,
    pub frames_dir: Option<PathBuf>,
    pub codec: Option<&'static str>,
    pub dry_run: bool,
    pub boolean_approximate: bool,
    pub warnings: Vec<String>,
    pub elapsed_ms: f64,
}

impl AnimateSummary {
    pub fn to_json_string(&self) -> String {
        serde_json::json!({
            "ok": true,
            "dry_run": self.dry_run,
            "elapsed_ms": self.elapsed_ms,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "planned_frames": self.planned_frames,
            "rendered_frames": self.rendered_frames,
            "range": [self.start_frame, self.end_frame_exclusive],
            "width": self.width,
            "height": self.height,
            "ssaa": self.ssaa,
            "jobs": self.jobs,
            "depth_range": [self.depth_range.0, self.depth_range.1],
            "shot_count": self.shot_depth_ranges.len(),
            "shot_depth_ranges": self.shot_depth_ranges,
            "parts": self.parts,
            "instances": self.instances,
            "tracks": self.tracks,
            "codec": self.codec,
            "out": self.out_mp4.as_ref().map(|p| p.display().to_string()),
            "frames_dir": self.frames_dir.as_ref().map(|p| p.display().to_string()),
            "boolean_approximate": self.boolean_approximate,
            "warnings": self.warnings,
        })
        .to_string()
    }

    pub fn to_compact_text(&self) -> String {
        let mode = if self.dry_run { "DRY-RUN" } else { "OK" };
        let shown = if self.dry_run { self.planned_frames } else { self.rendered_frames };
        let mut line = format!(
            "{mode} [{:.2}ms] frames={}/{} ({}..{}) {}x{}@{}fps ssaa={} jobs={} shots={} depth=[{:.4},{:.3}] parts={} instances={} tracks={}",
            self.elapsed_ms,
            shown,
            self.total_frames,
            self.start_frame,
            self.end_frame_exclusive,
            self.width,
            self.height,
            self.fps,
            self.ssaa,
            self.jobs,
            self.shot_depth_ranges.len(),
            self.depth_range.0,
            self.depth_range.1,
            self.parts,
            self.instances,
            self.tracks,
        );
        if self.boolean_approximate {
            line.push_str(" boolean_approximate=true");
        }
        if let Some(ref mp4) = self.out_mp4 {
            line.push_str(&format!(" out={}", mp4.display()));
            if let Some(codec) = self.codec {
                line.push_str(&format!(" ({codec})"));
            }
        }
        if let Some(ref dir) = self.frames_dir {
            line.push_str(&format!(" frames_dir={}", dir.display()));
        }
        line
    }
}

#[derive(Debug)]
pub enum AnimateError {
    Usage(String),
    Runtime(String),
}

pub fn run(scene: &Scene, opts: &AnimateOptions) -> Result<AnimateSummary, AnimateError> {
    let t0 = Instant::now();
    if let Some(ref dir) = opts.frames_dir {
        if dir.as_os_str().is_empty() {
            return Err(AnimateError::Usage("--frames-dir must be a non-empty directory path".into()));
        }
    }
    if let Some(ref mp4) = opts.out_mp4 {
        if mp4.as_os_str().is_empty() {
            return Err(AnimateError::Usage("--out must be a non-empty .mp4 path".into()));
        }
    }
    if opts.codec == VideoCodec::Libx264 {
        validate_preset(&opts.preset).map_err(AnimateError::Usage)?;
    }
    let normalized_bitrate = match opts.bitrate.as_deref() {
        Some(br) => Some(normalize_bitrate(br).map_err(AnimateError::Usage)?),
        None => None,
    };

    let raw = fs::read_to_string(&opts.anim_path).map_err(|e| {
        AnimateError::Runtime(format!("cannot read animation '{}': {e}", opts.anim_path.display()))
    })?;
    let mut spec: AnimationSpec = serde_json::from_str(&raw).map_err(|e| {
        AnimateError::Runtime(format!("invalid animation JSON '{}': {e}", opts.anim_path.display()))
    })?;
    if let Some(w) = opts.width_override {
        spec.width = w;
    }
    if let Some(h) = opts.height_override {
        spec.height = h;
    }
    if let Some(ssaa) = opts.ssaa_override {
        spec.ssaa = ssaa;
    }

    // Validate merged dimensions, SSAA, and internal pixel budget consistently so partial and
    // full CLI overrides always return usage exit code 2.
    if !(1..=MAX_CAMERA_DIM).contains(&spec.width) || !(1..=MAX_CAMERA_DIM).contains(&spec.height) {
        return Err(AnimateError::Usage(format!(
            "width and height must each be in 1..={MAX_CAMERA_DIM} (got {}x{})",
            spec.width, spec.height
        )));
    }
    if spec.ssaa != 1 && spec.ssaa != 2 {
        return Err(AnimateError::Usage(format!(
            "ssaa must be 1 or 2 (got {})",
            spec.ssaa
        )));
    }
    let internal_pixels = spec
        .width
        .checked_mul(spec.ssaa)
        .and_then(|w| spec.height.checked_mul(spec.ssaa).and_then(|h| w.checked_mul(h)));
    if internal_pixels.is_none_or(|px| px > MAX_RENDER_PIXELS) {
        return Err(AnimateError::Usage(format!(
            "{}x{} with ssaa={} exceeds maximum internal render budget ({MAX_RENDER_PIXELS} px)",
            spec.width, spec.height, spec.ssaa
        )));
    }

    if opts.out_mp4.is_some() && (spec.width % 2 != 0 || spec.height % 2 != 0) {
        return Err(AnimateError::Usage(format!(
            "MP4 output (yuv420p) requires even width and height (got {}x{})",
            spec.width, spec.height
        )));
    }

    let (start, end) = match opts.range.as_deref() {
        Some(expr) if spec.frames > 0 => {
            parse_frame_range(expr, spec.frames).map_err(AnimateError::Usage)?
        }
        _ => (0, spec.frames),
    };
    let active_range = opts.range.is_some().then_some((start, end));
    let prepared = Arc::new(
        PreparedScene::from_scene_for_range(scene, spec, active_range)
            .map_err(AnimateError::Runtime)?,
    );
    let planned_frames = (end - start) as usize;
    let s = prepared.spec();
    let per_worker_bytes = estimate_worker_bytes(s.width, s.height, s.ssaa)
        .saturating_add(prepared.estimated_geometry_bytes());
    let cpu_jobs = thread::available_parallelism().map_or(1, usize::from);
    let mem_jobs = (DEFAULT_MEMORY_BUDGET_BYTES / per_worker_bytes.max(1)).max(1);
    let default_jobs = cpu_jobs.min(mem_jobs).min(MAX_WORKERS);
    let jobs = match opts.jobs {
        Some(n) => {
            if n == 0 || n > MAX_WORKERS {
                return Err(AnimateError::Usage(format!(
                    "invalid --jobs '{n}': expected integer in 1..={MAX_WORKERS}"
                )));
            }
            n.min(planned_frames.max(1))
        }
        None => default_jobs.clamp(1, planned_frames.max(1)),
    };

    let mut warnings = opts.eval_warnings.clone();
    let est_total_bytes = per_worker_bytes.saturating_mul(jobs);
    if !opts.dry_run && est_total_bytes > DEFAULT_MEMORY_BUDGET_BYTES && jobs > 1 {
        let approx_mb = est_total_bytes / (1024 * 1024);
        let note = format!(
            "{}x{} with ssaa={} and jobs={jobs} allocates ~{approx_mb} MiB across worker framebuffers; lower --jobs or set ssaa=1 to reduce peak memory.",
            s.width, s.height, s.ssaa
        );
        if !opts.as_json {
            eprintln!("NOTE: {note}");
        }
        warnings.push(note);
    }

    let mut rendered_frames = 0usize;
    if !opts.dry_run {
        if let Some(ref dir) = opts.frames_dir {
            fs::create_dir_all(dir).map_err(|e| {
                AnimateError::Runtime(format!("cannot create frames dir '{}': {e}", dir.display()))
            })?;
        }
        let mut encoder = match opts.out_mp4 {
            Some(ref mp4) => {
                if let Some(parent) = mp4.parent().filter(|p| !p.as_os_str().is_empty()) {
                    fs::create_dir_all(parent).map_err(|e| {
                        AnimateError::Runtime(format!(
                            "cannot create output directory '{}': {e}",
                            parent.display()
                        ))
                    })?;
                }
                Some(FfmpegPipe::spawn(
                    mp4,
                    s.width,
                    s.height,
                    s.fps,
                    opts,
                    normalized_bitrate.as_deref(),
                )?)
            }
            None => None,
        };

        let stdout_handle = io::stdout();
        let mut raw_out = opts
            .raw_stdout
            .then(|| BufWriter::with_capacity(4 * 1024 * 1024, stdout_handle.lock()));

        let render_result = render_frames_ordered(
            Arc::clone(&prepared),
            start,
            end,
            jobs,
            |frame, rgb| {
                if let Some(ref mut out) = raw_out {
                    out.write_all(&rgb).map_err(|e| {
                        format!("writing raw frame {frame} to stdout failed: {e}")
                    })?;
                }
                if let Some(ref mut enc) = encoder {
                    enc.write_frame(&rgb)?;
                }
                if let Some(ref dir) = opts.frames_dir {
                    let png = encode_rgb_png(s.width as u32, s.height as u32, &rgb)?;
                    let path = dir.join(format!("frame_{frame:06}.png"));
                    fs::write(&path, png)
                        .map_err(|e| format!("write '{}': {e}", path.display()))?;
                }
                rendered_frames += 1;
                Ok(())
            },
        );

        let render_result = match render_result {
            Ok(()) => {
                if let Some(ref mut out) = raw_out {
                    out.flush()
                        .map_err(|e| format!("flushing raw stdout failed: {e}"))
                } else {
                    Ok(())
                }
            }
            Err(e) => Err(e),
        };

        match (render_result, encoder) {
            (Ok(()), Some(enc)) => enc.finish().map_err(AnimateError::Runtime)?,
            (Err(msg), Some(enc)) => {
                let (status_note, detail) = enc.abort_and_collect_stderr();
                let mut full = msg;
                if let Some(st) = status_note {
                    full.push_str(&format!(" ({st})"));
                }
                if !detail.is_empty() {
                    full.push_str(&format!(" (ffmpeg: {detail})"));
                }
                return Err(AnimateError::Runtime(full));
            }
            (Err(msg), None) => return Err(AnimateError::Runtime(msg)),
            (Ok(()), None) => {}
        }
    }

    Ok(AnimateSummary {
        fps: s.fps,
        total_frames: s.frames,
        planned_frames,
        rendered_frames,
        start_frame: start,
        end_frame_exclusive: end,
        width: s.width,
        height: s.height,
        ssaa: s.ssaa,
        jobs,
        depth_range: prepared.resolved_depth_range(),
        shot_depth_ranges: prepared.shot_depth_ranges(),
        parts: prepared.part_count(),
        instances: prepared.instance_count(),
        tracks: prepared.track_count(),
        out_mp4: opts.out_mp4.clone(),
        frames_dir: opts.frames_dir.clone(),
        codec: opts.out_mp4.as_ref().map(|_| opts.codec.ffmpeg_name()),
        dry_run: opts.dry_run,
        boolean_approximate: opts.boolean_approximate,
        warnings,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn estimate_worker_bytes(width: usize, height: usize, ssaa: usize) -> usize {
    let internal_px = width.saturating_mul(ssaa).saturating_mul(height.saturating_mul(ssaa));
    // Thread-local framebuffer (RGB 3B + zbuf 4B) + up to 2 in-flight output RGB frames.
    internal_px
        .saturating_mul(7)
        .saturating_add(width.saturating_mul(height).saturating_mul(6))
}

struct PoolState {
    next_issue: u32,
    next_emit: u32,
    end: u32,
    max_in_flight: u32,
    cancelled: bool,
}

/// Render `start..end` using a persistent bounded worker pool so thread-local framebuffers are
/// reused across frames, peak in-flight memory stays bounded, thread creation is fallible, worker
/// panics cannot deadlock the coordinator, and every worker thread is explicitly joined.
fn render_frames_ordered(
    prepared: Arc<PreparedScene>,
    start: u32,
    end: u32,
    jobs: usize,
    on_frame: impl FnMut(u32, Vec<u8>) -> Result<(), String>,
) -> Result<(), String> {
    let render_fn = Arc::new(move |frame: u32| prepared.render_frame_rgb(frame));
    render_frames_ordered_with(start, end, jobs, render_fn, on_frame)
}

fn render_frames_ordered_with<F>(
    start: u32,
    end: u32,
    jobs: usize,
    render_fn: Arc<F>,
    mut on_frame: impl FnMut(u32, Vec<u8>) -> Result<(), String>,
) -> Result<(), String>
where
    F: Fn(u32) -> Result<Vec<u8>, String> + Send + Sync + 'static,
{
    if jobs <= 1 || end.saturating_sub(start) <= 1 {
        for frame in start..end {
            let rgb = render_fn(frame)?;
            on_frame(frame, rgb)?;
        }
        return Ok(());
    }

    let max_in_flight = (jobs * 2).max(2) as u32;
    let shared = Arc::new((
        Mutex::new(PoolState {
            next_issue: start,
            next_emit: start,
            end,
            max_in_flight,
            cancelled: false,
        }),
        Condvar::new(),
    ));
    let (tx, rx) = mpsc::channel::<(u32, Result<Vec<u8>, String>)>();
    let mut workers: Vec<JoinHandle<()>> = Vec::with_capacity(jobs);

    struct WorkerPanicGuard {
        shared: Arc<(Mutex<PoolState>, Condvar)>,
        tx: mpsc::Sender<(u32, Result<Vec<u8>, String>)>,
        active_frame: Option<u32>,
    }
    impl Drop for WorkerPanicGuard {
        fn drop(&mut self) {
            if let Some(frame) = self.active_frame {
                let _ = self
                    .tx
                    .send((frame, Err(format!("render worker panicked on frame {frame}"))));
                let (lock, cvar) = &*self.shared;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                st.cancelled = true;
                cvar.notify_all();
            }
        }
    }

    for wid in 0..jobs {
        let shared_w = Arc::clone(&shared);
        let render_w = Arc::clone(&render_fn);
        let tx_w = tx.clone();
        let builder = thread::Builder::new().name(format!("sculta-anim-{wid}"));
        let handle = match builder.spawn(move || {
            let mut guard = WorkerPanicGuard {
                shared: Arc::clone(&shared_w),
                tx: tx_w.clone(),
                active_frame: None,
            };
            loop {
                let frame = {
                    let (lock, cvar) = &*shared_w;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if st.cancelled || st.next_issue >= st.end {
                            return;
                        }
                        if st.next_issue.saturating_sub(st.next_emit) < st.max_in_flight {
                            let f = st.next_issue;
                            st.next_issue += 1;
                            break f;
                        }
                        st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                };
                guard.active_frame = Some(frame);
                let res = match panic::catch_unwind(AssertUnwindSafe(|| render_w(frame))) {
                    Ok(r) => r,
                    Err(_) => Err(format!("render worker panicked on frame {frame}")),
                };
                guard.active_frame = None;
                let failed = res.is_err();
                if tx_w.send((frame, res)).is_err() || failed {
                    let (lock, cvar) = &*shared_w;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    st.cancelled = true;
                    cvar.notify_all();
                    return;
                }
            }
        }) {
            Ok(h) => h,
            Err(e) => {
                // Cancel already-spawned workers cleanly before returning.
                let (lock, cvar) = &*shared;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                st.cancelled = true;
                cvar.notify_all();
                drop(st);
                drop(tx);
                drop(rx);
                for h in workers {
                    let _ = h.join();
                }
                return Err(format!("failed to spawn render worker {wid}: {e}"));
            }
        };
        workers.push(handle);
    }
    drop(tx);

    let mut pending: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
    let mut next_emit = start;
    let mut first_err: Option<String> = None;

    while next_emit < end {
        let Ok((frame, res)) = rx.recv() else {
            first_err.get_or_insert_with(|| {
                format!("render worker terminated unexpectedly before frame {next_emit}")
            });
            break;
        };
        match res {
            Ok(rgb) => {
                pending.insert(frame, rgb);
                let mut emitted = false;
                while let Some(rgb) = pending.remove(&next_emit) {
                    if let Err(e) = on_frame(next_emit, rgb) {
                        first_err = Some(e);
                        break;
                    }
                    next_emit += 1;
                    emitted = true;
                }
                if first_err.is_some() {
                    break;
                }
                if emitted {
                    let (lock, cvar) = &*shared;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    st.next_emit = next_emit;
                    cvar.notify_all();
                }
            }
            Err(e) => {
                first_err = Some(e);
                break;
            }
        }
    }

    // Wake and explicitly join every worker thread before exiting.
    {
        let (lock, cvar) = &*shared;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.cancelled = true;
        cvar.notify_all();
    }
    drop(rx);
    let mut panicked = false;
    for handle in workers {
        if handle.join().is_err() {
            panicked = true;
        }
    }
    if let Some(err) = first_err {
        return Err(err);
    }
    if panicked {
        return Err("one or more animation render workers panicked".into());
    }
    Ok(())
}

/// Parse `START..END` (half-open), `START..=END` (inclusive), or a single index `N`.
pub fn parse_frame_range(expr: &str, total: u32) -> Result<(u32, u32), String> {
    let trimmed = expr.trim();
    let (start, end) = if let Some((a, b)) = trimmed.split_once("..=") {
        let s: u32 = if a.is_empty() {
            0
        } else {
            a.parse().map_err(|_| format!("invalid --range start '{a}'"))?
        };
        let e_incl: u32 = if b.is_empty() {
            total.saturating_sub(1)
        } else {
            b.parse().map_err(|_| format!("invalid --range end '{b}'"))?
        };
        let e = e_incl
            .checked_add(1)
            .ok_or_else(|| "frame range end overflow".to_string())?;
        (s, e)
    } else if let Some((a, b)) = trimmed.split_once("..") {
        let s: u32 = if a.is_empty() {
            0
        } else {
            a.parse().map_err(|_| format!("invalid --range start '{a}'"))?
        };
        let e: u32 = if b.is_empty() {
            total
        } else {
            b.parse().map_err(|_| format!("invalid --range end '{b}'"))?
        };
        (s, e)
    } else {
        let n: u32 = trimmed.parse().map_err(|_| {
            format!("invalid --range '{expr}' (expected START..END, START..=END, or FRAME)")
        })?;
        let e = n
            .checked_add(1)
            .ok_or_else(|| "frame range end overflow".to_string())?;
        (n, e)
    };
    if start >= end || end > total {
        return Err(format!(
            "--range '{expr}' resolved to {start}..{end}, which is empty or outside 0..{total}"
        ));
    }
    Ok((start, end))
}

/// Deletes a temporary output file on drop unless disarmed after an atomic rename.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Exclusively reserve a unique temporary `.mp4` path in `final_path`'s parent directory
/// using `create_new(true)` so a pre-existing file owned by another process can never be
/// overwritten or deleted on failure.
fn reserve_temp_mp4(final_path: &Path) -> Result<TempFileGuard, String> {
    let dir = match final_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let abs_dir = if dir.is_absolute() {
        dir
    } else {
        std::env::current_dir()
            .map_err(|e| format!("resolve current working directory failed: {e}"))?
            .join(dir)
    };
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    for attempt in 0..64u32 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = abs_dir.join(format!(
            ".sculta_animate_tmp_{pid}_{nanos}_{seq}_{attempt}.mp4"
        ));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(_file) => return Ok(TempFileGuard::new(candidate)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "cannot reserve temporary output '{}': {e}",
                    candidate.display()
                ));
            }
        }
    }
    Err(format!(
        "failed to reserve unique temporary MP4 path in '{}'",
        abs_dir.display()
    ))
}

struct FfmpegPipe {
    child: Child,
    stdin: Option<ChildStdin>,
    stderr_thread: Option<JoinHandle<Vec<u8>>>,
    final_path: PathBuf,
    temp_guard: TempFileGuard,
}

impl FfmpegPipe {
    fn resolve_bin(opts: &AnimateOptions) -> (PathBuf, bool) {
        if let Some(ref explicit) = opts.ffmpeg_bin {
            return (explicit.clone(), true);
        }
        if let Some(env_bin) = std::env::var_os("FFMPEG_BIN") {
            if !env_bin.is_empty() {
                return (PathBuf::from(env_bin), true);
            }
        }
        (PathBuf::from("ffmpeg"), false)
    }

    fn spawn(
        out_path: &Path,
        width: usize,
        height: usize,
        fps: f64,
        opts: &AnimateOptions,
        normalized_bitrate: Option<&str>,
    ) -> Result<Self, AnimateError> {
        let temp_guard = reserve_temp_mp4(out_path).map_err(AnimateError::Runtime)?;
        let (bin, explicit) = Self::resolve_bin(opts);
        let mut cmd = Command::new(&bin);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            &format!("{fps}"),
            "-i",
            "pipe:0",
            "-c:v",
            opts.codec.ffmpeg_name(),
        ]);
        match opts.codec {
            VideoCodec::Libx264 => {
                cmd.args(["-preset", &opts.preset]);
                if let Some(br) = normalized_bitrate {
                    cmd.args(["-b:v", br]);
                } else {
                    cmd.args(["-crf", &opts.crf.to_string()]);
                }
            }
            VideoCodec::H264Videotoolbox => {
                let br = normalized_bitrate.unwrap_or("12000000");
                cmd.args(["-b:v", br]);
            }
        }
        cmd.args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"]);
        // Absolute path ensures filenames beginning with '-' cannot be parsed as ffmpeg flags.
        cmd.arg(temp_guard.path());
        cmd.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                let hint = if explicit {
                    format!("ffmpeg binary '{}' was not found", bin.display())
                } else {
                    "ffmpeg was not found on PATH; install ffmpeg, pass --ffmpeg PATH, or set FFMPEG_BIN".to_string()
                };
                AnimateError::Runtime(hint)
            } else {
                AnimateError::Runtime(format!("failed to spawn '{}': {e}", bin.display()))
            }
        })?;

        let stdin = child.stdin.take();
        let stderr = child.stderr.take();
        let stderr_thread = stderr.map(|mut pipe| {
            thread::spawn(move || {
                let mut tail: Vec<u8> = Vec::new();
                let mut buf = [0u8; 4096];
                while let Ok(n) = pipe.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    tail.extend_from_slice(&buf[..n]);
                    if tail.len() > STDERR_TAIL_LIMIT * 2 {
                        let drop_n = tail.len() - STDERR_TAIL_LIMIT;
                        tail.drain(..drop_n);
                    }
                }
                if tail.len() > STDERR_TAIL_LIMIT {
                    let drop_n = tail.len() - STDERR_TAIL_LIMIT;
                    tail.drain(..drop_n);
                }
                tail
            })
        });
        Ok(Self {
            child,
            stdin,
            stderr_thread,
            final_path: out_path.to_path_buf(),
            temp_guard,
        })
    }

    fn write_frame(&mut self, rgb: &[u8]) -> Result<(), String> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| "ffmpeg stdin closed unexpectedly".to_string())?;
        stdin
            .write_all(rgb)
            .map_err(|e| format!("writing raw frame to ffmpeg failed: {e}"))
    }

    fn collect_stderr(&mut self) -> String {
        let raw_bytes = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        let text = String::from_utf8_lossy(&raw_bytes);
        text.trim()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .rev()
            .take(6)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" | ")
    }

    fn finish(mut self) -> Result<(), String> {
        drop(self.stdin.take());
        let status = self
            .child
            .wait()
            .map_err(|e| format!("waiting on ffmpeg failed: {e}"))?;
        let stderr = self.collect_stderr();
        if !status.success() {
            return if stderr.is_empty() {
                Err(format!("ffmpeg exited with status {status}"))
            } else {
                Err(format!("ffmpeg exited with status {status}: {stderr}"))
            };
        }
        let meta = fs::metadata(self.temp_guard.path()).map_err(|e| {
            format!(
                "ffmpeg succeeded but temporary output '{}' is missing: {e}",
                self.temp_guard.path().display()
            )
        })?;
        if meta.len() == 0 {
            return Err("ffmpeg produced an empty MP4 output file".into());
        }
        fs::rename(self.temp_guard.path(), &self.final_path).map_err(|e| {
            format!(
                "failed to move encoded MP4 into '{}': {e}",
                self.final_path.display()
            )
        })?;
        self.temp_guard.disarm();
        Ok(())
    }

    fn abort_and_collect_stderr(mut self) -> (Option<String>, String) {
        drop(self.stdin.take());
        let status = match self.child.try_wait() {
            Ok(Some(st)) => Some(format!("ffmpeg exited with status {st}")),
            _ => {
                let _ = self.child.kill();
                self.child
                    .wait()
                    .ok()
                    .map(|st| format!("ffmpeg exited with status {st}"))
            }
        };
        let stderr = self.collect_stderr();
        // `self.temp_guard` drops here and removes the temporary MP4, leaving any existing
        // `self.final_path` untouched.
        (status, stderr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_panic_on_frame_zero_does_not_deadlock_bounded_pool() {
        let render = Arc::new(|frame: u32| -> Result<Vec<u8>, String> {
            assert!(frame != 0, "injected worker panic on frame 0");
            Ok(vec![frame as u8; 12])
        });
        let err = render_frames_ordered_with(0, 16, 4, render, |_, _| Ok(()))
            .expect_err("panic on frame 0 must surface as Err without deadlocking");
        assert!(err.contains("panicked on frame 0"), "{err}");
    }

    #[test]
    fn normalize_bitrate_canonicalizes_suffixes_and_rejects_out_of_range() {
        assert_eq!(normalize_bitrate("12M").unwrap(), "12000000");
        assert_eq!(normalize_bitrate("12m").unwrap(), "12000000");
        assert_eq!(normalize_bitrate("1g").unwrap(), "1000000000");
        assert_eq!(normalize_bitrate("2G").unwrap(), "2000000000");
        assert_eq!(normalize_bitrate("8500k").unwrap(), "8500000");
        assert!(normalize_bitrate("0").is_err());
        assert!(normalize_bitrate("500").is_err());
        assert!(normalize_bitrate("-12M").is_err());
        assert!(normalize_bitrate("100G").is_err());
    }

    #[test]
    fn reserve_temp_mp4_creates_unique_exclusive_files_and_cleans_up_on_drop() {
        let dir = std::env::temp_dir().join(format!("sculta_tmp_res_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let target = dir.join("clip.mp4");
        let g1 = reserve_temp_mp4(&target).unwrap();
        let g2 = reserve_temp_mp4(&target).unwrap();
        assert_ne!(g1.path(), g2.path());
        assert!(g1.path().exists());
        assert!(g2.path().exists());
        let p1 = g1.path().to_path_buf();
        drop(g1);
        assert!(!p1.exists(), "dropped guard must delete its own temp file");
        assert!(g2.path().exists(), "unrelated temp file must remain intact");
        drop(g2);
        let _ = fs::remove_dir_all(&dir);
    }
}
