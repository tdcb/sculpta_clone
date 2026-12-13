use sculta_rig::{glb, mask_rgba, render_glb, write_png, View};
use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

const USAGE: &str = "usage: sculta-rig render <glb> --show <node,node,...> [--mask <node>] --out <png> [--mask-out <png>]\n         [--size 600x720] [--ortho 1.9] [--cam-height 0.75] [--yaw 0] [--dist 6]\n         [--clip <name> --time <seconds>]   pose of a clip (see `sculta-rig clips <glb>`)\n       sculta-rig clips <glb> | pose <glb> ... | check <name> <glb> ...   (sculta-rig check for the list)\n       sculta-rig item --fit <fit.json> --item <slot>/<id> --base <base.glb> --out <item.glb> [--with-base] [--tops <tops.json>]
       sculta-rig clips bake --rig <rig.json> --recipes <recipes.json> --into <static.glb> --out <animated.glb> [--only a,b] [--sidecar <clips.json>]
       sculta-rig face --face <face.json> --base <base.glb> --out <face.glb>   the face meshes on the base's skeleton
       sculta-rig base --json <base.json> --out <base.glb> [--no-decimate] [--rig <rig.json>]\n       sculta-rig diff <a.glb> <b.glb> [--anim [--only a,b]]     (or two .json files)";

/// The heap cap (SCULTA_RIG_MAX_MEM_MB, default 4096, 0 = none): past it an allocation fails and the run stops with
/// one line and exit 1 instead of pushing the machine into swap or the out-of-memory killer. Only blocks
/// of 64 KiB and more are counted: a runaway size from bad input is always one big block, and counting every small one
/// would serialise the worker threads on the counter.
struct Capped;
static USED: AtomicUsize = AtomicUsize::new(0);
static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);
const BIG: usize = 1 << 16;

/// The counted size of a block.
fn big(n: usize) -> usize {
    if n >= BIG {
        n
    } else {
        0
    }
}

/// The one-line stop for a block that does not fit: over the cap, or refused by the system (a null return would abort
/// the process instead). A best-effort `writeln!` to the unbuffered stderr: no allocation, no panic.
fn oom(n: usize) -> ! {
    let _ = writeln!(
        std::io::stderr(),
        "sculta-rig: out of memory: a {} MB block does not fit the {} MB cap or the machine (SCULTA_RIG_MAX_MEM_MB); check the input's sizes",
        n >> 20,
        LIMIT.load(Relaxed) >> 20
    );
    std::process::exit(1)
}

/// Counts `n` more bytes; the reservation is published only if it stays within the cap.
fn take(n: usize) {
    if n == 0 {
        return;
    }
    let cap = LIMIT.load(Relaxed);
    let mut cur = USED.load(Relaxed);
    loop {
        let Some(next) = cur.checked_add(n).filter(|&t| t <= cap) else {
            oom(n)
        };
        match USED.compare_exchange_weak(cur, next, Relaxed, Relaxed) {
            Ok(_) => return,
            Err(now) => cur = now,
        }
    }
}

// SAFETY: every call goes to the system allocator with the caller's own layout and pointer; the counter only ends the
// process before forwarding an allocation that would pass the cap.
unsafe impl GlobalAlloc for Capped {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        take(big(l.size()));
        // SAFETY: forwarded unchanged; the caller upholds alloc's contract.
        let p = unsafe { System.alloc(l) };
        if p.is_null() {
            oom(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        take(big(l.size()));
        // SAFETY: forwarded unchanged; the caller upholds alloc_zeroed's contract.
        let p = unsafe { System.alloc_zeroed(l) };
        if p.is_null() {
            oom(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: p was allocated by this allocator (so by System) with layout l.
        unsafe { System.dealloc(p, l) };
        if l.size() >= BIG {
            USED.fetch_sub(l.size(), Relaxed);
        }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        let (old, now) = (big(l.size()), big(new));
        take(now.saturating_sub(old));
        // SAFETY: p was allocated by System with layout l; the caller upholds realloc's contract for `new`.
        let q = unsafe { System.realloc(p, l, new) };
        if q.is_null() {
            oom(new);
        }
        USED.fetch_sub(old.saturating_sub(now), Relaxed);
        q
    }
}

#[global_allocator]
static HEAP: Capped = Capped;

fn die(code: i32, msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(code)
}

/// Crash and hang guards for callers (scripts, agents): a panic prints one line and exits 1, a run longer than
/// SCULTA_RIG_TIMEOUT seconds (default 600, 0 = off) exits 1 instead of hanging its caller, and the heap cap is set.
fn guard() {
    std::panic::set_hook(Box::new(|info| {
        let p = info.payload();
        if let Some(sculta_rig::BadInput(msg)) = p.downcast_ref::<sculta_rig::BadInput>() {
            eprintln!("sculta-rig: {msg}");
            std::process::exit(1);
        }
        let msg = p
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        let at = info
            .location()
            .map(|l| format!(" at {}:{}", l.file(), l.line()))
            .unwrap_or_default();
        eprintln!("sculta-rig: internal error: {msg}{at}");
        std::process::exit(1);
    }));
    let mb = std::env::var("SCULTA_RIG_MAX_MEM_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4096);
    if mb > 0 {
        LIMIT.store(mb.saturating_mul(1 << 20), Relaxed);
    }
    let secs = std::env::var("SCULTA_RIG_TIMEOUT")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(600);
    if secs > 0 {
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(secs));
            eprintln!("sculta-rig: timed out after {secs} s (SCULTA_RIG_TIMEOUT)");
            std::process::exit(1);
        });
    }
}

fn main() {
    guard();
    let args: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|a| {
            a.into_string()
                .unwrap_or_else(|_| die(2, &format!("arguments must be UTF-8\n{USAGE}")))
        })
        .collect();
    match args.first().map(String::as_str) {
        Some("base") => std::process::exit(sculta_rig::base::cli::run(&args[1..])),
        Some("item") => std::process::exit(sculta_rig::cli_item::run(&args[1..])),
        Some("face") => std::process::exit(sculta_rig::face::run(&args[1..])),
        Some("clips") if matches!(args.get(1).map(String::as_str), Some("bake" | "solve")) => {
            return sculta_rig::clips_cli::clips_cmd(&args[1..])
        }
        Some("diff") => return sculta_rig::clips_cli::diff_cmd(&args[1..]),
        Some("check" | "clips" | "pose") => std::process::exit(sculta_rig::check::run(&args)),
        _ => {}
    }
    if args.first().map(String::as_str) != Some("render") {
        die(2, USAGE);
    }
    let (mut glb_path, mut show, mut mask, mut out, mut mask_out) =
        (None, Vec::new(), None, None, None);
    let mut view = View {
        size: (600, 720),
        ortho: 1.9,
        cam_height: 0.75,
        yaw_deg: 0.0,
        dist: 6.0,
    };
    let (mut clip, mut time) = (None::<String>, 0.0f64);
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        if !a.starts_with("--") {
            if glb_path.replace(PathBuf::from(a)).is_some() {
                die(2, USAGE);
            }
            continue;
        }
        let Some(v) = it.next() else { die(2, USAGE) };
        let num = |s: &str| {
            s.parse::<f32>()
                .ok()
                .filter(|x| x.is_finite())
                .unwrap_or_else(|| die(2, &format!("bad number '{s}'\n{USAGE}")))
        };
        match a.as_str() {
            "--show" => {
                show = v
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            }
            "--mask" => mask = (v != "none").then(|| v.clone()),
            "--out" => out = Some(PathBuf::from(v)),
            "--mask-out" => mask_out = Some(PathBuf::from(v)),
            "--size" => match v
                .split_once('x')
                .map(|(w, h)| (w.parse::<usize>(), h.parse::<usize>()))
            {
                Some((Ok(w), Ok(h)))
                    if w > 0 && w.checked_mul(h).is_some_and(|n| n > 0 && n <= 16_000_000) =>
                {
                    view.size = (w, h)
                }
                _ => die(
                    2,
                    &format!("bad --size '{v}' (WxH, at most 16000000 pixels)"),
                ),
            },
            "--clip" => clip = Some(v.clone()),
            "--time" => time = f64::from(num(v)),
            "--ortho" => {
                view.ortho = num(v);
                if view.ortho <= 0.0 {
                    die(2, &format!("bad --ortho '{v}' (want > 0)\n{USAGE}"));
                }
            }
            "--cam-height" => view.cam_height = num(v),
            "--yaw" => view.yaw_deg = num(v),
            "--dist" => view.dist = num(v),
            _ => die(2, &format!("unknown option {a}\n{USAGE}")),
        }
    }
    let (Some(glb_path), Some(out)) = (glb_path, out) else {
        die(2, USAGE)
    };
    let tag = out
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let fail = |e: String| -> ! { die(1, &format!("{tag}: render failed: {e}")) };
    let data =
        std::fs::read(&glb_path).unwrap_or_else(|e| fail(format!("{}: {e}", glb_path.display())));
    let g = glb::parse(&data).unwrap_or_else(|e| fail(e));
    let t = Instant::now();
    let r = match &clip {
        Some(c) => sculta_rig::rig::render_posed(&g, &show, mask.as_deref(), &view, c, time),
        None => render_glb(&g, &show, mask.as_deref(), &view),
    }
    .unwrap_or_else(|e| fail(e));
    let secs = t.elapsed().as_secs_f32();
    write_png(&out, view.size.0, view.size.1, &r.color).unwrap_or_else(|e| fail(e));
    if let Some(m) = mask_out {
        write_png(&m, view.size.0, view.size.1, &mask_rgba(&r.mask)).unwrap_or_else(|e| fail(e));
    }
    println!("render {tag} {secs:.2}s");
}
