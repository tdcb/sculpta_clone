//! The `clips` and `diff` subcommands (kept out of main.rs).
use crate::{clips, diff};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const USAGE: &str = "usage: sculta-rig clips bake --rig <rig.json> --recipes <recipes.json> --into <static.glb> --out <animated.glb>\n         [--only a,b,...] [--sidecar <clips.json>] [--meshedit <meshedit.json>]\n       sculta-rig diff <a.glb> <b.glb> [--anim [--only a,b]] [--match [--only node,node] [--skip-joints a,b]]     (or two .json files)";

fn fail(code: i32, msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(code)
}

fn read_json(p: &Path) -> serde_json::Value {
    let data = std::fs::read(p).unwrap_or_else(|e| fail(1, &format!("{}: {e}", p.display())));
    serde_json::from_slice(&data).unwrap_or_else(|e| fail(1, &format!("{}: {e}", p.display())))
}

/// `sculta-rig clips <args>`; args after the word `clips`.
pub fn clips_cmd(args: &[String]) {
    if args.first().map(String::as_str) == Some("solve") {
        let [_, rig_path, spec_path] = args else {
            fail(2, "usage: sculta-rig clips solve <rig.json> <solve.json>");
        };
        let go = || -> Result<[f64; 9], String> {
            let rig = clips::rig::Rig::parse(read_json(Path::new(rig_path)))?;
            let doc = read_json(Path::new(spec_path));
            let ik = clips::ik::Ik::parse(&rig, &doc["ik"])?;
            let hold = clips::ik::Hold::parse(&doc["hold"])?;
            let mut log = vec![];
            let clip = clips::clip::Clip::parse(&rig, None, &doc["clip"], &mut log)?;
            let from = clips::ik::From {
                start: [0.0; 9],
                rest_x: [0.0; 9],
                pull: None,
            };
            let angles = ik.solve(&rig, &clip, 0.0, &hold, &from, &mut log)?;
            for line in log {
                eprintln!("{line}");
            }
            Ok(angles)
        };
        match go() {
            Ok(angles) => println!("{}", serde_json::json!(angles)),
            Err(e) => fail(1, &format!("clips solve: {e}")),
        }
        return;
    }
    if args.first().map(String::as_str) != Some("bake") {
        fail(2, USAGE);
    }
    let (mut rig, mut recipes, mut into, mut out, mut sidecar, mut only) =
        (None, None, None, None, None, None);
    let mut meshedit = None;
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        let Some(v) = it.next() else { fail(2, USAGE) };
        match a.as_str() {
            "--rig" => rig = Some(PathBuf::from(v)),
            "--recipes" => recipes = Some(PathBuf::from(v)),
            "--into" => into = Some(PathBuf::from(v)),
            "--out" => out = Some(PathBuf::from(v)),
            "--sidecar" => sidecar = Some(PathBuf::from(v)),
            "--meshedit" => meshedit = Some(PathBuf::from(v)),
            "--only" => {
                only = Some(
                    v.split(',')
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                        .collect::<Vec<_>>(),
                )
            }
            _ => fail(2, &format!("unknown option {a}\n{USAGE}")),
        }
    }
    let (Some(rig), Some(recipes), Some(into), Some(out)) = (rig, recipes, into, out) else {
        fail(2, USAGE)
    };
    let t = Instant::now();
    let tag = out
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let data =
        std::fs::read(&into).unwrap_or_else(|e| fail(1, &format!("{}: {e}", into.display())));
    let model = out
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let r = clips::bake_into(
        &data,
        read_json(&rig),
        &read_json(&recipes),
        only.as_deref(),
        &model,
        meshedit.as_ref().map(|p| read_json(p)).as_ref(),
    )
    .unwrap_or_else(|e| fail(1, &format!("{tag}: clips bake failed: {e}")));
    let sidecar = sidecar.unwrap_or_else(|| out.with_extension("clips.json"));
    // written beside the target, then moved over it in one step: a server that bundles it never sees it missing
    let put = |p: &Path, bytes: &[u8]| {
        let tmp = p.with_extension("tmp");
        std::fs::write(&tmp, bytes)
            .and_then(|_| std::fs::rename(&tmp, p))
            .unwrap_or_else(|e| fail(1, &format!("{}: {e}", p.display())))
    };
    put(&out, &r.glb);
    let mut text = serde_json::to_string_pretty(&r.clips_json).unwrap_or_default();
    text.push('\n');
    put(&sidecar, text.as_bytes());
    for l in &r.log {
        eprintln!("{l}");
    }
    println!(
        "clips bake {tag} {} clips {:.2}s",
        r.log.iter().filter(|l| l.starts_with("CLIP ")).count(),
        t.elapsed().as_secs_f32()
    );
}

/// `sculta-rig diff <a> <b> [--anim]`; args after the word `diff`.
pub fn diff_cmd(args: &[String]) {
    let (mut anim, mut matching, mut skip, mut only, mut files) =
        (false, false, Vec::new(), None, Vec::new());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--anim" => anim = true,
            "--match" => matching = true,
            "--skip-joints" => match it.next() {
                Some(v) => skip = v.split(',').map(String::from).collect(),
                None => fail(2, USAGE),
            },
            "--only" => match it.next() {
                Some(v) => only = Some(v.split(',').map(String::from).collect::<Vec<_>>()),
                None => fail(2, USAGE),
            },
            f if !f.starts_with("--") => files.push(f),
            _ => fail(2, USAGE),
        }
    }
    if files.len() != 2 {
        fail(2, USAGE);
    }
    match diff::run_mode(
        files[0],
        files[1],
        anim,
        matching.then_some(skip.as_slice()),
        only.as_deref(),
    ) {
        Ok(lines) if lines.is_empty() => println!("same"),
        Ok(lines) => {
            lines.iter().for_each(|l| println!("{l}"));
            // `--match` prints a line per node; only a MATCH FAILED line is a miss
            if !matching || lines.last().is_some_and(|l| l == "MATCH FAILED") {
                std::process::exit(1)
            }
        }
        Err(e) => fail(1, &format!("diff failed: {e}")),
    }
}
