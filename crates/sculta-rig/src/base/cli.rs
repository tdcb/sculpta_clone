//! `sculta-rig base --json <base.json> --out <base.glb> [--no-decimate] [--rig <rig.json>]`
use super::{build, Options};
use std::path::PathBuf;

const USAGE: &str =
    "usage: sculta-rig base --json <base.json> --out <base.glb> [--no-decimate] [--rig <rig.json>] [--mesh-data <mesh.json>]";

/// Runs the subcommand; the exit code.
pub fn run(args: &[String]) -> i32 {
    let (mut json, mut out, mut rig, mut decimate) =
        (None::<PathBuf>, None::<PathBuf>, None::<PathBuf>, true);
    let mut mesh_data = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--no-decimate" => decimate = false,
            "--json" | "--out" | "--rig" | "--mesh-data" => {
                let Some(v) = it.next() else {
                    eprintln!("{USAGE}");
                    return 2;
                };
                let slot = match a.as_str() {
                    "--json" => &mut json,
                    "--out" => &mut out,
                    "--rig" => &mut rig,
                    _ => &mut mesh_data,
                };
                *slot = Some(PathBuf::from(v));
            }
            _ => {
                eprintln!("unknown option {a}\n{USAGE}");
                return 2;
            }
        }
    }
    let (Some(json), Some(out)) = (json, out) else {
        eprintln!("{USAGE}");
        return 2;
    };
    let go = || -> Result<(), String> {
        let text =
            std::fs::read_to_string(&json).map_err(|e| format!("{}: {e}", json.display()))?;
        let doc: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", json.display()))?;
        let built = build(&doc, Options { decimate })?;
        let (glb, tris, verts) = built.glb()?;
        std::fs::write(&out, &glb).map_err(|e| format!("{}: {e}", out.display()))?;
        for line in &built.report {
            println!("{line}");
        }
        println!(
            "base {} ({} bytes, {tris} triangles, {verts} vertices)",
            out.display(),
            glb.len()
        );
        if let Some(r) = rig {
            let doc = serde_json::json!({"bones": built.skeleton.rig_json()});
            std::fs::write(&r, doc.to_string()).map_err(|e| format!("{}: {e}", r.display()))?;
        }
        if let Some(path) = mesh_data {
            let data = built.mesh_data(&doc)?;
            std::fs::write(&path, data.to_string())
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        Ok(())
    };
    match go() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("base: {e}");
            1
        }
    }
}
