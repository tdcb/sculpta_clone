//! `sculta-rig item`: build one fitted item from a fit.json and write it as a GLB on a base's skeleton.
use crate::{fit::Fit, glasses, glb, hats, item};
use std::time::Instant;

pub const USAGE: &str =
    "usage: sculta-rig item --fit <fit.json> --item <slot/id> --base <base.glb> --out <item.glb> [--with-base] | sculta-rig item --fit <fit.json> --item <slot/id> --layout <layout.json>";

fn run_inner(args: &[String]) -> Result<String, (i32, String)> {
    let (mut fit_p, mut id, mut base_p, mut out_p, mut with_base) = (None, None, None, None, false);
    let mut tops_p: Option<String> = None;
    let mut layout = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--with-base" {
            with_base = true;
            continue;
        }
        let v = it.next().ok_or((2, USAGE.to_string()))?;
        match a.as_str() {
            "--fit" => fit_p = Some(v.clone()),
            "--item" => id = Some(v.clone()),
            "--base" => base_p = Some(v.clone()),
            "--out" => out_p = Some(v.clone()),
            "--tops" => tops_p = Some(v.clone()),
            "--layout" => layout = Some(v.clone()),
            _ => return Err((2, format!("unknown option {a}\n{USAGE}"))),
        }
    }
    let (Some(fit_p), Some(id)) = (fit_p, id) else {
        return Err((2, USAGE.to_string()));
    };
    if base_p.is_some() != out_p.is_some()
        || (layout.is_none() && out_p.is_none())
        || (with_base && base_p.is_none())
    {
        return Err((2, USAGE.to_string()));
    }
    let fail = |e: String| (1, format!("item {id}: {e}"));
    let t = Instant::now();
    let doc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&fit_p).map_err(|e| fail(format!("{fit_p}: {e}")))?)
            .map_err(|e| fail(format!("{fit_p}: {e}")))?;
    let fit = Fit::from_json(&doc).map_err(fail)?;
    let built = match (&tops_p, id.starts_with("top/")) {
        (Some(p), true) => {
            let tops: serde_json::Value =
                serde_json::from_slice(&std::fs::read(p).map_err(|e| fail(format!("{p}: {e}")))?)
                    .map_err(|e| fail(format!("{p}: {e}")))?;
            crate::tops::build(&fit, &tops, &id).map_err(fail)?
        }
        (None, true) => return Err(fail("a top needs --tops <tops.json>".into())),
        _ if id.starts_with("glasses/") => glasses::build(&fit, &doc, &id).map_err(fail)?,
        _ => hats::build(&fit, &doc, &id).map_err(fail)?,
    };
    if let Some(path) = layout {
        std::fs::write(&path, built.rig_layout.to_string())
            .map_err(|e| fail(format!("{path}: {e}")))?;
        if out_p.is_none() {
            return Ok(format!("item {id} layout -> {path}"));
        }
    }
    let (Some(base_p), Some(out_p)) = (base_p, out_p) else {
        return Err((2, USAGE.to_string()));
    };
    let base = glb::parse(&std::fs::read(&base_p).map_err(|e| fail(format!("{base_p}: {e}")))?)
        .map_err(fail)?;
    let (bytes, tris, verts) = item::write_item(&fit, &base, &built, with_base).map_err(fail)?;
    std::fs::write(&out_p, &bytes).map_err(|e| fail(format!("{out_p}: {e}")))?;
    Ok(format!(
        "item {id} {tris} tris {verts} verts {} KB {:.2}s -> {out_p}",
        bytes.len() / 1024,
        t.elapsed().as_secs_f32()
    ))
}

/// Exit code 0 (ok), 1 (failed) or 2 (bad arguments); one line on stdout / stderr.
pub fn run(args: &[String]) -> i32 {
    match run_inner(args) {
        Ok(line) => {
            println!("{line}");
            0
        }
        Err((code, msg)) => {
            eprintln!("{msg}");
            code
        }
    }
}
