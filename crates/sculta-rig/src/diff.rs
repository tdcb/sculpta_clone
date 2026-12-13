//! `sculta-rig diff a b`: compare two GLBs (or two JSON files) against fixed tolerances.
//! Prints `same`, or one line per mesh or clip outside tolerance. Compared by name, never by bytes:
//! static (default): per mesh node, primitive and vertex counts, POSITION, every morph target's POSITION delta by target
//! name and its resulting normals; `--anim`: per animation, the channel set, the duration and every node's translation,
//! rotation and scale and every mesh's morph weights sampled at each frame; two `.json` files: numbers within 1e-6.
use crate::glb::{self, Glb};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub const POS_TOL: f64 = 2e-5;
pub const NORMAL_DEG: f64 = 1.0;
pub const T_TOL: f64 = 1e-5;
pub const ROT_TOL: f64 = 1e-4;
pub const SCALE_TOL: f64 = 1e-5;
pub const WEIGHT_TOL: f64 = 1e-5;
pub const JSON_TOL: f64 = 1e-6;

/// Accessor values as f64 rows (floats and normalized/plain integers; no sparse), bounded by the accessor's bufferView.
pub fn accessor(g: &Glb, i: usize) -> Result<(Vec<f64>, usize), String> {
    g.read(i)
}

/// The accessor a JSON reference names, read: `None` for an absent reference (Null), an error for a present one that
/// is not an accessor index or cannot be read.
fn read_ref(g: &Glb, r: &Value) -> Result<Option<(Vec<f64>, usize)>, String> {
    if r.is_null() {
        return Ok(None);
    }
    let i = glb::idx(r).ok_or_else(|| format!("accessor reference {r} is not an index"))?;
    accessor(g, i).map(Some)
}

/// `read_ref`, with a read error of a present reference put into `bad` as a difference on side `side`.
fn soft(
    g: &Glb,
    r: &Value,
    what: &str,
    side: &str,
    bad: &mut Vec<String>,
) -> Option<(Vec<f64>, usize)> {
    read_ref(g, r).unwrap_or_else(|e| {
        bad.push(format!("{what}: {side} {e}"));
        None
    })
}

/// Both sides of a fallible read, an error labelled by its side.
fn pair<T>(a: Result<T, String>, b: Result<T, String>) -> Result<(T, T), String> {
    Ok((
        a.map_err(|e| format!("a: {e}"))?,
        b.map_err(|e| format!("b: {e}"))?,
    ))
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

fn node_names(g: &Glb) -> Vec<String> {
    g.json["nodes"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|n| n["name"].as_str().unwrap_or("").to_string())
        .collect()
}

fn mesh_nodes(g: &Glb) -> Result<BTreeMap<String, usize>, String> {
    let meshes = g.json["meshes"].as_array().map_or(0, Vec::len);
    let mut m = BTreeMap::new();
    for n in g.json["nodes"].as_array().into_iter().flatten() {
        let (Some(name), Some(mi)) = (n["name"].as_str(), n.get("mesh")) else {
            continue;
        };
        let i = glb::idx(mi)
            .filter(|&i| i < meshes)
            .ok_or_else(|| format!("node {name}: mesh {mi} is not one of the {meshes} meshes"))?;
        m.entry(name.to_string()).or_insert(i);
    }
    Ok(m)
}

fn target_names(g: &Glb, mesh: usize) -> Vec<String> {
    g.json["meshes"][mesh]["extras"]["targetNames"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_str().map(String::from))
        .collect()
}

fn angle_deg(a: &[f64], b: &[f64]) -> f64 {
    let (da, db): (f64, f64) = (
        a.iter().map(|x| x * x).sum::<f64>().sqrt(),
        b.iter().map(|x| x * x).sum::<f64>().sqrt(),
    );
    if da == 0.0 || db == 0.0 {
        return if da == db { 0.0 } else { 180.0 };
    }
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / (da * db);
    dot.clamp(-1.0, 1.0).acos().to_degrees()
}

/// Static comparison: one line per mesh outside tolerance.
pub fn compare_meshes(a: &Glb, b: &Glb) -> Vec<String> {
    let (ma, mb) = match pair(mesh_nodes(a), mesh_nodes(b)) {
        Ok(m) => m,
        Err(e) => return vec![e],
    };
    let mut lines = Vec::new();
    for name in ma.keys().chain(mb.keys()).collect::<BTreeSet<_>>() {
        let (Some(&ia), Some(&ib)) = (ma.get(name), mb.get(name)) else {
            lines.push(format!(
                "mesh {name}: only in {}",
                if ma.contains_key(name) { "a" } else { "b" }
            ));
            continue;
        };
        let mut bad: Vec<String> = Vec::new();
        let (pa, pb) = (
            &a.json["meshes"][ia]["primitives"],
            &b.json["meshes"][ib]["primitives"],
        );
        let (na, nb) = (
            pa.as_array().map_or(0, Vec::len),
            pb.as_array().map_or(0, Vec::len),
        );
        if na != nb {
            lines.push(format!("mesh {name}: {na} vs {nb} primitives"));
            continue;
        }
        let (ta, tb) = (target_names(a, ia), target_names(b, ib));
        let only_a: Vec<_> = ta.iter().filter(|t| !tb.contains(t)).collect();
        let only_b: Vec<_> = tb.iter().filter(|t| !ta.contains(t)).collect();
        if !only_a.is_empty() || !only_b.is_empty() {
            bad.push(format!(
                "targets only in a {only_a:?}, only in b {only_b:?}"
            ));
        }
        for p in 0..na {
            let n0 = bad.len();
            let (xa_, xb_) = (
                soft(
                    a,
                    &pa[p]["attributes"]["POSITION"],
                    &format!("prim {p} POSITION"),
                    "a",
                    &mut bad,
                ),
                soft(
                    b,
                    &pb[p]["attributes"]["POSITION"],
                    &format!("prim {p} POSITION"),
                    "b",
                    &mut bad,
                ),
            );
            let (Some((xa, _)), Some((xb, _))) = (xa_, xb_) else {
                if bad.len() == n0 {
                    bad.push("no POSITION".into());
                }
                continue;
            };
            if xa.len() != xb.len() {
                bad.push(format!(
                    "prim {p}: {} vs {} vertices",
                    xa.len() / 3,
                    xb.len() / 3
                ));
                continue;
            }
            let d = max_abs_diff(&xa, &xb);
            if d > POS_TOL {
                bad.push(format!("prim {p}: POSITION {d:.2e}"));
            }
            let (na_, nb_) = (
                soft(
                    a,
                    &pa[p]["attributes"]["NORMAL"],
                    &format!("prim {p} NORMAL"),
                    "a",
                    &mut bad,
                ),
                soft(
                    b,
                    &pb[p]["attributes"]["NORMAL"],
                    &format!("prim {p} NORMAL"),
                    "b",
                    &mut bad,
                ),
            );
            for (k, t) in ta.iter().enumerate() {
                let Some(kb) = tb.iter().position(|x| x == t) else {
                    continue;
                };
                let tgt = |g: &Glb,
                           side: &str,
                           prim: &Value,
                           k: usize,
                           attr: &str,
                           bad: &mut Vec<String>|
                 -> Option<Vec<f64>> {
                    let what = format!("prim {p} target {t} {attr}");
                    soft(g, &prim["targets"][k][attr], &what, side, bad).map(|r| r.0)
                };
                if let (Some(da), Some(db)) = (
                    tgt(a, "a", &pa[p], k, "POSITION", &mut bad),
                    tgt(b, "b", &pb[p], kb, "POSITION", &mut bad),
                ) {
                    let d = max_abs_diff(&da, &db);
                    if d > POS_TOL {
                        bad.push(format!("prim {p} target {t}: POSITION delta {d:.2e}"));
                    }
                }
                let (dna, dnb) = (
                    tgt(a, "a", &pa[p], k, "NORMAL", &mut bad),
                    tgt(b, "b", &pb[p], kb, "NORMAL", &mut bad),
                );
                match (dna, dnb, &na_, &nb_) {
                    (Some(da), Some(db), Some((ba, _)), Some((bb, _)))
                        if ba.len() == da.len() && bb.len() == db.len() && da.len() == db.len() =>
                    {
                        let worst = (0..da.len() / 3)
                            .map(|v| {
                                let n1: Vec<f64> =
                                    (0..3).map(|c| ba[v * 3 + c] + da[v * 3 + c]).collect();
                                let n2: Vec<f64> =
                                    (0..3).map(|c| bb[v * 3 + c] + db[v * 3 + c]).collect();
                                angle_deg(&n1, &n2)
                            })
                            .fold(0.0, f64::max);
                        if worst > NORMAL_DEG {
                            bad.push(format!("prim {p} target {t}: normals {worst:.2} deg"));
                        }
                    }
                    (None, None, ..) => {}
                    (Some(_), None, ..) | (None, Some(_), ..) => {
                        bad.push(format!("prim {p} target {t}: NORMAL on one side only"))
                    }
                    _ => {}
                }
            }
        }
        if !bad.is_empty() {
            lines.push(format!("mesh {name}: {}", bad.join("; ")));
        }
    }
    lines
}

fn joint_names(g: &Glb) -> Result<Vec<String>, String> {
    let names = node_names(g);
    g.json["skins"][0]["joints"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|j| {
            glb::idx(j)
                .and_then(|i| names.get(i))
                .cloned()
                .ok_or_else(|| format!("skin joint {j} is not a node"))
        })
        .collect()
}

/// Largest numeric difference between two material JSON values; structural differences go to `faults` (texture slot
/// indices and names are writer artefacts).
fn mat_diff(a: &Value, b: &Value, path: &str, faults: &mut Vec<String>) -> f64 {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let keys: BTreeSet<&String> = x.keys().chain(y.keys()).collect();
            keys.into_iter()
                .filter(|k| !matches!(k.as_str(), "index" | "name"))
                .map(|k| match (x.get(k), y.get(k)) {
                    (Some(p), Some(q)) => mat_diff(p, q, &format!("{path}.{k}"), faults),
                    _ => {
                        faults.push(format!("material {path}.{k} on one side only"));
                        0.0
                    }
                })
                .fold(0.0, f64::max)
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => x
            .iter()
            .zip(y)
            .enumerate()
            .map(|(i, (p, q))| mat_diff(p, q, &format!("{path}[{i}]"), faults))
            .fold(0.0, f64::max),
        (Value::Number(x), Value::Number(y)) => {
            (x.as_f64().unwrap_or(0.0) - y.as_f64().unwrap_or(0.0)).abs()
        }
        _ => {
            if a != b {
                faults.push(format!("material {path}: {a} vs {b}"));
            }
            0.0
        }
    }
}

type Attr = Option<(Vec<f64>, usize)>;

fn row(v: &Attr, i: usize) -> Vec<f64> {
    v.as_ref()
        .map_or(vec![], |(d, n)| d[i * n..(i + 1) * n].to_vec())
}

/// Bone name -> weight of one vertex (weights above zero), by joint name.
fn influences(j: &Attr, w: &Attr, names: &[String], i: usize) -> BTreeMap<String, f64> {
    let (jr, wr) = (row(j, i), row(w, i));
    jr.iter()
        .zip(&wr)
        .filter(|(_, w)| **w > 0.0)
        .map(|(k, w)| (names.get(*k as usize).cloned().unwrap_or_default(), *w))
        .collect()
}

fn dominant(j: &Attr, w: &Attr, names: &[String], i: usize) -> String {
    let wr = row(w, i);
    let k = (0..wr.len()).fold(0, |m, k| if wr[k] > wr[m] { k } else { m });
    row(j, i)
        .get(k)
        .and_then(|&x| names.get(x as usize))
        .cloned()
        .unwrap_or_default()
}

fn l2(x: &[f64], y: &[f64]) -> f64 {
    x.iter()
        .zip(y)
        .map(|(p, q)| (p - q).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn prims(g: &Glb, mesh: usize) -> Vec<Value> {
    g.json["meshes"][mesh]["primitives"]
        .as_array()
        .cloned()
        .unwrap_or_default()
}

/// A primitive's attribute; a present one that cannot be read is a fault on `side`.
fn attr(g: &Glb, pr: &Value, k: &str, side: &str, faults: &mut Vec<String>) -> Attr {
    soft(g, &pr["attributes"][k], k, side, faults)
}

/// A morph target's attribute (targets list accessors directly).
fn tattr(g: &Glb, t: &Value, k: &str, side: &str, faults: &mut Vec<String>) -> Attr {
    soft(g, &t[k], &format!("target {k}"), side, faults)
}

/// Triangles of a primitive: its indices' count / 3 (its vertex count / 3 without indices).
fn tri_count(g: &Glb, pr: &Value, side: &str, faults: &mut Vec<String>) -> usize {
    let (r, key) = if pr["indices"].is_null() {
        (&pr["attributes"]["POSITION"], "POSITION")
    } else {
        (&pr["indices"], "indices")
    };
    match glb::idx(r)
        .and_then(|i| g.json["accessors"].get(i))
        .and_then(|a| glb::idx(&a["count"]))
    {
        Some(c) => c / 3,
        None => {
            if !r.is_null() {
                faults.push(format!("{side} {key} {r} are not an accessor"));
            }
            0
        }
    }
}

/// Skin line: joint names (order) and inverse-bind matrices by joint name.
fn skin_line(
    a: &Glb,
    b: &Glb,
    (fa, fb): (&[String], &[String]),
    skip: &[String],
) -> Option<(bool, String)> {
    let (ja, jb): (Vec<String>, Vec<String>) = (
        fa.iter().filter(|n| !skip.contains(n)).cloned().collect(),
        fb.iter().filter(|n| !skip.contains(n)).cloned().collect(),
    );
    if ja.is_empty() && jb.is_empty() {
        return None;
    }
    let mut f = vec![];
    if ja != jb {
        let (sa, sb): (BTreeSet<_>, BTreeSet<_>) = (ja.iter().collect(), jb.iter().collect());
        let same = ja
            .iter()
            .filter(|n| sb.contains(n))
            .eq(jb.iter().filter(|n| sa.contains(n)));
        f.push(format!(
            "joints differ ({} vs {}; only cand {:?}, only gold {:?}; common order {})",
            ja.len(),
            jb.len(),
            sa.difference(&sb).collect::<Vec<_>>(),
            sb.difference(&sa).collect::<Vec<_>>(),
            if same { "same" } else { "DIFFERENT" }
        ));
    }
    let ibm =
        |g: &Glb| read_ref(g, &g.json["skins"][0]["inverseBindMatrices"]).map(|x| x.map(|x| x.0));
    let mut worst = 0.0f64;
    let (ia, ib) = (ibm(a), ibm(b));
    for (side, r) in [("cand", &ia), ("gold", &ib)] {
        if let Err(e) = r {
            f.push(format!("inverse-bind {side}: {e}"));
        }
    }
    if let (Ok(Some(x)), Ok(Some(y))) = (ia, ib) {
        let by = |names: &[String], v: &[f64]| -> BTreeMap<String, Vec<f64>> {
            names
                .iter()
                .cloned()
                .zip(v.chunks(16).map(<[f64]>::to_vec))
                .collect()
        };
        let (x, y) = (by(fa, &x), by(fb, &y));
        for (n, m) in x.iter().filter(|(n, _)| !skip.contains(n)) {
            if let Some(o) = y.get(n) {
                worst = worst.max(max_abs_diff(m, o));
            }
        }
    }
    if worst > 1e-6 {
        f.push(format!("inverse-bind {worst:.2e} > 1e-6"));
    }
    Some((
        f.is_empty(),
        format!(
            "{} skin joints={}/{} ibm={worst:.2e}{}",
            if f.is_empty() { "OK  " } else { "FAIL" },
            ja.len(),
            jb.len(),
            f.iter().map(|x| format!("; {x}")).collect::<String>()
        ),
    ))
}

const MATCH_BARS: [(&str, f64); 8] = [
    ("pos", POS_TOL),
    ("nrm", 1e-3),
    ("uv", 1e-5),
    ("uv1", 1e-5),
    ("col", 9.5e-3), // one 8-bit step at most (the byte colour rounds a shade that sits on a boundary the other way)
    ("w", 1e-6),
    ("morph", POS_TOL),
    ("mnrm", 1e-3),
];

/// One primitive pair: worst values per quantity into `worst`, problems into `faults`; returns (tris, golden vertices
/// never hit, normals over 1e-3, material difference).
fn match_prim(
    a: &Glb,
    b: &Glb,
    (p, q): (&Value, &Value),
    (ja, jb): (&[String], &[String]),
    worst: &mut BTreeMap<&'static str, f64>,
    faults: &mut Vec<String>,
) -> ((usize, usize), usize, usize, f64) {
    let tris = (
        tri_count(a, p, "candidate", faults),
        tri_count(b, q, "golden", faults),
    );
    let (Some((cpos, cpc)), Some((gpos, gpc))) = (
        attr(a, p, "POSITION", "candidate", faults),
        attr(b, q, "POSITION", "golden", faults),
    ) else {
        faults.push("no POSITION".into());
        return (tris, 0, 0, 0.0);
    };
    if cpc != 3 || gpc != 3 {
        faults.push("POSITION is not VEC3".into());
        return (tris, 0, 0, 0.0);
    }
    let (cn, gn) = (
        attr(a, p, "NORMAL", "candidate", faults),
        attr(b, q, "NORMAL", "golden", faults),
    );
    let (cu, gu) = (
        attr(a, p, "TEXCOORD_0", "candidate", faults),
        attr(b, q, "TEXCOORD_0", "golden", faults),
    );
    let (cu1, gu1) = (
        attr(a, p, "TEXCOORD_1", "candidate", faults),
        attr(b, q, "TEXCOORD_1", "golden", faults),
    );
    let (cc, gc) = (
        attr(a, p, "COLOR_0", "candidate", faults),
        attr(b, q, "COLOR_0", "golden", faults),
    );
    let (cj, gj) = (
        attr(a, p, "JOINTS_0", "candidate", faults),
        attr(b, q, "JOINTS_0", "golden", faults),
    );
    let (cw, gw) = (
        attr(a, p, "WEIGHTS_0", "candidate", faults),
        attr(b, q, "WEIGHTS_0", "golden", faults),
    );
    let (nc, ng) = (cpos.len() / 3, gpos.len() / 3);
    if nc != ng {
        faults.push(format!("vertices {nc} vs golden {ng}"));
    }
    // one row per vertex in each attribute, or the row lookups below would run past the data
    let mut short = false;
    for (what, v, n) in [
        ("candidate NORMAL", &cn, nc),
        ("golden NORMAL", &gn, ng),
        ("candidate TEXCOORD_0", &cu, nc),
        ("golden TEXCOORD_0", &gu, ng),
        ("candidate TEXCOORD_1", &cu1, nc),
        ("golden TEXCOORD_1", &gu1, ng),
        ("candidate COLOR_0", &cc, nc),
        ("golden COLOR_0", &gc, ng),
        ("candidate JOINTS_0", &cj, nc),
        ("golden JOINTS_0", &gj, ng),
        ("candidate WEIGHTS_0", &cw, nc),
        ("golden WEIGHTS_0", &gw, ng),
    ] {
        if let Some((d, w)) = v {
            if d.len() != n * w {
                faults.push(format!("{what} has {} rows for {n} vertices", d.len() / w));
                short = true;
            }
        }
    }
    if short {
        return (tris, 0, 0, 0.0);
    }
    let cell = |x: f64| (x / 0.01).floor() as i64;
    let mut grid: std::collections::HashMap<(i64, i64, i64), Vec<usize>> = Default::default();
    for i in 0..ng {
        grid.entry((
            cell(gpos[i * 3]),
            cell(gpos[i * 3 + 1]),
            cell(gpos[i * 3 + 2]),
        ))
        .or_default()
        .push(i);
    }
    let gdom: Vec<String> = (0..ng).map(|i| dominant(&gj, &gw, jb, i)).collect();
    let (mut matched, mut hit, mut none) = (vec![0usize; nc], vec![false; ng], 0usize);
    for i in 0..nc {
        let c = [cpos[i * 3], cpos[i * 3 + 1], cpos[i * 3 + 2]];
        let (cur, cnr, cd) = (row(&cu, i), row(&cn, i), dominant(&cj, &cw, ja, i));
        let mut best = (f64::INFINITY, usize::MAX);
        for (dx, dy, dz) in
            (-1..=1).flat_map(|x| (-1..=1).flat_map(move |y| (-1..=1).map(move |z| (x, y, z))))
        {
            let Some(v) = grid.get(&(
                cell(c[0]).saturating_add(dx),
                cell(c[1]).saturating_add(dy),
                cell(c[2]).saturating_add(dz),
            )) else {
                continue;
            };
            for &j in v {
                let d = l2(&c, &gpos[j * 3..j * 3 + 3]);
                if d > 0.01 {
                    continue;
                }
                let key = d
                    + 1e-2 * l2(&row(&gu, j), &cur)
                    + 1e-5 * l2(&row(&gn, j), &cnr)
                    + 1e-3 * f64::from(gdom[j] != cd);
                // on a tie (duplicate golden vertices) take one not matched yet, so twins are not reported as never hit
                if key < best.0 || (key == best.0 && best.1 != usize::MAX && hit[best.1] && !hit[j])
                {
                    best = (key, j);
                }
            }
        }
        if best.1 == usize::MAX {
            none += 1;
        } else {
            matched[i] = best.1;
            hit[best.1] = true;
        }
    }
    if none > 0 {
        faults.push(format!("{none} vertices with no golden vertex within 1 cm"));
        return (tris, 0, 0, 0.0);
    }
    let mut up = |k: &'static str, v: f64| {
        let e = worst.get_mut(k).expect("a known attribute name");
        *e = e.max(v);
    };
    let (mut nrm_bad, mut col_bad) = (0, 0);
    for (i, &m) in matched.iter().enumerate() {
        up(
            "pos",
            max_abs_diff(&cpos[i * 3..i * 3 + 3], &gpos[m * 3..m * 3 + 3]),
        );
        if cn.is_some() && gn.is_some() {
            let d = l2(&row(&cn, i), &row(&gn, m));
            up("nrm", d);
            nrm_bad += usize::from(d > 1e-3);
        }
        if cu.is_some() && gu.is_some() {
            up("uv", max_abs_diff(&row(&cu, i), &row(&gu, m)));
        }
        if cu1.is_some() && gu1.is_some() {
            up("uv1", max_abs_diff(&row(&cu1, i), &row(&gu1, m)));
        }
        if cc.is_some() && gc.is_some() {
            let d = max_abs_diff(&row(&cc, i), &row(&gc, m));
            up("col", d);
            col_bad += usize::from(d > 1e-5);
        }
        if cj.is_some() && gj.is_some() {
            let (x, y) = (influences(&cj, &cw, ja, i), influences(&gj, &gw, jb, m));
            for k in x.keys().chain(y.keys()) {
                up(
                    "w",
                    (x.get(k).unwrap_or(&0.0) - y.get(k).unwrap_or(&0.0)).abs(),
                );
            }
        }
    }
    let (ta, tb) = (
        p["targets"].as_array().cloned().unwrap_or_default(),
        q["targets"].as_array().cloned().unwrap_or_default(),
    );
    if ta.len() != tb.len() {
        faults.push(format!("{} morph targets vs golden {}", ta.len(), tb.len()));
    }
    for (t, (x, y)) in ta.iter().zip(&tb).enumerate() {
        if let (Some((xd, _)), Some((yd, _))) = (
            tattr(a, x, "POSITION", "candidate", faults),
            tattr(b, y, "POSITION", "golden", faults),
        ) {
            for (i, &m) in matched.iter().enumerate() {
                let (Some(p), Some(q)) = (xd.get(i * 3..i * 3 + 3), yd.get(m * 3..m * 3 + 3))
                else {
                    faults.push(format!("target {t}: POSITION has fewer rows than the mesh"));
                    break;
                };
                up("morph", max_abs_diff(p, q));
            }
        }
        match (
            tattr(a, x, "NORMAL", "candidate", faults),
            tattr(b, y, "NORMAL", "golden", faults),
        ) {
            (Some((xn, _)), Some((yn, _))) => {
                for (i, &m) in matched.iter().enumerate() {
                    let (Some(p), Some(q)) = (xn.get(i * 3..i * 3 + 3), yn.get(m * 3..m * 3 + 3))
                    else {
                        faults.push(format!("target {t}: NORMAL has fewer rows than the mesh"));
                        break;
                    };
                    up("mnrm", max_abs_diff(p, q));
                }
            }
            (None, None) => {}
            _ => faults.push(format!("target {t}: NORMAL on one side only")),
        }
    }
    *worst.entry("col>1e-5").or_insert(0.0) += col_bad as f64;
    let material = |g: &Glb, pr: &Value, side: &str, faults: &mut Vec<String>| match &pr["material"]
    {
        Value::Null => Value::Null,
        m => glb::idx(m)
            .and_then(|i| g.json["materials"].get(i))
            .cloned()
            .unwrap_or_else(|| {
                faults.push(format!("{side} material {m} is not a material"));
                Value::Null
            }),
    };
    let (ma, mb) = (
        material(a, p, "candidate", faults),
        material(b, q, "golden", faults),
    );
    let mat = mat_diff(&ma, &mb, "", faults);
    (tris, hit.iter().filter(|h| !**h).count(), nrm_bad, mat)
}

/// Nearest-vertex parity of the mesh nodes (the writers order vertices differently): every candidate vertex is matched to
/// the golden vertex within 1 cm that minimises distance + 1e-2 UV + 1e-5 normal + 1e-3 dominant-bone mismatch (seam
/// twins), then POSITION, NORMAL, TEXCOORD_0, COLOR_0, weights by bone name, morph deltas by target index, morph normals and
/// materials are compared with the bars of `qa/item_parity.py`; triangle counts and golden vertices never hit are
/// reported. The skin is compared by joint names and inverse-bind matrices. One line per node, `OK` or `FAIL`, and a last
/// `MATCH FAILED` line on any miss. `skip_joints` are left out of the joint-list and inverse-bind comparison.
pub fn compare_match(
    a: &Glb,
    b: &Glb,
    only: Option<&[String]>,
    skip_joints: &[String],
) -> Vec<String> {
    let bad = |e: String| vec![format!("FAIL {e}"), "MATCH FAILED".to_string()];
    let (ma, mb) = match pair(mesh_nodes(a), mesh_nodes(b)) {
        Ok(m) => m,
        Err(e) => return bad(e),
    };
    // vertex joint indices are read against the full lists
    let (ja, jb) = match pair(joint_names(a), joint_names(b)) {
        Ok(j) => j,
        Err(e) => return bad(e),
    };
    let (mut lines, mut ok_all) = (Vec::new(), true);
    if let Some((ok, l)) = skin_line(a, b, (&ja, &jb), skip_joints) {
        ok_all &= ok;
        lines.push(l);
    }
    for name in ma.keys().chain(mb.keys()).collect::<BTreeSet<_>>() {
        if only.is_some_and(|o| !o.contains(name)) {
            continue;
        }
        let (Some(&ia), Some(&ib)) = (ma.get(name), mb.get(name)) else {
            lines.push(format!(
                "FAIL {name}: only in {}",
                if ma.contains_key(name) {
                    "candidate"
                } else {
                    "golden"
                }
            ));
            ok_all = false;
            continue;
        };
        let (pa, pb) = (prims(a, ia), prims(b, ib));
        let mut faults: Vec<String> = vec![];
        if target_names(a, ia) != target_names(b, ib) {
            faults.push(format!(
                "targetNames {:?} vs {:?}",
                target_names(a, ia),
                target_names(b, ib)
            ));
        }
        if pa.len() != pb.len() {
            lines.push(format!(
                "FAIL {name}: {} primitives, golden {}",
                pa.len(),
                pb.len()
            ));
            ok_all = false;
            continue;
        }
        let mut worst: BTreeMap<&'static str, f64> =
            MATCH_BARS.iter().map(|(k, _)| (*k, 0.0)).collect();
        let (mut tris, mut missed, mut nrm_bad, mut mat) = (vec![], 0usize, 0usize, 0.0f64);
        for (p, q) in pa.iter().zip(&pb) {
            let (t, m, n, d) = match_prim(a, b, (p, q), (&ja, &jb), &mut worst, &mut faults);
            tris.push(t);
            missed = missed.max(m);
            nrm_bad += n;
            mat = mat.max(d);
        }
        if tris.iter().any(|t| t.0 != t.1) {
            faults.push(format!("triangles {tris:?}"));
        }
        for (k, bar) in MATCH_BARS {
            if worst[k] > bar {
                faults.push(format!("{k} {:.3e} > {bar:e}", worst[k]));
            }
        }
        if mat > 1e-6 {
            faults.push(format!("mat {mat:.2e} > 1e-6"));
        }
        if missed > 0 {
            faults.push(format!("{missed} golden vertices never hit"));
        }
        ok_all &= faults.is_empty();
        let sum = |f: fn(&(usize, usize)) -> usize| {
            tris.iter()
                .map(|t| f(t).to_string())
                .collect::<Vec<_>>()
                .join("+")
        };
        lines.push(format!(
            "{} {name} pos={:.2e} nrm={:.2e} uv={:.2e} uv1={:.2e} col={:.2e}({} differ) w={:.1e} morph={:.2e} mnrm={:.2e} tris={}/{} missed={missed} nrm>1e-3:{nrm_bad} mat={mat:.1e}{}",
            if faults.is_empty() { "OK  " } else { "FAIL" },
            worst["pos"],
            worst["nrm"],
            worst["uv"],
            worst["uv1"],
            worst["col"],
            worst.get("col>1e-5").copied().unwrap_or(0.0),
            worst["w"],
            worst["morph"],
            worst["mnrm"],
            sum(|t| t.0),
            sum(|t| t.1),
            faults.iter().map(|f| format!("; {f}")).collect::<String>()
        ));
    }
    if !ok_all {
        lines.push("MATCH FAILED".into());
    }
    lines
}

struct Sampler {
    t: Vec<f64>,
    v: Vec<f64>,
    d: usize,
    step: bool,
}

impl Sampler {
    fn at(&self, x: f64, quat: bool) -> Vec<f64> {
        let n = self.t.len();
        let row = |i: usize| &self.v[i * self.d..(i + 1) * self.d];
        if x <= self.t[0] {
            return row(0).to_vec();
        }
        if x >= self.t[n - 1] {
            return row(n - 1).to_vec();
        }
        let j = self.t.partition_point(|&k| k <= x) - 1;
        if self.step {
            return row(j).to_vec();
        }
        let u = (x - self.t[j]) / (self.t[j + 1] - self.t[j]);
        let (a, b) = (row(j), row(j + 1));
        if quat {
            let dot: f64 = a.iter().zip(b).map(|(p, q)| p * q).sum();
            let s = if dot < 0.0 { -1.0 } else { 1.0 };
            let mut r: Vec<f64> = (0..4).map(|c| a[c] * (1.0 - u) + b[c] * s * u).collect();
            let l = r.iter().map(|x| x * x).sum::<f64>().sqrt();
            r.iter_mut().for_each(|x| *x /= l);
            return r;
        }
        (0..self.d).map(|c| a[c] + (b[c] - a[c]) * u).collect()
    }
}

struct Anim {
    duration: f64,
    /// (node name, path) -> sampler
    chans: BTreeMap<(String, String), Sampler>,
    /// mesh node name -> target names
    targets: BTreeMap<String, Vec<String>>,
}

fn load_anims(g: &Glb) -> Result<BTreeMap<String, Anim>, String> {
    let names = node_names(g);
    let (accessors, meshes) = (
        g.json["accessors"].as_array().map_or(0, Vec::len),
        g.json["meshes"].as_array().map_or(0, Vec::len),
    );
    let mut out = BTreeMap::new();
    for a in g.json["animations"].as_array().into_iter().flatten() {
        let name = a["name"].as_str().unwrap_or("").to_string();
        let mut chans = BTreeMap::new();
        let mut targets = BTreeMap::new();
        let mut duration: f64 = 0.0;
        for c in a["channels"].as_array().into_iter().flatten() {
            let s = glb::idx(&c["sampler"])
                .and_then(|i| a["samplers"].get(i))
                .ok_or_else(|| {
                    format!(
                        "animation {name}: channel sampler {} is not one of its samplers",
                        c["sampler"]
                    )
                })?;
            let path = c["target"]["path"].as_str().unwrap_or("").to_string();
            let (t, _) = accessor(g, glb::idx(&s["input"]).ok_or("sampler input")?)?;
            if t.is_empty()
                || t.iter().any(|x| !x.is_finite())
                || t[0] < 0.0
                || t.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(format!(
                    "animation {name}: sampler input must be non-empty, finite, not negative and strictly increasing"
                ));
            }
            duration = duration.max(t.last().copied().unwrap_or(0.0));
            // even a channel that is not compared must point at an accessor that exists
            let out = glb::idx(&s["output"])
                .filter(|&i| i < accessors)
                .ok_or_else(|| {
                    format!(
                        "animation {name}: sampler output {} is not an accessor",
                        s["output"]
                    )
                })?;
            // other paths (e.g. KHR_animation_pointer) are not compared: their output has its own shape
            if !matches!(
                path.as_str(),
                "translation" | "rotation" | "scale" | "weights"
            ) {
                continue;
            }
            let step = match s["interpolation"].as_str().unwrap_or("LINEAR") {
                "STEP" => true,
                "LINEAR" => false,
                i => {
                    return Err(format!(
                        "animation {name}: interpolation {i} is not supported"
                    ))
                }
            };
            let node = glb::idx(&c["target"]["node"])
                .filter(|&n| n < names.len())
                .ok_or_else(|| {
                    format!(
                        "animation {name}: channel targets node {} of {}",
                        c["target"]["node"],
                        names.len()
                    )
                })?;
            let (v, vn) = accessor(g, out)?;
            // a weights channel's width is its mesh's morph target count
            let (d, mesh) = match path.as_str() {
                "weights" => {
                    let mi = glb::idx(&g.json["nodes"][node]["mesh"])
                        .filter(|&m| m < meshes)
                        .ok_or_else(|| {
                            format!("animation {name}: weights of node {node}, which has no mesh")
                        })?;
                    // its default `weights` hold one value per target too, for a mesh without primitives
                    let m = &g.json["meshes"][mi];
                    let n = m["primitives"][0]["targets"]
                        .as_array()
                        .or(m["weights"].as_array());
                    (n.map_or(0, Vec::len), Some(mi))
                }
                "rotation" => (4, None),
                _ => (3, None),
            };
            if d == 0 || v.len() != t.len() * d || (path == "weights" && vn != 1) {
                return Err(format!(
                    "animation {name}: sampler output has {} values for {} keys of {d}",
                    v.len(),
                    t.len()
                ));
            }
            let nm = names[node].clone();
            if let Some(mi) = mesh {
                targets.insert(nm.clone(), target_names(g, mi));
            }
            chans.insert((nm, path), Sampler { t, v, d, step });
        }
        out.insert(
            name,
            Anim {
                duration,
                chans,
                targets,
            },
        );
    }
    Ok(out)
}

/// Animation comparison: one line per clip outside tolerance, sampled at `fps` frames.
pub fn compare_anims(
    a: &Glb,
    b: &Glb,
    fps: f64,
    only: Option<&[String]>,
) -> Result<Vec<String>, String> {
    let (aa, ab) = (load_anims(a)?, load_anims(b)?);
    let mut lines = Vec::new();
    for name in aa.keys().chain(ab.keys()).collect::<BTreeSet<_>>() {
        if only.is_some_and(|o| !o.contains(name)) {
            continue;
        }
        let (Some(x), Some(y)) = (aa.get(name), ab.get(name)) else {
            lines.push(format!(
                "clip {name}: only in {}",
                if aa.contains_key(name) { "a" } else { "b" }
            ));
            continue;
        };
        let mut bad: Vec<String> = Vec::new();
        if (x.duration - y.duration).abs() > 1e-6 {
            bad.push(format!("duration {:.4} vs {:.4}", x.duration, y.duration));
        }
        let keys_a: BTreeSet<_> = x.chans.keys().collect();
        let keys_b: BTreeSet<_> = y.chans.keys().collect();
        let fmt = |s: Vec<&&(String, String)>| {
            s.iter()
                .map(|k| format!("{}/{}", k.0, k.1))
                .collect::<Vec<_>>()
                .join(",")
        };
        let only_a: Vec<_> = keys_a.difference(&keys_b).collect();
        let only_b: Vec<_> = keys_b.difference(&keys_a).collect();
        if !only_a.is_empty() {
            bad.push(format!("channels only in a: {}", fmt(only_a)));
        }
        if !only_b.is_empty() {
            bad.push(format!("channels only in b: {}", fmt(only_b)));
        }
        let frames = crate::fit::size((x.duration.max(y.duration) * fps).round(), "frames")?;
        let mut worst: BTreeMap<&str, (f64, String, usize)> = BTreeMap::new();
        for (key, sa) in &x.chans {
            let Some(sb) = y.chans.get(key) else { continue };
            let (tol_kind, quat) = match key.1.as_str() {
                "translation" => ("translation", false),
                "rotation" => ("rotation", true),
                "scale" => ("scale", false),
                _ => ("weights", false),
            };
            // weights: by target name, a target missing on one side compares as zero
            let wmap = |anim: &Anim, s: &Sampler, x: f64| -> BTreeMap<String, f64> {
                let names = &anim.targets[&key.0];
                s.at(x, false)
                    .iter()
                    .enumerate()
                    .map(|(i, w)| (names.get(i).cloned().unwrap_or_default(), *w))
                    .collect()
            };
            for f in 0..=frames {
                let t = f as f64 / fps;
                let err = if tol_kind == "weights" {
                    let (ma, mb) = (wmap(x, sa, t), wmap(y, sb, t));
                    ma.keys()
                        .chain(mb.keys())
                        .map(|k| (ma.get(k).unwrap_or(&0.0) - mb.get(k).unwrap_or(&0.0)).abs())
                        .fold(0.0, f64::max)
                } else if quat {
                    let (p, q) = (sa.at(t, true), sb.at(t, true));
                    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let dot: f64 = p.iter().zip(&q).map(|(m, n)| m * n).sum::<f64>().abs()
                        / (norm(&p) * norm(&q));
                    2.0 * dot.clamp(-1.0, 1.0).acos()
                } else {
                    max_abs_diff(&sa.at(t, false), &sb.at(t, false))
                };
                let e = worst.entry(tol_kind).or_insert((0.0, String::new(), 0));
                if err > e.0 {
                    *e = (err, key.0.clone(), f);
                }
            }
        }
        for (kind, tol) in [
            ("translation", T_TOL),
            ("rotation", ROT_TOL),
            ("scale", SCALE_TOL),
            ("weights", WEIGHT_TOL),
        ] {
            if let Some((err, node, f)) = worst.get(kind) {
                if *err > tol {
                    bad.push(format!("{kind} {err:.2e} > {tol:.0e} at {node} frame {f}"));
                }
            }
        }
        if !bad.is_empty() {
            lines.push(format!("clip {name}: {}", bad.join("; ")));
        }
    }
    Ok(lines)
}

fn json_walk(path: &str, a: &Value, b: &Value, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (
                x.as_f64().unwrap_or(f64::NAN),
                y.as_f64().unwrap_or(f64::NAN),
            );
            if (x - y).abs() > JSON_TOL {
                out.push(format!("{path}: {x} vs {y}"));
            }
        }
        (Value::Object(x), Value::Object(y)) => {
            for k in x.keys().chain(y.keys()).collect::<BTreeSet<_>>() {
                match (x.get(k), y.get(k)) {
                    (Some(p), Some(q)) => json_walk(&format!("{path}/{k}"), p, q, out),
                    (Some(_), None) => out.push(format!("{path}/{k}: only in a")),
                    _ => out.push(format!("{path}/{k}: only in b")),
                }
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                json_walk(&format!("{path}[{i}]"), p, q, out);
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            out.push(format!("{path}: {} vs {} items", x.len(), y.len()))
        }
        _ if a == b => {}
        _ => out.push(format!("{path}: {a} vs {b}")),
    }
}

/// Two JSON files: one line per differing path (numbers within 1e-6).
pub fn compare_json(a: &Value, b: &Value) -> Vec<String> {
    let mut out = Vec::new();
    json_walk("", a, b, &mut out);
    out
}

/// The command: lines to print (empty = same).
pub fn run(pa: &str, pb: &str, anim: bool, only: Option<&[String]>) -> Result<Vec<String>, String> {
    run_mode(pa, pb, anim, None, only)
}

/// `matching` (the joints to skip): nearest-vertex parity (`compare_match`), which prints one line per node and ends in `MATCH FAILED` on a miss.
pub fn run_mode(
    pa: &str,
    pb: &str,
    anim: bool,
    matching: Option<&[String]>,
    only: Option<&[String]>,
) -> Result<Vec<String>, String> {
    let read = |p: &str| std::fs::read(p).map_err(|e| format!("{p}: {e}"));
    if pa.ends_with(".json") && pb.ends_with(".json") {
        let j =
            |p: &str| serde_json::from_slice::<Value>(&read(p)?).map_err(|e| format!("{p}: {e}"));
        return Ok(compare_json(&j(pa)?, &j(pb)?));
    }
    let (a, b) = (glb::parse(&read(pa)?)?, glb::parse(&read(pb)?)?);
    if let Some(skip) = matching {
        return Ok(compare_match(&a, &b, only, skip));
    }
    if anim {
        compare_anims(&a, &b, 30.0, only)
    } else {
        Ok(compare_meshes(&a, &b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_numbers_within_tolerance() {
        let a = json!({"x":1.0,"c":{"d":[1,2.0000004]}});
        let b = json!({"x":1.0000005,"c":{"d":[1,2]}});
        assert!(compare_json(&a, &b).is_empty());
        let c = json!({"x":1.1,"c":{"d":[1,2]},"e":1});
        assert_eq!(compare_json(&a, &c).len(), 2);
    }

    #[test]
    fn sampler_interpolates() {
        let s = Sampler {
            t: vec![0.0, 1.0],
            v: vec![0.0, 2.0],
            d: 1,
            step: false,
        };
        assert_eq!(s.at(0.25, false), vec![0.5]);
        let q = Sampler {
            t: vec![0.0, 1.0],
            v: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
            d: 4,
            step: false,
        };
        assert!((q.at(0.5, true)[3] - 1.0).abs() < 1e-12); // the second key is the same rotation, negated
    }
}
