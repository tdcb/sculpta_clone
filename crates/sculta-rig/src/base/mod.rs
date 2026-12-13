//! The static base built from numbers: a body SDF, its frame, the underlay body, the arms, the leaves, the armature and the
//! skin weights, written as the multi-node GLB the host's exporter writes. Every number comes from a base document
//! (`qa/base_json.py`); nothing here knows a character. See `scene.rs` for the layout and `README.md` for the parity bars.
pub mod arms;
pub mod body;
pub mod cli;
pub mod leaves;
pub mod prim;
pub mod props;
pub mod scene;
pub mod skeleton;
pub mod sweater;
pub mod weights;

use crate::geom::Bvh;
use crate::mesh::{face_normal, triangulate, vertex_normals};
use crate::sdf::{armless_field, weight_snap, Hands, Shape};
use crate::tex::png_rgb;
use arms::{ArmsCfg, ArmsField};
use body::{cube_uv, f32v, BodyCfg};
use glam::{DVec3, Vec3};
use leaves::LeafCfg;
use scene::{Part, SceneIn};
use serde_json::{json, Value};
use skeleton::Skeleton;
use std::time::Instant;
use weights::{Frame, WeightsCfg};

pub type R<T> = Result<T, String>;

pub fn num(v: &Value, k: &str) -> R<f64> {
    v.get(k)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("base.json: missing number '{k}'"))
}

/// A point: exactly three numbers.
/// A list of strings: anything else in it is an error, not a name left out.
pub(crate) fn strs(v: &Value, what: &str) -> R<Vec<String>> {
    v.as_array()
        .ok_or_else(|| format!("{what}: not a list"))?
        .iter()
        .enumerate()
        .map(|(i, s)| {
            s.as_str()
                .map(String::from)
                .ok_or_else(|| format!("{what}[{i}]: not a string"))
        })
        .collect()
}

pub fn v3(v: &Value) -> R<DVec3> {
    let a = v
        .as_array()
        .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
        .filter(|a| a.len() == 3)
        .ok_or("base.json: a point is not three numbers")?;
    Ok(DVec3::new(a[0], a[1], a[2]))
}

pub fn nums(v: &Value, k: &str) -> R<Vec<f64>> {
    v.get(k)
        .and_then(Value::as_array)
        .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
        .ok_or_else(|| format!("base.json: missing number list '{k}'"))
}

#[derive(Clone, Copy)]
pub struct Options {
    /// Collapse the body, arms and leaves to their ratios (the exported base); off: every vertex of the field's meshes.
    pub decimate: bool,
}

/// The result of a build: the parts, their skeleton and the materials, before they are written.
pub struct Built {
    pub parts: Vec<Part>,
    pub skeleton: Skeleton,
    pub materials: Vec<Value>,
    pub images: Vec<(String, Vec<u8>)>,
    pub frame: Frame,
    pub names: (String, String),
    /// One line per stage: counts, decimation reports, timings.
    pub report: Vec<String>,
}

impl Built {
    pub fn glb(&self) -> R<(Vec<u8>, usize, usize)> {
        scene::write(&SceneIn {
            parts: &self.parts,
            skeleton: &self.skeleton,
            materials: self.materials.clone(),
            images: self.images.clone(),
            extensions: vec![
                "KHR_materials_specular".into(),
                "KHR_materials_sheen".into(),
            ],
            armature: &self.names.0,
            skin: &self.names.1,
        })
    }

    /// Preserve the source topology and weights for fitting and clip mesh edits, before the GLB splits its corners.
    pub fn mesh_data(&self, doc: &Value) -> R<Value> {
        let mut data = json!({
            "frame": {"scale": self.frame.scale, "offset": self.frame.offset.to_array(), "lift": self.frame.lift},
            "height": 0.0,
        });
        let mut height = 0.0f64;
        for key in ["body", "arms"] {
            let name = doc["names"][key]
                .as_str()
                .ok_or_else(|| format!("names.{key}"))?;
            let part = self
                .parts
                .iter()
                .find(|p| p.name == name)
                .ok_or_else(|| format!("no part {name}"))?;
            let co: Vec<_> = part.verts.iter().map(|p| p.to_array()).collect();
            let keys: serde_json::Map<_, _> = part
                .targets
                .iter()
                .map(|(name, points)| {
                    (
                        name.clone(),
                        json!(points.iter().map(|p| p.to_array()).collect::<Vec<_>>()),
                    )
                })
                .collect();
            let groups: Vec<_> = part
                .bones
                .iter()
                .enumerate()
                .filter(|(i, _)| part.weights.iter().any(|row| row[*i] > 0.0))
                .collect();
            let weights: Vec<Vec<(usize, f32)>> = part
                .weights
                .iter()
                .map(|row| {
                    groups
                        .iter()
                        .enumerate()
                        .filter_map(|(group, &(column, _))| {
                            (row[column] > 0.0).then_some((group, row[column] as f32))
                        })
                        .collect()
                })
                .collect();
            let tris: Vec<_> = part
                .faces
                .iter()
                .flat_map(|f| triangulate(&part.verts, f))
                .collect();
            data[key] = json!({"co": co, "polys": part.faces, "tris": tris,
                "groups": groups.iter().map(|(_, name)| *name).collect::<Vec<_>>(),
                "weights": weights, "edges": edges_of(&part.faces), "keys": keys});
            height = part.verts.iter().fold(height, |h, p| h.max(p.z));
        }
        let leaf_names = if doc["names"]["leaves"].is_null() {
            vec![]
        } else {
            strs(&doc["names"]["leaves"], "names.leaves")?
        };
        for name in &leaf_names {
            let part = self
                .parts
                .iter()
                .find(|p| p.name == *name)
                .ok_or_else(|| format!("no part {name}"))?;
            height = part.verts.iter().fold(height, |h, p| h.max(p.z));
        }
        data["height"] = json!(height);
        Ok(data)
    }
}

/// meshoptimizer's collapse of a polygon mesh to `ratio` of its triangles: the surviving vertices (their old indices, in
/// order), where they now stand and the triangles over them.
pub struct Decimated {
    pub keep: Vec<usize>,
    pub tris: Vec<[usize; 3]>,
    /// The survivors' positions: an inside vertex moved to the point that best fits the surface it stands for, an open
    /// edge's where it was.
    pub verts: Vec<DVec3>,
}

/// `decimate_with` with the polygons fanned and the open edges locked.
pub fn decimate(
    verts: &[DVec3],
    faces: &[Vec<usize>],
    ratio: f64,
    regularize: meshopt::SimplifyOptions,
) -> Decimated {
    decimate_with(verts, faces, ratio, triangulate, true, regularize)
}

/// `decimate` with the triangulation of the polygons chosen (the host's modifier splits quads along the shorter diagonal)
/// and the open edges free or locked (the host's modifier collapses them too: locked, the thin rolled bands keep their cut
/// ring and the collapse spends its error elsewhere). `regularize` (`None`, `RegularizeLight` or `Regularize`) evens out
/// the triangle sizes at some error: on a skinned part that bends a lot, the plain error-driven collapse leaves long
/// slivers that fold and poke out at the joints. The collapse is error-driven and, like the host's modifier, moves
/// each surviving inside vertex to the point that best fits the surface it stands for: kept on the full mesh's grid, the
/// survivors' edges would show the grid's rows and columns, and the error would be several times larger. A moved vertex
/// takes its values (normals, colours, weights, targets) from the full mesh under it (`carry`).
pub fn decimate_with(
    verts: &[DVec3],
    faces: &[Vec<usize>],
    ratio: f64,
    tri: fn(&[DVec3], &[usize]) -> Vec<[usize; 3]>,
    lock_border: bool,
    regularize: meshopt::SimplifyOptions,
) -> Decimated {
    let tris: Vec<[usize; 3]> = faces.iter().flat_map(|f| tri(verts, f)).collect();
    if tris.is_empty() {
        return Decimated {
            keep: vec![],
            tris: vec![],
            verts: vec![],
        }; // meshopt asserts target <= index count
    }
    let mut idx: Vec<u32> = tris.iter().flatten().map(|&i| i as u32).collect();
    let mut pos: Vec<[f32; 3]> = verts
        .iter()
        .map(|p| [p.x as f32, p.y as f32, p.z as f32])
        .collect();
    // a ratio over 1 keeps all
    let target = ((tris.len() as f64 * ratio).round() as usize).clamp(1, tris.len().max(1));
    let mut options = meshopt::SimplifyOptions::ErrorAbsolute | regularize;
    if lock_border {
        options |= meshopt::SimplifyOptions::LockBorder;
    }
    let n = meshopt::simplify_with_update(
        &mut idx,
        &mut pos,
        &mut [],
        &[],
        0,
        None,
        target * 3,
        1.0,
        options,
        None,
    );
    idx.truncate(n);
    let out = idx;
    let mut new = vec![usize::MAX; verts.len()];
    let mut keep = vec![];
    let tris = out
        .chunks(3)
        .map(|t| {
            [0, 1, 2].map(|k| {
                let i = t[k] as usize;
                if new[i] == usize::MAX {
                    new[i] = keep.len();
                    keep.push(i);
                }
                new[i]
            })
        })
        .collect();
    // vertices in their old order, as the collapse leaves them
    let mut order: Vec<usize> = (0..keep.len()).collect();
    order.sort_by_key(|&k| keep[k]);
    let mut rank = vec![0; keep.len()];
    for (r, &k) in order.iter().enumerate() {
        rank[k] = r;
    }
    let tris: Vec<[usize; 3]> = {
        let t: Vec<[usize; 3]> = tris;
        t.into_iter().map(|t| t.map(|i| rank[i])).collect()
    };
    let keep: Vec<usize> = order.iter().map(|&k| keep[k]).collect();
    let verts = keep
        .iter()
        .map(|&k| DVec3::from_array(pos[k].map(f64::from)))
        .collect();
    Decimated { keep, tris, verts }
}

/// The full mesh's values at points on its surface (a decimated part's moved vertices), blended across the triangle
/// under each point.
fn carry<const N: usize>(
    full: &[DVec3],
    tris: &[[usize; 3]],
    rows: &[[f64; N]],
    at: &[DVec3],
) -> Vec<[f64; N]> {
    let t: Vec<[u32; 3]> = tris.iter().map(|t| t.map(|i| i as u32)).collect();
    let table: Vec<Vec<f64>> = rows.iter().map(|r| r.to_vec()).collect();
    weights::surface_weights(full, &t, &table, at)
        .into_iter()
        .map(|r| std::array::from_fn(|k| r[k]))
        .collect()
}

/// `carry` for points and directions.
fn carry_v(full: &[DVec3], tris: &[[usize; 3]], rows: &[DVec3], at: &[DVec3]) -> Vec<DVec3> {
    let r: Vec<[f64; 3]> = rows.iter().map(|p| p.to_array()).collect();
    carry(full, tris, &r, at)
        .into_iter()
        .map(DVec3::from_array)
        .collect()
}

/// The larger of the two one-sided distances between the vertex sets and the other mesh's surface.
pub fn hausdorff(av: &[DVec3], at: &[[usize; 3]], bv: &[DVec3], bt: &[[usize; 3]]) -> f64 {
    let bvh = |v: &[DVec3], t: &[[usize; 3]]| {
        let p: Vec<Vec3> = v.iter().map(|p| p.as_vec3()).collect();
        let t: Vec<[u32; 3]> = t.iter().map(|t| t.map(|i| i as u32)).collect();
        Bvh::new(&p, &t)
    };
    let one = |v: &[DVec3], b: &Bvh| {
        crate::geom::par_map(v.len(), |i| {
            b.nearest(v[i].as_vec3(), f32::INFINITY)
                .map_or(0.0, |h| h.dist as f64)
        })
        .into_iter()
        .fold(0.0, f64::max)
    };
    one(av, &bvh(bv, bt)).max(one(bv, &bvh(av, at)))
}

fn tri_count(f: &[Vec<usize>]) -> usize {
    f.iter().map(|f| f.len() - 2).sum()
}

/// Builds the base of a document.
pub fn build(doc: &Value, opts: Options) -> R<Built> {
    let t0 = Instant::now();
    let mut report = vec![];
    let lap = |what: &str, report: &mut Vec<String>, t: &mut Instant| {
        report.push(format!("{what} {:.2}s", t.elapsed().as_secs_f32()));
        *t = Instant::now();
    };
    let mut t = Instant::now();
    let pose = doc["pose"].as_str().ok_or("base.json: no pose")?;
    let shape = Shape::from_json(&doc["shape"], pose)?.with_hands(Hands::Mitten);
    let (lc, bc, ac, wc) = (
        LeafCfg::from_json(&doc["leaves"])?,
        BodyCfg::from_json(&doc["body"])?,
        ArmsCfg::from_json(&doc["arms"])?,
        WeightsCfg::from_json(&doc["weights"])?,
    );

    // ---- the frame: 1 / the seated top; centred over the body, the leaves and the face's front, on the floor
    let scale = 1.0 / lc.seated_top();
    let leaves_d: Vec<_> = lc.specs.iter().map(|s| lc.build(s, 0.0)).collect();
    let (mut lo, mut hi) = body::fused_extent(&shape);
    for l in &leaves_d {
        let (a, b) = body::extent(l.verts.iter().map(|&p| f32v(p)));
        (lo, hi) = (lo.min(a), hi.max(b));
    }
    lo.y = lo.y.min(num(&doc["frame"], "face_front_y")?);
    let offset = DVec3::new(-(lo.x + hi.x) / 2.0, -(lo.y + hi.y) / 2.0, -lo.z) * scale;
    let trip = &doc["frame"]["tripwire"];
    // a tripwire that is there must be a number: an unreadable one would pass for no check
    if !trip["scale"].is_null() && trip["scale"].as_f64().is_none() {
        return Err("frame.tripwire.scale is not a number".into());
    }
    if (trip["scale"].as_f64().unwrap_or(scale) - scale).abs() > 1e-7 {
        return Err(format!(
            "tripwire: scale {scale} against the dump's {}",
            trip["scale"]
        ));
    }
    if let Some(o) = trip["offset"].as_array() {
        let o: Vec<f64> = o
            .iter()
            .map(|x| {
                x.as_f64()
                    .ok_or("frame.tripwire.offset: not a list of numbers")
            })
            .collect::<Result<_, _>>()?;
        if o.len() == 3 && (DVec3::new(o[0], o[1], o[2]) - offset).abs().max_element() > 1e-6 {
            return Err(format!(
                "tripwire: offset {offset} against the dump's {o:?}"
            ));
        }
    }
    let frame = Frame {
        scale,
        offset,
        lift: scale * shape.pose.lift,
    };
    check_fields(doc, &shape, &ac)?;
    lap("frame", &mut report, &mut t);

    // ---- body: the underlay, shaded as reshade_body shades it, UVs by its polygons, part groups
    let ul = body::underlay(&shape, &bc);
    let model: Vec<DVec3> = ul
        .verts
        .iter()
        .map(|&p| f32v(frame.to_model(f32v(p))))
        .collect();
    let design: Vec<DVec3> = model.iter().map(|&p| frame.to_design(p)).collect();
    let colour = body::reshade(
        &shape,
        &bc,
        &design,
        &ul.quads,
        (ac.shoulder_lump, ac.lump_round),
    );
    let d32: Vec<DVec3> = ul.verts.iter().map(|&p| f32v(p)).collect();
    let quad_uv: Vec<Vec<[f64; 2]>> = ul
        .quads
        .iter()
        .map(|q| {
            let q = q.map(|i| i as usize);
            let n = face_normal(&d32, &q);
            q.iter()
                .map(|&i| cube_uv(n, ul.verts[i], bc.felt_tile))
                .collect()
        })
        .collect();
    let quads: Vec<Vec<usize>> = ul
        .quads
        .iter()
        .map(|q| q.iter().map(|&i| i as usize).collect())
        .collect();
    let node_name = |k: &str| -> R<String> {
        doc["names"][k]
            .as_str()
            .map(String::from)
            .ok_or_else(|| format!("names.{k}"))
    };
    let (body_name, arms_name) = (node_name("body")?, node_name("arms")?);
    let (b_model, b_faces, b_uv, b_colour, b_normals, b_weigh) = if opts.decimate {
        let ratio = num(&doc["decimate"], &body_name)?;
        // lightly regularized: error-driven alone, slivers at the seated armpit poke out from under the arm
        let d = decimate(
            &model,
            &quads,
            ratio,
            meshopt::SimplifyOptions::RegularizeLight,
        );
        let verts = d.verts.clone();
        let full = d.tris_of(&quads, &model);
        let faces: Vec<Vec<usize>> = d.tris.iter().map(|t| t.to_vec()).collect();
        let dd: Vec<DVec3> = carry_v(&model, &full, &ul.verts, &verts);
        let kept32: Vec<DVec3> = dd.iter().map(|&p| f32v(p)).collect();
        let uv = d
            .tris
            .iter()
            .map(|t| {
                let n = face_normal(&kept32, t);
                t.iter().map(|&i| cube_uv(n, dd[i], bc.felt_tile)).collect()
            })
            .collect();
        let hd = hausdorff(&model, &full, &verts, &d.tris);
        report.push(format!(
            "body: {} -> {} triangles ({} -> {} vertices), Hausdorff {:.3e} model units",
            tri_count(&quads),
            d.tris.len(),
            model.len(),
            verts.len(),
            hd
        ));
        let tint = carry(&model, &full, &colour, &verts);
        let normals = carry_v(&model, &full, &vertex_normals(&model, &quads), &verts)
            .into_iter()
            .map(DVec3::normalize)
            .collect();
        // the weights are smoothed along the edges, and on evened-out triangles they would spread wider (her seated lap
        // rises): they are smoothed on the plain error-driven collapse and carried to the body's vertices
        let w = decimate(&model, &quads, ratio, meshopt::SimplifyOptions::None);
        let f32: Vec<[u32; 3]> = full.iter().map(|t| t.map(|i| i as u32)).collect();
        let groups = weights::surface_weights(&model, &f32, &ul.groups, &w.verts);
        let w_faces = w.tris.iter().map(|t| t.to_vec()).collect::<Vec<_>>();
        (
            verts,
            faces,
            uv,
            tint,
            normals,
            Some((w.verts, groups, w_faces)),
        )
    } else {
        (model, quads, quad_uv, colour, vec![], None)
    };
    let body_table = match b_weigh {
        Some((wv, wg, wf)) => {
            let table =
                weights::trunk_table(&wc, &frame, shape.pose.body_base, &wg, &wv, &edges_of(&wf));
            let t32: Vec<[u32; 3]> = wf
                .iter()
                .map(|f| [f[0] as u32, f[1] as u32, f[2] as u32])
                .collect();
            weights::surface_weights(&wv, &t32, &table, &b_model)
        }
        None => weights::trunk_table(
            &wc,
            &frame,
            shape.pose.body_base,
            &ul.groups,
            &b_model,
            &edges_of(&b_faces),
        ),
    };
    let shoulder = shape.arm[0].0;
    let follow = weights::shoulder_follow(&wc, &frame, shoulder, &b_model, true);
    let mut body_names = wc.trunk.clone();
    body_names.extend(["upper_l".to_string(), "upper_r".to_string()]);
    let body_skin = weights::limit(
        &(0..b_model.len())
            .map(|i| {
                let k = 1.0 - follow[i][0] - follow[i][1];
                body_table[i]
                    .iter()
                    .map(|x| x * k)
                    .chain(follow[i])
                    .collect()
            })
            .collect::<Vec<Vec<f64>>>(),
        wc.max_influences,
    );
    let skin_mat = 0;
    let weight_targets = [("slim", -1.0), ("chubby", 1.0)];
    let skin_parts = [Part_::Body, Part_::FootL, Part_::FootR];
    let body_targets: Vec<(String, Vec<DVec3>)> = weight_targets
        .iter()
        .map(|&(n, w)| {
            let d: Vec<DVec3> = b_model.iter().map(|&p| frame.to_design(p)).collect();
            let q = weight_snap(&shape, &d, w, &|s, p| armless_field(s, p), &skin_parts);
            (
                n.to_string(),
                q.into_iter().map(|p| f32v(frame.to_model(p))).collect(),
            )
        })
        .collect();
    let mut parts = vec![Part {
        name: body_name,
        verts: b_model.clone(),
        faces: b_faces,
        uv: b_uv,
        colour: b_colour,
        bones: body_names,
        weights: body_skin,
        targets: body_targets,
        target_normals: false,
        material: skin_mat,
        normals: b_normals,
        ..Default::default()
    }];
    lap("body", &mut report, &mut t);

    // ---- arms
    let am = arms::build(&shape, &ac, &bc.crease_tint, bc.felt_tile);
    let m_model: Vec<DVec3> = am
        .meshed
        .iter()
        .map(|&p| f32v(frame.to_model(f32v(p))))
        .collect();
    let q_faces: Vec<Vec<usize>> = am
        .quads
        .iter()
        .map(|q| q.iter().map(|&i| i as usize).collect())
        .collect();
    let to_d = |p: DVec3| frame.to_design(p);
    let to_m = |p: DVec3| frame.to_model(p);
    // the basis moves each vertex along the mesh's edges, so it is found on the full arms and the survivors take their rows
    // (on the decimated edges it would slide them off the surface their normals come from)
    let (f_base, f_fingers, f_seated) = arms::mitten_basis(
        &shape,
        &ac,
        &m_model,
        &arms::quad_edges(&am.quads),
        &to_d,
        &to_m,
    );
    let f_normals = if opts.decimate {
        vertex_normals(&f_base, &q_faces)
    } else {
        vec![]
    };
    let (a_faces, a_uv, a_colour, a_edges, a_at) = if opts.decimate {
        let ratio = num(&doc["decimate"], &arms_name)?;
        // the arms as they are drawn (the mitten basis), as the host decimates them
        // lightly regularized: error-driven alone, the upper arm creases where it meets the shoulder
        let d = decimate(
            &f_base,
            &q_faces,
            ratio,
            meshopt::SimplifyOptions::RegularizeLight,
        );
        let verts = d.verts.clone();
        let full = d.tris_of(&q_faces, &f_base);
        let m32: Vec<DVec3> = carry_v(&f_base, &full, &am.meshed, &verts)
            .into_iter()
            .map(f32v)
            .collect();
        let basis = carry_v(&f_base, &full, &am.basis, &verts);
        let uv: Vec<Vec<[f64; 2]>> = d
            .tris
            .iter()
            .map(|t| {
                let n = face_normal(&m32, t);
                t.iter()
                    .map(|&i| cube_uv(n, basis[i], bc.felt_tile))
                    .collect()
            })
            .collect();
        let hd = hausdorff(&f_base, &full, &verts, &d.tris);
        report.push(format!(
            "arms: {} -> {} triangles ({} -> {} vertices), Hausdorff {:.3e} model units",
            tri_count(&q_faces),
            d.tris.len(),
            m_model.len(),
            verts.len(),
            hd
        ));
        let edges = arms::tri_edges(&d.tris);
        (
            d.tris.iter().map(|t| t.to_vec()).collect::<Vec<_>>(),
            uv,
            carry(&f_base, &full, &am.colour, &verts),
            edges,
            Some((full, verts)),
        )
    } else {
        let uv = am.uv.iter().map(|q| q.to_vec()).collect();
        (
            q_faces,
            uv,
            am.colour.clone(),
            arms::quad_edges(&am.quads),
            None,
        )
    };
    lap("arms mesh", &mut report, &mut t);
    // each survivor takes the basis of the full arms where it stands on them
    let (a_fingers, a_seated, a_normals, a_base) = match a_at {
        Some((full, at)) => (
            carry_v(&f_base, &full, &f_fingers, &at),
            carry_v(&f_base, &full, &f_seated, &at),
            carry_v(&f_base, &full, &f_normals, &at)
                .into_iter()
                .map(DVec3::normalize)
                .collect(),
            at,
        ),
        None => (f_fingers, f_seated, vec![], f_base),
    };
    let tight = ArmsField::new(&shape, Hands::Mitten, &ac, false);
    let (a_table, _lump, hand_share) = weights::arm_tables(
        &wc,
        &frame,
        &shape,
        &tight,
        ac.member_softness,
        ac.lump_softness,
        &a_base,
        &a_edges,
        &b_model,
        &body_table,
    );
    let a_design: Vec<DVec3> = a_base.iter().map(|&p| to_d(p)).collect();
    let mut arm_bones = wc.trunk.clone();
    arm_bones.extend(wc.arm_names.iter().cloned());
    let mut a_targets: Vec<(String, Vec<DVec3>)> = weight_targets
        .iter()
        .map(|&(n, w)| {
            let q = weight_snap(
                &shape,
                &a_design,
                w,
                &|s, p| ArmsField::new(s, Hands::Mitten, &ac, false).eval(p),
                &Part_::ALL,
            );
            (
                n.to_string(),
                q.into_iter().map(|p| f32v(to_m(p))).collect(),
            )
        })
        .collect();
    let to_models =
        |v: Vec<DVec3>| -> Vec<DVec3> { v.into_iter().map(|p| f32v(to_m(p))).collect() };
    a_targets.push(("fingers".into(), a_fingers));
    a_targets.push((
        "wave_hand_l".into(),
        to_models(arms::wave_points(&shape, &ac.wave, &a_design, &hand_share)),
    ));
    a_targets.push((
        "clap_palms".into(),
        to_models(arms::clap_points(&shape, &ac.clap, &a_design, &hand_share)),
    ));
    a_targets.push(("sit_shoulder".into(), a_seated));
    // the raised shoulders: the basis until the clips' mesh edits move them
    a_targets.push(("raise_shoulder_l".into(), a_base.clone()));
    a_targets.push(("raise_shoulder_r".into(), a_base.clone()));
    let (sweater_arm_model, sweater_arm_faces) = (a_base.clone(), a_faces.clone());
    parts.push(Part {
        name: arms_name,
        verts: a_base,
        faces: a_faces,
        uv: a_uv,
        colour: a_colour,
        bones: arm_bones,
        weights: weights::limit(&a_table, wc.max_influences),
        targets: a_targets,
        target_normals: true,
        material: skin_mat,
        normals: a_normals,
        ..Default::default()
    });
    lap("arms", &mut report, &mut t);

    // ---- the tee and sleeves, carried on the body and the arms
    let sw = sweater::build(&mut sweater::In {
        doc,
        shape: &shape,
        frame: &frame,
        arms: &ac,
        body: &bc,
        weights: &wc,
        body_model: &b_model,
        body_faces: &parts[0].faces,
        body_table: &body_table,
        arm_model: &sweater_arm_model,
        arm_faces: &sweater_arm_faces,
        arm_table: &a_table,
        decimate: opts.decimate,
        first_material: 2,
        first_image: 1,
        report: &mut report,
    })?;
    parts.extend(sw.parts);
    lap("sweater", &mut report, &mut t);

    // ---- leaves: rigid on their own bone; the wilted copy is the `wilt` target
    for (spec, fresh) in lc.specs.iter().zip(&leaves_d) {
        let wilted = lc.build(spec, 1.0);
        let full: Vec<DVec3> = fresh.verts.iter().map(|&p| f32v(to_m(f32v(p)))).collect();
        let wil: Vec<DVec3> = wilted.verts.iter().map(|&p| f32v(to_m(f32v(p)))).collect();
        if full.len() != wil.len() {
            return Err("a wilted leaf must keep the vertices".into());
        }
        let name = doc["names"]["leaves"]
            .as_array()
            .and_then(|l| {
                l.iter()
                    .filter_map(Value::as_str)
                    .find(|n| n.ends_with(&spec.name))
            })
            .map(String::from)
            .ok_or_else(|| format!("names.leaves: nothing for {}", spec.name))?;
        let (faces, tint, normals, wilt, verts) = if opts.decimate {
            let ratio = num(&doc["decimate"], &name)?;
            let d = decimate(&full, &fresh.faces, ratio, meshopt::SimplifyOptions::None);
            let tris = d.tris_of(&fresh.faces, &full);
            let verts = d.verts;
            let hd = hausdorff(&full, &tris, &verts, &d.tris);
            report.push(format!(
                "{name}: {} -> {} triangles, Hausdorff {:.3e} model units",
                tri_count(&fresh.faces),
                d.tris.len(),
                hd
            ));
            // each survivor moves as the full leaf under it moves when the leaf wilts
            let droop: Vec<DVec3> = wil.iter().zip(&full).map(|(w, f)| *w - *f).collect();
            let wilt = carry_v(&full, &tris, &droop, &verts)
                .into_iter()
                .zip(&verts)
                .map(|(d, &v)| v + d)
                .collect();
            let normals = carry_v(&full, &tris, &vertex_normals(&full, &fresh.faces), &verts)
                .into_iter()
                .map(DVec3::normalize)
                .collect();
            (
                d.tris.iter().map(|t| t.to_vec()).collect(),
                carry(&full, &tris, &fresh.tint, &verts),
                normals,
                wilt,
                verts,
            )
        } else {
            (fresh.faces.clone(), fresh.tint.clone(), vec![], wil, full)
        };
        parts.push(Part {
            name,
            weights: vec![vec![1.0]; verts.len()],
            verts,
            faces,
            uv: vec![],
            colour: tint,
            bones: vec![spec.name.clone()],
            targets: vec![("wilt".into(), wilt)],
            target_normals: false,
            material: 1,
            normals,
            ..Default::default()
        });
    }
    lap("leaves", &mut report, &mut t);

    // ---- skeleton, materials
    let skeleton = Skeleton::from_json(&doc["skeleton"], &frame)?;
    let m = &doc["materials"];
    let (bm, lm, fm) = (&m["body"], &m["leaf"], &m["felt"]);
    let col = crate::fit::need(nums(bm, "colour")?, 3, "colour")?;
    let sheen = crate::fit::need(nums(bm, "sheen")?, 3, "sheen")?;
    let size = crate::fit::size(num(fm, "size")?, "size")?;
    let hex = fm["rgb_hex"].as_str().ok_or("materials.felt.rgb_hex")?;
    let raw: Vec<u8> = hex
        .as_bytes()
        .chunks_exact(2)
        .map(
            |p| match ((p[0] as char).to_digit(16), (p[1] as char).to_digit(16)) {
                (Some(hi), Some(lo)) => Ok((hi << 4 | lo) as u8),
                _ => Err("materials.felt.rgb_hex is not hex digit pairs".to_string()),
            },
        )
        .collect::<R<_>>()?;
    let png = png_rgb(size, size, &raw)?;
    let mut materials = vec![
        json!({
            "name": "body",
            "pbrMetallicRoughness": {"baseColorFactor": [col[0] as f32, col[1] as f32, col[2] as f32, 1.0], "metallicFactor": 0.0, "roughnessFactor": num(bm, "roughness")? as f32},
            "normalTexture": {"index": 0, "scale": num(bm, "normal_scale")? as f32},
            "extensions": {
                "KHR_materials_specular": {"specularFactor": (num(bm, "specular")? * 2.0) as f32},
                "KHR_materials_sheen": {"sheenColorFactor": [sheen[0] as f32, sheen[1] as f32, sheen[2] as f32], "sheenRoughnessFactor": num(bm, "sheen_roughness")? as f32},
            },
        }),
        json!({"name": "leaf", "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": num(lm, "roughness")? as f32}}),
    ];
    materials.extend(sw.materials);
    let pr = props::build(doc, &shape, &frame, materials.len())?;
    parts.extend(pr.parts);
    materials.extend(pr.materials);
    lap("props", &mut report, &mut t);
    report.push(format!("total {:.2}s", t0.elapsed().as_secs_f32()));
    Ok(Built {
        parts,
        skeleton,
        materials,
        images: {
            let mut images = vec![(
                fm["name"].as_str().unwrap_or("felt_normal").to_string(),
                png,
            )];
            images.extend(sw.images);
            images
        },
        frame,
        names: (
            doc["names"]["armature"]
                .as_str()
                .unwrap_or("rig")
                .to_string(),
            doc["names"]["skin"].as_str().unwrap_or("rig").to_string(),
        ),
        report,
    })
}

use crate::sdf::Part as Part_;

impl Decimated {
    /// The original mesh's triangles (for the distance back to it).
    fn tris_of(&self, faces: &[Vec<usize>], verts: &[DVec3]) -> Vec<[usize; 3]> {
        faces.iter().flat_map(|f| triangulate(verts, f)).collect()
    }
}

fn edges_of(faces: &[Vec<usize>]) -> Vec<(usize, usize)> {
    let mut e: Vec<(usize, usize)> = faces
        .iter()
        .flat_map(|f| (0..f.len()).map(move |k| (f[k], f[(k + 1) % f.len()])))
        .map(|(a, b)| (a.min(b), a.max(b)))
        .collect();
    e.sort_unstable();
    e.dedup();
    e
}

/// Refuse to run when the ported fields drift from the dump's samples.
fn check_fields(doc: &Value, shape: &Shape, ac: &ArmsCfg) -> R<()> {
    for t in doc["tripwires"].as_array().into_iter().flatten() {
        let name = t["f"].as_str().unwrap_or("");
        let p: Vec<DVec3> = t["p"]
            .as_array()
            .ok_or("tripwire without points")?
            .iter()
            .map(v3)
            .collect::<R<_>>()?;
        let want = nums(t, "v")?;
        let got = match name {
            "armless_field" => armless_field(shape, &p),
            "arms_field" => ArmsField::new(shape, Hands::Mitten, ac, false).eval(&p),
            "arms_field_sit" => ArmsField::new(shape, Hands::Mitten, ac, true).eval(&p),
            _ => return Err(format!("base.json: unknown tripwire '{name}'")),
        };
        if got.iter().zip(&want).any(|(g, w)| (g - w).abs() > 1e-9) {
            return Err(format!("tripwire {name} differs: the base.json dump and sculta-rig's {name} are out of step"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 12 x 12 quad grid bent into a half cylinder: the collapse lands near the ratio and leaves its survivors on the
    /// surface, the inside ones moved off the grid; locked, the open edges stay where they were.
    #[test]
    fn a_collapse_reaches_about_the_ratio_and_places_its_survivors_on_the_surface() {
        let (n, r) = (12, 4.0);
        let border =
            |i: usize| i % (n + 1) == 0 || i % (n + 1) == n || i / (n + 1) == 0 || i / (n + 1) == n;
        let verts: Vec<DVec3> = (0..(n + 1) * (n + 1))
            .map(|i| {
                let a = (i % (n + 1)) as f64 / n as f64 * std::f64::consts::PI;
                f32v(DVec3::new(r * a.cos(), (i / (n + 1)) as f64, r * a.sin()))
            })
            .collect();
        let faces: Vec<Vec<usize>> = (0..n * n)
            .map(|k| {
                let a = (k / n) * (n + 1) + k % n;
                vec![a, a + 1, a + n + 2, a + n + 1]
            })
            .collect();
        for lock in [true, false] {
            let d = decimate_with(
                &verts,
                &faces,
                0.5,
                triangulate,
                lock,
                meshopt::SimplifyOptions::None,
            );
            assert!(
                d.tris.len() < 2 * n * n && d.tris.len() >= n,
                "{}",
                d.tris.len()
            );
            assert!(d.keep.windows(2).all(|w| w[0] < w[1]));
            assert!(d.tris.iter().flatten().all(|&i| i < d.keep.len()));
            assert_eq!(d.verts.len(), d.keep.len());
            assert!(
                d.verts.iter().all(|p| (p.x.hypot(p.z) - r).abs() < 0.05),
                "a survivor left the surface"
            );
            assert!(
                d.keep.iter().zip(&d.verts).any(|(&k, p)| *p != verts[k]),
                "nothing moved"
            );
            if lock {
                for (&k, p) in d.keep.iter().zip(&d.verts) {
                    assert!(!border(k) || *p == verts[k], "open edge vertex {k} moved");
                }
                assert!(d.keep.contains(&0) && d.keep.contains(&((n + 1) * (n + 1) - 1)));
            }
        }
    }
}
