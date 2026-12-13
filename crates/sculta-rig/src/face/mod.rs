//! The face's meshes (eyes, pupils, glints, freckles, mouth, closed-eye arcs, blush, bags, sweat, eyelids) built from the
//! body's distance field and a `face.json` of constants (qa/face_json.py), as GLB nodes with their morph targets.
//!
//! The pipeline is the host's: the fused body is meshed (surface nets, snapped), the face is laid on it in design units
//! (domes, stickers, the default mouth), the bounds of body and face parts give the model's scale and offset, and the rest
//! (mouth shapes, arcs, blush, bags, sweat, lids) is laid on the model-space body with ray casts.
pub mod lids;
pub mod morph;
pub mod mouth;
pub mod out;
pub mod patch;
pub mod spec;
pub mod stickers;

pub use crate::fit::R;
use crate::mesh::Skin;
use crate::sdf;
use glam::DVec3;
use lids::{byte_colour, cube_uvs, eyelid_stage, Eye};
use morph::{weight_points, Clear, Frame, Kind};
use out::{Image, MatSpec, Mesh, Normals};
use patch::{disc, dome, face_frame, sticker, Faces, Surface};
use spec::{get, num, string, Spec};
use std::time::Instant;

/// Everything another step of the base needs from the face: the model frame and the eyes' and cheeks' frames.
pub struct Frames {
    pub scale: f64,
    pub offset: DVec3,
    /// The eyes (left, right) as the model-space ray cast lays them: the eye, pupil and lid bones' frames.
    pub eyes: Vec<Eye>,
    /// The eyes of the design-space ray cast (the eyelids' frames), model units.
    pub design_eyes: Vec<Eye>,
    pub pivot_z: f64,
    /// Each cheek's blush frame (left, right).
    pub cheeks: Vec<stickers::Spot>,
    pub mouth_at: DVec3,
}

pub struct Built {
    pub meshes: Vec<Mesh>,
    pub images: Vec<Image>,
    pub frames: Frames,
    /// Seconds per step.
    pub timings: Vec<(&'static str, f64)>,
}

struct DesignPart {
    kind: &'static str,
    eye: usize,
    verts: Vec<DVec3>,
    faces: Faces,
}

struct Ctx<'a> {
    spec: &'a Spec,
    field: &'a sdf::Field<'a>,
}

impl Ctx<'_> {
    /// The front surface point at (u, v) of the box (design units, `ray` casts from in front) and the field's normal there.
    fn surface_point(
        &self,
        ray: &dyn Fn(DVec3) -> Option<DVec3>,
        u: f64,
        v: f64,
    ) -> R<(DVec3, DVec3)> {
        let b = self.spec.box_;
        let (x, z) = (b[0] + u * (b[1] - b[0]), b[3] - v * (b[3] - b[2]));
        let hit =
            ray(DVec3::new(x, -5.0, z)).ok_or_else(|| format!("no face surface at u {u} v {v}"))?;
        let g = sdf::gradient(self.field, &[hit], 5e-4)[0];
        Ok((hit, g.normalize()))
    }
}

fn quad_faces(q: &[[u32; 4]]) -> Faces {
    q.iter()
        .map(|q| q.iter().map(|&i| i as usize).collect())
        .collect()
}

/// build_face in design units: the eye domes with their pupils and glints, the default mouth, the freckles.
fn design_face(c: &Ctx, surf: &Surface) -> R<(Vec<DesignPart>, Vec<Eye>)> {
    let s = c.spec;
    let (width, height) = (s.width(), s.height());
    let ray = |o: DVec3| surf.ray(o, DVec3::Y, 1e9);
    let mut parts = vec![];
    let mut eyes = vec![];
    for k in 0..2 {
        let [u, v] = s.eye_whites[k];
        let [pu, pv] = s.pupils[k];
        let mirror = if k > 0 && s.glint_mirror { -1.0 } else { 1.0 };
        let glint = [s.glint_offset[0] * mirror, s.glint_offset[1]];
        let (at, n) = c.surface_point(&ray, u, v)?;
        let axes = face_frame(n, s.head_tilt);
        let r = s.eye_radius * width;
        let (dv, df) = dome(
            at - n * (r * s.eye_sink),
            n,
            axes,
            [r, r, r * s.eye_depth],
            32,
            6,
        );
        let eye_surf = Surface::new(&dv, &df);
        parts.push(DesignPart {
            kind: "eye",
            eye: k,
            verts: dv,
            faces: df,
        });
        eyes.push(Eye {
            at,
            n,
            right: axes.0,
            up: axes.1,
            r,
        });
        // pupil and glint are laid on the white dome, so the eye reads as one glossy googly ball
        let spot = |off: [f64; 2]| {
            let (du, dvv) = (pu - u + off[0], pv - v + off[1]);
            at + axes.0 * (du * width) - axes.1 * (dvv * height)
        };
        let (rp, rg) = (s.pupil_radius * width, s.glint_radius * width);
        let (pr, gr) = (
            (
                crate::fit::size(num(&s.doc, "recipe.pupil.rings")?, "recipe.pupil.rings")?,
                crate::fit::size(
                    num(&s.doc, "recipe.pupil.segments")?,
                    "recipe.pupil.segments",
                )?,
            ),
            (
                crate::fit::size(num(&s.doc, "recipe.glint.rings")?, "recipe.glint.rings")?,
                crate::fit::size(
                    num(&s.doc, "recipe.glint.segments")?,
                    "recipe.glint.segments",
                )?,
            ),
        );
        for ((r, sg), what) in [(pr, "recipe.pupil"), (gr, "recipe.glint")] {
            crate::fit::size((r * sg) as f64, &format!("{what} rings x segments"))?;
        }
        let (pv_, pf) = sticker(
            &disc,
            [0.0, 0.0],
            spot([0.0, 0.0]),
            n,
            axes,
            [rp, rp],
            &eye_surf,
            s.gap,
            0.0,
            pr,
            s.reach,
        );
        parts.push(DesignPart {
            kind: "pupil",
            eye: k,
            verts: pv_,
            faces: pf,
        });
        let (gv, gf) = sticker(
            &disc,
            [0.0, 0.0],
            spot(glint),
            n,
            axes,
            [rg, rg],
            &eye_surf,
            2.0 * s.gap,
            0.0,
            gr,
            s.reach,
        );
        parts.push(DesignPart {
            kind: "glint",
            eye: k,
            verts: gv,
            faces: gf,
        });
    }
    // the default mouth (its parts only move the model's bounds; build_mouth lays the one that is kept)
    let [mu, mv, half, depth] = s.mouth;
    let (at, n) = c.surface_point(&ray, mu, mv)?;
    let axes = face_frame(n, s.head_tilt);
    let design = mouth::mouth_design(s, None)?;
    let verts = mouth::mouth_verts(
        &design,
        at,
        n,
        axes,
        [half * width, depth * width],
        surf,
        s.gap,
        s.reach,
    );
    parts.push(DesignPart {
        kind: "mouth",
        eye: 0,
        verts,
        faces: vec![],
    });
    let fr = num(&s.doc, "recipe.freckle.puff")?;
    let fs = num(&s.doc, "recipe.freckle.radius_scale")?;
    let frings = crate::fit::size(num(&s.doc, "recipe.freckle.rings")?, "recipe.freckle.rings")?;
    crate::fit::size(
        (frings * s.freckle_segments) as f64,
        "recipe.freckle rings x segments",
    )?;
    for &[u, v] in &s.freckles {
        let (at, n) = c.surface_point(&ray, u, v)?;
        let r = s.freckle_radius * width * fs;
        let (fv, ff) = sticker(
            &disc,
            [0.0, 0.0],
            at,
            n,
            face_frame(n, 0.0),
            [r, r],
            surf,
            s.gap,
            fr,
            (frings, s.freckle_segments),
            s.reach,
        );
        parts.push(DesignPart {
            kind: "freckle",
            eye: 0,
            verts: fv,
            faces: ff,
        });
    }
    Ok((parts, eyes))
}

fn skin_sides(verts: &[DVec3], names: [&str; 2]) -> Skin {
    Skin::Blend(
        names.iter().map(|s| s.to_string()).collect(),
        verts
            .iter()
            .map(|p| {
                if p.x < 0.0 {
                    vec![1.0, 0.0]
                } else {
                    vec![0.0, 1.0]
                }
            })
            .collect(),
    )
}

fn join(parts: &[&DesignPart], to_model: &dyn Fn(DVec3) -> DVec3) -> (Vec<DVec3>, Faces) {
    let (mut v, mut f): (Vec<DVec3>, Faces) = (vec![], vec![]);
    for p in parts {
        let base = v.len();
        v.extend(p.verts.iter().map(|&q| to_model(q)));
        f.extend(
            p.faces
                .iter()
                .map(|q| q.iter().map(|&i| i + base).collect::<Vec<_>>()),
        );
    }
    (v, f)
}

fn with_targets(spec: &Spec, frame: &Frame, mesh: &mut Mesh, kind: Kind) {
    for (name, w) in &spec.weight_targets {
        let t = weight_points(frame, kind, &mesh.verts, *w);
        mesh.targets.push((name.clone(), t));
    }
}

fn plain(name: &str, colour: Option<[f64; 3]>, roughness: f64) -> MatSpec {
    MatSpec {
        name: name.into(),
        colour,
        roughness,
        specular: 0.5,
        ..Default::default()
    }
}

pub fn build(spec: &Spec, felt: Option<Image>) -> R<Built> {
    let mut timings: Vec<(&'static str, f64)> = vec![];
    let mut clock = Instant::now();
    let mut lap = |name: &'static str, t: &mut Instant| {
        timings.push((name, t.elapsed().as_secs_f64()));
        *t = Instant::now();
    };
    let field = |p: &[glam::DVec3]| sdf::field(&spec.shape, p);
    let c = Ctx {
        spec,
        field: &field,
    };
    // the fused body, as the host meshes it
    let (bv, bq) = sdf::surface_nets(
        &field,
        spec.shape.pose.grid_bounds,
        spec.shape.common.grid_step,
    );
    let bv = sdf::snap_to_field(&bv, &bq, &field, 3);
    let body_faces = quad_faces(&bq);
    lap("body", &mut clock);
    let surf = Surface::new(&bv, &body_faces);
    let (parts, eyes_d) = design_face(&c, &surf)?;
    lap("design face", &mut clock);

    // the model's frame: bounds of the body and the face parts (float32, as the host stores them)
    let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
    for p in bv.iter().chain(parts.iter().flat_map(|p| p.verts.iter())) {
        let q = p.as_vec3().as_dvec3();
        lo = lo.min(q);
        hi = hi.max(q);
    }
    let s = spec.scale;
    let offset = DVec3::new(
        -s * (lo.x + hi.x) / 2.0,
        -s * (lo.y + hi.y) / 2.0,
        -s * lo.z,
    );
    let to_model = |p: DVec3| p * s + offset;
    let to_design = |p: DVec3| (p - offset) / s;
    let mverts: Vec<DVec3> = bv.iter().map(|&p| to_model(p)).collect();
    let msurf = Surface::new(&mverts, &body_faces);
    let width = spec.width() * s;
    let gap = spec.gap * s;
    let b = spec.box_;
    // the front surface point of the model-space body at (u, v) of the box
    let point = |u: f64, v: f64| -> (DVec3, DVec3) {
        let (x, z) = (b[0] + u * (b[1] - b[0]), b[3] - v * (b[3] - b[2]));
        let o = to_model(DVec3::new(x, 0.0, z));
        let hit = msurf
            .ray(DVec3::new(o.x, -5.0, o.z), DVec3::Y, 1e9 * s)
            .unwrap_or(DVec3::ZERO);
        let g = sdf::gradient(&field, &[to_design(hit)], 5e-4)[0];
        (hit, g.normalize())
    };
    // the eyes: as the design-space cast laid them (the lids) and as the model-space one does (the bones, pupils, arcs)
    let design_eyes: Vec<Eye> = eyes_d
        .iter()
        .map(|e| Eye {
            at: to_model(e.at),
            r: e.r * s,
            ..*e
        })
        .collect();
    let eyes: Vec<Eye> = spec
        .eye_whites
        .iter()
        .map(|&[u, v]| {
            let (at, n) = point(u, v);
            let (right, up) = face_frame(n, spec.head_tilt);
            Eye {
                at,
                n,
                right,
                up,
                r: spec.eye_radius * width,
            }
        })
        .collect();
    let pivot_z = eyes.iter().map(|e| e.at.z).sum::<f64>() / eyes.len() as f64
        - num(&spec.doc, "face_pivot_below_eyes")?;
    let frame = Frame {
        shape: &spec.shape,
        scale: s,
        offset,
        eyes: &design_eyes,
    };
    lap("frame", &mut clock);

    let mut images: Vec<Image> = vec![];
    let felt_ix = felt.map(|f| {
        images.push(f);
        images.len() - 1
    });
    let colour = |n: &str| spec.colour(n);
    let mut meshes: Vec<Mesh> = vec![];
    let jf = |k: &str| get(&spec.doc, k);
    let rough = |m: &str| num(&spec.doc, &format!("materials.{m}.roughness"));
    let dark = num(&spec.doc, "bb.dark_specular")?;

    // eye whites, pupils, glints, freckles (design parts moved to model units)
    let side = |kind: &str, k: usize| -> Vec<&DesignPart> {
        parts
            .iter()
            .filter(|p| p.kind == kind && (k == usize::MAX || p.eye == k))
            .collect()
    };
    let eye_mat = plain("eye", None, rough("eye")?);
    let (ev, ef) = join(&side("eye", usize::MAX), &to_model);
    let mut eye = Mesh::new(
        &spec.name("eye"),
        ev.clone(),
        ef,
        skin_sides(&ev, ["eye_l", "eye_r"]),
        eye_mat.clone(),
    );
    with_targets(spec, &frame, &mut eye, Kind::Face);
    let (mut pv, pf) = join(&side("pupil", usize::MAX), &to_model);
    let (mut gv, gf) = join(&side("glint", usize::MAX), &to_model);
    // laid on the sphere they turn on, a sticker gap (two for a glint) above it
    let shell = spec.eye_depth;
    let pivots: Vec<DVec3> = eyes
        .iter()
        .map(|e| e.at - e.n * (e.r * spec.eye_sink) + e.n * (e.r * (shell - 1.0 / shell)))
        .collect();
    for (verts, lift) in [(&mut pv, gap), (&mut gv, 2.0 * gap)] {
        for p in verts.iter_mut() {
            let k = if p.x < 0.0 { 0 } else { 1 };
            let (e, d) = (&eyes[k], eyes[k].n);
            let q = *p - pivots[k];
            let (bb, qq) = (q.dot(d), q.dot(q) - (e.r / shell).powi(2));
            *p += d * (-bb + (bb * bb - qq).sqrt() + lift);
        }
    }
    let mut pupil = Mesh::new(
        &spec.name("pupil"),
        pv.clone(),
        pf,
        skin_sides(&pv, ["pupil_l", "pupil_r"]),
        MatSpec {
            name: "pupil".into(),
            colour: Some(colour("pupil")?),
            roughness: rough("pupil")?,
            specular: dark,
            ..Default::default()
        },
    );
    let mut glint = Mesh::new(
        &spec.name("glint"),
        gv.clone(),
        gf,
        skin_sides(&gv, ["pupil_l", "pupil_r"]),
        eye_mat,
    );
    with_targets(spec, &frame, &mut pupil, Kind::Face);
    with_targets(spec, &frame, &mut glint, Kind::Face);
    let clear = Clear {
        eyes: &eyes,
        pivots: &pivots,
        turn: {
            let t = spec.doc["pupil_turn"]
                .as_array()
                .filter(|t| t.len() >= 2)
                .ok_or("face.json: pupil_turn wants 2 numbers")?;
            let a = match (t[0].as_f64(), t[1].as_f64()) {
                (Some(x), Some(y)) => (x, y),
                _ => return Err("face.json: pupil_turn wants 2 numbers".into()),
            };
            crate::fit::size(a.0, "pupil_turn[0]")?;
            crate::fit::size(a.1, "pupil_turn[1]")?;
            a
        },
        gap,
    };
    for ti in 0..spec.weight_targets.len() {
        let white = eye.targets[ti].1.clone();
        morph::clear_turned(&clear, &white, &eye.faces, &mut pupil.targets[ti].1, 1.0);
        morph::clear_turned(&clear, &white, &eye.faces, &mut glint.targets[ti].1, 2.0);
    }
    let (fv, ff) = join(&side("freckle", usize::MAX), &to_model);
    let mut freckle = Mesh::new(
        &spec.name("freckle"),
        fv,
        ff,
        Skin::Bone("face".into()),
        plain("freckle", Some(colour("freckle")?), rough("freckle")?),
    );
    with_targets(spec, &frame, &mut freckle, Kind::Cheeks);
    meshes.extend([eye, pupil, glint, freckle]);
    lap("eyes, pupils, freckles", &mut clock);

    // the mouth: one mesh, its shapes the same designs laid again
    let [mu, mv, half, depth] = spec.mouth;
    let (mat, mn) = point(mu, mv);
    let maxes = face_frame(mn, spec.head_tilt);
    let mscale = [half * width, depth * width];
    let lay_shape = |sp: Option<&spec::MouthSpec>| -> R<Vec<DVec3>> {
        let d = mouth::mouth_design(spec, sp)?;
        Ok(mouth::mouth_verts(
            &d, mat, mn, maxes, mscale, &msurf, gap, spec.reach,
        ))
    };
    let basis_design = mouth::mouth_design(spec, None)?;
    let basis = lay_shape(None)?;
    let (mut mfaces, mut slots) = (vec![], vec![]);
    let mut at_v = 0;
    for p in &basis_design {
        mfaces.extend(
            p.faces
                .iter()
                .map(|f| f.iter().map(|&i| i + at_v).collect::<Vec<_>>()),
        );
        slots.extend(std::iter::repeat_n(mouth::kind_slot(p.kind), p.flat.len()));
        at_v += p.flat.len();
    }
    let mouth_colours = [
        spec::linear(&string(&spec.doc, "face.mouth_colour")?)?,
        colour("tongue")?,
        colour("teeth")?,
    ];
    let mut mouth_mesh = Mesh::new(
        &spec.name("mouth"),
        basis,
        mfaces,
        Skin::Bone("face".into()),
        MatSpec {
            name: "mouth_parts".into(),
            roughness: rough("mouth_parts")?,
            specular: dark,
            ..Default::default()
        },
    );
    mouth_mesh.colour = Some(slots.iter().map(|&k| mouth_colours[k]).collect());
    for (name, sp) in &spec.mouth_shapes {
        mouth_mesh
            .targets
            .push((name.clone(), lay_shape(Some(sp))?));
    }
    with_targets(spec, &frame, &mut mouth_mesh, Kind::MouthStack);
    for (name, sp) in &spec.mouth_extra {
        mouth_mesh
            .targets
            .push((name.clone(), lay_shape(Some(sp))?));
    }
    meshes.push(mouth_mesh);
    lap("mouth", &mut clock);

    // closed-eye arcs
    let sides: Vec<(&str, Eye)> = vec![("l", eyes[0]), ("r", eyes[1])];
    let l = lids::build_lids(spec, &sides, &msurf)?;
    let names: Vec<String> = l.groups.iter().map(|g| g.0.clone()).collect();
    let table: Vec<Vec<f64>> = (0..l.verts.len())
        .map(|i| {
            l.groups
                .iter()
                .map(|g| if (g.1..g.2).contains(&i) { 1.0 } else { 0.0 })
                .collect()
        })
        .collect();
    let lid_colour = spec::linear(&string(&spec.doc, "lids.colour")?)?;
    let mut lid = Mesh::new(
        &spec.name("lids"),
        l.verts,
        l.faces,
        Skin::Blend(names, table),
        plain("lid", Some(lid_colour), rough("lid")?),
    );
    lid.normals = Normals::Given(l.normals);
    with_targets(spec, &frame, &mut lid, Kind::Lid);
    meshes.push(lid);

    // blush, bags, sweat
    let (blush, cheeks) = stickers::build_blush(spec, &point, &msurf, width, gap)?;
    let bags = stickers::build_eye_bags(spec, &point, &msurf, width, gap)?;
    let sweat = stickers::build_sweat(spec, &point, &msurf, width, gap)?;
    let mut sticker_mesh = |name: &str,
                            st: stickers::Sticker,
                            mat: &str,
                            skin: Skin,
                            extra: Option<&str>,
                            kind: Kind|
     -> R<()> {
        images.push(st.image);
        let m = MatSpec {
            name: mat.into(),
            tex: Some(images.len() - 1),
            roughness: rough(mat)?,
            specular: 0.5,
            blend: true,
            ..Default::default()
        };
        let mut mesh = Mesh::new(name, st.verts, st.faces, skin, m);
        mesh.uv = Some(st.uv);
        with_targets(spec, &frame, &mut mesh, kind);
        if let Some(e) = extra {
            mesh.targets.push((e.into(), st.full));
        }
        meshes.push(mesh);
        Ok(())
    };
    let bskin = skin_sides(&blush.verts, ["blush_l", "blush_r"]);
    sticker_mesh(
        &spec.name("blush"),
        blush,
        "blush",
        bskin,
        None,
        Kind::Cheeks,
    )?;
    sticker_mesh(
        &spec.name("bags"),
        bags,
        "bags",
        Skin::Bone("face".into()),
        Some("bags"),
        Kind::Cheeks,
    )?;
    sticker_mesh(
        &spec.name("sweat"),
        sweat,
        "sweat",
        Skin::Bone("face".into()),
        Some("sweat"),
        Kind::Cheeks,
    )?;
    lap("lids, blush, bags, sweat", &mut clock);

    // eyelids: skin and lash drawn with the body's material (the lash through its colour attribute)
    let el = &spec.eyelid;
    let (ep, ef, eslots) = eyelid_stage(el, &design_eyes, 0);
    let tile = num(&spec.doc, "bb.felt_tile")?;
    let body_colour = colour("body")?;
    let lash_colour = colour("lash")?;
    let ratio: Vec<f64> = (0..3)
        .map(|k| {
            if body_colour[k] > 0.0 {
                (lash_colour[k] / body_colour[k]).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    let mut cols = vec![[byte_colour(el.shade); 3]; ep.len()];
    for (f, &sl) in ef.iter().zip(&eslots) {
        if sl == 1 {
            for &v in f {
                cols[v] = [
                    byte_colour(ratio[0]),
                    byte_colour(ratio[1]),
                    byte_colour(ratio[2]),
                ];
            }
        }
    }
    let body_mat = MatSpec {
        name: "body".into(),
        colour: Some(body_colour),
        roughness: num(&spec.doc, "materials.body.roughness")?,
        specular: num(&spec.doc, "bb.body_specular")?,
        sheen: Some((
            colour("sheen")?,
            num(&spec.doc, "materials.body.sheen_rough")?,
        )),
        normal: felt_ix
            .map(|i| {
                // absent: 0; present and not a number: an error
                let strength = match get(&spec.doc, "bb.felt_strength") {
                    Ok(v) => v
                        .as_f64()
                        .ok_or("face.json: 'bb.felt_strength' is not a number")?,
                    Err(_) => 0.0,
                };
                Ok::<_, String>((i, strength))
            })
            .transpose()?,
        ..Default::default()
    };
    let mut lids_mesh = Mesh::new(
        &spec.name("eyelids"),
        ep.clone(),
        ef.clone(),
        skin_sides(&ep, ["eye_l", "eye_r"]),
        body_mat,
    );
    lids_mesh.corner_uv = Some(cube_uvs(&ep, &ef, tile));
    lids_mesh.colour = Some(cols);
    with_targets(spec, &frame, &mut lids_mesh, Kind::Eyelid);
    crate::fit::size(
        ep.len() as f64 * el.stages as f64,
        "eyelid_stages x lid vertices",
    )?;
    for k in 1..=el.stages {
        lids_mesh
            .targets
            .push((format!("eyelid{k}"), eyelid_stage(el, &design_eyes, k).0));
    }
    meshes.push(lids_mesh);
    lap("eyelids", &mut clock);
    let _ = jf;
    Ok(Built {
        meshes,
        images,
        frames: Frames {
            scale: s,
            offset,
            eyes,
            design_eyes,
            pivot_z,
            cheeks,
            mouth_at: mat,
        },
        timings,
    })
}

pub const USAGE: &str =
    "usage: sculta-rig face --face <face.json> [--base <base.glb> --out <face.glb> [--with-base]] [--data <face-data.json>]";

fn run_inner(args: &[String]) -> Result<String, (i32, String)> {
    use serde_json::json;
    let (mut face_p, mut base_p, mut out_p, mut data_p) = (None, None, None, None);
    let mut with_base = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--with-base" {
            with_base = true;
            continue;
        }
        let v = it.next().ok_or((2, USAGE.to_string()))?;
        match a.as_str() {
            "--face" => face_p = Some(v.clone()),
            "--base" => base_p = Some(v.clone()),
            "--out" => out_p = Some(v.clone()),
            "--data" => data_p = Some(v.clone()),
            _ => return Err((2, format!("unknown option {a}\n{USAGE}"))),
        }
    }
    let Some(face_p) = face_p else {
        return Err((2, USAGE.to_string()));
    };
    if base_p.is_some() != out_p.is_some() || (base_p.is_none() && (data_p.is_none() || with_base))
    {
        return Err((2, USAGE.to_string()));
    }
    let fail = |e: String| (1, format!("face: {e}"));
    let t = Instant::now();
    let read = |p: &str| std::fs::read(p).map_err(|e| fail(format!("{p}: {e}")));
    let doc: serde_json::Value =
        serde_json::from_slice(&read(&face_p)?).map_err(|e| fail(format!("{face_p}: {e}")))?;
    let spec = Spec::from_json(doc).map_err(fail)?;
    let base = base_p
        .map(|p| crate::glb::parse(&read(&p)?).map_err(fail))
        .transpose()?;
    // no name or no such image in the base: no felt; an image that is found must be readable
    let felt = match (&base, string(&spec.doc, "names.felt_image")) {
        (Some(base), Ok(n)) => out::base_image(base, &n).map_err(fail)?,
        _ => None,
    };
    let built = build(&spec, felt).map_err(fail)?;
    if let Some(path) = data_p {
        let points = |v: &[DVec3]| v.iter().map(|p| p.as_vec3().to_array()).collect::<Vec<_>>();
        let named = |kind| {
            built
                .meshes
                .iter()
                .find(|m| m.name == spec.name(kind))
                .ok_or_else(|| fail(format!("no {kind} mesh")))
        };
        let eye = named("eye")?;
        let mouth = named("mouth")?;
        let f = &built.frames;
        let eyes = f
            .eyes
            .iter()
            .map(|e| {
                json!({"at": e.at.to_array(), "n": e.n.to_array(),
            "right": e.right.to_array(), "up": e.up.to_array(), "r": e.r})
            })
            .collect::<Vec<_>>();
        let cheeks = f
            .cheeks
            .iter()
            .map(|c| {
                json!({"at": c.at.to_array(), "right": c.axes.0.to_array(),
            "up": c.axes.1.to_array()})
            })
            .collect::<Vec<_>>();
        let data = json!({
            "scale": f.scale, "offset": f.offset.to_array(), "pivot_z": f.pivot_z,
            "eyes": eyes, "cheeks": cheeks,
            "eye_at": f.design_eyes.iter().map(|e| e.at.to_array()).collect::<Vec<_>>(),
            "eye": {"co": points(&eye.verts), "tris": eye.faces.iter().flat_map(|p| crate::mesh::triangulate(&eye.verts, p)).collect::<Vec<_>>(),
                "slim": points(&eye.targets.iter().find(|(n, _)| n == "slim").ok_or_else(|| fail("no slim eye target".into()))?.1)},
            "mouth": points(&mouth.verts),
        });
        std::fs::write(&path, data.to_string()).map_err(|e| fail(format!("{path}: {e}")))?;
    }
    let bytes = match (base, &out_p) {
        (Some(base), Some(path)) => {
            let bytes =
                out::write_scene(&base, &built.meshes, &built.images, with_base).map_err(fail)?;
            std::fs::write(path, &bytes).map_err(|e| fail(format!("{path}: {e}")))?;
            bytes.len()
        }
        _ => 0,
    };
    let steps: Vec<String> = built
        .timings
        .iter()
        .map(|(n, s)| format!("{n} {s:.3}s"))
        .collect();
    Ok(format!(
        "face {} meshes {} KB {:.2}s ({}) -> {}",
        built.meshes.len(),
        bytes / 1024,
        t.elapsed().as_secs_f32(),
        steps.join(", "),
        out_p.as_deref().unwrap_or("data")
    ))
}

/// Exit code 0 (ok), 1 (failed) or 2 (bad arguments).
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
