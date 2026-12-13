//! Tops (clothing worn over a body SDF): the fitted frame, the fields cloth is levelled from, skin weights carried from the
//! body and arm meshes, and the item assembly (skin tables, morph targets). Every number comes from a `tops.json`; the
//! garment recipes live in `top_*.rs`. Nothing here knows a particular character.
use crate::cloth::{resample_loop, rim_tube, runs, Poly};
use crate::fit::{num, nums, Fit, R};
use crate::geom::{par_map, Bvh};
use crate::item::{Built, Image, Mat};
use crate::mesh::{Piece, Skin};
use crate::sdf::{
    armless_field, body_distance, field, gradient, left_arm, part_distances, smax, smin,
    snap_to_field, surface_nets, weight_snap, Field, Hands, Part, Shape,
};
use crate::tex::{hex_linear, smoothstep};
use glam::{DVec3, Vec3};
use serde_json::Value;

/// A texture of a recipe: its name and PNG bytes.
pub type Images = Vec<(&'static str, Vec<u8>)>;
/// A function of model points, as the cloth recipes compose them.
pub type PointFn<'a> = Box<dyn Fn(&[DVec3]) -> Vec<f64> + Sync + 'a>;

/// `v[k]` unless it is absent or null (then the caller's default): a value that is there is the document's.
fn present<'a>(v: &'a Value, k: &str) -> Option<&'a Value> {
    v.get(k).filter(|x| !x.is_null())
}

fn opt_f64(v: &Value, k: &str, default: f64) -> R<f64> {
    present(v, k).map_or(Ok(default), |x| {
        x.as_f64()
            .ok_or_else(|| format!("tops.json: '{k}' is not a number"))
    })
}

fn opt_bool(v: &Value, k: &str) -> R<bool> {
    present(v, k).map_or(Ok(false), |x| {
        x.as_bool()
            .ok_or_else(|| format!("tops.json: '{k}' is not true or false"))
    })
}

fn opt_str<'a>(v: &'a Value, k: &str) -> R<Option<&'a str>> {
    present(v, k)
        .map(|x| {
            x.as_str()
                .ok_or_else(|| format!("tops.json: '{k}' is not a string"))
        })
        .transpose()
}

pub const MIRROR: DVec3 = DVec3::new(-1.0, 1.0, 1.0);
/// A skinned mesh the cloth carries its weights from (positions in model units).
pub struct Src {
    v: Vec<DVec3>,
    bvh: Bvh,
    pub names: Vec<String>,
    pub table: Vec<Vec<f64>>,
    t: Vec<[u32; 3]>,
}

fn v3(v: &Value) -> R<DVec3> {
    let a = v
        .as_array()
        .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
        .filter(|a| a.len() == 3)
        .ok_or("tops.json: want 3 numbers")?;
    Ok(DVec3::new(a[0], a[1], a[2]))
}

fn pair(v: &Value, k: &str) -> R<(f64, f64)> {
    let a = nums(v, k)?;
    a.get(..2)
        .map(|s| (s[0], s[1]))
        .ok_or_else(|| format!("tops.json: '{k}' needs 2 numbers"))
}

impl Src {
    fn load(m: &Value) -> R<Src> {
        let f = nums(m, "verts")?;
        if f.len() % 3 != 0 {
            return Err("tops.json: verts is not a list of xyz triples".into());
        }
        let v: Vec<DVec3> = f.chunks(3).map(|c| DVec3::new(c[0], c[1], c[2])).collect();
        let t = nums(m, "tris")?;
        if t.len() % 3 != 0 {
            return Err("tops.json: tris is not a list of index triples".into());
        }
        if t.iter().any(|&i| i < 0.0 || i.fract() != 0.0) {
            return Err(
                "tops.json: body.tris or arm.tris has a negative or non-integer index".into(),
            );
        }
        let t: Vec<[u32; 3]> = t
            .chunks(3)
            .map(|c| [c[0] as u32, c[1] as u32, c[2] as u32])
            .collect();
        let names = m["names"]
            .as_array()
            .ok_or("tops.json: mesh without names")?
            .iter()
            .map(|n| n.as_str().map(String::from).ok_or("bad bone name"))
            .collect::<Result<Vec<_>, _>>()?;
        let table = m["table"]
            .as_array()
            .ok_or("tops.json: mesh without table")?
            .iter()
            .map(|r| {
                r.as_array()
                    .map(|r| r.iter().filter_map(Value::as_f64).collect::<Vec<f64>>())
                    .ok_or("bad table row")
            })
            .collect::<Result<Vec<_>, _>>()?;
        if t.iter()
            .flatten()
            .any(|&i| i as usize >= v.len().min(table.len()))
            || table.iter().any(|r| r.len() != names.len())
        {
            return Err("tops.json: tris, table and names do not agree".into());
        }
        let pf: Vec<Vec3> = v.iter().map(|p| p.as_vec3()).collect();
        Ok(Src {
            bvh: Bvh::new(&pf, &t),
            v,
            names,
            table,
            t,
        })
    }

    /// Per-point rows of this mesh's weight table at points near its surface, blended across the nearest triangle.
    pub fn carry(&self, pts: &[DVec3]) -> Vec<Vec<f64>> {
        par_map(pts.len(), |i| {
            let p = pts[i];
            let Some(h) = self.bvh.nearest(p.as_vec3(), f32::INFINITY) else {
                return vec![0.0; self.names.len()];
            };
            let tri = self.t[h.tri];
            let (a, b, c) = (
                self.v[tri[0] as usize],
                self.v[tri[1] as usize],
                self.v[tri[2] as usize],
            );
            let (v0, v1, v2) = (b - a, c - a, h.point.as_dvec3() - a);
            let (d00, d01, d11, d20, d21) =
                (v0.dot(v0), v0.dot(v1), v1.dot(v1), v2.dot(v0), v2.dot(v1));
            let den = d00 * d11 - d01 * d01;
            let (u, v) = if den.abs() > 1e-18 {
                ((d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den)
            } else {
                (0.0, 0.0)
            };
            let bary = [
                (1.0 - u - v).clamp(0.0, 1.0),
                u.clamp(0.0, 1.0),
                v.clamp(0.0, 1.0),
            ];
            let sum = (bary[0] + bary[1] + bary[2]).max(1e-9);
            (0..self.names.len())
                .map(|k| {
                    (0..3)
                        .map(|j| bary[j] * self.table[tri[j] as usize][k])
                        .sum::<f64>()
                        / sum
                })
                .collect()
        })
    }

    /// Weight of the bones named in `of`, summed (names the mesh lacks count nothing).
    pub fn share(&self, rows: &[Vec<f64>], of: &[&str]) -> Vec<f64> {
        let cols: Vec<usize> = of
            .iter()
            .filter_map(|n| self.names.iter().position(|x| x == n))
            .collect();
        rows.iter()
            .map(|r| cols.iter().map(|&c| r[c]).sum())
            .collect()
    }
}

/// The reference's arms-field constants.
pub struct ArmsCfg {
    pub shoulder_lump: f64,
    pub lump_inset: f64,
    pub lump_round: f64,
}

/// The body frame, the SDF it is cut from and the skin meshes: what every top is fitted to.
pub struct Ctx {
    pub shape: Shape,
    pub scale: f64,
    pub offset: DVec3,
    pub lift: f64,
    pub hem: f64,
    pub neck_side: f64,
    tee: (f64, f64, f64, (f64, f64)), // hem, front, side, turn
    pub sleeve_hem: f64,
    pub sleeve_cuff: f64,
    pub grid_bounds: [(f64, f64); 3],
    pub grid_step: f64,
    part_softness: f64,
    pub arm_bounds: [(f64, f64); 3],
    pub arms: ArmsCfg,
    pub shoulders: [DVec3; 2], // arm_paths l, r (model units)
    pub body: Src,
    pub arm: Src,
    pub wear: Value,
    pub fit_targets: Vec<(String, f64)>,
}

pub const PARTS: [Part; 5] = Part::ALL;
/// The parts the skin and the cloth on it follow when the body weight changes (no arms).
pub const SKIN_PARTS: [Part; 3] = [Part::Body, Part::FootL, Part::FootR];

impl Ctx {
    pub fn load(doc: &Value, fit: &Fit) -> R<Ctx> {
        let f = doc.get("frame").ok_or("tops.json: no 'frame'")?;
        let pose = f["pose"].as_str().ok_or("tops.json: no pose")?;
        let hands = match opt_str(doc, "hands")? {
            Some("mitten") => Hands::Mitten,
            Some("soft") => Hands::Soft,
            None | Some("fingers") => Hands::Fingers,
            Some(h) => {
                return Err(format!(
                    "tops.json: hands '{h}' is not mitten, soft or fingers"
                ))
            }
        };
        let shape = Shape::from_json(doc.get("shape").ok_or("tops.json: no 'shape'")?, pose)?
            .with_hands(hands);
        let off = crate::fit::need(nums(f, "offset")?, 3, "offset")?;
        let tee = &f["tee"];
        let b = |k: &str| -> R<[(f64, f64); 3]> {
            let a = f[k]
                .as_array()
                .filter(|a| a.len() >= 3)
                .ok_or_else(|| format!("tops.json: '{k}' needs 3 [a, b] pairs"))?;
            let r = |i: usize| -> R<(f64, f64)> {
                let x = crate::fit::need(nums(&serde_json::json!({"r": a[i]}), "r")?, 2, "r")?;
                Ok((x[0], x[1]))
            };
            Ok([r(0)?, r(1)?, r(2)?])
        };
        let arms = &doc["arms"];
        let ctx = Ctx {
            shape,
            scale: num(f, "scale")?,
            offset: DVec3::new(off[0], off[1], off[2]),
            lift: num(f, "lift")?,
            hem: num(f, "hem")?,
            neck_side: num(f, "neck_side")?,
            tee: (
                num(tee, "hem")?,
                num(tee, "front")?,
                num(tee, "side")?,
                pair(tee, "turn")?,
            ),
            sleeve_hem: num(f, "sleeve_hem")?,
            sleeve_cuff: num(f, "sleeve_cuff")?,
            grid_bounds: b("grid_bounds")?,
            grid_step: num(f, "grid_step")?,
            part_softness: num(f, "part_softness")?,
            arm_bounds: b("arm_bounds")?,
            arms: ArmsCfg {
                shoulder_lump: num(arms, "shoulder_lump")?,
                lump_inset: num(arms, "lump_inset")?,
                lump_round: num(arms, "lump_round")?,
            },
            shoulders: [
                v3(&f["arm_paths"]["l"]["shoulder"])?,
                v3(&f["arm_paths"]["r"]["shoulder"])?,
            ],
            body: Src::load(&doc["body"])?,
            arm: Src::load(&doc["arm"])?,
            wear: doc["wear"].clone(),
            fit_targets: fit.targets.clone(),
        };
        ctx.tripwires(doc)?;
        Ok(ctx)
    }

    /// Refuse to run when the ported fields drift from the dump's samples.
    fn tripwires(&self, doc: &Value) -> R<()> {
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
                "armless_field" => armless_field(&self.shape, &p),
                "arms_field" => self.arms_field(&self.shape, &p),
                "field" => field(&self.shape, &p),
                "neckline" => self.neckline(&p),
                "foot_share" => self.foot_share(&p),
                _ => return Err(format!("tops.json: unknown tripwire '{name}'")),
            };
            if got.iter().zip(&want).any(|(g, w)| (g - w).abs() > 1e-9) {
                return Err(format!(
                    "tripwire {name} differs: the tops.json dump and sculta-rig's {name} are out of step"
                ));
            }
        }
        Ok(())
    }

    pub fn to_model(&self, p: DVec3) -> DVec3 {
        p * self.scale + self.offset
    }
    pub fn to_design(&self, p: DVec3) -> DVec3 {
        (p - self.offset) / self.scale
    }
    pub fn design_z(&self, z: f64) -> f64 {
        (z - self.offset.z) / self.scale
    }
    pub fn models(&self, p: &[DVec3]) -> Vec<DVec3> {
        p.iter().map(|&p| self.to_model(p)).collect()
    }
    pub fn designs(&self, p: &[DVec3]) -> Vec<DVec3> {
        p.iter().map(|&p| self.to_design(p)).collect()
    }
    pub fn axis_y(&self, z: f64) -> f64 {
        let c = &self.shape.common.body_axis_y;
        let zd = self.design_z(z).clamp(0.0, self.shape.pose.body_top);
        self.scale * (c[0] + c[1] * zd) + self.offset.y
    }

    /// Degrees round the body from the front (0) to the back (+-180), negative on the image left.
    pub fn theta(&self, p: DVec3) -> f64 {
        p.x.atan2(self.axis_y(p.z) - p.y).to_degrees()
    }

    /// Heights above the seat.
    pub fn seat(&self, p: DVec3) -> f64 {
        p.z - self.lift
    }

    /// The T-shirt's neckline height (model units) at each point's place round the body.
    pub fn neckline(&self, p: &[DVec3]) -> Vec<f64> {
        let (_, front, side, (t0, t1)) = self.tee;
        let axis = self.shape.common.body_axis_y;
        p.iter()
            .map(|&p| {
                let q = self.to_design(p);
                let around = q.x.abs().atan2(axis[0] + axis[1] * q.z - q.y).to_degrees();
                self.lift + front + (side - front) * smoothstep(around, t0, t1)
            })
            .collect()
    }

    /// The feet's share of the skin (the body's soft vertex groups among body and both feet), model points.
    pub fn foot_share(&self, p: &[DVec3]) -> Vec<f64> {
        let d = part_distances(
            &self.shape,
            &self.designs(p),
            &[Part::Body, Part::FootL, Part::FootR],
        );
        (0..p.len())
            .map(|i| {
                let nearest = d.iter().fold(f64::INFINITY, |m, d| m.min(d[i]));
                let w: Vec<f64> = d
                    .iter()
                    .map(|d| (-(d[i] - nearest) / self.part_softness).exp())
                    .collect();
                (w[1] + w[2]) / (w[0] + w[1] + w[2])
            })
            .collect()
    }

    /// Positive on the body down to the knees: 0.5 less the feet's share.
    pub fn body_only(&self, p: &[DVec3]) -> Vec<f64> {
        self.foot_share(p).iter().map(|f| 0.5 - f).collect()
    }

    // ---------------------------------------------------------------- the arms' field (reference)

    fn design_lump(&self, s: &Shape, p: &[DVec3]) -> Vec<f64> {
        let c = &self.arms;
        let shoulder = s.arm[0].0;
        let body = body_distance(s, p, 1e-4);
        p.iter()
            .zip(&body)
            .map(|(&p, &b)| {
                smax(
                    b + c.lump_inset,
                    (p - shoulder).length() - c.shoulder_lump,
                    c.lump_round,
                )
            })
            .collect()
    }

    fn left_piece(&self, s: &Shape, p: &[DVec3]) -> Vec<f64> {
        let arm = left_arm(s, p);
        let lump = self.design_lump(s, p);
        let k = s.pose.arm_blend;
        arm.iter()
            .zip(&lump)
            .map(|(&a, &l)| smin(a, l, k))
            .collect()
    }

    /// The image-left arm and its mirror, melted into the shoulder lump.
    pub fn arms_field(&self, s: &Shape, p: &[DVec3]) -> Vec<f64> {
        let m: Vec<DVec3> = p.iter().map(|&p| p * MIRROR).collect();
        let (a, b) = (self.left_piece(s, p), self.left_piece(s, &m));
        a.iter()
            .zip(&b)
            .map(|(&a, &b)| if b < a { b } else { a })
            .collect()
    }

    // ---------------------------------------------------------------- cloth helpers

    /// The surface `f = 0` (design units, negative inside) between two model heights, as a mesh in model units (float32).
    pub fn level_object(
        &self,
        f: &Field,
        z_range: (f64, f64),
        bounds: Option<[(f64, f64); 3]>,
        step: Option<f64>,
    ) -> Poly {
        let mut b = bounds.unwrap_or(self.grid_bounds);
        b[2] = (
            b[2].0.max(self.design_z(z_range.0)),
            b[2].1.min(self.design_z(z_range.1)),
        );
        let (v, q) = surface_nets(f, b, step.unwrap_or(self.grid_step));
        let v = snap_to_field(&v, &q, f, 3);
        Poly::from_quads(v.iter().map(|&p| r32(self.to_model(p))).collect(), &q)
    }

    /// Unit gradients of a design-unit field at model points.
    pub fn field_normals(&self, f: &Field, p: &[DVec3]) -> Vec<DVec3> {
        gradient(f, &self.designs(p), 5e-4)
            .into_iter()
            .map(|g| g / g.length().max(1e-9))
            .collect()
    }

    /// The offset added to a cloth layer near the joints (model points -> model units).
    pub fn ease(&self, ease: &Value, layer: f64, arms: bool) -> PointFn<'_> {
        // a key left out eases nothing; one that is there must be a number (no Result in reach here)
        let g = |k: &str| match opt_f64(ease, k, 0.0) {
            Ok(x) => x,
            Err(e) => crate::bad_input(e),
        };
        let (sh, shr, el, elr, hip) = (
            g("shoulder"),
            g("shoulder_r"),
            g("elbow"),
            g("elbow_r"),
            g("hip"),
        );
        let shoulders: Vec<DVec3> = [self.shape.pose.arm[0].0, self.shape.pose.arm[0].0 * MIRROR]
            .iter()
            .map(|&p| self.to_model(p))
            .collect();
        let elbows: Vec<DVec3> = [self.shape.pose.arm[1].0, self.shape.pose.arm[1].0 * MIRROR]
            .iter()
            .map(|&p| self.to_model(p))
            .collect();
        Box::new(move |p: &[DVec3]| {
            let near = |p: DVec3, c: &[DVec3], r: f64| {
                let d = c
                    .iter()
                    .map(|c| (p - *c).length())
                    .fold(f64::INFINITY, f64::min);
                (-(d / r).powi(2)).exp()
            };
            let feet = if arms { vec![] } else { self.foot_share(p) };
            p.iter()
                .enumerate()
                .map(|(i, &p)| {
                    let mut e = sh * near(p, &shoulders, shr);
                    if arms {
                        e += el * near(p, &elbows, elr);
                    } else {
                        e += hip * (4.0 * feet[i] * (1.0 - feet[i])).clamp(0.0, 1.0);
                    }
                    layer * e
                })
                .collect()
        })
    }

    /// Rib tubes along the parts of a mesh's open edges where `keep(points)` holds (all of a loop: a ring).
    pub fn ribs_along(
        &self,
        obj: &Poly,
        field: &Field,
        radius: f64,
        flatten: f64,
        spacing: f64,
        keep: &dyn Fn(&[DVec3]) -> bool,
    ) -> Vec<(Vec<DVec3>, Vec<Vec<usize>>)> {
        let mut tubes = vec![];
        for lp in obj.boundary_loops() {
            let pts: Vec<DVec3> = lp.iter().map(|&i| obj.v[i]).collect();
            let pts = resample_loop(&pts, spacing.max(1.6 * radius), 4);
            let mask = vec![keep(&pts); pts.len()];
            for (idx, closed) in runs(&mask, 3) {
                let q: Vec<DVec3> = idx.iter().map(|&i| pts[i]).collect();
                let n = self.field_normals(field, &q);
                tubes.push(rim_tube(&q, &n, radius, 6, flatten, 0.35, closed));
            }
        }
        tubes
    }

    /// A piece skinned to the body or the arms mesh, vertex weights carried across the nearest triangle.
    pub fn skinned(
        &self,
        name: &str,
        verts: Vec<DVec3>,
        faces: Vec<Vec<usize>>,
        arms: bool,
        mat: usize,
    ) -> Piece {
        let src = if arms { &self.arm } else { &self.body };
        let table = src.carry(&verts);
        let mut p = Piece::new(name, verts, faces, "root", mat);
        p.skin = Skin::Blend(src.names.clone(), table);
        p
    }

    /// Morph targets of a piece: its points snapped onto the new shape at each target's body weight.
    pub fn morph(&self, p: &mut Piece, arms: bool) {
        let d = self.designs(&p.verts);
        let mut out = vec![];
        for (_, w) in &self.fit_targets {
            let q = if arms {
                weight_snap(&self.shape, &d, *w, &|s, p| self.arms_field(s, p), &PARTS)
            } else {
                weight_snap(
                    &self.shape,
                    &d,
                    *w,
                    &|s, p| armless_field(s, p),
                    &SKIN_PARTS,
                )
            };
            out.push(self.models(&q));
        }
        p.morph = Some(out);
    }
}

fn dump_pieces(path: &str, pieces: &[Piece]) -> R<()> {
    let docs: Vec<Value> = pieces
        .iter()
        .map(|p| {
            let (names, table) = match &p.skin {
                Skin::Blend(n, t) => (n.clone(), t.clone()),
                Skin::Bone(b) => (vec![b.clone()], vec![vec![1.0]; p.verts.len()]),
            };
            serde_json::json!({
                "name": p.name, "v": p.verts.iter().map(|v| [v.x, v.y, v.z]).collect::<Vec<_>>(), "f": p.faces,
                "sharp": p.sharp, "uv": p.uv, "names": names, "table": table,
                "colour": p.colour, "shell": p.shell,
            })
        })
        .collect();
    std::fs::write(path, serde_json::json!({ "pieces": docs }).to_string())
        .map_err(|e| format!("{path}: {e}"))
}

/// A position stored the way the host's mesh stores it (single precision).
pub fn r32(p: DVec3) -> DVec3 {
    DVec3::new(p.x as f32 as f64, p.y as f32 as f64, p.z as f32 as f64)
}

/// `top/<id>` of a tops.json (and the fit.json's targets), built.
pub fn build(fit: &Fit, doc: &Value, id: &str) -> R<Built> {
    let entry = doc
        .pointer(&format!("/items/{}", id.replace('/', "~1")))
        .ok_or_else(|| {
            let known: Vec<&str> = doc["items"]
                .as_object()
                .map(|o| o.keys().map(String::as_str).collect())
                .unwrap_or_default();
            format!("tops.json has no item '{id}' (has: {})", known.join(", "))
        })?;
    let ctx = Ctx::load(doc, fit)?;
    let exposure = num(&ctx.wear, "exposure")?;
    let (mut pieces, images) = match entry["kind"].as_str().unwrap_or("") {
        "striped_shirt" => crate::top_shirt::build(&ctx, &entry["params"])?,
        "hoodie" => crate::top_hoodie::build(&ctx, &entry["params"])?,
        "raincoat" => crate::top_raincoat::build(&ctx, &entry["params"])?,
        "overalls" => crate::top_overalls::build(&ctx, &entry["params"])?,
        k => return Err(format!("tops.json: unknown recipe kind '{k}'")),
    };
    for p in pieces.iter_mut().filter(|p| p.morph.is_none()) {
        let arms = matches!(&p.skin, Skin::Blend(n, _) if n.starts_with(&ctx.arm.names));
        ctx.morph(p, arms);
    }
    if let Ok(path) = std::env::var("SCULTA_RIG_PIECES") {
        dump_pieces(&path, &pieces)?; // for qa/tops_parity.py: which vertex belongs to which piece
    }
    let find = |t: Option<&str>| -> R<Option<usize>> {
        match t {
            None => Ok(None),
            Some(i) => images
                .iter()
                .position(|(k, _)| *k == i)
                .map(Some)
                .ok_or_else(|| format!("tops.json: no texture '{i}' in this recipe")),
        }
    };
    let mats = entry["materials"]
        .as_array()
        .ok_or("tops.json: item without materials")?
        .iter()
        .map(|m| {
            let colour = opt_str(m, "colour")?.map(hex_linear).transpose()?;
            Ok(Mat {
                name: m["name"]
                    .as_str()
                    .ok_or("material without name")?
                    .to_string(),
                colour: colour.map(|c| [c[0] * exposure, c[1] * exposure, c[2] * exposure]),
                tex: find(opt_str(m, "tex")?)?,
                normal: find(opt_str(m, "normal")?)?
                    .map(|i| opt_f64(m, "normal_strength", 1.0).map(|s| (i, s)))
                    .transpose()?,
                roughness: num(m, "roughness")?,
                specular: num(m, "specular")?,
                metallic: num(m, "metallic")?,
                emissive: present(m, "emissive")
                    .map(|e| {
                        let c = crate::fit::need(
                            e.as_array()
                                .ok_or("tops.json: emissive is not a list")?
                                .iter()
                                .map(|x| x.as_f64().ok_or("tops.json: emissive needs numbers"))
                                .collect::<Result<_, _>>()?,
                            3,
                            "emissive",
                        )?;
                        Ok::<_, String>(([c[0], c[1], c[2]], 1.0))
                    })
                    .transpose()?,
                emissive_tex: opt_bool(m, "emissive_tex")?,
                uv_set: match present(m, "uv") {
                    None => 0,
                    Some(u) => crate::glb::idx(u)
                        .ok_or_else(|| format!("tops.json: uv {u} is not a whole number"))?,
                },
                double_sided: opt_bool(m, "double_sided")?,
                alpha: opt_f64(m, "alpha", 1.0)?,
                blend: opt_bool(m, "blend")?,
            })
        })
        .collect::<R<Vec<_>>>()?;
    Ok(Built {
        rig_layout: Value::Null,
        node: entry["node"]
            .as_str()
            .ok_or("tops.json: item without node name")?
            .to_string(),
        pieces,
        mats,
        images: images
            .into_iter()
            .map(|(k, png)| {
                Ok(Image {
                    name: opt_str(&entry["images"], k)?.unwrap_or(k).to_string(),
                    png,
                })
            })
            .collect::<R<_>>()?,
    })
}
