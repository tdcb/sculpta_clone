//! Crumbs that fall onto a lap and lie still: after a clip has been baked, pose the GLB at the moment they have settled, lay
//! each crumb (a block of a few vertices) flat on the slope of the body's surface under it and drop it onto that surface, then
//! store the result as the crumbs mesh's `show` target and, for the body at each of its weight targets, as a move along the
//! vertical in the target that follows the body's weight (the reference's seat_crumbs). Everything runs in glTF's axes (y up) on
//! the GLB's own meshes, skins, triangles and the baked clip; the crumbs' vertices are consecutive blocks of `verts`.
use crate::geom::{tri_normal, Bvh};
use crate::glb::Glb;
use crate::rig::Rig;
use glam::{Mat3, Quat, Vec3};
use serde_json::Value;

type R<T> = Result<T, String>;

/// One primitive: its POSITION accessor and its targets' POSITION accessors by target name.
type Prim = (usize, Vec<(String, usize)>);

fn prims(g: &Glb, node: &str) -> R<Vec<Prim>> {
    let n = g.json["nodes"]
        .as_array()
        .ok_or("no nodes")?
        .iter()
        .find(|n| n["name"].as_str() == Some(node) && n.get("mesh").is_some())
        .ok_or_else(|| format!("seat crumbs: no mesh node '{node}'"))?;
    let mesh = crate::glb::idx(&n["mesh"])
        .and_then(|i| g.json["meshes"].get(i))
        .ok_or_else(|| format!("seat crumbs: node '{node}' has no usable mesh index"))?;
    let names: Vec<String> = mesh["extras"]["targetNames"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();
    mesh["primitives"]
        .as_array()
        .ok_or("no primitives")?
        .iter()
        .map(|p| {
            let pos = crate::glb::idx(&p["attributes"]["POSITION"]).ok_or("no POSITION")?;
            let targets = p["targets"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
                .filter_map(|(k, t)| {
                    Some((names.get(k)?.clone(), crate::glb::idx(&t["POSITION"])?))
                })
                .collect();
            Ok((pos, targets))
        })
        .collect()
}

/// The rotation taking unit `a` to unit `b` the short way (Blender's `Vector.rotation_difference`).
fn rotation_between(a: Vec3, b: Vec3) -> Quat {
    Quat::from_rotation_arc(a, b)
}

/// Seat the crumbs of `spec` ({mesh, body, bone, clip, t, show, weights: {target: weight}, verts}) in `g`, which already holds
/// the baked clip. Returns a log line.
pub fn seat(g: &mut Glb, spec: &Value) -> R<String> {
    let text = |k: &str| -> R<String> {
        spec[k]
            .as_str()
            .map(String::from)
            .ok_or_else(|| format!("seat crumbs: missing '{k}'"))
    };
    let (crumbs_name, body_name) = (text("mesh")?, text("body")?);
    let (show, bone) = (text("show")?, text("bone")?);
    let per = spec["verts"]
        .as_u64()
        .ok_or("seat crumbs: missing 'verts'")? as usize;
    if per == 0 {
        return Err("seat crumbs: 'verts' must be at least 1".into());
    }
    let t = spec["t"].as_f64().ok_or("seat crumbs: missing 't'")?;
    let weights: Vec<(String, f32)> = spec["weights"]
        .as_object()
        .ok_or("seat crumbs: missing 'weights'")?
        .iter()
        .map(|(k, v)| {
            v.as_f64()
                .map(|w| (k.clone(), w as f32))
                .ok_or_else(|| format!("seat crumbs: weights.{k} is not a number"))
        })
        .collect::<R<_>>()?;
    let rig = {
        let snapshot = Glb {
            json: g.json.clone(),
            bin: g.bin.clone(),
        };
        Rig::new(&snapshot)?
    };
    let clip = rig.clip(&text("clip")?)?;
    let pose = rig.pose(Some(clip), t);
    let (ci, bi) = (rig.mesh(&crumbs_name)?, rig.mesh(&body_name)?);
    let (crumb_targets, body_targets) = (
        rig.meshes[ci].target_names.clone(),
        rig.meshes[bi].target_names.clone(),
    );
    let one = |names: &[String], on: &str, v: f32| -> Vec<f32> {
        names
            .iter()
            .map(|n| if n == on { v } else { 0.0 })
            .collect()
    };
    // the crumbs at full size, rigidly on the bone, in the clip's pose
    let world = rig.eval(ci, &pose, &one(&crumb_targets, &show, 1.0), true);
    let m = rig
        .skin_matrix(&pose, &bone)
        .ok_or("seat crumbs: bone is not a joint")?;
    let to_mesh = m.inverse();
    if world.len() % per != 0 {
        return Err("seat crumbs: the crumbs are not whole blocks".into());
    }
    // her lap at a weight: the body at its slim / chubby targets
    let lap = |w: f32| -> Bvh {
        let mut ws = vec![0.0; body_targets.len()];
        for (k, n) in body_targets.iter().enumerate() {
            ws[k] = match n.as_str() {
                "slim" => (-w).max(0.0),
                "chubby" => w.max(0.0),
                _ => 0.0,
            };
        }
        let v = rig.eval(bi, &pose, &ws, true);
        Bvh::new(&v, &rig.meshes[bi].tris)
    };
    // the top of her surface straight above or below the lowest corner: (height to move, normal)
    let under = |bvh: &Bvh, block: &[Vec3]| -> (f32, Vec3) {
        let n = block.len() as f32;
        let low = Vec3::new(
            block.iter().map(|p| p.x).sum::<f32>() / n,
            block.iter().map(|p| p.y).fold(f32::MAX, f32::min),
            block.iter().map(|p| p.z).sum::<f32>() / n,
        );
        let hit = |o: Vec3, dir: Vec3| {
            bvh.ray(o, dir, f32::MAX).map(|(d, tri)| {
                let [a, b, c] = bvh.tri_pts(tri);
                (o + dir * d, tri_normal(a, b, c))
            })
        };
        let first = hit(low, Vec3::Y);
        let found = match first {
            Some((_, n)) if n.y >= 0.0 => first,
            _ => hit(low + Vec3::new(0.0, 1e-4, 0.0), Vec3::NEG_Y),
        };
        match found {
            Some((p, n)) => (p.y - low.y, n),
            None => (0.0, Vec3::Y),
        }
    };
    let blocks =
        |pts: &[Vec3]| -> Vec<Vec<Vec3>> { pts.chunks(per).map(<[Vec3]>::to_vec).collect() };
    let bvh = lap(0.0);
    let mut seated: Vec<Vec3> = Vec::new();
    for block in blocks(&world) {
        let normal = under(&bvh, &block).1;
        let up = if normal.y > 0.0 { normal } else { -normal };
        let tilt = Mat3::from_quat(rotation_between(Vec3::Y, up));
        let centre = block.iter().fold(Vec3::ZERO, |a, p| a + *p) / block.len() as f32;
        let tilted: Vec<Vec3> = block
            .iter()
            .map(|p| centre + tilt * (*p - centre))
            .collect();
        let drop = under(&bvh, &tilted).0;
        seated.extend(tilted.iter().map(|p| *p + Vec3::new(0.0, drop, 0.0)));
    }
    let moves: Vec<(String, Vec<f32>)> = weights
        .iter()
        .map(|(name, w)| {
            let bvh = lap(*w);
            (
                name.clone(),
                blocks(&seated).iter().map(|b| under(&bvh, b).0).collect(),
            )
        })
        .collect();
    // back into the crumbs mesh's own space: the show target holds the seated crumbs, the weight targets the move
    let to_local = Mat3::from_mat4(to_mesh);
    let local: Vec<Vec3> = seated
        .iter()
        .map(|p| to_mesh.transform_point3(*p))
        .collect();
    let mut at = 0;
    for (pos_acc, targets) in prims(g, &crumbs_name)? {
        let base = g.vec3s(pos_acc)?;
        let n = base.len();
        for (name, acc) in &targets {
            let delta: Vec<f64> = (0..n)
                .flat_map(|i| {
                    let v = at + i;
                    let d = if *name == show {
                        local[v] - base[i]
                    } else if let Some((_, mv)) = moves.iter().find(|(k, _)| k == name) {
                        to_local * Vec3::new(0.0, mv[v / per], 0.0)
                    } else {
                        Vec3::ZERO
                    };
                    [f64::from(d.x), f64::from(d.y), f64::from(d.z)]
                })
                .collect();
            g.write_f32(*acc, &delta)?;
        }
        at += n;
    }
    let mean_drop = seated
        .iter()
        .zip(&world)
        .map(|(a, b)| a.y - b.y)
        .sum::<f32>()
        / seated.len() as f32;
    Ok(format!(
        "CRUMBS seated at {t:.2} s: {} crumbs, moved {:.1} mm on average",
        seated.len() / per,
        mean_drop * 1000.0
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A tiny GLB builder: float32 accessors on one buffer.
    #[derive(Default)]
    struct B {
        bin: Vec<u8>,
        views: Vec<Value>,
        accessors: Vec<Value>,
    }

    impl B {
        fn add(&mut self, ty: &str, ct: u32, bytes: Vec<u8>, count: usize) -> usize {
            // glTF: each view starts 4-byte aligned
            self.bin.resize(self.bin.len().next_multiple_of(4), 0);
            self.views.push(
                json!({"buffer": 0, "byteOffset": self.bin.len(), "byteLength": bytes.len()}),
            );
            self.bin.extend(bytes);
            self.accessors.push(json!({"bufferView": self.views.len() - 1, "componentType": ct, "count": count, "type": ty}));
            self.accessors.len() - 1
        }

        fn f32s(&mut self, ty: &str, v: &[f32]) -> usize {
            let n = v.len()
                / match ty {
                    "VEC3" => 3,
                    "VEC4" => 4,
                    "MAT4" => 16,
                    _ => 1,
                };
            self.add(
                ty,
                5126,
                v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                n,
            )
        }
    }

    #[test]
    fn a_crumb_hovering_over_the_lap_is_dropped_onto_it_and_the_show_target_holds_the_result() {
        let mut b = B::default();
        // the lap: one big triangle facing up at y = 0
        let lap = b.f32s("VEC3", &[-5.0, 0.0, -5.0, -5.0, 0.0, 5.0, 5.0, 0.0, -5.0]);
        let lap_i = b.add(
            "SCALAR",
            5123,
            [0u16, 1, 2].iter().flat_map(|x| x.to_le_bytes()).collect(),
            3,
        );
        // one crumb: a 0.1 cube 0.5 up, collapsed to the bone at rest; the show target opens it
        let cube: Vec<f32> = (0..8)
            .flat_map(|k| {
                [
                    (k & 1) as f32 * 0.1 - 0.05,
                    0.5 + ((k >> 1) & 1) as f32 * 0.1,
                    ((k >> 2) & 1) as f32 * 0.1 - 0.05,
                ]
            })
            .collect();
        let base = b.f32s("VEC3", &[0.0; 24]);
        let (slim, chubby, show) = (
            b.f32s("VEC3", &[0.0; 24]),
            b.f32s("VEC3", &[0.0; 24]),
            b.f32s("VEC3", &cube),
        );
        let joints = b.add("VEC4", 5121, [1u8, 0, 0, 0].repeat(8), 8);
        let weights = b.f32s("VEC4", &[1.0, 0.0, 0.0, 0.0].repeat(8));
        let ibm = b.f32s(
            "MAT4",
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]
            .repeat(2),
        );
        let (t_in, t_out) = (b.f32s("SCALAR", &[0.0, 1.0]), b.f32s("VEC3", &[0.0; 6]));
        let mut g = Glb {
            json: json!({
                "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 2, 3]}],
                "nodes": [{"name": "root", "children": [1]}, {"name": "tip"}, {"name": "lap", "mesh": 0},
                          {"name": "crumbs", "mesh": 1, "skin": 0}],
                "skins": [{"joints": [0, 1], "inverseBindMatrices": ibm}],
                "meshes": [
                    {"name": "lap", "primitives": [{"attributes": {"POSITION": lap}, "indices": lap_i}]},
                    {"name": "crumbs", "extras": {"targetNames": ["slim", "chubby", "show"]}, "primitives": [{
                        "attributes": {"POSITION": base, "JOINTS_0": joints, "WEIGHTS_0": weights},
                        "targets": [{"POSITION": slim}, {"POSITION": chubby}, {"POSITION": show}]}]}],
                "animations": [{"name": "snack", "samplers": [{"input": t_in, "output": t_out, "interpolation": "LINEAR"}],
                                "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}]}],
                "accessors": b.accessors, "bufferViews": b.views, "buffers": [{"byteLength": b.bin.len()}]
            }),
            bin: b.bin,
        };
        let spec = json!({"mesh": "crumbs", "body": "lap", "bone": "tip", "clip": "snack", "t": 0.5, "show": "show", "verts": 8,
                          "weights": {"slim": -1.0, "chubby": 1.0}});
        let line = seat(&mut g, &spec).unwrap();
        assert!(line.contains("1 crumbs"), "{line}");
        let (d, _) = g.read(show).unwrap();
        // the cube rests on the lap: lowest corner at y = 0, x and z untouched
        let lowest = d.chunks(3).map(|p| p[1]).fold(f64::MAX, f64::min);
        assert!(lowest.abs() < 1e-6, "lowest corner {lowest}");
        assert!(
            (d[0] - f64::from(cube[0])).abs() < 1e-6 && (d[2] - f64::from(cube[2])).abs() < 1e-6
        );
        // it already lies on the surface: the weight targets move it nowhere
        let (s, _) = g.read(slim).unwrap();
        assert!(s.iter().all(|x| x.abs() < 1e-5));
    }
}
