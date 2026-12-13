//! The armature: bones from the base document (heads in design units or exact model units, an optional right / up frame),
//! their rest matrices in Blender's armature space (`clips/rig.rs` reads those) and the glTF layout the Blender exporter
//! makes of them: joints depth first with children by name, nodes children first, local matrices from the armature-space
//! rest, inverse-bind matrices of the Y-up world matrices.
use super::weights::Frame;
use super::{nums, R};
use glam::{DMat3, DMat4, DQuat, DVec3};
use serde_json::Value;

pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    /// Rest matrix in armature space (Blender: bone Y along the bone, columns right, up, front; model units).
    pub rest: DMat4,
}

pub struct Skeleton {
    pub bones: Vec<Bone>,
    /// glTF joint order: bone indices, depth first, siblings by name.
    pub joints: Vec<usize>,
    /// glTF node order of the bones: children before parents, siblings by name.
    pub nodes: Vec<usize>,
}

fn opt3(v: &Value) -> R<[Option<f64>; 3]> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or("skeleton: want 3 numbers")?;
    Ok([0, 1, 2].map(|i| a[i].as_f64()))
}

fn dvec(v: &Value, what: &str) -> R<DVec3> {
    let a =
        nums(&serde_json::json!({ "v": v }), "v").map_err(|_| format!("skeleton: bad {what}"))?;
    (a.len() == 3)
        .then(|| DVec3::new(a[0], a[1], a[2]))
        .ok_or_else(|| format!("skeleton: bad {what}"))
}

impl Skeleton {
    /// `doc` is the `skeleton` section of a base document; `frame` maps its design units to model units.
    pub fn from_json(doc: &Value, frame: &Frame) -> R<Skeleton> {
        let list = doc["bones"].as_array().ok_or("skeleton.bones")?;
        let names: Vec<&str> = list
            .iter()
            .map(|b| b["name"].as_str().unwrap_or(""))
            .collect();
        let mut bones = vec![];
        for b in list {
            let name = b["name"].as_str().ok_or("bone without name")?;
            let parent = match b["parent"].as_str() {
                Some(p) => Some(
                    names
                        .iter()
                        .position(|n| *n == p)
                        .ok_or_else(|| format!("bone {name}: no parent {p}"))?,
                ),
                None => None,
            };
            let mut head = match b.get("design") {
                Some(d) => frame.to_model(dvec(d, "design")?),
                None => DVec3::ZERO,
            };
            if let Some(m) = b.get("model") {
                let m = opt3(m)?;
                let h = [head.x, head.y, head.z];
                let h = [0, 1, 2].map(|i| m[i].unwrap_or(h[i]));
                head = DVec3::new(h[0], h[1], h[2]);
            }
            if let Some(a) = b.get("add") {
                head += dvec(a, "add")?;
            }
            let rot = match b.get("axes") {
                Some(ax) => {
                    let (right, up) = (dvec(&ax["right"], "right")?, dvec(&ax["up"], "up")?);
                    DMat3::from_cols(right, up, right.cross(up))
                }
                // roll 0, tail straight up: Y along +Z
                None => DMat3::from_cols(DVec3::X, DVec3::Z, -DVec3::Y),
            };
            let mut rest = DMat4::from_mat3(rot);
            rest.w_axis = head.extend(1.0);
            bones.push(Bone {
                name: name.to_string(),
                parent,
                rest,
            });
        }
        // children by parent (the last slot holds the roots), siblings by name
        let mut kids: Vec<Vec<usize>> = vec![vec![]; bones.len() + 1];
        for (i, b) in bones.iter().enumerate() {
            kids[b.parent.unwrap_or(bones.len())].push(i);
        }
        for k in &mut kids {
            k.sort_by(|&a, &b| bones[a].name.cmp(&bones[b].name));
        }
        // iterative depth first: a deep parent chain must not overflow the stack
        let (mut joints, mut nodes) = (vec![], vec![]);
        let mut stack: Vec<(usize, usize)> = vec![];
        let mut next_root = 0;
        while next_root < kids[bones.len()].len() || !stack.is_empty() {
            if stack.is_empty() {
                let r = kids[bones.len()][next_root];
                next_root += 1;
                joints.push(r);
                stack.push((r, 0));
            }
            let Some(&(i, k)) = stack.last() else { break };
            if let Some(&c) = kids[i].get(k) {
                if let Some(top) = stack.last_mut() {
                    top.1 += 1;
                }
                joints.push(c);
                stack.push((c, 0));
            } else {
                nodes.push(i);
                stack.pop();
            }
        }
        // a bone in a parent cycle (or its own parent) is reachable from no root
        if joints.len() != bones.len() {
            return Err("skeleton: a bone's parent chain loops".into());
        }
        Ok(Skeleton {
            bones,
            joints,
            nodes,
        })
    }

    pub fn index(&self, name: &str) -> Option<usize> {
        self.bones.iter().position(|b| b.name == name)
    }

    /// Blender (x, y, z) to glTF (x, z, -y).
    fn y_up() -> DMat4 {
        DMat4::from_mat3(DMat3::from_cols(DVec3::X, -DVec3::Z, DVec3::Y))
    }

    /// The bone's world matrix in glTF space.
    pub fn world_gl(&self, i: usize) -> DMat4 {
        Self::y_up() * self.bones[i].rest
    }

    /// The bone's local matrix as its glTF node holds it.
    pub fn local_gl(&self, i: usize) -> DMat4 {
        match self.bones[i].parent {
            Some(p) => self.world_gl(p).inverse() * self.world_gl(i),
            None => self.world_gl(i),
        }
    }

    /// Translation, rotation (unit quaternion, w >= 0) and scale of `local_gl`.
    pub fn trs(&self, i: usize) -> (DVec3, DQuat, DVec3) {
        let (s, mut r, t) = self.local_gl(i).to_scale_rotation_translation();
        if r.w < 0.0 {
            r = -r;
        }
        (t, r, s)
    }

    pub fn inverse_bind(&self, i: usize) -> DMat4 {
        self.world_gl(i).inverse()
    }

    /// The `rig.json` form of the bones (rows of the armature-space matrix, parents by name), as `clips/rig.rs` reads it.
    pub fn rig_json(&self) -> Value {
        let rows = |m: &DMat4| -> Vec<Vec<f64>> {
            (0..4)
                .map(|r| (0..4).map(|c| m.col(c)[r]).collect())
                .collect()
        };
        Value::Array(
            self.bones
                .iter()
                .map(|b| {
                    serde_json::json!({
                        "name": b.name,
                        "parent": b.parent.map(|p| self.bones[p].name.clone()),
                        "matrix_local": rows(&b.rest),
                    })
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn frame() -> Frame {
        Frame {
            scale: 2.0,
            offset: DVec3::new(0.0, 1.0, 0.0),
            lift: 0.0,
        }
    }

    #[test]
    fn a_bone_straight_up_has_no_rotation_in_gltf_and_children_sort_by_name() {
        let doc = json!({"bones": [
            {"name": "root", "parent": null, "model": [0, 0, 0]},
            {"name": "zed", "parent": "root", "design": [0, 0, 1]},
            {"name": "alpha", "parent": "root", "model": [1, 2, 3]},
            {"name": "leaf", "parent": "zed", "design": [0, 0, 1], "add": [0, 0, 0.5]}]});
        let s = Skeleton::from_json(&doc, &frame()).unwrap();
        let names = |v: &[usize]| {
            v.iter()
                .map(|&i| s.bones[i].name.as_str())
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&s.joints), ["root", "alpha", "zed", "leaf"]);
        assert_eq!(names(&s.nodes), ["alpha", "leaf", "zed", "root"]);
        let (t, r, _) = s.trs(1); // zed: model (0, 1, 2); the root's axes are glTF's
        assert!(r.abs_diff_eq(DQuat::IDENTITY, 1e-12), "{r:?}");
        assert!(t.abs_diff_eq(DVec3::new(0.0, 2.0, -1.0), 1e-12), "{t:?}");
        let ibm = s.inverse_bind(3) * s.world_gl(3);
        assert!(ibm.abs_diff_eq(DMat4::IDENTITY, 1e-12));
    }

    #[test]
    fn a_parent_cycle_is_an_error_and_a_deep_chain_is_not_a_stack_overflow() {
        let own = json!({"bones": [{"name": "a", "parent": "a"}]});
        assert!(Skeleton::from_json(&own, &frame()).is_err());
        let mut bones = vec![json!({"name": "b0"})];
        bones.extend(
            (1..100_000).map(|i| json!({"name": format!("b{i}"), "parent": format!("b{}", i - 1)})),
        );
        let s = Skeleton::from_json(&json!({ "bones": bones }), &frame()).unwrap();
        assert_eq!(s.joints.len(), 100_000);
    }
}
