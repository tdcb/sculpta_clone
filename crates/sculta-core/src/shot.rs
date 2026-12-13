//! A script's camera and punctual lights: glTF 2.0 camera nodes and `KHR_lights_punctual`.
//!
//! Sculta's scene is Z-up; the values here are in Sculta's scene coordinates and are converted
//! to the Y-up glTF space (or not) exactly like every other node when a GLB is written.

use crate::export::srgb_to_linear;
use crate::export_opts::patch_glb_json;
use serde::{Deserialize, Serialize};

/// Name of the Khronos extension that carries punctual lights in glTF 2.0.
pub const KHR_LIGHTS_PUNCTUAL: &str = "KHR_lights_punctual";

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn len(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn normalize(a: [f64; 3], what: &str) -> Result<[f64; 3], String> {
    let l = len(a);
    if !l.is_finite() || l < 1e-12 {
        return Err(format!("{what} must have a non-zero length"));
    }
    Ok([a[0] / l, a[1] / l, a[2] / l])
}

fn finite3(p: [f64; 3], what: &str) -> Result<(), String> {
    if p.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(format!("{what} must be three finite numbers"))
    }
}

/// Sculta Z-up to glTF Y-up: `(x, y, z) -> (x, z, -y)`.
fn to_gltf(p: [f64; 3], yup: bool) -> [f64; 3] {
    if yup {
        [p[0], p[2], -p[1]]
    } else {
        p
    }
}

/// Rotation (as a glTF quaternion `[x, y, z, w]`) of a right-handed basis given by its columns.
fn quaternion_from_basis(x: [f64; 3], y: [f64; 3], z: [f64; 3]) -> [f64; 4] {
    let (m00, m01, m02) = (x[0], y[0], z[0]);
    let (m10, m11, m12) = (x[1], y[1], z[1]);
    let (m20, m21, m22) = (x[2], y[2], z[2]);
    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
    };
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
}

/// A camera a script declared with `camera(...)`, in Sculta's Z-up scene coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraSpec {
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    /// Vertical field of view in degrees; `None` for an orthographic camera.
    pub fov_y_degrees: Option<f64>,
    /// Half of the orthographic view height; `None` for a perspective camera.
    pub ortho_height: Option<f64>,
    /// Image width in pixels, used only for the glTF `aspectRatio`.
    pub width: Option<usize>,
    /// Image height in pixels, used only for the glTF `aspectRatio`.
    pub height: Option<usize>,
}

impl CameraSpec {
    /// Check the frame before it reaches the scene.
    pub fn validate(&self) -> Result<(), String> {
        finite3(self.eye, "camera eye")?;
        finite3(self.target, "camera target")?;
        finite3(self.up, "camera up")?;
        let forward = sub(self.target, self.eye);
        normalize(forward, "camera eye->target")?;
        normalize(self.up, "camera up")?;
        let z = [-forward[0], -forward[1], -forward[2]];
        normalize(
            cross(self.up, z),
            "camera up (it must not be parallel to the view direction)",
        )?;
        match (self.fov_y_degrees, self.ortho_height) {
            (Some(fov), None) if fov.is_finite() && fov > 0.0 && fov < 180.0 => {}
            (None, Some(h)) if h.is_finite() && h > 0.0 => {}
            (Some(_), Some(_)) => {
                return Err("supply either fov or ortho_height for a camera, not both".into())
            }
            (None, None) => return Err("supply fov (degrees) or ortho_height for a camera".into()),
            _ => {
                return Err(
                    "camera fov must be in (0, 180) and ortho_height must be positive".into(),
                )
            }
        }
        match (self.width, self.height) {
            (None, None) => Ok(()),
            (Some(w), Some(h)) if w > 0 && h > 0 => Ok(()),
            _ => Err("camera width and height must be positive and given together".into()),
        }
    }

    fn basis(&self) -> Result<([f64; 3], [f64; 3], [f64; 3]), String> {
        let forward = normalize(sub(self.target, self.eye), "camera eye->target")?;
        let z = [-forward[0], -forward[1], -forward[2]];
        let x = normalize(cross(self.up, z), "camera up")?;
        let y = cross(z, x);
        Ok((x, y, z))
    }

    /// The glTF `cameras[i]` object.
    pub fn to_gltf(&self) -> Result<serde_json::Value, String> {
        self.validate()?;
        let distance = len(sub(self.target, self.eye)).max(1e-9);
        let znear = (distance * 1e-4).max(1e-6);
        let aspect = match (self.width, self.height) {
            (Some(w), Some(h)) => Some(w as f64 / h as f64),
            _ => None,
        };
        match (self.fov_y_degrees, self.ortho_height) {
            (Some(fov), None) => {
                let mut p = serde_json::json!({
                    "yfov": fov.to_radians(),
                    "znear": znear,
                });
                if let Some(a) = aspect {
                    p["aspectRatio"] = serde_json::json!(a);
                }
                Ok(serde_json::json!({ "type": "perspective", "perspective": p }))
            }
            (None, Some(h)) => {
                let ymag = h * 0.5;
                let xmag = aspect.map_or(ymag, |a| ymag * a);
                Ok(serde_json::json!({
                    "type": "orthographic",
                    "orthographic": {
                        "xmag": xmag,
                        "ymag": ymag,
                        "znear": znear,
                        "zfar": (distance * 10.0).max(znear * 10.0),
                    }
                }))
            }
            _ => Err("camera needs exactly one of fov or ortho_height".into()),
        }
    }

    /// The glTF node that instantiates this camera: eye position and orientation.
    pub fn to_gltf_node(
        &self,
        yup: bool,
        meters_per_unit: f64,
        camera_index: usize,
    ) -> Result<serde_json::Value, String> {
        let (x, y, z) = self.basis()?;
        let eye = to_gltf(self.eye, yup);
        let rotation = quaternion_from_basis(to_gltf(x, yup), to_gltf(y, yup), to_gltf(z, yup));
        Ok(serde_json::json!({
            "name": "sculta_camera",
            "camera": camera_index,
            "translation": [
                eye[0] * meters_per_unit,
                eye[1] * meters_per_unit,
                eye[2] * meters_per_unit,
            ],
            "rotation": rotation,
        }))
    }
}

/// The kind of punctual light, matching the three types `KHR_lights_punctual` defines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LightKind {
    /// Omnidirectional point light; intensity is in candela.
    Point,
    /// Sun-like light; intensity is in lux.
    Directional,
    /// Cone-shaped light; intensity is in candela.
    Spot,
}

/// A light a script declared with `light(...)`, in Sculta's Z-up scene coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LightSpec {
    pub kind: LightKind,
    /// Where a point or spot light sits.
    pub position: [f64; 3],
    /// The direction the light travels (from the light towards what it lights).
    pub direction: [f64; 3],
    /// Display sRGB color, converted to linear RGB like `mat()` colors.
    pub color: [f64; 3],
    pub intensity: f64,
    /// Cut-off distance for point and spot lights; `None` means no cut-off.
    pub range: Option<f64>,
    /// Spot cone angles in degrees.
    pub inner_cone_angle: Option<f64>,
    pub outer_cone_angle: Option<f64>,
}

impl LightSpec {
    /// Check the light before it reaches the scene.
    pub fn validate(&self) -> Result<(), String> {
        finite3(self.position, "light position")?;
        finite3(self.color, "light color")?;
        if !self.intensity.is_finite() || self.intensity < 0.0 {
            return Err("light intensity must be a finite number >= 0".into());
        }
        if matches!(self.kind, LightKind::Directional | LightKind::Spot) {
            finite3(self.direction, "light direction")?;
            normalize(self.direction, "light direction")?;
        }
        if let Some(range) = self.range {
            if !range.is_finite() || range <= 0.0 {
                return Err("light range must be positive".into());
            }
        }
        if self.kind == LightKind::Spot {
            let inner = self.inner_cone_angle.unwrap_or(0.0);
            let outer = self.outer_cone_angle.unwrap_or(45.0);
            if !(inner.is_finite() && outer.is_finite())
                || inner < 0.0
                || outer <= inner
                || outer > 90.0
            {
                return Err(
                    "spot cone angles must satisfy 0 <= inner < outer <= 90 degrees".into(),
                );
            }
        }
        Ok(())
    }

    fn basis(&self) -> Result<[f64; 3], String> {
        let direction = normalize(self.direction, "light direction")?;
        // A glTF light points down its local -Z, so local +Z is opposite the travel direction.
        let z = [-direction[0], -direction[1], -direction[2]];
        Ok(z)
    }

    fn rotation(&self, yup: bool) -> Result<[f64; 4], String> {
        let z = to_gltf(self.basis()?, yup);
        let helper = if z[1].abs() < 0.99 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let x = normalize(cross(helper, z), "light direction")?;
        let y = cross(z, x);
        Ok(quaternion_from_basis(x, y, z))
    }

    /// The `extensions.KHR_lights_punctual.lights[i]` object.
    pub fn to_gltf(&self) -> Result<serde_json::Value, String> {
        self.validate()?;
        let color = [
            srgb_to_linear(self.color[0].clamp(0.0, 1.0) as f32) as f64,
            srgb_to_linear(self.color[1].clamp(0.0, 1.0) as f32) as f64,
            srgb_to_linear(self.color[2].clamp(0.0, 1.0) as f32) as f64,
        ];
        let kind = match self.kind {
            LightKind::Point => "point",
            LightKind::Directional => "directional",
            LightKind::Spot => "spot",
        };
        let mut out = serde_json::json!({
            "type": kind,
            "color": color,
            "intensity": self.intensity,
        });
        if self.kind != LightKind::Directional {
            if let Some(range) = self.range {
                out["range"] = serde_json::json!(range);
            }
        }
        if self.kind == LightKind::Spot {
            out["spot"] = serde_json::json!({
                "innerConeAngle": self.inner_cone_angle.unwrap_or(0.0).to_radians(),
                "outerConeAngle": self.outer_cone_angle.unwrap_or(45.0).to_radians(),
            });
        }
        Ok(out)
    }

    /// The glTF node that attaches this light, with `light_index` in the extension.
    pub fn to_gltf_node(
        &self,
        yup: bool,
        meters_per_unit: f64,
        light_index: usize,
    ) -> Result<serde_json::Value, String> {
        let mut node = serde_json::json!({
            "name": if light_index == 0 {
                "sculta_light".to_string()
            } else {
                format!("sculta_light_{light_index}")
            },
            "extensions": { KHR_LIGHTS_PUNCTUAL: { "light": light_index } },
        });
        if self.kind != LightKind::Directional {
            let p = to_gltf(self.position, yup);
            node["translation"] = serde_json::json!([
                p[0] * meters_per_unit,
                p[1] * meters_per_unit,
                p[2] * meters_per_unit,
            ]);
        }
        if self.kind != LightKind::Point {
            node["rotation"] = serde_json::json!(self.rotation(yup)?);
        }
        Ok(node)
    }
}

/// Add a scene's camera and lights to an existing `.glb` JSON chunk.
///
/// The camera becomes a core glTF camera node, and each light becomes a node carrying
/// `KHR_lights_punctual`. A shot with no camera and no lights leaves the bytes untouched.
pub(crate) fn add_shot_to_glb(
    glb: &[u8],
    camera: Option<&CameraSpec>,
    lights: &[LightSpec],
    yup: bool,
    meters_per_unit: f64,
) -> Result<Vec<u8>, String> {
    if camera.is_none() && lights.is_empty() {
        return Ok(glb.to_vec());
    }
    let camera_json = camera.map(CameraSpec::to_gltf).transpose()?;
    let camera_node = camera
        .map(|c| c.to_gltf_node(yup, meters_per_unit, 0))
        .transpose()?;
    let mut light_json = Vec::with_capacity(lights.len());
    let mut light_nodes = Vec::with_capacity(lights.len());
    for (i, light) in lights.iter().enumerate() {
        light_json.push(light.to_gltf()?);
        light_nodes.push(light.to_gltf_node(yup, meters_per_unit, i)?);
    }
    patch_glb_json(glb, |root| {
        let mut added = 0usize;
        if let Some(node) = camera_node {
            if root["cameras"].as_array().is_none() {
                root["cameras"] = serde_json::json!([]);
            }
            let index = root["cameras"].as_array().map_or(0, Vec::len);
            if let (Some(list), Some(cam)) = (root["cameras"].as_array_mut(), camera_json) {
                list.push(cam);
            }
            let mut node = node;
            node["camera"] = serde_json::json!(index);
            if let Some(list) = root["nodes"].as_array_mut() {
                list.push(node);
                added += 1;
            }
        }
        if !light_json.is_empty() {
            if root["extensionsUsed"].as_array().is_none() {
                root["extensionsUsed"] = serde_json::json!([]);
            }
            if let Some(list) = root["extensionsUsed"].as_array_mut() {
                if !list.iter().any(|v| v.as_str() == Some(KHR_LIGHTS_PUNCTUAL)) {
                    list.push(serde_json::json!(KHR_LIGHTS_PUNCTUAL));
                }
            }
            let base = root["extensions"][KHR_LIGHTS_PUNCTUAL]["lights"]
                .as_array()
                .map_or(0, Vec::len);
            if root["extensions"][KHR_LIGHTS_PUNCTUAL]["lights"]
                .as_array()
                .is_none()
            {
                root["extensions"][KHR_LIGHTS_PUNCTUAL]["lights"] = serde_json::json!([]);
            }
            if let Some(list) = root["extensions"][KHR_LIGHTS_PUNCTUAL]["lights"].as_array_mut() {
                list.extend(light_json);
            }
            for (i, node) in light_nodes.iter().enumerate() {
                let mut node = node.clone();
                node["extensions"][KHR_LIGHTS_PUNCTUAL]["light"] = serde_json::json!(base + i);
                if let Some(list) = root["nodes"].as_array_mut() {
                    list.push(node);
                    added += 1;
                }
            }
        }
        let node_count = root["nodes"].as_array().map_or(0, Vec::len);
        let first_new = node_count.saturating_sub(added);
        let scene_index = root["scene"].as_u64().unwrap_or(0) as usize;
        if root["scenes"].as_array().is_none() {
            root["scenes"] = serde_json::json!([{ "nodes": [] }]);
        }
        if let Some(scene) = root["scenes"].get_mut(scene_index) {
            if scene["nodes"].as_array().is_none() {
                scene["nodes"] = serde_json::json!([]);
            }
            if let Some(list) = scene["nodes"].as_array_mut() {
                for i in first_new..node_count {
                    list.push(serde_json::json!(i));
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> CameraSpec {
        CameraSpec {
            eye: [4.0, -5.0, 3.0],
            target: [1.0, 0.0, 0.3],
            up: [0.0, 0.0, 1.0],
            fov_y_degrees: Some(35.0),
            ortho_height: None,
            width: Some(800),
            height: Some(600),
        }
    }

    fn point_light() -> LightSpec {
        LightSpec {
            kind: LightKind::Point,
            position: [3.0, 2.0, 4.0],
            direction: [0.0, 0.0, -1.0],
            color: [1.0, 1.0, 1.0],
            intensity: 40.0,
            range: Some(10.0),
            inner_cone_angle: None,
            outer_cone_angle: None,
        }
    }

    #[test]
    fn camera_maps_its_frame_to_a_gltf_camera() {
        let gltf = camera().to_gltf().unwrap();
        assert_eq!(gltf["type"], "perspective");
        let fov = gltf["perspective"]["yfov"].as_f64().unwrap();
        assert!((fov - 35f64.to_radians()).abs() < 1e-12);
        assert!(
            (gltf["perspective"]["aspectRatio"].as_f64().unwrap() - 800.0 / 600.0).abs() < 1e-12
        );
        assert!(gltf["perspective"]["znear"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn camera_node_converts_z_up_to_y_up() {
        let node = camera().to_gltf_node(true, 1.0, 2).unwrap();
        assert_eq!(node["camera"], 2);
        // (4, -5, 3) becomes (4, 3, 5) in glTF's Y-up space.
        assert_eq!(node["translation"], serde_json::json!([4.0, 3.0, 5.0]));
        let q = node["rotation"].as_array().unwrap();
        let norm: f64 = q.iter().map(|v| v.as_f64().unwrap().powi(2)).sum();
        assert!((norm - 1.0).abs() < 1e-12);
    }

    #[test]
    fn orthographic_camera_uses_half_height_magnifications() {
        let mut c = camera();
        c.fov_y_degrees = None;
        c.ortho_height = Some(6.0);
        let gltf = c.to_gltf().unwrap();
        assert_eq!(gltf["type"], "orthographic");
        assert!((gltf["orthographic"]["ymag"].as_f64().unwrap() - 3.0).abs() < 1e-12);
        assert!((gltf["orthographic"]["xmag"].as_f64().unwrap() - 4.0).abs() < 1e-12);
        assert!(
            gltf["orthographic"]["zfar"].as_f64().unwrap()
                > gltf["orthographic"]["znear"].as_f64().unwrap()
        );
    }

    #[test]
    fn a_spot_light_carries_cone_angles_in_radians() {
        let mut l = point_light();
        l.kind = LightKind::Spot;
        l.direction = [0.0, 0.0, -1.0];
        l.inner_cone_angle = Some(20.0);
        l.outer_cone_angle = Some(45.0);
        let gltf = l.to_gltf().unwrap();
        assert_eq!(gltf["type"], "spot");
        assert!(
            (gltf["spot"]["innerConeAngle"].as_f64().unwrap() - 20f64.to_radians()).abs() < 1e-12
        );
        assert!(
            (gltf["spot"]["outerConeAngle"].as_f64().unwrap() - 45f64.to_radians()).abs() < 1e-12
        );
    }

    #[test]
    fn a_directional_light_has_no_position_or_range() {
        let mut l = point_light();
        l.kind = LightKind::Directional;
        let node = l.to_gltf_node(true, 1.0, 0).unwrap();
        assert!(node.get("translation").is_none());
        assert!(node.get("rotation").is_some());
        assert_eq!(node["extensions"][KHR_LIGHTS_PUNCTUAL]["light"], 0);
        assert!(l.to_gltf().unwrap().get("range").is_none());
    }

    #[test]
    fn bad_frames_and_lights_are_rejected() {
        let mut c = camera();
        c.target = c.eye;
        assert!(c.validate().unwrap_err().contains("eye->target"));
        let mut c = camera();
        c.up = [0.0, 0.0, 0.0];
        assert!(c.validate().is_err());
        let mut c = camera();
        c.ortho_height = Some(2.0);
        assert!(c.validate().unwrap_err().contains("not both"));
        let mut c = camera();
        c.fov_y_degrees = None;
        assert!(c.validate().is_err());
        let mut l = point_light();
        l.intensity = -1.0;
        assert!(l.validate().is_err());
        let mut l = point_light();
        l.kind = LightKind::Spot;
        l.inner_cone_angle = Some(60.0);
        l.outer_cone_angle = Some(45.0);
        assert!(l.validate().unwrap_err().contains("cone"));
    }
}
