//! Deterministic rigid-body and camera keyframe animation built on top of Sculta's
//! software preview rasterizer (zero external dependencies).
//!
//! Node transforms are **rest-relative** around each node's world pivot `P_i`:
//! - Root: `M_i(f) = T(P_i) * L_i(f) * T(-P_i)`
//! - Child: `M_i(f) = M_parent(f) * T(P_i) * L_i(f) * T(-P_i)`
//!
//! Leaving a track absent or at identity preserves the exact placement authored in `.sculta`.
//! Referencing an unanimated scene part as `parent` is valid and behaves identically to an
//! identity transform track on that part.

use sculta_core::export_opts::{effective_pivot, effective_smoothing};
use sculta_core::instancing::{mat3_to_quat, quat_to_mat3, Trs};
use sculta_core::math::{Aabb, Vec3};
use sculta_core::mesh::PolyMesh;
use sculta_core::render::{
    render_parts_camera_rgb_with_options, Camera, CameraRenderOptions, LightRig, MAX_CAMERA_DIM,
    MAX_RENDER_PIXELS,
};
use sculta_core::Scene;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Upper bound on frames in a single animation manifest to prevent accidental OOM.
pub const MAX_ANIMATION_FRAMES: u32 = 100_000;

const DEFAULT_KEY_DIR: [f64; 3] = [0.45, -0.62, 0.65];
const DEFAULT_FILL_DIR: [f64; 3] = [-0.60, -0.50, 0.30];
const DEFAULT_BG_TOP: [u8; 3] = [246, 248, 252];
const DEFAULT_BG_BOTTOM: [u8; 3] = [234, 237, 244];
const DEFAULT_UP: [f64; 3] = [0.0, 0.0, 1.0];
const MIN_SCALE_COMPONENT: f64 = 1e-9;
const MIN_NORMALIZED_DET: f64 = 1e-6;

fn default_ssaa() -> usize {
    1
}
fn default_key_dir() -> [f64; 3] {
    DEFAULT_KEY_DIR
}
fn default_fill_dir() -> [f64; 3] {
    DEFAULT_FILL_DIR
}
fn default_bg_top() -> [u8; 3] {
    DEFAULT_BG_TOP
}
fn default_bg_bottom() -> [u8; 3] {
    DEFAULT_BG_BOTTOM
}
fn default_up() -> [f64; 3] {
    DEFAULT_UP
}
fn default_azimuth_end_deg() -> f64 {
    360.0
}
fn default_elevation_deg() -> f64 {
    25.0
}

/// Top-level JSON manifest consumed by `sculta-animate`.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AnimationSpec {
    pub fps: f64,
    pub frames: u32,
    pub width: usize,
    pub height: usize,
    #[serde(default = "default_ssaa")]
    pub ssaa: usize,
    #[serde(default)]
    pub lighting: LightingSpec,
    #[serde(default)]
    pub background: BackgroundSpec,
    /// Optional explicit eye-space `[near, far]` clipping and depth normalization window.
    /// Geometry outside `[near, far]` is clipped against both planes.
    #[serde(default)]
    pub depth_range: Option<[f64; 2]>,
    pub camera: CameraSpec,
    #[serde(default)]
    pub tracks: BTreeMap<String, NodeTrack>,
}

/// Lighting mode for animated rendering (defaults to fixed Z-up world space).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LightMode {
    #[default]
    World,
    Camera,
}

/// Directional key + fill lighting settings; world vectors point toward the light source.
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LightingSpec {
    #[serde(default)]
    pub mode: LightMode,
    #[serde(default = "default_key_dir")]
    pub key_dir: [f64; 3],
    #[serde(default = "default_fill_dir")]
    pub fill_dir: [f64; 3],
}

impl Default for LightingSpec {
    fn default() -> Self {
        Self {
            mode: LightMode::World,
            key_dir: DEFAULT_KEY_DIR,
            fill_dir: DEFAULT_FILL_DIR,
        }
    }
}

/// Vertical studio gradient background colors (`[r, g, b]` in `0..=255`).
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BackgroundSpec {
    #[serde(default = "default_bg_top")]
    pub top: [u8; 3],
    #[serde(default = "default_bg_bottom")]
    pub bottom: [u8; 3],
}

impl Default for BackgroundSpec {
    fn default() -> Self {
        Self {
            top: DEFAULT_BG_TOP,
            bottom: DEFAULT_BG_BOTTOM,
        }
    }
}

/// Projection model shared across all frames of a clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionMode {
    #[default]
    Perspective,
    Orthographic,
}

/// Interpolation curve across camera `keyframes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraPath {
    #[default]
    Linear,
    CatmullRom,
}

/// Segment easing attached to the outgoing keyframe of an interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Easing {
    #[default]
    Linear,
    #[serde(alias = "step")]
    Hold,
    /// C1-continuous monotone cubic Hermite (Fritsch-Carlson PCHIP): maintains velocity through
    /// interior keys with zero overshoot. With `camera.path = "catmull_rom"`, preserves continuous
    /// parameterization through interior waypoints instead of braking to zero velocity.
    #[serde(alias = "auto")]
    Smooth,
    EaseIn,
    EaseOut,
    EaseInOut,
}

impl Easing {
    #[inline]
    pub fn apply(self, t: f64) -> f64 {
        let u = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => u,
            Self::Hold => 0.0,
            Self::Smooth => u * u * (3.0 - 2.0 * u),
            Self::EaseIn => u * u * u,
            Self::EaseOut => {
                let inv = 1.0 - u;
                1.0 - inv * inv * inv
            }
            Self::EaseInOut => {
                if u < 0.5 {
                    4.0 * u * u * u
                } else {
                    let f = -2.0 * u + 2.0;
                    1.0 - f * f * f * 0.5
                }
            }
        }
    }
}

/// Camera specification: supply either `keyframes` or the `orbit` turntable shorthand.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CameraSpec {
    #[serde(default)]
    pub projection: ProjectionMode,
    #[serde(default)]
    pub path: Option<CameraPath>,
    #[serde(default)]
    pub keyframes: Option<Vec<CameraKeyframe>>,
    #[serde(default)]
    pub orbit: Option<OrbitCameraSpec>,
}

/// One explicit camera pose keyframe in right-handed Z-up scene coordinates.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CameraKeyframe {
    pub frame: f64,
    pub eye: [f64; 3],
    pub target: [f64; 3],
    #[serde(default = "default_up")]
    pub up: [f64; 3],
    #[serde(default)]
    pub fov_y_degrees: Option<f64>,
    #[serde(default)]
    pub ortho_height: Option<f64>,
    #[serde(default)]
    pub ease: Easing,
}

/// Shorthand orbit camera revolving around `center` in right-handed Z-up coordinates.
///
/// Azimuth `0°` sits on the `-Y` side looking toward `+Y` (so `+X` is to the right),
/// advancing counter-clockwise toward `+X` as azimuth increases.
///
/// `loop_seamless` only changes the sampling denominator (`frames` instead of `frames - 1`);
/// a true seamless loop also requires matching periodic endpoints (e.g. `azimuth_end - azimuth_start = 360`,
/// equal start/end center/radius/elevation, and `ease = "linear"`).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OrbitCameraSpec {
    pub center: [f64; 3],
    #[serde(default)]
    pub center_end: Option<[f64; 3]>,
    pub radius: f64,
    #[serde(default)]
    pub radius_end: Option<f64>,
    #[serde(default)]
    pub azimuth_start_deg: f64,
    #[serde(default = "default_azimuth_end_deg")]
    pub azimuth_end_deg: f64,
    #[serde(default = "default_elevation_deg")]
    pub elevation_deg: f64,
    #[serde(default)]
    pub elevation_end_deg: Option<f64>,
    /// Divide frame progress by `frames` instead of `frames - 1` so `0..360°` loops without duplicate endpoints.
    #[serde(default)]
    pub loop_seamless: bool,
    #[serde(default)]
    pub ease: Easing,
    #[serde(default = "default_up")]
    pub up: [f64; 3],
    #[serde(default)]
    pub fov_y_degrees: Option<f64>,
    #[serde(default)]
    pub ortho_height: Option<f64>,
}

/// How consecutive rotation keyframes are interpolated for a rigid node track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RotationMode {
    /// Shortest-arc quaternion spherical linear interpolation.
    #[default]
    Slerp,
    /// Component-wise Euler XYZ degree interpolation (allows multi-turn spins such as 0 -> 720).
    Euler,
}

/// Per-part or virtual empty rigid-body hierarchy track.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NodeTrack {
    #[serde(default)]
    pub parent: Option<String>,
    /// Marks a virtual transform-only pivot node that has no matching mesh part in the scene.
    #[serde(default)]
    pub empty: bool,
    /// Explicit rest-pose pivot in world/model units; overrides `| pivot(...)` and `--pivot`.
    #[serde(default)]
    pub pivot: Option<[f64; 3]>,
    #[serde(default)]
    pub rotation_mode: RotationMode,
    #[serde(default)]
    pub keyframes: Vec<NodeKeyframe>,
}

/// Sparse per-channel rigid-body delta keyframe; omitted channels interpolate between the
/// nearest keyframes that actually specify them. Quaternions use `[x, y, z, w]` component order.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NodeKeyframe {
    pub frame: f64,
    #[serde(default)]
    pub translate: Option<[f64; 3]>,
    #[serde(default)]
    pub rotate_deg: Option<[f64; 3]>,
    /// Quaternion rotation delta in `[x, y, z, w]` order (normalized automatically).
    #[serde(default)]
    pub rotate_quat: Option<[f64; 4]>,
    #[serde(default)]
    pub scale: Option<[f64; 3]>,
    #[serde(default)]
    pub visible: Option<bool>,
    #[serde(default)]
    pub ease: Easing,
}

#[derive(Debug, Clone, Copy)]
struct Affine3 {
    linear: [[f64; 3]; 3],
    translation: Vec3,
}

impl Affine3 {
    const IDENTITY: Self = Self {
        linear: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation: Vec3::ZERO,
    };

    fn is_identity(&self) -> bool {
        let l = &self.linear;
        (l[0][0] - 1.0).abs() <= 1e-12
            && (l[1][1] - 1.0).abs() <= 1e-12
            && (l[2][2] - 1.0).abs() <= 1e-12
            && l[0][1].abs() <= 1e-12
            && l[0][2].abs() <= 1e-12
            && l[1][0].abs() <= 1e-12
            && l[1][2].abs() <= 1e-12
            && l[2][0].abs() <= 1e-12
            && l[2][1].abs() <= 1e-12
            && self.translation.len_sq() <= 1e-24
    }

    fn is_finite(&self) -> bool {
        self.translation.is_finite()
            && self.linear.iter().all(|row| row.iter().all(|v| v.is_finite()))
    }

    fn from_trs(trs: &Trs) -> Result<Self, String> {
        let q = normalize_quat(trs.rotation, "scene instance rotation")?;
        let rot = quat_to_mat3(q);
        let s = Vec3::from_array(trs.scale);
        let t = Vec3::from_array(trs.translation);
        if !s.is_finite() || !t.is_finite() {
            return Err("scene instance transform contains non-finite values".into());
        }
        let linear = [
            [rot[0][0] * s.x, rot[0][1] * s.y, rot[0][2] * s.z],
            [rot[1][0] * s.x, rot[1][1] * s.y, rot[1][2] * s.z],
            [rot[2][0] * s.x, rot[2][1] * s.y, rot[2][2] * s.z],
        ];
        Ok(Self { linear, translation: t })
    }

    fn around_pivot(pivot: Vec3, translate: Vec3, rot: [[f64; 3]; 3], scale: Vec3) -> Self {
        let linear = [
            [rot[0][0] * scale.x, rot[0][1] * scale.y, rot[0][2] * scale.z],
            [rot[1][0] * scale.x, rot[1][1] * scale.y, rot[1][2] * scale.z],
            [rot[2][0] * scale.x, rot[2][1] * scale.y, rot[2][2] * scale.z],
        ];
        // T(pivot + translate) * linear * T(-pivot)
        let translation = pivot + translate - pivot.mul_mat3(&linear);
        Self { linear, translation }
    }

    fn mul(&self, rhs: &Self) -> Self {
        let a = &self.linear;
        let b = &rhs.linear;
        let mut linear = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                linear[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            }
        }
        let translation = rhs.translation.mul_mat3(a) + self.translation;
        Self { linear, translation }
    }

    #[inline]
    fn det(&self) -> f64 {
        let m = &self.linear;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    #[inline]
    fn apply_point(&self, p: Vec3) -> Vec3 {
        p.mul_mat3(&self.linear) + self.translation
    }

    fn validate(&self, track_name: &str, frame: f64) -> Result<(), String> {
        if !self.is_finite() {
            return Err(format!(
                "track '{track_name}' frame {frame}: composed world transform is non-finite"
            ));
        }
        let col_len = |j: usize| {
            let v = [self.linear[0][j], self.linear[1][j], self.linear[2][j]];
            let s = v[0].abs().max(v[1].abs()).max(v[2].abs());
            if !s.is_finite() || s <= 0.0 {
                return 0.0;
            }
            let a = v[0] / s;
            let b = v[1] / s;
            let c = v[2] / s;
            s * (a * a + b * b + c * c).sqrt()
        };
        let c0 = col_len(0);
        let c1 = col_len(1);
        let c2 = col_len(2);
        if !c0.is_finite()
            || !c1.is_finite()
            || !c2.is_finite()
            || c0 <= MIN_SCALE_COMPONENT
            || c1 <= MIN_SCALE_COMPONENT
            || c2 <= MIN_SCALE_COMPONENT
        {
            return Err(format!(
                "track '{track_name}' frame {frame}: degenerate or non-finite basis column length"
            ));
        }
        // Scale-invariant conditioning check: det(normalized columns) == |sin(basis angles)| in [0, 1].
        let n = [
            [self.linear[0][0] / c0, self.linear[0][1] / c1, self.linear[0][2] / c2],
            [self.linear[1][0] / c0, self.linear[1][1] / c1, self.linear[1][2] / c2],
            [self.linear[2][0] / c0, self.linear[2][1] / c1, self.linear[2][2] / c2],
        ];
        let norm_det = n[0][0] * (n[1][1] * n[2][2] - n[1][2] * n[2][1])
            - n[0][1] * (n[1][0] * n[2][2] - n[1][2] * n[2][0])
            + n[0][2] * (n[1][0] * n[2][1] - n[1][1] * n[2][0]);
        if !norm_det.is_finite() || norm_det.abs() <= MIN_NORMALIZED_DET {
            return Err(format!(
                "track '{track_name}' frame {frame}: singular or near-degenerate transform (normalized det={norm_det:e})"
            ));
        }
        Ok(())
    }

    fn validate_aabb(&self, bb: Aabb, label: &str, frame: f64) -> Result<(), String> {
        if !bb.is_valid() {
            return Ok(());
        }
        if !bb.min.is_finite() || !bb.max.is_finite() {
            return Err(format!("part '{label}' contains non-finite coordinates"));
        }
        for x in [bb.min.x, bb.max.x] {
            for y in [bb.min.y, bb.max.y] {
                for z in [bb.min.z, bb.max.z] {
                    if !self.apply_point(Vec3::new(x, y, z)).is_finite() {
                        return Err(format!(
                            "part '{label}' frame {frame}: transformed coordinates overflow finite range"
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Produce a baked world-space polyhedral pose for rasterization, clearing rest-pose
    /// analytic surface references, decal anchors, and pivot metadata that general affine
    /// transforms invalidate.
    fn transform_mesh(&self, mesh: &PolyMesh) -> PolyMesh {
        let mut out = mesh.clone();
        if !self.is_identity() {
            for v in &mut out.verts {
                *v = self.apply_point(*v);
            }
            if self.det() < 0.0 {
                out.flip_winding();
            }
            out.clear_surfaces();
            out.render_meta = None;
            out.pivot = None;
        }
        out
    }

    /// Conservatively intersect the transformed AABB with the camera frustum and accumulate
    /// signed depth bounds so offscreen parts do not pollute depth ranges and camera-plane-
    /// crossing parts keep a safe near plane.
    fn extend_frustum_depth_bounds(
        &self,
        bb: Aabb,
        frustum: &CameraFrustum,
        acc: &mut DepthBoundsAcc,
    ) {
        if !bb.is_valid() {
            return;
        }
        let mut corners = [[0.0f64; 3]; 8];
        let mut idx = 0usize;
        let mut min_d = f64::INFINITY;
        let mut max_d = f64::NEG_INFINITY;
        for x in [bb.min.x, bb.max.x] {
            for y in [bb.min.y, bb.max.y] {
                for z in [bb.min.z, bb.max.z] {
                    let rel = self.apply_point(Vec3::new(x, y, z)) - frustum.eye;
                    let u = rel.dot(frustum.right);
                    let v = rel.dot(frustum.up);
                    let d = rel.dot(frustum.fwd);
                    corners[idx] = [u, v, d];
                    idx += 1;
                    min_d = min_d.min(d);
                    max_d = max_d.max(d);
                }
            }
        }
        if !max_d.is_finite() || max_d <= 0.0 {
            return;
        }
        match frustum.bounds {
            FrustumBounds::Ortho { half_w, half_h } => {
                if corners.iter().all(|c| c[0] < -half_w)
                    || corners.iter().all(|c| c[0] > half_w)
                    || corners.iter().all(|c| c[1] < -half_h)
                    || corners.iter().all(|c| c[1] > half_h)
                {
                    return;
                }
            }
            FrustumBounds::Perspective { tan_x, tan_y } => {
                // Five convex half-space tests: an AABB is outside the frustum if all 8 corners
                // lie strictly on the outside of any single frustum plane.
                if corners.iter().all(|c| c[0] + tan_x * c[2] < 0.0)
                    || corners.iter().all(|c| -c[0] + tan_x * c[2] < 0.0)
                    || corners.iter().all(|c| c[1] + tan_y * c[2] < 0.0)
                    || corners.iter().all(|c| -c[1] + tan_y * c[2] < 0.0)
                {
                    return;
                }
            }
        }
        if min_d <= 0.0 {
            acc.crosses_camera = true;
            acc.hi = acc.hi.max(max_d);
        } else {
            acc.lo = acc.lo.min(min_d);
            acc.hi = acc.hi.max(max_d);
        }
    }
}

#[derive(Clone, Copy)]
enum FrustumBounds {
    Perspective { tan_x: f64, tan_y: f64 },
    Ortho { half_w: f64, half_h: f64 },
}

#[derive(Clone, Copy)]
struct CameraFrustum {
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    fwd: Vec3,
    bounds: FrustumBounds,
}

#[derive(Clone, Copy)]
struct DepthBoundsAcc {
    lo: f64,
    hi: f64,
    crosses_camera: bool,
}

#[derive(Debug, Clone, Copy)]
struct Key<T> {
    frame: f64,
    value: T,
    ease: Easing,
}

#[derive(Debug, Clone)]
struct ScalarTrack {
    keys: Vec<Key<f64>>,
    tangents: Vec<f64>,
}

impl ScalarTrack {
    fn new(keys: Vec<Key<f64>>) -> Self {
        let ts: Vec<f64> = keys.iter().map(|k| k.frame).collect();
        let ys: Vec<f64> = keys.iter().map(|k| k.value).collect();
        let eases: Vec<Easing> = keys.iter().map(|k| k.ease).collect();
        let tangents = compute_pchip_tangents(&ts, &ys, &eases);
        Self { keys, tangents }
    }

    fn sample(&self, frame: f64, default: f64) -> f64 {
        match find_raw_segment(&self.keys, frame) {
            None => default,
            Some((lo, hi, _)) if lo == hi => self.keys[lo].value,
            Some((lo, hi, raw_t)) => {
                if self.keys[lo].ease == Easing::Smooth {
                    eval_hermite(
                        self.keys[lo].frame,
                        self.keys[hi].frame,
                        self.keys[lo].value,
                        self.keys[hi].value,
                        self.tangents[lo],
                        self.tangents[hi],
                        raw_t,
                    )
                } else {
                    let u = self.keys[lo].ease.apply(raw_t);
                    self.keys[lo].value + (self.keys[hi].value - self.keys[lo].value) * u
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct Vec3Track {
    keys: Vec<Key<Vec3>>,
    tangents: Vec<Vec3>,
}

impl Vec3Track {
    fn new(keys: Vec<Key<Vec3>>) -> Self {
        let ts: Vec<f64> = keys.iter().map(|k| k.frame).collect();
        let eases: Vec<Easing> = keys.iter().map(|k| k.ease).collect();
        let xs: Vec<f64> = keys.iter().map(|k| k.value.x).collect();
        let ys: Vec<f64> = keys.iter().map(|k| k.value.y).collect();
        let zs: Vec<f64> = keys.iter().map(|k| k.value.z).collect();
        let mx = compute_pchip_tangents(&ts, &xs, &eases);
        let my = compute_pchip_tangents(&ts, &ys, &eases);
        let mz = compute_pchip_tangents(&ts, &zs, &eases);
        let tangents = (0..keys.len()).map(|i| Vec3::new(mx[i], my[i], mz[i])).collect();
        Self { keys, tangents }
    }

    fn sample(&self, frame: f64, default: Vec3) -> Vec3 {
        match find_raw_segment(&self.keys, frame) {
            None => default,
            Some((lo, hi, _)) if lo == hi => self.keys[lo].value,
            Some((lo, hi, raw_t)) => {
                if self.keys[lo].ease == Easing::Smooth {
                    let t0 = self.keys[lo].frame;
                    let t1 = self.keys[hi].frame;
                    let a = self.keys[lo].value;
                    let b = self.keys[hi].value;
                    let ma = self.tangents[lo];
                    let mb = self.tangents[hi];
                    Vec3::new(
                        eval_hermite(t0, t1, a.x, b.x, ma.x, mb.x, raw_t),
                        eval_hermite(t0, t1, a.y, b.y, ma.y, mb.y, raw_t),
                        eval_hermite(t0, t1, a.z, b.z, ma.z, mb.z, raw_t),
                    )
                } else {
                    let u = self.keys[lo].ease.apply(raw_t);
                    self.keys[lo].value.lerp(self.keys[hi].value, u)
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct QuatTrack {
    keys: Vec<Key<[f64; 4]>>,
    tangents: Vec<[f64; 4]>,
}

impl QuatTrack {
    fn new(mut keys: Vec<Key<[f64; 4]>>) -> Self {
        // Align consecutive non-Hold quaternions onto one hemisphere so cubic Hermite
        // interpolation follows the shortest continuous arc without mid-segment flips.
        for i in 1..keys.len() {
            if keys[i - 1].ease == Easing::Hold {
                continue;
            }
            let a = keys[i - 1].value;
            let b = keys[i].value;
            if a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0.0 {
                keys[i].value = [-b[0], -b[1], -b[2], -b[3]];
            }
        }
        let ts: Vec<f64> = keys.iter().map(|k| k.frame).collect();
        let eases: Vec<Easing> = keys.iter().map(|k| k.ease).collect();
        let mut comps = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for c in 0..4 {
            let ys: Vec<f64> = keys.iter().map(|k| k.value[c]).collect();
            comps[c] = compute_pchip_tangents(&ts, &ys, &eases);
        }
        let tangents = (0..keys.len())
            .map(|i| [comps[0][i], comps[1][i], comps[2][i], comps[3][i]])
            .collect();
        Self { keys, tangents }
    }

    fn sample_mat3(&self, frame: f64) -> [[f64; 3]; 3] {
        match find_raw_segment(&self.keys, frame) {
            None => Affine3::IDENTITY.linear,
            Some((lo, hi, _)) if lo == hi => quat_to_mat3(self.keys[lo].value),
            Some((lo, hi, raw_t)) => {
                if self.keys[lo].ease == Easing::Smooth {
                    let t0 = self.keys[lo].frame;
                    let t1 = self.keys[hi].frame;
                    let a = self.keys[lo].value;
                    let b = self.keys[hi].value;
                    let ma = self.tangents[lo];
                    let mb = self.tangents[hi];
                    let q = [
                        eval_hermite(t0, t1, a[0], b[0], ma[0], mb[0], raw_t),
                        eval_hermite(t0, t1, a[1], b[1], ma[1], mb[1], raw_t),
                        eval_hermite(t0, t1, a[2], b[2], ma[2], mb[2], raw_t),
                        eval_hermite(t0, t1, a[3], b[3], ma[3], mb[3], raw_t),
                    ];
                    if let Some(norm) = normalize_quat_raw(q) {
                        quat_to_mat3(norm)
                    } else {
                        quat_to_mat3(slerp_quat(a, b, self.keys[lo].ease.apply(raw_t)))
                    }
                } else {
                    let u = self.keys[lo].ease.apply(raw_t);
                    quat_to_mat3(slerp_quat(self.keys[lo].value, self.keys[hi].value, u))
                }
            }
        }
    }
}

/// Fritsch-Carlson monotone piecewise cubic Hermite tangents computed independently over each
/// contiguous run of `Easing::Smooth` intervals, with zero slope at run ends and local extrema.
fn compute_pchip_tangents(ts: &[f64], ys: &[f64], eases: &[Easing]) -> Vec<f64> {
    let n = ts.len();
    let mut m = vec![0.0; n];
    if n < 3 {
        return m;
    }
    let mut start = 0usize;
    while start + 1 < n {
        if eases[start] != Easing::Smooth {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end + 1 < n && eases[end] == Easing::Smooth {
            end += 1;
        }
        for k in (start + 1)..end {
            let h0 = ts[k] - ts[k - 1];
            let h1 = ts[k + 1] - ts[k];
            if h0 <= 1e-12 || h1 <= 1e-12 {
                continue;
            }
            let d0 = (ys[k] - ys[k - 1]) / h0;
            let d1 = (ys[k + 1] - ys[k]) / h1;
            if d0 * d1 > 0.0 {
                let w1 = 2.0 * h1 + h0;
                let w2 = h1 + 2.0 * h0;
                m[k] = (w1 + w2) / (w1 / d0 + w2 / d1);
            }
        }
        start = end;
    }
    m
}

#[inline]
fn eval_hermite(t0: f64, t1: f64, y0: f64, y1: f64, m0: f64, m1: f64, raw_t: f64) -> f64 {
    let h = t1 - t0;
    let u = raw_t.clamp(0.0, 1.0);
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = (u3 - 2.0 * u2 + u) * h;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = (u3 - u2) * h;
    h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1
}

#[derive(Debug, Clone)]
enum RotationChannel {
    Slerp(QuatTrack),
    Euler(Vec3Track),
}

#[derive(Debug, Clone)]
struct CompiledTrack {
    name: String,
    parent: Option<usize>,
    pivot: Vec3,
    translate: Vec3Track,
    rotation: RotationChannel,
    scale: Vec3Track,
    visible: Vec<Key<bool>>,
}

#[derive(Debug, Clone)]
struct PreparedPart {
    name: String,
    mesh: Arc<PolyMesh>,
    /// Static rest-to-world placement (identity for named parts, instance TRS for `SceneInstance`).
    base_xform: Affine3,
    aabb: Aabb,
    track: Option<usize>,
}

#[derive(Debug, Clone)]
struct ShotLensTrack {
    start_frame: f64,
    track: ScalarTrack,
    default_lens: f64,
}

#[derive(Debug, Clone)]
enum CompiledCamera {
    Keyframes {
        path: CameraPath,
        eye: Vec3Track,
        target: Vec3Track,
        up: Vec3Track,
        /// Lens tracks partitioned at `Hold` cuts so sparse lens keys never bleed across cuts.
        lens_shots: Vec<ShotLensTrack>,
    },
    Orbit {
        c0: Vec3,
        c1: Vec3,
        r0: f64,
        r1: f64,
        az0: f64,
        az1: f64,
        el0: f64,
        el1: f64,
        up: Vec3,
        lens: f64,
        ease: Easing,
        denom: f64,
        total_frames: u32,
    },
}

impl CompiledCamera {
    fn sample(&self, spec: &AnimationSpec, frame: u32) -> Result<Camera, String> {
        if frame >= spec.frames {
            return Err(format!("frame {frame} out of range 0..{}", spec.frames));
        }
        match self {
            Self::Keyframes { path, eye, target, up, lens_shots } => {
                let ff = f64::from(frame);
                let eye_v = sample_camera_vec3(eye, ff, *path);
                let target_v = sample_camera_vec3(target, ff, *path);
                let up_v = sample_camera_vec3(up, ff, CameraPath::Linear);
                let shot_idx = lens_shots
                    .partition_point(|s| s.start_frame <= ff)
                    .saturating_sub(1);
                let lens_shot = &lens_shots[shot_idx];
                let lens = lens_shot.track.sample(ff, lens_shot.default_lens);
                make_camera(spec, eye_v, target_v, up_v, lens, frame)
            }
            Self::Orbit {
                c0,
                c1,
                r0,
                r1,
                az0,
                az1,
                el0,
                el1,
                up,
                lens,
                ease,
                denom,
                total_frames,
            } => {
                let raw_t = if *total_frames == 1 { 0.0 } else { f64::from(frame) / denom };
                let u = ease.apply(raw_t);
                let center = c0.lerp(*c1, u);
                let radius = r0 + (r1 - r0) * u;
                let az = (az0 + (az1 - az0) * u).to_radians();
                let el = (el0 + (el1 - el0) * u).to_radians();
                let (sin_az, cos_az) = az.sin_cos();
                let (sin_el, cos_el) = el.sin_cos();
                let offset =
                    Vec3::new(radius * cos_el * sin_az, -radius * cos_el * cos_az, radius * sin_el);
                let eye = center + offset;
                make_camera(spec, eye, center, *up, *lens, frame)
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ShotDepthRange {
    start: u32,
    end: u32,
    range: Option<(f64, f64)>,
}

/// Evaluated, validated animation bundle ready for lock-free parallel frame rendering.
#[derive(Debug, Clone)]
pub struct PreparedScene {
    spec: AnimationSpec,
    /// Named parts AND individual scene instances, kept separate so per-part smoothing and
    /// material fallbacks stay isolated across visibility toggles.
    parts: Vec<PreparedPart>,
    /// Tracks sorted strictly in topological parent-before-child order.
    tracks: Vec<CompiledTrack>,
    camera: CompiledCamera,
    /// Compact per-shot depth windows partitioned at `hold` cuts.
    /// Unprepared shots remain `None` (never populated with placeholder values).
    shot_depth_ranges: Vec<ShotDepthRange>,
    render_options: CameraRenderOptions,
    named_part_count: usize,
    instance_count: usize,
    estimated_geom_bytes: usize,
}

impl PreparedScene {
    /// Validate `spec` against `scene`, cache per-part geometry/pivots/smoothing once,
    /// validate every frame's camera and transforms, and lock per-shot depth windows.
    pub fn from_scene(scene: &Scene, spec: AnimationSpec) -> Result<Self, String> {
        Self::from_scene_for_range(scene, spec, None)
    }

    /// Prepare `spec` against `scene`, restricting per-frame validation and shot depth calculation
    /// to shots overlapping `active_range` (`Some((start, end_excl))`) when provided while keeping
    /// per-shot depth ranges identical to a full render.
    pub fn from_scene_for_range(
        scene: &Scene,
        spec: AnimationSpec,
        active_range: Option<(u32, u32)>,
    ) -> Result<Self, String> {
        scene.require_unperturbed_session().map_err(|e| e.to_string())?;
        validate_header(&spec)?;

        let light_rig = match spec.lighting.mode {
            LightMode::Camera => LightRig::CameraRelative,
            LightMode::World => {
                if normalize_vec3_safe(spec.lighting.key_dir).is_none()
                    || normalize_vec3_safe(spec.lighting.fill_dir).is_none()
                {
                    return Err(
                        "lighting.key_dir and lighting.fill_dir must be finite non-zero vectors"
                            .into(),
                    );
                }
                LightRig::World {
                    key_dir: spec.lighting.key_dir,
                    fill_dir: spec.lighting.fill_dir,
                }
            }
        };

        let mut part_entries: Vec<(String, Arc<PolyMesh>, Vec3, Aabb)> = Vec::new();
        let mut part_map: HashMap<String, usize> = HashMap::new();
        for (name, raw_mesh) in scene.parts_iter() {
            let (angle, weighted) = effective_smoothing(raw_mesh, &scene.export_settings);
            let current = (raw_mesh.smooth_angle_deg.filter(|a| *a > 0.0), raw_mesh.weighted_normals);
            let mesh = if current == (angle, weighted) {
                Arc::clone(raw_mesh)
            } else {
                let mut m = (**raw_mesh).clone();
                m.smooth_angle_deg = angle;
                m.weighted_normals = weighted;
                Arc::new(m)
            };
            let pivot = effective_pivot(&mesh, &scene.export_settings);
            let aabb = mesh.aabb();
            Affine3::IDENTITY.validate_aabb(aabb, name, 0.0)?;
            part_map.insert(name.to_string(), part_entries.len());
            part_entries.push((name.to_string(), mesh, pivot, aabb));
        }
        let named_part_count = part_entries.len();

        // Keep each SceneInstance sharing its immutable prototype Arc<PolyMesh> instead of
        // materializing geometry during preparation/dry-run; smoothing overrides are deduplicated
        // per prototype pointer.
        let mut smoothed_protos: HashMap<usize, Arc<PolyMesh>> = HashMap::new();
        let mut instance_entries: Vec<(String, Arc<PolyMesh>, Affine3, Aabb)> = Vec::new();
        for inst in scene.instances_iter() {
            let ptr = Arc::as_ptr(&inst.mesh) as usize;
            let proto = Arc::clone(smoothed_protos.entry(ptr).or_insert_with(|| {
                let (angle, weighted) = effective_smoothing(&inst.mesh, &scene.export_settings);
                let current = (
                    inst.mesh.smooth_angle_deg.filter(|a| *a > 0.0),
                    inst.mesh.weighted_normals,
                );
                if current == (angle, weighted) {
                    Arc::clone(&inst.mesh)
                } else {
                    let mut m = (*inst.mesh).clone();
                    m.smooth_angle_deg = angle;
                    m.weighted_normals = weighted;
                    Arc::new(m)
                }
            }));
            let base_xform = Affine3::from_trs(&inst.trs)?;
            base_xform.validate(&inst.name, 0.0)?;
            let bb = proto.aabb();
            base_xform.validate_aabb(bb, &inst.name, 0.0)?;
            instance_entries.push((inst.name.clone(), proto, base_xform, bb));
        }
        let instance_count = instance_entries.len();
        if named_part_count == 0 && instance_count == 0 {
            return Err("scene has no parts or instances to animate".into());
        }

        // Validate track targets and topologically order parents before children.
        let mut existing_parts: Vec<&str> = part_entries.iter().map(|(n, ..)| n.as_str()).collect();
        existing_parts.sort_unstable();
        for (name, track) in &spec.tracks {
            let is_part = part_map.contains_key(name);
            if track.empty {
                if is_part {
                    return Err(format!(
                        "track '{name}' is marked empty=true, which conflicts with an existing scene part"
                    ));
                }
                if track.pivot.is_none() {
                    return Err(format!(
                        "empty track '{name}' must specify an explicit pivot [x, y, z]"
                    ));
                }
            } else if !is_part {
                let list = if existing_parts.is_empty() {
                    "none".to_string()
                } else {
                    existing_parts.join(", ")
                };
                return Err(format!(
                    "track '{name}' does not match any scene part (existing parts: {list}; set empty=true for a virtual pivot node)"
                ));
            }
            if let Some(p) = track.pivot {
                if !Vec3::from_array(p).is_finite() {
                    return Err(format!("track '{name}' pivot must contain finite numbers"));
                }
            }
            if let Some(ref parent) = track.parent {
                if parent == name {
                    return Err(format!("track '{name}' cannot be its own parent"));
                }
                if !spec.tracks.contains_key(parent) && !part_map.contains_key(parent) {
                    return Err(format!(
                        "track '{name}' references unknown parent '{parent}'"
                    ));
                }
            }
        }

        let topo_names = topo_sort_tracks(&spec.tracks)?;
        let mut track_index: HashMap<String, usize> = HashMap::with_capacity(topo_names.len());
        let mut tracks = Vec::with_capacity(topo_names.len());
        for name in topo_names {
            let idx = tracks.len();
            let raw = &spec.tracks[name];
            // Referencing an unanimated scene part is valid and acts as an identity parent.
            let parent = raw.parent.as_deref().and_then(|p| track_index.get(p).copied());
            let pivot = if let Some(p) = raw.pivot {
                Vec3::from_array(p)
            } else {
                let part_idx = part_map[name];
                part_entries[part_idx].2
            };
            let compiled = compile_track(name, raw, parent, pivot)?;
            track_index.insert(name.to_string(), idx);
            tracks.push(compiled);
        }

        let mut parts: Vec<PreparedPart> = Vec::with_capacity(named_part_count + instance_count);
        for (name, mesh, _, aabb) in part_entries {
            let track = track_index.get(&name).copied();
            parts.push(PreparedPart { name, mesh, base_xform: Affine3::IDENTITY, aabb, track });
        }
        for (name, mesh, base_xform, aabb) in instance_entries {
            parts.push(PreparedPart { name, mesh, base_xform, aabb, track: None });
        }

        // Estimate per-worker geometry working memory (projected verts, triangles, normals, edges,
        // plus transient transformed mesh copies for animated parts & non-identity instances).
        let estimated_geom_bytes: usize = parts
            .iter()
            .map(|p| {
                let verts = p.mesh.verts.len();
                let faces = p.mesh.faces.len();
                let needs_copy = p.track.is_some() || !p.base_xform.is_identity();
                let raster_ws = verts.saturating_mul(24).saturating_add(faces.saturating_mul(320));
                let copy_ws = if needs_copy {
                    verts.saturating_mul(24).saturating_add(faces.saturating_mul(96))
                } else {
                    0
                };
                raster_ws.saturating_add(copy_ws)
            })
            .fold(0usize, usize::saturating_add);

        let camera = compile_camera(&spec)?;
        let segments = compute_shot_segments(&spec);
        let (active_start, active_end) = active_range.unwrap_or((0, spec.frames));
        let mut shot_depth_ranges: Vec<ShotDepthRange> = Vec::with_capacity(segments.len());

        let (global_lo, global_hi) = if let Some([near, far]) = spec.depth_range {
            validate_explicit_depth_range(near, far, spec.camera.projection)?;
            for &(start, end) in &segments {
                shot_depth_ranges.push(ShotDepthRange { start, end, range: Some((near, far)) });
            }
            // Validate every frame in the requested range (or full clip when range is None).
            for fi in active_start..active_end {
                let _ = camera.sample(&spec, fi)?;
                let world = eval_world_tracks_checked(&tracks, f64::from(fi))?;
                validate_part_bounds(&parts, &world, f64::from(fi))?;
            }
            (near, far)
        } else {
            let mut min_near = f64::INFINITY;
            let mut max_far = f64::NEG_INFINITY;
            for &(start, end) in &segments {
                let overlaps = end > active_start && start < active_end;
                if active_range.is_some() && !overlaps {
                    shot_depth_ranges.push(ShotDepthRange { start, end, range: None });
                    continue;
                }
                let (near, far) = compute_depth_range(
                    &parts,
                    &tracks,
                    &camera,
                    &spec,
                    start,
                    end,
                )?;
                shot_depth_ranges.push(ShotDepthRange { start, end, range: Some((near, far)) });
                min_near = min_near.min(near);
                max_far = max_far.max(far);
            }
            if !min_near.is_finite() || !max_far.is_finite() {
                (0.1, 10.0)
            } else {
                (min_near, max_far)
            }
        };

        let render_options = CameraRenderOptions {
            light_rig,
            bg_top: spec.background.top,
            bg_bottom: spec.background.bottom,
            depth_range: Some((global_lo, global_hi)),
            ssaa: spec.ssaa,
            max_dim: MAX_CAMERA_DIM,
        };

        Ok(Self {
            spec,
            parts,
            tracks,
            camera,
            shot_depth_ranges,
            render_options,
            named_part_count,
            instance_count,
            estimated_geom_bytes,
        })
    }

    pub fn spec(&self) -> &AnimationSpec {
        &self.spec
    }

    pub fn part_count(&self) -> usize {
        self.named_part_count
    }

    pub fn instance_count(&self) -> usize {
        self.instance_count
    }

    pub fn track_count(&self) -> usize {
        self.tracks.len()
    }

    /// Estimated transient geometry working bytes required per worker thread during rendering.
    pub fn estimated_geometry_bytes(&self) -> usize {
        self.estimated_geom_bytes
    }

    pub fn resolved_depth_range(&self) -> (f64, f64) {
        self.render_options.depth_range.unwrap_or((0.1, 10.0))
    }

    /// Computed `(start_frame, end_frame_excl, near, far)` depth windows partitioned at camera `hold` cuts.
    /// When prepared for a subset range, only overlapping shots that were actually computed are returned.
    pub fn shot_depth_ranges(&self) -> Vec<(u32, u32, f64, f64)> {
        self.shot_depth_ranges
            .iter()
            .filter_map(|s| s.range.map(|(n, f)| (s.start, s.end, n, f)))
            .collect()
    }

    pub fn depth_range_at(&self, frame: u32) -> Result<(f64, f64), String> {
        if frame >= self.spec.frames {
            return Err(format!("frame {frame} out of range 0..{}", self.spec.frames));
        }
        let idx = self
            .shot_depth_ranges
            .partition_point(|s| s.start <= frame)
            .saturating_sub(1);
        match self.shot_depth_ranges.get(idx).copied() {
            Some(ShotDepthRange { range: Some(range), .. }) => Ok(range),
            Some(ShotDepthRange { start, end, range: None }) => {
                // Compute lazily if a caller renders a frame outside the initially prepared range.
                compute_depth_range(&self.parts, &self.tracks, &self.camera, &self.spec, start, end)
            }
            None => Ok((0.1, 10.0)),
        }
    }

    pub fn camera_at(&self, frame: u32) -> Result<Camera, String> {
        self.camera.sample(&self.spec, frame)
    }

    /// Build the list of visible baked world-space part meshes posed at `frame`.
    /// Rest-pose analytic surface references, decal anchors, and pivot metadata are cleared
    /// on all transformed parts and instances.
    pub fn pose_parts(&self, frame: u32) -> Result<Vec<PolyMesh>, String> {
        if frame >= self.spec.frames {
            return Err(format!("frame {frame} out of range 0..{}", self.spec.frames));
        }
        let ff = f64::from(frame);
        let world = eval_world_tracks_checked(&self.tracks, ff)?;
        validate_part_bounds(&self.parts, &world, ff)?;
        let mut out = Vec::with_capacity(self.parts.len());
        for part in &self.parts {
            match part.track {
                Some(ti) => {
                    let (xform, visible) = world[ti];
                    if visible {
                        out.push(xform.transform_mesh(&part.mesh));
                    }
                }
                None => {
                    if part.base_xform.is_identity() {
                        out.push((*part.mesh).clone());
                    } else {
                        out.push(part.base_xform.transform_mesh(&part.mesh));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Build a single combined baked polyhedral mesh posed at `frame` (useful for inspection/tests).
    /// Note that rasterization via [`Self::render_frame_rgb`] renders each part independently so
    /// per-part smoothing and material fallbacks are never mixed.
    pub fn pose_mesh(&self, frame: u32) -> Result<PolyMesh, String> {
        let mut out: Option<PolyMesh> = None;
        for mesh in self.pose_parts(frame)? {
            match &mut out {
                None => out = Some(mesh),
                Some(acc) => acc.append_mesh(&mesh),
            }
        }
        Ok(out.unwrap_or_default())
    }

    /// Render `frame` into tightly packed RGB24 bytes (`width * height * 3`), keeping each part's
    /// smoothing angle and material fallback independent.
    pub fn render_frame_rgb(&self, frame: u32) -> Result<Vec<u8>, String> {
        let camera = self.camera_at(frame)?;
        let ff = f64::from(frame);
        let world = eval_world_tracks_checked(&self.tracks, ff)?;
        validate_part_bounds(&self.parts, &world, ff)?;

        // Borrow static / identity parts directly without cloning, and own only deformed poses.
        enum ActiveMesh<'a> {
            Borrowed(&'a PolyMesh),
            Owned(Box<PolyMesh>),
        }
        impl ActiveMesh<'_> {
            fn as_ref(&self) -> &PolyMesh {
                match self {
                    Self::Borrowed(m) => m,
                    Self::Owned(m) => m,
                }
            }
        }

        let mut active: Vec<ActiveMesh<'_>> = Vec::with_capacity(self.parts.len());
        for part in &self.parts {
            match part.track {
                Some(ti) => {
                    let (xform, visible) = world[ti];
                    if !visible {
                        continue;
                    }
                    if xform.is_identity() {
                        active.push(ActiveMesh::Borrowed(&part.mesh));
                    } else {
                        active.push(ActiveMesh::Owned(Box::new(xform.transform_mesh(&part.mesh))));
                    }
                }
                None => {
                    if part.base_xform.is_identity() {
                        active.push(ActiveMesh::Borrowed(&part.mesh));
                    } else {
                        active.push(ActiveMesh::Owned(Box::new(
                            part.base_xform.transform_mesh(&part.mesh),
                        )));
                    }
                }
            }
        }
        let part_refs: Vec<&PolyMesh> = active.iter().map(ActiveMesh::as_ref).collect();
        let mut opts = self.render_options;
        opts.depth_range = Some(self.depth_range_at(frame)?);
        render_parts_camera_rgb_with_options(&part_refs, &camera, &opts)
    }
}

fn validate_header(spec: &AnimationSpec) -> Result<(), String> {
    if !spec.fps.is_finite() || spec.fps <= 0.0 {
        return Err(format!("fps must be a positive finite number (got {})", spec.fps));
    }
    if spec.frames == 0 || spec.frames > MAX_ANIMATION_FRAMES {
        return Err(format!(
            "frames must be in 1..={MAX_ANIMATION_FRAMES} (got {})",
            spec.frames
        ));
    }
    if !(1..=MAX_CAMERA_DIM).contains(&spec.width)
        || !(1..=MAX_CAMERA_DIM).contains(&spec.height)
    {
        return Err(format!(
            "width and height must each be in 1..={MAX_CAMERA_DIM} (got {}x{})",
            spec.width, spec.height
        ));
    }
    if spec.ssaa != 1 && spec.ssaa != 2 {
        return Err(format!("ssaa must be 1 or 2 (got {})", spec.ssaa));
    }
    let internal_pixels = spec
        .width
        .checked_mul(spec.ssaa)
        .and_then(|w| spec.height.checked_mul(spec.ssaa).and_then(|h| w.checked_mul(h)))
        .ok_or_else(|| "supersampled dimensions overflow".to_string())?;
    if internal_pixels > MAX_RENDER_PIXELS {
        return Err(format!(
            "{}x{} with ssaa={} exceeds maximum internal render budget ({MAX_RENDER_PIXELS} px)",
            spec.width, spec.height, spec.ssaa
        ));
    }
    Ok(())
}

fn validate_explicit_depth_range(
    near: f64,
    far: f64,
    projection: ProjectionMode,
) -> Result<(), String> {
    if !near.is_finite() || !far.is_finite() || near <= 0.0 || far <= near {
        return Err(format!(
            "depth_range must satisfy 0 < near < far with finite values (got [{near}, {far}])"
        ));
    }
    if projection == ProjectionMode::Perspective {
        let lo = -1.0 / near;
        let hi = -1.0 / far;
        if !lo.is_finite() || !hi.is_finite() || !(hi - lo).is_finite() || (hi - lo) <= 0.0 {
            return Err(format!(
                "depth_range [{near}, {far}] collapses or overflows perspective depth precision"
            ));
        }
    }
    Ok(())
}

fn topo_sort_tracks(tracks: &BTreeMap<String, NodeTrack>) -> Result<Vec<&str>, String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mark {
        Visiting,
        Done,
    }
    fn visit<'a>(
        name: &'a str,
        tracks: &'a BTreeMap<String, NodeTrack>,
        marks: &mut HashMap<&'a str, Mark>,
        out: &mut Vec<&'a str>,
    ) -> Result<(), String> {
        match marks.get(name).copied() {
            Some(Mark::Done) => return Ok(()),
            Some(Mark::Visiting) => {
                return Err(format!("cyclic parent hierarchy detected involving track '{name}'"));
            }
            None => {}
        }
        marks.insert(name, Mark::Visiting);
        if let Some(ref parent) = tracks[name].parent {
            if let Some((key, _)) = tracks.get_key_value(parent.as_str()) {
                visit(key.as_str(), tracks, marks, out)?;
            }
        }
        marks.insert(name, Mark::Done);
        out.push(name);
        Ok(())
    }

    let mut marks = HashMap::with_capacity(tracks.len());
    let mut out = Vec::with_capacity(tracks.len());
    for key in tracks.keys() {
        visit(key.as_str(), tracks, &mut marks, &mut out)?;
    }
    Ok(out)
}

fn normalize_vec3_safe(v: [f64; 3]) -> Option<Vec3> {
    if !v.iter().all(|c| c.is_finite()) {
        return None;
    }
    let scale = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let s = Vec3::new(v[0] / scale, v[1] / scale, v[2] / scale);
    let len = s.len();
    if !len.is_finite() || len <= 1e-12 {
        return None;
    }
    Some(s / len)
}

/// Scale-resistant quaternion normalization preventing squared-norm overflow/underflow on large or
/// tiny finite inputs.
fn normalize_quat_raw(q: [f64; 4]) -> Option<[f64; 4]> {
    if !q.iter().all(|v| v.is_finite()) {
        return None;
    }
    let scale = q[0].abs().max(q[1].abs()).max(q[2].abs()).max(q[3].abs());
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let s = [q[0] / scale, q[1] / scale, q[2] / scale, q[3] / scale];
    let len = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + s[3] * s[3]).sqrt();
    if !len.is_finite() || len <= 1e-12 {
        return None;
    }
    Some([s[0] / len, s[1] / len, s[2] / len, s[3] / len])
}

fn normalize_quat(q: [f64; 4], ctx: &str) -> Result<[f64; 4], String> {
    if !q.iter().all(|v| v.is_finite()) {
        return Err(format!("{ctx}: quaternion must contain finite numbers"));
    }
    normalize_quat_raw(q).ok_or_else(|| format!("{ctx}: quaternion must be non-zero"))
}

fn compile_track(
    name: &str,
    raw: &NodeTrack,
    parent: Option<usize>,
    pivot: Vec3,
) -> Result<CompiledTrack, String> {
    let mut prev_frame: Option<f64> = None;
    let mut translate = Vec::new();
    let mut rot_quat = Vec::new();
    let mut rot_euler = Vec::new();
    let mut scale: Vec<Key<Vec3>> = Vec::new();
    let mut visible = Vec::new();

    for (ki, kf) in raw.keyframes.iter().enumerate() {
        if !kf.frame.is_finite() || kf.frame < 0.0 {
            return Err(format!(
                "track '{name}' keyframe {ki}: frame must be finite and >= 0 (got {})",
                kf.frame
            ));
        }
        if let Some(pf) = prev_frame {
            if kf.frame <= pf {
                return Err(format!(
                    "track '{name}' keyframes must have strictly increasing frame numbers ({} after {pf})",
                    kf.frame
                ));
            }
        }
        prev_frame = Some(kf.frame);

        if let Some(t) = kf.translate {
            let v = Vec3::from_array(t);
            if !v.is_finite() {
                return Err(format!("track '{name}' frame {}: translate must be finite", kf.frame));
            }
            translate.push(Key { frame: kf.frame, value: v, ease: kf.ease });
        }
        if kf.rotate_deg.is_some() && kf.rotate_quat.is_some() {
            return Err(format!(
                "track '{name}' frame {}: specify either rotate_deg or rotate_quat, not both",
                kf.frame
            ));
        }
        if let Some(deg) = kf.rotate_deg {
            let v = Vec3::from_array(deg);
            if !v.is_finite() {
                return Err(format!("track '{name}' frame {}: rotate_deg must be finite", kf.frame));
            }
            match raw.rotation_mode {
                RotationMode::Slerp => {
                    let m = Vec3::euler_xyz_deg_matrix(v.x, v.y, v.z);
                    let q = normalize_quat(mat3_to_quat(&m), name)?;
                    rot_quat.push(Key { frame: kf.frame, value: q, ease: kf.ease });
                }
                RotationMode::Euler => {
                    rot_euler.push(Key { frame: kf.frame, value: v, ease: kf.ease });
                }
            }
        } else if let Some(q) = kf.rotate_quat {
            if raw.rotation_mode == RotationMode::Euler {
                return Err(format!(
                    "track '{name}' frame {}: rotate_quat requires rotation_mode='slerp'",
                    kf.frame
                ));
            }
            let ctx = format!("track '{name}' frame {}", kf.frame);
            rot_quat.push(Key {
                frame: kf.frame,
                value: normalize_quat(q, &ctx)?,
                ease: kf.ease,
            });
        }
        if let Some(s) = kf.scale {
            let v = Vec3::from_array(s);
            if !v.is_finite()
                || v.x.abs() <= MIN_SCALE_COMPONENT
                || v.y.abs() <= MIN_SCALE_COMPONENT
                || v.z.abs() <= MIN_SCALE_COMPONENT
            {
                return Err(format!(
                    "track '{name}' frame {}: scale components must be finite and non-zero (got {s:?})",
                    kf.frame
                ));
            }
            if let Some(prev) = scale.last() {
                if prev.ease != Easing::Hold
                    && (prev.value.x * v.x < 0.0
                        || prev.value.y * v.y < 0.0
                        || prev.value.z * v.z < 0.0)
                {
                    return Err(format!(
                        "track '{name}': scale crosses zero between frame {} and frame {}; use ease='hold' for a reflection cut",
                        prev.frame, kf.frame
                    ));
                }
            }
            scale.push(Key { frame: kf.frame, value: v, ease: kf.ease });
        }
        if let Some(vis) = kf.visible {
            visible.push(Key { frame: kf.frame, value: vis, ease: Easing::Hold });
        }
    }

    let rotation = match raw.rotation_mode {
        RotationMode::Slerp => RotationChannel::Slerp(QuatTrack::new(rot_quat)),
        RotationMode::Euler => RotationChannel::Euler(Vec3Track::new(rot_euler)),
    };

    Ok(CompiledTrack {
        name: name.to_string(),
        parent,
        pivot,
        translate: Vec3Track::new(translate),
        rotation,
        scale: Vec3Track::new(scale),
        visible,
    })
}

fn find_raw_segment<T>(keys: &[Key<T>], frame: f64) -> Option<(usize, usize, f64)> {
    if keys.is_empty() {
        return None;
    }
    if keys.len() == 1 || frame <= keys[0].frame {
        return Some((0, 0, 0.0));
    }
    let last = keys.len() - 1;
    if frame >= keys[last].frame {
        return Some((last, last, 0.0));
    }
    let hi = keys.partition_point(|k| k.frame <= frame);
    let lo = hi - 1;
    let span = keys[hi].frame - keys[lo].frame;
    let raw_t = if span > 0.0 { (frame - keys[lo].frame) / span } else { 0.0 };
    Some((lo, hi, raw_t))
}

fn sample_bool_hold(keys: &[Key<bool>], frame: f64, default: bool) -> bool {
    match find_raw_segment(keys, frame) {
        None => default,
        Some((lo, _, _)) => keys[lo].value,
    }
}

fn slerp_quat(q0: [f64; 4], mut q1: [f64; 4], u: f64) -> [f64; 4] {
    let mut dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
    if dot < 0.0 {
        dot = -dot;
        for c in &mut q1 {
            *c = -*c;
        }
    }
    let out = if dot > 0.999_999 {
        [
            q0[0] + (q1[0] - q0[0]) * u,
            q0[1] + (q1[1] - q0[1]) * u,
            q0[2] + (q1[2] - q0[2]) * u,
            q0[3] + (q1[3] - q0[3]) * u,
        ]
    } else {
        let theta = dot.clamp(-1.0, 1.0).acos();
        let sin_t = theta.sin();
        let w0 = ((1.0 - u) * theta).sin() / sin_t;
        let w1 = (u * theta).sin() / sin_t;
        [
            q0[0] * w0 + q1[0] * w1,
            q0[1] * w0 + q1[1] * w1,
            q0[2] * w0 + q1[2] * w1,
            q0[3] * w0 + q1[3] * w1,
        ]
    };
    normalize_quat_raw(out).unwrap_or([0.0, 0.0, 0.0, 1.0])
}

fn sample_rotation(channel: &RotationChannel, frame: f64) -> [[f64; 3]; 3] {
    match channel {
        RotationChannel::Slerp(track) => track.sample_mat3(frame),
        RotationChannel::Euler(track) => {
            let deg = track.sample(frame, Vec3::ZERO);
            if deg.len_sq() <= 1e-24 {
                Affine3::IDENTITY.linear
            } else {
                Vec3::euler_xyz_deg_matrix(deg.x, deg.y, deg.z)
            }
        }
    }
}

fn eval_world_tracks_checked(
    tracks: &[CompiledTrack],
    frame: f64,
) -> Result<Vec<(Affine3, bool)>, String> {
    let mut world: Vec<(Affine3, bool)> = Vec::with_capacity(tracks.len());
    for track in tracks {
        let vis_local = sample_bool_hold(&track.visible, frame, true);
        let t = track.translate.sample(frame, Vec3::ZERO);
        let r = sample_rotation(&track.rotation, frame);
        let s = track.scale.sample(frame, Vec3::splat(1.0));
        if !s.is_finite()
            || s.x.abs() <= MIN_SCALE_COMPONENT
            || s.y.abs() <= MIN_SCALE_COMPONENT
            || s.z.abs() <= MIN_SCALE_COMPONENT
        {
            return Err(format!(
                "track '{}' frame {frame}: interpolated scale passes through zero or non-finite value ({:?})",
                track.name,
                s.to_array()
            ));
        }
        let local = Affine3::around_pivot(track.pivot, t, r, s);
        let (combined, vis) = match track.parent {
            Some(pi) => {
                let (pm, pvis) = world[pi];
                (pm.mul(&local), pvis && vis_local)
            }
            None => (local, vis_local),
        };
        if vis {
            combined.validate(&track.name, frame)?;
        }
        world.push((combined, vis));
    }
    Ok(world)
}

fn validate_part_bounds(
    parts: &[PreparedPart],
    world: &[(Affine3, bool)],
    frame: f64,
) -> Result<(), String> {
    for part in parts {
        match part.track {
            Some(ti) => {
                let (xform, visible) = world[ti];
                if visible {
                    xform.validate_aabb(part.aabb, &part.name, frame)?;
                }
            }
            None => {
                part.base_xform.validate_aabb(part.aabb, &part.name, frame)?;
            }
        }
    }
    Ok(())
}

/// Non-uniform Barry-Goldman Catmull-Rom evaluation parameterized by knots `(t0 < t1 < t2 < t3)`.
#[expect(clippy::too_many_arguments, reason = "standard 4-point Barry-Goldman spline evaluation")]
fn catmull_rom_knots(
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    t0: f64,
    t1: f64,
    t2: f64,
    t3: f64,
    t: f64,
) -> Vec3 {
    let a1 = p0.lerp(p1, (t - t0) / (t1 - t0));
    let a2 = p1.lerp(p2, (t - t1) / (t2 - t1));
    let a3 = p2.lerp(p3, (t - t2) / (t3 - t2));
    let b1 = a1.lerp(a2, (t - t0) / (t2 - t0));
    let b2 = a2.lerp(a3, (t - t1) / (t3 - t1));
    b1.lerp(b2, (t - t1) / (t2 - t1))
}

/// Centripetal Catmull-Rom interpolation (`alpha = 0.5`) between `p1` and `p2`.
fn catmull_rom_centripetal(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: f64) -> Vec3 {
    let dt = |a: Vec3, b: Vec3| -> f64 { (b - a).len().sqrt() };
    let d12 = dt(p1, p2);
    if d12 <= 1e-9 {
        return p1.lerp(p2, u);
    }
    let t0 = 0.0;
    let t1 = t0 + dt(p0, p1).max(1e-6);
    let t2 = t1 + d12;
    let t3 = t2 + dt(p2, p3).max(1e-6);
    let t = t1 + (t2 - t1) * u.clamp(0.0, 1.0);
    catmull_rom_knots(p0, p1, p2, p3, t0, t1, t2, t3, t)
}

fn sample_camera_vec3(track: &Vec3Track, frame: f64, path: CameraPath) -> Vec3 {
    if path == CameraPath::Linear {
        return track.sample(frame, Vec3::ZERO);
    }
    let keys = &track.keys;
    let Some((lo, hi, raw_t)) = find_raw_segment(keys, frame) else {
        return Vec3::ZERO;
    };
    if lo == hi || keys[lo].ease == Easing::Hold {
        return keys[lo].value;
    }
    let p1 = keys[lo].value;
    let p2 = keys[hi].value;
    let t1 = keys[lo].frame;
    let t2 = keys[hi].frame;
    // Break spline continuity across explicit hard cuts (`Hold`).
    let (p0, t0) = if lo > 0 && keys[lo - 1].ease != Easing::Hold {
        (keys[lo - 1].value, keys[lo - 1].frame)
    } else {
        (p1 * 2.0 - p2, t1 - (t2 - t1))
    };
    let (p3, t3) = if hi + 1 < keys.len() && keys[hi].ease != Easing::Hold {
        (keys[hi + 1].value, keys[hi + 1].frame)
    } else {
        (p2 * 2.0 - p1, t2 + (t2 - t1))
    };
    if keys[lo].ease == Easing::Smooth {
        // Time-parameterized Catmull-Rom preserves C1 velocity continuity in animation time even
        // when consecutive keyframe intervals have unequal durations.
        catmull_rom_knots(p0, p1, p2, p3, t0, t1, t2, t3, frame.clamp(t1, t2))
    } else {
        let u = keys[lo].ease.apply(raw_t);
        catmull_rom_centripetal(p0, p1, p2, p3, u)
    }
}

fn validate_projection_pair(
    projection: ProjectionMode,
    fov: Option<f64>,
    ortho: Option<f64>,
    required: bool,
    height: usize,
    ctx: &str,
) -> Result<Option<f64>, String> {
    let h_px = height as f64;
    match projection {
        ProjectionMode::Perspective => {
            if ortho.is_some() {
                return Err(format!(
                    "{ctx}: ortho_height is not allowed when projection='perspective'"
                ));
            }
            match fov {
                Some(a) if a.is_finite() && a > 0.0 && a < 180.0 => {
                    let scale = h_px * 0.5 / (a.to_radians() * 0.5).tan();
                    if !scale.is_finite() || scale <= 0.0 {
                        return Err(format!(
                            "{ctx}: fov_y_degrees {a} produces non-finite projection scale"
                        ));
                    }
                    Ok(Some(a))
                }
                Some(a) => Err(format!("{ctx}: fov_y_degrees must be in (0, 180) (got {a})")),
                None if required => Err(format!("{ctx}: perspective camera requires fov_y_degrees")),
                None => Ok(None),
            }
        }
        ProjectionMode::Orthographic => {
            if fov.is_some() {
                return Err(format!(
                    "{ctx}: fov_y_degrees is not allowed when projection='orthographic'"
                ));
            }
            match ortho {
                Some(h) if h.is_finite() && h > 0.0 => {
                    let scale = h_px / h;
                    if !scale.is_finite() || scale <= 0.0 {
                        return Err(format!(
                            "{ctx}: ortho_height {h} produces non-finite projection scale"
                        ));
                    }
                    Ok(Some(h))
                }
                Some(h) => Err(format!("{ctx}: ortho_height must be positive and finite (got {h})")),
                None if required => Err(format!("{ctx}: orthographic camera requires ortho_height")),
                None => Ok(None),
            }
        }
    }
}

fn validate_camera_basis(eye: Vec3, target: Vec3, up: Vec3, frame: u32) -> Result<(), String> {
    let dir = target - eye;
    let up_n = up.normalized();
    if !eye.is_finite() || !target.is_finite() || !up.is_finite() || dir.len_sq() <= 1e-18 {
        return Err(format!(
            "camera frame {frame}: eye and target must be finite and distinct"
        ));
    }
    if !dir.len().is_finite() || up_n.len_sq() <= 0.99 || dir.normalized().cross(up_n).len_sq() <= 1e-8 {
        return Err(format!(
            "camera frame {frame}: up vector must be non-zero and not parallel to the view direction"
        ));
    }
    Ok(())
}

fn make_camera(
    spec: &AnimationSpec,
    eye: Vec3,
    target: Vec3,
    up: Vec3,
    lens: f64,
    frame: u32,
) -> Result<Camera, String> {
    validate_camera_basis(eye, target, up, frame)?;
    let ctx = format!("camera frame {frame}");
    let internal_height = spec.height.saturating_mul(spec.ssaa);
    let (fov_y_degrees, ortho_height) = match spec.camera.projection {
        ProjectionMode::Perspective => {
            let v = validate_projection_pair(
                ProjectionMode::Perspective,
                Some(lens),
                None,
                true,
                internal_height,
                &ctx,
            )?
            .ok_or_else(|| format!("{ctx}: missing fov_y_degrees"))?;
            (Some(v), None)
        }
        ProjectionMode::Orthographic => {
            let v = validate_projection_pair(
                ProjectionMode::Orthographic,
                None,
                Some(lens),
                true,
                internal_height,
                &ctx,
            )?
            .ok_or_else(|| format!("{ctx}: missing ortho_height"))?;
            (None, Some(v))
        }
    };
    Ok(Camera {
        eye: eye.to_array(),
        target: target.to_array(),
        up: up.normalized().to_array(),
        width: spec.width,
        height: spec.height,
        ortho_height,
        fov_y_degrees,
    })
}

fn compile_camera(spec: &AnimationSpec) -> Result<CompiledCamera, String> {
    match (&spec.camera.keyframes, &spec.camera.orbit) {
        (Some(kfs), None) => {
            if kfs.is_empty() {
                return Err("camera.keyframes must contain at least one keyframe".into());
            }
            let path = spec.camera.path.unwrap_or_default();
            let mut eyes = Vec::with_capacity(kfs.len());
            let mut targets = Vec::with_capacity(kfs.len());
            let mut ups = Vec::with_capacity(kfs.len());
            let mut raw_lenses: Vec<Option<f64>> = Vec::with_capacity(kfs.len());
            let mut prev_frame: Option<f64> = None;

            for (i, kf) in kfs.iter().enumerate() {
                if !kf.frame.is_finite() || kf.frame < 0.0 {
                    return Err(format!(
                        "camera keyframe {i}: frame must be finite and >= 0 (got {})",
                        kf.frame
                    ));
                }
                if let Some(pf) = prev_frame {
                    if kf.frame <= pf {
                        return Err(format!(
                            "camera.keyframes must have strictly increasing frame numbers ({} after {pf})",
                            kf.frame
                        ));
                    }
                }
                prev_frame = Some(kf.frame);
                let eye = Vec3::from_array(kf.eye);
                let target = Vec3::from_array(kf.target);
                let up = Vec3::from_array(kf.up);
                validate_camera_basis(eye, target, up, kf.frame as u32)?;
                let ctx = format!("camera keyframe {i}");
                let val = validate_projection_pair(
                    spec.camera.projection,
                    kf.fov_y_degrees,
                    kf.ortho_height,
                    i == 0,
                    spec.height.saturating_mul(spec.ssaa),
                    &ctx,
                )?;
                raw_lenses.push(val);
                eyes.push(Key { frame: kf.frame, value: eye, ease: kf.ease });
                targets.push(Key { frame: kf.frame, value: target, ease: kf.ease });
                ups.push(Key { frame: kf.frame, value: up.normalized(), ease: kf.ease });
            }

            // Compile lens tracks independently per shot (split at camera `Hold` cuts) so a sparse
            // lens key in a later shot never interpolates backward across a hard cut.
            let mut lens_shots: Vec<ShotLensTrack> = Vec::new();
            let mut shot_start = 0usize;
            let mut carried_lens = raw_lenses[0].expect("first keyframe lens validated above");
            while shot_start < kfs.len() {
                let mut shot_end = shot_start;
                while shot_end + 1 < kfs.len() && kfs[shot_end].ease != Easing::Hold {
                    shot_end += 1;
                }
                let mut keys: Vec<Key<f64>> = Vec::new();
                if raw_lenses[shot_start].is_none() {
                    keys.push(Key {
                        frame: kfs[shot_start].frame,
                        value: carried_lens,
                        ease: kfs[shot_start].ease,
                    });
                }
                for j in shot_start..=shot_end {
                    if let Some(v) = raw_lenses[j] {
                        keys.push(Key {
                            frame: kfs[j].frame,
                            value: v,
                            ease: kfs[j].ease,
                        });
                    }
                }
                let default_lens = keys[0].value;
                carried_lens = keys.last().map_or(default_lens, |k| k.value);
                lens_shots.push(ShotLensTrack {
                    start_frame: if shot_start == 0 { 0.0 } else { kfs[shot_start].frame },
                    track: ScalarTrack::new(keys),
                    default_lens,
                });
                shot_start = shot_end + 1;
            }

            Ok(CompiledCamera::Keyframes {
                path,
                eye: Vec3Track::new(eyes),
                target: Vec3Track::new(targets),
                up: Vec3Track::new(ups),
                lens_shots,
            })
        }
        (None, Some(orbit)) => {
            if spec.camera.path.is_some() {
                return Err("camera.path cannot be combined with camera.orbit".into());
            }
            if orbit.ease == Easing::Hold {
                return Err(
                    "camera.orbit does not support ease='hold' (use a single-keyframe camera.keyframes or matching start/end angles for a static camera)"
                        .into(),
                );
            }
            let c0 = Vec3::from_array(orbit.center);
            let c1 = Vec3::from_array(orbit.center_end.unwrap_or(orbit.center));
            let r0 = orbit.radius;
            let r1 = orbit.radius_end.unwrap_or(orbit.radius);
            let az0 = orbit.azimuth_start_deg;
            let az1 = orbit.azimuth_end_deg;
            let el0 = orbit.elevation_deg;
            let el1 = orbit.elevation_end_deg.unwrap_or(orbit.elevation_deg);
            let up = Vec3::from_array(orbit.up);

            if !c0.is_finite() || !c1.is_finite() {
                return Err("camera.orbit center values must be finite".into());
            }
            if !r0.is_finite() || r0 <= 0.0 || !r1.is_finite() || r1 <= 0.0 {
                return Err("camera.orbit radius and radius_end must be positive and finite".into());
            }
            if !az0.is_finite() || !az1.is_finite() {
                return Err("camera.orbit azimuth values must be finite".into());
            }
            if !el0.is_finite()
                || !el1.is_finite()
                || el0.abs() >= 89.9
                || el1.abs() >= 89.9
            {
                return Err(
                    "camera.orbit elevation_deg and elevation_end_deg must stay within (-89.9, 89.9)"
                        .into(),
                );
            }
            let lens = validate_projection_pair(
                spec.camera.projection,
                orbit.fov_y_degrees,
                orbit.ortho_height,
                true,
                spec.height.saturating_mul(spec.ssaa),
                "camera.orbit",
            )?
            .ok_or_else(|| "camera.orbit missing projection parameter".to_string())?;

            let denom = if orbit.loop_seamless {
                f64::from(spec.frames)
            } else {
                f64::from(spec.frames.saturating_sub(1).max(1))
            };
            Ok(CompiledCamera::Orbit {
                c0,
                c1,
                r0,
                r1,
                az0,
                az1,
                el0,
                el1,
                up,
                lens,
                ease: orbit.ease,
                denom,
                total_frames: spec.frames,
            })
        }
        (Some(_), Some(_)) => Err("camera must specify either keyframes or orbit, not both".into()),
        (None, None) => Err("camera must specify either keyframes or orbit".into()),
    }
}

fn compute_shot_segments(spec: &AnimationSpec) -> Vec<(u32, u32)> {
    let total = spec.frames;
    let Some(ref kfs) = spec.camera.keyframes else {
        return vec![(0, total)];
    };
    let mut cuts: Vec<u32> = Vec::new();
    for pair in kfs.windows(2) {
        if pair[0].ease == Easing::Hold {
            let cut_start = pair[1].frame.ceil().clamp(0.0, f64::from(total)) as u32;
            if cut_start > 0 && cut_start < total && cuts.last().copied() != Some(cut_start) {
                cuts.push(cut_start);
            }
        }
    }
    let mut segments = Vec::with_capacity(cuts.len() + 1);
    let mut start = 0u32;
    for c in cuts {
        if c > start {
            segments.push((start, c));
            start = c;
        }
    }
    if start < total {
        segments.push((start, total));
    }
    segments
}

fn compute_depth_range(
    parts: &[PreparedPart],
    tracks: &[CompiledTrack],
    camera: &CompiledCamera,
    spec: &AnimationSpec,
    start_frame: u32,
    end_frame_excl: u32,
) -> Result<(f64, f64), String> {
    let mut acc = DepthBoundsAcc { lo: f64::INFINITY, hi: f64::NEG_INFINITY, crosses_camera: false };
    let mut min_target_dist = f64::INFINITY;
    let aspect = spec.width as f64 / spec.height as f64;

    for fi in start_frame..end_frame_excl {
        let cam = camera.sample(spec, fi)?;
        let eye = Vec3::from_array(cam.eye);
        let dir = Vec3::from_array(cam.target) - eye;
        let dist = dir.len();
        min_target_dist = min_target_dist.min(dist);
        let fwd = dir / dist;
        let up_in = Vec3::from_array(cam.up).normalized();
        let right = fwd.cross(up_in).normalized();
        let up = right.cross(fwd).normalized();
        let bounds = match (cam.fov_y_degrees, cam.ortho_height) {
            (Some(fov), None) => {
                let tan_y = (fov.to_radians() * 0.5).tan();
                FrustumBounds::Perspective { tan_x: tan_y * aspect, tan_y }
            }
            (None, Some(ortho_h)) => {
                let half_h = 0.5 * ortho_h;
                FrustumBounds::Ortho { half_w: half_h * aspect, half_h }
            }
            _ => {
                return Err(format!("camera frame {fi}: missing projection parameter"));
            }
        };
        let frustum = CameraFrustum { eye, right, up, fwd, bounds };

        let ff = f64::from(fi);
        let world = eval_world_tracks_checked(tracks, ff)?;
        validate_part_bounds(parts, &world, ff)?;

        for part in parts {
            match part.track {
                Some(ti) => {
                    let (xform, visible) = world[ti];
                    if visible {
                        xform.extend_frustum_depth_bounds(part.aabb, &frustum, &mut acc);
                    }
                }
                None => {
                    part.base_xform
                        .extend_frustum_depth_bounds(part.aabb, &frustum, &mut acc);
                }
            }
        }
    }

    if !acc.hi.is_finite() || !min_target_dist.is_finite() {
        return Ok((0.1, 10.0));
    }
    // Bound automatic near strictly by the nearest positive visible geometry so a distant look
    // target never clips foreground actors, while keeping a tight near plane when any in-frustum
    // object crosses the camera plane.
    let positive_near = acc.lo.is_finite().then(|| (acc.lo * 0.95).max(1e-6));
    let near = if acc.crosses_camera {
        let cross_near = (min_target_dist * 1e-4).clamp(1e-6, 1e-3);
        positive_near.map_or(cross_near, |p| cross_near.min(p))
    } else {
        positive_near.unwrap_or_else(|| (min_target_dist * 1e-4).clamp(1e-6, 1e-3))
    };
    let far = (acc.hi * 1.05).max(near + 0.1);
    validate_explicit_depth_range(near, far, spec.camera.projection)?;
    Ok((near, far))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sculta_core::mesh::{Material, Pivot};
    use sculta_core::primitives::{make_box, make_cylinder, make_sphere};

    fn two_part_scene() -> Scene {
        let mut scene = Scene::new();
        let base = make_box(1.0, 1.0, 1.0, 1);
        let mut arm = make_box(0.2, 1.0, 0.2, 2);
        // Extend arm from y = 0..1 with hinge pivot at (0, 0, 0.5).
        arm.translate(Vec3::new(0.0, 0.5, 0.5));
        arm.pivot = Some(Pivot::Point([0.0, 0.0, 0.5]));
        scene.set_part("base", base).expect("add base");
        scene.set_part("arm", arm).expect("add arm");
        scene
    }

    #[test]
    fn rest_relative_hierarchy_hinges_around_pivot_and_inherits_parent() {
        let scene = two_part_scene();
        let spec: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24,
                "frames": 3,
                "width": 64,
                "height": 64,
                "camera": {
                    "orbit": { "center": [0, 0, 0], "radius": 6, "fov_y_degrees": 40 }
                },
                "tracks": {
                    "root": {
                        "empty": true,
                        "pivot": [0, 0, 0],
                        "keyframes": [
                            { "frame": 0, "translate": [0, 0, 0] },
                            { "frame": 2, "translate": [2, 0, 0] }
                        ]
                    },
                    "base": { "parent": "root" },
                    "arm": {
                        "parent": "base",
                        "keyframes": [
                            { "frame": 0, "rotate_deg": [0, 0, 0] },
                            { "frame": 2, "rotate_deg": [0, 0, 90] }
                        ]
                    }
                }
            }"#,
        )
        .expect("parse spec");

        let prepared = PreparedScene::from_scene(&scene, spec).expect("prepare");
        let pose0 = prepared.pose_mesh(0).expect("pose 0");
        let rest_arm = scene.get_part("arm").expect("arm");
        for (a, b) in pose0.verts.iter().take(rest_arm.verts.len()).zip(&rest_arm.verts) {
            assert!((*a - *b).len() < 1e-9, "{a:?} vs {b:?}");
        }

        let pose2 = prepared.pose_mesh(2).expect("pose 2");
        let mut bb = Aabb::empty();
        for &v in pose2.verts.iter().take(rest_arm.verts.len()) {
            bb.include(v);
        }
        assert!((bb.min.x - 1.0).abs() < 1e-6, "{bb:?}");
        assert!((bb.max.x - 2.0).abs() < 1e-6, "{bb:?}");
        assert!((bb.min.y + 0.1).abs() < 1e-6, "{bb:?}");
        assert!((bb.max.y - 0.1).abs() < 1e-6, "{bb:?}");
        assert!((bb.min.z - 0.4).abs() < 1e-6, "{bb:?}");
        assert!((bb.max.z - 0.6).abs() < 1e-6, "{bb:?}");
    }

    #[test]
    fn unanimated_scene_part_parent_matches_explicit_identity_track() {
        let scene = two_part_scene();
        let implicit: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 3, "width": 48, "height": 48,
                "camera": { "orbit": { "center": [0, 0, 0], "radius": 6, "fov_y_degrees": 40 } },
                "tracks": {
                    "arm": {
                        "parent": "base",
                        "keyframes": [
                            { "frame": 0, "rotate_deg": [0, 0, 0] },
                            { "frame": 2, "rotate_deg": [0, 0, 45] }
                        ]
                    }
                }
            }"#,
        )
        .expect("parse");
        let explicit: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 3, "width": 48, "height": 48,
                "camera": { "orbit": { "center": [0, 0, 0], "radius": 6, "fov_y_degrees": 40 } },
                "tracks": {
                    "base": {},
                    "arm": {
                        "parent": "base",
                        "keyframes": [
                            { "frame": 0, "rotate_deg": [0, 0, 0] },
                            { "frame": 2, "rotate_deg": [0, 0, 45] }
                        ]
                    }
                }
            }"#,
        )
        .expect("parse");
        let p1 = PreparedScene::from_scene(&scene, implicit).expect("p1");
        let p2 = PreparedScene::from_scene(&scene, explicit).expect("p2");
        assert_eq!(p1.render_frame_rgb(1).unwrap(), p2.render_frame_rgb(1).unwrap());
    }

    #[test]
    fn automatic_depth_preserves_camera_plane_crossing_painted_rail_and_close_foreground() {
        // Upstream clipped-paint rail fixture crossing the camera plane.
        let mut scene = Scene::new();
        let mut rail = make_box(0.4, 8.0, 0.4, 1);
        for f in &mut rail.faces {
            f.colors = vec![[1.0, 0.0, 0.0, 1.0]; f.verts.len()];
        }
        rail.translate(Vec3::new(0.0, 2.0, -0.5));
        scene.set_part("rail", rail).expect("add rail");

        let spec: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 1, "width": 96, "height": 64,
                "camera": {
                    "keyframes": [
                        { "frame": 0, "eye": [0, 0, 0], "target": [0, 10, 0], "fov_y_degrees": 60 }
                    ]
                }
            }"#,
        )
        .expect("parse");
        let prep = PreparedScene::from_scene(&scene, spec).expect("prepare");
        let (near, _) = prep.depth_range_at(0).expect("depth");
        assert!(near <= 0.01, "camera-crossing rail must keep conservative near plane (got {near})");
        let rgb = prep.render_frame_rgb(0).expect("render");
        let count_red = |buf: &[u8]| {
            buf.chunks_exact(3)
                .filter(|px| {
                    u16::from(px[0]) > 100
                        && u16::from(px[0]) > u16::from(px[1]) + 50
                        && u16::from(px[0]) > u16::from(px[2]) + 50
                })
                .count()
        };
        let red_pixels = count_red(&rgb);
        assert!(red_pixels > 50, "painted rail was clipped (red_pixels={red_pixels})");

        // Negative control: background-only frame must count 0 red pixels (no u8 wrapping).
        let bg_only = [246u8, 248, 252].repeat(96 * 64);
        assert_eq!(count_red(&bg_only), 0);

        // Close foreground box at d=0.1 must render identically whether target is at 10 or 10000.
        let mut fg_scene = Scene::new();
        let mut near_box = make_box(0.04, 0.04, 0.04, 1);
        near_box.translate(Vec3::new(0.0, 0.1, 0.0));
        fg_scene.set_part("fg", near_box).expect("add fg");
        let fg_near_spec: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 1, "width": 64, "height": 64,
                "background": { "top": [250, 250, 250], "bottom": [250, 250, 250] },
                "camera": {
                    "keyframes": [
                        { "frame": 0, "eye": [0, 0, 0], "target": [0, 10, 0], "fov_y_degrees": 60 }
                    ]
                }
            }"#,
        )
        .expect("parse");
        let fg_far_spec: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 1, "width": 64, "height": 64,
                "background": { "top": [250, 250, 250], "bottom": [250, 250, 250] },
                "camera": {
                    "keyframes": [
                        { "frame": 0, "eye": [0, 0, 0], "target": [0, 10000, 0], "fov_y_degrees": 60 }
                    ]
                }
            }"#,
        )
        .expect("parse");
        let fg_prep1 = PreparedScene::from_scene(&fg_scene, fg_near_spec).expect("prepare fg1");
        let fg_prep2 = PreparedScene::from_scene(&fg_scene, fg_far_spec).expect("prepare fg2");
        let fg_rgb1 = fg_prep1.render_frame_rgb(0).expect("render fg1");
        let fg_rgb2 = fg_prep2.render_frame_rgb(0).expect("render fg2");
        assert_eq!(fg_rgb1, fg_rgb2, "distant look target must not clip foreground box");
        let non_bg = fg_rgb2.chunks_exact(3).filter(|px| *px != [250, 250, 250]).count();
        assert!(non_bg > 50, "foreground box at d=0.1 was clipped (non_bg={non_bg})");
    }

    #[test]
    fn offscreen_visibility_toggle_does_not_alter_smooth_sphere_or_unmaterialed_box() {
        let mut scene = Scene::new();
        let mut sphere = make_sphere(0.8, 20, 14, 1);
        sphere.smooth_angle_deg = Some(60.0);
        let mut flat_box = make_box(0.6, 0.6, 0.6, 2);
        flat_box.translate(Vec3::new(1.5, 0.0, 0.0));
        let mut offscreen_mat = make_box(0.5, 0.5, 0.5, 3);
        offscreen_mat.smooth_angle_deg = None;
        offscreen_mat.materials.push(Material {
            name: "red".into(),
            color: [0.9, 0.1, 0.1, 1.0],
            ..Default::default()
        });
        for f in &mut offscreen_mat.faces {
            f.mat_id = 0;
        }
        offscreen_mat.translate(Vec3::new(40.0, 0.0, 0.0));

        // Alphabetically "aaa_offscreen" sorts before "box" and "sphere".
        scene.set_part("aaa_offscreen", offscreen_mat).expect("offscreen");
        scene.set_part("box", flat_box).expect("box");
        scene.set_part("sphere", sphere).expect("sphere");

        let spec: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 2, "width": 96, "height": 96,
                "depth_range": [1.0, 10.0],
                "camera": {
                    "keyframes": [
                        { "frame": 0, "eye": [0.7, -5.0, 0.3], "target": [0.7, 0.0, 0.0], "fov_y_degrees": 45 }
                    ]
                },
                "tracks": {
                    "aaa_offscreen": {
                        "keyframes": [
                            { "frame": 0, "visible": true },
                            { "frame": 1, "visible": false }
                        ]
                    }
                }
            }"#,
        )
        .expect("parse");
        let prep = PreparedScene::from_scene(&scene, spec).expect("prepare");
        assert_eq!(
            prep.render_frame_rgb(0).unwrap(),
            prep.render_frame_rgb(1).unwrap(),
            "toggling offscreen part must change 0 pixels"
        );
    }

    #[test]
    fn rejects_zero_scale_zero_crossing_interpolation_and_transform_overflow() {
        let scene = two_part_scene();
        let zero_key: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 2, "width": 32, "height": 32,
                "camera": { "orbit": { "center": [0, 0, 0], "radius": 5, "fov_y_degrees": 45 } },
                "tracks": { "base": { "keyframes": [{ "frame": 0, "scale": [0, 1, 1] }] } }
            }"#,
        )
        .expect("parse");
        assert!(PreparedScene::from_scene(&scene, zero_key).is_err());

        let sign_flip: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 3, "width": 32, "height": 32,
                "camera": { "orbit": { "center": [0, 0, 0], "radius": 5, "fov_y_degrees": 45 } },
                "tracks": {
                    "base": {
                        "keyframes": [
                            { "frame": 0, "scale": [1, 1, 1] },
                            { "frame": 2, "scale": [-1, 1, 1] }
                        ]
                    }
                }
            }"#,
        )
        .expect("parse");
        let err = PreparedScene::from_scene(&scene, sign_flip)
            .expect_err("interpolated zero-crossing scale must fail");
        assert!(err.contains("zero"), "{err}");

        // Fractional zero-crossing at frame 1.5 (0 -> 3) must also be rejected.
        let sign_flip_frac: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 4, "width": 32, "height": 32,
                "camera": { "orbit": { "center": [0, 0, 0], "radius": 5, "fov_y_degrees": 45 } },
                "tracks": {
                    "base": {
                        "keyframes": [
                            { "frame": 0, "scale": [1, 1, 1] },
                            { "frame": 3, "scale": [-1, 1, 1] }
                        ]
                    }
                }
            }"#,
        )
        .expect("parse");
        let err = PreparedScene::from_scene(&scene, sign_flip_frac)
            .expect_err("fractional zero-crossing scale must fail");
        assert!(err.contains("crosses zero"), "{err}");

        // Well-conditioned small uniform scale on a huge box must be accepted (scale-invariant check).
        let mut big_scene = Scene::new();
        big_scene.set_part("giant", make_box(20_000.0, 20_000.0, 20_000.0, 1)).expect("giant");
        let tiny_uniform: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 1, "width": 32, "height": 32,
                "camera": { "orbit": { "center": [0, 0, 0], "radius": 5, "fov_y_degrees": 45 } },
                "tracks": {
                    "giant": { "keyframes": [{ "frame": 0, "scale": [0.00005, 0.00005, 0.00005] }] }
                }
            }"#,
        )
        .expect("parse");
        assert!(PreparedScene::from_scene(&big_scene, tiny_uniform).is_ok());

        let overflow: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 1, "width": 32, "height": 32,
                "camera": { "orbit": { "center": [0, 0, 0], "radius": 5, "fov_y_degrees": 45 } },
                "tracks": {
                    "root": { "empty": true, "pivot": [0,0,0], "keyframes": [{ "frame": 0, "scale": [1e200, 1, 1] }] },
                    "base": { "parent": "root", "keyframes": [{ "frame": 0, "scale": [1e200, 1, 1] }] }
                }
            }"#,
        )
        .expect("parse");
        assert!(PreparedScene::from_scene(&scene, overflow).is_err());
    }

    #[test]
    fn large_quaternions_normalize_without_overflow_and_pose_clears_analytic_surfaces() {
        let mut scene = Scene::new();
        let cyl = make_cylinder(0.5, 1.0, 24, 1);
        let static_sphere = make_sphere(0.4, 16, 10, 2);
        assert!(!cyl.surfaces.is_empty(), "cylinder starts with analytic surface metadata");
        let cyl_faces = cyl.faces.len();
        scene.set_part("cyl", cyl).expect("add cyl");
        scene.set_part("static_sphere", static_sphere).expect("add sphere");

        let spec_big: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 1, "width": 48, "height": 48,
                "camera": { "orbit": { "center": [0, 0, 0], "radius": 4, "fov_y_degrees": 45 } },
                "tracks": {
                    "cyl": { "keyframes": [{ "frame": 0, "rotate_quat": [0, 0, 1e250, 1e250], "translate": [1, 0, 0] }] }
                }
            }"#,
        )
        .expect("parse");
        let spec_unit: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 1, "width": 48, "height": 48,
                "camera": { "orbit": { "center": [0, 0, 0], "radius": 4, "fov_y_degrees": 45 } },
                "tracks": {
                    "cyl": { "keyframes": [{ "frame": 0, "rotate_quat": [0, 0, 1, 1], "translate": [1, 0, 0] }] }
                }
            }"#,
        )
        .expect("parse");
        let p_big = PreparedScene::from_scene(&scene, spec_big).expect("big");
        let p_unit = PreparedScene::from_scene(&scene, spec_unit).expect("unit");
        assert_eq!(p_big.render_frame_rgb(0).unwrap(), p_unit.render_frame_rgb(0).unwrap());
        let posed = p_big.pose_mesh(0).expect("pose");
        // Every transformed cylinder face must have cleared its Face.surface reference so
        // appending the stationary sphere cannot alias stale surface indices.
        for f in posed.faces.iter().take(cyl_faces) {
            assert!(f.surface.is_none(), "transformed face retained stale surface ref: {:?}", f.surface);
        }
    }

    #[test]
    fn sparse_lens_holds_across_camera_cut_and_catmull_rom_smooth_keeps_interior_velocity() {
        let scene = two_part_scene();
        let hold_lens: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 6, "width": 64, "height": 64,
                "camera": {
                    "keyframes": [
                        { "frame": 0, "eye": [0, -5, 0], "target": [0, 0, 0], "fov_y_degrees": 30 },
                        { "frame": 1, "eye": [0, -5, 0], "target": [0, 0, 0], "ease": "hold" },
                        { "frame": 5, "eye": [0, -5, 0], "target": [0, 0, 0], "fov_y_degrees": 90 }
                    ]
                }
            }"#,
        )
        .expect("parse");
        let prep = PreparedScene::from_scene(&scene, hold_lens).expect("prepare");
        for f in 0..5 {
            assert_eq!(prep.camera_at(f).unwrap().fov_y_degrees, Some(30.0), "frame {f}");
        }
        assert_eq!(prep.camera_at(5).unwrap().fov_y_degrees, Some(90.0));

        // Catmull-Rom + Smooth on equally spaced linear waypoints maintains steady interior velocity.
        let cr_smooth: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 7, "width": 64, "height": 64,
                "camera": {
                    "path": "catmull_rom",
                    "keyframes": [
                        { "frame": 0, "eye": [0, -5, 0], "target": [0, 0, 0], "fov_y_degrees": 45, "ease": "smooth" },
                        { "frame": 2, "eye": [2, -5, 0], "target": [2, 0, 0], "ease": "smooth" },
                        { "frame": 4, "eye": [4, -5, 0], "target": [4, 0, 0], "ease": "smooth" },
                        { "frame": 6, "eye": [6, -5, 0], "target": [6, 0, 0] }
                    ]
                }
            }"#,
        )
        .expect("parse");
        let cr_prep = PreparedScene::from_scene(&scene, cr_smooth).expect("prepare cr");
        let xs: Vec<f64> = (0..7).map(|f| cr_prep.camera_at(f).unwrap().eye[0]).collect();
        for (i, w) in xs.windows(2).enumerate() {
            assert!((w[1] - w[0] - 1.0).abs() < 1e-6, "step {i} stalled: {xs:?}");
        }

        // Catmull-Rom + Smooth across unequal intervals [0, 5, 25] preserves smooth C1 velocity
        // across frame 5 instead of dropping 4x abruptly.
        let cr_unequal: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 26, "width": 64, "height": 64,
                "camera": {
                    "path": "catmull_rom",
                    "keyframes": [
                        { "frame": 0, "eye": [0, -5, 0], "target": [0, 0, 0], "fov_y_degrees": 45, "ease": "smooth" },
                        { "frame": 5, "eye": [10, -5, 0], "target": [10, 0, 0], "ease": "smooth" },
                        { "frame": 25, "eye": [20, -5, 0], "target": [20, 0, 0] }
                    ]
                }
            }"#,
        )
        .expect("parse");
        let cr_u = PreparedScene::from_scene(&scene, cr_unequal).expect("prepare unequal");
        let x4 = cr_u.camera_at(4).unwrap().eye[0];
        let x5 = cr_u.camera_at(5).unwrap().eye[0];
        let x6 = cr_u.camera_at(6).unwrap().eye[0];
        let v_in = x5 - x4;
        let v_out = x6 - x5;
        assert!(
            (v_in / v_out) < 1.3 && (v_out / v_in) < 1.3,
            "velocity jumped across unequal waypoint: v_in={v_in}, v_out={v_out}"
        );

        // Orbit with ease='hold' is rejected explicitly.
        let orbit_hold: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 3, "width": 32, "height": 32,
                "camera": {
                    "orbit": { "center": [0, 0, 0], "radius": 5, "ease": "hold", "fov_y_degrees": 45 }
                }
            }"#,
        )
        .expect("parse");
        assert!(PreparedScene::from_scene(&scene, orbit_hold).is_err());
    }

    #[test]
    fn orthographic_offscreen_far_box_does_not_pollute_shot_depth_or_expose_hidden_edges() {
        let mut scene = Scene::new();
        let mut wall = make_box(8.0, 0.2, 5.0, 1);
        wall.translate(Vec3::new(0.0, 5.0, 0.0));
        let mut offscreen = make_box(1.0, 1.0, 1.0, 2);
        offscreen.translate(Vec3::new(100.0, 10_000.0, 0.0));
        scene.set_part("wall", wall).expect("wall");
        scene.set_part("offscreen", offscreen).expect("offscreen");

        let spec: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 1, "width": 96, "height": 64,
                "camera": {
                    "projection": "orthographic",
                    "keyframes": [
                        { "frame": 0, "eye": [0, 0, 0], "target": [0, 5, 0], "ortho_height": 4.0 }
                    ]
                }
            }"#,
        )
        .expect("parse");
        let prep1 = PreparedScene::from_scene(&scene, spec.clone()).expect("prep1");
        assert!(
            prep1.depth_range_at(0).unwrap().1 < 20.0,
            "offscreen far box polluted depth: {:?}",
            prep1.depth_range_at(0)
        );

        let mut hidden = make_box(2.0, 0.5, 2.0, 3);
        hidden.translate(Vec3::new(0.0, 7.0, 0.0));
        scene.set_part("hidden", hidden).expect("hidden");
        let prep2 = PreparedScene::from_scene(&scene, spec).expect("prep2");
        assert_eq!(prep1.render_frame_rgb(0).unwrap(), prep2.render_frame_rgb(0).unwrap());
    }

    #[test]
    fn sparse_channels_euler_slerp_orbit_smooth_and_negative_scale() {
        let scene = two_part_scene();
        let spec: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 5, "width": 40, "height": 30, "ssaa": 2,
                "camera": {
                    "orbit": {
                        "center": [0, 0, 0], "radius": 5,
                        "azimuth_start_deg": 0, "azimuth_end_deg": 360,
                        "elevation_deg": 0, "loop_seamless": true, "fov_y_degrees": 45
                    }
                },
                "tracks": {
                    "base": {
                        "keyframes": [
                            { "frame": 0, "translate": [0, 0, 0], "scale": [-1, 1, 1] },
                            { "frame": 2, "rotate_deg": [0, 0, 90] },
                            { "frame": 4, "translate": [4, 0, 0], "rotate_deg": [0, 0, 0] }
                        ]
                    },
                    "arm": { "parent": "base", "keyframes": [{ "frame": 0, "visible": false }] }
                }
            }"#,
        )
        .expect("parse");
        let prep = PreparedScene::from_scene(&scene, spec).expect("prepare");
        let c0 = prep.camera_at(0).unwrap();
        assert!(c0.eye[0].abs() < 1e-9 && (c0.eye[1] + 5.0).abs() < 1e-9);
        let pose0 = prep.pose_mesh(0).unwrap();
        assert!(pose0.signed_volume() > 0.0, "negative scale flips winding");
        let world2 = eval_world_tracks_checked(&prep.tracks, 2.0).unwrap();
        assert!((world2[0].0.translation.x - 2.0).abs() < 1e-9);
        assert_eq!(prep.render_frame_rgb(0).unwrap().len(), 40 * 30 * 3);

        // Multi-turn Euler vs shortest-arc SLERP + PCHIP Smooth monotonicity.
        let keys_euler = RotationChannel::Euler(Vec3Track::new(vec![
            Key { frame: 0.0, value: Vec3::ZERO, ease: Easing::Linear },
            Key { frame: 4.0, value: Vec3::new(0.0, 0.0, 720.0), ease: Easing::Linear },
        ]));
        let p_euler = Vec3::X.mul_mat3(&sample_rotation(&keys_euler, 1.0));
        assert!((p_euler - Vec3::new(-1.0, 0.0, 0.0)).len() < 1e-9);

        let q0 = mat3_to_quat(&Vec3::euler_xyz_deg_matrix(0.0, 0.0, 10.0));
        let q1 = mat3_to_quat(&Vec3::euler_xyz_deg_matrix(0.0, 0.0, 350.0));
        let keys_slerp = RotationChannel::Slerp(QuatTrack::new(vec![
            Key { frame: 0.0, value: q0, ease: Easing::Linear },
            Key { frame: 2.0, value: q1, ease: Easing::Linear },
        ]));
        let p_slerp = Vec3::X.mul_mat3(&sample_rotation(&keys_slerp, 1.0));
        assert!((p_slerp - Vec3::X).len() < 1e-6);

        let smooth_peak = ScalarTrack::new(vec![
            Key { frame: 0.0, value: 0.0, ease: Easing::Smooth },
            Key { frame: 4.0, value: 10.0, ease: Easing::Smooth },
            Key { frame: 8.0, value: 0.0, ease: Easing::Smooth },
        ]);
        for i in 0..=80 {
            let v = smooth_peak.sample(f64::from(i) * 0.1, 0.0);
            assert!((-1e-9..=10.0 + 1e-9).contains(&v), "overshoot at {i}: {v}");
        }
    }

    #[test]
    fn ranged_preparation_omits_uncomputed_shots_and_dry_run_rejects_ssaa_and_overflow() {
        let scene = two_part_scene();
        let two_shot: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 4, "width": 64, "height": 64,
                "camera": {
                    "keyframes": [
                        { "frame": 0, "eye": [0, -4, 0], "target": [0, 0, 0], "fov_y_degrees": 45, "ease": "hold" },
                        { "frame": 2, "eye": [0, -40, 0], "target": [0, 0, 0], "fov_y_degrees": 45 }
                    ]
                }
            }"#,
        )
        .expect("parse");
        let ranged = PreparedScene::from_scene_for_range(&scene, two_shot, Some((0, 1)))
            .expect("prepare ranged");
        let shots = ranged.shot_depth_ranges();
        assert_eq!(shots.len(), 1, "unprepared shot must not publish fabricated range: {shots:?}");
        assert_eq!((shots[0].0, shots[0].1), (0, 2));
        // Rendering frame 2 lazily computes the real shot-1 range around d=40 rather than (0.1, 10.0).
        let (n2, f2) = ranged.depth_range_at(2).expect("lazy depth");
        assert!(n2 > 30.0 && f2 > 40.0, "expected real shot-1 range, got ({n2}, {f2})");

        // Supersampled projection scale overflow caught at prepare time (dry-run).
        let ssaa_ortho_overflow: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 1, "width": 96, "height": 96, "ssaa": 2,
                "camera": {
                    "projection": "orthographic",
                    "keyframes": [
                        { "frame": 0, "eye": [0, -5, 0], "target": [0, 0, 0], "ortho_height": 8e-307 }
                    ]
                }
            }"#,
        )
        .expect("parse");
        assert!(PreparedScene::from_scene(&scene, ssaa_ortho_overflow).is_err());

        // Huge translation overflowing automatic far padding is rejected at prepare time.
        let far_overflow: AnimationSpec = serde_json::from_str(
            r#"{
                "fps": 24, "frames": 1, "width": 64, "height": 64,
                "camera": {
                    "keyframes": [
                        { "frame": 0, "eye": [0, -5, 0], "target": [0, 0, 0], "fov_y_degrees": 45 }
                    ]
                },
                "tracks": {
                    "base": { "keyframes": [{ "frame": 0, "translate": [0, 1.75e308, 0] }] }
                }
            }"#,
        )
        .expect("parse");
        assert!(PreparedScene::from_scene(&scene, far_overflow).is_err());
    }
}
