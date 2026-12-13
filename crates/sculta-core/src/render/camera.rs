use super::{OrthoCam, PolyMesh, Vec3};
use serde::Deserialize;
use std::collections::HashMap;

/// Maximum width or height accepted by legacy single-frame `sculta render --camera`.
pub const LEGACY_MAX_CAMERA_DIM: usize = 2048;

/// Maximum output width or height accepted by animation / explicit-option camera rendering.
pub const MAX_CAMERA_DIM: usize = 4096;

/// Upper bound on total rasterized pixels (after supersampling) for a single frame buffer.
pub const MAX_RENDER_PIXELS: usize = 7680 * 4320;

/// One frame of a camera path, in Sculta's right-handed Z-up scene coordinates.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub width: usize,
    pub height: usize,
    pub ortho_height: Option<f64>,
    pub fov_y_degrees: Option<f64>,
}

pub(super) struct Frame {
    pub axes: OrthoCam,
    pub eye: Vec3,
    center: [f64; 2],
    pub scale: f64,
    pub perspective: bool,
    pub near: f64,
    pub far: Option<f64>,
    depth_origin: f64,
    pub depth_span: f64,
}

impl Frame {
    pub fn new(camera: &Camera, mesh: &PolyMesh) -> Result<Self, String> {
        Self::new_for_parts_with_options(camera, &[mesh], None, LEGACY_MAX_CAMERA_DIM)
    }

    pub fn new_for_parts_with_options(
        camera: &Camera,
        parts: &[&PolyMesh],
        depth_range: Option<(f64, f64)>,
        max_dim: usize,
    ) -> Result<Self, String> {
        if !(1..=max_dim).contains(&camera.width) || !(1..=max_dim).contains(&camera.height) {
            return Err(format!("camera width and height must each be in 1..={max_dim}"));
        }
        let pixels = camera
            .width
            .checked_mul(camera.height)
            .ok_or_else(|| "camera pixel dimensions overflow".to_string())?;
        if pixels > MAX_RENDER_PIXELS {
            return Err(format!(
                "render frame {}x{} ({pixels} px) exceeds maximum pixel budget ({MAX_RENDER_PIXELS} px)",
                camera.width, camera.height
            ));
        }
        let eye = Vec3::from_array(camera.eye);
        let direction = Vec3::from_array(camera.target) - eye;
        let axes = OrthoCam::from_dir(direction, Vec3::from_array(camera.up).normalized());
        if !eye.is_finite() || axes.right.len_sq() < 0.99 || !direction.len().is_finite() {
            return Err("eye, target and up must define a finite camera frame".into());
        }
        let height = camera.height as f64;
        let (scale, perspective) = match (camera.ortho_height, camera.fov_y_degrees) {
            (Some(h), None) if h.is_finite() && h > 0.0 => (height / h, false),
            (None, Some(a)) if a.is_finite() && a > 0.0 && a < 180.0 => {
                (height * 0.5 / (a.to_radians() * 0.5).tan(), true)
            }
            _ => {
                return Err("supply one positive ortho_height or fov_y_degrees in (0, 180)".into())
            }
        };
        if !scale.is_finite() || scale <= 0.0 {
            return Err("camera projection parameters produce a non-finite scale".into());
        }
        let (near, far_clip, mut lo, mut hi) = if let Some((near, far)) = depth_range {
            if !near.is_finite() || !far.is_finite() || near <= 0.0 || far <= near {
                return Err(format!(
                    "depth_range must satisfy 0 < near < far with finite values (got [{near}, {far}])"
                ));
            }
            (near, Some(far), near, far)
        } else {
            let near = (direction.len() * 1e-4).max(1e-9);
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for mesh in parts {
                for &p in &mesh.verts {
                    let d = (p - eye).dot(axes.fwd).max(near);
                    lo = lo.min(d);
                    hi = hi.max(d);
                }
            }
            if !lo.is_finite() || !hi.is_finite() {
                lo = near;
                hi = near + 1.0;
            }
            (near, None, lo, hi)
        };
        if perspective {
            // Negative reciprocal eye distance interpolates linearly on screen.
            lo = -1.0 / lo;
            hi = -1.0 / hi;
        }
        if !lo.is_finite() || !hi.is_finite() {
            return Err("camera depth bounds overflow floating-point range".into());
        }
        let raw_span = hi - lo;
        if !raw_span.is_finite() || (far_clip.is_some() && raw_span <= 0.0) {
            return Err("depth_range collapses in floating-point depth precision".into());
        }
        Ok(Self {
            axes,
            eye,
            center: [camera.width as f64 * 0.5, height * 0.5],
            scale,
            perspective,
            near,
            far: far_clip,
            // Put the far plane at zero in perspective. When a face crosses the
            // near plane, visible depths otherwise cluster near 1 and rounding
            // can swallow small steps across a scanline. Depth differences
            // and the less-than comparison keep the same scale and direction.
            depth_origin: if perspective { hi } else { lo },
            depth_span: raw_span.max(1e-12),
        })
    }

    pub fn distance(&self, p: Vec3) -> f64 {
        (p - self.eye).dot(self.axes.fwd)
    }

    // Invert the perspective mapping at a projected corner. With the far plane
    // at zero, both terms have the same sign, even across a large depth range.
    pub fn reciprocal_distance(&self, depth: f32) -> f64 {
        debug_assert!(self.perspective);
        -(f64::from(depth) * self.depth_span + self.depth_origin)
    }

    pub fn buffer_depth(&self, d: f64) -> f64 {
        if !d.is_finite() {
            let z = if self.perspective { 0.0 } else { d };
            return (z - self.depth_origin) / self.depth_span;
        }
        let clamped_d = if self.perspective { d.max(self.near) } else { d };
        let z = if self.perspective { -1.0 / clamped_d } else { clamped_d };
        (z - self.depth_origin) / self.depth_span
    }

    pub fn project(&self, p: Vec3) -> [f64; 3] {
        let offset = p - self.eye;
        let d = offset.dot(self.axes.fwd);
        let s = if self.perspective {
            self.scale / d
        } else {
            self.scale
        };
        [
            self.center[0] + offset.dot(self.axes.right) * s,
            self.center[1] - offset.dot(self.axes.up) * s,
            d,
        ]
    }

    // Clip against the near plane (and optional far plane when an explicit depth_range is active).
    // Keep shared intersections indexed so the feature-edge pass does not outline triangle boundaries.
    pub fn clip(&self, mesh: &PolyMesh) -> Option<PolyMesh> {
        let all_inside = mesh.verts.iter().all(|&p| {
            let d = self.distance(p);
            d >= self.near && self.far.is_none_or(|far| d <= far)
        });
        if all_inside {
            return None;
        }
        let mut out = PolyMesh::new();
        out.materials = mesh.materials.clone();
        out.smooth_angle_deg = mesh.smooth_angle_deg;
        out.weighted_normals = mesh.weighted_normals;
        out.verts = mesh.verts.clone();
        let mut near_intersections: HashMap<(usize, usize), usize> = HashMap::new();
        let mut far_intersections: HashMap<(usize, usize), usize> = HashMap::new();
        for (i, face) in mesh.faces.iter().enumerate() {
            let face_inside = face.verts.iter().all(|&v| {
                let d = self.distance(mesh.verts[v]);
                d >= self.near && self.far.is_none_or(|far| d <= far)
            });
            if face_inside {
                out.faces.push(face.clone());
                continue;
            }
            // Intersections share positions, but each face owns its corner colours.
            let has_colors = face.colors.len() == face.verts.len();
            for tri in mesh.triangulate_face_corners(i) {
                let mut poly: smallvec::SmallVec<[(usize, Option<[f32; 4]>); 6]> =
                    smallvec::SmallVec::new();
                for u in tri {
                    poly.push((face.verts[u], has_colors.then(|| face.colors[u])));
                }
                poly = self.clip_poly_plane(&mut out, &poly, self.near, true, &mut near_intersections);
                if poly.len() < 3 {
                    continue;
                }
                if let Some(far) = self.far {
                    poly = self.clip_poly_plane(&mut out, &poly, far, false, &mut far_intersections);
                    if poly.len() < 3 {
                        continue;
                    }
                }
                let clipped: smallvec::SmallVec<[usize; 4]> = poly.iter().map(|&(v, _)| v).collect();
                let colors: Vec<[f32; 4]> = if has_colors {
                    poly.iter().filter_map(|&(_, c)| c).collect()
                } else {
                    Vec::new()
                };
                let index = out.add_face(clipped, face.op_id, None);
                out.faces[index].mat_id = face.mat_id;
                out.faces[index].colors = colors;
            }
        }
        out.compact_unused_verts();
        Some(out)
    }

    fn clip_poly_plane(
        &self,
        out: &mut PolyMesh,
        poly: &[(usize, Option<[f32; 4]>)],
        plane_d: f64,
        keep_greater: bool,
        intersections: &mut HashMap<(usize, usize), usize>,
    ) -> smallvec::SmallVec<[(usize, Option<[f32; 4]>); 6]> {
        let mut next = smallvec::SmallVec::new();
        let n = poly.len();
        for idx in 0..n {
            let (a, ca) = poly[idx];
            let (b, cb) = poly[(idx + 1) % n];
            let p = out.verts[a];
            let q = out.verts[b];
            let da = self.distance(p);
            let db = self.distance(q);
            let inside_a = if keep_greater { da >= plane_d } else { da <= plane_d };
            if inside_a {
                next.push((a, ca));
            }
            if (da < plane_d && db > plane_d) || (da > plane_d && db < plane_d) {
                let t = (plane_d - da) / (db - da);
                let k = crate::mesh::edge_key(a, b);
                let v = *intersections
                    .entry(k)
                    .or_insert_with(|| out.add_vert(p + (q - p) * t));
                let col = match (ca, cb) {
                    (Some(x), Some(y)) => {
                        Some(std::array::from_fn(|j| x[j] + (y[j] - x[j]) * t as f32))
                    }
                    _ => None,
                };
                next.push((v, col));
            }
        }
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_keeps_face_local_rgba_on_a_shared_edge() {
        let mut mesh = PolyMesh::new();
        let a = mesh.add_vert(Vec3::new(-1., 0., 0.));
        let b = mesh.add_vert(Vec3::new(1., 2., 0.));
        let c = mesh.add_vert(Vec3::new(-1., 2., 1.));
        let d = mesh.add_vert(Vec3::new(1., 0., -1.));
        let red = [1., 0., 0., 0.];
        let blue = [0., 0., 1., 1.];
        let green = [0., 1., 0., 1.];
        let first = mesh.add_face(vec![a, b, c], 3, None);
        mesh.faces[first].colors = vec![red, blue, green];
        let second = mesh.add_face(vec![b, a, d], 4, None);
        mesh.faces[second].colors = vec![green; 3];
        mesh.faces[second].mat_id = 1;

        // The near plane at y = 1 bisects both crossing edges of each triangle.
        let camera = Camera {
            eye: [0.; 3],
            target: [0., 10000., 0.],
            up: [0., 0., 1.],
            width: 128,
            height: 128,
            ortho_height: None,
            fov_y_degrees: Some(90.),
        };
        let cut = Frame::new(&camera, &mesh)
            .expect("valid camera")
            .clip(&mesh)
            .expect("near plane cuts mesh");
        let (quad, tri) = (&cut.faces[0], &cut.faces[1]);
        assert_eq!(quad.verts[0], tri.verts[1]);
        assert_eq!(
            quad.colors,
            [[0.5, 0., 0.5, 0.5], blue, green, [0.5, 0.5, 0., 0.5]]
        );
        assert_eq!(tri.colors, [green; 3]);
        assert_eq!((tri.op_id, tri.mat_id), (4, 1));
    }

    #[test]
    fn explicit_depth_range_clips_far_plane_with_colors_and_rejects_extreme_derived_values() {
        let mut mesh = PolyMesh::new();
        let a = mesh.add_vert(Vec3::new(-1.0, 2.0, 0.0));
        let b = mesh.add_vert(Vec3::new(1.0, 2.0, 0.0));
        let c = mesh.add_vert(Vec3::new(0.0, 6.0, 1.0));
        let fi = mesh.add_face(vec![a, b, c], 7, None);
        mesh.faces[fi].colors = vec![[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]];

        let cam = Camera {
            eye: [0.0; 3],
            target: [0.0, 5.0, 0.0],
            up: [0.0, 0.0, 1.0],
            width: 64,
            height: 64,
            ortho_height: None,
            fov_y_degrees: Some(60.0),
        };
        let frame = Frame::new_for_parts_with_options(&cam, &[&mesh], Some((1.0, 4.0)), MAX_CAMERA_DIM)
            .expect("valid frame");
        let clipped = frame.clip(&mesh).expect("far plane clips triangle");
        assert_eq!(clipped.faces.len(), 1);
        assert_eq!(clipped.faces[0].verts.len(), 4);
        assert!(clipped.verts.iter().all(|&p| p.y <= 4.0 + 1e-9));
        // Midpoint along y=2..6 sits at y=4 -> interpolated color [0.5, 0, 0.5, 1].
        assert_eq!(clipped.faces[0].colors[2], [0.5, 0.0, 0.5, 1.0]);

        let mut tiny_fov = cam.clone();
        tiny_fov.fov_y_degrees = Some(1e-310);
        assert!(Frame::new_for_parts_with_options(&tiny_fov, &[&mesh], None, MAX_CAMERA_DIM).is_err());
        assert!(Frame::new_for_parts_with_options(&cam, &[&mesh], Some((1e-310, 10.0)), MAX_CAMERA_DIM).is_err());
    }
}
