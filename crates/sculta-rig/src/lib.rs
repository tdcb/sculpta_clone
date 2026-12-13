//! sculta-rig: headless CPU renderer for rigged glTF scenes (rest pose, orthographic, mask holdout pass).
#![expect(
    clippy::needless_range_loop,
    reason = "index loops mirror the numpy reference"
)]

/// Bad input found where no `Result` reaches (deep inside numeric code): it panics with this payload, and the CLI reports
/// it as a plain error with exit 1, not as an internal error.
pub struct BadInput(pub String);

/// Stops on bad input; see [`BadInput`].
pub fn bad_input(msg: String) -> ! {
    std::panic::panic_any(BadInput(msg))
}

pub mod atlas;
pub mod base;
pub mod check;
pub mod cli_item;
pub mod clips;
pub mod clips_cli;
pub mod cloth;
pub mod crumbs;
pub mod diff;
pub mod face;
pub mod fit;
pub mod geom;
pub mod glasses;
pub mod glasses_tex;
pub mod glb;
pub mod hat_beanie;
pub mod hat_cap;
pub mod hat_wizard;
pub mod hats;
pub mod item;
pub mod item_check;
pub mod mesh;
pub mod meshedit;
pub mod raster;
pub mod rig;
pub mod sdf;
pub mod tex;
pub mod top_hoodie;
pub mod top_overalls;
pub mod top_raincoat;
pub mod top_shirt;
pub mod tops;

use glam::{Mat3, Vec3};
use raster::{Camera, Lights, Out};
use std::path::Path;

/// Blender (x,y,z) -> glTF (x,z,-y)
fn bl2gl(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

/// Direction TO a Blender sun with XYZ euler (rx, 0, rz) degrees: the light shines along its local -Z.
fn sun_to(rx: f32, rz: f32) -> Vec3 {
    let travel = Mat3::from_rotation_z(rz.to_radians())
        * Mat3::from_rotation_x(rx.to_radians())
        * Vec3::NEG_Z;
    -bl2gl(travel)
}

/// Strength scale between Blender's sun W/m2 and linear radiance of a white Lambert surface (calibrated vs Blender).
pub const SUN_SCALE: f32 = std::f32::consts::FRAC_1_PI;
/// Blender view exposure 0.5 stops (2^0.5); fitted against Blender's ACES 1.3 output, so no three.js /0.6 input scale.
pub const EXPOSURE: f32 = std::f32::consts::SQRT_2;

pub fn default_lights() -> Lights {
    Lights {
        suns: vec![
            (sun_to(50.0, -35.0), 4.0 * SUN_SCALE),
            (sun_to(50.0, 40.0), 1.5 * SUN_SCALE),
        ],
        ambient: 0.05,
        exposure: EXPOSURE,
    }
}

pub struct View {
    pub size: (usize, usize),
    pub ortho: f32,      // Blender ortho_scale: the larger image side's span
    pub cam_height: f32, // camera height (glTF Y), looks horizontally
    pub yaw_deg: f32,    // Blender camera yaw a: position (6 sin a, 6 cos a) in glTF XZ
    pub dist: f32,
}

pub fn camera(v: &View) -> Camera {
    let a = v.yaw_deg.to_radians();
    let (w, h) = (v.size.0 as f32, v.size.1 as f32);
    let k = v.ortho / w.max(h);
    Camera {
        right: Vec3::new(a.cos(), 0.0, -a.sin()),
        up: Vec3::Y,
        fwd: Vec3::new(-a.sin(), 0.0, -a.cos()),
        center: Vec3::new(0.0, v.cam_height, 0.0),
        span: (w * k, h * k),
        size: v.size,
    }
}

/// Render `show` nodes (plus `mask` node) of the GLB; the mask node's visible pixels become the mask alpha.
pub fn render_glb(
    glb: &glb::Glb,
    show: &[String],
    mask: Option<&str>,
    view: &View,
) -> Result<Out, String> {
    let classify = |n: &str| {
        if mask == Some(n) {
            Some(true)
        } else if show.iter().any(|s| s == n) {
            Some(false)
        } else {
            None
        }
    };
    let prims = glb::load(glb, &classify)?;
    if let Some(m) = mask {
        if !prims.iter().any(|p| p.mask) {
            return Err(format!("no mesh node named '{m}'"));
        }
    }
    Ok(raster::render(
        &prims,
        &camera(view),
        &default_lights(),
        mask.is_some(),
    ))
}

pub fn write_png(path: &Path, w: usize, h: usize, rgba: &[u8]) -> Result<(), String> {
    let f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    enc.write_header()
        .and_then(|mut w| w.write_image_data(rgba))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Mask as RGBA: black, alpha = coverage.
pub fn mask_rgba(mask: &[u8]) -> Vec<u8> {
    mask.iter().flat_map(|&a| [0, 0, 0, a]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use raster::{render, Material, Prim};

    fn quad(z: f32, ccw_toward_camera: bool, double_sided: bool, mask: bool) -> Prim {
        let pos = vec![
            Vec3::new(-0.5, 0.25, z),
            Vec3::new(0.5, 0.25, z),
            Vec3::new(0.5, 1.25, z),
            Vec3::new(-0.5, 1.25, z),
        ];
        // seen from +Z (camera), (0,1,2) is counter-clockwise: front-facing
        let idx = if ccw_toward_camera {
            vec![0, 1, 2, 0, 2, 3]
        } else {
            vec![0, 2, 1, 0, 3, 2]
        };
        let mut mat = Material::plain([1.0, 0.5, 0.2]);
        mat.double_sided = double_sided;
        Prim {
            pos,
            nrm: vec![Vec3::Z; 4],
            uv: vec![],
            col: vec![],
            idx,
            mat,
            mask,
            flip: false,
        }
    }

    fn bbox(mask: &[u8], w: usize) -> (usize, usize, usize, usize) {
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        for (i, &a) in mask.iter().enumerate() {
            if a > 127 {
                let (x, y) = (i % w, i / w);
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        }
        (x0, y0, x1, y1)
    }

    #[test]
    fn camera_mapping_and_culling() {
        let v = View {
            size: (600, 720),
            ortho: 1.9,
            cam_height: 0.75,
            yaw_deg: 0.0,
            dist: 6.0,
        };
        let (cam, lights) = (camera(&v), default_lights());
        // a 1x1 unit square centred at x=0, y=0.75: 720/1.9 = 378.9 px per unit -> 189.5 px each way around (300, 360)
        let out = render(&[quad(0.0, true, false, true)], &cam, &lights, true);
        let (x0, y0, x1, y1) = bbox(&out.mask, 600);
        assert!(
            (x0, x1) == (111, 488) || (x0, x1) == (110, 489),
            "{x0} {x1}"
        );
        assert!(
            (y0, y1) == (171, 548) || (y0, y1) == (170, 549),
            "{y0} {y1}"
        );
        assert_eq!(out.color[(360 * 600 + 300) * 4 + 3], 255);
        // moving it up by 0.1 units must move the silhouette up on screen (smaller row index)
        let mut up = quad(0.0, true, false, true);
        up.pos.iter_mut().for_each(|p| p.y += 0.1);
        assert!(bbox(&render(&[up], &cam, &lights, true).mask, 600).1 < y0 - 30);
        // facing away, single-sided: culled; double-sided: drawn
        assert_eq!(
            render(&[quad(0.0, false, false, true)], &cam, &lights, true)
                .mask
                .iter()
                .filter(|&&a| a > 0)
                .count(),
            0
        );
        assert!(render(&[quad(0.0, false, true, true)], &cam, &lights, true)
            .mask
            .iter()
            .any(|&a| a > 127));
        // a holdout quad in front hides the masked one behind it
        let out = render(
            &[quad(-1.0, true, false, true), quad(1.0, true, false, false)],
            &cam,
            &lights,
            true,
        );
        assert!(out.mask.iter().all(|&a| a == 0));
        // quarter view (yaw -35): camera right axis points toward +X, view direction toward +X and -Z
        let c = camera(&View {
            yaw_deg: -35.0,
            ..v
        });
        assert!(c.right.x > 0.8 && c.fwd.x > 0.0 && c.fwd.z < 0.0);
    }
}
