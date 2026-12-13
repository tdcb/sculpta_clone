//! Zero-GPU physically-based (Cook-Torrance GGX + studio hemisphere IBL + tangent-space
//! normal mapping) software preview renderer for textured `sculta-tex` scenes.

use crate::export_glb::TexturedPart;
use crate::png::encode_png_rgb;
use std::path::Path;

/// Render a studio PBR preview PNG (`quad`, `iso`, `front`, `back`, `right`, `left`, `top`)
/// directly from `parts`, sampling their baked Albedo, ORM (AO/Roughness/Metallic), and
/// tangent-space Normal maps.
pub fn render_pbr_preview_png_bytes(
    parts: &[TexturedPart],
    size: usize,
    view: &str,
) -> Result<Vec<u8>, String> {
    if parts.is_empty() {
        return Err("cannot render empty textured scene".into());
    }
    let size = size.clamp(128, 2048);

    // Compute scene bounding box & center in Z-up space
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for p in parts {
        for v in &p.mesh.positions {
            for k in 0..3 {
                bmin[k] = bmin[k].min(v[k]);
                bmax[k] = bmax[k].max(v[k]);
            }
        }
    }
    if !bmin[0].is_finite() {
        return Err("textured scene has no finite vertices".into());
    }
    let center = [
        (bmin[0] + bmax[0]) * 0.5,
        (bmin[1] + bmax[1]) * 0.5,
        (bmin[2] + bmax[2]) * 0.5,
    ];
    let ext = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
    let radius = (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2])
        .sqrt()
        .max(1e-4)
        * 0.5;

    let mut rgb = vec![0u8; size * size * 3];
    // Studio gradient background (warm neutral dark-to-mid studio backdrop so metallic glints pop!)
    for y in 0..size {
        let t = y as f32 / (size.max(1) as f32);
        let r = (48.0 - 16.0 * t) as u8;
        let g = (52.0 - 17.0 * t) as u8;
        let b = (58.0 - 18.0 * t) as u8;
        for x in 0..size {
            let o = (y * size + x) * 3;
            rgb[o] = r;
            rgb[o + 1] = g;
            rgb[o + 2] = b;
        }
    }
    let mut zbuf = vec![f32::INFINITY; size * size];

    match view.trim().to_ascii_lowercase().as_str() {
        "quad" => {
            let half = size / 2;
            // Subtle divider cross
            for i in 0..size {
                let o1 = (half * size + i) * 3;
                let o2 = (i * size + half) * 3;
                rgb[o1..o1 + 3].copy_from_slice(&[72, 76, 84]);
                rgb[o2..o2 + 3].copy_from_slice(&[72, 76, 84]);
            }
            let cams = [
                // Front-left 3/4 hero (top-left)
                make_camera(center, radius, 0.72, 0.34),
                // Rear-right 3/4 (top-right)
                make_camera(center, radius, -2.35, 0.38),
                // Top-isometric (bottom-left)
                make_camera(center, radius, 0.55, 1.05),
                // Side profile (bottom-right)
                make_camera(center, radius, 1.57, 0.14),
            ];
            let vps = [
                (0, 0, half, half),
                (half, 0, size, half),
                (0, half, half, size),
                (half, half, size, size),
            ];
            for (cam, vp) in cams.iter().zip(vps.iter()) {
                raster_scene(parts, cam, *vp, size, &mut rgb, &mut zbuf);
            }
        }
        "front" => {
            let cam = make_camera(center, radius, 0.0, 0.12);
            raster_scene(parts, &cam, (0, 0, size, size), size, &mut rgb, &mut zbuf);
        }
        "back" => {
            let cam = make_camera(center, radius, std::f32::consts::PI, 0.12);
            raster_scene(parts, &cam, (0, 0, size, size), size, &mut rgb, &mut zbuf);
        }
        "right" => {
            let cam = make_camera(center, radius, -std::f32::consts::FRAC_PI_2, 0.12);
            raster_scene(parts, &cam, (0, 0, size, size), size, &mut rgb, &mut zbuf);
        }
        "left" => {
            let cam = make_camera(center, radius, std::f32::consts::FRAC_PI_2, 0.12);
            raster_scene(parts, &cam, (0, 0, size, size), size, &mut rgb, &mut zbuf);
        }
        "top" => {
            let cam = make_camera(center, radius, 0.0, 1.48);
            raster_scene(parts, &cam, (0, 0, size, size), size, &mut rgb, &mut zbuf);
        }
        "iso" | "" => {
            let cam = make_camera(center, radius, 0.72, 0.38);
            raster_scene(parts, &cam, (0, 0, size, size), size, &mut rgb, &mut zbuf);
        }
        other => {
            return Err(format!(
                "unknown view '{other}' (expected quad, iso, front, back, right, left, top)"
            ));
        }
    }

    Ok(encode_png_rgb(size as u32, size as u32, &rgb))
}

pub fn write_pbr_preview_png(
    parts: &[TexturedPart],
    path: &Path,
    size: usize,
    view: &str,
) -> Result<(), String> {
    let png = render_pbr_preview_png_bytes(parts, size, view)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    std::fs::write(path, png).map_err(|e| e.to_string())
}

struct PerspCam {
    eye: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    fwd: [f32; 3],
    fov_tan: f32,
}

fn make_camera(target: [f32; 3], radius: f32, yaw: f32, pitch: f32) -> PerspCam {
    let fov_deg = 34.0f32;
    let fov_tan = (fov_deg.to_radians() * 0.5).tan();
    let dist = (radius / fov_tan) * 1.18;
    let cp = pitch.cos();
    let eye = [
        target[0] + dist * cp * yaw.cos(),
        target[1] + dist * cp * yaw.sin(),
        target[2] + dist * pitch.sin(),
    ];
    let fwd = norm3(sub3(target, eye));
    let world_up = if fwd[2].abs() > 0.98 {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let right = norm3(cross3(fwd, world_up));
    let up = cross3(right, fwd);
    PerspCam {
        eye,
        right,
        up,
        fwd,
        fov_tan,
    }
}

fn raster_scene(
    parts: &[TexturedPart],
    cam: &PerspCam,
    vp: (usize, usize, usize, usize),
    fb_w: usize,
    rgb: &mut [u8],
    zbuf: &mut [f32],
) {
    let (vx0, vy0, vx1, vy1) = vp;
    let vw = (vx1 - vx0) as f32;
    let vh = (vy1 - vy0) as f32;
    let cx = vx0 as f32 + vw * 0.5;
    let cy = vy0 as f32 + vh * 0.5;
    let f_scale = (0.5 * vh.min(vw)) / cam.fov_tan;

    // 3-point studio light rig in world Z-up coordinates
    let key_dir = norm3([0.58, 0.45, 0.68]);
    let key_col = [2.6f32, 2.48, 2.32];
    let fill_dir = norm3([-0.72, -0.35, 0.58]);
    let fill_col = [0.85f32, 0.95, 1.15];
    let rim_dir = norm3([-0.45, 0.78, 0.44]);
    let rim_col = [1.25f32, 1.28, 1.35];

    for part in parts {
        let rm = &part.mesh;
        let tex = &part.textures;
        let tw = tex.width as usize;
        let th = tex.height as usize;

        // Transform vertices into camera space
        let mut cam_pts = Vec::with_capacity(rm.positions.len());
        for &p in &rm.positions {
            let d = sub3(p, cam.eye);
            cam_pts.push([dot3(d, cam.right), dot3(d, cam.up), dot3(d, cam.fwd)]);
        }

        for tri in rm.indices.chunks_exact(3) {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            let c0 = cam_pts[i0];
            let c1 = cam_pts[i1];
            let c2 = cam_pts[i2];
            if c0[2] <= 0.05 || c1[2] <= 0.05 || c2[2] <= 0.05 {
                continue;
            }

            let sx0 = cx + (c0[0] / c0[2]) * f_scale;
            let sy0 = cy - (c0[1] / c0[2]) * f_scale;
            let sx1 = cx + (c1[0] / c1[2]) * f_scale;
            let sy1 = cy - (c1[1] / c1[2]) * f_scale;
            let sx2 = cx + (c2[0] / c2[2]) * f_scale;
            let sy2 = cy - (c2[1] / c2[2]) * f_scale;

            let area = (sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0);
            if area.abs() < 1e-5 {
                continue;
            }
            let inv_a = 1.0 / area;

            let min_x = sx0.min(sx1).min(sx2).floor().max(vx0 as f32) as usize;
            let max_x = sx0.max(sx1).max(sx2).ceil().min((vx1 - 1) as f32) as usize;
            let min_y = sy0.min(sy1).min(sy2).floor().max(vy0 as f32) as usize;
            let max_y = sy0.max(sy1).max(sy2).ceil().min((vy1 - 1) as f32) as usize;

            let iz0 = 1.0 / c0[2];
            let iz1 = 1.0 / c1[2];
            let iz2 = 1.0 / c2[2];

            let p0 = rm.positions[i0];
            let p1 = rm.positions[i1];
            let p2 = rm.positions[i2];
            let n0 = rm.normals[i0];
            let n1 = rm.normals[i1];
            let n2 = rm.normals[i2];
            let t0 = rm.tangents[i0];
            let t1 = rm.tangents[i1];
            let t2 = rm.tangents[i2];
            let uv0 = rm.uvs[i0];
            let uv1 = rm.uvs[i1];
            let uv2 = rm.uvs[i2];

            for py_i in min_y..=max_y {
                let py = py_i as f32 + 0.5;
                let row = py_i * fb_w;
                for px_i in min_x..=max_x {
                    let px = px_i as f32 + 0.5;
                    let w0 = ((sx1 - px) * (sy2 - py) - (sx2 - px) * (sy1 - py)) * inv_a;
                    let w1 = ((sx2 - px) * (sy0 - py) - (sx0 - px) * (sy2 - py)) * inv_a;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }
                    let inv_z = w0 * iz0 + w1 * iz1 + w2 * iz2;
                    let z = 1.0 / inv_z;
                    let pi = row + px_i;
                    if z >= zbuf[pi] {
                        continue;
                    }
                    zbuf[pi] = z;

                    // Perspective-correct UV & world-space attributes
                    let pw0 = w0 * iz0 * z;
                    let pw1 = w1 * iz1 * z;
                    let pw2 = w2 * iz2 * z;

                    let u = (pw0 * uv0[0] + pw1 * uv1[0] + pw2 * uv2[0]).clamp(0.0, 1.0);
                    let v = (pw0 * uv0[1] + pw1 * uv1[1] + pw2 * uv2[1]).clamp(0.0, 1.0);

                    let wpos = [
                        pw0 * p0[0] + pw1 * p1[0] + pw2 * p2[0],
                        pw0 * p0[1] + pw1 * p1[1] + pw2 * p2[1],
                        pw0 * p0[2] + pw1 * p1[2] + pw2 * p2[2],
                    ];
                    let wn = norm3([
                        pw0 * n0[0] + pw1 * n1[0] + pw2 * n2[0],
                        pw0 * n0[1] + pw1 * n1[1] + pw2 * n2[1],
                        pw0 * n0[2] + pw1 * n1[2] + pw2 * n2[2],
                    ]);
                    let wt_raw = [
                        pw0 * t0[0] + pw1 * t1[0] + pw2 * t2[0],
                        pw0 * t0[1] + pw1 * t1[1] + pw2 * t2[1],
                        pw0 * t0[2] + pw1 * t1[2] + pw2 * t2[2],
                    ];
                    let wt = norm3(sub3(wt_raw, scale3(wn, dot3(wn, wt_raw))));
                    let wb = scale3(cross3(wn, wt), t0[3]);

                    // Bilinear sample Albedo, ORM, and Tangent-Space Normal
                    let alb_srgb = sample_bilinear(&tex.albedo_rgb, tw, th, u, v);
                    let orm = sample_bilinear(&tex.orm_rgb, tw, th, u, v);
                    let n_ts_raw = sample_bilinear(&tex.normal_rgb, tw, th, u, v);

                    let albedo = [
                        srgb_to_lin(alb_srgb[0]),
                        srgb_to_lin(alb_srgb[1]),
                        srgb_to_lin(alb_srgb[2]),
                    ];
                    let ao = orm[0].clamp(0.05, 1.0);
                    let roughness = orm[1].clamp(0.06, 1.0);
                    let metallic = orm[2].clamp(0.0, 1.0);

                    let nts = [
                        n_ts_raw[0] * 2.0 - 1.0,
                        n_ts_raw[1] * 2.0 - 1.0,
                        (n_ts_raw[2] * 2.0 - 1.0).max(0.05),
                    ];
                    let mut n = norm3([
                        wt[0] * nts[0] + wb[0] * nts[1] + wn[0] * nts[2],
                        wt[1] * nts[0] + wb[1] * nts[1] + wn[1] * nts[2],
                        wt[2] * nts[0] + wb[2] * nts[1] + wn[2] * nts[2],
                    ]);
                    let view_dir = norm3(sub3(cam.eye, wpos));
                    if dot3(n, view_dir) < 0.0 {
                        n = scale3(n, -1.0);
                    }

                    // Cook-Torrance GGX direct lights + procedural studio softbox IBL
                    let f0 = [
                        0.04 * (1.0 - metallic) + albedo[0] * metallic,
                        0.04 * (1.0 - metallic) + albedo[1] * metallic,
                        0.04 * (1.0 - metallic) + albedo[2] * metallic,
                    ];

                    let mut lo = [0.0f32; 3];
                    for (ldir, lcol) in [(key_dir, key_col), (fill_dir, fill_col), (rim_dir, rim_col)] {
                        let contrib = ggx_direct(n, view_dir, ldir, lcol, albedo, metallic, roughness, f0);
                        lo[0] += contrib[0];
                        lo[1] += contrib[1];
                        lo[2] += contrib[2];
                    }

                    // Procedural studio hemisphere IBL (diffuse sky/floor + glossy softbox reflection)
                    let ndv = dot3(n, view_dir).max(0.001);
                    let refl = sub3(scale3(n, 2.0 * ndv), view_dir);
                    let env_diff = studio_env_irradiance(n);
                    let env_spec = studio_env_radiance(refl, roughness);
                    let fresnel = fresnel_schlick_roughness(ndv, f0, roughness);
                    for k in 0..3 {
                        let kd = (1.0 - fresnel[k]) * (1.0 - metallic);
                        let diff_ibl = kd * albedo[k] * env_diff[k] * 0.85;
                        let spec_ibl = fresnel[k] * env_spec[k] * (1.0 - roughness * 0.55);
                        lo[k] += (diff_ibl + spec_ibl) * ao;
                    }

                    // ACES Filmic tonemap + sRGB encode
                    let o = pi * 3;
                    rgb[o] = to_srgb_u8(aces_tonemap(lo[0]));
                    rgb[o + 1] = to_srgb_u8(aces_tonemap(lo[1]));
                    rgb[o + 2] = to_srgb_u8(aces_tonemap(lo[2]));
                }
            }
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "standard Cook-Torrance GGX BRDF inputs")]
fn ggx_direct(
    n: [f32; 3],
    v: [f32; 3],
    l: [f32; 3],
    lcol: [f32; 3],
    albedo: [f32; 3],
    metallic: f32,
    roughness: f32,
    f0: [f32; 3],
) -> [f32; 3] {
    let ndl = dot3(n, l).max(0.0);
    if ndl <= 0.0 {
        return [0.0; 3];
    }
    let ndv = dot3(n, v).max(0.001);
    let h = norm3([v[0] + l[0], v[1] + l[1], v[2] + l[2]]);
    let ndh = dot3(n, h).max(0.0);
    let hdv = dot3(h, v).max(0.0);

    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d = a2 / (std::f32::consts::PI * denom * denom).max(1e-6);

    let k_g = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    let g_v = ndv / (ndv * (1.0 - k_g) + k_g);
    let g_l = ndl / (ndl * (1.0 - k_g) + k_g);
    let g = g_v * g_l;

    let f = fresnel_schlick(hdv, f0);
    let spec_denom = (4.0 * ndv * ndl).max(1e-4);

    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let spec = (d * g * f[c]) / spec_denom;
        let kd = (1.0 - f[c]) * (1.0 - metallic);
        let diff = kd * albedo[c] / std::f32::consts::PI;
        out[c] = (diff + spec) * lcol[c] * ndl;
    }
    out
}

fn fresnel_schlick(cos_t: f32, f0: [f32; 3]) -> [f32; 3] {
    let m = (1.0 - cos_t).clamp(0.0, 1.0).powi(5);
    [
        f0[0] + (1.0 - f0[0]) * m,
        f0[1] + (1.0 - f0[1]) * m,
        f0[2] + (1.0 - f0[2]) * m,
    ]
}

fn fresnel_schlick_roughness(cos_t: f32, f0: [f32; 3], roughness: f32) -> [f32; 3] {
    let m = (1.0 - cos_t).clamp(0.0, 1.0).powi(5);
    let inv_r = 1.0 - roughness;
    [
        f0[0] + (inv_r.max(f0[0]) - f0[0]) * m,
        f0[1] + (inv_r.max(f0[1]) - f0[1]) * m,
        f0[2] + (inv_r.max(f0[2]) - f0[2]) * m,
    ]
}

/// Studio softbox environment map: dark floor, neutral horizon, warm overhead softbox + cool side bounce.
fn studio_env_irradiance(n: [f32; 3]) -> [f32; 3] {
    let up = (n[2] * 0.5 + 0.5).clamp(0.0, 1.0);
    let floor = [0.16f32, 0.16, 0.17];
    let sky = [0.68f32, 0.72, 0.78];
    [
        floor[0] + (sky[0] - floor[0]) * up,
        floor[1] + (sky[1] - floor[1]) * up,
        floor[2] + (sky[2] - floor[2]) * up,
    ]
}

fn studio_env_radiance(r: [f32; 3], roughness: f32) -> [f32; 3] {
    let up = (r[2] * 0.5 + 0.5).clamp(0.0, 1.0);
    let mut col = [
        0.10 + 0.55 * up,
        0.11 + 0.58 * up,
        0.13 + 0.64 * up,
    ];
    // Crisp overhead studio softbox + side strip light that blur with roughness
    let sharpness = 3.0 + (1.0 - roughness) * 28.0;
    let box1 = dot3(r, norm3([0.35, 0.25, 0.90])).max(0.0).powf(sharpness);
    let box2 = dot3(r, norm3([-0.75, 0.45, 0.48])).max(0.0).powf(sharpness * 0.7);
    let gain = 1.0 - roughness * 0.65;
    col[0] += (box1 * 2.2 + box2 * 0.9) * gain;
    col[1] += (box1 * 2.15 + box2 * 1.05) * gain;
    col[2] += (box1 * 2.05 + box2 * 1.30) * gain;
    col
}

fn sample_bilinear(buf: &[u8], w: usize, h: usize, u: f32, v: f32) -> [f32; 3] {
    let fx = u * ((w - 1) as f32);
    let fy = v * ((h - 1) as f32);
    let x0 = (fx.floor() as usize).min(w - 1);
    let y0 = (fy.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;

    let mut out = [0.0f32; 3];
    let o00 = (y0 * w + x0) * 3;
    let o10 = (y0 * w + x1) * 3;
    let o01 = (y1 * w + x0) * 3;
    let o11 = (y1 * w + x1) * 3;
    for c in 0..3 {
        let a = buf[o00 + c] as f32 * (1.0 - tx) + buf[o10 + c] as f32 * tx;
        let b = buf[o01 + c] as f32 * (1.0 - tx) + buf[o11 + c] as f32 * tx;
        out[c] = (a * (1.0 - ty) + b * ty) * (1.0 / 255.0);
    }
    out
}

#[inline]
fn aces_tonemap(x: f32) -> f32 {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

#[inline]
fn srgb_to_lin(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn to_srgb_u8(c: f32) -> u8 {
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt().max(1e-8);
    [a[0] / l, a[1] / l, a[2] / l]
}
