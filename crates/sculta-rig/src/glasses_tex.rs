//! Glasses textures: the wire's lighting ramp and a see-through lens with glare, an edge band and a pad texel.
use crate::fit::{interp, nums, R};
use crate::tex::{hex_linear, save_image, to_srgb};
use glam::DVec2;
use serde_json::Value;

const PX: usize = 64;

/// The wire as the art paints it: `stops` are (v, hex) along a column of 2 x 64 texels, v = how far a point's normal faces the light.
pub fn wire_png(stops: &[(f64, String)], exposure: f64) -> R<Vec<u8>> {
    let v: Vec<f64> = stops.iter().map(|s| s.0).collect();
    let cols: Vec<[f64; 3]> = stops.iter().map(|s| hex_linear(&s.1)).collect::<R<_>>()?;
    let mut rgb = vec![];
    for i in 0..PX {
        let x = (i as f64 + 0.5) / PX as f64;
        let c: [f64; 3] =
            std::array::from_fn(|k| interp(x, &v, &cols.iter().map(|c| c[k]).collect::<Vec<_>>()));
        rgb.push(c);
        rgb.push(c);
    }
    save_image(2, PX, &rgb, exposure)
}

fn byte(v: f64) -> u8 {
    ((v as f32).clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// The lens (and pad) texture: u runs to the temple, v up, 0..1 over the lens's box (`outline`, the rim in those units). A warm
/// clear tint everywhere, a soft white glare on the upper temple side, a faint bright band along the rim, and a 3 x 3 texel
/// corner of pad colour for the nose pads.
pub fn lens_png(p: &Value, outline: &[DVec2], exposure: f64) -> R<Vec<u8>> {
    let lens = crate::fit::need(nums(p, "lens")?, 3, "lens")?;
    let (tint, glare, edge) = (lens[0], lens[1], lens[2]);
    let g = crate::fit::need(nums(p, "glare_at")?, 5, "glare_at")?;
    let (gu, gv, su, sv, tilt) = (g[0], g[1], g[2], g[3], g[4]);
    let pad_alpha = p["pad_alpha"].as_f64().ok_or("aviator without pad_alpha")?;
    let colour = |k: &str| {
        hex_linear(
            p[k].as_str()
                .ok_or_else(|| format!("aviator without {k}"))?,
        )
    };
    let (lens_c, pad_c) = (colour("lens_colour")?, colour("pad_colour")?);
    let (c, s) = (tilt.to_radians().cos(), tilt.to_radians().sin());
    let mut bytes = vec![0u8; PX * PX * 4];
    for row in 0..PX {
        for col in 0..PX {
            let (u, v) = (
                (col as f64 + 0.5) / PX as f64,
                (row as f64 + 0.5) / PX as f64,
            );
            let (du, dv) = (u - gu, v - gv);
            let blob = glare
                * (-(((du * c + dv * s) / su).powi(2) + ((-du * s + dv * c) / sv).powi(2))).exp();
            let mut d = 9.0f64;
            for i in 0..outline.len() {
                let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
                let q = DVec2::new(u, v);
                let t = ((q - a).dot(b - a) / (b - a).dot(b - a).max(1e-12)).clamp(0.0, 1.0);
                d = d.min((q - (a + (b - a) * t)).length());
            }
            let band = edge * (-(d / 0.03).powi(2)).exp();
            let white = blob.max(band);
            let mut alpha = tint + (1.0 - tint) * white;
            let share = white / alpha.max(1e-6);
            let mut rgb: [f64; 3] = std::array::from_fn(|k| lens_c[k] * (1.0 - share) + share);
            if u < 3.0 / PX as f64 && v < 3.0 / PX as f64 {
                (rgb, alpha) = (pad_c, pad_alpha);
            }
            let at = (row * PX + col) * 4;
            for k in 0..3 {
                bytes[at + k] = byte(to_srgb(rgb[k] * exposure));
            }
            bytes[at + 3] = byte(alpha);
        }
    }
    let mut top_down = Vec::with_capacity(bytes.len());
    for r in (0..PX).rev() {
        top_down.extend_from_slice(&bytes[r * PX * 4..(r + 1) * PX * 4]);
    }
    let mut out = vec![];
    let mut enc = png::Encoder::new(&mut out, PX as u32, PX as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()
        .and_then(|mut e| e.write_image_data(&top_down))
        .map_err(|e| e.to_string())?;
    Ok(out)
}
