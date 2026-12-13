//! Small procedural textures: sRGB / tangent-space-normal PNGs from float fields (rows from the bottom, as the pixel
//! arrays of the host's image API), and the shared pixel maths.
use crate::fit::R;

/// Linear -> sRGB transfer.
pub fn to_srgb(l: f64) -> f64 {
    let l = l.clamp(0.0, 1.0);
    if l <= 0.0031308 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

/// A float in 0..1 as an 8-bit value the way the host's image API stores it (32-bit float, round half up).
fn byte(v: f64) -> u8 {
    ((v as f32).clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Most pixels one texture may have (4096 x 4096): the product of two in-range sizes can still be huge.
pub const MAX_PIXELS: usize = 1 << 24;

/// `w * h`, or an error naming `what` when the texture would be bigger than [`MAX_PIXELS`].
pub fn pixels(w: usize, h: usize, what: &str) -> R<usize> {
    match w.checked_mul(h) {
        Some(n) if n <= MAX_PIXELS => Ok(n),
        _ => Err(format!(
            "'{what}' is {w} x {h} pixels (at most {MAX_PIXELS} in all)"
        )),
    }
}

/// An RGB PNG from rows of RGB bytes listed from the bottom row up.
pub fn png_rgb(w: usize, h: usize, rows_bottom_up: &[u8]) -> R<Vec<u8>> {
    let need = pixels(w, h, "image")? * 3;
    if rows_bottom_up.len() < need {
        return Err(format!(
            "image {w} x {h} needs {need} bytes, has {}",
            rows_bottom_up.len()
        ));
    }
    let mut top_down = Vec::with_capacity(rows_bottom_up.len());
    for y in (0..h).rev() {
        top_down.extend_from_slice(&rows_bottom_up[y * w * 3..(y + 1) * w * 3]);
    }
    let mut out = vec![];
    let mut enc = png::Encoder::new(&mut out, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Balanced);
    enc.write_header()
        .and_then(|mut e| e.write_image_data(&top_down))
        .map_err(|e| e.to_string())?;
    Ok(out)
}

/// An sRGB PNG from linear colours (`rgb`: w*h triples, rows from the bottom), scaled by `exposure` first.
pub fn save_image(w: usize, h: usize, rgb: &[[f64; 3]], exposure: f64) -> R<Vec<u8>> {
    let bytes: Vec<u8> = rgb
        .iter()
        .flat_map(|c| c.map(|x| byte(to_srgb(x * exposure))))
        .collect();
    png_rgb(w, h, &bytes)
}

/// A tiling tangent-space normal map (a Non-Color PNG) from a height field (`height`: w*h values, rows from the bottom).
pub fn normal_image(w: usize, h: usize, height: &[f64], strength: f64) -> R<Vec<u8>> {
    let n = pixels(w, h, "normal map")?;
    if height.len() < n {
        return Err(format!(
            "normal map {w} x {h} needs {n} heights, has {}",
            height.len()
        ));
    }
    let at = |x: usize, y: usize| height[y * w + x];
    let mut bytes = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let du = (at((x + 1) % w, y) - at((x + w - 1) % w, y)) / 2.0 * strength;
            let dv = (at(x, (y + 1) % h) - at(x, (y + h - 1) % h)) / 2.0 * strength;
            let len = (du * du + dv * dv + 1.0).sqrt();
            for c in [-du / len, -dv / len, 1.0 / len] {
                bytes.push(byte(c * 0.5 + 0.5));
            }
        }
    }
    png_rgb(w, h, &bytes)
}

/// `mod(x, 1)` as numpy (floored).
pub fn fmod1(x: f64) -> f64 {
    fmod(x, 1.0)
}

/// numpy.mod for a positive divisor.
pub fn fmod(x: f64, d: f64) -> f64 {
    let m = x % d;
    if m != 0.0 && m < 0.0 {
        m + d
    } else {
        m
    }
}

pub fn smoothstep(x: f64, lo: f64, hi: f64) -> f64 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Linear colour of a `#rrggbb` string (gamma 2.2, as the host's colour table).
pub fn hex_linear(hex: &str) -> R<[f64; 3]> {
    let h = hex.strip_prefix('#').unwrap_or(hex);
    let c = |i: usize| -> R<f64> {
        // from_str_radix would take a leading '+'
        let v = (h.len() == 6 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| u8::from_str_radix(&h[i..i + 2], 16).ok())
            .flatten()
            .ok_or_else(|| format!("bad colour '{hex}'"))?;
        Ok((v as f64 / 255.0).powf(2.2))
    };
    Ok([c(0)?, c(2)?, c(4)?])
}

/// `(0..n).map(f)` over scoped threads, results in order (rows of a texture).
pub fn par_map<T: Send, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |t| t.get())
        .min(n)
        .max(1);
    let chunk = n.div_ceil(threads);
    let f = &f;
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|k| {
                s.spawn(move || {
                    (k * chunk..((k + 1) * chunk).min(n))
                        .map(f)
                        .collect::<Vec<T>>()
                })
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    })
}
