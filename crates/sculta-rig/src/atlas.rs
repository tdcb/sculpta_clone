//! A painted colour atlas for a worn item: a band wrapped round the torso (u: degrees round, v: height above the seat) over a
//! row of solid colour blocks, with dashed stitches and seams painted into the band. The painting maths follow the host's
//! numpy: texel centres, `np.gradient` for the direction of a line, row-major storage with rows from the bottom.
use crate::fit::R;
use crate::tex::{save_image, smoothstep};

pub struct Atlas {
    pub w: usize,
    pub h: usize,
    block_px: usize,
    bw: usize,
    nblocks: usize,
    /// Linear colours, `h * w`, rows from the bottom.
    rgb: Vec<[f64; 3]>,
    pub z0: f64,
    pub z1: f64,
    v0: f64,
}

/// `np.gradient` of a `rows * cols` grid along one axis (unit spacing: central differences, one-sided at the ends).
pub fn gradient_axis(a: &[f64], rows: usize, cols: usize, axis: usize) -> Vec<f64> {
    (0..a.len())
        .map(|k| gradient_at(a, rows, cols, axis, k))
        .collect()
}

/// One texel of [`gradient_axis`], for callers that need it once and not the whole grid.
pub fn gradient_at(a: &[f64], rows: usize, cols: usize, axis: usize, k: usize) -> f64 {
    let (n, i, stride) = if axis == 0 {
        (rows, k / cols, cols)
    } else {
        (cols, k % cols, 1)
    };
    if i == 0 {
        a[k + stride] - a[k]
    } else if i == n - 1 {
        a[k] - a[k - stride]
    } else {
        (a[k + stride] - a[k - stride]) / 2.0
    }
}

impl Atlas {
    /// `blocks`: linear colours of the solid blocks in the first `block_px` rows; `band`: the colour under the painting.
    pub fn new(
        blocks: &[[f64; 3]],
        size: (usize, usize),
        band: [f64; 3],
        z_range: (f64, f64),
        block_px: usize,
    ) -> R<Atlas> {
        let bw = block_px.max(size.0 / blocks.len().max(1));
        let w = size.0.max(bw * blocks.len());
        let h = size.1;
        // the band's gradients need two rows under the block rows and their separator
        if h < block_px + 3 {
            return Err(format!(
                "'atlas' height {h} leaves fewer than two band rows (needs at least {})",
                block_px + 3
            ));
        }
        crate::tex::pixels(w, h, "atlas")?;
        let mut rgb = vec![[0.0; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                rgb[y * w + x] = if y < block_px {
                    match blocks.get(x / bw) {
                        Some(c) if x < bw * blocks.len() => *c,
                        _ => [0.0; 3],
                    }
                } else {
                    band
                };
            }
        }
        Ok(Atlas {
            w,
            h,
            block_px,
            bw,
            nblocks: blocks.len(),
            rgb,
            z0: z_range.0,
            z1: z_range.1,
            v0: (block_px + 1) as f64 / h as f64,
        })
    }

    /// UV of block `k`'s centre.
    pub fn block(&self, k: usize) -> [f64; 2] {
        debug_assert!(k < self.nblocks);
        [
            (k as f64 + 0.5) * self.bw as f64 / self.w as f64,
            0.5 * self.block_px as f64 / self.h as f64,
        ]
    }

    /// UV of a point at `theta` degrees round and `seat` height above the seat.
    pub fn band_uv(&self, theta: f64, seat: f64) -> [f64; 2] {
        let v = ((seat - self.z0) / (self.z1 - self.z0)).clamp(0.0, 1.0);
        [0.5 + theta / 360.0, self.v0 + (1.0 - self.v0) * v]
    }

    /// Band rows and columns, and (theta, seat height) of every band texel, row-major.
    pub fn texels(&self) -> (usize, usize, Vec<f64>, Vec<f64>) {
        let rows = self.h - (self.block_px + 1);
        let mut theta = Vec::with_capacity(rows * self.w);
        let mut zs = Vec::with_capacity(rows * self.w);
        for r in 0..rows {
            let y = (self.block_px + 1 + r) as f64;
            let v = ((y + 0.5) / self.h as f64 - self.v0) / (1.0 - self.v0);
            for c in 0..self.w {
                let u = (c as f64 + 0.5) / self.w as f64;
                theta.push((u - 0.5) * 360.0);
                zs.push(self.z0 + v * (self.z1 - self.z0));
            }
        }
        (rows, self.w, theta, zs)
    }

    /// Mix `colour` (linear) into the band by `cover` (one value per band texel).
    pub fn blend(&mut self, cover: &[f64], colour: [f64; 3]) {
        let r0 = (self.block_px + 1) * self.w;
        for (px, &c) in self.rgb[r0..].iter_mut().zip(cover) {
            for k in 0..3 {
                px[k] = px[k] * (1.0 - c) + colour[k] * c;
            }
        }
    }

    /// A dashed stitch along the zero line of `d` (distance to the line, valid where `ok`), `width` wide: the dashes' phase is
    /// the distance along the line, in arc (`s`, theta times the radius) and height. `s` and `zs` are band grids.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the reference function it ports"
    )]
    pub fn stitch(
        &mut self,
        ok: &[bool],
        d_ok: &[f64],
        s: &[f64],
        colour: [f64; 3],
        width: f64,
        dash: f64,
        gap: f64,
    ) {
        let (rows, cols, _, zs) = self.texels();
        let mut d = vec![1.0; rows * cols];
        let mut k = 0;
        for (i, &o) in ok.iter().enumerate() {
            if o {
                d[i] = d_ok[k];
                k += 1;
            }
        }
        let texel = (self.z1 - self.z0) / rows as f64;
        let g = |a: &[f64], axis, i| gradient_at(a, rows, cols, axis, i);
        let cover: Vec<f64> = (0..rows * cols)
            .map(|i| {
                let (dz, ds) = (g(&zs, 0, i), g(s, 1, i));
                let gz = g(&d, 0, i) / if dz.abs() > 1e-9 { dz } else { 1e-9 };
                let gs = g(&d, 1, i) / if ds.abs() > 1e-9 { ds } else { 1e-9 };
                let (mut ts, mut tz) = (-gz, gs);
                if tz < -1e-6 || (tz.abs() <= 1e-6 && ts < 0.0) {
                    ts = -ts;
                    tz = -tz;
                }
                let norm = ts.hypot(tz).max(1e-9);
                let phase = (s[i] * ts + zs[i] * tz) / norm;
                let m = crate::tex::fmod(phase, dash + gap);
                let dashes = smoothstep((m - dash / 2.0).abs(), dash / 2.0, dash / 2.0 - 0.0015);
                let c = ((width + texel - d[i].abs()) / (2.0 * texel)).clamp(0.0, 1.0);
                c * dashes * if ok[i] { 1.0 } else { 0.0 }
            })
            .collect();
        self.blend(&cover, colour);
    }

    /// A seam: a line `width` thick on the zero set of `dist` (1.0 where there is none), `strength` opaque.
    pub fn seam(&mut self, dist: &[f64], width: f64, strength: f64, colour: [f64; 3]) {
        let rows = self.h - (self.block_px + 1);
        let texel = (self.z1 - self.z0) / rows as f64;
        let cover: Vec<f64> = dist
            .iter()
            .map(|d| ((width - d.abs()) / texel).clamp(0.0, 1.0) * strength)
            .collect();
        self.blend(&cover, colour);
    }

    pub fn image(&self, exposure: f64) -> R<Vec<u8>> {
        save_image(self.w, self.h, &self.rgb, exposure)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_matches_numpy() {
        // np.gradient([[1, 4, 9], [2, 8, 18]]): axis 0 -> [[1, 4, 9], [1, 4, 9]]; axis 1 -> [[3, 4, 5], [6, 8, 10]]
        let a = [1.0, 4.0, 9.0, 2.0, 8.0, 18.0];
        assert_eq!(
            gradient_axis(&a, 2, 3, 0),
            vec![1.0, 4.0, 9.0, 1.0, 4.0, 9.0]
        );
        assert_eq!(
            gradient_axis(&a, 2, 3, 1),
            vec![3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
        );
    }

    #[test]
    fn atlas_rejects_short_and_huge() {
        let b = [[0.0; 3]];
        assert!(Atlas::new(&b, (32, 10), [0.0; 3], (0.0, 1.0), 8).is_err());
        assert!(Atlas::new(&b, (32, 11), [0.0; 3], (0.0, 1.0), 8).is_ok());
        assert!(Atlas::new(&b, (10_000_000, 10_000_000), [0.0; 3], (0.0, 1.0), 8).is_err());
    }

    #[test]
    fn blocks_band_and_stitch() {
        let mut a = Atlas::new(
            &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            (32, 24),
            [0.0, 0.0, 1.0],
            (0.0, 1.0),
            4,
        )
        .unwrap();
        assert_eq!(a.block(1), [0.75, 4.0 / 48.0]);
        assert_eq!(a.band_uv(0.0, 0.0)[0], 0.5);
        let (rows, cols, _, _) = a.texels();
        assert_eq!((rows, cols), (19, 32));
        // a stitch along the middle row: distance to row 9 in height units
        let (_, _, _, zs) = a.texels();
        let mid = zs[9 * cols];
        let d: Vec<f64> = zs.iter().map(|z| z - mid).collect();
        let s: Vec<f64> = (0..rows * cols).map(|i| (i % cols) as f64 * 0.01).collect();
        a.stitch(
            &vec![true; rows * cols],
            &d,
            &s,
            [1.0, 1.0, 1.0],
            0.02,
            0.05,
            0.0,
        );
        let at = |r: usize, c: usize| a.rgb[(5 + r) * a.w + c];
        assert!(at(9, 3)[0] > 0.5, "the stitch is painted");
        assert_eq!(at(0, 3), [0.0, 0.0, 1.0]);
        assert_eq!(a.rgb[0], [1.0, 0.0, 0.0]);
    }
}
