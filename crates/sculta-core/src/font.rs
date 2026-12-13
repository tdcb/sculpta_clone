//! Pure-Rust TrueType (`.ttf`) and OpenType (`.otf`) glyph outline extraction
//! and watertight 3D extrusion for `text3d(..., font=...)`.

use crate::curves::{make_extrude_2d_with_holes, pt_in_poly_2d};
use crate::math::Vec3;
use crate::mesh::PolyMesh;

const MAX_CURVE_SUBDIV_DEPTH: u8 = 5;

struct GlyphOutlineCollector {
    contours: Vec<Vec<(f64, f64)>>,
    current: Vec<(f64, f64)>,
    last: (f64, f64),
    tol: f64,
}

impl GlyphOutlineCollector {
    fn new(tol: f64) -> Self {
        Self {
            contours: Vec::new(),
            current: Vec::new(),
            last: (0.0, 0.0),
            tol,
        }
    }

    fn finish_current(&mut self) {
        if self.current.len() >= 3 {
            let contour = std::mem::take(&mut self.current);
            self.contours.push(contour);
        } else {
            self.current.clear();
        }
    }

    fn flatten_quad(&mut self, p0: (f64, f64), p1: (f64, f64), p2: (f64, f64), depth: u8) {
        // Max deviation of a quadratic Bezier from its chord p0..p2 is
        // 0.5 * dist(p1, midpoint(p0, p2)).
        let mx = 0.5 * (p0.0 + p2.0);
        let my = 0.5 * (p0.1 + p2.1);
        let dx = p1.0 - mx;
        let dy = p1.1 - my;
        if depth >= MAX_CURVE_SUBDIV_DEPTH
            || (dx * dx + dy * dy) <= (2.0 * self.tol) * (2.0 * self.tol)
        {
            self.current.push(p2);
            return;
        }
        let p01 = (0.5 * (p0.0 + p1.0), 0.5 * (p0.1 + p1.1));
        let p12 = (0.5 * (p1.0 + p2.0), 0.5 * (p1.1 + p2.1));
        let mid = (0.5 * (p01.0 + p12.0), 0.5 * (p01.1 + p12.1));
        self.flatten_quad(p0, p01, mid, depth + 1);
        self.flatten_quad(mid, p12, p2, depth + 1);
    }

    fn flatten_cubic(
        &mut self,
        p0: (f64, f64),
        p1: (f64, f64),
        p2: (f64, f64),
        p3: (f64, f64),
        depth: u8,
    ) {
        let d1 = point_to_line_dist_sq(p1, p0, p3);
        let d2 = point_to_line_dist_sq(p2, p0, p3);
        let tol_sq = self.tol * self.tol;
        if depth >= MAX_CURVE_SUBDIV_DEPTH || d1.max(d2) <= tol_sq {
            self.current.push(p3);
            return;
        }
        let p01 = (0.5 * (p0.0 + p1.0), 0.5 * (p0.1 + p1.1));
        let p12 = (0.5 * (p1.0 + p2.0), 0.5 * (p1.1 + p2.1));
        let p23 = (0.5 * (p2.0 + p3.0), 0.5 * (p2.1 + p3.1));
        let p012 = (0.5 * (p01.0 + p12.0), 0.5 * (p01.1 + p12.1));
        let p123 = (0.5 * (p12.0 + p23.0), 0.5 * (p12.1 + p23.1));
        let mid = (0.5 * (p012.0 + p123.0), 0.5 * (p012.1 + p123.1));
        self.flatten_cubic(p0, p01, p012, mid, depth + 1);
        self.flatten_cubic(mid, p123, p23, p3, depth + 1);
    }
}

impl ttf_parser::OutlineBuilder for GlyphOutlineCollector {
    fn move_to(&mut self, x: f32, y: f32) {
        self.finish_current();
        let p = (f64::from(x), f64::from(y));
        self.current.push(p);
        self.last = p;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let p = (f64::from(x), f64::from(y));
        self.current.push(p);
        self.last = p;
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let p0 = self.last;
        let p1 = (f64::from(x1), f64::from(y1));
        let p2 = (f64::from(x), f64::from(y));
        self.flatten_quad(p0, p1, p2, 0);
        self.last = p2;
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let p0 = self.last;
        let p1 = (f64::from(x1), f64::from(y1));
        let p2 = (f64::from(x2), f64::from(y2));
        let p3 = (f64::from(x), f64::from(y));
        self.flatten_cubic(p0, p1, p2, p3, 0);
        self.last = p3;
    }

    fn close(&mut self) {
        self.finish_current();
    }
}

fn point_to_line_dist_sq(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let abx = b.0 - a.0;
    let aby = b.1 - a.1;
    let len_sq = abx * abx + aby * aby;
    if len_sq <= 1e-18 {
        let dx = p.0 - a.0;
        let dy = p.1 - a.1;
        return dx * dx + dy * dy;
    }
    let cross = (p.0 - a.0) * aby - (p.1 - a.1) * abx;
    (cross * cross) / len_sq
}

fn signed_area_2d(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % n];
        sum += x0 * y1 - x1 * y0;
    }
    0.5 * sum
}

fn clean_contour(raw: &[(f64, f64)], eps: f64, min_area: f64) -> Option<Vec<(f64, f64)>> {
    let eps_sq = eps * eps;
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(raw.len());
    for &p in raw {
        if !p.0.is_finite() || !p.1.is_finite() {
            continue;
        }
        if let Some(&prev) = pts.last() {
            let dx = p.0 - prev.0;
            let dy = p.1 - prev.1;
            if dx * dx + dy * dy <= eps_sq {
                continue;
            }
        }
        pts.push(p);
    }
    while pts.len() >= 2 {
        let first = pts[0];
        let last = pts[pts.len() - 1];
        let dx = last.0 - first.0;
        let dy = last.1 - first.1;
        if dx * dx + dy * dy <= eps_sq {
            pts.pop();
        } else {
            break;
        }
    }
    if pts.len() < 3 {
        return None;
    }

    // Remove near-collinear forward vertices to prevent zero-area ear-clipping triangles.
    let col_tol = eps * 0.25;
    let mut simplified: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    let n = pts.len();
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let curr = pts[i];
        let next = pts[(i + 1) % n];
        let v1x = curr.0 - prev.0;
        let v1y = curr.1 - prev.1;
        let v2x = next.0 - curr.0;
        let v2y = next.1 - curr.1;
        let dot = v1x * v2x + v1y * v2y;
        if dot > 0.0 && point_to_line_dist_sq(curr, prev, next) <= col_tol * col_tol {
            continue;
        }
        simplified.push(curr);
    }

    if simplified.len() < 3 || signed_area_2d(&simplified).abs() < min_area {
        return None;
    }
    Some(simplified)
}

/// Find a sample point on a contour for containment testing.
/// Prefers the midpoint of the longest edge nudged slightly inward so shared vertices
/// between contours don't trip ray-casting boundary cases.
fn contour_sample_point(pts: &[(f64, f64)]) -> (f64, f64) {
    let n = pts.len();
    let area = signed_area_2d(pts);
    let sign = if area >= 0.0 { 1.0 } else { -1.0 };
    let mut best_i = 0usize;
    let mut best_len_sq = -1.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let len_sq = dx * dx + dy * dy;
        if len_sq > best_len_sq {
            best_len_sq = len_sq;
            best_i = i;
        }
    }
    let a = pts[best_i];
    let b = pts[(best_i + 1) % n];
    let mx = 0.5 * (a.0 + b.0);
    let my = 0.5 * (a.1 + b.1);
    let len = best_len_sq.sqrt();
    if len > 1e-12 {
        // For CCW (sign > 0), inward normal is (-dy, dx) / len; for CW, (dy, -dx) / len.
        let nx = sign * (-(b.1 - a.1)) / len;
        let ny = sign * (b.0 - a.0) / len;
        let nudge = (len * 1e-4).min(1e-2);
        let candidate = (mx + nx * nudge, my + ny * nudge);
        if pt_in_poly_2d(candidate, pts) {
            return candidate;
        }
    }
    pts[0]
}

fn kerning_advance(
    face: &ttf_parser::Face<'_>,
    left: ttf_parser::GlyphId,
    right: ttf_parser::GlyphId,
) -> f64 {
    let Some(kern) = face.tables().kern else {
        return 0.0;
    };
    let mut delta = 0.0;
    for sub in kern.subtables {
        if sub.horizontal && !sub.variable {
            if let Some(val) = sub.glyphs_kerning(left, right) {
                delta += f64::from(val);
            }
        }
    }
    delta
}

/// Watertight 3D extruded typography from a TrueType (`.ttf`) or OpenType (`.otf`) font,
/// centered in XY and resting on `z in [0, depth]`.
pub fn make_text_3d_with_font(
    text: &str,
    height: f64,
    depth: f64,
    font_bytes: &[u8],
    op_id: u32,
) -> Result<PolyMesh, String> {
    if text.trim().is_empty() {
        return Err("text3d requires non-empty text".into());
    }
    if text.chars().count() > 64 {
        return Err("text3d exceeds maximum of 64 characters".into());
    }
    if !height.is_finite() || !depth.is_finite() || height <= 1e-5 || depth <= 1e-5 {
        return Err("text3d height and depth must be positive".into());
    }

    let face = ttf_parser::Face::parse(font_bytes, 0)
        .map_err(|e| format!("text3d: failed to parse font: {e}"))?;

    let upem = f64::from(face.units_per_em()).max(1.0);

    // Reference cap height so `height` matches the visual height of capital letters
    // (consistent with the built-in 5x7 font).
    let ref_h = face
        .capital_height()
        .filter(|&h| h > 0)
        .map(f64::from)
        .or_else(|| {
            let gid = face.glyph_index('H')?;
            let bb = face.glyph_bounding_box(gid)?;
            let h = i32::from(bb.y_max) - i32::from(bb.y_min);
            (h > 0).then_some(f64::from(h))
        })
        .or_else(|| {
            let asc = face.ascender();
            (asc > 0).then_some(f64::from(asc))
        })
        .unwrap_or(upem);
    let scale = height / ref_h;

    let chars: Vec<char> = text.chars().collect();
    let mut missing: Vec<char> = Vec::new();
    let mut glyph_ids: Vec<Option<ttf_parser::GlyphId>> = Vec::with_capacity(chars.len());
    for &ch in &chars {
        if ch.is_whitespace() {
            // Glyph 0 is .notdef, not a space. Fall back to a fixed spacing advance
            // when the font has no dedicated whitespace glyph.
            glyph_ids.push(face.glyph_index(ch).filter(|gid| gid.0 != 0));
            continue;
        }
        match face.glyph_index(ch) {
            Some(gid) if gid.0 != 0 => glyph_ids.push(Some(gid)),
            _ => {
                if !missing.contains(&ch) {
                    missing.push(ch);
                }
                glyph_ids.push(None);
            }
        }
    }
    if !missing.is_empty() {
        let list: Vec<String> = missing
            .iter()
            .map(|c| {
                if c.is_control() {
                    format!("'{}'", c.escape_default())
                } else {
                    format!("'{c}'")
                }
            })
            .collect();
        return Err(format!(
            "text3d: font does not contain glyph(s) for {}",
            list.join(" ")
        ));
    }

    let tol = upem * 0.003;
    let eps = upem * 1e-4;
    let min_area = upem * upem * 1e-7;

    let mut out = PolyMesh::new();
    let mut cursor_x = 0.0_f64;
    let mut prev_gid: Option<ttf_parser::GlyphId> = None;

    for (idx, &ch) in chars.iter().enumerate() {
        let gid_opt = glyph_ids[idx];
        if let (Some(prev), Some(curr)) = (prev_gid, gid_opt) {
            cursor_x += kerning_advance(&face, prev, curr);
        }

        if let Some(gid) = gid_opt {
            if !ch.is_whitespace() {
                let mut collector = GlyphOutlineCollector::new(tol);
                if face.outline_glyph(gid, &mut collector).is_some() {
                    collector.finish_current();
                    let contours: Vec<Vec<(f64, f64)>> = collector
                        .contours
                        .iter()
                        .filter_map(|c| clean_contour(c, eps, min_area))
                        .collect();

                    if !contours.is_empty() {
                        extrude_glyph_contours(&contours, cursor_x, scale, depth, op_id, &mut out)?;
                    }
                }
            }
            let adv = face
                .glyph_hor_advance(gid)
                .map(f64::from)
                .unwrap_or(upem * 0.25);
            cursor_x += adv;
            prev_gid = Some(gid);
        } else {
            // Whitespace character without an explicit glyph entry.
            cursor_x += upem * 0.25;
            prev_gid = None;
        }
    }

    if out.faces.is_empty() {
        return Err("text3d produced no visible glyphs".into());
    }

    let bb = out.aabb();
    if bb.is_valid() {
        let cx = 0.5 * (bb.min.x + bb.max.x);
        let cy = 0.5 * (bb.min.y + bb.max.y);
        out.translate(Vec3::new(-cx, -cy, 0.0));
    }
    out.tag_all_faces("text");
    Ok(out)
}

fn extrude_glyph_contours(
    contours: &[Vec<(f64, f64)>],
    cursor_x: f64,
    scale: f64,
    depth: f64,
    op_id: u32,
    out: &mut PolyMesh,
) -> Result<(), String> {
    let n = contours.len();
    let areas: Vec<f64> = contours.iter().map(|c| signed_area_2d(c).abs()).collect();
    let samples: Vec<(f64, f64)> = contours.iter().map(|c| contour_sample_point(c)).collect();

    // Classify contours by containment depth (even = outer solid, odd = hole) so both
    // TrueType (CW outer) and OpenType/CFF (CCW outer) fonts work identically, including
    // nested islands (e.g. '©', '®', '◎').
    let mut depths: Vec<usize> = vec![0; n];
    let mut parents: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        let p = samples[i];
        let mut depth_i = 0usize;
        let mut best_parent: Option<(usize, f64)> = None;
        for j in 0..n {
            if i == j || areas[j] <= areas[i] {
                continue;
            }
            if pt_in_poly_2d(p, &contours[j]) {
                depth_i += 1;
                if best_parent.is_none_or(|(_, ba)| areas[j] < ba) {
                    best_parent = Some((j, areas[j]));
                }
            }
        }
        depths[i] = depth_i;
        parents[i] = best_parent.map(|(j, _)| j);
    }

    let transform = |pts: &[(f64, f64)]| -> Vec<(f64, f64)> {
        pts.iter()
            .map(|&(x, y)| ((x + cursor_x) * scale, y * scale))
            .collect()
    };

    for i in 0..n {
        if depths[i] % 2 != 0 {
            continue;
        }
        let outer = transform(&contours[i]);
        let mut holes: Vec<Vec<(f64, f64)>> = Vec::new();
        for j in 0..n {
            if depths[j] == depths[i] + 1 && parents[j] == Some(i) {
                holes.push(transform(&contours[j]));
            }
        }
        let solid = make_extrude_2d_with_holes(&outer, &holes, 0.0, depth, op_id)?;
        out.append_mesh(&solid);
    }
    Ok(())
}
