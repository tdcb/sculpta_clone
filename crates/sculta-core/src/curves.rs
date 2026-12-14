//! Curves & 2D Sketch Extrusion with Holes:
//! - Bezier & clamped uniform B-Spline / NURBS 3D curve evaluators (Cox-de Boor)
//! - 2D polygon extrusion with arbitrary inner holes (mutual-visibility bridge + ear-clipping)
//! - Variable-scale & twist 3D rail sweep (`make_sweep_advanced`)

use crate::analytic::{AnalyticSurface, SurfaceRef};
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use smallvec::{smallvec, SmallVec};

/// Evaluate a Bezier curve (De Casteljau) across `segs` segments.
pub fn eval_bezier_3d(ctrl: &[Vec3], segs: usize) -> Result<Vec<Vec3>, String> {
    if ctrl.len() < 2 {
        return Err("bezier requires at least 2 control points".into());
    }
    if ctrl.len() > 64 {
        return Err("bezier exceeds 64 control points".into());
    }
    let segs = segs.clamp(4, 128);
    let mut out = Vec::with_capacity(segs + 1);
    let mut work = Vec::with_capacity(ctrl.len());
    for i in 0..=segs {
        let t = (i as f64) / (segs as f64);
        work.clear();
        work.extend_from_slice(ctrl);
        let mut n = work.len();
        while n > 1 {
            for j in 0..(n - 1) {
                work[j] = work[j] * (1.0 - t) + work[j + 1] * t;
            }
            n -= 1;
        }
        out.push(work[0]);
    }
    Ok(out)
}

/// Evaluate a clamped uniform B-Spline / NURBS curve (Cox-de Boor) of `degree` (1..=5).
pub fn eval_nurbs_3d(ctrl: &[Vec3], weights: Option<&[f64]>, degree: usize, segs: usize) -> Result<Vec<Vec3>, String> {
    let n = ctrl.len();
    if n < 2 {
        return Err("nurbs requires at least 2 control points".into());
    }
    if n > 128 {
        return Err("nurbs exceeds 128 control points".into());
    }
    let p = degree.clamp(1, (n - 1).min(5));
    let segs = segs.clamp(4, 128);

    // Clamped uniform knot vector of length n + p + 1
    let m = n + p;
    let mut knots = vec![0.0f64; m + 1];
    let internal = m - 2 * p;
    for (i, knot) in knots.iter_mut().enumerate().take(m + 1) {
        if i <= p {
            *knot = 0.0;
        } else if i >= m - p {
            *knot = 1.0;
        } else {
            *knot = ((i - p) as f64) / (internal.max(1) as f64);
        }
    }

    let mut out = Vec::with_capacity(segs + 1);
    for s in 0..=segs {
        let u = if s == segs { 1.0 - 1e-12 } else { (s as f64) / (segs as f64) };
        // Cox-de Boor basis evaluation
        let mut basis = vec![0.0f64; n];
        for i in 0..n {
            if u >= knots[i] && u < knots[i + 1] {
                basis[i] = 1.0;
            }
        }
        for d in 1..=p {
            let mut next = vec![0.0f64; n];
            for i in 0..n {
                let d1 = knots[i + d] - knots[i];
                let t1 = if d1.abs() > 1e-12 { ((u - knots[i]) / d1) * basis[i] } else { 0.0 };
                let t2 = if i + 1 < n {
                    let d2 = knots[i + d + 1] - knots[i + 1];
                    if d2.abs() > 1e-12 { ((knots[i + d + 1] - u) / d2) * basis[i + 1] } else { 0.0 }
                } else {
                    0.0
                };
                next[i] = t1 + t2;
            }
            basis = next;
        }
        let mut num = Vec3::ZERO;
        let mut den = 0.0f64;
        for i in 0..n {
            let w = weights.and_then(|ws| ws.get(i).copied()).unwrap_or(1.0).max(1e-6);
            let bw = basis[i] * w;
            num += ctrl[i] * bw;
            den += bw;
        }
        out.push(if den.abs() > 1e-12 { num / den } else { ctrl[n - 1] });
    }
    if let Some(last) = out.last_mut() {
        *last = ctrl[n - 1];
    }
    Ok(out)
}

pub(crate) fn poly_area_2d(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len();
    let mut a = 0.0;
    for i in 0..n {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % n];
        a += x0 * y1 - x1 * y0;
    }
    0.5 * a
}

fn cross2d(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn pt_in_tri_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> bool {
    let c1 = cross2d(a, b, p);
    let c2 = cross2d(b, c, p);
    let c3 = cross2d(c, a, p);
    c1 >= -1e-11 && c2 >= -1e-11 && c3 >= -1e-11
}

pub(crate) fn segs_properly_intersect(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let d1 = cross2d(a, b, c);
    let d2 = cross2d(a, b, d);
    let d3 = cross2d(c, d, a);
    let d4 = cross2d(c, d, b);
    ((d1 > 1e-11 && d2 < -1e-11) || (d1 < -1e-11 && d2 > 1e-11))
        && ((d3 > 1e-11 && d4 < -1e-11) || (d3 < -1e-11 && d4 > 1e-11))
}

fn ear_clip_2d(poly: &[(f64, f64)], indices: &[usize]) -> Vec<[usize; 3]> {
    let mut rem: Vec<usize> = (0..poly.len()).collect();
    let mut tris = Vec::with_capacity(poly.len().saturating_sub(2));
    let mut guard = poly.len() * poly.len() + 16;
    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut clipped = false;
        for i in 0..m {
            let ip = rem[(i + m - 1) % m];
            let ic = rem[i];
            let inx = rem[(i + 1) % m];
            let a = poly[ip];
            let b = poly[ic];
            let c = poly[inx];
            if cross2d(a, b, c) <= 1e-11 {
                continue;
            }
            let mut has_inside = false;
            for &k in &rem {
                if k == ip || k == ic || k == inx { continue; }
                let pk = poly[k];
                // Ignore bridge duplicate coordinates
                if (pk.0 - a.0).abs() < 1e-10 && (pk.1 - a.1).abs() < 1e-10 { continue; }
                if (pk.0 - b.0).abs() < 1e-10 && (pk.1 - b.1).abs() < 1e-10 { continue; }
                if (pk.0 - c.0).abs() < 1e-10 && (pk.1 - c.1).abs() < 1e-10 { continue; }
                if pt_in_tri_2d(pk, a, b, c) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                if indices[ip] != indices[ic] && indices[ic] != indices[inx] && indices[inx] != indices[ip] {
                    tris.push([indices[ip], indices[ic], indices[inx]]);
                }
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate/collinear fallback: clip best positive-area corner
            let mut best_i = 0usize;
            let mut best_a = -1e30;
            for i in 0..m {
                let a = cross2d(poly[rem[(i + m - 1) % m]], poly[rem[i]], poly[rem[(i + 1) % m]]);
                if a > best_a {
                    best_a = a;
                    best_i = i;
                }
            }
            let ip = rem[(best_i + m - 1) % m];
            let ic = rem[best_i];
            let inx = rem[(best_i + 1) % m];
            if indices[ip] != indices[ic] && indices[ic] != indices[inx] && indices[inx] != indices[ip] {
                tris.push([indices[ip], indices[ic], indices[inx]]);
            }
            rem.remove(best_i);
        }
    }
    if rem.len() == 3 {
        let (a, b, c) = (indices[rem[0]], indices[rem[1]], indices[rem[2]]);
        if a != b && b != c && c != a {
            tris.push([a, b, c]);
        }
    }
    tris
}

/// Ray-casting point-in-polygon test in 2D (even-odd rule).
pub(crate) fn pt_in_poly_2d(p: (f64, f64), poly: &[(f64, f64)]) -> bool {
    let n = poly.len();
    let mut inside = false;
    let mut j = n.saturating_sub(1);
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        let cond = (yi > p.1) != (yj > p.1);
        if cond {
            let x_int = (xj - xi) * (p.1 - yi) / (yj - yi) + xi;
            if p.0 < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

pub(crate) type HoleLoop2d = (Vec<(f64, f64)>, Vec<usize>);

/// Whether `p` lies on the open segment `a`-`b` (not at its ends), within a scale-relative tolerance.
fn pt_on_open_seg_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> bool {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-24 {
        return false;
    }
    let len = len2.sqrt();
    let tol = 1e-9 * len.max(1.0);
    if cross2d(a, b, p).abs() / len > tol {
        return false;
    }
    let t = ((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2;
    let end_eps = tol / len;
    t > end_eps && t < 1.0 - end_eps
}

/// Whether the direction from loop vertex `a` (between `prev` and `next`) toward `b` points into
/// the region on the loop's left (the material side of a CCW outer loop or a CW hole loop).
fn locally_inside_2d(prev: (f64, f64), a: (f64, f64), next: (f64, f64), b: (f64, f64)) -> bool {
    if cross2d(prev, a, next) > 0.0 {
        cross2d(a, next, b) > 0.0 && cross2d(prev, a, b) > 0.0
    } else {
        cross2d(a, next, b) > 0.0 || cross2d(prev, a, b) > 0.0
    }
}

/// Index of the vertex of `stitched` to bridge hole vertex `h_pts[h_start]` to.
///
/// Prefers the closest vertex (penalising ones to the left) whose bridge provably stays inside the
/// region: it crosses no edge, passes through no vertex of the stitched loop, this hole or any hole
/// still to be stitched, and its midpoint lies inside `outer` and outside every hole (#184: a bridge
/// that ran through its own hole produced overlapping triangles). If no such bridge exists (degenerate
/// input) it falls back to plain edge-crossing visibility, as before.
fn choose_hole_bridge(
    stitched: &[(f64, f64)],
    h_pts: &[(f64, f64)],
    h_start: usize,
    pending: &[&[(f64, f64)]],
    outer: &[(f64, f64)],
    all_holes: &[&[(f64, f64)]],
) -> usize {
    let hp = h_pts[h_start];
    let sn = stitched.len();
    let hn = h_pts.len();
    let same = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-10 && (a.1 - b.1).abs() < 1e-10;
    for strict in [true, false] {
        let mut best: Option<(usize, f64)> = None;
        for oi in 0..sn {
            let op = stitched[oi];
            let dx = op.0 - hp.0;
            let dy = op.1 - hp.1;
            let mut blocked = (0..sn).any(|ei| {
                let en = (ei + 1) % sn;
                ei != oi && en != oi && segs_properly_intersect(hp, op, stitched[ei], stitched[en])
            }) || (0..hn).any(|ei| {
                let en = (ei + 1) % hn;
                ei != h_start && en != h_start && segs_properly_intersect(hp, op, h_pts[ei], h_pts[en])
            });
            if !blocked && strict {
                // Enter each end through its material-side wedge: a vertex already used by an
                // earlier bridge appears twice, and only one copy faces this hole.
                let (sp, sn_) = (stitched[(oi + sn - 1) % sn], stitched[(oi + 1) % sn]);
                let (hp_prev, hp_next) = (h_pts[(h_start + hn - 1) % hn], h_pts[(h_start + 1) % hn]);
                if !locally_inside_2d(sp, op, sn_, hp) || !locally_inside_2d(hp_prev, hp, hp_next, op) {
                    blocked = true;
                }
            }
            if !blocked && strict {
                let loops = [stitched, h_pts].into_iter().chain(pending.iter().copied());
                for lp in loops {
                    let n = lp.len();
                    for i in 0..n {
                        let (e0, e1) = (lp[i], lp[(i + 1) % n]);
                        if segs_properly_intersect(hp, op, e0, e1)
                            || (!same(e0, hp) && !same(e0, op) && pt_on_open_seg_2d(e0, hp, op))
                        {
                            blocked = true;
                            break;
                        }
                    }
                    if blocked {
                        break;
                    }
                }
                let mid = ((hp.0 + op.0) * 0.5, (hp.1 + op.1) * 0.5);
                if !blocked && (!pt_in_poly_2d(mid, outer) || all_holes.iter().any(|h| pt_in_poly_2d(mid, h))) {
                    blocked = true;
                }
            }
            if !blocked {
                let penalty = if dx < -1e-9 { 10.0 } else { 1.0 };
                let score = (dx * dx + dy * dy) * penalty;
                if best.is_none_or(|(_, b)| score < b) {
                    best = Some((oi, score));
                }
            }
        }
        if let Some((oi, _)) = best {
            return oi;
        }
    }
    0
}

/// Triangulate a CCW 2D outer polygon with zero or more CW inner holes, returning
/// triangle index triples using the caller's mesh vertex indices.
pub(crate) fn triangulate_polygon_with_holes_2d(
    outer_pts: &[(f64, f64)],
    outer_idx: &[usize],
    holes: &[HoleLoop2d],
) -> Vec<[usize; 3]> {
    if outer_pts.len() < 3 || outer_pts.len() != outer_idx.len() {
        return Vec::new();
    }
    let mut stitched_pts: Vec<(f64, f64)> = outer_pts.to_vec();
    let mut stitched_idx: Vec<usize> = outer_idx.to_vec();

    // Sort holes descending by rightmost X so earlier bridges never obstruct later holes.
    let mut hole_order: Vec<(usize, usize, f64)> = holes
        .iter()
        .enumerate()
        .filter(|(_, (pts, idx))| pts.len() >= 3 && pts.len() == idx.len())
        .filter_map(|(hi, (pts, _))| {
            let (best_j, p) = pts
                .iter()
                .enumerate()
                .max_by(|a, b| a.1 .0.total_cmp(&b.1 .0))?;
            Some((hi, best_j, p.0))
        })
        .collect();
    hole_order.sort_by(|a, b| b.2.total_cmp(&a.2));

    let all_holes: Vec<&[(f64, f64)]> = holes.iter().map(|(p, _)| p.as_slice()).collect();
    let mut pending: Vec<usize> = hole_order.iter().map(|h| h.0).collect();
    for (hi, h_start, _) in hole_order {
        pending.retain(|&p| p != hi);
        let (h_pts, h_idx) = &holes[hi];
        let pend: Vec<&[(f64, f64)]> = pending.iter().map(|&p| holes[p].0.as_slice()).collect();
        let best_oi = choose_hole_bridge(&stitched_pts, h_pts, h_start, &pend, outer_pts, &all_holes);
        let sn = stitched_pts.len();
        let hn = h_pts.len();
        let mut new_pts = Vec::with_capacity(sn + hn + 2);
        let mut new_idx = Vec::with_capacity(sn + hn + 2);
        for i in 0..=best_oi {
            new_pts.push(stitched_pts[i]);
            new_idx.push(stitched_idx[i]);
        }
        for k in 0..=hn {
            let idx = (h_start + k) % hn;
            new_pts.push(h_pts[idx]);
            new_idx.push(h_idx[idx]);
        }
        for i in best_oi..sn {
            new_pts.push(stitched_pts[i]);
            new_idx.push(stitched_idx[i]);
        }
        stitched_pts = new_pts;
        stitched_idx = new_idx;
    }

    ear_clip_2d(&stitched_pts, &stitched_idx)
}

fn point_on_segment_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> bool {
    if cross2d(a, b, p) != 0.0 {
        return false;
    }
    p.0 >= a.0.min(b.0)
        && p.0 <= a.0.max(b.0)
        && p.1 >= a.1.min(b.1)
        && p.1 <= a.1.max(b.1)
}

/// Unlike `segs_properly_intersect`, this also treats endpoint touching and collinear overlap as
/// intersection. Sketch loops must be disjoint everywhere except at adjacent edges' shared end.
fn segments_intersect_2d(
    a: (f64, f64),
    b: (f64, f64),
    c: (f64, f64),
    d: (f64, f64),
) -> bool {
    if a.0.max(b.0) < c.0.min(d.0)
        || c.0.max(d.0) < a.0.min(b.0)
        || a.1.max(b.1) < c.1.min(d.1)
        || c.1.max(d.1) < a.1.min(b.1)
    {
        return false;
    }
    let ab_c = cross2d(a, b, c);
    let ab_d = cross2d(a, b, d);
    let cd_a = cross2d(c, d, a);
    let cd_b = cross2d(c, d, b);
    if ((ab_c > 0.0 && ab_d < 0.0) || (ab_c < 0.0 && ab_d > 0.0))
        && ((cd_a > 0.0 && cd_b < 0.0) || (cd_a < 0.0 && cd_b > 0.0))
    {
        return true;
    }
    (ab_c == 0.0 && point_on_segment_2d(c, a, b))
        || (ab_d == 0.0 && point_on_segment_2d(d, a, b))
        || (cd_a == 0.0 && point_on_segment_2d(a, c, d))
        || (cd_b == 0.0 && point_on_segment_2d(b, c, d))
}

fn validate_loop_2d(pts: &[(f64, f64)], what: &str) -> Result<(), String> {
    if pts.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
        return Err(format!("extrude2d {what} contains non-finite coordinates"));
    }
    let area = poly_area_2d(pts);
    if !area.is_finite() || area == 0.0 {
        return Err(format!("extrude2d {what} must have non-zero area"));
    }
    let n = pts.len();
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let curr = pts[i];
        let next = pts[(i + 1) % n];
        if curr == prev || curr == next {
            return Err(format!("extrude2d {what} contains duplicate adjacent points"));
        }
        // Collinear points are harmless, but an immediate reversal overlaps two edges.
        let ab = (curr.0 - prev.0, curr.1 - prev.1);
        let bc = (next.0 - curr.0, next.1 - curr.1);
        if cross2d(prev, curr, next) == 0.0 && ab.0 * bc.0 + ab.1 * bc.1 < 0.0 {
            return Err(format!("extrude2d {what} contains a backtracking edge"));
        }
        for j in (i + 1)..n {
            if j == i + 1 || (i == 0 && j == n - 1) {
                continue;
            }
            if segments_intersect_2d(curr, next, pts[j], pts[(j + 1) % n]) {
                return Err(format!(
                    "extrude2d {what} self-intersects or touches itself"
                ));
            }
        }
    }
    Ok(())
}

fn loops_intersect_2d(a: &[(f64, f64)], b: &[(f64, f64)]) -> bool {
    (0..a.len()).any(|i| {
        (0..b.len())
            .any(|j| segments_intersect_2d(a[i], a[(i + 1) % a.len()], b[j], b[(j + 1) % b.len()]))
    })
}

/// Extrude a 2D polygon with arbitrary inner holes along Z in `[z0, z1]` into a 100% watertight solid!
/// Uses mutual-visibility hole bridging (sorted by rightmost hole vertex) + ear-clipping triangulation.
pub fn make_extrude_2d_with_holes(
    outer_in: &[(f64, f64)],
    holes_in: &[Vec<(f64, f64)>],
    z0: f64,
    z1: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if outer_in.len() < 3 {
        return Err("extrude2d requires at least 3 outer polygon points".into());
    }
    if holes_in.len() > 32 {
        return Err("extrude2d exceeds maximum of 32 holes".into());
    }
    if !z0.is_finite() || !z1.is_finite() {
        return Err("extrude2d elevations must be finite".into());
    }
    let (z_lo, z_hi) = if z0 <= z1 { (z0, z1) } else { (z1, z0) };
    let height = z_hi - z_lo;
    if !height.is_finite() || height < 1e-6 {
        return Err("extrude2d height must be finite and non-zero".into());
    }

    validate_loop_2d(outer_in, "outer polygon")?;

    let mut outer = outer_in.to_vec();
    if poly_area_2d(&outer) < 0.0 {
        outer.reverse(); // CCW
    }

    let mut holes: Vec<Vec<(f64, f64)>> = Vec::with_capacity(holes_in.len());
    for (hole_index, h) in holes_in.iter().enumerate() {
        if h.len() < 3 {
            return Err(format!("extrude2d hole {hole_index} must have >= 3 points"));
        }
        validate_loop_2d(h, &format!("hole {hole_index}"))?;
        let mut hv = h.clone();
        if poly_area_2d(&hv) > 0.0 {
            hv.reverse(); // CW for inner holes
        }
        if !pt_in_poly_2d(hv[0], &outer) || loops_intersect_2d(&outer, &hv) {
            return Err(format!(
                "extrude2d hole {hole_index} must lie strictly inside the outer polygon"
            ));
        }
        for (previous_index, prev) in holes.iter().enumerate() {
            if loops_intersect_2d(prev, &hv)
                || pt_in_poly_2d(hv[0], prev)
                || pt_in_poly_2d(prev[0], &hv)
            {
                return Err(format!(
                    "extrude2d hole {hole_index} must be disjoint and non-nested with hole {previous_index}"
                ));
            }
        }
        holes.push(hv);
    }

    // Add all bottom and top vertices directly to PolyMesh
    let mut m = PolyMesh::new();
    let mut bot_loops: Vec<Vec<usize>> = Vec::with_capacity(1 + holes.len());
    let mut top_loops: Vec<Vec<usize>> = Vec::with_capacity(1 + holes.len());

    let mut add_loop = |pts: &[(f64, f64)]| -> (Vec<usize>, Vec<usize>) {
        let mut bl = Vec::with_capacity(pts.len());
        let mut tl = Vec::with_capacity(pts.len());
        for &(x, y) in pts {
            bl.push(m.add_vert(Vec3::new(x, y, z_lo)));
            tl.push(m.add_vert(Vec3::new(x, y, z_hi)));
        }
        (bl, tl)
    };
    let (ob, ot) = add_loop(&outer);
    bot_loops.push(ob);
    top_loops.push(ot);
    for h in &holes {
        let (hb, ht) = add_loop(h);
        bot_loops.push(hb);
        top_loops.push(ht);
    }

    // Build side walls: outer (CCW -> outward) and inner holes (CW -> inward toward hole cavity!)
    for (li, (bl, tl)) in bot_loops.iter().zip(top_loops.iter()).enumerate() {
        let k = bl.len();
        let tag = if li == 0 { "side" } else { "hole" };
        for i in 0..k {
            let ni = (i + 1) % k;
            m.add_face(smallvec![bl[i], bl[ni], tl[ni], tl[i]], op_id, Some(tag));
        }
    }

    // Bridge all holes into the outer polygon (sorted descending by max-X vertex of each hole)
    let mut hole_order: Vec<(usize, usize, f64)> = holes
        .iter()
        .enumerate()
        .filter_map(|(hi, h)| {
            let (best_j, p) = h
                .iter()
                .enumerate()
                .max_by(|a, b| a.1 .0.total_cmp(&b.1 .0))?;
            Some((hi, best_j, p.0))
        })
        .collect();
    hole_order.sort_by(|a, b| b.2.total_cmp(&a.2));

    let mut stitched_pts: Vec<(f64, f64)> = outer.clone();
    let mut stitched_top: Vec<usize> = top_loops[0].clone();
    let mut stitched_bot: Vec<usize> = bot_loops[0].clone();

    let all_holes: Vec<&[(f64, f64)]> = holes.iter().map(Vec::as_slice).collect();
    let mut pending: Vec<usize> = hole_order.iter().map(|h| h.0).collect();
    for (hi, h_start, _) in hole_order {
        pending.retain(|&p| p != hi);
        let h_pts = &holes[hi];
        let h_top = &top_loops[hi + 1];
        let h_bot = &bot_loops[hi + 1];
        let pend: Vec<&[(f64, f64)]> = pending.iter().map(|&p| holes[p].as_slice()).collect();
        let best_oi = choose_hole_bridge(&stitched_pts, h_pts, h_start, &pend, &outer, &all_holes);
        let sn = stitched_pts.len();

        // Splice hole loop (starting at h_start) into stitched polygon at best_oi
        let hn = h_pts.len();
        let mut new_pts = Vec::with_capacity(sn + hn + 2);
        let mut new_top = Vec::with_capacity(sn + hn + 2);
        let mut new_bot = Vec::with_capacity(sn + hn + 2);

        for i in 0..=best_oi {
            new_pts.push(stitched_pts[i]);
            new_top.push(stitched_top[i]);
            new_bot.push(stitched_bot[i]);
        }
        for k in 0..=hn {
            let idx = (h_start + k) % hn;
            new_pts.push(h_pts[idx]);
            new_top.push(h_top[idx]);
            new_bot.push(h_bot[idx]);
        }
        for i in best_oi..sn {
            new_pts.push(stitched_pts[i]);
            new_top.push(stitched_top[i]);
            new_bot.push(stitched_bot[i]);
        }
        stitched_pts = new_pts;
        stitched_top = new_top;
        stitched_bot = new_bot;
    }

    // Triangulate top cap (CCW -> +Z) and bottom cap (CW -> -Z)
    let top_tris = ear_clip_2d(&stitched_pts, &stitched_top);
    let bot_tris = ear_clip_2d(&stitched_pts, &stitched_bot);
    let boundary_vertices = outer.len() + holes.iter().map(Vec::len).sum::<usize>();
    let expected_tris = boundary_vertices + 2 * holes.len() - 2;
    if top_tris.len() != expected_tris || bot_tris.len() != expected_tris {
        return Err("extrude2d could not triangulate the polygon and holes completely".into());
    }
    let s_top = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, 0.0, z_hi), Vec3::Z));
    let s_bot = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, 0.0, z_lo), -Vec3::Z));
    let side_count = m.faces.len();
    for [a, b, c] in top_tris {
        let fi = m.add_face(smallvec![a, b, c], op_id, Some("top"));
        m.faces[fi].surface = Some(SurfaceRef::new(s_top, true));
    }
    for [a, b, c] in bot_tris {
        let fi = m.add_face(smallvec![a, c, b], op_id, Some("bottom"));
        m.faces[fi].surface = Some(SurfaceRef::new(s_bot, true));
    }
    m.ensure_outward_winding();
    for fi in 0..side_count {
        let n = m.face_normal(fi);
        if n.len_sq() > 0.5 {
            let p0 = m.verts[m.faces[fi].verts[0]];
            let sid = m.add_surface(AnalyticSurface::plane(p0, n));
            m.faces[fi].surface = Some(SurfaceRef::new(sid, true));
        }
    }
    Ok(m)
}

/// Advanced 3D rail sweep supporting linear taper (`scale_end`) and progressive twist (`twist_deg`).
pub fn make_sweep_advanced(
    profile_2d: &[(f64, f64)],
    path: &[Vec3],
    scale_end: f64,
    twist_deg: f64,
    closed: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if profile_2d.len() < 3 {
        return Err("sweep requires >= 3 profile points".into());
    }
    if path.len() < 2 {
        return Err("sweep requires >= 2 path points".into());
    }
    if path.len() > 256 {
        return Err("sweep path exceeds 256 points".into());
    }
    let mut prof = profile_2d.to_vec();
    if poly_area_2d(&prof) < 0.0 {
        prof.reverse();
    }
    let n = path.len();
    let mut m = PolyMesh::new();
    let twist_rad = twist_deg.to_radians();
    let sc_end = scale_end.clamp(0.05, 10.0);
    let rings = crate::primitives::add_sweep_rings(&mut m, path, closed, Vec3::Z, "sweep", &|i| {
        let u = (i as f64) / ((n - 1).max(1) as f64);
        let sc = 1.0 + (sc_end - 1.0) * u;
        let (st, ct) = (twist_rad * u).sin_cos();
        prof.iter().map(|&(px, py)| ((px * ct - py * st) * sc, (px * st + py * ct) * sc)).collect()
    })?;

    let seg_count = if closed { n } else { n - 1 };
    let np = prof.len();
    for i in 0..seg_count {
        let ni = (i + 1) % n;
        for j in 0..np {
            let nj = (j + 1) % np;
            m.add_face(smallvec![rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]], op_id, Some("sweep"));
        }
    }
    if !closed {
        let start_cap: SmallVec<[usize; 4]> = rings[0].iter().copied().collect();
        m.add_face(start_cap, op_id, Some("cap_start"));
        let end_cap: SmallVec<[usize; 4]> = rings[n - 1].iter().rev().copied().collect();
        m.add_face(end_cap, op_id, Some("cap_end"));
    }
    m.ensure_outward_winding();
    Ok(m)
}
