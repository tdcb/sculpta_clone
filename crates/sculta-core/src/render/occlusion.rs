//! Intersect feature edges with opaque triangles before rounding to pixels.
//! The nearest pixel centre may hit a different face across a fold or a slit.
//! In screen space both reciprocal perspective distance and negative
//! orthographic distance are affine over each triangle. Larger means closer.
use super::{F32x4, Vec3};

#[derive(Clone, Copy)]
struct Bounds {
    lo: F32x4,
    hi: F32x4,
    near: f64,
}
impl Bounds {
    fn point(v: Vec3) -> Self {
        // Include the diagonals to reject long, slanted faces cheaply. Only
        // these conservative overlap checks use f32, never the clipping.
        let xy = F32x4::new(
            v.x as f32,
            v.y as f32,
            (v.x + v.y) as f32,
            (v.x - v.y) as f32,
        );
        Self {
            lo: xy,
            hi: xy,
            near: v.z,
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
            near: self.near.max(other.near),
        }
    }

    fn overlaps(self, line: Self) -> bool {
        self.near > line.near && !self.hi.lt(line.lo).or(line.hi.lt(self.lo)).any()
    }
}

const GROUP: usize = 8;

pub(super) struct Outlines {
    points: Vec<Vec3>,
    faces: Vec<[u32; 3]>,
    levels: Vec<Vec<Bounds>>,
    dims: [usize; 2],
    hidden: Vec<bool>,
}

impl Outlines {
    pub fn new(n: usize, width: usize, height: usize) -> Self {
        Self {
            points: Vec::with_capacity(n),
            faces: Vec::new(),
            levels: vec![Vec::new()],
            dims: [width, height],
            hidden: Vec::new(),
        }
    }

    pub fn project(&mut self, x: f64, y: f64, z: f64) {
        self.points.push(Vec3::new(x, y, z));
    }

    pub fn add(&mut self, tri: [u32; 3]) {
        let [a, b, c] = tri.map(|i| self.points[i as usize]);
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        if hi.x < -1. || hi.y < -1. || lo.x > self.dims[0] as f64 || lo.y > self.dims[1] as f64 {
            return;
        }
        self.faces.push(tri);
        self.levels[0].push(
            Bounds::point(a)
                .union(Bounds::point(b))
                .union(Bounds::point(c)),
        );
    }

    // Keep faces in mesh order and group consecutive bounds. A parent at
    // index i covers children beginning at GROUP * i on the level below.
    pub fn build(&mut self) {
        while let Some(level) = self.levels.last().filter(|l| l.len() > GROUP) {
            let next = level
                .chunks(GROUP)
                .map(|c| c[1..].iter().copied().fold(c[0], Bounds::union))
                .collect();
            self.levels.push(next);
        }
    }

    pub fn segment(&self, i: usize, j: usize, long: bool) -> Option<(Vec3, Vec3)> {
        let (p, q) = (self.points[i], self.points[j]);
        let [w, h] = self.dims.map(|d| d as f64);
        if p.x.max(q.x) < -1. || p.y.max(q.y) < -1. || p.x.min(q.x) > w || p.y.min(q.y) > h {
            return None;
        }
        if !long {
            return Some((p, q));
        }
        let mut range = (0., 1.);
        for (a, b) in [
            (p.x + 1., q.x + 1.),
            (w - p.x, w - q.x),
            (p.y + 1., q.y + 1.),
            (h - p.y, h - q.y),
        ] {
            if !clip(&mut range, a, b) {
                return None;
            }
        }
        Some((p + (q - p) * range.0, p + (q - p) * range.1))
    }

    pub fn mask(&mut self, p: Vec3, q: Vec3, steps: i32) -> &[bool] {
        let mut line = Bounds::point(p).union(Bounds::point(q));
        line.near = p.z.min(q.z);
        self.hidden.clear();
        self.hidden.resize(steps as usize + 1, false);
        // Traverse without a stack. Stop early only once every sample is
        // hidden, even if hundreds of overlapping faces share a pixel.
        let mut next = 0;
        let top = self.levels.len() - 1;
        let mut level = top;
        let mut id = 0;
        loop {
            let row = &self.levels[level];
            if id < row.len() && row[id].overlaps(line) {
                if level != 0 {
                    level -= 1;
                    id *= GROUP;
                    continue;
                }
                let verts = self.faces[id].map(|k| self.points[k as usize]);
                if let Some((lo, hi)) = behind(p, q, verts) {
                    // Shared sides can straddle an integer by a few ulps.
                    // Round outward in sample units, never in depth.
                    const ROUNDING: f64 = 1e-9;
                    let first = (lo * f64::from(steps) - ROUNDING).ceil() as usize;
                    let last = (hi * f64::from(steps) + ROUNDING).floor() as usize;
                    if first <= last && last >= next {
                        self.hidden[first..=last].fill(true);
                        if first <= next {
                            next = last + 1;
                            while next < self.hidden.len() && self.hidden[next] {
                                next += 1;
                            }
                            if next == self.hidden.len() {
                                break;
                            }
                        }
                    }
                }
            }
            id += 1;
            if id >= row.len() {
                break;
            }
            while level < top && id % GROUP == 0 {
                level += 1;
                id /= GROUP;
            }
        }
        &self.hidden
    }
}

// Clip the segment to the part behind the triangle's plane and inside its
// three sides. Keep contact visible, including a separate flush part.
fn behind(p: Vec3, q: Vec3, [a, b, c]: [Vec3; 3]) -> Option<(f64, f64)> {
    let n = (b - a).cross(c - a);
    if n.z == 0. || a.z.max(b.z).max(c.z) <= p.z.min(q.z) {
        return None;
    }
    let mut range = (0., 1.);
    let sign = n.z.signum();
    // Allow a small relative error in the plane test for coplanar edges.
    let depth = |r: Vec3| (a - r).dot(n) * sign - 1e-10 * n.z.abs() * r.z.abs();
    if !clip(&mut range, depth(p), depth(q)) {
        return None;
    }
    for (u, v) in [(a, b), (b, c), (c, a)] {
        let d = v - u;
        let side = |r: Vec3| (d.x * (r.y - u.y) - d.y * (r.x - u.x)) * sign;
        if !clip(&mut range, side(p), side(q)) {
            return None;
        }
    }
    Some(range)
}

// For f(t) = u + (v-u)t, restrict the parameter range to f(t) >= 0.
fn clip(range: &mut (f64, f64), u: f64, v: f64) -> bool {
    if u < 0. {
        if v < 0. {
            return false;
        }
        range.0 = range.0.max(u / (u - v));
    } else if v < 0. {
        range.1 = range.1.min(u / (u - v));
    }
    range.0 <= range.1
}
