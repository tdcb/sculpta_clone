//! Triangle BVH (nearest point, ray cast, self overlap) and small triangle helpers for the QA checks.
use glam::Vec3;

pub struct Bvh {
    v: Vec<Vec3>,
    pub t: Vec<[u32; 3]>,
    nodes: Vec<Node>,
    order: Vec<u32>,
}

struct Node {
    min: Vec3,
    max: Vec3,
    /// leaf: first index into `order`; inner: index of the right child (the left child is the next node)
    a: u32,
    n: u32, // triangles in a leaf; 0 for an inner node
}

#[derive(Clone, Copy)]
pub struct Near {
    pub tri: usize,
    pub point: Vec3,
    pub dist: f32,
}

const LEAF: usize = 4;

impl Bvh {
    pub fn new(v: &[Vec3], t: &[[u32; 3]]) -> Bvh {
        let mut b = Bvh {
            v: v.to_vec(),
            t: t.to_vec(),
            nodes: Vec::new(),
            order: (0..t.len() as u32).collect(),
        };
        let bb: Vec<(Vec3, Vec3, Vec3)> = t
            .iter()
            .map(|tr| {
                let p = tr.map(|i| {
                    *v.get(i as usize)
                        .expect("Bvh::new: a triangle index past the vertices")
                });
                (
                    p[0].min(p[1]).min(p[2]),
                    p[0].max(p[1]).max(p[2]),
                    (p[0] + p[1] + p[2]) / 3.0,
                )
            })
            .collect();
        if !t.is_empty() {
            let mut order = std::mem::take(&mut b.order);
            b.build(&mut order, 0, t.len(), &bb);
            b.order = order;
        }
        b
    }

    fn build(
        &mut self,
        order: &mut [u32],
        lo: usize,
        hi: usize,
        bb: &[(Vec3, Vec3, Vec3)],
    ) -> usize {
        let (mut mn, mut mx) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        let (mut cmn, mut cmx) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for &i in &order[lo..hi] {
            let (a, b, c) = bb[i as usize];
            mn = mn.min(a);
            mx = mx.max(b);
            cmn = cmn.min(c);
            cmx = cmx.max(c);
        }
        let me = self.nodes.len();
        self.nodes.push(Node {
            min: mn,
            max: mx,
            a: lo as u32,
            n: (hi - lo) as u32,
        });
        if hi - lo <= LEAF {
            return me;
        }
        let e = cmx - cmn;
        let ax = if e.x >= e.y && e.x >= e.z {
            0
        } else if e.y >= e.z {
            1
        } else {
            2
        };
        order[lo..hi]
            .sort_unstable_by(|&p, &q| bb[p as usize].2[ax].total_cmp(&bb[q as usize].2[ax]));
        let mid = (lo + hi) / 2;
        self.build(order, lo, mid, bb);
        let right = self.build(order, mid, hi, bb);
        self.nodes[me].a = right as u32;
        self.nodes[me].n = 0;
        me
    }

    fn tri(&self, i: usize) -> [Vec3; 3] {
        self.t[i].map(|k| self.v[k as usize])
    }

    pub fn tri_pts(&self, i: usize) -> [Vec3; 3] {
        self.tri(i)
    }

    /// Nearest point on the surface within `max` (None when farther).
    pub fn nearest(&self, p: Vec3, max: f32) -> Option<Near> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best: Option<Near> = None;
        let mut best_d2 = if max.is_finite() { max * max } else { f32::MAX };
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let n = &self.nodes[ni];
            if box_d2(p, n.min, n.max) > best_d2 {
                continue;
            }
            if n.n > 0 {
                for &ti in &self.order[n.a as usize..(n.a + n.n) as usize] {
                    let [a, b, c] = self.tri(ti as usize);
                    let q = closest_on_tri(p, a, b, c);
                    let d2 = (q - p).length_squared();
                    // first of equally near triangles wins (ties on a shared edge decide a signed gap's sign)
                    if d2 <= best_d2 && best.is_none_or(|b| d2 < b.dist * b.dist) {
                        best_d2 = d2;
                        best = Some(Near {
                            tri: ti as usize,
                            point: q,
                            dist: d2.sqrt(),
                        });
                    }
                }
            } else {
                let (l, r) = (ni + 1, n.a as usize);
                let (dl, dr) = (
                    box_d2(p, self.nodes[l].min, self.nodes[l].max),
                    box_d2(p, self.nodes[r].min, self.nodes[r].max),
                );
                // nearer child popped first
                if dl <= dr {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
        best
    }

    /// First hit along `dir` (normalised here) within `max`, either face; returns (distance, triangle).
    pub fn ray(&self, o: Vec3, dir: Vec3, max: f32) -> Option<(f32, usize)> {
        if self.nodes.is_empty() {
            return None;
        }
        let d = dir.normalize();
        let inv = Vec3::ONE / d;
        let mut best: Option<(f32, usize)> = None;
        let mut tmax = max;
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let n = &self.nodes[ni];
            if !ray_box(o, inv, n.min, n.max, tmax) {
                continue;
            }
            if n.n > 0 {
                for &ti in &self.order[n.a as usize..(n.a + n.n) as usize] {
                    let [a, b, c] = self.tri(ti as usize);
                    if let Some(t) = ray_tri(o, d, a, b, c) {
                        if t <= tmax {
                            tmax = t;
                            best = Some((t, ti as usize));
                        }
                    }
                }
            } else {
                stack.push(n.a as usize);
                stack.push(ni + 1);
            }
        }
        best
    }

    /// Number of triangle pairs of this tree that cut through each other (`tri_tri_cuts`) and share no vertex index.
    pub fn self_cuts(&self) -> usize {
        if self.nodes.is_empty() {
            return 0;
        }
        let mut cuts = 0;
        let mut stack = vec![(0usize, 0usize)];
        while let Some((x, y)) = stack.pop() {
            let (nx, ny) = (&self.nodes[x], &self.nodes[y]);
            if x != y && !boxes_overlap(nx, ny) {
                continue;
            }
            let (xl, yl) = (nx.n > 0, ny.n > 0);
            if xl && yl {
                for i in nx.a..nx.a + nx.n {
                    for j in ny.a..ny.a + ny.n {
                        let (ti, tj) = (self.order[i as usize], self.order[j as usize]);
                        if (x == y && ti >= tj)
                            || self.t[ti as usize]
                                .iter()
                                .any(|k| self.t[tj as usize].contains(k))
                        {
                            continue;
                        }
                        // lower index first: the test is not symmetric in floats, and the host tests (lower, higher)
                        let (p, q) = (ti.min(tj) as usize, ti.max(tj) as usize);
                        if tri_tri_cuts(self.tri(p), self.tri(q)) {
                            cuts += 1;
                        }
                    }
                }
            } else if x == y {
                let (l, r) = (x + 1, nx.a as usize);
                stack.extend([(l, l), (l, r), (r, r)]);
            } else if !xl && (yl || volume(nx) >= volume(ny)) {
                stack.extend([(x + 1, y), (nx.a as usize, y)]);
            } else {
                stack.extend([(x, y + 1), (x, ny.a as usize)]);
            }
        }
        cuts
    }
}

fn volume(n: &Node) -> f32 {
    let e = n.max - n.min;
    e.x * e.y * e.z
}

fn boxes_overlap(a: &Node, b: &Node) -> bool {
    a.min.cmple(b.max).all() && b.min.cmple(a.max).all()
}

fn box_d2(p: Vec3, mn: Vec3, mx: Vec3) -> f32 {
    let d = (mn - p).max(p - mx).max(Vec3::ZERO);
    d.length_squared()
}

fn ray_box(o: Vec3, inv: Vec3, mn: Vec3, mx: Vec3, tmax: f32) -> bool {
    let (t1, t2) = ((mn - o) * inv, (mx - o) * inv);
    let (lo, hi) = (t1.min(t2), t1.max(t2));
    let (near, far) = (lo.max_element().max(0.0), hi.min_element().min(tmax));
    // NaN (0 * inf) falls through as a hit: conservative
    near <= far * (1.0 + 1e-6) + 1e-9 || near.is_nan() || far.is_nan()
}

/// Moller-Trumbore, both faces; distance along the unit `d`.
fn ray_tri(o: Vec3, d: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let (e1, e2) = (b - a, c - a);
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-30 {
        return None;
    }
    let inv = 1.0 / det;
    let s = o - a;
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = d.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    (t >= 0.0).then_some(t)
}

/// Ericson, Real-Time Collision Detection 5.1.5.
pub fn closest_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let den = 1.0 / (va + vb + vc);
    a + ab * (vb * den) + ac * (vc * den)
}

/// Unit normal of a triangle (zero for a degenerate one).
pub fn tri_normal(a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    (b - a).cross(c - a).normalize_or_zero()
}

/// Barycentric weights of `p` on triangle `abc` (f64, as the reference does).
pub fn barycentric(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> [f64; 3] {
    let f = |v: Vec3| v.as_dvec3();
    let (v0, v1, v2) = (f(b - a), f(c - a), f(p - a));
    let (d00, d01, d11, d20, d21) = (v0.dot(v0), v0.dot(v1), v1.dot(v1), v2.dot(v0), v2.dot(v1));
    let den = d00 * d11 - d01 * d01;
    if den.abs() < 1e-18 {
        return [1.0, 0.0, 0.0];
    }
    let (v, w) = ((d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den);
    [1.0 - v - w, v, w]
}

/// Triangle-triangle intersection (shared plane tests, then the interval overlap on the common line).
pub fn tri_tri(t1: [Vec3; 3], t2: [Vec3; 3]) -> bool {
    tri_tri_len(t1, t2).is_some()
}

/// `tri_tri`, with the length of the shared segment (0 for a touch or a coplanar overlap).
pub fn tri_tri_len(t1: [Vec3; 3], t2: [Vec3; 3]) -> Option<f32> {
    let n2 = (t2[1] - t2[0]).cross(t2[2] - t2[0]);
    let d1 = t1.map(|p| n2.dot(p - t2[0]));
    if d1.iter().all(|&d| d > 0.0) || d1.iter().all(|&d| d < 0.0) {
        return None;
    }
    let n1 = (t1[1] - t1[0]).cross(t1[2] - t1[0]);
    let d2 = t2.map(|p| n1.dot(p - t1[0]));
    if d2.iter().all(|&d| d > 0.0) || d2.iter().all(|&d| d < 0.0) {
        return None;
    }
    if d1.iter().all(|&d| d == 0.0) {
        return coplanar(t1, t2, n1).then_some(0.0);
    }
    let dir = n1.cross(n2);
    let ax = if dir.x.abs() >= dir.y.abs() && dir.x.abs() >= dir.z.abs() {
        0
    } else if dir.y.abs() >= dir.z.abs() {
        1
    } else {
        2
    };
    let (i1, i2) = (interval(t1, d1, ax), interval(t2, d2, ax));
    match (i1, i2) {
        (Some(a), Some(b)) => {
            let len = a.1.min(b.1) - a.0.max(b.0);
            (len >= 0.0).then_some(len)
        }
        _ => None,
    }
}

/// Where a triangle (signed plane distances `d`) crosses the other plane, projected on axis `ax`.
fn interval(t: [Vec3; 3], d: [f32; 3], ax: usize) -> Option<(f32, f32)> {
    let mut pts = Vec::with_capacity(2);
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        if d[i] == 0.0 {
            pts.push(t[i][ax]);
        }
        if (d[i] < 0.0 && d[j] > 0.0) || (d[i] > 0.0 && d[j] < 0.0) {
            let s = d[i] / (d[i] - d[j]);
            pts.push(t[i][ax] + (t[j][ax] - t[i][ax]) * s);
        }
    }
    let lo = pts.iter().copied().fold(f32::MAX, f32::min);
    let hi = pts.iter().copied().fold(f32::MIN, f32::max);
    (!pts.is_empty()).then_some((lo, hi))
}

fn coplanar(t1: [Vec3; 3], t2: [Vec3; 3], n: Vec3) -> bool {
    let a = n.abs();
    let (i, j) = if a.x >= a.y && a.x >= a.z {
        (1, 2)
    } else if a.y >= a.z {
        (0, 2)
    } else {
        (0, 1)
    };
    let p = |t: [Vec3; 3]| t.map(|v| [v[i], v[j]]);
    let (a, b) = (p(t1), p(t2));
    let side = |u: [f32; 2], v: [f32; 2], w: [f32; 2]| {
        (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    };
    let inside = |t: &[[f32; 2]; 3], q: [f32; 2]| {
        let s = [
            side(t[0], t[1], q),
            side(t[1], t[2], q),
            side(t[2], t[0], q),
        ];
        s.iter().all(|&x| x >= 0.0) || s.iter().all(|&x| x <= 0.0)
    };
    if a.iter().any(|&q| inside(&b, q)) || b.iter().any(|&q| inside(&a, q)) {
        return true;
    }
    (0..3).any(|x| {
        (0..3).any(|y| {
            let (p1, p2, q1, q2) = (a[x], a[(x + 1) % 3], b[y], b[(y + 1) % 3]);
            side(p1, p2, q1) * side(p1, p2, q2) < 0.0 && side(q1, q2, p1) * side(q1, q2, p2) < 0.0
        })
    })
}

/// Whether two triangles cut through each other, decided as Blender's `isect_tri_tri_v3` decides it: plane sides in double
/// rounded to float, coplanar pairs never, and an overlap of the two crossing ranges along the planes' common line that
/// must be more than a touch. Mesh health counts then match the host's checker on the same file.
pub fn tri_tri_cuts(a: [Vec3; 3], b: [Vec3; 3]) -> bool {
    let plane = |t: [Vec3; 3]| {
        let n = (t[0].as_dvec3() - t[1].as_dvec3()).cross(t[2].as_dvec3() - t[1].as_dvec3());
        (n, -n.dot(t[1].as_dvec3()))
    };
    let sides =
        |(n, d): (glam::DVec3, f64), t: [Vec3; 3]| t.map(|p| (n.dot(p.as_dvec3()) + d) as f32);
    let one_side = |s: [f32; 3]| {
        s.iter().all(|&x| x != 0.0) && (s[0] < 0.0) == (s[1] < 0.0) && (s[0] < 0.0) == (s[2] < 0.0)
    };
    let (pa, pb) = (plane(a), plane(b));
    let sb = sides(pa, b);
    if sb.iter().all(|&x| x == 0.0) || one_side(sb) {
        return false;
    }
    let sa = sides(pb, a);
    if one_side(sa) {
        return false;
    }
    let dir = pa.0.cross(pb.0);
    let range = |t: [Vec3; 3], s: [f32; 3]| {
        let same = |i: usize, j: usize| s[i] != 0.0 && s[j] != 0.0 && (s[i] < 0.0) == (s[j] < 0.0);
        // the vertex alone on its side of the other plane goes in the middle
        let o = if same(0, 1) {
            [1, 2, 0]
        } else if same(1, 2) {
            [2, 0, 1]
        } else {
            [0, 1, 2]
        };
        let dot = |i: usize| dir.dot(t[o[i]].as_dvec3());
        let mid = s[o[1]];
        if mid == 0.0 {
            let x = dot(1) as f32;
            return (x, x);
        }
        let (f0, f1) = (mid / (mid - s[o[0]]), mid / (mid - s[o[2]]));
        let (o0, o1) = (
            f64::from(f0) * (dot(0) - dot(1)),
            f64::from(f1) * (dot(2) - dot(1)),
        );
        let (o0, o1) = (o0.min(o1), o0.max(o1));
        ((dot(1) + o0) as f32, (dot(1) + o1) as f32)
    };
    let (ra, rb) = (range(a, sa), range(b, sb));
    ra.1 > rb.0 && ra.0 < rb.1
}

/// `f(0..n)` on up to 8 threads, results in index order.
pub fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let th = std::thread::available_parallelism()
        .map_or(1, |x| x.get())
        .min(8);
    if th <= 1 || n < 64 {
        return (0..n).map(f).collect();
    }
    let chunk = n.div_ceil(th);
    let f = &f;
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..th)
            .map(|k| {
                s.spawn(move || {
                    (k * chunk..((k + 1) * chunk).min(n))
                        .map(f)
                        .collect::<Vec<T>>()
                })
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| h.join().expect("worker thread panicked"))
            .collect()
    })
}

/// numpy's `default_rng(seed)` (SeedSequence + PCG64, XSL-RR), so a check that sampled with numpy draws the same points.
pub struct Rng {
    state: u128,
    inc: u128,
}

impl Rng {
    pub fn numpy(seed: u32) -> Rng {
        const XSHIFT: u32 = 16;
        let hashmix = |v: u32, c: &mut u32| -> u32 {
            let mut v = v ^ *c;
            *c = c.wrapping_mul(0x931e_8875);
            v = v.wrapping_mul(*c);
            v ^ (v >> XSHIFT)
        };
        let mix = |x: u32, y: u32| -> u32 {
            let r = 0xca01_f9ddu32
                .wrapping_mul(x)
                .wrapping_sub(0x4973_f715u32.wrapping_mul(y));
            r ^ (r >> XSHIFT)
        };
        let mut c = 0x43b0_d7e5u32;
        let mut pool = [0u32; 4];
        for (i, p) in pool.iter_mut().enumerate() {
            *p = hashmix(if i == 0 { seed } else { 0 }, &mut c);
        }
        for src in 0..4 {
            for dst in 0..4 {
                if src != dst {
                    let h = hashmix(pool[src], &mut c);
                    pool[dst] = mix(pool[dst], h);
                }
            }
        }
        let mut c = 0x8b51_f9ddu32;
        let words: Vec<u32> = (0..8)
            .map(|i| {
                let mut v = pool[i % 4] ^ c;
                c = c.wrapping_mul(0x58f3_8ded);
                v = v.wrapping_mul(c);
                v ^ (v >> XSHIFT)
            })
            .collect();
        let q = |k: usize| u64::from(words[2 * k]) | (u64::from(words[2 * k + 1]) << 32);
        let initstate = (u128::from(q(0)) << 64) | u128::from(q(1));
        let initseq = (u128::from(q(2)) << 64) | u128::from(q(3));
        let mut r = Rng {
            state: 0,
            inc: (initseq << 1) | 1,
        };
        r.step();
        r.state = r.state.wrapping_add(initstate);
        r.step();
        r
    }

    fn step(&mut self) {
        const MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.inc);
    }

    pub fn next_f64(&mut self) -> f64 {
        self.step();
        let x = ((self.state >> 64) as u64) ^ (self.state as u64);
        (x.rotate_right((self.state >> 122) as u32) >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube() -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let v: Vec<Vec3> = (0..8)
            .map(|i| Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32))
            .collect();
        let q = [
            [0, 1, 3, 2],
            [4, 6, 7, 5],
            [0, 4, 5, 1],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 5, 7, 3],
        ];
        let t = q
            .iter()
            .flat_map(|f| [[f[0], f[1], f[2]], [f[0], f[2], f[3]]])
            .collect();
        (v, t)
    }

    #[test]
    fn numpy_stream() {
        // numpy.random.default_rng(1).random(2)
        let mut r = Rng::numpy(1);
        assert!((r.next_f64() - 0.5118216247002567).abs() < 1e-15);
        assert!((r.next_f64() - 0.9504636963259353).abs() < 1e-15);
    }

    #[test]
    fn nearest_ray_and_cuts() {
        let (v, t) = cube();
        let b = Bvh::new(&v, &t);
        let n = b.nearest(Vec3::new(0.5, 0.5, 2.0), 5.0).unwrap();
        assert!((n.dist - 1.0).abs() < 1e-6);
        assert!(b.nearest(Vec3::new(0.5, 0.5, 2.0), 0.5).is_none());
        // from the centre every ray crosses once
        let (d, _) = b
            .ray(Vec3::splat(0.5), Vec3::new(1.0, 0.13, 0.07), 3.0)
            .unwrap();
        assert!((d - 0.5).abs() < 0.1);
        assert!(b.ray(Vec3::new(3.0, 3.0, 3.0), Vec3::X, 9.0).is_none());
        assert_eq!(b.self_cuts(), 0);
        // a second cube shifted half way in: its faces cut the first cube's
        let mut v2 = v.clone();
        let mut t2 = t.clone();
        v2.extend(v.iter().map(|p| *p + Vec3::splat(0.5)));
        t2.extend(t.iter().map(|f| f.map(|i| i + 8)));
        assert!(Bvh::new(&v2, &t2).self_cuts() > 0);
    }

    #[test]
    fn tri_tri_cuts_counts_crossings_only() {
        let flat = [Vec3::ZERO, Vec3::X * 2.0, Vec3::Y * 2.0];
        let up = |x: f32, z0: f32| {
            [
                Vec3::new(x, 0.5, z0),
                Vec3::new(x, 0.5, z0 + 1.0),
                Vec3::new(x, -1.0, z0),
            ]
        };
        assert!(tri_tri_cuts(flat, up(0.5, -0.5))); // stands through the flat one
        assert!(tri_tri_cuts(up(0.5, -0.5), flat));
        assert!(!tri_tri_cuts(flat, up(0.5, 0.2))); // above it
        assert!(tri_tri_cuts(flat, up(0.5, 0.0))); // an edge lying across it counts, as in the host
        assert!(!tri_tri_cuts(flat, up(5.0, -0.5))); // through the plane, beside the triangle
        let shifted = flat.map(|p| p + Vec3::new(0.3, 0.3, 0.0));
        assert!(!tri_tri_cuts(flat, shifted)); // coplanar overlap never counts
    }
}
