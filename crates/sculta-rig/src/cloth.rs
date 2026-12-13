//! Polygon-mesh operations for cloth shells: cut a level-set mesh along a value, drop crumbs, thin the open edges, collapse
//! to a triangle budget (meshoptimizer, borders locked), fold the open edges under the skin, and the rim tubes that lie
//! along cut edges. Every function keeps the vertex order a half-edge mesh editor gives (originals first, new vertices
//! appended) so a build is reproducible; nothing here knows a particular garment.
use crate::mesh::{face_normal, triangulate, triangulate_short, vertex_normals};
use glam::DVec3;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

/// A polygon mesh (quads, triangles, n-gons) in whatever units the caller works in.
#[derive(Clone, Default)]
pub struct Poly {
    pub v: Vec<DVec3>,
    pub f: Vec<Vec<usize>>,
}

type Edge = (usize, usize);

fn key(a: usize, b: usize) -> Edge {
    (a.min(b), a.max(b))
}

impl Poly {
    pub fn from_quads(v: Vec<DVec3>, q: &[[u32; 4]]) -> Poly {
        Poly {
            v,
            f: q.iter()
                .map(|q| q.iter().map(|&i| i as usize).collect())
                .collect(),
        }
    }

    /// Triangles when every polygon is fanned.
    pub fn tris(&self) -> usize {
        self.f.iter().map(|f| f.len() - 2).sum()
    }

    /// Unique edges in the order a mesh built from faces alone numbers them: split over 8 buckets by the lower vertex index,
    /// each bucket in order of first appearance (face by face, corners as (previous, this)). Stored as first seen.
    fn edges(&self) -> Vec<Edge> {
        let mut seen = HashSet::new();
        let mut buckets: Vec<Vec<Edge>> = vec![vec![]; 8];
        for f in &self.f {
            for i in 0..f.len() {
                let (a, b) = (f[(i + f.len() - 1) % f.len()], f[i]);
                if seen.insert(key(a, b)) {
                    buckets[a.min(b) % 8].push((a, b));
                }
            }
        }
        buckets.concat()
    }

    /// Keep the vertices `keep` marks, in order, and the faces that use only those.
    fn retain_verts(&mut self, keep: &[bool]) {
        let mut map = vec![usize::MAX; self.v.len()];
        let mut n = 0;
        for (i, &k) in keep.iter().enumerate() {
            if k {
                map[i] = n;
                n += 1;
            }
        }
        self.f.retain(|f| f.iter().all(|&i| keep[i]));
        for f in &mut self.f {
            for i in f.iter_mut() {
                *i = map[*i];
            }
        }
        self.v = self
            .v
            .iter()
            .zip(keep)
            .filter(|(_, &k)| k)
            .map(|(v, _)| *v)
            .collect();
    }

    fn drop_unused(&mut self) {
        let mut used = vec![false; self.v.len()];
        for f in &self.f {
            for &i in f {
                used[i] = true;
            }
        }
        self.retain_verts(&used);
    }

    /// The faces where `level > 0`, cut along `level = 0` so the edge is smooth: every edge that crosses is split where the
    /// value is zero, a face with two new vertices is split between them, faces whose corner values sum to <= 0 go.
    pub fn clip(&self, level: &[f64]) -> Poly {
        let n = self.v.len();
        let (mut v, mut lv) = (self.v.clone(), level.to_vec());
        let mut split: HashMap<Edge, usize> = HashMap::new();
        for (a, b) in self.edges() {
            if level[a] * level[b] < 0.0 {
                let f = level[a] / (level[a] - level[b]);
                split.insert(key(a, b), v.len());
                v.push(self.v[a].lerp(self.v[b], f));
                lv.push(0.0);
            }
        }
        let mut faces: Vec<Vec<usize>> = self
            .f
            .iter()
            .map(|f| {
                let mut g = vec![];
                for i in 0..f.len() {
                    let (a, b) = (f[i], f[(i + 1) % f.len()]);
                    g.push(a);
                    if let Some(&m) = split.get(&key(a, b)) {
                        g.push(m);
                    }
                }
                g
            })
            .collect();
        let mut edges: HashSet<Edge> = faces
            .iter()
            .flat_map(|f| (0..f.len()).map(move |i| key(f[i], f[(i + 1) % f.len()])))
            .collect();
        let count = faces.len();
        for fi in 0..count {
            let cut: Vec<usize> = (0..faces[fi].len())
                .filter(|&k| faces[fi][k] >= n)
                .collect();
            if cut.len() != 2 || edges.contains(&key(faces[fi][cut[0]], faces[fi][cut[1]])) {
                continue;
            }
            let f = faces[fi].clone();
            let (i, j) = (cut[0], cut[1]);
            let one: Vec<usize> = f[i..=j].to_vec();
            let two: Vec<usize> = f[j..].iter().chain(&f[..=i]).copied().collect();
            edges.insert(key(f[i], f[j]));
            faces[fi] = one;
            faces.push(two);
        }
        faces.retain(|f| f.iter().map(|&i| lv[i]).sum::<f64>() > 0.0);
        let mut out = Poly { v, f: faces };
        out.drop_unused();
        out
    }

    /// Delete the vertex islands holding fewer than `share` of all vertices.
    pub fn drop_islands(&mut self, share: f64) {
        let n = self.v.len();
        if n == 0 {
            return;
        }
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        for f in &self.f {
            for i in 0..f.len() {
                let (ra, rb) = (
                    find(&mut parent, f[i]),
                    find(&mut parent, f[(i + 1) % f.len()]),
                );
                if ra != rb {
                    parent[ra] = rb;
                }
            }
        }
        let roots: Vec<usize> = (0..n).map(|i| find(&mut parent, i)).collect();
        let mut size = vec![0usize; n];
        for &r in &roots {
            size[r] += 1;
        }
        let keep: Vec<bool> = roots
            .iter()
            .map(|&r| size[r] as f64 >= share * n as f64)
            .collect();
        if keep.iter().any(|k| !k) {
            self.retain_verts(&keep);
        }
    }

    /// Ordered vertex loops along the open edges (loops of more than 8 vertices), found the way a dictionary walk does:
    /// start at the lower index of the first open edge in face order, follow the first unseen neighbour.
    pub fn boundary_loops(&self) -> Vec<Vec<usize>> {
        let mut order: Vec<Edge> = vec![];
        let mut count: HashMap<Edge, usize> = HashMap::new();
        for f in &self.f {
            for i in 0..f.len() {
                let k = key(f[i], f[(i + 1) % f.len()]);
                let c = count.entry(k).or_insert(0);
                if *c == 0 {
                    order.push(k);
                }
                *c += 1;
            }
        }
        let mut nbr: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut firsts: Vec<usize> = vec![];
        for k in order.iter().filter(|k| count[k] == 1) {
            for (x, y) in [(k.0, k.1), (k.1, k.0)] {
                if !nbr.contains_key(&x) {
                    firsts.push(x);
                }
                nbr.entry(x).or_default().push(y);
            }
        }
        let (mut loops, mut seen) = (vec![], HashSet::new());
        for &start in &firsts {
            if seen.contains(&start) {
                continue;
            }
            let (mut lp, mut prev, mut cur) = (vec![start], usize::MAX, start);
            seen.insert(start);
            while let Some(&next) = nbr[&cur].iter().find(|&&n| n != prev && !seen.contains(&n)) {
                prev = cur;
                cur = next;
                lp.push(cur);
                seen.insert(cur);
            }
            if lp.len() > 8 {
                loops.push(lp);
            }
        }
        loops
    }

    /// Open edges thinned to about `spacing`: every loop keeps a vertex each `spacing` along it, the others are dissolved
    /// into the faces beside them (faces left with more than four corners are triangulated).
    pub fn thin_edges(&mut self, spacing: f64) {
        let mut drop: Vec<usize> = vec![];
        for lp in self.boundary_loops() {
            let co: Vec<DVec3> = lp.iter().map(|&i| self.v[i]).collect();
            let n = co.len();
            let step: Vec<f64> = (0..n).map(|k| co[k].distance(co[(k + 1) % n])).collect();
            let mut travelled = 0.0;
            for k in 1..n {
                travelled += step[k - 1];
                if travelled < spacing && co[k].distance(co[(k + 1) % n]) < spacing {
                    drop.push(lp[k]);
                } else {
                    travelled = 0.0;
                }
            }
        }
        let mut links = vec![0usize; self.v.len()];
        for f in &self.f {
            for &i in f {
                links[i] += 1;
            }
        }
        drop.retain(|&i| links[i] <= 3);
        if drop.is_empty() {
            return;
        }
        for &d in &drop {
            self.dissolve(d);
        }
        let mut out = vec![];
        for f in std::mem::take(&mut self.f) {
            if f.len() > 4 {
                out.extend(self.ear_clip(&f).into_iter().map(|t| t.to_vec()));
            } else {
                out.push(f);
            }
        }
        self.f = out;
        self.drop_unused();
    }

    /// Remove a boundary vertex by joining the faces around it into one (a closed fan or a vertex off the open edge stays).
    fn dissolve(&mut self, v: usize) {
        let around: Vec<usize> = (0..self.f.len())
            .filter(|&k| self.f[k].contains(&v))
            .collect();
        if around.is_empty() {
            return;
        }
        // each face as [v, a1 .. am]
        let rot: Vec<Vec<usize>> = around
            .iter()
            .map(|&k| {
                let f = &self.f[k];
                let p = f.iter().position(|&x| x == v).unwrap_or(0);
                f[p..].iter().chain(&f[..p]).copied().collect()
            })
            .collect();
        let last = |f: &Vec<usize>| *f.last().unwrap_or(&usize::MAX);
        let Some(first) = (0..rot.len()).find(|&i| !rot.iter().any(|g| last(g) == rot[i][1]))
        else {
            return; // a closed fan
        };
        let (mut chain, mut used) = (vec![first], vec![false; rot.len()]);
        used[first] = true;
        while let Some(next) = (0..rot.len())
            .find(|&i| !used[i] && rot[i][1] == last(&rot[*chain.last().unwrap_or(&0)]))
        {
            used[next] = true;
            chain.push(next);
        }
        if chain.len() != rot.len() {
            return;
        }
        let mut merged: Vec<usize> = rot[chain[0]][1..].to_vec();
        for &c in &chain[1..] {
            merged.extend_from_slice(&rot[c][2..]);
        }
        let mut gone: Vec<usize> = around;
        gone.sort_unstable();
        let at = gone[0];
        self.f[at] = merged;
        for &g in gone[1..].iter().rev() {
            self.f.remove(g);
        }
    }

    /// Triangles of a planar-ish polygon by ear clipping, always cutting the ear with the shortest chord.
    fn ear_clip(&self, f: &[usize]) -> Vec<[usize; 3]> {
        let mut ring = f.to_vec();
        let mut out = vec![];
        let n: DVec3 = (0..f.len())
            .map(|i| {
                let (a, b) = (self.v[f[i]], self.v[f[(i + 1) % f.len()]]);
                DVec3::new(
                    (a.y - b.y) * (a.z + b.z),
                    (a.z - b.z) * (a.x + b.x),
                    (a.x - b.x) * (a.y + b.y),
                )
            })
            .sum();
        while ring.len() > 3 {
            let m = ring.len();
            let mut best: Option<(f64, usize)> = None;
            for i in 0..m {
                let (a, b, c) = (ring[(i + m - 1) % m], ring[i], ring[(i + 1) % m]);
                let (pa, pb, pc) = (self.v[a], self.v[b], self.v[c]);
                if (pb - pa).cross(pc - pb).dot(n) <= 0.0 {
                    continue; // reflex
                }
                let inside = ring.iter().any(|&o| {
                    o != a && o != b && o != c && {
                        let q = self.v[o];
                        let s = |p: DVec3, r: DVec3| (r - p).cross(q - p).dot(n);
                        s(pa, pb) > 0.0 && s(pb, pc) > 0.0 && s(pc, pa) > 0.0
                    }
                });
                if inside {
                    continue;
                }
                let chord = pa.distance(pc);
                if best.is_none_or(|(d, _)| chord < d) {
                    best = Some((chord, i));
                }
            }
            let i = best.map_or(0, |(_, i)| i);
            out.push([ring[(i + m - 1) % m], ring[i], ring[(i + 1) % m]]);
            ring.remove(i);
        }
        out.push([ring[0], ring[1], ring[2]]);
        out
    }

    /// Collapse to about `budget` triangles (meshoptimizer, the open edges locked in place). Returns the triangle count.
    pub fn decimate_to(&mut self, budget: usize) -> usize {
        if self.tris() <= budget {
            return self.tris();
        }
        let tris: Vec<[usize; 3]> = self
            .f
            .iter()
            .flat_map(|f| triangulate_short(&self.v, f))
            .collect();
        let idx: Vec<u32> = tris.iter().flatten().map(|&i| i as u32).collect();
        let pos: Vec<[f32; 3]> = self
            .v
            .iter()
            .map(|p| [p.x as f32, p.y as f32, p.z as f32])
            .collect();
        let out = meshopt::simplify_decoder(
            &idx,
            &pos,
            budget * 3,
            1.0,
            meshopt::SimplifyOptions::LockBorder | meshopt::SimplifyOptions::ErrorAbsolute,
            None,
        );
        self.f = out
            .chunks(3)
            .map(|t| t.iter().map(|&i| i as usize).collect())
            .collect();
        self.drop_unused();
        self.tris()
    }

    /// `decimate_to` with more vertices held in place: every vertex `lock` marks stays where it is (the open edges always do).
    pub fn decimate_locked(&mut self, budget: usize, lock: &[bool]) -> usize {
        if self.tris() <= budget {
            return self.tris();
        }
        let idx: Vec<u32> = self
            .f
            .iter()
            .flat_map(|f| triangulate_short(&self.v, f))
            .flatten()
            .map(|i| i as u32)
            .collect();
        let pos: Vec<[f32; 3]> = self
            .v
            .iter()
            .map(|p| [p.x as f32, p.y as f32, p.z as f32])
            .collect();
        let out = meshopt::simplify_with_locks_decoder(
            &idx,
            &pos,
            lock,
            budget * 3,
            1.0,
            meshopt::SimplifyOptions::LockBorder | meshopt::SimplifyOptions::ErrorAbsolute,
            None,
        );
        self.f = out
            .chunks(3)
            .map(|t| t.iter().map(|&i| i as usize).collect())
            .collect();
        self.drop_unused();
        self.tris()
    }

    /// Split every inner edge longer than `longest` at its middle (up to 8 rounds), the new points set back onto `dense` (the
    /// mesh before it was collapsed): the collapse leaves long slivers on flat parts that crease once the skin bends them.
    /// Open edges stay; every face is left a triangle.
    pub fn even_out(&mut self, dense: &Soup, longest: f64) {
        let mut tris: Vec<[usize; 3]> = self
            .f
            .iter()
            .flat_map(|f| triangulate_short(&self.v, f))
            .collect();
        for _ in 0..8 {
            let mut count: HashMap<Edge, usize> = HashMap::new();
            for t in &tris {
                for k in 0..3 {
                    *count.entry(key(t[k], t[(k + 1) % 3])).or_insert(0) += 1;
                }
            }
            let mut long: Vec<Edge> = count
                .iter()
                .filter(|(e, &c)| c != 1 && self.v[e.0].distance(self.v[e.1]) > longest)
                .map(|(e, _)| *e)
                .collect();
            if long.is_empty() {
                break;
            }
            long.sort_unstable();
            let first = self.v.len();
            let mid: HashMap<Edge, usize> = long
                .iter()
                .enumerate()
                .map(|(i, e)| (*e, first + i))
                .collect();
            for e in &long {
                self.v.push((self.v[e.0] + self.v[e.1]) * 0.5);
            }
            let mut next = Vec::with_capacity(tris.len() * 2);
            for t in &tris {
                let m = |k: usize| mid.get(&key(t[k], t[(k + 1) % 3])).copied();
                let cut: Vec<usize> = (0..3).filter(|&k| m(k).is_some()).collect();
                match cut.len() {
                    0 => next.push(*t),
                    1 => {
                        // rotate so the cut edge is a-b
                        let k = cut[0];
                        let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                        let x = m(k).expect("k is a cut edge");
                        next.push([a, x, c]);
                        next.push([x, b, c]);
                    }
                    2 => {
                        // rotate so the cut edges are a-b and b-c
                        let k = if cut == [0, 1] {
                            0
                        } else if cut == [1, 2] {
                            1
                        } else {
                            2
                        };
                        let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                        let (x, y) = (m(k).expect("cut"), m((k + 1) % 3).expect("cut"));
                        next.push([x, b, y]);
                        if self.v[a].distance(self.v[y]) <= self.v[x].distance(self.v[c]) {
                            next.push([a, x, y]);
                            next.push([a, y, c]);
                        } else {
                            next.push([a, x, c]);
                            next.push([x, y, c]);
                        }
                    }
                    _ => {
                        let (a, b, c) = (t[0], t[1], t[2]);
                        let (x, y, z) =
                            (m(0).expect("cut"), m(1).expect("cut"), m(2).expect("cut"));
                        next.push([a, x, z]);
                        next.push([x, b, y]);
                        next.push([z, y, c]);
                        next.push([x, y, z]);
                    }
                }
            }
            tris = next;
            for i in first..self.v.len() {
                self.v[i] = dense.nearest(self.v[i]);
            }
        }
        self.f = tris.iter().map(|t| t.to_vec()).collect();
    }

    /// Fold the open edges in along the vertex normals by `depth(points)`: a strip of quads from the cloth's edge down under
    /// the skin. Returns the hard edges (the old open edges) and the number of cloth faces before the fold.
    pub fn fold_hem(&mut self, depth: &dyn Fn(&[DVec3]) -> Vec<f64>) -> (Vec<Edge>, usize) {
        let shell = self.f.len();
        let mut count: HashMap<Edge, usize> = HashMap::new();
        for f in &self.f {
            for i in 0..f.len() {
                *count.entry(key(f[i], f[(i + 1) % f.len()])).or_insert(0) += 1;
            }
        }
        let mut open: Vec<Edge> = vec![]; // directed as the owning face runs them
        for f in &self.f {
            for i in 0..f.len() {
                let (a, b) = (f[i], f[(i + 1) % f.len()]);
                if count[&key(a, b)] == 1 {
                    open.push((a, b));
                }
            }
        }
        if open.is_empty() {
            return (vec![], shell);
        }
        let normals = vertex_normals(&self.v, &self.f);
        let mut rim: Vec<usize> = vec![];
        let mut dup: HashMap<usize, usize> = HashMap::new();
        for &(a, b) in &open {
            for x in [a, b] {
                if dup.insert(x, usize::MAX).is_none() {
                    rim.push(x);
                }
            }
        }
        let deep = depth(&rim.iter().map(|&i| self.v[i]).collect::<Vec<_>>());
        for (&x, d) in rim.iter().zip(&deep) {
            dup.insert(x, self.v.len());
            self.v.push(self.v[x] - normals[x] * *d);
        }
        for &(a, b) in &open {
            self.f.push(vec![b, a, dup[&a], dup[&b]]);
        }
        (open.iter().map(|&(a, b)| key(a, b)).collect(), shell)
    }
}

/// A closed loop smoothed (`smooth` passes of a 1-2-1 filter) and resampled to even spacing.
pub fn resample_loop(points: &[DVec3], spacing: f64, smooth: usize) -> Vec<DVec3> {
    let n = points.len();
    let mut p = points.to_vec();
    for _ in 0..smooth {
        p = (0..n)
            .map(|i| 0.5 * p[i] + 0.25 * (p[(i + n - 1) % n] + p[(i + 1) % n]))
            .collect();
    }
    let mut s = vec![0.0];
    for i in 0..n {
        s.push(s[i] + p[(i + 1) % n].distance(p[i]));
    }
    let total = s[n];
    let want = (total / spacing).round_ties_even();
    // a negative spacing would cast to 0 points and silently give the minimum
    if !(spacing > 0.0 && want <= crate::fit::MAX_COUNT) {
        crate::bad_input(format!(
            "loop spacing {spacing} gives {want} points on a loop {total} long (a rib, rim or roll spacing is too small or not positive)"
        ));
    }
    let m = (want as usize).max(12);
    let mut out = Vec::with_capacity(m);
    let mut j = 0;
    for k in 0..m {
        let t = total * k as f64 / m as f64;
        while j + 1 < n && s[j + 1] <= t {
            j += 1;
        }
        let (a, b) = (p[j], p[(j + 1) % n]);
        let u = (t - s[j]) / (s[j + 1] - s[j]);
        out.push(a + (b - a) * u);
    }
    out
}

/// Index runs where a closed loop's mask holds: (indices, closed).
pub fn runs(mask: &[bool], least: usize) -> Vec<(Vec<usize>, bool)> {
    let n = mask.len();
    if mask.iter().all(|&m| m) {
        return vec![((0..n).collect(), true)];
    }
    let Some(start) = mask.iter().position(|&m| !m) else {
        return vec![];
    };
    let (mut out, mut cur) = (vec![], vec![]);
    for k in 0..n {
        let i = (start + k) % n;
        if mask[i] {
            cur.push(i);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out.into_iter()
        .filter(|r| r.len() >= least)
        .map(|r| (r, false))
        .collect()
}

/// Stops a tube of `n_pts` rings of `sides` vertices before it is built: too few of either is flat or divides by zero, too
/// many is a typo.
fn tube_size(n_pts: usize, sides: usize) {
    if n_pts < 2 || sides < 3 {
        crate::bad_input(format!(
            "a tube needs 2 points and 3 sides at least, has {n_pts} x {sides}"
        ));
    }
    if let Err(e) = crate::fit::size(n_pts as f64 * sides as f64, "tube points x sides") {
        crate::bad_input(e)
    }
}

/// A round rib along a loop (or an open run, with rounded ends) lying on the cloth: its centre `radius * (1 - sink)` out
/// along the surface normal, its section a circle squashed to `flatten` across the surface.
pub fn rim_tube(
    points: &[DVec3],
    normals: &[DVec3],
    radius: f64,
    sides: usize,
    flatten: f64,
    sink: f64,
    closed: bool,
) -> (Vec<DVec3>, Vec<Vec<usize>>) {
    let n_pts = points.len();
    tube_size(n_pts, sides);
    let mut verts = vec![];
    for i in 0..n_pts {
        let t = if closed {
            points[(i + 1) % n_pts] - points[(i + n_pts - 1) % n_pts]
        } else {
            points[(i + 1).min(n_pts - 1)] - points[i.saturating_sub(1)]
        };
        let t = t / t.length();
        let n = normals[i] - t * normals[i].dot(t);
        let n = n / n.length();
        let b = t.cross(n);
        let c = points[i] + n * radius * (1.0 - sink) * flatten;
        for k in 0..sides {
            let a = 2.0 * PI * k as f64 / sides as f64;
            verts.push(c + n * radius * flatten * a.cos() + b * radius * a.sin());
        }
    }
    let rings = if closed { n_pts } else { n_pts - 1 };
    let mut faces = vec![];
    for i in 0..rings {
        for k in 0..sides {
            let j = (i + 1) % n_pts;
            faces.push(vec![
                i * sides + k,
                i * sides + (k + 1) % sides,
                j * sides + (k + 1) % sides,
                j * sides + k,
            ]);
        }
    }
    if !closed {
        for (end, nxt) in [(0, 1), (n_pts - 1, n_pts - 2)] {
            let centre = verts[end * sides..(end + 1) * sides].iter().sum::<DVec3>() / sides as f64;
            let pole = verts.len();
            let away = points[end] - points[nxt];
            verts.push(centre + away / away.length() * radius * 0.7);
            for k in 0..sides {
                faces.push(vec![end * sides + k, end * sides + (k + 1) % sides, pole]);
            }
        }
    }
    (verts, faces)
}

/// Smooth normals with hard edges: the corners of a vertex form fans joined across every soft edge that exactly two faces
/// share; a fan's normal is its face normals weighted by each corner's angle. Returns, per face and corner, the fan's
/// index, and each fan's unit normal.
pub fn corner_normals(
    verts: &[DVec3],
    faces: &[Vec<usize>],
    sharp: &[(usize, usize)],
) -> (Vec<Vec<usize>>, Vec<DVec3>) {
    let hard: HashSet<Edge> = sharp.iter().map(|&(a, b)| key(a, b)).collect();
    let mut at: Vec<usize> = Vec::with_capacity(faces.len() + 1);
    at.push(0);
    for f in faces {
        at.push(at[at.len() - 1] + f.len());
    }
    let mut owners: HashMap<Edge, Vec<usize>> = HashMap::new();
    for (fi, f) in faces.iter().enumerate() {
        for i in 0..f.len() {
            owners
                .entry(key(f[i], f[(i + 1) % f.len()]))
                .or_default()
                .push(fi);
        }
    }
    let mut parent: Vec<usize> = (0..at[faces.len()]).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for (fi, f) in faces.iter().enumerate() {
        for k in 0..f.len() {
            let v = f[k];
            for u in [f[(k + 1) % f.len()], f[(k + f.len() - 1) % f.len()]] {
                let e = key(v, u);
                let o = &owners[&e];
                if o.len() != 2 || hard.contains(&e) {
                    continue;
                }
                let g = if o[0] == fi { o[1] } else { o[0] };
                if let Some(m) = faces[g].iter().position(|&x| x == v) {
                    let (ra, rb) = (find(&mut parent, at[fi] + k), find(&mut parent, at[g] + m));
                    if ra != rb {
                        parent[ra] = rb;
                    }
                }
            }
        }
    }
    let mut fan_of: HashMap<usize, usize> = HashMap::new();
    let mut normals: Vec<DVec3> = vec![];
    let mut out: Vec<Vec<usize>> = vec![];
    for (fi, f) in faces.iter().enumerate() {
        let fnorm = face_normal(verts, f);
        let m = f.len();
        let mut row = vec![];
        for k in 0..m {
            let root = find(&mut parent, at[fi] + k);
            let id = *fan_of.entry(root).or_insert_with(|| {
                normals.push(DVec3::ZERO);
                normals.len() - 1
            });
            let c = verts[f[k]];
            let e1 = (verts[f[(k + m - 1) % m]] - c).normalize_or_zero();
            let e2 = (verts[f[(k + 1) % m]] - c).normalize_or_zero();
            normals[id] += fnorm * e1.dot(e2).clamp(-1.0, 1.0).acos();
            row.push(id);
        }
        out.push(row);
    }
    (
        out,
        normals.into_iter().map(DVec3::normalize_or_zero).collect(),
    )
}

/// A rolled band along a closed loop lying on a surface: a superellipse section `along` half-wide across the loop and `out`
/// half-thick along the normal (`power` 2 is an ellipse, more is boxier), its centre `centre` out along the normal.
pub fn roll_tube(
    points: &[DVec3],
    normals: &[DVec3],
    along: f64,
    out: f64,
    centre: f64,
    sides: usize,
    power: f64,
) -> (Vec<DVec3>, Vec<Vec<usize>>) {
    let n_pts = points.len();
    tube_size(n_pts, sides);
    let mut verts = vec![];
    let e = 2.0 / power;
    for i in 0..n_pts {
        let t = points[(i + 1) % n_pts] - points[(i + n_pts - 1) % n_pts];
        let t = t / t.length();
        let n = normals[i] - t * normals[i].dot(t);
        let n = n / n.length();
        let b = t.cross(n);
        let c = points[i] + n * centre;
        for k in 0..sides {
            let a = 2.0 * PI * k as f64 / sides as f64;
            let (ca, sa) = (a.cos(), a.sin());
            verts.push(
                c + n * out * ca.signum() * ca.abs().powf(e)
                    + b * along * sa.signum() * sa.abs().powf(e),
            );
        }
    }
    let mut faces = vec![];
    for i in 0..n_pts {
        for k in 0..sides {
            let j = (i + 1) % n_pts;
            faces.push(vec![
                i * sides + k,
                i * sides + (k + 1) % sides,
                j * sides + (k + 1) % sides,
                j * sides + k,
            ]);
        }
    }
    (verts, faces)
}

/// A mesh's triangles for ray casts and nearest-point queries (single precision, as the host's BVH tree).
pub struct Soup(crate::geom::Bvh);

impl Soup {
    pub fn new(m: &Poly) -> Soup {
        let v: Vec<glam::Vec3> = m.v.iter().map(|p| p.as_vec3()).collect();
        let t: Vec<[u32; 3]> =
            m.f.iter()
                .flat_map(|f| triangulate(&m.v, f))
                .map(|t| [t[0] as u32, t[1] as u32, t[2] as u32])
                .collect();
        Soup(crate::geom::Bvh::new(&v, &t))
    }

    /// The nearest hit of the ray within `max` along it.
    pub fn ray(&self, o: DVec3, d: DVec3, max: f64) -> Option<DVec3> {
        let (o, d) = (o.as_vec3(), d.as_vec3());
        self.0
            .ray(o, d, max as f32)
            .map(|(t, _)| (o + d * t).as_dvec3())
    }

    /// The closest point of the surface to `q`.
    pub fn nearest(&self, q: DVec3) -> DVec3 {
        self.0
            .nearest(q.as_vec3(), f32::INFINITY)
            .map_or(q, |h| h.point.as_dvec3())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(n: usize) -> Poly {
        let mut v = vec![];
        for j in 0..=n {
            for i in 0..=n {
                v.push(DVec3::new(i as f64, j as f64, 0.0));
            }
        }
        let mut f = vec![];
        for j in 0..n {
            for i in 0..n {
                let a = j * (n + 1) + i;
                f.push(vec![a, a + 1, a + n + 2, a + n + 1]);
            }
        }
        Poly { v, f }
    }

    #[test]
    fn clip_cuts_a_grid_along_a_line() {
        let g = grid(4);
        let level: Vec<f64> = g.v.iter().map(|p| 2.5 - p.x).collect();
        let c = g.clip(&level);
        assert!(c.v.iter().all(|p| p.x <= 2.5 + 1e-12));
        assert!((c.v.iter().map(|p| p.x).fold(0.0, f64::max) - 2.5).abs() < 1e-12);
        // 2 full columns of 4 quads + 4 half quads
        let area: f64 =
            c.f.iter()
                .map(|f| {
                    (1..f.len() - 1)
                        .map(|k| {
                            (c.v[f[k]] - c.v[f[0]])
                                .cross(c.v[f[k + 1]] - c.v[f[0]])
                                .length()
                                / 2.0
                        })
                        .sum::<f64>()
                })
                .sum();
        assert!((area - 10.0).abs() < 1e-9, "{area}");
    }

    #[test]
    fn loops_thin_and_fold() {
        let mut g = grid(12);
        let loops = g.boundary_loops();
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].len(), 48);
        g.thin_edges(2.5);
        assert!(g.boundary_loops()[0].len() < 48);
        let (sharp, shell) = g.fold_hem(&|p| vec![0.1; p.len()]);
        assert!(!sharp.is_empty());
        assert!(g.f.len() > shell);
    }

    #[test]
    fn decimate_keeps_the_border() {
        let mut g = grid(24);
        let before = g.boundary_loops()[0].len();
        let t = g.decimate_to(300);
        assert!((200..=330).contains(&t), "{t}");
        assert_eq!(g.boundary_loops()[0].len(), before);
    }

    #[test]
    fn tube_closes() {
        let ring: Vec<DVec3> = (0..24)
            .map(|i| {
                let a = 2.0 * PI * i as f64 / 24.0;
                DVec3::new(a.cos(), a.sin(), 0.0)
            })
            .collect();
        let n: Vec<DVec3> = ring
            .iter()
            .map(|p| DVec3::new(0.0, 0.0, 1.0) + *p * 0.0)
            .collect();
        let (v, f) = rim_tube(&ring, &n, 0.05, 6, 0.8, 0.35, true);
        assert_eq!(v.len(), 24 * 6);
        assert_eq!(f.len(), 24 * 6);
        assert_eq!(resample_loop(&ring, 0.1, 4).len(), 58);
    }
    #[test]
    fn even_out_splits_long_inner_edges() {
        // two triangles sharing a 1.0 long edge; one more unit square beside them stays as it is
        let mut m = Poly {
            v: vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(1.0, 0.0, 0.0),
                DVec3::new(1.0, 1.0, 0.0),
                DVec3::new(0.0, 1.0, 0.0),
            ],
            f: vec![vec![0, 1, 2], vec![0, 2, 3]],
        };
        let flat = Soup::new(&m.clone());
        m.even_out(&flat, 0.9);
        assert!(m.tris() > 2);
        assert!(
            m.v.iter().all(|p| p.z.abs() < 1e-6),
            "new points stay on the surface"
        );
        let e = |a: usize, b: usize| m.v[a].distance(m.v[b]);
        assert!(m.f.iter().all(|f| e(f[0], f[1]).max(e(f[1], f[2])) < 1.5));
    }
}
