//! Matrix-free Jacobi-preconditioned conjugate gradient for the voxel system.
//!
//! Elements fall into a few brick shapes that share 24x24 stiffness matrices,
//! so `K x` is computed element-by-element without assembling a global sparse matrix. Constrained
//! dofs are eliminated by projection (rows and columns zeroed, solution held at 0).

pub struct System<'a> {
    pub cells: &'a [[u32; 8]],
    /// Stiffness per brick shape, row-major 24x24 blocks back to back [N/m].
    pub ke: &'a [f64],
    /// Element -> shape id (block index into `ke`).
    pub shape_of: &'a [u16],
    /// Per-element stiffness scale (cell volume fraction).
    pub scale: &'a [f64],
    pub ndof: usize,
    /// `true` for dofs held at zero displacement.
    pub fixed: &'a [bool],
}

#[derive(Debug, Clone, Copy)]
pub struct SolveStats {
    pub iterations: usize,
    pub relative_residual: f64,
    pub converged: bool,
}

fn element_matvec(
    ke_all: &[f64],
    shape_of: &[u16],
    cells: &[[u32; 8]],
    scale: &[f64],
    x: &[f64],
    y: &mut [f64],
) {
    let mut ue = [0.0f64; 24];
    for ((nodes, &sc), &sid) in cells.iter().zip(scale).zip(shape_of) {
        let ke = &ke_all[sid as usize * 576..sid as usize * 576 + 576];
        for (a, &n) in nodes.iter().enumerate() {
            let b = 3 * n as usize;
            ue[3 * a] = x[b];
            ue[3 * a + 1] = x[b + 1];
            ue[3 * a + 2] = x[b + 2];
        }
        for (a, &n) in nodes.iter().enumerate() {
            for d in 0..3 {
                let r = 3 * a + d;
                let row = &ke[r * 24..r * 24 + 24];
                let mut acc = 0.0;
                for c in 0..24 {
                    acc += row[c] * ue[c];
                }
                y[3 * n as usize + d] += sc * acc;
            }
        }
    }
}

impl<'a> System<'a> {
    fn threads(&self) -> usize {
        if self.cells.len() < 4_000 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(16)
        }
    }

    /// `y = K x` (unconstrained). `scratch` holds one buffer per extra thread.
    pub fn apply_full(&self, x: &[f64], y: &mut [f64], scratch: &mut Vec<Vec<f64>>) {
        y.iter_mut().for_each(|v| *v = 0.0);
        let t = self.threads();
        if t <= 1 {
            element_matvec(self.ke, self.shape_of, self.cells, self.scale, x, y);
            return;
        }
        scratch.resize_with(t - 1, || vec![0.0; self.ndof]);
        let chunk = self.cells.len().div_ceil(t);
        let mut parts = self
            .cells
            .chunks(chunk)
            .zip(self.scale.chunks(chunk))
            .zip(self.shape_of.chunks(chunk));
        let ((first, first_sc), first_sh) = parts.next().unwrap_or(((&[], &[]), &[]));
        std::thread::scope(|s| {
            for (buf, ((cells, sc), sh)) in scratch.iter_mut().zip(parts) {
                buf.iter_mut().for_each(|v| *v = 0.0);
                let ke = self.ke;
                s.spawn(move || element_matvec(ke, sh, cells, sc, x, buf));
            }
            element_matvec(self.ke, first_sh, first, first_sc, x, y);
        });
        for buf in scratch.iter() {
            for (a, b) in y.iter_mut().zip(buf) {
                *a += b;
            }
        }
    }

    /// `y = P K P x` with fixed dofs projected out.
    fn apply(&self, x: &[f64], y: &mut [f64], scratch: &mut Vec<Vec<f64>>) {
        self.apply_full(x, y, scratch);
        for (v, &f) in y.iter_mut().zip(self.fixed) {
            if f {
                *v = 0.0;
            }
        }
    }

    fn jacobi(&self) -> Vec<f64> {
        let mut diag = vec![0.0; self.ndof];
        for ((nodes, &sc), &sid) in self.cells.iter().zip(self.scale).zip(self.shape_of) {
            let ke = &self.ke[sid as usize * 576..];
            for (a, &n) in nodes.iter().enumerate() {
                for d in 0..3 {
                    let r = 3 * a + d;
                    diag[3 * n as usize + d] += sc * ke[r * 24 + r];
                }
            }
        }
        diag.iter()
            .zip(self.fixed)
            .map(|(&v, &f)| if f || v <= 0.0 { 0.0 } else { 1.0 / v })
            .collect()
    }

    /// Solve `K u = f` on the free dofs. `f` must already be zero on fixed dofs.
    pub fn pcg(&self, f: &[f64], tol: f64, max_iter: usize) -> (Vec<f64>, SolveStats) {
        let n = self.ndof;
        let minv = self.jacobi();
        let mut scratch = Vec::new();
        let mut u = vec![0.0; n];
        let mut r: Vec<f64> = f
            .iter()
            .zip(self.fixed)
            .map(|(&v, &fx)| if fx { 0.0 } else { v })
            .collect();
        let fnorm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if fnorm == 0.0 {
            return (
                u,
                SolveStats {
                    iterations: 0,
                    relative_residual: 0.0,
                    converged: true,
                },
            );
        }
        let mut z: Vec<f64> = r.iter().zip(&minv).map(|(a, b)| a * b).collect();
        let mut p = z.clone();
        let mut q = vec![0.0; n];
        let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let mut rel = 1.0;
        for it in 1..=max_iter {
            self.apply(&p, &mut q, &mut scratch);
            let pq: f64 = p.iter().zip(&q).map(|(a, b)| a * b).sum();
            if pq <= 0.0 || !pq.is_finite() {
                // Singular direction: an unconstrained rigid-body mode.
                return (
                    u,
                    SolveStats {
                        iterations: it,
                        relative_residual: rel,
                        converged: false,
                    },
                );
            }
            let alpha = rz / pq;
            for i in 0..n {
                u[i] += alpha * p[i];
                r[i] -= alpha * q[i];
            }
            rel = r.iter().map(|v| v * v).sum::<f64>().sqrt() / fnorm;
            if rel < tol {
                return (
                    u,
                    SolveStats {
                        iterations: it,
                        relative_residual: rel,
                        converged: true,
                    },
                );
            }
            for i in 0..n {
                z[i] = r[i] * minv[i];
            }
            let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
            let beta = rz_new / rz;
            rz = rz_new;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
        }
        (
            u,
            SolveStats {
                iterations: max_iter,
                relative_residual: rel,
                converged: false,
            },
        )
    }
}
