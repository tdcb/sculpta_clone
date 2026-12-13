//! 8-node hexahedron with Wilson–Taylor incompatible modes (Abaqus `C3D8I`
//! / CalculiX `C3D8I` equivalent) on an axis-aligned brick `hx x hy x hz`.
//!
//! Every element of the voxel mesh is the same brick, so the 24x24 stiffness
//! matrix is computed once and shared. The nine incompatible bubble modes are
//! statically condensed out, which removes the shear locking that makes plain
//! linear hexes and tets far too stiff in bending.
//!
//! Local node order follows VTK `VTK_HEXAHEDRON`:
//! `(0,0,0) (1,0,0) (1,1,0) (0,1,0) (0,0,1) (1,0,1) (1,1,1) (0,1,1)`.

/// Integer corner offsets of the eight local nodes.
pub const NODE_OFFSETS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
];

/// Isotropic linear-elastic constitutive matrix, Voigt order
/// `[xx, yy, zz, xy, yz, zx]` with engineering shear strains.
pub fn d_matrix(e: f64, nu: f64) -> [[f64; 6]; 6] {
    let lambda = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = e / (2.0 * (1.0 + nu));
    let mut d = [[0.0; 6]; 6];
    for i in 0..3 {
        d[i][..3].fill(lambda);
        d[i][i] = lambda + 2.0 * mu;
        d[i + 3][i + 3] = mu;
    }
    d
}

/// Fill the 6 strain rows for a displacement "node" whose 3 dofs start at `col`
/// and whose scalar shape function has physical gradient `g`.
fn fill_b<const N: usize>(b: &mut [[f64; N]; 6], col: usize, g: [f64; 3]) {
    b[0][col] = g[0];
    b[1][col + 1] = g[1];
    b[2][col + 2] = g[2];
    b[3][col] = g[1];
    b[3][col + 1] = g[0];
    b[4][col + 1] = g[2];
    b[4][col + 2] = g[1];
    b[5][col] = g[2];
    b[5][col + 2] = g[0];
}

/// Compatible strain-displacement matrix at natural point `(xi, eta, zeta)` for a brick with edges `h`.
pub fn b_compatible(p: [f64; 3], h: [f64; 3]) -> [[f64; 24]; 6] {
    let mut b = [[0.0; 24]; 6];
    let s = [2.0 / h[0], 2.0 / h[1], 2.0 / h[2]]; // d(xi)/dx per axis
    for (a, off) in NODE_OFFSETS.iter().enumerate() {
        let sgn = [
            if off[0] == 1 { 1.0 } else { -1.0 },
            if off[1] == 1 { 1.0 } else { -1.0 },
            if off[2] == 1 { 1.0 } else { -1.0 },
        ];
        let f = [
            1.0 + sgn[0] * p[0],
            1.0 + sgn[1] * p[1],
            1.0 + sgn[2] * p[2],
        ];
        let g = [
            0.125 * sgn[0] * f[1] * f[2] * s[0],
            0.125 * f[0] * sgn[1] * f[2] * s[1],
            0.125 * f[0] * f[1] * sgn[2] * s[2],
        ];
        fill_b(&mut b, 3 * a, g);
    }
    b
}

/// Incompatible-mode strain matrix for the bubbles `1 - xi^2`, `1 - eta^2`, `1 - zeta^2`.
fn b_incompatible(p: [f64; 3], h: [f64; 3]) -> [[f64; 9]; 6] {
    let mut b = [[0.0; 9]; 6];
    for m in 0..3 {
        let mut g = [0.0; 3];
        g[m] = -2.0 * p[m] * 2.0 / h[m];
        fill_b(&mut b, 3 * m, g);
    }
    b
}

/// `out += w * A^T D B` for strain matrices with `NA` and `NB` columns.
fn add_btdb<const NA: usize, const NB: usize>(
    out: &mut [Vec<f64>],
    a: &[[f64; NA]; 6],
    d: &[[f64; 6]; 6],
    b: &[[f64; NB]; 6],
    w: f64,
) {
    // db = D * B  (6 x NB)
    let mut db = [[0.0; NB]; 6];
    for i in 0..6 {
        for k in 0..6 {
            if d[i][k] == 0.0 {
                continue;
            }
            for j in 0..NB {
                db[i][j] += d[i][k] * b[k][j];
            }
        }
    }
    for r in 0..NA {
        for k in 0..6 {
            let ark = a[k][r];
            if ark == 0.0 {
                continue;
            }
            for c in 0..NB {
                out[r][c] += w * ark * db[k][c];
            }
        }
    }
}

/// Solve `A X = B` in place for a small dense SPD `A` (n x n) and `B` (n x m); returns X in `b`.
fn solve_dense(mut a: Vec<Vec<f64>>, b: &mut [Vec<f64>]) {
    let n = a.len();
    for col in 0..n {
        let piv = (col..n)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .expect("col < n, so the pivot range is non-empty");
        a.swap(col, piv);
        b.swap(col, piv);
        let d = a[col][col];
        for row in (col + 1)..n {
            let f = a[row][col] / d;
            if f == 0.0 {
                continue;
            }
            for k in col..n {
                a[row][k] -= f * a[col][k];
            }
            let (top, bot) = b.split_at_mut(row);
            for (x, y) in bot[0].iter_mut().zip(top[col].iter()) {
                *x -= f * y;
            }
        }
    }
    for col in (0..n).rev() {
        let d = a[col][col];
        for k in 0..b[col].len() {
            let mut v = b[col][k];
            for j in (col + 1)..n {
                v -= a[col][j] * b[j][k];
            }
            b[col][k] = v / d;
        }
    }
}

/// Condensed 24x24 stiffness matrix (row-major) of a brick with edges `h` [m]
/// with Young's modulus `e` [Pa] and Poisson's ratio `nu`.
pub fn hex8i_stiffness(e: f64, nu: f64, h: [f64; 3]) -> Vec<f64> {
    let d = d_matrix(e, nu);
    let g = 1.0 / 3f64.sqrt();
    let det_j = 0.125 * h[0] * h[1] * h[2];
    let mut kuu = vec![vec![0.0; 24]; 24];
    let mut kua = vec![vec![0.0; 9]; 24];
    let mut kaa = vec![vec![0.0; 9]; 9];
    for &x in &[-g, g] {
        for &y in &[-g, g] {
            for &z in &[-g, g] {
                let p = [x, y, z];
                let bu = b_compatible(p, h);
                let ba = b_incompatible(p, h);
                add_btdb(&mut kuu, &bu, &d, &bu, det_j);
                add_btdb(&mut kua, &bu, &d, &ba, det_j);
                add_btdb(&mut kaa, &ba, &d, &ba, det_j);
            }
        }
    }
    // X = Kaa^-1 Kau  (9 x 24)
    let mut x: Vec<Vec<f64>> = (0..9)
        .map(|i| (0..24).map(|j| kua[j][i]).collect())
        .collect();
    solve_dense(kaa, &mut x);
    let mut k = vec![0.0; 576];
    for r in 0..24 {
        for c in 0..24 {
            let mut v = kuu[r][c];
            for m in 0..9 {
                v -= kua[r][m] * x[m][c];
            }
            k[r * 24 + c] = v;
        }
    }
    // Symmetrise round-off.
    for r in 0..24 {
        for c in (r + 1)..24 {
            let v = 0.5 * (k[r * 24 + c] + k[c * 24 + r]);
            k[r * 24 + c] = v;
            k[c * 24 + r] = v;
        }
    }
    k
}

/// Cauchy stress `[sxx, syy, szz, txy, tyz, tzx]` [Pa] at the element centre.
/// The incompatible bubble gradients vanish there, so the compatible `B` is exact.
pub fn centre_stress(d: &[[f64; 6]; 6], b0: &[[f64; 24]; 6], ue: &[f64; 24]) -> [f64; 6] {
    let mut eps = [0.0; 6];
    for i in 0..6 {
        eps[i] = (0..24).map(|j| b0[i][j] * ue[j]).sum();
    }
    let mut s = [0.0; 6];
    for i in 0..6 {
        s[i] = (0..6).map(|j| d[i][j] * eps[j]).sum();
    }
    s
}

/// Von Mises equivalent stress.
pub fn von_mises(s: &[f64; 6]) -> f64 {
    let (a, b, c) = (s[0] - s[1], s[1] - s[2], s[2] - s[0]);
    (0.5 * (a * a + b * b + c * c) + 3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mul(k: &[f64], u: &[f64; 24]) -> [f64; 24] {
        let mut out = [0.0; 24];
        for r in 0..24 {
            out[r] = (0..24).map(|c| k[r * 24 + c] * u[c]).sum();
        }
        out
    }

    #[test]
    fn rigid_body_modes_produce_no_force() {
        let k = hex8i_stiffness(1.0, 0.3, [1.0, 0.7, 1.3]);
        // translations
        for dir in 0..3 {
            let mut u = [0.0; 24];
            for a in 0..8 {
                u[3 * a + dir] = 1.0;
            }
            assert!(mul(&k, &u).iter().all(|f| f.abs() < 1e-10));
        }
        // infinitesimal rotation about z: u = -y, v = x
        let mut u = [0.0; 24];
        for (a, o) in NODE_OFFSETS.iter().enumerate() {
            // node position = offset * [1.0, 0.7, 1.3]
            u[3 * a] = -(o[1] as f64) * 0.7;
            u[3 * a + 1] = o[0] as f64;
        }
        assert!(mul(&k, &u).iter().all(|f| f.abs() < 1e-10));
    }

    #[test]
    fn uniaxial_patch_gives_exact_stress() {
        // Uniform strain eps_xx = 1e-3 with free lateral contraction.
        let (e, nu, h) = (200e9, 0.3, 0.01);
        let eps = 1e-3;
        let mut u = [0.0; 24];
        for (a, o) in NODE_OFFSETS.iter().enumerate() {
            u[3 * a] = eps * o[0] as f64 * h;
            u[3 * a + 1] = -nu * eps * o[1] as f64 * h;
            u[3 * a + 2] = -nu * eps * o[2] as f64 * h;
        }
        let s = centre_stress(&d_matrix(e, nu), &b_compatible([0.0; 3], [h; 3]), &u);
        assert!((s[0] - e * eps).abs() / (e * eps) < 1e-12);
        assert!(s[1].abs() < 1e-3 && s[2].abs() < 1e-3);
        assert!((von_mises(&s) - e * eps).abs() / (e * eps) < 1e-12);
    }
}
