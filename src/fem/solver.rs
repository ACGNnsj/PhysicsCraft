//! Safe parallel CSR SpMV and CSR ILU(0) preconditioner (zero external dependencies, zero unsafe).

use super::Csr;

/// Execute `y = A * x` in parallel using `std::thread::scope` when `n_threads > 1`.
pub(super) fn parallel_spmv(a: &Csr, x: &[f64], y: &mut [f64], n_threads: usize) {
    if n_threads <= 1 || a.n == 0 {
        for i in 0..a.n {
            let mut sum = 0.0;
            for k in a.row_ptr[i]..a.row_ptr[i + 1] {
                sum += a.values[k] * x[a.col_idx[k] as usize];
            }
            y[i] = sum;
        }
        return;
    }
    let chunk = a.n.div_ceil(n_threads);
    let row_ptr = &a.row_ptr;
    let col_idx = &a.col_idx;
    let values = &a.values;
    std::thread::scope(|s| {
        for (t, y_chunk) in y[..a.n].chunks_mut(chunk).enumerate() {
            let row_start = t * chunk;
            s.spawn(move || {
                for (local_i, yi) in y_chunk.iter_mut().enumerate() {
                    let i = row_start + local_i;
                    let mut sum = 0.0;
                    for k in row_ptr[i]..row_ptr[i + 1] {
                        sum += values[k] * x[col_idx[k] as usize];
                    }
                    *yi = sum;
                }
            });
        }
    });
}

// ---------------------------------------------------------------------------
// CSR ILU(0) Preconditioner with Automatic Jacobi Fallback
// ---------------------------------------------------------------------------

/// Incomplete LU(0) factorization preserving the sparsity pattern of a CSR matrix.
/// L has unit diagonal and occupies entries with `col < row`;
/// U occupies entries with `col >= row`.
pub(super) struct Ilu0Precond {
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    lu: Vec<f64>,
    diag: Vec<usize>,
}

impl Ilu0Precond {
    /// Attempt ILU(0) factorization on `a`. Returns `None` if any pivot is zero,
    /// non-finite, or severely ill-conditioned so callers can fall back to Jacobi.
    pub(super) fn factorize(a: &Csr) -> Option<Self> {
        let n = a.n;
        let mut lu = a.values.clone();
        let mut col_pos = vec![usize::MAX; n];

        for i in 0..n {
            let r_start = a.row_ptr[i];
            let r_end = a.row_ptr[i + 1];
            for k in r_start..r_end {
                col_pos[a.col_idx[k] as usize] = k;
            }

            let d_i = a.diag[i];
            for k in r_start..d_i {
                let j = a.col_idx[k] as usize;
                let u_jj = lu[a.diag[j]];
                if !u_jj.is_finite() || u_jj.abs() <= 1e-24 {
                    return None;
                }
                let l_ij = lu[k] / u_jj;
                if !l_ij.is_finite() {
                    return None;
                }
                lu[k] = l_ij;

                let j_end = a.row_ptr[j + 1];
                for m in (a.diag[j] + 1)..j_end {
                    let col = a.col_idx[m] as usize;
                    let pos = col_pos[col];
                    if pos != usize::MAX {
                        lu[pos] -= l_ij * lu[m];
                    }
                }
            }

            let u_ii = lu[d_i];
            if !u_ii.is_finite() || u_ii.abs() <= 1e-24 {
                return None;
            }

            for k in r_start..r_end {
                col_pos[a.col_idx[k] as usize] = usize::MAX;
            }
        }

        Some(Self {
            n,
            row_ptr: a.row_ptr.clone(),
            col_idx: a.col_idx.clone(),
            lu,
            diag: a.diag.clone(),
        })
    }

    /// Solve `(L * U) z = r` via forward and backward substitution.
    pub(super) fn apply(&self, r: &[f64], z: &mut [f64]) {
        for i in 0..self.n {
            let mut sum = r[i];
            for k in self.row_ptr[i]..self.diag[i] {
                sum -= self.lu[k] * z[self.col_idx[k] as usize];
            }
            z[i] = sum;
        }
        for i in (0..self.n).rev() {
            let mut sum = z[i];
            for k in (self.diag[i] + 1)..self.row_ptr[i + 1] {
                sum -= self.lu[k] * z[self.col_idx[k] as usize];
            }
            z[i] = sum / self.lu[self.diag[i]];
        }
    }
}

/// Real sparse preconditioner: prefers ILU(0) and automatically falls back to
/// diagonal Jacobi when a matrix has zero/near-zero pivots.
pub(super) enum RealPrecond {
    Ilu0(Ilu0Precond),
    Jacobi(Vec<f64>),
}

impl RealPrecond {
    pub(super) fn from_csr(a: &Csr) -> Self {
        if let Some(ilu) = Ilu0Precond::factorize(a) {
            Self::Ilu0(ilu)
        } else {
            let inv_diag = a
                .diag_values()
                .into_iter()
                .map(|d| if d.abs() > 1e-30 { 1.0 / d } else { 1.0 })
                .collect();
            Self::Jacobi(inv_diag)
        }
    }

    pub(super) fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Ilu0(ilu) => ilu.apply(r, z),
            Self::Jacobi(inv_d) => {
                for i in 0..r.len() {
                    z[i] = r[i] * inv_d[i];
                }
            }
        }
    }
}
