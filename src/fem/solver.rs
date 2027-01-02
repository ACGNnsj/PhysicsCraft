//! Safe parallel CSR SpMV and CSR ILU(0) preconditioner (zero external dependencies, zero unsafe).

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use super::{direct, Csr, CANCELLED_MSG};

/// Cached CPU parallelism (queried once per process to avoid repeated OS/cgroup reads).
pub(super) fn cached_spmv_threads() -> usize {
    static SPMV_THREADS: OnceLock<usize> = OnceLock::new();
    *SPMV_THREADS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .clamp(1, 8)
    })
}

fn spmv_range(
    row_ptr: &[usize],
    col_idx: &[u32],
    values: &[f64],
    x: &[f64],
    y_chunk: &mut [f64],
    row_start: usize,
) {
    for (local_i, yi) in y_chunk.iter_mut().enumerate() {
        let i = row_start + local_i;
        let mut sum = 0.0;
        for k in row_ptr[i]..row_ptr[i + 1] {
            sum += values[k] * x[col_idx[k] as usize];
        }
        *yi = sum;
    }
}

/// Execute `y = A * x` in parallel using `std::thread::scope` when `n_threads > 1`.
/// Uses `spawn_scoped` and falls back inline on the caller thread if OS thread creation fails.
pub(super) fn parallel_spmv(a: &Csr, x: &[f64], y: &mut [f64], n_threads: usize) {
    if n_threads <= 1 || a.n == 0 {
        spmv_range(&a.row_ptr, &a.col_idx, &a.values, x, &mut y[..a.n], 0);
        return;
    }
    let chunk = a.n.div_ceil(n_threads);
    let row_ptr = &a.row_ptr;
    let col_idx = &a.col_idx;
    let values = &a.values;
    let slots: Vec<(usize, Mutex<Option<&mut [f64]>>)> = y[..a.n]
        .chunks_mut(chunk)
        .enumerate()
        .map(|(t, buf)| (t * chunk, Mutex::new(Some(buf))))
        .collect();
    std::thread::scope(|s| {
        let last_idx = slots.len().saturating_sub(1);
        for (idx, (start, slot)) in slots.iter().enumerate() {
            let start = *start;
            if idx == last_idx {
                if let Ok(mut guard) = slot.lock() {
                    if let Some(buf) = guard.take() {
                        spmv_range(row_ptr, col_idx, values, x, buf, start);
                    }
                }
                continue;
            }
            let spawned = std::thread::Builder::new().spawn_scoped(s, move || {
                if let Ok(mut guard) = slot.lock() {
                    if let Some(buf) = guard.take() {
                        spmv_range(row_ptr, col_idx, values, x, buf, start);
                    }
                }
            });
            if spawned.is_err() {
                if let Ok(mut guard) = slot.lock() {
                    if let Some(buf) = guard.take() {
                        spmv_range(row_ptr, col_idx, values, x, buf, start);
                    }
                }
            }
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

// ---------------------------------------------------------------------------
// Row/Column Equilibration (Ruiz Infinity-Norm Scaling)
// ---------------------------------------------------------------------------

/// Row and column diagonal scaling `A_s = D_r * A * D_c` computed via Ruiz sweeps.
pub(super) struct Equilibration {
    pub scaled: Csr,
    pub row_scale: Vec<f64>,
    pub col_scale: Vec<f64>,
}

impl Equilibration {
    /// Compute `sweeps` iterations of Ruiz infinity-norm equilibration on `a`.
    /// Zero/near-zero rows or columns keep scale `1.0` to avoid amplifying noise.
    pub(super) fn compute(a: &Csr, sweeps: usize) -> Self {
        let n = a.n;
        let mut row_scale = vec![1.0f64; n];
        let mut col_scale = vec![1.0f64; n];
        let mut vals = a.values.clone();
        let mut r_max = vec![0.0f64; n];
        let mut c_max = vec![0.0f64; n];

        for _ in 0..sweeps {
            r_max.fill(0.0);
            c_max.fill(0.0);
            for i in 0..n {
                for k in a.row_ptr[i]..a.row_ptr[i + 1] {
                    let av = vals[k].abs();
                    if av > r_max[i] {
                        r_max[i] = av;
                    }
                    let j = a.col_idx[k] as usize;
                    if av > c_max[j] {
                        c_max[j] = av;
                    }
                }
            }
            for i in 0..n {
                r_max[i] = if r_max[i].is_finite() && r_max[i] > 1e-30 {
                    1.0 / r_max[i].sqrt()
                } else {
                    1.0
                };
                c_max[i] = if c_max[i].is_finite() && c_max[i] > 1e-30 {
                    1.0 / c_max[i].sqrt()
                } else {
                    1.0
                };
                row_scale[i] *= r_max[i];
                col_scale[i] *= c_max[i];
            }
            for i in 0..n {
                let dr = r_max[i];
                for k in a.row_ptr[i]..a.row_ptr[i + 1] {
                    let j = a.col_idx[k] as usize;
                    vals[k] *= dr * c_max[j];
                }
            }
        }

        let scaled = Csr {
            n,
            row_ptr: a.row_ptr.clone(),
            col_idx: a.col_idx.clone(),
            values: vals,
            diag: a.diag.clone(),
        };
        Self {
            scaled,
            row_scale,
            col_scale,
        }
    }
}

// ---------------------------------------------------------------------------
// ILUT(tau, p) Dual-Drop Incomplete LU Preconditioner
// ---------------------------------------------------------------------------

/// Incomplete LU with threshold dropping (`drop_tol`) and fill-in cap (`max_fill`) per row
/// in both L and U factors (Saad's ILUT(tau, p)).
pub(super) struct IlutPrecond {
    n: usize,
    l_row_ptr: Vec<usize>,
    l_col: Vec<u32>,
    l_val: Vec<f64>,
    u_row_ptr: Vec<usize>,
    u_col: Vec<u32>,
    u_val: Vec<f64>,
    u_diag: Vec<f64>,
}

impl IlutPrecond {
    /// Attempt ILUT(tau, p) factorization on `a`. Returns `None` if any diagonal pivot
    /// is zero, non-finite, or severely ill-conditioned so callers can fall back to ILU(0)/Jacobi.
    pub(super) fn factorize(a: &Csr, drop_tol: f64, max_fill: usize) -> Option<Self> {
        let n = a.n;
        if n == 0 {
            return Some(Self {
                n: 0,
                l_row_ptr: vec![0],
                l_col: Vec::new(),
                l_val: Vec::new(),
                u_row_ptr: vec![0],
                u_col: Vec::new(),
                u_val: Vec::new(),
                u_diag: Vec::new(),
            });
        }

        let mut l_row_ptr = Vec::with_capacity(n + 1);
        let mut l_col = Vec::new();
        let mut l_val = Vec::new();
        let mut u_row_ptr = Vec::with_capacity(n + 1);
        let mut u_col = Vec::new();
        let mut u_val = Vec::new();
        let mut u_diag = vec![0.0f64; n];
        l_row_ptr.push(0usize);
        u_row_ptr.push(0usize);

        let mut w = vec![0.0f64; n];
        let mut in_w = vec![false; n];
        let mut touched: Vec<usize> = Vec::new();
        let mut lower_heap: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
        let mut l_cand: Vec<(usize, f64)> = Vec::new();
        let mut u_cand: Vec<(usize, f64)> = Vec::new();

        let p = max_fill.max(1);
        let tau = drop_tol.max(0.0);

        for i in 0..n {
            touched.clear();
            lower_heap.clear();
            l_cand.clear();
            u_cand.clear();

            // Load row i into sparse accumulator and compute scale-safe row 2-norm.
            let mut row_max = 0.0f64;
            for k in a.row_ptr[i]..a.row_ptr[i + 1] {
                let col = a.col_idx[k] as usize;
                let val = a.values[k];
                if val == 0.0 {
                    continue;
                }
                row_max = row_max.max(val.abs());
                if !in_w[col] {
                    in_w[col] = true;
                    touched.push(col);
                    w[col] = val;
                    if col < i {
                        lower_heap.push(Reverse(col));
                    }
                } else {
                    w[col] += val;
                }
            }
            if !row_max.is_finite() {
                return None;
            }
            let row_norm = if row_max == 0.0 {
                0.0
            } else {
                let mut sum_sq = 0.0f64;
                for k in a.row_ptr[i]..a.row_ptr[i + 1] {
                    let s = a.values[k] / row_max;
                    sum_sq += s * s;
                }
                row_max * sum_sq.sqrt()
            };
            if !row_norm.is_finite() {
                return None;
            }
            let tau_i = tau * row_norm;

            // Eliminate columns k < i in strictly ascending order.
            while let Some(Reverse(k)) = lower_heap.pop() {
                let wk = w[k];
                if wk.abs() <= tau_i {
                    continue;
                }
                let uk = u_diag[k];
                if !uk.is_finite() || uk.abs() <= 1e-24 {
                    return None;
                }
                let l_ik = wk / uk;
                if !l_ik.is_finite() {
                    return None;
                }
                l_cand.push((k, l_ik));

                // Update w -= l_ik * U[k, j] for j > k.
                for m in u_row_ptr[k]..u_row_ptr[k + 1] {
                    let j = u_col[m] as usize;
                    let delta = -l_ik * u_val[m];
                    if !in_w[j] {
                        in_w[j] = true;
                        touched.push(j);
                        w[j] = delta;
                        if j < i {
                            lower_heap.push(Reverse(j));
                        }
                    } else {
                        w[j] += delta;
                    }
                }
            }

            // Diagonal entry check.
            let u_ii = w[i];
            if !u_ii.is_finite() || u_ii.abs() <= 1e-24 {
                return None;
            }
            u_diag[i] = u_ii;

            push_ilut_row(&mut l_cand, p, &mut l_col, &mut l_val, &mut l_row_ptr);

            // Collect strictly upper candidates w[j] for j > i passing threshold.
            for &j in &touched {
                if j > i {
                    let v = w[j];
                    if v.is_finite() && v.abs() > tau_i {
                        u_cand.push((j, v));
                    }
                }
            }
            push_ilut_row(&mut u_cand, p, &mut u_col, &mut u_val, &mut u_row_ptr);

            // Reset sparse accumulator entries touched in this row.
            for &col in &touched {
                w[col] = 0.0;
                in_w[col] = false;
            }
        }

        Some(Self {
            n,
            l_row_ptr,
            l_col,
            l_val,
            u_row_ptr,
            u_col,
            u_val,
            u_diag,
        })
    }

    /// Solve `(L * U) z = r` via forward and backward substitution.
    pub(super) fn apply(&self, r: &[f64], z: &mut [f64]) {
        for i in 0..self.n {
            let mut sum = r[i];
            for k in self.l_row_ptr[i]..self.l_row_ptr[i + 1] {
                sum -= self.l_val[k] * z[self.l_col[k] as usize];
            }
            z[i] = sum;
        }
        for i in (0..self.n).rev() {
            let mut sum = z[i];
            for k in self.u_row_ptr[i]..self.u_row_ptr[i + 1] {
                sum -= self.u_val[k] * z[self.u_col[k] as usize];
            }
            z[i] = sum / self.u_diag[i];
        }
    }
}

/// Non-symmetric preconditioner with safe automatic fallback:
/// `ILUT(tau, p)` -> `ILU(0)` -> `Jacobi`.
pub(super) enum NonSymPrecond {
    Ilut(IlutPrecond),
    Ilu0(Ilu0Precond),
    Jacobi(Vec<f64>),
}

impl NonSymPrecond {
    pub(super) fn from_csr(a: &Csr, drop_tol: f64, max_fill: usize) -> Self {
        if let Some(ilut) = IlutPrecond::factorize(a, drop_tol, max_fill) {
            return Self::Ilut(ilut);
        }
        if let Some(ilu0) = Ilu0Precond::factorize(a) {
            return Self::Ilu0(ilu0);
        }
        let inv_diag = a
            .diag_values()
            .into_iter()
            .map(|d| if d.is_finite() && d.abs() > 1e-30 { 1.0 / d } else { 1.0 })
            .collect();
        Self::Jacobi(inv_diag)
    }

    pub(super) fn label(&self) -> &'static str {
        match self {
            Self::Ilut(_) => "ILUT",
            Self::Ilu0(_) => "ILU0",
            Self::Jacobi(_) => "Jacobi",
        }
    }

    pub(super) fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Ilut(p) => p.apply(r, z),
            Self::Ilu0(p) => p.apply(r, z),
            Self::Jacobi(inv_d) => {
                for i in 0..r.len() {
                    z[i] = r[i] * inv_d[i];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Restarted Right-Preconditioned GMRES(m)
// ---------------------------------------------------------------------------

pub(super) const DEFAULT_GMRES_RESTART: usize = 35;
pub(super) const DEFAULT_ILUT_DROP_TOL: f64 = 1e-3;
pub(super) const DEFAULT_ILUT_MAX_FILL: usize = 25;

fn push_ilut_row(
    cands: &mut Vec<(usize, f64)>,
    max_fill: usize,
    cols: &mut Vec<u32>,
    vals: &mut Vec<f64>,
    row_ptr: &mut Vec<usize>,
) {
    if cands.len() > max_fill {
        cands.sort_unstable_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        cands.truncate(max_fill);
    }
    cands.sort_unstable_by_key(|&(c, _)| c);
    for &(c, v) in cands.iter() {
        cols.push(c as u32);
        vals.push(v);
    }
    row_ptr.push(cols.len());
}

/// Scale-safe Euclidean norm that avoids underflow for tiny vectors (e.g. `1e-170`)
/// and overflow for very large vectors.
fn vec_norm(v: &[f64]) -> f64 {
    let mut max_abs = 0.0f64;
    for &x in v {
        let ax = x.abs();
        if !ax.is_finite() {
            return f64::NAN;
        }
        if ax > max_abs {
            max_abs = ax;
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for &x in v {
        let s = x / max_abs;
        sum_sq += s * s;
    }
    max_abs * sum_sq.sqrt()
}

fn vec_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Solve `A x = rhs` via Ruiz row/column equilibration + right-preconditioned restarted GMRES(m)
/// with `ILUT(tau, p)` (automatically falling back to `ILU(0)` -> `Jacobi`).
///
/// Returns `(x, total_iters, final_rel_residual, converged, precond_label)`.
pub(super) fn solve_gmres(
    a: &Csr,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iters: usize,
    restart: usize,
    cancel: &AtomicBool,
) -> Result<(Vec<f64>, usize, f64, bool, &'static str), String> {
    solve_gmres_with_ilut_params(
        a,
        rhs,
        x0,
        tol,
        max_iters,
        restart,
        DEFAULT_ILUT_DROP_TOL,
        DEFAULT_ILUT_MAX_FILL,
        cancel,
    )
}

/// Configurable ILUT parameter variant of `solve_gmres`.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_gmres_with_ilut_params(
    a: &Csr,
    rhs: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iters: usize,
    restart: usize,
    drop_tol: f64,
    max_fill: usize,
    cancel: &AtomicBool,
) -> Result<(Vec<f64>, usize, f64, bool, &'static str), String> {
    let n = a.n;
    if rhs.len() != n {
        return Err("GMRES 输入维度不匹配".to_owned());
    }
    if n == 0 {
        return Ok((Vec::new(), 0, 0.0, true, "ILUT"));
    }

    let b_norm_true = vec_norm(rhs);
    if b_norm_true == 0.0 {
        return Ok((vec![0.0; n], 0, 0.0, true, "ILUT"));
    }

    // Apply Ruiz row/column equilibration.
    let eq = Equilibration::compute(a, 3);
    let a_s = &eq.scaled;
    let b_s: Vec<f64> = rhs
        .iter()
        .zip(eq.row_scale.iter())
        .map(|(&bi, &dr)| bi * dr)
        .collect();
    let b_s_norm = vec_norm(&b_s).max(f64::MIN_POSITIVE * 1e6);

    let mut y = match x0 {
        Some(g) if g.len() == n => g
            .iter()
            .zip(eq.col_scale.iter())
            .map(|(&xi, &dc)| if dc.abs() > 1e-30 { xi / dc } else { xi })
            .collect(),
        _ => vec![0.0f64; n],
    };

    let precond = NonSymPrecond::from_csr(a_s, drop_tol, max_fill);
    let precond_label = precond.label();
    let n_threads = cached_spmv_threads();

    let m = restart.clamp(5, 100).min(n.max(5));
    let mut r = vec![0.0f64; n];
    let mut w = vec![0.0f64; n];
    let mut x_true = vec![0.0f64; n];
    let mut v_basis: Vec<Vec<f64>> = (0..=m).map(|_| vec![0.0f64; n]).collect();
    let mut z_basis: Vec<Vec<f64>> = (0..m).map(|_| vec![0.0f64; n]).collect();
    let mut h = vec![0.0f64; (m + 1) * m];
    let mut cs = vec![0.0f64; m];
    let mut sn = vec![0.0f64; m];
    let mut g = vec![0.0f64; m + 1];
    let mut coeff = vec![0.0f64; m];

    let h_idx = |row: usize, col: usize| -> usize { col * (m + 1) + row };
    let mut total_iters = 0usize;

    let compute_true_rel = |y_vec: &[f64], x_out: &mut [f64], w_buf: &mut [f64]| -> f64 {
        for i in 0..n {
            x_out[i] = y_vec[i] * eq.col_scale[i];
        }
        parallel_spmv(a, x_out, w_buf, n_threads);
        for i in 0..n {
            w_buf[i] = rhs[i] - w_buf[i];
        }
        vec_norm(w_buf) / b_norm_true
    };

    // Check initial guess residual first.
    let mut last_rel_true = compute_true_rel(&y, &mut x_true, &mut w);
    if last_rel_true.is_finite() && last_rel_true <= tol {
        return Ok((x_true, 0, last_rel_true, true, precond_label));
    }

    while total_iters < max_iters {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        parallel_spmv(a_s, &y, &mut w, n_threads);
        for i in 0..n {
            r[i] = b_s[i] - w[i];
        }
        let beta = vec_norm(&r);
        if !beta.is_finite() {
            last_rel_true = compute_true_rel(&y, &mut x_true, &mut w);
            return Ok((x_true, total_iters, last_rel_true, false, precond_label));
        }
        let rel_s = beta / b_s_norm;
        if rel_s <= tol * 0.5 {
            last_rel_true = compute_true_rel(&y, &mut x_true, &mut w);
            if last_rel_true.is_finite() && last_rel_true <= tol {
                return Ok((x_true, total_iters, last_rel_true, true, precond_label));
            }
        }

        let inv_beta = 1.0 / beta.max(f64::MIN_POSITIVE * 1e6);
        for i in 0..n {
            v_basis[0][i] = r[i] * inv_beta;
        }
        h.fill(0.0);
        g.fill(0.0);
        g[0] = beta;

        let mut j_done = 0usize;
        let max_j = m.min(max_iters - total_iters);
        for j in 0..max_j {
            if cancel.load(Ordering::Relaxed) {
                return Err(CANCELLED_MSG.to_owned());
            }
            // Right preconditioning: z_j = M^{-1} v_j, w = A_s z_j.
            precond.apply(&v_basis[j], &mut z_basis[j]);
            parallel_spmv(a_s, &z_basis[j], &mut w, n_threads);

            // Modified Gram-Schmidt orthogonalization.
            for i in 0..=j {
                let hij = vec_dot(&w, &v_basis[i]);
                h[h_idx(i, j)] = hij;
                for idx in 0..n {
                    w[idx] -= hij * v_basis[i][idx];
                }
            }
            let h_next = vec_norm(&w);
            h[h_idx(j + 1, j)] = h_next;
            if h_next > 1e-30 && h_next.is_finite() {
                let inv_h = 1.0 / h_next;
                for idx in 0..n {
                    v_basis[j + 1][idx] = w[idx] * inv_h;
                }
            } else {
                v_basis[j + 1].fill(0.0);
            }

            // Apply previous Givens rotations to column j.
            for i in 0..j {
                let c = cs[i];
                let s = sn[i];
                let h1 = h[h_idx(i, j)];
                let h2 = h[h_idx(i + 1, j)];
                h[h_idx(i, j)] = c * h1 + s * h2;
                h[h_idx(i + 1, j)] = -s * h1 + c * h2;
            }

            // Compute new Givens rotation to zero H[j+1, j].
            let h_jj = h[h_idx(j, j)];
            let h_j1j = h[h_idx(j + 1, j)];
            let denom = (h_jj * h_jj + h_j1j * h_j1j).sqrt();
            if denom > 1e-30 && denom.is_finite() {
                cs[j] = h_jj / denom;
                sn[j] = h_j1j / denom;
            } else {
                cs[j] = 1.0;
                sn[j] = 0.0;
            }
            h[h_idx(j, j)] = cs[j] * h_jj + sn[j] * h_j1j;
            h[h_idx(j + 1, j)] = 0.0;

            let g1 = g[j];
            g[j] = cs[j] * g1;
            g[j + 1] = -sn[j] * g1;

            j_done = j + 1;
            total_iters += 1;

            let res_est = g[j + 1].abs() / b_s_norm;
            if !res_est.is_finite() {
                break;
            }
            if res_est <= tol * 0.5 || h_next <= 1e-30 {
                break;
            }
        }

        if j_done == 0 {
            break;
        }

        // Back-solve upper triangular R * coeff = g[0..j_done].
        coeff[..j_done].fill(0.0);
        for i in (0..j_done).rev() {
            let mut sum = g[i];
            for k in (i + 1)..j_done {
                sum -= h[h_idx(i, k)] * coeff[k];
            }
            let r_ii = h[h_idx(i, i)];
            if r_ii.abs() > 1e-30 && r_ii.is_finite() {
                coeff[i] = sum / r_ii;
            }
        }

        // Update y += sum_k coeff[k] * z_k.
        for k in 0..j_done {
            let ck = coeff[k];
            if ck != 0.0 {
                let zk = &z_basis[k];
                for i in 0..n {
                    y[i] += ck * zk[i];
                }
            }
        }

        last_rel_true = compute_true_rel(&y, &mut x_true, &mut w);
        if last_rel_true.is_finite() && last_rel_true <= tol {
            return Ok((x_true, total_iters, last_rel_true, true, precond_label));
        }
    }

    last_rel_true = compute_true_rel(&y, &mut x_true, &mut w);
    let converged = last_rel_true.is_finite() && last_rel_true <= tol;
    Ok((x_true, total_iters, last_rel_true, converged, precond_label))
}

// ---------------------------------------------------------------------------
// Unified Non-Symmetric Linear Solver Router
// ---------------------------------------------------------------------------

/// Result of dispatching a non-symmetric linear solve via `solve_linear_nonsymmetric`.
pub(super) struct NonSymSolveResult {
    pub x: Vec<f64>,
    pub iterations: usize,
    pub rel_residual: f64,
    pub converged: bool,
    pub solver_used: &'static str,
    pub diagnostic: Option<String>,
}

/// Extract the reduced free-DOF linear system for Dirichlet-constrained problems and solve
/// it with restarted GMRES(m). Prescribed DOFs are scattered back exactly, and the returned
/// residual is the true free-DOF relative residual (never polluted by large Dirichlet values).
pub(super) fn solve_gmres_dirichlet_reduced(
    a: &Csr,
    rhs: &[f64],
    is_dirichlet: &[bool],
    dir_value: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_iters: usize,
    cancel: &AtomicBool,
) -> Result<(Vec<f64>, usize, f64, f64, bool, &'static str), String> {
    let n_total = a.n;
    let mut active_to_global = Vec::with_capacity(n_total);
    let mut global_to_active = vec![usize::MAX; n_total];
    let mut x_global = vec![0.0f64; n_total];
    for i in 0..n_total {
        if is_dirichlet[i] {
            x_global[i] = dir_value[i];
        } else {
            global_to_active[i] = active_to_global.len();
            active_to_global.push(i);
        }
    }
    let m = active_to_global.len();
    if m == 0 {
        return Ok((x_global, 0, 0.0, 0.0, true, "ILUT"));
    }

    let mut row_ptr = Vec::with_capacity(m + 1);
    let mut col_idx = Vec::new();
    let mut values = Vec::new();
    let mut red_rhs = vec![0.0f64; m];
    row_ptr.push(0usize);
    for (ai, &gi) in active_to_global.iter().enumerate() {
        let mut bi = rhs[gi];
        for k in a.row_ptr[gi]..a.row_ptr[gi + 1] {
            let gj = a.col_idx[k] as usize;
            let val = a.values[k];
            if val == 0.0 {
                continue;
            }
            if is_dirichlet[gj] {
                bi -= val * dir_value[gj];
                continue;
            }
            let aj = global_to_active[gj];
            if aj != usize::MAX {
                col_idx.push(aj as u32);
                values.push(val);
            }
        }
        red_rhs[ai] = bi;
        row_ptr.push(col_idx.len());
    }
    let mut diag = vec![0usize; m];
    for i in 0..m {
        let rs = row_ptr[i];
        let re = row_ptr[i + 1];
        diag[i] = (rs..re).find(|&k| col_idx[k] as usize == i).unwrap_or(rs);
    }
    let red_csr = Csr {
        n: m,
        row_ptr,
        col_idx,
        values,
        diag,
    };
    let red_x0: Option<Vec<f64>> = x0
        .filter(|g| g.len() == n_total)
        .map(|g| active_to_global.iter().map(|&gi| g[gi]).collect());

    let (x_active, iters, _rel, ok, precond_label) = solve_gmres(
        &red_csr,
        &red_rhs,
        red_x0.as_deref(),
        tol,
        max_iters,
        DEFAULT_GMRES_RESTART,
        cancel,
    )?;
    for (ai, &gi) in active_to_global.iter().enumerate() {
        x_global[gi] = x_active[ai];
    }
    let (res, _) = super::compute_masked_residual(a, &x_global, rhs, is_dirichlet);
    let lifted_b_norm = vec_norm(&red_rhs);
    let tiny = f64::MIN_POSITIVE * 1e6;
    let true_rel = if lifted_b_norm <= tiny {
        if res <= tiny {
            0.0
        } else {
            res / tiny
        }
    } else {
        res / lifted_b_norm
    };
    let converged = ok && true_rel.is_finite() && true_rel <= tol;
    Ok((x_global, iters, res, true_rel, converged, precond_label))
}

/// Route a general non-symmetric linear system `A x = rhs` according to `LinearSolverKind`:
/// - `DirectLu` -> RCM + banded LU with partial pivoting (fail-closed on memory limit / singular pivot)
/// - `DirectLdlt` -> routed to `DirectLu` to honor direct solver intent on non-symmetric systems (fail-closed)
/// - `Auto` -> try `DirectLu` when `a.n <= 2500`; on memory limit or singular pivot fall back to `GMRES + ILUT`
/// - `Gmres` -> restarted right-preconditioned `GMRES(m)` + Ruiz equilibration + `ILUT` (-> `ILU0` -> `Jacobi`)
/// - `IterativeCg` -> routed to `GMRES + ILUT` (CG is symmetric-only) with diagnostic note
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_linear_nonsymmetric(
    kind: crate::model::LinearSolverKind,
    a: &Csr,
    rhs: &[f64],
    is_dirichlet: Option<&[bool]>,
    dir_value: Option<&[f64]>,
    x0: Option<&[f64]>,
    tol: f64,
    max_iters: usize,
    cancel: &AtomicBool,
) -> Result<NonSymSolveResult, String> {
    let run_direct_lu = |a: &Csr,
                         rhs: &[f64],
                         is_dirichlet: Option<&[bool]>,
                         dir_value: Option<&[f64]>|
     -> Result<Vec<f64>, direct::DirectLuError> {
        match (is_dirichlet, dir_value) {
            (Some(is_d), Some(dv)) => direct::solve_direct_lu(a, rhs, is_d, dv, cancel),
            _ => direct::solve_direct_lu_active(a, rhs, cancel),
        }
    };

    let finish_direct = |x: Vec<f64>, diag: Option<String>| -> NonSymSolveResult {
        let mut ax = vec![0.0f64; a.n];
        a.matvec(&x, &mut ax);
        let mut r_vals = Vec::with_capacity(a.n);
        let mut b_vals = Vec::with_capacity(a.n);
        for i in 0..a.n {
            if is_dirichlet.is_some_and(|d| d[i]) {
                continue;
            }
            r_vals.push(rhs[i] - ax[i]);
            let mut lifted_bi = rhs[i];
            if let (Some(is_d), Some(dv)) = (is_dirichlet, dir_value) {
                for k in a.row_ptr[i]..a.row_ptr[i + 1] {
                    let j = a.col_idx[k] as usize;
                    if is_d[j] {
                        lifted_bi -= a.values[k] * dv[j];
                    }
                }
            }
            b_vals.push(lifted_bi);
        }
        let r_norm = vec_norm(&r_vals);
        let b_norm = vec_norm(&b_vals);
        let tiny = f64::MIN_POSITIVE * 1e6;
        let rel = if b_norm <= tiny {
            if r_norm <= tiny {
                0.0
            } else {
                r_norm / tiny
            }
        } else {
            r_norm / b_norm
        };
        NonSymSolveResult {
            x,
            iterations: 1,
            rel_residual: rel,
            converged: rel.is_finite() && rel <= tol,
            solver_used: "DirectLU",
            diagnostic: diag,
        }
    };

    match kind {
        crate::model::LinearSolverKind::DirectLu => {
            let x = run_direct_lu(a, rhs, is_dirichlet, dir_value).map_err(|e| e.to_string())?;
            Ok(finish_direct(x, None))
        }
        crate::model::LinearSolverKind::DirectLdlt => {
            let x = run_direct_lu(a, rhs, is_dirichlet, dir_value).map_err(|e| e.to_string())?;
            Ok(finish_direct(
                x,
                Some("非对称系统已将 DirectLdlt 路由至 DirectLU（RCM + LU）".to_owned()),
            ))
        }
        crate::model::LinearSolverKind::Auto => {
            let mut fallback_diag = None;
            if a.n <= 2500 {
                match run_direct_lu(a, rhs, is_dirichlet, dir_value) {
                    Ok(x) => return Ok(finish_direct(x, None)),
                    Err(direct::DirectLuError::Cancelled) => return Err(CANCELLED_MSG.to_owned()),
                    Err(err @ direct::DirectLuError::MemoryLimit { .. }) => {
                        fallback_diag = Some(format!(
                            "Auto 模式 DirectLU 触发内存上限，已自动回退至 GMRES + ILUT：{err}"
                        ));
                    }
                    Err(err @ direct::DirectLuError::Singular { .. }) => {
                        fallback_diag = Some(format!(
                            "Auto 模式 DirectLU 检测到奇异/近零主元，已自动回退至 GMRES + ILUT：{err}"
                        ));
                    }
                    Err(err) => return Err(err.to_string()),
                }
            }
            let (x, iters, rel, ok, precond_label) = match (is_dirichlet, dir_value) {
                (Some(is_d), Some(dv)) => {
                    let (xg, it, _res, trel, conv, lbl) =
                        solve_gmres_dirichlet_reduced(a, rhs, is_d, dv, x0, tol, max_iters, cancel)?;
                    (xg, it, trel, conv, lbl)
                }
                _ => solve_gmres(a, rhs, x0, tol, max_iters, DEFAULT_GMRES_RESTART, cancel)?,
            };
            let solver_used = match precond_label {
                "ILUT" => "GMRES(ILUT)",
                "ILU0" => "GMRES(ILU0)",
                _ => "GMRES(Jacobi)",
            };
            Ok(NonSymSolveResult {
                x,
                iterations: iters,
                rel_residual: rel,
                converged: ok,
                solver_used,
                diagnostic: fallback_diag,
            })
        }
        crate::model::LinearSolverKind::Gmres | crate::model::LinearSolverKind::IterativeCg => {
            let diag = if kind == crate::model::LinearSolverKind::IterativeCg {
                Some("非对称系统不支持 CG，已自动路由至 GMRES + ILUT".to_owned())
            } else {
                None
            };
            let (x, iters, rel, ok, precond_label) = match (is_dirichlet, dir_value) {
                (Some(is_d), Some(dv)) => {
                    let (xg, it, _res, trel, conv, lbl) =
                        solve_gmres_dirichlet_reduced(a, rhs, is_d, dv, x0, tol, max_iters, cancel)?;
                    (xg, it, trel, conv, lbl)
                }
                _ => solve_gmres(a, rhs, x0, tol, max_iters, DEFAULT_GMRES_RESTART, cancel)?,
            };
            let solver_used = match precond_label {
                "ILUT" => "GMRES(ILUT)",
                "ILU0" => "GMRES(ILU0)",
                _ => "GMRES(Jacobi)",
            };
            Ok(NonSymSolveResult {
                x,
                iterations: iters,
                rel_residual: rel,
                converged: ok,
                solver_used,
                diagnostic: diag,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::LinearSolverKind;

    /// Build 1D steady advection-diffusion matrix (`-D u'' + v u' = 0`, `u(0)=0`, `u(1)=1`)
    /// using central finite differences on `n_int` interior nodes.
    fn build_advection_diffusion_1d(n_int: usize, pe: f64) -> (Csr, Vec<f64>, Vec<f64>) {
        let h = 1.0 / (n_int as f64 + 1.0);
        let diff = 1.0 / (h * h);
        let adv = pe / (2.0 * h);
        let mut trips = Vec::new();
        let mut rhs = vec![0.0; n_int];
        let mut u_exact = vec![0.0; n_int];
        let denom = pe.exp() - 1.0;

        for i in 0..n_int {
            let x = (i as f64 + 1.0) * h;
            u_exact[i] = ((pe * x).exp() - 1.0) / denom;

            trips.push((i as u32, i as u32, 2.0 * diff));
            if i > 0 {
                trips.push((i as u32, (i - 1) as u32, -diff - adv));
            }
            if i + 1 < n_int {
                trips.push((i as u32, (i + 1) as u32, -diff + adv));
            } else {
                // Move right Dirichlet BC u(1) = 1 to RHS.
                rhs[i] -= (-diff + adv) * 1.0;
            }
        }
        let a = Csr::from_triplets(n_int, trips).unwrap();
        (a, rhs, u_exact)
    }

    #[test]
    fn high_peclet_advection_diffusion_direct_lu_and_gmres_agree() {
        // Pe = 40 with 120 interior nodes gives cell Peclet number Pe_h = 40/121 ≈ 0.33
        // (strongly non-symmetric but stable with central differences).
        let (a, rhs, u_exact) = build_advection_diffusion_1d(120, 40.0);
        let cancel = AtomicBool::new(false);

        let r_lu = solve_linear_nonsymmetric(
            LinearSolverKind::DirectLu,
            &a,
            &rhs,
            None,
            None,
            None,
            1e-10,
            500,
            &cancel,
        )
        .unwrap();
        assert!(r_lu.converged, "DirectLU must converge, rel={}", r_lu.rel_residual);
        assert_eq!(r_lu.solver_used, "DirectLU");

        let r_gmres = solve_linear_nonsymmetric(
            LinearSolverKind::Gmres,
            &a,
            &rhs,
            None,
            None,
            None,
            1e-10,
            500,
            &cancel,
        )
        .unwrap();
        assert!(
            r_gmres.converged,
            "GMRES+ILUT must converge, rel={}, iters={}",
            r_gmres.rel_residual,
            r_gmres.iterations
        );
        assert_eq!(r_gmres.solver_used, "GMRES(ILUT)");

        let max_cross_diff = r_lu
            .x
            .iter()
            .zip(r_gmres.x.iter())
            .map(|(x1, x2)| (x1 - x2).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_cross_diff < 1e-8,
            "DirectLU and GMRES+ILUT must agree tightly: max diff = {max_cross_diff:.3e}"
        );

        let max_err_vs_exact = r_lu
            .x
            .iter()
            .zip(u_exact.iter())
            .map(|(u, ue)| (u - ue).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err_vs_exact < 2e-2,
            "High-Pe FD solution should match analytical curve: max err = {max_err_vs_exact:.3e}"
        );
    }

    #[test]
    fn gmres_equilibration_handles_severely_scaled_nonsymmetric_system() {
        let mut trips = Vec::new();
        let scales = [1e6, 1e-3, 1e4, 1e-2, 1e5, 1.0, 1e3, 1e-4];
        let n = scales.len();
        for i in 0..n {
            trips.push((i as u32, i as u32, 4.0 * scales[i]));
            if i > 0 {
                trips.push((i as u32, (i - 1) as u32, -1.5 * scales[i]));
            }
            if i + 1 < n {
                trips.push((i as u32, (i + 1) as u32, -0.5 * scales[i]));
            }
        }
        let a = Csr::from_triplets(n, trips).unwrap();
        let x_true: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.5).collect();
        let mut rhs = vec![0.0; n];
        a.matvec(&x_true, &mut rhs);
        let cancel = AtomicBool::new(false);

        let (x, _iters, rel, ok, precond) =
            solve_gmres(&a, &rhs, None, 1e-10, 200, 10, &cancel).unwrap();
        assert!(ok, "GMRES must converge on scaled matrix (rel={rel:.3e}, precond={precond})");
        for i in 0..n {
            assert!(
                (x[i] - x_true[i]).abs() < 1e-8,
                "Scaled GMRES mismatch at {i}: {} vs {}",
                x[i],
                x_true[i]
            );
        }
    }

    #[test]
    fn nonsym_precond_falls_back_safely_on_zero_pivot() {
        // Matrix with zero diagonal at (0,0) forces ILUT and ILU0 to fail and fall back to Jacobi.
        let a = Csr::from_triplets(
            2,
            vec![(0, 0, 0.0), (0, 1, 2.0), (1, 0, 3.0), (1, 1, 1.0)],
        )
        .unwrap();
        let precond = NonSymPrecond::from_csr(&a, 1e-3, 10);
        assert_eq!(precond.label(), "Jacobi");
        let mut z = vec![0.0; 2];
        precond.apply(&[4.0, 2.0], &mut z);
        assert!(z.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn nonsym_router_honors_direct_ldlt_and_cg_diagnostics() {
        let (a, rhs, _) = build_advection_diffusion_1d(12, 5.0);
        let cancel = AtomicBool::new(false);

        let r_ldlt = solve_linear_nonsymmetric(
            LinearSolverKind::DirectLdlt,
            &a,
            &rhs,
            None,
            None,
            None,
            1e-10,
            200,
            &cancel,
        )
        .unwrap();
        assert!(r_ldlt.converged);
        assert_eq!(r_ldlt.solver_used, "DirectLU");
        assert!(r_ldlt.diagnostic.is_some());

        let r_cg = solve_linear_nonsymmetric(
            LinearSolverKind::IterativeCg,
            &a,
            &rhs,
            None,
            None,
            None,
            1e-10,
            200,
            &cancel,
        )
        .unwrap();
        assert!(r_cg.converged);
        assert!(r_cg.solver_used.starts_with("GMRES("));
        assert!(r_cg.diagnostic.is_some());
    }

    #[test]
    fn ilut_high_norm_row_retains_valid_lower_factors() {
        // Row 1 has large entries (1e6) so tau_i = tau * row_norm ≈ 1e3 >> |l_10| = 0.5.
        // Comparing wk.abs() <= tau_i BEFORE dividing by uk keeps l_10 = 0.5 intact.
        let a = Csr::from_triplets(
            2,
            vec![
                (0, 0, 1e6),
                (0, 1, 2e5),
                (1, 0, 5e5),
                (1, 1, 1e6),
            ],
        )
        .unwrap();
        let pre = IlutPrecond::factorize(&a, 1e-3, 10).expect("ILUT should succeed");
        assert_eq!(
            pre.l_row_ptr[2] - pre.l_row_ptr[1],
            1,
            "L factor entry for high-norm row must NOT be dropped"
        );
        assert!((pre.l_val[0] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn gmres_dirichlet_reduced_converges_with_large_prescribed_values_and_tiny_stiffness() {
        let cancel = AtomicBool::new(false);
        let scale = 1e-3;
        let a = Csr::from_triplets(
            4,
            vec![
                (0, 0, 2.0 * scale),
                (0, 1, -scale),
                (1, 0, -scale),
                (1, 1, 2.0 * scale),
                (1, 2, -scale),
                (2, 1, -scale),
                (2, 2, 2.0 * scale),
                (2, 3, -scale),
                (3, 2, -scale),
                (3, 3, 2.0 * scale),
            ],
        )
        .unwrap();
        let is_dir = [true, false, false, true];
        let dir_val = [293.0, 0.0, 0.0, 373.0];
        let rhs = [0.0, 0.01, -0.005, 0.0];
        let (x, _iters, _res, true_rel, converged, _lbl) = solve_gmres_dirichlet_reduced(
            &a,
            &rhs,
            &is_dir,
            &dir_val,
            None,
            1e-10,
            200,
            &cancel,
        )
        .unwrap();
        assert!(converged, "reduced GMRES must converge, true_rel={true_rel}");
        assert!(true_rel <= 1e-10);
        assert_eq!(x[0], 293.0);
        assert_eq!(x[3], 373.0);
    }

    #[test]
    fn auto_solves_badly_scaled_microscale_system_and_fails_closed_on_singular() {
        let cancel = AtomicBool::new(false);
        // Unit Dirichlet rows + 1e-20 interior block.
        let a = Csr::from_triplets(
            3,
            vec![
                (0, 0, 1.0),
                (1, 1, 2e-20),
                (1, 2, -1e-20),
                (2, 1, -1e-20),
                (2, 2, 2e-20),
            ],
        )
        .unwrap();
        let rhs = [0.0, 1e-20, 2e-20];
        let is_dir = [true, false, false];
        let dir_val = [5.0, 0.0, 0.0];
        let res = solve_linear_nonsymmetric(
            LinearSolverKind::Auto,
            &a,
            &rhs,
            Some(&is_dir),
            Some(&dir_val),
            None,
            1e-10,
            200,
            &cancel,
        )
        .unwrap();
        assert!(res.converged, "Auto must solve badly-scaled microscale system");
        assert!((res.x[0] - 5.0).abs() < 1e-12);
        assert!((res.x[1] - 4.0 / 3.0).abs() < 1e-9);
        assert!((res.x[2] - 5.0 / 3.0).abs() < 1e-9);

        // Truly singular system must NOT report converged in Auto mode.
        let sing = Csr::from_triplets(
            2,
            vec![(0, 0, 1.0), (0, 1, 2.0), (1, 0, 2.0), (1, 1, 4.0)],
        )
        .unwrap();
        let sing_res = solve_linear_nonsymmetric(
            LinearSolverKind::Auto,
            &sing,
            &[1.0, 3.0],
            None,
            None,
            None,
            1e-10,
            100,
            &cancel,
        );
        if let Ok(r) = sing_res {
            assert!(!r.converged, "truly singular inconsistent system must not converge");
        }
    }

    #[test]
    fn gmres_handles_tiny_rhs_without_norm_underflow() {
        let cancel = AtomicBool::new(false);
        let a = Csr::from_triplets(2, vec![(0, 0, 1.0), (1, 1, 1.0)]).unwrap();
        let rhs = [1e-170, 2e-170];
        let (x, _iters, rel, ok, _lbl) =
            solve_gmres(&a, &rhs, None, 1e-10, 50, DEFAULT_GMRES_RESTART, &cancel).unwrap();
        assert!(ok, "tiny RHS must converge, rel={rel}");
        assert!(x[0] != 0.0 && x[1] != 0.0, "tiny RHS must not underflow to zero");
        assert!((x[0] - 1e-170).abs() / 1e-170 < 1e-10);
        assert!((x[1] - 2e-170).abs() / 2e-170 < 1e-10);
    }

    #[test]
    fn nonsym_pure_dirichlet_driven_uses_lifted_rhs_norm() {
        let cancel = AtomicBool::new(false);
        // 3x3 non-symmetric system with zero RHS on free DOFs (1, 2), driven solely by Dirichlet DOF 0 = 10.0.
        // Row 1: -2*x0 + 4*x1 - 1*x2 = 0  => 4*x1 - x2 = 20
        // Row 2:  0*x0 - 1*x1 + 3*x2 = 0  => -x1 + 3*x2 = 0  => x1 = 60/11, x2 = 20/11
        let a = Csr::from_triplets(
            3,
            vec![
                (0, 0, 1.0),
                (0, 1, 0.5),
                (1, 0, -2.0),
                (1, 1, 4.0),
                (1, 2, -1.0),
                (2, 1, -1.0),
                (2, 2, 3.0),
            ],
        )
        .unwrap();
        let rhs = [0.0, 0.0, 0.0];
        let is_dir = [true, false, false];
        let dir_val = [10.0, 0.0, 0.0];
        for kind in [LinearSolverKind::DirectLu, LinearSolverKind::Gmres] {
            let res = solve_linear_nonsymmetric(
                kind,
                &a,
                &rhs,
                Some(&is_dir),
                Some(&dir_val),
                None,
                1e-10,
                100,
                &cancel,
            )
            .unwrap();
            assert!(res.converged, "{kind:?} should converge, rel={}", res.rel_residual);
            assert!(res.rel_residual <= 1e-10);
            assert!((res.x[0] - 10.0).abs() < 1e-12);
            assert!((res.x[1] - 60.0 / 11.0).abs() < 1e-9);
            assert!((res.x[2] - 20.0 / 11.0).abs() < 1e-9);
        }
    }
}


