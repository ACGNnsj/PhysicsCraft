//! Persistent worker thread pool for parallel sparse matrix-vector products
//! and CSR ILU(0) preconditioner (zero external dependencies).

use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::Csr;

// ---------------------------------------------------------------------------
// Persistent Worker Thread Pool for Parallel SpMV
// ---------------------------------------------------------------------------

struct SpMvJob {
    row_ptr: usize, // *const usize as usize (Send + Sync safe across scoped barrier)
    col_idx: usize, // *const u32 as usize
    values: usize,  // *const f64 as usize
    x: usize,       // *const f64 as usize
    y: usize,       // *mut f64 as usize
    n_rows: usize,
    n_workers: usize,
    generation: u64,
}

struct PoolState {
    job: Option<SpMvJob>,
    generation: u64,
    remaining: usize,
}

pub(super) struct SpMvPool {
    n_workers: usize,
    state: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
}

impl SpMvPool {
    fn new(n_workers: usize) -> Self {
        let state = Arc::new((
            Mutex::new(PoolState {
                job: None,
                generation: 0,
                remaining: 0,
            }),
            Condvar::new(), // work_cv: wake workers
            Condvar::new(), // done_cv: wake caller
        ));

        for worker_id in 0..n_workers {
            let st = Arc::clone(&state);
            let _ = std::thread::Builder::new()
                .name(format!("physiccraft-spmv-{worker_id}"))
                .spawn(move || {
                    let mut last_gen = 0u64;
                    loop {
                        let job_slice = {
                            let mut guard = match st.0.lock() {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                            while guard.generation == last_gen {
                                guard = match st.1.wait(guard) {
                                    Ok(g) => g,
                                    Err(_) => return,
                                };
                            }
                            last_gen = guard.generation;
                            guard.job.as_ref().map(|j| {
                                (
                                    j.row_ptr,
                                    j.col_idx,
                                    j.values,
                                    j.x,
                                    j.y,
                                    j.n_rows,
                                    j.n_workers,
                                )
                            })
                        };

                        if let Some((rp, ci, va, xp, yp, n_rows, active_workers)) = job_slice {
                            if worker_id < active_workers {
                                let chunk = n_rows.div_ceil(active_workers);
                                let start = worker_id * chunk;
                                let end = (start + chunk).min(n_rows);
                                if start < end {
                                    // SAFETY: `execute_spmv` guarantees all backing slices live
                                    // until `remaining == 0`, and each worker writes strictly to
                                    // its own disjoint `[start..end)` range of `y`.
                                    unsafe {
                                        let row_ptr = rp as *const usize;
                                        let col_idx = ci as *const u32;
                                        let values = va as *const f64;
                                        let x = xp as *const f64;
                                        let y = yp as *mut f64;
                                        for i in start..end {
                                            let r0 = *row_ptr.add(i);
                                            let r1 = *row_ptr.add(i + 1);
                                            let mut sum = 0.0f64;
                                            for k in r0..r1 {
                                                let col = *col_idx.add(k) as usize;
                                                sum += *values.add(k) * *x.add(col);
                                            }
                                            *y.add(i) = sum;
                                        }
                                    }
                                }
                            }
                        }

                        if let Ok(mut guard) = st.0.lock() {
                            if guard.remaining > 0 {
                                guard.remaining -= 1;
                                if guard.remaining == 0 {
                                    st.2.notify_one();
                                }
                            }
                        }
                    }
                });
        }

        Self { n_workers, state }
    }

    pub(super) fn global() -> &'static Self {
        static POOL: OnceLock<SpMvPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let n = std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
                .clamp(1, 8);
            Self::new(n)
        })
    }

    pub(super) fn max_workers(&self) -> usize {
        self.n_workers
    }

    /// Execute parallel CSR SpMV `y = A * x` using `n_threads` workers from the
    /// persistent pool. Serializes concurrent callers via the pool mutex.
    pub(super) fn execute_spmv(&self, a: &Csr, x: &[f64], y: &mut [f64], n_threads: usize) {
        let active = n_threads.clamp(1, self.n_workers);
        if active <= 1 || a.n == 0 {
            for i in 0..a.n {
                let mut sum = 0.0;
                for k in a.row_ptr[i]..a.row_ptr[i + 1] {
                    sum += a.values[k] * x[a.col_idx[k] as usize];
                }
                y[i] = sum;
            }
            return;
        }
        assert!(x.len() >= a.n && y.len() >= a.n);

        // Serialize pool dispatch so `job` is never overwritten while workers run.
        static DISPATCH_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        let _dispatch_guard = DISPATCH_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let mut guard = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        let next_gen = guard.generation.wrapping_add(1).max(1);
        guard.generation = next_gen;
        guard.remaining = self.n_workers;
        guard.job = Some(SpMvJob {
            row_ptr: a.row_ptr.as_ptr() as usize,
            col_idx: a.col_idx.as_ptr() as usize,
            values: a.values.as_ptr() as usize,
            x: x.as_ptr() as usize,
            y: y.as_mut_ptr() as usize,
            n_rows: a.n,
            n_workers: active,
            generation: next_gen,
        });
        self.state.1.notify_all();
        while guard.remaining > 0 {
            guard = self.state.2.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard.job = None;
    }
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
        // Workspace mapping column -> index in `lu` for the current row.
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
        // Forward solve: L y = r (L has unit diagonal)
        for i in 0..self.n {
            let mut sum = r[i];
            for k in self.row_ptr[i]..self.diag[i] {
                sum -= self.lu[k] * z[self.col_idx[k] as usize];
            }
            z[i] = sum;
        }
        // Backward solve: U z = y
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
/// diagonal Jacobi when a matrix has zero/near-zero pivots (e.g., saddle-point
/// systems without sufficient pressure stabilization).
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
