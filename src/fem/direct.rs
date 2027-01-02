//! Sparse symmetric direct solver using Reverse Cuthill-McKee (RCM) ordering
//! and Skyline (Profile) LDLᵀ factorization.
//!
//! Designed for small-to-medium 3D FEM systems (up to ~10,000 DOFs) where
//! ill-conditioning, high contrast materials, near-incompressible elasticity,
//! or shift-invert / coupled problems slow down iterative Krylov solvers.

use super::{Csr, CANCELLED_MSG};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};

/// Maximum skyline storage entries (~64M f64 ≈ 512 MB) before refusing direct factorization.
const MAX_SKYLINE_ENTRIES: usize = 64_000_000;

/// Maximum banded LU storage entries (~64M f64 ≈ 512 MB) before refusing direct factorization.
pub(super) const MAX_BAND_LU_ENTRIES: usize = 64_000_000;

/// Typed error returned by non-symmetric RCM + banded LU direct solver.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum DirectLuError {
    MemoryLimit {
        needed: usize,
        limit: usize,
        dof: usize,
        half_bw: usize,
    },
    Singular {
        row: usize,
        pivot_abs: f64,
    },
    InvalidInput(String),
    Cancelled,
}

impl std::fmt::Display for DirectLuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DirectLuError::MemoryLimit {
                needed,
                limit,
                dof,
                half_bw,
            } => write!(
                f,
                "非对称稀疏直接求解器 LU 所需带状存储过大（条目 {needed} > 上限 {limit}，自由度 {dof}，半带宽 {half_bw}）；请改用 GMRES + ILUT 迭代求解器"
            ),
            DirectLuError::Singular { row, pivot_abs } => write!(
                f,
                "非对称稀疏直接求解器 LU 遇到奇异或近零主元（行 {row}，|U_ii| = {pivot_abs:.3e}）；请检查边界约束是否充分"
            ),
            DirectLuError::InvalidInput(msg) => f.write_str(msg),
            DirectLuError::Cancelled => f.write_str(CANCELLED_MSG),
        }
    }
}

/// Compute a Reverse Cuthill-McKee (RCM) permutation for an undirected adjacency list
/// of size `n`. Returns `perm` where `perm[new_idx] = old_idx`.
pub fn rcm_ordering(adj: &[Vec<usize>]) -> Vec<usize> {
    let n = adj.len();
    if n == 0 {
        return Vec::new();
    }
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);

    // Pre-sort each node's neighbor list by ascending degree for CM traversal.
    let mut sorted_adj: Vec<Vec<usize>> = adj
        .iter()
        .map(|nbrs| {
            let mut v = nbrs.clone();
            v.sort_unstable_by_key(|&u| (adj[u].len(), u));
            v
        })
        .collect();

    // Process every connected component starting from a pseudo-peripheral node.
    let mut start_candidates: Vec<usize> = (0..n).collect();
    start_candidates.sort_unstable_by_key(|&u| (adj[u].len(), u));

    let mut queue = VecDeque::new();
    for &seed in &start_candidates {
        if visited[seed] {
            continue;
        }
        // Simple pseudo-peripheral refinement (2 BFS hops).
        let start = find_pseudo_peripheral(seed, &sorted_adj, &visited);
        visited[start] = true;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            order.push(u);
            for &v in &sorted_adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
    }
    // Clear unused warning if any
    let _ = &mut sorted_adj;

    // Reverse to obtain RCM (reduces profile / envelope).
    order.reverse();
    order
}

fn find_pseudo_peripheral(seed: usize, adj: &[Vec<usize>], global_visited: &[bool]) -> usize {
    let n = adj.len();
    let mut current = seed;
    let mut best_depth = 0usize;
    let mut dist = vec![usize::MAX; n];
    let mut touched = Vec::new();
    let mut queue = VecDeque::new();

    for _ in 0..3 {
        for &u in &touched {
            dist[u] = usize::MAX;
        }
        touched.clear();
        queue.clear();

        dist[current] = 0;
        touched.push(current);
        queue.push_back(current);
        let mut max_d = 0usize;
        let mut farthest = current;

        while let Some(u) = queue.pop_front() {
            let du = dist[u];
            if du > max_d || (du == max_d && adj[u].len() < adj[farthest].len()) {
                max_d = du;
                farthest = u;
            }
            for &v in &adj[u] {
                if !global_visited[v] && dist[v] == usize::MAX {
                    dist[v] = du + 1;
                    touched.push(v);
                    queue.push_back(v);
                }
            }
        }
        if max_d > best_depth {
            best_depth = max_d;
            current = farthest;
        } else {
            break;
        }
    }
    current
}

/// Solve a symmetric linear system `A x = rhs` directly via RCM ordering + Skyline LDLᵀ.
///
/// `A` should already have symmetric Dirichlet elimination applied (or `is_dirichlet`
/// marks fixed DOFs whose values are set from `dir_value`). Works for both SPD and
/// symmetric indefinite systems.
pub(super) fn solve_direct_ldlt(
    a: &Csr,
    rhs: &[f64],
    is_dirichlet: &[bool],
    dir_value: &[f64],
    cancel: &AtomicBool,
) -> Result<Vec<f64>, String> {
    let n_total = a.n;
    if rhs.len() != n_total || is_dirichlet.len() != n_total || dir_value.len() != n_total {
        return Err("直接求解器输入维度不匹配".to_owned());
    }
    if n_total == 0 {
        return Ok(Vec::new());
    }

    // Extract active (non-Dirichlet) DOFs.
    let mut active_to_global = Vec::with_capacity(n_total);
    let mut global_to_active = vec![usize::MAX; n_total];
    for i in 0..n_total {
        if !is_dirichlet[i] {
            global_to_active[i] = active_to_global.len();
            active_to_global.push(i);
        }
    }
    let m = active_to_global.len();
    let mut x_global = vec![0.0f64; n_total];
    for i in 0..n_total {
        if is_dirichlet[i] {
            x_global[i] = dir_value[i];
        }
    }
    if m == 0 {
        return Ok(x_global);
    }

    // Build symmetric adjacency list on active DOFs.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (ai, &gi) in active_to_global.iter().enumerate() {
        let start = a.row_ptr[gi];
        let end = a.row_ptr[gi + 1];
        for k in start..end {
            let gj = a.col_idx[k] as usize;
            if gj == gi || a.values[k] == 0.0 {
                continue;
            }
            let aj = global_to_active[gj];
            if aj != usize::MAX {
                adj[ai].push(aj);
            }
        }
    }
    // Symmetrize adjacency just in case of structural asymmetry.
    for i in 0..m {
        let nbrs = adj[i].clone();
        for j in nbrs {
            if !adj[j].contains(&i) {
                adj[j].push(i);
            }
        }
    }

    if cancel.load(Ordering::Relaxed) {
        return Err(CANCELLED_MSG.to_owned());
    }
    // RCM permutation: perm[new] = old_active, inv_perm[old_active] = new.
    let perm = rcm_ordering(&adj);
    if cancel.load(Ordering::Relaxed) {
        return Err(CANCELLED_MSG.to_owned());
    }
    let mut inv_perm = vec![0usize; m];
    for (new_i, &old_i) in perm.iter().enumerate() {
        inv_perm[old_i] = new_i;
    }

    // Compute skyline profile: for each row i (in permuted order), first_col[i] is
    // the smallest column index j <= i with a nonzero entry in row i.
    let mut first_col: Vec<usize> = (0..m).collect();
    for (new_i, &old_i) in perm.iter().enumerate() {
        let gi = active_to_global[old_i];
        for k in a.row_ptr[gi]..a.row_ptr[gi + 1] {
            let gj = a.col_idx[k] as usize;
            if a.values[k] == 0.0 {
                continue;
            }
            let old_j = global_to_active[gj];
            if old_j == usize::MAX {
                continue;
            }
            let new_j = inv_perm[old_j];
            if new_j < new_i && new_j < first_col[new_i] {
                first_col[new_i] = new_j;
            } else if new_i < new_j && new_i < first_col[new_j] {
                first_col[new_j] = new_i;
            }
        }
    }

    // Build profile offsets (storing strictly lower-triangular entries j in [first_col[i]..i]).
    let mut row_off = Vec::with_capacity(m + 1);
    row_off.push(0usize);
    let mut total_sky = 0usize;
    for i in 0..m {
        let len = i - first_col[i];
        total_sky = total_sky
            .checked_add(len)
            .ok_or_else(|| "直接求解器 Skyline 存储溢出".to_owned())?;
        if total_sky > MAX_SKYLINE_ENTRIES {
            return Err(format!(
                "稀疏直接求解器所需填充过大（Skyline 轮廓 {total_sky} > {MAX_SKYLINE_ENTRIES}，自由度 {m}）；请改用迭代求解器（CG / BiCGSTAB）"
            ));
        }
        row_off.push(total_sky);
    }

    // Populate lower triangle `sky` and diagonal `diag`, plus permuted RHS `b`.
    let mut sky = vec![0.0f64; total_sky];
    let mut diag = vec![0.0f64; m];
    let mut b = vec![0.0f64; m];
    let mut max_diag = 0.0f64;

    for (new_i, &old_i) in perm.iter().enumerate() {
        let gi = active_to_global[old_i];
        let mut bi = rhs[gi];
        for k in a.row_ptr[gi]..a.row_ptr[gi + 1] {
            let gj = a.col_idx[k] as usize;
            let val = a.values[k];
            if val == 0.0 {
                continue;
            }
            if is_dirichlet[gj] {
                // If matrix was not pre-eliminated, subtract Dirichlet contribution.
                bi -= val * dir_value[gj];
                continue;
            }
            let old_j = global_to_active[gj];
            let new_j = inv_perm[old_j];
            if new_j == new_i {
                diag[new_i] += val;
            } else if new_j < new_i {
                let idx = row_off[new_i] + (new_j - first_col[new_i]);
                sky[idx] += val;
            }
        }
        b[new_i] = bi;
        max_diag = max_diag.max(diag[new_i].abs());
    }

    let pivot_tol = (1e-18 * max_diag).max(f64::MIN_POSITIVE * 1e6);

    // In-place Skyline LDLᵀ factorization:
    // After row i completes:
    //   diag[i] = D_i
    //   sky[row_off[i] + (j - first_col[i])] = L_{i, j}  for j in first_col[i]..i
    // Using temporary work vector w[j] = L_{i, j} * D_j for fast inner products.
    let mut w = vec![0.0f64; m];
    for i in 0..m {
        if i & 63 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let fi = first_col[i];
        let off_i = row_off[i];
        for j in fi..i {
            let fj = first_col[j];
            let start_k = fi.max(fj);
            let mut sum = sky[off_i + (j - fi)];
            if start_k < j {
                let off_j = row_off[j];
                let slice_j = &sky[off_j + (start_k - fj)..off_j + (j - fj)];
                let slice_w = &w[start_k..j];
                for (ljk, &wik) in slice_j.iter().zip(slice_w.iter()) {
                    sum -= ljk * wik;
                }
            }
            w[j] = sum;
            sky[off_i + (j - fi)] = sum / diag[j];
        }
        let mut d_i = diag[i];
        for j in fi..i {
            let l_ij = sky[off_i + (j - fi)];
            d_i -= l_ij * w[j];
        }
        if !d_i.is_finite() || d_i.abs() <= pivot_tol {
            return Err(format!(
                "稀疏直接求解器 LDLᵀ 遇到奇异或近零主元（行 {i}，|D_ii| = {:.3e}）；请检查边界约束是否充分",
                d_i.abs()
            ));
        }
        diag[i] = d_i;
    }

    // Forward substitution: L y = b
    for i in 0..m {
        if i & 255 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let fi = first_col[i];
        if fi < i {
            let off_i = row_off[i];
            let mut sum = b[i];
            let slice_i = &sky[off_i..off_i + (i - fi)];
            for (k, &l_ij) in slice_i.iter().enumerate() {
                sum -= l_ij * b[fi + k];
            }
            b[i] = sum;
        }
    }

    // Diagonal scaling: D z = y
    for i in 0..m {
        b[i] /= diag[i];
    }

    // Backward substitution: Lᵀ x = z
    for i in (0..m).rev() {
        if i & 255 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let fi = first_col[i];
        if fi < i {
            let xi = b[i];
            let off_i = row_off[i];
            let slice_i = &sky[off_i..off_i + (i - fi)];
            for (k, &l_ij) in slice_i.iter().enumerate() {
                b[fi + k] -= l_ij * xi;
            }
        }
    }

    // Scatter back to global ordering.
    for (new_i, &old_i) in perm.iter().enumerate() {
        let gi = active_to_global[old_i];
        x_global[gi] = b[new_i];
    }

    Ok(x_global)
}

/// Solve a general non-symmetric linear system `A x = rhs` directly via RCM ordering
/// on the symmetrized graph `A + A^T` and banded LU factorization with partial pivoting.
///
/// Marks fixed DOFs with `is_dirichlet[i] == true` whose values come from `dir_value[i]`.
pub(super) fn solve_direct_lu(
    a: &Csr,
    rhs: &[f64],
    is_dirichlet: &[bool],
    dir_value: &[f64],
    cancel: &AtomicBool,
) -> Result<Vec<f64>, DirectLuError> {
    solve_direct_lu_with_limit(a, rhs, is_dirichlet, dir_value, MAX_BAND_LU_ENTRIES, cancel)
}

/// Solve a pre-eliminated non-symmetric linear system `A x = rhs` directly via RCM + banded LU.
pub(super) fn solve_direct_lu_active(
    a: &Csr,
    rhs: &[f64],
    cancel: &AtomicBool,
) -> Result<Vec<f64>, DirectLuError> {
    solve_direct_lu_active_with_limit(a, rhs, MAX_BAND_LU_ENTRIES, cancel)
}

/// Configurable-memory-limit variant of `solve_direct_lu` (used for testing memory-cap fallback).
pub(super) fn solve_direct_lu_with_limit(
    a: &Csr,
    rhs: &[f64],
    is_dirichlet: &[bool],
    dir_value: &[f64],
    max_entries: usize,
    cancel: &AtomicBool,
) -> Result<Vec<f64>, DirectLuError> {
    let n_total = a.n;
    if rhs.len() != n_total || is_dirichlet.len() != n_total || dir_value.len() != n_total {
        return Err(DirectLuError::InvalidInput(
            "非对称直接求解器输入维度不匹配".to_owned(),
        ));
    }
    if n_total == 0 {
        return Ok(Vec::new());
    }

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
        return Ok(x_global);
    }

    // Build reduced CSR on active DOFs and subtract Dirichlet contributions from RHS.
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
    // Ensure every active row has a diagonal index placeholder (even if zero, for pivoting).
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

    let x_active = solve_direct_lu_active_with_limit(&red_csr, &red_rhs, max_entries, cancel)?;
    for (ai, &gi) in active_to_global.iter().enumerate() {
        x_global[gi] = x_active[ai];
    }
    Ok(x_global)
}

struct BandedLuSystem {
    m: usize,
    kl: usize,
    klku: usize,
    ldab: usize,
    perm: Vec<usize>,
    ab: Vec<f64>,
    b: Vec<f64>,
    col_scales: Vec<f64>,
}

fn assemble_rcm_band(
    a: &Csr,
    rhs: &[f64],
    max_entries: usize,
    cancel: &AtomicBool,
) -> Result<BandedLuSystem, DirectLuError> {
    let m = a.n;
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    for i in 0..m {
        for k in a.row_ptr[i]..a.row_ptr[i + 1] {
            let j = a.col_idx[k] as usize;
            if j != i && a.values[k] != 0.0 {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let perm = rcm_ordering(&adj);
    if cancel.load(Ordering::Relaxed) {
        return Err(DirectLuError::Cancelled);
    }
    let mut inv_perm = vec![0usize; m];
    for (new_i, &old_i) in perm.iter().enumerate() {
        inv_perm[old_i] = new_i;
    }

    let mut kl = 0usize;
    let mut ku = 0usize;
    for (new_i, &old_i) in perm.iter().enumerate() {
        for k in a.row_ptr[old_i]..a.row_ptr[old_i + 1] {
            if a.values[k] == 0.0 {
                continue;
            }
            let new_j = inv_perm[a.col_idx[k] as usize];
            if new_i > new_j {
                kl = kl.max(new_i - new_j);
            } else if new_j > new_i {
                ku = ku.max(new_j - new_i);
            }
        }
    }

    let half_bw = kl.max(ku);
    let ldab = (2usize)
        .checked_mul(kl)
        .and_then(|v| v.checked_add(ku))
        .and_then(|v| v.checked_add(1))
        .ok_or(DirectLuError::MemoryLimit {
            needed: usize::MAX,
            limit: max_entries,
            dof: m,
            half_bw,
        })?;
    let total_entries = ldab.checked_mul(m).ok_or(DirectLuError::MemoryLimit {
        needed: usize::MAX,
        limit: max_entries,
        dof: m,
        half_bw,
    })?;
    if total_entries > max_entries {
        return Err(DirectLuError::MemoryLimit {
            needed: total_entries,
            limit: max_entries,
            dof: m,
            half_bw,
        });
    }

    // Column-major band storage (LAPACK DGBTRF convention):
    // Entry (i, j) with -(kl + ku) <= i - j <= kl is stored at ab[j * ldab + (kl + ku + i - j)].
    let klku = kl + ku;
    let mut ab = vec![0.0f64; total_entries];
    let mut b = vec![0.0f64; m];
    let mut col_scales = vec![0.0f64; m];
    let mut row_scales = vec![0.0f64; m];
    let mut max_abs = 0.0f64;

    for (new_i, &old_i) in perm.iter().enumerate() {
        b[new_i] = rhs[old_i];
        for k in a.row_ptr[old_i]..a.row_ptr[old_i + 1] {
            let val = a.values[k];
            if val == 0.0 {
                continue;
            }
            let new_j = inv_perm[a.col_idx[k] as usize];
            let slot = klku + new_i - new_j;
            ab[new_j * ldab + slot] += val;
            let av = ab[new_j * ldab + slot].abs();
            if av > col_scales[new_j] {
                col_scales[new_j] = av;
            }
            if av > row_scales[new_i] {
                row_scales[new_i] = av;
            }
            if av > max_abs {
                max_abs = av;
            }
        }
    }

    if !max_abs.is_finite() || max_abs == 0.0 {
        return Err(DirectLuError::Singular {
            row: 0,
            pivot_abs: 0.0,
        });
    }
    for j in 0..m {
        if col_scales[j] == 0.0 {
            col_scales[j] = row_scales[j];
        }
    }

    Ok(BandedLuSystem {
        m,
        kl,
        klku,
        ldab,
        perm,
        ab,
        b,
        col_scales,
    })
}

fn column_pivot_tol(col_scale: f64) -> f64 {
    (1e-15 * col_scale).max(f64::MIN_POSITIVE * 1e6)
}

fn factorize_banded_lu(
    sys: &mut BandedLuSystem,
    cancel: &AtomicBool,
) -> Result<Vec<usize>, DirectLuError> {
    let m = sys.m;
    let kl = sys.kl;
    let klku = sys.klku;
    let ldab = sys.ldab;
    let mut ipiv = vec![0usize; m];

    for j in 0..m {
        if j & 63 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(DirectLuError::Cancelled);
        }
        let i_max = (j + kl).min(m - 1);
        let j_base = j * ldab;
        let pivot_tol = column_pivot_tol(sys.col_scales[j]);

        let mut piv_row = j;
        let mut piv_abs = sys.ab[j_base + klku].abs();
        for i in (j + 1)..=i_max {
            let av = sys.ab[j_base + (klku + i - j)].abs();
            if av > piv_abs {
                piv_abs = av;
                piv_row = i;
            }
        }
        let piv_val = sys.ab[j_base + (klku + piv_row - j)];
        if !piv_val.is_finite() || piv_abs <= pivot_tol {
            return Err(DirectLuError::Singular {
                row: j,
                pivot_abs: piv_abs,
            });
        }
        ipiv[j] = piv_row;

        let c_max = (j + klku).min(m - 1);
        if piv_row != j {
            for c in j..=c_max {
                let c_base = c * ldab;
                let idx_j = c_base + (klku + j - c);
                let idx_p = c_base + (klku + piv_row - c);
                sys.ab.swap(idx_j, idx_p);
            }
        }

        let inv_piv = 1.0 / sys.ab[j_base + klku];
        for i in (j + 1)..=i_max {
            let l_idx = j_base + (klku + i - j);
            let l_ij = sys.ab[l_idx] * inv_piv;
            sys.ab[l_idx] = l_ij;
            if l_ij == 0.0 {
                continue;
            }
            for c in (j + 1)..=c_max {
                let c_base = c * ldab;
                let u_jc = sys.ab[c_base + (klku + j - c)];
                if u_jc != 0.0 {
                    sys.ab[c_base + (klku + i - c)] -= l_ij * u_jc;
                }
            }
        }
    }
    Ok(ipiv)
}

fn solve_banded_lu_triangular(
    sys: &mut BandedLuSystem,
    ipiv: &[usize],
    cancel: &AtomicBool,
) -> Result<Vec<f64>, DirectLuError> {
    let m = sys.m;
    let kl = sys.kl;
    let klku = sys.klku;
    let ldab = sys.ldab;

    // Forward substitution: P L y = b.
    for j in 0..m {
        if j & 255 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(DirectLuError::Cancelled);
        }
        let p = ipiv[j];
        if p != j {
            sys.b.swap(j, p);
        }
        let yj = sys.b[j];
        if yj != 0.0 {
            let i_max = (j + kl).min(m - 1);
            let j_base = j * ldab;
            for i in (j + 1)..=i_max {
                sys.b[i] -= sys.ab[j_base + (klku + i - j)] * yj;
            }
        }
    }

    // Back substitution: U x = y.
    for i in (0..m).rev() {
        if i & 255 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(DirectLuError::Cancelled);
        }
        let c_max = (i + klku).min(m - 1);
        let mut sum = sys.b[i];
        for c in (i + 1)..=c_max {
            let u_ic = sys.ab[c * ldab + (klku + i - c)];
            sum -= u_ic * sys.b[c];
        }
        let diag_val = sys.ab[i * ldab + klku];
        let pivot_tol = column_pivot_tol(sys.col_scales[i]);
        if !diag_val.is_finite() || diag_val.abs() <= pivot_tol {
            return Err(DirectLuError::Singular {
                row: i,
                pivot_abs: diag_val.abs(),
            });
        }
        sys.b[i] = sum / diag_val;
    }

    let mut x = vec![0.0f64; m];
    for (new_i, &old_i) in sys.perm.iter().enumerate() {
        x[old_i] = sys.b[new_i];
    }
    Ok(x)
}

/// Core non-symmetric RCM + LAPACK-style banded LU (`DGBTRF`/`DGBTRS`) with partial pivoting.
pub(super) fn solve_direct_lu_active_with_limit(
    a: &Csr,
    rhs: &[f64],
    max_entries: usize,
    cancel: &AtomicBool,
) -> Result<Vec<f64>, DirectLuError> {
    let m = a.n;
    if rhs.len() != m {
        return Err(DirectLuError::InvalidInput(
            "非对称直接求解器输入维度不匹配".to_owned(),
        ));
    }
    if m == 0 {
        return Ok(Vec::new());
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(DirectLuError::Cancelled);
    }

    let mut sys = assemble_rcm_band(a, rhs, max_entries, cancel)?;
    let ipiv = factorize_banded_lu(&mut sys, cancel)?;
    solve_banded_lu_triangular(&mut sys, &ipiv, cancel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_ldlt_solves_spd_and_indefinite_systems_accurately() {
        // 1. Symmetric positive definite 5x5 tridiagonal + corner coupling
        let trips = vec![
            (0, 0, 4.0), (0, 1, -1.0), (0, 4, 0.5),
            (1, 0, -1.0), (1, 1, 4.0), (1, 2, -1.0),
            (2, 1, -1.0), (2, 2, 4.0), (2, 3, -1.0),
            (3, 2, -1.0), (3, 3, 4.0), (3, 4, -1.0),
            (4, 0, 0.5), (4, 3, -1.0), (4, 4, 4.0),
        ];
        let a = Csr::from_triplets(5, trips).unwrap();
        let x_true = [1.0, -2.0, 3.5, 0.25, -1.5];
        let mut rhs = vec![0.0; 5];
        a.matvec(&x_true, &mut rhs);
        let is_dir = [true, false, false, false, false];
        let dir_val = [x_true[0], 0.0, 0.0, 0.0, 0.0];
        let cancel = AtomicBool::new(false);
        let x_sol = solve_direct_ldlt(&a, &rhs, &is_dir, &dir_val, &cancel).unwrap();
        for i in 0..5 {
            assert!(
                (x_sol[i] - x_true[i]).abs() < 1e-12,
                "SPD mismatch at {i}: {} vs {}",
                x_sol[i],
                x_true[i]
            );
        }

        // 2. Symmetric indefinite 4x4 system (negative & positive eigenvalues)
        let ind_trips = vec![
            (0, 0, 2.0), (0, 1, 3.0), (0, 2, -1.0),
            (1, 0, 3.0), (1, 1, -1.0), (1, 3, 2.0),
            (2, 0, -1.0), (2, 2, -4.0), (2, 3, 1.0),
            (3, 1, 2.0), (3, 2, 1.0), (3, 3, 5.0),
        ];
        let a_ind = Csr::from_triplets(4, ind_trips).unwrap();
        let x_ind_true = [2.0, -1.0, 0.5, 3.0];
        let mut rhs_ind = vec![0.0; 4];
        a_ind.matvec(&x_ind_true, &mut rhs_ind);
        let x_ind_sol = solve_direct_ldlt(&a_ind, &rhs_ind, &[false; 4], &[0.0; 4], &cancel).unwrap();
        for i in 0..4 {
            assert!(
                (x_ind_sol[i] - x_ind_true[i]).abs() < 1e-12,
                "Indefinite mismatch at {i}: {} vs {}",
                x_ind_sol[i],
                x_ind_true[i]
            );
        }
    }

    #[test]
    fn rcm_reduces_bandwidth_on_scrambled_chain() {
        let n = 20;
        // Scrambled indices of a 1D chain
        let map: Vec<usize> = (0..n).map(|i| (i * 7 + 3) % n).collect();
        let mut adj = vec![Vec::new(); n];
        for i in 0..(n - 1) {
            let u = map[i];
            let v = map[i + 1];
            adj[u].push(v);
            adj[v].push(u);
        }
        let perm = rcm_ordering(&adj);
        let mut inv = vec![0; n];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv[old_i] = new_i;
        }
        let max_bw = (0..n)
            .flat_map(|u| adj[u].iter().map(|&v| inv[u].abs_diff(inv[v])).collect::<Vec<_>>().into_iter())
            .max()
            .unwrap_or(0);
        assert_eq!(max_bw, 1, "RCM on a chain must yield exact bandwidth 1");
    }

    #[test]
    fn direct_lu_handles_partial_pivoting_zero_diagonal_and_dirichlet() {
        // Non-symmetric 4x4 with zero diagonal entries requiring row swaps:
        // [ 0  2  0  0 ]
        // [ 3  0 -1  0 ]
        // [ 0  1  0  4 ]
        // [ 0  0  5  1 ]
        let trips = vec![
            (0, 0, 0.0),
            (0, 1, 2.0),
            (1, 0, 3.0),
            (1, 1, 0.0),
            (1, 2, -1.0),
            (2, 1, 1.0),
            (2, 2, 0.0),
            (2, 3, 4.0),
            (3, 2, 5.0),
            (3, 3, 1.0),
        ];
        let a = Csr::from_triplets(4, trips).unwrap();
        let x_true = [1.5, -2.0, 0.75, 3.0];
        let mut rhs = vec![0.0; 4];
        a.matvec(&x_true, &mut rhs);
        let cancel = AtomicBool::new(false);

        let x_active = solve_direct_lu_active(&a, &rhs, &cancel).unwrap();
        for i in 0..4 {
            assert!(
                (x_active[i] - x_true[i]).abs() < 1e-12,
                "Active LU mismatch at {i}: {} vs {}",
                x_active[i],
                x_true[i]
            );
        }

        // Also test with Dirichlet elimination on row 0.
        let is_dir = [true, false, false, false];
        let dir_val = [x_true[0], 0.0, 0.0, 0.0];
        let x_dir = solve_direct_lu(&a, &rhs, &is_dir, &dir_val, &cancel).unwrap();
        for i in 0..4 {
            assert!(
                (x_dir[i] - x_true[i]).abs() < 1e-12,
                "Dirichlet LU mismatch at {i}: {} vs {}",
                x_dir[i],
                x_true[i]
            );
        }
    }

    #[test]
    fn direct_lu_fails_closed_on_singular_and_memory_limit() {
        let cancel = AtomicBool::new(false);
        // Singular matrix: row 1 == 2 * row 0.
        let sing = Csr::from_triplets(
            3,
            vec![
                (0, 0, 1.0),
                (0, 1, 2.0),
                (1, 0, 2.0),
                (1, 1, 4.0),
                (2, 2, 3.0),
            ],
        )
        .unwrap();
        let err = solve_direct_lu_active(&sing, &[1.0, 2.0, 3.0], &cancel).unwrap_err();
        assert!(
            matches!(err, DirectLuError::Singular { .. }),
            "expected Singular error, got {err:?}"
        );

        // Memory-limit check with tiny cap.
        let a = Csr::from_triplets(
            5,
            vec![
                (0, 0, 4.0), (0, 1, -1.0), (0, 4, 0.5),
                (1, 0, -2.0), (1, 1, 4.0), (1, 2, -1.0),
                (2, 1, -2.0), (2, 2, 4.0), (2, 3, -1.0),
                (3, 2, -2.0), (3, 3, 4.0), (3, 4, -1.0),
                (4, 0, 0.25), (4, 3, -2.0), (4, 4, 4.0),
            ],
        )
        .unwrap();
        let mem_err = solve_direct_lu_active_with_limit(&a, &[1.0; 5], 8, &cancel).unwrap_err();
        assert!(
            matches!(mem_err, DirectLuError::MemoryLimit { .. }),
            "expected MemoryLimit error, got {mem_err:?}"
        );
    }
}
