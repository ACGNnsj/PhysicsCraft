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
}
