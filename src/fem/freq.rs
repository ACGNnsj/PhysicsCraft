//! Frequency-domain harmonic response solver `(K - ω²M + iωC) û = f̂`
//! using Rayleigh damping `C = α_d M + β_d K` and complex 3×3 block-Jacobi BiCGSTAB.

use super::p2::{assemble_solid_p2_mass_triplets, assemble_solid_p2_system, compute_solid_p2_von_mises, uses_p2};
use super::*;

#[derive(Clone, Copy, Debug, Default)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };
    const ONE: Self = Self { re: 1.0, im: 0.0 };
    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    #[inline]
    fn div(self, o: Self) -> Self {
        let d = o.re * o.re + o.im * o.im;
        if d <= 1e-300 {
            Self::ZERO
        } else {
            Self::new((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)
        }
    }
    #[inline]
    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    #[inline]
    fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// Invert a 3×3 complex matrix via Gauss-Jordan with partial pivoting.
fn invert_3x3_complex(mut a: [[C64; 3]; 3]) -> [[C64; 3]; 3] {
    let mut inv = [[C64::ZERO; 3]; 3];
    for i in 0..3 {
        inv[i][i] = C64::ONE;
    }
    for col in 0..3 {
        let mut piv = col;
        let mut best = a[col][col].norm2();
        for r in (col + 1)..3 {
            let n2 = a[r][col].norm2();
            if n2 > best {
                best = n2;
                piv = r;
            }
        }
        if best <= 1e-300 {
            return [
                [C64::ONE, C64::ZERO, C64::ZERO],
                [C64::ZERO, C64::ONE, C64::ZERO],
                [C64::ZERO, C64::ZERO, C64::ONE],
            ];
        }
        if piv != col {
            a.swap(col, piv);
            inv.swap(col, piv);
        }
        let diag = a[col][col];
        for j in 0..3 {
            a[col][j] = a[col][j].div(diag);
            inv[col][j] = inv[col][j].div(diag);
        }
        for r in 0..3 {
            if r != col {
                let f = a[r][col];
                for j in 0..3 {
                    a[r][j] = a[r][j].sub(f.mul(a[col][j]));
                    inv[r][j] = inv[r][j].sub(f.mul(inv[col][j]));
                }
            }
        }
    }
    inv
}

fn cdot(a: &[C64], b: &[C64]) -> C64 {
    let mut s = C64::ZERO;
    for (x, y) in a.iter().zip(b.iter()) {
        s = s.add(x.conj().mul(*y));
    }
    s
}

fn cnorm(a: &[C64]) -> f64 {
    a.iter().map(|x| x.norm2()).sum::<f64>().sqrt()
}

/// Complex matrix-vector product `(A_re + i A_im) * x = y` using two real CSR matrices.
fn complex_matvec(a_re: &Csr, a_im: &Csr, x: &[C64], y: &mut [C64], tmp_re: &mut [f64], tmp_im: &mut [f64], xr: &mut [f64], xi: &mut [f64]) {
    let n = a_re.n;
    for i in 0..n {
        xr[i] = x[i].re;
        xi[i] = x[i].im;
    }
    // y_re = A_re * xr - A_im * xi
    // y_im = A_re * xi + A_im * xr
    a_re.matvec(xr, tmp_re);
    a_im.matvec(xi, tmp_im);
    for i in 0..n {
        y[i].re = tmp_re[i] - tmp_im[i];
    }
    a_re.matvec(xi, tmp_re);
    a_im.matvec(xr, tmp_im);
    for i in 0..n {
        y[i].im = tmp_re[i] + tmp_im[i];
    }
}

fn extract_complex_block3_precond(a_re: &Csr, a_im: &Csr, n_nodes: usize) -> Vec<[[C64; 3]; 3]> {
    let mut inv_blocks = Vec::with_capacity(n_nodes);
    for node in 0..n_nodes {
        let base = 3 * node;
        let mut blk = [[C64::ZERO; 3]; 3];
        for r in 0..3 {
            let row = base + r;
            for k in a_re.row_ptr[row]..a_re.row_ptr[row + 1] {
                let c = a_re.col_idx[k] as usize;
                if c >= base && c < base + 3 {
                    blk[r][c - base].re += a_re.values[k];
                }
            }
            for k in a_im.row_ptr[row]..a_im.row_ptr[row + 1] {
                let c = a_im.col_idx[k] as usize;
                if c >= base && c < base + 3 {
                    blk[r][c - base].im += a_im.values[k];
                }
            }
        }
        inv_blocks.push(invert_3x3_complex(blk));
    }
    inv_blocks
}

fn apply_complex_block3_precond(blocks: &[[[C64; 3]; 3]], r: &[C64], z: &mut [C64]) {
    for (node, blk) in blocks.iter().enumerate() {
        let base = 3 * node;
        let r0 = r[base];
        let r1 = r[base + 1];
        let r2 = r[base + 2];
        for c in 0..3 {
            z[base + c] = blk[c][0]
                .mul(r0)
                .add(blk[c][1].mul(r1))
                .add(blk[c][2].mul(r2));
        }
    }
}

/// Right-preconditioned complex BiCGSTAB for `(A_re + i A_im) x = b`.
#[allow(clippy::too_many_arguments)]
fn solve_complex_bicgstab(
    a_re: &Csr,
    a_im: &Csr,
    rhs: &[C64],
    blocks: &[[[C64; 3]; 3]],
    tol: f64,
    max_iter: u32,
    cancel: &AtomicBool,
) -> Result<(Vec<C64>, usize, f64, bool), String> {
    let n = a_re.n;
    let mut x = vec![C64::ZERO; n];
    let b_norm = cnorm(rhs);
    if b_norm <= 1e-30 {
        return Ok((x, 0, 0.0, true));
    }
    let mut r = rhs.to_vec();
    let r_hat = r.clone();
    let mut p = vec![C64::ZERO; n];
    let mut v = vec![C64::ZERO; n];
    let mut y = vec![C64::ZERO; n];
    let mut s = vec![C64::ZERO; n];
    let mut z = vec![C64::ZERO; n];
    let mut t = vec![C64::ZERO; n];
    let mut tmp_re = vec![0.0f64; n];
    let mut tmp_im = vec![0.0f64; n];
    let mut xr = vec![0.0f64; n];
    let mut xi = vec![0.0f64; n];

    let mut rho_prev = C64::ONE;
    let mut alpha = C64::ONE;
    let mut omega = C64::ONE;
    let mut rel = 1.0;

    let mut last_iter = 0usize;
    for iter in 1..=(max_iter as usize) {
        last_iter = iter;
        if iter % 32 == 0 && cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let rho = cdot(&r_hat, &r);
        if rho.norm2() <= 1e-300 {
            break;
        }
        if iter == 1 {
            p.copy_from_slice(&r);
        } else {
            let beta = rho.div(rho_prev).mul(alpha.div(omega));
            for i in 0..n {
                p[i] = r[i].add(beta.mul(p[i].sub(omega.mul(v[i]))));
            }
        }
        apply_complex_block3_precond(blocks, &p, &mut y);
        complex_matvec(a_re, a_im, &y, &mut v, &mut tmp_re, &mut tmp_im, &mut xr, &mut xi);
        let rhat_v = cdot(&r_hat, &v);
        if rhat_v.norm2() <= 1e-300 {
            break;
        }
        alpha = rho.div(rhat_v);
        for i in 0..n {
            s[i] = r[i].sub(alpha.mul(v[i]));
        }
        let s_norm = cnorm(&s);
        rel = s_norm / b_norm;
        if rel <= tol {
            for i in 0..n {
                x[i] = x[i].add(alpha.mul(y[i]));
            }
            return Ok((x, iter, rel, true));
        }
        apply_complex_block3_precond(blocks, &s, &mut z);
        complex_matvec(a_re, a_im, &z, &mut t, &mut tmp_re, &mut tmp_im, &mut xr, &mut xi);
        let t_dot_t = cdot(&t, &t);
        if t_dot_t.norm2() <= 1e-300 {
            for i in 0..n {
                x[i] = x[i].add(alpha.mul(y[i]));
            }
            break;
        }
        omega = cdot(&t, &s).div(t_dot_t);
        for i in 0..n {
            x[i] = x[i].add(alpha.mul(y[i])).add(omega.mul(z[i]));
            r[i] = s[i].sub(omega.mul(t[i]));
        }
        rel = cnorm(&r) / b_norm;
        if rel <= tol {
            return Ok((x, iter, rel, true));
        }
        if omega.norm2() <= 1e-300 {
            break;
        }
        rho_prev = rho;
    }
    Ok((x, last_iter, rel, rel <= tol))
}

/// Build frequency sweep samples [Hz] from `StudyConfig`.
pub(crate) fn parse_frequency_sweep(
    project: &Project,
    params: &HashMap<String, f64>,
) -> Result<(Vec<f64>, f64, f64), String> {
    let f_start = expr::eval(&project.study.freq_start_hz, params)
        .map_err(|e| format!("起始频率 f_start '{}': {e}", project.study.freq_start_hz))?;
    let f_end = expr::eval(&project.study.freq_end_hz, params)
        .map_err(|e| format!("终止频率 f_end '{}': {e}", project.study.freq_end_hz))?;
    if !f_start.is_finite() || !f_end.is_finite() || f_start < 0.0 || f_end < f_start {
        return Err(format!(
            "频率范围无效：需满足 0 ≤ f_start ≤ f_end（当前 [{f_start}, {f_end}] Hz）"
        ));
    }
    let alpha_d = expr::eval(&project.study.damping_alpha, params)
        .map_err(|e| format!("质量阻尼 α_d '{}': {e}", project.study.damping_alpha))?;
    let beta_d = expr::eval(&project.study.damping_beta, params)
        .map_err(|e| format!("刚度阻尼 β_d '{}': {e}", project.study.damping_beta))?;
    if !alpha_d.is_finite() || !beta_d.is_finite() || alpha_d < 0.0 || beta_d < 0.0 {
        return Err("瑞利阻尼系数 α_d 与 β_d 必须为非负有限数值".to_owned());
    }
    let steps = (project.study.freq_steps as usize).clamp(1, 200);
    let mut freqs = Vec::with_capacity(steps);
    if steps == 1 || (f_end - f_start).abs() < 1e-12 {
        freqs.push(f_start);
    } else if project.study.freq_log_scale && f_start > 0.0 {
        let log0 = f_start.ln();
        let log1 = f_end.ln();
        for i in 0..steps {
            let t = i as f64 / (steps - 1) as f64;
            freqs.push((log0 + t * (log1 - log0)).exp());
        }
    } else {
        for i in 0..steps {
            let t = i as f64 / (steps - 1) as f64;
            freqs.push(f_start + t * (f_end - f_start));
        }
    }
    Ok((freqs, alpha_d, beta_d))
}

/// Solve a frequency-domain harmonic response sweep for structural physics (P1 or P2).
pub fn solve_frequency_domain_cases(
    project: &Project,
    params: &HashMap<String, f64>,
    mesh: &Arc<MeshData>,
    features: &[ResolvedFeature],
    cancel: &AtomicBool,
    mut on_step: impl FnMut(usize, usize, Arc<CaseSolution>),
) -> Result<Vec<Arc<CaseSolution>>, String> {
    if !project.physics.kind.is_structural() {
        return Err("频域谐响应分析仅支持结构力学、热应力或电热力耦合。".to_owned());
    }
    if super::plasticity::has_plasticity(project, features, params)? {
        return Err("频域谐响应分析当前仅支持线弹性材料，请先关闭弹塑性本构".to_owned());
    }
    let (freqs, alpha_d, beta_d) = parse_frequency_sweep(project, params)?;
    let mat_exprs = parse_solid_materials(project)?;

    let (temp_opt, pot_opt) =
        solve_coupled_thermal_presolve(project, params, mesh, features, "频域谐响应", cancel)?;
    let temp_arc = temp_opt.map(Arc::new);
    let thermal_owned = if let Some(ref temp) = temp_arc {
        let t_ref = expr::eval(&project.physics.solid.ref_temperature, params)
            .map_err(|e| format!("参考温度 T_ref '{}': {e}", project.physics.solid.ref_temperature))?;
        let alpha_exprs = parse_solid_cte(project)?;
        Some((temp.as_slice(), t_ref, alpha_exprs))
    } else {
        None
    };
    let thermal_ref = thermal_owned.as_ref().map(|(t, tr, a)| (*t, *tr, a.as_slice()));

    let formulation = project.physics.solid.formulation;
    let p2_mode = uses_p2(project);
    let p2_thermal = thermal_owned.as_ref().map(|(_, tr, a)| (a.as_slice(), *tr));
    let (p2_opt, sys, m_trips_raw) = if p2_mode {
        let (p2, sys) = assemble_solid_p2_system(
            project,
            params,
            mesh,
            features,
            &mat_exprs,
            temp_arc.as_deref().map(Vec::as_slice),
            p2_thermal.as_ref(),
            cancel,
        )?;
        let m_trips = assemble_solid_p2_mass_triplets(project, params, mesh, features, &p2, cancel)?;
        (Some(p2), sys, m_trips)
    } else {
        let sys = assemble_solid_system(project, params, mesh, features, &mat_exprs, thermal_ref, cancel)?;
        let m_trips = assemble_solid_mass_triplets(project, params, mesh, features)?;
        (None, sys, m_trips)
    };
    let red_2d = if let Some(ref p2) = p2_opt {
        super::solid_2d::ExtrusionReduction::build_from_nodes_and_elements(
            formulation,
            &p2.nodes,
            &p2.tets10,
            &mesh.tet_domain,
        )?
    } else {
        super::solid_2d::ExtrusionReduction::build(formulation, mesh)?
    };
    let (k_triplets, m_triplets, rhs_base, is_dir, dir_val, n_nodes_sys) = if let Some(ref red) = red_2d {
        let (rd, rv) = red.remap_dirichlet_values(&sys.is_dirichlet, &sys.dir_value)?;
        (
            red.remap_triplets(&sys.triplets),
            red.remap_triplets(&m_trips_raw),
            red.remap_rhs(&sys.rhs),
            rd,
            rv,
            red.n_cols,
        )
    } else {
        let nn = p2_opt.as_ref().map(|p2| p2.nodes.len()).unwrap_or(mesh.nodes.len());
        (sys.triplets, m_trips_raw, sys.rhs, sys.is_dirichlet, sys.dir_value, nn)
    };

    let dof = 3 * n_nodes_sys;
    let tol = expr::eval(&project.study.tolerance, params)
        .unwrap_or(1e-6)
        .clamp(1e-10, 1e-2);
    let max_iter = project.study.max_iterations.clamp(200, 50_000);
    let dir_zero = vec![0.0f64; dof];
    let dir_count = is_dir.iter().filter(|&&d| d).count();
    let shared_features = Arc::new(features.to_vec());
    let total = freqs.len();
    let mut out = Vec::with_capacity(total);

    for (idx, &f_hz) in freqs.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED_MSG.to_owned());
        }
        let step_start = Instant::now();
        let omega = 2.0 * std::f64::consts::PI * f_hz;
        let w2 = omega * omega;

        let (a_re, a_im, rhs_c) = assemble_harmonic_step_system(
            dof,
            omega,
            w2,
            alpha_d,
            beta_d,
            &k_triplets,
            &m_triplets,
            &rhs_base,
            &is_dir,
            &dir_val,
        )?;
        let _ = &dir_zero;
        let blocks = extract_complex_block3_precond(&a_re, &a_im, n_nodes_sys);
        let (u_c, iters, rel_res, converged) =
            solve_complex_bicgstab(&a_re, &a_im, &rhs_c, &blocks, tol, max_iter, cancel)?;

        let n = mesh.nodes.len();
        let mut disp_re = Vec::with_capacity(n);
        let mut disp_im = Vec::with_capacity(n);
        let mut mag = Vec::with_capacity(n);
        for i in 0..n {
            let ci = red_2d.as_ref().map(|r| r.col_of_node[i]).unwrap_or(i);
            let ur = [u_c[3 * ci].re, u_c[3 * ci + 1].re, u_c[3 * ci + 2].re];
            let ui = [u_c[3 * ci].im, u_c[3 * ci + 1].im, u_c[3 * ci + 2].im];
            let m2 = ur[0] * ur[0] + ur[1] * ur[1] + ur[2] * ur[2]
                + ui[0] * ui[0] + ui[1] * ui[1] + ui[2] * ui[2];
            mag.push(m2.sqrt());
            disp_re.push(ur);
            disp_im.push(ui);
        }

        // Phase-invariant von Mises stress amplitude: sqrt(vm_re^2 + vm_im^2)
        let (vm_re, vm_im) = if let Some(p2) = &p2_opt {
            let ure_sys: Vec<f64> = u_c.iter().map(|c| c.re).collect();
            let uim_sys: Vec<f64> = u_c.iter().map(|c| c.im).collect();
            let (ure_full, uim_full) = if let Some(ref red) = red_2d {
                (red.prolong(&ure_sys), red.prolong(&uim_sys))
            } else {
                (ure_sys, uim_sys)
            };
            (
                compute_solid_p2_von_mises(
                    formulation,
                    mesh,
                    p2,
                    &ure_full,
                    &mat_exprs,
                    thermal_owned.as_ref().map(|(t, tr, a)| (*t, a.as_slice(), *tr)),
                    features,
                    params,
                )?,
                compute_solid_p2_von_mises(formulation, mesh, p2, &uim_full, &mat_exprs, None, features, params)?,
            )
        } else {
            (
                compute_solid_von_mises(project.physics.solid.formulation, mesh, &disp_re, &mat_exprs, thermal_ref, features, params)?,
                compute_solid_von_mises(project.physics.solid.formulation, mesh, &disp_im, &mat_exprs, None, features, params)?,
            )
        };
        let vm: Vec<f64> = vm_re
            .iter()
            .zip(vm_im.iter())
            .map(|(&a, &b)| a.hypot(b))
            .collect();

        let mut result = FieldResult::from_values(mag, project.physics.kind)?;
        result.displacement = Some(Arc::new(disp_re));
        result.displacement_imag = Some(Arc::new(disp_im));
        result.von_mises = Some(Arc::new(vm));
        result.temperature = temp_arc.clone();
        result.secondary_values = pot_opt.clone();
        result.frequency_hz = Some(f_hz);
        result.is_p2 = p2_opt.is_some();

        let stats = SolveStats {
            iterations: iters,
            final_rel_residual: rel_res,
            initial_residual: 1.0,
            time_ms: step_start.elapsed().as_secs_f64() * 1000.0,
            dof,
            nnz: a_re.values.len(),
            dirichlet_nodes: dir_count,
            converged,
            max_iterations: max_iter,
            external: false,
            ..Default::default()
        };
        let sol = Arc::new(CaseSolution {
            mesh: mesh.clone(),
            features: shared_features.clone(),
            result,
            stats,
            convergence: Vec::new(),
            param_value: Some(f_hz),
            param_values: Vec::new(),
            physics: project.physics.kind,
            case_label: format!("频率 {:.2} Hz", f_hz),
            step_index: None,
            step_label: None,
        });
        on_step(idx, total, sol.clone());
        out.push(sol);
    }

    Ok(out)
}

fn assemble_harmonic_step_system(
    dof: usize,
    omega: f64,
    w2: f64,
    alpha_d: f64,
    beta_d: f64,
    k_triplets: &[(u32, u32, f64)],
    m_triplets: &[(u32, u32, f64)],
    rhs_base: &[f64],
    is_dir: &[bool],
    dir_val: &[f64],
) -> Result<(Csr, Csr, Vec<C64>), String> {
    // Build A_re = K - ω² M
    let mut re_trips = Vec::with_capacity(k_triplets.len() + m_triplets.len());
    re_trips.extend_from_slice(k_triplets);
    for &(r, c, v) in m_triplets {
        re_trips.push((r, c, -w2 * v));
    }
    let mut a_re = Csr::from_triplets(dof, re_trips)?;
    let mut rhs_re = rhs_base.to_vec();
    a_re.apply_dirichlet(is_dir, dir_val, &mut rhs_re);

    // Build A_im = ω (α_d M + β_d K)
    let mut im_trips = Vec::with_capacity(k_triplets.len() + m_triplets.len() + dof);
    for i in 0..dof {
        im_trips.push((i as u32, i as u32, 0.0));
    }
    if omega > 0.0 {
        if beta_d > 0.0 {
            for &(r, c, v) in k_triplets {
                im_trips.push((r, c, omega * beta_d * v));
            }
        }
        if alpha_d > 0.0 {
            for &(r, c, v) in m_triplets {
                im_trips.push((r, c, omega * alpha_d * v));
            }
        }
    }
    let mut a_im = Csr::from_triplets(dof, im_trips)?;
    // Zero out Dirichlet rows and columns in A_im (Dirichlet value is real `dir_val`, imag 0).
    let mut rhs_im = vec![0.0f64; dof];
    for i in 0..dof {
        let start = a_im.row_ptr[i];
        let end = a_im.row_ptr[i + 1];
        if is_dir[i] {
            for k in start..end {
                a_im.values[k] = 0.0;
            }
            rhs_im[i] = 0.0;
        } else {
            let mut acc = 0.0;
            for k in start..end {
                let c = a_im.col_idx[k] as usize;
                if is_dir[c] {
                    acc += a_im.values[k] * dir_val[c];
                    a_im.values[k] = 0.0;
                }
            }
            rhs_im[i] -= acc;
        }
    }
    let rhs_c: Vec<C64> = (0..dof).map(|i| C64::new(rhs_re[i], rhs_im[i])).collect();
    Ok((a_re, a_im, rhs_c))
}
