//! ElmerSolver process runner, log parser, and VTU result loader.

use super::*;

/// Parse one line of ElmerSolver's stdout.
///
/// Linear-iteration lines look like `    10   1.23456E-04`: two tokens, an
/// iteration count and the relative residual. Steady-state iterations start
/// with `MAIN: Steady state iteration: N`.
#[derive(Clone, Debug, PartialEq)]
pub enum ElmerLine {
    /// (iteration, relative residual)
    Residual(usize, f64),
    /// Steady-state iteration index.
    Iteration(usize),
    /// Transient time-step banner (`MAIN: Time: ...`).
    TimeStep(String),
    /// Anything else, already trimmed.
    Other(String),
}

pub fn parse_elmer_line(line: &str) -> Option<ElmerLine> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    if let Some(rest) = line.strip_prefix("MAIN:") {
        let rest = rest.trim();
        if let Some(n) = rest.strip_prefix("Steady state iteration:") {
            let n: usize = n.trim().parse().ok()?;
            return Some(ElmerLine::Iteration(n));
        }
        if let Some(t) = rest.strip_prefix("Time:") {
            let t = t.trim();
            if !t.is_empty() {
                return Some(ElmerLine::TimeStep(t.to_owned()));
            }
        }
    }
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() == 2 {
        if let (Ok(iter), Ok(rel)) = (tokens[0].parse::<usize>(), tokens[1].parse::<f64>()) {
            if rel.is_finite() {
                return Some(ElmerLine::Residual(iter, rel));
            }
        }
    }
    Some(ElmerLine::Other(line.to_owned()))
}

/// Pick the newest result file in a case directory. Elmer's VtuOutputSolver
/// names its files `<stem>NNNN.vtu` (`case0002.vtu`), so both that form and the
/// `_tNNNN` spelling are accepted; the highest index wins.
pub fn find_latest_vtu(dir: &Path, stem: &str) -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    let entries = std::fs::read_dir(dir).ok()?;
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix(stem) else {
            continue;
        };
        let rest = rest.strip_prefix("_t").unwrap_or(rest);
        let Some(idx) = rest.strip_suffix(".vtu") else {
            continue;
        };
        if let Ok(n) = idx.parse::<u64>() {
            let p = e.path();
            if best.as_ref().map(|(b, _)| n > *b).unwrap_or(true) {
                best = Some((n, p));
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Remove stale `*.vtu` files from a directory before launching a fresh run.
pub(super) fn clear_stale_vtu(dir: &Path, stem: &str) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with(stem) && name.ends_with(".vtu") {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// Read a nodal scalar array out of an **ASCII** `.vtu` written by Elmer's
/// ResultOutputSolver (case-insensitive `Name="..."` match). Node order matches
/// `mesh.nodes` because the mesh is exported in the same order.
pub fn read_vtu_scalar(vtu_path: &Path, field_name: &str, expected_nodes: usize) -> Result<Vec<f64>, String> {
    read_vtu_data_array(vtu_path, field_name, expected_nodes)
}

pub(super) fn read_vtu_data_array(
    vtu_path: &Path,
    field_name: &str,
    expected_len: usize,
) -> Result<Vec<f64>, String> {
    let text = std::fs::read_to_string(vtu_path)
        .map_err(|e| format!("读取 VTU 失败: {e}"))?;
    let needle_lower = format!("name=\"{}\"", field_name.to_ascii_lowercase());
    let text_lower = text.to_ascii_lowercase();
    let pos = text_lower
        .find(&needle_lower)
        .ok_or_else(|| format!("VTU 中未找到字段 {field_name}"))?;
    let body_start = text[pos..]
        .find('>')
        .map(|i| pos + i + 1)
        .ok_or_else(|| "VTU DataArray 标签格式异常".to_owned())?;
    let body_end = text[body_start..]
        .find("</DataArray>")
        .map(|i| body_start + i)
        .ok_or_else(|| "VTU DataArray 缺少闭合标签".to_owned())?;
    let mut values = Vec::with_capacity(expected_len);
    for tok in text[body_start..body_end].split_whitespace() {
        let v: f64 = tok.parse().map_err(|e| format!("解析数值失败({tok}): {e}"))?;
        values.push(v);
    }
    if values.len() != expected_len {
        return Err(format!(
            "VTU 字段 '{field_name}' 数量不匹配: 期望 {expected_len}, 实际 {}",
            values.len()
        ));
    }
    Ok(values)
}

pub fn read_vtu_vector3(
    vtu_path: &Path,
    field_name: &str,
    expected_nodes: usize,
) -> Result<Vec<[f64; 3]>, String> {
    let flat = read_vtu_data_array(vtu_path, field_name, expected_nodes * 3)?;
    let mut out = Vec::with_capacity(expected_nodes);
    for chunk in flat.chunks_exact(3) {
        out.push([chunk[0], chunk[1], chunk[2]]);
    }
    Ok(out)
}

/// Parse ElmerSolver's `scalar_results` summary (`<name> <value>` lines).
/// Returns None when the file is absent or has no usable lines.
pub fn parse_elmer_scalar_results(path: &Path) -> Option<Vec<ElmerScalar>> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut out: Vec<ElmerScalar> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let name = it.next()?.to_owned();
        let value = it.next()?.parse::<f64>().ok()?;
        if let Some(last) = out.last_mut() {
            if last.name == name {
                last.value = value;
                continue;
            }
        }
        out.push(ElmerScalar { name, value });
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

#[derive(Default)]
pub(super) struct ElmerRunStats {
    iterations: usize,
    initial_residual: f64,
    final_rel_residual: f64,
    convergence: Vec<ConvergencePoint>,
}

/// Spawn `ElmerSolver case.sif` in a background worker thread, streaming stdout
/// residuals into `SolverMsg::Progress`, honoring `cancel`, and reading back
/// the resulting ASCII `.vtu` temperature field as `SolverMsg::CaseDone`.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_elmer_vtu_result(
    vtu: &Path,
    vtu_field: &str,
    expected_nodes: usize,
    resolved: ResolvedElmerPhysics,
    display_physics: PhysicsKind,
) -> Result<FieldResult, String> {
    if resolved.uses_solid() {
        let disp = read_vtu_vector3(vtu, vtu_field, expected_nodes)?;
        let mag: Vec<f64> = disp
            .iter()
            .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
            .collect();
        let mut r = FieldResult::from_values(mag, display_physics)?;
        r.displacement = Some(Arc::new(disp));
        if let Ok(vm) = read_vtu_scalar(vtu, "vonmises", expected_nodes) {
            r.von_mises = Some(Arc::new(vm));
        }
        if resolved.uses_heat() {
            if let Ok(t) = read_vtu_scalar(vtu, "temperature", expected_nodes) {
                r.temperature = Some(Arc::new(t));
            }
        }
        if resolved.uses_current() {
            if let Ok(v) = read_vtu_scalar(vtu, "potential", expected_nodes) {
                r.secondary_values = Some(Arc::new(v));
            }
        }
        return Ok(r);
    }
    if resolved.uses_fluid() {
        let vel = read_vtu_vector3(vtu, "velocity", expected_nodes).ok();
        let pres = read_vtu_scalar(vtu, "pressure", expected_nodes).ok();
        let primary = if resolved == ResolvedElmerPhysics::ConjugateHeatTransfer {
            read_vtu_scalar(vtu, "temperature", expected_nodes)?
        } else {
            let v = vel
                .as_ref()
                .ok_or_else(|| "Elmer VTU 结果缺少 velocity 矢量场".to_owned())?;
            v.iter()
                .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
                .collect()
        };
        let mut r = FieldResult::from_values(primary, display_physics)?;
        if let Some(v) = vel {
            r.velocity = Some(Arc::new(v));
        }
        if let Some(p_vec) = pres {
            r.pressure = Some(Arc::new(p_vec));
        }
        return Ok(r);
    }
    let values = read_vtu_scalar(vtu, vtu_field, expected_nodes)?;
    FieldResult::from_values(values, display_physics)
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_elmer_solver(
    solver_path: &str,
    case_dir: &Path,
    mesh: Arc<MeshData>,
    features: Vec<ResolvedFeature>,
    physics: PhysicsKind,
    study_kind: crate::model::StudyKind,
    options: ElmerExportOptions,
    tx: Sender<SolverMsg>,
    cancel: Arc<AtomicBool>,
) -> Result<(), String> {
    const ELMER_MAX_ITER: u32 = 1000;
    if matches!(
        study_kind,
        crate::model::StudyKind::Eigenfrequency | crate::model::StudyKind::FrequencyDomain
    ) {
        return Err(
            "Elmer 一键运行暂不支持多阶特征频率/多频点谐响应 VTU 自动回读；请使用「导出 Elmer」生成 case.sif，或使用内置求解器直接计算。"
                .to_owned(),
        );
    }
    let resolved = options.resolve_for_study(physics, study_kind)?;
    let vtu_field = resolved.vtu_field_name();
    let display_physics = resolved.display_physics();
    let time_tag = match options.time {
        ElmerTimeMode::SteadyState => "稳态",
        ElmerTimeMode::Transient { .. } => "瞬态",
    };
    let case_label = format!("ElmerSolver ({}·{time_tag})", resolved.short_label());
    let case_dir: PathBuf = case_dir.to_path_buf();
    clear_stale_vtu(&case_dir, "case");
    clear_stale_vtu(&case_dir.join("mesh"), "case");

    let started = Instant::now();
    let args = vec!["case.sif".to_owned()];
    let (child, stdout, stderr) =
        spawn_piped_command(solver_path, &args, Some(&case_dir), "ElmerSolver")?;

    let stats = Arc::new(Mutex::new(ElmerRunStats::default()));
    let tx_out = tx.clone();
    let stats_out = stats.clone();
    let stdout_handle = std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            let Some(parsed) = parse_elmer_line(&line) else {
                continue;
            };
            match parsed {
                ElmerLine::Residual(iter, rel) => {
                    if let Ok(mut guard) = stats_out.lock() {
                        if guard.convergence.is_empty() {
                            guard.initial_residual = rel;
                        }
                        guard.iterations = iter;
                        guard.final_rel_residual = rel;
                        guard.convergence.push(ConvergencePoint {
                            iter,
                            residual: rel,
                            rel_residual: rel,
                        });
                    }
                    let _ = tx_out.send(SolverMsg::Progress {
                        case: 0,
                        case_count: 1,
                        iter,
                        max_iter: ELMER_MAX_ITER,
                        residual: rel,
                        rel_residual: rel,
                        param_value: None,
                    });
                }
                ElmerLine::Iteration(n) => {
                    let _ = tx_out.send(SolverMsg::Log(format!("[Elmer] 稳态迭代 #{n}")));
                }
                ElmerLine::TimeStep(info) => {
                    let _ = tx_out.send(SolverMsg::Log(format!("[Elmer] 时间步 {info}")));
                }
                ElmerLine::Other(text) => {
                    let _ = tx_out.send(SolverMsg::Log(format!("[Elmer] {text}")));
                }
            }
        }
    });

    let stderr_handle = spawn_stderr_forwarder(stderr, tx.clone(), "[Elmer stderr]");

    let worker = std::thread::spawn(move || {
        let status = match wait_child_cancellable(child, &cancel, stdout_handle, stderr_handle) {
            ChildOutcome::Exited(s) => s,
            ChildOutcome::Cancelled => {
                let _ = tx.send(SolverMsg::Cancelled);
                return;
            }
            ChildOutcome::WaitError(e) => {
                let _ = tx.send(SolverMsg::Failed {
                    message: format!("等待 ElmerSolver 进程失败: {e}"),
                });
                return;
            }
        };
        if !status.success() {
            let _ = tx.send(SolverMsg::Failed {
                message: format!(
                    "ElmerSolver 异常退出（退出码 {}）。请检查上方 [Elmer] / [Elmer stderr] 日志。",
                    status.code().map(|c| c.to_string()).unwrap_or_else(|| "未知".to_owned())
                ),
            });
            return;
        }
        let vtu = match find_latest_vtu(&case_dir, "case")
            .or_else(|| find_latest_vtu(&case_dir.join("mesh"), "case"))
        {
            Some(p) => p,
            None => {
                let _ = tx.send(SolverMsg::Failed {
                    message: format!(
                        "ElmerSolver 已退出，但未在 {} 或其 mesh 子目录中找到 case*.vtu 结果文件",
                        case_dir.display()
                    ),
                });
                return;
            }
        };
        let result = match load_elmer_vtu_result(&vtu, vtu_field, mesh.nodes.len(), resolved, display_physics) {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: e });
                return;
            }
        };
        let run_stats = stats
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        let _ = tx.send(SolverMsg::Log(format!(
            "[Elmer] 已回读 VTU 结果: {}（min={:.3} {}, max={:.3} {}）",
            vtu.display(),
            result.min,
            result.unit,
            result.max,
            result.unit
        )));
        let sol = CaseSolution {
            mesh: mesh.clone(),
            features: Arc::new(features),
            result,
            stats: SolveStats {
                iterations: run_stats.iterations,
                final_rel_residual: run_stats.final_rel_residual,
                initial_residual: run_stats.initial_residual,
                time_ms: started.elapsed().as_secs_f64() * 1000.0,
                dof: mesh.nodes.len(),
                nnz: 0,
                dirichlet_nodes: 0,
                converged: true,
                max_iterations: ELMER_MAX_ITER,
                external: true,
            },
            convergence: run_stats.convergence,
            param_value: None,
            physics: display_physics,
            case_label,
        };
        let _ = tx.send(SolverMsg::CaseDone {
            index: 0,
            solution: Arc::new(sol),
        });
        let _ = tx.send(SolverMsg::Finished { cases: 1 });
    });
    drop(worker);
    Ok(())
}

