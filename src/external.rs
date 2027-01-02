//! External solver extension protocol: export `job.json`, run a CLI solver,
//! parse stdout progress lines and read back a nodal field result.

use crate::fem::{CaseSolution, FieldResult, SolveStats, SolverMsg};
use crate::geometry::ResolvedFeature;
use crate::mesh::{mesh_from_external, MeshData};
use crate::model::{PhysicsKind, Project, StudyKind};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const JOB_FORMAT: &str = "multifield-workbench-job";
pub const RESULT_FORMAT: &str = "physiccraft-field-v1";

/// External solver backends participating in the unified honest-rejection contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalBackend {
    Elmer,
    CalculiX,
    OpenFoam,
}

impl ExternalBackend {
    pub fn label(self) -> &'static str {
        match self {
            ExternalBackend::Elmer => "Elmer",
            ExternalBackend::CalculiX => "CalculiX",
            ExternalBackend::OpenFoam => "OpenFOAM",
        }
    }
}

/// Return the ordered list of solver backend labels (always including `内置求解器`)
/// that support the given `(physics, study)` combination, optionally excluding
/// the backend that is rejecting the request.
pub fn supporting_backends_for(
    physics: PhysicsKind,
    study: StudyKind,
    exclude: Option<ExternalBackend>,
) -> Vec<&'static str> {
    let mut alts = vec!["内置求解器"];
    let elmer_ok = match study {
        StudyKind::Stationary => true,
        StudyKind::Transient => physics.uses_heat(),
        StudyKind::Eigenfrequency | StudyKind::FrequencyDomain => physics.is_structural(),
        StudyKind::Parametric | StudyKind::LinearBuckling | StudyKind::TopologyOptimization => {
            false
        }
    };
    let calculix_ok = match study {
        StudyKind::Stationary | StudyKind::Transient => matches!(
            physics,
            PhysicsKind::HeatTransfer | PhysicsKind::SolidMechanics | PhysicsKind::ThermalStress
        ),
        StudyKind::Eigenfrequency | StudyKind::FrequencyDomain | StudyKind::LinearBuckling => {
            physics == PhysicsKind::SolidMechanics
        }
        StudyKind::Parametric | StudyKind::TopologyOptimization => false,
    };
    let openfoam_ok = matches!(
        (physics, study),
        (PhysicsKind::LaminarFlow, StudyKind::Stationary)
            | (PhysicsKind::LaminarFlow, StudyKind::Transient)
            | (PhysicsKind::ConjugateHeatTransfer, StudyKind::Stationary)
            | (PhysicsKind::ConjugateHeatTransfer, StudyKind::Transient)
    );
    if elmer_ok && exclude != Some(ExternalBackend::Elmer) {
        alts.push(ExternalBackend::Elmer.label());
    }
    if calculix_ok && exclude != Some(ExternalBackend::CalculiX) {
        alts.push(ExternalBackend::CalculiX.label());
    }
    if openfoam_ok && exclude != Some(ExternalBackend::OpenFoam) {
        alts.push(ExternalBackend::OpenFoam.label());
    }
    alts
}

/// Format a unified honest-rejection error message naming the rejecting backend,
/// the unsupported reason/combination, and concrete alternative backends.
pub fn format_unsupported_error(
    backend: ExternalBackend,
    reason: &str,
    alternatives: &[&str],
) -> String {
    if alternatives.is_empty() {
        format!("{} 暂不支持{reason}。", backend.label())
    } else {
        format!(
            "{} 暂不支持{reason}；可改用：{}。",
            backend.label(),
            alternatives.join("、")
        )
    }
}

/// Honest pre-flight guard before spawning any external solver backend (Elmer / CalculiX / OpenFOAM).
/// Rejects built-in-only study capabilities (multi-step chains, auxiliary continuation sweeps,
/// and monolithic fully-coupled built-in Newton coupling) with a clear actionable error.
pub fn validate_external_backend_preflight(
    backend: ExternalBackend,
    project: &Project,
) -> Result<(), String> {
    if !project.study.steps.is_empty() {
        if project.study.enabled_steps().is_empty() {
            return Err(format!(
                "多研究步列表非空但未启用任何研究步；请启用研究步并改用内置求解器，或清空多研究步列表以继续使用 {}。",
                backend.label()
            ));
        }
        return Err(format_unsupported_error(
            backend,
            "多研究步串联（Multi-Step Study）与跨步场传递（也可清空多研究步列表以继续使用当前外部后端）",
            &["内置求解器"],
        ));
    }
    if project.study.aux_sweep.enabled {
        return Err(format_unsupported_error(
            backend,
            "非线性辅助扫描 / 载荷延拓（Auxiliary Sweep）（也可关闭辅助扫描以继续使用当前外部后端）",
            &["内置求解器"],
        ));
    }
    let is_coupled_physics = matches!(
        project.physics.kind,
        PhysicsKind::JouleHeating
            | PhysicsKind::ConjugateHeatTransfer
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress
    );
    if is_coupled_physics
        && project.study.nonlinear.coupling == crate::model::CouplingStrategy::FullyCoupled
    {
        return Err(format_unsupported_error(
            backend,
            "内置全耦合单块非线性求解（FullyCoupled）（也可切换为分离式 Segregated 以继续使用当前外部后端）",
            &["内置求解器"],
        ));
    }
    Ok(())
}

fn ensure_parent(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("无法创建目录: {e}"))?;
        }
    }
    Ok(())
}

/// Write `job.json` for the current model and mesh. Returns the default result
/// file path (`<job_stem>.result.json` next to the job file).
pub fn write_job_file(
    project: &Project,
    params: &std::collections::HashMap<String, f64>,
    mesh: &MeshData,
    features: &[ResolvedFeature],
    path: &Path,
) -> Result<PathBuf, String> {
    let resolved_project = project.with_resolved_selection_bcs(mesh, params)?;
    let project = &resolved_project;
    let abs_job = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("无法获取当前目录: {e}"))?
            .join(path)
    };
    ensure_parent(&abs_job)?;
    let stem = abs_job
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("job");
    let result_path = abs_job.with_file_name(format!("{stem}.result.json"));

    let kind = project.physics.kind;
    let params_sorted: BTreeMap<String, f64> = params.iter().map(|(k, v)| (k.clone(), *v)).collect();
    let geometry: Vec<Value> = features
        .iter()
        .map(|f| {
            let mut shape = serde_json::Map::new();
            match &f.shape {
                crate::geometry::Shape::Box { half } => {
                    shape.insert("type".into(), json!("box"));
                    shape.insert("half_extents".into(), json!([half.x, half.y, half.z]));
                }
                crate::geometry::Shape::Cylinder { radius, half_height } => {
                    shape.insert("type".into(), json!("cylinder"));
                    shape.insert("radius".into(), json!(radius));
                    shape.insert("half_height".into(), json!(half_height));
                }
                crate::geometry::Shape::Sphere { radius } => {
                    shape.insert("type".into(), json!("sphere"));
                    shape.insert("radius".into(), json!(radius));
                }
                crate::geometry::Shape::Cone { bottom_radius, top_radius, half_height } => {
                    shape.insert("type".into(), json!("cone"));
                    shape.insert("bottom_radius".into(), json!(bottom_radius));
                    shape.insert("top_radius".into(), json!(top_radius));
                    shape.insert("half_height".into(), json!(half_height));
                }
                crate::geometry::Shape::Torus { major_radius, minor_radius } => {
                    shape.insert("type".into(), json!("torus"));
                    shape.insert("major_radius".into(), json!(major_radius));
                    shape.insert("minor_radius".into(), json!(minor_radius));
                }
                crate::geometry::Shape::Extrude2D { vertices, half_height, plane, .. } => {
                    shape.insert("type".into(), json!("extrude2d"));
                    shape.insert("plane".into(), json!(plane.label()));
                    shape.insert("vertices".into(), json!(vertices.len()));
                    shape.insert("half_height".into(), json!(half_height));
                }
                crate::geometry::Shape::Revolve2D { vertices, angle_rad, plane, .. } => {
                    shape.insert("type".into(), json!("revolve2d"));
                    shape.insert("plane".into(), json!(plane.label()));
                    shape.insert("vertices".into(), json!(vertices.len()));
                    shape.insert("angle_deg".into(), json!(angle_rad.to_degrees()));
                }
                crate::geometry::Shape::Fillet { source, radius } => {
                    shape.insert("type".into(), json!("fillet"));
                    shape.insert("radius".into(), json!(radius));
                    shape.insert("source".into(), json!(source.name));
                }
                crate::geometry::Shape::Mirror { axis, offset, source } => {
                    shape.insert("type".into(), json!("mirror"));
                    shape.insert("axis".into(), json!(axis.label()));
                    shape.insert("offset".into(), json!(offset));
                    shape.insert("source".into(), json!(source.name));
                }
                crate::geometry::Shape::Imported { triangles, .. } => {
                    shape.insert("type".into(), json!("imported"));
                    shape.insert("triangle_count".into(), json!(triangles.len()));
                }
                crate::geometry::Shape::Boolean { op, a, b } => {
                    shape.insert("type".into(), json!("boolean"));
                    shape.insert("op".into(), json!(op.code()));
                    shape.insert("a".into(), json!(a.name));
                    shape.insert("b".into(), json!(b.name));
                }
            }
            json!({
                "index": f.index,
                "name": f.name,
                "center": [f.center.x, f.center.y, f.center.z],
                "material": f.material,
                "shape": shape,
                "bbox": { "min": [f.bbox.min.x, f.bbox.min.y, f.bbox.min.z], "max": [f.bbox.max.x, f.bbox.max.y, f.bbox.max.z] },
            })
        })
        .collect();
    let boundary_faces: Vec<Value> = mesh
        .boundary_faces
        .iter()
        .map(|f| json!({"nodes": f.tri, "boundary_id": f.boundary_id, "domain": f.domain}))
        .collect();
    let boundary_info: Vec<Value> = mesh
        .boundaries
        .iter()
        .map(|b| json!({"id": b.id, "domain": b.domain, "name": b.name, "area": b.area}))
        .collect();
    let domains: Vec<Value> = mesh
        .domains
        .iter()
        .map(|d| json!({"index": d.index, "name": d.name, "material": d.material, "node_offset": d.node_offset, "node_count": d.node_count, "nodes": d.nodes}))
        .collect();

    let job = json!({
        "format": JOB_FORMAT,
        "version": 1,
        "protocol": {
            "result_format": RESULT_FORMAT,
            "stdout_progress": "PROGRESS <iter> <residual> [max_iter]",
            "stdout_result": "RESULT <path-to-result.json> (optional; default is result_file below)",
            "stdout_log": "LOG <message>",
            "json_lines": "Alternatively print one JSON object per line: {\"type\":\"progress\",\"iter\":1,\"residual\":0.5}",
            "result_fields": "values[] per node is required; field/unit optional; mesh {nodes,tets} optional (defaults to the mesh in this job file)",
        },
        "result_file": result_path.to_string_lossy().replace('\\', "/"),
        "physics": {
            "kind": match kind {
                PhysicsKind::HeatTransfer => "heat_transfer",
                PhysicsKind::Electrostatics => "electrostatics",
                PhysicsKind::ElectricCurrents => "electric_currents",
                PhysicsKind::JouleHeating => "joule_heating",
                PhysicsKind::SolidMechanics => "solid_mechanics",
                PhysicsKind::ThermalStress => "thermal_stress",
                PhysicsKind::ElectroThermalStress => "electro_thermal_stress",
                PhysicsKind::LaminarFlow => "laminar_flow",
                PhysicsKind::ConjugateHeatTransfer => "conjugate_heat_transfer",
            },
            "field": kind.field_symbol(),
            "field_name": kind.field_name(),
            "unit": kind.unit(),
            "equation": match kind {
                PhysicsKind::HeatTransfer => "-div(k grad T) = Q; Dirichlet T, Neumann inward flux q, Robin q_out = h(T - T_inf)",
                PhysicsKind::Electrostatics => "-div(eps0*eps_r grad V) = rho; Dirichlet V, Neumann surface charge sigma",
                PhysicsKind::ElectricCurrents => "-div(sigma grad V) = Qj; Dirichlet V, Neumann inward current density Jn",
                PhysicsKind::JouleHeating => "Coupled -div(sigma grad V) = Qj and -div(k grad T) = Q + sigma|grad V|^2",
                PhysicsKind::SolidMechanics => "-div(sigma(u)) = f; linear elasticity with E, nu, Dirichlet u and Neumann traction t",
                PhysicsKind::ThermalStress => "coupled heat transfer + linear elasticity with thermal expansion alpha*(T - T_ref)",
                PhysicsKind::ElectroThermalStress => "coupled electric currents + Joule heating + linear elasticity with thermal expansion",
                PhysicsKind::LaminarFlow => "incompressible steady laminar Navier-Stokes: rho*(u.grad)u - div(mu*(grad u + grad u^T)) + grad p = f, div u = 0",
                PhysicsKind::ConjugateHeatTransfer => "coupled laminar Navier-Stokes flow + steady advection-diffusion heat transfer: rho*Cp*u.grad T - div(k grad T) = Q",
            },
        },
        "parameters": params_sorted,
        "geometry": geometry,
        "project": project,
        "mesh": {
            "nodes": mesh.nodes,
            "tets": mesh.tets,
            "tet_domain": mesh.tet_domain,
            "boundary_faces": boundary_faces,
            "boundary_info": boundary_info,
            "domains": domains,
        },
    });
    let text = serde_json::to_string_pretty(&job).map_err(|e| format!("序列化 job.json 失败: {e}"))?;
    std::fs::write(&abs_job, text).map_err(|e| format!("写入 job.json 失败: {e}"))?;
    Ok(result_path)
}

/// Split a command line into arguments, honoring single and double quotes.
pub fn split_command_line(cmd: &str) -> Result<Vec<String>, String> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut has_token = false;
    for c in cmd.chars() {
        match c {
            '\'' if !in_double => {
                in_single = !in_single;
                has_token = true;
            }
            '"' if !in_single => {
                in_double = !in_double;
                has_token = true;
            }
            c if c.is_whitespace() && !in_single && !in_double => {
                if has_token || !cur.is_empty() {
                    args.push(std::mem::take(&mut cur));
                    has_token = false;
                }
            }
            _ => {
                cur.push(c);
                has_token = true;
            }
        }
    }
    if in_single || in_double {
        return Err("外部求解器命令中的引号未闭合".to_owned());
    }
    if has_token || !cur.is_empty() {
        args.push(cur);
    }
    if args.is_empty() {
        return Err("外部求解器命令为空".to_owned());
    }
    Ok(args)
}

fn build_command(command: &str, job_path: &Path) -> Result<(String, Vec<String>), String> {
    let tokens = split_command_line(command)?;
    let program = tokens[0].clone();
    let job_str = job_path.to_string_lossy().to_string();
    let mut args = Vec::new();
    let mut replaced = false;
    for tok in tokens.into_iter().skip(1) {
        if tok.contains("{job}") {
            args.push(tok.replace("{job}", &job_str));
            replaced = true;
        } else {
            args.push(tok);
        }
    }
    if !replaced {
        args.push(job_str);
    }
    Ok((program, args))
}

fn parse_progress_line(line: &str) -> Option<(usize, f64, u32)> {
    let rest = line.strip_prefix("PROGRESS").or_else(|| line.strip_prefix("progress"))?;
    let tokens: Vec<&str> = rest.split_whitespace().collect();
    let mut iter: Option<usize> = None;
    let mut residual: Option<f64> = None;
    let mut max_iter: u32 = 0;
    for tok in tokens {
        if let Some((k, v)) = tok.split_once('=') {
            match k.to_ascii_lowercase().as_str() {
                "iter" | "iteration" => iter = v.parse().ok(),
                "residual" | "rel_residual" | "res" => residual = v.parse().ok(),
                "max_iter" | "max" => max_iter = v.parse().ok().unwrap_or(0),
                _ => {}
            }
        } else if iter.is_none() {
            iter = tok.parse().ok();
        } else if residual.is_none() {
            residual = tok.parse().ok();
        } else if max_iter == 0 {
            max_iter = tok.parse().ok().unwrap_or(0);
        }
    }
    Some((iter.unwrap_or(0), residual.unwrap_or(1.0), max_iter))
}

pub(crate) enum ChildOutcome {
    Exited(ExitStatus),
    Cancelled,
    WaitError(String),
}

/// Resolve a relative executable path containing a directory separator against the
/// current working directory so it remains valid after `Command::current_dir`.
pub(crate) fn absolutize_relative_program(program: &str) -> std::borrow::Cow<'_, Path> {
    let path = Path::new(program);
    if path.is_relative()
        && (program.contains(std::path::MAIN_SEPARATOR) || program.contains('/'))
    {
        std::env::current_dir().map_or_else(
            |_| std::borrow::Cow::Borrowed(path),
            |d| std::borrow::Cow::Owned(d.join(path)),
        )
    } else {
        std::borrow::Cow::Borrowed(path)
    }
}

/// Spawn a child process with piped stdout/stderr, null stdin, optional working
/// directory, extra environment variables, isolated process group on Unix, and
/// hidden console window on Windows.
pub(crate) fn spawn_piped_command_with_envs(
    program: &str,
    args: &[String],
    cwd: Option<&Path>,
    envs: &[(&str, &str)],
    label: &str,
) -> Result<(Child, ChildStdout, ChildStderr), String> {
    let resolved_program: std::borrow::Cow<'_, Path> = if cwd.is_some() {
        absolutize_relative_program(program)
    } else {
        std::borrow::Cow::Borrowed(Path::new(program))
    };
    let mut cmd = Command::new(resolved_program.as_ref());
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("无法启动{label} '{program}': {e}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| format!("无法读取{label} stdout"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| format!("无法读取{label} stderr"))?;
    Ok((child, stdout, stderr))
}

/// Spawn a child process with piped stdout/stderr, null stdin, optional working
/// directory, and hidden console window on Windows.
pub(crate) fn spawn_piped_command(
    program: &str,
    args: &[String],
    cwd: Option<&Path>,
    label: &str,
) -> Result<(Child, ChildStdout, ChildStderr), String> {
    spawn_piped_command_with_envs(program, args, cwd, &[], label)
}

/// Terminate `child` and any descendant processes it spawned (e.g. MPI ranks
/// launched by a wrapper script) so inherited stdout/stderr pipes close promptly.
fn kill_process_tree(child: &mut Child) {
    #[cfg(unix)]
    {
        let pid = child.id();
        if pid > 0 && pid <= i32::MAX as u32 {
            extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            const SIGKILL: i32 = 9;
            // SAFETY: `child` was spawned with `process_group(0)` and has not been reaped,
            // so `-pid` targets only the child's own process group.
            unsafe {
                let _ = kill(-(pid as i32), SIGKILL);
            }
        }
    }
    #[cfg(windows)]
    {
        let pid = child.id();
        if pid > 0 {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let _ = Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW)
                .status();
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Forward non-empty lines from a child's stderr into `SolverMsg::Log`.
pub(crate) fn spawn_stderr_forwarder(
    stderr: ChildStderr,
    tx: Sender<SolverMsg>,
    prefix: &'static str,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let reader = BufReader::new(stderr);
        for line in reader.lines().map_while(Result::ok) {
            let line = line.trim();
            if !line.is_empty() {
                let _ = tx.send(SolverMsg::Log(format!("{prefix} {line}")));
            }
        }
    })
}

#[cfg(unix)]
static SIGINT_CANCELLED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
static SIGINT_GUARD_STATE: std::sync::Mutex<(usize, Option<usize>)> =
    std::sync::Mutex::new((0, None));

#[cfg(unix)]
extern "C" fn handle_cli_sigint(_sig: i32) {
    SIGINT_CANCELLED.store(true, Ordering::SeqCst);
}

/// RAII guard for headless CLI solves on Unix: converts terminal `SIGINT` (Ctrl+C)
/// into cooperative cancellation so isolated child process groups are terminated
/// cleanly instead of orphaned in the background.
pub(crate) struct SigintCancelGuard;

impl SigintCancelGuard {
    pub(crate) fn install() -> Self {
        #[cfg(unix)]
        {
            const SIGINT: i32 = 2;
            const SIG_ERR: usize = usize::MAX;
            extern "C" {
                fn signal(sig: i32, handler: usize) -> usize;
            }
            if let Ok(mut state) = SIGINT_GUARD_STATE.lock() {
                if state.0 == 0 {
                    SIGINT_CANCELLED.store(false, Ordering::SeqCst);
                    // SAFETY: `handle_cli_sigint` performs only an async-signal-safe atomic store.
                    let prev = unsafe { signal(SIGINT, handle_cli_sigint as *const () as usize) };
                    state.1 = (prev != SIG_ERR).then_some(prev);
                }
                state.0 += 1;
            }
        }
        Self
    }
}

impl Drop for SigintCancelGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            const SIGINT: i32 = 2;
            extern "C" {
                fn signal(sig: i32, handler: usize) -> usize;
            }
            if let Ok(mut state) = SIGINT_GUARD_STATE.lock() {
                state.0 = state.0.saturating_sub(1);
                if state.0 == 0 {
                    if let Some(prev) = state.1.take() {
                        // SAFETY: Restores the previous valid SIGINT disposition saved in `install`.
                        unsafe {
                            let _ = signal(SIGINT, prev);
                        }
                    }
                    SIGINT_CANCELLED.store(false, Ordering::SeqCst);
                }
            }
        }
    }
}

pub(crate) fn is_sigint_cancelled() -> bool {
    #[cfg(unix)]
    {
        SIGINT_CANCELLED.load(Ordering::Relaxed)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

pub(crate) fn is_cancel_requested(cancel: &AtomicBool) -> bool {
    cancel.load(Ordering::Relaxed) || is_sigint_cancelled()
}

/// Poll `child.try_wait()` until exit, cancellation, or error; always reaps the
/// child and joins both reader threads before returning.
pub(crate) fn wait_child_cancellable(
    mut child: Child,
    cancel: &AtomicBool,
    stdout_handle: std::thread::JoinHandle<()>,
    stderr_handle: std::thread::JoinHandle<()>,
) -> ChildOutcome {
    let outcome = loop {
        match child.try_wait() {
            Ok(Some(status)) => break ChildOutcome::Exited(status),
            Ok(None) => {
                if is_cancel_requested(cancel) {
                    kill_process_tree(&mut child);
                    break ChildOutcome::Cancelled;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                kill_process_tree(&mut child);
                break ChildOutcome::WaitError(e.to_string());
            }
        }
    };
    let _ = stdout_handle.join();
    let _ = stderr_handle.join();
    outcome
}

/// Parse a JSON progress/result/log line emitted by an external CLI solver.
fn handle_external_json_line(
    line: &str,
    tx_out: &Sender<SolverMsg>,
    override_out: &Arc<Mutex<Option<String>>>,
) -> bool {
    let Ok(v) = serde_json::from_str::<Value>(line) else {
        return false;
    };
    let ty = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
    match ty {
        "progress" => {
            let iter = v.get("iter").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            let residual = v
                .get("residual")
                .or_else(|| v.get("rel_residual"))
                .and_then(|x| x.as_f64())
                .unwrap_or(1.0);
            let max_iter = v.get("max_iter").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let _ = tx_out.send(SolverMsg::Progress {
                case: 0,
                case_count: 1,
                iter,
                max_iter,
                residual,
                rel_residual: residual,
                param_value: None,
            });
            true
        }
        "result" => {
            if let Some(p) = v.get("path").and_then(|x| x.as_str()) {
                if let Ok(mut guard) = override_out.lock() {
                    *guard = Some(p.to_owned());
                }
                let _ = tx_out.send(SolverMsg::Log(format!("[外部] 结果文件: {p}")));
            }
            true
        }
        "log" => {
            if let Some(m) = v.get("message").and_then(|x| x.as_str()) {
                let _ = tx_out.send(SolverMsg::Log(format!("[外部] {m}")));
            }
            true
        }
        _ => false,
    }
}

fn handle_external_stdout_line(
    line: &str,
    tx_out: &Sender<SolverMsg>,
    override_out: &Arc<Mutex<Option<String>>>,
) {
    if let Some((iter, residual, max_iter)) = parse_progress_line(line) {
        let _ = tx_out.send(SolverMsg::Progress {
            case: 0,
            case_count: 1,
            iter,
            max_iter,
            residual,
            rel_residual: residual,
            param_value: None,
        });
        return;
    }
    if let Some(rest) = line.strip_prefix("RESULT ") {
        if let Ok(mut guard) = override_out.lock() {
            *guard = Some(rest.trim().to_owned());
        }
        let _ = tx_out.send(SolverMsg::Log(format!("[外部] 结果文件: {}", rest.trim())));
        return;
    }
    if let Some(rest) = line.strip_prefix("LOG ") {
        let _ = tx_out.send(SolverMsg::Log(format!("[外部] {}", rest.trim())));
        return;
    }
    if let Some(rest) = line.strip_prefix("ERROR ") {
        let _ = tx_out.send(SolverMsg::Log(format!("[外部错误] {}", rest.trim())));
        return;
    }
    if line.starts_with('{') && handle_external_json_line(line, tx_out, override_out) {
        return;
    }
    let _ = tx_out.send(SolverMsg::Log(format!("[外部] {line}")));
}

fn resolve_external_result_path(
    result_override: &Arc<Mutex<Option<String>>>,
    job_path: &Path,
    default_result: &Path,
) -> PathBuf {
    let guard = result_override.lock().ok().and_then(|g| g.clone());
    match guard {
        Some(p) => {
            let p = PathBuf::from(p);
            if p.is_absolute() {
                p
            } else {
                job_path.parent().unwrap_or_else(|| Path::new(".")).join(p)
            }
        }
        None => default_result.to_path_buf(),
    }
}

/// Spawn the external CLI solver in a worker thread. Progress and results are
/// reported through the same `SolverMsg` channel as the internal solver.
#[allow(clippy::too_many_arguments)]
pub fn spawn_external_solver(
    command: &str,
    job_path: &Path,
    default_result: &Path,
    base_mesh: Arc<MeshData>,
    features: Vec<ResolvedFeature>,
    physics: PhysicsKind,
    tx: Sender<SolverMsg>,
    cancel: Arc<AtomicBool>,
) -> Result<(), String> {
    let (program, args) = build_command(command, job_path)?;
    let job_path: PathBuf = job_path.to_path_buf();
    let default_result: PathBuf = default_result.to_path_buf();
    let (child, stdout, stderr) = spawn_piped_command(&program, &args, None, "外部求解器")?;
    let result_override: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let tx_out = tx.clone();
    let override_out = result_override.clone();
    let stdout_handle = std::thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            let line = line.trim();
            if !line.is_empty() {
                handle_external_stdout_line(line, &tx_out, &override_out);
            }
        }
    });
    let stderr_handle = spawn_stderr_forwarder(stderr, tx.clone(), "[外部 stderr]");

    let worker = std::thread::spawn(move || {
        let status = match wait_child_cancellable(child, &cancel, stdout_handle, stderr_handle) {
            ChildOutcome::Exited(s) => s,
            ChildOutcome::Cancelled => {
                let _ = tx.send(SolverMsg::Cancelled);
                return;
            }
            ChildOutcome::WaitError(e) => {
                let _ = tx.send(SolverMsg::Failed { message: format!("等待外部求解器失败: {e}") });
                return;
            }
        };
        if !status.success() {
            let _ = tx.send(SolverMsg::Failed {
                message: format!(
                    "外部求解器异常退出（退出码 {}）。请检查上方 [外部 stderr] 日志与命令配置。",
                    status.code().map(|c| c.to_string()).unwrap_or_else(|| "未知".to_owned())
                ),
            });
            return;
        }
        let chosen = resolve_external_result_path(&result_override, &job_path, &default_result);
        let _ = tx.send(SolverMsg::Log(format!("[外部] 读取结果文件: {}", chosen.to_string_lossy())));
        match parse_external_result_file(&chosen, base_mesh, features, physics) {
            Ok(sol) => {
                let _ = tx.send(SolverMsg::CaseDone { index: 0, solution: Arc::new(sol) });
                let _ = tx.send(SolverMsg::Finished { cases: 1 });
            }
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: e });
            }
        }
    });
    drop(worker);
    Ok(())
}

/// Parse an external result JSON file into a renderable case solution.
pub fn parse_external_result_file(
    path: &Path,
    base_mesh: Arc<MeshData>,
    features: Vec<ResolvedFeature>,
    physics: PhysicsKind,
) -> Result<CaseSolution, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("无法读取外部结果文件 {}: {e}", path.to_string_lossy()))?;
    parse_external_result_json(&text, base_mesh, features, physics, 0.0)
}

pub fn parse_external_result_json(
    text: &str,
    base_mesh: Arc<MeshData>,
    features: Vec<ResolvedFeature>,
    physics: PhysicsKind,
    elapsed_ms: f64,
) -> Result<CaseSolution, String> {
    let start = Instant::now();
    let v: Value = serde_json::from_str(text).map_err(|e| format!("外部结果 JSON 解析失败: {e}"))?;
    let values: Vec<f64> = v
        .get("values")
        .and_then(|x| x.as_array())
        .ok_or("外部结果缺少 values 数组")?
        .iter()
        .map(|x| x.as_f64().ok_or_else(|| "外部结果 values 中含有非数值".to_owned()))
        .collect::<Result<Vec<_>, _>>()?;
    if values.is_empty() {
        return Err("外部结果 values 为空".to_owned());
    }
    // Optional mesh: use it when it differs from the exported mesh.
    let mesh = if let Some(mesh_val) = v.get("mesh") {
        let nodes: Vec<[f64; 3]> = mesh_val
            .get("nodes")
            .and_then(|x| x.as_array())
            .ok_or("外部结果 mesh.nodes 缺失")?
            .iter()
            .map(|p| {
                let a = p.as_array().ok_or_else(|| "mesh.nodes 元素格式错误".to_owned())?;
                if a.len() < 3 {
                    return Err("mesh.nodes 元素需要 3 个坐标".to_owned());
                }
                Ok([
                    a[0].as_f64().ok_or("节点坐标不是数值")?,
                    a[1].as_f64().ok_or("节点坐标不是数值")?,
                    a[2].as_f64().ok_or("节点坐标不是数值")?,
                ])
            })
            .collect::<Result<Vec<_>, String>>()?;
        let tets: Vec<[u32; 4]> = mesh_val
            .get("tets")
            .and_then(|x| x.as_array())
            .ok_or("外部结果 mesh.tets 缺失")?
            .iter()
            .map(|t| {
                let a = t.as_array().ok_or_else(|| "mesh.tets 元素格式错误".to_owned())?;
                if a.len() < 4 {
                    return Err("mesh.tets 元素需要 4 个节点索引".to_owned());
                }
                Ok([
                    a[0].as_u64().ok_or("tet 索引不是整数")? as u32,
                    a[1].as_u64().ok_or("tet 索引不是整数")? as u32,
                    a[2].as_u64().ok_or("tet 索引不是整数")? as u32,
                    a[3].as_u64().ok_or("tet 索引不是整数")? as u32,
                ])
            })
            .collect::<Result<Vec<_>, String>>()?;
        if nodes == base_mesh.nodes && tets == base_mesh.tets {
            base_mesh.clone()
        } else {
            Arc::new(mesh_from_external(nodes, tets)?)
        }
    } else {
        base_mesh.clone()
    };
    if values.len() != mesh.nodes.len() {
        return Err(format!(
            "外部结果 values 数量（{}）与网格节点数（{}）不一致",
            values.len(),
            mesh.nodes.len()
        ));
    }
    let result = FieldResult::from_values(values, physics)?;
    let stats_json = v.get("stats");
    let iterations = stats_json.and_then(|s| s.get("iterations")).and_then(|x| x.as_u64()).unwrap_or(0) as usize;
    let final_res = stats_json.and_then(|s| s.get("final_rel_residual")).and_then(|x| x.as_f64()).unwrap_or(0.0);
    let time_ms = stats_json.and_then(|s| s.get("time_ms")).and_then(|x| x.as_f64()).unwrap_or(elapsed_ms + start.elapsed().as_secs_f64() * 1000.0);
    let stats = SolveStats {
        iterations,
        final_rel_residual: final_res,
        initial_residual: 0.0,
        time_ms,
        dof: mesh.nodes.len(),
        nnz: 0,
        dirichlet_nodes: 0,
        converged: true,
        max_iterations: 0,
        external: true,
        ..Default::default()
    };
    Ok(CaseSolution {
        mesh,
        features: Arc::new(features),
        result,
        stats,
        convergence: Vec::new(),
        param_value: None,
        param_values: Vec::new(),
        physics,
        case_label: "外部求解器".to_owned(),
        step_index: None,
        step_label: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_line_split() {
        let args = split_command_line("python \"my solver.py\" {job} --flag").unwrap();
        assert_eq!(args, vec!["python", "my solver.py", "{job}", "--flag"]);
        assert!(split_command_line("").is_err());
        assert!(split_command_line("python \"unclosed").is_err());
    }

    #[test]
    fn progress_line_variants() {
        assert_eq!(parse_progress_line("PROGRESS 12 0.031"), Some((12, 0.031, 0)));
        assert_eq!(parse_progress_line("PROGRESS iter=7 residual=1e-4 max_iter=100"), Some((7, 1e-4, 100)));
        assert_eq!(parse_progress_line("hello"), None);
    }

    #[test]
    fn external_job_roundtrip_with_example_script() {
        use crate::geometry::resolve_features;
        use crate::mesh::generate_mesh;
        use crate::model::{MeshPreset, Project};
        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        let params = project.param_map();
        let features = resolve_features(&project, &params).unwrap();
        let mesh = generate_mesh(&project, &params).unwrap();
        let dir = std::env::temp_dir().join("comsolui_external_test");
        std::fs::create_dir_all(&dir).unwrap();
        let job_path = dir.join("job.json");
        let result_path = write_job_file(&project, &params, &mesh, &features, &job_path).unwrap();
        let job_text = std::fs::read_to_string(&job_path).unwrap();
        assert!(job_text.contains("multifield-workbench-job"));
        assert!(job_text.contains("\"result_file\""));
        assert!(job_text.contains("\"nodes\""));
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("external").join("example_solver.py");
        let status = match Command::new("python").arg(&script).arg(&job_path).status() {
            Ok(s) => s,
            Err(_) => return, // Python not installed: skip the CLI round-trip.
        };
        assert!(status.success(), "example_solver.py failed");
        let sol = parse_external_result_file(&result_path, mesh.clone(), features, project.physics.kind).unwrap();
        assert!(sol.stats.external);
        assert_eq!(sol.result.values.len(), mesh.nodes.len());
        assert!(sol.result.min >= 293.15 - 1e-6, "min={}", sol.result.min);
        assert!(sol.result.max > 305.0, "max={}", sol.result.max);
        assert_eq!(sol.stats.iterations, 30);
    }

    #[test]
    fn spawn_external_solver_end_to_end() {
        use crate::geometry::resolve_features;
        use crate::mesh::generate_mesh;
        use crate::model::{MeshPreset, Project};
        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        let params = project.param_map();
        let features = resolve_features(&project, &params).unwrap();
        let mesh = generate_mesh(&project, &params).unwrap();
        let dir = std::env::temp_dir().join("comsolui_external_spawn_test");
        std::fs::create_dir_all(&dir).unwrap();
        let job_path = dir.join("job.json");
        let result_path = write_job_file(&project, &params, &mesh, &features, &job_path).unwrap();
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("external").join("example_solver.py");
        let command = format!("python \"{}\" {{job}}", script.display());
        let (tx, rx) = std::sync::mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        if spawn_external_solver(&command, &job_path, &result_path, mesh.clone(), features, project.physics.kind, tx, cancel).is_err() {
            return; // Python not installed: skip.
        }
        let deadline = Instant::now() + Duration::from_secs(25);
        let mut progress = 0usize;
        let mut done = false;
        let mut finished = false;
        let mut failed: Option<String> = None;
        while Instant::now() < deadline {
            match rx.recv_timeout(Duration::from_millis(250)) {
                Ok(SolverMsg::Progress { .. }) => progress += 1,
                Ok(SolverMsg::CaseDone { solution, .. }) => {
                    assert_eq!(solution.result.values.len(), mesh.nodes.len());
                    assert!(solution.stats.external);
                    assert!(solution.result.max > 305.0);
                    done = true;
                }
                Ok(SolverMsg::Finished { cases }) => {
                    assert_eq!(cases, 1);
                    finished = true;
                    break;
                }
                Ok(SolverMsg::Failed { message }) => {
                    failed = Some(message);
                    break;
                }
                Ok(_) => {}
                Err(_) => {
                    if done && finished {
                        break;
                    }
                }
            }
        }
        assert!(failed.is_none(), "external solver failed: {failed:?}");
        assert!(done, "no CaseDone received");
        assert!(finished, "no Finished received");
        assert!(progress >= 10, "expected live PROGRESS lines, got {progress}");
    }

    #[test]
    fn parse_external_result_with_own_mesh() {
        use crate::geometry::resolve_features;
        use crate::mesh::generate_mesh;
        use crate::model::{MeshPreset, Project};
        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        let params = project.param_map();
        let features = resolve_features(&project, &params).unwrap();
        let mesh = generate_mesh(&project, &params).unwrap();
        // A tiny standalone tetrahedron mesh with four nodal values.
        let json = r#"{
            "field": "T", "unit": "K",
            "mesh": {"nodes": [[0,0,0],[1,0,0],[0,1,0],[0,0,1]], "tets": [[0,1,2,3]]},
            "values": [300.0, 310.0, 320.0, 330.0]
        }"#;
        let sol = parse_external_result_json(json, mesh, features, project.physics.kind, 5.0).unwrap();
        assert_eq!(sol.mesh.nodes.len(), 4);
        assert_eq!(sol.mesh.tets.len(), 1);
        assert_eq!(sol.mesh.boundary_faces.len(), 4);
        assert_eq!(sol.result.values.len(), 4);
        assert_eq!(sol.result.max, 330.0);
        assert_eq!(sol.result.min, 300.0);
    }

    fn contract_test_dir(name: &str) -> std::path::PathBuf {
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("target"));
        let dir = base.join("tmp_ticket_59").join(name);
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn elmer_transient_support_matches_error_message_and_export() {
        use crate::mesh::generate_mesh;
        use crate::model::{MeshPreset, Project, StudyKind};
        use crate::sif::{
            write_elmer_case_with_options, ElmerExportOptions, ElmerPhysicsMode, ElmerTimeMode,
            ResolvedElmerPhysics,
        };

        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.study.kind = StudyKind::Stationary;
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        let dir = contract_test_dir("elmer_transient");

        let transient = ElmerTimeMode::Transient {
            timestep_size: 1.0,
            timestep_intervals: 3,
            output_interval: 1,
            bdf_order: 2,
        };

        let all_modes = [
            (ElmerPhysicsMode::HeatTransfer, PhysicsKind::HeatTransfer),
            (ElmerPhysicsMode::Electrostatics, PhysicsKind::Electrostatics),
            (ElmerPhysicsMode::ElectricCurrents, PhysicsKind::ElectricCurrents),
            (ElmerPhysicsMode::JouleHeating, PhysicsKind::JouleHeating),
            (ElmerPhysicsMode::SolidMechanics, PhysicsKind::SolidMechanics),
            (ElmerPhysicsMode::ThermalStress, PhysicsKind::ThermalStress),
            (
                ElmerPhysicsMode::ElectroThermalStress,
                PhysicsKind::ElectroThermalStress,
            ),
            (ElmerPhysicsMode::LaminarFlow, PhysicsKind::LaminarFlow),
            (
                ElmerPhysicsMode::ConjugateHeatTransfer,
                PhysicsKind::ConjugateHeatTransfer,
            ),
        ];

        for (mode, kind) in all_modes {
            let resolved: ResolvedElmerPhysics = mode.resolve(kind);
            let opts = ElmerExportOptions {
                mode,
                time: transient.clone(),
                ..Default::default()
            };
            let res = opts.validate(kind);
            assert_eq!(
                res.is_ok(),
                resolved.supports_transient(),
                "validate() mismatch for {resolved:?}"
            );
            if let Err(err) = res {
                // Must honestly list all 5 heat-coupled transient-capable modes, not just 2.
                for label in ["固体传热", "焦耳热耦合", "热应力耦合", "电热力耦合", "共轭传热"]
                {
                    assert!(
                        err.contains(label),
                        "Elmer transient error for {resolved:?} missing '{label}': {err}"
                    );
                }
                assert!(
                    err.contains("内置求解器"),
                    "Elmer transient error missing 内置求解器: {err}"
                );
                if resolved == ResolvedElmerPhysics::LaminarFlow {
                    assert!(
                        err.contains("OpenFOAM"),
                        "Elmer LaminarFlow transient error should recommend OpenFOAM: {err}"
                    );
                }
            }
        }

        // Verify actual export succeeds for ThermalStress transient (heat-coupled)
        p.physics.kind = PhysicsKind::ThermalStress;
        let ts_opts = ElmerExportOptions {
            mode: ElmerPhysicsMode::ThermalStress,
            time: transient,
            ..Default::default()
        };
        let sif_path = write_elmer_case_with_options(&p, &params, &mesh, &dir, &ts_opts).unwrap();
        let sif = std::fs::read_to_string(&sif_path).unwrap();
        assert!(sif.contains("Simulation Type = Transient"));
        assert!(sif.contains("Quasi Stationary = Logical True"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn external_backends_reject_unsupported_combos_with_alternatives() {
        use crate::calculix::validate_calculix_project;
        use crate::mesh::generate_mesh;
        use crate::model::{
            HeatBcKind, MeshPreset, Project, SolidFormulation, StudyKind, TimeStepperKind,
        };
        use crate::openfoam::{openfoam_solver_name, validate_openfoam_project};
        use crate::sif::{write_elmer_case_with_options, ElmerExportOptions};

        let all_physics = [
            PhysicsKind::HeatTransfer,
            PhysicsKind::Electrostatics,
            PhysicsKind::ElectricCurrents,
            PhysicsKind::JouleHeating,
            PhysicsKind::SolidMechanics,
            PhysicsKind::ThermalStress,
            PhysicsKind::ElectroThermalStress,
            PhysicsKind::LaminarFlow,
            PhysicsKind::ConjugateHeatTransfer,
        ];
        let all_studies = [
            StudyKind::Stationary,
            StudyKind::Parametric,
            StudyKind::Transient,
            StudyKind::Eigenfrequency,
            StudyKind::FrequencyDomain,
            StudyKind::LinearBuckling,
            StudyKind::TopologyOptimization,
        ];

        // 1. CalculiX matrix
        for &phys in &all_physics {
            for &study in &all_studies {
                let mut p = Project::demo();
                p.physics.kind = phys;
                p.study.kind = study;
                p.study.adaptive_time_step = false;
                p.study.time_stepper = TimeStepperKind::Bdf1;
                if let Err(err) = validate_calculix_project(&p) {
                    assert!(
                        err.contains("内置求解器"),
                        "CalculiX rejection for ({phys:?}, {study:?}) missing 内置求解器: {err}"
                    );
                    if study == StudyKind::LinearBuckling && phys == PhysicsKind::SolidMechanics {
                        unreachable!();
                    }
                    if matches!(
                        (phys, study),
                        (PhysicsKind::LaminarFlow, StudyKind::Stationary)
                            | (PhysicsKind::LaminarFlow, StudyKind::Transient)
                            | (PhysicsKind::ConjugateHeatTransfer, StudyKind::Stationary)
                            | (PhysicsKind::ConjugateHeatTransfer, StudyKind::Transient)
                    ) {
                        assert!(
                            err.contains("OpenFOAM"),
                            "CalculiX rejection for ({phys:?}, {study:?}) should list OpenFOAM: {err}"
                        );
                    }
                    if matches!(
                        (phys, study),
                        (PhysicsKind::Electrostatics, StudyKind::Stationary)
                            | (PhysicsKind::ElectricCurrents, StudyKind::Stationary)
                            | (PhysicsKind::JouleHeating, StudyKind::Stationary)
                            | (PhysicsKind::JouleHeating, StudyKind::Transient)
                            | (PhysicsKind::ThermalStress, StudyKind::Eigenfrequency)
                    ) {
                        assert!(
                            err.contains("Elmer"),
                            "CalculiX rejection for ({phys:?}, {study:?}) should list Elmer: {err}"
                        );
                    }
                }
            }
        }

        // 2. OpenFOAM matrix
        for &phys in &all_physics {
            for &study in &all_studies {
                if let Err(err) = openfoam_solver_name(phys, study) {
                    assert!(
                        err.contains("内置求解器"),
                        "OpenFOAM rejection for ({phys:?}, {study:?}) missing 内置求解器: {err}"
                    );
                    if matches!(
                        (phys, study),
                        (PhysicsKind::HeatTransfer, StudyKind::Stationary)
                            | (PhysicsKind::SolidMechanics, StudyKind::Stationary)
                            | (PhysicsKind::ThermalStress, StudyKind::Stationary)
                            | (PhysicsKind::SolidMechanics, StudyKind::Eigenfrequency)
                    ) {
                        assert!(
                            err.contains("CalculiX") && err.contains("Elmer"),
                            "OpenFOAM rejection for ({phys:?}, {study:?}) should list Elmer and CalculiX: {err}"
                        );
                    }
                    if (phys, study) == (PhysicsKind::SolidMechanics, StudyKind::LinearBuckling) {
                        assert!(
                            err.contains("CalculiX"),
                            "OpenFOAM rejection for ({phys:?}, {study:?}) should list CalculiX: {err}"
                        );
                    }
                }
            }
        }

        // OpenFOAM CHT Convection BC is now supported via externalWallHeatFluxTemperature
        let mut p_cht = Project::demo();
        p_cht.physics.kind = PhysicsKind::ConjugateHeatTransfer;
        p_cht.study.kind = StudyKind::Stationary;
        p_cht.physics.heat.boundaries[0].kind = HeatBcKind::Convection;
        assert!(validate_openfoam_project(&p_cht).is_ok());

        // 3. Elmer write_elmer_case_with_options rejections
        let mut p_el = Project::demo();
        p_el.mesh.preset = MeshPreset::Coarser;
        let params = p_el.param_map();
        let mesh = generate_mesh(&p_el, &params).unwrap();
        let dir = contract_test_dir("elmer_rejects");

        // 2D formulation -> recommends 内置求解器 + CalculiX
        p_el.physics.kind = PhysicsKind::SolidMechanics;
        p_el.physics.solid.formulation = SolidFormulation::PlaneStress;
        let err_2d = write_elmer_case_with_options(
            &p_el,
            &params,
            &mesh,
            &dir,
            &ElmerExportOptions::default(),
        )
        .unwrap_err();
        assert!(
            err_2d.contains("内置求解器") && err_2d.contains("CalculiX"),
            "Elmer 2D error should recommend 内置求解器 & CalculiX: {err_2d}"
        );

        // J2 plasticity -> recommends 内置求解器 + CalculiX
        p_el.physics.solid.formulation = SolidFormulation::Full3D;
        let mid = mesh.domains[0].material;
        p_el.materials[mid].yield_stress = "250e6".into();
        let err_j2 = write_elmer_case_with_options(
            &p_el,
            &params,
            &mesh,
            &dir,
            &ElmerExportOptions::default(),
        )
        .unwrap_err();
        assert!(
            err_j2.contains("内置求解器") && err_j2.contains("CalculiX"),
            "Elmer J2 error should recommend 内置求解器 & CalculiX: {err_j2}"
        );

        // LinearBuckling -> recommends 内置求解器 + CalculiX
        p_el.materials[mid].yield_stress.clear();
        p_el.study.kind = StudyKind::LinearBuckling;
        let err_buck = write_elmer_case_with_options(
            &p_el,
            &params,
            &mesh,
            &dir,
            &ElmerExportOptions::default(),
        )
        .unwrap_err();
        assert!(
            err_buck.contains("内置求解器") && err_buck.contains("CalculiX"),
            "Elmer buckling error should recommend 内置求解器 & CalculiX: {err_buck}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
