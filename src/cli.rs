//! Headless batch CLI mode for PhysicsCraft.
//!
//! Enables running mesh generation, internal/external FEM solves, parameter overrides,
//! result exports (VTU/PVD/VTK/CSV/HTML/JSON), built-in library queries, and toolchain
//! diagnostics without initializing a GUI window, display server, or GPU context.

use crate::app::StartupOptions;
use crate::fem::{self, CaseSolution, SolverMsg};
use crate::geometry;
use crate::mesh;
use crate::model::library::{application_library, AppLibraryEntry};
use crate::model::{
    evaluate_project_parameters, CouplingStrategy, LinearSolverKind, NonlinearSolverKind, Parameter,
    Project, StudyKind, TimeStepperKind,
};
use crate::results;
use crate::toolchain::{self, ToolHealth, ToolProbeReport};
use crate::vtu_export;
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;

/// Standard CLI exit codes.
pub const EXIT_OK: i32 = 0;
pub const EXIT_RUNTIME_ERROR: i32 = 1;
pub const EXIT_USAGE_ERROR: i32 = 2;
pub const EXIT_UNCONVERGED: i32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverBackend {
    Internal,
    Elmer,
    Calculix,
    OpenFoam,
}

impl SolverBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Internal => "internal",
            Self::Elmer => "elmer",
            Self::Calculix => "calculix",
            Self::OpenFoam => "openfoam",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "internal" | "builtin" | "fem" => Ok(Self::Internal),
            "elmer" | "elmersolver" => Ok(Self::Elmer),
            "calculix" | "ccx" => Ok(Self::Calculix),
            "openfoam" | "foam" => Ok(Self::OpenFoam),
            other => Err(format!(
                "不支持的求解器后端 `{other}`（可选: internal, elmer, calculix, openfoam）"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SolveArgs {
    pub project_file: Option<PathBuf>,
    pub library_id: Option<String>,
    pub backend: SolverBackend,
    pub linear_solver: Option<LinearSolverKind>,
    pub nonlinear_solver: Option<NonlinearSolverKind>,
    pub coupling: Option<CouplingStrategy>,
    pub aux_sweep_param: Option<String>,
    pub aux_sweep_values: Option<String>,
    pub aux_sweep_keep_intermediate: bool,
    pub aux_sweep_no_substep: bool,
    pub aux_sweep_min_ratio: Option<String>,
    pub solver_bin: String,
    pub work_dir: Option<PathBuf>,
    pub params: Vec<(String, String)>,
    pub local_sizes: Vec<String>,
    pub curvature_elements: Option<u32>,
    pub curvature_min_size: Option<String>,
    pub case_index: Option<usize>,
    pub export_vtu: Option<PathBuf>,
    pub export_pvd: Option<PathBuf>,
    pub export_vtk: Option<PathBuf>,
    pub export_csv: Option<PathBuf>,
    pub export_derived_csv: Option<PathBuf>,
    pub export_report: Option<PathBuf>,
    pub save_project: Option<PathBuf>,
    pub summary_json: Option<PathBuf>,
    pub json_stdout: bool,
    pub strict_converge: bool,
    pub quiet: bool,
}

impl Default for SolveArgs {
    fn default() -> Self {
        Self {
            project_file: None,
            library_id: None,
            backend: SolverBackend::Internal,
            linear_solver: None,
            nonlinear_solver: None,
            coupling: None,
            aux_sweep_param: None,
            aux_sweep_values: None,
            aux_sweep_keep_intermediate: false,
            aux_sweep_no_substep: false,
            aux_sweep_min_ratio: None,
            solver_bin: String::default(),
            work_dir: None,
            params: Vec::default(),
            local_sizes: Vec::default(),
            curvature_elements: None,
            curvature_min_size: None,
            case_index: None,
            export_vtu: None,
            export_pvd: None,
            export_vtk: None,
            export_csv: None,
            export_derived_csv: None,
            export_report: None,
            save_project: None,
            summary_json: None,
            json_stdout: false,
            strict_converge: false,
            quiet: false,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ValidateArgs {
    pub project_file: Option<PathBuf>,
    pub library_id: Option<String>,
    pub params: Vec<(String, String)>,
    pub local_sizes: Vec<String>,
    pub curvature_elements: Option<u32>,
    pub curvature_min_size: Option<String>,
    pub json: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DoctorArgs {
    pub json: bool,
    pub gmsh_bin: String,
    pub elmer_bin: String,
    pub calculix_bin: String,
    pub openfoam_bin: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LibraryCommand {
    List { json: bool },
    Export { id: String, output: PathBuf },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliCommand {
    Gui(StartupOptions),
    Help,
    Solve(SolveArgs),
    Validate(ValidateArgs),
    Doctor(DoctorArgs),
    Library(LibraryCommand),
}

pub fn usage_text() -> &'static str {
    "PhysicsCraft 多物理场仿真工作台 (GUI + 无头批处理 CLI)

用法:
  physiccraft [--open <project.json>] [--screenshot <file.png>]
  physiccraft solve (<project.json> | --library <id>) [选项]
  physiccraft validate (<project.json> | --library <id>) [--param <NAME=EXPR>] [--json]
  physiccraft doctor [--json] [--gmsh <path>] [--elmer <path>] [--calculix <path>] [--openfoam <path>]
  physiccraft library list [--json]
  physiccraft library export <id> <output.json>
  physiccraft help | -h | --help

GUI 选项:
  --open <path>                启动 GUI 并打开指定 JSON 工程文件
  --screenshot <path>          在无焦点窗口渲染约 120 帧，保存 PNG 后退出

无头求解 (solve) 选项:
  --library <id>               直接加载内置案例库模型（与 <project.json> 二选一）
  --backend <name>             求解后端: internal (默认) | elmer | calculix | openfoam
  --linear-solver <name>       内置线性求解器: cg | gmres | ldlt | lu | auto
  --nonlinear-solver <name>    非线性求解策略: picard | newton | auto
  --coupling <name>            多物理场耦合策略: segregated | fully-coupled
  --aux-sweep-param <NAME>     启用辅助扫描/载荷延拓并指定延拓参数名
  --aux-sweep-values <LIST>    辅助扫描目标值序列（如 0.2,0.5,1.0 或 range(0.1,0.1,1.0)）
  --aux-sweep-keep-intermediate 保留辅助扫描所有收敛中间步结果
  --aux-sweep-no-substep       禁用辅助扫描未收敛自动子步折半回退
  --aux-sweep-min-ratio <R>    辅助扫描自动子步最小步长比 (1e-6..=1.0)
  --solver-bin <path>          外部求解器可执行文件或安装目录覆盖路径
  --work-dir <dir>             外部求解器临时工作目录
  --param <NAME=EXPR>          覆盖或新增全局参数（可重复指定）
  --local-size <SPEC>          添加局部尺寸规则 <face|edge|vertex|ns>:<id>:<h_min>:<dist_max>（可重复）
  --curvature-elements <N>     启用曲率自适应加密并设置每 2π 弧度单元数 (4..=256)
  --curvature-min-size <H>     设置曲率自适应加密最小尺寸下限 [m]（需配合启用曲率加密）
  --case <index>               单工况导出使用的 0 基索引（默认最后一个工况）
  --export-vtu <file.vtu>      导出所选工况的 VTU 场文件
  --export-pvd <dir>           导出全部工况为 ParaView PVD + VTU 序列
  --export-vtk <file.vtk>      导出所选工况的旧版 VTK 文件
  --export-csv <file.csv>      导出所选工况的节点场 CSV
  --export-derived-csv <file>  导出派生值汇总/扫描表 CSV
  --export-report <file.html>  导出独立 HTML 仿真报告
  --save-project <file.json>   保存应用参数覆盖后的工程 JSON
  --summary-json <file|->      写出结构化 JSON 求解摘要（`-` 表示输出到标准输出）
  --json                       等价于 `--summary-json -`，并将日志转至 stderr
  --strict-converge            若存在未收敛工况则返回退出码 3
  -q, --quiet                  抑制过程日志输出"
}

/// Parse command-line arguments (excluding argv[0]).
pub fn parse_cli_args<I, S>(iter: I) -> Result<CliCommand, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let args: Vec<String> = iter.into_iter().map(Into::into).collect();
    let Some(first) = args.first().map(String::as_str) else {
        return Ok(CliCommand::Gui(StartupOptions::default()));
    };
    match first {
        "-h" | "--help" | "help" => Ok(CliCommand::Help),
        "solve" => {
            if args[1..].iter().any(|a| a == "-h" || a == "--help") {
                Ok(CliCommand::Help)
            } else {
                parse_solve_args(&args[1..]).map(CliCommand::Solve)
            }
        }
        "validate" => {
            if args[1..].iter().any(|a| a == "-h" || a == "--help") {
                Ok(CliCommand::Help)
            } else {
                parse_validate_args(&args[1..]).map(CliCommand::Validate)
            }
        }
        "doctor" => {
            if args[1..].iter().any(|a| a == "-h" || a == "--help") {
                Ok(CliCommand::Help)
            } else {
                parse_doctor_args(&args[1..]).map(CliCommand::Doctor)
            }
        }
        "library" => {
            if args[1..].iter().any(|a| a == "-h" || a == "--help") {
                Ok(CliCommand::Help)
            } else {
                parse_library_args(&args[1..]).map(CliCommand::Library)
            }
        }
        _ => parse_gui_args(&args),
    }
}

fn next_flag_value(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("参数 `{flag}` 缺少取值"))
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((k, v)) if k.starts_with("--") => (k, Some(v)),
        _ => (arg, None),
    }
}

fn parse_gui_args(args: &[String]) -> Result<CliCommand, String> {
    let mut opts = StartupOptions::default();
    let mut i = 0;
    while i < args.len() {
        let (flag, inline_val) = split_flag(&args[i]);
        match flag {
            "--screenshot" => {
                let val = match inline_val {
                    Some(v) => v.to_owned(),
                    None => next_flag_value(args, &mut i, "--screenshot")?,
                };
                opts.screenshot = Some(PathBuf::from(val));
            }
            "--open" => {
                let val = match inline_val {
                    Some(v) => v.to_owned(),
                    None => next_flag_value(args, &mut i, "--open")?,
                };
                opts.open_project = Some(PathBuf::from(val));
            }
            "-h" | "--help" => return Ok(CliCommand::Help),
            other => {
                eprintln!("忽略未知参数: {other}");
            }
        }
        i += 1;
    }
    Ok(CliCommand::Gui(opts))
}

fn parse_param_assignment(spec: &str) -> Result<(String, String), String> {
    let Some((raw_name, raw_expr)) = spec.split_once('=') else {
        return Err(format!(
            "无效的 --param 格式 `{spec}`，应为 `NAME=EXPR`（例如 `T_base=350`）"
        ));
    };
    let name = raw_name.trim();
    let expr = raw_expr.trim();
    if name.is_empty() || expr.is_empty() {
        return Err(format!("--param 的参数名与表达式均不能为空: `{spec}`"));
    }
    Ok((name.to_owned(), expr.to_owned()))
}

fn parse_solve_args(args: &[String]) -> Result<SolveArgs, String> {
    let mut out = SolveArgs::default();
    let mut i = 0;
    while i < args.len() {
        let (flag, inline_val) = split_flag(&args[i]);
        let mut take_val = |name: &str| -> Result<String, String> {
            match inline_val {
                Some(v) => Ok(v.to_owned()),
                None => next_flag_value(args, &mut i, name),
            }
        };
        match flag {
            "--library" => out.library_id = Some(take_val("--library")?),
            "--backend" => out.backend = SolverBackend::parse(&take_val("--backend")?)?,
            "--linear-solver" => {
                out.linear_solver = Some(LinearSolverKind::parse_cli(&take_val("--linear-solver")?)?);
            }
            "--nonlinear-solver" => {
                out.nonlinear_solver =
                    Some(NonlinearSolverKind::parse_cli(&take_val("--nonlinear-solver")?)?);
            }
            "--coupling" => {
                out.coupling = Some(CouplingStrategy::parse_cli(&take_val("--coupling")?)?);
            }
            "--aux-sweep-param" => out.aux_sweep_param = Some(take_val("--aux-sweep-param")?),
            "--aux-sweep-values" => out.aux_sweep_values = Some(take_val("--aux-sweep-values")?),
            "--aux-sweep-keep-intermediate" => out.aux_sweep_keep_intermediate = true,
            "--aux-sweep-no-substep" => out.aux_sweep_no_substep = true,
            "--aux-sweep-min-ratio" => {
                let raw = take_val("--aux-sweep-min-ratio")?;
                let parsed = raw
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| format!("无效的 --aux-sweep-min-ratio 数值: '{raw}'"))?;
                if !parsed.is_finite()
                    || !(crate::fem::MIN_AUX_STEP_RATIO..=1.0).contains(&parsed)
                {
                    return Err(format!(
                        "--aux-sweep-min-ratio 必须在 {}..=1.0 范围内，收到 '{raw}'",
                        crate::fem::MIN_AUX_STEP_RATIO
                    ));
                }
                out.aux_sweep_min_ratio = Some(raw);
            }
            "--solver-bin" => out.solver_bin = take_val("--solver-bin")?,
            "--work-dir" => out.work_dir = Some(PathBuf::from(take_val("--work-dir")?)),
            "--param" => out.params.push(parse_param_assignment(&take_val("--param")?)?),
            "--local-size" => {
                let raw = take_val("--local-size")?;
                parse_local_size_spec(&raw)?;
                out.local_sizes.push(raw);
            }
            "--curvature-elements" => {
                let raw = take_val("--curvature-elements")?;
                let n: u32 = raw
                    .parse()
                    .map_err(|_| format!("--curvature-elements 需要正整数，收到 `{raw}`"))?;
                if n < crate::model::MIN_CURVATURE_ELEMENTS_PER_2PI
                    || n > crate::model::MAX_CURVATURE_ELEMENTS_PER_2PI
                {
                    return Err(format!(
                        "--curvature-elements 必须在 {}..={} 范围内，收到 {n}",
                        crate::model::MIN_CURVATURE_ELEMENTS_PER_2PI,
                        crate::model::MAX_CURVATURE_ELEMENTS_PER_2PI
                    ));
                }
                out.curvature_elements = Some(n);
            }
            "--curvature-min-size" => {
                let raw = take_val("--curvature-min-size")?;
                let v: f64 = raw
                    .parse()
                    .map_err(|_| format!("--curvature-min-size 需要正浮点数，收到 `{raw}`"))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!("--curvature-min-size 必须为正有限数，收到 `{raw}`"));
                }
                out.curvature_min_size = Some(raw);
            }
            "--case" => {
                let raw = take_val("--case")?;
                let parsed: usize = raw
                    .parse()
                    .map_err(|_| format!("--case 需要非负整数，收到 `{raw}`"))?;
                out.case_index = Some(parsed);
            }
            "--export-vtu" => out.export_vtu = Some(PathBuf::from(take_val("--export-vtu")?)),
            "--export-pvd" => out.export_pvd = Some(PathBuf::from(take_val("--export-pvd")?)),
            "--export-vtk" => out.export_vtk = Some(PathBuf::from(take_val("--export-vtk")?)),
            "--export-csv" => out.export_csv = Some(PathBuf::from(take_val("--export-csv")?)),
            "--export-derived-csv" => {
                out.export_derived_csv = Some(PathBuf::from(take_val("--export-derived-csv")?));
            }
            "--export-report" => {
                out.export_report = Some(PathBuf::from(take_val("--export-report")?));
            }
            "--save-project" => {
                out.save_project = Some(PathBuf::from(take_val("--save-project")?));
            }
            "--summary-json" => {
                let v = take_val("--summary-json")?;
                if v == "-" {
                    out.json_stdout = true;
                } else {
                    out.summary_json = Some(PathBuf::from(v));
                }
            }
            "--json" => {
                if inline_val.is_some() {
                    return Err("`--json` 为开关选项，不接受 `=` 取值".to_owned());
                }
                out.json_stdout = true;
            }
            "--strict-converge" => {
                if inline_val.is_some() {
                    return Err("`--strict-converge` 为开关选项，不接受 `=` 取值".to_owned());
                }
                out.strict_converge = true;
            }
            "-q" | "--quiet" => {
                if inline_val.is_some() {
                    return Err("`--quiet` 为开关选项，不接受 `=` 取值".to_owned());
                }
                out.quiet = true;
            }
            other if other.starts_with('-') => {
                return Err(format!("solve 子命令不支持选项 `{other}`"));
            }
            positional => {
                if out.project_file.is_some() {
                    return Err(format!("多余的位置参数 `{positional}`"));
                }
                out.project_file = Some(PathBuf::from(positional));
            }
        }
        i += 1;
    }

    match (&out.project_file, &out.library_id) {
        (None, None) => {
            return Err("solve 需要指定 <project.json> 或 `--library <id>`".to_owned());
        }
        (Some(_), Some(_)) => {
            return Err("不能同时指定工程文件路径和 `--library <id>`".to_owned());
        }
        _ => {}
    }
    Ok(out)
}

fn parse_validate_args(args: &[String]) -> Result<ValidateArgs, String> {
    let mut out = ValidateArgs::default();
    let mut i = 0;
    while i < args.len() {
        let (flag, inline_val) = split_flag(&args[i]);
        let mut take_val = |name: &str| -> Result<String, String> {
            match inline_val {
                Some(v) => Ok(v.to_owned()),
                None => next_flag_value(args, &mut i, name),
            }
        };
        match flag {
            "--library" => out.library_id = Some(take_val("--library")?),
            "--param" => out.params.push(parse_param_assignment(&take_val("--param")?)?),
            "--local-size" => {
                let raw = take_val("--local-size")?;
                parse_local_size_spec(&raw)?;
                out.local_sizes.push(raw);
            }
            "--curvature-elements" => {
                let raw = take_val("--curvature-elements")?;
                let n: u32 = raw
                    .parse()
                    .map_err(|_| format!("--curvature-elements 需要正整数，收到 `{raw}`"))?;
                if n < crate::model::MIN_CURVATURE_ELEMENTS_PER_2PI
                    || n > crate::model::MAX_CURVATURE_ELEMENTS_PER_2PI
                {
                    return Err(format!(
                        "--curvature-elements 必须在 {}..={} 范围内，收到 {n}",
                        crate::model::MIN_CURVATURE_ELEMENTS_PER_2PI,
                        crate::model::MAX_CURVATURE_ELEMENTS_PER_2PI
                    ));
                }
                out.curvature_elements = Some(n);
            }
            "--curvature-min-size" => {
                let raw = take_val("--curvature-min-size")?;
                let v: f64 = raw
                    .parse()
                    .map_err(|_| format!("--curvature-min-size 需要正浮点数，收到 `{raw}`"))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!("--curvature-min-size 必须为正有限数，收到 `{raw}`"));
                }
                out.curvature_min_size = Some(raw);
            }
            "--json" => {
                if inline_val.is_some() {
                    return Err("`--json` 为开关选项，不接受 `=` 取值".to_owned());
                }
                out.json = true;
            }
            other if other.starts_with('-') => {
                return Err(format!("validate 子命令不支持选项 `{other}`"));
            }
            positional => {
                if out.project_file.is_some() {
                    return Err(format!("多余的位置参数 `{positional}`"));
                }
                out.project_file = Some(PathBuf::from(positional));
            }
        }
        i += 1;
    }

    match (&out.project_file, &out.library_id) {
        (None, None) => {
            return Err("validate 需要指定 <project.pcraft> 或 `--library <id>`".to_owned());
        }
        (Some(_), Some(_)) => {
            return Err("不能同时指定工程文件路径和 `--library <id>`".to_owned());
        }
        _ => {}
    }
    Ok(out)
}

fn parse_doctor_args(args: &[String]) -> Result<DoctorArgs, String> {
    let mut out = DoctorArgs::default();
    let mut i = 0;
    while i < args.len() {
        let (flag, inline_val) = split_flag(&args[i]);
        let mut take_val = |name: &str| -> Result<String, String> {
            match inline_val {
                Some(v) => Ok(v.to_owned()),
                None => next_flag_value(args, &mut i, name),
            }
        };
        match flag {
            "--json" => {
                if inline_val.is_some() {
                    return Err("`--json` 为开关选项，不接受 `=` 取值".to_owned());
                }
                out.json = true;
            }
            "--gmsh" => out.gmsh_bin = take_val("--gmsh")?,
            "--elmer" => out.elmer_bin = take_val("--elmer")?,
            "--calculix" => out.calculix_bin = take_val("--calculix")?,
            "--openfoam" => out.openfoam_bin = take_val("--openfoam")?,
            other => return Err(format!("doctor 子命令不支持参数 `{other}`")),
        }
        i += 1;
    }
    Ok(out)
}

fn parse_library_args(args: &[String]) -> Result<LibraryCommand, String> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err("library 需要子命令 `list` 或 `export <id> <output.json>`".to_owned());
    };
    match sub {
        "list" => {
            let mut json = false;
            for arg in &args[1..] {
                if arg == "--json" {
                    json = true;
                } else {
                    return Err(format!("library list 不支持参数 `{arg}`"));
                }
            }
            Ok(LibraryCommand::List { json })
        }
        "export" => {
            if args.len() != 3 {
                return Err("用法: physiccraft library export <id> <output.json>".to_owned());
            }
            Ok(LibraryCommand::Export {
                id: args[1].clone(),
                output: PathBuf::from(&args[2]),
            })
        }
        other => Err(format!(
            "未知的 library 子命令 `{other}`（可选: list, export）"
        )),
    }
}

/// Execute a parsed headless command and return the process exit code.
pub fn run_headless(cmd: CliCommand) -> i32 {
    match cmd {
        CliCommand::Help => {
            println!("{}", usage_text());
            EXIT_OK
        }
        CliCommand::Solve(args) => match execute_solve(&args) {
            Ok(report) => {
                if args.json_stdout {
                    match serde_json::to_string_pretty(&report) {
                        Ok(text) => println!("{text}"),
                        Err(e) => {
                            eprintln!("序列化 JSON 摘要失败: {e}");
                            return EXIT_RUNTIME_ERROR;
                        }
                    }
                } else if !args.quiet {
                    print_solve_summary(&report);
                }
                if args.strict_converge && !report.all_converged {
                    eprintln!("严格收敛检查未通过：至少有一个求解工况未收敛");
                    EXIT_UNCONVERGED
                } else if !report.all_converged && report.case_count == 0 {
                    eprintln!("求解未收敛且未产出任何工况结果");
                    EXIT_RUNTIME_ERROR
                } else {
                    EXIT_OK
                }
            }
            Err(e) => {
                eprintln!("错误: {e}");
                EXIT_RUNTIME_ERROR
            }
        },
        CliCommand::Validate(args) => match execute_validate(&args) {
            Ok(report) => {
                if args.json {
                    match serde_json::to_string_pretty(&report) {
                        Ok(text) => println!("{text}"),
                        Err(e) => {
                            eprintln!("序列化校验报告 JSON 失败: {e}");
                            return EXIT_RUNTIME_ERROR;
                        }
                    }
                } else {
                    print_validate_summary(&report);
                }
                EXIT_OK
            }
            Err(e) => {
                eprintln!("错误: {e}");
                EXIT_RUNTIME_ERROR
            }
        },
        CliCommand::Doctor(args) => match execute_doctor(&args) {
            Ok(text) => {
                println!("{text}");
                EXIT_OK
            }
            Err(e) => {
                eprintln!("错误: {e}");
                EXIT_RUNTIME_ERROR
            }
        },
        CliCommand::Library(cmd) => match execute_library(&cmd) {
            Ok(text) => {
                println!("{text}");
                EXIT_OK
            }
            Err(e) => {
                eprintln!("错误: {e}");
                EXIT_RUNTIME_ERROR
            }
        },
        CliCommand::Gui(_) => EXIT_OK,
    }
}

// ---------------------------------------------------------------------------
// Structured JSON DTOs
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct ValidateSummaryJson {
    pub project_name: String,
    pub physics: String,
    pub study: String,
    pub nodes: usize,
    pub tets: usize,
    pub mesh_quality: crate::mesh_quality::MeshQualitySummaryJson,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selection_warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SolveSummaryJson {
    pub project_name: String,
    pub physics: String,
    pub study: String,
    pub backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_solver: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nonlinear_solver: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coupling: Option<String>,
    pub nodes: usize,
    pub tets: usize,
    pub case_count: usize,
    pub selected_case: usize,
    pub all_converged: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub convergence_warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selection_warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_quality: Option<crate::mesh_quality::MeshQualitySummaryJson>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<StepSummaryJson>,
    pub cases: Vec<CaseSummaryJson>,
    pub exports: Vec<ExportRecordJson>,
}

#[derive(Clone, Debug, Serialize)]
pub struct StepSummaryJson {
    pub step_index: usize,
    pub label: String,
    pub dataset_id: String,
    pub case_count: usize,
    pub last_case_index: usize,
    pub all_converged: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ParamValueJson {
    pub name: String,
    pub value: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct CaseSummaryJson {
    pub index: usize,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_label: Option<String>,
    pub param_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_values: Vec<ParamValueJson>,
    pub converged: bool,
    pub iterations: usize,
    pub final_rel_residual: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_solver_used: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver_diagnostic: Option<String>,
    pub time_ms: Option<f64>,
    pub dof: usize,
    pub field: String,
    pub field_name: String,
    pub unit: String,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub avg: Option<f64>,
    pub eigenfrequency_hz: Option<f64>,
    pub frequency_hz: Option<f64>,
    pub buckling_factor: Option<f64>,
    pub probes: Vec<ProbeSummaryJson>,
    pub derived_values: Vec<DerivedSummaryJson>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ProbeSummaryJson {
    pub name: String,
    pub point: Option<[f64; 3]>,
    pub value: Option<f64>,
    pub unit: String,
    pub message: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DerivedSummaryJson {
    pub id: String,
    pub name: String,
    pub scope: String,
    pub value: Option<f64>,
    pub unit: String,
    pub measure: Option<f64>,
    pub message: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExportRecordJson {
    pub kind: String,
    pub path: String,
}

#[derive(Clone, Debug, Serialize)]
struct DoctorToolJson {
    kind: String,
    name: String,
    status: String,
    path: Option<String>,
    version: Option<String>,
    source: Option<String>,
    details: Vec<String>,
    message: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
struct DoctorReportJson {
    managed_tools_root: String,
    ready_count: usize,
    total_count: usize,
    tools: Vec<DoctorToolJson>,
}

#[derive(Clone, Debug, Serialize)]
struct LibraryItemJson {
    id: &'static str,
    title: &'static str,
    category: &'static str,
    physics: String,
    study: String,
    summary: &'static str,
}

// ---------------------------------------------------------------------------
// Execution helpers
// ---------------------------------------------------------------------------

fn finite_opt(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && parent != Path::new(".") {
            fs::create_dir_all(parent)
                .map_err(|e| format!("创建目录失败 ({}): {e}", parent.display()))?;
        }
    }
    Ok(())
}

fn load_solve_project(args: &SolveArgs) -> Result<Project, String> {
    let mut project = if let Some(lib_id) = &args.library_id {
        let entry = find_library_entry(lib_id)?;
        (entry.build)()
    } else if let Some(path) = &args.project_file {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("无法读取工程文件 ({}): {e}", path.display()))?;
        Project::from_json(&text)?
    } else {
        return Err("未提供工程文件或案例库 ID".to_owned());
    };

    for (name, expr) in &args.params {
        if let Some(existing) = project.parameters.iter_mut().find(|p| p.name.trim() == name.as_str()) {
            existing.expression = expr.clone();
        } else {
            project.parameters.push(Parameter {
                name: name.clone(),
                expression: expr.clone(),
                description: "CLI 覆盖参数".to_owned(),
            });
        }
    }
    for spec in &args.local_sizes {
        let mut rule = parse_local_size_spec(spec)?;
        rule.id = project.mesh.next_local_size_rule_id();
        project.mesh.local_size_rules.push(rule);
    }
    if let Some(n) = args.curvature_elements {
        project.mesh.curvature_refinement.enabled = true;
        project.mesh.curvature_refinement.elements_per_2pi = n;
    }
    if let Some(ms_raw) = &args.curvature_min_size {
        if !project.mesh.curvature_refinement.enabled {
            return Err(
                "--curvature-min-size 需要同时指定 --curvature-elements 或在工程中已启用曲率自适应加密"
                    .to_owned(),
            );
        }
        let ms: f64 = ms_raw
            .parse()
            .map_err(|_| format!("无效的 --curvature-min-size `{ms_raw}`"))?;
        project.mesh.curvature_refinement.min_size = ms;
    }
    project.mesh.validate_local_sizing(&project.named_selections)?;
    Ok(project)
}

/// Parse `--local-size <face|edge|vertex|ns>:<id>:<h_min>:<dist_max>`.
/// Splits `kind` from the left and `h_min:dist_max` from the right so legacy `selection_id`
/// values containing `:` remain intact.
fn parse_local_size_spec(spec: &str) -> Result<crate::model::LocalSizeRule, String> {
    let fmt_err = || {
        format!(
            "--local-size 格式应为 <face|edge|vertex|ns>:<id>:<h_min>:<dist_max>，收到 `{spec}`"
        )
    };
    let (kind_raw, rest) = spec.split_once(':').ok_or_else(fmt_err)?;
    let (id_and_h, dist_raw) = rest.rsplit_once(':').ok_or_else(fmt_err)?;
    let (id_raw, h_raw) = id_and_h.rsplit_once(':').ok_or_else(fmt_err)?;
    let kind = kind_raw.trim().to_ascii_lowercase();
    let id_str = id_raw.trim();
    let h_min: f64 = h_raw
        .trim()
        .parse()
        .map_err(|_| format!("--local-size h_min 无效: `{h_raw}`"))?;
    let dist_max: f64 = dist_raw
        .trim()
        .parse()
        .map_err(|_| format!("--local-size dist_max 无效: `{dist_raw}`"))?;
    if !h_min.is_finite() || h_min <= 0.0 {
        return Err(format!("--local-size h_min 必须为正有限数，收到 `{h_raw}`"));
    }
    if !dist_max.is_finite() || dist_max <= 0.0 {
        return Err(format!("--local-size dist_max 必须为正有限数，收到 `{dist_raw}`"));
    }
    let target = match kind.as_str() {
        "ns" | "selection" => {
            if id_str.is_empty() {
                return Err("--local-size 命名选择集 ID 不能为空".to_owned());
            }
            crate::model::LocalSizeTarget::NamedSelection {
                selection_id: id_str.to_owned(),
            }
        }
        "face" | "edge" | "vertex" => {
            let dim = match kind.as_str() {
                "face" => crate::topology::EntityDim::Face,
                "edge" => crate::topology::EntityDim::Edge,
                "vertex" => crate::topology::EntityDim::Vertex,
                _ => unreachable!(),
            };
            let entity_id: u32 = id_str
                .parse()
                .map_err(|_| format!("--local-size 实体 ID 必须为正整数，收到 `{id_str}`"))?;
            if entity_id == 0 {
                return Err("--local-size 实体 ID 必须 >= 1".to_owned());
            }
            crate::model::LocalSizeTarget::Entity { dim, entity_id }
        }
        other => {
            return Err(format!(
                "--local-size 目标类型不支持 `{other}`（支持 face | edge | vertex | ns）"
            ));
        }
    };
    Ok(crate::model::LocalSizeRule {
        id: String::new(),
        name: format!("CLI {kind}:{id_str}"),
        enabled: true,
        target,
        h_min,
        dist_max,
    })
}

fn find_library_entry(id: &str) -> Result<&'static AppLibraryEntry, String> {
    application_library()
        .iter()
        .find(|e| e.id == id)
        .ok_or_else(|| {
            let ids: Vec<&str> = application_library().iter().map(|e| e.id).collect();
            format!("未找到案例库模型 `{id}`（可用 ID: {}）", ids.join(", "))
        })
}

fn log_line(args: &SolveArgs, msg: &str) {
    if args.quiet {
        return;
    }
    if args.json_stdout {
        eprintln!("{msg}");
    } else {
        println!("{msg}");
    }
}

#[derive(Debug)]
enum CollectOutcome {
    Solved {
        cases: Vec<Arc<CaseSolution>>,
        warnings: Vec<String>,
    },
    NonConvergedAbort {
        message: String,
        warnings: Vec<String>,
    },
}

fn collect_selection_warnings(project: &Project) -> Vec<String> {
    let mut warnings = Vec::new();
    for ns in &project.named_selections {
        match ns.status {
            crate::topology::RebindStatus::Resolved => {}
            crate::topology::RebindStatus::Partial => {
                let detail = ns.status_message.as_deref().unwrap_or("部分实体未匹配");
                warnings.push(format!("命名选择「{}」部分解析：{detail}", ns.name));
            }
            crate::topology::RebindStatus::Unresolved => {
                let detail = ns.status_message.as_deref().unwrap_or("未找到匹配实体");
                warnings.push(format!("命名选择「{}」解析失败：{detail}", ns.name));
            }
        }
    }
    warnings
}

fn finalize_non_converged_abort(
    project: &Project,
    args: &SolveArgs,
    fallback_nodes: usize,
    fallback_tets: usize,
    mesh_quality: Option<crate::mesh_quality::MeshQualitySummaryJson>,
    exports: Vec<ExportRecordJson>,
    message: String,
    warnings: Vec<String>,
) -> Result<SolveSummaryJson, String> {
    let selection_warnings = collect_selection_warnings(project);
    if let Some(mq) = &mesh_quality {
        for w in &mq.warnings {
            eprintln!("网格质量告警: {w}");
        }
    }
    for w in &selection_warnings {
        eprintln!("命名选择告警: {w}");
    }
    if args.strict_converge || args.summary_json.is_some() {
        let summary = SolveSummaryJson {
            project_name: project.name.clone(),
            physics: project.physics.kind.label().to_owned(),
            study: project.study.kind.label().to_owned(),
            backend: args.backend.as_str().to_owned(),
            linear_solver: (args.backend == SolverBackend::Internal)
                .then(|| project.study.linear_solver.cli_name().to_owned()),
            nonlinear_solver: (args.backend == SolverBackend::Internal)
                .then(|| project.study.nonlinear.kind.cli_name().to_owned()),
            coupling: (args.backend == SolverBackend::Internal)
                .then(|| project.study.nonlinear.coupling.cli_name().to_owned()),
            nodes: fallback_nodes,
            tets: fallback_tets,
            case_count: 0,
            selected_case: 0,
            all_converged: false,
            convergence_warnings: warnings,
            selection_warnings,
            mesh_quality,
            steps: Vec::new(),
            cases: Vec::new(),
            exports,
        };
        if let Some(json_path) = &args.summary_json {
            ensure_parent_dir(json_path)?;
            let text = serde_json::to_string_pretty(&summary)
                .map_err(|e| format!("序列化求解摘要 JSON 失败: {e}"))?;
            fs::write(json_path, text)
                .map_err(|e| format!("写入摘要 JSON 失败 ({}): {e}", json_path.display()))?;
        }
        if args.strict_converge {
            return Ok(summary);
        }
    }
    Err(message)
}

fn collect_solver_cases(
    rx: Receiver<SolverMsg>,
    args: &SolveArgs,
) -> Result<CollectOutcome, String> {
    let mut indexed: Vec<(usize, Arc<CaseSolution>)> = Vec::new();
    let mut expected_cases: Option<usize> = None;
    let mut warnings: Vec<String> = Vec::new();
    while let Ok(msg) = rx.recv() {
        match msg {
            SolverMsg::Log(line) => {
                if (line.contains("未收敛")
                    || crate::sif::detect_elmer_non_convergence(&line).is_some())
                    && warnings.len() < 12
                    && !warnings.contains(&line)
                {
                    warnings.push(line.clone());
                }
                log_line(args, &line);
            }
            SolverMsg::Progress { .. } => {}
            SolverMsg::CaseDone { index, solution } => indexed.push((index, solution)),
            SolverMsg::Finished { cases } => {
                expected_cases = Some(cases);
                break;
            }
            SolverMsg::Failed { message } => {
                if message.contains("未收敛") {
                    if !warnings.contains(&message) && warnings.len() < 12 {
                        warnings.push(message.clone());
                    }
                    return Ok(CollectOutcome::NonConvergedAbort { message, warnings });
                }
                return Err(message);
            }
            SolverMsg::Cancelled => return Err("求解已取消".to_owned()),
        }
    }
    let Some(expected) = expected_cases else {
        return Err("求解线程异常提前终止（未收到完成信号）".to_owned());
    };
    if indexed.is_empty() {
        return Err("求解器未返回任何有效工况结果".to_owned());
    }
    if indexed.len() != expected {
        return Err(format!(
            "求解结果不完整：预期 {expected} 个工况，实际收到 {} 个",
            indexed.len()
        ));
    }
    indexed.sort_by_key(|(idx, _)| *idx);
    Ok(CollectOutcome::Solved {
        cases: indexed.into_iter().map(|(_, sol)| sol).collect(),
        warnings,
    })
}

static WORK_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn resolve_work_dir(args: &SolveArgs, suffix: &str) -> PathBuf {
    let base = if let Some(dir) = &args.work_dir {
        dir.clone()
    } else {
        let seq = WORK_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir_name = format!("physiccraft_cli_{suffix}_{}_{seq}", std::process::id());
        if let Some(proj) = &args.project_file {
            proj.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .join(dir_name)
        } else {
            PathBuf::from(dir_name)
        }
    };
    if base.is_absolute() {
        base
    } else {
        std::env::current_dir().unwrap_or_default().join(base)
    }
}

fn validate_project_params(project: &Project) -> Result<HashMap<String, f64>, String> {
    let (params, evals) = evaluate_project_parameters(project);
    if let Some((i, msg)) = evals
        .iter()
        .enumerate()
        .find_map(|(i, ev)| ev.error.as_ref().map(|e| (i, e.clone())))
    {
        let name = project.parameters.get(i).map(|p| p.name.as_str()).unwrap_or("?");
        return Err(format!("参数表存在错误：参数 '{name}' — {msg}"));
    }
    Ok(params)
}

fn prepare_params_and_mesh(
    project: &mut Project,
    params: &HashMap<String, f64>,
) -> Result<(Vec<geometry::ResolvedFeature>, Arc<mesh::MeshData>), String> {
    let has_import = !project.mesh.imported_mesh_path.trim().is_empty();
    let mut features = if has_import && project.geometry.is_empty() {
        Vec::new()
    } else {
        geometry::resolve_features(project, params)?
    };
    let mesh = mesh::generate_mesh(project, params)?;
    if has_import {
        project.sync_native_group_selections(&mesh.topology);
    }
    project.resolve_named_selections(&mesh.topology, mesh.bbox, params);
    if has_import && features.len() < mesh.domains.len() {
        for dom in &mesh.domains[features.len()..] {
            let ext = dom.bbox.extents().max(glam::DVec3::splat(1e-6));
            let center = (dom.bbox.min + dom.bbox.max) * 0.5;
            features.push(geometry::ResolvedFeature {
                index: dom.index,
                name: dom.name.clone(),
                center,
                shape: geometry::Shape::Box { half: ext * 0.5 },
                material: dom.material,
                color: [0.55, 0.65, 0.78],
                bbox: dom.bbox,
            });
        }
    }
    Ok((features, mesh))
}

fn run_external_single_case(
    project: &mut Project,
    params: &HashMap<String, f64>,
    args: &SolveArgs,
    work_dir: &Path,
) -> Result<(CollectOutcome, Arc<mesh::MeshData>), String> {
    let (features, mesh) = prepare_params_and_mesh(project, params)?;
    let mesh_for_summary = mesh.clone();
    let (tx, rx) = channel();
    let cancel = Arc::new(AtomicBool::new(false));

    match args.backend {
        SolverBackend::Elmer => {
            let opts = build_elmer_options(project, params)?;
            let solver = crate::sif::find_elmer_solver_with_override(&args.solver_bin)?;
            crate::sif::write_elmer_case_with_options(project, params, &mesh, work_dir, &opts)?;
            crate::sif::spawn_elmer_solver(
                &solver,
                work_dir,
                mesh,
                features,
                project.physics.kind,
                project.study.kind,
                opts,
                tx,
                cancel,
            )?;
        }
        SolverBackend::Calculix => {
            crate::calculix::validate_calculix_project(project)?;
            let solver = crate::calculix::find_calculix_solver(&args.solver_bin)?;
            let opts = crate::calculix::CalculixOptions {
                nlgeom: false,
                solver_path: args.solver_bin.clone(),
            };
            crate::calculix::write_calculix_case(project, params, &mesh, work_dir, &opts)?;
            crate::calculix::spawn_calculix_solver(
                &solver,
                work_dir,
                mesh,
                Arc::new(features),
                project.physics.kind,
                project.study.kind,
                project.mesh.element_order == crate::model::ElementOrder::QuadraticP2,
                tx,
                cancel,
            )?;
        }
        SolverBackend::OpenFoam => {
            crate::openfoam::validate_openfoam_project(project)?;
            let solver_name =
                crate::openfoam::openfoam_solver_name(project.physics.kind, project.study.kind)?;
            let solver_bin =
                crate::openfoam::find_openfoam_solver(solver_name, &args.solver_bin)?;
            let opts = crate::openfoam::OpenFoamOptions {
                turbulence: crate::openfoam::OpenFoamTurbulence::Laminar,
                max_iterations: project.study.max_iterations.clamp(50, 5000),
                bin_dir_override: args.solver_bin.clone(),
            };
            let summary =
                crate::openfoam::write_openfoam_case(project, params, &mesh, work_dir, &opts)?;
            crate::openfoam::spawn_openfoam_solver(
                &solver_bin,
                work_dir,
                mesh,
                Arc::new(features),
                project.physics.kind,
                project.study.kind,
                summary.rho,
                summary.max_steps,
                tx,
                cancel,
            )?;
        }
        SolverBackend::Internal => unreachable!(),
    }

    let outcome = collect_solver_cases(rx, args)?;
    if crate::external::is_sigint_cancelled() {
        return Err("求解已取消".to_owned());
    }
    Ok((outcome, mesh_for_summary))
}

fn run_external_solve(
    project: &mut Project,
    params: &HashMap<String, f64>,
    args: &SolveArgs,
) -> Result<(CollectOutcome, Arc<mesh::MeshData>), String> {
    let _sigint_guard = crate::external::SigintCancelGuard::install();
    let (backend_tag, ext_backend) = match args.backend {
        SolverBackend::Elmer => ("elmer", crate::external::ExternalBackend::Elmer),
        SolverBackend::Calculix => ("calculix", crate::external::ExternalBackend::CalculiX),
        SolverBackend::OpenFoam => ("openfoam", crate::external::ExternalBackend::OpenFoam),
        SolverBackend::Internal => unreachable!(),
    };
    crate::external::validate_external_backend_preflight(ext_backend, project)?;
    let base_work_dir = resolve_work_dir(args, backend_tag);

    if project.study.kind != StudyKind::Parametric {
        return run_external_single_case(project, params, args, &base_work_dir);
    }

    let combos = crate::model::expand_sweep_combinations(&project.study, params)?;
    let mut all_cases: Vec<Arc<CaseSolution>> = Vec::with_capacity(combos.len());
    let mut all_warnings: Vec<String> = Vec::new();
    let mut last_mesh: Option<Arc<mesh::MeshData>> = None;
    for (idx, tuple) in combos.into_iter().enumerate() {
        if crate::external::is_sigint_cancelled() {
            return Err("求解已取消".to_owned());
        }
        let mut case_project = project.clone();
        case_project.study.kind = StudyKind::Stationary;
        let label = crate::model::format_param_tuple_label(&tuple);
        let (case_params, evals) =
            crate::model::evaluate_project_parameters_with_overrides(project, &tuple);
        crate::model::validate_sweep_param_evals(project, &case_params, &evals, &label)?;
        let param_value = tuple.first().map(|(_, v)| *v);
        let case_dir = base_work_dir.join(format!("case_{idx}"));
        let (outcome, mesh) =
            run_external_single_case(&mut case_project, &case_params, args, &case_dir)?;
        last_mesh = Some(mesh.clone());
        match outcome {
            CollectOutcome::Solved { cases, warnings } => {
                all_warnings.extend(warnings);
                if let Some(mut sol) = cases.into_iter().last().map(|c| (*c).clone()) {
                    sol.param_value = param_value;
                    sol.param_values = tuple;
                    sol.case_label = label;
                    all_cases.push(Arc::new(sol));
                }
            }
            CollectOutcome::NonConvergedAbort { message, warnings } => {
                all_warnings.extend(warnings);
                return Ok((
                    CollectOutcome::NonConvergedAbort {
                        message: format!("工况 '{label}' 未收敛: {message}"),
                        warnings: all_warnings,
                    },
                    mesh,
                ));
            }
        }
    }
    let mesh = last_mesh.ok_or_else(|| "参数扫描未产生任何工况".to_owned())?;
    Ok((
        CollectOutcome::Solved {
            cases: all_cases,
            warnings: all_warnings,
        },
        mesh,
    ))
}

fn build_elmer_options(
    project: &Project,
    params: &HashMap<String, f64>,
) -> Result<crate::sif::ElmerExportOptions, String> {
    if !matches!(
        project.study.kind,
        StudyKind::Stationary | StudyKind::Transient | StudyKind::FrequencyDomain
    ) {
        return Err(format!(
            "Elmer 批处理后端暂不支持「{}」研究，请改用 `--backend internal`。",
            project.study.kind.label()
        ));
    }
    if project.study.kind == StudyKind::FrequencyDomain {
        crate::sif::parse_elmer_frequency_sweep(project, params)?;
    }
    let time = if project.study.kind == StudyKind::Transient {
        let bdf_order = match project.study.time_stepper {
            TimeStepperKind::Bdf1 => 1,
            TimeStepperKind::Bdf2 => 2,
            TimeStepperKind::CrankNicolson => {
                return Err(
                    "Elmer 批处理后端暂不支持 Crank-Nicolson 时间积分格式，请切换为 BDF1/BDF2 或改用 `--backend internal`。"
                        .to_owned(),
                );
            }
        };
        if !project.study.elmer_transient_segments.is_empty() {
            crate::sif::eval_elmer_transient_segments(
                &project.study.elmer_transient_segments,
                params,
                bdf_order,
            )?
        } else {
            let dt = crate::expr::eval(&project.study.time_step, params)
                .map_err(|e| format!("瞬态时间步长表达式无效: {e}"))?;
            if !dt.is_finite() || dt <= 0.0 {
                return Err(format!("瞬态时间步长必须大于 0，当前为 {dt}"));
            }
            crate::sif::ElmerTimeMode::Transient {
                timestep_size: dt,
                timestep_intervals: project.study.time_steps.max(1),
                output_interval: 1,
                bdf_order,
            }
        }
    } else {
        crate::sif::ElmerTimeMode::SteadyState
    };
    let opts = crate::sif::ElmerExportOptions {
        mode: crate::sif::ElmerPhysicsMode::Auto,
        time,
        abort_not_converged: project.study.elmer_abort_not_converged,
        binary_vtu: project.study.elmer_binary_vtu,
        additional_keywords: project.study.elmer_additional_keywords.clone(),
        linear_solver: project.study.elmer_linear_solver,
        newton_line_search: project.study.elmer_newton_line_search,
        nonlinear_tol: project.study.elmer_nonlinear_tol,
        nonlinear_max_iter: project.study.elmer_nonlinear_max_iter,
        mpi_procs: project.study.elmer_mpi_procs,
    };
    opts.validate(project.physics.kind)?;
    Ok(opts)
}

fn build_case_params(
    project: &Project,
    params: &HashMap<String, f64>,
    case: &CaseSolution,
) -> HashMap<String, f64> {
    let legacy = (project.study.kind == StudyKind::Parametric)
        .then(|| project.study.sweep_parameter.trim())
        .filter(|s| !s.is_empty());
    case.apply_params_for_project(project, params, legacy)
}

fn dispatch_cli_solve(
    project: &mut Project,
    params: &HashMap<String, f64>,
    args: &SolveArgs,
) -> Result<(CollectOutcome, Option<Arc<mesh::MeshData>>), String> {
    if args.backend == SolverBackend::Internal {
        let pregen_mesh = if !project.named_selections.is_empty() {
            mesh::generate_mesh(project, params).ok()
        } else {
            None
        };
        if let Some(m) = &pregen_mesh {
            project.resolve_named_selections(&m.topology, m.bbox, params);
        }
        let initial_mesh = if project.study.kind != StudyKind::Parametric {
            pregen_mesh.clone()
        } else {
            None
        };
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let project_for_thread = project.clone();
        let handle = std::thread::Builder::new()
            .name("cli-internal-solver".to_owned())
            .spawn(move || fem::run_study_with_mesh(project_for_thread, initial_mesh, tx, cancel))
            .map_err(|e| format!("启动求解线程失败: {e}"))?;
        let collected = collect_solver_cases(rx, args);
        handle
            .join()
            .map_err(|_| "内置求解线程发生异常崩溃 (panic)".to_owned())?;
        Ok((collected?, pregen_mesh))
    } else {
        let (o, m) = run_external_solve(project, params, args)?;
        Ok((o, Some(m)))
    }
}

fn select_active_case_index(args: &SolveArgs, case_len: usize) -> Result<usize, String> {
    if case_len == 0 {
        return Err("求解未产生任何工况".to_owned());
    }
    match args.case_index {
        Some(idx) if idx < case_len => Ok(idx),
        Some(idx) => Err(format!(
            "--case {idx} 超出范围（本次求解共产生 {case_len} 个工况，合法范围 0..={}）",
            case_len - 1
        )),
        None => Ok(case_len - 1),
    }
}

pub fn execute_solve(args: &SolveArgs) -> Result<SolveSummaryJson, String> {
    let mut project = load_solve_project(args)?;
    if let Some(ls) = args.linear_solver {
        project.study.linear_solver = ls;
    }
    if let Some(nl) = args.nonlinear_solver {
        project.study.nonlinear.kind = nl;
    }
    if let Some(c) = args.coupling {
        project.study.nonlinear.coupling = c;
    }
    if let Some(ref p_name) = args.aux_sweep_param {
        project.study.aux_sweep.enabled = true;
        project.study.aux_sweep.parameter.clone_from(p_name);
    }
    if let Some(ref vals) = args.aux_sweep_values {
        project.study.aux_sweep.enabled = true;
        project.study.aux_sweep.values.clone_from(vals);
    }
    if args.aux_sweep_keep_intermediate {
        project.study.aux_sweep.keep_intermediate_steps = true;
    }
    if args.aux_sweep_no_substep {
        project.study.aux_sweep.auto_substep = false;
    }
    if let Some(ref min_r) = args.aux_sweep_min_ratio {
        let parsed = min_r
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("无效的 --aux-sweep-min-ratio 数值: '{min_r}'"))?;
        project.study.aux_sweep.min_step_ratio = parsed;
    }
    let params = validate_project_params(&project)?;
    let mut exports = Vec::new();

    if let Some(save_path) = &args.save_project {
        ensure_parent_dir(save_path)?;
        let json = project.to_json()?;
        fs::write(save_path, json)
            .map_err(|e| format!("保存工程文件失败 ({}): {e}", save_path.display()))?;
        exports.push(ExportRecordJson {
            kind: "project".to_owned(),
            path: save_path.display().to_string(),
        });
    }

    let (outcome, fallback_mesh) = dispatch_cli_solve(&mut project, &params, args)?;

    let (cases, convergence_warnings) = match outcome {
        CollectOutcome::Solved { cases, warnings } => (cases, warnings),
        CollectOutcome::NonConvergedAbort { message, warnings } => {
            let abort_mesh = fallback_mesh.or_else(|| mesh::generate_mesh(&project, &params).ok());
            let (nodes, tets, mq) = abort_mesh.as_deref().map_or((0, 0, None), |m| {
                (
                    m.nodes.len(),
                    m.tets.len(),
                    Some(crate::mesh_quality::evaluate_mesh(m).to_summary_json()),
                )
            });
            return finalize_non_converged_abort(
                &project,
                args,
                nodes,
                tets,
                mq,
                exports,
                message,
                warnings,
            );
        }
    };

    let selected_case = select_active_case_index(args, cases.len())?;
    let active_case = &cases[selected_case];
    if !project.named_selections.is_empty() {
        let case_params = build_case_params(&project, &params, active_case);
        project.resolve_named_selections(
            &active_case.mesh.topology,
            active_case.mesh.bbox,
            &case_params,
        );
    }
    let selection_warnings = collect_selection_warnings(&project);

    let mut step_last_cases: Vec<(usize, String, usize)> = Vec::new();
    let mut step_summaries: Vec<StepSummaryJson> = Vec::new();
    for (ci, c) in cases.iter().enumerate() {
        if let Some(si) = c.step_index {
            let label = c
                .step_label
                .clone()
                .unwrap_or_else(|| format!("步骤 {}", si + 1));
            if let Some(entry) = step_last_cases.iter_mut().find(|(idx, _, _)| *idx == si) {
                entry.2 = ci;
            } else {
                step_last_cases.push((si, label.clone(), ci));
            }
            if let Some(ss) = step_summaries.iter_mut().find(|s| s.step_index == si) {
                ss.case_count += 1;
                ss.last_case_index = ci;
                ss.all_converged &= c.stats.converged;
            } else {
                step_summaries.push(StepSummaryJson {
                    step_index: si,
                    label,
                    dataset_id: format!("dset_step{}", si + 1),
                    case_count: 1,
                    last_case_index: ci,
                    all_converged: c.stats.converged,
                });
            }
        }
    }
    project.sync_step_datasets(&step_last_cases);

    validate_postproc_expressions(&project, &params, &cases)?;

    let case_summaries: Vec<CaseSummaryJson> = cases
        .iter()
        .enumerate()
        .map(|(index, case)| summarize_case(index, &project, &params, case))
        .collect::<Result<Vec<_>, _>>()?;
    for cs in &case_summaries {
        for (def, ev) in project.results.derived_values.iter().zip(cs.derived_values.iter()) {
            let has_expr = def
                .expression
                .as_deref()
                .is_some_and(|e| !e.trim().is_empty());
            if (has_expr || def.filter_enabled) && ev.value.is_none() {
                let msg = ev.message.as_deref().unwrap_or("求值失败");
                if def.filter_enabled && msg.starts_with(results::EMPTY_FILTER_HIT_PREFIX) {
                    continue;
                }
                return Err(format!(
                    "派生值「{}」表达式或条件过滤求值失败 (工况 {}): {msg}",
                    def.name, cs.label
                ));
            }
        }
    }

    run_exports(args, &project, &params, &cases, active_case, &mut exports)?;
    let all_converged = case_summaries.iter().all(|c| c.converged);

    let mesh_quality = crate::mesh_quality::evaluate_mesh(&active_case.mesh).to_summary_json();

    let summary = SolveSummaryJson {
        project_name: project.name.clone(),
        physics: project.physics.kind.label().to_owned(),
        study: project.study.kind.label().to_owned(),
        backend: args.backend.as_str().to_owned(),
        linear_solver: (args.backend == SolverBackend::Internal)
            .then(|| project.study.linear_solver.cli_name().to_owned()),
        nonlinear_solver: (args.backend == SolverBackend::Internal)
            .then(|| project.study.nonlinear.kind.cli_name().to_owned()),
        coupling: (args.backend == SolverBackend::Internal)
            .then(|| project.study.nonlinear.coupling.cli_name().to_owned()),
        nodes: active_case.mesh.nodes.len(),
        tets: active_case.mesh.tets.len(),
        case_count: cases.len(),
        selected_case,
        all_converged,
        convergence_warnings,
        selection_warnings,
        mesh_quality: Some(mesh_quality),
        steps: step_summaries,
        cases: case_summaries,
        exports,
    };

    if let Some(json_path) = &args.summary_json {
        ensure_parent_dir(json_path)?;
        let text = serde_json::to_string_pretty(&summary)
            .map_err(|e| format!("序列化求解摘要 JSON 失败: {e}"))?;
        fs::write(json_path, text)
            .map_err(|e| format!("写入摘要 JSON 失败 ({}): {e}", json_path.display()))?;
    }

    Ok(summary)
}


// Uses results::resolve_dataset_case_index.

fn validate_postproc_expressions(
    project: &Project,
    params: &HashMap<String, f64>,
    cases: &[Arc<CaseSolution>],
) -> Result<(), String> {
    for case in cases {
        let case_params = build_case_params(project, params, case);
        if project.results.plot_quantity == crate::model::PlotQuantity::CustomExpression {
            results::compute_plot_nodal_values(
                case,
                project,
                &case_params,
                crate::model::PlotQuantity::CustomExpression,
            )
            .map_err(|e| format!("自定义表达式求值失败 (工况 {}): {e}", case.case_label))?;
        }
        if project.results.filter_enabled {
            results::validate_filter_expression(
                case,
                project,
                &case_params,
                &project.results.filter_expr,
            )
            .map_err(|e| format!("3D 条件过滤表达式校验失败 (工况 {}): {e}", case.case_label))?;
        }
        if project.results.clip_enabled
            && project.results.clip_mode == crate::model::CutPlaneMode::Arbitrary
        {
            results::ResolvedClipPlane::from_arbitrary(&project.results.clip_arbitrary, &case_params)
                .map_err(|e| format!("斜切面参数校验失败 (工况 {}): {e}", case.case_label))?;
        }
    }
    for ds in &project.results.datasets {
        if let crate::model::DatasetKind::CutPlane {
            source,
            mode: crate::model::CutPlaneMode::Arbitrary,
            arbitrary,
            ..
        } = &ds.kind
        {
            if let Some(ci) = results::resolve_dataset_case_index(&project.results.datasets, source) {
                let target = cases.get(ci).ok_or_else(|| {
                    format!(
                        "截平面数据集「{}」({}) 绑定的工况 #{ci} 不存在",
                        ds.name, ds.id
                    )
                })?;
                let bound_params = build_case_params(project, params, target);
                results::ResolvedClipPlane::from_arbitrary(arbitrary, &bound_params)
                    .map_err(|e| format!("截平面数据集「{}」({}): {e}", ds.name, ds.id))?;
            } else {
                for case in cases {
                    let case_params = build_case_params(project, params, case);
                    results::ResolvedClipPlane::from_arbitrary(arbitrary, &case_params)
                        .map_err(|e| format!("截平面数据集「{}」({}): {e}", ds.name, ds.id))?;
                }
            }
        }
    }
    Ok(())
}

fn run_exports(
    args: &SolveArgs,
    project: &Project,
    params: &HashMap<String, f64>,
    cases: &[Arc<CaseSolution>],
    active_case: &CaseSolution,
    exports: &mut Vec<ExportRecordJson>,
) -> Result<(), String> {
    if let Some(path) = &args.export_vtu {
        ensure_parent_dir(path)?;
        vtu_export::export_case_vtu(path, active_case)?;
        exports.push(ExportRecordJson {
            kind: "vtu".to_owned(),
            path: path.display().to_string(),
        });
    }
    if let Some(dir) = &args.export_pvd {
        let pvd_path = vtu_export::export_solution_pvd(dir, &project.name, cases)?;
        exports.push(ExportRecordJson {
            kind: "pvd".to_owned(),
            path: pvd_path.display().to_string(),
        });
    }
    if let Some(path) = &args.export_vtk {
        ensure_parent_dir(path)?;
        results::export_vtk(path, &active_case.mesh, &active_case.result)?;
        exports.push(ExportRecordJson {
            kind: "vtk".to_owned(),
            path: path.display().to_string(),
        });
    }
    if let Some(path) = &args.export_csv {
        ensure_parent_dir(path)?;
        results::export_field_csv(path, &active_case.mesh, &active_case.result)?;
        exports.push(ExportRecordJson {
            kind: "csv".to_owned(),
            path: path.display().to_string(),
        });
    }
    if let Some(path) = &args.export_derived_csv {
        ensure_parent_dir(path)?;
        let sweep_param = (project.study.kind == StudyKind::Parametric)
            .then(|| project.study.sweep_parameter.trim())
            .filter(|s| !s.is_empty());
        let rows = results::evaluate_derived_values_sweep(
            &project.results.derived_values,
            project,
            params,
            cases,
            sweep_param,
        );
        results::export_derived_values_csv(path, &rows)?;
        exports.push(ExportRecordJson {
            kind: "derived_csv".to_owned(),
            path: path.display().to_string(),
        });
    }
    if let Some(path) = &args.export_report {
        ensure_parent_dir(path)?;
        results::export_html_report(path, project, active_case)?;
        exports.push(ExportRecordJson {
            kind: "html_report".to_owned(),
            path: path.display().to_string(),
        });
    }
    Ok(())
}

fn summarize_case(
    index: usize,
    project: &Project,
    params: &HashMap<String, f64>,
    case: &CaseSolution,
) -> Result<CaseSummaryJson, String> {
    let case_params = build_case_params(project, params, case);
    let (probes_raw, probe_unit) =
        if project.results.plot_quantity == crate::model::PlotQuantity::CustomExpression {
            let v = results::evaluate_probes_expression(
                &project.results.probes,
                case,
                project,
                &case_params,
                project.results.custom_expr.trim(),
            )
            .map_err(|e| format!("探针自定义表达式求值失败 (工况 {}): {e}", case.case_label))?;
            (v, project.results.custom_expr_unit.trim().to_owned())
        } else if project.results.plot_quantity != crate::model::PlotQuantity::Primary {
            let (vals, _lbl, unit) = results::compute_plot_nodal_values(
                case,
                project,
                &case_params,
                project.results.plot_quantity,
            )
            .map_err(|e| format!("探针派生场求值失败 (工况 {}): {e}", case.case_label))?;
            if vals.len() != case.mesh.nodes.len() {
                return Err(format!("派生场节点数与网格不匹配 (工况 {})", case.case_label));
            }
            (
                results::evaluate_probes(
                    &project.results.probes,
                    &case_params,
                    Some(&case.mesh),
                    Some(&vals),
                ),
                unit,
            )
        } else {
            (
                results::evaluate_probes(
                    &project.results.probes,
                    &case_params,
                    Some(&case.mesh),
                    Some(&case.result.values),
                ),
                case.result.unit.clone(),
            )
        };
    let probes = probes_raw
        .into_iter()
        .map(|p| ProbeSummaryJson {
            name: p.name,
            point: p.point.map(|pt| [pt.x, pt.y, pt.z]),
            value: p.value.and_then(finite_opt),
            unit: probe_unit.clone(),
            message: p.message,
        })
        .collect();

    let derived_values = results::evaluate_derived_values(
        &project.results.derived_values,
        project,
        &case_params,
        case,
    )
    .into_iter()
    .map(|d| DerivedSummaryJson {
        id: d.id,
        name: d.name,
        scope: d.scope_label,
        value: d.value.and_then(finite_opt),
        unit: d.unit,
        measure: d.measure.and_then(finite_opt),
        message: d.message,
    })
    .collect();

    Ok(CaseSummaryJson {
        index,
        label: case.case_label.clone(),
        step_index: case.step_index,
        step_label: case.step_label.clone(),
        param_value: case.param_value.and_then(finite_opt),
        param_values: case
            .param_values
            .iter()
            .filter_map(|(name, v)| {
                finite_opt(*v).map(|value| ParamValueJson {
                    name: name.clone(),
                    value,
                })
            })
            .collect(),
        converged: case.stats.converged,
        iterations: case.stats.iterations,
        final_rel_residual: finite_opt(case.stats.final_rel_residual),
        linear_solver_used: case.stats.linear_solver_used.clone(),
        solver_diagnostic: case.stats.solver_diagnostic.clone(),
        time_ms: finite_opt(case.stats.time_ms),
        dof: case.stats.dof,
        field: case.result.field.clone(),
        field_name: case.result.field_name.clone(),
        unit: case.result.unit.clone(),
        min: finite_opt(case.result.min),
        max: finite_opt(case.result.max),
        avg: finite_opt(case.result.avg),
        eigenfrequency_hz: case.result.eigenfrequency_hz.and_then(finite_opt),
        frequency_hz: case.result.frequency_hz.and_then(finite_opt),
        buckling_factor: case.result.buckling_factor.and_then(finite_opt),
        probes,
        derived_values,
    })
}

fn print_solve_summary(summary: &SolveSummaryJson) {
    println!(
        "工程: {} | 物理场: {} | 研究: {} | 后端: {}",
        summary.project_name, summary.physics, summary.study, summary.backend
    );
    println!(
        "网格: {} 节点 / {} 四面体 | 工况数: {} | 全部收敛: {}",
        summary.nodes,
        summary.tets,
        summary.case_count,
        if summary.all_converged { "是" } else { "否" }
    );
    if let Some(mq) = &summary.mesh_quality {
        println!("{}", mq.short_summary_line());
        for w in &mq.warnings {
            eprintln!("网格质量告警: {w}");
        }
    }
    if let Some(c) = summary.cases.get(summary.selected_case) {
        println!(
            "工况 [{}] {}: {} ({}) min={} avg={} max={} | iter={} | converged={}",
            c.index,
            c.label,
            c.field_name,
            c.unit,
            c.min.map(results::fmt_smart).unwrap_or_else(|| "N/A".into()),
            c.avg.map(results::fmt_smart).unwrap_or_else(|| "N/A".into()),
            c.max.map(results::fmt_smart).unwrap_or_else(|| "N/A".into()),
            c.iterations,
            c.converged
        );
        for p in &c.probes {
            if let Some(v) = p.value {
                if p.unit.is_empty() {
                    println!("  探针 [{}]: {}", p.name, results::fmt_smart(v));
                } else {
                    println!("  探针 [{}]: {} {}", p.name, results::fmt_smart(v), p.unit);
                }
            }
        }
        for d in &c.derived_values {
            if let Some(v) = d.value {
                if d.unit.trim().is_empty() {
                    println!("  派生值 [{}]: {}", d.name, results::fmt_smart(v));
                } else {
                    println!("  派生值 [{}]: {} {}", d.name, results::fmt_smart(v), d.unit);
                }
            } else if let Some(msg) = &d.message {
                println!("  派生值 [{}]: N/A ({msg})", d.name);
            }
        }
    }
    if !summary.all_converged {
        for w in &summary.convergence_warnings {
            println!("收敛告警: {w}");
        }
    }
    for w in &summary.selection_warnings {
        eprintln!("命名选择告警: {w}");
    }
    for exp in &summary.exports {
        println!("已导出 [{}]: {}", exp.kind, exp.path);
    }
}

pub fn execute_validate(args: &ValidateArgs) -> Result<ValidateSummaryJson, String> {
    let load_args = SolveArgs {
        project_file: args.project_file.clone(),
        library_id: args.library_id.clone(),
        params: args.params.clone(),
        local_sizes: args.local_sizes.clone(),
        curvature_elements: args.curvature_elements,
        curvature_min_size: args.curvature_min_size.clone(),
        ..Default::default()
    };
    let mut project = load_solve_project(&load_args)?;
    let params = validate_project_params(&project)?;
    let mesh = mesh::generate_mesh(&project, &params)?;
    if !project.mesh.imported_mesh_path.trim().is_empty() {
        project.sync_native_group_selections(&mesh.topology);
    }
    project.resolve_named_selections(&mesh.topology, mesh.bbox, &params);
    let mut selection_warnings = collect_selection_warnings(&project);
    selection_warnings.extend(project.validate_selection_bcs());
    let mesh_quality = crate::mesh_quality::evaluate_mesh(&mesh).to_summary_json();
    Ok(ValidateSummaryJson {
        project_name: project.name,
        physics: project.physics.kind.label().to_owned(),
        study: project.study.kind.label().to_owned(),
        nodes: mesh.nodes.len(),
        tets: mesh.tets.len(),
        mesh_quality,
        selection_warnings,
    })
}

fn print_validate_summary(report: &ValidateSummaryJson) {
    println!(
        "校验完成: {} | {} · {} | {} 节点 / {} 四面体 | 网格健康: {}",
        report.project_name,
        report.physics,
        report.study,
        report.nodes,
        report.tets,
        report.mesh_quality.health,
    );
    for w in &report.mesh_quality.warnings {
        eprintln!("网格质量告警: {w}");
    }
    for w in &report.selection_warnings {
        eprintln!("命名选择告警: {w}");
    }
}

pub fn execute_doctor(args: &DoctorArgs) -> Result<String, String> {
    let reports = toolchain::probe_all(
        &args.gmsh_bin,
        &args.elmer_bin,
        &args.calculix_bin,
        &args.openfoam_bin,
    );
    let ready_count = reports
        .iter()
        .filter(|r| matches!(r.health, ToolHealth::Ready { .. }))
        .count();

    if args.json {
        let dto = DoctorReportJson {
            managed_tools_root: toolchain::managed_tools_root().display().to_string(),
            ready_count,
            total_count: reports.len(),
            tools: reports.iter().map(tool_report_to_json).collect(),
        };
        return serde_json::to_string_pretty(&dto)
            .map_err(|e| format!("序列化诊断报告 JSON 失败: {e}"));
    }

    let mut lines = vec![
        format!(
            "PhysicsCraft 外部工具链诊断 ({ready_count}/{} 就绪)",
            reports.len()
        ),
        format!(
            "便携托管目录: {}",
            toolchain::managed_tools_root().display()
        ),
    ];
    for r in &reports {
        match &r.health {
            ToolHealth::Ready {
                path,
                version,
                source,
                details,
            } => {
                lines.push(format!(
                    "  [OK]   {:<10} {} ({}) -> {}",
                    r.kind.label(),
                    version,
                    source.label(),
                    path
                ));
                if !details.is_empty() {
                    lines.push(format!("         组件: {}", details.join(" | ")));
                }
            }
            ToolHealth::Warning { path, reason, .. } => {
                lines.push(format!(
                    "  [WARN] {:<10} {} ({})",
                    r.kind.label(),
                    reason,
                    path
                ));
            }
            ToolHealth::Missing { hint } => {
                lines.push(format!("  [MISS] {:<10} {}", r.kind.label(), hint));
            }
        }
    }
    Ok(lines.join("\n"))
}

fn tool_report_to_json(r: &ToolProbeReport) -> DoctorToolJson {
    match &r.health {
        ToolHealth::Ready {
            path,
            version,
            source,
            details,
        } => DoctorToolJson {
            kind: r.kind.id().to_owned(),
            name: r.kind.label().to_owned(),
            status: "ready".to_owned(),
            path: Some(path.clone()),
            version: Some(version.clone()),
            source: Some(source.label().to_owned()),
            details: details.clone(),
            message: None,
        },
        ToolHealth::Warning {
            path,
            source,
            reason,
        } => DoctorToolJson {
            kind: r.kind.id().to_owned(),
            name: r.kind.label().to_owned(),
            status: "warning".to_owned(),
            path: Some(path.clone()),
            version: None,
            source: Some(source.label().to_owned()),
            details: Vec::new(),
            message: Some(reason.clone()),
        },
        ToolHealth::Missing { hint } => DoctorToolJson {
            kind: r.kind.id().to_owned(),
            name: r.kind.label().to_owned(),
            status: "missing".to_owned(),
            path: None,
            version: None,
            source: None,
            details: Vec::new(),
            message: Some(hint.clone()),
        },
    }
}

pub fn execute_library(cmd: &LibraryCommand) -> Result<String, String> {
    match cmd {
        LibraryCommand::List { json } => {
            let items: Vec<LibraryItemJson> = application_library()
                .iter()
                .map(|e| LibraryItemJson {
                    id: e.id,
                    title: e.title,
                    category: e.category.label(),
                    physics: e.physics.label().to_owned(),
                    study: e.study.label().to_owned(),
                    summary: e.summary,
                })
                .collect();
            if *json {
                serde_json::to_string_pretty(&items)
                    .map_err(|e| format!("序列化案例库 JSON 失败: {e}"))
            } else {
                let mut lines = vec![format!("内置案例库（共 {} 个模型）:", items.len())];
                for item in &items {
                    lines.push(format!(
                        "  {:<20} | {:<10} | {} ({}) — {}",
                        item.id, item.category, item.title, item.study, item.summary
                    ));
                }
                Ok(lines.join("\n"))
            }
        }
        LibraryCommand::Export { id, output } => {
            let entry = find_library_entry(id)?;
            let project = (entry.build)();
            ensure_parent_dir(output)?;
            let json = project.to_json()?;
            fs::write(output, json)
                .map_err(|e| format!("写入案例 JSON 失败 ({}): {e}", output.display()))?;
            Ok(format!("已导出案例 `{id}` 到 {}", output.display()))
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_scratch_dir(tag: &str) -> PathBuf {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("cli_test_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        base
    }

    #[test]
    fn parse_cli_args_handles_gui_help_and_headless_subcommands() {
        assert_eq!(
            parse_cli_args(Vec::<String>::new()).unwrap(),
            CliCommand::Gui(StartupOptions::default())
        );
        assert_eq!(
            parse_cli_args(["--help"]).unwrap(),
            CliCommand::Help
        );
        assert_eq!(
            parse_cli_args(["library", "list", "--json"]).unwrap(),
            CliCommand::Library(LibraryCommand::List { json: true })
        );
        let cmd = parse_cli_args([
            "solve",
            "--library",
            "heat-block",
            "--param",
            "T_base=360",
            "--param=h_conv=25",
            "--backend",
            "internal",
            "--strict-converge",
            "--json",
        ])
        .unwrap();
        match cmd {
            CliCommand::Solve(args) => {
                assert_eq!(args.library_id.as_deref(), Some("heat-block"));
                assert_eq!(args.backend, SolverBackend::Internal);
                assert_eq!(
                    args.params,
                    vec![
                        ("T_base".to_owned(), "360".to_owned()),
                        ("h_conv".to_owned(), "25".to_owned()),
                    ]
                );
                assert!(args.strict_converge);
                assert!(args.json_stdout);
            }
            other => panic!("unexpected parsed command: {other:?}"),
        }
    }

    #[test]
    fn parse_solve_args_rejects_invalid_and_conflicting_inputs() {
        assert!(parse_cli_args(["solve"]).is_err());
        assert!(parse_cli_args(["solve", "a.json", "--library", "heat-block"]).is_err());
        assert!(parse_cli_args(["solve", "a.json", "--unknown-flag"]).is_err());
        assert!(parse_cli_args(["solve", "a.json", "--param", "badformat"]).is_err());
        assert!(parse_cli_args(["solve", "a.json", "--backend", "mystery"]).is_err());
        assert!(parse_cli_args(["solve", "a.json", "--case", "notanumber"]).is_err());
    }

    #[test]
    fn headless_solve_library_exports_all_artifacts_and_applies_param_override() {
        let dir = test_scratch_dir("solve_all");
        let vtu = dir.join("out.vtu");
        let pvd_dir = dir.join("pvd");
        let vtk = dir.join("out.vtk");
        let csv = dir.join("field.csv");
        let derived_csv = dir.join("derived.csv");
        let report = dir.join("report.html");
        let summary_json = dir.join("summary.json");
        let saved_project = dir.join("saved.json");

        let args = SolveArgs {
            library_id: Some("heat-block".to_owned()),
            params: vec![("T_base".to_owned(), "360".to_owned())],
            export_vtu: Some(vtu.clone()),
            export_pvd: Some(pvd_dir.clone()),
            export_vtk: Some(vtk.clone()),
            export_csv: Some(csv.clone()),
            export_derived_csv: Some(derived_csv.clone()),
            export_report: Some(report.clone()),
            save_project: Some(saved_project.clone()),
            summary_json: Some(summary_json.clone()),
            strict_converge: true,
            quiet: true,
            ..Default::default()
        };

        let summary = execute_solve(&args).expect("headless solve should succeed");
        assert!(summary.all_converged);
        assert_eq!(summary.case_count, 1);
        assert!(summary.nodes > 0 && summary.tets > 0);
        let c0 = &summary.cases[0];
        assert!(
            c0.max.unwrap_or(0.0) >= 359.5,
            "T_base=360 override should raise max temperature, got {:?}",
            c0.max
        );

        for path in [&vtu, &vtk, &csv, &derived_csv, &report, &summary_json, &saved_project] {
            let meta = fs::metadata(path)
                .unwrap_or_else(|e| panic!("expected exported file {}: {e}", path.display()));
            assert!(meta.len() > 0, "exported file {} should be non-empty", path.display());
        }
        assert!(pvd_dir.is_dir());

        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&summary_json).unwrap()).unwrap();
        assert_eq!(parsed["all_converged"], true);
        assert_eq!(parsed["backend"], "internal");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn library_export_then_solve_file_and_reject_oob_case() {
        let dir = test_scratch_dir("lib_roundtrip");
        let proj_path = dir.join("model.json");
        let msg = execute_library(&LibraryCommand::Export {
            id: "heat-block".to_owned(),
            output: proj_path.clone(),
        })
        .unwrap();
        assert!(msg.contains("heat-block"));
        assert!(proj_path.is_file());

        let ok_args = SolveArgs {
            project_file: Some(proj_path.clone()),
            quiet: true,
            ..Default::default()
        };
        let summary = execute_solve(&ok_args).unwrap();
        assert!(summary.all_converged);

        let bad_case_args = SolveArgs {
            project_file: Some(proj_path),
            case_index: Some(99),
            quiet: true,
            ..Default::default()
        };
        let err = execute_solve(&bad_case_args).unwrap_err();
        assert!(err.contains("--case 99"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn doctor_and_library_list_emit_valid_json() {
        let lib_json = execute_library(&LibraryCommand::List { json: true }).unwrap();
        let lib_val: serde_json::Value = serde_json::from_str(&lib_json).unwrap();
        assert!(lib_val.as_array().is_some_and(|arr| arr.len() >= 8));

        let doc_json = execute_doctor(&DoctorArgs {
            json: true,
            ..Default::default()
        })
        .unwrap();
        let doc_val: serde_json::Value = serde_json::from_str(&doc_json).unwrap();
        assert_eq!(doc_val["total_count"], 4);
        assert_eq!(doc_val["tools"].as_array().map(Vec::len), Some(4));
    }

    #[test]
    fn subcommand_help_and_review_edge_cases_are_handled() {
        assert_eq!(parse_cli_args(["solve", "--help"]).unwrap(), CliCommand::Help);
        assert_eq!(parse_cli_args(["doctor", "-h"]).unwrap(), CliCommand::Help);
        assert_eq!(parse_cli_args(["library", "--help"]).unwrap(), CliCommand::Help);

        // Unique default work dirs across consecutive calls; explicit work_dir preserved.
        let a = resolve_work_dir(&SolveArgs::default(), "calculix");
        let b = resolve_work_dir(&SolveArgs::default(), "calculix");
        assert_ne!(a, b);
        let dir = test_scratch_dir("trim_param");
        let explicit = dir.join("explicit_work_dir");
        let c = resolve_work_dir(
            &SolveArgs {
                work_dir: Some(explicit.clone()),
                ..Default::default()
            },
            "calculix",
        );
        assert_eq!(c, explicit);

        // Whitespace-padded parameter name should update existing parameter instead of duplicating.
        let mut proj = crate::model::Project::demo();
        proj.parameters[0].name = format!(" {} ", proj.parameters[0].name);
        let target_name = proj.parameters[0].name.trim().to_owned();
        let proj_path = dir.join("padded.json");
        fs::write(&proj_path, proj.to_json().unwrap()).unwrap();
        let loaded = load_solve_project(&SolveArgs {
            project_file: Some(proj_path.clone()),
            params: vec![(target_name.clone(), "0.25".to_owned())],
            ..Default::default()
        })
        .unwrap();
        assert_eq!(loaded.parameters.len(), proj.parameters.len());
        assert!(validate_project_params(&loaded).is_ok());

        // Invalid --param must not overwrite --save-project before validation.
        let sentinel = "ORIGINAL_CONTENT";
        let save_target = dir.join("protected.json");
        fs::write(&save_target, sentinel).unwrap();
        let err = execute_solve(&SolveArgs {
            project_file: Some(proj_path),
            params: vec![(target_name, "undefined_symbol_xyz".to_owned())],
            save_project: Some(save_target.clone()),
            quiet: true,
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.contains("参数表存在错误"));
        assert_eq!(fs::read_to_string(&save_target).unwrap(), sentinel);

        // Elmer study & time-stepper guards.
        let mut p = crate::model::Project::demo();
        let params = validate_project_params(&p).unwrap();
        p.study.kind = StudyKind::Parametric;
        assert!(build_elmer_options(&p, &params).is_err());
        p.study.kind = StudyKind::Transient;
        p.study.time_stepper = TimeStepperKind::Bdf1;
        assert!(matches!(
            build_elmer_options(&p, &params).unwrap().time,
            crate::sif::ElmerTimeMode::Transient { bdf_order: 1, .. }
        ));
        p.study.time_stepper = TimeStepperKind::CrankNicolson;
        assert!(build_elmer_options(&p, &params).is_err());

        // Truncated solver stream without Finished must fail.
        let (tx, rx) = channel();
        drop(tx);
        let trunc_err = collect_solver_cases(rx, &SolveArgs { quiet: true, ..Default::default() })
            .unwrap_err();
        assert!(trunc_err.contains("未收到完成信号"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_multiparam_sweep_emits_tuple_json_and_derived_csv() {
        let dir = test_scratch_dir("multiparam_sweep");
        let proj_path = dir.join("proj.json");
        let json_path = dir.join("summary.json");
        let derived_csv_path = dir.join("derived.csv");
        let mut p = crate::model::Project::demo();
        p.mesh.preset = crate::model::MeshPreset::Coarser;
        p.study.kind = StudyKind::Parametric;
        p.study.sweep_combine_mode = crate::model::SweepCombineMode::Specified;
        p.study.sweep_params = vec![
            crate::model::SweepParamSpec {
                parameter: "h_conv".into(),
                values: "10, 50".into(),
            },
            crate::model::SweepParamSpec {
                parameter: "T_amb".into(),
                values: "290, 310".into(),
            },
        ];
        p.results.derived_values.push(crate::model::DerivedValueDef {
            id: "dv_max".into(),
            name: "T_max".into(),
            kind: crate::model::DerivedValueKind::VolumeMax,
            domain: None,
            boundary: None,
            point: [String::new(), String::new(), String::new()],
            expression: None,
            custom_unit: String::new(),
            filter_enabled: false,
            filter_expr: String::new(),
        });
        fs::write(&proj_path, p.to_json().unwrap()).unwrap();
        let report = execute_solve(&SolveArgs {
            project_file: Some(proj_path),
            summary_json: Some(json_path.clone()),
            export_derived_csv: Some(derived_csv_path.clone()),
            quiet: true,
            ..Default::default()
        })
        .unwrap();
        assert!(report.all_converged);
        assert_eq!(report.cases.len(), 2);
        assert_eq!(report.cases[0].label, "h_conv=10, T_amb=290");
        assert_eq!(report.cases[1].label, "h_conv=50, T_amb=310");
        assert_eq!(report.cases[0].param_values.len(), 2);
        assert_eq!(report.cases[0].param_values[0].name, "h_conv");
        assert_eq!(report.cases[0].param_values[1].name, "T_amb");
        let summary_text = fs::read_to_string(&json_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&summary_text).unwrap();
        assert_eq!(parsed["cases"][0]["param_values"].as_array().unwrap().len(), 2);
        let csv_text = fs::read_to_string(&derived_csv_path).unwrap();
        let header = csv_text.lines().next().unwrap();
        assert!(header.starts_with("case,h_conv,T_amb,"), "unexpected header: {header}");
        assert_eq!(csv_text.lines().count(), 3);
        let _ = fs::remove_dir_all(&dir);
    }
    #[test]
    fn non_converged_abort_with_summary_json_without_strict_converge_still_errors() {
        let dir = test_scratch_dir("non_conv_abort");
        let proj = crate::model::Project::demo();
        let warnings = vec!["Elmer 检测到未收敛: NONLINEAR ITERATION DID NOT CONVERGE".to_owned()];

        // 1. --summary-json WITHOUT --strict-converge: writes diagnostic JSON AND returns Err
        let json_non_strict = dir.join("abort_non_strict.json");
        let non_strict_args = SolveArgs {
            backend: SolverBackend::Elmer,
            summary_json: Some(json_non_strict.clone()),
            strict_converge: false,
            quiet: true,
            ..Default::default()
        };
        let err = finalize_non_converged_abort(
            &proj,
            &non_strict_args,
            12,
            24,
            None,
            Vec::new(),
            "ElmerSolver 非零退出（未收敛）".to_owned(),
            warnings.clone(),
        )
        .unwrap_err();
        assert!(err.contains("未收敛"));
        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&json_non_strict).unwrap()).unwrap();
        assert!(!parsed["all_converged"].as_bool().unwrap_or(true));
        assert_eq!(parsed["case_count"], 0);
        assert_eq!(parsed["convergence_warnings"].as_array().map(Vec::len), Some(1));

        // 2. --summary-json WITH --strict-converge: writes diagnostic JSON AND returns Ok(summary)
        //    so run_headless maps !all_converged to EXIT_UNCONVERGED (3).
        let json_strict = dir.join("abort_strict.json");
        let strict_args = SolveArgs {
            backend: SolverBackend::Elmer,
            summary_json: Some(json_strict.clone()),
            strict_converge: true,
            quiet: true,
            ..Default::default()
        };
        let mq = crate::mesh_quality::evaluate_raw(&[], &[]).to_summary_json();
        let summary = finalize_non_converged_abort(
            &proj,
            &strict_args,
            12,
            24,
            Some(mq),
            Vec::new(),
            "ElmerSolver 非零退出（未收敛）".to_owned(),
            warnings,
        )
        .unwrap();
        assert!(!summary.all_converged);
        assert_eq!(summary.case_count, 0);
        assert!(summary.mesh_quality.is_some());
        let parsed_strict: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&json_strict).unwrap()).unwrap();
        assert!(!parsed_strict["all_converged"].as_bool().unwrap_or(true));
        assert_eq!(parsed_strict["case_count"], 0);
        assert!(parsed_strict["mesh_quality"].is_object());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_subcommand_parses_and_runs_without_solver() {
        let cmd = parse_cli_args(["validate", "--library", "heat-block", "--json"]).unwrap();
        let CliCommand::Validate(args) = cmd else {
            panic!("expected CliCommand::Validate");
        };
        assert_eq!(args.library_id.as_deref(), Some("heat-block"));
        assert!(args.json);

        let report = execute_validate(&args).unwrap();
        assert!(report.nodes > 0);
        assert!(report.tets > 0);
        assert!(!report.mesh_quality.health.is_empty());

        let dir = test_scratch_dir("validate_sel_warn");
        let mut proj = crate::model::Project::demo();
        proj.named_selections.push(crate::model::NamedSelection {
            id: "ns_missing".to_owned(),
            name: "missing_group".to_owned(),
            dim: crate::topology::EntityDim::Face,
            rule: crate::model::SelectionRule::NativeGroup {
                tag: Some(9999),
                name: String::default(),
            },
            resolved_ids: Vec::new(),
            status: crate::topology::RebindStatus::Unresolved,
            status_message: None,
        });
        let ppath = dir.join("proj.pcraft");
        fs::write(&ppath, proj.to_json().unwrap()).unwrap();
        let file_args = ValidateArgs {
            project_file: Some(ppath),
            ..Default::default()
        };
        let file_report = execute_validate(&file_args).unwrap();
        assert_eq!(file_report.selection_warnings.len(), 1);
        assert!(file_report.selection_warnings[0].contains("missing_group"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_non_convergence_without_prior_log_produces_abort_outcome() {
        let (tx, rx) = channel();
        tx.send(SolverMsg::Failed {
            message: "牛顿迭代未收敛".to_owned(),
        })
        .unwrap();
        drop(tx);
        let outcome =
            collect_solver_cases(rx, &SolveArgs { quiet: true, ..Default::default() }).unwrap();
        match outcome {
            CollectOutcome::NonConvergedAbort { message, warnings } => {
                assert!(message.contains("未收敛"));
                assert_eq!(warnings, vec!["牛顿迭代未收敛".to_owned()]);
            }
            CollectOutcome::Solved { .. } => panic!("expected NonConvergedAbort"),
        }
    }


    #[test]
    fn cli_parses_local_size_and_curvature_flags_and_validates() {
        let ok = parse_solve_args(&[
            "--library".into(),
            "heat-block".into(),
            "--local-size".into(),
            "face:1:0.008:0.025".into(),
            "--curvature-elements".into(),
            "16".into(),
            "--curvature-min-size".into(),
            "0.002".into(),
        ])
        .unwrap();
        assert_eq!(ok.local_sizes.len(), 1);
        assert_eq!(ok.curvature_elements, Some(16));
        assert_eq!(ok.curvature_min_size.as_deref(), Some("0.002"));
        let colon_ns = parse_local_size_spec("ns:ns_box:hot:0.005:0.02").unwrap();
        assert_eq!(
            colon_ns.target,
            crate::model::LocalSizeTarget::NamedSelection {
                selection_id: "ns_box:hot".into()
            }
        );
        let lonely_ms = SolveArgs {
            library_id: Some("heat-block".into()),
            curvature_min_size: Some("0.003".into()),
            ..SolveArgs::default()
        };
        assert!(load_solve_project(&lonely_ms).is_err());

        // Reject invalid local-size and curvature inputs
        assert!(parse_solve_args(&[
            "--library".into(),
            "heat-block".into(),
            "--local-size".into(),
            "face:1:-0.01:0.02".into(),
        ])
        .is_err());
        assert!(parse_solve_args(&[
            "--library".into(),
            "heat-block".into(),
            "--local-size".into(),
            "domain:1:0.01:0.02".into(),
        ])
        .is_err());
        assert!(parse_solve_args(&[
            "--library".into(),
            "heat-block".into(),
            "--curvature-elements".into(),
            "0".into(),
        ])
        .is_err());
        assert!(parse_solve_args(&[
            "--library".into(),
            "heat-block".into(),
            "--curvature-min-size".into(),
            "NaN".into(),
        ])
        .is_err());

        // End-to-end validate with local size flag refines mesh cleanly
        let base_val = execute_validate(&ValidateArgs {
            library_id: Some("heat-block".into()),
            ..Default::default()
        })
        .unwrap();
        let ref_val = execute_validate(&ValidateArgs {
            library_id: Some("heat-block".into()),
            local_sizes: vec!["face:1:0.006:0.025".into()],
            ..Default::default()
        })
        .unwrap();
        assert!(
            ref_val.tets > base_val.tets,
            "CLI --local-size should refine mesh ({} vs {})",
            ref_val.tets,
            base_val.tets
        );
        assert_eq!(ref_val.mesh_quality.inverted_count, 0);
    }

    #[test]
    fn cli_solve_custom_expression_derived_value_and_fail_closed() {
        let target_base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("target"));
        let dir = target_base.join("test_tmp").join(format!(
            "physiccraft_phase2_1_cli_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let entry = find_library_entry("heat-block").unwrap();
        let mut proj = (entry.build)();
        proj.results.derived_values.push(crate::model::DerivedValueDef {
            id: "dv_c".into(),
            name: "AvgCelsius".into(),
            kind: crate::model::DerivedValueKind::VolumeAverage,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: Some("T - 273.15".into()),
            custom_unit: "°C".into(),
            filter_enabled: false,
            filter_expr: String::default(),
        });
        proj.results.plot_quantity = crate::model::PlotQuantity::CustomExpression;
        proj.results.custom_expr = "T - 273.15".into();
        proj.results.custom_expr_unit = "°C".into();
        let ok_path = dir.join("ok.json");
        let csv_path = dir.join("derived.csv");
        fs::write(&ok_path, proj.to_json().unwrap()).unwrap();

        let summary = execute_solve(&SolveArgs {
            project_file: Some(ok_path),
            export_derived_csv: Some(csv_path.clone()),
            quiet: true,
            ..Default::default()
        })
        .unwrap();
        let dv = summary.cases[0]
            .derived_values
            .iter()
            .find(|d| d.id == "dv_c")
            .unwrap();
        assert!(dv.value.is_some());
        assert_eq!(dv.unit, "°C");
        // AvgCelsius should be roughly avg(T) - 273.15
        let avg_k = summary.cases[0].avg.unwrap();
        assert!((dv.value.unwrap() - (avg_k - 273.15)).abs() < 5.0);
        let csv = fs::read_to_string(&csv_path).unwrap();
        assert!(csv.contains("AvgCelsius"));
        for p in &summary.cases[0].probes {
            assert_eq!(p.unit, "°C");
        }

        // Invalid custom expression must fail closed
        let mut bad_expr_proj = (entry.build)();
        bad_expr_proj.results.derived_values.push(crate::model::DerivedValueDef {
            id: "dv_bad".into(),
            name: "BadExpr".into(),
            kind: crate::model::DerivedValueKind::VolumeAverage,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: Some("nonexistent_var + 1".into()),
            custom_unit: String::default(),
            filter_enabled: false,
            filter_expr: String::default(),
        });
        let bad_expr_path = dir.join("bad_expr.json");
        fs::write(&bad_expr_path, bad_expr_proj.to_json().unwrap()).unwrap();
        assert!(execute_solve(&SolveArgs {
            project_file: Some(bad_expr_path),
            quiet: true,
            ..Default::default()
        })
        .is_err());

        // Zero-normal arbitrary cut-plane must fail closed
        let mut bad_plane_proj = (entry.build)();
        bad_plane_proj.results.clip_enabled = true;
        bad_plane_proj.results.clip_mode = crate::model::CutPlaneMode::Arbitrary;
        bad_plane_proj.results.clip_arbitrary.normal = ["0".into(), "0".into(), "0".into()];
        let bad_plane_path = dir.join("bad_plane.json");
        fs::write(&bad_plane_path, bad_plane_proj.to_json().unwrap()).unwrap();
        assert!(execute_solve(&SolveArgs {
            project_file: Some(bad_plane_path),
            quiet: true,
            ..Default::default()
        })
        .is_err());

        // Probe-only singularity (finite at nodes, div-by-zero at probe) must fail closed
        let mut bad_probe_proj = (entry.build)();
        bad_probe_proj.results.plot_quantity = crate::model::PlotQuantity::CustomExpression;
        bad_probe_proj.results.custom_expr = "1 / (x - 0.0371)".into();
        bad_probe_proj.results.probes = vec![crate::model::ProbeDef {
            name: "SingularityProbe".into(),
            x: "0.0371".into(),
            y: "0.02".into(),
            z: "0.02".into(),
        }];
        let bad_probe_path = dir.join("bad_probe.json");
        fs::write(&bad_probe_path, bad_probe_proj.to_json().unwrap()).unwrap();
        assert!(execute_solve(&SolveArgs {
            project_file: Some(bad_probe_path),
            quiet: true,
            ..Default::default()
        })
        .is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_solve_conditional_filter_derived_and_fail_closed() {
        let target_base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("target"));
        let dir = target_base.join("test_tmp").join(format!(
            "physiccraft_cond_filter_cli_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let entry = find_library_entry("heat-block").unwrap();
        let mut proj = (entry.build)();
        proj.results.filter_enabled = true;
        proj.results.filter_expr = "T > 290".into();
        proj.results.derived_values.push(crate::model::DerivedValueDef {
            id: "dv_filt".into(),
            name: "HotZoneAvg".into(),
            kind: crate::model::DerivedValueKind::VolumeAverage,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::default(),
            filter_enabled: true,
            filter_expr: "x > 0.05".into(),
        });
        proj.results.derived_values.push(crate::model::DerivedValueDef {
            id: "dv_empty".into(),
            name: "EmptyZone".into(),
            kind: crate::model::DerivedValueKind::VolumeIntegral,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: Some("T - 273.15".into()),
            custom_unit: "°C".into(),
            filter_enabled: true,
            filter_expr: "T > 99999".into(),
        });
        let p_ok = dir.join("ok.json");
        fs::write(&p_ok, proj.to_json().unwrap()).unwrap();
        let summary = execute_solve(&SolveArgs {
            project_file: Some(p_ok),
            quiet: true,
            ..Default::default()
        })
        .unwrap();
        let dv_filt = summary.cases[0]
            .derived_values
            .iter()
            .find(|d| d.id == "dv_filt")
            .unwrap();
        assert!(dv_filt.value.is_some());
        let dv_empty = summary.cases[0]
            .derived_values
            .iter()
            .find(|d| d.id == "dv_empty")
            .unwrap();
        assert!(dv_empty.value.is_none());
        assert_eq!(dv_empty.measure, Some(0.0));
        assert!(dv_empty
            .message
            .as_deref()
            .unwrap_or("")
            .starts_with(results::EMPTY_FILTER_HIT_PREFIX));

        // Invalid 3D filter_expr must fail closed
        let mut bad_3d = (entry.build)();
        bad_3d.results.filter_enabled = true;
        bad_3d.results.filter_expr = "   ".into();
        let p_bad3d = dir.join("bad3d.json");
        fs::write(&p_bad3d, bad_3d.to_json().unwrap()).unwrap();
        assert!(execute_solve(&SolveArgs {
            project_file: Some(p_bad3d),
            quiet: true,
            ..Default::default()
        })
        .is_err());

        // Invalid per-DV filter_expr must fail closed
        let mut bad_dv = (entry.build)();
        bad_dv.results.derived_values.push(crate::model::DerivedValueDef {
            id: "dv_badf".into(),
            name: "BadFilter".into(),
            kind: crate::model::DerivedValueKind::VolumeAverage,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::default(),
            filter_enabled: true,
            filter_expr: "unknown_var > 1".into(),
        });
        let p_baddv = dir.join("baddv.json");
        fs::write(&p_baddv, bad_dv.to_json().unwrap()).unwrap();
        assert!(execute_solve(&SolveArgs {
            project_file: Some(p_baddv),
            quiet: true,
            ..Default::default()
        })
        .is_err());

        // Invalid domain with filter_enabled must fail closed (not masked as empty filter hit)
        let mut bad_dom = (entry.build)();
        bad_dom.results.derived_values.push(crate::model::DerivedValueDef {
            id: "dv_baddom".into(),
            name: "BadDomFilter".into(),
            kind: crate::model::DerivedValueKind::VolumeAverage,
            domain: Some(99),
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::default(),
            filter_enabled: true,
            filter_expr: "T > 0".into(),
        });
        let p_baddom = dir.join("baddom.json");
        fs::write(&p_baddom, bad_dom.to_json().unwrap()).unwrap();
        assert!(execute_solve(&SolveArgs {
            project_file: Some(p_baddom),
            quiet: true,
            ..Default::default()
        })
        .is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_linear_solver_flag_parses_and_rejects_invalid() {
        for (raw, expected) in [
            ("cg", LinearSolverKind::IterativeCg),
            ("gmres", LinearSolverKind::Gmres),
            ("ldlt", LinearSolverKind::DirectLdlt),
            ("lu", LinearSolverKind::DirectLu),
            ("auto", LinearSolverKind::Auto),
        ] {
            let cmd = parse_cli_args(["solve", "--library", "heat_sink", "--linear-solver", raw]).unwrap();
            match cmd {
                CliCommand::Solve(args) => assert_eq!(args.linear_solver, Some(expected)),
                other => panic!("expected Solve command, got {other:?}"),
            }
        }
        assert!(parse_cli_args(["solve", "--library", "heat_sink", "--linear-solver", "unknown"]).is_err());
    }

    #[test]
    fn cli_nonlinear_solver_and_coupling_flags_parse_and_reject_invalid() {
        for (raw, expected) in [
            ("picard", NonlinearSolverKind::Picard),
            ("newton", NonlinearSolverKind::DampedNewton),
        ] {
            let cmd =
                parse_cli_args(["solve", "--library", "heat_sink", "--nonlinear-solver", raw]).unwrap();
            match cmd {
                CliCommand::Solve(args) => assert_eq!(args.nonlinear_solver, Some(expected)),
                other => panic!("expected Solve command, got {other:?}"),
            }
        }
        for (raw, expected) in [
            ("segregated", CouplingStrategy::Segregated),
            ("coupled", CouplingStrategy::FullyCoupled),
        ] {
            let cmd = parse_cli_args(["solve", "--library", "heat_sink", "--coupling", raw]).unwrap();
            match cmd {
                CliCommand::Solve(args) => assert_eq!(args.coupling, Some(expected)),
                other => panic!("expected Solve command, got {other:?}"),
            }
        }
        assert!(parse_cli_args(["solve", "--library", "heat_sink", "--nonlinear-solver", "bogus"]).is_err());
        assert!(parse_cli_args(["solve", "--library", "heat_sink", "--coupling", "bogus"]).is_err());
    }
}
