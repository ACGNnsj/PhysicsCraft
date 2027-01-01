//! External toolchain diagnostics, auto-discovery, SHA-256 verification, and
//! portable archive deployment for Gmsh, Elmer, CalculiX, and OpenFOAM.
//!
//! Zero external crate dependencies: implements streaming FIPS 180-4 SHA-256 in
//! pure Rust and invokes system `curl` / `tar` / `unzip` with Zip-Slip and
//! symlink-escape pre-validation.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Supported external simulation backends managed by PhysicsCraft.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ToolchainKind {
    Gmsh,
    Elmer,
    CalculiX,
    OpenFoam,
}

impl ToolchainKind {
    pub const ALL: [ToolchainKind; 4] = [
        ToolchainKind::Gmsh,
        ToolchainKind::Elmer,
        ToolchainKind::CalculiX,
        ToolchainKind::OpenFoam,
    ];

    pub fn id(self) -> &'static str {
        match self {
            ToolchainKind::Gmsh => "gmsh",
            ToolchainKind::Elmer => "elmer",
            ToolchainKind::CalculiX => "calculix",
            ToolchainKind::OpenFoam => "openfoam",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ToolchainKind::Gmsh => "Gmsh",
            ToolchainKind::Elmer => "Elmer FEM",
            ToolchainKind::CalculiX => "CalculiX (ccx)",
            ToolchainKind::OpenFoam => "OpenFOAM",
        }
    }

    pub fn role(self) -> &'static str {
        match self {
            ToolchainKind::Gmsh => "CAD / STEP 网格划分与二阶四面体生成",
            ToolchainKind::Elmer => "多物理场耦合、传热、电磁与频域/瞬态求解",
            ToolchainKind::CalculiX => "结构力学、塑性、屈曲、模态与热-力耦合",
            ToolchainKind::OpenFoam => "不可压缩层流、RANS 湍流与共轭传热 (CHT)",
        }
    }

    pub fn candidate_executables(self) -> &'static [&'static str] {
        if cfg!(windows) {
            match self {
                ToolchainKind::Gmsh => &["gmsh.exe", "gmsh"],
                ToolchainKind::Elmer => &["ElmerSolver.exe", "ElmerSolver"],
                ToolchainKind::CalculiX => &[
                    "ccx.exe",
                    "ccx_static.exe",
                    "ccx_2.22.exe",
                    "ccx_2.21.exe",
                    "ccx_2.20.exe",
                ],
                ToolchainKind::OpenFoam => &["simpleFoam.exe", "simpleFoam"],
            }
        } else {
            match self {
                ToolchainKind::Gmsh => &["gmsh"],
                ToolchainKind::Elmer => &["ElmerSolver"],
                ToolchainKind::CalculiX => &["ccx", "ccx_static", "ccx_2.22", "ccx_2.21", "ccx_2.20"],
                ToolchainKind::OpenFoam => &["simpleFoam"],
            }
        }
    }

    /// Official portable package metadata for the current OS / architecture.
    pub fn default_portable_spec(self) -> PortableSpec {
        match self {
            ToolchainKind::Gmsh => {
                let (url, name) = if cfg!(target_os = "windows") {
                    (
                        "https://gmsh.info/bin/Windows/gmsh-4.13.1-Windows64.zip",
                        "gmsh-4.13.1-Windows64.zip",
                    )
                } else if cfg!(target_os = "macos") {
                    if cfg!(target_arch = "aarch64") {
                        (
                            "https://gmsh.info/bin/MacOS/gmsh-4.13.1-MacOSARM.dmg",
                            "gmsh-4.13.1-MacOSARM.dmg",
                        )
                    } else {
                        (
                            "https://gmsh.info/bin/MacOS/gmsh-4.13.1-MacOSX.dmg",
                            "gmsh-4.13.1-MacOSX.dmg",
                        )
                    }
                } else {
                    (
                        "https://gmsh.info/bin/Linux/gmsh-4.13.1-Linux64.tgz",
                        "gmsh-4.13.1-Linux64.tgz",
                    )
                };
                PortableSpec {
                    supports_one_click: !cfg!(target_os = "macos"),
                    default_url: url,
                    archive_name: name,
                    notes: if cfg!(target_os = "macos") {
                        "macOS 推荐使用 `brew install gmsh`，或直接指定已下载的便携 `.tgz` 归档与 SHA-256。"
                    } else {
                        "官方便携压缩包体积约 40 MB，下载解压后即用，无需管理员权限。"
                    },
                }
            }
            ToolchainKind::CalculiX => PortableSpec {
                supports_one_click: true,
                default_url: "",
                archive_name: if cfg!(windows) {
                    "calculix-portable-win64.zip"
                } else {
                    "calculix-portable.tar.gz"
                },
                notes: "可填入 CalculiX (ccx) 便携归档 URL 或选择本地 `.zip`/`.tar.gz` 包并校验 SHA-256；Linux/macOS 亦可用 `apt install calculix-ccx` / `brew install calculix-ccx`。",
            },
            ToolchainKind::Elmer => PortableSpec {
                supports_one_click: true,
                default_url: "",
                archive_name: if cfg!(windows) {
                    "elmer-portable-win64.zip"
                } else {
                    "elmer-portable.tar.gz"
                },
                notes: "支持一键部署便携版 Elmer 归档（含 SHA-256 校验）；也支持通过系统包管理器或 `ELMER_HOME` 环境变量接入。",
            },
            ToolchainKind::OpenFoam => PortableSpec {
                supports_one_click: false,
                default_url: "",
                archive_name: "",
                notes: "OpenFOAM 体积较大且依赖系统 MPI/动态库环境，建议通过官方包/WSL2/Docker 安装后 source `etc/bashrc`，或直接指定 `FOAM_APPBIN` 目录。",
            },
        }
    }
}

/// Metadata describing portable deployment support for a backend.
#[derive(Clone, Copy, Debug)]
pub struct PortableSpec {
    pub supports_one_click: bool,
    pub default_url: &'static str,
    pub archive_name: &'static str,
    pub notes: &'static str,
}

/// How an external executable was located.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathSource {
    Override,
    Managed,
    SystemPath,
    CommonDir,
}

impl PathSource {
    pub fn label(self) -> &'static str {
        match self {
            PathSource::Override => "手动指定",
            PathSource::Managed => "便携托管目录",
            PathSource::SystemPath => "系统 PATH / 环境变量",
            PathSource::CommonDir => "常见安装目录",
        }
    }
}

/// Diagnostic health state for one external toolchain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolHealth {
    Ready {
        path: String,
        version: String,
        source: PathSource,
        details: Vec<String>,
    },
    Warning {
        path: String,
        source: PathSource,
        reason: String,
    },
    Missing {
        hint: String,
    },
}

/// Complete diagnostic report for a single backend.
#[derive(Clone, Debug)]
pub struct ToolProbeReport {
    pub kind: ToolchainKind,
    pub health: ToolHealth,
}

/// Result of a successful portable deployment.
#[derive(Clone, Debug)]
pub struct DeployOutcome {
    pub kind: ToolchainKind,
    pub install_dir: PathBuf,
    pub executable_path: String,
    pub sha256: String,
    pub sha256_verified: bool,
}

/// Background messages streamed to the UI while deploying a portable package.
#[derive(Clone, Debug)]
pub enum DeployMsg {
    Progress(String),
    Done(Result<DeployOutcome, String>),
}

// ---------------------------------------------------------------------------
// Managed portable directory & unified discovery
// ---------------------------------------------------------------------------

/// Root directory where PhysicsCraft stores managed portable toolchains.
/// Respects `PHYSICCRAFT_TOOLS_DIR` when set; never falls back to world-writable `/tmp`.
pub fn managed_tools_root() -> PathBuf {
    if let Ok(custom) = std::env::var("PHYSICCRAFT_TOOLS_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if cfg!(windows) {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(local).join("PhysicsCraft").join("tools");
        }
    } else if cfg!(target_os = "macos") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("PhysicsCraft")
                .join("tools");
        }
    } else {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("physiccraft").join("tools");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("physiccraft")
                .join("tools");
        }
    }
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(".physiccraft_tools")
}

/// Subdirectory inside [`managed_tools_root`] dedicated to `kind`.
pub fn managed_tool_dir(kind: ToolchainKind) -> PathBuf {
    managed_tools_root().join(kind.id())
}

fn managed_backup_dir(root: &Path, kind: ToolchainKind) -> PathBuf {
    root.join(format!(".backup_{}", kind.id()))
}

/// Recover from an interrupted swap if `target_dir` is absent while `backup_dir` remains.
fn recover_interrupted_backup(root: &Path, kind: ToolchainKind) {
    let target = root.join(kind.id());
    let backup = managed_backup_dir(root, kind);
    if !target.exists() && backup.is_dir() {
        let _ = fs::rename(&backup, &target);
    }
}

/// Verify that `candidate` resolves inside `root` after canonicalization (blocks symlink escape).
fn is_contained_in(root: &Path, candidate: &Path) -> bool {
    let (Ok(canon_root), Ok(canon_cand)) = (fs::canonicalize(root), fs::canonicalize(candidate))
    else {
        return false;
    };
    canon_cand.starts_with(&canon_root)
}

/// Search `root` up to depth 4 (BFS) for a candidate executable matching `kind`,
/// rejecting any symlink or directory that resolves outside `root`.
pub fn find_executable_in_tree(root: &Path, kind: ToolchainKind) -> Option<PathBuf> {
    if !root.is_dir() {
        return None;
    }
    let names = kind.candidate_executables();
    let mut queue: VecDeque<(PathBuf, usize)> = VecDeque::new();
    queue.push_back((root.to_path_buf(), 0));
    while let Some((dir, depth)) = queue.pop_front() {
        if !is_contained_in(root, &dir) {
            continue;
        }
        for name in names {
            let cand = dir.join(name);
            if cand.is_file() && is_contained_in(root, &cand) {
                return Some(cand);
            }
        }
        if depth >= 4 {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut subdirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir() && is_contained_in(root, p))
            .collect();
        subdirs.sort_by(|a, b| {
            let a_bin = a.file_name().is_some_and(|n| n.eq_ignore_ascii_case("bin"));
            let b_bin = b.file_name().is_some_and(|n| n.eq_ignore_ascii_case("bin"));
            b_bin.cmp(&a_bin).then_with(|| a.cmp(b))
        });
        for sub in subdirs {
            queue.push_back((sub, depth + 1));
        }
    }
    None
}

/// Locate a managed portable executable for `kind`, recovering any interrupted backup first.
pub fn find_managed_binary(kind: ToolchainKind) -> Option<String> {
    let root = managed_tools_root();
    recover_interrupted_backup(&root, kind);
    find_executable_in_tree(&root.join(kind.id()), kind).map(|p| absolutize(&p))
}

pub fn absolutize(p: &Path) -> String {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        fs::canonicalize(p)
            .or_else(|_| std::env::current_dir().map(|cwd| cwd.join(p)))
            .unwrap_or_else(|_| p.to_path_buf())
    };
    abs.to_string_lossy().into_owned()
}

/// Unified override resolver shared by both diagnostics and runtime backend finders.
/// Accepts either an executable file path or an installation / `bin` directory and
/// always returns an absolute path so child processes with custom working dirs succeed.
pub fn resolve_override_path(kind: ToolchainKind, override_path: &str) -> Result<String, String> {
    let trimmed = override_path.trim();
    let p = Path::new(trimmed);
    if p.is_file() {
        return Ok(absolutize(p));
    }
    if p.is_dir() {
        for sub in [p.to_path_buf(), p.join("bin")] {
            for name in kind.candidate_executables() {
                let cand = sub.join(name);
                if cand.is_file() {
                    return Ok(absolutize(&cand));
                }
            }
        }
        return Err(format!("指定目录中未找到 {} 可执行文件: {trimmed}", kind.label()));
    }
    Err(format!("指定的 {} 路径不存在: {trimmed}", kind.label()))
}

fn common_search_dirs(kind: ToolchainKind) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if cfg!(windows) {
        let roots = [
            std::env::var("ProgramFiles").unwrap_or_else(|_| r"C:\Program Files".into()),
            std::env::var("ProgramFiles(x86)").unwrap_or_default(),
            std::env::var("LOCALAPPDATA").unwrap_or_default(),
            std::env::var("ProgramData").unwrap_or_default(),
        ];
        for r in roots.into_iter().filter(|s| !s.is_empty()) {
            let base = PathBuf::from(&r);
            match kind {
                ToolchainKind::Gmsh => {
                    dirs.push(base.join("Gmsh"));
                    dirs.push(base.join("gmsh"));
                }
                ToolchainKind::Elmer => {
                    dirs.push(base.join("Elmer").join("bin"));
                    dirs.push(base.join("ElmerFEM").join("bin"));
                }
                ToolchainKind::CalculiX => {
                    dirs.push(base.join("CalculiX"));
                    dirs.push(base.join("CalculiX").join("bin"));
                    dirs.push(base.join("bConverged").join("CalculiX").join("bin"));
                }
                ToolchainKind::OpenFoam => {
                    dirs.push(base.join("OpenFOAM"));
                }
            }
        }
    } else {
        dirs.push(PathBuf::from("/usr/local/bin"));
        dirs.push(PathBuf::from("/usr/bin"));
        dirs.push(PathBuf::from("/opt/homebrew/bin"));
        dirs.push(PathBuf::from("/opt/local/bin"));
        if kind == ToolchainKind::OpenFoam {
            if let Ok(appbin) = std::env::var("FOAM_APPBIN") {
                if !appbin.trim().is_empty() {
                    dirs.insert(0, PathBuf::from(appbin.trim()));
                }
            }
            for base in ["/usr/lib/openfoam", "/opt"] {
                if let Ok(entries) = fs::read_dir(base) {
                    for entry in entries.flatten() {
                        let p = entry.path();
                        let name = p
                            .file_name()
                            .map(|n| n.to_string_lossy().to_ascii_lowercase())
                            .unwrap_or_default();
                        if name.contains("openfoam") {
                            let platforms = p.join("platforms");
                            if let Ok(plats) = fs::read_dir(&platforms) {
                                for plat in plats.flatten() {
                                    dirs.push(plat.path().join("bin"));
                                }
                            }
                            dirs.push(p.join("bin"));
                        }
                    }
                }
            }
        }
    }
    dirs
}

/// Search common platform install directories for `kind` (shared with runtime finders).
pub fn find_in_common_dirs(kind: ToolchainKind) -> Option<String> {
    let names = kind.candidate_executables();
    for dir in common_search_dirs(kind) {
        for name in names {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(absolutize(&cand));
            }
        }
    }
    None
}

/// Search common OpenFOAM directories for a specific solver executable (e.g. `pimpleFoam`).
pub fn find_openfoam_in_common_dirs(exe_name: &str) -> Option<String> {
    for dir in common_search_dirs(ToolchainKind::OpenFoam) {
        let cand = dir.join(exe_name);
        if cand.is_file() {
            return Some(absolutize(&cand));
        }
    }
    None
}

fn resolve_tool_path(kind: ToolchainKind, override_path: &str) -> Result<(String, PathSource), String> {
    if kind == ToolchainKind::OpenFoam {
        let has_override = !override_path.trim().is_empty();
        let found = crate::openfoam::find_openfoam_solver("simpleFoam", override_path)?;
        let source = if has_override {
            PathSource::Override
        } else if is_on_path(&found) {
            PathSource::SystemPath
        } else {
            PathSource::CommonDir
        };
        return Ok((found, source));
    }

    if !override_path.trim().is_empty() {
        let resolved = resolve_override_path(kind, override_path)?;
        return Ok((resolved, PathSource::Override));
    }

    if let Some(managed) = find_managed_binary(kind) {
        return Ok((managed, PathSource::Managed));
    }

    let backend_res = match kind {
        ToolchainKind::Gmsh => crate::gmsh::find_gmsh_binary(""),
        ToolchainKind::Elmer => crate::sif::find_elmer_solver(),
        ToolchainKind::CalculiX => crate::calculix::find_calculix_solver(""),
        ToolchainKind::OpenFoam => crate::openfoam::find_openfoam_solver("simpleFoam", ""),
    };
    if let Ok(found) = backend_res {
        let source = if find_in_common_dirs(kind).as_deref() == Some(found.as_str())
            && !is_on_path(&found)
        {
            PathSource::CommonDir
        } else {
            PathSource::SystemPath
        };
        return Ok((found, source));
    }

    Err(backend_res.unwrap_err())
}

fn is_on_path(exe_path: &str) -> bool {
    let Some(parent) = Path::new(exe_path).parent() else {
        return false;
    };
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path_var).any(|dir| dir == parent)
}

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Spawn a child process while concurrently draining stdout/stderr on reader
/// threads so large outputs (>64 KiB) never deadlock the pipe buffer.
fn run_managed_command(
    mut cmd: Command,
    cancel: Option<&Arc<AtomicBool>>,
    timeout: Option<Duration>,
    desc: &str,
) -> Result<Output, String> {
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{desc} 启动失败: {e}"))?;

    let stdout_handle = child.stdout.take().map(|mut r| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            buf
        })
    });
    let stderr_handle = child.stderr.take().map(|mut r| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            buf
        })
    });

    let deadline = timeout.map(|d| Instant::now() + d);
    let status = loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("用户已取消部署任务。".to_owned());
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if deadline.is_some_and(|dl| Instant::now() >= dl) {
                    let _ = child.kill();
                    let _ = child.wait();
                    let secs = timeout.map(|d| d.as_secs()).unwrap_or(0);
                    return Err(format!("{desc} 超时（超过 {secs} 秒无响应）"));
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{desc} 等待进程失败: {e}"));
            }
        }
    };

    let stdout = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    Ok(Output { status, stdout, stderr })
}

fn run_command_with_timeout(cmd: Command, timeout: Duration) -> Result<Output, String> {
    run_managed_command(cmd, None, Some(timeout), "探测")
}

fn run_version_probe(kind: ToolchainKind, exe: &str) -> Result<String, String> {
    let args: &[&str] = match kind {
        ToolchainKind::Gmsh => &["--version"],
        ToolchainKind::Elmer => &["--version"],
        ToolchainKind::CalculiX => &["-v"],
        ToolchainKind::OpenFoam => &["-help"],
    };
    let mut cmd = Command::new(exe);
    cmd.args(args);
    let output = run_command_with_timeout(cmd, PROBE_TIMEOUT)
        .map_err(|e| format!("无法执行 `{exe}`: {e}"))?;

    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let recognized = extract_recognized_version_line(kind, &combined);
    if !output.status.success() {
        // Some tools (e.g. OpenFOAM `-help` or `ccx -v`) may exit non-zero while
        // still printing a recognized version banner; reject arbitrary errors (e.g. exit 127).
        if let Some(ver) = recognized {
            return Ok(ver);
        }
        let first_err = combined
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("无输出");
        return Err(format!(
            "命令退出码 {:?}：{}",
            output.status.code(),
            truncate_chars(first_err, 96)
        ));
    }
    let fallback = combined
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(|l| truncate_chars(l, 96));
    Ok(recognized
        .or(fallback)
        .unwrap_or_else(|| "可执行（未输出版本号）".to_owned()))
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() > max_chars {
        let mut out: String = s.chars().take(max_chars).collect();
        out.push('…');
        out
    } else {
        s.to_owned()
    }
}

fn looks_like_error_line(line: &str) -> bool {
    let low = line.to_ascii_lowercase();
    low.contains("error")
        || low.contains("fatal")
        || low.contains("cannot open")
        || low.contains("cannot execute")
        || low.contains("permission denied")
        || low.contains("operation not permitted")
        || low.contains("exec format")
        || low.contains("not found")
        || low.contains("no such file")
        || low.contains("failed")
        || low.contains("segmentation fault")
        || low.contains("illegal instruction")
        || low.contains("aborted")
        || low.contains(": line ")
}

fn has_dotted_version(s: &str) -> bool {
    s.as_bytes()
        .windows(3)
        .any(|w| w[0].is_ascii_digit() && w[1] == b'.' && w[2].is_ascii_digit())
}

fn has_openfoam_version_tag(s: &str) -> bool {
    let mut rest = s;
    while let Some(idx) = rest.find("OpenFOAM") {
        let after = &rest[idx + "OpenFOAM".len()..];
        let after_sep = after
            .strip_prefix('-')
            .or_else(|| after.strip_prefix(' '))
            .or_else(|| after.strip_prefix('='));
        if let Some(ver) = after_sep {
            let ver = ver
                .strip_prefix('v')
                .or_else(|| ver.strip_prefix('V'))
                .unwrap_or(ver);
            if ver.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
                return true;
            }
        }
        rest = after;
    }
    false
}

fn extract_recognized_version_line(kind: ToolchainKind, text: &str) -> Option<String> {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !looks_like_error_line(l))
        .collect();
    let matched = match kind {
        ToolchainKind::CalculiX => lines.iter().find(|l| {
            let low = l.to_ascii_lowercase();
            low.contains("version") && has_dotted_version(l)
        }),
        ToolchainKind::Elmer => lines.iter().find(|l| {
            let low = l.to_ascii_lowercase();
            (low.contains("version") && has_dotted_version(l))
                || (low.contains("elmer")
                    && (has_dotted_version(l)
                        || (low.contains("rev:") && l.bytes().any(|b| b.is_ascii_digit()))))
        }),
        ToolchainKind::OpenFoam => lines.iter().find(|l| {
            has_openfoam_version_tag(l)
                || (l.starts_with("Using:") && l.contains("OpenFOAM"))
                || (l.starts_with("Build:")
                    && (l.contains("OPENFOAM=") || l.contains("version=")))
        }),
        ToolchainKind::Gmsh => lines.iter().find(|l| {
            l.bytes().next().is_some_and(|b| b.is_ascii_digit()) && has_dotted_version(l)
        }),
    };
    matched.map(|l| truncate_chars(l, 96))
}

fn collect_companion_details(kind: ToolchainKind, exe: &str) -> Vec<String> {
    if kind == ToolchainKind::Elmer {
        let mpi = crate::sif::find_elmer_mpi_tools(Some(exe));
        return vec![
            format!(
                "ElmerGrid: {}",
                if mpi.elmer_grid.is_some() { "可用" } else { "未找到" }
            ),
            format!(
                "MPI 启动器 (mpirun/mpiexec): {}",
                if mpi.mpi_launcher.is_some() { "可用" } else { "未找到" }
            ),
            format!(
                "ElmerSolver_mpi: {}",
                if mpi.elmer_solver_mpi.is_some() { "可用" } else { "未找到" }
            ),
            format!(
                "MPI 并行求解: {}",
                if mpi.is_ready() {
                    "就绪"
                } else {
                    "不可用（将自动降级串行）"
                }
            ),
        ];
    }
    let Some(dir) = Path::new(exe).parent() else {
        return Vec::new();
    };
    let ext = if cfg!(windows) { ".exe" } else { "" };
    let companions: &[&str] = match kind {
        ToolchainKind::OpenFoam => {
            &["pimpleFoam", "buoyantBoussinesqSimpleFoam", "chtMultiRegionSimpleFoam"]
        }
        _ => &[],
    };
    let mut details = Vec::new();
    for name in companions {
        let ok = dir.join(format!("{name}{ext}")).is_file();
        details.push(format!("{name}: {}", if ok { "可用" } else { "未找到" }));
    }
    details
}

/// Probe a single external backend and return its full diagnostic report.
pub fn probe_tool(kind: ToolchainKind, override_path: &str) -> ToolProbeReport {
    let health = match resolve_tool_path(kind, override_path) {
        Ok((path, source)) => match run_version_probe(kind, &path) {
            Ok(version) => ToolHealth::Ready {
                details: collect_companion_details(kind, &path),
                path,
                version,
                source,
            },
            Err(reason) => ToolHealth::Warning {
                path,
                source,
                reason,
            },
        },
        Err(hint) => ToolHealth::Missing { hint },
    };
    ToolProbeReport { kind, health }
}

/// Probe all 4 external toolchains using their respective override paths.
pub fn probe_all(
    gmsh_override: &str,
    elmer_override: &str,
    calculix_override: &str,
    openfoam_override: &str,
) -> Vec<ToolProbeReport> {
    let overrides = [
        (ToolchainKind::Gmsh, gmsh_override),
        (ToolchainKind::Elmer, elmer_override),
        (ToolchainKind::CalculiX, calculix_override),
        (ToolchainKind::OpenFoam, openfoam_override),
    ];
    overrides
        .into_iter()
        .map(|(k, ov)| probe_tool(k, ov))
        .collect()
}

// ---------------------------------------------------------------------------
// Pure-Rust streaming FIPS 180-4 SHA-256 (zero external crate dependencies)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Streaming SHA-256 hasher implementing FIPS 180-4.
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64).wrapping_mul(8));
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write;
            let _ = write!(out, "{word:08x}");
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        for (slot, delta) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(delta);
        }
    }
}

/// Compute lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()
}

/// Stream-hash a file on disk (64 KiB chunks) and return its lowercase hex SHA-256.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path)
        .map_err(|e| format!("无法打开文件计算 SHA-256 ({}): {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("读取文件计算 SHA-256 失败 ({}): {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

// ---------------------------------------------------------------------------
// Portable archive download, SHA-256 verification, Zip-Slip / Symlink guard
// ---------------------------------------------------------------------------

fn validate_single_relative_path(raw: &str) -> Result<(), String> {
    let entry = raw.trim();
    if entry.is_empty() {
        return Ok(());
    }
    if entry.starts_with('/') || entry.starts_with('\\') {
        return Err(format!("安全校验失败：压缩包包含绝对路径条目 `{entry}`"));
    }
    let bytes = entry.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(format!("安全校验失败：压缩包包含盘符路径条目 `{entry}`"));
    }
    let normalized = entry.replace('\\', "/");
    for comp in Path::new(&normalized).components() {
        match comp {
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("安全校验失败：压缩包包含路径穿越条目 `{entry}`"));
            }
            Component::CurDir | Component::Normal(_) => {}
        }
    }
    Ok(())
}

/// Validate archive member paths to prevent Zip-Slip / directory traversal.
pub fn validate_archive_entries(entries: &[String]) -> Result<(), String> {
    if entries.is_empty() {
        return Err("压缩包内容为空，无法部署。".to_owned());
    }
    for raw in entries {
        validate_single_relative_path(raw)?;
    }
    Ok(())
}

/// Validate verbose `tar -tvf` listing lines to reject unsafe link targets and special files.
pub fn validate_tar_verbose_lines(lines: &[String]) -> Result<(), String> {
    if lines.is_empty() {
        return Err("压缩包内容为空，无法部署。".to_owned());
    }
    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let kind_char = trimmed.chars().next().unwrap_or('-');
        if matches!(kind_char, 'b' | 'c' | 'p') {
            return Err(format!("安全校验失败：压缩包包含设备或管道节点 `{trimmed}`"));
        }
        if matches!(kind_char, 'l' | 'h') {
            if let Some((_, target)) = trimmed.split_once(" -> ") {
                validate_single_relative_path(target)?;
            } else if let Some((_, target)) = trimmed.split_once(" link to ") {
                validate_single_relative_path(target)?;
            } else {
                return Err(format!("安全校验失败：无法解析归档链接目标 `{trimmed}`"));
            }
        }
    }
    Ok(())
}

fn check_cancel(cancel: &Arc<AtomicBool>) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        Err("用户已取消部署任务。".to_owned())
    } else {
        Ok(())
    }
}

fn run_cancellable_command(
    cmd: Command,
    cancel: &Arc<AtomicBool>,
    desc: &str,
) -> Result<Output, String> {
    run_managed_command(cmd, Some(cancel), None, desc)
}

/// Cross-process exclusive lock file guard for managed tool directory swaps.
struct DeployLockGuard {
    path: PathBuf,
}

impl Drop for DeployLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn acquire_deploy_lock(root: &Path, kind: ToolchainKind) -> Result<DeployLockGuard, String> {
    let lock_path = root.join(format!(".lock_{}", kind.id()));
    for attempt in 0..2 {
        match OpenOptions::new().write(true).create_new(true).open(&lock_path) {
            Ok(mut f) => {
                let _ = writeln!(f, "{}", std::process::id());
                return Ok(DeployLockGuard { path: lock_path });
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt == 0 => {
                // Recover stale lock older than 10 minutes left behind by a crashed process.
                let is_stale = fs::metadata(&lock_path)
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.elapsed().ok())
                    .is_some_and(|age| age > Duration::from_secs(600));
                if is_stale {
                    let _ = fs::remove_file(&lock_path);
                    continue;
                }
                return Err(format!(
                    "另一个进程正在部署或修改 {} 托管目录，请稍后重试。",
                    kind.label()
                ));
            }
            Err(e) => return Err(format!("无法获取部署锁文件: {e}")),
        }
    }
    Err(format!("无法获取 {} 部署锁文件，请稍后重试。", kind.label()))
}

/// Detect ZIP archives by file magic bytes (`PK\x03\x04` / `PK\x05\x06` / `PK\x07\x08`)
/// so URLs with query parameters or extensionless paths route reliably.
fn is_zip_archive(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    if f.read_exact(&mut magic).is_err() {
        return false;
    }
    matches!(
        magic,
        [0x50, 0x4B, 0x03, 0x04] | [0x50, 0x4B, 0x05, 0x06] | [0x50, 0x4B, 0x07, 0x08]
    )
}

/// Walk an extracted staging tree and verify that every symlink resolves inside `root`.
fn validate_extracted_tree_containment(root: &Path) -> Result<(), String> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = fs::read_dir(&dir)
            .map_err(|e| format!("检查解压目录失败 ({}): {e}", dir.display()))?;
        for entry in entries.flatten() {
            let p = entry.path();
            let meta = fs::symlink_metadata(&p)
                .map_err(|e| format!("读取解压条目元数据失败 ({}): {e}", p.display()))?;
            if meta.file_type().is_symlink() {
                if !is_contained_in(root, &p) {
                    return Err(format!(
                        "安全校验失败：解压结果包含越界或悬空符号链接 `{}`",
                        p.display()
                    ));
                }
            } else if meta.is_dir() {
                stack.push(p);
            }
        }
    }
    Ok(())
}

fn list_and_validate_archive(archive_path: &Path, cancel: &Arc<AtomicBool>) -> Result<(), String> {
    if cfg!(target_os = "linux") && is_zip_archive(archive_path) {
        let mut cmd = Command::new("unzip");
        cmd.arg("-Z1").arg(archive_path);
        let out = run_cancellable_command(cmd, cancel, "列出 ZIP 压缩包")?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            return Err(format!("无法读取 ZIP 压缩包（请确认已安装 unzip）: {stderr}"));
        }
        let entries: Vec<String> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(String::from)
            .collect();
        validate_archive_entries(&entries)?;
        return Ok(());
    }

    let mut list_cmd = Command::new("tar");
    list_cmd.arg("-tf").arg(archive_path);
    let list_out = run_cancellable_command(list_cmd, cancel, "列出压缩包条目")?;
    if !list_out.status.success() {
        let stderr = String::from_utf8_lossy(&list_out.stderr).trim().to_owned();
        return Err(format!(
            "无法识别压缩包格式（支持 .tar.gz / .tgz / .zip）: {stderr}"
        ));
    }
    let entries: Vec<String> = String::from_utf8_lossy(&list_out.stdout)
        .lines()
        .map(String::from)
        .collect();
    validate_archive_entries(&entries)?;

    let mut verbose_cmd = Command::new("tar");
    verbose_cmd.arg("-tvf").arg(archive_path);
    let verbose_out = run_cancellable_command(verbose_cmd, cancel, "检查归档链接安全性")?;
    if !verbose_out.status.success() {
        let stderr = String::from_utf8_lossy(&verbose_out.stderr).trim().to_owned();
        return Err(format!("安全校验失败：无法检查归档成员类型与链接目标: {stderr}"));
    }
    let vlines: Vec<String> = String::from_utf8_lossy(&verbose_out.stdout)
        .lines()
        .map(String::from)
        .collect();
    validate_tar_verbose_lines(&vlines)?;
    Ok(())
}

fn extract_archive(
    archive_path: &Path,
    staging_dir: &Path,
    cancel: &Arc<AtomicBool>,
) -> Result<(), String> {
    if cfg!(target_os = "linux") && is_zip_archive(archive_path) {
        let mut cmd = Command::new("unzip");
        cmd.args(["-q", "-o"])
            .arg(archive_path)
            .arg("-d")
            .arg(staging_dir);
        let out = run_cancellable_command(cmd, cancel, "解压 ZIP 压缩包")?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            return Err(format!("ZIP 解压失败: {stderr}"));
        }
        return Ok(());
    }

    let mut cmd = Command::new("tar");
    cmd.arg("-xf").arg(archive_path).arg("-C").arg(staging_dir);
    let out = run_cancellable_command(cmd, cancel, "解压归档")?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        return Err(format!("解压失败: {stderr}"));
    }
    Ok(())
}

fn acquire_archive_source(
    kind: ToolchainKind,
    source: &str,
    root: &Path,
    cancel: &Arc<AtomicBool>,
    on_progress: &mut impl FnMut(String),
) -> Result<(PathBuf, bool), String> {
    if source.starts_with("http://") {
        return Err(
            "安全策略拒绝明文 HTTP 下载：请使用 HTTPS 地址，或手动下载后选择本地归档并配合 SHA-256 校验。"
                .to_owned(),
        );
    }
    if source.starts_with("https://") {
        check_cancel(cancel)?;
        let clean_path = source.split(['?', '#']).next().unwrap_or(source);
        let fname = clean_path
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or(kind.default_portable_spec().archive_name);
        let dl_path = root.join(format!(".download_{}_{}_{fname}", kind.id(), std::process::id()));
        on_progress(format!("正在通过 HTTPS 下载 {} 便携包…", kind.label()));
        let mut cmd = Command::new("curl");
        cmd.args([
            "--fail",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--silent",
            "--show-error",
            "--max-time",
            "300",
            "-o",
        ])
        .arg(&dl_path)
        .arg(source);
        let status = match run_cancellable_command(cmd, cancel, "下载便携包") {
            Ok(out) => out,
            Err(e) => {
                let _ = fs::remove_file(&dl_path);
                return Err(e);
            }
        };
        if !status.status.success() {
            let _ = fs::remove_file(&dl_path);
            let err_txt = String::from_utf8_lossy(&status.stderr).trim().to_owned();
            return Err(format!("下载失败: {err_txt}"));
        }
        return Ok((dl_path, true));
    }
    let local_str = source.strip_prefix("file://").unwrap_or(source);
    let p = PathBuf::from(local_str);
    if !p.is_file() {
        return Err(format!("本地压缩包不存在: {}", p.display()));
    }
    Ok((p, false))
}

/// Download (if URL) or read local archive, verify optional SHA-256, validate
/// archive members against Zip-Slip & symlink escape, extract to staging, and
/// atomically install into [`managed_tool_dir`] while holding a cross-process lock.
pub fn deploy_portable_archive(
    kind: ToolchainKind,
    source: &str,
    expected_sha256: &str,
    cancel: &Arc<AtomicBool>,
    mut on_progress: impl FnMut(String),
) -> Result<DeployOutcome, String> {
    let source = source.trim();
    if source.is_empty() {
        return Err("请先填写便携压缩包下载地址或选择本地归档文件。".to_owned());
    }
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if !expected.is_empty()
        && (expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return Err(
            "SHA-256 校验值格式无效：必须为 64 位十六进制字符串（或留空以仅计算并展示）。"
                .to_owned(),
        );
    }

    let root = managed_tools_root();
    fs::create_dir_all(&root)
        .map_err(|e| format!("无法创建工具链托管目录 {}: {e}", root.display()))?;
    let _lock = acquire_deploy_lock(&root, kind)?;
    recover_interrupted_backup(&root, kind);

    let (archive_path, cleanup_archive) =
        acquire_archive_source(kind, source, &root, cancel, &mut on_progress)?;

    let result = (|| -> Result<DeployOutcome, String> {
        check_cancel(cancel)?;
        on_progress("正在计算文件 SHA-256 摘要…".to_owned());
        let actual_sha256 = sha256_file(&archive_path)?;
        let sha256_verified = if !expected.is_empty() {
            if actual_sha256 != expected {
                return Err(format!(
                    "SHA-256 校验不匹配！已中止解压并清理文件。\n期望: {expected}\n实际: {actual_sha256}"
                ));
            }
            on_progress(format!("SHA-256 校验通过: {actual_sha256}"));
            true
        } else {
            on_progress(format!("已计算 SHA-256（未指定期望值）: {actual_sha256}"));
            false
        };

        check_cancel(cancel)?;
        on_progress("正在检查归档条目与链接安全性…".to_owned());
        list_and_validate_archive(&archive_path, cancel)?;

        check_cancel(cancel)?;
        let target_dir = root.join(kind.id());
        let staging_dir = root.join(format!(".staging_{}_{}", kind.id(), std::process::id()));
        let backup_dir = managed_backup_dir(&root, kind);
        let _ = fs::remove_dir_all(&staging_dir);
        fs::create_dir_all(&staging_dir)
            .map_err(|e| format!("无法创建临时解压目录: {e}"))?;

        on_progress(format!("正在解压到 {}…", staging_dir.display()));
        if let Err(e) = extract_archive(&archive_path, &staging_dir, cancel) {
            let _ = fs::remove_dir_all(&staging_dir);
            return Err(e);
        }
        if let Err(e) = validate_extracted_tree_containment(&staging_dir) {
            let _ = fs::remove_dir_all(&staging_dir);
            return Err(e);
        }

        // Re-check cancellation after extraction before touching the live target directory.
        if let Err(e) = check_cancel(cancel) {
            let _ = fs::remove_dir_all(&staging_dir);
            return Err(e);
        }

        let staged_exe = find_executable_in_tree(&staging_dir, kind).ok_or_else(|| {
            let _ = fs::remove_dir_all(&staging_dir);
            format!(
                "解压完成但未在归档中找到受限于安装目录的 {} 可执行文件（期望 {:?}）",
                kind.label(),
                kind.candidate_executables()
            )
        })?;
        ensure_executable_bit(&staging_dir, &staged_exe);

        // Atomic swap: keep backup until final post-swap validation succeeds.
        let _ = fs::remove_dir_all(&backup_dir);
        let had_existing = target_dir.exists();
        if had_existing {
            fs::rename(&target_dir, &backup_dir)
                .map_err(|e| {
                    let _ = fs::remove_dir_all(&staging_dir);
                    format!("无法备份旧版托管目录: {e}")
                })?;
        }
        if let Err(e) = fs::rename(&staging_dir, &target_dir) {
            if had_existing {
                let _ = fs::rename(&backup_dir, &target_dir);
            }
            let _ = fs::remove_dir_all(&staging_dir);
            return Err(format!("无法切换新版本目录: {e}"));
        }

        let final_exe = match find_executable_in_tree(&target_dir, kind) {
            Some(p) => absolutize(&p),
            None => {
                // Roll back to previous managed version before deleting anything.
                let _ = fs::remove_dir_all(&target_dir);
                if had_existing {
                    let _ = fs::rename(&backup_dir, &target_dir);
                }
                return Err("安装后校验失败（可能包含悬空绝对符号链接），已回滚至旧版本。".to_owned());
            }
        };
        let _ = fs::remove_dir_all(&backup_dir);
        on_progress(format!("部署完成: {final_exe}"));

        Ok(DeployOutcome {
            kind,
            install_dir: target_dir,
            executable_path: final_exe,
            sha256: actual_sha256,
            sha256_verified,
        })
    })();

    if cleanup_archive {
        let _ = fs::remove_file(&archive_path);
    }
    result
}

#[cfg(unix)]
fn ensure_executable_bit(root: &Path, path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    if !is_contained_in(root, path) {
        return;
    }
    if let Ok(meta) = fs::metadata(path) {
        let mode = meta.permissions().mode();
        if mode & 0o111 == 0 {
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode | 0o755));
        }
    }
}

#[cfg(not(unix))]
fn ensure_executable_bit(_root: &Path, _path: &Path) {}

/// Remove the managed portable installation directory for `kind`.
pub fn uninstall_managed_tool(kind: ToolchainKind) -> Result<(), String> {
    let root = managed_tools_root();
    let _lock = acquire_deploy_lock(&root, kind)?;
    let dir = root.join(kind.id());
    if !dir.exists() {
        return Ok(());
    }
    fs::remove_dir_all(&dir)
        .map_err(|e| format!("无法删除托管目录 {}: {e}", dir.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    // Serialize tests that touch `PHYSICCRAFT_TOOLS_DIR`.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn test_scratch_dir(tag: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("physiccraft_tc_{tag}_{}", std::process::id()))
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let payload = vec![b'a'; 100_000];
        let mut h = Sha256::new();
        for chunk in payload.chunks(137) {
            h.update(chunk);
        }
        assert_eq!(h.finalize_hex(), sha256_hex(&payload));
    }

    #[test]
    fn validate_archive_entries_blocks_zip_slip_symlinks_and_absolute_paths() {
        assert!(validate_archive_entries(&[
            "gmsh-4.13.1/bin/gmsh".into(),
            "gmsh-4.13.1/README.txt".into(),
        ])
        .is_ok());

        assert!(validate_archive_entries(&[]).is_err());
        assert!(validate_archive_entries(&["../evil.sh".into()]).is_err());
        assert!(validate_archive_entries(&["a/../../evil.sh".into()]).is_err());
        assert!(validate_archive_entries(&["/etc/passwd".into()]).is_err());
        assert!(validate_archive_entries(&[r"C:\Windows\system32\cmd.exe".into()]).is_err());
        assert!(validate_archive_entries(&[r"dir\..\escape.exe".into()]).is_err());

        // Verbose tar symlink / hardlink checks
        assert!(validate_tar_verbose_lines(&[
            "-rwxr-xr-x user/user 10 2026-01-01 00:00 pkg/bin/gmsh".into(),
            "lrwxrwxrwx user/user 0 2026-01-01 00:00 pkg/bin/gmsh4 -> gmsh".into(),
        ])
        .is_ok());
        assert!(validate_tar_verbose_lines(&[
            "lrwxrwxrwx user/user 0 2026-01-01 00:00 pkg/bin/gmsh -> /etc/passwd".into(),
        ])
        .is_err());
        assert!(validate_tar_verbose_lines(&[
            "lrwxrwxrwx user/user 0 2026-01-01 00:00 pkg/bin/gmsh -> ../../outside".into(),
        ])
        .is_err());
    }

    #[test]
    fn failed_probe_error_output_is_not_mistaken_for_version() {
        assert!(
            extract_recognized_version_line(
                ToolchainKind::Gmsh,
                "gmsh: error while loading shared libraries: libfoo.so: cannot open"
            )
            .is_none()
        );
        assert!(
            extract_recognized_version_line(
                ToolchainKind::Elmer,
                "ElmerSolver: error while loading shared libraries: libelmersolver.so: cannot open"
            )
            .is_none()
        );
        assert!(
            extract_recognized_version_line(
                ToolchainKind::OpenFoam,
                "FOAM FATAL ERROR: OpenFOAM environment not initialized"
            )
            .is_none()
        );
        assert!(
            extract_recognized_version_line(
                ToolchainKind::CalculiX,
                "ccx: version check failed"
            )
            .is_none()
        );
        assert_eq!(
            extract_recognized_version_line(ToolchainKind::Gmsh, "4.13.1\n"),
            Some("4.13.1".to_owned())
        );
        assert!(
            extract_recognized_version_line(
                ToolchainKind::Elmer,
                "/opt/ElmerSolver: line 3: /opt/bin/ElmerSolver: Permission denied"
            )
            .is_none()
        );
        assert!(
            extract_recognized_version_line(
                ToolchainKind::OpenFoam,
                "/opt/OpenFOAM/simpleFoam: line 12: Permission denied"
            )
            .is_none()
        );
        assert!(
            extract_recognized_version_line(
                ToolchainKind::CalculiX,
                "/opt/CalculiX/ccx: line 5: cannot execute binary file"
            )
            .is_none()
        );
        assert_eq!(
            extract_recognized_version_line(ToolchainKind::CalculiX, "Version 2.22\n"),
            Some("Version 2.22".to_owned())
        );
        assert_eq!(
            extract_recognized_version_line(
                ToolchainKind::Elmer,
                "ElmerSolver: Version: 9.0 (Rev: 1234567)\n"
            ),
            Some("ElmerSolver: Version: 9.0 (Rev: 1234567)".to_owned())
        );
        assert_eq!(
            extract_recognized_version_line(
                ToolchainKind::OpenFoam,
                "Using: OpenFOAM-v2312 (2312) - visit www.openfoam.com\n"
            ),
            Some("Using: OpenFOAM-v2312 (2312) - visit www.openfoam.com".to_owned())
        );
    }

    #[test]
    fn deploy_local_archive_verifies_sha256_and_probes_managed_binary() {
        let _guard = ENV_LOCK.lock().unwrap();
        let tmp = test_scratch_dir("deploy");
        let _ = fs::remove_dir_all(&tmp);
        let src_pkg = tmp.join("pkg").join("gmsh-mock").join("bin");
        let tools_root = tmp.join("tools");
        fs::create_dir_all(&src_pkg).unwrap();
        fs::create_dir_all(&tools_root).unwrap();

        let exe_name = if cfg!(windows) { "gmsh.exe" } else { "gmsh" };
        let fake_exe = src_pkg.join(exe_name);
        if cfg!(windows) {
            fs::write(&fake_exe, b"mock").unwrap();
        } else {
            fs::write(&fake_exe, "#!/bin/sh\necho 4.13.1-mock\n").unwrap();
            ensure_executable_bit(&tmp, &fake_exe);
        }

        let archive = tmp.join("gmsh-mock.tar.gz");
        let status = Command::new("tar")
            .args(["-czf"])
            .arg(&archive)
            .arg("-C")
            .arg(tmp.join("pkg"))
            .arg("gmsh-mock")
            .status()
            .expect("tar must be available for test");
        assert!(status.success());

        let expected_sha = sha256_file(&archive).unwrap();
        let prev_env = std::env::var_os("PHYSICCRAFT_TOOLS_DIR");
        std::env::set_var("PHYSICCRAFT_TOOLS_DIR", &tools_root);

        let cancel = Arc::new(AtomicBool::new(false));
        let bad_sha = "0".repeat(64);
        let err = deploy_portable_archive(
            ToolchainKind::Gmsh,
            &archive.to_string_lossy(),
            &bad_sha,
            &cancel,
            |_| {},
        )
        .unwrap_err();
        assert!(err.contains("SHA-256"), "unexpected error: {err}");
        assert!(find_managed_binary(ToolchainKind::Gmsh).is_none());

        let outcome = deploy_portable_archive(
            ToolchainKind::Gmsh,
            &archive.to_string_lossy(),
            &expected_sha,
            &cancel,
            |_| {},
        )
        .expect("valid archive deploy must succeed");
        assert!(outcome.sha256_verified);
        assert_eq!(outcome.sha256, expected_sha);
        assert!(find_managed_binary(ToolchainKind::Gmsh).is_some());

        #[cfg(unix)]
        {
            let report = probe_tool(ToolchainKind::Gmsh, "");
            match report.health {
                ToolHealth::Ready { version, source, .. } => {
                    assert_eq!(source, PathSource::Managed);
                    assert!(version.contains("4.13.1-mock"), "got version: {version}");
                }
                other => panic!("expected Ready from managed mock gmsh, got {other:?}"),
            }
        }

        uninstall_managed_tool(ToolchainKind::Gmsh).unwrap();
        assert!(find_managed_binary(ToolchainKind::Gmsh).is_none());

        match prev_env {
            Some(v) => std::env::set_var("PHYSICCRAFT_TOOLS_DIR", v),
            None => std::env::remove_var("PHYSICCRAFT_TOOLS_DIR"),
        }
        let _ = fs::remove_dir_all(&tmp);
    }
}
