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
    /// Eigenvalue line `(1-based mode index, real eigenvalue λ = ω²)`.
    Eigenvalue(usize, f64),
    /// Non-convergence or abort warning emitted by ElmerSolver.
    NonConverged(String),
    /// Anything else, already trimmed.
    Other(String),
}

/// Detect ElmerSolver non-convergence / abort messages from a stdout or stderr line.
/// Avoids false positives on SIF echoes such as `Linear System Abort Not Converged = True`.
pub fn detect_elmer_non_convergence(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("abort not converged") && lower.contains('=') {
        return None;
    }
    let is_non_converged = lower.contains("did not converge")
        || lower.contains("not converged")
        || lower.contains("failed to converge")
        || lower.contains("convergence not reached")
        || lower.contains("reached maximum number of iterations")
        || lower.contains("maximum number of iterations reached")
        || lower.contains("max iterations reached")
        || (lower.contains("itersolve") && lower.contains("abort"))
        || (lower.contains("aborting") && lower.contains("converg"));
    if is_non_converged {
        Some(trimmed.to_owned())
    } else {
        None
    }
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
    if let Some((mode_idx, lambda)) = parse_elmer_eigenvalue_line(line) {
        return Some(ElmerLine::Eigenvalue(mode_idx, lambda));
    }
    if let Some(reason) = detect_elmer_non_convergence(line) {
        return Some(ElmerLine::NonConverged(reason));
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

/// Parse ElmerSolver stdout eigenvalue lines such as:
/// `EigenSolve:     1:  ( 1.23456E+05,  0.00000E+00 )`
/// `EigenSolve:     1:    1.23456E+05`
/// `EigenSolve:     1     1.23456E+05`
pub(super) fn parse_elmer_eigenvalue_parts(line: &str) -> Option<(usize, f64, Option<f64>)> {
    let rest = line
        .strip_prefix("EigenSolve:")
        .or_else(|| line.strip_prefix("EigenAnalysis:"))?
        .trim();
    let mut it = rest.split_whitespace();
    let idx_tok = it.next()?;
    let idx: usize = idx_tok.trim_end_matches(':').parse().ok()?;
    if idx == 0 {
        return None;
    }
    let rem: String = it.collect::<Vec<_>>().join(" ");
    let rem = rem.trim().trim_start_matches('(').trim();
    let mut nums = rem.split([',', ' ', ')']).filter(|s| !s.is_empty());
    let first_num = nums.next()?;
    let val: f64 = first_num.parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    let imag = nums
        .next()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite());
    Some((idx, val, imag))
}

pub fn parse_elmer_eigenvalue_line(line: &str) -> Option<(usize, f64)> {
    parse_elmer_eigenvalue_parts(line).map(|(idx, val, _)| (idx, val))
}

/// Pick the newest result file in a case directory. Elmer's VtuOutputSolver
/// names its files `<stem>NNNN.vtu` (`case0002.vtu`), so both that form and the
/// `_tNNNN` spelling are accepted; the highest index wins.
/// Find all `<stem>[_t]NNNN.vtu` result files in `dir`, sorted ascending by index.
pub fn find_all_vtus(dir: &Path, stem: &str) -> Vec<(u64, PathBuf)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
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
            out.push((n, e.path()));
        }
    }
    out.sort_by_key(|(n, _)| *n);
    out
}

/// Pick the newest result file in a case directory. Elmer's VtuOutputSolver
/// names its files `<stem>NNNN.vtu` (`case0002.vtu`), so both that form and the
/// `_tNNNN` spelling are accepted; the highest index wins.
pub fn find_latest_vtu(dir: &Path, stem: &str) -> Option<PathBuf> {
    find_all_vtus(dir, stem).into_iter().last().map(|(_, p)| p)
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

#[derive(Debug)]
pub(super) enum VtuArrayError {
    Missing(String),
    Invalid(String),
}

impl VtuArrayError {
    fn into_string(self) -> String {
        match self {
            Self::Missing(s) | Self::Invalid(s) => s,
        }
    }
}

pub(super) fn extract_vtu_point_data(text: &str) -> Result<(&str, String), VtuArrayError> {
    let lower = text.to_ascii_lowercase();
    let mut search_from = 0usize;
    let open_end = loop {
        let rel = lower[search_from..]
            .find("<pointdata")
            .ok_or_else(|| VtuArrayError::Invalid("VTU 缺少 <PointData> 节点数据段".to_owned()))?;
        let tag_start = search_from + rel;
        let after = tag_start + "<pointdata".len();
        let next_byte = lower.as_bytes().get(after).copied();
        if matches!(next_byte, Some(b'>' | b' ' | b'\t' | b'\r' | b'\n')) {
            let gt_rel = lower[after..]
                .find('>')
                .ok_or_else(|| VtuArrayError::Invalid("VTU <PointData> 标签格式异常".to_owned()))?;
            break after + gt_rel + 1;
        }
        search_from = after;
    };
    let close_rel = lower[open_end..]
        .find("</pointdata>")
        .ok_or_else(|| VtuArrayError::Invalid("VTU 缺少 </PointData> 闭合标签".to_owned()))?;
    let slice = &text[open_end..open_end + close_rel];
    let slice_lower = lower[open_end..open_end + close_rel].to_owned();
    Ok((slice, slice_lower))
}

pub(super) fn read_vtu_data_array_from_point_data(
    point_data: &str,
    point_data_lower: &str,
    field_name: &str,
    expected_len: usize,
) -> Result<Vec<f64>, VtuArrayError> {
    let needle_lower = format!("name=\"{}\"", field_name.to_ascii_lowercase());
    let mut search_from = 0usize;
    while let Some(rel) = point_data_lower[search_from..].find("<dataarray") {
        let tag_start = search_from + rel;
        let after = tag_start + "<dataarray".len();
        let gt_rel = point_data_lower[after..]
            .find('>')
            .ok_or_else(|| VtuArrayError::Invalid("VTU DataArray 标签格式异常".to_owned()))?;
        let tag_end = after + gt_rel;
        let tag_attrs = &point_data_lower[after..tag_end];
        if tag_attrs.trim_end().ends_with('/') {
            search_from = tag_end + 1;
            if tag_attrs.contains(&needle_lower) {
                if expected_len == 0 {
                    return Ok(Vec::new());
                }
                return Err(VtuArrayError::Invalid(format!(
                    "VTU 字段 '{field_name}' 为空自闭合标签（期望 {expected_len} 个数值）"
                )));
            }
            continue;
        }
        let body_start = tag_end + 1;
        let close_rel = point_data_lower[body_start..]
            .find("</dataarray>")
            .ok_or_else(|| VtuArrayError::Invalid("VTU DataArray 缺少闭合标签".to_owned()))?;
        let body_end = body_start + close_rel;
        search_from = body_end + "</dataarray>".len();

        if !tag_attrs.contains(&needle_lower) {
            continue;
        }
        if !tag_attrs.contains("format=\"ascii\"") {
            return Err(VtuArrayError::Invalid(format!(
                "VTU 字段 '{field_name}' 不是 ASCII 格式（请启用 Ascii Output）"
            )));
        }
        let mut values = Vec::with_capacity(expected_len);
        for tok in point_data[body_start..body_end].split_whitespace() {
            let v: f64 = tok
                .parse()
                .map_err(|e| VtuArrayError::Invalid(format!("解析数值失败({tok}): {e}")))?;
            if !v.is_finite() {
                return Err(VtuArrayError::Invalid(format!(
                    "VTU 字段 '{field_name}' 包含非有限数值 ({tok})"
                )));
            }
            values.push(v);
        }
        if values.len() != expected_len {
            return Err(VtuArrayError::Invalid(format!(
                "VTU 字段 '{field_name}' 数量不匹配: 期望 {expected_len}, 实际 {}",
                values.len()
            )));
        }
        return Ok(values);
    }
    Err(VtuArrayError::Missing(format!(
        "VTU PointData 中未找到字段 {field_name}"
    )))
}

pub(super) fn read_vtu_vector3_from_point_data(
    point_data: &str,
    point_data_lower: &str,
    field_name: &str,
    expected_nodes: usize,
) -> Result<Vec<[f64; 3]>, VtuArrayError> {
    let flat = read_vtu_data_array_from_point_data(
        point_data,
        point_data_lower,
        field_name,
        expected_nodes * 3,
    )?;
    let mut out = Vec::with_capacity(expected_nodes);
    for chunk in flat.chunks_exact(3) {
        out.push([chunk[0], chunk[1], chunk[2]]);
    }
    Ok(out)
}

fn read_optional_vtu_scalar_pd(
    point_data: &str,
    point_data_lower: &str,
    field_name: &str,
    expected_nodes: usize,
) -> Result<Option<Vec<f64>>, String> {
    match read_vtu_data_array_from_point_data(point_data, point_data_lower, field_name, expected_nodes) {
        Ok(v) => Ok(Some(v)),
        Err(VtuArrayError::Missing(_)) => Ok(None),
        Err(VtuArrayError::Invalid(e)) => Err(e),
    }
}

fn read_optional_vtu_vector3_pd(
    point_data: &str,
    point_data_lower: &str,
    field_name: &str,
    expected_nodes: usize,
) -> Result<Option<Vec<[f64; 3]>>, String> {
    match read_vtu_vector3_from_point_data(point_data, point_data_lower, field_name, expected_nodes) {
        Ok(v) => Ok(Some(v)),
        Err(VtuArrayError::Missing(_)) => Ok(None),
        Err(VtuArrayError::Invalid(e)) => Err(e),
    }
}

pub(super) fn read_vtu_data_array(
    vtu_path: &Path,
    field_name: &str,
    expected_len: usize,
) -> Result<Vec<f64>, String> {
    let text = std::fs::read_to_string(vtu_path)
        .map_err(|e| format!("读取 VTU 失败: {e}"))?;
    let (pd, pd_lower) = extract_vtu_point_data(&text).map_err(VtuArrayError::into_string)?;
    read_vtu_data_array_from_point_data(pd, &pd_lower, field_name, expected_len)
        .map_err(VtuArrayError::into_string)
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

fn read_vtu_scalar_pd_projected(
    point_data: &str,
    point_data_lower: &str,
    field_name: &str,
    vtu_nodes: usize,
    corner_nodes: usize,
) -> Result<Vec<f64>, VtuArrayError> {
    if corner_nodes > vtu_nodes {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 节点投影参数非法: corner_nodes ({corner_nodes}) > vtu_nodes ({vtu_nodes})"
        )));
    }
    let mut out =
        read_vtu_data_array_from_point_data(point_data, point_data_lower, field_name, vtu_nodes)?;
    out.truncate(corner_nodes);
    Ok(out)
}

fn read_vtu_vector3_pd_projected(
    point_data: &str,
    point_data_lower: &str,
    field_name: &str,
    vtu_nodes: usize,
    corner_nodes: usize,
) -> Result<Vec<[f64; 3]>, VtuArrayError> {
    if corner_nodes > vtu_nodes {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 节点投影参数非法: corner_nodes ({corner_nodes}) > vtu_nodes ({vtu_nodes})"
        )));
    }
    let mut out =
        read_vtu_vector3_from_point_data(point_data, point_data_lower, field_name, vtu_nodes)?;
    out.truncate(corner_nodes);
    Ok(out)
}

fn read_optional_vtu_scalar_pd_projected(
    point_data: &str,
    point_data_lower: &str,
    field_name: &str,
    vtu_nodes: usize,
    corner_nodes: usize,
) -> Result<Option<Vec<f64>>, String> {
    if corner_nodes > vtu_nodes {
        return Err(format!(
            "VTU 节点投影参数非法: corner_nodes ({corner_nodes}) > vtu_nodes ({vtu_nodes})"
        ));
    }
    match read_optional_vtu_scalar_pd(point_data, point_data_lower, field_name, vtu_nodes)? {
        Some(mut v) => {
            v.truncate(corner_nodes);
            Ok(Some(v))
        }
        None => Ok(None),
    }
}

fn read_optional_vtu_vector3_pd_projected(
    point_data: &str,
    point_data_lower: &str,
    field_name: &str,
    vtu_nodes: usize,
    corner_nodes: usize,
) -> Result<Option<Vec<[f64; 3]>>, String> {
    if corner_nodes > vtu_nodes {
        return Err(format!(
            "VTU 节点投影参数非法: corner_nodes ({corner_nodes}) > vtu_nodes ({vtu_nodes})"
        ));
    }
    match read_optional_vtu_vector3_pd(point_data, point_data_lower, field_name, vtu_nodes)? {
        Some(mut v) => {
            v.truncate(corner_nodes);
            Ok(Some(v))
        }
        None => Ok(None),
    }
}

/// Inspect `case_dir/mesh/mesh.header` to determine the exact VTU point count
/// expected from ElmerSolver (`mesh.nodes.len()` for P1 `504`, or
/// `elmer_p2_node_count(mesh)` for P2 `510`).
pub(super) fn resolve_elmer_vtu_node_count(case_dir: &Path, mesh: &MeshData) -> Result<usize, String> {
    let header_path = case_dir.join("mesh").join("mesh.header");
    let text = match std::fs::read_to_string(&header_path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(mesh.nodes.len()),
        Err(e) => return Err(format!("读取 Elmer mesh.header 失败: {e}")),
    };
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let first = lines
        .next()
        .ok_or_else(|| "Elmer mesh.header 为空".to_owned())?;
    let header_nodes: usize = first
        .split_whitespace()
        .next()
        .ok_or_else(|| "Elmer mesh.header 首行格式错误".to_owned())?
        .parse()
        .map_err(|e| format!("解析 Elmer mesh.header 节点数失败: {e}"))?;
    let has_510 = lines.any(|l| l.split_whitespace().next() == Some("510"));
    let p1_nodes = mesh.nodes.len();
    if !has_510 && header_nodes == p1_nodes {
        return Ok(p1_nodes);
    }
    let p2_nodes = super::elmer_p2_node_count(mesh);
    if has_510 && header_nodes == p2_nodes {
        return Ok(p2_nodes);
    }
    Err(format!(
        "Elmer mesh.header 节点数 ({header_nodes}, has_510={has_510}) 与当前网格不匹配（期望 P1={p1_nodes} 或 P2={p2_nodes}）"
    ))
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
    eigen_freqs_hz: Vec<(usize, f64)>,
    non_converged_reasons: Vec<String>,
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
    load_elmer_vtu_result_with_vtu_nodes(
        vtu,
        vtu_field,
        expected_nodes,
        expected_nodes,
        resolved,
        display_physics,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_elmer_vtu_result_with_vtu_nodes(
    vtu: &Path,
    vtu_field: &str,
    vtu_nodes: usize,
    corner_nodes: usize,
    resolved: ResolvedElmerPhysics,
    display_physics: PhysicsKind,
) -> Result<FieldResult, String> {
    let text = std::fs::read_to_string(vtu).map_err(|e| format!("读取 VTU 失败: {e}"))?;
    let (pd, pd_lower) = extract_vtu_point_data(&text).map_err(VtuArrayError::into_string)?;
    let is_p2 = vtu_nodes > corner_nodes;

    if resolved.uses_solid() {
        let disp = read_vtu_vector3_pd_projected(pd, &pd_lower, vtu_field, vtu_nodes, corner_nodes)
            .map_err(VtuArrayError::into_string)?;
        let mag: Vec<f64> = disp
            .iter()
            .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
            .collect();
        let mut r = FieldResult::from_values(mag, display_physics)?;
        r.is_p2 = is_p2;
        r.displacement = Some(Arc::new(disp));
        if let Some(vm) = read_optional_vtu_scalar_pd_projected(
            pd,
            &pd_lower,
            "vonmises",
            vtu_nodes,
            corner_nodes,
        )? {
            r.von_mises = Some(Arc::new(vm));
        }
        if resolved.uses_heat() {
            if let Some(t) = read_optional_vtu_scalar_pd_projected(
                pd,
                &pd_lower,
                "temperature",
                vtu_nodes,
                corner_nodes,
            )? {
                r.temperature = Some(Arc::new(t));
            }
        }
        if resolved.uses_current() {
            if let Some(v) = read_optional_vtu_scalar_pd_projected(
                pd,
                &pd_lower,
                "potential",
                vtu_nodes,
                corner_nodes,
            )? {
                r.secondary_values = Some(Arc::new(v));
            }
        }
        return Ok(r);
    }
    if resolved.uses_fluid() {
        let vel = read_optional_vtu_vector3_pd_projected(
            pd,
            &pd_lower,
            "velocity",
            vtu_nodes,
            corner_nodes,
        )?;
        let pres = read_optional_vtu_scalar_pd_projected(
            pd,
            &pd_lower,
            "pressure",
            vtu_nodes,
            corner_nodes,
        )?;
        let primary = if resolved == ResolvedElmerPhysics::ConjugateHeatTransfer {
            read_vtu_scalar_pd_projected(pd, &pd_lower, "temperature", vtu_nodes, corner_nodes)
                .map_err(VtuArrayError::into_string)?
        } else {
            let v = vel
                .as_ref()
                .ok_or_else(|| "Elmer VTU 结果缺少 velocity 矢量场".to_owned())?;
            v.iter()
                .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
                .collect()
        };
        let mut r = FieldResult::from_values(primary, display_physics)?;
        r.is_p2 = is_p2;
        if let Some(v) = vel {
            r.velocity = Some(Arc::new(v));
        }
        if let Some(p_vec) = pres {
            r.pressure = Some(Arc::new(p_vec));
        }
        return Ok(r);
    }
    let values = read_vtu_scalar_pd_projected(pd, &pd_lower, vtu_field, vtu_nodes, corner_nodes)
        .map_err(VtuArrayError::into_string)?;
    let mut r = FieldResult::from_values(values, display_physics)?;
    r.is_p2 = is_p2;
    Ok(r)
}

/// Load a single harmonic (frequency-domain) Elmer VTU result.
/// Supports Elmer's `ResultOutputSolver` complex naming (`displacement HarmonicMode1` +
/// `displacement Im HarmonicMode1`), split `displacement re`/`displacement im`, and
/// plain `displacement` (+ optional `displacement im`).
pub(super) fn load_elmer_harmonic_vtu_result(
    vtu: &Path,
    expected_nodes: usize,
    display_physics: PhysicsKind,
) -> Result<FieldResult, String> {
    load_elmer_harmonic_vtu_result_with_vtu_nodes(
        vtu,
        expected_nodes,
        expected_nodes,
        display_physics,
    )
}

pub(super) fn load_elmer_harmonic_vtu_result_with_vtu_nodes(
    vtu: &Path,
    vtu_nodes: usize,
    corner_nodes: usize,
    display_physics: PhysicsKind,
) -> Result<FieldResult, String> {
    let text = std::fs::read_to_string(vtu).map_err(|e| format!("读取 VTU 失败: {e}"))?;
    let (pd, pd_lower) = extract_vtu_point_data(&text).map_err(VtuArrayError::into_string)?;

    let (disp_re, disp_im) = if let Some(re) = read_optional_vtu_vector3_pd_projected(
        pd,
        &pd_lower,
        "displacement harmonicmode1",
        vtu_nodes,
        corner_nodes,
    )? {
        let im_opt = read_optional_vtu_vector3_pd_projected(
            pd,
            &pd_lower,
            "displacement im harmonicmode1",
            vtu_nodes,
            corner_nodes,
        )?;
        (re, im_opt)
    } else if let Some(re) = read_optional_vtu_vector3_pd_projected(
        pd,
        &pd_lower,
        "displacement re",
        vtu_nodes,
        corner_nodes,
    )? {
        let im_opt = read_optional_vtu_vector3_pd_projected(
            pd,
            &pd_lower,
            "displacement im",
            vtu_nodes,
            corner_nodes,
        )?;
        (re, im_opt)
    } else {
        let re =
            read_vtu_vector3_pd_projected(pd, &pd_lower, "displacement", vtu_nodes, corner_nodes)
                .map_err(VtuArrayError::into_string)?;
        let im_opt = read_optional_vtu_vector3_pd_projected(
            pd,
            &pd_lower,
            "displacement im",
            vtu_nodes,
            corner_nodes,
        )?;
        (re, im_opt)
    };
    let mag: Vec<f64> = if let Some(ref im) = disp_im {
        disp_re
            .iter()
            .zip(im.iter())
            .map(|(a, b)| {
                let s = a[0] * a[0]
                    + a[1] * a[1]
                    + a[2] * a[2]
                    + b[0] * b[0]
                    + b[1] * b[1]
                    + b[2] * b[2];
                s.sqrt()
            })
            .collect()
    } else {
        disp_re
            .iter()
            .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
            .collect()
    };
    let mut r = FieldResult::from_values(mag, display_physics)?;
    r.is_p2 = vtu_nodes > corner_nodes;
    r.displacement = Some(Arc::new(disp_re));
    if let Some(im) = disp_im {
        r.displacement_imag = Some(Arc::new(im));
    }

    let vm_pair = if let Some(vm_re) = read_optional_vtu_scalar_pd_projected(
        pd,
        &pd_lower,
        "vonmises harmonicmode1",
        vtu_nodes,
        corner_nodes,
    )? {
        let vm_im = read_optional_vtu_scalar_pd_projected(
            pd,
            &pd_lower,
            "vonmises im harmonicmode1",
            vtu_nodes,
            corner_nodes,
        )?;
        Some((vm_re, vm_im))
    } else if let Some(vm_re) = read_optional_vtu_scalar_pd_projected(
        pd,
        &pd_lower,
        "vonmises re",
        vtu_nodes,
        corner_nodes,
    )? {
        let vm_im = read_optional_vtu_scalar_pd_projected(
            pd,
            &pd_lower,
            "vonmises im",
            vtu_nodes,
            corner_nodes,
        )?;
        Some((vm_re, vm_im))
    } else if let Some(vm_re) = read_optional_vtu_scalar_pd_projected(
        pd,
        &pd_lower,
        "vonmises",
        vtu_nodes,
        corner_nodes,
    )? {
        let vm_im = read_optional_vtu_scalar_pd_projected(
            pd,
            &pd_lower,
            "vonmises im",
            vtu_nodes,
            corner_nodes,
        )?;
        Some((vm_re, vm_im))
    } else {
        None
    };
    if let Some((vm_re, vm_im_opt)) = vm_pair {
        let vm: Vec<f64> = if let Some(vm_im) = vm_im_opt {
            vm_re
                .iter()
                .zip(vm_im.iter())
                .map(|(a, b)| (a * a + b * b).sqrt())
                .collect()
        } else {
            vm_re.into_iter().map(f64::abs).collect()
        };
        r.von_mises = Some(Arc::new(vm));
    }
    if matches!(
        display_physics,
        PhysicsKind::ThermalStress | PhysicsKind::ElectroThermalStress
    ) {
        if let Some(t) = read_optional_vtu_scalar_pd_projected(
            pd,
            &pd_lower,
            "temperature",
            vtu_nodes,
            corner_nodes,
        )? {
            r.temperature = Some(Arc::new(t));
        }
    }
    if display_physics == PhysicsKind::ElectroThermalStress {
        if let Some(v) = read_optional_vtu_scalar_pd_projected(
            pd,
            &pd_lower,
            "potential",
            vtu_nodes,
            corner_nodes,
        )? {
            r.secondary_values = Some(Arc::new(v));
        }
    }
    Ok(r)
}

/// Load one or more eigenmode results from Elmer VTU file(s).
/// Handles both:
/// - Multi-file output (`case_t0001.vtu`, `case_t0002.vtu`, ...), one mode per VTU;
/// - Single-file output containing `displacement EigenMode1` (or legacy `displacement eigenmode 1`), ...
pub(super) fn load_elmer_eigen_vtu_results(
    vtus: &[(u64, PathBuf)],
    expected_nodes: usize,
    display_physics: PhysicsKind,
) -> Result<Vec<(usize, FieldResult, PathBuf)>, String> {
    load_elmer_eigen_vtu_results_with_vtu_nodes(
        vtus,
        expected_nodes,
        expected_nodes,
        display_physics,
    )
}

pub(super) fn load_elmer_eigen_vtu_results_with_vtu_nodes(
    vtus: &[(u64, PathBuf)],
    vtu_nodes: usize,
    corner_nodes: usize,
    display_physics: PhysicsKind,
) -> Result<Vec<(usize, FieldResult, PathBuf)>, String> {
    if vtus.is_empty() {
        return Err("未找到 Elmer 模态 VTU 结果文件".to_owned());
    }
    let build_mode_from_pd = |disp: Vec<[f64; 3]>,
                              pd: &str,
                              pd_lower: &str,
                              mode_num: usize|
     -> Result<FieldResult, String> {
        let mag: Vec<f64> = disp
            .iter()
            .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
            .collect();
        let mut r = FieldResult::from_values(mag, display_physics)?;
        r.is_p2 = vtu_nodes > corner_nodes;
        r.displacement = Some(Arc::new(disp));
        let vm_compact = format!("vonmises eigenmode{mode_num}");
        let vm_spaced = format!("vonmises eigenmode {mode_num}");
        if let Some(vm) = read_optional_vtu_scalar_pd_projected(
            pd,
            pd_lower,
            &vm_compact,
            vtu_nodes,
            corner_nodes,
        )? {
            r.von_mises = Some(Arc::new(vm));
        } else if let Some(vm) = read_optional_vtu_scalar_pd_projected(
            pd,
            pd_lower,
            &vm_spaced,
            vtu_nodes,
            corner_nodes,
        )? {
            r.von_mises = Some(Arc::new(vm));
        } else if let Some(vm) = read_optional_vtu_scalar_pd_projected(
            pd,
            pd_lower,
            "vonmises",
            vtu_nodes,
            corner_nodes,
        )? {
            r.von_mises = Some(Arc::new(vm));
        }
        Ok(r)
    };

    if vtus.len() == 1 {
        let (file_idx, vtu) = &vtus[0];
        let text = std::fs::read_to_string(vtu).map_err(|e| format!("读取 VTU 失败: {e}"))?;
        let (pd, pd_lower) = extract_vtu_point_data(&text).map_err(VtuArrayError::into_string)?;
        let mut modes = Vec::new();
        for m in 1..=20 {
            let compact = format!("displacement eigenmode{m}");
            let spaced = format!("displacement eigenmode {m}");
            let disp_opt = if let Some(d) = read_optional_vtu_vector3_pd_projected(
                pd,
                &pd_lower,
                &compact,
                vtu_nodes,
                corner_nodes,
            )? {
                Some(d)
            } else {
                read_optional_vtu_vector3_pd_projected(
                    pd,
                    &pd_lower,
                    &spaced,
                    vtu_nodes,
                    corner_nodes,
                )?
            };
            if let Some(disp) = disp_opt {
                modes.push((m, build_mode_from_pd(disp, pd, &pd_lower, m)?, vtu.clone()));
            }
        }
        if !modes.is_empty() {
            return Ok(modes);
        }
        let disp =
            read_vtu_vector3_pd_projected(pd, &pd_lower, "displacement", vtu_nodes, corner_nodes)
                .map_err(VtuArrayError::into_string)?;
        let mode_num = (*file_idx).max(1) as usize;
        return Ok(vec![(
            mode_num,
            build_mode_from_pd(disp, pd, &pd_lower, mode_num)?,
            vtu.clone(),
        )]);
    }

    let mut modes = Vec::with_capacity(vtus.len());
    for (idx, (file_idx, vtu)) in vtus.iter().enumerate() {
        let mode_num = if *file_idx > 0 { *file_idx as usize } else { idx + 1 };
        let text = std::fs::read_to_string(vtu).map_err(|e| format!("读取 VTU 失败: {e}"))?;
        let (pd, pd_lower) = extract_vtu_point_data(&text).map_err(VtuArrayError::into_string)?;
        let compact = format!("displacement eigenmode{mode_num}");
        let spaced = format!("displacement eigenmode {mode_num}");
        let disp = if let Some(d) = read_optional_vtu_vector3_pd_projected(
            pd,
            &pd_lower,
            &compact,
            vtu_nodes,
            corner_nodes,
        )? {
            d
        } else if let Some(d) = read_optional_vtu_vector3_pd_projected(
            pd,
            &pd_lower,
            &spaced,
            vtu_nodes,
            corner_nodes,
        )? {
            d
        } else {
            read_vtu_vector3_pd_projected(pd, &pd_lower, "displacement", vtu_nodes, corner_nodes)
                .map_err(VtuArrayError::into_string)?
        };
        modes.push((mode_num, build_mode_from_pd(disp, pd, &pd_lower, mode_num)?, vtu.clone()));
    }
    Ok(modes)
}

/// Parse `Frequency = Real <val>` from a generated `case.sif` for FrequencyDomain labeling.
fn parse_sif_frequency_hz(sif_path: &Path) -> Option<f64> {
    let text = std::fs::read_to_string(sif_path).ok()?;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Frequency") {
            let rest = rest.trim().strip_prefix('=')?.trim();
            let val_str = rest.strip_prefix("Real").unwrap_or(rest).trim();
            if let Ok(f) = val_str.parse::<f64>() {
                if f.is_finite() && f > 0.0 {
                    return Some(f);
                }
            }
        }
    }
    None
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

    let resolved = options.resolve_for_study(physics, study_kind)?;
    if matches!(
        study_kind,
        crate::model::StudyKind::Eigenfrequency | crate::model::StudyKind::FrequencyDomain
    ) && !resolved.uses_solid()
    {
        return Err("Elmer 特征频率/频域谐响应自动回读仅支持固体力学物理场".to_owned());
    }
    let vtu_field = resolved.vtu_field_name();
    let display_physics = resolved.display_physics();
    let time_tag = match options.time {
        ElmerTimeMode::SteadyState => "稳态",
        ElmerTimeMode::Transient { .. } => "瞬态",
    };
    let case_label = format!("ElmerSolver ({}·{time_tag})", resolved.short_label());
    let case_dir: PathBuf = case_dir.to_path_buf();
    let vtu_nodes = resolve_elmer_vtu_node_count(&case_dir, &mesh)?;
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
                ElmerLine::Eigenvalue(mode_idx, lambda) => {
                    if lambda < 0.0 {
                        let _ = tx_out.send(SolverMsg::Log(format!(
                            "[Elmer] 警告：模态 #{mode_idx} 特征值 λ = {lambda:.4e} < 0（可能为刚体模态或数值不稳定），频率已钳位为 0 Hz"
                        )));
                    }
                    if let Some((_, _, Some(im))) = parse_elmer_eigenvalue_parts(line.trim()) {
                        if im.abs() > 1e-6 * lambda.abs().max(1.0) {
                            let _ = tx_out.send(SolverMsg::Log(format!(
                                "[Elmer] 警告：模态 #{mode_idx} 特征值含非零虚部 ({im:.4e})，仅取实部 λ = {lambda:.4e} 计算频率"
                            )));
                        }
                    }
                    let freq_hz = lambda.max(0.0).sqrt() / (2.0 * std::f64::consts::PI);
                    if let Ok(mut guard) = stats_out.lock() {
                        if let Some(existing) = guard.eigen_freqs_hz.iter_mut().find(|(m, _)| *m == mode_idx) {
                            existing.1 = freq_hz;
                        } else {
                            guard.eigen_freqs_hz.push((mode_idx, freq_hz));
                        }
                    }
                    let _ = tx_out.send(SolverMsg::Log(format!(
                        "[Elmer] 模态 #{mode_idx}: f = {freq_hz:.3} Hz (λ = {lambda:.4e})"
                    )));
                }
                ElmerLine::NonConverged(reason) => {
                    if let Ok(mut guard) = stats_out.lock() {
                        if guard.non_converged_reasons.len() < 8
                            && !guard.non_converged_reasons.contains(&reason)
                        {
                            guard.non_converged_reasons.push(reason.clone());
                        }
                    }
                    let _ = tx_out.send(SolverMsg::Log(format!("[Elmer] 未收敛告警: {reason}")));
                }
                ElmerLine::Other(text) => {
                    let _ = tx_out.send(SolverMsg::Log(format!("[Elmer] {text}")));
                }
            }
        }
    });

    let tx_err = tx.clone();
    let stats_err = stats.clone();
    let stderr_handle = std::thread::spawn(move || {
        let reader = BufReader::new(stderr);
        for line in reader.lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(reason) = detect_elmer_non_convergence(trimmed) {
                if let Ok(mut guard) = stats_err.lock() {
                    if guard.non_converged_reasons.len() < 8
                        && !guard.non_converged_reasons.contains(&reason)
                    {
                        guard.non_converged_reasons.push(reason.clone());
                    }
                }
                let _ = tx_err.send(SolverMsg::Log(format!("[Elmer stderr] 未收敛告警: {reason}")));
            } else {
                let _ = tx_err.send(SolverMsg::Log(format!("[Elmer stderr] {trimmed}")));
            }
        }
    });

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
        let run_stats = stats
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        let converged = run_stats.non_converged_reasons.is_empty();
        if !converged {
            let joined = run_stats.non_converged_reasons.join(" | ");
            let _ = tx.send(SolverMsg::Log(format!(
                "[Elmer] 警告：求解器退出码为 0，但日志报告未收敛（{joined}），已将 converged 标记为 false"
            )));
        }
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let features_arc = Arc::new(features);

        if study_kind == crate::model::StudyKind::Eigenfrequency {
            let mut vtus = find_all_vtus(&case_dir, "case");
            if vtus.is_empty() {
                vtus = find_all_vtus(&case_dir.join("mesh"), "case");
            }
            if vtus.is_empty() {
                let _ = tx.send(SolverMsg::Failed {
                    message: format!(
                        "ElmerSolver 已退出，但未在 {} 或其 mesh 子目录中找到特征模态 case*.vtu 结果文件",
                        case_dir.display()
                    ),
                });
                return;
            }
            let modes = match load_elmer_eigen_vtu_results_with_vtu_nodes(&vtus, vtu_nodes, mesh.nodes.len(), display_physics) {
                Ok(m) => m,
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed { message: e });
                    return;
                }
            };
            let n_modes = modes.len();
            if !run_stats.eigen_freqs_hz.is_empty() && run_stats.eigen_freqs_hz.len() != n_modes {
                let _ = tx.send(SolverMsg::Log(format!(
                    "[Elmer] 警告：stdout 解析到 {} 个特征值，但 VTU 回读到 {} 阶模态，请检查模态编号对齐。",
                    run_stats.eigen_freqs_hz.len(),
                    n_modes
                )));
            }
            for (idx, (mode_num, mut result, vtu_path)) in modes.into_iter().enumerate() {
                let freq_hz = run_stats
                    .eigen_freqs_hz
                    .iter()
                    .find(|(m, _)| *m == mode_num)
                    .map(|(_, f)| *f);
                result.eigenfrequency_hz = freq_hz;
                let label = match freq_hz {
                    Some(f) => format!("ElmerSolver 模态 #{mode_num} ({f:.2} Hz)"),
                    None => format!("ElmerSolver 模态 #{mode_num}"),
                };
                let _ = tx.send(SolverMsg::Log(format!(
                    "[Elmer] 已回读模态 #{mode_num}: {}（max={:.3e} {}）",
                    vtu_path.display(),
                    result.max,
                    result.unit
                )));
                let sol = CaseSolution {
                    mesh: mesh.clone(),
                    features: features_arc.clone(),
                    result,
                    stats: SolveStats {
                        iterations: run_stats.iterations,
                        final_rel_residual: run_stats.final_rel_residual,
                        initial_residual: run_stats.initial_residual,
                        time_ms: elapsed_ms,
                        dof: vtu_nodes,
                        nnz: 0,
                        dirichlet_nodes: 0,
                        converged,
                        max_iterations: ELMER_MAX_ITER,
                        external: true,
                    },
                    convergence: if idx == 0 { run_stats.convergence.clone() } else { Vec::new() },
                    param_value: freq_hz,
                    physics: display_physics,
                    case_label: label,
                };
                let _ = tx.send(SolverMsg::CaseDone {
                    index: idx,
                    solution: Arc::new(sol),
                });
            }
            let _ = tx.send(SolverMsg::Finished { cases: n_modes });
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
        let (result, param_value, final_label) = if study_kind == crate::model::StudyKind::FrequencyDomain {
            let mut r = match load_elmer_harmonic_vtu_result_with_vtu_nodes(&vtu, vtu_nodes, mesh.nodes.len(), display_physics) {
                Ok(r) => r,
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed { message: e });
                    return;
                }
            };
            let f_hz = parse_sif_frequency_hz(&case_dir.join("case.sif"));
            r.frequency_hz = f_hz;
            let lbl = match f_hz {
                Some(f) => format!("ElmerSolver 谐响应 ({f:.2} Hz)"),
                None => "ElmerSolver 谐响应".to_owned(),
            };
            (r, f_hz, lbl)
        } else {
            let r = match load_elmer_vtu_result_with_vtu_nodes(&vtu, vtu_field, vtu_nodes, mesh.nodes.len(), resolved, display_physics) {
                Ok(r) => r,
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed { message: e });
                    return;
                }
            };
            (r, None, case_label)
        };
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
            features: features_arc,
            result,
            stats: SolveStats {
                iterations: run_stats.iterations,
                final_rel_residual: run_stats.final_rel_residual,
                initial_residual: run_stats.initial_residual,
                time_ms: elapsed_ms,
                dof: vtu_nodes,
                nnz: 0,
                dirichlet_nodes: 0,
                converged,
                max_iterations: ELMER_MAX_ITER,
                external: true,
            },
            convergence: run_stats.convergence,
            param_value,
            physics: display_physics,
            case_label: final_label,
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

