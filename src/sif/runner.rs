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
    if lower.contains("linear system abort not converged")
        || (lower.contains("abort not converged") && lower.contains('='))
    {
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

/// Find all parallel `<stem>[_t]NNNN.pvtu` result files in `dir`, sorted ascending by index.
pub fn find_all_pvtus(dir: &Path, stem: &str) -> Vec<(u64, PathBuf)> {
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
        let Some(idx) = rest.strip_suffix(".pvtu") else {
            continue;
        };
        if let Ok(n) = idx.parse::<u64>() {
            out.push((n, e.path()));
        }
    }
    out.sort_by_key(|(n, _)| *n);
    out
}

/// Discover all Elmer result files (`.pvtu` preferred in parallel mode, else `.vtu`)
/// across `case_dir` and `case_dir/mesh`.
fn find_all_elmer_result_files(case_dir: &Path, stem: &str, prefer_pvtu: bool) -> Vec<(u64, PathBuf)> {
    if prefer_pvtu {
        let mut pvtus = find_all_pvtus(case_dir, stem);
        if pvtus.is_empty() {
            pvtus = find_all_pvtus(&case_dir.join("mesh"), stem);
        }
        if !pvtus.is_empty() {
            return pvtus;
        }
    }
    let mut vtus = find_all_vtus(case_dir, stem);
    if vtus.is_empty() {
        vtus = find_all_vtus(&case_dir.join("mesh"), stem);
    }
    vtus
}

/// Pick the newest result file in a case directory. Elmer's VtuOutputSolver
/// names its files `<stem>NNNN.vtu` (`case0002.vtu`), so both that form and the
/// `_tNNNN` spelling are accepted; the highest index wins.
pub fn find_latest_vtu(dir: &Path, stem: &str) -> Option<PathBuf> {
    find_all_vtus(dir, stem).into_iter().last().map(|(_, p)| p)
}

/// Remove stale `*.vtu` and `*.pvtu` files from a directory before launching a fresh run.
pub(super) fn clear_stale_vtu(dir: &Path, stem: &str) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with(stem) && (name.ends_with(".vtu") || name.ends_with(".pvtu")) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

const MAX_VTU_BLOCK_BYTES: usize = 256 * 1024 * 1024; // 256 MiB safety cap per array

#[derive(Clone, Copy, Debug)]
enum VtuAppended<'a> {
    Raw(&'a [u8]),
    Base64(&'a [u8]),
}

#[derive(Clone, Copy, Debug)]
struct VtuMeta<'a> {
    big_endian: bool,
    header_u64: bool,
    zlib: bool,
    appended: Option<VtuAppended<'a>>,
}

impl Default for VtuMeta<'_> {
    fn default() -> Self {
        Self {
            big_endian: false,
            header_u64: false,
            zlib: false,
            appended: None,
        }
    }
}

struct VtuDocument<'a> {
    point_data: &'a str,
    point_data_lower: String,
    meta: VtuMeta<'a>,
}

fn find_ascii_ci(haystack: &[u8], needle_lower: &[u8], start: usize) -> Option<usize> {
    if needle_lower.is_empty() {
        return Some(start.min(haystack.len()));
    }
    if start >= haystack.len() || haystack.len() - start < needle_lower.len() {
        return None;
    }
    let last = haystack.len() - needle_lower.len();
    for i in start..=last {
        if haystack[i..i + needle_lower.len()].eq_ignore_ascii_case(needle_lower) {
            return Some(i);
        }
    }
    None
}

fn find_xml_attr<'a>(attrs: &'a str, name_lower: &str) -> Option<&'a str> {
    let bytes = attrs.as_bytes();
    let needle = name_lower.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let rel = find_ascii_ci(bytes, needle, pos)?;
        let before_ok = rel == 0 || bytes[rel - 1].is_ascii_whitespace();
        let after = rel + needle.len();
        if before_ok && after < bytes.len() {
            let mut eq = after;
            while eq < bytes.len() && bytes[eq].is_ascii_whitespace() {
                eq += 1;
            }
            if eq < bytes.len() && bytes[eq] == b'=' {
                let mut q = eq + 1;
                while q < bytes.len() && bytes[q].is_ascii_whitespace() {
                    q += 1;
                }
                if q < bytes.len() && (bytes[q] == b'"' || bytes[q] == b'\'') {
                    let quote = bytes[q];
                    let val_start = q + 1;
                    let val_end_rel = bytes[val_start..].iter().position(|&b| b == quote)?;
                    return Some(&attrs[val_start..val_start + val_end_rel]);
                }
            }
        }
        pos = after;
    }
    None
}

fn rfind_ascii_ci(haystack: &[u8], needle_lower: &[u8], min_pos: usize) -> Option<usize> {
    if needle_lower.is_empty() || haystack.len() < needle_lower.len() {
        return None;
    }
    let last_start = haystack.len() - needle_lower.len();
    if min_pos > last_start {
        return None;
    }
    for i in (min_pos..=last_start).rev() {
        if haystack[i..i + needle_lower.len()]
            .iter()
            .zip(needle_lower.iter())
            .all(|(&a, &b)| a.to_ascii_lowercase() == b)
        {
            return Some(i);
        }
    }
    None
}

fn parse_vtk_meta(bytes: &[u8]) -> Result<(VtuMeta<'_>, usize), VtuArrayError> {
    let mut meta = VtuMeta::default();
    let mut xml_end = bytes.len();

    if let Some(app_start) = find_ascii_ci(bytes, b"<appendeddata", 0).filter(|&pos| {
        bytes
            .get(pos + "<appendeddata".len())
            .is_some_and(|b| *b == b'>' || b.is_ascii_whitespace())
    }) {
        let after_tag = app_start + "<appendeddata".len();
        let gt_rel = bytes[after_tag..]
            .iter()
            .position(|&b| b == b'>')
            .ok_or_else(|| VtuArrayError::Invalid("VTU <AppendedData> 标签格式异常".to_owned()))?;
        let attrs_bytes = &bytes[after_tag..after_tag + gt_rel];
        let attrs_str = std::str::from_utf8(attrs_bytes)
            .map_err(|_| VtuArrayError::Invalid("VTU <AppendedData> 属性非有效 UTF-8".to_owned()))?;
        let encoding = find_xml_attr(attrs_str, "encoding")
            .unwrap_or("raw")
            .to_ascii_lowercase();
        let body_start = after_tag + gt_rel + 1;
        let close_pos = rfind_ascii_ci(bytes, b"</appendeddata>", body_start)
            .ok_or_else(|| VtuArrayError::Invalid("VTU 缺少 </AppendedData> 闭合标签".to_owned()))?;
        let underscore_rel = bytes[body_start..close_pos]
            .iter()
            .position(|&b| b == b'_')
            .ok_or_else(|| VtuArrayError::Invalid("VTU <AppendedData> 缺少起始 '_' 分隔符".to_owned()))?;
        let data_slice = &bytes[body_start + underscore_rel + 1..close_pos];
        meta.appended = match encoding.as_str() {
            "raw" => Some(VtuAppended::Raw(data_slice)),
            "base64" => Some(VtuAppended::Base64(data_slice)),
            other => {
                return Err(VtuArrayError::Invalid(format!(
                    "不支持的 VTU AppendedData encoding: {other}"
                )));
            }
        };
        xml_end = app_start;
    }

    if let Some(vtk_start) = find_ascii_ci(&bytes[..xml_end], b"<vtkfile", 0) {
        let after_tag = vtk_start + "<vtkfile".len();
        if let Some(gt_rel) = bytes[after_tag..xml_end].iter().position(|&b| b == b'>') {
            let attrs_bytes = &bytes[after_tag..after_tag + gt_rel];
            if let Ok(attrs_str) = std::str::from_utf8(attrs_bytes) {
                if let Some(bo) = find_xml_attr(attrs_str, "byte_order") {
                    if bo.eq_ignore_ascii_case("BigEndian") {
                        meta.big_endian = true;
                    } else if !bo.eq_ignore_ascii_case("LittleEndian") {
                        return Err(VtuArrayError::Invalid(format!(
                            "不支持的 VTU byte_order: {bo}"
                        )));
                    }
                }
                if let Some(ht) = find_xml_attr(attrs_str, "header_type") {
                    if ht.eq_ignore_ascii_case("UInt64") {
                        meta.header_u64 = true;
                    } else if !ht.eq_ignore_ascii_case("UInt32") {
                        return Err(VtuArrayError::Invalid(format!(
                            "不支持的 VTU header_type: {ht}"
                        )));
                    }
                }
                if let Some(comp) = find_xml_attr(attrs_str, "compressor") {
                    let c = comp.trim();
                    if c.eq_ignore_ascii_case("vtkZLibDataCompressor") {
                        meta.zlib = true;
                    } else if !c.is_empty() {
                        return Err(VtuArrayError::Invalid(format!(
                            "不支持的 VTU compressor: {c}"
                        )));
                    }
                }
            }
        }
    }

    Ok((meta, xml_end))
}

impl<'a> VtuDocument<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self, VtuArrayError> {
        let (meta, xml_end) = parse_vtk_meta(bytes)?;
        let xml_bytes = &bytes[..xml_end];
        let mut search_from = 0usize;
        let open_end = loop {
            let tag_start = find_ascii_ci(xml_bytes, b"<pointdata", search_from)
                .ok_or_else(|| VtuArrayError::Invalid("VTU 缺少 <PointData> 节点数据段".to_owned()))?;
            let after = tag_start + "<pointdata".len();
            let next_byte = xml_bytes.get(after).copied();
            if matches!(next_byte, Some(b'>' | b' ' | b'\t' | b'\r' | b'\n')) {
                let gt_rel = xml_bytes[after..]
                    .iter()
                    .position(|&b| b == b'>')
                    .ok_or_else(|| VtuArrayError::Invalid("VTU <PointData> 标签格式异常".to_owned()))?;
                break after + gt_rel + 1;
            }
            search_from = after;
        };
        let close_pos = find_ascii_ci(xml_bytes, b"</pointdata>", open_end)
            .ok_or_else(|| VtuArrayError::Invalid("VTU 缺少 </PointData> 闭合标签".to_owned()))?;
        let point_data = std::str::from_utf8(&xml_bytes[open_end..close_pos])
            .map_err(|_| VtuArrayError::Invalid("VTU <PointData> 段落非有效 UTF-8".to_owned()))?;
        let point_data_lower = point_data.to_ascii_lowercase();
        Ok(Self {
            point_data,
            point_data_lower,
            meta,
        })
    }

    fn read_data_array(&self, field_name: &str, expected_len: usize) -> Result<Vec<f64>, VtuArrayError> {
        read_vtu_data_array_from_point_data_with_meta(
            self.point_data,
            &self.point_data_lower,
            &self.meta,
            field_name,
            expected_len,
        )
    }

    fn read_vector3(&self, field_name: &str, expected_nodes: usize) -> Result<Vec<[f64; 3]>, VtuArrayError> {
        let flat = self.read_data_array(field_name, expected_nodes * 3)?;
        let mut out = Vec::with_capacity(expected_nodes);
        for chunk in flat.chunks_exact(3) {
            out.push([chunk[0], chunk[1], chunk[2]]);
        }
        Ok(out)
    }
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Decode one Base64 stream (ignoring ASCII whitespace) stopping after the first
/// padded quantum (`=`) or once `out.len() >= max_out_bytes` so concatenated VTK
/// Base64 chunks never over-allocate or over-read into subsequent arrays.
fn decode_base64_chunk(input: &[u8], max_out_bytes: usize) -> Result<(Vec<u8>, usize), VtuArrayError> {
    let mut out = Vec::with_capacity(max_out_bytes.min(64 * 1024));
    let mut buf = [0u8; 4];
    let mut buf_len = 0usize;
    let mut idx = 0usize;
    let mut saw_pad = false;
    while idx < input.len() {
        let b = input[idx];
        idx += 1;
        if b.is_ascii_whitespace() {
            continue;
        }
        buf[buf_len] = b;
        buf_len += 1;
        if b == b'=' {
            saw_pad = true;
        }
        if buf_len == 4 {
            let v0 = b64_val(buf[0])
                .ok_or_else(|| VtuArrayError::Invalid("VTU Base64 编码包含非法字符".to_owned()))?;
            let v1 = b64_val(buf[1])
                .ok_or_else(|| VtuArrayError::Invalid("VTU Base64 编码包含非法字符".to_owned()))?;
            out.push((v0 << 2) | (v1 >> 4));
            if buf[2] == b'=' {
                if buf[3] != b'=' {
                    return Err(VtuArrayError::Invalid("VTU Base64 填充格式错误".to_owned()));
                }
            } else {
                let v2 = b64_val(buf[2])
                    .ok_or_else(|| VtuArrayError::Invalid("VTU Base64 编码包含非法字符".to_owned()))?;
                out.push((v1 << 4) | (v2 >> 2));
                if buf[3] != b'=' {
                    let v3 = b64_val(buf[3])
                        .ok_or_else(|| VtuArrayError::Invalid("VTU Base64 编码包含非法字符".to_owned()))?;
                    out.push((v2 << 6) | v3);
                }
            }
            buf_len = 0;
            if saw_pad || out.len() >= max_out_bytes {
                break;
            }
        }
    }
    if buf_len != 0 {
        return Err(VtuArrayError::Invalid("VTU Base64 数据长度未对齐".to_owned()));
    }
    Ok((out, idx))
}

fn read_header_word(data: &[u8], offset: usize, header_u64: bool, big_endian: bool) -> Result<usize, VtuArrayError> {
    if header_u64 {
        let end = offset
            .checked_add(8)
            .ok_or_else(|| VtuArrayError::Invalid("VTU 二进制头偏移溢出".to_owned()))?;
        let slice = data
            .get(offset..end)
            .ok_or_else(|| VtuArrayError::Invalid("VTU 二进制头数据截断".to_owned()))?;
        let arr: [u8; 8] = slice
            .try_into()
            .map_err(|_| VtuArrayError::Invalid("VTU 64位头切片长度异常".to_owned()))?;
        let val = if big_endian { u64::from_be_bytes(arr) } else { u64::from_le_bytes(arr) };
        usize::try_from(val).map_err(|_| VtuArrayError::Invalid("VTU 二进制头长度超出平台范围".to_owned()))
    } else {
        let end = offset
            .checked_add(4)
            .ok_or_else(|| VtuArrayError::Invalid("VTU 二进制头偏移溢出".to_owned()))?;
        let slice = data
            .get(offset..end)
            .ok_or_else(|| VtuArrayError::Invalid("VTU 二进制头数据截断".to_owned()))?;
        let arr: [u8; 4] = slice
            .try_into()
            .map_err(|_| VtuArrayError::Invalid("VTU 32位头切片长度异常".to_owned()))?;
        let val = if big_endian { u32::from_be_bytes(arr) } else { u32::from_le_bytes(arr) };
        Ok(val as usize)
    }
}

fn decode_vtk_uncompressed(
    raw: &[u8],
    expected_bytes: usize,
    meta: &VtuMeta<'_>,
    field_name: &str,
) -> Result<Vec<u8>, VtuArrayError> {
    let word_size = if meta.header_u64 { 8usize } else { 4usize };
    let declared = read_header_word(raw, 0, meta.header_u64, meta.big_endian)?;
    if declared > MAX_VTU_BLOCK_BYTES {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 声明字节数 ({declared}) 超过安全上限"
        )));
    }
    if declared != expected_bytes {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 二进制字节数不匹配: 期望 {expected_bytes}, 实际声明 {declared}"
        )));
    }
    let end = word_size
        .checked_add(declared)
        .ok_or_else(|| VtuArrayError::Invalid("VTU 二进制块长度溢出".to_owned()))?;
    let payload = raw.get(word_size..end).ok_or_else(|| {
        VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 二进制数据截断: 期望 {end} 字节，实际仅 {} 字节",
            raw.len()
        ))
    })?;
    Ok(payload.to_vec())
}

fn decode_vtk_zlib(
    raw: &[u8],
    expected_bytes: usize,
    meta: &VtuMeta<'_>,
    field_name: &str,
) -> Result<Vec<u8>, VtuArrayError> {
    // vtkZLibDataCompressor format:
    // [num_blocks, block_size, last_partial_block_size, comp_size_0, ..., comp_size_{n-1}] + compressed blocks
    let word_size = if meta.header_u64 { 8usize } else { 4usize };
    let num_blocks = read_header_word(raw, 0, meta.header_u64, meta.big_endian)?;
    let block_size = read_header_word(raw, word_size, meta.header_u64, meta.big_endian)?;
    let last_partial = read_header_word(raw, word_size * 2, meta.header_u64, meta.big_endian)?;
    if num_blocks == 0 {
        if expected_bytes == 0 {
            return Ok(Vec::new());
        }
        return Err(VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 压缩块数为 0，但期望 {expected_bytes} 字节"
        )));
    }
    if block_size == 0 || last_partial > block_size {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 压缩头块参数非法 (block_size={block_size}, last_partial={last_partial})"
        )));
    }
    let header_bytes = num_blocks
        .checked_add(3)
        .and_then(|w| w.checked_mul(word_size))
        .ok_or_else(|| VtuArrayError::Invalid("VTU 压缩头字节数溢出".to_owned()))?;
    if header_bytes > raw.len() {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 压缩头越界（声明 {header_bytes} 字节，实际 {} 字节）",
            raw.len()
        )));
    }
    // Per VTK XML spec, last_partial == 0 means the final block is a full block of size `block_size`.
    let last_block_size = if last_partial == 0 { block_size } else { last_partial };
    let expected_uncomp = (num_blocks - 1)
        .checked_mul(block_size)
        .and_then(|v| v.checked_add(last_block_size))
        .ok_or_else(|| VtuArrayError::Invalid("VTU 解压后字节数溢出".to_owned()))?;
    if expected_uncomp > MAX_VTU_BLOCK_BYTES || expected_uncomp != expected_bytes {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 压缩头字节数不匹配或超限: 期望 {expected_bytes}, 头声明 {expected_uncomp}"
        )));
    }

    let mut out = Vec::with_capacity(expected_bytes);
    let mut comp_off = header_bytes;
    for b in 0..num_blocks {
        let comp_len = read_header_word(raw, (3 + b) * word_size, meta.header_u64, meta.big_endian)?;
        let comp_end = comp_off
            .checked_add(comp_len)
            .ok_or_else(|| VtuArrayError::Invalid("VTU 压缩块偏移溢出".to_owned()))?;
        let comp_slice = raw.get(comp_off..comp_end).ok_or_else(|| {
            VtuArrayError::Invalid(format!("VTU 字段 '{field_name}' 压缩块 #{b} 数据截断"))
        })?;
        comp_off = comp_end;

        let remaining = (expected_bytes - out.len()) as u64;
        use std::io::Read;
        let mut decoder = flate2::read::ZlibDecoder::new(comp_slice).take(remaining + 1);
        decoder.read_to_end(&mut out).map_err(|e| {
            VtuArrayError::Invalid(format!("VTU 字段 '{field_name}' zlib 解压失败（块 #{b}）: {e}"))
        })?;
        if out.len() > expected_bytes {
            return Err(VtuArrayError::Invalid(format!(
                "VTU 字段 '{field_name}' 解压输出超出声明长度（防 OOM 拦截）"
            )));
        }
    }
    if out.len() != expected_bytes {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 解压长度不匹配: 期望 {expected_bytes}, 实际 {}",
            out.len()
        )));
    }
    Ok(out)
}

fn decode_vtk_block_from_raw(
    raw: &[u8],
    expected_bytes: usize,
    meta: &VtuMeta<'_>,
    field_name: &str,
) -> Result<Vec<u8>, VtuArrayError> {
    if expected_bytes > MAX_VTU_BLOCK_BYTES {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 期望字节数 ({expected_bytes}) 超过安全上限 ({MAX_VTU_BLOCK_BYTES})"
        )));
    }
    if meta.zlib {
        decode_vtk_zlib(raw, expected_bytes, meta, field_name)
    } else {
        decode_vtk_uncompressed(raw, expected_bytes, meta, field_name)
    }
}

fn skip_ascii_ws(mut s: &[u8]) -> &[u8] {
    while !s.is_empty() && s[0].is_ascii_whitespace() {
        s = &s[1..];
    }
    s
}

fn decode_b64_until(
    buf: &mut Vec<u8>,
    rest: &mut &[u8],
    target_len: usize,
    max_raw_bytes: usize,
    field_name: &str,
) -> Result<(), VtuArrayError> {
    if target_len > max_raw_bytes {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' Base64 目标长度 ({target_len}) 超过安全上限"
        )));
    }
    while buf.len() < target_len && !rest.is_empty() {
        let want = target_len - buf.len();
        let (chunk, c) = decode_base64_chunk(rest, want)?;
        if buf.len().saturating_add(chunk.len()) > max_raw_bytes {
            return Err(VtuArrayError::Invalid(format!(
                "VTU 字段 '{field_name}' Base64 累计字节数超过安全上限"
            )));
        }
        buf.extend_from_slice(&chunk);
        *rest = skip_ascii_ws(&rest[c..]);
        if c == 0 {
            break;
        }
    }
    Ok(())
}

fn decode_vtk_block_from_b64(
    b64: &[u8],
    expected_bytes: usize,
    meta: &VtuMeta<'_>,
    field_name: &str,
) -> Result<Vec<u8>, VtuArrayError> {
    if expected_bytes > MAX_VTU_BLOCK_BYTES {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 期望字节数 ({expected_bytes}) 超过安全上限 ({MAX_VTU_BLOCK_BYTES})"
        )));
    }
    let max_raw_bytes = MAX_VTU_BLOCK_BYTES.saturating_add(4 * 1024 * 1024);
    let word_size = if meta.header_u64 { 8usize } else { 4usize };
    let mut rest = skip_ascii_ws(b64);
    let mut buf = Vec::new();

    if !meta.zlib {
        decode_b64_until(&mut buf, &mut rest, word_size, max_raw_bytes, field_name)?;
        if buf.len() >= word_size {
            let declared = read_header_word(&buf, 0, meta.header_u64, meta.big_endian)?;
            if declared > MAX_VTU_BLOCK_BYTES {
                return Err(VtuArrayError::Invalid(format!(
                    "VTU 字段 '{field_name}' 声明字节数 ({declared}) 超过安全上限"
                )));
            }
            let needed = word_size
                .checked_add(declared)
                .ok_or_else(|| VtuArrayError::Invalid("VTU 二进制块长度溢出".to_owned()))?;
            decode_b64_until(&mut buf, &mut rest, needed, max_raw_bytes, field_name)?;
        }
        return decode_vtk_block_from_raw(&buf, expected_bytes, meta, field_name);
    }

    decode_b64_until(&mut buf, &mut rest, word_size * 3, max_raw_bytes, field_name)?;
    if buf.len() >= word_size * 3 {
        let num_blocks = read_header_word(&buf, 0, meta.header_u64, meta.big_endian)?;
        let hdr_bytes = num_blocks
            .checked_add(3)
            .and_then(|w| w.checked_mul(word_size))
            .ok_or_else(|| VtuArrayError::Invalid("VTU 压缩头字节数溢出".to_owned()))?;
        decode_b64_until(&mut buf, &mut rest, hdr_bytes, max_raw_bytes, field_name)?;
        if buf.len() >= hdr_bytes {
            let mut total_comp = 0usize;
            for bi in 0..num_blocks {
                let cl = read_header_word(&buf, (3 + bi) * word_size, meta.header_u64, meta.big_endian)?;
                total_comp = total_comp
                    .checked_add(cl)
                    .ok_or_else(|| VtuArrayError::Invalid("VTU 压缩总长溢出".to_owned()))?;
            }
            let needed = hdr_bytes
                .checked_add(total_comp)
                .ok_or_else(|| VtuArrayError::Invalid("VTU 压缩块总长溢出".to_owned()))?;
            decode_b64_until(&mut buf, &mut rest, needed, max_raw_bytes, field_name)?;
        }
    }
    decode_vtk_block_from_raw(&buf, expected_bytes, meta, field_name)
}

fn bytes_to_f64_vec(
    bytes: &[u8],
    is_f32: bool,
    big_endian: bool,
    expected_len: usize,
    field_name: &str,
) -> Result<Vec<f64>, VtuArrayError> {
    let elem_size = if is_f32 { 4usize } else { 8usize };
    let expected_bytes = expected_len
        .checked_mul(elem_size)
        .ok_or_else(|| VtuArrayError::Invalid("VTU 数组字节数溢出".to_owned()))?;
    if bytes.len() != expected_bytes {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 字节数不匹配: 期望 {expected_bytes}, 实际 {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(expected_len);
    if is_f32 {
        for chunk in bytes.chunks_exact(4) {
            let arr: [u8; 4] = chunk.try_into().map_err(|_| VtuArrayError::Invalid("VTU Float32 切片长度异常".to_owned()))?;
            let v = if big_endian { f32::from_be_bytes(arr) } else { f32::from_le_bytes(arr) } as f64;
            if !v.is_finite() {
                return Err(VtuArrayError::Invalid(format!(
                    "VTU 字段 '{field_name}' 包含非有限数值 ({v})"
                )));
            }
            out.push(v);
        }
    } else {
        for chunk in bytes.chunks_exact(8) {
            let arr: [u8; 8] = chunk.try_into().map_err(|_| VtuArrayError::Invalid("VTU Float64 切片长度异常".to_owned()))?;
            let v = if big_endian { f64::from_be_bytes(arr) } else { f64::from_le_bytes(arr) };
            if !v.is_finite() {
                return Err(VtuArrayError::Invalid(format!(
                    "VTU 字段 '{field_name}' 包含非有限数值 ({v})"
                )));
            }
            out.push(v);
        }
    }
    Ok(out)
}

/// Read a nodal scalar array out of an ASCII, binary, or appended `.vtu` written
/// by Elmer's ResultOutputSolver (case-insensitive `Name="..."` match).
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
    let doc = VtuDocument::parse(text.as_bytes())?;
    Ok((doc.point_data, doc.point_data_lower))
}

#[cfg(test)]
pub(super) fn read_vtu_data_array_from_point_data(
    point_data: &str,
    point_data_lower: &str,
    field_name: &str,
    expected_len: usize,
) -> Result<Vec<f64>, VtuArrayError> {
    let meta = VtuMeta::default();
    read_vtu_data_array_from_point_data_with_meta(
        point_data,
        point_data_lower,
        &meta,
        field_name,
        expected_len,
    )
}

fn parse_ascii_vtu_values(
    body: &str,
    is_self_closing: bool,
    expected_len: usize,
    field_name: &str,
) -> Result<Vec<f64>, VtuArrayError> {
    if is_self_closing {
        if expected_len == 0 {
            return Ok(Vec::new());
        }
        return Err(VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 为空自闭合标签（期望 {expected_len} 个数值）"
        )));
    }
    let mut values = Vec::with_capacity(expected_len);
    for tok in body.split_whitespace() {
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
    Ok(values)
}

fn parse_binary_vtu_values(
    body: &[u8],
    is_self_closing: bool,
    is_f32: bool,
    expected_len: usize,
    expected_bytes: usize,
    meta: &VtuMeta<'_>,
    field_name: &str,
) -> Result<Vec<f64>, VtuArrayError> {
    if is_self_closing {
        if expected_len == 0 {
            return Ok(Vec::new());
        }
        return Err(VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 二进制标签为空"
        )));
    }
    let decoded = decode_vtk_block_from_b64(body, expected_bytes, meta, field_name)?;
    bytes_to_f64_vec(&decoded, is_f32, meta.big_endian, expected_len, field_name)
}

fn parse_appended_vtu_values(
    tag_attrs_lower: &str,
    is_f32: bool,
    expected_len: usize,
    expected_bytes: usize,
    meta: &VtuMeta<'_>,
    field_name: &str,
) -> Result<Vec<f64>, VtuArrayError> {
    let offset_str = find_xml_attr(tag_attrs_lower, "offset").ok_or_else(|| {
        VtuArrayError::Invalid(format!("VTU 字段 '{field_name}' 缺少 offset 属性"))
    })?;
    let offset: usize = offset_str.trim().parse().map_err(|_| {
        VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' offset 属性非法: {offset_str}"
        ))
    })?;
    let appended = meta.appended.ok_or_else(|| {
        VtuArrayError::Invalid(format!(
            "VTU 字段 '{field_name}' 为 appended 格式，但文件缺少 <AppendedData>"
        ))
    })?;
    let decoded = match appended {
        VtuAppended::Raw(data) => {
            let slice = data.get(offset..).ok_or_else(|| {
                VtuArrayError::Invalid(format!(
                    "VTU 字段 '{field_name}' offset ({offset}) 超出 AppendedData 长度 ({})",
                    data.len()
                ))
            })?;
            decode_vtk_block_from_raw(slice, expected_bytes, meta, field_name)?
        }
        VtuAppended::Base64(data) => {
            let slice = data.get(offset..).ok_or_else(|| {
                VtuArrayError::Invalid(format!(
                    "VTU 字段 '{field_name}' offset ({offset}) 超出 AppendedData 长度 ({})",
                    data.len()
                ))
            })?;
            decode_vtk_block_from_b64(slice, expected_bytes, meta, field_name)?
        }
    };
    bytes_to_f64_vec(&decoded, is_f32, meta.big_endian, expected_len, field_name)
}

fn read_vtu_data_array_from_point_data_with_meta(
    point_data: &str,
    point_data_lower: &str,
    meta: &VtuMeta<'_>,
    field_name: &str,
    expected_len: usize,
) -> Result<Vec<f64>, VtuArrayError> {
    let field_lower = field_name.to_ascii_lowercase();
    let mut search_from = 0usize;
    while let Some(rel) = point_data_lower[search_from..].find("<dataarray") {
        let tag_start = search_from + rel;
        let after = tag_start + "<dataarray".len();
        let gt_rel = point_data_lower[after..]
            .find('>')
            .ok_or_else(|| VtuArrayError::Invalid("VTU DataArray 标签格式异常".to_owned()))?;
        let tag_end = after + gt_rel;
        let tag_attrs_lower = &point_data_lower[after..tag_end];
        let is_self_closing = tag_attrs_lower.trim_end().ends_with('/');
        let (body_start, body_end) = if is_self_closing {
            search_from = tag_end + 1;
            (tag_end, tag_end)
        } else {
            let bs = tag_end + 1;
            let close_rel = point_data_lower[bs..]
                .find("</dataarray>")
                .ok_or_else(|| VtuArrayError::Invalid("VTU DataArray 缺少闭合标签".to_owned()))?;
            let be = bs + close_rel;
            search_from = be + "</dataarray>".len();
            (bs, be)
        };

        let Some(name_attr) = find_xml_attr(tag_attrs_lower, "name") else {
            continue;
        };
        if name_attr != field_lower {
            continue;
        }
        let format_attr = find_xml_attr(tag_attrs_lower, "format").unwrap_or("ascii");
        let type_attr = find_xml_attr(tag_attrs_lower, "type").unwrap_or("float64");
        let is_f32 = match type_attr {
            "float64" => false,
            "float32" => true,
            other => {
                return Err(VtuArrayError::Invalid(format!(
                    "VTU 字段 '{field_name}' 不支持的数值类型: {other}"
                )));
            }
        };
        let elem_size = if is_f32 { 4usize } else { 8usize };
        let expected_bytes = expected_len
            .checked_mul(elem_size)
            .ok_or_else(|| VtuArrayError::Invalid("VTU 数组字节数溢出".to_owned()))?;
        if expected_bytes > MAX_VTU_BLOCK_BYTES {
            return Err(VtuArrayError::Invalid(format!(
                "VTU 字段 '{field_name}' 期望字节数 ({expected_bytes}) 超过安全上限 ({MAX_VTU_BLOCK_BYTES})"
            )));
        }

        return match format_attr {
            "ascii" => parse_ascii_vtu_values(
                &point_data[body_start..body_end],
                is_self_closing,
                expected_len,
                field_name,
            ),
            "binary" => parse_binary_vtu_values(
                point_data[body_start..body_end].as_bytes(),
                is_self_closing,
                is_f32,
                expected_len,
                expected_bytes,
                meta,
                field_name,
            ),
            "appended" => parse_appended_vtu_values(
                tag_attrs_lower,
                is_f32,
                expected_len,
                expected_bytes,
                meta,
                field_name,
            ),
            other => Err(VtuArrayError::Invalid(format!(
                "VTU 字段 '{field_name}' 不支持的 format: {other}"
            ))),
        };
    }
    Err(VtuArrayError::Missing(format!(
        "VTU PointData 中未找到字段 {field_name}"
    )))
}

#[cfg(test)]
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
    doc: &VtuDocument<'_>,
    field_name: &str,
    expected_nodes: usize,
) -> Result<Option<Vec<f64>>, String> {
    match doc.read_data_array(field_name, expected_nodes) {
        Ok(v) => Ok(Some(v)),
        Err(VtuArrayError::Missing(_)) => Ok(None),
        Err(VtuArrayError::Invalid(e)) => Err(e),
    }
}

fn read_optional_vtu_vector3_pd(
    doc: &VtuDocument<'_>,
    field_name: &str,
    expected_nodes: usize,
) -> Result<Option<Vec<[f64; 3]>>, String> {
    match doc.read_vector3(field_name, expected_nodes) {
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
    let bytes = std::fs::read(vtu_path).map_err(|e| format!("读取 VTU 失败: {e}"))?;
    let doc = VtuDocument::parse(&bytes).map_err(VtuArrayError::into_string)?;
    doc.read_data_array(field_name, expected_len)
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
    doc: &VtuDocument<'_>,
    field_name: &str,
    vtu_nodes: usize,
    corner_nodes: usize,
) -> Result<Vec<f64>, VtuArrayError> {
    if corner_nodes > vtu_nodes {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 节点投影参数非法: corner_nodes ({corner_nodes}) > vtu_nodes ({vtu_nodes})"
        )));
    }
    let mut out = doc.read_data_array(field_name, vtu_nodes)?;
    out.truncate(corner_nodes);
    Ok(out)
}

fn read_vtu_vector3_pd_projected(
    doc: &VtuDocument<'_>,
    field_name: &str,
    vtu_nodes: usize,
    corner_nodes: usize,
) -> Result<Vec<[f64; 3]>, VtuArrayError> {
    if corner_nodes > vtu_nodes {
        return Err(VtuArrayError::Invalid(format!(
            "VTU 节点投影参数非法: corner_nodes ({corner_nodes}) > vtu_nodes ({vtu_nodes})"
        )));
    }
    let mut out = doc.read_vector3(field_name, vtu_nodes)?;
    out.truncate(corner_nodes);
    Ok(out)
}

fn read_optional_vtu_scalar_pd_projected(
    doc: &VtuDocument<'_>,
    field_name: &str,
    vtu_nodes: usize,
    corner_nodes: usize,
) -> Result<Option<Vec<f64>>, String> {
    if corner_nodes > vtu_nodes {
        return Err(format!(
            "VTU 节点投影参数非法: corner_nodes ({corner_nodes}) > vtu_nodes ({vtu_nodes})"
        ));
    }
    match read_optional_vtu_scalar_pd(doc, field_name, vtu_nodes)? {
        Some(mut v) => {
            v.truncate(corner_nodes);
            Ok(Some(v))
        }
        None => Ok(None),
    }
}

fn read_optional_vtu_vector3_pd_projected(
    doc: &VtuDocument<'_>,
    field_name: &str,
    vtu_nodes: usize,
    corner_nodes: usize,
) -> Result<Option<Vec<[f64; 3]>>, String> {
    if corner_nodes > vtu_nodes {
        return Err(format!(
            "VTU 节点投影参数非法: corner_nodes ({corner_nodes}) > vtu_nodes ({vtu_nodes})"
        ));
    }
    match read_optional_vtu_vector3_pd(doc, field_name, vtu_nodes)? {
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
/// Parse `<Piece Source="..."/>` relative filenames from an Elmer `.pvtu` file,
/// rejecting absolute paths or `..` traversal components.
fn parse_pvtu_pieces(pvtu_text: &str) -> Result<Vec<String>, String> {
    let mut pieces = Vec::new();
    let bytes = pvtu_text.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = find_ascii_ci(bytes, b"<piece", pos) {
        let tag_start = rel + b"<piece".len();
        if bytes
            .get(tag_start)
            .is_some_and(|b| !b.is_ascii_whitespace() && *b != b'>' && *b != b'/')
        {
            pos = tag_start;
            continue;
        }
        let Some(end_off) = bytes[tag_start..].iter().position(|&b| b == b'>') else {
            return Err("PVTU <Piece> 标签未闭合".to_owned());
        };
        let attrs = &pvtu_text[tag_start..tag_start + end_off];
        if let Some(src_attr) = find_xml_attr(attrs, "source") {
            let trimmed = src_attr.trim();
            if trimmed.is_empty() {
                return Err("PVTU <Piece> 包含空的 Source 属性".to_owned());
            }
            let p = Path::new(trimmed);
            if p.is_absolute()
                || p.components().any(|c| {
                    matches!(
                        c,
                        std::path::Component::ParentDir
                            | std::path::Component::RootDir
                            | std::path::Component::Prefix(_)
                    )
                })
            {
                return Err(format!("PVTU <Piece> 包含非法路径 Source='{trimmed}'"));
            }
            pieces.push(trimmed.to_owned());
        }
        pos = tag_start + end_off + 1;
    }
    if pieces.is_empty() {
        return Err("PVTU 文件中未找到任何 <Piece Source=\"...\"/> 分片条目".to_owned());
    }
    Ok(pieces)
}

/// Extract the 1-based partition number `p` from an Elmer parallel VTU filename
/// such as `case_2np1_t0001.vtu` (`1`) or `case_4np3_t0002.vtu` (`3`).
fn parse_elmer_vtu_part_id(filename: &str) -> Option<usize> {
    let lower = filename.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    for i in 0..bytes.len().saturating_sub(2) {
        if bytes[i] == b'n' && bytes[i + 1] == b'p' {
            if i == 0 || !bytes[i - 1].is_ascii_digit() {
                continue;
            }
            let mut j = i + 2;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 2 {
                if let Ok(part_id) = lower[i + 2..j].parse::<usize>() {
                    if part_id >= 1 {
                        return Some(part_id);
                    }
                }
            }
        }
    }
    None
}

/// Read 0-based global node indices from ElmerGrid's `part.<p>.nodes` file.
fn read_partition_global_node_ids(nodes_path: &Path, vtu_nodes: usize) -> Result<Vec<usize>, String> {
    let text = std::fs::read_to_string(nodes_path)
        .map_err(|e| format!("读取分区节点表 {} 失败: {e}", nodes_path.display()))?;
    let mut ids = Vec::new();
    for (line_idx, raw) in text.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let first = trimmed
            .split_whitespace()
            .next()
            .ok_or_else(|| format!("{} 第 {} 行格式错误", nodes_path.display(), line_idx + 1))?;
        let gid: usize = first.parse().map_err(|_| {
            format!(
                "{} 第 {} 行全局节点编号无效: '{first}'",
                nodes_path.display(),
                line_idx + 1
            )
        })?;
        if gid == 0 || gid > vtu_nodes {
            return Err(format!(
                "{} 第 {} 行全局节点编号 {gid} 超出网格范围 1..={vtu_nodes}",
                nodes_path.display(),
                line_idx + 1
            ));
        }
        ids.push(gid - 1);
    }
    Ok(ids)
}

/// Unified VTU reader supporting both serial `.vtu` and parallel `.pvtu` + partitioned `.vtu` pieces.
enum ElmerVtuSource {
    Single(Vec<u8>),
    Parallel {
        pieces: Vec<(Vec<u8>, Vec<usize>)>,
    },
}

impl ElmerVtuSource {
    fn open(path: &Path, vtu_nodes: usize) -> Result<Self, String> {
        let is_pvtu = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("pvtu"));
        if !is_pvtu {
            let bytes = std::fs::read(path).map_err(|e| format!("读取 VTU 失败: {e}"))?;
            return Ok(Self::Single(bytes));
        }
        let pvtu_text = std::fs::read_to_string(path)
            .map_err(|e| format!("读取并行 PVTU {} 失败: {e}", path.display()))?;
        let rel_pieces = parse_pvtu_pieces(&pvtu_text)?;
        let n_parts = rel_pieces.len();
        let pvtu_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let part_dir_direct = pvtu_dir.join(format!("partitioning.{n_parts}"));
        let part_dir_mesh = pvtu_dir.join("mesh").join(format!("partitioning.{n_parts}"));
        let part_dir = if part_dir_direct.is_dir() {
            part_dir_direct
        } else if part_dir_mesh.is_dir() {
            part_dir_mesh
        } else {
            return Err(format!(
                "并行 PVTU 回读未找到分区目录 partitioning.{n_parts}（已检查 {} 与 {}）",
                part_dir_direct.display(),
                part_dir_mesh.display()
            ));
        };
        let mut pieces = Vec::with_capacity(n_parts);
        for (idx, rel) in rel_pieces.iter().enumerate() {
            let part_id = parse_elmer_vtu_part_id(rel).unwrap_or(idx + 1);
            let nodes_path = part_dir.join(format!("part.{part_id}.nodes"));
            let global_ids = read_partition_global_node_ids(&nodes_path, vtu_nodes)?;
            let piece_path = pvtu_dir.join(rel);
            let bytes = std::fs::read(&piece_path)
                .map_err(|e| format!("读取并行分片 VTU {} 失败: {e}", piece_path.display()))?;
            pieces.push((bytes, global_ids));
        }
        Ok(Self::Parallel { pieces })
    }

    fn read_scalar_projected(
        &self,
        field_name: &str,
        vtu_nodes: usize,
        corner_nodes: usize,
    ) -> Result<Vec<f64>, VtuArrayError> {
        match self {
            Self::Single(bytes) => {
                let doc = VtuDocument::parse(bytes)?;
                read_vtu_scalar_pd_projected(&doc, field_name, vtu_nodes, corner_nodes)
            }
            Self::Parallel { pieces } => {
                let mut global = vec![0.0f64; vtu_nodes];
                let mut seen = vec![false; vtu_nodes];
                for (bytes, gids) in pieces {
                    if gids.is_empty() {
                        continue;
                    }
                    let doc = VtuDocument::parse(bytes)?;
                    let local = doc.read_data_array(field_name, gids.len())?;
                    for (&gid, &val) in gids.iter().zip(local.iter()) {
                        global[gid] = val;
                        seen[gid] = true;
                    }
                }
                let missing = seen.iter().take(corner_nodes).filter(|&&ok| !ok).count();
                if missing > 0 {
                    return Err(VtuArrayError::Invalid(format!(
                        "并行 PVTU 字段 '{field_name}' 合并后缺少 {missing}/{corner_nodes} 个网格顶点"
                    )));
                }
                global.truncate(corner_nodes);
                Ok(global)
            }
        }
    }

    fn read_vector3_projected(
        &self,
        field_name: &str,
        vtu_nodes: usize,
        corner_nodes: usize,
    ) -> Result<Vec<[f64; 3]>, VtuArrayError> {
        match self {
            Self::Single(bytes) => {
                let doc = VtuDocument::parse(bytes)?;
                read_vtu_vector3_pd_projected(&doc, field_name, vtu_nodes, corner_nodes)
            }
            Self::Parallel { pieces } => {
                let mut global = vec![[0.0f64; 3]; vtu_nodes];
                let mut seen = vec![false; vtu_nodes];
                for (bytes, gids) in pieces {
                    if gids.is_empty() {
                        continue;
                    }
                    let doc = VtuDocument::parse(bytes)?;
                    let local = doc.read_vector3(field_name, gids.len())?;
                    for (&gid, &val) in gids.iter().zip(local.iter()) {
                        global[gid] = val;
                        seen[gid] = true;
                    }
                }
                let missing = seen.iter().take(corner_nodes).filter(|&&ok| !ok).count();
                if missing > 0 {
                    return Err(VtuArrayError::Invalid(format!(
                        "并行 PVTU 矢量场 '{field_name}' 合并后缺少 {missing}/{corner_nodes} 个网格顶点"
                    )));
                }
                global.truncate(corner_nodes);
                Ok(global)
            }
        }
    }

    fn read_optional_scalar_projected(
        &self,
        field_name: &str,
        vtu_nodes: usize,
        corner_nodes: usize,
    ) -> Result<Option<Vec<f64>>, String> {
        match self.read_scalar_projected(field_name, vtu_nodes, corner_nodes) {
            Ok(v) => Ok(Some(v)),
            Err(VtuArrayError::Missing(_)) => Ok(None),
            Err(VtuArrayError::Invalid(e)) => Err(e),
        }
    }

    fn read_optional_vector3_projected(
        &self,
        field_name: &str,
        vtu_nodes: usize,
        corner_nodes: usize,
    ) -> Result<Option<Vec<[f64; 3]>>, String> {
        match self.read_vector3_projected(field_name, vtu_nodes, corner_nodes) {
            Ok(v) => Ok(Some(v)),
            Err(VtuArrayError::Missing(_)) => Ok(None),
            Err(VtuArrayError::Invalid(e)) => Err(e),
        }
    }
}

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
    let doc = ElmerVtuSource::open(vtu, vtu_nodes)?;
    let is_p2 = vtu_nodes > corner_nodes;

    if resolved.uses_solid() {
        let disp = doc
            .read_vector3_projected(vtu_field, vtu_nodes, corner_nodes)
            .map_err(VtuArrayError::into_string)?;
        let mag: Vec<f64> = disp
            .iter()
            .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
            .collect();
        let mut r = FieldResult::from_values(mag, display_physics)?;
        r.is_p2 = is_p2;
        r.displacement = Some(Arc::new(disp));
        if let Some(vm) = doc.read_optional_scalar_projected("vonmises", vtu_nodes, corner_nodes)? {
            r.von_mises = Some(Arc::new(vm));
        }
        if resolved.uses_heat() {
            if let Some(t) =
                doc.read_optional_scalar_projected("temperature", vtu_nodes, corner_nodes)?
            {
                r.temperature = Some(Arc::new(t));
            }
        }
        if resolved.uses_current() {
            if let Some(v) =
                doc.read_optional_scalar_projected("potential", vtu_nodes, corner_nodes)?
            {
                r.secondary_values = Some(Arc::new(v));
            }
        }
        return Ok(r);
    }
    if resolved.uses_fluid() {
        let vel = doc.read_optional_vector3_projected("velocity", vtu_nodes, corner_nodes)?;
        let pres = doc.read_optional_scalar_projected("pressure", vtu_nodes, corner_nodes)?;
        let primary = if resolved == ResolvedElmerPhysics::ConjugateHeatTransfer {
            doc.read_scalar_projected("temperature", vtu_nodes, corner_nodes)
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
    let values = doc
        .read_scalar_projected(vtu_field, vtu_nodes, corner_nodes)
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
    let doc = ElmerVtuSource::open(vtu, vtu_nodes)?;

    let (disp_re, disp_im) = if let Some(re) =
        doc.read_optional_vector3_projected("displacement harmonicmode1", vtu_nodes, corner_nodes)?
    {
        let im_opt = doc.read_optional_vector3_projected(
            "displacement im harmonicmode1",
            vtu_nodes,
            corner_nodes,
        )?;
        (re, im_opt)
    } else if let Some(re) =
        doc.read_optional_vector3_projected("displacement re", vtu_nodes, corner_nodes)?
    {
        let im_opt =
            doc.read_optional_vector3_projected("displacement im", vtu_nodes, corner_nodes)?;
        (re, im_opt)
    } else {
        let re = doc
            .read_vector3_projected("displacement", vtu_nodes, corner_nodes)
            .map_err(VtuArrayError::into_string)?;
        let im_opt =
            doc.read_optional_vector3_projected("displacement im", vtu_nodes, corner_nodes)?;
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

    let vm_pair = if let Some(vm_re) =
        doc.read_optional_scalar_projected("vonmises harmonicmode1", vtu_nodes, corner_nodes)?
    {
        let vm_im = doc.read_optional_scalar_projected(
            "vonmises im harmonicmode1",
            vtu_nodes,
            corner_nodes,
        )?;
        Some((vm_re, vm_im))
    } else if let Some(vm_re) =
        doc.read_optional_scalar_projected("vonmises re", vtu_nodes, corner_nodes)?
    {
        let vm_im = doc.read_optional_scalar_projected("vonmises im", vtu_nodes, corner_nodes)?;
        Some((vm_re, vm_im))
    } else if let Some(vm_re) =
        doc.read_optional_scalar_projected("vonmises", vtu_nodes, corner_nodes)?
    {
        let vm_im = doc.read_optional_scalar_projected("vonmises im", vtu_nodes, corner_nodes)?;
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
        if let Some(t) =
            doc.read_optional_scalar_projected("temperature", vtu_nodes, corner_nodes)?
        {
            r.temperature = Some(Arc::new(t));
        }
    }
    if display_physics == PhysicsKind::ElectroThermalStress {
        if let Some(v) =
            doc.read_optional_scalar_projected("potential", vtu_nodes, corner_nodes)?
        {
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
                              doc: &ElmerVtuSource,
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
        if let Some(vm) = doc.read_optional_scalar_projected(&vm_compact, vtu_nodes, corner_nodes)?
        {
            r.von_mises = Some(Arc::new(vm));
        } else if let Some(vm) =
            doc.read_optional_scalar_projected(&vm_spaced, vtu_nodes, corner_nodes)?
        {
            r.von_mises = Some(Arc::new(vm));
        } else if let Some(vm) =
            doc.read_optional_scalar_projected("vonmises", vtu_nodes, corner_nodes)?
        {
            r.von_mises = Some(Arc::new(vm));
        }
        Ok(r)
    };

    if vtus.len() == 1 {
        let (file_idx, vtu) = &vtus[0];
        let doc = ElmerVtuSource::open(vtu, vtu_nodes)?;
        let mut modes = Vec::new();
        for m in 1..=20 {
            let compact = format!("displacement eigenmode{m}");
            let spaced = format!("displacement eigenmode {m}");
            let disp_opt = if let Some(d) =
                doc.read_optional_vector3_projected(&compact, vtu_nodes, corner_nodes)?
            {
                Some(d)
            } else {
                doc.read_optional_vector3_projected(&spaced, vtu_nodes, corner_nodes)?
            };
            if let Some(disp) = disp_opt {
                modes.push((m, build_mode_from_pd(disp, &doc, m)?, vtu.clone()));
            }
        }
        if !modes.is_empty() {
            return Ok(modes);
        }
        let disp = doc
            .read_vector3_projected("displacement", vtu_nodes, corner_nodes)
            .map_err(VtuArrayError::into_string)?;
        let mode_num = (*file_idx).max(1) as usize;
        return Ok(vec![(
            mode_num,
            build_mode_from_pd(disp, &doc, mode_num)?,
            vtu.clone(),
        )]);
    }

    let mut modes = Vec::with_capacity(vtus.len());
    for (idx, (file_idx, vtu)) in vtus.iter().enumerate() {
        let mode_num = if *file_idx > 0 { *file_idx as usize } else { idx + 1 };
        let doc = ElmerVtuSource::open(vtu, vtu_nodes)?;
        let compact = format!("displacement eigenmode{mode_num}");
        let spaced = format!("displacement eigenmode {mode_num}");
        let disp = if let Some(d) =
            doc.read_optional_vector3_projected(&compact, vtu_nodes, corner_nodes)?
        {
            d
        } else if let Some(d) =
            doc.read_optional_vector3_projected(&spaced, vtu_nodes, corner_nodes)?
        {
            d
        } else {
            doc.read_vector3_projected("displacement", vtu_nodes, corner_nodes)
                .map_err(VtuArrayError::into_string)?
        };
        modes.push((mode_num, build_mode_from_pd(disp, &doc, mode_num)?, vtu.clone()));
    }
    Ok(modes)
}

/// Parse `Frequency = Variable Time / Real ... End` table or single `Frequency = Real <val>`
/// from a generated `case.sif` for FrequencyDomain labeling and sweep ordering.
pub(super) fn parse_sif_frequencies_hz(sif_path: &Path) -> Vec<f64> {
    let Ok(text) = std::fs::read_to_string(sif_path) else {
        return Vec::new();
    };
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Frequency") {
            let Some(rhs) = rest.trim().strip_prefix('=') else {
                continue;
            };
            let rhs = rhs.trim();
            if rhs.eq_ignore_ascii_case("Variable Time") {
                let mut freqs = Vec::new();
                let mut in_real = false;
                for tbl_line in lines.by_ref() {
                    let t = tbl_line.trim();
                    if t.is_empty() || t.starts_with('!') {
                        continue;
                    }
                    if !in_real {
                        if t.eq_ignore_ascii_case("Real") {
                            in_real = true;
                        } else {
                            break;
                        }
                        continue;
                    }
                    if t.eq_ignore_ascii_case("End") {
                        break;
                    }
                    let mut parts = t.split_whitespace();
                    let _time_idx = parts.next();
                    if let Some(f_str) = parts.next() {
                        if let Ok(f) = f_str.parse::<f64>() {
                            if f.is_finite() && f > 0.0 {
                                freqs.push(f);
                            }
                        }
                    }
                }
                if !freqs.is_empty() {
                    return freqs;
                }
                continue;
            }
            let val_str = rhs.strip_prefix("Real").unwrap_or(rhs).trim();
            if let Ok(f) = val_str.parse::<f64>() {
                if f.is_finite() && f > 0.0 {
                    return vec![f];
                }
            }
        }
    }
    Vec::new()
}

/// Reconstruct physical output timestamps `t_k` [s] emitted by Elmer's `ResultOutputSolver`
/// for both single-segment `Transient` and multi-segment `TransientMulti` schedules.
///
/// Matches `ElmerSolver.F90`: inside each segment `k`, Elmer iterates `local_step = 1..n`
/// and saves whenever `(local_step - 1) % OutputIntervals(k) == 0`, then forces a final
/// save on the last step of the entire simulation if not already saved.
pub fn compute_elmer_transient_output_times(time: &ElmerTimeMode) -> Vec<f64> {
    let mut out = Vec::new();
    let mut t = 0.0_f64;
    let mut global_step: u64 = 0;
    let mut last_saved = false;

    let mut run_segment = |dt: f64, intervals: u32, output_interval: u32| {
        if intervals == 0 || output_interval == 0 || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let o = output_interval as u64;
        for local_idx in 0..intervals {
            global_step += 1;
            t += dt;
            if (local_idx as u64) % o == 0 {
                out.push(t);
                last_saved = true;
            } else {
                last_saved = false;
            }
        }
    };

    match time {
        ElmerTimeMode::SteadyState => return out,
        ElmerTimeMode::Transient {
            timestep_size,
            timestep_intervals,
            output_interval,
            ..
        } => {
            run_segment(*timestep_size, *timestep_intervals, *output_interval);
        }
        ElmerTimeMode::TransientMulti { segments, .. } => {
            for seg in segments {
                run_segment(seg.timestep_size, seg.timestep_intervals, seg.output_interval);
            }
        }
    }

    if global_step > 0 && !last_saved {
        out.push(t);
    }
    out
}

/// O(segments) summary `(expected_output_frames, final_time_s)` for Elmer transient schedules,
/// matching [`compute_elmer_transient_output_times`] without allocating a timestamp `Vec`.
pub fn summarize_elmer_transient_schedule(time: &ElmerTimeMode) -> (usize, f64) {
    let mut frames: u64 = 0;
    let mut total_t = 0.0_f64;
    let mut global_step: u64 = 0;
    let mut last_saved = false;

    let mut add_segment = |dt: f64, intervals: u32, output_interval: u32| {
        if intervals == 0 || output_interval == 0 || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let n = intervals as u64;
        let o = output_interval as u64;
        // Per-segment zero-based indices local_idx in [0, n - 1] where local_idx % o == 0.
        frames += (n - 1) / o + 1;
        last_saved = (n - 1) % o == 0;
        global_step += n;
        total_t += dt * (n as f64);
    };

    match time {
        ElmerTimeMode::SteadyState => return (0, 0.0),
        ElmerTimeMode::Transient {
            timestep_size,
            timestep_intervals,
            output_interval,
            ..
        } => {
            add_segment(*timestep_size, *timestep_intervals, *output_interval);
        }
        ElmerTimeMode::TransientMulti { segments, .. } => {
            for seg in segments {
                add_segment(seg.timestep_size, seg.timestep_intervals, seg.output_interval);
            }
        }
    }

    if global_step > 0 && !last_saved {
        frames += 1;
    }
    (frames as usize, total_t)
}

fn spawn_piped_command_with_envs(
    program: &str,
    args: &[String],
    cwd: Option<&Path>,
    envs: &[(&str, &str)],
    label: &str,
) -> Result<(std::process::Child, std::process::ChildStdout, std::process::ChildStderr), String> {
    let mut cmd = std::process::Command::new(program);
    cmd.args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("无法启动 {label} ({program}): {e}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| format!("{label} stdout 管道不可用"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| format!("{label} stderr 管道不可用"))?;
    Ok((child, stdout, stderr))
}

fn run_elmer_grid_partition(
    elmer_grid: &str,
    case_dir: &Path,
    procs: u32,
    tx: &Sender<SolverMsg>,
    cancel: &Arc<AtomicBool>,
) -> Result<(), String> {
    let part_dir = case_dir.join("mesh").join(format!("partitioning.{procs}"));
    if part_dir.exists() {
        let _ = std::fs::remove_dir_all(&part_dir);
    }
    let strategies: [(&str, Vec<String>); 2] = [
        (
            "METIS k-way",
            vec![
                "2".to_owned(),
                "2".to_owned(),
                "mesh".to_owned(),
                "-metiskway".to_owned(),
                procs.to_string(),
                "-nooverwrite".to_owned(),
            ],
        ),
        (
            "Cartesian",
            vec![
                "2".to_owned(),
                "2".to_owned(),
                "mesh".to_owned(),
                "-partition".to_owned(),
                procs.to_string(),
                "1".to_owned(),
                "1".to_owned(),
                "-nooverwrite".to_owned(),
            ],
        ),
    ];

    let mut last_err = String::new();
    for (idx, (strategy_name, args)) in strategies.iter().enumerate() {
        let _ = tx.send(SolverMsg::Log(format!(
            "[ElmerGrid] 正在执行 {procs} 分区网格划分（{strategy_name}）..."
        )));
        let (child, stdout, stderr) =
            spawn_piped_command(elmer_grid, args, Some(case_dir), "ElmerGrid")?;
        let tx_out = tx.clone();
        let out_handle = std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let t = line.trim();
                if !t.is_empty() {
                    let _ = tx_out.send(SolverMsg::Log(format!("[ElmerGrid] {t}")));
                }
            }
        });
        let tx_err = tx.clone();
        let err_handle = std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                let t = line.trim();
                if !t.is_empty() {
                    let _ = tx_err.send(SolverMsg::Log(format!("[ElmerGrid stderr] {t}")));
                }
            }
        });
        match wait_child_cancellable(child, cancel, out_handle, err_handle) {
            ChildOutcome::Exited(s) if s.success() && part_dir.is_dir() => {
                let _ = tx.send(SolverMsg::Log(format!(
                    "[ElmerGrid] 网格分区完成: {}",
                    part_dir.display()
                )));
                return Ok(());
            }
            ChildOutcome::Exited(s) => {
                last_err = format!(
                    "ElmerGrid ({strategy_name}) 退出码 {:?}，未生成 {}",
                    s.code(),
                    part_dir.display()
                );
                if idx + 1 < strategies.len() {
                    let _ = tx.send(SolverMsg::Log(format!(
                        "[ElmerGrid] {last_err}，尝试回退笛卡尔分区策略..."
                    )));
                    if part_dir.exists() {
                        let _ = std::fs::remove_dir_all(&part_dir);
                    }
                }
            }
            ChildOutcome::Cancelled => return Err("__CANCELLED__".to_owned()),
            ChildOutcome::WaitError(e) => return Err(format!("等待 ElmerGrid 进程失败: {e}")),
        }
    }
    Err(format!("ElmerGrid 网格分区失败：{last_err}"))
}

fn spawn_elmer_log_readers(
    stdout: std::process::ChildStdout,
    stderr: std::process::ChildStderr,
    tx: &Sender<SolverMsg>,
    stats: &Arc<Mutex<ElmerRunStats>>,
    elmer_max_iter: u32,
) -> (std::thread::JoinHandle<()>, std::thread::JoinHandle<()>) {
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
                        max_iter: elmer_max_iter,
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
    (stdout_handle, stderr_handle)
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
    let mpi_tools = find_elmer_mpi_tools(Some(solver_path));
    spawn_elmer_solver_with_mpi_tools(
        solver_path,
        case_dir,
        mesh,
        features,
        physics,
        study_kind,
        options,
        mpi_tools,
        tx,
        cancel,
    )
}

/// Launch ElmerSolver in serial or local MPI parallel mode using explicit [`ElmerMpiTools`].
/// When `options.mpi_procs > 1` and any parallel component is missing (or UMFPACK is selected),
/// transparently degrades to single-process serial execution and reports the exact reason in
/// both live logs and the returned `CaseSolution::case_label`.
#[allow(clippy::too_many_arguments)]
pub fn spawn_elmer_solver_with_mpi_tools(
    solver_path: &str,
    case_dir: &Path,
    mesh: Arc<MeshData>,
    features: Vec<ResolvedFeature>,
    physics: PhysicsKind,
    study_kind: crate::model::StudyKind,
    options: ElmerExportOptions,
    mpi_tools: ElmerMpiTools,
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
    let time_tag = match &options.time {
        ElmerTimeMode::SteadyState => "稳态",
        ElmerTimeMode::Transient { .. } | ElmerTimeMode::TransientMulti { .. } => "瞬态",
    };

    let requested_procs = options.mpi_procs.clamp(1, 64);
    let (effective_procs, degraded_reason): (u32, Option<String>) = if requested_procs > 1 {
        if options.linear_solver == crate::model::ElmerLinearSolver::Umfpack {
            (
                1,
                Some("UMFPACK 仅支持串行求解，已自动降级为单进程串行执行（如需并行直接法请切换为 MUMPS）".to_owned()),
            )
        } else if !mpi_tools.is_ready() {
            let missing = mpi_tools.missing_components().join("、");
            (
                1,
                Some(format!("缺失并行组件：{missing}，已自动降级为单进程串行求解")),
            )
        } else {
            (requested_procs, None)
        }
    } else {
        (1, None)
    };

    let label_suffix = if effective_procs > 1 {
        format!(" · MPI×{effective_procs}")
    } else if let Some(ref reason) = degraded_reason {
        format!(" · 已降级串行（{reason}）")
    } else {
        String::new()
    };
    let case_label = format!(
        "ElmerSolver ({}·{time_tag}{label_suffix})",
        resolved.short_label()
    );
    let case_dir: PathBuf = case_dir.to_path_buf();
    let vtu_nodes = resolve_elmer_vtu_node_count(&case_dir, &mesh)?;
    clear_stale_vtu(&case_dir, "case");
    clear_stale_vtu(&case_dir.join("mesh"), "case");

    if let Some(ref reason) = degraded_reason {
        let _ = tx.send(SolverMsg::Log(format!(
            "[Elmer] 警告：已请求 {requested_procs} 进程 MPI 并行，但{reason}"
        )));
    }

    let started = Instant::now();
    let stats = Arc::new(Mutex::new(ElmerRunStats::default()));

    // For serial runs, spawn immediately so missing/unexecutable solver_path surfaces synchronously.
    let pre_spawned = if effective_procs == 1 {
        let args = vec!["case.sif".to_owned()];
        let (child, stdout, stderr) =
            spawn_piped_command(solver_path, &args, Some(&case_dir), "ElmerSolver")?;
        let (stdout_handle, stderr_handle) =
            spawn_elmer_log_readers(stdout, stderr, &tx, &stats, ELMER_MAX_ITER);
        Some((child, stdout_handle, stderr_handle))
    } else {
        None
    };

    let worker = std::thread::spawn(move || {
        let (child, stdout_handle, stderr_handle) = if let Some(pre) = pre_spawned {
            pre
        } else {
            let elmer_grid = mpi_tools.elmer_grid.as_deref().unwrap_or("");
            let mpi_launcher = mpi_tools.mpi_launcher.as_deref().unwrap_or("");
            let elmer_solver_mpi = mpi_tools.elmer_solver_mpi.as_deref().unwrap_or("");
            if let Err(e) =
                run_elmer_grid_partition(elmer_grid, &case_dir, effective_procs, &tx, &cancel)
            {
                if e == "__CANCELLED__" {
                    let _ = tx.send(SolverMsg::Cancelled);
                } else {
                    let _ = tx.send(SolverMsg::Failed { message: e });
                }
                return;
            }
            let _ = tx.send(SolverMsg::Log(format!(
                "[Elmer] 启动 MPI 并行求解: {mpi_launcher} -n {effective_procs} {elmer_solver_mpi} case.sif"
            )));
            let mpi_args = vec![
                "-n".to_owned(),
                effective_procs.to_string(),
                elmer_solver_mpi.to_owned(),
                "case.sif".to_owned(),
            ];
            let mpi_envs = [
                ("OMPI_MCA_rmaps_base_oversubscribe", "1"),
                ("PRTE_MCA_rmaps_default_mapping_policy", ":OVERSUBSCRIBE"),
            ];
            match spawn_piped_command_with_envs(
                mpi_launcher,
                &mpi_args,
                Some(&case_dir),
                &mpi_envs,
                "ElmerSolver_mpi",
            ) {
                Ok((c, out, err)) => {
                    let (oh, eh) = spawn_elmer_log_readers(out, err, &tx, &stats, ELMER_MAX_ITER);
                    (c, oh, eh)
                }
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed { message: e });
                    return;
                }
            }
        };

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
        let run_stats = stats
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        if !status.success() {
            let code_str = status
                .code()
                .map_or_else(|| "未知".to_owned(), |c| c.to_string());
            let message = if !run_stats.non_converged_reasons.is_empty() {
                let joined = run_stats.non_converged_reasons.join(" | ");
                let _ = tx.send(SolverMsg::Log(format!(
                    "[Elmer] 未收敛中止（退出码 {code_str}）：{joined}"
                )));
                format!("ElmerSolver 因未收敛中止（退出码 {code_str}）：{joined}")
            } else {
                format!("ElmerSolver 异常退出（退出码 {code_str}）。请检查上方 [Elmer] / [Elmer stderr] 日志。")
            };
            let _ = tx.send(SolverMsg::Failed { message });
            return;
        }
        let converged = run_stats.non_converged_reasons.is_empty();
        if !converged {
            let joined = run_stats.non_converged_reasons.join(" | ");
            let _ = tx.send(SolverMsg::Log(format!(
                "[Elmer] 警告：求解器退出码为 0，但日志报告未收敛（{joined}），已将 converged 标记为 false"
            )));
        }
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let features_arc = Arc::new(features);

        let prefer_pvtu = effective_procs > 1;
        if study_kind == crate::model::StudyKind::Eigenfrequency {
            let vtus = find_all_elmer_result_files(&case_dir, "case", prefer_pvtu);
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
                    Some(f) => format!("ElmerSolver 模态 #{mode_num} ({f:.2} Hz){label_suffix}"),
                    None => format!("ElmerSolver 模态 #{mode_num}{label_suffix}"),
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

        if study_kind == crate::model::StudyKind::FrequencyDomain {
            let mut vtus = find_all_elmer_result_files(&case_dir, "case", prefer_pvtu);
            if vtus.is_empty() {
                let _ = tx.send(SolverMsg::Failed {
                    message: format!(
                        "ElmerSolver 已退出，但未在 {} 或其 mesh 子目录中找到谐响应 case*.vtu 结果文件",
                        case_dir.display()
                    ),
                });
                return;
            }
            let freqs = parse_sif_frequencies_hz(&case_dir.join("case.sif"));
            if freqs.len() <= 1 {
                // Single-frequency coupled steady-state runs (e.g. ThermalStress /
                // ElectroThermalStress) may emit intermediate VTU snapshots across
                // coupled outer iterations; keep only the final converged VTU.
                if let Some(last) = vtus.pop() {
                    vtus = vec![last];
                }
            } else if vtus.len() != freqs.len() {
                let _ = tx.send(SolverMsg::Log(format!(
                    "[Elmer] 警告：case.sif 配置了 {} 个扫频频点，但 VTU 回读到 {} 个结果文件，请检查求解日志。",
                    freqs.len(),
                    vtus.len()
                )));
            }
            let n_cases = vtus.len();
            for (idx, (_vtu_idx, vtu_path)) in vtus.into_iter().enumerate() {
                let mut r = match load_elmer_harmonic_vtu_result_with_vtu_nodes(
                    &vtu_path,
                    vtu_nodes,
                    mesh.nodes.len(),
                    display_physics,
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = tx.send(SolverMsg::Failed { message: e });
                        return;
                    }
                };
                let f_hz = freqs.get(idx).copied().or_else(|| {
                    if freqs.len() == 1 { Some(freqs[0]) } else { None }
                });
                r.frequency_hz = f_hz;
                let final_label = match f_hz {
                    Some(f) => format!("ElmerSolver 谐响应 ({f:.2} Hz){label_suffix}"),
                    None if n_cases == 1 => format!("ElmerSolver 谐响应{label_suffix}"),
                    None => format!("ElmerSolver 谐响应 #{}{label_suffix}", idx + 1),
                };
                let _ = tx.send(SolverMsg::Log(format!(
                    "[Elmer] 已回读谐响应 VTU #{}: {}（min={:.3} {}, max={:.3} {}）",
                    idx + 1,
                    vtu_path.display(),
                    r.min,
                    r.unit,
                    r.max,
                    r.unit
                )));
                let sol = CaseSolution {
                    mesh: mesh.clone(),
                    features: features_arc.clone(),
                    result: r,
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
                    convergence: if idx == 0 {
                        run_stats.convergence.clone()
                    } else {
                        Vec::new()
                    },
                    param_value: f_hz,
                    physics: display_physics,
                    case_label: final_label,
                };
                let _ = tx.send(SolverMsg::CaseDone {
                    index: idx,
                    solution: Arc::new(sol),
                });
            }
            let _ = tx.send(SolverMsg::Finished { cases: n_cases });
            return;
        }

        if options.time.is_transient() {
            let vtus = find_all_elmer_result_files(&case_dir, "case", prefer_pvtu);
            if vtus.is_empty() {
                let _ = tx.send(SolverMsg::Failed {
                    message: format!(
                        "ElmerSolver 已退出，但未在 {} 或其 mesh 子目录中找到瞬态 case*.vtu 结果文件",
                        case_dir.display()
                    ),
                });
                return;
            }
            let times = compute_elmer_transient_output_times(&options.time);
            if vtus.len() > 1 || matches!(options.time, ElmerTimeMode::TransientMulti { .. }) {
                if !times.is_empty() && times.len() != vtus.len() {
                    let _ = tx.send(SolverMsg::Log(format!(
                        "[Elmer] 警告：按时间步计划预期输出 {} 帧，但实际回读到 {} 个 VTU 文件，请检查时间步对齐。",
                        times.len(),
                        vtus.len()
                    )));
                }
                let n_cases = vtus.len();
                for (idx, (_vtu_idx, vtu_path)) in vtus.into_iter().enumerate() {
                    let result = match load_elmer_vtu_result_with_vtu_nodes(
                        &vtu_path,
                        vtu_field,
                        vtu_nodes,
                        mesh.nodes.len(),
                        resolved,
                        display_physics,
                    ) {
                        Ok(r) => r,
                        Err(e) => {
                            let _ = tx.send(SolverMsg::Failed { message: e });
                            return;
                        }
                    };
                    let t_val = times.get(idx).copied();
                    let final_label = match t_val {
                        Some(t) => format!("ElmerSolver ({}·瞬态 t={t:.4} s{label_suffix})", resolved.short_label()),
                        None => format!("{case_label} #{}", idx + 1),
                    };
                    let _ = tx.send(SolverMsg::Log(format!(
                        "[Elmer] 已回读瞬态 VTU #{}: {}（min={:.3} {}, max={:.3} {}）",
                        idx + 1,
                        vtu_path.display(),
                        result.min,
                        result.unit,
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
                        convergence: if idx == 0 {
                            run_stats.convergence.clone()
                        } else {
                            Vec::new()
                        },
                        param_value: t_val,
                        physics: display_physics,
                        case_label: final_label,
                    };
                    let _ = tx.send(SolverMsg::CaseDone {
                        index: idx,
                        solution: Arc::new(sol),
                    });
                }
                let _ = tx.send(SolverMsg::Finished { cases: n_cases });
                return;
            }
            let (_vtu_idx, vtu) = vtus.into_iter().last().unwrap();
            let result = match load_elmer_vtu_result_with_vtu_nodes(
                &vtu,
                vtu_field,
                vtu_nodes,
                mesh.nodes.len(),
                resolved,
                display_physics,
            ) {
                Ok(r) => r,
                Err(e) => {
                    let _ = tx.send(SolverMsg::Failed { message: e });
                    return;
                }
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
                param_value: times.last().copied(),
                physics: display_physics,
                case_label,
            };
            let _ = tx.send(SolverMsg::CaseDone {
                index: 0,
                solution: Arc::new(sol),
            });
            let _ = tx.send(SolverMsg::Finished { cases: 1 });
            return;
        }

        let vtu = match find_all_elmer_result_files(&case_dir, "case", prefer_pvtu)
            .into_iter()
            .last()
            .map(|(_, p)| p)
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
        let result = match load_elmer_vtu_result_with_vtu_nodes(&vtu, vtu_field, vtu_nodes, mesh.nodes.len(), resolved, display_physics) {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(SolverMsg::Failed { message: e });
                return;
            }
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

