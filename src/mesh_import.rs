//! External 3D mesh & CAD importer: Gmsh `.msh` (v2.2 / v4.1 ASCII & Binary) and `.stl` (ASCII / Binary),
//! with automatic feature-angle boundary face grouping for applying physics boundary conditions.

use crate::geometry::{classify_normal, Bounds, BoundaryInfo, BIN_LABELS};
use crate::mesh::{BoundaryFace, DomainInfo, MeshData, TetLocator};
use crate::model::MeshPreset;
use crate::topology::NativeCurveGroup;
use glam::DVec3;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::time::Instant;

/// Native physical group metadata parsed from a Gmsh `.msh` file (v2/v4, ASCII/binary).
#[derive(Clone, Debug, Default)]
struct ParsedPhysicalData {
    /// Maps `(dim, physical_tag) -> name` from `$PhysicalNames` (`dim`: 0=pt, 1=curve, 2=surf, 3=vol).
    names: HashMap<(u8, i64), String>,
    /// Maps compacted domain index `0..N` -> native physical volume tag (when present).
    dom_native_tags: HashMap<u32, i64>,
    /// Additional overlapping physical volume tags for domain index `0..N` (MSH v4 `numPhysicalTags > 1`).
    dom_extra_tags: HashMap<u32, Vec<i64>>,
    /// Maps canonical undirected edge `[min_n, max_n]` -> native physical curve tag (types 1 & 8).
    curve_edge_tags: HashMap<[u32; 2], i64>,
    /// Additional overlapping physical curve tags per canonical undirected edge.
    curve_extra_tags: HashMap<[u32; 2], Vec<i64>>,
    /// Additional overlapping physical surface tags per sorted boundary triangle.
    surf_extra_tags: HashMap<[u32; 3], Vec<i64>>,
    /// Sorted boundary triangles whose surface tag came from an untagged MSH v4 elementary entity
    /// (must never collide with physical surface tags or inherit `$PhysicalNames`).
    surf_untagged_elem: HashSet<[u32; 3]>,
}

/// Maps from elementary entity tags to all physical group tags in MSH v4 `$Entities`.
#[derive(Clone, Debug, Default)]
struct Msh4EntityPhysicalMaps {
    curves: HashMap<usize, Vec<usize>>,
    surfaces: HashMap<usize, Vec<usize>>,
    volumes: HashMap<usize, Vec<usize>>,
}

fn canon_edge(a: u32, b: u32) -> [u32; 2] {
    if a < b { [a, b] } else { [b, a] }
}

fn map_nodes_2(raw: &[usize], lut: &HashMap<usize, u32>) -> Option<[u32; 2]> {
    Some([*lut.get(&raw[0])?, *lut.get(&raw[1])?])
}

fn build_native_curve_groups(
    curve_edge_tags: &HashMap<[u32; 2], i64>,
    curve_extra_tags: &HashMap<[u32; 2], Vec<i64>>,
    phys_names: &HashMap<(u8, i64), String>,
) -> Vec<NativeCurveGroup> {
    if curve_edge_tags.is_empty() {
        return Vec::new();
    }
    // Partition curve segments by their complete physical membership `(primary_tag, sorted_extras)`
    // so segments sharing a primary tag with different secondary memberships stay distinct edges.
    let mut grouped: BTreeMap<(i64, Vec<i64>), Vec<[u32; 2]>> = BTreeMap::new();
    for (&seg, &tag) in curve_edge_tags {
        let mut extras: Vec<i64> = curve_extra_tags
            .get(&seg)
            .map(|v| v.iter().copied().filter(|&t| t != tag).collect())
            .unwrap_or_default();
        extras.sort_unstable();
        extras.dedup();
        grouped.entry((tag, extras)).or_default().push(seg);
    }
    grouped
        .into_iter()
        .map(|((tag, extras), mut segments)| {
            segments.sort_unstable();
            let name = phys_names.get(&(1, tag)).cloned();
            let extra_groups = extras
                .into_iter()
                .map(|t| (t, phys_names.get(&(1, t)).cloned()))
                .collect();
            NativeCurveGroup {
                tag,
                name,
                segments,
                extra_groups,
            }
        })
        .collect()
}

/// Parse Gmsh `$PhysicalNames` ASCII lines (`dim tag "name"`) into `(dim, tag) -> name`.
const MAX_PHYS_TAGS_PER_ENTITY: usize = 256;

fn parse_physical_names_lines<'a>(lines: impl Iterator<Item = &'a str>) -> HashMap<(u8, i64), String> {
    let mut out = HashMap::new();
    let mut iter = lines.map(str::trim).filter(|l| !l.is_empty()).peekable();
    let max_entries = match iter.peek().and_then(|l| l.parse::<usize>().ok()) {
        Some(declared) => {
            iter.next();
            declared.min(65_536)
        }
        None => 65_536,
    };
    for line in iter.take(max_entries) {
        let rest = line.trim_start();
        let Some(i1) = rest.find(|c: char| c.is_ascii_whitespace()) else {
            continue;
        };
        let dim_s = &rest[..i1];
        let after_dim = rest[i1..].trim_start();
        let Some(i2) = after_dim.find(|c: char| c.is_ascii_whitespace()) else {
            continue;
        };
        let tag_s = &after_dim[..i2];
        let name_part = after_dim[i2..].trim();
        let Ok(dim) = dim_s.parse::<u8>() else { continue };
        let Ok(tag) = tag_s.parse::<i64>() else { continue };
        if dim > 3 || tag <= 0 {
            continue;
        }
        let name = name_part
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(name_part)
            .trim();
        if !name.is_empty() {
            out.insert((dim, tag), name.to_owned());
        }
    }
    out
}

fn parse_physical_names_text(text: &str) -> HashMap<(u8, i64), String> {
    let Some(lines) = find_section(text, "$PhysicalNames", "$EndPhysicalNames") else {
        return HashMap::new();
    };
    parse_physical_names_lines(lines.into_iter())
}

fn parse_physical_names_bytes(bytes: &[u8]) -> HashMap<(u8, i64), String> {
    let Some(sec) = find_binary_section_body(bytes, b"$PhysicalNames") else {
        return HashMap::new();
    };
    let mut lines = Vec::new();
    for raw_line in sec.split(|&b| b == b'\n') {
        let trimmed = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if trimmed.trim_ascii() == b"$EndPhysicalNames" {
            break;
        }
        if let Ok(line) = std::str::from_utf8(trimmed) {
            lines.push(line.trim());
        }
        if lines.len() > 65_537 {
            break;
        }
    }
    parse_physical_names_lines(lines.into_iter())
}

/// Import a 3D mesh from a `.msh` (Gmsh v2.2/v4.1 ASCII) or `.stl` (ASCII/Binary) file.
pub fn import_mesh_file(
    path: &Path,
    preset: MeshPreset,
    feature_angle_deg: f64,
) -> Result<MeshData, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let bytes = std::fs::read(path)
        .map_err(|e| format!("无法读取网格文件 {}: {e}", path.display()))?;
    match ext.as_str() {
        "msh" => parse_gmsh_msh_bytes(&bytes, preset, feature_angle_deg),
        "stl" => parse_stl_bytes(&bytes, preset, feature_angle_deg),
        _ => Err(format!(
            "不支持的网格文件格式 '.{ext}'（目前支持 Gmsh .msh 与 .stl）"
        )),
    }
}

/// Parse an ASCII or Binary Gmsh `.msh` (version 2.2 or 4.1) from raw bytes into `MeshData`.
pub fn parse_gmsh_msh_bytes(
    bytes: &[u8],
    preset: MeshPreset,
    feature_angle_deg: f64,
) -> Result<MeshData, String> {
    let header = detect_msh_format_bytes(bytes)?;
    if !header.is_binary {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| "ASCII Gmsh .msh 文件包含无效 UTF-8 字节".to_owned())?;
        return parse_gmsh_msh(text, preset, feature_angle_deg);
    }
    parse_gmsh_msh_binary(bytes, &header, preset, feature_angle_deg)
}

/// Rebuild a `MeshData` with updated per-tetrahedron domain IDs (e.g. after Gmsh FormUnion remapping).
pub(crate) fn rebuild_mesh_with_domains(
    mesh: MeshData,
    tet_domain: Vec<u32>,
    feature_angle_deg: f64,
    preserve_boundary_tags: bool,
) -> Result<MeshData, String> {
    if tet_domain.len() != mesh.tets.len() {
        return Err(format!(
            "重映射域数组长度 ({}) 与四面体数量 ({}) 不匹配",
            tet_domain.len(),
            mesh.tets.len()
        ));
    }
    let mut preserved_tags: HashMap<[u32; 3], u32> = HashMap::new();
    let mut phys = ParsedPhysicalData::default();
    if preserve_boundary_tags {
        let bid_map: HashMap<u32, &BoundaryInfo> =
            mesh.boundaries.iter().map(|b| (b.id, b)).collect();
        for b in &mesh.boundaries {
            if let Some(ntag) = b.native_tag.filter(|&t| t > 0) {
                if let Some(name) = b.native_name.as_deref().filter(|s| !s.is_empty()) {
                    phys.names.insert((2, ntag), name.to_owned());
                }
            }
            if let Some(extras) = mesh
                .topology
                .extra_native_groups
                .get(&(crate::topology::EntityDim::Face, b.id))
            {
                for (etag, ename) in extras {
                    if let Some(name) = ename.as_deref().filter(|s| !s.is_empty()) {
                        phys.names.insert((2, *etag), name.to_owned());
                    }
                }
            }
        }
        for bf in &mesh.boundary_faces {
            if bf.boundary_id == 0 {
                continue;
            }
            let key = sorted_tri(bf.tri);
            let native_u32 = bid_map
                .get(&bf.boundary_id)
                .and_then(|b| b.native_tag)
                .and_then(|t| u32::try_from(t).ok())
                .filter(|&t| t > 0);
            if let Some(ntag) = native_u32 {
                preserved_tags.insert(key, ntag);
                if let Some(extras) = mesh
                    .topology
                    .extra_native_groups
                    .get(&(crate::topology::EntityDim::Face, bf.boundary_id))
                {
                    let extra_tags: Vec<i64> = extras.iter().map(|(t, _)| *t).collect();
                    if !extra_tags.is_empty() {
                        phys.surf_extra_tags.insert(key, extra_tags);
                    }
                }
            } else {
                preserved_tags.insert(key, bf.boundary_id);
                phys.surf_untagged_elem.insert(key);
            }
        }
        for d in &mesh.domains {
            let dom_id = d.index as u32;
            if let Some(ntag) = d.native_tag.filter(|&t| t > 0) {
                phys.dom_native_tags.insert(dom_id, ntag);
                if let Some(name) = d.native_name.as_deref().filter(|s| !s.is_empty()) {
                    phys.names.insert((3, ntag), name.to_owned());
                }
            }
            if let Some(extras) = mesh
                .topology
                .extra_native_groups
                .get(&(crate::topology::EntityDim::Domain, dom_id + 1))
            {
                let mut etags = Vec::new();
                for (etag, ename) in extras {
                    etags.push(*etag);
                    if let Some(name) = ename.as_deref().filter(|s| !s.is_empty()) {
                        phys.names.insert((3, *etag), name.to_owned());
                    }
                }
                if !etags.is_empty() {
                    phys.dom_extra_tags.insert(dom_id, etags);
                }
            }
        }
    }
    for e in &mesh.topology.edges {
        if let Some(tag) = e.signature.native_tag {
            if let Some(name) = e.signature.native_name.as_deref().filter(|s| !s.is_empty()) {
                phys.names.insert((1, tag), name.to_owned());
            }
            let extra_curve: Vec<i64> = mesh
                .topology
                .extra_native_groups
                .get(&(crate::topology::EntityDim::Edge, e.id))
                .map(|v| {
                    for (et, en) in v {
                        if let Some(name) = en.as_deref().filter(|s| !s.is_empty()) {
                            phys.names.insert((1, *et), name.to_owned());
                        }
                    }
                    v.iter().map(|(et, _)| *et).collect()
                })
                .unwrap_or_default();
            for &si in &e.members {
                if let Some(seg) = mesh.topology.edge_segments.get(si as usize) {
                    let ckey = canon_edge(seg.nodes[0], seg.nodes[1]);
                    phys.curve_edge_tags.insert(ckey, tag);
                    if !extra_curve.is_empty() {
                        phys.curve_extra_tags.insert(ckey, extra_curve.clone());
                    }
                }
            }
        }
    }
    build_mesh_data(
        mesh.nodes,
        mesh.tets,
        tet_domain,
        &preserved_tags,
        &phys,
        mesh.preset,
        feature_angle_deg,
        Instant::now(),
    )
}

/// Parse an ASCII Gmsh `.msh` (version 2.2 or 4.1) into `MeshData`.
pub fn parse_gmsh_msh(
    text: &str,
    preset: MeshPreset,
    feature_angle_deg: f64,
) -> Result<MeshData, String> {
    let t0 = Instant::now();
    let version = detect_msh_version(text)?;
    let phys_names = parse_physical_names_text(text);
    let (nodes, id_to_idx) = if version.starts_with('4') {
        parse_msh4_nodes(text)?
    } else {
        parse_msh2_nodes(text)?
    };
    if nodes.is_empty() {
        return Err("Gmsh .msh 文件中未找到任何节点".to_owned());
    }
    let (raw_tets, raw_tet_doms, surf_tri_tags, mut phys) = if version.starts_with('4') {
        parse_msh4_elements(text, &id_to_idx)?
    } else {
        parse_msh2_elements(text, &id_to_idx)?
    };
    phys.names = phys_names;
    if raw_tets.is_empty() {
        return Err("Gmsh .msh 文件中未找到任何 3D 四面体单元（类型 4/11）".to_owned());
    }
    build_mesh_data(
        nodes,
        raw_tets,
        raw_tet_doms,
        &surf_tri_tags,
        &phys,
        preset,
        feature_angle_deg,
        t0,
    )
}

/// Parse an ASCII or Binary `.stl` surface mesh and voxelize its closed interior into tetrahedra.
pub fn parse_stl_bytes(
    bytes: &[u8],
    preset: MeshPreset,
    feature_angle_deg: f64,
) -> Result<MeshData, String> {
    let t0 = Instant::now();
    let raw_tris = if is_binary_stl(bytes) {
        parse_binary_stl(bytes)?
    } else {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| "STL 文件既不符合 Binary 长度规范，也不是有效 UTF-8 ASCII".to_owned())?;
        parse_ascii_stl(text)?
    };
    if raw_tris.len() < 4 {
        return Err("STL 表面三角形过少，无法构成封闭 3D 体".to_owned());
    }

    let (f32_tris, bbox) = stl_triangles_and_bounds(&raw_tris);
    let ext = bbox.extents();
    if ext.x <= 1e-12 || ext.y <= 1e-12 || ext.z <= 1e-12 {
        return Err("STL 模型在某一坐标轴上厚度为零，无法生成 3D 体网格".to_owned());
    }

    let base_res: usize = (preset.factor().round() as usize).clamp(8, 28);
    let max_ext = ext.x.max(ext.y).max(ext.z);
    let h = max_ext / base_res as f64;
    let nx = ((ext.x / h).ceil() as usize).clamp(3, 36);
    let ny = ((ext.y / h).ceil() as usize).clamp(3, 36);
    let nz = ((ext.z / h).ceil() as usize).clamp(3, 36);

    let (nodes, tets) = voxelize_closed_surface(&f32_tris, bbox, [nx, ny, nz])?;
    let tet_doms = vec![0u32; tets.len()];
    let empty_tags = HashMap::new();
    let empty_phys = ParsedPhysicalData::default();
    build_mesh_data(
        nodes,
        tets,
        tet_doms,
        &empty_tags,
        &empty_phys,
        preset,
        feature_angle_deg,
        t0,
    )
}

/// Group boundary faces into smooth patches using a normal dihedral-angle threshold.
pub fn group_boundary_faces_by_feature_angle(
    nodes: &[[f64; 3]],
    faces: &mut [BoundaryFace],
    feature_angle_deg: f64,
) -> Vec<BoundaryInfo> {
    if faces.is_empty() {
        return Vec::new();
    }
    let safe_angle = if feature_angle_deg.is_finite() {
        feature_angle_deg.clamp(1.0, 89.0)
    } else {
        30.0
    };
    let cos_thresh = safe_angle.to_radians().cos();
    let normals: Vec<DVec3> = faces.iter().map(|f| face_unit_normal(nodes, f.tri)).collect();

    // Build edge-to-face adjacency within each domain.
    let mut edge_map: HashMap<(u32, u32, u32), Vec<usize>> = HashMap::new();
    for (fi, f) in faces.iter().enumerate() {
        for &(a, b) in &[(f.tri[0], f.tri[1]), (f.tri[1], f.tri[2]), (f.tri[2], f.tri[0])] {
            let key = (f.domain, a.min(b), a.max(b));
            edge_map.entry(key).or_default().push(fi);
        }
    }

    let mut visited = vec![false; faces.len()];
    let mut infos = Vec::new();
    let mut next_bid = 1u32;

    for start in 0..faces.len() {
        if visited[start] {
            continue;
        }
        let dom = faces[start].domain;
        let bid = next_bid;
        next_bid += 1;

        let mut queue = VecDeque::new();
        queue.push_back(start);
        visited[start] = true;

        let mut area_sum = 0.0;
        let mut normal_sum = DVec3::ZERO;
        while let Some(fi) = queue.pop_front() {
            faces[fi].boundary_id = bid;
            let tri = faces[fi].tri;
            let a = face_area(nodes, tri);
            area_sum += a;
            normal_sum += normals[fi] * a;

            for &(u, v) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let key = (dom, u.min(v), u.max(v));
                if let Some(nbrs) = edge_map.get(&key) {
                    for &nj in nbrs {
                        if !visited[nj] && normals[fi].dot(normals[nj]) >= cos_thresh {
                            visited[nj] = true;
                            queue.push_back(nj);
                        }
                    }
                }
            }
        }

        let avg_n = if normal_sum.length_squared() > 1e-24 {
            normal_sum.normalize()
        } else {
            DVec3::Z
        };
        let bin = classify_normal(avg_n);
        let dir_lbl = BIN_LABELS[bin.min(5)];
        infos.push(BoundaryInfo {
            id: bid,
            domain: dom as usize,
            bin,
            name: format!("导入面 {bid} ({dir_lbl})"),
            area: area_sum,
            native_tag: None,
            native_name: None,
        });
    }
    infos
}

// ---------------------------------------------------------------------------
// Gmsh .msh section parsers
// ---------------------------------------------------------------------------

fn detect_msh_version(text: &str) -> Result<String, String> {
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if line.trim() == "$MeshFormat" {
            if let Some(ver_line) = lines.next() {
                let mut parts = ver_line.split_whitespace();
                let ver = parts.next().unwrap_or("2.2").to_owned();
                let file_type = parts.next().unwrap_or("0");
                if file_type != "0" {
                    return Err("暂不支持二进制 Gmsh .msh，请导出为 ASCII 格式".to_owned());
                }
                return Ok(ver);
            }
        }
    }
    Err("无效的 Gmsh .msh 文件：缺少 $MeshFormat 段".to_owned())
}

struct MshFormatHeader {
    version: String,
    is_binary: bool,
    data_size: usize,
    little_endian: bool,
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn find_tag_line_body_start(bytes: &[u8], start_from: usize, tag: &[u8]) -> Option<usize> {
    let mut pos = start_from;
    while let Some(rel) = find_subslice(&bytes[pos..], tag) {
        let idx = pos + rel;
        let mut line_start = idx;
        while line_start > 0 && matches!(bytes[line_start - 1], b' ' | b'\t') {
            line_start -= 1;
        }
        let at_line_start =
            line_start == 0 || bytes[line_start - 1] == b'\n' || bytes[line_start - 1] == b'\r';
        let mut after = idx + tag.len();
        while after < bytes.len() && matches!(bytes[after], b' ' | b'\t') {
            after += 1;
        }
        let after_ok = after < bytes.len() && (bytes[after] == b'\n' || bytes[after] == b'\r');
        if at_line_start && after_ok {
            if bytes.get(after) == Some(&b'\r') {
                after += 1;
            }
            if bytes.get(after) == Some(&b'\n') {
                after += 1;
            }
            return Some(after);
        }
        pos = idx + tag.len();
    }
    None
}

/// Return the slice immediately after `<start_tag>` line through EOF, avoiding scanning into binary payloads.
fn find_binary_section_body<'a>(bytes: &'a [u8], start_tag: &[u8]) -> Option<&'a [u8]> {
    let body_start = find_tag_line_body_start(bytes, 0, start_tag)?;
    Some(&bytes[body_start..])
}

fn is_supported_msh_v2(version: &str) -> bool {
    version == "2" || version.starts_with("2.")
}

fn is_supported_msh_v4(version: &str) -> bool {
    version == "4" || version.starts_with("4.")
}

fn detect_msh_format_bytes(bytes: &[u8]) -> Result<MshFormatHeader, String> {
    let sec = find_binary_section_body(bytes, b"$MeshFormat")
        .ok_or_else(|| "无效的 Gmsh .msh 文件：缺少 $MeshFormat 段".to_owned())?;
    let mut cur = BinCursor::new(sec, true, 8);
    let first_line = cur
        .read_ascii_line()
        .map_err(|_| "无效的 Gmsh $MeshFormat 头行".to_owned())?;
    let mut parts = first_line.split_whitespace();
    let version = parts
        .next()
        .ok_or_else(|| "Gmsh $MeshFormat 缺少版本号".to_owned())?
        .to_owned();
    let file_type = parts
        .next()
        .ok_or_else(|| "Gmsh $MeshFormat 缺少 file_type 字段".to_owned())?;
    let data_size: usize = parts
        .next()
        .ok_or_else(|| "Gmsh $MeshFormat 缺少 data_size 字段".to_owned())?
        .parse()
        .map_err(|_| "Gmsh $MeshFormat 的 data_size 字段无效".to_owned())?;
    if !is_supported_msh_v2(&version) && !is_supported_msh_v4(&version) {
        return Err(format!("不支持的 Gmsh .msh 版本: {version}（仅支持 v2.x 与 v4.x）"));
    }
    let is_binary = file_type == "1";
    if file_type != "0" && file_type != "1" {
        return Err(format!("不支持的 Gmsh .msh file_type: {file_type}"));
    }
    let mut little_endian = true;
    if is_binary {
        let marker_slice = cur
            .read_bytes(4)
            .map_err(|_| "二进制 Gmsh $MeshFormat 缺少 4 字节字节序标记".to_owned())?;
        let marker: [u8; 4] = [
            marker_slice[0],
            marker_slice[1],
            marker_slice[2],
            marker_slice[3],
        ];
        if i32::from_le_bytes(marker) == 1 {
            little_endian = true;
        } else if i32::from_be_bytes(marker) == 1 {
            little_endian = false;
        } else {
            return Err("二进制 Gmsh $MeshFormat 字节序标记校验失败（期望值 1）".to_owned());
        }
        if is_supported_msh_v4(&version) {
            if data_size != 4 && data_size != 8 {
                return Err(format!(
                    "不支持的 Gmsh v4 二进制 size_t 字节宽度: {data_size}（仅支持 4 或 8）"
                ));
            }
        } else if data_size != 8 {
            return Err(format!(
                "不支持的 Gmsh v2 二进制浮点字节宽度: {data_size}（仅支持 8 字节 f64）"
            ));
        }
    }
    cur.expect_end_tag(b"$EndMeshFormat")?;
    Ok(MshFormatHeader {
        version,
        is_binary,
        data_size,
        little_endian,
    })
}

struct BinCursor<'a> {
    data: &'a [u8],
    pos: usize,
    le: bool,
    size_t_bytes: usize,
}

impl<'a> BinCursor<'a> {
    fn new(data: &'a [u8], le: bool, size_t_bytes: usize) -> Self {
        Self {
            data,
            pos: 0,
            le,
            size_t_bytes,
        }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "二进制 Gmsh .msh 偏移溢出".to_owned())?;
        if end > self.data.len() {
            return Err("二进制 Gmsh .msh 数据段被截断".to_owned());
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn skip(&mut self, n: usize) -> Result<(), String> {
        self.read_bytes(n)?;
        Ok(())
    }

    fn skip_items(&mut self, count: usize, item_bytes: usize) -> Result<(), String> {
        let total = count
            .checked_mul(item_bytes)
            .ok_or_else(|| "二进制 Gmsh .msh 计数乘法溢出".to_owned())?;
        self.skip(total)
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.read_bytes(4)?;
        let arr = [b[0], b[1], b[2], b[3]];
        Ok(if self.le {
            i32::from_le_bytes(arr)
        } else {
            i32::from_be_bytes(arr)
        })
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let b = self.read_bytes(8)?;
        let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
        Ok(if self.le {
            f64::from_le_bytes(arr)
        } else {
            f64::from_be_bytes(arr)
        })
    }

    fn read_size_t(&mut self) -> Result<usize, String> {
        match self.size_t_bytes {
            8 => {
                let b = self.read_bytes(8)?;
                let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
                let v = if self.le {
                    u64::from_le_bytes(arr)
                } else {
                    u64::from_be_bytes(arr)
                };
                usize::try_from(v).map_err(|_| "二进制 Gmsh size_t 值超出平台范围".to_owned())
            }
            4 => {
                let b = self.read_bytes(4)?;
                let arr = [b[0], b[1], b[2], b[3]];
                let v = if self.le {
                    u32::from_le_bytes(arr)
                } else {
                    u32::from_be_bytes(arr)
                };
                Ok(v as usize)
            }
            other => Err(format!("不支持的 size_t 宽度: {other}")),
        }
    }

    fn read_ascii_line(&mut self) -> Result<&'a str, String> {
        let start = self.pos;
        let rel_nl = self.data[start..]
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| "二进制 Gmsh .msh 缺少 ASCII 计数头行".to_owned())?;
        let line_bytes = &self.data[start..start + rel_nl];
        self.pos = start + rel_nl + 1;
        std::str::from_utf8(line_bytes)
            .map(|s| s.trim())
            .map_err(|_| "二进制 Gmsh .msh 计数头行包含无效 UTF-8".to_owned())
    }

    fn expect_end_tag(&mut self, end_tag: &[u8]) -> Result<(), String> {
        while self.pos < self.data.len()
            && matches!(self.data[self.pos], b'\r' | b'\n' | b' ' | b'\t')
        {
            self.pos += 1;
        }
        if !self.data[self.pos..].starts_with(end_tag) {
            return Err(format!(
                "Gmsh .msh 段末尾缺少预期闭合标签 {}",
                String::from_utf8_lossy(end_tag)
            ));
        }
        self.pos += end_tag.len();
        while self.pos < self.data.len() && matches!(self.data[self.pos], b' ' | b'\t') {
            self.pos += 1;
        }
        if self.pos < self.data.len() && !matches!(self.data[self.pos], b'\r' | b'\n') {
            return Err(format!(
                "Gmsh .msh 闭合标签 {} 后存在非法字符",
                String::from_utf8_lossy(end_tag)
            ));
        }
        Ok(())
    }
}

fn is_unsupported_3d_elem_type(elem_type: i32) -> bool {
    matches!(
        elem_type,
        5 | 6 | 7 | 12 | 13 | 14 | 17 | 18 | 19 | 29 | 30 | 31 | 92 | 93
    )
}

fn unsupported_3d_elem_err(elem_type: i32) -> String {
    format!(
        "Gmsh 二进制 .msh 包含不支持的 3D 体单元（类型 {elem_type}），当前网格导入仅支持一阶/二阶四面体（类型 4/11）"
    )
}

fn gmsh_elem_node_count(elem_type: i32) -> Result<usize, String> {
    match elem_type {
        1 => Ok(2),   // 2-node line
        2 => Ok(3),   // 3-node triangle
        3 => Ok(4),   // 4-node quad
        4 => Ok(4),   // 4-node tet
        5 => Ok(8),   // 8-node hex
        6 => Ok(6),   // 6-node prism
        7 => Ok(5),   // 5-node pyramid
        8 => Ok(3),   // 3-node line
        9 => Ok(6),   // 6-node triangle
        10 => Ok(9),  // 9-node quad
        11 => Ok(10), // 10-node tet
        12 => Ok(27), // 27-node hex
        13 => Ok(18), // 18-node prism
        14 => Ok(14), // 14-node pyramid
        15 => Ok(1),  // 1-node point
        16 => Ok(8),  // 8-node quad
        17 => Ok(20), // 20-node hex
        18 => Ok(15), // 15-node prism
        19 => Ok(13), // 13-node pyramid
        _ => Err(format!("二进制 Gmsh .msh 包含不支持的单元类型编号: {elem_type}")),
    }
}

fn parse_gmsh_msh_binary(
    bytes: &[u8],
    header: &MshFormatHeader,
    preset: MeshPreset,
    feature_angle_deg: f64,
) -> Result<MeshData, String> {
    let t0 = Instant::now();
    let phys_names = parse_physical_names_bytes(bytes);
    let (nodes, raw_tets, raw_tet_doms, surf_tri_tags, mut phys) =
        if is_supported_msh_v4(&header.version) {
            let entities = parse_msh4_binary_entities(bytes, header)?;
            let (nodes, id_to_idx) = parse_msh4_binary_nodes(bytes, header)?;
            let (tets, doms, surfs, p) =
                parse_msh4_binary_elements(bytes, header, &id_to_idx, &entities)?;
            (nodes, tets, doms, surfs, p)
        } else {
            let (nodes, id_to_idx) = parse_msh2_binary_nodes(bytes, header)?;
            let (tets, doms, surfs, p) = parse_msh2_binary_elements(bytes, header, &id_to_idx)?;
            (nodes, tets, doms, surfs, p)
        };
    phys.names = phys_names;
    if nodes.is_empty() {
        return Err("Gmsh 二进制 .msh 文件中未找到任何节点".to_owned());
    }
    if raw_tets.is_empty() {
        return Err("Gmsh 二进制 .msh 文件中未找到任何 3D 四面体单元（类型 4/11）".to_owned());
    }
    build_mesh_data(
        nodes,
        raw_tets,
        raw_tet_doms,
        &surf_tri_tags,
        &phys,
        preset,
        feature_angle_deg,
        t0,
    )
}

fn parse_msh2_binary_nodes(
    bytes: &[u8],
    header: &MshFormatHeader,
) -> Result<(Vec<[f64; 3]>, HashMap<usize, u32>), String> {
    let sec = find_binary_section_body(bytes, b"$Nodes")
        .ok_or_else(|| "Gmsh v2 二进制 .msh 缺少 $Nodes 段".to_owned())?;
    let mut cur = BinCursor::new(sec, header.little_endian, header.data_size);
    let count: usize = cur
        .read_ascii_line()?
        .parse()
        .map_err(|_| "Gmsh v2 二进制 $Nodes 节点数无效".to_owned())?;
    let max_fit = cur.remaining() / (4 + 3 * 8);
    if count > max_fit {
        return Err(format!(
            "Gmsh v2 二进制 $Nodes 声明节点数 ({count}) 超出数据段容量 ({max_fit})"
        ));
    }
    let cap = count.min(1_000_000);
    let mut nodes = Vec::with_capacity(cap);
    let mut map = HashMap::with_capacity(cap);
    for _ in 0..count {
        let id = cur.read_i32()?;
        if id < 0 {
            return Err(format!("Gmsh v2 二进制节点编号为负: {id}"));
        }
        let x = cur.read_f64()?;
        let y = cur.read_f64()?;
        let z = cur.read_f64()?;
        if !(x.is_finite() && y.is_finite() && z.is_finite()) {
            return Err(format!("Gmsh v2 二进制节点 {id} 包含非有限坐标 ({x}, {y}, {z})"));
        }
        if map.insert(id as usize, nodes.len() as u32).is_some() {
            return Err(format!("Gmsh v2 二进制 $Nodes 包含重复节点编号: {id}"));
        }
        nodes.push([x, y, z]);
    }
    cur.expect_end_tag(b"$EndNodes")?;
    Ok((nodes, map))
}

fn parse_msh2_binary_elements(
    bytes: &[u8],
    header: &MshFormatHeader,
    id_to_idx: &HashMap<usize, u32>,
) -> Result<(Vec<[u32; 4]>, Vec<u32>, HashMap<[u32; 3], u32>, ParsedPhysicalData), String> {
    let sec = find_binary_section_body(bytes, b"$Elements")
        .ok_or_else(|| "Gmsh v2 二进制 .msh 缺少 $Elements 段".to_owned())?;
    let mut cur = BinCursor::new(sec, header.little_endian, header.data_size);
    let total_elems: usize = cur
        .read_ascii_line()?
        .parse()
        .map_err(|_| "Gmsh v2 二进制 $Elements 单元数无效".to_owned())?;
    let mut tets = Vec::new();
    let mut tet_doms = Vec::new();
    let mut surf_tags: HashMap<[u32; 3], u32> = HashMap::new();
    let mut dom_remap: HashMap<(bool, usize), u32> = HashMap::new();
    let mut phys = ParsedPhysicalData::default();
    let mut read_elems = 0usize;
    while read_elems < total_elems {
        let elem_type = cur.read_i32()?;
        let num_follow = cur.read_i32()?;
        let num_tags = cur.read_i32()?;
        if num_follow < 0 || num_tags < 0 {
            return Err("Gmsh v2 二进制 $Elements 块头包含负数值".to_owned());
        }
        let n_follow = num_follow as usize;
        if n_follow > total_elems - read_elems {
            return Err("Gmsh v2 二进制 $Elements 块声明单元数超出总单元数".to_owned());
        }
        if n_follow > 0 && is_unsupported_3d_elem_type(elem_type) {
            return Err(unsupported_3d_elem_err(elem_type));
        }
        let n_nodes = gmsh_elem_node_count(elem_type)?;
        let n_tags = num_tags as usize;
        let ints_per_elem = 1usize
            .checked_add(n_tags)
            .and_then(|v| v.checked_add(n_nodes))
            .ok_or_else(|| "Gmsh v2 二进制单元长度溢出".to_owned())?;
        let bytes_per_elem = ints_per_elem
            .checked_mul(4)
            .ok_or_else(|| "Gmsh v2 二进制单元字节长度溢出".to_owned())?;
        if n_follow > cur.remaining() / bytes_per_elem.max(1) {
            return Err("Gmsh v2 二进制 $Elements 块声明单元数超出数据段容量".to_owned());
        }
        let mut node_buf = vec![0usize; n_nodes];
        for _ in 0..n_follow {
            let _elem_num = cur.read_i32()?;
            let mut raw_first_tag: i32 = 0;
            for t in 0..n_tags {
                let tv = cur.read_i32()?;
                if t == 0 {
                    raw_first_tag = tv;
                }
            }
            for slot in &mut node_buf {
                let nid = cur.read_i32()?;
                if nid < 0 {
                    return Err(format!("Gmsh v2 二进制单元节点编号为负: {nid}"));
                }
                *slot = nid as usize;
            }
            if elem_type == 4 || elem_type == 11 {
                if elem_type == 11 && node_buf.iter().any(|id| !id_to_idx.contains_key(id)) {
                    return Err("Gmsh v2 二进制二阶四面体单元（类型 11）引用了不存在的节点编号".to_owned());
                }
                if let Some(tet) = map_nodes_4(&node_buf[..4], id_to_idx) {
                    let has_phys = n_tags > 0 && raw_first_tag > 0;
                    let dom_key = if has_phys { (true, raw_first_tag as usize) } else { (false, 0) };
                    let next_id = dom_remap.len() as u32;
                    let dom = *dom_remap.entry(dom_key).or_insert(next_id);
                    if has_phys {
                        phys.dom_native_tags.insert(dom, raw_first_tag as i64);
                    }
                    tets.push(tet);
                    tet_doms.push(dom);
                }
            } else if elem_type == 2 || elem_type == 9 {
                if elem_type == 9 && node_buf.iter().any(|id| !id_to_idx.contains_key(id)) {
                    return Err("Gmsh v2 二进制二阶三角形单元（类型 9）引用了不存在的节点编号".to_owned());
                }
                if n_tags > 0 && raw_first_tag > 0 {
                    if let Some(tri) = map_nodes_3(&node_buf[..3], id_to_idx) {
                        surf_tags.insert(sorted_tri(tri), raw_first_tag as u32);
                    }
                }
            } else if elem_type == 1 || elem_type == 8 {
                if elem_type == 8 && node_buf.iter().any(|id| !id_to_idx.contains_key(id)) {
                    return Err("Gmsh v2 二进制二阶线段单元（类型 8）引用了不存在的节点编号".to_owned());
                }
                if n_tags > 0 && raw_first_tag > 0 {
                    if let Some(edge) = map_nodes_2(&node_buf[..2], id_to_idx) {
                        phys.curve_edge_tags
                            .insert(canon_edge(edge[0], edge[1]), raw_first_tag as i64);
                    }
                }
            }
            read_elems += 1;
        }
    }
    cur.expect_end_tag(b"$EndElements")?;
    Ok((tets, tet_doms, surf_tags, phys))
}

fn read_binary_entity_block(
    cur: &mut BinCursor<'_>,
    count: usize,
    has_bounding_tags: bool,
    out_map: &mut HashMap<usize, Vec<usize>>,
    dim_label: &str,
) -> Result<(), String> {
    for _ in 0..count {
        let etag = cur.read_i32()?;
        cur.skip(6 * 8)?;
        let n_phys = cur.read_size_t()?;
        if n_phys > MAX_PHYS_TAGS_PER_ENTITY {
            return Err(format!(
                "Gmsh v4 二进制 $Entities {dim_label}物理标签数量 ({n_phys}) 超出上限 ({MAX_PHYS_TAGS_PER_ENTITY})"
            ));
        }
        let phys_bytes = n_phys
            .checked_mul(4)
            .ok_or_else(|| format!("Gmsh v4 二进制 $Entities {dim_label}物理标签数量溢出"))?;
        if phys_bytes > cur.remaining() {
            return Err(format!("Gmsh v4 二进制 $Entities {dim_label}物理标签被截断"));
        }
        let mut ptags: Vec<usize> = Vec::with_capacity(n_phys);
        let mut seen: HashSet<usize> = HashSet::with_capacity(n_phys);
        for _ in 0..n_phys {
            let ptag = cur.read_i32()?;
            if ptag > 0 {
                let pt = ptag as usize;
                if seen.insert(pt) {
                    ptags.push(pt);
                }
            }
        }
        if etag > 0 && !ptags.is_empty() {
            out_map.insert(etag as usize, ptags);
        }
        if has_bounding_tags {
            let n_bnd = cur.read_size_t()?;
            cur.skip_items(n_bnd, 4)?;
        }
    }
    Ok(())
}

fn parse_msh4_binary_entities(
    bytes: &[u8],
    header: &MshFormatHeader,
) -> Result<Msh4EntityPhysicalMaps, String> {
    let mut maps = Msh4EntityPhysicalMaps::default();
    let Some(sec) = find_binary_section_body(bytes, b"$Entities") else {
        return Ok(maps);
    };
    let mut cur = BinCursor::new(sec, header.little_endian, header.data_size);
    let n_pts = cur.read_size_t()?;
    let n_curves = cur.read_size_t()?;
    let n_surfs = cur.read_size_t()?;
    let n_vols = cur.read_size_t()?;

    for _ in 0..n_pts {
        cur.skip(4 + 3 * 8)?;
        let n_phys = cur.read_size_t()?;
        cur.skip_items(n_phys, 4)?;
    }
    read_binary_entity_block(&mut cur, n_curves, true, &mut maps.curves, "曲线")?;
    read_binary_entity_block(&mut cur, n_surfs, true, &mut maps.surfaces, "曲面")?;
    read_binary_entity_block(&mut cur, n_vols, true, &mut maps.volumes, "体")?;
    cur.expect_end_tag(b"$EndEntities")?;
    Ok(maps)
}

fn parse_msh4_binary_nodes(
    bytes: &[u8],
    header: &MshFormatHeader,
) -> Result<(Vec<[f64; 3]>, HashMap<usize, u32>), String> {
    let sec = find_binary_section_body(bytes, b"$Nodes")
        .ok_or_else(|| "Gmsh v4 二进制 .msh 缺少 $Nodes 段".to_owned())?;
    let mut cur = BinCursor::new(sec, header.little_endian, header.data_size);
    let num_blocks = cur.read_size_t()?;
    let num_nodes = cur.read_size_t()?;
    let _min_tag = cur.read_size_t()?;
    let _max_tag = cur.read_size_t()?;
    let min_node_bytes = header.data_size + 3 * 8;
    let max_fit_total = cur.remaining() / min_node_bytes;
    if num_nodes > max_fit_total {
        return Err(format!(
            "Gmsh v4 二进制 $Nodes 声明节点数 ({num_nodes}) 超出数据段容量 ({max_fit_total})"
        ));
    }
    let cap = num_nodes.min(1_000_000);
    let mut nodes = Vec::with_capacity(cap);
    let mut map = HashMap::with_capacity(cap);
    for _ in 0..num_blocks {
        let entity_dim = cur.read_i32()?;
        let entity_tag = cur.read_i32()?;
        let parametric = cur.read_i32()?;
        if !(0..=3).contains(&entity_dim) {
            return Err(format!("Gmsh v4 二进制 $Nodes 实体维度非法: {entity_dim}"));
        }
        if entity_tag < 0 {
            return Err(format!("Gmsh v4 二进制 $Nodes 实体标签为负: {entity_tag}"));
        }
        let count = cur.read_size_t()?;
        let extra_param_f64 = if parametric != 0 && entity_dim > 0 {
            entity_dim as usize
        } else {
            0
        };
        let bytes_per_node = header.data_size + (3 + extra_param_f64) * 8;
        if count > cur.remaining() / bytes_per_node {
            return Err("Gmsh v4 二进制 $Nodes 块节点数超出数据段容量".to_owned());
        }
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            ids.push(cur.read_size_t()?);
        }
        for id in ids {
            let x = cur.read_f64()?;
            let y = cur.read_f64()?;
            let z = cur.read_f64()?;
            if !(x.is_finite() && y.is_finite() && z.is_finite()) {
                return Err(format!("Gmsh v4 二进制节点 {id} 包含非有限坐标 ({x}, {y}, {z})"));
            }
            if extra_param_f64 > 0 {
                cur.skip_items(extra_param_f64, 8)?;
            }
            if map.insert(id, nodes.len() as u32).is_some() {
                return Err(format!("Gmsh v4 二进制 $Nodes 包含重复节点编号: {id}"));
            }
            nodes.push([x, y, z]);
        }
    }
    cur.expect_end_tag(b"$EndNodes")?;
    Ok((nodes, map))
}

fn parse_msh4_binary_elements(
    bytes: &[u8],
    header: &MshFormatHeader,
    id_to_idx: &HashMap<usize, u32>,
    entities: &Msh4EntityPhysicalMaps,
) -> Result<(Vec<[u32; 4]>, Vec<u32>, HashMap<[u32; 3], u32>, ParsedPhysicalData), String> {
    let sec = find_binary_section_body(bytes, b"$Elements")
        .ok_or_else(|| "Gmsh v4 二进制 .msh 缺少 $Elements 段".to_owned())?;
    let mut cur = BinCursor::new(sec, header.little_endian, header.data_size);
    let num_blocks = cur.read_size_t()?;
    let _num_elems = cur.read_size_t()?;
    let _min_tag = cur.read_size_t()?;
    let _max_tag = cur.read_size_t()?;

    let mut tets = Vec::new();
    let mut unique_keys: Vec<(u8, Vec<usize>)> = Vec::new();
    let mut key_intern: HashMap<(u8, Vec<usize>), usize> = HashMap::new();
    let mut tet_key_indices: Vec<usize> = Vec::new();
    let mut surf_tags: HashMap<[u32; 3], u32> = HashMap::new();
    let mut phys = ParsedPhysicalData::default();

    for _ in 0..num_blocks {
        let entity_dim = cur.read_i32()?;
        let entity_tag = cur.read_i32()?;
        let elem_type = cur.read_i32()?;
        let count = cur.read_size_t()?;
        if !(0..=3).contains(&entity_dim) {
            return Err(format!("Gmsh v4 二进制 $Elements 实体维度非法: {entity_dim}"));
        }
        if entity_tag < 0 {
            return Err(format!("Gmsh v4 二进制 $Elements 实体标签为负: {entity_tag}"));
        }
        if count > 0 && (is_unsupported_3d_elem_type(elem_type) || (entity_dim == 3 && elem_type != 4 && elem_type != 11)) {
            return Err(unsupported_3d_elem_err(elem_type));
        }
        let n_nodes = gmsh_elem_node_count(elem_type)?;
        let bytes_per_elem = (1 + n_nodes)
            .checked_mul(header.data_size)
            .ok_or_else(|| "Gmsh v4 二进制单元字节长度溢出".to_owned())?;
        if count > cur.remaining() / bytes_per_elem.max(1) {
            return Err("Gmsh v4 二进制 $Elements 块单元数超出数据段容量".to_owned());
        }
        let mut node_buf = vec![0usize; n_nodes];
        let etag = entity_tag as usize;
        let mut group_key_idx: Option<usize> = None;
        let (surf_tag, surf_is_phys, surf_extras): (usize, bool, Vec<i64>) =
            match entities.surfaces.get(&etag) {
                Some(ptags) if !ptags.is_empty() => (
                    ptags[0],
                    true,
                    ptags[1..].iter().filter_map(|&t| i64::try_from(t).ok()).collect(),
                ),
                _ => (etag.max(1), false, Vec::new()),
            };
        let curve_phys_tags = entities.curves.get(&etag);
        for _ in 0..count {
            let _elem_tag = cur.read_size_t()?;
            for slot in &mut node_buf {
                *slot = cur.read_size_t()?;
            }
            if elem_type == 4 || elem_type == 11 {
                if elem_type == 11 && node_buf.iter().any(|id| !id_to_idx.contains_key(id)) {
                    return Err("Gmsh v4 二进制二阶四面体单元（类型 11）引用了不存在的节点编号".to_owned());
                }
                if let Some(tet) = map_nodes_4(&node_buf[..4], id_to_idx) {
                    let kidx = *group_key_idx.get_or_insert_with(|| {
                        let group_key: (u8, Vec<usize>) = match entities.volumes.get(&etag) {
                            Some(ptags) if !ptags.is_empty() => (0u8, ptags.clone()),
                            _ => (1u8, vec![etag]),
                        };
                        *key_intern.entry(group_key.clone()).or_insert_with(|| {
                            let idx = unique_keys.len();
                            unique_keys.push(group_key);
                            idx
                        })
                    });
                    tets.push(tet);
                    tet_key_indices.push(kidx);
                }
            } else if elem_type == 2 || elem_type == 9 {
                if elem_type == 9 && node_buf.iter().any(|id| !id_to_idx.contains_key(id)) {
                    return Err("Gmsh v4 二进制二阶三角形单元（类型 9）引用了不存在的节点编号".to_owned());
                }
                if etag > 0 {
                    if let (Some(tri), Ok(st_u32)) = (map_nodes_3(&node_buf[..3], id_to_idx), u32::try_from(surf_tag)) {
                        let key = sorted_tri(tri);
                        surf_tags.insert(key, st_u32);
                        if surf_is_phys {
                            phys.surf_untagged_elem.remove(&key);
                            if !surf_extras.is_empty() {
                                phys.surf_extra_tags.insert(key, surf_extras.clone());
                            }
                        } else {
                            phys.surf_untagged_elem.insert(key);
                        }
                    }
                }
            } else if elem_type == 1 || elem_type == 8 {
                if elem_type == 8 && node_buf.iter().any(|id| !id_to_idx.contains_key(id)) {
                    return Err("Gmsh v4 二进制二阶线段单元（类型 8）引用了不存在的节点编号".to_owned());
                }
                if let Some(ctags) = curve_phys_tags.filter(|v| !v.is_empty()) {
                    if let (Some(edge), Ok(ctag_i64)) = (map_nodes_2(&node_buf[..2], id_to_idx), i64::try_from(ctags[0])) {
                        let ckey = canon_edge(edge[0], edge[1]);
                        phys.curve_edge_tags.insert(ckey, ctag_i64);
                        if ctags.len() > 1 {
                            let extras: Vec<i64> = ctags[1..]
                                .iter()
                                .filter_map(|&t| i64::try_from(t).ok())
                                .collect();
                            if !extras.is_empty() {
                                phys.curve_extra_tags.insert(ckey, extras);
                            }
                        }
                    }
                }
            }
        }
    }
    cur.expect_end_tag(b"$EndElements")?;
    let tet_doms = finalize_msh4_tet_domains(&unique_keys, &tet_key_indices, !entities.volumes.is_empty(), &mut phys);
    Ok((tets, tet_doms, surf_tags, phys))
}


fn finalize_msh4_tet_domains(
    unique_keys: &[(u8, Vec<usize>)],
    tet_key_indices: &[usize],
    has_phys_volumes: bool,
    phys: &mut ParsedPhysicalData,
) -> Vec<u32> {
    let mut key_to_dom: Vec<Option<u32>> = vec![None; unique_keys.len()];
    let mut next_dom = 0u32;
    if has_phys_volumes {
        let mut phys_indices: Vec<usize> = unique_keys
            .iter()
            .enumerate()
            .filter_map(|(i, (ns, _))| (*ns == 0).then_some(i))
            .collect();
        phys_indices.sort_by(|&a, &b| unique_keys[a].cmp(&unique_keys[b]));
        for ki in phys_indices {
            let k = &unique_keys[ki];
            let dom_id = next_dom;
            next_dom += 1;
            if let Some(&primary) = k.1.first() {
                if let Ok(tag_i64) = i64::try_from(primary) {
                    phys.dom_native_tags.insert(dom_id, tag_i64);
                }
            }
            if k.1.len() > 1 {
                let extras: Vec<i64> = k.1[1..]
                    .iter()
                    .filter_map(|&t| i64::try_from(t).ok())
                    .collect();
                if !extras.is_empty() {
                    phys.dom_extra_tags.insert(dom_id, extras);
                }
            }
            key_to_dom[ki] = Some(dom_id);
        }
    }
    let mut tet_doms = Vec::with_capacity(tet_key_indices.len());
    for &ki in tet_key_indices {
        let dom = match key_to_dom[ki] {
            Some(d) => d,
            None => {
                let d = next_dom;
                next_dom += 1;
                key_to_dom[ki] = Some(d);
                d
            }
        };
        tet_doms.push(dom);
    }
    tet_doms
}

fn find_section<'a>(text: &'a str, start_tag: &str, end_tag: &str) -> Option<Vec<&'a str>> {
    let mut in_sec = false;
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t == start_tag {
            in_sec = true;
            continue;
        }
        if in_sec {
            if t == end_tag {
                return Some(out);
            }
            if !t.is_empty() {
                out.push(t);
            }
        }
    }
    None
}

fn parse_msh2_nodes(text: &str) -> Result<(Vec<[f64; 3]>, HashMap<usize, u32>), String> {
    let lines = find_section(text, "$Nodes", "$EndNodes")
        .ok_or_else(|| "Gmsh v2 .msh 缺少 $Nodes 段".to_owned())?;
    if lines.is_empty() {
        return Err("Gmsh $Nodes 段为空".to_owned());
    }
    let mut nodes = Vec::new();
    let mut map = HashMap::new();
    for line in &lines[1..] {
        let mut it = line.split_whitespace();
        let (Some(id_s), Some(xs), Some(ys), Some(zs)) = (it.next(), it.next(), it.next(), it.next()) else {
            continue;
        };
        let id: usize = id_s.parse().map_err(|_| format!("无效节点编号: {id_s}"))?;
        let x: f64 = xs.parse().map_err(|_| format!("无效 X 坐标: {xs}"))?;
        let y: f64 = ys.parse().map_err(|_| format!("无效 Y 坐标: {ys}"))?;
        let z: f64 = zs.parse().map_err(|_| format!("无效 Z 坐标: {zs}"))?;
        map.insert(id, nodes.len() as u32);
        nodes.push([x, y, z]);
    }
    Ok((nodes, map))
}

fn parse_msh4_nodes(text: &str) -> Result<(Vec<[f64; 3]>, HashMap<usize, u32>), String> {
    let lines = find_section(text, "$Nodes", "$EndNodes")
        .ok_or_else(|| "Gmsh v4 .msh 缺少 $Nodes 段".to_owned())?;
    if lines.is_empty() {
        return Err("Gmsh $Nodes 段为空".to_owned());
    }
    let header: Vec<usize> = lines[0]
        .split_whitespace()
        .filter_map(|s| s.parse().ok())
        .collect();
    if header.len() < 2 {
        return Err("Gmsh v4 $Nodes 头格式错误".to_owned());
    }
    let num_blocks = header[0];
    let mut nodes = Vec::with_capacity(header[1]);
    let mut map = HashMap::with_capacity(header[1]);
    let mut cursor = 1usize;

    for _ in 0..num_blocks {
        if cursor >= lines.len() {
            break;
        }
        let bh: Vec<usize> = lines[cursor]
            .split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect();
        cursor += 1;
        if bh.len() < 4 {
            return Err("Gmsh v4 节点块头格式错误".to_owned());
        }
        let count = bh[3];
        if cursor + 2 * count > lines.len() {
            return Err("Gmsh v4 节点块数据被截断".to_owned());
        }
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            let id: usize = lines[cursor]
                .parse()
                .map_err(|_| format!("无效节点 ID: {}", lines[cursor]))?;
            ids.push(id);
            cursor += 1;
        }
        for id in ids {
            let coords: Vec<f64> = lines[cursor]
                .split_whitespace()
                .filter_map(|s| s.parse().ok())
                .collect();
            cursor += 1;
            if coords.len() < 3 {
                return Err("Gmsh v4 节点坐标不足 3 维".to_owned());
            }
            map.insert(id, nodes.len() as u32);
            nodes.push([coords[0], coords[1], coords[2]]);
        }
    }
    Ok((nodes, map))
}

fn parse_msh2_elements(
    text: &str,
    id_to_idx: &HashMap<usize, u32>,
) -> Result<(Vec<[u32; 4]>, Vec<u32>, HashMap<[u32; 3], u32>, ParsedPhysicalData), String> {
    let lines = find_section(text, "$Elements", "$EndElements")
        .ok_or_else(|| "Gmsh v2 .msh 缺少 $Elements 段".to_owned())?;
    if lines.is_empty() {
        return Err("Gmsh $Elements 段为空".to_owned());
    }
    let mut tets = Vec::new();
    let mut tet_doms = Vec::new();
    let mut surf_tags: HashMap<[u32; 3], u32> = HashMap::new();
    let mut dom_remap: HashMap<(bool, usize), u32> = HashMap::new();
    let mut phys = ParsedPhysicalData::default();

    for line in &lines[1..] {
        let nums: Vec<usize> = line
            .split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect();
        if nums.len() < 4 {
            continue;
        }
        let elem_type = nums[1];
        if let Ok(et_i32) = i32::try_from(elem_type) {
            if is_unsupported_3d_elem_type(et_i32) {
                return Err(format!(
                    "Gmsh v2 .msh 包含不支持的 3D 体单元（类型 {et_i32}），当前网格导入仅支持一阶/二阶四面体（类型 4/11）"
                ));
            }
        }
        let n_tags = nums[2];
        let tag_start = 3usize;
        let node_start = tag_start
            .checked_add(n_tags)
            .ok_or_else(|| format!("Gmsh v2 单元标签数溢出: {n_tags}"))?;
        let has_phys = n_tags > 0 && nums.get(tag_start).copied().unwrap_or(0) > 0;
        let phys_tag = if has_phys { nums[tag_start] } else { 0 };
        let dom_key = (has_phys, phys_tag);
        if elem_type == 4 {
            let end4 = node_start
                .checked_add(4)
                .ok_or_else(|| "Gmsh v2 四面体单元节点索引溢出".to_owned())?;
            if nums.len() >= end4 {
                let Some(tet) = map_nodes_4(&nums[node_start..end4], id_to_idx) else {
                    continue;
                };
                let next_id = dom_remap.len() as u32;
                let dom = *dom_remap.entry(dom_key).or_insert(next_id);
                if has_phys {
                    phys.dom_native_tags.insert(dom, phys_tag as i64);
                }
                tets.push(tet);
                tet_doms.push(dom);
            }
        } else if elem_type == 11 {
            let end10 = node_start
                .checked_add(10)
                .ok_or_else(|| "Gmsh v2 二阶四面体单元节点索引溢出".to_owned())?;
            if nums.len() < end10 {
                return Err("Gmsh v2 二阶四面体单元（类型 11）节点数不足 10 个".to_owned());
            }
            if nums[node_start..end10]
                .iter()
                .any(|id| !id_to_idx.contains_key(id))
            {
                return Err("Gmsh v2 二阶四面体单元（类型 11）引用了不存在的节点编号".to_owned());
            }
            let end4 = node_start + 4;
            let Some(tet) = map_nodes_4(&nums[node_start..end4], id_to_idx) else {
                continue;
            };
            let next_id = dom_remap.len() as u32;
            let dom = *dom_remap.entry(dom_key).or_insert(next_id);
            if has_phys {
                phys.dom_native_tags.insert(dom, phys_tag as i64);
            }
            tets.push(tet);
            tet_doms.push(dom);
        } else if elem_type == 2 {
            let end3 = node_start
                .checked_add(3)
                .ok_or_else(|| "Gmsh v2 三角形单元节点索引溢出".to_owned())?;
            if nums.len() >= end3 && has_phys {
                if let Some(tri) = map_nodes_3(&nums[node_start..end3], id_to_idx) {
                    surf_tags.insert(sorted_tri(tri), nums[tag_start] as u32);
                }
            }
        } else if elem_type == 9 {
            let end6 = node_start
                .checked_add(6)
                .ok_or_else(|| "Gmsh v2 二阶三角形单元节点索引溢出".to_owned())?;
            if nums.len() < end6 {
                return Err("Gmsh v2 二阶三角形单元（类型 9）节点数不足 6 个".to_owned());
            }
            if nums[node_start..end6]
                .iter()
                .any(|id| !id_to_idx.contains_key(id))
            {
                return Err("Gmsh v2 二阶三角形单元（类型 9）引用了不存在的节点编号".to_owned());
            }
            if has_phys {
                if let Some(tri) = map_nodes_3(&nums[node_start..node_start + 3], id_to_idx) {
                    surf_tags.insert(sorted_tri(tri), nums[tag_start] as u32);
                }
            }
        } else if elem_type == 1 {
            let end2 = node_start
                .checked_add(2)
                .ok_or_else(|| "Gmsh v2 线段单元节点索引溢出".to_owned())?;
            if nums.len() >= end2 && has_phys {
                if let Some(edge) = map_nodes_2(&nums[node_start..end2], id_to_idx) {
                    phys.curve_edge_tags
                        .insert(canon_edge(edge[0], edge[1]), nums[tag_start] as i64);
                }
            }
        } else if elem_type == 8 {
            let end3 = node_start
                .checked_add(3)
                .ok_or_else(|| "Gmsh v2 二阶线段单元节点索引溢出".to_owned())?;
            if nums.len() < end3 {
                return Err("Gmsh v2 二阶线段单元（类型 8）节点数不足 3 个".to_owned());
            }
            if nums[node_start..end3]
                .iter()
                .any(|id| !id_to_idx.contains_key(id))
            {
                return Err("Gmsh v2 二阶线段单元（类型 8）引用了不存在的节点编号".to_owned());
            }
            if has_phys {
                if let Some(edge) = map_nodes_2(&nums[node_start..node_start + 2], id_to_idx) {
                    phys.curve_edge_tags
                        .insert(canon_edge(edge[0], edge[1]), nums[tag_start] as i64);
                }
            }
        }
    }
    Ok((tets, tet_doms, surf_tags, phys))
}

fn parse_ascii_entity_block(lines: &[&str], out_map: &mut HashMap<usize, Vec<usize>>) {
    for line in lines {
        let toks: Vec<&str> = line.split_whitespace().collect();
        // entityTag minX minY minZ maxX maxY maxZ numPhysicalTags physicalTag1 ...
        if toks.len() < 8 {
            continue;
        }
        let Ok(etag) = toks[0].parse::<usize>() else {
            continue;
        };
        let Ok(num_phys) = toks[7].parse::<usize>() else {
            continue;
        };
        if etag > 0 && num_phys > 0 {
            let capped = num_phys.min(MAX_PHYS_TAGS_PER_ENTITY);
            let end = 8usize.saturating_add(capped).min(toks.len());
            let mut ptags: Vec<usize> = Vec::with_capacity(end.saturating_sub(8));
            let mut seen: HashSet<usize> = HashSet::with_capacity(end.saturating_sub(8));
            for tok in &toks[8..end] {
                if let Ok(phys_tag) = tok.parse::<usize>() {
                    if phys_tag > 0 && seen.insert(phys_tag) {
                        ptags.push(phys_tag);
                    }
                }
            }
            if !ptags.is_empty() {
                out_map.insert(etag, ptags);
            }
        }
    }
}

/// Parse Gmsh v4 `$Entities` records to map elementary curve/surface/volume tags to their first physical tag.
fn parse_msh4_entity_physical_tags(text: &str) -> Msh4EntityPhysicalMaps {
    let mut maps = Msh4EntityPhysicalMaps::default();
    let Some(lines) = find_section(text, "$Entities", "$EndEntities") else {
        return maps;
    };
    if lines.is_empty() {
        return maps;
    }
    let counts: Vec<usize> = lines[0]
        .split_whitespace()
        .filter_map(|s| s.parse().ok())
        .collect();
    if counts.len() < 4 {
        return maps;
    }
    let mut off = 1usize.saturating_add(counts[0]);
    let curves_end = off.saturating_add(counts[1]).min(lines.len());
    parse_ascii_entity_block(&lines[off.min(lines.len())..curves_end], &mut maps.curves);
    off = curves_end;
    let surfs_end = off.saturating_add(counts[2]).min(lines.len());
    parse_ascii_entity_block(&lines[off.min(lines.len())..surfs_end], &mut maps.surfaces);
    off = surfs_end;
    let vols_end = off.saturating_add(counts[3]).min(lines.len());
    parse_ascii_entity_block(&lines[off.min(lines.len())..vols_end], &mut maps.volumes);
    maps
}

fn parse_msh4_elements(
    text: &str,
    id_to_idx: &HashMap<usize, u32>,
) -> Result<(Vec<[u32; 4]>, Vec<u32>, HashMap<[u32; 3], u32>, ParsedPhysicalData), String> {
    let lines = find_section(text, "$Elements", "$EndElements")
        .ok_or_else(|| "Gmsh v4 .msh 缺少 $Elements 段".to_owned())?;
    if lines.is_empty() {
        return Err("Gmsh $Elements 段为空".to_owned());
    }
    let header: Vec<usize> = lines[0]
        .split_whitespace()
        .filter_map(|s| s.parse().ok())
        .collect();
    if header.is_empty() {
        return Err("Gmsh v4 $Elements 头格式错误".to_owned());
    }
    let num_blocks = header[0];
    let entities = parse_msh4_entity_physical_tags(text);
    let mut tets = Vec::new();
    let mut unique_keys: Vec<(u8, Vec<usize>)> = Vec::new();
    let mut key_intern: HashMap<(u8, Vec<usize>), usize> = HashMap::new();
    let mut tet_key_indices: Vec<usize> = Vec::new();
    let mut surf_tags: HashMap<[u32; 3], u32> = HashMap::new();
    let mut phys = ParsedPhysicalData::default();
    let mut cursor = 1usize;

    for _ in 0..num_blocks {
        if cursor >= lines.len() {
            break;
        }
        let bh: Vec<usize> = lines[cursor]
            .split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect();
        cursor += 1;
        if bh.len() < 4 {
            return Err("Gmsh v4 单元块头格式错误".to_owned());
        }
        let entity_dim = bh[0];
        let entity_tag = bh[1];
        let elem_type = bh[2];
        let count = bh[3];
        if count > 0 {
            let unsupported_3d = i32::try_from(elem_type)
                .map(is_unsupported_3d_elem_type)
                .unwrap_or(false)
                || (entity_dim == 3 && elem_type != 4 && elem_type != 11);
            if unsupported_3d {
                return Err(format!(
                    "Gmsh v4 .msh 包含不支持的 3D 体单元（类型 {elem_type}），当前网格导入仅支持一阶/二阶四面体（类型 4/11）"
                ));
            }
        }
        if cursor.saturating_add(count) > lines.len() {
            return Err("Gmsh v4 单元块数据被截断".to_owned());
        }
        let mut group_key_idx: Option<usize> = None;
        let (surf_tag, surf_is_phys, surf_extras): (usize, bool, Vec<i64>) =
            match entities.surfaces.get(&entity_tag) {
                Some(ptags) if !ptags.is_empty() => (
                    ptags[0],
                    true,
                    ptags[1..].iter().filter_map(|&t| i64::try_from(t).ok()).collect(),
                ),
                _ => (entity_tag.max(1), false, Vec::new()),
            };
        let curve_phys_tags = entities.curves.get(&entity_tag);
        for _ in 0..count {
            let nums: Vec<usize> = lines[cursor]
                .split_whitespace()
                .filter_map(|s| s.parse().ok())
                .collect();
            cursor += 1;
            if elem_type == 4 && nums.len() >= 5 {
                if let Some(tet) = map_nodes_4(&nums[1..5], id_to_idx) {
                    let kidx = *group_key_idx.get_or_insert_with(|| {
                        let group_key: (u8, Vec<usize>) = match entities.volumes.get(&entity_tag) {
                            Some(ptags) if !ptags.is_empty() => (0u8, ptags.clone()),
                            _ => (1u8, vec![entity_tag]),
                        };
                        *key_intern.entry(group_key.clone()).or_insert_with(|| {
                            let idx = unique_keys.len();
                            unique_keys.push(group_key);
                            idx
                        })
                    });
                    tets.push(tet);
                    tet_key_indices.push(kidx);
                }
            } else if elem_type == 11 {
                if nums.len() < 11 {
                    return Err("Gmsh v4 二阶四面体单元（类型 11）节点数不足 10 个".to_owned());
                }
                if nums[1..11].iter().any(|id| !id_to_idx.contains_key(id)) {
                    return Err("Gmsh v4 二阶四面体单元（类型 11）引用了不存在的节点编号".to_owned());
                }
                if let Some(tet) = map_nodes_4(&nums[1..5], id_to_idx) {
                    let kidx = *group_key_idx.get_or_insert_with(|| {
                        let group_key: (u8, Vec<usize>) = match entities.volumes.get(&entity_tag) {
                            Some(ptags) if !ptags.is_empty() => (0u8, ptags.clone()),
                            _ => (1u8, vec![entity_tag]),
                        };
                        *key_intern.entry(group_key.clone()).or_insert_with(|| {
                            let idx = unique_keys.len();
                            unique_keys.push(group_key);
                            idx
                        })
                    });
                    tets.push(tet);
                    tet_key_indices.push(kidx);
                }
            } else if elem_type == 2 && nums.len() >= 4 {
                if let (Some(tri), Ok(st_u32)) = (map_nodes_3(&nums[1..4], id_to_idx), u32::try_from(surf_tag)) {
                    let key = sorted_tri(tri);
                    surf_tags.insert(key, st_u32);
                    if surf_is_phys {
                        phys.surf_untagged_elem.remove(&key);
                        if !surf_extras.is_empty() {
                            phys.surf_extra_tags.insert(key, surf_extras.clone());
                        }
                    } else {
                        phys.surf_untagged_elem.insert(key);
                    }
                }
            } else if elem_type == 9 {
                if nums.len() < 7 {
                    return Err("Gmsh v4 二阶三角形单元（类型 9）节点数不足 6 个".to_owned());
                }
                if nums[1..7].iter().any(|id| !id_to_idx.contains_key(id)) {
                    return Err("Gmsh v4 二阶三角形单元（类型 9）引用了不存在的节点编号".to_owned());
                }
                if let (Some(tri), Ok(st_u32)) = (map_nodes_3(&nums[1..4], id_to_idx), u32::try_from(surf_tag)) {
                    let key = sorted_tri(tri);
                    surf_tags.insert(key, st_u32);
                    if surf_is_phys {
                        phys.surf_untagged_elem.remove(&key);
                        if !surf_extras.is_empty() {
                            phys.surf_extra_tags.insert(key, surf_extras.clone());
                        }
                    } else {
                        phys.surf_untagged_elem.insert(key);
                    }
                }
            } else if elem_type == 1 && nums.len() >= 3 {
                if let Some(ctags) = curve_phys_tags.filter(|v| !v.is_empty()) {
                    if let (Some(edge), Ok(ctag_i64)) = (map_nodes_2(&nums[1..3], id_to_idx), i64::try_from(ctags[0])) {
                        let ckey = canon_edge(edge[0], edge[1]);
                        phys.curve_edge_tags.insert(ckey, ctag_i64);
                        if ctags.len() > 1 {
                            let extras: Vec<i64> = ctags[1..]
                                .iter()
                                .filter_map(|&t| i64::try_from(t).ok())
                                .collect();
                            if !extras.is_empty() {
                                phys.curve_extra_tags.insert(ckey, extras);
                            }
                        }
                    }
                }
            } else if elem_type == 8 {
                if nums.len() < 4 {
                    return Err("Gmsh v4 二阶线段单元（类型 8）节点数不足 3 个".to_owned());
                }
                if nums[1..4].iter().any(|id| !id_to_idx.contains_key(id)) {
                    return Err("Gmsh v4 二阶线段单元（类型 8）引用了不存在的节点编号".to_owned());
                }
                if let Some(ctags) = curve_phys_tags.filter(|v| !v.is_empty()) {
                    if let (Some(edge), Ok(ctag_i64)) = (map_nodes_2(&nums[1..3], id_to_idx), i64::try_from(ctags[0])) {
                        let ckey = canon_edge(edge[0], edge[1]);
                        phys.curve_edge_tags.insert(ckey, ctag_i64);
                        if ctags.len() > 1 {
                            let extras: Vec<i64> = ctags[1..]
                                .iter()
                                .filter_map(|&t| i64::try_from(t).ok())
                                .collect();
                            if !extras.is_empty() {
                                phys.curve_extra_tags.insert(ckey, extras);
                            }
                        }
                    }
                }
            }
        }
    }
    let tet_doms = finalize_msh4_tet_domains(&unique_keys, &tet_key_indices, !entities.volumes.is_empty(), &mut phys);
    Ok((tets, tet_doms, surf_tags, phys))
}

// ---------------------------------------------------------------------------
// STL parsers & closed-surface interior voxelization
// ---------------------------------------------------------------------------

fn is_binary_stl(bytes: &[u8]) -> bool {
    if bytes.len() < 84 {
        return false;
    }
    let n_tris = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    84usize.saturating_add(n_tris.saturating_mul(50)) == bytes.len()
}

fn parse_binary_stl(bytes: &[u8]) -> Result<Vec<[[f64; 3]; 3]>, String> {
    let n_tris = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    let mut tris = Vec::with_capacity(n_tris);
    for i in 0..n_tris {
        let base = 84 + i * 50 + 12; // skip 12-byte normal
        let mut tri = [[0.0; 3]; 3];
        for v in 0..3 {
            let off = base + v * 12;
            let x = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as f64;
            let y = f32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]) as f64;
            let z = f32::from_le_bytes([bytes[off + 8], bytes[off + 9], bytes[off + 10], bytes[off + 11]]) as f64;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("Binary STL 包含非有限顶点坐标".to_owned());
            }
            tri[v] = [x, y, z];
        }
        tris.push(tri);
    }
    Ok(tris)
}

fn parse_ascii_stl(text: &str) -> Result<Vec<[[f64; 3]; 3]>, String> {
    let mut tris = Vec::new();
    let mut cur = Vec::with_capacity(3);
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("vertex") {
            let nums: Vec<f64> = rest
                .split_whitespace()
                .filter_map(|s| s.parse::<f64>().ok())
                .collect();
            if nums.len() >= 3 && nums[0].is_finite() && nums[1].is_finite() && nums[2].is_finite() {
                cur.push([nums[0], nums[1], nums[2]]);
                if cur.len() == 3 {
                    tris.push([cur[0], cur[1], cur[2]]);
                    cur.clear();
                }
            }
        }
    }
    if tris.is_empty() {
        return Err("ASCII STL 中未解析到任何有效三角形".to_owned());
    }
    Ok(tris)
}

fn stl_triangles_and_bounds(raw: &[[[f64; 3]; 3]]) -> (Vec<[[f32; 3]; 3]>, Bounds) {
    let mut bmin = DVec3::splat(f64::INFINITY);
    let mut bmax = DVec3::splat(f64::NEG_INFINITY);
    let mut out = Vec::with_capacity(raw.len());
    for tri in raw {
        let mut t32 = [[0.0f32; 3]; 3];
        for (k, p) in tri.iter().enumerate() {
            let v = DVec3::new(p[0], p[1], p[2]);
            bmin = bmin.min(v);
            bmax = bmax.max(v);
            t32[k] = [p[0] as f32, p[1] as f32, p[2] as f32];
        }
        out.push(t32);
    }
    (out, Bounds { min: bmin, max: bmax })
}

fn voxelize_closed_surface(
    surf_tris: &[[[f32; 3]; 3]],
    bbox: Bounds,
    dims: [usize; 3],
) -> Result<(Vec<[f64; 3]>, Vec<[u32; 4]>), String> {
    let [nx, ny, nz] = dims;
    let dx = (bbox.max.x - bbox.min.x) / nx as f64;
    let dy = (bbox.max.y - bbox.min.y) / ny as f64;
    let dz = (bbox.max.z - bbox.min.z) / nz as f64;

    // Precompute triangle YZ bounds for fast O(ny*nz*T_local + nx*ny*nz) scanline ray-casting.
    struct TriYZ {
        v0: DVec3,
        e1: DVec3,
        e2: DVec3,
        ymin: f64,
        ymax: f64,
        zmin: f64,
        zmax: f64,
    }
    let tri_yz: Vec<TriYZ> = surf_tris
        .iter()
        .map(|t| {
            let v0 = DVec3::new(t[0][0] as f64, t[0][1] as f64, t[0][2] as f64);
            let v1 = DVec3::new(t[1][0] as f64, t[1][1] as f64, t[1][2] as f64);
            let v2 = DVec3::new(t[2][0] as f64, t[2][1] as f64, t[2][2] as f64);
            TriYZ {
                v0,
                e1: v1 - v0,
                e2: v2 - v0,
                ymin: v0.y.min(v1.y).min(v2.y),
                ymax: v0.y.max(v1.y).max(v2.y),
                zmin: v0.z.min(v1.z).min(v2.z),
                zmax: v0.z.max(v1.z).max(v2.z),
            }
        })
        .collect();

    // Bin each triangle into only the (iy, iz) scanline cells overlapping its YZ bounding box.
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); ny * nz];
    for (ti, tr) in tri_yz.iter().enumerate() {
        let iy0 = (((tr.ymin - bbox.min.y) / dy).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let iy1 = (((tr.ymax - bbox.min.y) / dy).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let iz0 = (((tr.zmin - bbox.min.z) / dz).floor() as isize).clamp(0, (nz - 1) as isize) as usize;
        let iz1 = (((tr.zmax - bbox.min.z) / dz).floor() as isize).clamp(0, (nz - 1) as isize) as usize;
        for iz in iz0..=iz1 {
            for iy in iy0..=iy1 {
                bins[iy + ny * iz].push(ti);
            }
        }
    }

    let mut active_voxels = Vec::new();
    let mut hits: Vec<f64> = Vec::new();
    for iz in 0..nz {
        // Tiny irrational jitter avoids ray grazing coplanar mesh edges/vertices.
        let zc = bbox.min.z + (iz as f64 + 0.500_031) * dz;
        for iy in 0..ny {
            let yc = bbox.min.y + (iy as f64 + 0.500_017) * dy;
            hits.clear();
            for &ti in &bins[iy + ny * iz] {
                let tr = &tri_yz[ti];
                // Ray along +X: origin = (0, yc, zc), dir = (1, 0, 0).
                // h = dir x e2 = (0, -e2.z, e2.y); det = e1 . h
                let det = -tr.e1.y * tr.e2.z + tr.e1.z * tr.e2.y;
                if det.abs() < 1e-18 {
                    continue;
                }
                let inv_det = 1.0 / det;
                let s_y = yc - tr.v0.y;
                let s_z = zc - tr.v0.z;
                let u = (-s_y * tr.e2.z + s_z * tr.e2.y) * inv_det;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                // q = s x e1; v = dir . q * inv_det = (s_y * e1.z - s_z * e1.y) * inv_det
                let v = (s_y * tr.e1.z - s_z * tr.e1.y) * inv_det;
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let x_hit = tr.v0.x + u * tr.e1.x + v * tr.e2.x;
                hits.push(x_hit);
            }
            if hits.len() < 2 {
                continue;
            }
            hits.sort_by(|a, b| a.total_cmp(b));
            let mut inside = false;
            let mut hi = 0usize;
            for ix in 0..nx {
                let xc = bbox.min.x + (ix as f64 + 0.5) * dx;
                while hi < hits.len() && hits[hi] < xc {
                    inside = !inside;
                    hi += 1;
                }
                if inside {
                    active_voxels.push((ix, iy, iz));
                }
            }
        }
    }
    if active_voxels.is_empty() {
        return Err("STL 表面内部未检测到有效体素（请确认 STL 为封闭水密实体）".to_owned());
    }

    let mut node_lut: HashMap<(usize, usize, usize), u32> = HashMap::new();
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut tets: Vec<[u32; 4]> = Vec::with_capacity(active_voxels.len() * 6);

    // 6-tet Kuhn decomposition of a unit cube [0..1]^3 (all positive orientation).
    const KUHN: [[usize; 4]; 6] = [
        [0, 1, 3, 7],
        [0, 1, 7, 5],
        [0, 5, 7, 4],
        [0, 4, 7, 6],
        [0, 6, 7, 2],
        [0, 2, 7, 3],
    ];

    for (ix, iy, iz) in active_voxels {
        let mut corners = [0u32; 8];
        for c in 0..8 {
            let gx = ix + (c & 1);
            let gy = iy + ((c >> 1) & 1);
            let gz = iz + ((c >> 2) & 1);
            corners[c] = *node_lut.entry((gx, gy, gz)).or_insert_with(|| {
                let id = nodes.len() as u32;
                nodes.push([
                    bbox.min.x + gx as f64 * dx,
                    bbox.min.y + gy as f64 * dy,
                    bbox.min.z + gz as f64 * dz,
                ]);
                id
            });
        }
        for k in &KUHN {
            tets.push([corners[k[0]], corners[k[1]], corners[k[2]], corners[k[3]]]);
        }
    }
    Ok((nodes, tets))
}

// ---------------------------------------------------------------------------
// Shared MeshData assembly
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_mesh_data(
    raw_nodes: Vec<[f64; 3]>,
    mut tets: Vec<[u32; 4]>,
    tet_domain: Vec<u32>,
    surf_tri_tags: &HashMap<[u32; 3], u32>,
    phys: &ParsedPhysicalData,
    preset: MeshPreset,
    feature_angle_deg: f64,
    t0: Instant,
) -> Result<MeshData, String> {
    // Orient every tetrahedron positively and filter degenerate ones.
    let mut clean_tets = Vec::with_capacity(tets.len());
    let mut clean_doms = Vec::with_capacity(tet_domain.len());
    for (tet, dom) in tets.drain(..).zip(tet_domain) {
        let mut t = tet;
        let det = tet_det(&raw_nodes, t);
        if det.abs() < 1e-28 {
            continue;
        }
        if det < 0.0 {
            t.swap(2, 3);
        }
        clean_tets.push(t);
        clean_doms.push(dom);
    }
    if clean_tets.is_empty() {
        return Err("导入的四面体单元全部退化（体积为零）".to_owned());
    }

    // Prune orphan/unused nodes (e.g., from free surfaces left by Gmsh Mirror or dropped degenerate tets)
    // so downstream FEM stiffness/thermal matrices have no zero-diagonal rows.
    let mut used = vec![false; raw_nodes.len()];
    for t in &clean_tets {
        for &ni in t {
            used[ni as usize] = true;
        }
    }
    let (
        nodes,
        remapped_surf_tags_owned,
        remapped_curve_tags_owned,
        remapped_untagged_owned,
        remapped_surf_extra_owned,
        remapped_curve_extra_owned,
    ) = if used.iter().all(|&u| u) {
        (raw_nodes, None, None, None, None, None)
    } else {
            let mut old_to_new = vec![u32::MAX; raw_nodes.len()];
            let mut compacted = Vec::with_capacity(raw_nodes.len());
            for (old_i, (pt, is_used)) in raw_nodes.into_iter().zip(used).enumerate() {
                if is_used {
                    old_to_new[old_i] = compacted.len() as u32;
                    compacted.push(pt);
                }
            }
            for t in &mut clean_tets {
                for ni in t.iter_mut() {
                    *ni = old_to_new[*ni as usize];
                }
            }
            let mut remapped = HashMap::with_capacity(surf_tri_tags.len());
            for (&tri, &tag) in surf_tri_tags {
                let a = old_to_new.get(tri[0] as usize).copied().unwrap_or(u32::MAX);
                let b = old_to_new.get(tri[1] as usize).copied().unwrap_or(u32::MAX);
                let c = old_to_new.get(tri[2] as usize).copied().unwrap_or(u32::MAX);
                if a != u32::MAX && b != u32::MAX && c != u32::MAX {
                    remapped.insert(sorted_tri([a, b, c]), tag);
                }
            }
            let mut remapped_untagged = HashSet::with_capacity(phys.surf_untagged_elem.len());
            for &tri in &phys.surf_untagged_elem {
                let a = old_to_new.get(tri[0] as usize).copied().unwrap_or(u32::MAX);
                let b = old_to_new.get(tri[1] as usize).copied().unwrap_or(u32::MAX);
                let c = old_to_new.get(tri[2] as usize).copied().unwrap_or(u32::MAX);
                if a != u32::MAX && b != u32::MAX && c != u32::MAX {
                    remapped_untagged.insert(sorted_tri([a, b, c]));
                }
            }
            let mut remapped_curves = HashMap::with_capacity(phys.curve_edge_tags.len());
            for (&edge, &tag) in &phys.curve_edge_tags {
                let a = old_to_new.get(edge[0] as usize).copied().unwrap_or(u32::MAX);
                let b = old_to_new.get(edge[1] as usize).copied().unwrap_or(u32::MAX);
                if a != u32::MAX && b != u32::MAX && a != b {
                    remapped_curves.insert(canon_edge(a, b), tag);
                }
            }
            let mut remapped_surf_extra = HashMap::with_capacity(phys.surf_extra_tags.len());
            for (&tri, tags) in &phys.surf_extra_tags {
                let a = old_to_new.get(tri[0] as usize).copied().unwrap_or(u32::MAX);
                let b = old_to_new.get(tri[1] as usize).copied().unwrap_or(u32::MAX);
                let c = old_to_new.get(tri[2] as usize).copied().unwrap_or(u32::MAX);
                if a != u32::MAX && b != u32::MAX && c != u32::MAX {
                    remapped_surf_extra.insert(sorted_tri([a, b, c]), tags.clone());
                }
            }
            let mut remapped_curve_extra = HashMap::with_capacity(phys.curve_extra_tags.len());
            for (&edge, tags) in &phys.curve_extra_tags {
                let a = old_to_new.get(edge[0] as usize).copied().unwrap_or(u32::MAX);
                let b = old_to_new.get(edge[1] as usize).copied().unwrap_or(u32::MAX);
                if a != u32::MAX && b != u32::MAX && a != b {
                    remapped_curve_extra.insert(canon_edge(a, b), tags.clone());
                }
            }
            (
                compacted,
                Some(remapped),
                Some(remapped_curves),
                Some(remapped_untagged),
                Some(remapped_surf_extra),
                Some(remapped_curve_extra),
            )
        };
    let effective_surf_tags = remapped_surf_tags_owned.as_ref().unwrap_or(surf_tri_tags);
    let effective_untagged_surfs = remapped_untagged_owned
        .as_ref()
        .unwrap_or(&phys.surf_untagged_elem);
    let effective_curve_tags = remapped_curve_tags_owned
        .as_ref()
        .unwrap_or(&phys.curve_edge_tags);
    let effective_surf_extra = remapped_surf_extra_owned
        .as_ref()
        .unwrap_or(&phys.surf_extra_tags);
    let effective_curve_extra = remapped_curve_extra_owned
        .as_ref()
        .unwrap_or(&phys.curve_extra_tags);

    let mut bmin = DVec3::splat(f64::INFINITY);
    let mut bmax = DVec3::splat(f64::NEG_INFINITY);
    for p in &nodes {
        let v = DVec3::new(p[0], p[1], p[2]);
        bmin = bmin.min(v);
        bmax = bmax.max(v);
    }
    let bbox = Bounds { min: bmin, max: bmax };
    let n_domains = (*clean_doms.iter().max().unwrap_or(&0) as usize) + 1;
    let domains = build_domain_infos(&nodes, &clean_tets, &clean_doms, n_domains, phys);

    let mut boundary_faces = extract_boundary_faces(&nodes, &clean_tets, &clean_doms);
    let mut face_extra_groups: BTreeMap<u32, Vec<i64>> = BTreeMap::new();
    let boundaries = if !effective_surf_tags.is_empty()
        && boundary_faces
            .iter()
            .any(|f| effective_surf_tags.contains_key(&sorted_tri(f.tri)))
    {
        let (mut tagged_infos, extra_map) = assign_physical_surface_tags(
            &nodes,
            &mut boundary_faces,
            effective_surf_tags,
            effective_untagged_surfs,
            effective_surf_extra,
            &phys.names,
            feature_angle_deg,
        );
        face_extra_groups = extra_map;
        tagged_infos.sort_by_key(|b| b.id);
        tagged_infos
    } else {
        group_boundary_faces_by_feature_angle(&nodes, &mut boundary_faces, feature_angle_deg)
    };

    let edges = collect_unique_edges(&boundary_faces);
    let locator = TetLocator::build(&nodes, &clean_tets, bbox);
    let contact_tol = ((bbox.max - bbox.min).length() * 1e-4).max(1e-7);

    let native_curves = build_native_curve_groups(effective_curve_tags, effective_curve_extra, &phys.names);
    let mut topology = crate::topology::TopologyTable::extract_with_native_curves(
        &nodes,
        &clean_tets,
        &clean_doms,
        &boundary_faces,
        &boundaries,
        &domains,
        feature_angle_deg,
        &native_curves,
    );
    for (&dom_idx, extra_tags) in &phys.dom_extra_tags {
        let entries: Vec<(i64, Option<String>)> = extra_tags
            .iter()
            .map(|&t| (t, phys.names.get(&(3, t)).cloned()))
            .collect();
        if !entries.is_empty() {
            topology
                .extra_native_groups
                .insert((crate::topology::EntityDim::Domain, dom_idx + 1), entries);
        }
    }
    for (bid, extra_tags) in face_extra_groups {
        let entries: Vec<(i64, Option<String>)> = extra_tags
            .into_iter()
            .map(|t| (t, phys.names.get(&(2, t)).cloned()))
            .collect();
        if !entries.is_empty() {
            topology
                .extra_native_groups
                .insert((crate::topology::EntityDim::Face, bid), entries);
        }
    }

    Ok(MeshData {
        nodes,
        tets: clean_tets,
        tet_domain: clean_doms,
        boundary_faces,
        boundaries,
        domains,
        bbox,
        edges,
        locator,
        generation_ms: t0.elapsed().as_secs_f64() * 1000.0,
        preset,
        identity_pairs: Vec::new(),
        contact_tol,
        topology,
    })
}

fn build_domain_infos(
    nodes: &[[f64; 3]],
    tets: &[[u32; 4]],
    tet_domain: &[u32],
    n_domains: usize,
    phys: &ParsedPhysicalData,
) -> Vec<DomainInfo> {
    let mut dom_sets: Vec<HashSet<u32>> = vec![HashSet::new(); n_domains];
    for (t, &d) in tets.iter().zip(tet_domain) {
        if let Some(set) = dom_sets.get_mut(d as usize) {
            for &ni in t {
                set.insert(ni);
            }
        }
    }
    dom_sets
        .into_iter()
        .enumerate()
        .map(|(di, set)| {
            let mut dnodes: Vec<u32> = set.into_iter().collect();
            dnodes.sort_unstable();
            let mut dmin = DVec3::splat(f64::INFINITY);
            let mut dmax = DVec3::splat(f64::NEG_INFINITY);
            for &ni in &dnodes {
                let p = nodes[ni as usize];
                let v = DVec3::new(p[0], p[1], p[2]);
                dmin = dmin.min(v);
                dmax = dmax.max(v);
            }
            let db = Bounds { min: dmin, max: dmax };
            let native_tag = phys.dom_native_tags.get(&(di as u32)).copied();
            let native_name = native_tag.and_then(|tag| phys.names.get(&(3, tag)).cloned());
            let name = native_name
                .clone()
                .unwrap_or_else(|| format!("导入域 {}", di + 1));
            DomainInfo {
                index: di,
                name,
                material: 0,
                node_offset: dnodes.first().copied().unwrap_or(0),
                node_count: dnodes.len() as u32,
                nodes: dnodes,
                bbox: db,
                native_tag,
                native_name,
            }
        })
        .collect()
}

fn extract_boundary_faces(
    nodes: &[[f64; 3]],
    tets: &[[u32; 4]],
    tet_domain: &[u32],
) -> Vec<BoundaryFace> {
    const LOCAL_FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
    const OPP_NODE: [usize; 4] = [3, 2, 0, 1];
    let mut counts: HashMap<[u32; 3], (usize, [u32; 3], u32, u32)> = HashMap::new();

    for (t, &dom) in tets.iter().zip(tet_domain) {
        for (lf, &opp) in LOCAL_FACES.iter().zip(&OPP_NODE) {
            let tri = [t[lf[0]], t[lf[1]], t[lf[2]]];
            let key = sorted_tri(tri);
            counts
                .entry(key)
                .and_modify(|e| e.0 += 1)
                .or_insert((1, tri, dom, t[opp]));
        }
    }

    let mut faces = Vec::new();
    for (_key, (cnt, mut tri, dom, opp)) in counts {
        if cnt != 1 {
            continue;
        }
        // Ensure outward orientation away from opposite tet vertex.
        let p0 = DVec3::from_array(nodes[tri[0] as usize]);
        let p1 = DVec3::from_array(nodes[tri[1] as usize]);
        let p2 = DVec3::from_array(nodes[tri[2] as usize]);
        let po = DVec3::from_array(nodes[opp as usize]);
        if (p1 - p0).cross(p2 - p0).dot(po - p0) > 0.0 {
            tri.swap(1, 2);
        }
        faces.push(BoundaryFace {
            tri,
            boundary_id: 1,
            domain: dom,
        });
    }
    faces.sort_by_key(|f| (f.domain, f.tri));
    faces
}

fn assign_physical_surface_tags(
    nodes: &[[f64; 3]],
    faces: &mut [BoundaryFace],
    surf_tri_tags: &HashMap<[u32; 3], u32>,
    surf_untagged_elem: &HashSet<[u32; 3]>,
    surf_extra_tags: &HashMap<[u32; 3], Vec<i64>>,
    phys_names: &HashMap<(u8, i64), String>,
    feature_angle_deg: f64,
) -> (Vec<BoundaryInfo>, BTreeMap<u32, Vec<i64>>) {
    let mut tag_remap: HashMap<(u32, bool, u32, Vec<i64>), u32> = HashMap::new();
    let mut bid_to_meta: HashMap<u32, (bool, u32)> = HashMap::new();
    let mut bid_extra_tags: BTreeMap<u32, Vec<i64>> = BTreeMap::new();
    let mut stats: HashMap<u32, (usize, f64, DVec3)> = HashMap::new();
    let mut untagged_indices: Vec<usize> = Vec::new();
    let mut next_bid = 1u32;

    for (fi, f) in faces.iter_mut().enumerate() {
        let key = sorted_tri(f.tri);
        let Some(&raw_tag) = surf_tri_tags.get(&key) else {
            untagged_indices.push(fi);
            continue;
        };
        let is_untagged = surf_untagged_elem.contains(&key);
        let extras = if is_untagged {
            Vec::new()
        } else {
            surf_extra_tags.get(&key).cloned().unwrap_or_default()
        };
        let bid = *tag_remap
            .entry((f.domain, is_untagged, raw_tag, extras.clone()))
            .or_insert_with(|| {
                let id = next_bid;
                next_bid += 1;
                id
            });
        bid_to_meta.entry(bid).or_insert((is_untagged, raw_tag));
        if !extras.is_empty() {
            bid_extra_tags.entry(bid).or_insert(extras);
        }
        f.boundary_id = bid;
        let a = face_area(nodes, f.tri);
        let n = face_unit_normal(nodes, f.tri);
        stats
            .entry(bid)
            .and_modify(|s| {
                s.1 += a;
                s.2 += n * a;
            })
            .or_insert((f.domain as usize, a, n * a));
    }

    let mut ids: Vec<u32> = stats.keys().copied().collect();
    ids.sort_unstable();
    let mut infos: Vec<BoundaryInfo> = ids
        .into_iter()
        .map(|bid| {
            let (dom, area, nsum) = stats[&bid];
            let avg_n = if nsum.length_squared() > 1e-24 {
                nsum.normalize()
            } else {
                DVec3::Z
            };
            let bin = classify_normal(avg_n);
            let dir_lbl = BIN_LABELS[bin.min(5)];
            let native_tag = bid_to_meta
                .get(&bid)
                .copied()
                .and_then(|(is_untagged, raw_tag)| (!is_untagged).then_some(i64::from(raw_tag)));
            let native_name = native_tag.and_then(|tag| phys_names.get(&(2, tag)).cloned());
            let name = native_name
                .clone()
                .unwrap_or_else(|| format!("物理面 {bid} ({dir_lbl})"));
            BoundaryInfo {
                id: bid,
                domain: dom,
                bin,
                name,
                area,
                native_tag,
                native_name,
            }
        })
        .collect();

    // Fall back to feature-angle grouping ONLY for boundary faces that had no surface tag entry.
    if !untagged_indices.is_empty() {
        let offset = next_bid - 1;
        let mut sub_faces: Vec<BoundaryFace> =
            untagged_indices.iter().map(|&i| faces[i].clone()).collect();
        let mut sub_infos =
            group_boundary_faces_by_feature_angle(nodes, &mut sub_faces, feature_angle_deg);
        for (&orig_i, sf) in untagged_indices.iter().zip(sub_faces.iter()) {
            faces[orig_i].boundary_id = sf.boundary_id + offset;
        }
        for info in &mut sub_infos {
            info.id += offset;
        }
        infos.extend(sub_infos);
    }

    (infos, bid_extra_tags)
}

fn collect_unique_edges(faces: &[BoundaryFace]) -> Vec<[u32; 2]> {
    let mut set = HashSet::new();
    let mut edges = Vec::new();
    for f in faces {
        for &(a, b) in &[(f.tri[0], f.tri[1]), (f.tri[1], f.tri[2]), (f.tri[2], f.tri[0])] {
            let e = if a < b { [a, b] } else { [b, a] };
            if set.insert(e) {
                edges.push(e);
            }
        }
    }
    edges
}

fn map_nodes_4(raw: &[usize], lut: &HashMap<usize, u32>) -> Option<[u32; 4]> {
    Some([
        *lut.get(&raw[0])?,
        *lut.get(&raw[1])?,
        *lut.get(&raw[2])?,
        *lut.get(&raw[3])?,
    ])
}

fn map_nodes_3(raw: &[usize], lut: &HashMap<usize, u32>) -> Option<[u32; 3]> {
    Some([*lut.get(&raw[0])?, *lut.get(&raw[1])?, *lut.get(&raw[2])?])
}

fn sorted_tri(mut t: [u32; 3]) -> [u32; 3] {
    t.sort_unstable();
    t
}

fn tet_det(nodes: &[[f64; 3]], t: [u32; 4]) -> f64 {
    let p0 = DVec3::from_array(nodes[t[0] as usize]);
    let p1 = DVec3::from_array(nodes[t[1] as usize]);
    let p2 = DVec3::from_array(nodes[t[2] as usize]);
    let p3 = DVec3::from_array(nodes[t[3] as usize]);
    (p1 - p0).cross(p2 - p0).dot(p3 - p0)
}

fn face_area(nodes: &[[f64; 3]], t: [u32; 3]) -> f64 {
    let p0 = DVec3::from_array(nodes[t[0] as usize]);
    let p1 = DVec3::from_array(nodes[t[1] as usize]);
    let p2 = DVec3::from_array(nodes[t[2] as usize]);
    0.5 * (p1 - p0).cross(p2 - p0).length()
}

fn face_unit_normal(nodes: &[[f64; 3]], t: [u32; 3]) -> DVec3 {
    let p0 = DVec3::from_array(nodes[t[0] as usize]);
    let p1 = DVec3::from_array(nodes[t[1] as usize]);
    let p2 = DVec3::from_array(nodes[t[2] as usize]);
    let n = (p1 - p0).cross(p2 - p0);
    if n.length_squared() > 1e-28 {
        n.normalize()
    } else {
        DVec3::Z
    }
}

#[cfg(test)]
pub(crate) fn build_mesh_from_tets_and_domains_for_test(
    nodes: Vec<[f64; 3]>,
    tets: Vec<[u32; 4]>,
    tet_domain: Vec<u32>,
) -> MeshData {
    build_mesh_data(
        nodes,
        tets,
        tet_domain,
        &HashMap::new(),
        &ParsedPhysicalData::default(),
        MeshPreset::Coarser,
        35.0,
        Instant::now(),
    )
    .expect("synthetic test mesh must build")
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_MSH2_CUBE: &str = "\
$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
8
1 0 0 0
2 1 0 0
3 0 1 0
4 1 1 0
5 0 0 1
6 1 0 1
7 0 1 1
8 1 1 1
$EndNodes
$Elements
6
1 4 2 1 1 1 2 4 8
2 4 2 1 1 1 2 8 6
3 4 2 1 1 1 6 8 5
4 4 2 1 1 1 5 8 7
5 4 2 1 1 1 7 8 3
6 4 2 1 1 1 3 8 4
$EndElements
";

    const SAMPLE_MSH4_TWO_DOMAINS: &str = "\
$MeshFormat
4.1 0 8
$EndMeshFormat
$Nodes
1 5 1 5
3 1 0 5
1
2
3
4
5
0 0 0
1 0 0
0 1 0
0 0 1
0 0 -1
$EndNodes
$Elements
2 2 1 2
3 10 4 1
1 1 2 3 4
3 20 4 1
2 1 3 2 5
$EndElements
";

    fn cube_triangles() -> Vec<[[f64; 3]; 3]> {
        let v = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let idx = [
            [0, 2, 1], [0, 3, 2], // -Z
            [4, 5, 6], [4, 6, 7], // +Z
            [0, 1, 5], [0, 5, 4], // -Y
            [2, 3, 7], [2, 7, 6], // +Y
            [0, 4, 7], [0, 7, 3], // -X
            [1, 2, 6], [1, 6, 5], // +X
        ];
        idx.iter().map(|t| [v[t[0]], v[t[1]], v[t[2]]]).collect()
    }

    #[test]
    fn gmsh_msh2_import_and_feature_angle_grouping() {
        let mesh = parse_gmsh_msh(SAMPLE_MSH2_CUBE, MeshPreset::Coarser, 35.0).unwrap();
        assert_eq!(mesh.node_count(), 8);
        assert_eq!(mesh.tet_count(), 6);
        assert_eq!(mesh.domains.len(), 1);
        assert_eq!(mesh.boundary_faces.len(), 12);
        assert_eq!(mesh.boundaries.len(), 6, "unit cube should auto-group into 6 faces");
        let total_area: f64 = mesh.boundaries.iter().map(|b| b.area).sum();
        assert!((total_area - 6.0).abs() < 1e-9);
    }

    #[test]
    fn gmsh_msh4_two_domains_import() {
        let mesh = parse_gmsh_msh(SAMPLE_MSH4_TWO_DOMAINS, MeshPreset::Coarser, 35.0).unwrap();
        assert_eq!(mesh.node_count(), 5);
        assert_eq!(mesh.tet_count(), 2);
        assert_eq!(mesh.domains.len(), 2);
    }

    #[test]
    fn stl_ascii_and_binary_import_voxelizes_cube() {
        let tris = cube_triangles();
        let mut ascii = String::from("solid cube\n");
        for t in &tris {
            ascii.push_str("  facet normal 0 0 0\n    outer loop\n");
            for p in t {
                ascii.push_str(&format!("      vertex {} {} {}\n", p[0], p[1], p[2]));
            }
            ascii.push_str("    endloop\n  endfacet\n");
        }
        ascii.push_str("endsolid cube\n");

        let mesh_a = parse_stl_bytes(ascii.as_bytes(), MeshPreset::Coarser, 35.0).unwrap();
        assert!(mesh_a.tet_count() >= 600);
        assert_eq!(mesh_a.boundaries.len(), 6);

        // Build matching binary STL.
        let mut bin = vec![0u8; 80];
        bin.extend_from_slice(&(tris.len() as u32).to_le_bytes());
        for t in &tris {
            bin.extend_from_slice(&[0u8; 12]); // normal
            for p in t {
                for &c in p {
                    bin.extend_from_slice(&(c as f32).to_le_bytes());
                }
            }
            bin.extend_from_slice(&0u16.to_le_bytes());
        }
        let mesh_b = parse_stl_bytes(&bin, MeshPreset::Coarser, 35.0).unwrap();
        assert_eq!(mesh_b.tet_count(), mesh_a.tet_count());
        assert_eq!(mesh_b.boundaries.len(), 6);
    }

    #[test]
    fn gmsh_msh2_and_msh4_binary_import_roundtrip() {
        // Two adjacent unit-scale tetrahedra sharing face (1,2,3) in domains 1 and 2
        let pts: [[f64; 3]; 5] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ];

        // 1. Binary v2.2 (little-endian)
        let mut b2 = Vec::new();
        b2.extend_from_slice(b"$MeshFormat\n2.2 1 8\n");
        b2.extend_from_slice(&1i32.to_le_bytes());
        b2.extend_from_slice(b"\n$EndMeshFormat\n$Nodes\n5\n");
        for (i, p) in pts.iter().enumerate() {
            b2.extend_from_slice(&((i + 1) as i32).to_le_bytes());
            for &c in p {
                b2.extend_from_slice(&c.to_le_bytes());
            }
        }
        b2.extend_from_slice(b"\n$EndNodes\n$Elements\n2\n");
        // Block: elem_type=4 (tet4), num_follow=2, num_tags=2
        b2.extend_from_slice(&4i32.to_le_bytes());
        b2.extend_from_slice(&2i32.to_le_bytes());
        b2.extend_from_slice(&2i32.to_le_bytes());
        // Tet 1 -> phys 10
        for v in [1i32, 10, 1, 1, 2, 3, 4] {
            b2.extend_from_slice(&v.to_le_bytes());
        }
        // Tet 2 -> phys 20
        for v in [2i32, 20, 2, 2, 3, 4, 5] {
            b2.extend_from_slice(&v.to_le_bytes());
        }
        b2.extend_from_slice(b"\n$EndElements\n");

        let m2 = parse_gmsh_msh_bytes(&b2, MeshPreset::Normal, 35.0).expect("Binary msh2 must parse");
        assert_eq!(m2.nodes.len(), 5);
        assert_eq!(m2.tets.len(), 2);
        assert_eq!(m2.domains.len(), 2);
        assert_eq!(m2.tet_domain, vec![0, 1]);

        // 2. Binary v4.1 (little-endian 8-byte size_t) with $Entities volume physical tags
        let build_v4_bin = |le: bool, size_t_bytes: usize| -> Vec<u8> {
            let push_i32 = |buf: &mut Vec<u8>, v: i32| {
                if le { buf.extend_from_slice(&v.to_le_bytes()); } else { buf.extend_from_slice(&v.to_be_bytes()); }
            };
            let push_f64 = |buf: &mut Vec<u8>, v: f64| {
                if le { buf.extend_from_slice(&v.to_le_bytes()); } else { buf.extend_from_slice(&v.to_be_bytes()); }
            };
            let push_sz = |buf: &mut Vec<u8>, v: u64| {
                if size_t_bytes == 8 {
                    if le { buf.extend_from_slice(&v.to_le_bytes()); } else { buf.extend_from_slice(&v.to_be_bytes()); }
                } else {
                    let v32 = v as u32;
                    if le { buf.extend_from_slice(&v32.to_le_bytes()); } else { buf.extend_from_slice(&v32.to_be_bytes()); }
                }
            };
            let mut buf = Vec::new();
            buf.extend_from_slice(format!("$MeshFormat\n4.1 1 {size_t_bytes}\n").as_bytes());
            push_i32(&mut buf, 1);
            buf.extend_from_slice(b"\n$EndMeshFormat\n$Entities\n");
            // 0 pts, 0 curves, 0 surfs, 2 vols
            for c in [0u64, 0, 0, 2] { push_sz(&mut buf, c); }
            // Vol tag 101 -> phys 2, Vol tag 102 -> phys 1 (intentionally reversed to test sorted physical-tag order)
            for (vtag, ptag) in [(101i32, 2i32), (102i32, 1i32)] {
                push_i32(&mut buf, vtag);
                for _ in 0..6 { push_f64(&mut buf, 0.0); }
                push_sz(&mut buf, 1);
                push_i32(&mut buf, ptag);
                push_sz(&mut buf, 0);
            }
            buf.extend_from_slice(b"\n$EndEntities\n$Nodes\n");
            // 1 block, 5 nodes, min=1, max=5
            for v in [1u64, 5, 1, 5] { push_sz(&mut buf, v); }
            push_i32(&mut buf, 3); // dim
            push_i32(&mut buf, 101); // tag
            push_i32(&mut buf, 0); // parametric=0
            push_sz(&mut buf, 5);
            for id in 1..=5u64 { push_sz(&mut buf, id); }
            for p in &pts {
                for &c in p { push_f64(&mut buf, c); }
            }
            buf.extend_from_slice(b"\n$EndNodes\n$Elements\n");
            // 2 blocks, 2 elems, min=1, max=2
            for v in [2u64, 2, 1, 2] { push_sz(&mut buf, v); }
            // Block 1: vol 101 (phys 2)
            push_i32(&mut buf, 3);
            push_i32(&mut buf, 101);
            push_i32(&mut buf, 4);
            push_sz(&mut buf, 1);
            for v in [1u64, 1, 2, 3, 4] { push_sz(&mut buf, v); }
            // Block 2: vol 102 (phys 1)
            push_i32(&mut buf, 3);
            push_i32(&mut buf, 102);
            push_i32(&mut buf, 4);
            push_sz(&mut buf, 1);
            for v in [2u64, 2, 3, 4, 5] { push_sz(&mut buf, v); }
            buf.extend_from_slice(b"\n$EndElements\n");
            buf
        };

        let m4_le = parse_gmsh_msh_bytes(&build_v4_bin(true, 8), MeshPreset::Normal, 35.0)
            .expect("Binary msh4 LE must parse");
        assert_eq!(m4_le.nodes.len(), 5);
        assert_eq!(m4_le.tets.len(), 2);
        assert_eq!(m4_le.domains.len(), 2);
        // Phys 1 -> domain 0, Phys 2 -> domain 1
        assert_eq!(m4_le.tet_domain, vec![1, 0]);

        let m4_be = parse_gmsh_msh_bytes(&build_v4_bin(false, 4), MeshPreset::Normal, 35.0)
            .expect("Binary msh4 BE 32-bit size_t must parse");
        assert_eq!(m4_be.tets.len(), 2);
        assert_eq!(m4_be.tet_domain, vec![1, 0]);
    }

    #[test]
    fn gmsh_binary_msh_rejects_overflow_nan_and_truncated_entities() {
        // 1. Truncated / overflowed $Entities in v4.1 binary must return Err (never silently swallow)
        let mut bad_ent = Vec::new();
        bad_ent.extend_from_slice(b"$MeshFormat\n4.1 1 8\n");
        bad_ent.extend_from_slice(&1i32.to_le_bytes());
        bad_ent.extend_from_slice(b"\n$EndMeshFormat\n$Entities\n");
        // n_pts = 0, n_curves = u64::MAX, n_surfs = 1 (checked_add overflow!)
        bad_ent.extend_from_slice(&0u64.to_le_bytes());
        bad_ent.extend_from_slice(&u64::MAX.to_le_bytes());
        bad_ent.extend_from_slice(&1u64.to_le_bytes());
        bad_ent.extend_from_slice(&0u64.to_le_bytes());
        bad_ent.extend_from_slice(b"\n$EndEntities\n$Nodes\n$EndNodes\n$Elements\n$EndElements\n");
        assert!(parse_gmsh_msh_bytes(&bad_ent, MeshPreset::Coarser, 35.0).is_err());

        // 2. Non-finite (NaN) node coordinate in v2.2 binary must be rejected
        let mut bad_nan = Vec::new();
        bad_nan.extend_from_slice(b"$MeshFormat\n2.2 1 8\n");
        bad_nan.extend_from_slice(&1i32.to_le_bytes());
        bad_nan.extend_from_slice(b"\n$EndMeshFormat\n$Nodes\n1\n");
        bad_nan.extend_from_slice(&1i32.to_le_bytes());
        bad_nan.extend_from_slice(&f64::NAN.to_le_bytes());
        bad_nan.extend_from_slice(&0.0f64.to_le_bytes());
        bad_nan.extend_from_slice(&0.0f64.to_le_bytes());
        bad_nan.extend_from_slice(b"\n$EndNodes\n$Elements\n0\n$EndElements\n");
        let err = parse_gmsh_msh_bytes(&bad_nan, MeshPreset::Coarser, 35.0).unwrap_err();
        assert!(err.contains("非有限"), "unexpected error: {err}");

        // 3. Absurdly large node count in v2.2 binary must fail capacity check without OOM
        let mut bad_count = Vec::new();
        bad_count.extend_from_slice(b"$MeshFormat\n2.2 1 8\n");
        bad_count.extend_from_slice(&1i32.to_le_bytes());
        bad_count.extend_from_slice(b"\n$EndMeshFormat\n$Nodes\n999999999\n$EndNodes\n$Elements\n0\n$EndElements\n");
        assert!(parse_gmsh_msh_bytes(&bad_count, MeshPreset::Coarser, 35.0).is_err());

        // 4. Unterminated $Entities (opening tag present, missing $EndEntities) must fail instead of returning empty map
        let mut unterm_ent = Vec::new();
        unterm_ent.extend_from_slice(b"$MeshFormat\n4.1 1 8\n");
        unterm_ent.extend_from_slice(&1i32.to_le_bytes());
        unterm_ent.extend_from_slice(b"\n$EndMeshFormat\n$Entities\n");
        for c in [0u64, 0, 0, 0] {
            unterm_ent.extend_from_slice(&c.to_le_bytes());
        }
        unterm_ent.extend_from_slice(b"\n$Nodes\n$EndNodes\n");
        assert!(parse_gmsh_msh_bytes(&unterm_ent, MeshPreset::Coarser, 35.0).is_err());

        // 5. Duplicate node IDs in v2 binary must be rejected
        let mut dup_node = Vec::new();
        dup_node.extend_from_slice(b"$MeshFormat\n2.2 1 8\n");
        dup_node.extend_from_slice(&1i32.to_le_bytes());
        dup_node.extend_from_slice(b"\n$EndMeshFormat\n$Nodes\n2\n");
        for _ in 0..2 {
            dup_node.extend_from_slice(&1i32.to_le_bytes());
            for c in [0.0f64, 0.0, 0.0] {
                dup_node.extend_from_slice(&c.to_le_bytes());
            }
        }
        dup_node.extend_from_slice(b"\n$EndNodes\n$Elements\n0\n$EndElements\n");
        let dup_err = parse_gmsh_msh_bytes(&dup_node, MeshPreset::Coarser, 35.0).unwrap_err();
        assert!(dup_err.contains("重复"), "unexpected error: {dup_err}");

        // 6. Mixed tet4 + hex8 in v2 binary must fail instead of silently dropping hex8
        let mut mixed_v2 = Vec::new();
        mixed_v2.extend_from_slice(b"$MeshFormat\n2.2 1 8\n");
        mixed_v2.extend_from_slice(&1i32.to_le_bytes());
        mixed_v2.extend_from_slice(b"\n$EndMeshFormat\n$Nodes\n8\n");
        let cube_pts: [[f64; 3]; 8] = [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ];
        for (i, pt) in cube_pts.iter().enumerate() {
            mixed_v2.extend_from_slice(&((i + 1) as i32).to_le_bytes());
            for &c in pt {
                mixed_v2.extend_from_slice(&c.to_le_bytes());
            }
        }
        mixed_v2.extend_from_slice(b"\n$EndNodes\n$Elements\n2\n");
        // Block 1: 1 tet4
        for v in [4i32, 1, 0, 1, 1, 2, 4, 5] {
            mixed_v2.extend_from_slice(&v.to_le_bytes());
        }
        // Block 2: 1 hex8 (type 5)
        for v in [5i32, 1, 0, 2, 1, 2, 3, 4, 5, 6, 7, 8] {
            mixed_v2.extend_from_slice(&v.to_le_bytes());
        }
        mixed_v2.extend_from_slice(b"\n$EndElements\n");
        let mix_err = parse_gmsh_msh_bytes(&mixed_v2, MeshPreset::Coarser, 35.0).unwrap_err();
        assert!(mix_err.contains("不支持的 3D 体单元"), "unexpected error: {mix_err}");

        // 7. ASCII .msh with trailing spaces on $MeshFormat / $EndMeshFormat still parses
        let spaced_ascii = SAMPLE_MSH2_CUBE
            .replace("$MeshFormat\n", "$MeshFormat   \n")
            .replace("$EndMeshFormat\n", "$EndMeshFormat  \n");
        let m_sp = parse_gmsh_msh_bytes(spaced_ascii.as_bytes(), MeshPreset::Coarser, 35.0)
            .expect("ASCII msh with trailing whitespace on $MeshFormat must still parse");
        assert_eq!(m_sp.tets.len(), 6);

        // 8. Orphan/unused nodes (not referenced by any valid tet) are pruned during build_mesh_data
        let orphan_msh = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n5\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n5 9 9 9\n$EndNodes\n$Elements\n1\n1 4 2 1 1 1 2 3 4\n$EndElements\n";
        let m_pruned = parse_gmsh_msh_bytes(orphan_msh.as_bytes(), MeshPreset::Coarser, 35.0).unwrap();
        assert_eq!(m_pruned.nodes.len(), 4, "Orphan node #5 must be pruned");
        assert_eq!(m_pruned.tets.len(), 1);
    }

    #[test]
    fn gmsh_tet10_and_tri6_ascii_and_binary_v2_v4_roundtrip() {
        // 4 corner nodes + 6 mid-edge nodes of a unit tetrahedron
        let pts: [[f64; 3]; 10] = [
            [0.0, 0.0, 0.0], // 1
            [1.0, 0.0, 0.0], // 2
            [0.0, 1.0, 0.0], // 3
            [0.0, 0.0, 1.0], // 4
            [0.5, 0.0, 0.0], // 5: (1,2)
            [0.5, 0.5, 0.0], // 6: (2,3)
            [0.0, 0.5, 0.0], // 7: (3,1)
            [0.0, 0.0, 0.5], // 8: (1,4)
            [0.5, 0.0, 0.5], // 9: (2,4)
            [0.0, 0.5, 0.5], // 10: (3,4)
        ];

        // 1. ASCII v2.2 with Tri6 (type 9) + Tet10 (type 11)
        let mut v2_ascii = String::from("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n10\n");
        for (i, p) in pts.iter().enumerate() {
            v2_ascii.push_str(&format!("{} {} {} {}\n", i + 1, p[0], p[1], p[2]));
        }
        v2_ascii.push_str("$EndNodes\n$Elements\n2\n");
        v2_ascii.push_str("1 9 2 7 1 1 2 3 5 6 7\n");
        v2_ascii.push_str("2 11 2 3 1 1 2 3 4 5 6 7 8 9 10\n");
        v2_ascii.push_str("$EndElements\n");
        let m2a = parse_gmsh_msh_bytes(v2_ascii.as_bytes(), MeshPreset::Coarser, 35.0)
            .expect("ASCII v2 Tet10+Tri6 must parse");
        assert_eq!(m2a.nodes.len(), 4, "mid-edge nodes must be pruned to corner mesh");
        assert_eq!(m2a.tets.len(), 1);
        assert!(m2a.boundaries.len() >= 1);

        // 2. ASCII v4.1 with Tri6 (type 9) + Tet10 (type 11)
        let mut v4_ascii = String::from("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 10 1 10\n3 1 0 10\n");
        for i in 1..=10 {
            v4_ascii.push_str(&format!("{i}\n"));
        }
        for p in &pts {
            v4_ascii.push_str(&format!("{} {} {}\n", p[0], p[1], p[2]));
        }
        v4_ascii.push_str("$EndNodes\n$Elements\n2 2 1 2\n");
        v4_ascii.push_str("2 5 9 1\n1 1 2 3 5 6 7\n");
        v4_ascii.push_str("3 1 11 1\n2 1 2 3 4 5 6 7 8 9 10\n");
        v4_ascii.push_str("$EndElements\n");
        let m4a = parse_gmsh_msh_bytes(v4_ascii.as_bytes(), MeshPreset::Coarser, 35.0)
            .expect("ASCII v4 Tet10+Tri6 must parse");
        assert_eq!(m4a.nodes.len(), 4);
        assert_eq!(m4a.tets.len(), 1);

        // 3. Binary v2.2 with Tri6 (type 9) + Tet10 (type 11)
        let mut v2_bin = Vec::new();
        v2_bin.extend_from_slice(b"$MeshFormat\n2.2 1 8\n");
        v2_bin.extend_from_slice(&1i32.to_le_bytes());
        v2_bin.extend_from_slice(b"\n$EndMeshFormat\n$Nodes\n10\n");
        for (i, p) in pts.iter().enumerate() {
            v2_bin.extend_from_slice(&((i + 1) as i32).to_le_bytes());
            for &c in p {
                v2_bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        v2_bin.extend_from_slice(b"\n$EndNodes\n$Elements\n2\n");
        // Block 1: 1 Tri6 with 1 tag
        for v in [9i32, 1, 1, 1, 7, 1, 2, 3, 5, 6, 7] {
            v2_bin.extend_from_slice(&v.to_le_bytes());
        }
        // Block 2: 1 Tet10 with 1 tag
        for v in [11i32, 1, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] {
            v2_bin.extend_from_slice(&v.to_le_bytes());
        }
        v2_bin.extend_from_slice(b"\n$EndElements\n");
        let m2b = parse_gmsh_msh_bytes(&v2_bin, MeshPreset::Coarser, 35.0)
            .expect("Binary v2 Tet10+Tri6 must parse");
        assert_eq!(m2b.nodes.len(), 4);
        assert_eq!(m2b.tets.len(), 1);

        // 4. Binary v4.1 with Tri6 (type 9) + Tet10 (type 11)
        let mut v4_bin = Vec::new();
        v4_bin.extend_from_slice(b"$MeshFormat\n4.1 1 8\n");
        v4_bin.extend_from_slice(&1i32.to_le_bytes());
        v4_bin.extend_from_slice(b"\n$EndMeshFormat\n$Nodes\n");
        for v in [1u64, 10, 1, 10] {
            v4_bin.extend_from_slice(&v.to_le_bytes());
        }
        for v in [3i32, 1, 0] {
            v4_bin.extend_from_slice(&v.to_le_bytes());
        }
        v4_bin.extend_from_slice(&10u64.to_le_bytes());
        for id in 1..=10u64 {
            v4_bin.extend_from_slice(&id.to_le_bytes());
        }
        for p in &pts {
            for &c in p {
                v4_bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        v4_bin.extend_from_slice(b"\n$EndNodes\n$Elements\n");
        for v in [2u64, 2, 1, 2] {
            v4_bin.extend_from_slice(&v.to_le_bytes());
        }
        // Tri6 block
        for v in [2i32, 5, 9] {
            v4_bin.extend_from_slice(&v.to_le_bytes());
        }
        v4_bin.extend_from_slice(&1u64.to_le_bytes());
        for v in [1u64, 1, 2, 3, 5, 6, 7] {
            v4_bin.extend_from_slice(&v.to_le_bytes());
        }
        // Tet10 block
        for v in [3i32, 1, 11] {
            v4_bin.extend_from_slice(&v.to_le_bytes());
        }
        v4_bin.extend_from_slice(&1u64.to_le_bytes());
        for v in [2u64, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] {
            v4_bin.extend_from_slice(&v.to_le_bytes());
        }
        v4_bin.extend_from_slice(b"\n$EndElements\n");
        let m4b = parse_gmsh_msh_bytes(&v4_bin, MeshPreset::Coarser, 35.0)
            .expect("Binary v4 Tet10+Tri6 must parse");
        assert_eq!(m4b.nodes.len(), 4);
        assert_eq!(m4b.tets.len(), 1);

        // 5. Invalid mid-edge node ID in Tet10 must be rejected (ASCII & binary)
        let bad_v2_ascii = v2_ascii.replace("8 9 10", "8 9 999");
        assert!(parse_gmsh_msh_bytes(bad_v2_ascii.as_bytes(), MeshPreset::Coarser, 35.0).is_err());
        let bad_v4_ascii = v4_ascii.replace("8 9 10", "8 9 999");
        assert!(parse_gmsh_msh_bytes(bad_v4_ascii.as_bytes(), MeshPreset::Coarser, 35.0).is_err());

        // 6. Untagged binary v2 Tri6 & entity_tag=0 binary v4 Tri6 with invalid node ID must be rejected
        let mut bad_v2_untagged_tri6 = Vec::new();
        bad_v2_untagged_tri6.extend_from_slice(b"$MeshFormat\n2.2 1 8\n");
        bad_v2_untagged_tri6.extend_from_slice(&1i32.to_le_bytes());
        bad_v2_untagged_tri6.extend_from_slice(b"\n$EndMeshFormat\n$Nodes\n10\n");
        for (i, p) in pts.iter().enumerate() {
            bad_v2_untagged_tri6.extend_from_slice(&((i + 1) as i32).to_le_bytes());
            for &c in p {
                bad_v2_untagged_tri6.extend_from_slice(&c.to_le_bytes());
            }
        }
        bad_v2_untagged_tri6.extend_from_slice(b"\n$EndNodes\n$Elements\n2\n");
        // Untagged Tri6 (n_tags=0) referencing missing node 999
        for v in [9i32, 1, 0, 1, 1, 2, 3, 5, 6, 999] {
            bad_v2_untagged_tri6.extend_from_slice(&v.to_le_bytes());
        }
        for v in [11i32, 1, 0, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] {
            bad_v2_untagged_tri6.extend_from_slice(&v.to_le_bytes());
        }
        bad_v2_untagged_tri6.extend_from_slice(b"\n$EndElements\n");
        assert!(parse_gmsh_msh_bytes(&bad_v2_untagged_tri6, MeshPreset::Coarser, 35.0).is_err());

        // 7. Mixed ASCII v2 and v4 meshes (Tet10 + unsupported Hex8/Prism18) must be rejected
        let mixed_v2_ascii = v2_ascii
            .replace("$Elements\n2\n", "$Elements\n3\n")
            .replace(
                "$EndElements\n",
                "3 5 2 1 1 1 2 3 4 5 6 7 8\n$EndElements\n",
            );
        assert!(parse_gmsh_msh_bytes(mixed_v2_ascii.as_bytes(), MeshPreset::Coarser, 35.0).is_err());

        let mixed_v4_ascii = v4_ascii
            .replace("$Elements\n2 2 1 2\n", "$Elements\n3 3 1 3\n")
            .replace(
                "$EndElements\n",
                "3 1 13 1\n3 1 2 3 4 5 6 7 8 9 10 1 2 3 4 5 6 7 8\n$EndElements\n",
            );
        assert!(parse_gmsh_msh_bytes(mixed_v4_ascii.as_bytes(), MeshPreset::Coarser, 35.0).is_err());

        // 8. Malformed huge n_tags in ASCII v2 must return Err without integer overflow
        let huge_tags = format!(
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n$EndNodes\n$Elements\n1\n1 11 {} 1\n$EndElements\n",
            usize::MAX - 5
        );
        assert!(parse_gmsh_msh_bytes(huge_tags.as_bytes(), MeshPreset::Coarser, 35.0).is_err());
    }

    #[test]
    fn gmsh_v2_physical_surface_tag_resolves_native_group() {
        let msh = "\
$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
1 0.0 0.0 0.0
2 1.0 0.0 0.0
3 0.0 1.0 0.0
4 0.0 0.0 1.0
$EndNodes
$Elements
5
1 2 2 42 1 1 2 3
2 2 2 10 2 1 2 4
3 2 2 10 3 1 3 4
4 2 2 10 4 2 3 4
5 4 2 7 1 1 2 3 4
$EndElements
";
        let mesh = parse_gmsh_msh(msh, MeshPreset::Coarser, 35.0).expect("parse v2 msh");
        let mut ns = crate::model::NamedSelection {
            id: "ns_tag42".into(),
            name: "Phys42".into(),
            dim: crate::topology::EntityDim::Face,
            rule: crate::model::SelectionRule::NativeGroup {
                tag: Some(42),
                name: String::default(),
            },
            resolved_ids: Vec::new(),
            status: crate::topology::RebindStatus::Unresolved,
            status_message: None,
        };
        let diag = mesh.topology.bbox_diagonal(mesh.bbox);
        ns.resolve(
            &mesh.topology,
            &HashMap::new(),
            diag,
            &crate::topology::RebindConfig::default(),
        );
        assert_eq!(ns.status, crate::topology::RebindStatus::Resolved);
        assert_eq!(ns.resolved_ids.len(), 1);
    }

    #[test]
    fn gmsh_v2_ascii_preserves_physical_names_coplanar_split_faces_and_1d_curves() {
        // Two tets sharing an interior triangle on x=1? Better: two coplanar triangles on z=0
        // (nodes 1,2,3 and 2,4,3) from two tets (1,2,3,5) and (2,4,3,5) with distinct physical
        // surface tags 20 and 21 -> same normal (0,0,-1), MUST NOT merge even at 89 deg angle!
        let msh = "\
$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
6
3 7 \"SteelBody\"
2 20 \"BottomLeft\"
2 21 \"BottomRight\"
2 22 \"OtherWalls\"
1 30 \"FrontEdge\"
1 31 \"SplitSeam\"
$EndPhysicalNames
$Nodes
6
1 0.0 0.0 0.0
2 1.0 0.0 0.0
3 0.0 1.0 0.0
4 1.0 1.0 0.0
5 0.5 0.5 1.0
6 0.5 0.0 0.0
$EndNodes
$Elements
9
1 4 2 7 1 1 2 3 5
2 4 2 7 1 2 4 3 5
3 2 2 20 1 1 2 3
4 2 2 21 2 2 4 3
5 2 2 22 3 1 2 5
6 2 2 22 3 2 4 5
7 2 2 22 3 4 3 5
8 2 2 22 3 3 1 5
9 8 2 30 1 1 2 6
$EndElements
";
        let mesh = parse_gmsh_msh(msh, MeshPreset::Coarser, 89.0).expect("parse v2 msh with physical names");
        assert_eq!(mesh.domains.len(), 1);
        assert_eq!(mesh.domains[0].native_tag, Some(7));
        assert_eq!(mesh.domains[0].native_name.as_deref(), Some("SteelBody"));
        assert_eq!(mesh.topology.domains[0].signature.native_tag, Some(7));
        assert_eq!(mesh.topology.domains[0].signature.native_name.as_deref(), Some("SteelBody"));

        // Coplanar split faces 20 and 21 MUST remain distinct!
        assert_eq!(mesh.boundaries.len(), 3);
        let b20 = mesh.boundaries.iter().find(|b| b.native_tag == Some(20)).expect("BottomLeft");
        let b21 = mesh.boundaries.iter().find(|b| b.native_tag == Some(21)).expect("BottomRight");
        assert_eq!(b20.native_name.as_deref(), Some("BottomLeft"));
        assert_eq!(b21.native_name.as_deref(), Some("BottomRight"));
        assert_ne!(b20.id, b21.id);

        // 1D second-order line (type 8) preserved as native curve edge with tag 30 and name "FrontEdge"
        assert_eq!(mesh.topology.edges.iter().filter(|e| e.signature.native_tag.is_some()).count(), 1);
        assert!(mesh.topology.edges.len() >= 5, "uncovered feature edges must be preserved alongside native curve");
        assert_eq!(mesh.topology.edges[0].signature.native_tag, Some(30));
        assert_eq!(mesh.topology.edges[0].signature.native_name.as_deref(), Some("FrontEdge"));
        assert!((mesh.topology.edges[0].signature.measure - 1.0).abs() < 1e-9);

        // Native group selections generated immediately
        let sels = mesh.topology.native_group_selections();
        assert_eq!(sels.len(), 5); // 1 vol + 3 surfs + 1 curve
        assert!(sels.iter().any(|s| s.dim == crate::topology::EntityDim::Domain && s.name == "SteelBody"));
        assert!(sels.iter().any(|s| s.dim == crate::topology::EntityDim::Face && s.name == "BottomLeft"));
        assert!(sels.iter().any(|s| s.dim == crate::topology::EntityDim::Face && s.name == "BottomRight"));
        assert!(sels.iter().any(|s| s.dim == crate::topology::EntityDim::Edge && s.name == "FrontEdge"));
    }

    #[test]
    fn gmsh_v4_ascii_preserves_physical_names_coplanar_split_faces_and_1d_curves() {
        let msh = "\
$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
5
3 101 \"CoreVol\"
2 201 \"PadA\"
2 202 \"PadB\"
2 203 \"SideWalls\"
1 301 \"SeamCurve\"
$EndPhysicalNames
$Entities
0 1 3 1
5 0 0 0 1 1 0 1 301 0
1 0 0 0 1 1 0 1 201 0
2 0 0 0 1 1 0 1 202 0
3 0 0 0 1 1 1 1 203 0
1 0 0 0 1 1 1 1 101 0
$EndEntities
$Nodes
1 5 1 5
3 1 0 5
1
2
3
4
5
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.5 0.5 1.0
$EndNodes
$Elements
5 9 1 9
3 1 4 2
1 1 2 3 5
2 2 4 3 5
2 1 2 1
3 1 2 3
2 2 2 1
4 2 4 3
2 3 2 4
5 1 2 5
6 2 4 5
7 4 3 5
8 3 1 5
1 5 1 1
9 2 3
$EndElements
";
        let mesh = parse_gmsh_msh(msh, MeshPreset::Coarser, 89.0).expect("parse v4 msh with physical groups");
        assert_eq!(mesh.domains[0].native_tag, Some(101));
        assert_eq!(mesh.domains[0].native_name.as_deref(), Some("CoreVol"));
        assert_eq!(mesh.boundaries.len(), 3);
        let pad_a = mesh.boundaries.iter().find(|b| b.native_tag == Some(201)).expect("PadA");
        let pad_b = mesh.boundaries.iter().find(|b| b.native_tag == Some(202)).expect("PadB");
        assert_eq!(pad_a.native_name.as_deref(), Some("PadA"));
        assert_eq!(pad_b.native_name.as_deref(), Some("PadB"));
        assert_ne!(pad_a.id, pad_b.id);
        assert_eq!(mesh.topology.edges.iter().filter(|e| e.signature.native_tag.is_some()).count(), 1);
        assert!(mesh.topology.edges.len() >= 5, "uncovered feature edges must be preserved alongside native curve");
        assert_eq!(mesh.topology.edges[0].signature.native_tag, Some(301));
        assert_eq!(mesh.topology.edges[0].signature.native_name.as_deref(), Some("SeamCurve"));
        let sels = mesh.topology.native_group_selections();
        assert_eq!(sels.len(), 5);
    }

    #[test]
    fn gmsh_v2_and_v4_binary_preserve_physical_names_and_1d_curves() {
        // Build binary MSH v2 with $PhysicalNames, 1 tet (vol 7), 4 tris (coplanar split 20/21 + 22), 1 line (curve 30)
        let mut v2 = Vec::new();
        v2.extend_from_slice(b"$MeshFormat\n2.2 1 8\n");
        v2.extend_from_slice(&1i32.to_le_bytes());
        v2.extend_from_slice(b"\n$EndMeshFormat\n");
        v2.extend_from_slice(b"$PhysicalNames\n4\n3 7 \"BinVol\"\n2 20 \"BinFaceA\"\n2 21 \"BinFaceB\"\n1 30 \"BinCurve\"\n$EndPhysicalNames\n");
        v2.extend_from_slice(b"$Nodes\n5\n");
        let pts = [
            (1i32, [0.0f64, 0.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [0.0, 1.0, 0.0]),
            (4, [1.0, 1.0, 0.0]),
            (5, [0.5, 0.5, 1.0]),
        ];
        for (id, p) in pts {
            v2.extend_from_slice(&id.to_le_bytes());
            for c in p {
                v2.extend_from_slice(&c.to_le_bytes());
            }
        }
        v2.extend_from_slice(b"\n$EndNodes\n$Elements\n9\n");
        // Block 1: 2 tets (type 4, n_tags 2)
        for v in [4i32, 2, 2] { v2.extend_from_slice(&v.to_le_bytes()); }
        for (eid, ns) in [(1i32, [1i32, 2, 3, 5]), (2, [2, 4, 3, 5])] {
            v2.extend_from_slice(&eid.to_le_bytes());
            v2.extend_from_slice(&7i32.to_le_bytes());
            v2.extend_from_slice(&1i32.to_le_bytes());
            for n in ns { v2.extend_from_slice(&n.to_le_bytes()); }
        }
        // Block 2: 6 tris (type 2, n_tags 2)
        for v in [2i32, 6, 2] { v2.extend_from_slice(&v.to_le_bytes()); }
        for (eid, ptag, ns) in [
            (3i32, 20i32, [1i32, 2, 3]),
            (4, 21, [2, 4, 3]),
            (5, 22, [1, 2, 5]),
            (6, 22, [2, 4, 5]),
            (7, 22, [4, 3, 5]),
            (8, 22, [3, 1, 5]),
        ] {
            v2.extend_from_slice(&eid.to_le_bytes());
            v2.extend_from_slice(&ptag.to_le_bytes());
            v2.extend_from_slice(&1i32.to_le_bytes());
            for n in ns { v2.extend_from_slice(&n.to_le_bytes()); }
        }
        // Block 3: 1 line (type 1, n_tags 2)
        for v in [1i32, 1, 2] { v2.extend_from_slice(&v.to_le_bytes()); }
        for v in [9i32, 30, 1, 2, 3] { v2.extend_from_slice(&v.to_le_bytes()); }
        v2.extend_from_slice(b"\n$EndElements\n");

        let m2 = parse_gmsh_msh_bytes(&v2, MeshPreset::Coarser, 89.0).expect("parse v2 binary");
        assert_eq!(m2.domains[0].native_name.as_deref(), Some("BinVol"));
        assert_eq!(m2.boundaries.len(), 3);
        assert!(m2.boundaries.iter().any(|b| b.native_tag == Some(20) && b.native_name.as_deref() == Some("BinFaceA")));
        assert!(m2.boundaries.iter().any(|b| b.native_tag == Some(21) && b.native_name.as_deref() == Some("BinFaceB")));
        assert_eq!(m2.topology.edges.iter().filter(|e| e.signature.native_tag.is_some()).count(), 1);
        assert!(m2.topology.edges.len() >= 5, "uncovered feature edges must be preserved alongside native curve");
        assert_eq!(m2.topology.edges[0].signature.native_tag, Some(30));
        assert_eq!(m2.topology.edges[0].signature.native_name.as_deref(), Some("BinCurve"));

        // Build binary MSH v4.1 (64-bit size_t) with $PhysicalNames + $Entities (curve/surf/vol)
        let mut v4 = Vec::new();
        v4.extend_from_slice(b"$MeshFormat\n4.1 1 8\n");
        v4.extend_from_slice(&1i32.to_le_bytes());
        v4.extend_from_slice(b"\n$EndMeshFormat\n");
        v4.extend_from_slice(b"$PhysicalNames\n3\n3 11 \"V4BinVol\"\n2 21 \"V4BinSurf\"\n1 31 \"V4BinCurve\"\n$EndPhysicalNames\n");
        v4.extend_from_slice(b"$Entities\n");
        for n in [0usize, 1, 1, 1] { v4.extend_from_slice(&(n as u64).to_le_bytes()); }
        // 1 curve (tag 5, phys 31, 0 bnd)
        v4.extend_from_slice(&5i32.to_le_bytes());
        for _ in 0..6 { v4.extend_from_slice(&0.0f64.to_le_bytes()); }
        v4.extend_from_slice(&1u64.to_le_bytes());
        v4.extend_from_slice(&31i32.to_le_bytes());
        v4.extend_from_slice(&0u64.to_le_bytes());
        // 1 surface (tag 2, phys 21, 0 bnd)
        v4.extend_from_slice(&2i32.to_le_bytes());
        for _ in 0..6 { v4.extend_from_slice(&0.0f64.to_le_bytes()); }
        v4.extend_from_slice(&1u64.to_le_bytes());
        v4.extend_from_slice(&21i32.to_le_bytes());
        v4.extend_from_slice(&0u64.to_le_bytes());
        // 1 volume (tag 1, phys 11, 0 bnd)
        v4.extend_from_slice(&1i32.to_le_bytes());
        for _ in 0..6 { v4.extend_from_slice(&0.0f64.to_le_bytes()); }
        v4.extend_from_slice(&1u64.to_le_bytes());
        v4.extend_from_slice(&11i32.to_le_bytes());
        v4.extend_from_slice(&0u64.to_le_bytes());
        v4.extend_from_slice(b"\n$EndEntities\n$Nodes\n");
        for n in [1u64, 4, 1, 4] { v4.extend_from_slice(&n.to_le_bytes()); }
        for n in [3i32, 1, 0] { v4.extend_from_slice(&n.to_le_bytes()); }
        v4.extend_from_slice(&4u64.to_le_bytes());
        for id in 1u64..=4 { v4.extend_from_slice(&id.to_le_bytes()); }
        for p in [[0.0f64, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            for c in p { v4.extend_from_slice(&c.to_le_bytes()); }
        }
        v4.extend_from_slice(b"\n$EndNodes\n$Elements\n");
        for n in [3u64, 6, 1, 6] { v4.extend_from_slice(&n.to_le_bytes()); }
        // Block 1: 1 tet (dim 3, tag 1, type 4)
        for n in [3i32, 1, 4] { v4.extend_from_slice(&n.to_le_bytes()); }
        v4.extend_from_slice(&1u64.to_le_bytes());
        for n in [1u64, 1, 2, 3, 4] { v4.extend_from_slice(&n.to_le_bytes()); }
        // Block 2: 4 tris (dim 2, tag 2, type 2)
        for n in [2i32, 2, 2] { v4.extend_from_slice(&n.to_le_bytes()); }
        v4.extend_from_slice(&4u64.to_le_bytes());
        for (eid, ns) in [(2u64, [1u64, 2, 3]), (3, [1, 2, 4]), (4, [1, 3, 4]), (5, [2, 3, 4])] {
            v4.extend_from_slice(&eid.to_le_bytes());
            for n in ns { v4.extend_from_slice(&n.to_le_bytes()); }
        }
        // Block 3: 1 line (dim 1, tag 5, type 1)
        for n in [1i32, 5, 1] { v4.extend_from_slice(&n.to_le_bytes()); }
        v4.extend_from_slice(&1u64.to_le_bytes());
        for n in [6u64, 1, 2] { v4.extend_from_slice(&n.to_le_bytes()); }
        v4.extend_from_slice(b"\n$EndElements\n");

        let m4 = parse_gmsh_msh_bytes(&v4, MeshPreset::Coarser, 35.0).expect("parse v4 binary");
        assert_eq!(m4.domains[0].native_tag, Some(11));
        assert_eq!(m4.domains[0].native_name.as_deref(), Some("V4BinVol"));
        assert_eq!(m4.boundaries[0].native_tag, Some(21));
        assert_eq!(m4.boundaries[0].native_name.as_deref(), Some("V4BinSurf"));
        let native_edges_v4: Vec<_> = m4.topology.edges.iter().filter(|e| e.signature.native_tag == Some(31)).collect();
        assert_eq!(native_edges_v4.len(), 1);
        assert_eq!(native_edges_v4[0].signature.native_name.as_deref(), Some("V4BinCurve"));
        assert!(m4.topology.edges.len() >= 5, "uncovered tetrahedron feature edges must also be preserved");
    }

    #[test]
    fn ungrouped_msh_and_stl_fallback_to_feature_angle_four_level_topology() {
        let msh = parse_gmsh_msh(SAMPLE_MSH2_CUBE, MeshPreset::Coarser, 35.0).expect("parse ungrouped cube");
        assert_eq!(msh.topology.domains.len(), 1);
        assert_eq!(msh.topology.faces.len(), 6, "feature-angle fallback must split cube into 6 faces");
        assert_eq!(msh.topology.edges.len(), 12, "feature-angle fallback must extract 12 edges");
        assert_eq!(msh.topology.vertices.len(), 8, "feature-angle fallback must extract 8 vertices");
        assert!(msh.boundaries.iter().all(|b| b.native_tag.is_none()));
        assert!(msh.topology.edges.iter().all(|e| e.signature.native_tag.is_none()));
    }

    #[test]
    fn msh4_physical_and_untagged_elementary_same_tag_stay_distinct() {
        // Volume 1 has Physical Volume 2 ("PhysVol2"), Volume 2 is untagged elementary tag 2.
        // Surface 1 has Physical Surface 2 ("PhysSurf2"), Surface 2 is untagged elementary tag 2.
        let msh = r#"$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
2
2 2 "PhysSurf2"
3 2 "PhysVol2"
$EndPhysicalNames
$Entities
0 0 2 2
1 0 0 0 1 1 1 1 2 0
2 1 0 0 2 1 1 0 0
1 0 0 0 1 1 1 1 2 0
2 1 0 0 2 1 1 0 0
$EndEntities
$Nodes
2 8 1 8
3 1 0 4
1
2
3
4
0 0 0
1 0 0
0 1 0
0 0 1
3 2 0 4
5
6
7
8
2 0 0
3 0 0
2 1 0
2 0 1
$EndNodes
$Elements
4 10 1 10
2 1 2 4
1 1 2 3
2 1 2 4
3 1 3 4
4 2 3 4
2 2 2 4
5 5 6 7
6 5 6 8
7 5 7 8
8 6 7 8
3 1 4 1
9 1 2 3 4
3 2 4 1
10 5 6 7 8
$EndElements
"#;
        let mesh = parse_gmsh_msh(msh, MeshPreset::Coarser, 35.0).expect("parse mixed msh4");
        assert_eq!(mesh.domains.len(), 2, "physical vol 2 and untagged vol 2 must stay distinct");
        let phys_doms: Vec<_> = mesh.domains.iter().filter(|d| d.native_tag.is_some()).collect();
        let untagged_doms: Vec<_> = mesh.domains.iter().filter(|d| d.native_tag.is_none()).collect();
        assert_eq!(phys_doms.len(), 1);
        assert_eq!(untagged_doms.len(), 1);
        assert_eq!(phys_doms[0].native_tag, Some(2));
        assert_eq!(phys_doms[0].native_name.as_deref(), Some("PhysVol2"));
        assert!(untagged_doms[0].native_name.is_none());

        assert_eq!(mesh.boundaries.len(), 2, "physical surf 2 and untagged surf 2 must stay distinct");
        let phys_bnds: Vec<_> = mesh.boundaries.iter().filter(|b| b.native_tag.is_some()).collect();
        let untagged_bnds: Vec<_> = mesh.boundaries.iter().filter(|b| b.native_tag.is_none()).collect();
        assert_eq!(phys_bnds.len(), 1);
        assert_eq!(untagged_bnds.len(), 1);
        assert_eq!(phys_bnds[0].native_tag, Some(2));
        assert_eq!(phys_bnds[0].native_name.as_deref(), Some("PhysSurf2"));
        assert!(untagged_bnds[0].native_name.is_none());
    }

    #[test]
    fn msh2_untagged_tets_do_not_collide_with_physical_volume_1_and_partial_surfs_preserved() {
        let msh = "\
$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
2
3   1  \"PrimaryVol\"
2  20  \"Bottom Left\"
$EndPhysicalNames
$Nodes
5
1 0 0 0
2 1 0 0
3 0 1 0
4 1 1 0
5 0.5 0.5 1
$EndNodes
$Elements
3
1 4 2 1 1 1 2 3 5
2 4 0 2 4 3 5
3 2 2 20 1 1 2 3
$EndElements
";
        let mesh = parse_gmsh_msh(msh, MeshPreset::Coarser, 35.0).expect("parse partial msh2");
        assert_eq!(mesh.domains.len(), 2, "untagged tet must not merge into Physical Volume(1)");
        let tagged_dom = mesh.domains.iter().find(|d| d.native_tag == Some(1)).expect("PrimaryVol");
        assert_eq!(tagged_dom.native_name.as_deref(), Some("PrimaryVol"));
        let untagged_dom = mesh.domains.iter().find(|d| d.native_tag.is_none()).expect("untagged domain");
        assert!(untagged_dom.native_name.is_none());

        // Single tagged surface triangle preserved with repeated-whitespace name; remaining faces fallback.
        let b20 = mesh.boundaries.iter().find(|b| b.native_tag == Some(20)).expect("Bottom Left");
        assert_eq!(b20.native_name.as_deref(), Some("Bottom Left"));
        assert!(mesh.boundaries.len() > 1, "untagged boundary faces must still be grouped");

        // rebuild_mesh_with_domains with preserve_boundary_tags=true must keep native_tag=20 & domain native_tag=1.
        let orig_doms = mesh.tet_domain.clone();
        let rebuilt = rebuild_mesh_with_domains(mesh, orig_doms, 35.0, true).expect("rebuild");
        assert!(rebuilt.boundaries.iter().any(|b| b.native_tag == Some(20) && b.native_name.as_deref() == Some("Bottom Left")));
        assert!(rebuilt.domains.iter().any(|d| d.native_tag == Some(1) && d.native_name.as_deref() == Some("PrimaryVol")));
    }

    #[test]
    fn msh4_overlapping_physical_groups_preserve_all_memberships() {
        let msh = "\
$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
3
3 10 \"Body\"
2 20 \"Inlet\"
2 30 \"AllWalls\"
$EndPhysicalNames
$Entities
0 0 2 1
1 0 0 0 1 1 0 2 20 30 0
2 0 0 0 1 1 1 1 30 0
1 0 0 0 1 1 1 1 10 0
$EndEntities
$Nodes
1 4 1 4
3 1 0 4
1
2
3
4
0 0 0
1 0 0
0 1 0
0 0 1
$EndNodes
$Elements
3 5 1 5
3 1 4 1
1 1 2 3 4
2 1 2 1
2 1 2 3
2 2 2 3
3 1 2 4
4 2 3 4
5 3 1 4
$EndElements
";
        let mesh = parse_gmsh_msh(msh, MeshPreset::Coarser, 35.0).expect("parse overlapping msh4");
        let sels = mesh.topology.native_group_selections();
        let inlet = sels.iter().find(|s| s.name == "Inlet").expect("Inlet selection");
        let all_walls = sels.iter().find(|s| s.name == "AllWalls").expect("AllWalls selection");
        assert_eq!(inlet.resolved_ids.len(), 1);
        assert_eq!(all_walls.resolved_ids.len(), 2, "AllWalls must include both overlapping surface 1 and surface 2");
        assert!(all_walls.resolved_ids.contains(&inlet.resolved_ids[0]));
    }

    #[test]
    fn parse_physical_names_bytes_survives_invalid_utf8_line() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"$PhysicalNames\n3\n2 10 \"GoodA\"\n2 11 \"\xff\xfe\"\n2 12 \"GoodB\"\n$EndPhysicalNames\n");
        let names = parse_physical_names_bytes(&bytes);
        assert_eq!(names.get(&(2, 10)).map(String::as_str), Some("GoodA"));
        assert_eq!(names.get(&(2, 12)).map(String::as_str), Some("GoodB"));
    }

    #[test]
    fn parse_physical_names_bytes_survives_invalid_utf8_count_line() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"$PhysicalNames\n\xff\xfe\n2 10 \"FirstGroup\"\n2 11 \"SecondGroup\"\n$EndPhysicalNames\n");
        let names = parse_physical_names_bytes(&bytes);
        assert_eq!(names.get(&(2, 10)).map(String::as_str), Some("FirstGroup"));
        assert_eq!(names.get(&(2, 11)).map(String::as_str), Some("SecondGroup"));
    }


    #[test]
    fn msh4_overlapping_curve_partitions_do_not_bleed_secondary_tag() {
        let msh = "\
$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
3
1 10 \"PrimaryCurve\"
1 20 \"SubCurve\"
3 30 \"Vol\"
$EndPhysicalNames
$Entities
0 2 0 1
1 0 0 0 1 0 0 2 10 20 0
2 1 0 0 2 0 0 1 10 0
1 0 0 0 2 1 1 1 30 0
$EndEntities
$Nodes
1 5 1 5
3 1 0 5
1
2
3
4
5
0 0 0
1 0 0
2 0 0
1 1 0
1 0 1
$EndNodes
$Elements
3 4 1 4
1 1 1 1
1 1 2
1 2 1 1
2 2 3
3 1 4 2
3 1 2 4 5
4 2 3 4 5
$EndElements
";
        let mesh = parse_gmsh_msh(msh, MeshPreset::Coarser, 35.0).expect("parse overlapping curves");
        let sels = mesh.topology.native_group_selections();
        let primary = sels.iter().find(|s| s.name == "PrimaryCurve").expect("PrimaryCurve");
        let sub = sels.iter().find(|s| s.name == "SubCurve").expect("SubCurve");
        assert_eq!(primary.resolved_ids.len(), 2, "PrimaryCurve must contain both curve partitions");
        assert_eq!(sub.resolved_ids.len(), 1, "SubCurve must contain only the [10, 20] partition, not the [10]-only segment");
        assert!(primary.resolved_ids.contains(&sub.resolved_ids[0]));
    }

}
