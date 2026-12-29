//! External 3D mesh & CAD importer: Gmsh `.msh` (v2.2 / v4.1 ASCII) and `.stl` (ASCII / Binary),
//! with automatic feature-angle boundary face grouping for applying physics boundary conditions.

use crate::geometry::{classify_normal, Bounds, BoundaryInfo, BIN_LABELS};
use crate::mesh::{BoundaryFace, DomainInfo, MeshData, TetLocator};
use crate::model::MeshPreset;
use glam::DVec3;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::time::Instant;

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
        "msh" => {
            let text = std::str::from_utf8(&bytes)
                .map_err(|_| "当前仅支持 ASCII 格式的 Gmsh .msh 文件（请用 ASCII v2.2 或 v4.1 导出）".to_owned())?;
            parse_gmsh_msh(text, preset, feature_angle_deg)
        }
        "stl" => parse_stl_bytes(&bytes, preset, feature_angle_deg),
        _ => Err(format!(
            "不支持的网格文件格式 '.{ext}'（目前支持 Gmsh .msh 与 .stl）"
        )),
    }
}

/// Parse an ASCII Gmsh `.msh` (version 2.2 or 4.1) into `MeshData`.
pub fn parse_gmsh_msh(
    text: &str,
    preset: MeshPreset,
    feature_angle_deg: f64,
) -> Result<MeshData, String> {
    let t0 = Instant::now();
    let version = detect_msh_version(text)?;
    let (nodes, id_to_idx) = if version.starts_with('4') {
        parse_msh4_nodes(text)?
    } else {
        parse_msh2_nodes(text)?
    };
    if nodes.is_empty() {
        return Err("Gmsh .msh 文件中未找到任何节点".to_owned());
    }
    let (raw_tets, raw_tet_doms, surf_tri_tags) = if version.starts_with('4') {
        parse_msh4_elements(text, &id_to_idx)?
    } else {
        parse_msh2_elements(text, &id_to_idx)?
    };
    if raw_tets.is_empty() {
        return Err("Gmsh .msh 文件中未找到任何 3D 四面体单元（类型 4）".to_owned());
    }
    build_mesh_data(
        nodes,
        raw_tets,
        raw_tet_doms,
        &surf_tri_tags,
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
    build_mesh_data(
        nodes,
        tets,
        tet_doms,
        &empty_tags,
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
    let cos_thresh = feature_angle_deg.clamp(1.0, 89.0).to_radians().cos();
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
) -> Result<(Vec<[u32; 4]>, Vec<u32>, HashMap<[u32; 3], u32>), String> {
    let lines = find_section(text, "$Elements", "$EndElements")
        .ok_or_else(|| "Gmsh v2 .msh 缺少 $Elements 段".to_owned())?;
    if lines.is_empty() {
        return Err("Gmsh $Elements 段为空".to_owned());
    }
    let mut tets = Vec::new();
    let mut tet_doms = Vec::new();
    let mut surf_tags: HashMap<[u32; 3], u32> = HashMap::new();
    let mut dom_remap: HashMap<usize, u32> = HashMap::new();

    for line in &lines[1..] {
        let nums: Vec<usize> = line
            .split_whitespace()
            .filter_map(|s| s.parse().ok())
            .collect();
        if nums.len() < 4 {
            continue;
        }
        let elem_type = nums[1];
        let n_tags = nums[2];
        let tag_start = 3;
        let node_start = tag_start + n_tags;
        let phys_tag = if n_tags > 0 { nums[tag_start] } else { 1 };
        if elem_type == 4 && nums.len() >= node_start + 4 {
            let Some(tet) = map_nodes_4(&nums[node_start..node_start + 4], id_to_idx) else {
                continue;
            };
            let next_id = dom_remap.len() as u32;
            let dom = *dom_remap.entry(phys_tag).or_insert(next_id);
            tets.push(tet);
            tet_doms.push(dom);
        } else if elem_type == 2 && nums.len() >= node_start + 3 {
            if n_tags > 0 && nums[tag_start] > 0 {
                if let Some(tri) = map_nodes_3(&nums[node_start..node_start + 3], id_to_idx) {
                    surf_tags.insert(sorted_tri(tri), nums[tag_start] as u32);
                }
            }
        }
    }
    Ok((tets, tet_doms, surf_tags))
}

/// Parse Gmsh v4 `$Entities` volume records to map elementary `volumeTag -> first physicalTag`.
fn parse_msh4_volume_physical_tags(text: &str) -> HashMap<usize, usize> {
    let mut map = HashMap::new();
    let Some(lines) = find_section(text, "$Entities", "$EndEntities") else {
        return map;
    };
    if lines.is_empty() {
        return map;
    }
    let counts: Vec<usize> = lines[0]
        .split_whitespace()
        .filter_map(|s| s.parse().ok())
        .collect();
    if counts.len() < 4 {
        return map;
    }
    let skip = 1usize
        .saturating_add(counts[0])
        .saturating_add(counts[1])
        .saturating_add(counts[2]);
    let n_vols = counts[3];
    for line in lines.iter().skip(skip).take(n_vols) {
        let toks: Vec<&str> = line.split_whitespace().collect();
        // volumeTag minX minY minZ maxX maxY maxZ numPhysicalTags physicalTag1 ...
        if toks.len() < 8 {
            continue;
        }
        let Ok(vol_tag) = toks[0].parse::<usize>() else {
            continue;
        };
        let Ok(num_phys) = toks[7].parse::<usize>() else {
            continue;
        };
        if num_phys > 0 {
            if let Some(Ok(phys_tag)) = toks.get(8).map(|t| t.parse::<usize>()) {
                map.insert(vol_tag, phys_tag);
            }
        }
    }
    map
}

fn parse_msh4_elements(
    text: &str,
    id_to_idx: &HashMap<usize, u32>,
) -> Result<(Vec<[u32; 4]>, Vec<u32>, HashMap<[u32; 3], u32>), String> {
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
    let vol_to_phys = parse_msh4_volume_physical_tags(text);
    let mut tets = Vec::new();
    let mut tet_raw_keys = Vec::new();
    let mut surf_tags: HashMap<[u32; 3], u32> = HashMap::new();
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
        let entity_tag = bh[1];
        let elem_type = bh[2];
        let count = bh[3];
        if cursor + count > lines.len() {
            return Err("Gmsh v4 单元块数据被截断".to_owned());
        }
        for _ in 0..count {
            let nums: Vec<usize> = lines[cursor]
                .split_whitespace()
                .filter_map(|s| s.parse().ok())
                .collect();
            cursor += 1;
            if elem_type == 4 && nums.len() >= 5 {
                if let Some(tet) = map_nodes_4(&nums[1..5], id_to_idx) {
                    let group_key = match vol_to_phys.get(&entity_tag) {
                        Some(&phys) => (0u8, phys),
                        None => (1u8, entity_tag),
                    };
                    tets.push(tet);
                    tet_raw_keys.push(group_key);
                }
            } else if elem_type == 2 && nums.len() >= 4 {
                if let Some(tri) = map_nodes_3(&nums[1..4], id_to_idx) {
                    surf_tags.insert(sorted_tri(tri), entity_tag.max(1) as u32);
                }
            }
        }
    }
    let mut dom_remap: HashMap<(u8, usize), u32> = HashMap::new();
    if !vol_to_phys.is_empty() {
        // Sort physical-group domains first (preserving Physical Volume(1..N) ordering),
        // while keeping untagged elementary entities in a separate namespace so tags never collide.
        let mut distinct_phys: Vec<(u8, usize)> = tet_raw_keys
            .iter()
            .copied()
            .filter(|(ns, _)| *ns == 0)
            .collect();
        distinct_phys.sort_unstable();
        distinct_phys.dedup();
        for k in distinct_phys {
            let next_id = dom_remap.len() as u32;
            dom_remap.insert(k, next_id);
        }
    }
    let mut tet_doms = Vec::with_capacity(tet_raw_keys.len());
    for k in tet_raw_keys {
        let next_id = dom_remap.len() as u32;
        let dom = *dom_remap.entry(k).or_insert(next_id);
        tet_doms.push(dom);
    }
    Ok((tets, tet_doms, surf_tags))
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

fn build_mesh_data(
    nodes: Vec<[f64; 3]>,
    mut tets: Vec<[u32; 4]>,
    tet_domain: Vec<u32>,
    surf_tri_tags: &HashMap<[u32; 3], u32>,
    preset: MeshPreset,
    feature_angle_deg: f64,
    t0: Instant,
) -> Result<MeshData, String> {
    // Orient every tetrahedron positively and filter degenerate ones.
    let mut clean_tets = Vec::with_capacity(tets.len());
    let mut clean_doms = Vec::with_capacity(tet_domain.len());
    for (tet, dom) in tets.drain(..).zip(tet_domain) {
        let mut t = tet;
        let det = tet_det(&nodes, t);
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

    let mut bmin = DVec3::splat(f64::INFINITY);
    let mut bmax = DVec3::splat(f64::NEG_INFINITY);
    for p in &nodes {
        let v = DVec3::new(p[0], p[1], p[2]);
        bmin = bmin.min(v);
        bmax = bmax.max(v);
    }
    let bbox = Bounds { min: bmin, max: bmax };
    let n_domains = (*clean_doms.iter().max().unwrap_or(&0) as usize) + 1;
    let domains = build_domain_infos(&nodes, &clean_tets, &clean_doms, n_domains);

    let mut boundary_faces = extract_boundary_faces(&nodes, &clean_tets, &clean_doms);
    let boundaries = if !surf_tri_tags.is_empty()
        && boundary_faces
            .iter()
            .all(|f| surf_tri_tags.contains_key(&sorted_tri(f.tri)))
    {
        assign_physical_surface_tags(&nodes, &mut boundary_faces, surf_tri_tags)
    } else {
        group_boundary_faces_by_feature_angle(&nodes, &mut boundary_faces, feature_angle_deg)
    };

    let edges = collect_unique_edges(&boundary_faces);
    let locator = TetLocator::build(&nodes, &clean_tets, bbox);
    let contact_tol = ((bbox.max - bbox.min).length() * 1e-4).max(1e-7);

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
    })
}

fn build_domain_infos(
    nodes: &[[f64; 3]],
    tets: &[[u32; 4]],
    tet_domain: &[u32],
    n_domains: usize,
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
            DomainInfo {
                index: di,
                name: format!("导入域 {}", di + 1),
                material: 0,
                node_offset: dnodes.first().copied().unwrap_or(0),
                node_count: dnodes.len() as u32,
                nodes: dnodes,
                bbox: db,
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
) -> Vec<BoundaryInfo> {
    let mut tag_remap: HashMap<(u32, u32), u32> = HashMap::new();
    let mut stats: HashMap<u32, (usize, f64, DVec3)> = HashMap::new();
    let mut next_bid = 1u32;

    for f in faces.iter_mut() {
        let raw_tag = surf_tri_tags.get(&sorted_tri(f.tri)).copied().unwrap_or(1);
        let bid = *tag_remap.entry((f.domain, raw_tag)).or_insert_with(|| {
            let id = next_bid;
            next_bid += 1;
            id
        });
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
    ids.into_iter()
        .map(|bid| {
            let (dom, area, nsum) = stats[&bid];
            let avg_n = if nsum.length_squared() > 1e-24 {
                nsum.normalize()
            } else {
                DVec3::Z
            };
            let bin = classify_normal(avg_n);
            let dir_lbl = BIN_LABELS[bin.min(5)];
            BoundaryInfo {
                id: bid,
                domain: dom,
                bin,
                name: format!("物理面 {bid} ({dir_lbl})"),
                area,
            }
        })
        .collect()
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
}
