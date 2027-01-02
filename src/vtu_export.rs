//! Native VTK XML UnstructuredGrid (`.vtu`) and ParaView Collection (`.pvd`)
//! exporter for internal FEM solutions.

use crate::fem::CaseSolution;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn append_scalar_array(buf: &mut String, name: &str, values: &[f64]) -> Result<(), String> {
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("导出 VTU 失败：场 '{name}' 在节点 #{i} 处包含非有限数值 ({v})"));
        }
    }
    let _ = writeln!(
        buf,
        "        <DataArray type=\"Float64\" Name=\"{}\" NumberOfComponents=\"1\" format=\"ascii\">",
        xml_escape(name)
    );
    buf.push_str("          ");
    for (i, &v) in values.iter().enumerate() {
        if i > 0 {
            buf.push(if i % 8 == 0 { '\n' } else { ' ' });
            if i % 8 == 0 {
                buf.push_str("          ");
            }
        }
        let _ = write!(buf, "{v:.8e}");
    }
    buf.push_str("\n        </DataArray>\n");
    Ok(())
}

fn append_vector_array(buf: &mut String, name: &str, vectors: &[[f64; 3]]) -> Result<(), String> {
    for (i, v) in vectors.iter().enumerate() {
        if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
            return Err(format!("导出 VTU 失败：矢量场 '{name}' 在节点 #{i} 处包含非有限数值"));
        }
    }
    let _ = writeln!(
        buf,
        "        <DataArray type=\"Float64\" Name=\"{}\" NumberOfComponents=\"3\" format=\"ascii\">",
        xml_escape(name)
    );
    for v in vectors {
        let _ = writeln!(buf, "          {:.8e} {:.8e} {:.8e}", v[0], v[1], v[2]);
    }
    buf.push_str("        </DataArray>\n");
    Ok(())
}

/// Build the ASCII XML `.vtu` payload for a single solved case.
pub fn build_case_vtu_string(case: &CaseSolution) -> Result<String, String> {
    let mesh = &case.mesh;
    let n_pts = mesh.nodes.len();
    let n_cells = mesh.tets.len();
    if n_pts == 0 || n_cells == 0 {
        return Err("网格为空，无法导出 VTU 文件".to_owned());
    }
    let res = &case.result;
    if res.values.len() != n_pts {
        return Err(format!(
            "结果节点数 ({}) 与网格节点数 ({}) 不一致，无法导出 VTU",
            res.values.len(),
            n_pts
        ));
    }

    let mut out = String::with_capacity(n_pts * 64 + n_cells * 48);
    out.push_str("<?xml version=\"1.0\"?>\n");
    out.push_str("<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
    out.push_str("  <UnstructuredGrid>\n");
    let _ = writeln!(
        out,
        "    <Piece NumberOfPoints=\"{n_pts}\" NumberOfCells=\"{n_cells}\">"
    );

    // PointData
    let primary_name = if res.field.trim().is_empty() {
        "Primary"
    } else {
        res.field.as_str()
    };
    let _ = writeln!(
        out,
        "      <PointData Scalars=\"{}\">",
        xml_escape(primary_name)
    );
    append_scalar_array(&mut out, primary_name, &res.values)?;

    if let Some(sec) = &res.secondary_values {
        if sec.len() == n_pts {
            append_scalar_array(&mut out, "ElectricPotential", sec)?;
        }
    }
    if let Some(temp) = &res.temperature {
        if temp.len() == n_pts {
            append_scalar_array(&mut out, "Temperature", temp)?;
        }
    }
    if let Some(disp) = &res.displacement {
        if disp.len() == n_pts {
            append_vector_array(&mut out, "Displacement", disp)?;
        }
    }
    if let Some(disp_im) = &res.displacement_imag {
        if disp_im.len() == n_pts {
            append_vector_array(&mut out, "DisplacementImag", disp_im)?;
        }
    }
    if let Some(vm) = &res.von_mises {
        if vm.len() == n_pts {
            append_scalar_array(&mut out, "VonMisesStress", vm)?;
        }
    }
    if let Some(ep) = &res.plastic_strain {
        if ep.len() == n_pts {
            append_scalar_array(&mut out, "PlasticStrain", ep)?;
        }
    }
    if let Some(rho) = &res.topology_density {
        if rho.len() == n_pts {
            append_scalar_array(&mut out, "TopologyDensity", rho)?;
        }
    }
    if let Some(vel) = &res.velocity {
        if vel.len() == n_pts {
            append_vector_array(&mut out, "Velocity", vel)?;
        }
    }
    if let Some(p) = &res.pressure {
        if p.len() == n_pts {
            append_scalar_array(&mut out, "Pressure", p)?;
        }
    }
    out.push_str("      </PointData>\n");

    // CellData: domain id per tetrahedron
    out.push_str("      <CellData Scalars=\"DomainId\">\n");
    out.push_str("        <DataArray type=\"Int32\" Name=\"DomainId\" format=\"ascii\">\n");
    out.push_str("          ");
    for (i, &dom) in mesh.tet_domain.iter().enumerate() {
        if i > 0 {
            out.push(if i % 16 == 0 { '\n' } else { ' ' });
            if i % 16 == 0 {
                out.push_str("          ");
            }
        }
        let _ = write!(out, "{dom}");
    }
    out.push_str("\n        </DataArray>\n");
    out.push_str("      </CellData>\n");

    // Points (full f64 round-trip precision so large translated coordinates never collapse)
    out.push_str("      <Points>\n");
    out.push_str("        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n");
    for p in &mesh.nodes {
        let _ = writeln!(out, "          {} {} {}", p[0], p[1], p[2]);
    }
    out.push_str("        </DataArray>\n");
    out.push_str("      </Points>\n");

    // Cells (VTK_TETRA = 10)
    out.push_str("      <Cells>\n");
    out.push_str("        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n");
    for tet in &mesh.tets {
        let _ = writeln!(out, "          {} {} {} {}", tet[0], tet[1], tet[2], tet[3]);
    }
    out.push_str("        </DataArray>\n");
    out.push_str("        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n");
    out.push_str("          ");
    for i in 0..n_cells {
        if i > 0 {
            out.push(if i % 16 == 0 { '\n' } else { ' ' });
            if i % 16 == 0 {
                out.push_str("          ");
            }
        }
        let _ = write!(out, "{}", (i + 1) * 4);
    }
    out.push_str("\n        </DataArray>\n");
    out.push_str("        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n");
    out.push_str("          ");
    for i in 0..n_cells {
        if i > 0 {
            out.push(if i % 24 == 0 { '\n' } else { ' ' });
            if i % 24 == 0 {
                out.push_str("          ");
            }
        }
        out.push_str("10");
    }
    out.push_str("\n        </DataArray>\n");
    out.push_str("      </Cells>\n");

    out.push_str("    </Piece>\n");
    out.push_str("  </UnstructuredGrid>\n");
    out.push_str("</VTKFile>\n");
    Ok(out)
}

/// Export a single solved case to a `.vtu` file.
pub fn export_case_vtu(path: &Path, case: &CaseSolution) -> Result<(), String> {
    let xml = build_case_vtu_string(case)?;
    std::fs::write(path, xml).map_err(|e| format!("写入 VTU 文件失败 ({}): {e}", path.display()))
}

/// Export a multi-case solution (transient, parametric sweep, modal, frequency, buckling)
/// as a `.pvd` ParaView collection plus per-case `.vtu` files in `dir`.
pub fn export_solution_pvd(
    dir: &Path,
    stem: &str,
    cases: &[Arc<CaseSolution>],
) -> Result<PathBuf, String> {
    if cases.is_empty() {
        return Err("没有可导出的求解工况".to_owned());
    }
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("创建导出目录失败 ({}): {e}", dir.display()))?;
    let mut safe_stem: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    if safe_stem.is_empty() {
        safe_stem = "solution".to_owned();
    } else if safe_stem != stem {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in stem.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        safe_stem = format!("{safe_stem}_{:08x}", h as u32);
    }

    static PVD_GEN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = PVD_GEN_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let gen_tag = nanos ^ ((std::process::id() as u64) << 16) ^ seq;

    let mut pvd = String::new();
    pvd.push_str("<?xml version=\"1.0\"?>\n");
    pvd.push_str("<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
    pvd.push_str("  <Collection>\n");
    let mut created_vtus: Vec<PathBuf> = Vec::with_capacity(cases.len());
    for (idx, case) in cases.iter().enumerate() {
        let vtu_name = format!("{safe_stem}_{gen_tag:x}_{idx:04}.vtu");
        let vtu_path = dir.join(&vtu_name);
        if let Err(e) = export_case_vtu(&vtu_path, case) {
            for p in &created_vtus {
                let _ = std::fs::remove_file(p);
            }
            let _ = std::fs::remove_file(&vtu_path);
            return Err(e);
        }
        created_vtus.push(vtu_path);
        let ts = if case.param_values.len() > 1 {
            idx as f64
        } else {
            case.param_value
                .or(case.result.frequency_hz)
                .or(case.result.eigenfrequency_hz)
                .or(case.result.buckling_factor)
                .unwrap_or(idx as f64)
        };
        let _ = writeln!(
            pvd,
            "    <DataSet timestep=\"{ts}\" group=\"\" part=\"0\" file=\"{}\"/>",
            xml_escape(&vtu_name)
        );
    }
    pvd.push_str("  </Collection>\n");
    pvd.push_str("</VTKFile>\n");

    let pvd_path = dir.join(format!("{safe_stem}.pvd"));
    let prev_owned_vtus: Vec<PathBuf> = std::fs::read_to_string(&pvd_path)
        .ok()
        .map(|old_xml| {
            let prefix = format!("{safe_stem}_");
            old_xml
                .lines()
                .filter_map(|line| {
                    let pos = line.find("file=\"")?;
                    let rest = &line[pos + 6..];
                    let end = rest.find('"')?;
                    let fname = &rest[..end];
                    // Only clean up exporter-owned `{safe_stem}_{hex}_{idx:04}.vtu` in `dir`
                    if fname.contains('/') || fname.contains('\\') || !fname.ends_with(".vtu") {
                        return None;
                    }
                    let inner = fname.strip_prefix(&prefix)?.strip_suffix(".vtu")?;
                    let (hex_part, idx_part) = inner.rsplit_once('_')?;
                    if !hex_part.is_empty()
                        && hex_part.chars().all(|c| c.is_ascii_hexdigit())
                        && idx_part.len() == 4
                        && idx_part.chars().all(|c| c.is_ascii_digit())
                    {
                        Some(dir.join(fname))
                    } else {
                        None
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let tmp_pvd = dir.join(format!(".{safe_stem}.pvd.tmp.{gen_tag:x}"));
    if let Err(e) = std::fs::write(&tmp_pvd, pvd) {
        for p in &created_vtus {
            let _ = std::fs::remove_file(p);
        }
        return Err(format!("写入 PVD 临时文件失败 ({}): {e}", tmp_pvd.display()));
    }
    if let Err(e) = std::fs::rename(&tmp_pvd, &pvd_path) {
        let _ = std::fs::remove_file(&tmp_pvd);
        for p in &created_vtus {
            let _ = std::fs::remove_file(p);
        }
        return Err(format!("提交 PVD 索引文件失败 ({}): {e}", pvd_path.display()));
    }
    for old_vtu in prev_owned_vtus {
        if !created_vtus.contains(&old_vtu) {
            let _ = std::fs::remove_file(old_vtu);
        }
    }
    Ok(pvd_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fem::{run_study, SolverMsg};
    use crate::model::{MeshPreset, Project};
    use std::sync::{atomic::AtomicBool, Arc};

    #[test]
    fn vtu_and_pvd_export_roundtrip_and_vtu_reader_compatibility() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        let (tx, rx) = std::sync::mpsc::channel();
        run_study(p, tx, Arc::new(AtomicBool::new(false)));
        let mut cases = Vec::new();
        for msg in rx {
            if let SolverMsg::CaseDone { solution, .. } = msg {
                cases.push(solution);
            } else if let SolverMsg::Failed { message } = msg {
                panic!("demo study failed: {message}");
            }
        }
        assert_eq!(cases.len(), 1);
        let case = &cases[0];

        let dir = std::env::temp_dir().join(format!("pc_vtu_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let vtu_path = dir.join("case_0.vtu");
        export_case_vtu(&vtu_path, case).unwrap();
        let xml = std::fs::read_to_string(&vtu_path).unwrap();
        assert!(xml.contains("<VTKFile type=\"UnstructuredGrid\""));
        let types_marker = "Name=\"types\" format=\"ascii\">";
        let t_start = xml.find(types_marker).expect("missing types DataArray") + types_marker.len();
        let t_end = xml[t_start..].find("</DataArray>").expect("unterminated types DataArray") + t_start;
        let types_tokens: Vec<&str> = xml[t_start..t_end].split_whitespace().collect();
        assert_eq!(types_tokens.len(), case.mesh.tets.len());
        assert!(types_tokens.iter().all(|&t| t == "10"));

        let n_nodes = case.mesh.nodes.len();
        let read_back = crate::sif::read_vtu_scalar(&vtu_path, &case.result.field, n_nodes)
            .or_else(|_| crate::sif::read_vtu_scalar(&vtu_path, "Temperature", n_nodes))
            .unwrap();
        assert_eq!(read_back.len(), case.result.values.len());
        let max_err = read_back
            .iter()
            .zip(case.result.values.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-4, "VTU round-trip mismatch: {max_err}");

        let pvd_path = export_solution_pvd(&dir, "series", &cases).unwrap();
        let pvd_xml = std::fs::read_to_string(&pvd_path).unwrap();
        assert!(pvd_xml.contains("<VTKFile type=\"Collection\""));
        assert!(pvd_xml.contains("series_") && pvd_xml.contains("_0000.vtu"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vtu_preserves_translated_mesh_coordinate_precision() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.geometry[0].position = ["500000.0".to_owned(), "0".to_owned(), "0".to_owned()];
        p.geometry[0].kind = crate::model::GeometryKind::Box {
            width: "0.001".to_owned(),
            depth: "0.001".to_owned(),
            height: "0.001".to_owned(),
        };
        let (tx, rx) = std::sync::mpsc::channel();
        run_study(p, tx, Arc::new(AtomicBool::new(false)));
        let case = rx
            .into_iter()
            .find_map(|m| match m {
                SolverMsg::CaseDone { solution, .. } => Some(solution),
                SolverMsg::Failed { message } => panic!("translated study failed: {message}"),
                _ => None,
            })
            .expect("missing case");
        let xml = build_case_vtu_string(&case).unwrap();
        let pts_start = xml.find("<Points>").unwrap();
        let pts_end = xml.find("</Points>").unwrap();
        let pts_block = &xml[pts_start..pts_end];
        let mut distinct_x = std::collections::BTreeSet::new();
        for line in pts_block.lines() {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() == 3 && cols[0].parse::<f64>().is_ok() {
                distinct_x.insert(cols[0].to_owned());
            }
        }
        assert!(
            distinct_x.len() >= 2,
            "translated mesh X coordinates collapsed in VTU: {distinct_x:?}"
        );
    }

    #[test]
    fn pvd_multidimensional_sweep_has_distinct_timesteps() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        let (tx, rx) = std::sync::mpsc::channel();
        run_study(p, tx, Arc::new(AtomicBool::new(false)));
        let base_case = rx
            .into_iter()
            .find_map(|m| match m {
                SolverMsg::CaseDone { solution, .. } => Some(solution),
                SolverMsg::Failed { message } => panic!("study failed: {message}"),
                _ => None,
            })
            .expect("missing case");

        let combos = [(10.0, 290.0), (10.0, 310.0), (20.0, 290.0), (20.0, 310.0)];
        let cases: Vec<Arc<CaseSolution>> = combos
            .iter()
            .map(|&(h, t)| {
                let mut c = (*base_case).clone();
                c.param_value = Some(h);
                c.param_values = vec![("h_conv".to_owned(), h), ("T_amb".to_owned(), t)];
                c.case_label = crate::model::format_param_tuple_label(&c.param_values);
                Arc::new(c)
            })
            .collect();

        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("test_scratch")
            .join(format!(
                "pcraft_pvd_multi_{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        let pvd_path = export_solution_pvd(&dir, "multi", &cases).unwrap();
        let xml = std::fs::read_to_string(&pvd_path).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        for step in ["timestep=\"0\"", "timestep=\"1\"", "timestep=\"2\"", "timestep=\"3\""] {
            assert!(xml.contains(step), "missing {step} in PVD:\n{xml}");
        }
    }
}
