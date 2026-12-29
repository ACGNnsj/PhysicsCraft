//! Post-processing: colormaps, slice-plane mesh generation, probes, cut lines,
//! CSV and legacy VTK export.

use crate::expr;
use crate::fem::{CaseSolution, FieldResult};
use crate::geometry::{Bounds, ResolvedFeature, SurfaceTri};
use crate::mesh::{boundary_face_outward_normals, coplanar_triangle_overlap, triangle_barycentric, MeshData, UniformGrid3D};
use crate::model::{
    ClipAxis, ColormapKind, CutLineDef, DatasetDef, DatasetKind, DerivedValueDef,
    DerivedValueKind, DisplayMode, PhysicsKind, PlotGroupKind, PlotQuantity, ProbeDef, Project,
    ResultsConfig, EPS0,
};
use glam::DVec3;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

/// CPU colormaps matching the WGSL shader (display-space sRGB values).
///
/// `Viridis` and `Rainbow` are 33-stop resamples (`t = i/32`) of the real
/// COMSOL colormap tables shipped in the installation:
/// - `data/colortables/Viridis.txt` — 256 uniform RGB rows;
/// - `data/colortables/Rainbow.txt` — 43 RGB rows whose 4th column is the
///   relative interval width (widths sum to 1.0; the last row is terminal).
///
/// `Jet` is not part of COMSOL's table set and stays a classic six-stop jet.
/// Keep these tables in sync with `VIRIDIS_MAP` / `RAINBOW_MAP` in
/// `viewport.wgsl`.
pub const VIRIDIS_STOPS: [[f32; 3]; 33] = [
    [0.26700, 0.00487, 0.32942],
    [0.27699, 0.05015, 0.37554],
    [0.28230, 0.09462, 0.41702],
    [0.28290, 0.13545, 0.45303],
    [0.27892, 0.17488, 0.48297],
    [0.27079, 0.21332, 0.50664],
    [0.25927, 0.25067, 0.52438],
    [0.24537, 0.28670, 0.53697],
    [0.23022, 0.32130, 0.54549],
    [0.21484, 0.35447, 0.55103],
    [0.20000, 0.38638, 0.55453],
    [0.18613, 0.41726, 0.55668],
    [0.17330, 0.44739, 0.55785],
    [0.16127, 0.47704, 0.55813],
    [0.14967, 0.50644, 0.55733],
    [0.13842, 0.53577, 0.55509],
    [0.12815, 0.56511, 0.55089],
    [0.12087, 0.59447, 0.54416],
    [0.12032, 0.62377, 0.53431],
    [0.13096, 0.65286, 0.52082],
    [0.15538, 0.68154, 0.50324],
    [0.19297, 0.70956, 0.48123],
    [0.24147, 0.73663, 0.45454],
    [0.29864, 0.76244, 0.42302],
    [0.36286, 0.78670, 0.38659],
    [0.43299, 0.80906, 0.34527],
    [0.50809, 0.82923, 0.29922],
    [0.58727, 0.84698, 0.24887],
    [0.66936, 0.86222, 0.19544],
    [0.75287, 0.87509, 0.14265],
    [0.83591, 0.88611, 0.10246],
    [0.91655, 0.89613, 0.10082],
    [0.99325, 0.90616, 0.14394],
];
pub const RAINBOW_STOPS: [[f32; 3]; 33] = [
    [0.10010, 0.09980, 0.50040],
    [0.12489, 0.12540, 0.62440],
    [0.14928, 0.15213, 0.74648],
    [0.16966, 0.19093, 0.84841],
    [0.18481, 0.24563, 0.92404],
    [0.19460, 0.31610, 0.97313],
    [0.19928, 0.40216, 0.99632],
    [0.19984, 0.50042, 0.99924],
    [0.19988, 0.60016, 0.99977],
    [0.20023, 0.69958, 0.99943],
    [0.20191, 0.79716, 0.99645],
    [0.21496, 0.87864, 0.97335],
    [0.24348, 0.93935, 0.92415],
    [0.28938, 0.97853, 0.84824],
    [0.35322, 0.99704, 0.74640],
    [0.43237, 0.99995, 0.62508],
    [0.51981, 1.00000, 0.50000],
    [0.61299, 1.00000, 0.37492],
    [0.70827, 0.99678, 0.25328],
    [0.79110, 0.97364, 0.15140],
    [0.85392, 0.92384, 0.07630],
    [0.89618, 0.84806, 0.02706],
    [0.91669, 0.74640, 0.00375],
    [0.91952, 0.62450, 0.00064],
    [0.91995, 0.49984, 0.00029],
    [0.92005, 0.37532, 0.00000],
    [0.91662, 0.25374, 0.00000],
    [0.89540, 0.15187, 0.00000],
    [0.85018, 0.07594, 0.00000],
    [0.78062, 0.02667, 0.00000],
    [0.68685, 0.00348, 0.00000],
    [0.57451, 0.00075, 0.00000],
    [0.46040, 0.00000, 0.00000],
];
const JET_STOPS: [[f32; 3]; 6] = [
    [0.0, 0.0, 0.5],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.5, 0.0, 0.0],
];

pub fn colormap_rgb(kind: ColormapKind, t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    let stops: &[[f32; 3]] = match kind {
        ColormapKind::Viridis => &VIRIDIS_STOPS,
        ColormapKind::Rainbow => &RAINBOW_STOPS,
        ColormapKind::Jet => &JET_STOPS,
    };
    let x = t * (stops.len() - 1) as f32;
    let i = (x.floor() as usize).min(stops.len() - 2);
    let f = (x - i as f32).clamp(0.0, 1.0);
    let a = stops[i];
    let b = stops[i + 1];
    [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]
}

/// World-space coordinate of the slice plane along `axis`.
pub fn slice_plane_coord(bbox: Bounds, axis: ClipAxis, offset: f32) -> f64 {
    let c = bbox.center();
    let ext = bbox.extents();
    let ai = axis.index();
    c[ai] + offset.clamp(-1.0, 1.0) as f64 * ext[ai] * 0.5
}

/// Build a planar slice contour mesh through the FEM domain.
/// Triangles carry `boundary_id == 0` (slice marker) and interpolated scalars.
pub fn build_slice_tris(
    mesh: &MeshData,
    values: &[f64],
    axis: ClipAxis,
    offset: f32,
) -> Vec<SurfaceTri> {
    if values.len() != mesh.nodes.len() {
        return Vec::new();
    }
    let bbox = mesh.bbox;
    let center = bbox.center();
    let ext = bbox.extents();
    if ext.min_element() <= 0.0 {
        return Vec::new();
    }
    let ai = axis.index();
    // Cyclic (u, v) so that u x v = +axis_unit.
    let (u, v) = match axis {
        ClipAxis::X => (1usize, 2usize),
        ClipAxis::Y => (2usize, 0usize),
        ClipAxis::Z => (0usize, 1usize),
    };
    let plane_coord = slice_plane_coord(bbox, axis, offset);
    let res = 64usize;
    let mut grid_pts = vec![[0.0f64; 3]; (res + 1) * (res + 1)];
    let mut grid_vals: Vec<Option<f64>> = vec![None; (res + 1) * (res + 1)];
    for iu in 0..=res {
        for iv in 0..=res {
            let mut p = center;
            p[ai] = plane_coord;
            p[u] = bbox.min[u] + ext[u] * iu as f64 / res as f64;
            p[v] = bbox.min[v] + ext[v] * iv as f64 / res as f64;
            let idx = iu * (res + 1) + iv;
            grid_pts[idx] = [p.x, p.y, p.z];
            grid_vals[idx] = mesh.interpolate(values, p);
        }
    }
    let mut n = [0.0f32; 3];
    n[ai] = 1.0;
    let mut out = Vec::new();
    for iu in 0..res {
        for iv in 0..res {
            let i00 = iu * (res + 1) + iv;
            let i10 = (iu + 1) * (res + 1) + iv;
            let i01 = iu * (res + 1) + (iv + 1);
            let i11 = (iu + 1) * (res + 1) + (iv + 1);
            let (Some(v00), Some(v10), Some(v01), Some(v11)) =
                (grid_vals[i00], grid_vals[i10], grid_vals[i01], grid_vals[i11])
            else {
                continue;
            };
            let p00 = grid_pts[i00].map(|x| x as f32);
            let p10 = grid_pts[i10].map(|x| x as f32);
            let p01 = grid_pts[i01].map(|x| x as f32);
            let p11 = grid_pts[i11].map(|x| x as f32);
            out.push(SurfaceTri {
                p: [p00, p10, p11],
                n: [n; 3],
                boundary_id: 0,
                domain: 0,
                color: [0.75, 0.78, 0.82],
                scalar: [v00 as f32, v10 as f32, v11 as f32],
            });
            out.push(SurfaceTri {
                p: [p00, p11, p01],
                n: [n; 3],
                boundary_id: 0,
                domain: 0,
                color: [0.75, 0.78, 0.82],
                scalar: [v00 as f32, v11 as f32, v01 as f32],
            });
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct ProbeEval {
    pub name: String,
    pub point: Option<DVec3>,
    pub value: Option<f64>,
    pub message: Option<String>,
}

pub fn evaluate_probes(
    probes: &[ProbeDef],
    params: &HashMap<String, f64>,
    mesh: Option<&MeshData>,
    values: Option<&[f64]>,
) -> Vec<ProbeEval> {
    let mut out = Vec::with_capacity(probes.len());
    for (i, probe) in probes.iter().enumerate() {
        let name = if probe.name.trim().is_empty() {
            format!("探针 {}", i + 1)
        } else {
            probe.name.trim().to_owned()
        };
        let coords = [&probe.x, &probe.y, &probe.z];
        let mut xyz = [0.0f64; 3];
        let mut err: Option<String> = None;
        for k in 0..3 {
            match expr::eval(coords[k], params) {
                Ok(v) => xyz[k] = v,
                Err(e) => {
                    err = Some(format!("坐标 {}: {e}", ["x", "y", "z"][k]));
                    break;
                }
            }
        }
        if let Some(e) = err {
            out.push(ProbeEval { name, point: None, value: None, message: Some(e) });
            continue;
        }
        let point = DVec3::new(xyz[0], xyz[1], xyz[2]);
        match (mesh, values) {
            (Some(m), Some(vals)) => match m.interpolate(vals, point) {
                Some(v) => out.push(ProbeEval { name, point: Some(point), value: Some(v), message: None }),
                None => out.push(ProbeEval {
                    name,
                    point: Some(point),
                    value: None,
                    message: Some("该点位于几何域之外".to_owned()),
                }),
            },
            _ => out.push(ProbeEval {
                name,
                point: Some(point),
                value: None,
                message: Some("尚未求解".to_owned()),
            }),
        }
    }
    out
}

#[derive(Clone, Debug, Default)]
pub struct CutLineResult {
    pub points: Vec<[f64; 2]>,
    pub start: Option<DVec3>,
    pub end: Option<DVec3>,
    pub length: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub message: Option<String>,
}

pub fn compute_cut_line(
    def: &CutLineDef,
    params: &HashMap<String, f64>,
    mesh: Option<&MeshData>,
    values: Option<&[f64]>,
) -> CutLineResult {
    let mut out = CutLineResult::default();
    let mut s = DVec3::ZERO;
    let mut e = DVec3::ZERO;
    for k in 0..3 {
        match expr::eval(&def.start[k], params) {
            Ok(v) => {
                if k == 0 { s.x = v } else if k == 1 { s.y = v } else { s.z = v }
            }
            Err(err) => {
                out.message = Some(format!("起点 {}: {err}", ["x", "y", "z"][k]));
                return out;
            }
        }
        match expr::eval(&def.end[k], params) {
            Ok(v) => {
                if k == 0 { e.x = v } else if k == 1 { e.y = v } else { e.z = v }
            }
            Err(err) => {
                out.message = Some(format!("终点 {}: {err}", ["x", "y", "z"][k]));
                return out;
            }
        }
    }
    out.start = Some(s);
    out.end = Some(e);
    out.length = (e - s).length();
    let (Some(mesh), Some(vals)) = (mesh, values) else {
        out.message = Some("尚未求解，计算后显示剖线数据".to_owned());
        return out;
    };
    let samples = def.samples.clamp(2, 1000) as usize;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for i in 0..samples {
        let t = i as f64 / (samples - 1) as f64;
        let p = s.lerp(e, t);
        if let Some(v) = mesh.interpolate(vals, p) {
            out.points.push([t * out.length, v]);
            min = min.min(v);
            max = max.max(v);
        }
    }
    if out.points.is_empty() {
        out.message = Some("剖线没有穿过几何域（请检查起点/终点）".to_owned());
    } else {
        out.min = Some(min);
        out.max = Some(max);
    }
    out
}

pub fn fmt_smart(v: f64) -> String {
    if !v.is_finite() {
        return "—".to_owned();
    }
    let a = v.abs();
    if a == 0.0 {
        "0".to_owned()
    } else if (1e-3..1e5).contains(&a) {
        let s = format!("{v:.4}");
        let s = s.trim_end_matches('0').trim_end_matches('.').to_owned();
        if s == "-0" { "0".to_owned() } else { s }
    } else {
        format!("{v:.4e}")
    }
}

fn ensure_parent(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("无法创建输出目录: {e}"))?;
        }
    }
    Ok(())
}

/// Export nodal field values to CSV (x, y, z, value).
pub fn export_field_csv(path: &Path, mesh: &MeshData, result: &FieldResult) -> Result<(), String> {
    ensure_parent(path)?;
    let mut file = std::fs::File::create(path).map_err(|e| format!("无法创建 CSV 文件: {e}"))?;
    writeln!(file, "# Multiphysics Workbench 节点场结果").map_err(io_err)?;
    writeln!(file, "# field: {} {} [{}]", result.field_name, result.field, result.unit).map_err(io_err)?;
    writeln!(file, "# nodes: {}", mesh.nodes.len()).map_err(io_err)?;
    writeln!(file, "x,y,z,{}_{}", result.field, result.unit).map_err(io_err)?;
    for (p, v) in mesh.nodes.iter().zip(result.values.iter()) {
        writeln!(file, "{:.9e},{:.9e},{:.9e},{:.9e}", p[0], p[1], p[2], v).map_err(io_err)?;
    }
    Ok(())
}

/// Export a cut-line profile to CSV (arc length in metres, value).
pub fn export_cutline_csv(path: &Path, cut: &CutLineResult, unit: &str) -> Result<(), String> {
    ensure_parent(path)?;
    let mut file = std::fs::File::create(path).map_err(|e| format!("无法创建 CSV 文件: {e}"))?;
    writeln!(file, "# 1D cut line profile").map_err(io_err)?;
    writeln!(file, "arc_length_m,value_{unit}").map_err(io_err)?;
    for [s, v] in &cut.points {
        writeln!(file, "{s:.9e},{v:.9e}").map_err(io_err)?;
    }
    Ok(())
}

/// Export the active mesh and nodal field as legacy ASCII VTK.
pub fn export_vtk(path: &Path, mesh: &MeshData, result: &FieldResult) -> Result<(), String> {
    ensure_parent(path)?;
    let mut file = std::fs::File::create(path).map_err(|e| format!("无法创建 VTK 文件: {e}"))?;
    writeln!(file, "# vtk DataFile Version 3.0").map_err(io_err)?;
    writeln!(file, "Multiphysics Workbench - {} {}", result.field_name, result.field).map_err(io_err)?;
    writeln!(file, "ASCII").map_err(io_err)?;
    writeln!(file, "DATASET UNSTRUCTURED_GRID").map_err(io_err)?;
    writeln!(file, "POINTS {} double", mesh.nodes.len()).map_err(io_err)?;
    for p in &mesh.nodes {
        writeln!(file, "{:.9e} {:.9e} {:.9e}", p[0], p[1], p[2]).map_err(io_err)?;
    }
    writeln!(file, "CELLS {} {}", mesh.tets.len(), mesh.tets.len() * 5).map_err(io_err)?;
    for t in &mesh.tets {
        writeln!(file, "4 {} {} {} {}", t[0], t[1], t[2], t[3]).map_err(io_err)?;
    }
    writeln!(file, "CELL_TYPES {}", mesh.tets.len()).map_err(io_err)?;
    for _ in &mesh.tets {
        writeln!(file, "10").map_err(io_err)?;
    }
    writeln!(file, "POINT_DATA {}", mesh.nodes.len()).map_err(io_err)?;
    writeln!(file, "SCALARS {} double 1", result.field).map_err(io_err)?;
    writeln!(file, "LOOKUP_TABLE default").map_err(io_err)?;
    for v in &result.values {
        writeln!(file, "{:.9e}", v).map_err(io_err)?;
    }
    if let Some(pres) = result.pressure.as_deref() {
        writeln!(file, "SCALARS pressure double 1").map_err(io_err)?;
        writeln!(file, "LOOKUP_TABLE default").map_err(io_err)?;
        for v in pres {
            writeln!(file, "{:.9e}", v).map_err(io_err)?;
        }
    }
    if let Some(vm) = result.von_mises.as_deref() {
        writeln!(file, "SCALARS von_mises double 1").map_err(io_err)?;
        writeln!(file, "LOOKUP_TABLE default").map_err(io_err)?;
        for v in vm {
            writeln!(file, "{:.9e}", v).map_err(io_err)?;
        }
    }
    if let Some(vel) = result.velocity.as_deref() {
        writeln!(file, "VECTORS velocity double").map_err(io_err)?;
        for v in vel {
            writeln!(file, "{:.9e} {:.9e} {:.9e}", v[0], v[1], v[2]).map_err(io_err)?;
        }
    }
    if let Some(disp) = result.displacement.as_deref() {
        writeln!(file, "VECTORS displacement double").map_err(io_err)?;
        for v in disp {
            writeln!(file, "{:.9e} {:.9e} {:.9e}", v[0], v[1], v[2]).map_err(io_err)?;
        }
    }
    Ok(())
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Export a standalone self-contained HTML simulation report for the active project and solved case.
pub fn export_html_report(
    path: &Path,
    project: &Project,
    case: &CaseSolution,
) -> Result<(), String> {
    ensure_parent(path)?;
    let mut html = String::with_capacity(4096);
    html.push_str(r#"<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">"#);
    html.push_str(&format!("<title>PhysicsCraft 仿真报告 — {}</title>", html_escape(&project.name)));
    html.push_str(r#"<style>body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;max-width:920px;margin:2rem auto;padding:0 1.25rem;color:#1e293b;line-height:1.6}h1{border-bottom:2px solid #2563eb;padding-bottom:.4rem}h2{margin-top:1.6rem;color:#0f172a}table{border-collapse:collapse;width:100%;margin:.75rem 0}th,td{border:1px solid #cbd5e1;padding:.45rem .7rem;text-align:left}th{background:#f1f5f9}.kpi{display:grid;grid-template-columns:repeat(4,1fr);gap:.75rem;margin:1rem 0}.card{background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:.75rem}.card .lbl{font-size:.82rem;color:#64748b}.card .val{font-size:1.25rem;font-weight:700;color:#0f172a}</style></head><body>"#);
    html.push_str(&format!("<h1>PhysicsCraft 仿真报告：{}</h1>", html_escape(&project.name)));
    let solved_study_label = if case.result.eigenfrequency_hz.is_some() {
        "特征频率"
    } else if case.result.frequency_hz.is_some() {
        "频域"
    } else if case.case_label.starts_with("t =") {
        "瞬态"
    } else if case.param_value.is_some() {
        "参数扫描"
    } else {
        "稳态"
    };
    html.push_str(&format!(
        "<p><strong>物理场</strong>：{} &nbsp;|&nbsp; <strong>研究类型</strong>：{} &nbsp;|&nbsp; <strong>当前工况</strong>：{}</p>",
        html_escape(case.physics.label()),
        solved_study_label,
        html_escape(&case.case_label)
    ));
    html.push_str(r#"<div class="kpi">"#);
    for (lbl, val) in [
        ("网格节点 / 单元", format!("{} / {}", case.mesh.nodes.len(), case.mesh.tets.len())),
        ("自由度 (DOF)", format!("{}", case.stats.dof)),
        ("求解状态", if case.stats.converged {
            format!("已收敛 ({} 步)", case.stats.iterations)
        } else if case.stats.external {
            "外部求解完成（未校验残差）".to_owned()
        } else {
            "未完全收敛".to_owned()
        }),
        ("求解耗时", format!("{:.1} ms", case.stats.time_ms)),
    ] {
        html.push_str(&format!(r#"<div class="card"><div class="lbl">{lbl}</div><div class="val">{val}</div></div>"#));
    }
    html.push_str("</div>");

    html.push_str("<h2>场量统计</h2><table><tr><th>物理量</th><th>最小值</th><th>最大值</th><th>均值</th><th>单位</th></tr>");
    let mean = if case.result.values.is_empty() {
        0.0
    } else {
        case.result.values.iter().sum::<f64>() / case.result.values.len() as f64
    };
    html.push_str(&format!(
        "<tr><td>{} ({})</td><td>{:.6e}</td><td>{:.6e}</td><td>{:.6e}</td><td>{}</td></tr>",
        html_escape(&case.result.field_name),
        html_escape(&case.result.field),
        case.result.min,
        case.result.max,
        mean,
        html_escape(&case.result.unit),
    ));
    for (label, opt_vals, unit) in [
        ("静压 (p)", case.result.pressure.as_deref(), "Pa"),
        ("von Mises 应力", case.result.von_mises.as_deref(), "Pa"),
    ] {
        if let Some(vals) = opt_vals {
            let vmin = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let vmax = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let vavg = vals.iter().sum::<f64>() / vals.len().max(1) as f64;
            html.push_str(&format!("<tr><td>{label}</td><td>{vmin:.6e}</td><td>{vmax:.6e}</td><td>{vavg:.6e}</td><td>{unit}</td></tr>"));
        }
    }
    html.push_str("</table>");

    html.push_str("<h2>全局参数</h2><table><tr><th>名称</th><th>表达式</th><th>说明</th></tr>");
    for par in &project.parameters {
        html.push_str(&format!(
            "<tr><td>{}</td><td><code>{}</code></td><td>{}</td></tr>",
            html_escape(&par.name),
            html_escape(&par.expression),
            html_escape(&par.description)
        ));
    }
    html.push_str("</table>");

    html.push_str("<h2>几何域与材料</h2><table><tr><th>域</th><th>名称</th><th>材料</th><th>局部网格倍率</th></tr>");
    for (i, g) in project.geometry.iter().enumerate() {
        let mat_name = project.materials.get(g.material).map(|m| m.name.as_str()).unwrap_or("默认");
        let fac = project.mesh.domain_factor(i);
        html.push_str(&format!(
            "<tr><td>域 {}</td><td>{}</td><td>{}</td><td>{:.2}x</td></tr>",
            i + 1,
            html_escape(&g.name),
            html_escape(mat_name),
            fac
        ));
    }
    html.push_str("</table></body></html>");
    std::fs::write(path, html).map_err(io_err)
}

fn io_err(e: std::io::Error) -> String {
    format!("写入文件失败: {e}")
}

// ---------------------------------------------------------------------------
// Decoupled Dataset & PlotGroup evaluation
// ---------------------------------------------------------------------------

/// Solver-agnostic read-only view of solved cases passed into dataset evaluation.
pub struct DatasetSource<'a> {
    pub cases: &'a [Arc<CaseSolution>],
    pub fallback_mesh: Option<&'a MeshData>,
    pub sweep_parameter: Option<&'a str>,
}

/// Concrete evaluated payload produced by a [`DatasetDef`].
#[derive(Clone, Debug)]
pub enum ResolvedDataset {
    Volume {
        case: Arc<CaseSolution>,
        mesh: Arc<MeshData>,
        features: Arc<Vec<ResolvedFeature>>,
        result: FieldResult,
        case_params: Option<HashMap<String, f64>>,
    },
    Slice {
        case: Arc<CaseSolution>,
        mesh: Arc<MeshData>,
        features: Arc<Vec<ResolvedFeature>>,
        result: FieldResult,
        case_params: Option<HashMap<String, f64>>,
        axis: ClipAxis,
        offset: f32,
        tris: Vec<SurfaceTri>,
    },
    CutLine {
        cut: CutLineResult,
        unit: String,
        field_label: String,
    },
    Probes {
        evals: Vec<ProbeEval>,
        unit: String,
        field_label: String,
    },
}

/// Renderable output of a [`PlotGroupDef`] after evaluating its bound dataset.
#[derive(Clone, Debug)]
pub struct PlotRenderOutput {
    pub mode: DisplayMode,
    pub colormap: ColormapKind,
    pub colorbar: bool,
    pub dataset: ResolvedDataset,
}

enum EvalError {
    NoSolution,
    Other(String),
}

impl EvalError {
    fn into_message(self) -> String {
        match self {
            EvalError::NoSolution => "尚无求解结果，请先运行计算".to_owned(),
            EvalError::Other(msg) => msg,
        }
    }
}

struct EvalOutput {
    resolved: ResolvedDataset,
    case_params: Option<HashMap<String, f64>>,
}

/// Evaluate a dataset by id, resolving upstream `source` references with cycle detection.
pub fn evaluate_dataset(
    dataset_id: &str,
    datasets: &[DatasetDef],
    source: &DatasetSource<'_>,
    params: &HashMap<String, f64>,
) -> Result<ResolvedDataset, String> {
    let mut visiting = HashSet::new();
    evaluate_dataset_inner(dataset_id, datasets, source, params, &mut visiting)
        .map(|o| o.resolved)
        .map_err(EvalError::into_message)
}

fn evaluate_dataset_inner<'a>(
    dataset_id: &'a str,
    datasets: &'a [DatasetDef],
    source: &DatasetSource<'_>,
    params: &HashMap<String, f64>,
    visiting: &mut HashSet<&'a str>,
) -> Result<EvalOutput, EvalError> {
    if !visiting.insert(dataset_id) {
        return Err(EvalError::Other(format!("数据集存在循环引用: {dataset_id}")));
    }
    let out = evaluate_dataset_body(dataset_id, datasets, source, params, visiting);
    visiting.remove(dataset_id);
    out
}

fn evaluate_dataset_body<'a>(
    dataset_id: &'a str,
    datasets: &'a [DatasetDef],
    source: &DatasetSource<'_>,
    params: &HashMap<String, f64>,
    visiting: &mut HashSet<&'a str>,
) -> Result<EvalOutput, EvalError> {
    let ds = datasets
        .iter()
        .find(|d| d.id == dataset_id)
        .ok_or_else(|| EvalError::Other(format!("未找到数据集 '{dataset_id}'")))?;
    match &ds.kind {
        DatasetKind::Solution { case_index } => {
            if source.cases.is_empty() {
                return Err(EvalError::NoSolution);
            }
            let Some(case) = source.cases.get(*case_index) else {
                return Err(EvalError::Other(format!(
                    "工况 #{case_index} 不可用（当前共 {} 个工况）",
                    source.cases.len()
                )));
            };
            let case_params = match (source.sweep_parameter, case.param_value) {
                (Some(name), Some(val)) if !name.is_empty() => {
                    let mut m = params.clone();
                    m.insert(name.to_owned(), val);
                    Some(m)
                }
                _ => None,
            };
            Ok(EvalOutput {
                resolved: ResolvedDataset::Volume {
                    case: case.clone(),
                    mesh: case.mesh.clone(),
                    features: case.features.clone(),
                    result: case.result.clone(),
                    case_params: case_params.clone(),
                },
                case_params,
            })
        }
        DatasetKind::CutPlane { source: src_id, axis, offset } => {
            let upstream = evaluate_dataset_inner(src_id, datasets, source, params, visiting)?;
            let (case, mesh, features, result, case_params) = match upstream.resolved {
                ResolvedDataset::Volume { case, mesh, features, result, case_params }
                | ResolvedDataset::Slice { case, mesh, features, result, case_params, .. } => {
                    (case, mesh, features, result, case_params)
                }
                _ => {
                    return Err(EvalError::Other(format!(
                        "截平面数据集 '{}' 必须绑定体数据集",
                        ds.id
                    )))
                }
            };
            let tris = build_slice_tris(&mesh, &result.values, *axis, *offset);
            Ok(EvalOutput {
                resolved: ResolvedDataset::Slice {
                    case,
                    mesh,
                    features,
                    result,
                    case_params,
                    axis: *axis,
                    offset: *offset,
                    tris,
                },
                case_params: upstream.case_params,
            })
        }
        DatasetKind::CutLine3D { source: src_id, cut_line } => {
            match evaluate_dataset_inner(src_id, datasets, source, params, visiting) {
                Ok(EvalOutput {
                    resolved:
                        ResolvedDataset::Volume { mesh, result, .. }
                        | ResolvedDataset::Slice { mesh, result, .. },
                    case_params,
                }) => {
                    let eff_params = case_params.as_ref().unwrap_or(params);
                    let cut = compute_cut_line(cut_line, eff_params, Some(&mesh), Some(&result.values));
                    Ok(EvalOutput {
                        resolved: ResolvedDataset::CutLine {
                            cut,
                            unit: result.unit.clone(),
                            field_label: result.label_with_unit(),
                        },
                        case_params,
                    })
                }
                Ok(_) => Err(EvalError::Other(format!("截线数据集 '{}' 必须绑定体数据集", ds.id))),
                Err(EvalError::NoSolution) => {
                    let cut = compute_cut_line(cut_line, params, source.fallback_mesh, None);
                    Ok(EvalOutput {
                        resolved: ResolvedDataset::CutLine {
                            cut,
                            unit: String::new(),
                            field_label: String::new(),
                        },
                        case_params: None,
                    })
                }
                Err(e) => Err(e),
            }
        }
        DatasetKind::CutPoint3D { source: src_id, probes } => {
            match evaluate_dataset_inner(src_id, datasets, source, params, visiting) {
                Ok(EvalOutput {
                    resolved:
                        ResolvedDataset::Volume { mesh, result, .. }
                        | ResolvedDataset::Slice { mesh, result, .. },
                    case_params,
                }) => {
                    let eff_params = case_params.as_ref().unwrap_or(params);
                    let evals = evaluate_probes(probes, eff_params, Some(&mesh), Some(&result.values));
                    Ok(EvalOutput {
                        resolved: ResolvedDataset::Probes {
                            evals,
                            unit: result.unit.clone(),
                            field_label: result.label_with_unit(),
                        },
                        case_params,
                    })
                }
                Ok(_) => Err(EvalError::Other(format!("截点数据集 '{}' 必须绑定体数据集", ds.id))),
                Err(EvalError::NoSolution) => {
                    let evals = evaluate_probes(probes, params, source.fallback_mesh, None);
                    Ok(EvalOutput {
                        resolved: ResolvedDataset::Probes {
                            evals,
                            unit: String::new(),
                            field_label: String::new(),
                        },
                        case_params: None,
                    })
                }
                Err(e) => Err(e),
            }
        }
    }
}

/// Evaluate a plot group by id against the configured datasets and solved cases.
pub fn evaluate_plot_group(
    plot_id: &str,
    config: &ResultsConfig,
    source: &DatasetSource<'_>,
    params: &HashMap<String, f64>,
) -> Result<PlotRenderOutput, String> {
    let pg = config
        .plot_groups
        .iter()
        .find(|p| p.id == plot_id)
        .ok_or_else(|| format!("未找到绘图组 '{plot_id}'"))?;
    let ds = config
        .datasets
        .iter()
        .find(|d| d.id == pg.dataset_id)
        .ok_or_else(|| format!("绘图组 '{}' 引用的数据集 '{}' 不存在", pg.name, pg.dataset_id))?;
    if !pg.kind.accepts_dataset(&ds.kind) {
        return Err(format!(
            "绘图组 '{}' 与数据集 '{}'（{}）类型不兼容",
            pg.name,
            ds.name,
            ds.kind_badge()
        ));
    }
    let dataset = evaluate_dataset(&pg.dataset_id, &config.datasets, source, params)?;
    let (mode, colormap, colorbar) = match pg.kind {
        PlotGroupKind::Surface3D { colormap, colorbar } => {
            (DisplayMode::SurfaceContour, colormap, colorbar)
        }
        PlotGroupKind::Slice3D { colormap, colorbar } => {
            (DisplayMode::SliceContour, colormap, colorbar)
        }
        PlotGroupKind::LineGraph1D | PlotGroupKind::PointEval => {
            (DisplayMode::Geometry, config.colormap, false)
        }
    };
    Ok(PlotRenderOutput {
        mode,
        colormap,
        colorbar,
        dataset,
    })
}

fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_owned()
    }
}

/// Export any evaluated dataset payload to CSV.
pub fn export_resolved_dataset_csv(path: &Path, resolved: &ResolvedDataset) -> Result<(), String> {
    match resolved {
        ResolvedDataset::Volume { mesh, result, .. } => export_field_csv(path, mesh, result),
        ResolvedDataset::Slice { tris, result, .. } => {
            ensure_parent(path)?;
            let mut file =
                std::fs::File::create(path).map_err(|e| format!("无法创建 CSV 文件: {e}"))?;
            writeln!(file, "x,y,z,{}_{}", result.field_name, result.unit).map_err(io_err)?;
            let mut seen: HashSet<[u32; 3]> = HashSet::new();
            for tri in tris {
                for i in 0..3 {
                    let p = tri.p[i];
                    let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
                    if seen.insert(key) {
                        writeln!(
                            file,
                            "{:.9e},{:.9e},{:.9e},{:.9e}",
                            p[0], p[1], p[2], tri.scalar[i]
                        )
                        .map_err(io_err)?;
                    }
                }
            }
            Ok(())
        }
        ResolvedDataset::CutLine { cut, unit, .. } => export_cutline_csv(path, cut, unit),
        ResolvedDataset::Probes { evals, unit, .. } => {
            ensure_parent(path)?;
            let mut file =
                std::fs::File::create(path).map_err(|e| format!("无法创建 CSV 文件: {e}"))?;
            writeln!(file, "name,x,y,z,value_{unit}").map_err(io_err)?;
            for ev in evals {
                let (x, y, z) = ev
                    .point
                    .map(|p| (p.x, p.y, p.z))
                    .unwrap_or((f64::NAN, f64::NAN, f64::NAN));
                let v = ev.value.unwrap_or(f64::NAN);
                writeln!(
                    file,
                    "{},{x:.9e},{y:.9e},{z:.9e},{v:.9e}",
                    csv_escape(&ev.name)
                )
                .map_err(io_err)?;
            }
            Ok(())
        }
    }
}


// ---------------------------------------------------------------------------
// Derived Values (Volume / Surface / Outward Normal Flux / Point Probe) & CSV
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct DerivedValueEval {
    pub id: String,
    pub name: String,
    pub kind: DerivedValueKind,
    pub scope_label: String,
    pub value: Option<f64>,
    pub unit: String,
    /// Total integrated volume [m³] or surface area [m²], when applicable.
    pub measure: Option<f64>,
    pub message: Option<String>,
}

#[derive(Clone, Debug)]
pub struct DerivedSweepRow {
    pub case_label: String,
    pub param_value: Option<f64>,
    pub evals: Vec<DerivedValueEval>,
}

fn derived_unit(kind: DerivedValueKind, physics: PhysicsKind) -> String {
    match kind {
        DerivedValueKind::VolumeIntegral => format!("{}·m³", physics.unit()),
        DerivedValueKind::SurfaceIntegral => format!("{}·m²", physics.unit()),
        DerivedValueKind::SurfaceFluxIntegral => physics.flux_unit().to_owned(),
        _ => physics.unit().to_owned(),
    }
}

fn derived_scope_label(def: &DerivedValueDef, mesh: &MeshData) -> String {
    if def.kind.is_volume() {
        match def.domain {
            None => "全部域".to_owned(),
            Some(d) => mesh
                .domains
                .get(d)
                .map(|dom| format!("域 {} ({})", d + 1, dom.name))
                .unwrap_or_else(|| format!("域 {}", d + 1)),
        }
    } else if def.kind.is_surface() {
        match def.boundary {
            None => "全部外边界".to_owned(),
            Some(bid) => mesh
                .boundaries
                .iter()
                .find(|b| b.id == bid)
                .map(|b| format!("边界 {bid} ({})", b.name))
                .unwrap_or_else(|| format!("边界 {bid}")),
        }
    } else {
        format!("({}, {}, {})", def.point[0], def.point[1], def.point[2])
    }
}

fn parse_material_diffusivities(
    project: &Project,
    physics: PhysicsKind,
) -> Vec<Result<(String, expr::Expr), String>> {
    project
        .materials
        .iter()
        .map(|mat| {
            let expr_str = match physics {
                PhysicsKind::HeatTransfer
                | PhysicsKind::JouleHeating
                | PhysicsKind::ConjugateHeatTransfer => &mat.k,
                PhysicsKind::Electrostatics => &mat.eps_r,
                PhysicsKind::ElectricCurrents => &mat.sigma,
                PhysicsKind::SolidMechanics
                | PhysicsKind::ThermalStress
                | PhysicsKind::ElectroThermalStress => &mat.youngs_modulus,
                PhysicsKind::LaminarFlow => &mat.mu,
            };
            expr::parse(expr_str.trim())
                .map(|ast| (mat.name.clone(), ast))
                .map_err(|e| format!("材料 '{}' 物性表达式解析失败: {e}", mat.name))
        })
        .collect()
}

fn eval_material_diffusivity_at(
    parsed_materials: &[Result<(String, expr::Expr), String>],
    physics: PhysicsKind,
    material_idx: usize,
    params: &HashMap<String, f64>,
    p: DVec3,
) -> Result<f64, String> {
    let entry = parsed_materials
        .get(material_idx)
        .ok_or_else(|| format!("缺少材料索引 {material_idx}"))?;
    let (mat_name, ast) = entry.as_ref().map_err(Clone::clone)?;
    let val = expr::eval_ast(ast, &mut |name| match name {
        "x" => Some(p.x),
        "y" => Some(p.y),
        "z" => Some(p.z),
        other => params
            .get(other)
            .copied()
            .or_else(|| expr::builtin_constant(other)),
    })
    .map_err(|e| format!("材料 '{mat_name}' 物性求值失败: {e}"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("材料 '{mat_name}' 物性必须为正有限数值（当前 {val}）"));
    }
    Ok(match physics {
        PhysicsKind::HeatTransfer
        | PhysicsKind::JouleHeating
        | PhysicsKind::ElectricCurrents
        | PhysicsKind::SolidMechanics
        | PhysicsKind::ThermalStress
        | PhysicsKind::ElectroThermalStress
        | PhysicsKind::LaminarFlow
        | PhysicsKind::ConjugateHeatTransfer => val,
        PhysicsKind::Electrostatics => EPS0 * val,
    })
}

/// For each boundary face that overlaps an active FormAssembly contact pair,
/// collect the coplanar overlap polygons so "全部外边界" queries subtract only
/// the covered contact area while keeping exposed portions of partial contacts.
fn internal_interface_overlaps(
    active_pairs: &[crate::model::IdentityPair],
    mesh: &MeshData,
    normals: &[Option<DVec3>],
) -> Vec<Vec<Vec<DVec3>>> {
    let mut overlaps: Vec<Vec<Vec<DVec3>>> = vec![Vec::new(); mesh.boundary_faces.len()];
    if active_pairs.is_empty() {
        return overlaps;
    }
    struct FaceItem {
        face_idx: usize,
        pts: [DVec3; 3],
        outward: DVec3,
        mn: DVec3,
        mx: DVec3,
    }
    let collect_side = |dom: usize, bnds: &[u32]| -> Vec<FaceItem> {
        let mut items = Vec::new();
        for (fi, (f, opt_n)) in mesh.boundary_faces.iter().zip(normals).enumerate() {
            let Some(outward) = *opt_n else {
                continue;
            };
            if f.domain as usize != dom || !bnds.contains(&f.boundary_id) {
                continue;
            }
            let p0 = mesh.node_vec(f.tri[0]);
            let p1 = mesh.node_vec(f.tri[1]);
            let p2 = mesh.node_vec(f.tri[2]);
            items.push(FaceItem {
                face_idx: fi,
                pts: [p0, p1, p2],
                outward,
                mn: p0.min(p1).min(p2),
                mx: p0.max(p1).max(p2),
            });
        }
        items
    };
    let tol = mesh.contact_tol;
    let pad = DVec3::splat(tol);
    for pair in active_pairs {
        let src_items = collect_side(pair.domain_a, &pair.source_boundaries);
        let dst_items = collect_side(pair.domain_b, &pair.destination_boundaries);
        if src_items.is_empty() || dst_items.is_empty() {
            continue;
        }
        let mut c_min = DVec3::splat(f64::INFINITY);
        let mut c_max = DVec3::splat(f64::NEG_INFINITY);
        for it in src_items.iter().chain(dst_items.iter()) {
            c_min = c_min.min(it.mn);
            c_max = c_max.max(it.mx);
        }
        let mut grid = UniformGrid3D::new(c_min - pad, c_max + pad, dst_items.len(), 24);
        for (ti, it) in dst_items.iter().enumerate() {
            grid.insert(it.mn - pad, it.mx + pad, ti);
        }
        let mut visited = vec![0u32; dst_items.len()];
        let mut stamp = 0u32;
        for s in &src_items {
            grid.query_unique(s.mn - pad, s.mx + pad, &mut visited, &mut stamp, |ti| {
                let d = &dst_items[ti];
                if s.outward.dot(d.outward) > -0.7 {
                    return false;
                }
                if let Some(poly) = coplanar_triangle_overlap(s.pts, d.pts, tol) {
                    overlaps[s.face_idx].push(poly.clone());
                    overlaps[d.face_idx].push(poly);
                }
                false
            });
        }
    }
    overlaps
}

fn poly_signed_area_2d(poly: &[[f64; 2]]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

fn clip_poly_halfplane_2d(
    poly: &[[f64; 2]],
    a: [f64; 2],
    b: [f64; 2],
    keep_left: bool,
    eps: f64,
) -> Vec<[f64; 2]> {
    if poly.is_empty() {
        return Vec::new();
    }
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let side = |p: [f64; 2]| -> f64 {
        let c = dx * (p[1] - a[1]) - dy * (p[0] - a[0]);
        if keep_left { c } else { -c }
    };
    let mut out = Vec::with_capacity(poly.len() + 1);
    let mut prev = *poly.last().unwrap();
    let mut prev_s = side(prev);
    for &curr in poly {
        let curr_s = side(curr);
        let prev_in = prev_s >= -eps;
        let curr_in = curr_s >= -eps;
        if curr_in != prev_in {
            let denom = prev_s - curr_s;
            if denom.abs() > 1e-30 {
                let t = (prev_s / denom).clamp(0.0, 1.0);
                out.push([
                    prev[0] + t * (curr[0] - prev[0]),
                    prev[1] + t * (curr[1] - prev[1]),
                ]);
            }
        }
        if curr_in {
            out.push(curr);
        }
        prev = curr;
        prev_s = curr_s;
    }
    out
}

/// Partition `tri \ (⋃ polys)` into exact exposed convex 2D polygons so that
/// area, linear-field integral, and extrema exclude all covered regions
/// (including original vertices strictly inside the contact union and internal
/// seams between adjacent overlap polygons) without double-subtracting.
fn exposed_triangle_contribution(
    tri: [DVec3; 3],
    u: [f64; 3],
    area: f64,
    polys: &[Vec<DVec3>],
    _tol: f64,
) -> Option<(f64, f64, f64, f64)> {
    let full_int = ((u[0] + u[1] + u[2]) / 3.0) * area;
    if polys.is_empty() {
        let mn = u[0].min(u[1]).min(u[2]);
        let mx = u[0].max(u[1]).max(u[2]);
        return Some((area, full_int, mn, mx));
    }
    let e0 = tri[1] - tri[0];
    let e0_len = e0.length();
    if e0_len < 1e-26 {
        return None;
    }
    let normal = e0.cross(tri[2] - tri[0]);
    let n_len = normal.length();
    if n_len < 1e-26 {
        return None;
    }
    let bx = e0 / e0_len;
    let by = (normal / n_len).cross(bx);
    let to_2d = |p: DVec3| -> [f64; 2] {
        let d = p - tri[0];
        [d.dot(bx), d.dot(by)]
    };
    let from_2d = |q: [f64; 2]| -> DVec3 { tri[0] + bx * q[0] + by * q[1] };
    let eval_u_2d = |q: [f64; 2]| -> f64 {
        let p = from_2d(q);
        triangle_barycentric(p, tri[0], tri[1], tri[2])
            .map(|w| w[0] * u[0] + w[1] * u[1] + w[2] * u[2])
            .unwrap_or((u[0] + u[1] + u[2]) / 3.0)
    };

    let eps = 1e-12 * area;
    let min_piece_area = 1e-12 * area;
    let mut tri_2d = vec![to_2d(tri[0]), to_2d(tri[1]), to_2d(tri[2])];
    if poly_signed_area_2d(&tri_2d) < 0.0 {
        tri_2d.reverse();
    }
    let mut exposed_pieces: Vec<Vec<[f64; 2]>> = vec![tri_2d];

    for poly in polys {
        if poly.len() < 3 || exposed_pieces.is_empty() {
            continue;
        }
        let mut clip: Vec<[f64; 2]> = poly.iter().map(|&pt| to_2d(pt)).collect();
        let ca = poly_signed_area_2d(&clip);
        if ca.abs() <= min_piece_area {
            continue;
        }
        if ca < 0.0 {
            clip.reverse();
        }
        let mut next_pieces = Vec::new();
        for piece in exposed_pieces {
            let mut rem = piece;
            for i in 0..clip.len() {
                let a = clip[i];
                let b = clip[(i + 1) % clip.len()];
                if (b[0] - a[0]).hypot(b[1] - a[1]) <= 1e-12 * area.sqrt() {
                    continue;
                }
                let outside = clip_poly_halfplane_2d(&rem, a, b, false, eps);
                if poly_signed_area_2d(&outside).abs() > min_piece_area {
                    next_pieces.push(outside);
                }
                rem = clip_poly_halfplane_2d(&rem, a, b, true, eps);
                if poly_signed_area_2d(&rem).abs() <= min_piece_area {
                    break;
                }
            }
        }
        exposed_pieces = next_pieces;
    }

    let mut exposed_area = 0.0f64;
    let mut exposed_int = 0.0f64;
    let mut smin = f64::INFINITY;
    let mut smax = f64::NEG_INFINITY;
    for piece in &exposed_pieces {
        if piece.len() < 3 {
            continue;
        }
        let u0 = eval_u_2d(piece[0]);
        smin = smin.min(u0);
        smax = smax.max(u0);
        for k in 1..piece.len() {
            let uk = eval_u_2d(piece[k]);
            smin = smin.min(uk);
            smax = smax.max(uk);
        }
        let q0 = piece[0];
        for k in 1..piece.len() - 1 {
            let q1 = piece[k];
            let q2 = piece[k + 1];
            let da = 0.5 * ((q1[0] - q0[0]) * (q2[1] - q0[1]) - (q2[0] - q0[0]) * (q1[1] - q0[1])).abs();
            if da < 1e-26 || !da.is_finite() {
                continue;
            }
            let u1 = eval_u_2d(q1);
            let u2 = eval_u_2d(q2);
            exposed_area += da;
            exposed_int += ((u0 + u1 + u2) / 3.0) * da;
        }
    }
    if exposed_area <= 1e-10 * area || !smin.is_finite() || !smax.is_finite() {
        return None;
    }
    Some((exposed_area, exposed_int, smin, smax))
}

type DerivedEvalTuple = (Option<f64>, Option<f64>, Option<String>);

struct DerivedFluxContext<'a> {
    project: &'a Project,
    face_parent: &'a HashMap<[u32; 3], usize>,
    face_normals: &'a [Option<DVec3>],
    internal_overlaps: &'a [Vec<Vec<DVec3>>],
    parsed_materials: &'a [Result<(String, expr::Expr), String>],
    untagged_external_multi_domain: bool,
}

fn eval_derived_volume(
    def: &DerivedValueDef,
    mesh: &MeshData,
    values: &[f64],
    untagged_external_multi_domain: bool,
) -> DerivedEvalTuple {
    if def.domain.is_some() && untagged_external_multi_domain {
        return (
            None,
            None,
            Some("外部求解器返回的替换网格未保留多域映射，无法按单个域统计（请切换为“全部域”）".to_owned()),
        );
    }
    let mut vol_sum = 0.0f64;
    let mut int_sum = 0.0f64;
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    let mut count = 0usize;
    for (ti, tet) in mesh.tets.iter().enumerate() {
        let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
        if def.domain.is_some_and(|target| dom != target) {
            continue;
        }
        let p0 = mesh.node_vec(tet[0]);
        let p1 = mesh.node_vec(tet[1]);
        let p2 = mesh.node_vec(tet[2]);
        let p3 = mesh.node_vec(tet[3]);
        let vol = (p1 - p0).dot((p2 - p0).cross(p3 - p0)).abs() / 6.0;
        if vol < 1e-26 || !vol.is_finite() {
            continue;
        }
        let u = [
            values[tet[0] as usize],
            values[tet[1] as usize],
            values[tet[2] as usize],
            values[tet[3] as usize],
        ];
        vol_sum += vol;
        int_sum += 0.25 * (u[0] + u[1] + u[2] + u[3]) * vol;
        for &uv in &u {
            vmin = vmin.min(uv);
            vmax = vmax.max(uv);
        }
        count += 1;
    }
    if count == 0 || vol_sum <= 0.0 {
        return (None, None, Some("选定域内没有有效单元".to_owned()));
    }
    let v = match def.kind {
        DerivedValueKind::VolumeAverage => int_sum / vol_sum,
        DerivedValueKind::VolumeIntegral => int_sum,
        DerivedValueKind::VolumeMax => vmax,
        DerivedValueKind::VolumeMin => vmin,
        _ => unreachable!(),
    };
    if v.is_finite() {
        (Some(v), Some(vol_sum), None)
    } else {
        (None, Some(vol_sum), Some("积分结果非有限数值".to_owned()))
    }
}

fn eval_derived_surface(
    def: &DerivedValueDef,
    mesh: &MeshData,
    values: &[f64],
    internal_overlaps: &[Vec<Vec<DVec3>>],
) -> DerivedEvalTuple {
    let mut area_sum = 0.0f64;
    let mut int_sum = 0.0f64;
    let mut smin = f64::INFINITY;
    let mut smax = f64::NEG_INFINITY;
    let mut count = 0usize;
    for (fi, face) in mesh.boundary_faces.iter().enumerate() {
        if def.boundary.is_some_and(|target| face.boundary_id != target) {
            continue;
        }
        let p0 = mesh.node_vec(face.tri[0]);
        let p1 = mesh.node_vec(face.tri[1]);
        let p2 = mesh.node_vec(face.tri[2]);
        let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
        if area < 1e-26 || !area.is_finite() {
            continue;
        }
        let u = [
            values[face.tri[0] as usize],
            values[face.tri[1] as usize],
            values[face.tri[2] as usize],
        ];
        let polys: &[Vec<DVec3>] = if def.boundary.is_none() {
            internal_overlaps.get(fi).map(Vec::as_slice).unwrap_or(&[])
        } else {
            &[]
        };
        let Some((exp_area, exp_int, fmin, fmax)) =
            exposed_triangle_contribution([p0, p1, p2], u, area, polys, mesh.contact_tol)
        else {
            continue;
        };
        area_sum += exp_area;
        int_sum += exp_int;
        smin = smin.min(fmin);
        smax = smax.max(fmax);
        count += 1;
    }
    if count == 0 || area_sum <= 0.0 {
        return (None, None, Some("选定边界内没有有效面片".to_owned()));
    }
    let v = match def.kind {
        DerivedValueKind::SurfaceAverage => int_sum / area_sum,
        DerivedValueKind::SurfaceIntegral => int_sum,
        DerivedValueKind::SurfaceMax => smax,
        DerivedValueKind::SurfaceMin => smin,
        _ => unreachable!(),
    };
    if v.is_finite() {
        (Some(v), Some(area_sum), None)
    } else {
        (None, Some(area_sum), Some("面积分结果非有限数值".to_owned()))
    }
}

fn eval_derived_surface_flux(
    def: &DerivedValueDef,
    case: &CaseSolution,
    params: &HashMap<String, f64>,
    ctx: &DerivedFluxContext<'_>,
) -> DerivedEvalTuple {
    if ctx.untagged_external_multi_domain {
        return (
            None,
            None,
            Some("外部求解器返回的替换网格未保留多域材料映射，无法计算多域法向通量积分".to_owned()),
        );
    }
    let mesh = case.mesh.as_ref();
    let values = &case.result.values;
    let solid_mats = if case.physics.is_structural() {
        match crate::fem::parse_solid_materials(ctx.project) {
            Ok(m) => Some(m),
            Err(e) => return (None, None, Some(e)),
        }
    } else {
        None
    };
    let thermal_ctx = if case.physics.is_structural() {
        if let Some(temp) = case.result.temperature.as_deref() {
            let t_ref = match expr::eval(&ctx.project.physics.solid.ref_temperature, params) {
                Ok(v) if v.is_finite() => v,
                Ok(v) => return (None, None, Some(format!("参考温度 T_ref 非有限数值 ({v})"))),
                Err(e) => return (None, None, Some(e)),
            };
            match crate::fem::parse_solid_cte(ctx.project) {
                Ok(a) => Some((temp, t_ref, a)),
                Err(e) => return (None, None, Some(e)),
            }
        } else {
            None
        }
    } else {
        None
    };
    let mut area_sum = 0.0f64;
    let mut flux_sum = 0.0f64;
    let mut count = 0usize;
    for (fi, face) in mesh.boundary_faces.iter().enumerate() {
        if def.boundary.is_some_and(|target| face.boundary_id != target) {
            continue;
        }
        let Some(outward) = ctx.face_normals.get(fi).copied().flatten() else {
            continue;
        };
        let mut key = face.tri;
        key.sort_unstable();
        let Some(&ti) = ctx.face_parent.get(&key) else {
            continue;
        };
        let p0 = mesh.node_vec(face.tri[0]);
        let p1 = mesh.node_vec(face.tri[1]);
        let p2 = mesh.node_vec(face.tri[2]);
        let raw_area = 0.5 * (p1 - p0).cross(p2 - p0).length();
        if raw_area < 1e-26 || !raw_area.is_finite() {
            continue;
        }
        let polys: &[Vec<DVec3>] = if def.boundary.is_none() {
            ctx.internal_overlaps.get(fi).map(Vec::as_slice).unwrap_or(&[])
        } else {
            &[]
        };
        let Some((area, _, _, _)) =
            exposed_triangle_contribution([p0, p1, p2], [0.0; 3], raw_area, polys, mesh.contact_tol)
        else {
            continue;
        };
        if let Some(mat_exprs) = solid_mats.as_deref() {
            if case.result.topology_density.is_some() {
                return (
                    None,
                    None,
                    Some("拓扑优化结果的单元刚度按 SIMP 密度惩罚缩放，暂不支持直接用满密度弹性矩阵计算边界面法向合力".to_owned()),
                );
            }
            let Some(disp) = case.result.displacement.as_deref() else {
                return (None, None, Some("缺少节点位移矢量场，无法计算面法向合力".to_owned()));
            };
            let tet = mesh.tets[ti];
            let centroid = (mesh.node_vec(tet[0])
                + mesh.node_vec(tet[1])
                + mesh.node_vec(tet[2])
                + mesh.node_vec(tet[3]))
                * 0.25;
            let d_mat = match crate::fem::eval_tet_elasticity(
                mesh,
                &case.features,
                mat_exprs,
                params,
                ti,
                centroid,
            ) {
                Ok((_, d)) => d,
                Err(e) => return (None, None, Some(e)),
            };
            let eps_th = if let Some((temp, t_ref, ref alpha_exprs)) = thermal_ctx {
                match crate::fem::eval_tet_thermal_strain(
                    mesh,
                    &case.features,
                    alpha_exprs,
                    params,
                    ti,
                    tet,
                    centroid,
                    temp,
                    t_ref,
                ) {
                    Ok(v) => v,
                    Err(e) => return (None, None, Some(e)),
                }
            } else {
                0.0
            };
            let Some((_, s)) = crate::fem::tet_stress_voigt(mesh, disp, tet, &d_mat, eps_th) else {
                continue;
            };
            let (nx, ny, nz) = (outward.x, outward.y, outward.z);
            let tx = s[0] * nx + s[3] * ny + s[5] * nz;
            let ty = s[3] * nx + s[1] * ny + s[4] * nz;
            let tz = s[5] * nx + s[4] * ny + s[2] * nz;
            flux_sum += (tx * nx + ty * ny + tz * nz) * area;
            area_sum += area;
            count += 1;
            continue;
        }
        if case.physics == PhysicsKind::LaminarFlow {
            if let Some(vel) = case.result.velocity.as_deref() {
                let u_avg = (DVec3::from_array(vel[face.tri[0] as usize])
                    + DVec3::from_array(vel[face.tri[1] as usize])
                    + DVec3::from_array(vel[face.tri[2] as usize]))
                    / 3.0;
                flux_sum += u_avg.dot(outward) * area;
                area_sum += area;
                count += 1;
                continue;
            }
        }
        let Some((centroid, _vol, grad_u)) = tet_grad_vol_centroid(mesh, values, mesh.tets[ti]) else {
            continue;
        };
        match tet_diffusivity(ctx.project, case, ctx.parsed_materials, params, ti, centroid) {
            Ok(coeff) => {
                flux_sum += -coeff * grad_u.dot(outward) * area;
                area_sum += area;
                count += 1;
            }
            Err(e) => return (None, None, Some(e)),
        }
    }
    if count == 0 || area_sum <= 0.0 {
        (None, None, Some("选定边界内没有有效面片".to_owned()))
    } else if flux_sum.is_finite() {
        (Some(flux_sum), Some(area_sum), None)
    } else {
        (None, Some(area_sum), Some("通量积分结果非有限数值".to_owned()))
    }
}

fn eval_derived_point_probe(
    def: &DerivedValueDef,
    mesh: &MeshData,
    values: &[f64],
    params: &HashMap<String, f64>,
) -> DerivedEvalTuple {
    let mut xyz = [0.0f64; 3];
    for (k, axis) in ["x", "y", "z"].iter().enumerate() {
        match expr::eval(&def.point[k], params) {
            Ok(v) => xyz[k] = v,
            Err(e) => return (None, None, Some(format!("坐标 {axis}: {e}"))),
        }
    }
    match mesh.interpolate(values, DVec3::new(xyz[0], xyz[1], xyz[2])) {
        Some(v) => (Some(v), None, None),
        None => (None, None, Some("探针点位于几何域之外".to_owned())),
    }
}

/// Evaluate all configured derived values for a single solved case.
pub fn evaluate_derived_values(
    defs: &[DerivedValueDef],
    project: &Project,
    params: &HashMap<String, f64>,
    case: &CaseSolution,
) -> Vec<DerivedValueEval> {
    let mesh = case.mesh.as_ref();
    let values = &case.result.values;
    let physics = case.physics;

    let needs_flux = defs.iter().any(|d| d.kind == DerivedValueKind::SurfaceFluxIntegral);
    let needs_all_exterior_surface = defs.iter().any(|d| d.kind.is_surface() && d.boundary.is_none());
    let active_pairs = if needs_all_exterior_surface {
        project.active_identity_pairs(&mesh.identity_pairs)
    } else {
        Vec::new()
    };
    let untagged_external_multi_domain =
        case.stats.external && case.features.len() > 1 && mesh.domains.len() != case.features.len();

    let face_normals = if needs_flux || !active_pairs.is_empty() {
        boundary_face_outward_normals(&mesh.nodes, &mesh.tets, &mesh.boundary_faces)
    } else {
        Vec::new()
    };
    let internal_overlaps = if !active_pairs.is_empty() {
        internal_interface_overlaps(&active_pairs, mesh, &face_normals)
    } else {
        Vec::new()
    };
    let mut face_parent: HashMap<[u32; 3], usize> = HashMap::new();
    let parsed_materials = if needs_flux {
        let tet_faces = [[0usize, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
        for (ti, t) in mesh.tets.iter().enumerate() {
            for f in &tet_faces {
                let mut key = [t[f[0]], t[f[1]], t[f[2]]];
                key.sort_unstable();
                face_parent.entry(key).or_insert(ti);
            }
        }
        parse_material_diffusivities(project, physics)
    } else {
        Vec::new()
    };

    let flux_ctx = DerivedFluxContext {
        project,
        face_parent: &face_parent,
        face_normals: &face_normals,
        internal_overlaps: &internal_overlaps,
        parsed_materials: &parsed_materials,
        untagged_external_multi_domain,
    };

    let mut out = Vec::with_capacity(defs.len());
    for def in defs {
        let unit = derived_unit(def.kind, physics);
        let scope_label = derived_scope_label(def, mesh);
        let name = if def.name.trim().is_empty() {
            def.kind.label().to_owned()
        } else {
            def.name.trim().to_owned()
        };
        let eval = if values.len() != mesh.nodes.len() {
            (None, None, Some("结果数组长度与网格节点数不匹配".to_owned()))
        } else {
            match def.kind {
                DerivedValueKind::VolumeAverage
                | DerivedValueKind::VolumeIntegral
                | DerivedValueKind::VolumeMax
                | DerivedValueKind::VolumeMin => {
                    eval_derived_volume(def, mesh, values, untagged_external_multi_domain)
                }
                DerivedValueKind::SurfaceAverage
                | DerivedValueKind::SurfaceIntegral
                | DerivedValueKind::SurfaceMax
                | DerivedValueKind::SurfaceMin => {
                    eval_derived_surface(def, mesh, values, &internal_overlaps)
                }
                DerivedValueKind::SurfaceFluxIntegral => {
                    eval_derived_surface_flux(def, case, params, &flux_ctx)
                }
                DerivedValueKind::PointProbe => eval_derived_point_probe(def, mesh, values, params),
            }
        };
        out.push(DerivedValueEval {
            id: def.id.clone(),
            name,
            kind: def.kind,
            scope_label,
            value: eval.0,
            unit,
            measure: eval.1,
            message: eval.2,
        });
    }
    out
}

/// Evaluate all derived values across all solved cases (stationary or parametric sweep).
pub fn evaluate_derived_values_sweep(
    defs: &[DerivedValueDef],
    project: &Project,
    base_params: &HashMap<String, f64>,
    cases: &[Arc<CaseSolution>],
    sweep_param: Option<&str>,
) -> Vec<DerivedSweepRow> {
    let mut rows = Vec::with_capacity(cases.len());
    for case in cases {
        let mut eff_params = base_params.clone();
        if let (Some(pname), Some(pval)) = (sweep_param, case.param_value) {
            if !pname.is_empty() {
                eff_params.insert(pname.to_owned(), pval);
            }
        }
        let evals = evaluate_derived_values(defs, project, &eff_params, case);
        rows.push(DerivedSweepRow {
            case_label: case.case_label.clone(),
            param_value: case.param_value,
            evals,
        });
    }
    rows
}

/// Write evaluated derived values (single case or parametric sweep table) as UTF-8 CSV.
pub fn write_derived_values_csv(
    writer: &mut impl Write,
    rows: &[DerivedSweepRow],
) -> Result<(), String> {
    if rows.len() <= 1 {
        writeln!(writer, "id,name,kind,scope,value,unit,measure").map_err(io_err)?;
        if let Some(row) = rows.first() {
            for ev in &row.evals {
                let val_str = ev.value.map(|v| format!("{v:.9e}")).unwrap_or_default();
                let meas_str = ev.measure.map(|m| format!("{m:.9e}")).unwrap_or_default();
                writeln!(
                    writer,
                    "{},{},{},{},{val_str},{},{meas_str}",
                    csv_escape(&ev.id),
                    csv_escape(&ev.name),
                    csv_escape(ev.kind.label()),
                    csv_escape(&ev.scope_label),
                    csv_escape(&ev.unit),
                )
                .map_err(io_err)?;
            }
        }
        return Ok(());
    }
    let mut header = vec!["case".to_owned(), "param_value".to_owned()];
    if let Some(first) = rows.first() {
        for ev in &first.evals {
            header.push(csv_escape(&format!("{} [{}]", ev.name, ev.unit)));
        }
    }
    writeln!(writer, "{}", header.join(",")).map_err(io_err)?;
    for row in rows {
        let mut cols = vec![
            csv_escape(&row.case_label),
            row.param_value
                .map(|v| format!("{v:.9e}"))
                .unwrap_or_default(),
        ];
        for ev in &row.evals {
            cols.push(ev.value.map(|v| format!("{v:.9e}")).unwrap_or_default());
        }
        writeln!(writer, "{}", cols.join(",")).map_err(io_err)?;
    }
    Ok(())
}

/// Export evaluated derived values (single case or parametric sweep table) to UTF-8 CSV.
pub fn export_derived_values_csv(
    path: &Path,
    rows: &[DerivedSweepRow],
) -> Result<(), String> {
    ensure_parent(path)?;
    let mut file = std::fs::File::create(path).map_err(|e| format!("无法创建 CSV 文件: {e}"))?;
    write_derived_values_csv(&mut file, rows)
}

// ---------------------------------------------------------------------------
// Derived Nodal Fields & 3D Flux Vector Arrows
// ---------------------------------------------------------------------------

fn tet_grad_vol_centroid(
    mesh: &MeshData,
    values: &[f64],
    tet: [u32; 4],
) -> Option<(DVec3, f64, DVec3)> {
    let tp = [
        mesh.node_vec(tet[0]),
        mesh.node_vec(tet[1]),
        mesh.node_vec(tet[2]),
        mesh.node_vec(tet[3]),
    ];
    let j = glam::DMat3::from_cols(tp[1] - tp[0], tp[2] - tp[0], tp[3] - tp[0]);
    let det = j.determinant();
    let vol = det.abs() / 6.0;
    if vol < 1e-26 || !vol.is_finite() {
        return None;
    }
    let inv_t = j.inverse().transpose();
    let g1 = inv_t.x_axis;
    let g2 = inv_t.y_axis;
    let g3 = inv_t.z_axis;
    let g0 = -(g1 + g2 + g3);
    let grad_u = g0 * values[tet[0] as usize]
        + g1 * values[tet[1] as usize]
        + g2 * values[tet[2] as usize]
        + g3 * values[tet[3] as usize];
    let centroid = (tp[0] + tp[1] + tp[2] + tp[3]) * 0.25;
    Some((centroid, vol, grad_u))
}

fn tet_diffusivity(
    project: &Project,
    case: &CaseSolution,
    parsed_materials: &[Result<(String, expr::Expr), String>],
    params: &HashMap<String, f64>,
    ti: usize,
    centroid: DVec3,
) -> Result<f64, String> {
    let mesh = case.mesh.as_ref();
    let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
    let mat_idx = case
        .features
        .get(dom)
        .map(|f| f.material)
        .or_else(|| mesh.domains.get(dom).map(|d| d.material))
        .unwrap_or(0);
    let mut k = eval_material_diffusivity_at(parsed_materials, case.physics, mat_idx, params, centroid)?;
    if case.physics.uses_heat() {
        if let Some(mat) = project.materials.get(mat_idx) {
            if !mat.k_temp_coeff.trim().is_empty() {
                if let Ok(ak) = expr::eval(&mat.k_temp_coeff, params) {
                    if ak.abs() > 0.0 && case.result.values.len() == mesh.nodes.len() {
                        let t_ref = expr::eval(&mat.ref_temp, params).unwrap_or(293.15);
                        let t = mesh.tets[ti];
                        let te = 0.25 * (case.result.values[t[0] as usize]
                            + case.result.values[t[1] as usize]
                            + case.result.values[t[2] as usize]
                            + case.result.values[t[3] as usize]);
                        k = crate::model::MaterialDef::eval_k(k, ak, te, t_ref);
                    }
                }
            }
        }
    }
    Ok(k)
}

fn derived_quantity_meta(physics: PhysicsKind, needs_flux: bool) -> (&'static str, &'static str) {
    if needs_flux {
        match physics {
            PhysicsKind::HeatTransfer
            | PhysicsKind::JouleHeating
            | PhysicsKind::ConjugateHeatTransfer => ("热通量模 |q|", "W/m²"),
            PhysicsKind::Electrostatics => ("电位移模 |D|", "C/m²"),
            PhysicsKind::ElectricCurrents => ("电流密度模 |J|", "A/m²"),
            PhysicsKind::SolidMechanics
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress => ("位移模长 |u|", "m"),
            PhysicsKind::LaminarFlow => ("粘性剪应力 |μ∇|u||", "Pa"),
        }
    } else {
        match physics {
            PhysicsKind::HeatTransfer
            | PhysicsKind::JouleHeating
            | PhysicsKind::ConjugateHeatTransfer => ("温度梯度模 |∇T|", "K/m"),
            PhysicsKind::Electrostatics | PhysicsKind::ElectricCurrents => ("电场强度模 |E|", "V/m"),
            PhysicsKind::SolidMechanics
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress => ("位移梯度模 |∇|u||", "-"),
            PhysicsKind::LaminarFlow => ("速度梯度模 |∇|u||", "1/s"),
        }
    }
}

fn check_external_multi_domain_flux(case: &CaseSolution, msg: &str) -> Result<(), String> {
    let mesh = case.mesh.as_ref();
    if case.stats.external && case.features.len() > 1 && mesh.domains.len() != case.features.len() {
        return Err(msg.to_owned());
    }
    Ok(())
}

fn compute_gradient_or_flux_nodal(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    needs_flux: bool,
) -> Result<(Vec<f64>, String, String), String> {
    if needs_flux {
        check_external_multi_domain_flux(
            case,
            "外部求解器返回的替换网格未保留多域材料映射，无法计算多域通量模",
        )?;
    }
    let mesh = case.mesh.as_ref();
    let values = &case.result.values;
    let parsed_materials = if needs_flux {
        parse_material_diffusivities(project, case.physics)
    } else {
        Vec::new()
    };
    let n = mesh.nodes.len();
    let mut accum = vec![0.0f64; n];
    let mut weight = vec![0.0f64; n];
    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let Some((centroid, vol, grad_u)) = tet_grad_vol_centroid(mesh, values, tet) else {
            continue;
        };
        let mag = if needs_flux {
            let coeff = tet_diffusivity(project, case, &parsed_materials, params, ti, centroid)?;
            (coeff * grad_u).length()
        } else {
            grad_u.length()
        };
        if !mag.is_finite() {
            continue;
        }
        for ni in tet {
            let idx = ni as usize;
            accum[idx] += mag * vol;
            weight[idx] += vol;
        }
    }
    let nodal: Vec<f64> = accum
        .into_iter()
        .zip(weight)
        .map(|(a, w)| if w > 0.0 { a / w } else { 0.0 })
        .collect();
    let (label, unit) = derived_quantity_meta(case.physics, needs_flux);
    Ok((nodal, label.to_owned(), unit.to_owned()))
}

/// Compute nodal scalar values, display label, and unit for the requested [`PlotQuantity`].
pub fn compute_plot_nodal_values(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    qty: PlotQuantity,
) -> Result<(Vec<f64>, String, String), String> {
    let mesh = case.mesh.as_ref();
    let values = &case.result.values;
    if values.len() != mesh.nodes.len() {
        return Err("结果数组长度与网格节点数不匹配".to_owned());
    }
    match qty {
        PlotQuantity::Primary => Ok((
            values.clone(),
            format!("{} {}", case.result.field_name, case.result.field),
            case.result.unit.clone(),
        )),
        PlotQuantity::Temperature => {
            if let Some(temp) = &case.result.temperature {
                if temp.len() == mesh.nodes.len() {
                    return Ok((temp.as_ref().clone(), "温度 T".to_owned(), "K".to_owned()));
                }
            }
            Err("当前工况无温度场（仅热应力/电热力耦合求解包含）".to_owned())
        }
        PlotQuantity::ElectricPotential => {
            if let Some(sec) = &case.result.secondary_values {
                if sec.len() == mesh.nodes.len() {
                    return Ok((sec.as_ref().clone(), "电势 V".to_owned(), "V".to_owned()));
                }
            }
            Err("当前工况无电势副场（仅焦耳热耦合求解包含）".to_owned())
        }
        PlotQuantity::GradientMagnitude => compute_gradient_or_flux_nodal(case, project, params, false),
        PlotQuantity::FluxMagnitude => compute_gradient_or_flux_nodal(case, project, params, true),
        PlotQuantity::VonMisesStress => {
            if let Some(vm) = &case.result.von_mises {
                if vm.len() == mesh.nodes.len() {
                    return Ok((vm.as_ref().clone(), "von Mises 应力 σ_vM".to_owned(), "Pa".to_owned()));
                }
            }
            Err("当前工况无 von Mises 应力场（仅固体力学求解包含）".to_owned())
        }
        PlotQuantity::PlasticStrain => {
            if let Some(ep) = &case.result.plastic_strain {
                if ep.len() == mesh.nodes.len() {
                    return Ok((ep.as_ref().clone(), "等效塑性应变 ε_p".to_owned(), "1".to_owned()));
                }
            }
            Err("当前工况无等效塑性应变场（需在材料中设置屈服应力 σ_y > 0 并使用内置求解器）".to_owned())
        }
        PlotQuantity::TopologyDensity => {
            if let Some(rho) = &case.result.topology_density {
                if rho.len() == mesh.nodes.len() {
                    return Ok((rho.as_ref().clone(), "拓扑密度 ρ".to_owned(), "1".to_owned()));
                }
            }
            Err("当前工况无拓扑密度场（仅「拓扑优化」研究包含）".to_owned())
        }
        PlotQuantity::DisplacementX | PlotQuantity::DisplacementY | PlotQuantity::DisplacementZ => {
            let (axis, lbl) = match qty {
                PlotQuantity::DisplacementX => (0usize, "位移 u_x"),
                PlotQuantity::DisplacementY => (1usize, "位移 u_y"),
                _ => (2usize, "位移 u_z"),
            };
            if let Some(disp) = &case.result.displacement {
                if disp.len() == mesh.nodes.len() {
                    let vals = disp.iter().map(|u| u[axis]).collect();
                    return Ok((vals, lbl.to_owned(), "m".to_owned()));
                }
            }
            Err("当前工况无 3D 位移矢量场（仅固体力学求解包含）".to_owned())
        }
        PlotQuantity::VelocityMag => {
            if let Some(vel) = &case.result.velocity {
                if vel.len() == mesh.nodes.len() {
                    let vals = vel
                        .iter()
                        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
                        .collect();
                    return Ok((vals, "流速模 |u|".to_owned(), "m/s".to_owned()));
                }
            }
            Err("当前工况无速度场（仅层流或共轭传热求解包含）".to_owned())
        }
        PlotQuantity::Pressure => {
            if let Some(pres) = &case.result.pressure {
                if pres.len() == mesh.nodes.len() {
                    return Ok((pres.as_ref().clone(), "压力 p".to_owned(), "Pa".to_owned()));
                }
            }
            Err("当前工况无压力场（仅层流或共轭传热求解包含）".to_owned())
        }
    }
}

fn append_arrow_segments(
    segs: &mut Vec<([f32; 3], [f32; 3])>,
    centroid: DVec3,
    flux: DVec3,
    max_mag: f64,
    base_len: f32,
) {
    let mag = flux.length();
    let dir = (flux / mag).as_vec3();
    let len = base_len * ((mag / max_mag) as f32).clamp(0.18, 1.0);
    let start = centroid.as_vec3() - dir * (0.4 * len);
    let tip = start + dir * len;
    let helper = if dir.x.abs() < 0.8 { glam::Vec3::X } else { glam::Vec3::Y };
    let side = dir.cross(helper).normalize_or_zero();
    let head_base = tip - dir * (0.30 * len);
    let head_offset = side * (0.14 * len);
    segs.push((start.to_array(), tip.to_array()));
    segs.push((tip.to_array(), (head_base + head_offset).to_array()));
    segs.push((tip.to_array(), (head_base - head_offset).to_array()));
}

/// Build 3D flux vector arrow line segments (`-c ∇u`) sampled uniformly across tetrahedra.
pub fn build_vector_arrows(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    scale: f32,
    max_arrows: usize,
) -> Result<Vec<([f32; 3], [f32; 3])>, String> {
    let mesh = case.mesh.as_ref();
    let values = &case.result.values;
    if values.len() != mesh.nodes.len() || mesh.tets.is_empty() {
        return Ok(Vec::new());
    }
    if case.physics.is_structural() {
        if let Some(disp) = &case.result.displacement {
            return Ok(build_displacement_arrows(mesh, disp, scale, max_arrows));
        }
    }
    if case.physics.uses_fluid() {
        if let Some(vel) = &case.result.velocity {
            return Ok(build_displacement_arrows(mesh, vel, scale, max_arrows));
        }
    }
    check_external_multi_domain_flux(
        case,
        "外部求解器返回的替换网格未保留多域材料映射，无法生成多域通量矢量箭头",
    )?;
    let parsed_materials = parse_material_diffusivities(project, case.physics);
    let max_count = max_arrows.clamp(16, 4000);
    let stride = mesh.tets.len().div_ceil(max_count).max(1);

    let mut samples: Vec<(DVec3, DVec3)> = Vec::with_capacity(max_count.min(mesh.tets.len()));
    let mut max_mag = 0.0f64;
    for (ti, &tet) in mesh.tets.iter().enumerate().step_by(stride) {
        if samples.len() >= max_count {
            break;
        }
        let Some((centroid, _vol, grad_u)) = tet_grad_vol_centroid(mesh, values, tet) else {
            continue;
        };
        let coeff = tet_diffusivity(project, case, &parsed_materials, params, ti, centroid)?;
        let flux = -coeff * grad_u;
        let mag = flux.length();
        if !mag.is_finite() || mag <= 1e-30 {
            continue;
        }
        max_mag = max_mag.max(mag);
        samples.push((centroid, flux));
    }

    let diag = mesh.bbox.extents().length() as f32;
    if max_mag <= 1e-30 || samples.is_empty() || !diag.is_finite() || diag <= 0.0 {
        return Ok(Vec::new());
    }
    let base_len = diag * 0.055 * scale.clamp(0.1, 5.0);
    let mut segs = Vec::with_capacity(samples.len() * 3);
    for (centroid, flux) in samples {
        append_arrow_segments(&mut segs, centroid, flux, max_mag, base_len);
    }
    Ok(segs)
}


fn build_displacement_arrows(
    mesh: &MeshData,
    disp: &[[f64; 3]],
    scale: f32,
    max_arrows: usize,
) -> Vec<([f32; 3], [f32; 3])> {
    if disp.len() != mesh.nodes.len() {
        return Vec::new();
    }
    let max_count = max_arrows.clamp(16, 4000);
    let stride = mesh.nodes.len().div_ceil(max_count).max(1);
    let mut samples: Vec<(DVec3, DVec3)> = Vec::with_capacity(max_count.min(mesh.nodes.len()));
    let mut max_mag = 0.0f64;
    for (i, &u) in disp.iter().enumerate().step_by(stride) {
        if samples.len() >= max_count {
            break;
        }
        let v = DVec3::new(u[0], u[1], u[2]);
        let mag = v.length();
        if !mag.is_finite() || mag <= 1e-30 {
            continue;
        }
        max_mag = max_mag.max(mag);
        samples.push((mesh.node_vec(i as u32), v));
    }
    let diag = mesh.bbox.extents().length() as f32;
    if max_mag <= 1e-30 || samples.is_empty() || !diag.is_finite() || diag <= 0.0 {
        return Vec::new();
    }
    let base_len = diag * 0.055 * scale.clamp(0.1, 5.0);
    let mut segs = Vec::with_capacity(samples.len() * 3);
    for (pt, v) in samples {
        append_arrow_segments(&mut segs, pt, v, max_mag, base_len);
    }
    segs
}

// ---------------------------------------------------------------------------
// 3D Deformed Shape / Contour Plot
// ---------------------------------------------------------------------------

/// Compute automatic deformation magnification so max displacement is ~12% of bbox diagonal.
pub fn compute_auto_deform_scale(mesh: &MeshData, disp: &[[f64; 3]]) -> f32 {
    let diag = mesh.bbox.extents().length();
    if !diag.is_finite() || diag <= 1e-12 {
        return 1.0;
    }
    let max_u = disp
        .iter()
        .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
        .filter(|v| v.is_finite())
        .fold(0.0f64, f64::max);
    if max_u <= 1e-18 {
        1.0
    } else {
        ((0.12 * diag) / max_u) as f32
    }
}

/// Effective deformation scale (uses auto-scale when `requested <= 0.0`).
pub fn resolve_deform_scale(mesh: &MeshData, disp: &[[f64; 3]], requested: f32) -> f32 {
    if requested > 0.0 && requested.is_finite() {
        requested
    } else {
        compute_auto_deform_scale(mesh, disp)
    }
}

fn displaced_node_pos(mesh: &MeshData, disp: &[[f64; 3]], ni: u32, scale: f64) -> DVec3 {
    let p = mesh.node_vec(ni);
    let u = disp[ni as usize];
    DVec3::new(p.x + scale * u[0], p.y + scale * u[1], p.z + scale * u[2])
}

/// Build deformed 3D boundary surface triangles (`p' = p + scale * u`) colored by `scalars`.
pub fn build_deformed_surface_tris(
    mesh: &MeshData,
    features: &[ResolvedFeature],
    scalars: &[f64],
    disp: &[[f64; 3]],
    scale: f32,
) -> Vec<SurfaceTri> {
    if disp.len() != mesh.nodes.len() || scalars.len() != mesh.nodes.len() {
        return mesh.surface_tris(features, Some(scalars));
    }
    let s = scale as f64;
    let mut out = Vec::with_capacity(mesh.boundary_faces.len());
    for face in &mesh.boundary_faces {
        let [ia, ib, ic] = face.tri;
        let pa = displaced_node_pos(mesh, disp, ia, s);
        let pb = displaced_node_pos(mesh, disp, ib, s);
        let pc = displaced_node_pos(mesh, disp, ic, s);
        let cross = (pb - pa).cross(pc - pa);
        let nrm = if cross.length_squared() > 1e-30 {
            cross.normalize()
        } else {
            DVec3::Z
        };
        let nf = [nrm.x as f32, nrm.y as f32, nrm.z as f32];
        let color = features
            .get(face.domain as usize)
            .map(|f| f.color)
            .unwrap_or([0.55, 0.65, 0.78]);
        out.push(SurfaceTri {
            p: [
                [pa.x as f32, pa.y as f32, pa.z as f32],
                [pb.x as f32, pb.y as f32, pb.z as f32],
                [pc.x as f32, pc.y as f32, pc.z as f32],
            ],
            n: [nf; 3],
            boundary_id: face.boundary_id,
            domain: face.domain,
            color,
            scalar: [
                scalars[ia as usize] as f32,
                scalars[ib as usize] as f32,
                scalars[ic as usize] as f32,
            ],
        });
    }
    out
}

/// Build deformed wireframe edge segments (`p' = p + scale * u`).
pub fn build_deformed_wire_segments(
    mesh: &MeshData,
    disp: &[[f64; 3]],
    scale: f32,
) -> Vec<([f32; 3], [f32; 3])> {
    if disp.len() != mesh.nodes.len() {
        return mesh.wire_segments();
    }
    let s = scale as f64;
    let mut out = Vec::with_capacity(mesh.edges.len());
    for e in &mesh.edges {
        let a = displaced_node_pos(mesh, disp, e[0], s);
        let b = displaced_node_pos(mesh, disp, e[1], s);
        out.push((
            [a.x as f32, a.y as f32, a.z as f32],
            [b.x as f32, b.y as f32, b.z as f32],
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// 3D Isosurface Extraction (Marching Tetrahedra)
// ---------------------------------------------------------------------------

/// Compute `count` evenly spaced interior iso-levels between min and max of `values`.

pub fn deformed_bbox(mesh: &MeshData, disp: &[[f64; 3]], scale: f32) -> crate::geometry::Bounds {
    if disp.len() != mesh.nodes.len() || mesh.nodes.is_empty() {
        return mesh.bbox;
    }
    let s = scale as f64;
    let mut bmin = DVec3::splat(f64::INFINITY);
    let mut bmax = DVec3::splat(f64::NEG_INFINITY);
    for (i, n) in mesh.nodes.iter().enumerate() {
        let p = DVec3::new(n[0] + disp[i][0] * s, n[1] + disp[i][1] * s, n[2] + disp[i][2] * s);
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    crate::geometry::Bounds { min: bmin, max: bmax }
}

pub fn build_deformed_slice_tris(
    mesh: &MeshData,
    values: &[f64],
    axis: ClipAxis,
    offset: f32,
    disp: &[[f64; 3]],
    scale: f32,
) -> Vec<SurfaceTri> {
    if values.len() != mesh.nodes.len() || disp.len() != mesh.nodes.len() {
        return build_slice_tris(mesh, values, axis, offset);
    }
    let bbox = deformed_bbox(mesh, disp, scale);
    let plane = slice_plane_coord(bbox, axis, offset);
    let ai = axis.index();
    let s = scale as f64;
    let mut nrm = [0.0f32; 3];
    nrm[ai] = 1.0;
    let mut out = Vec::new();
    for tet in &mesh.tets {
        let pts = [
            displaced_node_pos(mesh, disp, tet[0], s),
            displaced_node_pos(mesh, disp, tet[1], s),
            displaced_node_pos(mesh, disp, tet[2], s),
            displaced_node_pos(mesh, disp, tet[3], s),
        ];
        let coords = [pts[0][ai], pts[1][ai], pts[2][ai], pts[3][ai]];
        let cmin = coords[0].min(coords[1]).min(coords[2]).min(coords[3]);
        let cmax = coords[0].max(coords[1]).max(coords[2]).max(coords[3]);
        if !(plane > cmin && plane <= cmax) {
            continue;
        }
        let vals = [
            values[tet[0] as usize],
            values[tet[1] as usize],
            values[tet[2] as usize],
            values[tet[3] as usize],
        ];
        let (mut above, mut below, mut na, mut nb) = ([0usize; 4], [0usize; 4], 0, 0);
        for i in 0..4 {
            if coords[i] >= plane {
                above[na] = i;
                na += 1;
            } else {
                below[nb] = i;
                nb += 1;
            }
        }
        let interp = |a: usize, b: usize| -> ([f32; 3], f32) {
            let denom = coords[b] - coords[a];
            let t = if denom.abs() > 1e-18 { ((plane - coords[a]) / denom).clamp(0.0, 1.0) } else { 0.5 };
            let p = pts[a] + (pts[b] - pts[a]) * t;
            let v = vals[a] + (vals[b] - vals[a]) * t;
            ([p.x as f32, p.y as f32, p.z as f32], v as f32)
        };
        let push = |out: &mut Vec<SurfaceTri>, a: ([f32; 3], f32), b: ([f32; 3], f32), c: ([f32; 3], f32)| {
            out.push(SurfaceTri {
                p: [a.0, b.0, c.0],
                n: [nrm; 3],
                boundary_id: 0,
                domain: 0,
                color: [0.78, 0.80, 0.84],
                scalar: [a.1, b.1, c.1],
            });
        };
        if na == 1 {
            push(&mut out, interp(above[0], below[0]), interp(above[0], below[1]), interp(above[0], below[2]));
        } else if nb == 1 {
            push(&mut out, interp(below[0], above[0]), interp(below[0], above[1]), interp(below[0], above[2]));
        } else if na == 2 {
            let (q00, q01) = (interp(above[0], below[0]), interp(above[0], below[1]));
            let (q11, q10) = (interp(above[1], below[1]), interp(above[1], below[0]));
            push(&mut out, q00, q01, q11);
            push(&mut out, q00, q11, q10);
        }
    }
    out
}

pub fn compute_auto_iso_levels(values: &[f64], count: usize) -> Vec<f64> {
    let n = count.clamp(1, 24);
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    if !vmin.is_finite() || !vmax.is_finite() || (vmax - vmin).abs() < 1e-18 {
        return Vec::new();
    }
    (1..=n)
        .map(|k| vmin + (vmax - vmin) * (k as f64) / ((n + 1) as f64))
        .collect()
}

fn lerp_iso_edge(pa: DVec3, pb: DVec3, va: f64, vb: f64, iso: f64) -> DVec3 {
    let denom = vb - va;
    let t = if denom.abs() > 1e-30 {
        ((iso - va) / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    pa + (pb - pa) * t
}

fn push_oriented_iso_tri(
    out: &mut Vec<SurfaceTri>,
    a: DVec3,
    b: DVec3,
    c: DVec3,
    ref_dir: DVec3,
    iso: f32,
) {
    let cross = (b - a).cross(c - a);
    if cross.length_squared() <= 1e-30 {
        return;
    }
    let mut n = cross.normalize();
    let (p0, p1, p2) = if n.dot(ref_dir) < 0.0 {
        n = -n;
        (a, c, b)
    } else {
        (a, b, c)
    };
    let nf = [n.x as f32, n.y as f32, n.z as f32];
    out.push(SurfaceTri {
        p: [
            [p0.x as f32, p0.y as f32, p0.z as f32],
            [p1.x as f32, p1.y as f32, p1.z as f32],
            [p2.x as f32, p2.y as f32, p2.z as f32],
        ],
        n: [nf; 3],
        boundary_id: 0,
        domain: 0,
        color: [0.78, 0.80, 0.84],
        scalar: [iso; 3],
    });
}

fn march_tet_level(
    pts: [DVec3; 4],
    vals: [f64; 4],
    iso: f64,
    out: &mut Vec<SurfaceTri>,
) {
    let mut above = [0usize; 4];
    let mut below = [0usize; 4];
    let mut na = 0usize;
    let mut nb = 0usize;
    for i in 0..4 {
        if vals[i] >= iso {
            above[na] = i;
            na += 1;
        } else {
            below[nb] = i;
            nb += 1;
        }
    }
    if na == 0 || nb == 0 {
        return;
    }
    let iso_f = iso as f32;
    if na == 1 {
        let a = above[0];
        let p0 = lerp_iso_edge(pts[a], pts[below[0]], vals[a], vals[below[0]], iso);
        let p1 = lerp_iso_edge(pts[a], pts[below[1]], vals[a], vals[below[1]], iso);
        let p2 = lerp_iso_edge(pts[a], pts[below[2]], vals[a], vals[below[2]], iso);
        let ref_dir = pts[a] - (pts[below[0]] + pts[below[1]] + pts[below[2]]) / 3.0;
        push_oriented_iso_tri(out, p0, p1, p2, ref_dir, iso_f);
    } else if nb == 1 {
        let b = below[0];
        let p0 = lerp_iso_edge(pts[b], pts[above[0]], vals[b], vals[above[0]], iso);
        let p1 = lerp_iso_edge(pts[b], pts[above[1]], vals[b], vals[above[1]], iso);
        let p2 = lerp_iso_edge(pts[b], pts[above[2]], vals[b], vals[above[2]], iso);
        let ref_dir = (pts[above[0]] + pts[above[1]] + pts[above[2]]) / 3.0 - pts[b];
        push_oriented_iso_tri(out, p0, p1, p2, ref_dir, iso_f);
    } else {
        let a0 = above[0];
        let a1 = above[1];
        let b0 = below[0];
        let b1 = below[1];
        let q00 = lerp_iso_edge(pts[a0], pts[b0], vals[a0], vals[b0], iso);
        let q01 = lerp_iso_edge(pts[a0], pts[b1], vals[a0], vals[b1], iso);
        let q11 = lerp_iso_edge(pts[a1], pts[b1], vals[a1], vals[b1], iso);
        let q10 = lerp_iso_edge(pts[a1], pts[b0], vals[a1], vals[b0], iso);
        let ref_dir = (pts[a0] + pts[a1]) * 0.5 - (pts[b0] + pts[b1]) * 0.5;
        push_oriented_iso_tri(out, q00, q01, q11, ref_dir, iso_f);
        push_oriented_iso_tri(out, q00, q11, q10, ref_dir, iso_f);
    }
}

/// Extract 3D isosurface triangles across all tetrahedra using Marching Tetrahedra.
pub fn build_isosurface_tris(
    mesh: &MeshData,
    values: &[f64],
    levels: &[f64],
    disp_scale: Option<(&[[f64; 3]], f32)>,
) -> Vec<SurfaceTri> {
    if values.len() != mesh.nodes.len() || levels.is_empty() || mesh.tets.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for tet in &mesh.tets {
        let vals = [
            values[tet[0] as usize],
            values[tet[1] as usize],
            values[tet[2] as usize],
            values[tet[3] as usize],
        ];
        let tmin = vals[0].min(vals[1]).min(vals[2]).min(vals[3]);
        let tmax = vals[0].max(vals[1]).max(vals[2]).max(vals[3]);
        let mut has_any = false;
        for &iso in levels {
            if iso > tmin && iso <= tmax {
                has_any = true;
                break;
            }
        }
        if !has_any {
            continue;
        }
        let pts = match disp_scale {
            Some((disp, sc)) if disp.len() == mesh.nodes.len() => {
                let s = sc as f64;
                [
                    displaced_node_pos(mesh, disp, tet[0], s),
                    displaced_node_pos(mesh, disp, tet[1], s),
                    displaced_node_pos(mesh, disp, tet[2], s),
                    displaced_node_pos(mesh, disp, tet[3], s),
                ]
            }
            _ => [
                mesh.node_vec(tet[0]),
                mesh.node_vec(tet[1]),
                mesh.node_vec(tet[2]),
                mesh.node_vec(tet[3]),
            ],
        };
        for &iso in levels {
            if iso > tmin && iso <= tmax {
                march_tet_level(pts, vals, iso, &mut out);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 3D Streamlines (Bidirectional RK4 Integration in Tet Mesh)
// ---------------------------------------------------------------------------

/// Compute a continuous nodal 3D vector field (flux `-c ∇u` for scalar physics,
/// or displacement `u` for SolidMechanics) suitable for smooth RK4 streamline tracing.
pub fn compute_nodal_vector_field(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
) -> Result<Vec<[f64; 3]>, String> {
    let mesh = case.mesh.as_ref();
    if case.physics.is_structural() {
        if let Some(disp) = &case.result.displacement {
            if disp.len() == mesh.nodes.len() {
                return Ok(disp.as_ref().clone());
            }
        }
        return Err("固体力学工况缺少 3D 位移矢量场".to_owned());
    }
    if case.physics.uses_fluid() {
        if let Some(vel) = &case.result.velocity {
            if vel.len() == mesh.nodes.len() {
                return Ok(vel.as_ref().clone());
            }
        }
        return Err("流体工况缺少 3D 速度矢量场".to_owned());
    }
    let values = &case.result.values;
    if values.len() != mesh.nodes.len() {
        return Err("结果数组长度与网格节点数不匹配".to_owned());
    }
    check_external_multi_domain_flux(
        case,
        "外部求解器返回的替换网格未保留多域材料映射，无法计算多域流线矢量场",
    )?;
    let parsed_materials = parse_material_diffusivities(project, case.physics);
    let n = mesh.nodes.len();
    let mut accum = vec![DVec3::ZERO; n];
    let mut weight = vec![0.0f64; n];
    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let Some((centroid, vol, grad_u)) = tet_grad_vol_centroid(mesh, values, tet) else {
            continue;
        };
        let coeff = tet_diffusivity(project, case, &parsed_materials, params, ti, centroid)?;
        let flux = -coeff * grad_u;
        if !flux.is_finite() {
            continue;
        }
        for ni in tet {
            let idx = ni as usize;
            accum[idx] += flux * vol;
            weight[idx] += vol;
        }
    }
    Ok(accum
        .into_iter()
        .zip(weight)
        .map(|(v, w)| if w > 0.0 { (v / w).to_array() } else { [0.0; 3] })
        .collect())
}

fn sample_unit_dir(mesh: &MeshData, field: &[[f64; 3]], p: DVec3, min_mag: f64) -> Option<(DVec3, f64)> {
    let v = mesh.interpolate_vec3(field, p)?;
    let mag = v.length();
    if !mag.is_finite() || mag <= min_mag {
        return None;
    }
    Some((v / mag, mag))
}

fn rk4_step(
    mesh: &MeshData,
    field: &[[f64; 3]],
    p: DVec3,
    dt: f64,
    min_mag: f64,
) -> Option<(DVec3, f64)> {
    let (k1, m1) = sample_unit_dir(mesh, field, p, min_mag)?;
    let (k2, _) = sample_unit_dir(mesh, field, p + k1 * (0.5 * dt), min_mag)?;
    let (k3, _) = sample_unit_dir(mesh, field, p + k2 * (0.5 * dt), min_mag)?;
    let (k4, _) = sample_unit_dir(mesh, field, p + k3 * dt, min_mag)?;
    let next = p + (k1 + 2.0 * k2 + 2.0 * k3 + k4) * (dt / 6.0);
    let (_, m_next) = sample_unit_dir(mesh, field, next, min_mag)?;
    Some((next, 0.5 * (m1 + m_next)))
}

fn trace_streamline_half(
    mesh: &MeshData,
    field: &[[f64; 3]],
    seed: DVec3,
    dt: f64,
    max_steps: usize,
    min_mag: f64,
) -> Vec<(DVec3, f64)> {
    let mut pts = Vec::new();
    let mut cur = seed;
    for _ in 0..max_steps {
        let Some((next, mag)) = rk4_step(mesh, field, cur, dt, min_mag)
            .or_else(|| rk4_step(mesh, field, cur, dt * 0.25, min_mag))
        else {
            break;
        };
        if (next - cur).length_squared() <= 1e-24 {
            break;
        }
        pts.push((next, mag));
        cur = next;
    }
    pts
}

fn collect_streamline_seeds(
    mesh: &MeshData,
    field: &[[f64; 3]],
    count: usize,
    min_mag: f64,
) -> Vec<(DVec3, f64)> {
    let target = count.clamp(4, 150);
    let dims = (target as f64).cbrt().ceil() as usize;
    let nx = dims.max(2);
    let ny = dims.max(2);
    let nz = dims.max(2);
    let bmin = mesh.bbox.min;
    let ext = mesh.bbox.extents();
    let mut seeds = Vec::with_capacity(target);
    for ix in 0..nx {
        let fx = (ix as f64 + 0.5) / nx as f64;
        for iy in 0..ny {
            let fy = (iy as f64 + 0.5) / ny as f64;
            for iz in 0..nz {
                if seeds.len() >= target {
                    return seeds;
                }
                let fz = (iz as f64 + 0.5) / nz as f64;
                let p = DVec3::new(bmin.x + ext.x * fx, bmin.y + ext.y * fy, bmin.z + ext.z * fz);
                if let Some((_, mag)) = sample_unit_dir(mesh, field, p, min_mag) {
                    seeds.push((p, mag));
                }
            }
        }
    }
    seeds
}

/// Build colormap-colored 3D streamline line segments (with directional chevrons)
/// using bidirectional RK4 integration through the continuous nodal vector field.
pub fn build_streamline_segments(
    case: &CaseSolution,
    project: &Project,
    params: &HashMap<String, f64>,
    colormap: ColormapKind,
    count: usize,
    max_steps: usize,
) -> Result<Vec<([f32; 3], [f32; 3], [f32; 4])>, String> {
    let mesh = case.mesh.as_ref();
    if mesh.tets.is_empty() {
        return Ok(Vec::new());
    }
    let field = compute_nodal_vector_field(case, project, params)?;
    let max_mag = field
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .filter(|m| m.is_finite())
        .fold(0.0f64, f64::max);
    let diag = mesh.bbox.extents().length();
    if max_mag <= 1e-30 || !diag.is_finite() || diag <= 1e-12 {
        return Ok(Vec::new());
    }
    let min_mag = max_mag * 1e-5;
    let ext = mesh.bbox.extents();
    let min_dim = [ext.x, ext.y, ext.z]
        .into_iter()
        .filter(|&v| v > 1e-12 && v.is_finite())
        .fold(diag, f64::min);
    let step_len = (diag * 0.015).min(min_dim * 0.25).max(diag * 1e-4);
    let half_steps = max_steps.clamp(20, 400);
    let seeds = collect_streamline_seeds(mesh, &field, count, min_mag);
    let chevron_len = (diag * 0.018) as f32;

    let mut segs = Vec::new();
    for (seed, seed_mag) in seeds {
        let mut back = trace_streamline_half(mesh, &field, seed, -step_len, half_steps, min_mag);
        back.reverse();
        let fwd = trace_streamline_half(mesh, &field, seed, step_len, half_steps, min_mag);
        let mut poly: Vec<(DVec3, f64)> = Vec::with_capacity(back.len() + 1 + fwd.len());
        poly.extend(back);
        poly.push((seed, seed_mag));
        poly.extend(fwd);
        if poly.len() < 2 {
            continue;
        }
        for i in 0..(poly.len() - 1) {
            let (p0, m0) = poly[i];
            let (p1, m1) = poly[i + 1];
            let t = ((0.5 * (m0 + m1)) / max_mag).clamp(0.0, 1.0) as f32;
            let rgb = colormap_rgb(colormap, t);
            let col = [rgb[0], rgb[1], rgb[2], 0.95];
            let a = [p0.x as f32, p0.y as f32, p0.z as f32];
            let b = [p1.x as f32, p1.y as f32, p1.z as f32];
            segs.push((a, b, col));
            if i > 0 && i % 12 == 0 {
                let dir = (p1 - p0).as_vec3().normalize_or_zero();
                if dir.length_squared() > 0.5 {
                    let helper = if dir.x.abs() < 0.8 { glam::Vec3::X } else { glam::Vec3::Y };
                    let side = dir.cross(helper).normalize_or_zero();
                    let tip = p1.as_vec3();
                    let base = tip - dir * chevron_len;
                    let wing = side * (chevron_len * 0.45);
                    segs.push((tip.to_array(), (base + wing).to_array(), col));
                    segs.push((tip.to_array(), (base - wing).to_array(), col));
                }
            }
        }
    }
    Ok(segs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fem::solve_case;
    use crate::geometry::resolve_features;
    use crate::mesh::generate_mesh;
    use crate::model::{MeshPreset, Project};
    use std::sync::atomic::AtomicBool;

    #[test]
    fn colormap_stops_match_comsol_tables() {
        let close = |a: [f32; 3], b: [f32; 3]| {
            (0..3).all(|k| (a[k] - b[k]).abs() < 1e-5)
        };
        // data/colortables/Viridis.txt first and last rows.
        assert!(close(colormap_rgb(ColormapKind::Viridis, 0.0), [0.26700, 0.00487, 0.32942]));
        assert!(close(colormap_rgb(ColormapKind::Viridis, 1.0), [0.99325, 0.90616, 0.14394]));
        // data/colortables/Rainbow.txt weighted stops (first, middle, terminal).
        assert!(close(colormap_rgb(ColormapKind::Rainbow, 0.0), [0.10010, 0.09980, 0.50040]));
        assert!(close(colormap_rgb(ColormapKind::Rainbow, 0.5), [0.51981, 1.00000, 0.50000]));
        assert!(close(colormap_rgb(ColormapKind::Rainbow, 1.0), [0.46040, 0.00000, 0.00000]));
        for kind in ColormapKind::ALL {
            for i in 0..=32 {
                let c = colormap_rgb(kind, i as f32 / 32.0);
                assert!(c.iter().all(|v| (0.0..=1.0).contains(v)), "{kind:?} {c:?}");
            }
        }
    }

    #[test]
    fn slice_and_probe_work_on_demo() {
        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        let params = project.param_map();
        let features = resolve_features(&project, &params).unwrap();
        let mesh = generate_mesh(&project, &params).unwrap();
        let cancel = AtomicBool::new(false);
        let (res, _, _) = solve_case(&project, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        let slice = build_slice_tris(&mesh, &res.values, ClipAxis::X, 0.0);
        assert!(!slice.is_empty());
        assert!(slice.iter().all(|t| t.boundary_id == 0));
        let probes = evaluate_probes(&project.results.probes, &params, Some(&mesh), Some(&res.values));
        assert_eq!(probes.len(), 1);
        assert!(probes[0].value.is_some(), "{:?}", probes[0]);
        let cut = compute_cut_line(&project.results.cut_line, &params, Some(&mesh), Some(&res.values));
        assert!(cut.points.len() > 20, "{:?}", cut.message);
        assert!(cut.max.unwrap() > 293.15);

        // Exports: CSV, cut-line CSV and legacy VTK.
        let dir = std::env::temp_dir().join("comsolui_export_test");
        std::fs::create_dir_all(&dir).unwrap();
        let csv = dir.join("field.csv");
        let cut_csv = dir.join("cutline.csv");
        let vtk = dir.join("result.vtk");
        export_field_csv(&csv, &mesh, &res).unwrap();
        export_cutline_csv(&cut_csv, &cut, "K").unwrap();
        export_vtk(&vtk, &mesh, &res).unwrap();
        let csv_text = std::fs::read_to_string(&csv).unwrap();
        assert!(csv_text.contains("x,y,z,T_K"));
        assert_eq!(csv_text.lines().filter(|l| !l.starts_with('#')).count(), mesh.nodes.len() + 1);
        let cut_text = std::fs::read_to_string(&cut_csv).unwrap();
        assert!(cut_text.contains("arc_length_m,value_K"));
        let vtk_text = std::fs::read_to_string(&vtk).unwrap();
        assert!(vtk_text.contains("DATASET UNSTRUCTURED_GRID"));
        assert!(vtk_text.contains(&format!("POINTS {} double", mesh.nodes.len())));
        assert!(vtk_text.contains(&format!("CELLS {} {}", mesh.tets.len(), mesh.tets.len() * 5)));
        assert!(vtk_text.contains("SCALARS T double 1"));
    }

    #[test]
    fn dataset_and_plot_group_decoupling_works() {
        use crate::fem::CaseSolution;
        use crate::model::{DatasetDef, DatasetKind, PlotGroupDef, PlotGroupKind};

        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        project.results.ensure_defaults();
        let params = project.param_map();
        let features = resolve_features(&project, &params).unwrap();
        let mesh = generate_mesh(&project, &params).unwrap();
        let cancel = AtomicBool::new(false);
        let (res, stats, conv) =
            solve_case(&project, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        let case = Arc::new(CaseSolution {
            mesh: mesh.clone(),
            features: Arc::new(features),
            result: res,
            stats,
            convergence: conv,
            param_value: None,
            physics: project.physics.kind,
            case_label: "稳态".into(),
        });
        let cases = vec![case];
        let source = DatasetSource {
            cases: &cases,
            fallback_mesh: Some(mesh.as_ref()),
            sweep_parameter: None,
        };

        // Add an independent Y-axis cut plane dataset and bind a new slice plot group to it.
        project.results.datasets.push(DatasetDef {
            id: "cpl2".into(),
            name: "Y 截面".into(),
            kind: DatasetKind::CutPlane {
                source: "dset1".into(),
                axis: ClipAxis::Y,
                offset: 0.25,
            },
        });
        project.results.plot_groups.push(PlotGroupDef {
            id: "pg5".into(),
            name: "自定义 Y 剖切图".into(),
            dataset_id: "cpl2".into(),
            kind: PlotGroupKind::Slice3D {
                colormap: ColormapKind::Rainbow,
                colorbar: true,
            },
        });

        let pg1 = evaluate_plot_group("pg1", &project.results, &source, &params).unwrap();
        assert_eq!(pg1.mode, DisplayMode::SurfaceContour);
        assert!(matches!(pg1.dataset, ResolvedDataset::Volume { .. }));

        let pg5 = evaluate_plot_group("pg5", &project.results, &source, &params).unwrap();
        assert_eq!(pg5.mode, DisplayMode::SliceContour);
        assert_eq!(pg5.colormap, ColormapKind::Rainbow);
        match &pg5.dataset {
            ResolvedDataset::Slice { axis, tris, .. } => {
                assert_eq!(*axis, ClipAxis::Y);
                assert!(!tris.is_empty());
            }
            other => panic!("expected Slice dataset, got {other:?}"),
        }

        // Cycle detection on dataset sources.
        let cyclic = vec![
            DatasetDef {
                id: "a".into(),
                name: "A".into(),
                kind: DatasetKind::CutPlane { source: "b".into(), axis: ClipAxis::X, offset: 0.0 },
            },
            DatasetDef {
                id: "b".into(),
                name: "B".into(),
                kind: DatasetKind::CutPlane { source: "a".into(), axis: ClipAxis::Y, offset: 0.0 },
            },
        ];
        assert!(evaluate_dataset("a", &cyclic, &source, &params).is_err());
        assert!(evaluate_dataset("missing", &project.results.datasets, &source, &params).is_err());

        // Cycle error must not be swallowed when no solution cases exist.
        let empty_source = DatasetSource {
            cases: &[],
            fallback_mesh: Some(mesh.as_ref()),
            sweep_parameter: None,
        };
        let cyclic_line = vec![
            DatasetDef {
                id: "cln_bad".into(),
                name: "Bad Line".into(),
                kind: DatasetKind::CutLine3D {
                    source: "cpl_bad".into(),
                    cut_line: project.results.cut_line.clone(),
                },
            },
            DatasetDef {
                id: "cpl_bad".into(),
                name: "Bad Plane".into(),
                kind: DatasetKind::CutPlane {
                    source: "cln_bad".into(),
                    axis: ClipAxis::Z,
                    offset: 0.0,
                },
            },
        ];
        assert!(evaluate_dataset("cln_bad", &cyclic_line, &empty_source, &params).is_err());

        // Out-of-range solution case must error instead of silently clamping.
        let oob_ds = vec![DatasetDef {
            id: "dset_oob".into(),
            name: "OOB".into(),
            kind: DatasetKind::Solution { case_index: 5 },
        }];
        assert!(evaluate_dataset("dset_oob", &oob_ds, &source, &params).is_err());

        // Incompatible plot group -> dataset binding must error.
        project.results.plot_groups.push(PlotGroupDef {
            id: "pg_bad".into(),
            name: "Bad Line".into(),
            dataset_id: "dset1".into(),
            kind: PlotGroupKind::LineGraph1D,
        });
        assert!(evaluate_plot_group("pg_bad", &project.results, &source, &params).is_err());
        assert_eq!(csv_escape("probe,1"), "\"probe,1\"");
    }

    #[test]
    fn derived_values_volume_surface_flux_and_csv_match_analytical() {
        use crate::fem::CaseSolution;
        use crate::model::{
            CurrentBc, CurrentBcKind, DerivedValueDef, DerivedValueKind, GeometryFeature,
            GeometryKind, PhysicsKind,
        };

        // 1. Electric Currents: 0.1 x 0.04 x 0.04 m copper block (sigma = 5.96e7 S/m)
        // V(0) = 0, V(0.1) = 10 V -> V(x) = 100*x, E_x = -100 V/m, J_x = -5.96e9 A/m^2.
        // Cross-section A = 0.04 * 0.04 = 1.6e-3 m^2, Volume = 1.6e-4 m^3.
        // Total current exiting x = 0 (-X face, bid 1, outward n = -x) = +J_x * (-1) * A = +9.536e6 A.
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::ElectricCurrents;
        p.mesh.preset = MeshPreset::Coarser;
        p.geometry = vec![GeometryFeature {
            name: "铜块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.1".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.05".into(), "0.0".into(), "0.0".into()],
        }];
        p.physics.current.domain_sources.clear();
        p.physics.current.boundaries = vec![
            CurrentBc { id: 1, boundary: 1, selection: None, kind: CurrentBcKind::Ground, value: "0".into() },
            CurrentBc { id: 2, boundary: 2, selection: None, kind: CurrentBcKind::Potential, value: "10".into() },
        ];
        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let cancel = AtomicBool::new(false);
        let (res, stats, conv) =
            solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        let case = Arc::new(CaseSolution {
            mesh: mesh.clone(),
            features: Arc::new(features),
            result: res,
            stats,
            convergence: conv,
            param_value: None,
            physics: PhysicsKind::ElectricCurrents,
            case_label: "稳态".into(),
        });

        let defs = vec![
            DerivedValueDef {
                id: "dv1".into(),
                name: "体平均电势".into(),
                kind: DerivedValueKind::VolumeAverage,
                domain: Some(0),
                boundary: None,
                point: ["0".into(), "0".into(), "0".into()],
            },
            DerivedValueDef {
                id: "dv2".into(),
                name: "体电势积分".into(),
                kind: DerivedValueKind::VolumeIntegral,
                domain: None,
                boundary: None,
                point: ["0".into(), "0".into(), "0".into()],
            },
            DerivedValueDef {
                id: "dv3".into(),
                name: "右端面平均电势".into(),
                kind: DerivedValueKind::SurfaceAverage,
                domain: None,
                boundary: Some(2),
                point: ["0".into(), "0".into(), "0".into()],
            },
            DerivedValueDef {
                id: "dv4".into(),
                name: "左端面流出电流".into(),
                kind: DerivedValueKind::SurfaceFluxIntegral,
                domain: None,
                boundary: Some(1),
                point: ["0".into(), "0".into(), "0".into()],
            },
            DerivedValueDef {
                id: "dv5".into(),
                name: "中心点电势".into(),
                kind: DerivedValueKind::PointProbe,
                domain: None,
                boundary: None,
                point: ["0.05".into(), "0".into(), "0".into()],
            },
        ];

        let evals = evaluate_derived_values(&defs, &p, &params, &case);
        assert_eq!(evals.len(), 5);
        // Volume average of V(x) = 100*x on [0, 0.1] is 5.0 V.
        assert!((evals[0].value.unwrap() - 5.0).abs() < 1e-3, "vol avg = {:?}", evals[0]);
        assert!((evals[0].measure.unwrap() - 1.6e-4).abs() < 1e-7);
        // Volume integral = 5.0 * 1.6e-4 = 8.0e-4 V*m^3.
        assert!((evals[1].value.unwrap() - 8.0e-4).abs() < 1e-6, "vol int = {:?}", evals[1]);
        assert_eq!(evals[1].unit, "V·m³");
        // Surface average on x = 0.1 (bid 2) is 10.0 V.
        assert!((evals[2].value.unwrap() - 10.0).abs() < 1e-3, "surf avg = {:?}", evals[2]);
        assert!((evals[2].measure.unwrap() - 1.6e-3).abs() < 1e-6);
        // Outward current at x = 0 (bid 1): I = sigma * (10 / 0.1) * 1.6e-3 = 9.536e6 A.
        let exact_i = 5.96e7 * 100.0 * 1.6e-3;
        let rel_err = (evals[3].value.unwrap() - exact_i).abs() / exact_i;
        assert!(rel_err < 1e-3, "flux I = {:?}, exact = {exact_i}", evals[3]);
        assert_eq!(evals[3].unit, "A");
        // Point probe at x = 0.05 is 5.0 V.
        assert!((evals[4].value.unwrap() - 5.0).abs() < 1e-3, "probe = {:?}", evals[4]);

        // CSV export (single-case and multi-case sweep) via in-memory writer.
        let single_rows = evaluate_derived_values_sweep(&defs, &p, &params, &[case.clone()], None);
        let mut single_buf = Vec::new();
        write_derived_values_csv(&mut single_buf, &single_rows).unwrap();
        let single_text = String::from_utf8(single_buf).unwrap();
        assert!(single_text.contains("id,name,kind,scope,value,unit,measure"));
        assert!(single_text.contains("左端面流出电流"));

        let sweep_rows =
            evaluate_derived_values_sweep(&defs, &p, &params, &[case.clone(), case], Some("V0"));
        let mut sweep_buf = Vec::new();
        write_derived_values_csv(&mut sweep_buf, &sweep_rows).unwrap();
        let sweep_text = String::from_utf8(sweep_buf).unwrap();
        assert!(sweep_text.starts_with("case,param_value,"));
        assert_eq!(sweep_text.lines().count(), 3);
    }

    #[test]
    fn derived_values_form_assembly_excludes_internal_contact_faces() {
        use crate::fem::CaseSolution;
        use crate::model::{
            CurrentBc, CurrentBcKind, DerivedValueDef, DerivedValueKind, GeometryFeature,
            GeometryFinalization, GeometryKind, PhysicsKind,
        };

        // Two touching 0.05 x 0.04 x 0.04 m blocks forming a 0.1 x 0.04 x 0.04 m bar.
        // True exterior area = 2*(0.04*0.04) + 4*(0.1*0.04) = 0.0032 + 0.016 = 0.0192 m^2.
        // If internal contact faces were included, area would be 0.0192 + 2*(0.0016) = 0.0224 m^2.
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::ElectricCurrents;
        p.mesh.preset = MeshPreset::Coarser;
        p.geometry_finalization = GeometryFinalization::FormAssembly;
        p.geometry = vec![
            GeometryFeature {
                name: "左块".into(),
                material: 0,
                kind: GeometryKind::Box {
                    width: "0.05".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0.025".into(), "0.0".into(), "0.0".into()],
            },
            GeometryFeature {
                name: "右块".into(),
                material: 0,
                kind: GeometryKind::Box {
                    width: "0.05".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0.075".into(), "0.0".into(), "0.0".into()],
            },
        ];
        p.physics.current.domain_sources.clear();
        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        p.sync_identity_pairs(mesh.identity_pairs.clone());
        assert!(!p.active_identity_pairs(&mesh.identity_pairs).is_empty());

        let left_bid = mesh
            .boundaries
            .iter()
            .find(|b| b.domain == 0 && b.name.contains("-X"))
            .unwrap()
            .id;
        let right_bid = mesh
            .boundaries
            .iter()
            .find(|b| b.domain == 1 && b.name.contains("+X"))
            .unwrap()
            .id;
        p.physics.current.boundaries = vec![
            CurrentBc { id: 1, boundary: left_bid, selection: None, kind: CurrentBcKind::Ground, value: "0".into() },
            CurrentBc { id: 2, boundary: right_bid, selection: None, kind: CurrentBcKind::Potential, value: "10".into() },
        ];
        let cancel = AtomicBool::new(false);
        let (res, stats, conv) =
            solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        let case = Arc::new(CaseSolution {
            mesh: mesh.clone(),
            features: Arc::new(features),
            result: res,
            stats,
            convergence: conv,
            param_value: None,
            physics: PhysicsKind::ElectricCurrents,
            case_label: "稳态".into(),
        });

        let defs = vec![DerivedValueDef {
            id: "dv_ext".into(),
            name: "外表面平均电势".into(),
            kind: DerivedValueKind::SurfaceAverage,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
        }];
        let evals = evaluate_derived_values(&defs, &p, &params, &case);
        let area = evals[0].measure.unwrap();
        assert!(
            (area - 0.0192).abs() < 1e-5,
            "expected exterior area ~0.0192 m^2 (excluding internal contact seam), got {area}"
        );

        // Partial contact: small 0.02 x 0.02 x 0.02 m block touching part of a 0.05 x 0.04 x 0.04 m block.
        // Total surface area of big block = 2*(0.05*0.04 + 0.05*0.04 + 0.04*0.04) = 0.0112 m^2.
        // Total surface area of small block = 6*(0.02*0.02) = 0.0024 m^2.
        // Contact area = 0.02*0.02 = 0.0004 m^2 (removed from BOTH sides -> 2*0.0004 = 0.0008 m^2).
        // True exterior area = 0.0112 + 0.0024 - 0.0008 = 0.0128 m^2.
        let mut p2 = Project::demo();
        p2.physics.kind = PhysicsKind::ElectricCurrents;
        p2.mesh.preset = MeshPreset::Coarser;
        p2.geometry_finalization = GeometryFinalization::FormAssembly;
        p2.geometry = vec![
            GeometryFeature {
                name: "大块".into(),
                material: 0,
                kind: GeometryKind::Box {
                    width: "0.05".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0.025".into(), "0.0".into(), "0.0".into()],
            },
            GeometryFeature {
                name: "小块".into(),
                material: 0,
                kind: GeometryKind::Box {
                    width: "0.02".into(),
                    depth: "0.02".into(),
                    height: "0.02".into(),
                },
                position: ["0.06".into(), "0.0".into(), "0.0".into()],
            },
        ];
        p2.physics.current.domain_sources.clear();
        let params2 = p2.param_map();
        let features2 = resolve_features(&p2, &params2).unwrap();
        let mesh2 = generate_mesh(&p2, &params2).unwrap();
        p2.sync_identity_pairs(mesh2.identity_pairs.clone());
        let left_bid2 = mesh2
            .boundaries
            .iter()
            .find(|b| b.domain == 0 && b.name.contains("-X"))
            .unwrap()
            .id;
        let right_bid2 = mesh2
            .boundaries
            .iter()
            .find(|b| b.domain == 1 && b.name.contains("+X"))
            .unwrap()
            .id;
        p2.physics.current.boundaries = vec![
            CurrentBc { id: 1, boundary: left_bid2, selection: None, kind: CurrentBcKind::Ground, value: "0".into() },
            CurrentBc { id: 2, boundary: right_bid2, selection: None, kind: CurrentBcKind::Potential, value: "10".into() },
        ];
        let (res2, stats2, conv2) =
            solve_case(&p2, &params2, &mesh2, &features2, &cancel, &mut |_, _, _| {}).unwrap();
        let case2 = Arc::new(CaseSolution {
            mesh: mesh2.clone(),
            features: Arc::new(features2),
            result: res2,
            stats: stats2,
            convergence: conv2,
            param_value: None,
            physics: PhysicsKind::ElectricCurrents,
            case_label: "稳态".into(),
        });
        let evals2 = evaluate_derived_values(&defs, &p2, &params2, &case2);
        let area2 = evals2[0].measure.unwrap();
        assert!(
            (area2 - 0.0128).abs() < 1e-4,
            "expected partial-contact exterior area ~0.0128 m^2, got {area2}"
        );

        // Verify covered triangle vertex is excluded from exposed SurfaceMax/SurfaceMin.
        let tri = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
        ];
        // Contact covers the corner around (0,0) with u=10 up to x+y <= 0.5; max on exposed part is 5.0.
        let contact = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.5, 0.0, 0.0),
            DVec3::new(0.0, 0.5, 0.0),
        ];
        let (exp_a, _exp_i, exp_min, exp_max) =
            exposed_triangle_contribution(tri, [10.0, 0.0, 0.0], 0.5, &[contact], 1e-9).unwrap();
        assert!((exp_a - 0.375).abs() < 1e-9, "exp_a={exp_a}");
        assert!((exp_min - 0.0).abs() < 1e-9, "exp_min={exp_min}");
        assert!((exp_max - 5.0).abs() < 1e-9, "exp_max={exp_max}");
    }

    #[test]
    fn derived_nodal_flux_and_vector_arrows_match_analytical() {
        use crate::fem::CaseSolution;
        use crate::model::{
            CurrentBc, CurrentBcKind, GeometryFeature, GeometryKind, HeatBc, HeatBcKind,
            PhysicsKind, PlotQuantity,
        };

        // 0.1 x 0.04 x 0.04 m copper block, JouleHeating:
        // V(0) = 0, V(0.1) = 1.0 V -> |∇V| = 10 V/m.
        // T(0) = 300 K, T(0.1) = 400 K -> linear T gradient + small Joule heating.
        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::JouleHeating;
        p.mesh.preset = MeshPreset::Coarser;
        p.geometry = vec![GeometryFeature {
            name: "铜块".into(),
            material: 0,
            kind: GeometryKind::Box {
                width: "0.1".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.05".into(), "0.0".into(), "0.0".into()],
        }];
        p.physics.heat.domain_sources.clear();
        p.physics.current.domain_sources.clear();
        p.physics.current.boundaries = vec![
            CurrentBc { id: 1, boundary: 1, selection: None, kind: CurrentBcKind::Ground, value: "0".into() },
            CurrentBc { id: 2, boundary: 2, selection: None, kind: CurrentBcKind::Potential, value: "0.001".into() },
        ];
        p.physics.heat.boundaries = vec![
            HeatBc { id: 1, boundary: 1, selection: None, kind: HeatBcKind::Temperature, value: "300".into(), h: "10".into(), t_inf: "293.15".into() },
            HeatBc { id: 2, boundary: 2, selection: None, kind: HeatBcKind::Temperature, value: "400".into(), h: "10".into(), t_inf: "293.15".into() },
        ];
        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let cancel = AtomicBool::new(false);
        let (res, stats, conv) =
            solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        let case = CaseSolution {
            mesh: mesh.clone(),
            features: Arc::new(features),
            result: res,
            stats,
            convergence: conv,
            param_value: None,
            physics: PhysicsKind::JouleHeating,
            case_label: "稳态".into(),
        };

        let (v_vals, v_lbl, v_unit) =
            compute_plot_nodal_values(&case, &p, &params, PlotQuantity::ElectricPotential).unwrap();
        assert_eq!(v_vals.len(), mesh.nodes.len());
        assert_eq!(v_unit, "V");
        assert!(v_lbl.contains("电势"));
        assert!((v_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max) - 0.001).abs() < 1e-5);

        let (g_vals, _, g_unit) =
            compute_plot_nodal_values(&case, &p, &params, PlotQuantity::GradientMagnitude).unwrap();
        assert_eq!(g_unit, "K/m");
        let avg_g = g_vals.iter().sum::<f64>() / g_vals.len() as f64;
        assert!((avg_g - 1000.0).abs() / 1000.0 < 0.05, "avg |∇T| = {avg_g}");

        let (f_vals, _, f_unit) =
            compute_plot_nodal_values(&case, &p, &params, PlotQuantity::FluxMagnitude).unwrap();
        assert_eq!(f_unit, "W/m²");
        let avg_f = f_vals.iter().sum::<f64>() / f_vals.len() as f64;
        // Copper k = 400 W/(m*K), |q| ~ 400 * 1000 = 4.0e5 W/m^2.
        assert!((avg_f - 4.0e5).abs() / 4.0e5 < 0.05, "avg |q| = {avg_f}");

        let arrows = build_vector_arrows(&case, &p, &params, 1.0, 200).unwrap();
        assert!(!arrows.is_empty());
        assert_eq!(arrows.len() % 3, 0);
        // Heat flows from x=0.1 (400K) to x=0 (300K), so shaft dx < 0.
        let shaft = arrows[0];
        assert!(shaft.1[0] < shaft.0[0], "expected -X heat flux arrow, got {shaft:?}");
    }

    #[test]
    fn deformed_mesh_solid_quantities_and_surface_traction_work() {
        use crate::fem::CaseSolution;
        use crate::model::{
            DerivedValueDef, DerivedValueKind, GeometryFeature, GeometryKind, PhysicsKind,
            PlotQuantity, SolidBc, SolidBcKind,
        };

        let mut p = Project::demo();
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.mesh.preset = MeshPreset::Coarser;
        p.geometry = vec![GeometryFeature {
            name: "悬臂梁".into(),
            material: 6,
            kind: GeometryKind::Box { width: "0.10".into(), depth: "0.02".into(), height: "0.02".into() },
            position: ["0.05".into(), "0.0".into(), "0.0".into()],
        }];
        p.physics.solid.domain_sources.clear();
        let params = p.param_map();
        let features = resolve_features(&p, &params).unwrap();
        let mesh = generate_mesh(&p, &params).unwrap();
        let bid = |tag: &str| mesh.boundaries.iter().find(|b| b.name.contains(tag)).unwrap().id;
        p.physics.solid.boundaries = vec![
            SolidBc { id: 1, boundary: bid("-X"), selection: None, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true; 3] },
            SolidBc { id: 2, boundary: bid("-Y"), selection: None, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true; 3] },
            SolidBc { id: 3, boundary: bid("-Z"), selection: None, kind: SolidBcKind::Roller, values: ["0".into(), "0".into(), "0".into()], mask: [true; 3] },
            SolidBc { id: 4, boundary: bid("+X"), selection: None, kind: SolidBcKind::BoundaryLoad, values: ["1e8".into(), "0".into(), "0".into()], mask: [true; 3] },
        ];
        let cancel = AtomicBool::new(false);
        let (res, stats, conv) =
            solve_case(&p, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        let disp = res.displacement.as_ref().unwrap().clone();
        let scale = compute_auto_deform_scale(&mesh, &disp);
        assert!(scale > 1.0 && scale.is_finite());
        assert_eq!(resolve_deform_scale(&mesh, &disp, 0.0), scale);
        assert_eq!(resolve_deform_scale(&mesh, &disp, 25.0), 25.0);

        let orig_tris = mesh.surface_tris(&features, Some(&res.values));
        let def_tris = build_deformed_surface_tris(&mesh, &features, &res.values, &disp, scale);
        assert_eq!(orig_tris.len(), def_tris.len());
        let max_shift = orig_tris
            .iter()
            .zip(def_tris.iter())
            .flat_map(|(a, b)| (0..3).map(move |k| (a.p[k], b.p[k])))
            .map(|(va, vb)| ((vb[0] - va[0]).powi(2) + (vb[1] - va[1]).powi(2) + (vb[2] - va[2]).powi(2)).sqrt())
            .fold(0.0_f32, f32::max);
        assert!(max_shift > 1e-4);
        assert_eq!(build_deformed_wire_segments(&mesh, &disp, scale).len(), mesh.edges.len());

        let case = CaseSolution {
            mesh: mesh.clone(),
            features: Arc::new(features),
            result: res,
            stats,
            convergence: conv,
            param_value: None,
            physics: PhysicsKind::SolidMechanics,
            case_label: "稳态".into(),
        };
        let (vm_vals, vm_lbl, vm_unit) =
            compute_plot_nodal_values(&case, &p, &params, PlotQuantity::VonMisesStress).unwrap();
        assert_eq!(vm_vals.len(), mesh.nodes.len());
        assert_eq!(vm_unit, "Pa");
        assert!(vm_lbl.contains("Mises"));

        let (ux_vals, _, ux_unit) =
            compute_plot_nodal_values(&case, &p, &params, PlotQuantity::DisplacementX).unwrap();
        assert_eq!(ux_unit, "m");
        assert!(ux_vals.iter().copied().fold(0.0_f64, f64::max) > 1e-5);

        let dv = vec![DerivedValueDef {
            id: "fn".into(),
            name: "右端面法向拉力".into(),
            kind: DerivedValueKind::SurfaceFluxIntegral,
            domain: None,
            boundary: Some(bid("+X")),
            point: ["0".into(), "0".into(), "0".into()],
        }];
        let evals = evaluate_derived_values(&dv, &p, &params, &case);
        let f_n = evals[0].value.unwrap();
        assert!((f_n - 4.0e4).abs() / 4.0e4 < 1e-2, "expected F_n ~ 40000 N, got {f_n}");

        let sl = build_streamline_segments(&case, &p, &params, ColormapKind::Rainbow, 12, 40).unwrap();
        assert!(!sl.is_empty());
        assert!(sl.iter().all(|(a, b, c)| {
            a.iter().all(|v| v.is_finite())
                && b.iter().all(|v| v.is_finite())
                && c.iter().all(|v| (0.0..=1.0).contains(v))
        }));
    }

    #[test]
    fn isosurface_marching_tetrahedra_and_thin_plate_streamlines_work() {
        use crate::fem::CaseSolution;
        use crate::model::{GeometryFeature, GeometryKind, HeatBc, HeatBcKind, PhysicsKind};

        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::Coarser;
        p.geometry = vec![GeometryFeature {
            name: "测试块".into(),
            material: 0,
            kind: GeometryKind::Box { width: "0.10".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.05".into(), "0.0".into(), "0.0".into()],
        }];
        let params = p.param_map();
        let mesh = generate_mesh(&p, &params).unwrap();
        let linear_x: Vec<f64> = mesh.nodes.iter().map(|pt| pt[0]).collect();

        let levels = compute_auto_iso_levels(&linear_x, 3);
        assert_eq!(levels.len(), 3);
        assert!(levels[0] > 0.0 && levels[0] < levels[1] && levels[1] < levels[2] && levels[2] < 0.10);

        let tris = build_isosurface_tris(&mesh, &linear_x, &[0.05], None);
        assert!(!tris.is_empty());
        let mut total_area = 0.0_f64;
        for t in &tris {
            for v in &t.p {
                assert!((v[0] as f64 - 0.05).abs() < 1e-5);
            }
            let a = DVec3::new(t.p[0][0] as f64, t.p[0][1] as f64, t.p[0][2] as f64);
            let b = DVec3::new(t.p[1][0] as f64, t.p[1][1] as f64, t.p[1][2] as f64);
            let c = DVec3::new(t.p[2][0] as f64, t.p[2][1] as f64, t.p[2][2] as f64);
            total_area += 0.5 * (b - a).cross(c - a).length();
        }
        assert!((total_area - 0.0016).abs() < 1e-5, "area={total_area}");

        let shift_disp = vec![[0.01_f64, 0.0, 0.0]; mesh.nodes.len()];
        let def_tris = build_isosurface_tris(&mesh, &linear_x, &[0.05], Some((&shift_disp, 2.0)));
        assert_eq!(def_tris.len(), tris.len());
        assert!(def_tris.iter().all(|t| t.p.iter().all(|v| (v[0] as f64 - 0.07).abs() < 1e-5)));

        let mut thin = Project::demo();
        thin.mesh.preset = MeshPreset::Coarser;
        thin.geometry = vec![GeometryFeature {
            name: "薄板".into(),
            material: 0,
            kind: GeometryKind::Box { width: "0.10".into(), depth: "0.10".into(), height: "0.002".into() },
            position: ["0.0".into(), "0.0".into(), "0.0".into()],
        }];
        thin.physics.heat.domain_sources.clear();
        let tparams = thin.param_map();
        let tfeatures = resolve_features(&thin, &tparams).unwrap();
        let tmesh = generate_mesh(&thin, &tparams).unwrap();
        let bz_lo = tmesh.boundaries.iter().find(|b| b.name.contains("-Z")).unwrap().id;
        let bz_hi = tmesh.boundaries.iter().find(|b| b.name.contains("+Z")).unwrap().id;
        thin.physics.heat.boundaries = vec![
            HeatBc { id: 1, boundary: bz_lo, selection: None, kind: HeatBcKind::Temperature, value: "300".into(), h: "0".into(), t_inf: "300".into() },
            HeatBc { id: 2, boundary: bz_hi, selection: None, kind: HeatBcKind::Temperature, value: "400".into(), h: "0".into(), t_inf: "300".into() },
        ];
        let cancel = AtomicBool::new(false);
        let (tres, tstats, tconv) =
            solve_case(&thin, &tparams, &tmesh, &tfeatures, &cancel, &mut |_, _, _| {}).unwrap();
        let tcase = CaseSolution {
            mesh: tmesh,
            features: Arc::new(tfeatures),
            result: tres,
            stats: tstats,
            convergence: tconv,
            param_value: None,
            physics: PhysicsKind::HeatTransfer,
            case_label: "稳态".into(),
        };
        let thin_sl = build_streamline_segments(&tcase, &thin, &tparams, ColormapKind::Viridis, 12, 40).unwrap();
        assert!(!thin_sl.is_empty(), "expected non-empty streamlines in thin plate");
    }
}
