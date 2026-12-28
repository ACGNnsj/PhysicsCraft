//! Post-processing: colormaps, slice-plane mesh generation, probes, cut lines,
//! CSV and legacy VTK export.

use crate::expr;
use crate::fem::{CaseSolution, FieldResult};
use crate::geometry::{Bounds, ResolvedFeature, SurfaceTri};
use crate::mesh::MeshData;
use crate::model::{
    ClipAxis, ColormapKind, CutLineDef, DatasetDef, DatasetKind, DisplayMode, PlotGroupKind,
    ProbeDef, ResultsConfig,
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
    Ok(())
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
        mesh: Arc<MeshData>,
        features: Vec<ResolvedFeature>,
        result: FieldResult,
    },
    Slice {
        mesh: Arc<MeshData>,
        features: Vec<ResolvedFeature>,
        result: FieldResult,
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
                    mesh: case.mesh.clone(),
                    features: case.features.clone(),
                    result: case.result.clone(),
                },
                case_params,
            })
        }
        DatasetKind::CutPlane { source: src_id, axis, offset } => {
            let upstream = evaluate_dataset_inner(src_id, datasets, source, params, visiting)?;
            let (mesh, features, result) = match upstream.resolved {
                ResolvedDataset::Volume { mesh, features, result }
                | ResolvedDataset::Slice { mesh, features, result, .. } => (mesh, features, result),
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
                    mesh,
                    features,
                    result,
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
            features,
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
}
