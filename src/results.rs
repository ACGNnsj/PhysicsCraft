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
                PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating => &mat.k,
                PhysicsKind::Electrostatics => &mat.eps_r,
                PhysicsKind::ElectricCurrents => &mat.sigma,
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
        PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating | PhysicsKind::ElectricCurrents => val,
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

    let needs_flux = defs
        .iter()
        .any(|d| d.kind == DerivedValueKind::SurfaceFluxIntegral);
    let needs_all_exterior_surface = defs
        .iter()
        .any(|d| d.kind.is_surface() && d.boundary.is_none());
    let active_pairs = if needs_all_exterior_surface {
        project.active_identity_pairs(&mesh.identity_pairs)
    } else {
        Vec::new()
    };
    let untagged_external_multi_domain =
        case.stats.external && case.features.len() > 1 && mesh.domains.len() != case.features.len();

    let mut face_parent: HashMap<[u32; 3], usize> = HashMap::new();
    let mut face_normals: Vec<Option<DVec3>> = Vec::new();
    let mut parsed_materials: Vec<Result<(String, expr::Expr), String>> = Vec::new();
    if needs_flux || !active_pairs.is_empty() {
        face_normals = boundary_face_outward_normals(&mesh.nodes, &mesh.tets, &mesh.boundary_faces);
    }
    let internal_overlaps = if !active_pairs.is_empty() {
        internal_interface_overlaps(&active_pairs, mesh, &face_normals)
    } else {
        Vec::new()
    };
    if needs_flux {
        parsed_materials = parse_material_diffusivities(project, physics);
        let tet_faces = [[0usize, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
        for (ti, t) in mesh.tets.iter().enumerate() {
            for f in &tet_faces {
                let mut key = [t[f[0]], t[f[1]], t[f[2]]];
                key.sort_unstable();
                face_parent.entry(key).or_insert(ti);
            }
        }
    }

    let mut out = Vec::with_capacity(defs.len());
    for def in defs {
        let unit = derived_unit(def.kind, physics);
        let scope_label = derived_scope_label(def, mesh);
        let name = if def.name.trim().is_empty() {
            def.kind.label().to_owned()
        } else {
            def.name.trim().to_owned()
        };
        if values.len() != mesh.nodes.len() {
            out.push(DerivedValueEval {
                id: def.id.clone(),
                name,
                kind: def.kind,
                scope_label,
                value: None,
                unit,
                measure: None,
                message: Some("结果数组长度与网格节点数不匹配".to_owned()),
            });
            continue;
        }
        let eval = match def.kind {
            DerivedValueKind::VolumeAverage
            | DerivedValueKind::VolumeIntegral
            | DerivedValueKind::VolumeMax
            | DerivedValueKind::VolumeMin => {
                if def.domain.is_some() && untagged_external_multi_domain {
                    (
                        None,
                        None,
                        Some("外部求解器返回的替换网格未保留多域映射，无法按单个域统计（请切换为“全部域”）".to_owned()),
                    )
                } else {
                let mut vol_sum = 0.0f64;
                let mut int_sum = 0.0f64;
                let mut vmin = f64::INFINITY;
                let mut vmax = f64::NEG_INFINITY;
                let mut count = 0usize;
                for (ti, tet) in mesh.tets.iter().enumerate() {
                    let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
                    if let Some(target_dom) = def.domain {
                        if dom != target_dom {
                            continue;
                        }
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
                    let u_avg = 0.25 * (u[0] + u[1] + u[2] + u[3]);
                    vol_sum += vol;
                    int_sum += u_avg * vol;
                    for &uv in &u {
                        vmin = vmin.min(uv);
                        vmax = vmax.max(uv);
                    }
                    count += 1;
                }
                if count == 0 || vol_sum <= 0.0 {
                    (None, None, Some("选定域内没有有效单元".to_owned()))
                } else {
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
                }
            }
            DerivedValueKind::SurfaceAverage
            | DerivedValueKind::SurfaceIntegral
            | DerivedValueKind::SurfaceMax
            | DerivedValueKind::SurfaceMin => {
                let mut area_sum = 0.0f64;
                let mut int_sum = 0.0f64;
                let mut smin = f64::INFINITY;
                let mut smax = f64::NEG_INFINITY;
                let mut count = 0usize;
                for (fi, face) in mesh.boundary_faces.iter().enumerate() {
                    if let Some(target_bid) = def.boundary {
                        if face.boundary_id != target_bid {
                            continue;
                        }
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
                    (None, None, Some("选定边界内没有有效面片".to_owned()))
                } else {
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
            }
            DerivedValueKind::SurfaceFluxIntegral => {
                if untagged_external_multi_domain {
                    (
                        None,
                        None,
                        Some("外部求解器返回的替换网格未保留多域材料映射，无法计算多域法向通量积分".to_owned()),
                    )
                } else {
                let mut area_sum = 0.0f64;
                let mut flux_sum = 0.0f64;
                let mut count = 0usize;
                let mut err: Option<String> = None;
                for (fi, face) in mesh.boundary_faces.iter().enumerate() {
                    if let Some(target_bid) = def.boundary {
                        if face.boundary_id != target_bid {
                            continue;
                        }
                    }
                    let Some(outward) = face_normals.get(fi).copied().flatten() else {
                        continue;
                    };
                    let mut key = face.tri;
                    key.sort_unstable();
                    let Some(&ti) = face_parent.get(&key) else {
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
                        internal_overlaps.get(fi).map(Vec::as_slice).unwrap_or(&[])
                    } else {
                        &[]
                    };
                    let Some((area, _, _, _)) = exposed_triangle_contribution(
                        [p0, p1, p2],
                        [0.0; 3],
                        raw_area,
                        polys,
                        mesh.contact_tol,
                    ) else {
                        continue;
                    };
                    let tet = mesh.tets[ti];
                    let tp = [
                        mesh.node_vec(tet[0]),
                        mesh.node_vec(tet[1]),
                        mesh.node_vec(tet[2]),
                        mesh.node_vec(tet[3]),
                    ];
                    let j = glam::DMat3::from_cols(tp[1] - tp[0], tp[2] - tp[0], tp[3] - tp[0]);
                    let det = j.determinant();
                    if det.abs() < 1e-26 || !det.is_finite() {
                        continue;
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
                    let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
                    let mat_idx = case
                        .features
                        .get(dom)
                        .map(|f| f.material)
                        .or_else(|| mesh.domains.get(dom).map(|d| d.material))
                        .unwrap_or(0);
                    let centroid = (tp[0] + tp[1] + tp[2] + tp[3]) * 0.25;
                    match eval_material_diffusivity_at(&parsed_materials, physics, mat_idx, params, centroid) {
                        Ok(coeff) => {
                            let outward_flux = -coeff * grad_u.dot(outward);
                            flux_sum += outward_flux * area;
                            area_sum += area;
                            count += 1;
                        }
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = err {
                    (None, None, Some(e))
                } else if count == 0 || area_sum <= 0.0 {
                    (None, None, Some("选定边界内没有有效面片".to_owned()))
                } else if flux_sum.is_finite() {
                    (Some(flux_sum), Some(area_sum), None)
                } else {
                    (None, Some(area_sum), Some("通量积分结果非有限数值".to_owned()))
                }
                }
            }
            DerivedValueKind::PointProbe => {
                let mut xyz = [0.0f64; 3];
                let mut err: Option<String> = None;
                for k in 0..3 {
                    match expr::eval(&def.point[k], params) {
                        Ok(v) => xyz[k] = v,
                        Err(e) => {
                            err = Some(format!("坐标 {}: {e}", ["x", "y", "z"][k]));
                            break;
                        }
                    }
                }
                if let Some(e) = err {
                    (None, None, Some(e))
                } else {
                    let pt = DVec3::new(xyz[0], xyz[1], xyz[2]);
                    match mesh.interpolate(values, pt) {
                        Some(v) => (Some(v), None, None),
                        None => (None, None, Some("探针点位于几何域之外".to_owned())),
                    }
                }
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
        PlotQuantity::ElectricPotential => {
            if let Some(sec) = &case.result.secondary_values {
                if sec.len() == mesh.nodes.len() {
                    return Ok((sec.clone(), "电势 V".to_owned(), "V".to_owned()));
                }
            }
            Err("当前工况无电势副场（仅焦耳热耦合求解包含）".to_owned())
        }
        PlotQuantity::GradientMagnitude | PlotQuantity::FluxMagnitude => {
            let needs_flux = qty == PlotQuantity::FluxMagnitude;
            let untagged_external_multi_domain = case.stats.external
                && case.features.len() > 1
                && mesh.domains.len() != case.features.len();
            if needs_flux && untagged_external_multi_domain {
                return Err(
                    "外部求解器返回的替换网格未保留多域材料映射，无法计算多域通量模".to_owned(),
                );
            }
            let parsed_materials = if needs_flux {
                parse_material_diffusivities(project, case.physics)
            } else {
                Vec::new()
            };
            let n = mesh.nodes.len();
            let mut accum = vec![0.0f64; n];
            let mut weight = vec![0.0f64; n];
            for (ti, tet) in mesh.tets.iter().enumerate() {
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
                    continue;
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
                let mag = if needs_flux {
                    let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
                    let mat_idx = case
                        .features
                        .get(dom)
                        .map(|f| f.material)
                        .or_else(|| mesh.domains.get(dom).map(|d| d.material))
                        .unwrap_or(0);
                    let centroid = (tp[0] + tp[1] + tp[2] + tp[3]) * 0.25;
                    let coeff = eval_material_diffusivity_at(
                        &parsed_materials,
                        case.physics,
                        mat_idx,
                        params,
                        centroid,
                    )?;
                    (coeff * grad_u).length()
                } else {
                    grad_u.length()
                };
                if !mag.is_finite() {
                    continue;
                }
                for &ni in tet {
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
            let (label, unit) = if needs_flux {
                match case.physics {
                    PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating => {
                        ("热通量模 |q|", "W/m²")
                    }
                    PhysicsKind::Electrostatics => ("电位移模 |D|", "C/m²"),
                    PhysicsKind::ElectricCurrents => ("电流密度模 |J|", "A/m²"),
                }
            } else {
                match case.physics {
                    PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating => {
                        ("温度梯度模 |∇T|", "K/m")
                    }
                    PhysicsKind::Electrostatics | PhysicsKind::ElectricCurrents => {
                        ("电场强度模 |E|", "V/m")
                    }
                }
            };
            Ok((nodal, label.to_owned(), unit.to_owned()))
        }
    }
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
    let untagged_external_multi_domain = case.stats.external
        && case.features.len() > 1
        && mesh.domains.len() != case.features.len();
    if untagged_external_multi_domain {
        return Err("外部求解器返回的替换网格未保留多域材料映射，无法生成多域通量矢量箭头".to_owned());
    }
    let parsed_materials = parse_material_diffusivities(project, case.physics);
    let max_count = max_arrows.clamp(16, 4000);
    let stride = (mesh.tets.len() / max_count).max(1);

    let mut samples: Vec<(DVec3, DVec3)> = Vec::with_capacity(max_count.min(mesh.tets.len()));
    let mut max_mag = 0.0f64;
    for (ti, tet) in mesh.tets.iter().enumerate().step_by(stride) {
        if samples.len() >= max_count {
            break;
        }
        let tp = [
            mesh.node_vec(tet[0]),
            mesh.node_vec(tet[1]),
            mesh.node_vec(tet[2]),
            mesh.node_vec(tet[3]),
        ];
        let j = glam::DMat3::from_cols(tp[1] - tp[0], tp[2] - tp[0], tp[3] - tp[0]);
        let det = j.determinant();
        if det.abs() < 1e-26 || !det.is_finite() {
            continue;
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
        let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
        let mat_idx = case
            .features
            .get(dom)
            .map(|f| f.material)
            .or_else(|| mesh.domains.get(dom).map(|d| d.material))
            .unwrap_or(0);
        let centroid = (tp[0] + tp[1] + tp[2] + tp[3]) * 0.25;
        let coeff =
            eval_material_diffusivity_at(&parsed_materials, case.physics, mat_idx, params, centroid)?;
        let flux = -coeff * grad_u;
        let mag = flux.length();
        if !mag.is_finite() || mag <= 1e-30 {
            continue;
        }
        max_mag = max_mag.max(mag);
        samples.push((centroid, flux));
    }

    if max_mag <= 1e-30 || samples.is_empty() {
        return Ok(Vec::new());
    }

    let diag = mesh.bbox.extents().length() as f32;
    if !diag.is_finite() || diag <= 0.0 {
        return Ok(Vec::new());
    }
    let base_len = diag * 0.055 * scale.clamp(0.1, 5.0);
    let mut segs = Vec::with_capacity(samples.len() * 3);
    for (centroid, flux) in samples {
        let mag = flux.length();
        let dir = (flux / mag).as_vec3();
        let ratio = ((mag / max_mag) as f32).clamp(0.18, 1.0);
        let len = base_len * ratio;
        let c = centroid.as_vec3();
        let start = c - dir * (0.4 * len);
        let tip = start + dir * len;

        let helper = if dir.x.abs() < 0.8 {
            glam::Vec3::X
        } else {
            glam::Vec3::Y
        };
        let side = dir.cross(helper).normalize_or_zero();
        let head_len = 0.30 * len;
        let head_w = 0.14 * len;
        let b1 = tip - dir * head_len + side * head_w;
        let b2 = tip - dir * head_len - side * head_w;

        segs.push((start.to_array(), tip.to_array()));
        segs.push((tip.to_array(), b1.to_array()));
        segs.push((tip.to_array(), b2.to_array()));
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
            features,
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
            features,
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
            features: features2,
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
            features,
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
}
