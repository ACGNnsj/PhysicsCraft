//! Post-processing: colormaps, slice-plane mesh generation, probes, cut lines,
//! CSV and legacy VTK export.

use crate::expr;
use crate::fem::{CaseSolution, FieldResult};
use crate::geometry::{Bounds, ResolvedFeature, SurfaceTri};
use crate::mesh::{boundary_face_outward_normals, coplanar_triangle_overlap, triangle_barycentric, MeshData, UniformGrid3D};
use crate::model::{
    ArbitraryPlaneDef, ClipAxis, ColormapKind, CutLineDef, CutPlaneMode, DatasetDef, DatasetKind,
    DerivedValueDef, DerivedValueKind, DisplayMode, PhysicsKind, PlotGroupKind, PlotQuantity,
    ProbeDef, Project, ResultsConfig, EPS0,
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

/// Authoritative resolved planar equation `p · normal = d` shared across
/// 3D slice triangulation, GPU viewport clipping, and CPU ray-picking clipping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedClipPlane {
    /// Unit normal vector (`|normal| == 1`).
    pub normal: DVec3,
    /// Signed offset `d = point · normal`.
    pub d: f64,
    /// Anchor point lying on the plane.
    pub point: DVec3,
}

impl ResolvedClipPlane {
    /// Build an orthogonal cut plane from a bounding box, axis, and normalized offset in `[-1, 1]`.
    pub fn from_axis_offset(bbox: Bounds, axis: ClipAxis, offset: f32) -> Self {
        let coord = slice_plane_coord(bbox, axis, offset);
        let c = bbox.center();
        let (normal, point) = match axis {
            ClipAxis::X => (DVec3::X, DVec3::new(coord, c.y, c.z)),
            ClipAxis::Y => (DVec3::Y, DVec3::new(c.x, coord, c.z)),
            ClipAxis::Z => (DVec3::Z, DVec3::new(c.x, c.y, coord)),
        };
        Self { normal, d: coord, point }
    }

    /// Evaluate an arbitrary `(point, normal)` plane definition against `params`,
    /// normalizing the normal vector and failing closed on zero/non-finite vectors.
    pub fn from_arbitrary(
        def: &ArbitraryPlaneDef,
        params: &HashMap<String, f64>,
    ) -> Result<Self, String> {
        let labels = ["x", "y", "z"];
        let mut pt = [0.0f64; 3];
        let mut nrm = [0.0f64; 3];
        for k in 0..3 {
            let p_str = def.point[k].trim();
            let n_str = def.normal[k].trim();
            if p_str.chars().count() > expr::MAX_COORD_EXPR_CHARS
                || n_str.chars().count() > expr::MAX_COORD_EXPR_CHARS
            {
                return Err(format!(
                    "斜切面坐标或法向表达式长度超过 {} 字符上限",
                    expr::MAX_COORD_EXPR_CHARS
                ));
            }
            pt[k] = expr::eval(p_str, params)
                .map_err(|e| format!("斜切面基准点 {}: {e}", labels[k]))?;
            nrm[k] = expr::eval(n_str, params)
                .map_err(|e| format!("斜切面法向 {}: {e}", labels[k]))?;
            if !pt[k].is_finite() || !nrm[k].is_finite() {
                return Err("斜切面基准点或法向包含非有限数值".to_owned());
            }
        }
        let n_raw = DVec3::new(nrm[0], nrm[1], nrm[2]);
        let len = n_raw.length();
        if len.is_infinite() {
            return Err("斜切面法向量长度溢出".to_owned());
        }
        if !len.is_finite() || len <= 1e-12 {
            return Err("斜切面法向量不能为零向量".to_owned());
        }
        let normal = n_raw / len;
        let point = DVec3::new(pt[0], pt[1], pt[2]);
        let d = point.dot(normal);
        if !d.is_finite() || !normal.is_finite() {
            return Err("斜切面平面方程参数不是有限数值".to_owned());
        }
        Ok(Self { normal, d, point })
    }

    /// Resolve either orthogonal or arbitrary cut-plane configuration.
    pub fn resolve(
        bbox: Bounds,
        mode: CutPlaneMode,
        axis: ClipAxis,
        offset: f32,
        arbitrary: &ArbitraryPlaneDef,
        params: &HashMap<String, f64>,
    ) -> Result<Self, String> {
        match mode {
            CutPlaneMode::Orthogonal => Ok(Self::from_axis_offset(bbox, axis, offset)),
            CutPlaneMode::Arbitrary => Self::from_arbitrary(arbitrary, params),
        }
    }

    /// Orient the clip half-space (`p · clip_n > clip_d` is discarded) so the side facing
    /// the camera is clipped away, exposing the interior cross-section.
    pub fn oriented_for_camera(self, eye: glam::Vec3, bbox_center: DVec3) -> (glam::Vec3, f32) {
        let eye_d = DVec3::new(eye.x as f64, eye.y as f64, eye.z as f64);
        let s = if (eye_d - bbox_center).dot(self.normal) >= 0.0 { 1.0 } else { -1.0 };
        ((self.normal * s).as_vec3(), (self.d * s) as f32)
    }
}

/// Build an exact marching-tetrahedra planar slice mesh through `mesh` for any [`ResolvedClipPlane`].
/// Triangles carry `boundary_id == 0` (slice marker) and linearly interpolated vertex scalars.
pub fn build_slice_tris_plane(
    mesh: &MeshData,
    values: &[f64],
    plane: ResolvedClipPlane,
) -> Vec<SurfaceTri> {
    if values.len() != mesh.nodes.len() || mesh.tets.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (ti, tet) in mesh.tets.iter().enumerate() {
        let pts = [
            DVec3::from_array(mesh.nodes[tet[0] as usize]),
            DVec3::from_array(mesh.nodes[tet[1] as usize]),
            DVec3::from_array(mesh.nodes[tet[2] as usize]),
            DVec3::from_array(mesh.nodes[tet[3] as usize]),
        ];
        let vals = [
            values[tet[0] as usize],
            values[tet[1] as usize],
            values[tet[2] as usize],
            values[tet[3] as usize],
        ];
        if !vals.iter().all(|v| v.is_finite()) {
            continue;
        }
        let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0);
        fields::slice_tet_by_plane(pts, vals, plane, dom, &mut out);
    }
    out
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
    let val_col = if unit.trim().is_empty() {
        "value".to_owned()
    } else {
        csv_escape(&format!("value_{}", unit.trim()))
    };
    writeln!(file, "arc_length_m,{val_col}").map_err(io_err)?;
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
    } else if case.result.buckling_factor.is_some() {
        "线性屈曲"
    } else if case.result.topology_density.is_some() {
        "拓扑优化"
    } else if !case.stats.external && project.study.kind == crate::model::StudyKind::Parametric {
        "参数扫描"
    } else if case.case_label.contains("稳态") {
        "稳态"
    } else if case.case_label.starts_with("t =") || case.case_label.contains("瞬态") {
        "瞬态"
    } else if project.study.kind == crate::model::StudyKind::Transient {
        "瞬态"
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
    /// Optional 2D axisymmetric 3D revolution settings `(angle_deg, segments)` so
    /// `DatasetKind::CutPlane` plots and CSV exports share the exact revolved cross-section.
    pub axisym_revolve: Option<(f32, usize)>,
    /// Optional custom nodal field override `(values, label, unit)` (e.g. for direct test injection).
    pub custom_field: Option<(&'a [f64], &'a str, &'a str)>,
    /// Optional project & active plot quantity so derived/custom expressions are evaluated
    /// against each dataset's bound `case_index` and effective case parameters.
    pub plot_quantity_ctx: Option<(&'a Project, PlotQuantity)>,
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
        mode: CutPlaneMode,
        axis: ClipAxis,
        offset: f32,
        plane: ResolvedClipPlane,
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

fn resolve_nodal_override_for_case(
    case: &CaseSolution,
    mesh: &MeshData,
    result: &FieldResult,
    source: &DatasetSource<'_>,
    eff_params: &HashMap<String, f64>,
) -> Result<Option<(Vec<f64>, String, String)>, EvalError> {
    if let Some((cv, cl, cu)) = source.custom_field {
        if cv.len() != mesh.nodes.len() {
            return Err(EvalError::Other("自定义场节点数与目标工况网格不匹配".to_owned()));
        }
        return Ok(Some((cv.to_vec(), cl.to_owned(), cu.to_owned())));
    }
    if let Some((project, qty)) = source.plot_quantity_ctx {
        if qty != PlotQuantity::Primary {
            match compute_plot_nodal_values(case, project, eff_params, qty) {
                Ok((vals, lbl, unit)) if vals.len() == mesh.nodes.len() => {
                    return Ok(Some((vals, lbl, unit)));
                }
                Ok(_) => {
                    return Err(EvalError::Other("自定义表达式节点数与网格不匹配".to_owned()));
                }
                Err(e) if qty == PlotQuantity::CustomExpression => {
                    return Err(EvalError::Other(e));
                }
                Err(_) => {}
            }
        }
    }
    let _ = result;
    Ok(None)
}

fn format_field_label(label: &str, unit: &str) -> String {
    if unit.is_empty() {
        label.to_owned()
    } else {
        format!("{label} [{unit}]")
    }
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
        DatasetKind::CutPlane { source: src_id, axis, offset, mode, arbitrary } => {
            let upstream = evaluate_dataset_inner(src_id, datasets, source, params, visiting)?;
            let (case, mesh, features, mut result, case_params) = match upstream.resolved {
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
            let eff_params = case_params.as_ref().unwrap_or(params);
            let active_vals_owned =
                if let Some((vals, lbl, unit)) =
                    resolve_nodal_override_for_case(&case, &mesh, &result, source, eff_params)?
                {
                    result.field_name.clone_from(&lbl);
                    result.field = lbl;
                    result.unit = unit;
                    Some(vals)
                } else {
                    None
                };
            let active_vals = active_vals_owned.as_deref().unwrap_or(&result.values);
            let (plane, tris) = if let Some((angle_deg, segments)) = source.axisym_revolve {
                let (_, rev_bbox) = build_axisymmetric_revolved_tris(
                    &mesh,
                    &features,
                    active_vals,
                    None,
                    angle_deg,
                    segments,
                );
                let pl = ResolvedClipPlane::resolve(
                    rev_bbox,
                    *mode,
                    *axis,
                    *offset,
                    arbitrary,
                    eff_params,
                )
                .map_err(EvalError::Other)?;
                let t = build_axisymmetric_revolved_slice_tris_plane(
                    &mesh,
                    active_vals,
                    None,
                    angle_deg,
                    segments,
                    pl,
                );
                (pl, t)
            } else {
                let pl = ResolvedClipPlane::resolve(
                    mesh.bbox,
                    *mode,
                    *axis,
                    *offset,
                    arbitrary,
                    eff_params,
                )
                .map_err(EvalError::Other)?;
                let t = match mode {
                    CutPlaneMode::Orthogonal => build_slice_tris(&mesh, active_vals, *axis, *offset),
                    CutPlaneMode::Arbitrary => build_slice_tris_plane(&mesh, active_vals, pl),
                };
                (pl, t)
            };
            Ok(EvalOutput {
                resolved: ResolvedDataset::Slice {
                    case,
                    mesh,
                    features,
                    result,
                    case_params,
                    mode: *mode,
                    axis: *axis,
                    offset: *offset,
                    plane,
                    tris,
                },
                case_params: upstream.case_params,
            })
        }
        DatasetKind::CutLine3D { source: src_id, cut_line } => {
            match evaluate_dataset_inner(src_id, datasets, source, params, visiting) {
                Ok(EvalOutput {
                    resolved:
                        ResolvedDataset::Volume { case, mesh, result, .. }
                        | ResolvedDataset::Slice { case, mesh, result, .. },
                    case_params,
                }) => {
                    let eff_params = case_params.as_ref().unwrap_or(params);
                    let (cut, unit, field_label) = if source.custom_field.is_none() {
                        if let Some((project, PlotQuantity::CustomExpression)) = source.plot_quantity_ctx {
                            let expr_src = project.results.custom_expr.trim();
                            let cu = project.results.custom_expr_unit.trim().to_owned();
                            let lbl = format_field_label(expr_src, &cu);
                            let cut = compute_cut_line_expression(cut_line, &case, project, eff_params, expr_src)
                                .map_err(EvalError::Other)?;
                            (cut, cu, lbl)
                        } else if let Some((vals, cl, cu)) =
                            resolve_nodal_override_for_case(&case, &mesh, &result, source, eff_params)?
                        {
                            let lbl = format_field_label(&cl, &cu);
                            (compute_cut_line(cut_line, eff_params, Some(&mesh), Some(&vals)), cu, lbl)
                        } else {
                            (
                                compute_cut_line(cut_line, eff_params, Some(&mesh), Some(&result.values)),
                                result.unit.clone(),
                                result.label_with_unit(),
                            )
                        }
                    } else if let Some((vals, cl, cu)) =
                        resolve_nodal_override_for_case(&case, &mesh, &result, source, eff_params)?
                    {
                        let lbl = format_field_label(&cl, &cu);
                        (compute_cut_line(cut_line, eff_params, Some(&mesh), Some(&vals)), cu, lbl)
                    } else {
                        (
                            compute_cut_line(cut_line, eff_params, Some(&mesh), Some(&result.values)),
                            result.unit.clone(),
                            result.label_with_unit(),
                        )
                    };
                    Ok(EvalOutput {
                        resolved: ResolvedDataset::CutLine {
                            cut,
                            unit,
                            field_label,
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
                        ResolvedDataset::Volume { case, mesh, result, .. }
                        | ResolvedDataset::Slice { case, mesh, result, .. },
                    case_params,
                }) => {
                    let eff_params = case_params.as_ref().unwrap_or(params);
                    let (evals, unit, field_label) = if source.custom_field.is_none() {
                        if let Some((project, PlotQuantity::CustomExpression)) = source.plot_quantity_ctx {
                            let expr_src = project.results.custom_expr.trim();
                            let cu = project.results.custom_expr_unit.trim().to_owned();
                            let lbl = format_field_label(expr_src, &cu);
                            let evals = evaluate_probes_expression(probes, &case, project, eff_params, expr_src)
                                .map_err(EvalError::Other)?;
                            (evals, cu, lbl)
                        } else if let Some((vals, cl, cu)) =
                            resolve_nodal_override_for_case(&case, &mesh, &result, source, eff_params)?
                        {
                            let lbl = format_field_label(&cl, &cu);
                            (evaluate_probes(probes, eff_params, Some(&mesh), Some(&vals)), cu, lbl)
                        } else {
                            (
                                evaluate_probes(probes, eff_params, Some(&mesh), Some(&result.values)),
                                result.unit.clone(),
                                result.label_with_unit(),
                            )
                        }
                    } else if let Some((vals, cl, cu)) =
                        resolve_nodal_override_for_case(&case, &mesh, &result, source, eff_params)?
                    {
                        let lbl = format_field_label(&cl, &cu);
                        (evaluate_probes(probes, eff_params, Some(&mesh), Some(&vals)), cu, lbl)
                    } else {
                        (
                            evaluate_probes(probes, eff_params, Some(&mesh), Some(&result.values)),
                            result.unit.clone(),
                            result.label_with_unit(),
                        )
                    };
                    Ok(EvalOutput {
                        resolved: ResolvedDataset::Probes {
                            evals,
                            unit,
                            field_label,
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
            let col = if result.unit.trim().is_empty() {
                csv_escape(&result.field_name)
            } else {
                csv_escape(&format!("{}_{}", result.field_name, result.unit.trim()))
            };
            writeln!(file, "x,y,z,{col}").map_err(io_err)?;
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
            let col = if unit.trim().is_empty() {
                "value".to_owned()
            } else {
                csv_escape(&format!("value_{}", unit.trim()))
            };
            writeln!(file, "name,x,y,z,{col}").map_err(io_err)?;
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

mod derived;
mod fields;
#[allow(unused_imports)]
pub use derived::{
    evaluate_derived_values, evaluate_derived_values_sweep, export_derived_values_csv,
    write_derived_values_csv, DerivedSweepRow, DerivedValueEval,
};
#[allow(unused_imports)]
pub use fields::{
    build_axisymmetric_revolved_isosurface_tris, build_axisymmetric_revolved_slice_tris,
    build_axisymmetric_revolved_slice_tris_plane, build_axisymmetric_revolved_streamline_segments,
    build_axisymmetric_revolved_tris, build_axisymmetric_revolved_vector_arrows,
    build_deformed_slice_tris, build_deformed_slice_tris_plane, build_deformed_surface_tris,
    build_deformed_wire_segments, build_isosurface_tris, build_streamline_segments,
    build_vector_arrows, compute_auto_deform_scale, compute_auto_iso_levels,
    compute_cut_line_expression, compute_nodal_vector_field, compute_plot_nodal_values,
    deformed_bbox, evaluate_nodal_expression, evaluate_point_expression,
    evaluate_probes_expression, resolve_deform_scale,
};
#[allow(unused_imports)]
use derived::*;
#[allow(unused_imports)]
use fields::*;

#[cfg(test)]
mod tests;
