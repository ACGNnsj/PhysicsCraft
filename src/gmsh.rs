//! Gmsh external tetrahedral mesher & STEP/IGES CAD import bridge:
//! - Generates OpenCASCADE `.geo` scripts from PhysicsCraft parametric CAD geometry
//!   (Box, Cylinder, Sphere, Cone, Torus, Extrude2D, Mirror, Boolean Union/Difference/Intersection)
//!   with `FormUnion` (`BooleanFragments`) vs `FormAssembly` and per-domain local sizing.
//! - Supports importing industrial `.step` / `.stp` / `.iges` / `.igs` CAD files via OpenCASCADE
//!   `ShapeFromFile(...)` and meshing them into 3D tetrahedra.
//! - Invokes `gmsh -3 -format msh4` and loads the resulting ASCII `.msh` v4.1 file directly
//!   through `crate::mesh_import::import_mesh_file`.

use crate::expr;
use crate::mesh::MeshData;
use crate::mesh_import::import_mesh_file;
use crate::model::{
    BooleanOp, GeometryFeature, GeometryFinalization, GeometryKind, LocalSizeTarget, MeshPreset,
    MirrorAxis, Project, SelectionRule,
};
use crate::topology::{EntityDim, TopologyTable};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone, Debug)]
pub enum GmshSource {
    ParametricGeometry,
    CadFile(PathBuf),
}

#[derive(Clone, Debug)]
pub struct GmshOptions {
    pub source: GmshSource,
    /// Optional global characteristic mesh size [m]. `None` derives from `MeshPreset` and model scale.
    pub target_size: Option<f64>,
    /// Feature angle [deg] for boundary face grouping when importing the generated `.msh`.
    pub feature_angle_deg: f64,
    pub gmsh_bin_override: String,
    /// Emit binary `.msh` (`Mesh.Binary = 1;`) instead of ASCII (`Mesh.Binary = 0;`).
    pub binary_msh: bool,
    /// Gmsh element order (`1` = linear Tet4/Tri3, `2` = quadratic Tet10/Tri6).
    pub element_order: u8,
    /// Optional reference topology from the active mesh used to resolve direct Entity local size rules.
    pub reference_topology: Option<TopologyTable>,
}

impl Default for GmshOptions {
    fn default() -> Self {
        Self {
            source: GmshSource::ParametricGeometry,
            target_size: None,
            feature_angle_deg: 35.0,
            gmsh_bin_override: String::new(),
            binary_msh: false,
            element_order: 1,
            reference_topology: None,
        }
    }
}

fn absolutize_exe(p: &Path) -> String {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::fs::canonicalize(p)
            .or_else(|_| std::env::current_dir().map(|cwd| cwd.join(p)))
            .unwrap_or_else(|_| p.to_path_buf())
    };
    abs.to_string_lossy().into_owned()
}

/// Locate a `gmsh` executable from an optional override or `PATH`.
pub fn find_gmsh_binary(override_path: &str) -> Result<String, String> {
    if !override_path.trim().is_empty() {
        return crate::toolchain::resolve_override_path(
            crate::toolchain::ToolchainKind::Gmsh,
            override_path,
        );
    }
    if let Some(managed) = crate::toolchain::find_managed_binary(crate::toolchain::ToolchainKind::Gmsh) {
        return Ok(managed);
    }
    let candidates: &[&str] = if cfg!(windows) {
        &["gmsh.exe", "gmsh"]
    } else {
        &["gmsh"]
    };
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in candidates {
                let full = dir.join(name);
                if full.is_file() {
                    return Ok(absolutize_exe(&full));
                }
            }
        }
    }
    if let Some(common) = crate::toolchain::find_in_common_dirs(crate::toolchain::ToolchainKind::Gmsh) {
        return Ok(common);
    }
    Err("未在系统 PATH 中找到 Gmsh (gmsh)，请安装 Gmsh 或在下方手动指定 gmsh 可执行文件路径。".to_owned())
}

fn eval_f64(expr_str: &str, params: &HashMap<String, f64>, label: &str) -> Result<f64, String> {
    let v = expr::eval(expr_str.trim(), params)
        .map_err(|e| format!("Gmsh 导出参数「{label}」求值失败 ('{expr_str}'): {e}"))?;
    if !v.is_finite() {
        return Err(format!("Gmsh 导出参数「{label}」不是有限数值: {v}"));
    }
    Ok(v)
}

fn preset_size_fraction(preset: MeshPreset) -> f64 {
    match preset {
        MeshPreset::ExtremelyCoarse => 0.24,
        MeshPreset::Coarser => 0.17,
        MeshPreset::Normal => 0.11,
        MeshPreset::Finer => 0.075,
        MeshPreset::ExtremelyFine => 0.05,
    }
}

fn escape_geo_path(p: &Path) -> Result<String, String> {
    let raw = p.to_string_lossy();
    if raw.chars().any(|c| c.is_control() || c == '"') {
        return Err("CAD 文件路径包含非法字符（控制字符或双引号），已拒绝生成 Gmsh .geo 脚本".to_owned());
    }
    Ok(raw.replace('\\', "/"))
}

/// Split an `x, y` vertex pair at the single top-level comma (parenthesis-depth-aware),
/// so expressions such as `max(1,2), 0` are parsed without breaking on commas inside calls.
fn split_top_level_comma(s: &str) -> Option<(&str, &str)> {
    let mut depth: usize = 0;
    let mut split_idx: Option<usize> = None;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                if depth == 0 {
                    return None;
                }
                depth -= 1;
            }
            ',' if depth == 0 => {
                if split_idx.is_some() {
                    return None;
                }
                split_idx = Some(idx);
            }
            _ => {}
        }
    }
    if depth != 0 {
        return None;
    }
    let idx = split_idx?;
    Some((&s[..idx], &s[idx + 1..]))
}

struct GeoBuilder<'a> {
    params: &'a HashMap<String, f64>,
    buf: String,
    next_id: usize,
    extent_hint: f64,
}

impl<'a> GeoBuilder<'a> {
    fn new(params: &'a HashMap<String, f64>) -> Self {
        let mut buf = String::with_capacity(2048);
        buf.push_str("// Generated by PhysicsCraft Gmsh OpenCASCADE exporter\n");
        buf.push_str("SetFactory(\"OpenCASCADE\");\n\n");
        Self {
            params,
            buf,
            next_id: 1,
            extent_hint: 0.0,
        }
    }

    fn alloc(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit_sketch_surface(
        &mut self,
        feat_name: &str,
        polygon: &str,
        fillet_radius: &str,
        plane: crate::model::WorkPlane,
        origin: [f64; 3],
        normal_offset: f64,
        require_nonneg_u: bool,
    ) -> Result<(usize, f64, f64, f64, f64), String> {
        let raw = crate::geometry::parse_polygon_2d(polygon, self.params, feat_name)?;
        let r_fil = if fillet_radius.trim().is_empty() {
            0.0
        } else {
            eval_f64(fillet_radius, self.params, &format!("{feat_name} fillet_radius"))?
        };
        if r_fil < 0.0 {
            return Err(format!("草图「{feat_name}」圆角半径不能为负数"));
        }
        let validated_verts =
            crate::geometry::apply_optional_polygon_fillet(&raw, r_fil, require_nonneg_u, feat_name)?;
        let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
        for &[u, v] in &validated_verts {
            if require_nonneg_u && u < -1e-9 {
                return Err(format!("2D 旋转「{feat_name}」截面径向坐标 U 必须 >= 0"));
            }
            let u_c = if require_nonneg_u { u.max(0.0) } else { u };
            min_u = min_u.min(u_c);
            max_u = max_u.max(u_c);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let edges = crate::geometry::build_filleted_sketch_2d(&raw, r_fil, require_nonneg_u);
        if edges.is_empty() {
            return Err(format!("草图「{feat_name}」轮廓退化，无法生成平面"));
        }
        let c_vec = glam::DVec3::from_array(origin);
        let emit_pt = |buf: &mut String, next_id: &mut usize, uv: [f64; 2]| -> usize {
            let u_c = if require_nonneg_u { uv[0].max(0.0) } else { uv[0] };
            let pt = c_vec + crate::geometry::workplane_to_world(plane, glam::DVec3::new(u_c, uv[1], normal_offset));
            let pid = *next_id;
            *next_id += 1;
            let _ = writeln!(buf, "p_{pid} = newp; Point(p_{pid}) = {{{:.10e}, {:.10e}, {:.10e}}};", pt.x, pt.y, pt.z);
            pid
        };
        let mut start_pids = Vec::with_capacity(edges.len());
        for edge in &edges {
            let uv = match *edge {
                crate::geometry::SketchEdge2D::Line { start, .. }
                | crate::geometry::SketchEdge2D::Arc { start, .. } => start,
            };
            start_pids.push(emit_pt(&mut self.buf, &mut self.next_id, uv));
        }
        let mut lids = Vec::with_capacity(edges.len());
        for (i, edge) in edges.iter().enumerate() {
            let p0 = start_pids[i];
            let p1 = start_pids[(i + 1) % start_pids.len()];
            match *edge {
                crate::geometry::SketchEdge2D::Line { .. } => {
                    let lid = self.alloc();
                    let _ = writeln!(self.buf, "l_{lid} = newl; Line(l_{lid}) = {{p_{p0}, p_{p1}}};");
                    lids.push(lid);
                }
                crate::geometry::SketchEdge2D::Arc { center, .. } => {
                    let pc = emit_pt(&mut self.buf, &mut self.next_id, center);
                    let lid = self.alloc();
                    let _ = writeln!(self.buf, "l_{lid} = newl; Circle(l_{lid}) = {{p_{p0}, p_{pc}, p_{p1}}};");
                    lids.push(lid);
                }
            }
        }
        let clid = self.alloc();
        let line_list = lids.iter().map(|i| format!("l_{i}")).collect::<Vec<_>>().join(", ");
        let _ = writeln!(self.buf, "cl_{clid} = newcl; Curve Loop(cl_{clid}) = {{{line_list}}};");
        let sid = self.alloc();
        let _ = writeln!(self.buf, "s_{sid} = news; Plane Surface(s_{sid}) = {{cl_{clid}}};");
        Ok((sid, min_u, max_u, min_v, max_v))
    }

    fn emit_feature(
        &mut self,
        feat: &GeometryFeature,
        parent_offset: [f64; 3],
    ) -> Result<String, String> {
        let fx = eval_f64(&feat.position[0], self.params, &format!("{} X", feat.name))?;
        let fy = eval_f64(&feat.position[1], self.params, &format!("{} Y", feat.name))?;
        let fz = eval_f64(&feat.position[2], self.params, &format!("{} Z", feat.name))?;
        let total_center = [
            parent_offset[0] + fx,
            parent_offset[1] + fy,
            parent_offset[2] + fz,
        ];
        let (cx, cy, cz) = (total_center[0], total_center[1], total_center[2]);

        match &feat.kind {
            GeometryKind::Box { width, depth, height } => {
                let w = eval_f64(width, self.params, &format!("{} width", feat.name))?;
                let d = eval_f64(depth, self.params, &format!("{} depth", feat.name))?;
                let h = eval_f64(height, self.params, &format!("{} height", feat.name))?;
                if w <= 0.0 || d <= 0.0 || h <= 0.0 {
                    return Err(format!("长方体「{}」尺寸必须为正数", feat.name));
                }
                self.extent_hint = self.extent_hint.max(w).max(d).max(h);
                let vid = self.alloc();
                let _ = writeln!(
                    self.buf,
                    "v_{vid} = newv; Box(v_{vid}) = {{{:.10e}, {:.10e}, {:.10e}, {:.10e}, {:.10e}, {:.10e}}};",
                    cx - 0.5 * w,
                    cy - 0.5 * d,
                    cz - 0.5 * h,
                    w,
                    d,
                    h
                );
                Ok(format!("v_{vid}"))
            }
            GeometryKind::Cylinder { radius, height } => {
                let r = eval_f64(radius, self.params, &format!("{} radius", feat.name))?;
                let h = eval_f64(height, self.params, &format!("{} height", feat.name))?;
                if r <= 0.0 || h <= 0.0 {
                    return Err(format!("圆柱体「{}」半径与高度必须为正数", feat.name));
                }
                self.extent_hint = self.extent_hint.max(2.0 * r).max(h);
                let vid = self.alloc();
                let _ = writeln!(
                    self.buf,
                    "v_{vid} = newv; Cylinder(v_{vid}) = {{{:.10e}, {:.10e}, {:.10e}, 0, 0, {:.10e}, {:.10e}}};",
                    cx,
                    cy,
                    cz - 0.5 * h,
                    h,
                    r
                );
                Ok(format!("v_{vid}"))
            }
            GeometryKind::Sphere { radius } => {
                let r = eval_f64(radius, self.params, &format!("{} radius", feat.name))?;
                if r <= 0.0 {
                    return Err(format!("球体「{}」半径必须为正数", feat.name));
                }
                self.extent_hint = self.extent_hint.max(2.0 * r);
                let vid = self.alloc();
                let _ = writeln!(
                    self.buf,
                    "v_{vid} = newv; Sphere(v_{vid}) = {{{:.10e}, {:.10e}, {:.10e}, {:.10e}}};",
                    cx, cy, cz, r
                );
                Ok(format!("v_{vid}"))
            }
            GeometryKind::Cone {
                bottom_radius,
                top_radius,
                height,
            } => {
                let rb = eval_f64(bottom_radius, self.params, &format!("{} bottom_radius", feat.name))?;
                let rt = eval_f64(top_radius, self.params, &format!("{} top_radius", feat.name))?;
                let h = eval_f64(height, self.params, &format!("{} height", feat.name))?;
                if rb < 0.0 || rt < 0.0 || (rb == 0.0 && rt == 0.0) || h <= 0.0 {
                    return Err(format!("圆台/圆锥「{}」尺寸无效", feat.name));
                }
                self.extent_hint = self.extent_hint.max(2.0 * rb.max(rt)).max(h);
                let vid = self.alloc();
                let _ = writeln!(
                    self.buf,
                    "v_{vid} = newv; Cone(v_{vid}) = {{{:.10e}, {:.10e}, {:.10e}, 0, 0, {:.10e}, {:.10e}, {:.10e}}};",
                    cx,
                    cy,
                    cz - 0.5 * h,
                    h,
                    rb,
                    rt
                );
                Ok(format!("v_{vid}"))
            }
            GeometryKind::Torus {
                major_radius,
                minor_radius,
            } => {
                let r1 = eval_f64(major_radius, self.params, &format!("{} major_radius", feat.name))?;
                let r2 = eval_f64(minor_radius, self.params, &format!("{} minor_radius", feat.name))?;
                if r1 <= 0.0 || r2 <= 0.0 || r2 >= r1 {
                    return Err(format!("圆环「{}」需满足 R > r > 0", feat.name));
                }
                self.extent_hint = self.extent_hint.max(2.0 * (r1 + r2));
                let vid = self.alloc();
                let _ = writeln!(
                    self.buf,
                    "v_{vid} = newv; Torus(v_{vid}) = {{{:.10e}, {:.10e}, {:.10e}, {:.10e}, {:.10e}}};",
                    cx, cy, cz, r1, r2
                );
                Ok(format!("v_{vid}"))
            }
            GeometryKind::Extrude2D { polygon, height, plane, fillet_radius } => {
                let h = eval_f64(height, self.params, &format!("{} height", feat.name))?;
                if h <= 0.0 {
                    return Err(format!("2D 拉伸「{}」高度必须为正数", feat.name));
                }
                let (sid, min_u, max_u, min_v, max_v) = self.emit_sketch_surface(
                    &feat.name,
                    polygon,
                    fillet_radius,
                    *plane,
                    [cx, cy, cz],
                    -0.5 * h,
                    false,
                )?;
                let (_, _, w_ax) = crate::geometry::workplane_basis(*plane);
                let vid = self.alloc();
                let dir = w_ax * h;
                let _ = writeln!(
                    self.buf,
                    "ext_{vid}[] = Extrude {{{:.10e}, {:.10e}, {:.10e}}} {{ Surface{{s_{sid}}}; }};",
                    dir.x, dir.y, dir.z
                );
                let _ = writeln!(self.buf, "vol_{vid} = ext_{vid}[1];");
                self.extent_hint = self.extent_hint.max(max_u - min_u).max(max_v - min_v).max(h);
                Ok(format!("vol_{vid}"))
            }
            GeometryKind::Revolve2D { polygon, angle_deg, plane, fillet_radius, .. } => {
                let deg = eval_f64(angle_deg, self.params, &format!("{} angle_deg", feat.name))?;
                if deg <= 0.0 || deg > 360.0 + 1e-9 {
                    return Err(format!("2D 旋转「{}」角度必须在 (0°, 360°] 范围内", feat.name));
                }
                let angle_rad = deg.min(360.0).to_radians();
                let (sid, _, max_r, min_v, max_v) = self.emit_sketch_surface(
                    &feat.name,
                    polygon,
                    fillet_radius,
                    *plane,
                    [cx, cy, cz],
                    0.0,
                    true,
                )?;
                let (_, v_ax, _) = crate::geometry::workplane_basis(*plane);
                let vid = self.alloc();
                let _ = writeln!(
                    self.buf,
                    "rev_{vid}[] = Extrude {{{{{:.10e}, {:.10e}, {:.10e}}}, {{{cx:.10e}, {cy:.10e}, {cz:.10e}}}, {angle_rad:.10e}}} {{ Surface{{s_{sid}}}; }};",
                    v_ax.x, v_ax.y, v_ax.z
                );
                let _ = writeln!(self.buf, "vol_{vid} = rev_{vid}[1];");
                self.extent_hint = self.extent_hint.max(2.0 * max_r).max(max_v - min_v);
                Ok(format!("vol_{vid}"))
            }
            GeometryKind::Fillet { source, radius } => {
                crate::geometry::validate_feature(feat, self.params, usize::MAX)?;
                let r = eval_f64(radius, self.params, &format!("{} fillet radius", feat.name))?;
                let src_vid = self.emit_feature(source, [cx, cy, cz])?;
                let vid = self.alloc();
                let _ = writeln!(self.buf, "fs_{vid}[] = Boundary{{ Volume{{{src_vid}}}; }};");
                let _ = writeln!(self.buf, "fe_{vid}[] = Unique(Abs(Boundary{{ Surface{{fs_{vid}[]}}; }}));");
                let _ = writeln!(self.buf, "vol_{vid}[] = Fillet{{{src_vid}}}{{fe_{vid}[]}}{{{r:.10e}}};");
                Ok(format!("vol_{vid}[0]"))
            }
            GeometryKind::Mirror { source, axis, offset } => {
                // Match `src/geometry.rs`: resolve source without parent offset, reflect, then translate by total_center.
                let src_vid = self.emit_feature(source, [0.0, 0.0, 0.0])?;
                let off = eval_f64(offset, self.params, &format!("{} mirror offset", feat.name))?;
                let (a, b, c, d) = match axis {
                    MirrorAxis::X => (1.0, 0.0, 0.0, -off),
                    MirrorAxis::Y => (0.0, 1.0, 0.0, -off),
                    MirrorAxis::Z => (0.0, 0.0, 1.0, -off),
                };
                let vid = self.alloc();
                let _ = writeln!(
                    self.buf,
                    "mir_{vid}[] = Symmetry {{{a}, {b}, {c}, {d:.10e}}} {{ Duplicata {{ Volume{{{src_vid}}}; }} }};"
                );
                let _ = writeln!(self.buf, "Delete {{ Volume{{{src_vid}}}; }}");
                if total_center[0].abs() > 1e-12
                    || total_center[1].abs() > 1e-12
                    || total_center[2].abs() > 1e-12
                {
                    let _ = writeln!(
                        self.buf,
                        "Translate {{{:.10e}, {:.10e}, {:.10e}}} {{ Volume{{mir_{vid}[]}}; }}",
                        total_center[0], total_center[1], total_center[2]
                    );
                }
                Ok(format!("mir_{vid}[]"))
            }
            GeometryKind::Boolean { op, a, b } => {
                // Match `src/geometry.rs`: propagate total_center into both operands.
                let va = self.emit_feature(a, total_center)?;
                let vb = self.emit_feature(b, total_center)?;
                let vid = self.alloc();
                let op_kw = match op {
                    BooleanOp::Union => "BooleanUnion",
                    BooleanOp::Difference => "BooleanDifference",
                    BooleanOp::Intersection => "BooleanIntersection",
                };
                let _ = writeln!(
                    self.buf,
                    "bool_{vid}[] = {op_kw}{{ Volume{{{va}}}; Delete; }}{{ Volume{{{vb}}}; Delete; }};"
                );
                Ok(format!("bool_{vid}[]"))
            }
            GeometryKind::Imported { .. } => Err(format!(
                "几何图元「{}」为已导入网格，无法反向导出为 OpenCASCADE .geo；请直接导入 STEP/IGES CAD 文件或使用现有网格。",
                feat.name
            )),
        }
    }
}

/// Emit explicit Gmsh `Physical Volume`, `Physical Surface`, and `Physical Curve` groups
/// preserving every native OpenCASCADE entity tag (and deterministic human-readable name).
/// Each loop is guarded by `#arr[] > 0` to avoid Gmsh `For i In {0:-1}` edge cases.
fn emit_cad_physical_groups(buf: &mut String) {
    buf.push_str(
        "// Preserve native OpenCASCADE volumes, surfaces, and curves as explicit physical groups\n\
pc_vols[] = Volume{:};\n\
If (#pc_vols[] > 0)\n\
  For pc_i In {0:#pc_vols[]-1}\n\
    pc_vt = pc_vols[pc_i];\n\
    Physical Volume(Sprintf(\"Volume_%.0f\", pc_vt), pc_vt) = {pc_vt};\n\
  EndFor\n\
EndIf\n\
pc_surfs[] = Surface{:};\n\
If (#pc_surfs[] > 0)\n\
  For pc_i In {0:#pc_surfs[]-1}\n\
    pc_st = pc_surfs[pc_i];\n\
    Physical Surface(Sprintf(\"Surface_%.0f\", pc_st), pc_st) = {pc_st};\n\
  EndFor\n\
EndIf\n\
pc_curves[] = Curve{:};\n\
If (#pc_curves[] > 0)\n\
  For pc_i In {0:#pc_curves[]-1}\n\
    pc_ct = pc_curves[pc_i];\n\
    Physical Curve(Sprintf(\"Curve_%.0f\", pc_ct), pc_ct) = {pc_ct};\n\
  EndFor\n\
EndIf\n",
    );
}

#[derive(Clone, Debug)]
struct GmshBboxSelector {
    include: Vec<([f64; 3], [f64; 3])>,
    exclude: Vec<([f64; 3], [f64; 3])>,
}

fn expand_bbox(bmin: [f64; 3], bmax: [f64; 3], tol: f64) -> ([f64; 3], [f64; 3]) {
    (
        [bmin[0] - tol, bmin[1] - tol, bmin[2] - tol],
        [bmax[0] + tol, bmax[1] + tol, bmax[2] + tol],
    )
}

fn topology_scale_hint(topo: Option<&crate::topology::TopologyTable>, fallback: f64) -> f64 {
    let Some(topo) = topo else {
        return fallback;
    };
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for ent in topo.entities_of_dim(EntityDim::Face) {
        if ent.signature.invalid_geometry {
            continue;
        }
        for a in 0..3 {
            bmin[a] = bmin[a].min(ent.signature.bbox_min[a]);
            bmax[a] = bmax[a].max(ent.signature.bbox_max[a]);
        }
    }
    let ext = (0..3)
        .map(|a| bmax[a] - bmin[a])
        .fold(0.0_f64, f64::max);
    if ext.is_finite() && ext > 0.0 { ext } else { fallback }
}

/// Analytical Gmsh OCC surface selector for a built-in parametric face `(dom, bin)` (`entity_id = dom * 6 + bin + 1`).
/// For a Cylinder lateral wall (`bin 0..=3`), excludes the planar end caps (`z == min.z` and `z == max.z`).
/// For a Sphere (`bin 0..=5`), selects the full OCC sphere surface.
fn analytical_face_selector(
    feats: &[crate::geometry::ResolvedFeature],
    entity_id: u32,
    tol: f64,
) -> Option<GmshBboxSelector> {
    if entity_id == 0 {
        return None;
    }
    let idx = (entity_id - 1) as usize;
    let dom = idx / 6;
    let bin = idx % 6;
    let feat = feats.get(dom)?;
    let b = feat.bbox;
    match &feat.shape {
        crate::geometry::Shape::Box { .. } => {
            let (bmin, bmax) = match bin {
                0 => ([b.min.x, b.min.y, b.min.z], [b.min.x, b.max.y, b.max.z]),
                1 => ([b.max.x, b.min.y, b.min.z], [b.max.x, b.max.y, b.max.z]),
                2 => ([b.min.x, b.min.y, b.min.z], [b.max.x, b.min.y, b.max.z]),
                3 => ([b.min.x, b.max.y, b.min.z], [b.max.x, b.max.y, b.max.z]),
                4 => ([b.min.x, b.min.y, b.min.z], [b.max.x, b.max.y, b.min.z]),
                5 => ([b.min.x, b.min.y, b.max.z], [b.max.x, b.max.y, b.max.z]),
                _ => return None,
            };
            Some(GmshBboxSelector {
                include: vec![expand_bbox(bmin, bmax, tol)],
                exclude: Vec::new(),
            })
        }
        crate::geometry::Shape::Cylinder { .. } => match bin {
            0..=3 => {
                let full = expand_bbox([b.min.x, b.min.y, b.min.z], [b.max.x, b.max.y, b.max.z], tol);
                let bot = expand_bbox([b.min.x, b.min.y, b.min.z], [b.max.x, b.max.y, b.min.z], tol);
                let top = expand_bbox([b.min.x, b.min.y, b.max.z], [b.max.x, b.max.y, b.max.z], tol);
                Some(GmshBboxSelector {
                    include: vec![full],
                    exclude: vec![bot, top],
                })
            }
            4 => Some(GmshBboxSelector {
                include: vec![expand_bbox([b.min.x, b.min.y, b.min.z], [b.max.x, b.max.y, b.min.z], tol)],
                exclude: Vec::new(),
            }),
            5 => Some(GmshBboxSelector {
                include: vec![expand_bbox([b.min.x, b.min.y, b.max.z], [b.max.x, b.max.y, b.max.z], tol)],
                exclude: Vec::new(),
            }),
            _ => None,
        },
        crate::geometry::Shape::Sphere { .. } => Some(GmshBboxSelector {
            include: vec![expand_bbox([b.min.x, b.min.y, b.min.z], [b.max.x, b.max.y, b.max.z], tol)],
            exclude: Vec::new(),
        }),
        _ => None,
    }
}

/// Map a topology entity into a Gmsh `In BoundingBox` selector, upgrading built-in Cylinder/Sphere
/// partitioned faces to their full OCC primitive surface when `resolved_feats` is available.
fn entity_to_gmsh_selector(
    dim: EntityDim,
    entity_id: u32,
    sig: &crate::topology::GeometricSignature,
    resolved_feats: Option<&[crate::geometry::ResolvedFeature]>,
    tol: f64,
    is_cad: bool,
) -> GmshBboxSelector {
    if !is_cad && dim == EntityDim::Face {
        if let Some(feats) = resolved_feats {
            if entity_id > 0 {
                let idx = (entity_id - 1) as usize;
                let dom = idx / 6;
                if let Some(feat) = feats.get(dom) {
                    if matches!(
                        feat.shape,
                        crate::geometry::Shape::Cylinder { .. } | crate::geometry::Shape::Sphere { .. }
                    ) {
                        if let Some(sel) = analytical_face_selector(feats, entity_id, tol) {
                            return sel;
                        }
                    }
                }
            } else {
                // ExplicitEntities with `entity_id == None`: upgrade built-in Cylinder / Sphere
                // sub-faces only when both bbox containment and radial surface geometry match.
                let c = sig.centroid;
                let smin = sig.bbox_min;
                let smax = sig.bbox_max;
                for (di, feat) in feats.iter().enumerate() {
                    let b = feat.bbox;
                    let bbox_inside = smin[0] >= b.min.x - tol
                        && smax[0] <= b.max.x + tol
                        && smin[1] >= b.min.y - tol
                        && smax[1] <= b.max.y + tol
                        && smin[2] >= b.min.z - tol
                        && smax[2] <= b.max.z + tol;
                    if !bbox_inside {
                        continue;
                    }
                    match &feat.shape {
                        crate::geometry::Shape::Sphere { radius } => {
                            let dx = c[0] - feat.center.x;
                            let dy = c[1] - feat.center.y;
                            let dz = c[2] - feat.center.z;
                            let r_dist = (dx * dx + dy * dy + dz * dz).sqrt();
                            let on_surface = (r_dist - *radius).abs() <= tol.max(*radius * 0.05);
                            let is_curved_sector = r_dist >= *radius * 0.65
                                && r_dist <= *radius + tol
                                && (smax[0] - smin[0]) > tol
                                && (smax[1] - smin[1]) > tol
                                && (smax[2] - smin[2]) > tol;
                            let normal_ok = sig.direction.is_none_or(|n| {
                                r_dist > 1e-12
                                    && ((dx * n[0] + dy * n[1] + dz * n[2]) / r_dist).abs() > 0.85
                            });
                            if (on_surface || is_curved_sector) && normal_ok {
                                if let Some(sel) =
                                    analytical_face_selector(feats, (di * 6 + 1) as u32, tol)
                                {
                                    return sel;
                                }
                            }
                        }
                        crate::geometry::Shape::Cylinder { radius, .. } => {
                            let dx = c[0] - feat.center.x;
                            let dy = c[1] - feat.center.y;
                            let r_xy = dx.hypot(dy);
                            let flat_z = (smax[2] - smin[2]) <= tol;
                            let near_bot = flat_z && (c[2] - b.min.z).abs() <= tol;
                            let near_top = flat_z && (c[2] - b.max.z).abs() <= tol;
                            if near_bot || near_top {
                                if r_xy <= *radius + tol {
                                    let bin = if near_bot { 4 } else { 5 };
                                    if let Some(sel) = analytical_face_selector(
                                        feats,
                                        (di * 6 + bin + 1) as u32,
                                        tol,
                                    ) {
                                        return sel;
                                    }
                                }
                            } else {
                                let on_wall = (r_xy - *radius).abs() <= tol.max(*radius * 0.05);
                                let is_curved_arc = r_xy >= *radius * 0.75
                                    && r_xy <= *radius + tol
                                    && (smax[0] - smin[0]) > tol
                                    && (smax[1] - smin[1]) > tol;
                                let normal_ok = sig.direction.is_none_or(|n| {
                                    r_xy > 1e-12
                                        && n[2].abs() <= 0.25
                                        && ((dx * n[0] + dy * n[1]) / r_xy).abs() > 0.85
                                });
                                if (on_wall || is_curved_arc) && normal_ok {
                                    if let Some(sel) =
                                        analytical_face_selector(feats, (di * 6 + 1) as u32, tol)
                                    {
                                        return sel;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    GmshBboxSelector {
        include: vec![expand_bbox(sig.bbox_min, sig.bbox_max, tol)],
        exclude: Vec::new(),
    }
}

fn compute_gmsh_char_length_min(base_h: f64, mesh: &crate::model::MeshSettings) -> f64 {
    let rule_min = mesh
        .local_size_rules
        .iter()
        .filter(|r| r.enabled && r.h_min.is_finite() && r.h_min > 0.0)
        .map(|r| r.h_min)
        .fold(f64::INFINITY, f64::min);
    if mesh.curvature_refinement.enabled {
        let mut floor = mesh.curvature_refinement.min_size.min(base_h);
        if rule_min.is_finite() {
            floor = floor.min(rule_min);
        }
        floor.max(1e-9)
    } else {
        let mut floor = base_h * 0.35;
        if rule_min.is_finite() {
            floor = floor.min(rule_min);
        }
        floor.max(1e-9)
    }
}

fn build_domain_factor_map(mesh: &crate::model::MeshSettings) -> HashMap<usize, f64> {
    let mut factor_map: HashMap<usize, f64> = HashMap::new();
    for &(dom_idx, factor) in &mesh.domain_size_factors {
        if factor.is_finite() && factor > 0.0 {
            factor_map.insert(dom_idx, factor);
        }
    }
    factor_map
}

fn resolve_gmsh_rule_selector(
    rule: &crate::model::LocalSizeRule,
    project: &Project,
    params: &HashMap<String, f64>,
    options: &GmshOptions,
    resolved_feats: Option<&[crate::geometry::ResolvedFeature]>,
    scale_hint: f64,
    is_cad: bool,
) -> Result<(EntityDim, Vec<GmshBboxSelector>), String> {
    let tol = (scale_hint * 1e-4).max(1e-6);
    match &rule.target {
        LocalSizeTarget::NamedSelection { selection_id } => {
            let ns = project
                .named_selections
                .iter()
                .find(|n| n.id == selection_id.trim())
                .ok_or_else(|| format!("局部尺寸规则引用的命名选择集 '{}' 不存在", selection_id))?;
            if ns.dim == EntityDim::Domain {
                return Err(format!(
                    "局部尺寸规则不支持 3D 域命名选择集「{}」",
                    ns.name
                ));
            }
            let selector = match &ns.rule {
                SelectionRule::BoundingBox { min, max } => {
                    let mut bmin = [0.0; 3];
                    let mut bmax = [0.0; 3];
                    for axis in 0..3 {
                        let lo = expr::eval(&min[axis], params).map_err(|e| {
                            format!("命名选择集「{}」包围盒下界表达式无效: {e}", ns.name)
                        })?;
                        let hi = expr::eval(&max[axis], params).map_err(|e| {
                            format!("命名选择集「{}」包围盒上界表达式无效: {e}", ns.name)
                        })?;
                        if !lo.is_finite() || !hi.is_finite() {
                            return Err(format!(
                                "命名选择集「{}」包围盒坐标区间包含非有限值",
                                ns.name
                            ));
                        }
                        bmin[axis] = lo.min(hi);
                        bmax[axis] = lo.max(hi);
                    }
                    // Match `NamedSelection::resolve` centroid-in-box semantics when reference topology is present.
                    if let Some(topo) = options.reference_topology.as_ref() {
                        let matched: Vec<GmshBboxSelector> = topo
                            .entities_of_dim(ns.dim)
                            .iter()
                            .filter(|e| {
                                !e.signature.invalid_geometry
                                    && (0..3).all(|a| {
                                        e.signature.centroid[a] >= bmin[a] - tol
                                            && e.signature.centroid[a] <= bmax[a] + tol
                                    })
                            })
                            .map(|e| {
                                entity_to_gmsh_selector(
                                    ns.dim,
                                    e.id,
                                    &e.signature,
                                    resolved_feats,
                                    tol,
                                    is_cad,
                                )
                            })
                            .collect();
                        if matched.is_empty() {
                            return Err(format!(
                                "命名选择集「{}」的包围盒未匹配到任何{}实体",
                                ns.name,
                                ns.dim.label()
                            ));
                        }
                        matched
                    } else {
                        vec![GmshBboxSelector {
                            include: vec![expand_bbox(bmin, bmax, tol)],
                            exclude: Vec::new(),
                        }]
                    }
                }
                SelectionRule::NativeGroup { tag, name } => {
                    let Some(topo) = options.reference_topology.as_ref() else {
                        return Err(format!(
                            "命名选择集「{}」的原生组规则需要参考拓扑才能精确映射到 Gmsh 几何实体（物理组标签与 OCC 基本实体标签不等价）",
                            ns.name
                        ));
                    };
                    let matched: Vec<GmshBboxSelector> = topo
                        .entities_of_dim(ns.dim)
                        .iter()
                        .filter(|e| {
                            !e.signature.invalid_geometry
                                && match *tag {
                                    Some(t) => e.signature.native_tag == Some(t),
                                    None => {
                                        !name.is_empty()
                                            && e.signature.native_name.as_deref() == Some(name.as_str())
                                    }
                                }
                        })
                        .map(|e| {
                            entity_to_gmsh_selector(
                                ns.dim,
                                e.id,
                                &e.signature,
                                resolved_feats,
                                tol,
                                is_cad,
                            )
                        })
                        .collect();
                    if matched.is_empty() {
                        return Err(format!(
                            "命名选择集「{}」的原生组 (tag={tag:?}, name='{name}') 未匹配到拓扑实体",
                            ns.name
                        ));
                    }
                    matched
                }
                SelectionRule::ExplicitEntities { entities } => {
                    let valid: Vec<_> = entities
                        .iter()
                        .filter(|e| !e.signature.invalid_geometry)
                        .collect();
                    if valid.is_empty() {
                        return Err(format!(
                            "命名选择集「{}」没有有效的几何实体引用",
                            ns.name
                        ));
                    }
                    let sels = valid
                        .iter()
                        .map(|e| {
                            entity_to_gmsh_selector(
                                ns.dim,
                                e.entity_id.unwrap_or(0),
                                &e.signature,
                                resolved_feats,
                                tol,
                                is_cad,
                            )
                        })
                        .collect();
                    sels
                }
            };
            Ok((ns.dim, selector))
        }
        LocalSizeTarget::Entity { dim, entity_id } => {
            if let Some(topo) = options.reference_topology.as_ref() {
                if let Some(ent) = topo.entity(*dim, *entity_id) {
                    if !ent.signature.invalid_geometry {
                        return Ok((
                            *dim,
                            vec![entity_to_gmsh_selector(
                                *dim,
                                *entity_id,
                                &ent.signature,
                                resolved_feats,
                                tol,
                                is_cad,
                            )],
                        ));
                    }
                }
            }
            if !is_cad && *dim == EntityDim::Face {
                if let Some(feats) = resolved_feats {
                    if let Some(sel) = analytical_face_selector(feats, *entity_id, tol) {
                        return Ok((*dim, vec![sel]));
                    }
                }
            }
            Err(format!(
                "局部尺寸规则目标 ({} #{entity_id}) 无法在 Gmsh 几何中精确映射：请先生成参考网格或改用命名选择集",
                dim.label()
            ))
        }
    }
}

fn emit_local_size_fields(
    buf: &mut String,
    project: &Project,
    params: &HashMap<String, f64>,
    options: &GmshOptions,
    size_max_expr: &str,
    scale_hint: f64,
    existing_field_ids: &[usize],
    next_field_id: &mut usize,
    resolved_feats: Option<&[crate::geometry::ResolvedFeature]>,
    is_cad: bool,
) -> Result<(), String> {
    let enabled_rules: Vec<_> = project
        .mesh
        .local_size_rules
        .iter()
        .filter(|r| r.enabled)
        .collect();
    if enabled_rules.is_empty() {
        return Ok(());
    }

    buf.push_str("\n// Local size control fields (Distance + Threshold + Min)\n");
    if existing_field_ids.is_empty() {
        buf.push_str("lsr_fields[] = {};\n");
    } else {
        let init_csv = existing_field_ids
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(buf, "lsr_fields[] = {{{init_csv}}};");
    }

    for (idx, rule) in enabled_rules.iter().enumerate() {
        let rnum = idx + 1;
        let (dim, selectors) = resolve_gmsh_rule_selector(
            rule,
            project,
            params,
            options,
            resolved_feats,
            scale_hint,
            is_cad,
        )?;
        let list_attr = match dim {
            EntityDim::Vertex => "PointsList",
            EntityDim::Edge => "CurvesList",
            EntityDim::Face => "SurfacesList",
            EntityDim::Domain => return Err("局部尺寸场不支持 3D 域".to_owned()),
        };
        let occ_kind = match dim {
            EntityDim::Vertex => "Point",
            EntityDim::Edge => "Curve",
            EntityDim::Face => "Surface",
            EntityDim::Domain => unreachable!(),
        };
        let dist_id = *next_field_id;
        *next_field_id += 1;
        let thresh_id = *next_field_id;
        *next_field_id += 1;

        let _ = writeln!(buf, "lsr_ents_{rnum}[] = {{}};");
        for (sidx, sel) in selectors.into_iter().enumerate() {
            if sel.exclude.is_empty() {
                for (bmin, bmax) in sel.include {
                    let _ = writeln!(
                        buf,
                        "lsr_ents_{rnum}[] += {occ_kind} In BoundingBox {{{:.8e}, {:.8e}, {:.8e}, {:.8e}, {:.8e}, {:.8e}}};",
                        bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]
                    );
                }
            } else {
                let part = format!("lsr_part_{rnum}_{sidx}");
                let _ = writeln!(buf, "{part}[] = {{}};");
                for (bmin, bmax) in sel.include {
                    let _ = writeln!(
                        buf,
                        "{part}[] += {occ_kind} In BoundingBox {{{:.8e}, {:.8e}, {:.8e}, {:.8e}, {:.8e}, {:.8e}}};",
                        bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]
                    );
                }
                for (bmin, bmax) in sel.exclude {
                    let _ = writeln!(
                        buf,
                        "{part}[] -= {occ_kind} In BoundingBox {{{:.8e}, {:.8e}, {:.8e}, {:.8e}, {:.8e}, {:.8e}}};",
                        bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]
                    );
                }
                let _ = writeln!(buf, "lsr_ents_{rnum}[] += {{{part}[]}};");
            }
        }
        let _ = writeln!(buf, "lsr_smax_{rnum} = {size_max_expr};");
        let _ = writeln!(
            buf,
            "If (lsr_smax_{rnum} < {:.8e})\n  lsr_smax_{rnum} = {:.8e};\nEndIf",
            rule.h_min, rule.h_min
        );
        let _ = writeln!(buf, "If (#lsr_ents_{rnum}[] > 0)");
        let _ = writeln!(buf, "  Field[{dist_id}] = Distance;");
        let _ = writeln!(buf, "  Field[{dist_id}].{list_attr} = {{lsr_ents_{rnum}[]}};");
        if dim != EntityDim::Vertex {
            let _ = writeln!(buf, "  Field[{dist_id}].Sampling = 20;");
        }
        let _ = writeln!(buf, "  Field[{thresh_id}] = Threshold;");
        let _ = writeln!(buf, "  Field[{thresh_id}].InField = {dist_id};");
        let _ = writeln!(buf, "  Field[{thresh_id}].SizeMin = {:.8e};", rule.h_min);
        let _ = writeln!(buf, "  Field[{thresh_id}].SizeMax = lsr_smax_{rnum};");
        let _ = writeln!(buf, "  Field[{thresh_id}].DistMin = 0.0;");
        let _ = writeln!(buf, "  Field[{thresh_id}].DistMax = {:.8e};", rule.dist_max);
        let _ = writeln!(buf, "  lsr_fields[] += {{{thresh_id}}};");
        let _ = writeln!(
            buf,
            "Else\n  Error(\"PhysicsCraft: local size rule {rnum} matched 0 Gmsh entities\");\n  Abort;\nEndIf"
        );
    }

    let bg_id = *next_field_id;
    *next_field_id += 1;
    let _ = writeln!(buf, "If (#lsr_fields[] > 0)");
    let _ = writeln!(buf, "  Field[{bg_id}] = Min;");
    let _ = writeln!(buf, "  Field[{bg_id}].FieldsList = {{lsr_fields[]}};");
    let _ = writeln!(buf, "  Background Field = {bg_id};");
    let _ = writeln!(buf, "  Mesh.MeshSizeExtendFromBoundary = 0;");
    let _ = writeln!(buf, "EndIf");
    Ok(())
}

/// Build an OpenCASCADE `.geo` script for either parametric project geometry or a STEP/IGES CAD file.
pub fn build_gmsh_geo(
    project: &Project,
    params: &HashMap<String, f64>,
    options: &GmshOptions,
) -> Result<String, String> {
    if options.element_order != 1 && options.element_order != 2 {
        return Err(format!(
            "Gmsh 单元阶次仅支持 1（一阶 Tet4）或 2（二阶 Tet10），收到 {}",
            options.element_order
        ));
    }
    let binary_flag: u8 = if options.binary_msh { 1 } else { 0 };
    if let Some(ts) = options.target_size {
        if !ts.is_finite() || ts <= 0.0 {
            return Err(format!("Gmsh 目标网格尺寸必须为正数 ({ts})"));
        }
    }
    project.mesh.validate_local_sizing(&project.named_selections)?;

    match &options.source {
        GmshSource::CadFile(cad_path) => {
            let ext = cad_path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            if !matches!(ext.as_str(), "step" | "stp" | "iges" | "igs" | "brep") {
                return Err(format!(
                    "不支持的 CAD 文件格式「.{ext}」（支持 .step / .stp / .iges / .igs / .brep）"
                ));
            }
            let escaped = escape_geo_path(cad_path)?;
            let mut buf = String::new();
            buf.push_str("// Generated by PhysicsCraft Gmsh STEP/IGES CAD importer\n");
            buf.push_str("SetFactory(\"OpenCASCADE\");\n");
            buf.push_str("Geometry.OCCTargetUnit = \"M\";\n");
            let _ = writeln!(buf, "v[] = ShapeFromFile(\"{escaped}\");");
            if project.geometry_finalization == GeometryFinalization::FormUnion {
                buf.push_str("vols[] = Volume{:};\nIf (#vols[] > 1)\n  BooleanFragments{ Volume{:}; Delete; }{}\nEndIf\n");
            }
            emit_cad_physical_groups(&mut buf);
            let active_floor = project.mesh.smallest_active_size_floor();
            let has_explicit_sizing = project.mesh.has_active_local_refinement();
            let cad_scale_hint = topology_scale_hint(options.reference_topology.as_ref(), 1.0);
            let size_max_expr = if let Some(h) = options.target_size {
                let min_h = compute_gmsh_char_length_min(h, &project.mesh);
                let _ = writeln!(buf, "Mesh.CharacteristicLengthMin = {:.8e};", min_h);
                let _ = writeln!(buf, "Mesh.CharacteristicLengthMax = {:.8e};", h);
                if project.mesh.curvature_refinement.enabled {
                    let _ = writeln!(
                        buf,
                        "Mesh.MeshSizeFromCurvature = {};",
                        project.mesh.curvature_refinement.elements_per_2pi
                    );
                }
                format!("{h:.8e}")
            } else {
                let frac = preset_size_fraction(project.mesh.preset);
                let curv_n = if project.mesh.curvature_refinement.enabled {
                    project.mesh.curvature_refinement.elements_per_2pi
                } else {
                    (1.0 / frac).round() as u32
                };
                let _ = writeln!(buf, "Mesh.MeshSizeFromCurvature = {curv_n};");
                if has_explicit_sizing {
                    // Derive far-field size dynamically from the loaded CAD bounding box and keep
                    // MeshSizeFactor = 1.0 so absolute h_min / curvature min_size are not rescaled.
                    buf.push_str(
                        "pc_vols[] = Volume{:};\n\
                         If (#pc_vols[] > 0)\n\
                           pc_bb[] = BoundingBox Volume{pc_vols[]};\n\
                         Else\n\
                           pc_surfs[] = Surface{:};\n\
                           If (#pc_surfs[] > 0)\n\
                             pc_bb[] = BoundingBox Surface{pc_surfs[]};\n\
                           Else\n\
                             pc_curves[] = Curve{:};\n\
                             If (#pc_curves[] > 0)\n\
                               pc_bb[] = BoundingBox Curve{pc_curves[]};\n\
                             Else\n\
                               pc_bb[] = {0, 0, 0, 1, 1, 1};\n\
                             EndIf\n\
                           EndIf\n\
                         EndIf\n\
                         pc_ext = Fabs(pc_bb[3] - pc_bb[0]);\n\
                         If (Fabs(pc_bb[4] - pc_bb[1]) > pc_ext)\n  pc_ext = Fabs(pc_bb[4] - pc_bb[1]);\nEndIf\n\
                         If (Fabs(pc_bb[5] - pc_bb[2]) > pc_ext)\n  pc_ext = Fabs(pc_bb[5] - pc_bb[2]);\nEndIf\n\
                         If (pc_ext <= 0)\n  pc_ext = 1.0;\nEndIf\n",
                    );
                    let _ = writeln!(buf, "pc_base_h = pc_ext * {:.8e};", frac);
                    buf.push_str("Mesh.MeshSizeFactor = 1.0;\n");
                    buf.push_str("Mesh.CharacteristicLengthMax = pc_base_h;\n");
                    if let Some(f) = active_floor {
                        let _ = writeln!(buf, "pc_min_h = {:.8e};", f);
                        buf.push_str("If (pc_min_h > pc_base_h)\n  pc_min_h = pc_base_h;\nEndIf\n");
                        buf.push_str("Mesh.CharacteristicLengthMin = pc_min_h;\n");
                    }
                    "pc_base_h".to_owned()
                } else {
                    let _ = writeln!(buf, "Mesh.MeshSizeFactor = {:.4};", frac * 6.0);
                    "0.05".to_owned()
                }
            };
            let mut next_field_id = 1usize;
            emit_local_size_fields(
                &mut buf,
                project,
                params,
                options,
                &size_max_expr,
                cad_scale_hint,
                &[],
                &mut next_field_id,
                None,
                true,
            )?;
            let _ = writeln!(
                buf,
                "Mesh.ElementOrder = {};\nMesh.MshFileVersion = 4.1;\nMesh.Binary = {};",
                options.element_order, binary_flag
            );
            Ok(buf)
        }
        GmshSource::ParametricGeometry => {
            if project.geometry.is_empty() {
                return Err("当前工程没有几何图元，无法生成 Gmsh .geo 脚本".to_owned());
            }
            let fused_union =
                project.geometry_finalization == GeometryFinalization::FormUnion && project.geometry.len() > 1;

            let mut gb = GeoBuilder::new(params);
            let mut dom_vols: Vec<(usize, String)> = Vec::with_capacity(project.geometry.len());
            for (di, feat) in project.geometry.iter().enumerate() {
                let vol_expr = gb.emit_feature(feat, [0.0, 0.0, 0.0])?;
                dom_vols.push((di, vol_expr));
            }

            if fused_union {
                gb.buf.push_str("\n// Form Union: conformal shared interfaces (omit Physical Volume so each OCC fragment keeps its elementary entityTag)\n");
                gb.buf.push_str("frag[] = BooleanFragments{ Volume{:}; Delete; }{};\n");
            } else {
                gb.buf.push_str("\n// Physical volume groups\n");
                for (di, vol_expr) in &dom_vols {
                    let phys_id = di + 1;
                    let _ = writeln!(gb.buf, "Physical Volume({phys_id}) = {{{vol_expr}}};");
                }
            }

            let base_h = options.target_size.unwrap_or_else(|| {
                let scale = if gb.extent_hint > 0.0 { gb.extent_hint } else { 1.0 };
                (scale * preset_size_fraction(project.mesh.preset)).max(1e-6)
            });
            gb.buf.push_str("\n// Mesh sizing & output format\n");

            let has_local_rules = project.mesh.local_size_rules.iter().any(|r| r.enabled);
            let scale_hint = if gb.extent_hint > 0.0 { gb.extent_hint } else { 1.0 };
            let factor_map = build_domain_factor_map(&project.mesh);
            let mut existing_field_ids: Vec<usize> = Vec::new();
            let mut next_field_id = 1usize;
            let mut resolved_feats_cache: Option<Vec<crate::geometry::ResolvedFeature>> = None;
            let mut effective_max_h = base_h;

            if fused_union {
                let has_custom_factors = (0..project.geometry.len())
                    .any(|di| factor_map.get(&di).is_some_and(|&f| (f - 1.0).abs() > 1e-3));
                if has_custom_factors {
                    let resolved_feats = crate::geometry::resolve_features(project, params)?;
                    let mut min_local_h = f64::INFINITY;
                    let mut max_local_h = 0.0_f64;
                    let mut dom_h: Vec<f64> = Vec::with_capacity(resolved_feats.len());
                    for di in 0..resolved_feats.len() {
                        let factor = factor_map.get(&di).copied().unwrap_or(1.0);
                        let lh = (base_h * factor).max(1e-7);
                        min_local_h = min_local_h.min(lh);
                        max_local_h = max_local_h.max(lh);
                        dom_h.push(lh);
                    }
                    // BoxField + Min applies the minimum size over each feature's AABB. When two features
                    // with differing target sizes have overlapping 3D AABBs, the finer AABB leaks into the
                    // coarser domain unless the finer feature is an axis-aligned Box (exact AABB == solid)
                    // ordered after the coarser feature (last-feature-wins owns the entire overlap).
                    for i in 0..resolved_feats.len() {
                        for j in (i + 1)..resolved_feats.len() {
                            if (dom_h[i] - dom_h[j]).abs() <= 1e-6 * dom_h[i].max(dom_h[j]) {
                                continue;
                            }
                            let a = resolved_feats[i].bbox;
                            let b = resolved_feats[j].bbox;
                            let scale = a
                                .extents()
                                .max_element()
                                .max(b.extents().max_element())
                                .max(1e-12);
                            let eps = 1e-9 * scale;
                            let ox = a.max.x.min(b.max.x) - a.min.x.max(b.min.x);
                            let oy = a.max.y.min(b.max.y) - a.min.y.max(b.min.y);
                            let oz = a.max.z.min(b.max.z) - a.min.z.max(b.min.z);
                            if ox > eps && oy > eps && oz > eps {
                                let (finer_i, coarser_i) = if dom_h[i] < dom_h[j] { (i, j) } else { (j, i) };
                                let exact_last_box = matches!(
                                    project.geometry[finer_i].kind,
                                    GeometryKind::Box { .. }
                                ) && finer_i > coarser_i;
                                if !exact_last_box {
                                    return Err(format!(
                                        "FormUnion 模式下域「{}」(尺寸 {:.3e}) 与域「{}」(尺寸 {:.3e}) 的包围盒重叠，Gmsh Box+Min 背景场会导致更细尺寸泄漏到相邻/外部粗网格域；请改用 FormAssembly 模式，或仅对后置轴对齐长方体(Box)设置更细局部尺寸。",
                                        resolved_feats[finer_i].name,
                                        dom_h[finer_i],
                                        resolved_feats[coarser_i].name,
                                        dom_h[coarser_i],
                                    ));
                                }
                            }
                        }
                    }
                    let min_h = compute_gmsh_char_length_min(min_local_h, &project.mesh);
                    let _ = writeln!(gb.buf, "Mesh.CharacteristicLengthMin = {:.8e};", min_h);
                    let _ = writeln!(gb.buf, "Mesh.CharacteristicLengthMax = {:.8e};", max_local_h);
                    effective_max_h = max_local_h;
                    for (di, feat) in resolved_feats.iter().enumerate() {
                        let lh = dom_h[di];
                        let fid = next_field_id;
                        next_field_id += 1;
                        let b = feat.bbox;
                        let _ = writeln!(gb.buf, "Field[{fid}] = Box;");
                        let _ = writeln!(gb.buf, "Field[{fid}].VIn = {lh:.8e};");
                        let _ = writeln!(gb.buf, "Field[{fid}].VOut = {max_local_h:.8e};");
                        let _ = writeln!(gb.buf, "Field[{fid}].XMin = {:.8e};", b.min.x);
                        let _ = writeln!(gb.buf, "Field[{fid}].XMax = {:.8e};", b.max.x);
                        let _ = writeln!(gb.buf, "Field[{fid}].YMin = {:.8e};", b.min.y);
                        let _ = writeln!(gb.buf, "Field[{fid}].YMax = {:.8e};", b.max.y);
                        let _ = writeln!(gb.buf, "Field[{fid}].ZMin = {:.8e};", b.min.z);
                        let _ = writeln!(gb.buf, "Field[{fid}].ZMax = {:.8e};", b.max.z);
                        existing_field_ids.push(fid);
                    }
                    if !has_local_rules {
                        let bg_id = next_field_id;
                        next_field_id += 1;
                        let list_str = existing_field_ids
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", ");
                        let _ = writeln!(gb.buf, "Field[{bg_id}] = Min;");
                        let _ = writeln!(gb.buf, "Field[{bg_id}].FieldsList = {{{list_str}}};");
                        let _ = writeln!(gb.buf, "Background Field = {bg_id};");
                        gb.buf.push_str("Mesh.MeshSizeExtendFromBoundary = 0;\n");
                    }
                    resolved_feats_cache = Some(resolved_feats);
                } else {
                    let min_h = compute_gmsh_char_length_min(base_h, &project.mesh);
                    let _ = writeln!(gb.buf, "Mesh.CharacteristicLengthMin = {:.8e};", min_h);
                    let _ = writeln!(gb.buf, "Mesh.CharacteristicLengthMax = {:.8e};", base_h);
                }
            } else {
                let mut min_local_h = f64::INFINITY;
                let mut max_local_h = 0.0_f64;
                let mut per_dom_h: Vec<(&str, f64)> = Vec::with_capacity(dom_vols.len());
                for (di, vol_expr) in &dom_vols {
                    let factor = factor_map.get(di).copied().unwrap_or(1.0);
                    let local_h = (base_h * factor).max(1e-7);
                    min_local_h = min_local_h.min(local_h);
                    max_local_h = max_local_h.max(local_h);
                    per_dom_h.push((vol_expr.as_str(), local_h));
                }
                let min_h = compute_gmsh_char_length_min(min_local_h, &project.mesh);
                let _ = writeln!(gb.buf, "Mesh.CharacteristicLengthMin = {:.8e};", min_h);
                let _ = writeln!(gb.buf, "Mesh.CharacteristicLengthMax = {:.8e};", max_local_h);
                effective_max_h = max_local_h;
                let varying_doms = per_dom_h.len() > 1 && min_local_h < max_local_h * (1.0 - 1e-6);
                for (vol_expr, local_h) in &per_dom_h {
                    let _ = writeln!(
                        gb.buf,
                        "Characteristic Length {{ PointsOf{{ Volume{{{vol_expr}}}; }} }} = {local_h:.8e};"
                    );
                    if has_local_rules && varying_doms {
                        // Preserve per-domain size factors under Background Field + MeshSizeExtendFromBoundary = 0.
                        let fid = next_field_id;
                        next_field_id += 1;
                        let _ = writeln!(gb.buf, "Field[{fid}] = Constant;");
                        let _ = writeln!(gb.buf, "Field[{fid}].VIn = {local_h:.8e};");
                        let _ = writeln!(gb.buf, "Field[{fid}].VOut = {max_local_h:.8e};");
                        let _ = writeln!(gb.buf, "Field[{fid}].VolumesList = {{{vol_expr}}};");
                        existing_field_ids.push(fid);
                    }
                }
            }

            if project.mesh.curvature_refinement.enabled {
                let _ = writeln!(
                    gb.buf,
                    "Mesh.MeshSizeFromCurvature = {};",
                    project.mesh.curvature_refinement.elements_per_2pi
                );
            }

            if has_local_rules {
                if resolved_feats_cache.is_none() {
                    resolved_feats_cache = Some(crate::geometry::resolve_features(project, params)?);
                }
                let size_max_expr = format!("{effective_max_h:.8e}");
                emit_local_size_fields(
                    &mut gb.buf,
                    project,
                    params,
                    options,
                    &size_max_expr,
                    scale_hint,
                    &existing_field_ids,
                    &mut next_field_id,
                    resolved_feats_cache.as_deref(),
                    false,
                )?;
            }

            let _ = writeln!(
                gb.buf,
                "Mesh.ElementOrder = {};\nMesh.MshFileVersion = 4.1;\nMesh.Binary = {};",
                options.element_order, binary_flag
            );
            Ok(gb.buf)
        }
    }
}

/// Write `model.geo` into `out_dir` and return its path.
pub fn write_gmsh_geo(
    project: &Project,
    params: &HashMap<String, f64>,
    out_dir: &Path,
    options: &GmshOptions,
) -> Result<PathBuf, String> {
    let geo_text = build_gmsh_geo(project, params, options)?;
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("创建 Gmsh 输出目录失败 ({}): {e}", out_dir.display()))?;
    let geo_path = out_dir.join("model.geo");
    std::fs::write(&geo_path, geo_text)
        .map_err(|e| format!("写入 Gmsh .geo 文件失败 ({}): {e}", geo_path.display()))?;
    Ok(geo_path)
}

/// Run `gmsh -3 -format msh4` on the generated `.geo` and import the resulting `.msh` into `MeshData`,
/// polling `cancel` so callers can abort long-running meshing jobs cleanly.
pub fn run_gmsh_mesher_cancellable(
    project: &Project,
    params: &HashMap<String, f64>,
    out_dir: &Path,
    options: &GmshOptions,
    cancel: &AtomicBool,
) -> Result<(Arc<MeshData>, PathBuf, Vec<String>), String> {
    if let GmshSource::CadFile(ref cad_path) = options.source {
        if !cad_path.is_file() {
            return Err(format!("CAD 文件不存在: {}", cad_path.display()));
        }
    }
    let gmsh_bin = find_gmsh_binary(&options.gmsh_bin_override)?;
    let geo_path = write_gmsh_geo(project, params, out_dir, options)?;
    let msh_path = out_dir.join("mesh.msh");

    let mut child = Command::new(&gmsh_bin)
        .arg("-3")
        .arg("-format")
        .arg("msh4")
        .arg("-o")
        .arg(&msh_path)
        .arg(&geo_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("执行 Gmsh ({gmsh_bin}) 失败: {e}"))?;

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_handle = std::thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut p) = stdout_pipe {
            let _ = p.read_to_string(&mut s);
        }
        s
    });
    let stderr_handle = std::thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut p) = stderr_pipe {
            let _ = p.read_to_string(&mut s);
        }
        s
    });

    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = stdout_handle.join();
            let _ = stderr_handle.join();
            return Err("已取消 Gmsh 网格划分".to_owned());
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => std::thread::sleep(Duration::from_millis(40)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return Err(format!("等待 Gmsh 进程失败: {e}"));
            }
        }
    };

    let stdout = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();

    let mut logs = Vec::new();
    for line in stdout.lines() {
        let t = line.trim();
        if !t.is_empty() && (t.starts_with("Info") || t.starts_with("Warning") || t.starts_with("Error")) {
            logs.push(t.to_owned());
        }
    }
    if logs.len() > 16 {
        let keep_from = logs.len() - 16;
        logs.drain(0..keep_from);
    }

    if !status.success() {
        return Err(format!(
            "Gmsh 网格划分失败 (code {:?}): {}",
            status.code(),
            stderr.trim()
        ));
    }

    if cancel.load(Ordering::Relaxed) {
        return Err("已取消 Gmsh 网格划分".to_owned());
    }
    let imported = import_mesh_file(&msh_path, project.mesh.preset, options.feature_angle_deg)?;
    if cancel.load(Ordering::Relaxed) {
        return Err("已取消 Gmsh 网格划分".to_owned());
    }
    let mut mesh_owned = imported;
    // Preserve current parametric material assignments when meshing project.geometry
    if matches!(options.source, GmshSource::ParametricGeometry) {
        let fused_union =
            project.geometry_finalization == GeometryFinalization::FormUnion && project.geometry.len() > 1;
        if fused_union {
            mesh_owned = remap_fused_union_mesh_domains(
                mesh_owned,
                project,
                params,
                options.feature_angle_deg,
            )?;
        } else {
            if mesh_owned.domains.len() != project.geometry.len() {
                return Err(format!(
                    "Gmsh 导出的物理域数量 ({}) 与当前参数化几何图元数量 ({}) 不一致，已阻止导入以避免材料映射错位。",
                    mesh_owned.domains.len(),
                    project.geometry.len()
                ));
            }
            for dom in &mut mesh_owned.domains {
                if let Some(feat) = project.geometry.get(dom.index) {
                    dom.name = feat.name.clone();
                    dom.material = feat.material;
                }
            }
        }
    }
    if matches!(options.source, GmshSource::ParametricGeometry) {
        crate::mesh::populate_imported_identity_pairs(&mut mesh_owned, project, params);
    }
    Ok((Arc::new(mesh_owned), msh_path, logs))
}

/// Remap tetrahedra from a Gmsh `FormUnion` (`BooleanFragments`) mesh back to exact
/// `project.geometry` domain indices and materials.
///
/// When Gmsh exports per-fragment elementary volume tags (`>= 2` distinct incoming groups),
/// each OCC fragment is classified atomically as a whole via volume-weighted majority vote
/// (preferring strictly-interior tets whose vertices and centroid all lie inside the same
/// feature), preventing coarse sliver tets on curved interfaces from leaking into an adjacent
/// domain. Every project geometry domain must receive at least one tetrahedron.
pub(crate) fn remap_fused_union_mesh_domains(
    mesh: MeshData,
    project: &Project,
    params: &HashMap<String, f64>,
    feature_angle_deg: f64,
) -> Result<MeshData, String> {
    let features = crate::geometry::resolve_features(project, params)?;
    if features.is_empty() {
        return Ok(mesh);
    }
    let bounds_list: Vec<crate::geometry::Bounds> = features.iter().map(|f| f.bbox).collect();
    let classify_point = |pt: glam::DVec3| -> Option<usize> {
        features
            .iter()
            .enumerate()
            .rev()
            .find(|(_, f)| crate::geometry::shape_contains_point(f, pt))
            .map(|(di, _)| di)
    };
    let nearest_aabb = |pt: glam::DVec3| -> usize {
        let mut best_di = 0usize;
        let mut best_d2 = f64::INFINITY;
        for (di, b) in bounds_list.iter().enumerate() {
            let clamped = pt.clamp(b.min, b.max);
            let d2 = (pt - clamped).length_squared();
            if d2 < best_d2 {
                best_d2 = d2;
                best_di = di;
            }
        }
        best_di
    };

    let mut groups: HashMap<u32, Vec<usize>> = HashMap::new();
    for (ti, &g) in mesh.tet_domain.iter().enumerate() {
        groups.entry(g).or_default().push(ti);
    }

    let mut new_tet_doms = vec![0u32; mesh.tets.len()];
    if groups.len() >= 2 {
        for tet_indices in groups.values() {
            let mut strict_votes = vec![0.0_f64; features.len()];
            let mut centroid_votes = vec![0.0_f64; features.len()];
            let mut vol_sum = 0.0_f64;
            let mut weighted_centroid = glam::DVec3::ZERO;

            for &ti in tet_indices {
                let tet = mesh.tets[ti];
                let p0 = glam::DVec3::from_array(mesh.nodes[tet[0] as usize]);
                let p1 = glam::DVec3::from_array(mesh.nodes[tet[1] as usize]);
                let p2 = glam::DVec3::from_array(mesh.nodes[tet[2] as usize]);
                let p3 = glam::DVec3::from_array(mesh.nodes[tet[3] as usize]);
                let vol = ((p1 - p0).cross(p2 - p0).dot(p3 - p0)).abs() / 6.0;
                let w = vol.max(1e-30);
                let c = (p0 + p1 + p2 + p3) * 0.25;
                vol_sum += w;
                weighted_centroid += c * w;

                if let Some(dc) = classify_point(c) {
                    centroid_votes[dc] += w;
                    if classify_point(p0) == Some(dc)
                        && classify_point(p1) == Some(dc)
                        && classify_point(p2) == Some(dc)
                        && classify_point(p3) == Some(dc)
                    {
                        strict_votes[dc] += w;
                    }
                }
            }

            let pick_winner = |votes: &[f64]| -> Option<usize> {
                let mut best_di = None;
                let mut best_v = 0.0_f64;
                for (di, &v) in votes.iter().enumerate() {
                    if v >= best_v && v > 0.0 {
                        best_v = v;
                        best_di = Some(di);
                    }
                }
                best_di
            };

            let group_dom = pick_winner(&strict_votes)
                .or_else(|| pick_winner(&centroid_votes))
                .unwrap_or_else(|| nearest_aabb(weighted_centroid / vol_sum.max(1e-30))) as u32;

            for &ti in tet_indices {
                new_tet_doms[ti] = group_dom;
            }
        }
    } else {
        for (ti, tet) in mesh.tets.iter().enumerate() {
            let p0 = glam::DVec3::from_array(mesh.nodes[tet[0] as usize]);
            let p1 = glam::DVec3::from_array(mesh.nodes[tet[1] as usize]);
            let p2 = glam::DVec3::from_array(mesh.nodes[tet[2] as usize]);
            let p3 = glam::DVec3::from_array(mesh.nodes[tet[3] as usize]);
            let c = (p0 + p1 + p2 + p3) * 0.25;
            let dom = classify_point(c).unwrap_or_else(|| nearest_aabb(c)) as u32;
            new_tet_doms[ti] = dom;
        }
    }

    let mut dom_counts = vec![0usize; features.len()];
    for &d in &new_tet_doms {
        if let Some(slot) = dom_counts.get_mut(d as usize) {
            *slot += 1;
        }
    }
    if let Some((missing_i, _)) = dom_counts.iter().enumerate().find(|(_, &c)| c == 0) {
        return Err(format!(
            "Gmsh FormUnion 域重映射后，几何域 #{}「{}」未分配到任何四面体单元（可能已被其他图元完全覆盖或网格过粗）",
            missing_i + 1,
            features[missing_i].name
        ));
    }

    let mut rebuilt = crate::mesh_import::rebuild_mesh_with_domains(mesh, new_tet_doms, feature_angle_deg, false)?;
    for dom in &mut rebuilt.domains {
        if let Some(feat) = project.geometry.get(dom.index) {
            dom.name = feat.name.clone();
            dom.material = feat.material;
        }
    }
    Ok(rebuilt)
}

/// Run `gmsh -3 -format msh4` on the generated `.geo` and import the resulting `.msh` into `MeshData`.
pub fn run_gmsh_mesher(
    project: &Project,
    params: &HashMap<String, f64>,
    out_dir: &Path,
    options: &GmshOptions,
) -> Result<(Arc<MeshData>, PathBuf, Vec<String>), String> {
    let never_cancel = AtomicBool::new(false);
    run_gmsh_mesher_cancellable(project, params, out_dir, options, &never_cancel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gmsh_geo_exports_primitives_union_assembly_and_refinement() {
        let mut p = Project::demo();
        p.geometry_finalization = GeometryFinalization::FormUnion;
        p.geometry.push(GeometryFeature {
            name: "Cyl".into(),
            kind: GeometryKind::Cylinder {
                radius: "0.02".into(),
                height: "0.08".into(),
            },
            position: ["0.20".into(), "0.05".into(), "0.04".into()],
            material: p.geometry[0].material,
        });
        let params = p.param_map();
        let geo = build_gmsh_geo(&p, &params, &GmshOptions::default()).unwrap();

        assert!(geo.contains("SetFactory(\"OpenCASCADE\");"));
        assert!(geo.contains("v_1 = newv; Box(v_1)"));
        assert!(geo.contains("v_2 = newv; Cylinder(v_2)"));
        assert!(geo.contains("frag[] = BooleanFragments{ Volume{:}; Delete; }{};"));
        assert!(!geo.contains("Physical Volume(1) = {Volume{:}};"), "FormUnion must omit merged Physical Volume to preserve per-fragment OCC entityTags");
        assert!(geo.contains("Mesh.MshFileVersion = 4.1;"));

        // FormUnion emits Box background size fields for non-unit domain_size_factors
        p.mesh.domain_size_factors = vec![(0, 0.5)];
        let geo_fu_ref = build_gmsh_geo(&p, &params, &GmshOptions::default()).unwrap();
        assert!(geo_fu_ref.contains("Field[1] = Box;"));
        assert!(geo_fu_ref.contains("Background Field = 3;"));

        // FormAssembly preserves per-domain Physical Volumes and widens sizing bounds for < 0.35 and > 1.0
        p.geometry_finalization = GeometryFinalization::FormAssembly;
        p.mesh.domain_size_factors = vec![(0, 0.1), (1, 2.5)];
        let geo_asm = build_gmsh_geo(&p, &params, &GmshOptions {
            target_size: Some(0.01),
            ..GmshOptions::default()
        }).unwrap();
        assert!(geo_asm.contains("Physical Volume(1) = {v_1};"));
        assert!(geo_asm.contains("Physical Volume(2) = {v_2};"));
        assert!(geo_asm.contains("Mesh.CharacteristicLengthMin = 3.50000000e-4;"));
        assert!(geo_asm.contains("Mesh.CharacteristicLengthMax = 2.50000000e-2;"));
        assert!(geo_asm.contains("Characteristic Length { PointsOf{ Volume{v_1}; } } = 1.00000000e-3;"));
        assert!(geo_asm.contains("Characteristic Length { PointsOf{ Volume{v_2}; } } = 2.50000000e-2;"));
    }

    #[test]
    fn gmsh_geo_supports_multi_material_form_union_and_size_fields() {
        let mut p = Project::demo();
        p.geometry_finalization = GeometryFinalization::FormUnion;
        p.geometry = vec![
            GeometryFeature {
                name: "LeftBlock".into(),
                kind: GeometryKind::Box {
                    width: "0.10".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0.05".into(), "0.02".into(), "0.02".into()],
                material: 0,
            },
            GeometryFeature {
                name: "RightBlock".into(),
                kind: GeometryKind::Box {
                    width: "0.10".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0.15".into(), "0.02".into(), "0.02".into()],
                material: 1,
            },
        ];
        p.mesh.domain_size_factors = vec![(1, 0.5)];
        let params = p.param_map();
        let geo = build_gmsh_geo(&p, &params, &GmshOptions::default()).unwrap();
        assert!(geo.contains("BooleanFragments{ Volume{:}; Delete; }{};"));
        assert!(geo.contains("Field[1] = Box;"));
        assert!(geo.contains("Field[2] = Box;"));
        assert!(geo.contains("Field[3] = Min;"));
        assert!(geo.contains("Background Field = 3;"));

        // Verify post-import domain remapping recovers both materials & keeps shared interface welded
        let raw_mesh = crate::mesh::generate_mesh(&p, &params).unwrap();
        let mut flattened = (*raw_mesh).clone();
        flattened.tet_domain.fill(0);
        let remapped = remap_fused_union_mesh_domains(flattened, &p, &params, 35.0).unwrap();
        assert_eq!(remapped.domains.len(), 2, "Must recover 2 distinct material domains");
        assert_eq!(remapped.domains[0].name, "LeftBlock");
        assert_eq!(remapped.domains[0].material, 0);
        assert_eq!(remapped.domains[1].name, "RightBlock");
        assert_eq!(remapped.domains[1].material, 1);
        assert!(remapped.tet_domain.iter().any(|&d| d == 0));
        assert!(remapped.tet_domain.iter().any(|&d| d == 1));
        // Conformal interface at x = 0.10 must have zero exterior boundary faces
        let iface_faces = remapped
            .boundary_faces
            .iter()
            .filter(|f| {
                let cx = (remapped.nodes[f.tri[0] as usize][0]
                    + remapped.nodes[f.tri[1] as usize][0]
                    + remapped.nodes[f.tri[2] as usize][0])
                    / 3.0;
                (cx - 0.10).abs() < 1e-6
            })
            .count();
        assert_eq!(iface_faces, 0, "FormUnion shared internal interface must not appear as exterior boundary");
    }

    #[test]
    fn gmsh_form_union_fragment_atomic_curved_remap_and_nested_size_guard() {
        let mut p = Project::demo();
        p.geometry_finalization = GeometryFinalization::FormUnion;
        // Outer Box [0, 0.1]^3 (domain 0) enclosing inner Sphere centered at (0.05,0.05,0.05) r=0.02 (domain 1)
        p.geometry = vec![
            GeometryFeature {
                name: "OuterBox".into(),
                kind: GeometryKind::Box {
                    width: "0.10".into(),
                    depth: "0.10".into(),
                    height: "0.10".into(),
                },
                position: ["0.05".into(), "0.05".into(), "0.05".into()],
                material: 0,
            },
            GeometryFeature {
                name: "InnerSphere".into(),
                kind: GeometryKind::Sphere {
                    radius: "0.02".into(),
                },
                position: ["0.05".into(), "0.05".into(), "0.05".into()],
                material: 1,
            },
        ];
        let params = p.param_map();

        // Coarser inner sphere inside finer outer box must be rejected in FormUnion (Box+Min would override it)
        p.mesh.domain_size_factors = vec![(0, 0.5), (1, 2.0)];
        let err = build_gmsh_geo(&p, &params, &GmshOptions::default())
            .expect_err("Nested coarser inner feature must fail in FormUnion Box+Min");
        assert!(err.contains("FormAssembly"), "unexpected error: {err}");

        // Finer inner curved Sphere inside coarser outer box must also be rejected (AABB corners leak into outer box)
        p.mesh.domain_size_factors = vec![(0, 1.0), (1, 0.3)];
        let curved_err = build_gmsh_geo(&p, &params, &GmshOptions::default())
            .expect_err("Finer inner curved sphere must fail due to Box+Min AABB corner leakage");
        assert!(curved_err.contains("FormAssembly"), "unexpected error: {curved_err}");

        // Finer inner axis-aligned Box (later index > outer index) inside coarser outer box is exact and valid
        let mut p_box_in_box = p.clone();
        p_box_in_box.geometry[1] = GeometryFeature {
            name: "InnerBox".into(),
            kind: GeometryKind::Box {
                width: "0.04".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.05".into(), "0.05".into(), "0.05".into()],
            material: 1,
        };
        assert!(build_gmsh_geo(&p_box_in_box, &params, &GmshOptions::default()).is_ok());

        // Synthetic 2-fragment mesh:
        // Fragment 0 (outer shell): 1 large interior tet in OuterBox + 1 curved-boundary sliver tet
        // whose centroid slightly dips inside InnerSphere (distance 0.019 < 0.02 from center).
        // Fragment 1 (inner sphere): 1 tet strictly inside InnerSphere.
        let nodes = vec![
            // Tet 0 (OuterBox interior, large volume)
            [0.005, 0.005, 0.005],
            [0.025, 0.005, 0.005],
            [0.005, 0.025, 0.005],
            [0.005, 0.005, 0.025],
            // Tet 1 (curved-boundary sliver belonging to Fragment 0, centroid at (0.068, 0.05, 0.05) -> inside sphere!)
            [0.070, 0.050, 0.050],
            [0.069, 0.051, 0.050],
            [0.069, 0.050, 0.051],
            [0.064, 0.049, 0.049],
            // Tet 2 (InnerSphere interior, Fragment 1)
            [0.045, 0.045, 0.045],
            [0.055, 0.045, 0.045],
            [0.045, 0.055, 0.045],
            [0.045, 0.045, 0.055],
        ];
        let tets = vec![[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]];
        let tet_domain = vec![0, 0, 1];
        let base_mesh = crate::mesh_import::build_mesh_from_tets_and_domains_for_test(nodes, tets, tet_domain);
        let remapped = remap_fused_union_mesh_domains(base_mesh, &p, &params, 35.0).unwrap();
        assert_eq!(remapped.tet_domain[0], 0);
        assert_eq!(
            remapped.tet_domain[1], 0,
            "Curved-boundary sliver tet in Fragment 0 must stay in OuterBox (domain 0) via fragment-atomic voting"
        );
        assert_eq!(remapped.tet_domain[2], 1);
    }

    #[test]
    fn gmsh_geo_exports_step_cad_import_with_meter_unit_and_rejects_invalid_extension() {
        let p = Project::demo();
        let params = p.param_map();

        let step_path = std::env::temp_dir().join("bracket.step");
        let opts_ok = GmshOptions {
            source: GmshSource::CadFile(step_path.clone()),
            target_size: Some(0.005),
            ..GmshOptions::default()
        };
        let geo = build_gmsh_geo(&p, &params, &opts_ok).unwrap();
        let unit_pos = geo.find("Geometry.OCCTargetUnit = \"M\";").expect("missing OCCTargetUnit");
        let step_str = step_path.to_string_lossy().replace('\\', "/");
        let shape_pos = geo.find(&format!("ShapeFromFile(\"{step_str}\")")).expect("missing ShapeFromFile");
        assert!(unit_pos < shape_pos);
        assert!(geo.contains("vols[] = Volume{:};\nIf (#vols[] > 1)"));
        assert!(!geo.contains("Physical Volume(\"CAD_Domain\")"), "must not collapse all CAD volumes into one group");
        assert!(geo.contains("If (#pc_vols[] > 0)"), "must guard volume loop against empty list");
        assert!(geo.contains("Physical Volume(Sprintf(\"Volume_%.0f\", pc_vt), pc_vt) = {pc_vt};"));
        assert!(geo.contains("If (#pc_surfs[] > 0)"), "must guard surface loop against empty list");
        assert!(geo.contains("Physical Surface(Sprintf(\"Surface_%.0f\", pc_st), pc_st) = {pc_st};"));
        assert!(geo.contains("If (#pc_curves[] > 0)"), "must guard curve loop against empty list");
        assert!(geo.contains("Physical Curve(Sprintf(\"Curve_%.0f\", pc_ct), pc_ct) = {pc_ct};"));
        assert!(geo.contains("Mesh.CharacteristicLengthMax = 5.00000000e-3;"));

        let brep_path = std::env::temp_dir().join("housing.brep");
        let opts_brep = GmshOptions {
            source: GmshSource::CadFile(brep_path.clone()),
            ..GmshOptions::default()
        };
        let geo_brep = build_gmsh_geo(&p, &params, &opts_brep).unwrap();
        let brep_str = brep_path.to_string_lossy().replace('\\', "/");
        assert!(geo_brep.contains(&format!("ShapeFromFile(\"{brep_str}\")")));
        assert!(geo_brep.contains("Physical Surface(Sprintf(\"Surface_%.0f\", pc_st), pc_st) = {pc_st};"));
        assert!(geo_brep.contains("Physical Curve(Sprintf(\"Curve_%.0f\", pc_ct), pc_ct) = {pc_ct};"));

        let opts_bad = GmshOptions {
            source: GmshSource::CadFile(std::env::temp_dir().join("model.obj")),
            ..GmshOptions::default()
        };
        assert!(build_gmsh_geo(&p, &params, &opts_bad).is_err());
    }

    #[test]
    fn gmsh_geo_parses_extrude2d_with_function_commas() {
        let mut p = Project::demo();
        p.geometry = vec![GeometryFeature {
            name: "Poly".into(),
            kind: GeometryKind::Extrude2D {
                polygon: "0,0; max(0.01,0.02),0; 0,min(0.02,0.03)".into(),
                height: "0.05".into(),
                plane: crate::model::WorkPlane::XY,
                fillet_radius: String::new(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        let params = p.param_map();
        let geo = build_gmsh_geo(&p, &params, &GmshOptions::default()).unwrap();
        assert!(geo.contains("p_2 = newp; Point(p_2) = {2.0000000000e-2, 0.0000000000e0"));
        assert!(geo.contains("p_3 = newp; Point(p_3) = {0.0000000000e0, 2.0000000000e-2"));
    }

    #[test]
    fn gmsh_geo_preserves_compound_offsets_and_multibody_arrays() {
        let mut p = Project::demo();
        let base_box = GeometryFeature {
            name: "A".into(),
            kind: GeometryKind::Box {
                width: "0.04".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0.01".into(), "0".into(), "0".into()],
            material: 0,
        };
        let cut_box = GeometryFeature {
            name: "B".into(),
            kind: GeometryKind::Box {
                width: "0.02".into(),
                depth: "0.02".into(),
                height: "0.06".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let bool_feat = GeometryFeature {
            name: "Cut".into(),
            kind: GeometryKind::Boolean {
                op: BooleanOp::Difference,
                a: Box::new(base_box),
                b: Box::new(cut_box),
            },
            position: ["0.1".into(), "0".into(), "0".into()],
            material: 0,
        };
        let mirror_feat = GeometryFeature {
            name: "Mir".into(),
            kind: GeometryKind::Mirror {
                source: Box::new(bool_feat),
                axis: MirrorAxis::X,
                offset: "0.0".into(),
            },
            position: ["0.2".into(), "0.05".into(), "0".into()],
            material: 0,
        };
        p.geometry = vec![mirror_feat];
        let params = p.param_map();
        let geo = build_gmsh_geo(&p, &params, &GmshOptions::default()).unwrap();
        // Boolean propagated its 0.1 X offset into operand A (0.1 + 0.01 - 0.02 = 0.09)
        assert!(geo.contains("v_1 = newv; Box(v_1) = {9.0000000000e-2,"));
        // Multi-body array preserved without [0] truncation
        assert!(geo.contains("bool_3[] = BooleanDifference{ Volume{v_1}; Delete; }{ Volume{v_2}; Delete; };"));
        assert!(geo.contains("mir_4[] = Symmetry {1, 0, 0, -0.0000000000e0} { Duplicata { Volume{bool_3[]}; } };"));
        // Mirror translates after reflection by its own position (0.2, 0.05, 0)
        assert!(geo.contains("Translate {2.0000000000e-1, 5.0000000000e-2, 0.0000000000e0} { Volume{mir_4[]}; }"));
        assert!(geo.contains("Physical Volume(1) = {mir_4[]};"));
    }
    #[test]
    fn gmsh_geo_exports_workplane_revolve2d_and_fillet() {
        let mut p = Project::demo();
        p.geometry = vec![
            GeometryFeature {
                name: "旋转法兰".into(),
                kind: GeometryKind::Revolve2D {
                    polygon: "0.02,0; 0.04,0; 0.04,0.03; 0.02,0.03".into(),
                    angle_deg: "180".into(),
                    plane: crate::model::WorkPlane::XZ,
                    fillet_radius: "0.002".into(),
                    segments: 24,
                },
                position: ["0".into(), "0".into(), "0".into()],
                material: 0,
            },
            GeometryFeature {
                name: "圆角块".into(),
                kind: GeometryKind::Fillet {
                    source: Box::new(GeometryFeature::box_feature("源块", "0.04", "0.04", "0.04", 0)),
                    radius: "0.004".into(),
                },
                position: ["0.10".into(), "0".into(), "0".into()],
                material: 0,
            },
        ];
        let params = p.param_map();
        let geo = build_gmsh_geo(&p, &params, &GmshOptions::default()).unwrap();
        assert!(geo.contains("Extrude {{0.0000000000e0, 0.0000000000e0, 1.0000000000e0}"));
        assert!(geo.contains("Circle("), "2D filleted sketch must emit native Gmsh Circle arcs");
        assert!(geo.contains("Unique(Abs(Boundary{ Surface{"));
        assert!(geo.contains("Fillet{"));

        // Unsupported Fillet source (Revolve2D) must be rejected by Gmsh export
        p.geometry = vec![GeometryFeature {
            name: "非法旋转倒角".into(),
            kind: GeometryKind::Fillet {
                source: Box::new(GeometryFeature {
                    name: "旋转源".into(),
                    kind: GeometryKind::Revolve2D {
                        polygon: "0.02,0; 0.04,0; 0.04,0.03; 0.02,0.03".into(),
                        angle_deg: "360".into(),
                        plane: crate::model::WorkPlane::XZ,
                        fillet_radius: String::new(),
                        segments: 16,
                    },
                    position: ["0".into(), "0".into(), "0".into()],
                    material: 0,
                }),
                radius: "0.002".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        assert!(build_gmsh_geo(&p, &params, &GmshOptions::default()).is_err());

        // Over-limit fillet radius on a supported Box (0.04m cube with r=0.03m > 0.02m half-size) must be rejected
        p.geometry = vec![GeometryFeature {
            name: "超限圆角块".into(),
            kind: GeometryKind::Fillet {
                source: Box::new(GeometryFeature::box_feature("源块", "0.04", "0.04", "0.04", 0)),
                radius: "0.03".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        assert!(build_gmsh_geo(&p, &params, &GmshOptions::default()).is_err());
    }

    #[test]
    fn gmsh_geo_rejects_control_chars_in_cad_path() {
        let p = Project::demo();
        let params = p.param_map();
        let opts_nl = GmshOptions {
            source: GmshSource::CadFile(std::path::PathBuf::from("evil\nfoo.step")),
            ..GmshOptions::default()
        };
        let err_nl = build_gmsh_geo(&p, &params, &opts_nl).unwrap_err();
        assert!(err_nl.contains("非法字符"), "expected control-char rejection, got: {err_nl}");

        let opts_quote = GmshOptions {
            source: GmshSource::CadFile(std::path::PathBuf::from("evil\");foo.step")),
            ..GmshOptions::default()
        };
        let err_quote = build_gmsh_geo(&p, &params, &opts_quote).unwrap_err();
        assert!(err_quote.contains("双引号"), "expected double-quote rejection, got: {err_quote}");
    }

    #[test]
    fn gmsh_options_binary_and_second_order_geo_generation() {
        let p = Project::demo();
        let params = p.param_map();

        let opts_p2_bin = GmshOptions {
            binary_msh: true,
            element_order: 2,
            ..GmshOptions::default()
        };
        let geo = build_gmsh_geo(&p, &params, &opts_p2_bin).unwrap();
        assert!(geo.contains("Mesh.ElementOrder = 2;"));
        assert!(geo.contains("Mesh.Binary = 1;"));

        let opts_cad = GmshOptions {
            source: GmshSource::CadFile(std::path::PathBuf::from("part.step")),
            binary_msh: true,
            element_order: 2,
            ..GmshOptions::default()
        };
        let geo_cad = build_gmsh_geo(&p, &params, &opts_cad).unwrap();
        assert!(geo_cad.contains("Mesh.ElementOrder = 2;"));
        assert!(geo_cad.contains("Mesh.Binary = 1;"));

        for bad_order in [0u8, 3u8] {
            let opts_bad = GmshOptions {
                element_order: bad_order,
                ..GmshOptions::default()
            };
            assert!(
                build_gmsh_geo(&p, &params, &opts_bad).is_err(),
                "element_order={bad_order} must be rejected"
            );
        }
    }

    #[test]
    fn gmsh_geo_emits_local_size_distance_threshold_min_and_curvature() {
        let mut p = Project::blank();
        p.geometry = vec![GeometryFeature {
            name: "Block".into(),
            kind: GeometryKind::Box {
                width: "0.20".into(),
                depth: "0.08".into(),
                height: "0.04".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        p.named_selections.push(crate::model::NamedSelection {
            id: "ns_top_edge".into(),
            name: "TopEdge".into(),
            dim: EntityDim::Edge,
            rule: SelectionRule::BoundingBox {
                min: ["-0.11".into(), "-0.05".into(), "0.015".into()],
                max: ["-0.09".into(), "0.05".into(), "0.025".into()],
            },
            resolved_ids: Vec::new(),
            status: crate::topology::RebindStatus::Unresolved,
            status_message: None,
        });
        p.mesh.local_size_rules = vec![
            crate::model::LocalSizeRule {
                id: "lsr_1".into(),
                name: "LeftFace".into(),
                enabled: true,
                target: LocalSizeTarget::Entity {
                    dim: EntityDim::Face,
                    entity_id: 1,
                },
                h_min: 0.003,
                dist_max: 0.03,
            },
            crate::model::LocalSizeRule {
                id: "lsr_2".into(),
                name: "EdgeSel".into(),
                enabled: true,
                target: LocalSizeTarget::NamedSelection {
                    selection_id: "ns_top_edge".into(),
                },
                h_min: 0.002,
                dist_max: 0.02,
            },
            crate::model::LocalSizeRule {
                id: "lsr_3".into(),
                name: "CornerPt".into(),
                enabled: true,
                target: LocalSizeTarget::Entity {
                    dim: EntityDim::Vertex,
                    entity_id: 1,
                },
                h_min: 0.0015,
                dist_max: 0.015,
            },
        ];
        p.mesh.curvature_refinement = crate::model::CurvatureRefinement {
            enabled: true,
            elements_per_2pi: 24,
            min_size: 0.001,
        };
        let params = HashMap::new();
        // Vertex Entity rule without reference_topology must fail closed rather than guessing an OCC tag.
        assert!(build_gmsh_geo(&p, &params, &GmshOptions::default()).is_err());

        let base_mesh = crate::mesh::generate_mesh(&{
            let mut base_p = p.clone();
            base_p.mesh.local_size_rules.clear();
            base_p.mesh.curvature_refinement.enabled = false;
            base_p
        }, &params).unwrap();
        let opts = GmshOptions {
            reference_topology: Some(base_mesh.topology.clone()),
            ..GmshOptions::default()
        };
        let geo = build_gmsh_geo(&p, &params, &opts).unwrap();

        assert!(geo.contains("Mesh.MeshSizeFromCurvature = 24;"), "geo:\n{geo}");
        assert!(geo.contains("Mesh.CharacteristicLengthMin = 1.00000000e-3;")
            || geo.contains("Mesh.CharacteristicLengthMin = 1.00000000e-03;"), "geo:\n{geo}");
        assert!(geo.contains("= Distance;"), "geo:\n{geo}");
        assert!(geo.contains(".SurfacesList ="), "geo:\n{geo}");
        assert!(geo.contains(".CurvesList ="), "geo:\n{geo}");
        assert!(geo.contains(".PointsList ="), "geo:\n{geo}");
        assert!(geo.contains("= Threshold;"), "geo:\n{geo}");
        assert!(geo.contains(".SizeMin ="), "geo:\n{geo}");
        assert!(geo.contains(".DistMax ="), "geo:\n{geo}");
        assert!(geo.contains("= Min;"), "geo:\n{geo}");
        assert!(geo.contains("Background Field ="), "geo:\n{geo}");

        // Invalid rules are rejected fail-closed
        let mut bad = p.clone();
        bad.mesh.local_size_rules[0].h_min = -0.001;
        assert!(build_gmsh_geo(&bad, &params, &GmshOptions::default()).is_err());

        let mut bad_curv = p.clone();
        bad_curv.mesh.curvature_refinement.elements_per_2pi = 0;
        assert!(build_gmsh_geo(&bad_curv, &params, &GmshOptions::default()).is_err());
    }

    #[test]
    fn gmsh_geo_composes_form_union_box_fields_with_local_size_rules() {
        let mut p = Project::demo();
        p.geometry.push(GeometryFeature {
            name: "AdjacentBlock".into(),
            kind: GeometryKind::Box {
                width: "0.06".into(),
                depth: "0.08".into(),
                height: "0.02".into(),
            },
            position: ["0.09".into(), "0".into(), "0".into()],
            material: 0,
        });
        p.geometry_finalization = GeometryFinalization::FormUnion;
        p.mesh.domain_size_factors = vec![(0, 0.5)];
        p.mesh.local_size_rules = vec![crate::model::LocalSizeRule {
            id: "lsr_1".into(),
            name: "FaceRefine".into(),
            enabled: true,
            target: LocalSizeTarget::Entity {
                dim: EntityDim::Face,
                entity_id: 1,
            },
            h_min: 0.002,
            dist_max: 0.02,
        }];
        let params = crate::model::evaluate_project_parameters(&p).0;
        let geo = build_gmsh_geo(&p, &params, &GmshOptions::default()).unwrap();
        assert!(geo.contains("Field[1] = Box;"), "geo:\n{geo}");
        assert!(geo.contains("= Distance;"), "geo:\n{geo}");
        assert!(geo.contains("= Threshold;"), "geo:\n{geo}");
        assert!(geo.contains("= Min;"), "geo:\n{geo}");
        assert_eq!(geo.matches("Background Field =").count(), 1, "must emit exactly one Background Field");
    }

    #[test]
    fn gmsh_geo_handles_cylinder_cap_exclusion_cad_auto_scale_curvature_floor_and_form_assembly() {
        // 1. Cylinder lateral face excludes top/bottom caps; curvature-only preserves min_size floor
        let mut p_cyl = Project::blank();
        p_cyl.mesh.preset = MeshPreset::Normal;
        p_cyl.geometry = vec![GeometryFeature {
            name: "Cyl".into(),
            kind: GeometryKind::Cylinder {
                radius: "0.04".into(),
                height: "0.10".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        p_cyl.mesh.curvature_refinement = crate::model::CurvatureRefinement {
            enabled: true,
            elements_per_2pi: 24,
            min_size: 0.008, // > base_h * 0.35
        };
        let params = HashMap::new();
        let geo_curv = build_gmsh_geo(&p_cyl, &params, &GmshOptions::default()).unwrap();
        assert!(
            geo_curv.contains("Mesh.CharacteristicLengthMin = 8.00000000e-3;")
                || geo_curv.contains("Mesh.CharacteristicLengthMin = 8.00000000e-03;"),
            "curvature min_size floor must not be lowered below 0.008:
{geo_curv}"
        );

        p_cyl.mesh.local_size_rules = vec![crate::model::LocalSizeRule {
            id: "lsr_lat".into(),
            name: "Lat".into(),
            enabled: true,
            target: LocalSizeTarget::Entity {
                dim: EntityDim::Face,
                entity_id: 1,
            },
            h_min: 0.003,
            dist_max: 0.02,
        }];
        let geo_cyl = build_gmsh_geo(&p_cyl, &params, &GmshOptions::default()).unwrap();
        assert!(
            geo_cyl.contains("-= Surface In BoundingBox"),
            "cylinder lateral selector should exclude planar caps:
{geo_cyl}"
        );

        // 2. CadFile with target_size = None uses dynamic BoundingBox extent & MeshSizeFactor = 1.0
        let mut p_cad = Project::blank();
        p_cad.named_selections.push(crate::model::NamedSelection {
            id: "ns_cad_box".into(),
            name: "CadZone".into(),
            dim: EntityDim::Face,
            rule: SelectionRule::BoundingBox {
                // Intentionally reversed min/max to verify normalization
                min: ["0.5".into(), "0.5".into(), "0.5".into()],
                max: ["-0.5".into(), "-0.5".into(), "-0.5".into()],
            },
            resolved_ids: Vec::new(),
            status: crate::topology::RebindStatus::Unresolved,
            status_message: None,
        });
        p_cad.mesh.local_size_rules = vec![crate::model::LocalSizeRule {
            id: "lsr_cad".into(),
            name: "CadLocal".into(),
            enabled: true,
            target: LocalSizeTarget::NamedSelection {
                selection_id: "ns_cad_box".into(),
            },
            h_min: 0.004,
            dist_max: 0.02,
        }];
        let cad_opts = GmshOptions {
            source: GmshSource::CadFile(PathBuf::from("part.step")),
            target_size: None,
            ..GmshOptions::default()
        };
        let geo_cad = build_gmsh_geo(&p_cad, &params, &cad_opts).unwrap();
        assert!(geo_cad.contains("pc_bb[] = BoundingBox Volume{pc_vols[]};"), "geo:
{geo_cad}");
        assert!(geo_cad.contains("Mesh.MeshSizeFactor = 1.0;"), "geo:
{geo_cad}");
        assert!(geo_cad.contains("pc_base_h"), "geo:
{geo_cad}");

        // 3. Multi-domain FormAssembly preserves per-domain factors via Constant fields when local rules are active
        let mut p_asm = Project::demo();
        p_asm.geometry.push(GeometryFeature {
            name: "SecondBlock".into(),
            kind: GeometryKind::Box {
                width: "0.06".into(),
                depth: "0.08".into(),
                height: "0.02".into(),
            },
            position: ["0.09".into(), "0".into(), "0".into()],
            material: 0,
        });
        p_asm.geometry_finalization = GeometryFinalization::FormAssembly;
        p_asm.mesh.domain_size_factors = vec![(0, 0.4)];
        p_asm.mesh.local_size_rules = vec![crate::model::LocalSizeRule {
            id: "lsr_asm".into(),
            name: "Face1".into(),
            enabled: true,
            target: LocalSizeTarget::Entity {
                dim: EntityDim::Face,
                entity_id: 1,
            },
            h_min: 0.002,
            dist_max: 0.015,
        }];
        let asm_params = crate::model::evaluate_project_parameters(&p_asm).0;
        let geo_asm = build_gmsh_geo(&p_asm, &asm_params, &GmshOptions::default()).unwrap();
        assert!(geo_asm.contains("= Constant;"), "expected Constant per-domain fields:
{geo_asm}");
        assert!(geo_asm.contains(".VolumesList ="), "expected VolumesList on Constant field:
{geo_asm}");
    }
}
