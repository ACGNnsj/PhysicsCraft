//! Resolved geometry, boundary naming conventions, preview tessellation and
//! STL/OBJ import.

use crate::expr;
use crate::model::{BooleanOp, GeometryFeature, GeometryKind, MirrorAxis, Project, WorkPlane};
use glam::DVec3;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

/// Boundary bin normals in the order -X, +X, -Y, +Y, -Z, +Z.
pub const BIN_NORMALS: [[f64; 3]; 6] = [
    [-1.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 0.0, 1.0],
];

pub const BIN_LABELS: [&str; 6] = ["-X", "+X", "-Y", "+Y", "-Z", "+Z"];

/// Preview colours per domain (sRGB display space).
pub const DOMAIN_COLORS: [[f32; 3]; 6] = [
    [0.44, 0.62, 0.83],
    [0.84, 0.64, 0.42],
    [0.47, 0.75, 0.61],
    [0.70, 0.56, 0.83],
    [0.85, 0.53, 0.53],
    [0.50, 0.73, 0.79],
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: DVec3,
    pub max: DVec3,
}

impl Bounds {
    pub fn empty() -> Self {
        Self {
            min: DVec3::splat(f64::INFINITY),
            max: DVec3::splat(f64::NEG_INFINITY),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z
    }

    pub fn from_min_max(min: DVec3, max: DVec3) -> Self {
        Self { min, max }
    }

    pub fn union_point(&mut self, p: DVec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn union(&mut self, other: &Bounds) {
        if !other.is_empty() {
            self.min = self.min.min(other.min);
            self.max = self.max.max(other.max);
        }
    }

    pub fn center(&self) -> DVec3 {
        (self.min + self.max) * 0.5
    }

    pub fn extents(&self) -> DVec3 {
        (self.max - self.min).max(DVec3::ZERO)
    }

    pub fn radius(&self) -> f64 {
        if self.is_empty() {
            1.0
        } else {
            (self.max - self.min).length() * 0.5
        }
    }
}

#[derive(Clone, Debug)]
pub enum Shape {
    /// Box centred at the feature position.
    Box { half: DVec3 },
    /// Cylinder along Z, centred at the feature position.
    Cylinder { radius: f64, half_height: f64 },
    Sphere { radius: f64 },
    /// Frustum / Cone along Z, centred at the feature position.
    Cone {
        bottom_radius: f64,
        top_radius: f64,
        half_height: f64,
    },
    /// Torus in the XY plane (axis along Z), centred at the feature position.
    Torus {
        major_radius: f64,
        minor_radius: f64,
    },
    /// 2D closed polygon on `plane` extruded along the plane normal (centered at feature position).
    Extrude2D {
        vertices: Vec<[f64; 2]>,
        raw_vertices: Vec<[f64; 2]>,
        fillet_radius_2d: f64,
        half_height: f64,
        plane: WorkPlane,
    },
    /// 2D closed profile on `plane` (u >= 0) revolved around the plane's V axis by `angle_rad`.
    Revolve2D {
        vertices: Vec<[f64; 2]>,
        angle_rad: f64,
        plane: WorkPlane,
        segments: usize,
    },
    /// 3D edge fillet / rounding applied to a resolved feature.
    Fillet {
        source: Box<ResolvedFeature>,
        radius: f64,
    },
    /// Planar mirror of a resolved feature across `axis = offset`.
    Mirror {
        source: Box<ResolvedFeature>,
        axis: MirrorAxis,
        offset: f64,
    },
    /// World-space triangles (position offset already applied) with optional YZ ray grid.
    Imported {
        triangles: Vec<[[f32; 3]; 3]>,
        ray_grid: Option<Arc<ImportedRayGrid>>,
    },
    /// Constructive solid geometry (CSG) boolean combination of two resolved features.
    Boolean {
        op: BooleanOp,
        a: Box<ResolvedFeature>,
        b: Box<ResolvedFeature>,
    },
}

impl Shape {
    pub fn kind_label(&self) -> &'static str {
        match self {
            Shape::Box { .. } => "长方体",
            Shape::Cylinder { .. } => "圆柱体",
            Shape::Sphere { .. } => "球体",
            Shape::Cone { .. } => "圆台/圆锥",
            Shape::Torus { .. } => "圆环",
            Shape::Extrude2D { .. } => "2D 拉伸",
            Shape::Revolve2D { .. } => "2D 旋转",
            Shape::Fillet { .. } => "3D 倒角/圆角",
            Shape::Mirror { .. } => "镜像体",
            Shape::Imported { .. } => "导入网格",
            Shape::Boolean { op, .. } => op.label(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ResolvedFeature {
    pub index: usize,
    pub name: String,
    pub center: DVec3,
    pub shape: Shape,
    pub material: usize,
    pub color: [f32; 3],
    pub bbox: Bounds,
}

#[derive(Clone, Debug)]
pub struct BoundaryInfo {
    pub id: u32,
    pub domain: usize,
    pub bin: usize,
    pub name: String,
    pub area: f64,
    pub native_tag: Option<i64>,
    pub native_name: Option<String>,
}

/// Triangle ready for rendering and CPU ray casting.
/// `boundary_id == 0` marks a generated slice-plane triangle (not pickable).
#[derive(Clone, Debug)]
pub struct SurfaceTri {
    pub p: [[f32; 3]; 3],
    pub n: [[f32; 3]; 3],
    pub boundary_id: u32,
    pub domain: u32,
    /// sRGB solid colour used when not in contour mode.
    pub color: [f32; 3],
    pub scalar: [f32; 3],
}

#[derive(Clone, Debug, Default)]
pub struct PreviewScene {
    pub tris: Vec<SurfaceTri>,
    pub wire: Vec<([f32; 3], [f32; 3])>,
    pub bbox: Bounds,
    pub boundaries: Vec<BoundaryInfo>,
}

/// Geometry measurements reported by the Definitions › 测量 dialog.
#[derive(Clone, Debug, Default)]
pub struct Measurements {
    pub domains: usize,
    pub boundaries: usize,
    pub size: DVec3,
    pub min: DVec3,
    pub max: DVec3,
    pub surface_area: f64,
    pub volume: f64,
}

/// Measure the tessellated preview: bounding box, surface area and the signed
/// volume of the (closed) domain surfaces.
pub fn measure_preview(scene: &PreviewScene) -> Measurements {
    let mut m = Measurements {
        domains: scene.tris.iter().map(|t| t.domain).collect::<HashSet<u32>>().len(),
        boundaries: scene.boundaries.len(),
        size: scene.bbox.extents(),
        min: scene.bbox.min,
        max: scene.bbox.max,
        ..Default::default()
    };
    let mut area = 0.0f64;
    let mut vol6 = 0.0f64;
    for t in &scene.tris {
        let p0 = DVec3::new(t.p[0][0] as f64, t.p[0][1] as f64, t.p[0][2] as f64);
        let p1 = DVec3::new(t.p[1][0] as f64, t.p[1][1] as f64, t.p[1][2] as f64);
        let p2 = DVec3::new(t.p[2][0] as f64, t.p[2][1] as f64, t.p[2][2] as f64);
        area += 0.5 * (p1 - p0).cross(p2 - p0).length();
        vol6 += p0.dot(p1.cross(p2));
    }
    m.surface_area = area;
    m.volume = (vol6 / 6.0).abs();
    m
}

/// Per-domain measurements reported by the Definitions › 查询 dialog.
#[derive(Clone, Debug)]
pub struct DomainMeasure {
    pub domain: u32,
    pub area: f64,
    pub volume: f64,
    pub bbox: Bounds,
}

/// Measure each domain (by the domain id stored on the preview triangles):
/// bounding box, surface area and signed volume of its closed surface.
pub fn measure_domains(scene: &PreviewScene) -> Vec<DomainMeasure> {
    let mut map: std::collections::BTreeMap<u32, DomainMeasure> = std::collections::BTreeMap::new();
    for t in &scene.tris {
        if t.boundary_id == 0 {
            continue;
        }
        let p0 = DVec3::new(t.p[0][0] as f64, t.p[0][1] as f64, t.p[0][2] as f64);
        let p1 = DVec3::new(t.p[1][0] as f64, t.p[1][1] as f64, t.p[1][2] as f64);
        let p2 = DVec3::new(t.p[2][0] as f64, t.p[2][1] as f64, t.p[2][2] as f64);
        let e = map.entry(t.domain).or_insert_with(|| DomainMeasure {
            domain: t.domain,
            area: 0.0,
            volume: 0.0,
            bbox: Bounds::empty(),
        });
        e.area += 0.5 * (p1 - p0).cross(p2 - p0).length();
        e.volume += p0.dot(p1.cross(p2)) / 6.0;
        e.bbox.union_point(p0);
        e.bbox.union_point(p1);
        e.bbox.union_point(p2);
    }
    map.into_values().map(|mut m| {
        m.volume = m.volume.abs();
        m
    })
    .collect()
}

impl Default for Bounds {
    fn default() -> Self {
        Bounds::empty()
    }
}

fn normal_to_bin(n: DVec3) -> usize {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if ax >= ay && ax >= az {
        if n.x < 0.0 { 0 } else { 1 }
    } else if ay >= az {
        if n.y < 0.0 { 2 } else { 3 }
    } else if n.z < 0.0 {
        4
    } else {
        5
    }
}

/// Split a `"x,y"` coordinate pair at its single top-level comma, ignoring commas inside `(...)`.
pub(crate) fn split_top_level_comma(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    let mut split_idx = None;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth < 0 {
                    return None;
                }
            }
            ',' if depth == 0 => {
                if split_idx.is_some() {
                    return None;
                }
                split_idx = Some(i);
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

/// Shared geometric boundary bin classifier used by both 3D preview and voxel meshing
/// so boundary IDs assigned on preview faces match the FEM boundary faces.
pub fn classify_shape_boundary_bin(feat: &ResolvedFeature, pos: DVec3, face_normal: DVec3) -> usize {
    match &feat.shape {
        Shape::Cone { bottom_radius, top_radius, half_height } => {
            let local = pos - feat.center;
            let eps = (half_height * 0.08).max(1e-6);
            if *bottom_radius > 1e-9 && (local.z + half_height).abs() <= eps && face_normal.z < -0.5 {
                return 4;
            }
            if *top_radius > 1e-9 && (local.z - half_height).abs() <= eps && face_normal.z > 0.5 {
                return 5;
            }
            // Side surface: classify by horizontal radial direction so flat cones
            // never collide with top/bottom cap IDs.
            let radial = DVec3::new(local.x, local.y, 0.0);
            if radial.length_squared() > 1e-24 {
                normal_to_bin(radial)
            } else {
                normal_to_bin(DVec3::new(face_normal.x, face_normal.y, 0.0))
            }
        }
        Shape::Torus { major_radius, .. } => {
            let local = pos - feat.center;
            let r_xy = (local.x * local.x + local.y * local.y).sqrt();
            if r_xy > 1e-12 {
                let cx = major_radius * local.x / r_xy;
                let cy = major_radius * local.y / r_xy;
                let analytic_n = DVec3::new(local.x - cx, local.y - cy, local.z).normalize_or_zero();
                if analytic_n.length_squared() > 0.5 {
                    return normal_to_bin(analytic_n);
                }
            }
            normal_to_bin(face_normal)
        }
        Shape::Extrude2D { vertices, half_height, plane, .. } => {
            let (u_ax, v_ax, w_ax) = workplane_basis(*plane);
            let local = workplane_to_local(*plane, pos - feat.center);
            let n_w = face_normal.dot(w_ax);
            let eps = (half_height * 0.08).max(1e-6);
            if (local.z + half_height).abs() <= eps && n_w < -0.5 {
                normal_to_bin(-w_ax)
            } else if (local.z - half_height).abs() <= eps && n_w > 0.5 {
                normal_to_bin(w_ax)
            } else {
                let mut best_d2 = f64::INFINITY;
                let mut best_n_2d = (face_normal.dot(u_ax), face_normal.dot(v_ax));
                let n = vertices.len();
                for i in 0..n {
                    let a = vertices[i];
                    let b = vertices[(i + 1) % n];
                    let ex = b[0] - a[0];
                    let ey = b[1] - a[1];
                    let len2 = ex * ex + ey * ey;
                    if len2 <= 1e-30 {
                        continue;
                    }
                    let t = (((local.x - a[0]) * ex + (local.y - a[1]) * ey) / len2).clamp(0.0, 1.0);
                    let dx = local.x - (a[0] + t * ex);
                    let dy = local.y - (a[1] + t * ey);
                    let d2 = dx * dx + dy * dy;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_n_2d = (ey, -ex);
                    }
                }
                normal_to_bin(u_ax * best_n_2d.0 + v_ax * best_n_2d.1)
            }
        }
        Shape::Revolve2D { vertices, angle_rad, plane, .. } => {
            let (u_ax, v_ax, w_ax) = workplane_basis(*plane);
            let local = workplane_to_local(*plane, pos - feat.center);
            let r = local.x.hypot(local.z);
            let v = local.y;

            // Find nearest non-axis profile edge in the (r, v) meridian plane.
            let mut best_d2 = f64::INFINITY;
            let mut best_nu_nv = None;
            let n = vertices.len();
            for i in 0..n {
                let a = vertices[i];
                let b = vertices[(i + 1) % n];
                if a[0] <= 1e-9 && b[0] <= 1e-9 {
                    continue;
                }
                let du = b[0] - a[0];
                let dv = b[1] - a[1];
                let len2 = du * du + dv * dv;
                if len2 <= 1e-30 {
                    continue;
                }
                let t = (((r - a[0]) * du + (v - a[1]) * dv) / len2).clamp(0.0, 1.0);
                let dr = r - (a[0] + t * du);
                let dz = v - (a[1] + t * dv);
                let d2 = dr * dr + dz * dz;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_nu_nv = Some((dv, -du));
                }
            }
            let d_prof = best_d2.sqrt();

            // Partial-sweep start/end cap planes (matching `preview_revolve2d`).
            if *angle_rad < std::f64::consts::TAU - 1e-6 {
                let n_start = w_ax;
                let (sa, ca) = angle_rad.sin_cos();
                let n_end = (-u_ax * sa - w_ax * ca).normalize_or_zero();
                let d_start = if local.x >= -1e-6 { local.z.abs() } else { f64::INFINITY };
                let proj_end = local.x * ca - local.z * sa;
                let d_end = if proj_end >= -1e-6 {
                    (local.x * sa + local.z * ca).abs()
                } else {
                    f64::INFINITY
                };
                if d_start <= d_prof + 1e-6 && d_start <= d_end && face_normal.dot(n_start) > 0.25 {
                    return normal_to_bin(n_start);
                }
                if d_end <= d_prof + 1e-6 && face_normal.dot(n_end) > 0.25 {
                    return normal_to_bin(n_end);
                }
            }

            if let Some((nu, nv)) = best_nu_nv {
                let n_3d = if r > 1e-9 {
                    let cp = local.x / r;
                    let sp = -local.z / r;
                    (u_ax * (nu * cp) + v_ax * nv - w_ax * (nu * sp)).normalize_or_zero()
                } else if nv.abs() > 1e-9 {
                    v_ax * nv.signum()
                } else {
                    face_normal
                };
                if n_3d.length_squared() > 1e-12 {
                    return normal_to_bin(n_3d);
                }
            }
            normal_to_bin(face_normal)
        }
        Shape::Fillet { source, .. } => {
            classify_shape_boundary_bin(source, pos - feat.center, face_normal)
        }
        Shape::Mirror { source, axis, offset } => {
            let src_pos = mirror_point(pos - feat.center, *axis, *offset);
            let src_n = match axis {
                MirrorAxis::X => DVec3::new(-face_normal.x, face_normal.y, face_normal.z),
                MirrorAxis::Y => DVec3::new(face_normal.x, -face_normal.y, face_normal.z),
                MirrorAxis::Z => DVec3::new(face_normal.x, face_normal.y, -face_normal.z),
            };
            let src_bin = classify_shape_boundary_bin(source, src_pos, src_n);
            let bn = bin_normal(src_bin);
            let refl_n = match axis {
                MirrorAxis::X => DVec3::new(-bn.x, bn.y, bn.z),
                MirrorAxis::Y => DVec3::new(bn.x, -bn.y, bn.z),
                MirrorAxis::Z => DVec3::new(bn.x, bn.y, -bn.z),
            };
            normal_to_bin(refl_n)
        }
        _ => normal_to_bin(face_normal),
    }
}

pub fn bin_normal(bin: usize) -> DVec3 {
    let n = BIN_NORMALS[bin.min(5)];
    DVec3::new(n[0], n[1], n[2])
}

/// Classify an outward normal into one of the six axis-aligned bins.
pub fn classify_normal(n: DVec3) -> usize {
    let a = n.abs();
    if a.x >= a.y && a.x >= a.z {
        if n.x < 0.0 { 0 } else { 1 }
    } else if a.y >= a.z {
        if n.y < 0.0 { 2 } else { 3 }
    } else if n.z < 0.0 {
        4
    } else {
        5
    }
}

/// Global boundary id for a domain and bin (1-based).
pub fn boundary_id(domain: usize, bin: usize) -> u32 {
    domain as u32 * 6 + bin as u32 + 1
}

pub fn domain_of_boundary(id: u32) -> usize {
    if id == 0 {
        0
    } else {
        ((id - 1) / 6) as usize
    }
}

pub fn bin_of_boundary(id: u32) -> usize {
    if id == 0 {
        0
    } else {
        ((id - 1) % 6) as usize
    }
}

pub fn boundary_name(shape: &Shape, domain: usize, bin: usize) -> String {
    let local = match shape {
        Shape::Box { .. } => {
            ["左侧面 (-X)", "右侧面 (+X)", "前侧面 (-Y)", "后侧面 (+Y)", "底面 (-Z)", "顶面 (+Z)"][bin.min(5)]
        }
        Shape::Cylinder { .. } => {
            ["侧面 -X 区", "侧面 +X 区", "侧面 -Y 区", "侧面 +Y 区", "底面 (-Z)", "顶面 (+Z)"][bin.min(5)]
        }
        Shape::Sphere { .. } => {
            ["球面 -X 区", "球面 +X 区", "球面 -Y 区", "球面 +Y 区", "球面 -Z 区", "球面 +Z 区"][bin.min(5)]
        }
        Shape::Cone { .. } => {
            ["锥侧面 -X 区", "锥侧面 +X 区", "锥侧面 -Y 区", "锥侧面 +Y 区", "底面 (-Z)", "顶面 (+Z)"][bin.min(5)]
        }
        Shape::Torus { .. } => {
            ["环面 -X 区", "环面 +X 区", "环面 -Y 区", "环面 +Y 区", "环面 -Z 区", "环面 +Z 区"][bin.min(5)]
        }
        Shape::Extrude2D { .. } => {
            ["拉伸面 -X", "拉伸面 +X", "拉伸面 -Y", "拉伸面 +Y", "拉伸面 -Z", "拉伸面 +Z"][bin.min(5)]
        }
        Shape::Revolve2D { .. } => {
            ["旋转面 -X", "旋转面 +X", "旋转面 -Y", "旋转面 +Y", "旋转面 -Z", "旋转面 +Z"][bin.min(5)]
        }
        Shape::Fillet { .. } => {
            ["倒角面 -X", "倒角面 +X", "倒角面 -Y", "倒角面 +Y", "倒角面 -Z", "倒角面 +Z"][bin.min(5)]
        }
        Shape::Mirror { .. } => {
            ["镜像面 -X", "镜像面 +X", "镜像面 -Y", "镜像面 +Y", "镜像面 -Z", "镜像面 +Z"][bin.min(5)]
        }
        Shape::Imported { .. } => {
            ["外表面 -X 区", "外表面 +X 区", "外表面 -Y 区", "外表面 +Y 区", "外表面 -Z 区", "外表面 +Z 区"][bin.min(5)]
        }
        Shape::Boolean { .. } => {
            ["布尔表面 -X 区", "布尔表面 +X 区", "布尔表面 -Y 区", "布尔表面 +Y 区", "布尔表面 -Z 区", "布尔表面 +Z 区"][bin.min(5)]
        }
    };
    format!("域{} · {}", domain + 1, local)
}

/// Evaluate a geometry expression with parameters.
fn eval_geom(expr_text: &str, params: &HashMap<String, f64>, what: &str) -> Result<f64, String> {
    if expr_text.trim().is_empty() {
        return Err(format!("{what} 的表达式为空"));
    }
    expr::eval(expr_text, params).map_err(|e| format!("{what} '{}': {e}", expr_text.trim()))
}

fn resolve_single_feature(
    feat: &GeometryFeature,
    idx: usize,
    offset: DVec3,
    params: &HashMap<String, f64>,
    material_count: usize,
) -> Result<ResolvedFeature, String> {
    let label = if feat.name.trim().is_empty() {
        format!("图元 {}", idx + 1)
    } else {
        feat.name.trim().to_owned()
    };
    let pos = [
        eval_geom(&feat.position[0], params, "位置 X").map_err(|e| format!("[{label}] {e}"))?,
        eval_geom(&feat.position[1], params, "位置 Y").map_err(|e| format!("[{label}] {e}"))?,
        eval_geom(&feat.position[2], params, "位置 Z").map_err(|e| format!("[{label}] {e}"))?,
    ];
    let center = DVec3::new(pos[0], pos[1], pos[2]) + offset;
    let (shape, bbox) = match &feat.kind {
        GeometryKind::Box { width, depth, height } => {
            let w = eval_geom(width, params, "长度 width").map_err(|e| format!("[{label}] {e}"))?;
            let d = eval_geom(depth, params, "宽度 depth").map_err(|e| format!("[{label}] {e}"))?;
            let h = eval_geom(height, params, "高度 height").map_err(|e| format!("[{label}] {e}"))?;
            if w <= 0.0 || d <= 0.0 || h <= 0.0 {
                return Err(format!("[{label}] 长方体尺寸必须为正数（当前 {w:.4} × {d:.4} × {h:.4}）"));
            }
            let half = DVec3::new(w * 0.5, d * 0.5, h * 0.5);
            (
                Shape::Box { half },
                Bounds::from_min_max(center - half, center + half),
            )
        }
        GeometryKind::Cylinder { radius, height } => {
            let r = eval_geom(radius, params, "半径 radius").map_err(|e| format!("[{label}] {e}"))?;
            let h = eval_geom(height, params, "高度 height").map_err(|e| format!("[{label}] {e}"))?;
            if r <= 0.0 || h <= 0.0 {
                return Err(format!("[{label}] 圆柱体半径和高度必须为正数"));
            }
            let half_height = h * 0.5;
            let ext = DVec3::new(r, r, half_height);
            (
                Shape::Cylinder { radius: r, half_height },
                Bounds::from_min_max(center - ext, center + ext),
            )
        }
        GeometryKind::Sphere { radius } => {
            let r = eval_geom(radius, params, "半径 radius").map_err(|e| format!("[{label}] {e}"))?;
            if r <= 0.0 {
                return Err(format!("[{label}] 球体半径必须为正数"));
            }
            let ext = DVec3::splat(r);
            (
                Shape::Sphere { radius: r },
                Bounds::from_min_max(center - ext, center + ext),
            )
        }
        GeometryKind::Cone { bottom_radius, top_radius, height } => {
            let rb = eval_geom(bottom_radius, params, "底半径 bottom_radius").map_err(|e| format!("[{label}] {e}"))?;
            let rt = eval_geom(top_radius, params, "顶半径 top_radius").map_err(|e| format!("[{label}] {e}"))?;
            let h = eval_geom(height, params, "高度 height").map_err(|e| format!("[{label}] {e}"))?;
            if rb < 0.0 || rt < 0.0 || (rb <= 0.0 && rt <= 0.0) || h <= 0.0 {
                return Err(format!("[{label}] 圆台/圆锥半径必须非负（至少一端为正）且高度为正"));
            }
            let r_max = rb.max(rt);
            let half_height = h * 0.5;
            let ext = DVec3::new(r_max, r_max, half_height);
            (
                Shape::Cone { bottom_radius: rb, top_radius: rt, half_height },
                Bounds::from_min_max(center - ext, center + ext),
            )
        }
        GeometryKind::Torus { major_radius, minor_radius } => {
            let r_maj = eval_geom(major_radius, params, "主半径 major_radius").map_err(|e| format!("[{label}] {e}"))?;
            let r_min = eval_geom(minor_radius, params, "管半径 minor_radius").map_err(|e| format!("[{label}] {e}"))?;
            if r_maj <= 0.0 || r_min <= 0.0 || r_min >= r_maj {
                return Err(format!("[{label}] 圆环要求 0 < 管半径 < 主半径（当前 {r_min:.4}, {r_maj:.4}）"));
            }
            let ext = DVec3::new(r_maj + r_min, r_maj + r_min, r_min);
            (
                Shape::Torus { major_radius: r_maj, minor_radius: r_min },
                Bounds::from_min_max(center - ext, center + ext),
            )
        }
        GeometryKind::Extrude2D { polygon, height, plane, fillet_radius } => {
            let h = eval_geom(height, params, "拉伸高度 height").map_err(|e| format!("[{label}] {e}"))?;
            if h <= 0.0 {
                return Err(format!("[{label}] 2D 拉伸高度必须为正数"));
            }
            let r_fillet = eval_optional_fillet_radius(fillet_radius, params, &label)?;
            let raw_verts = parse_polygon_2d(polygon, params, &label)?;
            let verts = apply_optional_polygon_fillet(&raw_verts, r_fillet, false, &label)?;
            let half_height = h * 0.5;
            let mut bbox = Bounds::empty();
            for &[u, v] in &verts {
                bbox.union_point(center + workplane_to_world(*plane, DVec3::new(u, v, -half_height)));
                bbox.union_point(center + workplane_to_world(*plane, DVec3::new(u, v, half_height)));
            }
            (
                Shape::Extrude2D {
                    vertices: verts,
                    raw_vertices: raw_verts,
                    fillet_radius_2d: r_fillet,
                    half_height,
                    plane: *plane,
                },
                bbox,
            )
        }
        GeometryKind::Revolve2D { polygon, angle_deg, plane, fillet_radius, segments } => {
            let deg = eval_geom(angle_deg, params, "旋转角度 angle_deg").map_err(|e| format!("[{label}] {e}"))?;
            if !deg.is_finite() || deg <= 0.0 || deg > 360.0 + 1e-9 {
                return Err(format!("[{label}] 2D 旋转角度必须在 (0°, 360°] 范围内"));
            }
            let angle_rad = deg.min(360.0).to_radians();
            let r_fillet = eval_optional_fillet_radius(fillet_radius, params, &label)?;
            let raw_verts = parse_polygon_2d(polygon, params, &label)?;
            let verts = apply_optional_polygon_fillet(&raw_verts, r_fillet, true, &label)?;
            let mut max_r = 0.0f64;
            for &[u, _] in &verts {
                if u < -1e-9 {
                    return Err(format!("[{label}] 2D 旋转截面的径向坐标 U 必须 >= 0（不可跨越旋转轴）"));
                }
                max_r = max_r.max(u.max(0.0));
            }
            if max_r <= 1e-9 {
                return Err(format!("[{label}] 2D 旋转截面径向坐标全为零，体积为零"));
            }
            let segs = (*segments).clamp(8, 128);
            // Exact analytical swept AABB using sweep endpoints and every interior cardinal angle
            // (independent of preview tessellation segment count).
            let mut extrema_angles = Vec::with_capacity(6);
            extrema_angles.push(0.0f64);
            for k in 1..=3 {
                let cand = (k as f64) * std::f64::consts::FRAC_PI_2;
                if cand < angle_rad - 1e-12 {
                    extrema_angles.push(cand);
                }
            }
            extrema_angles.push(angle_rad);
            let mut bbox = Bounds::empty();
            for phi in extrema_angles {
                let (sp, cp) = phi.sin_cos();
                for &[u, v] in &verts {
                    let r = u.max(0.0);
                    let pt = center + workplane_to_world(*plane, DVec3::new(r * cp, v, -r * sp));
                    bbox.union_point(pt);
                }
            }
            (Shape::Revolve2D { vertices: verts, angle_rad, plane: *plane, segments: segs }, bbox)
        }
        GeometryKind::Fillet { source, radius } => {
            let r = eval_geom(radius, params, "倒角半径 radius").map_err(|e| format!("[{label}] {e}"))?;
            if !r.is_finite() || r <= 0.0 {
                return Err(format!("[{label}] 3D 倒角半径必须为正数"));
            }
            let mut rsrc = resolve_single_feature(source, idx, DVec3::ZERO, params, material_count)?;
            validate_fillet_radius(&rsrc.shape, r, &label)?;
            pre_fillet_extrude_in_place(&mut rsrc.shape, r, &label)?;
            let bbox = Bounds::from_min_max(rsrc.bbox.min + center, rsrc.bbox.max + center);
            (Shape::Fillet { source: Box::new(rsrc), radius: r }, bbox)
        }
        GeometryKind::Mirror { source, axis, offset: plane_off } => {
            let off_val = eval_geom(plane_off, params, "镜像平面坐标").map_err(|e| format!("[{label}] {e}"))?;
            // Resolve source without parent offset, then compose parent translation AFTER reflection.
            let rsrc = resolve_single_feature(source, idx, DVec3::ZERO, params, material_count)?;
            let mut bbox = Bounds::empty();
            let corners = [
                DVec3::new(rsrc.bbox.min.x, rsrc.bbox.min.y, rsrc.bbox.min.z),
                DVec3::new(rsrc.bbox.max.x, rsrc.bbox.min.y, rsrc.bbox.min.z),
                DVec3::new(rsrc.bbox.min.x, rsrc.bbox.max.y, rsrc.bbox.min.z),
                DVec3::new(rsrc.bbox.max.x, rsrc.bbox.max.y, rsrc.bbox.min.z),
                DVec3::new(rsrc.bbox.min.x, rsrc.bbox.min.y, rsrc.bbox.max.z),
                DVec3::new(rsrc.bbox.max.x, rsrc.bbox.min.y, rsrc.bbox.max.z),
                DVec3::new(rsrc.bbox.min.x, rsrc.bbox.max.y, rsrc.bbox.max.z),
                DVec3::new(rsrc.bbox.max.x, rsrc.bbox.max.y, rsrc.bbox.max.z),
            ];
            for c in corners {
                bbox.union_point(mirror_point(c, *axis, off_val) + center);
            }
            (
                Shape::Mirror {
                    source: Box::new(rsrc),
                    axis: *axis,
                    offset: off_val,
                },
                bbox,
            )
        }
        GeometryKind::Imported { triangles, scale, .. } => {
            if triangles.is_empty() {
                return Err(format!("[{label}] 导入的网格不包含任何三角形"));
            }
            let s_val = if scale.trim().is_empty() {
                1.0
            } else {
                let v = expr::eval(scale, params)
                    .map_err(|e| format!("[{label}] 导入网格缩放因子 '{scale}': {e}"))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!("[{label}] 导入网格缩放因子必须为正有限数（当前 {v}）"));
                }
                v
            };
            let mut bbox = Bounds::empty();
            let mut world = Vec::with_capacity(triangles.len());
            for tri in triangles {
                let mut t = [[0.0f32; 3]; 3];
                for k in 0..3 {
                    if !tri[k][0].is_finite() || !tri[k][1].is_finite() || !tri[k][2].is_finite() {
                        return Err(format!("[{label}] 导入的网格包含非有限顶点坐标"));
                    }
                    let p = DVec3::new(
                        tri[k][0] as f64 * s_val,
                        tri[k][1] as f64 * s_val,
                        tri[k][2] as f64 * s_val,
                    ) + center;
                    let pf = [p.x as f32, p.y as f32, p.z as f32];
                    if !p.is_finite() || !pf[0].is_finite() || !pf[1].is_finite() || !pf[2].is_finite() {
                        return Err(format!("[{label}] 导入网格缩放/平移后的顶点坐标溢出为非有限值"));
                    }
                    t[k] = pf;
                    bbox.union_point(p);
                }
                world.push(t);
            }
            let ray_grid = ImportedRayGrid::build(&world, bbox).map(Arc::new);
            (Shape::Imported { triangles: world, ray_grid }, bbox)
        }
        GeometryKind::Boolean { op, a, b } => {
            let ra = resolve_single_feature(a, idx, center, params, material_count)?;
            let rb = resolve_single_feature(b, idx, center, params, material_count)?;
            let bbox = match op {
                BooleanOp::Union => {
                    let mut u = ra.bbox;
                    u.union(&rb.bbox);
                    u
                }
                BooleanOp::Difference => ra.bbox,
                BooleanOp::Intersection => {
                    let min = ra.bbox.min.max(rb.bbox.min);
                    let max = ra.bbox.max.min(rb.bbox.max);
                    if min.x >= max.x || min.y >= max.y || min.z >= max.z {
                        return Err(format!("[{label}] 交集为空：两个几何体包围盒不相交"));
                    }
                    Bounds::from_min_max(min, max)
                }
            };
            (
                Shape::Boolean {
                    op: *op,
                    a: Box::new(ra),
                    b: Box::new(rb),
                },
                bbox,
            )
        }
    };
    let material = if material_count == 0 {
        0
    } else {
        feat.material.min(material_count - 1)
    };
    let resolved = ResolvedFeature {
        index: idx,
        name: label,
        center,
        shape,
        material,
        color: DOMAIN_COLORS[idx % DOMAIN_COLORS.len()],
        bbox,
    };
    if let Shape::Boolean { op, a, b } = &resolved.shape {
        match op {
            BooleanOp::Intersection if shapes_provably_disjoint(a, b) => {
                return Err(format!("[{}] 交集为空：两个几何体实际形状无重叠体积", resolved.name));
            }
            BooleanOp::Difference if shape_provably_contains(b, a) => {
                return Err(format!("[{}] 差集为空：工具对象完全包含目标对象", resolved.name));
            }
            _ => {}
        }
    }
    Ok(resolved)
}

/// Conservative analytic containment check: returns `true` only when `outer` is
/// mathematically guaranteed to contain every point of `inner`.
fn shape_provably_contains(outer: &ResolvedFeature, inner: &ResolvedFeature) -> bool {
    const EPS: f64 = 1e-12;
    if inner.bbox.min.x < outer.bbox.min.x - EPS
        || inner.bbox.max.x > outer.bbox.max.x + EPS
        || inner.bbox.min.y < outer.bbox.min.y - EPS
        || inner.bbox.max.y > outer.bbox.max.y + EPS
        || inner.bbox.min.z < outer.bbox.min.z - EPS
        || inner.bbox.max.z > outer.bbox.max.z + EPS
    {
        return false;
    }
    match &outer.shape {
        Shape::Box { .. } => true,
        Shape::Sphere { radius } => match inner.shape {
            Shape::Sphere { radius: ri } => {
                (outer.center - inner.center).length() + ri <= *radius + EPS
            }
            Shape::Cylinder { radius: rc, half_height: hh } => {
                let dxy = ((inner.center.x - outer.center.x).powi(2)
                    + (inner.center.y - outer.center.y).powi(2))
                .sqrt();
                let dz = (inner.center.z - outer.center.z).abs();
                ((dxy + rc).powi(2) + (dz + hh).powi(2)).sqrt() <= *radius + EPS
            }
            _ => {
                let b = inner.bbox;
                let mut max_d2 = 0.0f64;
                for &x in &[b.min.x, b.max.x] {
                    for &y in &[b.min.y, b.max.y] {
                        for &z in &[b.min.z, b.max.z] {
                            let d2 = (DVec3::new(x, y, z) - outer.center).length_squared();
                            max_d2 = max_d2.max(d2);
                        }
                    }
                }
                max_d2 <= (*radius + EPS) * (*radius + EPS)
            }
        }
        Shape::Cylinder { radius, half_height } => {
            if inner.bbox.min.z < outer.center.z - half_height - EPS
                || inner.bbox.max.z > outer.center.z + half_height + EPS
            {
                return false;
            }
            match inner.shape {
                Shape::Cylinder { radius: ri, .. } | Shape::Sphere { radius: ri } => {
                    let dxy = DVec3::new(outer.center.x - inner.center.x, outer.center.y - inner.center.y, 0.0).length();
                    dxy + ri <= *radius + EPS
                }
                _ => {
                    let b = inner.bbox;
                    let mut max_d2 = 0.0f64;
                    for &x in &[b.min.x, b.max.x] {
                        for &y in &[b.min.y, b.max.y] {
                            let dx = x - outer.center.x;
                            let dy = y - outer.center.y;
                            max_d2 = max_d2.max(dx * dx + dy * dy);
                        }
                    }
                    max_d2 <= (*radius + EPS) * (*radius + EPS)
                }
            }
        }
        _ => false,
    }
}

/// Conservative analytic disjointness check: returns `true` only when `a` and `b`
/// are mathematically guaranteed to have zero intersection volume (never false-positives on thin regions).
pub fn shapes_provably_disjoint(a: &ResolvedFeature, b: &ResolvedFeature) -> bool {
    const EPS: f64 = 1e-12;
    if a.bbox.max.x <= b.bbox.min.x + EPS
        || b.bbox.max.x <= a.bbox.min.x + EPS
        || a.bbox.max.y <= b.bbox.min.y + EPS
        || b.bbox.max.y <= a.bbox.min.y + EPS
        || a.bbox.max.z <= b.bbox.min.z + EPS
        || b.bbox.max.z <= a.bbox.min.z + EPS
    {
        return true;
    }
    let cyl_box_disjoint = |cyl: &ResolvedFeature, r: f64, bx: &ResolvedFeature| -> bool {
        let cx = cyl.center.x.clamp(bx.bbox.min.x, bx.bbox.max.x);
        let cy = cyl.center.y.clamp(bx.bbox.min.y, bx.bbox.max.y);
        let dx = cyl.center.x - cx;
        let dy = cyl.center.y - cy;
        (dx * dx + dy * dy).sqrt() >= r - EPS
    };
    let cyl_sphere_disjoint = |cyl: &ResolvedFeature, rc: f64, hh: f64, sph: &ResolvedFeature, rs: f64| -> bool {
        let dxy = ((sph.center.x - cyl.center.x).powi(2) + (sph.center.y - cyl.center.y).powi(2)).sqrt();
        let dr = (dxy - rc).max(0.0);
        let dz = ((sph.center.z - cyl.center.z).abs() - hh).max(0.0);
        (dr * dr + dz * dz).sqrt() >= rs - EPS
    };
    match (&a.shape, &b.shape) {
        (Shape::Sphere { radius: r1 }, Shape::Sphere { radius: r2 }) => {
            (a.center - b.center).length() >= r1 + r2 - EPS
        }
        (Shape::Cylinder { radius: r1, .. }, Shape::Cylinder { radius: r2, .. }) => {
            let dxy = DVec3::new(a.center.x - b.center.x, a.center.y - b.center.y, 0.0).length();
            dxy >= r1 + r2 - EPS
        }
        (Shape::Box { .. }, Shape::Sphere { radius }) => {
            let closest = b.center.clamp(a.bbox.min, a.bbox.max);
            (b.center - closest).length() >= radius - EPS
        }
        (Shape::Sphere { radius }, Shape::Box { .. }) => {
            let closest = a.center.clamp(b.bbox.min, b.bbox.max);
            (a.center - closest).length() >= radius - EPS
        }
        (Shape::Cylinder { radius, .. }, Shape::Box { .. }) => cyl_box_disjoint(a, *radius, b),
        (Shape::Box { .. }, Shape::Cylinder { radius, .. }) => cyl_box_disjoint(b, *radius, a),
        (Shape::Cylinder { radius: rc, half_height }, Shape::Sphere { radius: rs }) => {
            cyl_sphere_disjoint(a, *rc, *half_height, b, *rs)
        }
        (Shape::Sphere { radius: rs }, Shape::Cylinder { radius: rc, half_height }) => {
            cyl_sphere_disjoint(b, *rc, *half_height, a, *rs)
        }
        _ => false,
    }
}

/// Resolve and validate a single candidate geometry feature before mutating a project.
pub fn validate_feature(
    feat: &GeometryFeature,
    params: &HashMap<String, f64>,
    material_count: usize,
) -> Result<ResolvedFeature, String> {
    resolve_single_feature(feat, 0, DVec3::ZERO, params, material_count)
}

/// Evaluate and validate all geometry features against the current parameters.
pub fn resolve_features(
    project: &Project,
    params: &HashMap<String, f64>,
) -> Result<Vec<ResolvedFeature>, String> {
    if project.geometry.is_empty() {
        return Err("几何为空，请先添加长方体、圆柱体、球体或导入网格".to_owned());
    }
    let mut out = Vec::with_capacity(project.geometry.len());
    for (idx, feat) in project.geometry.iter().enumerate() {
        out.push(resolve_single_feature(feat, idx, DVec3::ZERO, params, project.materials.len())?);
    }
    Ok(out)
}

/// Exact/CSG point-membership predicate for any resolved feature.
pub fn shape_contains_point(feat: &ResolvedFeature, p: DVec3) -> bool {
    const EPS: f64 = 1e-12;
    if p.x < feat.bbox.min.x - EPS
        || p.x > feat.bbox.max.x + EPS
        || p.y < feat.bbox.min.y - EPS
        || p.y > feat.bbox.max.y + EPS
        || p.z < feat.bbox.min.z - EPS
        || p.z > feat.bbox.max.z + EPS
    {
        return false;
    }
    match &feat.shape {
        Shape::Box { half } => {
            let d = (p - feat.center).abs();
            d.x <= half.x + EPS && d.y <= half.y + EPS && d.z <= half.z + EPS
        }
        Shape::Cylinder { radius, half_height } => {
            let d = p - feat.center;
            (d.x * d.x + d.y * d.y) <= (radius + EPS) * (radius + EPS) && d.z.abs() <= half_height + EPS
        }
        Shape::Sphere { radius } => (p - feat.center).length_squared() <= (radius + EPS) * (radius + EPS),
        Shape::Cone { bottom_radius, top_radius, half_height } => {
            let d = p - feat.center;
            if d.z.abs() > half_height + EPS {
                false
            } else {
                let t = ((d.z + half_height) / (2.0 * half_height).max(1e-12)).clamp(0.0, 1.0);
                let r_at_z = bottom_radius + t * (top_radius - bottom_radius);
                (d.x * d.x + d.y * d.y) <= (r_at_z + EPS) * (r_at_z + EPS)
            }
        }
        Shape::Torus { major_radius, minor_radius } => {
            let d = p - feat.center;
            let q = (d.x * d.x + d.y * d.y).sqrt() - major_radius;
            q * q + d.z * d.z <= (minor_radius + EPS) * (minor_radius + EPS)
        }
        Shape::Extrude2D { vertices, half_height, plane, .. } => {
            let local = workplane_to_local(*plane, p - feat.center);
            local.z.abs() <= half_height + EPS && point_in_polygon_2d(local.x, local.y, vertices)
        }
        Shape::Revolve2D { vertices, angle_rad, plane, .. } => {
            let local = workplane_to_local(*plane, p - feat.center);
            // Local coordinates: x = U, y = V (axis), z = W; rotation is (r cos phi, v, -r sin phi).
            let r = local.x.hypot(local.z);
            let v = local.y;
            if *angle_rad < std::f64::consts::TAU - 1e-6 && r > EPS {
                let phi = (-local.z).atan2(local.x).rem_euclid(std::f64::consts::TAU);
                if phi > *angle_rad + 1e-5 {
                    return false;
                }
            }
            point_in_polygon_2d(r, v, vertices)
        }
        Shape::Fillet { source, radius } => {
            fillet_contains_point(source, p - feat.center, *radius, EPS)
        }
        Shape::Mirror { source, axis, offset } => {
            shape_contains_point(source, mirror_point(p - feat.center, *axis, *offset))
        }
        Shape::Imported { triangles, ray_grid } => match ray_grid {
            Some(grid) => grid.contains(p, triangles),
            None => point_in_closed_mesh(p, triangles),
        },
        Shape::Boolean { op, a, b } => match op {
            BooleanOp::Union => shape_contains_point(a, p) || shape_contains_point(b, p),
            BooleanOp::Difference => shape_contains_point(a, p) && !shape_contains_point(b, p),
            BooleanOp::Intersection => shape_contains_point(a, p) && shape_contains_point(b, p),
        },
    }
}

pub fn features_bbox(features: &[ResolvedFeature]) -> Bounds {
    let mut b = Bounds::empty();
    for f in features {
        b.union(&f.bbox);
    }
    b
}

fn push_feature_signature(sig: &mut Vec<u64>, f: &ResolvedFeature) {
    let c = f.center;
    sig.push(c.x.to_bits());
    sig.push(c.y.to_bits());
    sig.push(c.z.to_bits());
    match &f.shape {
        Shape::Box { half } => {
            sig.push(1);
            sig.push(half.x.to_bits());
            sig.push(half.y.to_bits());
            sig.push(half.z.to_bits());
        }
        Shape::Cylinder { radius, half_height } => {
            sig.push(2);
            sig.push(radius.to_bits());
            sig.push(half_height.to_bits());
        }
        Shape::Sphere { radius } => {
            sig.push(3);
            sig.push(radius.to_bits());
        }
        Shape::Cone { bottom_radius, top_radius, half_height } => {
            sig.push(6);
            sig.push(bottom_radius.to_bits());
            sig.push(top_radius.to_bits());
            sig.push(half_height.to_bits());
        }
        Shape::Torus { major_radius, minor_radius } => {
            sig.push(7);
            sig.push(major_radius.to_bits());
            sig.push(minor_radius.to_bits());
        }
        Shape::Extrude2D { vertices, half_height, plane, .. } => {
            sig.push(8);
            sig.push(*plane as u64);
            sig.push(half_height.to_bits());
            sig.push(vertices.len() as u64);
            for v in vertices {
                sig.push(v[0].to_bits());
                sig.push(v[1].to_bits());
            }
        }
        Shape::Revolve2D { vertices, angle_rad, plane, segments } => {
            sig.push(10);
            sig.push(*plane as u64);
            sig.push(angle_rad.to_bits());
            sig.push(*segments as u64);
            sig.push(vertices.len() as u64);
            for v in vertices {
                sig.push(v[0].to_bits());
                sig.push(v[1].to_bits());
            }
        }
        Shape::Fillet { source, radius } => {
            sig.push(11);
            sig.push(radius.to_bits());
            push_feature_signature(sig, source);
        }
        Shape::Mirror { source, axis, offset } => {
            sig.push(9);
            sig.push(*axis as u64);
            sig.push(offset.to_bits());
            push_feature_signature(sig, source);
        }
        Shape::Imported { triangles, .. } => {
            sig.push(4);
            sig.push(triangles.len() as u64);
            for t in triangles {
                for p in t {
                    for v in p {
                        sig.push(v.to_bits() as u64);
                    }
                }
            }
        }
        Shape::Boolean { op, a, b } => {
            sig.push(5);
            sig.push(*op as u64);
            push_feature_signature(sig, a);
            push_feature_signature(sig, b);
        }
    }
}

/// A quick signature used to detect whether geometry changed after a parameter edit.
pub fn geometry_signature(features: &[ResolvedFeature]) -> Vec<u64> {
    let mut sig = Vec::new();
    for f in features {
        push_feature_signature(&mut sig, f);
    }
    sig
}

fn push_tri(
    tris: &mut Vec<SurfaceTri>,
    p: [[f32; 3]; 3],
    n: [[f32; 3]; 3],
    boundary_id: u32,
    domain: usize,
    color: [f32; 3],
) {
    tris.push(SurfaceTri {
        p,
        n,
        boundary_id,
        domain: domain as u32,
        color,
        scalar: [0.0; 3],
    });
}

/// Build a smooth preview scene for all resolved features (before meshing).
pub fn build_preview(features: &[ResolvedFeature]) -> PreviewScene {
    let mut tris = Vec::new();
    let mut wire = Vec::new();
    for feat in features {
        match &feat.shape {
            Shape::Box { half } => preview_box(feat, *half, &mut tris, &mut wire),
            Shape::Cylinder { radius, half_height } => {
                preview_cylinder(feat, *radius, *half_height, &mut tris, &mut wire)
            }
            Shape::Sphere { radius } => preview_sphere(feat, *radius, &mut tris, &mut wire),
            Shape::Cone { bottom_radius, top_radius, half_height } => {
                preview_cone(feat, *bottom_radius, *top_radius, *half_height, &mut tris, &mut wire)
            }
            Shape::Torus { major_radius, minor_radius } => {
                preview_torus(feat, *major_radius, *minor_radius, &mut tris, &mut wire)
            }
            Shape::Extrude2D { vertices, half_height, plane, .. } => {
                preview_extrude2d(feat, vertices, *half_height, *plane, &mut tris, &mut wire)
            }
            Shape::Revolve2D { vertices, angle_rad, plane, segments } => {
                preview_revolve2d(feat, vertices, *angle_rad, *plane, *segments, &mut tris, &mut wire)
            }
            Shape::Fillet { .. } => {
                preview_boolean(feat, &mut tris, &mut wire)
            }
            Shape::Mirror { source, axis, offset } => {
                preview_mirror(feat, source, *axis, *offset, &mut tris, &mut wire)
            }
            Shape::Imported { triangles, .. } => preview_imported(feat, triangles, &mut tris, &mut wire),
            Shape::Boolean { .. } => preview_boolean(feat, &mut tris, &mut wire),
        }
    }
    let bbox = features_bbox(features);
    let boundaries = boundaries_from_tris(features, &tris);
    PreviewScene { tris, wire, bbox, boundaries }
}

pub fn boundaries_from_tris(features: &[ResolvedFeature], tris: &[SurfaceTri]) -> Vec<BoundaryInfo> {
    let mut areas: HashMap<u32, f64> = HashMap::new();
    for t in tris {
        if t.boundary_id == 0 {
            continue;
        }
        let a = tri_area_f32(t.p);
        *areas.entry(t.boundary_id).or_insert(0.0) += a;
    }
    let mut out = Vec::new();
    for (d, feat) in features.iter().enumerate() {
        for bin in 0..6 {
            let id = boundary_id(d, bin);
            out.push(BoundaryInfo {
                id,
                domain: d,
                bin,
                name: boundary_name(&feat.shape, d, bin),
                area: *areas.get(&id).unwrap_or(&0.0),
                native_tag: None,
                native_name: None,
            });
        }
    }
    out
}

pub fn tri_area_f32(p: [[f32; 3]; 3]) -> f64 {
    let a = DVec3::new(p[0][0] as f64, p[0][1] as f64, p[0][2] as f64);
    let b = DVec3::new(p[1][0] as f64, p[1][1] as f64, p[1][2] as f64);
    let c = DVec3::new(p[2][0] as f64, p[2][1] as f64, p[2][2] as f64);
    ((b - a).cross(c - a)).length() * 0.5
}

fn preview_box(
    feat: &ResolvedFeature,
    half: DVec3,
    tris: &mut Vec<SurfaceTri>,
    wire: &mut Vec<([f32; 3], [f32; 3])>,
) {
    let c = feat.center;
    let mut corners = [[0.0f32; 3]; 8];
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let p = c
                    + DVec3::new(
                        if ix == 1 { half.x } else { -half.x },
                        if iy == 1 { half.y } else { -half.y },
                        if iz == 1 { half.z } else { -half.z },
                    );
                corners[ix | (iy << 1) | (iz << 2)] = [p.x as f32, p.y as f32, p.z as f32];
            }
        }
    }
    let faces: [(usize, [f32; 3], [usize; 4]); 6] = [
        (0, [-1.0, 0.0, 0.0], [0, 4, 6, 2]),
        (1, [1.0, 0.0, 0.0], [1, 3, 7, 5]),
        (2, [0.0, -1.0, 0.0], [0, 1, 5, 4]),
        (3, [0.0, 1.0, 0.0], [2, 6, 7, 3]),
        (4, [0.0, 0.0, -1.0], [0, 2, 3, 1]),
        (5, [0.0, 0.0, 1.0], [4, 5, 7, 6]),
    ];
    for (bin, normal, q) in faces {
        let id = boundary_id(feat.index, bin);
        let n = [normal; 3];
        push_tri(tris, [corners[q[0]], corners[q[1]], corners[q[2]]], n, id, feat.index, feat.color);
        push_tri(tris, [corners[q[0]], corners[q[2]], corners[q[3]]], n, id, feat.index, feat.color);
    }
    for a in 0..8u32 {
        for bit in 0..3u32 {
            let b = a | (1 << bit);
            if b != a {
                wire.push((corners[a as usize], corners[b as usize]));
            }
        }
    }
}

fn preview_cylinder(
    feat: &ResolvedFeature,
    radius: f64,
    half_height: f64,
    tris: &mut Vec<SurfaceTri>,
    wire: &mut Vec<([f32; 3], [f32; 3])>,
) {
    let n = 48usize;
    let c = feat.center;
    let mut top = Vec::with_capacity(n + 1);
    let mut bot = Vec::with_capacity(n + 1);
    let mut nrm = Vec::with_capacity(n + 1);
    for j in 0..=n {
        let a = std::f64::consts::TAU * j as f64 / n as f64;
        let (s, co) = a.sin_cos();
        let pb = c + DVec3::new(radius * co, radius * s, -half_height);
        let pt = c + DVec3::new(radius * co, radius * s, half_height);
        bot.push([pb.x as f32, pb.y as f32, pb.z as f32]);
        top.push([pt.x as f32, pt.y as f32, pt.z as f32]);
        nrm.push([co as f32, s as f32, 0.0]);
    }
    for j in 0..n {
        let mid = std::f64::consts::TAU * (j as f64 + 0.5) / n as f64;
        let bin = classify_normal(DVec3::new(mid.cos(), mid.sin(), 0.0));
        let id = boundary_id(feat.index, bin);
        let nn = [nrm[j], nrm[j + 1], nrm[j + 1]];
        push_tri(tris, [bot[j], bot[j + 1], top[j + 1]], nn, id, feat.index, feat.color);
        let nn2 = [nrm[j], nrm[j + 1], nrm[j]];
        push_tri(tris, [bot[j], top[j + 1], top[j]], nn2, id, feat.index, feat.color);
    }
    let ct = c + DVec3::new(0.0, 0.0, half_height);
    let cb = c + DVec3::new(0.0, 0.0, -half_height);
    let ct = [ct.x as f32, ct.y as f32, ct.z as f32];
    let cb = [cb.x as f32, cb.y as f32, cb.z as f32];
    let top_id = boundary_id(feat.index, 5);
    let bot_id = boundary_id(feat.index, 4);
    for j in 0..n {
        push_tri(tris, [ct, top[j], top[j + 1]], [[0.0, 0.0, 1.0]; 3], top_id, feat.index, feat.color);
        push_tri(tris, [cb, bot[j + 1], bot[j]], [[0.0, 0.0, -1.0]; 3], bot_id, feat.index, feat.color);
    }
    // Wireframe: top/bottom rings and 8 vertical guide lines.
    for j in 0..n {
        wire.push((top[j], top[j + 1]));
        wire.push((bot[j], bot[j + 1]));
    }
    for k in 0..8 {
        let j = k * (n / 8);
        wire.push((bot[j], top[j]));
    }
}

fn preview_sphere(
    feat: &ResolvedFeature,
    radius: f64,
    tris: &mut Vec<SurfaceTri>,
    wire: &mut Vec<([f32; 3], [f32; 3])>,
) {
    let lat = 20usize;
    let lon = 40usize;
    let c = feat.center;
    let point = |i: usize, j: usize| -> ([f32; 3], [f32; 3]) {
        let theta = -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * i as f64 / lat as f64;
        let phi = std::f64::consts::TAU * j as f64 / lon as f64;
        let d = DVec3::new(theta.cos() * phi.cos(), theta.cos() * phi.sin(), theta.sin());
        let p = c + d * radius;
        ([p.x as f32, p.y as f32, p.z as f32], [d.x as f32, d.y as f32, d.z as f32])
    };
    let mut grid = vec![vec![([0.0f32; 3], [0.0f32; 3]); lon + 1]; lat + 1];
    for i in 0..=lat {
        for j in 0..=lon {
            grid[i][j] = point(i, j);
        }
    }
    for i in 0..lat {
        for j in 0..lon {
            let a = grid[i][j];
            let b = grid[i][j + 1];
            let cc = grid[i + 1][j + 1];
            let d = grid[i + 1][j];
            let mut emit = |v0: ([f32; 3], [f32; 3]), v1: ([f32; 3], [f32; 3]), v2: ([f32; 3], [f32; 3])| {
                let nsum = DVec3::new(
                    v0.1[0] as f64 + v1.1[0] as f64 + v2.1[0] as f64,
                    v0.1[1] as f64 + v1.1[1] as f64 + v2.1[1] as f64,
                    v0.1[2] as f64 + v1.1[2] as f64 + v2.1[2] as f64,
                );
                if nsum.length_squared() < 1e-12 {
                    return;
                }
                let bin = classify_normal(nsum.normalize());
                let id = boundary_id(feat.index, bin);
                push_tri(tris, [v0.0, v1.0, v2.0], [v0.1, v1.1, v2.1], id, feat.index, feat.color);
            };
            emit(a, b, cc);
            emit(a, cc, d);
        }
    }
    // Wireframe: latitude rings (every 4) and longitude meridians (every 5).
    for i in (4..lat).step_by(4) {
        for j in 0..lon {
            wire.push((grid[i][j].0, grid[i][j + 1].0));
        }
    }
    for j in (0..lon).step_by(5) {
        for i in 0..lat {
            wire.push((grid[i][j].0, grid[i + 1][j].0));
        }
    }
}

fn preview_imported(
    feat: &ResolvedFeature,
    triangles: &[[[f32; 3]; 3]],
    tris: &mut Vec<SurfaceTri>,
    wire: &mut Vec<([f32; 3], [f32; 3])>,
) {
    let mut edges: HashSet<(u32, u32, u32, u32, u32, u32)> = HashSet::new();
    for t in triangles {
        let a = DVec3::from_array(t[0].map(|v| v as f64));
        let b = DVec3::from_array(t[1].map(|v| v as f64));
        let c = DVec3::from_array(t[2].map(|v| v as f64));
        let cross = (b - a).cross(c - a);
        if cross.length_squared() < 1e-24 {
            continue;
        }
        let n = cross.normalize();
        let bin = classify_normal(n);
        let id = boundary_id(feat.index, bin);
        let nf = [n.x as f32, n.y as f32, n.z as f32];
        push_tri(tris, *t, [nf; 3], id, feat.index, feat.color);
        if wire.len() < 24000 {
            for (p, q) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let key = quantize_edge(p, q);
                if edges.insert(key) {
                    wire.push((p, q));
                }
            }
        }
    }
}

fn quantize_edge(p: [f32; 3], q: [f32; 3]) -> (u32, u32, u32, u32, u32, u32) {
    let key = |v: [f32; 3]| -> (u32, u32, u32) {
        (
            (v[0] * 1e4).round() as i32 as u32,
            (v[1] * 1e4).round() as i32 as u32,
            (v[2] * 1e4).round() as i32 as u32,
        )
    };
    let (a, b) = (key(p), key(q));
    if a <= b { (a.0, a.1, a.2, b.0, b.1, b.2) } else { (b.0, b.1, b.2, a.0, a.1, a.2) }
}

// ---------------------------------------------------------------------------
// STL / OBJ import
// ---------------------------------------------------------------------------

/// Load an STL (ASCII or binary) or OBJ file and return (source label, triangles).
pub fn import_mesh_file(path: &Path) -> Result<(String, Vec<[[f32; 3]; 3]>), String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("无法读取文件: {e}"))?;
    if meta.len() > 80 * 1024 * 1024 {
        return Err("文件过大（超过 80 MB），请先在外部简化网格".to_owned());
    }
    let bytes = std::fs::read(path).map_err(|e| format!("无法读取文件: {e}"))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let tris = match ext.as_str() {
        "stl" => parse_stl(&bytes)?,
        "obj" => parse_obj(&bytes)?,
        _ => {
            // Try STL first, then OBJ.
            parse_stl(&bytes).or_else(|_| parse_obj(&bytes))?
        }
    };
    if tris.is_empty() {
        return Err("文件中没有可用的三角形面片".to_owned());
    }
    if tris.len() > 300_000 {
        return Err(format!("三角形数量过多（{}），请简化到 30 万以内", tris.len()));
    }
    let source = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mesh")
        .to_owned();
    Ok((source, tris))
}

fn parse_stl(bytes: &[u8]) -> Result<Vec<[[f32; 3]; 3]>, String> {
    if bytes.len() >= 84 {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if count > 0 && bytes.len() == 84 + count * 50 {
            let mut tris = Vec::with_capacity(count);
            for i in 0..count {
                let off = 84 + i * 50 + 12;
                let mut vals = [0.0f32; 9];
                for (k, v) in vals.iter_mut().enumerate() {
                    let p = off + k * 4;
                    *v = f32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]);
                }
                if vals.iter().all(|v| v.is_finite()) {
                    tris.push([[vals[0], vals[1], vals[2]], [vals[3], vals[4], vals[5]], [vals[6], vals[7], vals[8]]]);
                }
            }
            return Ok(tris);
        }
    }
    let text = std::str::from_utf8(bytes).map_err(|_| "STL 文件既不是有效的二进制格式，也不是 ASCII 文本".to_owned())?;
    let mut tris = Vec::new();
    let mut current: Vec<[f32; 3]> = Vec::with_capacity(3);
    let mut tokens = text.split_whitespace();
    while let Some(tok) = tokens.next() {
        if tok.eq_ignore_ascii_case("vertex") {
            let x = tokens.next().and_then(|s| s.parse::<f32>().ok()).ok_or("ASCII STL: vertex 缺少 X 坐标")?;
            let y = tokens.next().and_then(|s| s.parse::<f32>().ok()).ok_or("ASCII STL: vertex 缺少 Y 坐标")?;
            let z = tokens.next().and_then(|s| s.parse::<f32>().ok()).ok_or("ASCII STL: vertex 缺少 Z 坐标")?;
            if x.is_finite() && y.is_finite() && z.is_finite() {
                current.push([x, y, z]);
                if current.len() == 3 {
                    tris.push([current[0], current[1], current[2]]);
                    current.clear();
                }
            }
        }
    }
    Ok(tris)
}

fn parse_obj(bytes: &[u8]) -> Result<Vec<[[f32; 3]; 3]>, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "OBJ 文件不是有效的 UTF-8 文本".to_owned())?;
    let mut verts: Vec<[f32; 3]> = Vec::new();
    let mut tris: Vec<[[f32; 3]; 3]> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("v ") {
            let nums: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok())
                .collect();
            if nums.len() >= 3 && nums[0].is_finite() && nums[1].is_finite() && nums[2].is_finite() {
                verts.push([nums[0], nums[1], nums[2]]);
            }
        } else if let Some(rest) = line.strip_prefix("f ") {
            let mut idx: Vec<usize> = Vec::new();
            for tok in rest.split_whitespace() {
                let first = tok.split('/').next().unwrap_or("");
                if let Ok(i) = first.parse::<i32>() {
                    let resolved = if i > 0 {
                        (i - 1) as usize
                    } else if i < 0 {
                        (verts.len() as i32 + i) as usize
                    } else {
                        continue;
                    };
                    if resolved < verts.len() {
                        idx.push(resolved);
                    }
                }
            }
            for k in 1..idx.len().saturating_sub(1) {
                tris.push([verts[idx[0]], verts[idx[k]], verts[idx[k + 1]]]);
            }
        }
    }
    Ok(tris)
}

/// Point inside a closed triangle mesh using +X ray parity.
fn preview_boolean(
    feat: &ResolvedFeature,
    tris: &mut Vec<SurfaceTri>,
    wire: &mut Vec<([f32; 3], [f32; 3])>,
) {
    let bbox = feat.bbox;
    let ext = bbox.extents();
    let max_ext = ext.max_element();
    if !max_ext.is_finite() || max_ext <= 1e-12 {
        return;
    }
    let h = max_ext / 18.0;
    let mut nx = ((ext.x / h).ceil() as usize).clamp(4, 24);
    let mut ny = ((ext.y / h).ceil() as usize).clamp(4, 24);
    let mut nz = ((ext.z / h).ceil() as usize).clamp(4, 24);
    while nx * ny * nz > 4096 {
        if nx >= ny && nx >= nz && nx > 4 {
            nx -= 1;
        } else if ny >= nz && ny > 4 {
            ny -= 1;
        } else if nz > 4 {
            nz -= 1;
        } else {
            break;
        }
    }
    let cell = DVec3::new(ext.x / nx as f64, ext.y / ny as f64, ext.z / nz as f64);
    let mut active = vec![false; nx * ny * nz];
    let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let c = bbox.min
                    + DVec3::new((i as f64 + 0.5) * cell.x, (j as f64 + 0.5) * cell.y, (k as f64 + 0.5) * cell.z);
                if shape_contains_point(feat, c) {
                    active[idx(i, j, k)] = true;
                }
            }
        }
    }
    let pt = |i: usize, j: usize, k: usize| -> [f32; 3] {
        let p = bbox.min + DVec3::new(cell.x * i as f64, cell.y * j as f64, cell.z * k as f64);
        [p.x as f32, p.y as f32, p.z as f32]
    };
    let dirs: [(i32, i32, i32); 6] = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)];
    let mut edge_bins: HashMap<((usize, usize, usize), (usize, usize, usize)), u8> = HashMap::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                if !active[idx(i, j, k)] {
                    continue;
                }
                for (bin, (di, dj, dk)) in dirs.iter().enumerate() {
                    let ni = i as i32 + di;
                    let nj = j as i32 + dj;
                    let nk = k as i32 + dk;
                    if ni >= 0
                        && nj >= 0
                        && nk >= 0
                        && (ni as usize) < nx
                        && (nj as usize) < ny
                        && (nk as usize) < nz
                        && active[idx(ni as usize, nj as usize, nk as usize)]
                    {
                        continue;
                    }
                    let (q0, q1, q2, q3) = match bin {
                        0 => (pt(i, j, k), pt(i, j + 1, k), pt(i, j + 1, k + 1), pt(i, j, k + 1)),
                        1 => (pt(i + 1, j, k), pt(i + 1, j, k + 1), pt(i + 1, j + 1, k + 1), pt(i + 1, j + 1, k)),
                        2 => (pt(i, j, k), pt(i, j, k + 1), pt(i + 1, j, k + 1), pt(i + 1, j, k)),
                        3 => (pt(i, j + 1, k), pt(i + 1, j + 1, k), pt(i + 1, j + 1, k + 1), pt(i, j + 1, k + 1)),
                        4 => (pt(i, j, k), pt(i + 1, j, k), pt(i + 1, j + 1, k), pt(i, j + 1, k)),
                        _ => (pt(i, j, k + 1), pt(i, j + 1, k + 1), pt(i + 1, j + 1, k + 1), pt(i + 1, j, k + 1)),
                    };
                    let n = bin_normal(bin);
                    let nf = [n.x as f32, n.y as f32, n.z as f32];
                    let fc = DVec3::new(
                        (q0[0] + q1[0] + q2[0] + q3[0]) as f64 * 0.25,
                        (q0[1] + q1[1] + q2[1] + q3[1]) as f64 * 0.25,
                        (q0[2] + q1[2] + q2[2] + q3[2]) as f64 * 0.25,
                    );
                    let cbin = classify_shape_boundary_bin(feat, fc, n);
                    let bid = boundary_id(feat.index, cbin);
                    push_tri(tris, [q0, q1, q2], [nf; 3], bid, feat.index, feat.color);
                    push_tri(tris, [q0, q2, q3], [nf; 3], bid, feat.index, feat.color);
                    // Record quad edges with face bin so we emit only crease/silhouette edges.
                    let corners = match bin {
                        0 => [(i, j, k), (i, j + 1, k), (i, j + 1, k + 1), (i, j, k + 1)],
                        1 => [(i + 1, j, k), (i + 1, j, k + 1), (i + 1, j + 1, k + 1), (i + 1, j + 1, k)],
                        2 => [(i, j, k), (i, j, k + 1), (i + 1, j, k + 1), (i + 1, j, k)],
                        3 => [(i, j + 1, k), (i + 1, j + 1, k), (i + 1, j + 1, k + 1), (i, j + 1, k + 1)],
                        4 => [(i, j, k), (i + 1, j, k), (i + 1, j + 1, k), (i, j + 1, k)],
                        _ => [(i, j, k + 1), (i, j + 1, k + 1), (i + 1, j + 1, k + 1), (i + 1, j, k + 1)],
                    };
                    for e in 0..4 {
                        let a = corners[e];
                        let b = corners[(e + 1) % 4];
                        let key = if a < b { (a, b) } else { (b, a) };
                        let entry = edge_bins.entry(key).or_insert(0u8);
                        *entry |= 1u8 << bin;
                    }
                }
            }
        }
    }
    for ((a, b), mask) in edge_bins {
        // Keep edges where at least two different face orientations meet (true crease/outline).
        if mask.count_ones() >= 2 {
            wire.push((pt(a.0, a.1, a.2), pt(b.0, b.1, b.2)));
        }
    }
}

/// 2D YZ-plane spatial grid accelerating `+X` ray-parity point-in-mesh queries for large imported meshes.
#[derive(Clone, Debug)]
pub struct ImportedRayGrid {
    res: usize,
    min_y: f64,
    min_z: f64,
    max_y: f64,
    max_z: f64,
    inv_dy: f64,
    inv_dz: f64,
    cells: Vec<Vec<u32>>,
}

impl ImportedRayGrid {
    fn build(triangles: &[[[f32; 3]; 3]], bbox: Bounds) -> Option<Self> {
        if triangles.len() < 64 {
            return None;
        }
        let ext_y = bbox.max.y - bbox.min.y;
        let ext_z = bbox.max.z - bbox.min.z;
        if !ext_y.is_finite() || !ext_z.is_finite() || ext_y <= 1e-12 || ext_z <= 1e-12 {
            return None;
        }
        let res = 64usize;
        let pad_y = (ext_y * 1e-4).max(1e-5);
        let pad_z = (ext_z * 1e-4).max(1e-5);
        let min_y = bbox.min.y - pad_y;
        let max_y = bbox.max.y + pad_y;
        let min_z = bbox.min.z - pad_z;
        let max_z = bbox.max.z + pad_z;
        let inv_dy = res as f64 / (max_y - min_y);
        let inv_dz = res as f64 / (max_z - min_z);
        let mut cells = vec![Vec::new(); res * res];
        for (ti, t) in triangles.iter().enumerate() {
            let y0 = (t[0][1].min(t[1][1]).min(t[2][1]) as f64) - 1e-6;
            let y1 = (t[0][1].max(t[1][1]).max(t[2][1]) as f64) + 1e-6;
            let z0 = (t[0][2].min(t[1][2]).min(t[2][2]) as f64) - 1e-6;
            let z1 = (t[0][2].max(t[1][2]).max(t[2][2]) as f64) + 1e-6;
            let iy0 = (((y0 - min_y) * inv_dy).floor() as isize).clamp(0, (res - 1) as isize) as usize;
            let iy1 = (((y1 - min_y) * inv_dy).floor() as isize).clamp(0, (res - 1) as isize) as usize;
            let iz0 = (((z0 - min_z) * inv_dz).floor() as isize).clamp(0, (res - 1) as isize) as usize;
            let iz1 = (((z1 - min_z) * inv_dz).floor() as isize).clamp(0, (res - 1) as isize) as usize;
            for iz in iz0..=iz1 {
                let row = iz * res;
                for iy in iy0..=iy1 {
                    cells[row + iy].push(ti as u32);
                }
            }
        }
        Some(Self {
            res,
            min_y,
            min_z,
            max_y,
            max_z,
            inv_dy,
            inv_dz,
            cells,
        })
    }

    pub fn contains(&self, p: DVec3, triangles: &[[[f32; 3]; 3]]) -> bool {
        let origin = DVec3::new(p.x, p.y + 1.234_567e-7, p.z + 2.345_678e-7);
        if origin.y < self.min_y || origin.y > self.max_y || origin.z < self.min_z || origin.z > self.max_z {
            return false;
        }
        let iy = (((origin.y - self.min_y) * self.inv_dy).floor() as isize)
            .clamp(0, (self.res - 1) as isize) as usize;
        let iz = (((origin.z - self.min_z) * self.inv_dz).floor() as isize)
            .clamp(0, (self.res - 1) as isize) as usize;
        let mut crossings = 0usize;
        for &ti in &self.cells[iz * self.res + iy] {
            if ray_x_hits_triangle(origin, &triangles[ti as usize]) {
                crossings += 1;
            }
        }
        crossings % 2 == 1
    }
}

#[inline]
fn ray_x_hits_triangle(origin: DVec3, t: &[[f32; 3]; 3]) -> bool {
    let ax = t[0][0] as f64;
    let bx = t[1][0] as f64;
    let cx = t[2][0] as f64;
    if ax.max(bx).max(cx) < origin.x - 1e-9 {
        return false;
    }
    let ay = t[0][1] as f64;
    let by = t[1][1] as f64;
    let cy = t[2][1] as f64;
    if ay.max(by).max(cy) < origin.y - 1e-9 || ay.min(by).min(cy) > origin.y + 1e-9 {
        return false;
    }
    let az = t[0][2] as f64;
    let bz = t[1][2] as f64;
    let cz = t[2][2] as f64;
    if az.max(bz).max(cz) < origin.z - 1e-9 || az.min(bz).min(cz) > origin.z + 1e-9 {
        return false;
    }
    let a = DVec3::new(ax, ay, az);
    let b = DVec3::new(bx, by, bz);
    let c = DVec3::new(cx, cy, cz);
    let dir = DVec3::X;
    let e1 = b - a;
    let e2 = c - a;
    let h = dir.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-14 {
        return false;
    }
    let inv = 1.0 / det;
    let s = origin - a;
    let u = inv * s.dot(h);
    if !(-1e-9..=1.0 + 1e-9).contains(&u) {
        return false;
    }
    let q = s.cross(e1);
    let v = inv * dir.dot(q);
    if v < -1e-9 || u + v > 1.0 + 1e-9 {
        return false;
    }
    let tt = inv * e2.dot(q);
    tt > 1e-9
}

pub fn point_in_closed_mesh(p: DVec3, triangles: &[[[f32; 3]; 3]]) -> bool {
    let mut crossings = 0usize;
    // Tiny offsets avoid exact edge/vertex hits for axis-aligned meshes.
    let origin = DVec3::new(p.x, p.y + 1.234_567e-7, p.z + 2.345_678e-7);
    for t in triangles {
        if ray_x_hits_triangle(origin, t) {
            crossings += 1;
        }
    }
    crossings % 2 == 1
}


pub fn mirror_point(p: DVec3, axis: MirrorAxis, offset: f64) -> DVec3 {
    match axis {
        MirrorAxis::X => DVec3::new(2.0 * offset - p.x, p.y, p.z),
        MirrorAxis::Y => DVec3::new(p.x, 2.0 * offset - p.y, p.z),
        MirrorAxis::Z => DVec3::new(p.x, p.y, 2.0 * offset - p.z),
    }
}

/// Two-point geometric distance measurement helper: returns (distance, delta_vec).
pub fn measure_two_points(a: DVec3, b: DVec3) -> (f64, DVec3) {
    let delta = b - a;
    (delta.length(), delta)
}

fn point_in_polygon_2d(px: f64, py: f64, verts: &[[f64; 2]]) -> bool {
    let n = verts.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (verts[i][0], verts[i][1]);
        let (xj, yj) = (verts[j][0], verts[j][1]);
        // Boundary tolerance check
        let dx = xj - xi;
        let dy = yj - yi;
        let len_sq = dx * dx + dy * dy;
        if len_sq > 1e-24 {
            let t = (((px - xi) * dx + (py - yi) * dy) / len_sq).clamp(0.0, 1.0);
            let ex = xi + t * dx - px;
            let ey = yi + t * dy - py;
            if ex * ex + ey * ey <= 1e-18 {
                return true;
            }
        }
        let intersect = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / (yj - yi) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn preview_cone(
    feat: &ResolvedFeature,
    rb: f64,
    rt: f64,
    hh: f64,
    tris: &mut Vec<SurfaceTri>,
    wire: &mut Vec<([f32; 3], [f32; 3])>,
) {
    let segs = 36usize;
    let c = feat.center;
    let z0 = (c.z - hh) as f32;
    let z1 = (c.z + hh) as f32;
    let slope_z = (rb - rt) / (2.0 * hh).max(1e-9);
    let mut bot_ring = Vec::with_capacity(segs);
    let mut top_ring = Vec::with_capacity(segs);
    for i in 0..segs {
        let a = (i as f64 / segs as f64) * std::f64::consts::TAU;
        let (ca, sa) = (a.cos(), a.sin());
        bot_ring.push([(c.x + rb * ca) as f32, (c.y + rb * sa) as f32, z0]);
        top_ring.push([(c.x + rt * ca) as f32, (c.y + rt * sa) as f32, z1]);
    }
    let bot_c = [c.x as f32, c.y as f32, z0];
    let top_c = [c.x as f32, c.y as f32, z1];
    let bid_bot = boundary_id(feat.index, 4);
    let bid_top = boundary_id(feat.index, 5);
    for i in 0..segs {
        let j = (i + 1) % segs;
        let a_mid = ((i as f64 + 0.5) / segs as f64) * std::f64::consts::TAU;
        let n_side = DVec3::new(a_mid.cos(), a_mid.sin(), slope_z).normalize();
        let nf = [n_side.x as f32, n_side.y as f32, n_side.z as f32];
        let bid_side = boundary_id(feat.index, normal_to_bin(DVec3::new(a_mid.cos(), a_mid.sin(), 0.0)));
        if rb > 1e-9 {
            push_tri(tris, [bot_ring[i], bot_ring[j], top_ring[j]], [nf; 3], bid_side, feat.index, feat.color);
            push_tri(tris, [bot_c, bot_ring[j], bot_ring[i]], [[0.0, 0.0, -1.0]; 3], bid_bot, feat.index, feat.color);
            wire.push((bot_ring[i], bot_ring[j]));
        }
        if rt > 1e-9 {
            push_tri(tris, [bot_ring[i], top_ring[j], top_ring[i]], [nf; 3], bid_side, feat.index, feat.color);
            push_tri(tris, [top_c, top_ring[i], top_ring[j]], [[0.0, 0.0, 1.0]; 3], bid_top, feat.index, feat.color);
            wire.push((top_ring[i], top_ring[j]));
        }
    }
}

fn preview_torus(
    feat: &ResolvedFeature,
    r_maj: f64,
    r_min: f64,
    tris: &mut Vec<SurfaceTri>,
    wire: &mut Vec<([f32; 3], [f32; 3])>,
) {
    let seg_u = 32usize;
    let seg_v = 18usize;
    let c = feat.center;
    let pt = |u: f64, v: f64| -> ([f32; 3], DVec3) {
        let (cu, su) = (u.cos(), u.sin());
        let (cv, sv) = (v.cos(), v.sin());
        let r = r_maj + r_min * cv;
        let p = [
            (c.x + r * cu) as f32,
            (c.y + r * su) as f32,
            (c.z + r_min * sv) as f32,
        ];
        let n = DVec3::new(cv * cu, cv * su, sv).normalize();
        (p, n)
    };
    for iu in 0..seg_u {
        let u0 = (iu as f64 / seg_u as f64) * std::f64::consts::TAU;
        let u1 = ((iu + 1) as f64 / seg_u as f64) * std::f64::consts::TAU;
        for iv in 0..seg_v {
            let v0 = (iv as f64 / seg_v as f64) * std::f64::consts::TAU;
            let v1 = ((iv + 1) as f64 / seg_v as f64) * std::f64::consts::TAU;
            let (p00, n00) = pt(u0, v0);
            let (p10, n10) = pt(u1, v0);
            let (p11, n11) = pt(u1, v1);
            let (p01, n01) = pt(u0, v1);
            let nm = (n00 + n10 + n11 + n01).normalize_or_zero();
            let bid = boundary_id(feat.index, normal_to_bin(nm));
            let nf = |n: DVec3| [n.x as f32, n.y as f32, n.z as f32];
            push_tri(tris, [p00, p10, p11], [nf(n00), nf(n10), nf(n11)], bid, feat.index, feat.color);
            push_tri(tris, [p00, p11, p01], [nf(n00), nf(n11), nf(n01)], bid, feat.index, feat.color);
            if iv == 0 {
                wire.push((p00, p10));
            }
        }
    }
}

fn segments_intersect_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2], eps2: f64) -> bool {
    let orient = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| -> f64 {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    let on_seg = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| -> bool {
        let tol = eps2.sqrt();
        r[0] >= p[0].min(q[0]) - tol
            && r[0] <= p[0].max(q[0]) + tol
            && r[1] >= p[1].min(q[1]) - tol
            && r[1] <= p[1].max(q[1]) + tol
    };
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    if ((o1 > eps2 && o2 < -eps2) || (o1 < -eps2 && o2 > eps2))
        && ((o3 > eps2 && o4 < -eps2) || (o3 < -eps2 && o4 > eps2))
    {
        return true;
    }
    if o1.abs() <= eps2 && on_seg(a, b, c) {
        return true;
    }
    if o2.abs() <= eps2 && on_seg(a, b, d) {
        return true;
    }
    if o3.abs() <= eps2 && on_seg(c, d, a) {
        return true;
    }
    if o4.abs() <= eps2 && on_seg(c, d, b) {
        return true;
    }
    false
}

fn polygon_has_self_intersection(verts: &[[f64; 2]]) -> bool {
    let n = verts.len();
    if n < 4 {
        return false;
    }
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for &[x, y] in verts {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let scale2 = ((max_x - min_x).powi(2) + (max_y - min_y).powi(2)).max(f64::MIN_POSITIVE * 1e6);
    let eps2 = 1e-12 * scale2;
    for i in 0..n {
        let i_next = (i + 1) % n;
        for j in (i + 2)..n {
            let j_next = (j + 1) % n;
            if i == 0 && j_next == 0 {
                continue;
            }
            if segments_intersect_2d(verts[i], verts[i_next], verts[j], verts[j_next], eps2) {
                return true;
            }
        }
    }
    false
}

pub fn ear_clip_2d(verts: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let n = verts.len();
    if n < 3 {
        return Vec::new();
    }
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for &[x, y] in verts {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let scale2 = ((max_x - min_x).powi(2) + (max_y - min_y).powi(2)).max(f64::MIN_POSITIVE * 1e6);
    let cross_eps = 1e-12 * scale2;
    let inside_eps = 1e-11 * scale2;
    let mut rem: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(n.saturating_sub(2));
    let mut guard = n * n + 10;
    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut clipped = false;
        for i in 0..m {
            let i0 = rem[(i + m - 1) % m];
            let i1 = rem[i];
            let i2 = rem[(i + 1) % m];
            let (a, b, c) = (verts[i0], verts[i1], verts[i2]);
            let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if cross <= cross_eps {
                continue;
            }
            let mut has_inside = false;
            for &idx in &rem {
                if idx == i0 || idx == i1 || idx == i2 {
                    continue;
                }
                let p = verts[idx];
                let c1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
                let c2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]);
                let c3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]);
                if c1 >= -inside_eps && c2 >= -inside_eps && c3 >= -inside_eps {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                out.push([i0, i1, i2]);
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if rem.len() == 3 {
        out.push([rem[0], rem[1], rem[2]]);
    }
    out
}

pub fn workplane_basis(plane: WorkPlane) -> (DVec3, DVec3, DVec3) {
    let (u, v, w) = plane.basis_arrays();
    (DVec3::from_array(u), DVec3::from_array(v), DVec3::from_array(w))
}

pub fn workplane_to_local(plane: WorkPlane, d: DVec3) -> DVec3 {
    let (u, v, w) = workplane_basis(plane);
    DVec3::new(d.dot(u), d.dot(v), d.dot(w))
}

pub fn workplane_to_world(plane: WorkPlane, local: DVec3) -> DVec3 {
    let (u, v, w) = workplane_basis(plane);
    u * local.x + v * local.y + w * local.z
}

fn eval_optional_fillet_radius(
    fillet_radius: &str,
    params: &HashMap<String, f64>,
    label: &str,
) -> Result<f64, String> {
    let trimmed = fillet_radius.trim();
    if trimmed.is_empty() {
        return Ok(0.0);
    }
    let r = eval_geom(trimmed, params, "2D 圆角半径 fillet_radius").map_err(|e| format!("[{label}] {e}"))?;
    if !r.is_finite() || r < 0.0 {
        return Err(format!("[{label}] 2D 圆角半径不能为负数"));
    }
    Ok(r)
}

/// Parse, deduplicate, orient CCW, and validate a semicolon-separated 2D polygon string.
/// Parsed 2D polygon together with original coordinate expression tokens aligned
/// 1-to-1 with the CCW-normalized vertex array.
pub struct ParsedPolygonTokens {
    pub verts: Vec<[f64; 2]>,
    pub tokens: Vec<(String, String)>,
    pub reversed: bool,
}

pub fn parse_polygon_2d_with_tokens(
    polygon: &str,
    params: &HashMap<String, f64>,
    label: &str,
) -> Result<ParsedPolygonTokens, String> {
    let mut verts: Vec<[f64; 2]> = Vec::new();
    let mut tokens: Vec<(String, String)> = Vec::new();
    for (pi, seg) in polygon.split(';').enumerate() {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        let Some((xs, ys)) = split_top_level_comma(seg) else {
            return Err(format!("[{label}] 多边形第 {} 个顶点 '{seg}' 格式应为 u,v", pi + 1));
        };
        let x = eval_geom(xs, params, "多边形 U").map_err(|e| format!("[{label}] {e}"))?;
        let y = eval_geom(ys, params, "多边形 V").map_err(|e| format!("[{label}] {e}"))?;
        if let Some(prev) = verts.last() {
            if (prev[0] - x).hypot(prev[1] - y) <= 1e-12 {
                continue;
            }
        }
        verts.push([x, y]);
        tokens.push((xs.trim().to_owned(), ys.trim().to_owned()));
    }
    while verts.len() >= 2 {
        let first = verts[0];
        let last = *verts.last().unwrap();
        if (first[0] - last[0]).hypot(first[1] - last[1]) <= 1e-12 {
            verts.pop();
            tokens.pop();
        } else {
            break;
        }
    }
    if verts.len() < 3 {
        return Err(format!("[{label}] 2D 草图多边形至少需要 3 个不重合顶点"));
    }
    let mut signed_area2 = 0.0f64;
    for i in 0..verts.len() {
        let a = verts[i];
        let b = verts[(i + 1) % verts.len()];
        signed_area2 += a[0] * b[1] - b[0] * a[1];
    }
    if signed_area2.abs() <= 1e-18 {
        return Err(format!("[{label}] 2D 草图多边形面积为零"));
    }
    let mut reversed = false;
    if signed_area2 < 0.0 {
        verts.reverse();
        tokens.reverse();
        reversed = true;
    }
    if polygon_has_self_intersection(&verts)
        || ear_clip_2d(&verts).len() != verts.len().saturating_sub(2)
    {
        return Err(format!("[{label}] 2D 草图多边形存在自交或退化边，无法完成三角剖分"));
    }
    Ok(ParsedPolygonTokens { verts, tokens, reversed })
}

pub fn parse_polygon_2d(
    polygon: &str,
    params: &HashMap<String, f64>,
    label: &str,
) -> Result<Vec<[f64; 2]>, String> {
    Ok(parse_polygon_2d_with_tokens(polygon, params, label)?.verts)
}

/// Exact analytical 2D contour segment (line or circular fillet arc).
#[derive(Clone, Debug)]
pub enum SketchEdge2D {
    Line {
        start: [f64; 2],
        end: [f64; 2],
    },
    Arc {
        start: [f64; 2],
        center: [f64; 2],
        end: [f64; 2],
        radius: f64,
        a0: f64,
        delta: f64,
    },
}

/// Build the exact analytical line-and-arc sequence for a 2D polygon with optional corner
/// filleting. When `preserve_axis_vertices` is true (for `Revolve2D`), corners lying on the
/// revolution axis (`u == 0`) adjacent to an axis edge are left sharp.
pub fn build_filleted_sketch_2d(
    verts: &[[f64; 2]],
    radius: f64,
    preserve_axis_vertices: bool,
) -> Vec<SketchEdge2D> {
    let n = verts.len();
    if n < 3 {
        return Vec::new();
    }
    let use_fillet = radius.is_finite() && radius > 1e-12;
    let mut corners: Vec<([f64; 2], [f64; 2], Option<([f64; 2], f64, f64, f64)>)> = Vec::with_capacity(n);

    for i in 0..n {
        let prev = verts[(i + n - 1) % n];
        let curr = verts[i];
        let next = verts[(i + 1) % n];
        if !use_fillet
            || (preserve_axis_vertices
                && curr[0].abs() <= 1e-9
                && (prev[0].abs() <= 1e-9 || next[0].abs() <= 1e-9))
        {
            corners.push((curr, curr, None));
            continue;
        }
        let v_in = [prev[0] - curr[0], prev[1] - curr[1]];
        let v_out = [next[0] - curr[0], next[1] - curr[1]];
        let len_in = v_in[0].hypot(v_in[1]);
        let len_out = v_out[0].hypot(v_out[1]);
        if len_in <= 1e-12 || len_out <= 1e-12 {
            corners.push((curr, curr, None));
            continue;
        }
        let e_in = [v_in[0] / len_in, v_in[1] / len_in];
        let e_out = [v_out[0] / len_out, v_out[1] / len_out];
        let cos_theta = (e_in[0] * e_out[0] + e_in[1] * e_out[1]).clamp(-1.0, 1.0);
        let theta = cos_theta.acos();
        if theta < 1e-3 || (std::f64::consts::PI - theta).abs() < 1e-3 {
            corners.push((curr, curr, None));
            continue;
        }
        let half = 0.5 * theta;
        let max_t = 0.45 * len_in.min(len_out);
        let t = (radius / half.tan()).min(max_t);
        let r_eff = t * half.tan();
        let bx = e_in[0] + e_out[0];
        let by = e_in[1] + e_out[1];
        let b_len = bx.hypot(by);
        if t <= 1e-12 || r_eff <= 1e-12 || b_len <= 1e-12 {
            corners.push((curr, curr, None));
            continue;
        }
        let p_in = [curr[0] + e_in[0] * t, curr[1] + e_in[1] * t];
        let p_out = [curr[0] + e_out[0] * t, curr[1] + e_out[1] * t];
        let d_center = r_eff / half.sin();
        let center = [curr[0] + (bx / b_len) * d_center, curr[1] + (by / b_len) * d_center];
        let a0 = (p_in[1] - center[1]).atan2(p_in[0] - center[0]);
        let a1 = (p_out[1] - center[1]).atan2(p_out[0] - center[0]);
        let mut delta = a1 - a0;
        while delta > std::f64::consts::PI {
            delta -= std::f64::consts::TAU;
        }
        while delta < -std::f64::consts::PI {
            delta += std::f64::consts::TAU;
        }
        corners.push((p_in, p_out, Some((center, r_eff, a0, delta))));
    }

    let mut edges = Vec::with_capacity(n * 2);
    for i in 0..n {
        let (p_in, p_out, arc_opt) = corners[i];
        if let Some((center, r_eff, a0, delta)) = arc_opt {
            if (p_in[0] - p_out[0]).hypot(p_in[1] - p_out[1]) > 1e-10 {
                edges.push(SketchEdge2D::Arc {
                    start: p_in,
                    center,
                    end: p_out,
                    radius: r_eff,
                    a0,
                    delta,
                });
            }
        }
        let next_in = corners[(i + 1) % n].0;
        if (p_out[0] - next_in[0]).hypot(p_out[1] - next_in[1]) > 1e-10 {
            edges.push(SketchEdge2D::Line { start: p_out, end: next_in });
        }
    }
    edges
}

/// Apply circular arc fillets of `radius` to every non-collinear corner of a 2D polygon.
/// Tangent setbacks are automatically clamped to `0.45 * min(edge_in, edge_out)` so adjacent
/// fillets never overlap.
pub fn fillet_polygon_2d_with_options(
    verts: &[[f64; 2]],
    radius: f64,
    arc_segments: usize,
    preserve_axis_vertices: bool,
) -> Vec<[f64; 2]> {
    if !radius.is_finite() || radius <= 1e-12 || verts.len() < 3 {
        return verts.to_vec();
    }
    let segs = arc_segments.clamp(2, 24);
    let edges = build_filleted_sketch_2d(verts, radius, preserve_axis_vertices);
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(verts.len() * (segs + 1));
    let mut push_pt = |pt: [f64; 2]| {
        if let Some(last) = out.last() {
            if (last[0] - pt[0]).hypot(last[1] - pt[1]) <= 1e-10 {
                return;
            }
        }
        out.push(pt);
    };
    for edge in &edges {
        match *edge {
            SketchEdge2D::Line { start, end } => {
                push_pt(start);
                push_pt(end);
            }
            SketchEdge2D::Arc { center, radius: r_eff, a0, delta, .. } => {
                for s in 0..=segs {
                    let ang = a0 + delta * (s as f64) / (segs as f64);
                    push_pt([center[0] + r_eff * ang.cos(), center[1] + r_eff * ang.sin()]);
                }
            }
        }
    }
    while out.len() >= 2 {
        let first = out[0];
        let last = *out.last().unwrap();
        if (first[0] - last[0]).hypot(first[1] - last[1]) <= 1e-10 {
            out.pop();
        } else {
            break;
        }
    }
    if out.len() < 3 {
        verts.to_vec()
    } else {
        out
    }
}

pub fn fillet_polygon_2d(verts: &[[f64; 2]], radius: f64, arc_segments: usize) -> Vec<[f64; 2]> {
    fillet_polygon_2d_with_options(verts, radius, arc_segments, false)
}

pub(crate) fn apply_optional_polygon_fillet(
    raw_verts: &[[f64; 2]],
    radius: f64,
    preserve_axis_vertices: bool,
    label: &str,
) -> Result<Vec<[f64; 2]>, String> {
    if !radius.is_finite() {
        return Err(format!("[{label}] 2D 圆角半径必须为有限数值"));
    }
    if radius <= 1e-12 {
        return Ok(raw_verts.to_vec());
    }
    let filleted = fillet_polygon_2d_with_options(raw_verts, radius, 12, preserve_axis_vertices);
    if filleted.len() < 3 || polygon_has_self_intersection(&filleted) {
        return Err(format!("[{label}] 2D 圆角半径过大导致轮廓自交，请减小圆角半径"));
    }
    Ok(filleted)
}

/// Signed distance to a 2D closed polygon (negative inside, positive outside).
pub fn signed_distance_polygon_2d(px: f64, py: f64, verts: &[[f64; 2]]) -> f64 {
    let n = verts.len();
    let mut min_d2 = f64::INFINITY;
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        let len2 = ex * ex + ey * ey;
        let t = if len2 > 1e-30 {
            (((px - a[0]) * ex + (py - a[1]) * ey) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dx = px - (a[0] + t * ex);
        let dy = py - (a[1] + t * ey);
        min_d2 = min_d2.min(dx * dx + dy * dy);
    }
    let dist = min_d2.sqrt();
    if point_in_polygon_2d(px, py, verts) {
        -dist
    } else {
        dist
    }
}

/// Whether `kind` is supported as a direct (or mirrored) source of `GeometryKind::Fillet`.
pub fn is_fillet_source_supported(kind: &GeometryKind) -> bool {
    match kind {
        GeometryKind::Box { .. }
        | GeometryKind::Cylinder { .. }
        | GeometryKind::Extrude2D { .. } => true,
        GeometryKind::Mirror { source, .. } => is_fillet_source_supported(&source.kind),
        _ => false,
    }
}

/// Return the strict upper bound on valid 3D fillet radius for `shape`, or `None` if unsupported.
pub fn max_fillet_radius(shape: &Shape) -> Option<f64> {
    match shape {
        Shape::Box { half } => Some(half.min_element()),
        Shape::Cylinder { radius, half_height } => Some(radius.min(*half_height)),
        Shape::Extrude2D { raw_vertices, half_height, .. } => {
            let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
            for &[u, v] in raw_vertices {
                min_u = min_u.min(u);
                max_u = max_u.max(u);
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let half_span = 0.5 * (max_u - min_u).min(max_v - min_v);
            let local_half_thick = polygon_min_local_half_thickness_2d(raw_vertices);
            let max_corner_r = polygon_max_corner_fillet_radius_2d(raw_vertices);
            Some(half_height.min(half_span).min(local_half_thick).min(max_corner_r))
        }
        Shape::Mirror { source, .. } => max_fillet_radius(&source.shape),
        _ => None,
    }
}

fn validate_fillet_radius(shape: &Shape, r: f64, label: &str) -> Result<(), String> {
    match shape {
        Shape::Box { half } => {
            if r >= half.min_element() - 1e-9 {
                return Err(format!(
                    "[{label}] 倒角半径 ({r:.4} m) 必须小于长方体最小半边长 ({:.4} m)",
                    half.min_element()
                ));
            }
            Ok(())
        }
        Shape::Cylinder { radius, half_height } => {
            let lim = radius.min(*half_height);
            if r >= lim - 1e-9 {
                return Err(format!(
                    "[{label}] 倒角半径 ({r:.4} m) 必须小于圆柱半径与半高最小值 ({lim:.4} m)"
                ));
            }
            Ok(())
        }
        Shape::Extrude2D { raw_vertices, half_height, .. } => {
            if r >= *half_height - 1e-9 {
                return Err(format!(
                    "[{label}] 倒角半径 ({r:.4} m) 必须小于拉伸半高 ({half_height:.4} m)"
                ));
            }
            let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
            for &[u, v] in raw_vertices {
                min_u = min_u.min(u);
                max_u = max_u.max(u);
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let half_span = 0.5 * (max_u - min_u).min(max_v - min_v);
            if r >= half_span - 1e-9 {
                return Err(format!(
                    "[{label}] 倒角半径 ({r:.4} m) 必须小于拉伸截面最小半宽 ({half_span:.4} m)"
                ));
            }
            let local_half_thick = polygon_min_local_half_thickness_2d(raw_vertices);
            if r >= local_half_thick - 1e-9 {
                return Err(format!(
                    "[{label}] 倒角半径 ({r:.4} m) 超过拉伸截面局部半厚 ({local_half_thick:.4} m)，请减小圆角半径"
                ));
            }
            let max_corner_r = polygon_max_corner_fillet_radius_2d(raw_vertices);
            if r >= max_corner_r - 1e-9 {
                return Err(format!(
                    "[{label}] 倒角半径 ({r:.4} m) 超过拉伸截面邻边可容纳圆角上限 ({max_corner_r:.4} m)，请减小圆角半径"
                ));
            }
            Ok(())
        }
        Shape::Mirror { source, .. } => validate_fillet_radius(&source.shape, r, label),
        other => Err(format!(
            "[{label}] 3D 倒角当前仅支持长方体、圆柱、2D 拉伸及其镜像（不支持「{}」；2D 旋转体请直接设置草图 2D 圆角半径）",
            other.kind_label()
        )),
    }
}

/// Estimate the minimum local interior half-thickness of a CCW 2D polygon by casting
/// inward rays from edge sample points against all non-self edges.
fn polygon_min_local_half_thickness_2d(verts: &[[f64; 2]]) -> f64 {
    let n = verts.len();
    if n < 3 {
        return 0.0;
    }
    let mut min_thick = f64::INFINITY;
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        let len = ex.hypot(ey);
        if len <= 1e-12 {
            continue;
        }
        let nx = -ey / len;
        let ny = ex / len;
        for &frac in &[0.25, 0.5, 0.75] {
            let ox = a[0] + frac * ex;
            let oy = a[1] + frac * ey;
            let mut best_t = f64::INFINITY;
            for j in 0..n {
                if j == i || j == (i + 1) % n || j == (i + n - 1) % n {
                    continue;
                }
                let c = verts[j];
                let d = verts[(j + 1) % n];
                let sx = d[0] - c[0];
                let sy = d[1] - c[1];
                let denom = nx * sy - ny * sx;
                if denom.abs() <= 1e-14 {
                    continue;
                }
                let rx = c[0] - ox;
                let ry = c[1] - oy;
                let t = (rx * sy - ry * sx) / denom;
                let u = (rx * ny - ry * nx) / denom;
                if t > 1e-9 && (-1e-9..=1.0 + 1e-9).contains(&u) && t < best_t {
                    best_t = t;
                }
            }
            if best_t.is_finite() {
                min_thick = min_thick.min(best_t);
            }
        }
    }
    if min_thick.is_finite() {
        0.5 * min_thick
    } else {
        f64::INFINITY
    }
}

/// Maximum uniform corner fillet radius `r` such that every edge `i` can accommodate the
/// tangent trim distances `r / tan(theta_i / 2) + r / tan(theta_{i+1} / 2) < L_i`.
fn polygon_max_corner_fillet_radius_2d(verts: &[[f64; 2]]) -> f64 {
    let n = verts.len();
    if n < 3 {
        return 0.0;
    }
    let mut k_trim = vec![0.0f64; n];
    for i in 0..n {
        let prev = verts[(i + n - 1) % n];
        let curr = verts[i];
        let next = verts[(i + 1) % n];
        let u1x = prev[0] - curr[0];
        let u1y = prev[1] - curr[1];
        let u2x = next[0] - curr[0];
        let u2y = next[1] - curr[1];
        let l1 = u1x.hypot(u1y);
        let l2 = u2x.hypot(u2y);
        if l1 <= 1e-12 || l2 <= 1e-12 {
            continue;
        }
        let dot = ((u1x * u2x + u1y * u2y) / (l1 * l2)).clamp(-1.0, 1.0);
        let cross = (u1x * u2y - u1y * u2x) / (l1 * l2);
        if cross.abs() <= 1e-4 {
            continue;
        }
        let theta = dot.acos();
        let half_tan = (0.5 * theta).tan();
        if half_tan > 1e-9 {
            k_trim[i] = 1.0 / half_tan;
        }
    }
    let mut max_r = f64::INFINITY;
    for i in 0..n {
        let prev = verts[(i + n - 1) % n];
        let curr = verts[i];
        let next = verts[(i + 1) % n];
        let len_in = (prev[0] - curr[0]).hypot(prev[1] - curr[1]);
        let len_out = (next[0] - curr[0]).hypot(next[1] - curr[1]);
        if k_trim[i] > 1e-12 {
            // Match `build_filleted_sketch_2d`'s `0.45 * min(len_in, len_out)` setback limit so
            // accepted 3D radii are never silently clamped on longitudinal corners.
            max_r = max_r.min(0.45 * len_in.min(len_out) / k_trim[i]);
        }
        let sum_k = k_trim[i] + k_trim[(i + 1) % n];
        if sum_k > 1e-12 {
            max_r = max_r.min(len_out / sum_k);
        }
    }
    if max_r.is_finite() { max_r } else { f64::INFINITY }
}

/// Round longitudinal corners of an `Extrude2D` (or mirrored `Extrude2D`) source in-place
/// from `raw_vertices` in a single pass so 3D `Fillet` never double-fillets 2D arc chords.
fn pre_fillet_extrude_in_place(shape: &mut Shape, r: f64, label: &str) -> Result<(), String> {
    match shape {
        Shape::Extrude2D { vertices, raw_vertices, fillet_radius_2d, .. } => {
            let eff_r = r.max(*fillet_radius_2d);
            let rounded = apply_optional_polygon_fillet(raw_vertices, eff_r, false, label)?;
            *vertices = rounded;
            Ok(())
        }
        Shape::Mirror { source, .. } => pre_fillet_extrude_in_place(&mut source.shape, r, label),
        _ => Ok(()),
    }
}

fn fillet_contains_point(source: &ResolvedFeature, p: DVec3, r: f64, eps: f64) -> bool {
    let d = p - source.center;
    match &source.shape {
        Shape::Box { half } => {
            let inner = *half - DVec3::splat(r);
            let q = d.abs() - inner;
            let sdf = q.max(DVec3::ZERO).length() + q.max_element().min(0.0) - r;
            sdf <= eps
        }
        Shape::Cylinder { radius, half_height } => {
            let d_r = d.x.hypot(d.y) - (*radius - r);
            let d_z = d.z.abs() - (*half_height - r);
            let sdf = d_r.max(0.0).hypot(d_z.max(0.0)) + d_r.max(d_z).min(0.0) - r;
            sdf <= eps
        }
        Shape::Extrude2D { vertices, half_height, plane, .. } => {
            // `vertices` has already been longitudinally rounded by `pre_fillet_extrude_in_place`.
            let local = workplane_to_local(*plane, d);
            let d_2d = signed_distance_polygon_2d(local.x, local.y, vertices) + r;
            let d_z = local.z.abs() - (*half_height - r);
            let sdf = d_2d.max(0.0).hypot(d_z.max(0.0)) + d_2d.max(d_z).min(0.0) - r;
            sdf <= eps
        }
        Shape::Mirror { source: inner, axis, offset } => {
            fillet_contains_point(inner, mirror_point(d, *axis, *offset), r, eps)
        }
        _ => false,
    }
}

fn preview_extrude2d(
    feat: &ResolvedFeature,
    verts: &[[f64; 2]],
    hh: f64,
    plane: WorkPlane,
    tris: &mut Vec<SurfaceTri>,
    wire: &mut Vec<([f32; 3], [f32; 3])>,
) {
    let c = feat.center;
    let (u_ax, v_ax, w_ax) = workplane_basis(plane);
    let n = verts.len();
    let bot: Vec<[f32; 3]> = verts
        .iter()
        .map(|v| {
            let p = c + workplane_to_world(plane, DVec3::new(v[0], v[1], -hh));
            [p.x as f32, p.y as f32, p.z as f32]
        })
        .collect();
    let top: Vec<[f32; 3]> = verts
        .iter()
        .map(|v| {
            let p = c + workplane_to_world(plane, DVec3::new(v[0], v[1], hh));
            [p.x as f32, p.y as f32, p.z as f32]
        })
        .collect();
    let n_top = [w_ax.x as f32, w_ax.y as f32, w_ax.z as f32];
    let n_bot = [-w_ax.x as f32, -w_ax.y as f32, -w_ax.z as f32];
    let bid_bot = boundary_id(feat.index, normal_to_bin(-w_ax));
    let bid_top = boundary_id(feat.index, normal_to_bin(w_ax));
    for tri in ear_clip_2d(verts) {
        push_tri(tris, [top[tri[0]], top[tri[1]], top[tri[2]]], [n_top; 3], bid_top, feat.index, feat.color);
        push_tri(tris, [bot[tri[0]], bot[tri[2]], bot[tri[1]]], [n_bot; 3], bid_bot, feat.index, feat.color);
    }
    for i in 0..n {
        let j = (i + 1) % n;
        let du = verts[j][0] - verts[i][0];
        let dv = verts[j][1] - verts[i][1];
        let n_side = (u_ax * dv - v_ax * du).normalize_or_zero();
        let nf = [n_side.x as f32, n_side.y as f32, n_side.z as f32];
        let bid = boundary_id(feat.index, normal_to_bin(n_side));
        push_tri(tris, [bot[i], bot[j], top[j]], [nf; 3], bid, feat.index, feat.color);
        push_tri(tris, [bot[i], top[j], top[i]], [nf; 3], bid, feat.index, feat.color);
        wire.push((bot[i], bot[j]));
        wire.push((top[i], top[j]));
        wire.push((bot[i], top[i]));
    }
}

fn preview_revolve2d(
    feat: &ResolvedFeature,
    verts: &[[f64; 2]],
    angle_rad: f64,
    plane: WorkPlane,
    segments: usize,
    tris: &mut Vec<SurfaceTri>,
    wire: &mut Vec<([f32; 3], [f32; 3])>,
) {
    let c = feat.center;
    let (u_ax, v_ax, w_ax) = workplane_basis(plane);
    let n = verts.len();
    let segs = segments.clamp(8, 128);
    let full_rev = angle_rad >= std::f64::consts::TAU - 1e-6;

    let pt_at = |u: f64, v: f64, phi: f64| -> [f32; 3] {
        let (sp, cp) = phi.sin_cos();
        let r = u.max(0.0);
        let p = c + workplane_to_world(plane, DVec3::new(r * cp, v, -r * sp));
        [p.x as f32, p.y as f32, p.z as f32]
    };
    let normal_at = |nu: f64, nv: f64, phi: f64| -> DVec3 {
        let (sp, cp) = phi.sin_cos();
        (u_ax * (nu * cp) + v_ax * nv - w_ax * (nu * sp)).normalize_or_zero()
    };

    for s in 0..segs {
        let phi0 = angle_rad * (s as f64) / (segs as f64);
        let phi1 = if full_rev && s + 1 == segs {
            0.0
        } else {
            angle_rad * ((s + 1) as f64) / (segs as f64)
        };
        let phi_mid = 0.5 * (phi0 + angle_rad * ((s + 1) as f64) / (segs as f64));
        for i in 0..n {
            let j = (i + 1) % n;
            let a = verts[i];
            let b = verts[j];
            if a[0] <= 1e-9 && b[0] <= 1e-9 {
                continue;
            }
            let du = b[0] - a[0];
            let dv = b[1] - a[1];
            let nu = dv;
            let nv = -du;
            let n0 = normal_at(nu, nv, phi0);
            let n1 = normal_at(nu, nv, phi1);
            let n_mid = normal_at(nu, nv, phi_mid);
            let bid = boundary_id(feat.index, normal_to_bin(n_mid));
            let nf0 = [n0.x as f32, n0.y as f32, n0.z as f32];
            let nf1 = [n1.x as f32, n1.y as f32, n1.z as f32];

            let p00 = pt_at(a[0], a[1], phi0);
            let p10 = pt_at(b[0], b[1], phi0);
            let p01 = pt_at(a[0], a[1], phi1);
            let p11 = pt_at(b[0], b[1], phi1);

            if a[0] > 1e-9 {
                push_tri(tris, [p00, p01, p10], [nf0, nf1, nf0], bid, feat.index, feat.color);
            }
            if b[0] > 1e-9 {
                push_tri(tris, [p10, p01, p11], [nf0, nf1, nf1], bid, feat.index, feat.color);
            }
            if s % (segs / 8).max(1) == 0 {
                wire.push((p00, p10));
            }
            if a[0] > 1e-9 {
                wire.push((p00, p01));
            }
        }
    }

    if !full_rev {
        let cap0: Vec<[f32; 3]> = verts.iter().map(|v| pt_at(v[0], v[1], 0.0)).collect();
        let cap1: Vec<[f32; 3]> = verts.iter().map(|v| pt_at(v[0], v[1], angle_rad)).collect();
        // Start cap normal points along +W (outward from phi=0 towards -phi).
        let n_start = w_ax;
        // End cap normal points along -(sin(angle)*U + cos(angle)*W) = (-sin*U - cos*W) rotated outward.
        let (sa, ca) = angle_rad.sin_cos();
        let n_end = (-u_ax * sa - w_ax * ca).normalize_or_zero();
        let bid_start = boundary_id(feat.index, normal_to_bin(n_start));
        let bid_end = boundary_id(feat.index, normal_to_bin(n_end));
        let nf_s = [n_start.x as f32, n_start.y as f32, n_start.z as f32];
        let nf_e = [n_end.x as f32, n_end.y as f32, n_end.z as f32];
        for tri in ear_clip_2d(verts) {
            push_tri(tris, [cap0[tri[0]], cap0[tri[1]], cap0[tri[2]]], [nf_s; 3], bid_start, feat.index, feat.color);
            push_tri(tris, [cap1[tri[0]], cap1[tri[2]], cap1[tri[1]]], [nf_e; 3], bid_end, feat.index, feat.color);
        }
        for i in 0..n {
            let j = (i + 1) % n;
            wire.push((cap0[i], cap0[j]));
            wire.push((cap1[i], cap1[j]));
        }
    }
}

fn preview_mirror(
    feat: &ResolvedFeature,
    source: &ResolvedFeature,
    axis: MirrorAxis,
    offset: f64,
    tris: &mut Vec<SurfaceTri>,
    wire: &mut Vec<([f32; 3], [f32; 3])>,
) {
    let mut sub_tris = Vec::new();
    let mut sub_wire = Vec::new();
    let sub_scene = build_preview(std::slice::from_ref(source));
    sub_tris.extend(sub_scene.tris);
    sub_wire.extend(sub_scene.wire);

    let reflect_pt = |p: [f32; 3]| -> [f32; 3] {
        let q = mirror_point(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64), axis, offset) + feat.center;
        [q.x as f32, q.y as f32, q.z as f32]
    };
    let reflect_n = |n: [f32; 3]| -> [f32; 3] {
        match axis {
            MirrorAxis::X => [-n[0], n[1], n[2]],
            MirrorAxis::Y => [n[0], -n[1], n[2]],
            MirrorAxis::Z => [n[0], n[1], -n[2]],
        }
    };
    for t in sub_tris {
        let p0 = reflect_pt(t.p[0]);
        let p1 = reflect_pt(t.p[1]);
        let p2 = reflect_pt(t.p[2]);
        let n0 = reflect_n(t.n[0]);
        let n1 = reflect_n(t.n[1]);
        let n2 = reflect_n(t.n[2]);
        let src_bin = (t.boundary_id.saturating_sub(1) % 6) as usize;
        let bn = bin_normal(src_bin);
        let refl_bn = match axis {
            MirrorAxis::X => DVec3::new(-bn.x, bn.y, bn.z),
            MirrorAxis::Y => DVec3::new(bn.x, -bn.y, bn.z),
            MirrorAxis::Z => DVec3::new(bn.x, bn.y, -bn.z),
        };
        let bid = boundary_id(feat.index, normal_to_bin(refl_bn));
        // Flip triangle winding (0, 2, 1) because reflection reverses orientation.
        push_tri(tris, [p0, p2, p1], [n0, n2, n1], bid, feat.index, feat.color);
    }
    for (a, b) in sub_wire {
        wire.push((reflect_pt(a), reflect_pt(b)));
    }
}

#[cfg(test)]
mod sketch_and_cad_tests {
    use super::*;
    use crate::model::{GeometryFeature, GeometryKind, WorkPlane};

    #[test]
    fn workplane_bases_are_right_handed_and_extrude_respects_plane() {
        for plane in [WorkPlane::XY, WorkPlane::XZ, WorkPlane::YZ] {
            let (u, v, w) = workplane_basis(plane);
            assert!((u.length() - 1.0).abs() < 1e-12);
            assert!((v.length() - 1.0).abs() < 1e-12);
            assert!((w.length() - 1.0).abs() < 1e-12);
            assert!((u.cross(v) - w).length() < 1e-12);
        }
        let params = HashMap::new();
        let feat = GeometryFeature {
            name: "XZ矩形拉伸".into(),
            kind: GeometryKind::Extrude2D {
                polygon: "-0.02,-0.01; 0.02,-0.01; 0.02,0.01; -0.02,0.01".into(),
                height: "0.06".into(),
                plane: WorkPlane::XZ,
                fillet_radius: "0.003".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let resolved = resolve_single_feature(&feat, 0, DVec3::ZERO, &params, 1).unwrap();
        // Extrusion along XZ normal (Y) spans [-0.03, +0.03] in Y.
        assert!((resolved.bbox.extents().y - 0.06).abs() < 1e-9);
        assert!(shape_contains_point(&resolved, DVec3::new(0.0, 0.025, 0.0)));
        // Sharp corner (0.02, 0, 0.01) is cut off by the 3mm 2D fillet.
        assert!(!shape_contains_point(&resolved, DVec3::new(0.0199, 0.0, 0.0099)));
    }

    #[test]
    fn fillet_polygon_2d_matches_analytical_area_and_handles_concave_l_shape() {
        let sq = [[-0.02, -0.02], [0.02, -0.02], [0.02, 0.02], [-0.02, 0.02]];
        let r = 0.005;
        let filleted = fillet_polygon_2d(&sq, r, 8);
        assert!(!polygon_has_self_intersection(&filleted));
        let mut area2 = 0.0;
        for i in 0..filleted.len() {
            let a = filleted[i];
            let b = filleted[(i + 1) % filleted.len()];
            area2 += a[0] * b[1] - b[0] * a[1];
        }
        let area = 0.5 * area2.abs();
        let exact = 0.04 * 0.04 - (4.0 - std::f64::consts::PI) * r * r;
        assert!((area - exact).abs() < 2e-6, "got {area}, expected {exact}");

        let l_shape = [[0.0, 0.0], [0.06, 0.0], [0.06, 0.02], [0.02, 0.02], [0.02, 0.06], [0.0, 0.06]];
        let l_fil = fillet_polygon_2d(&l_shape, 0.004, 4);
        assert!(!polygon_has_self_intersection(&l_fil));
        assert_eq!(ear_clip_2d(&l_fil).len(), l_fil.len() - 2);
    }

    #[test]
    fn revolve2d_full_and_partial_containment_and_negative_u_rejection() {
        let params = HashMap::new();
        let hollow_cyl = GeometryFeature {
            name: "空心圆筒".into(),
            kind: GeometryKind::Revolve2D {
                polygon: "0.02,0; 0.04,0; 0.04,0.05; 0.02,0.05".into(),
                angle_deg: "90".into(),
                plane: WorkPlane::XZ,
                fillet_radius: "0.002".into(),
                segments: 24,
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let resolved = resolve_single_feature(&hollow_cyl, 0, DVec3::ZERO, &params, 1).unwrap();
        // Mid-wall at phi = 45 deg (first quadrant: x > 0, y > 0, r = 0.03, z = 0.025) is inside.
        let r = 0.03;
        let phi = std::f64::consts::FRAC_PI_4;
        assert!(shape_contains_point(&resolved, DVec3::new(r * phi.cos(), r * phi.sin(), 0.025)));
        // Opposite quadrant (phi = 225 deg) is outside the 90-degree revolution.
        assert!(!shape_contains_point(&resolved, DVec3::new(-r * phi.cos(), -r * phi.sin(), 0.025)));
        // Inner bore (r = 0.01) is outside.
        assert!(!shape_contains_point(&resolved, DVec3::new(0.01, 0.0, 0.025)));

        // Preview generates triangles cleanly.
        let scene = build_preview(std::slice::from_ref(&resolved));
        assert!(!scene.tris.is_empty());

        // Negative radial coordinate U < 0 must be rejected.
        let bad = GeometryFeature {
            name: "非法旋转".into(),
            kind: GeometryKind::Revolve2D {
                polygon: "-0.01,0; 0.02,0; 0.02,0.03; -0.01,0.03".into(),
                angle_deg: "360".into(),
                plane: WorkPlane::XZ,
                fillet_radius: String::new(),
                segments: 16,
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        assert!(resolve_single_feature(&bad, 0, DVec3::ZERO, &params, 1).is_err());
    }

    #[test]
    fn fillet3d_rounds_box_edges_and_rejects_oversized_radius() {
        let params = HashMap::new();
        let base = GeometryFeature::box_feature("块", "0.04", "0.04", "0.04", 0);
        let filleted = GeometryFeature {
            name: "圆角块".into(),
            kind: GeometryKind::Fillet {
                source: Box::new(base.clone()),
                radius: "0.005".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let resolved = resolve_single_feature(&filleted, 0, DVec3::ZERO, &params, 1).unwrap();
        // Face center (0.0199, 0, 0.02) is inside; sharp corner (0.0195, 0.0195, 0.0395) is cut off.
        assert!(shape_contains_point(&resolved, DVec3::new(0.0195, 0.0, 0.02)));
        assert!(!shape_contains_point(&resolved, DVec3::new(0.0195, 0.0195, 0.0395)));

        // Radius >= half_size (0.02) must fail validation.
        let too_big = GeometryFeature {
            name: "过大圆角".into(),
            kind: GeometryKind::Fillet {
                source: Box::new(base),
                radius: "0.025".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        assert!(resolve_single_feature(&too_big, 0, DVec3::ZERO, &params, 1).is_err());
    }

    #[test]
    fn revolve2d_analytical_bbox_outward_winding_and_axis_fillet_preservation() {
        let params = HashMap::new();
        // Low preview segment count (9) must NOT clip the analytical bounding box at cardinal angles (-X)
        let hollow = GeometryFeature {
            name: "低段数空心圆筒".into(),
            kind: GeometryKind::Revolve2D {
                polygon: "0.02,0; 0.04,0; 0.04,0.06; 0.02,0.06".into(),
                angle_deg: "360".into(),
                plane: WorkPlane::XZ,
                fillet_radius: String::new(),
                segments: 9,
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let resolved = resolve_single_feature(&hollow, 0, DVec3::ZERO, &params, 1).unwrap();
        assert!((resolved.bbox.min.x + 0.04).abs() < 1e-9, "bbox.min.x={}", resolved.bbox.min.x);
        assert!(shape_contains_point(&resolved, DVec3::new(-0.039, 0.0, 0.03)));

        // Verify all preview triangles have outward-pointing geometric winding matching stored normals
        let preview = build_preview(std::slice::from_ref(&resolved));
        assert!(!preview.tris.is_empty());
        for t in &preview.tris {
            let p0 = DVec3::from_array(t.p[0].map(|x| x as f64));
            let p1 = DVec3::from_array(t.p[1].map(|x| x as f64));
            let p2 = DVec3::from_array(t.p[2].map(|x| x as f64));
            let gn = (p1 - p0).cross(p2 - p0);
            let sn = DVec3::from_array(t.n[0].map(|x| x as f64));
            if gn.length() > 1e-12 && sn.length() > 1e-9 {
                assert!(gn.dot(sn) > 0.0, "inverted triangle winding in Revolve2D preview");
            }
        }

        // Solid shaft shoulder with 2D fillet must preserve axis endpoints on u == 0
        let shaft = [[0.0, 0.0], [0.035, 0.0], [0.035, 0.02], [0.02, 0.02], [0.02, 0.06], [0.0, 0.06]];
        let filleted_shaft = fillet_polygon_2d_with_options(&shaft, 0.004, 8, true);
        assert!(filleted_shaft.iter().any(|&[u, v]| u.abs() < 1e-9 && v.abs() < 1e-9));
        assert!(filleted_shaft.iter().any(|&[u, v]| u.abs() < 1e-9 && (v - 0.06).abs() < 1e-9));
    }

    #[test]
    fn fillet_extrude2d_rounds_longitudinal_edges_and_rejects_unsupported_sources() {
        let params = HashMap::new();
        let ext = GeometryFeature {
            name: "方柱拉伸".into(),
            kind: GeometryKind::Extrude2D {
                polygon: "-0.02,-0.02; 0.02,-0.02; 0.02,0.02; -0.02,0.02".into(),
                height: "0.04".into(),
                plane: WorkPlane::XY,
                fillet_radius: String::new(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let filleted = GeometryFeature {
            name: "全边倒角方柱".into(),
            kind: GeometryKind::Fillet {
                source: Box::new(ext),
                radius: "0.005".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let res = resolve_single_feature(&filleted, 0, DVec3::ZERO, &params, 1).unwrap();
        // At mid-height z=0, point 0.5mm inside the 40mm square corner must be excluded by the 5mm longitudinal fillet
        assert!(!shape_contains_point(&res, DVec3::new(0.0195, 0.0195, 0.0)));
        assert!(shape_contains_point(&res, DVec3::new(0.0, 0.0, 0.0)));

        // Unsupported sources (Revolve2D and Mirror(Revolve2D)) must be rejected
        let rev = GeometryFeature {
            name: "旋转体".into(),
            kind: GeometryKind::Revolve2D {
                polygon: "0.02,0; 0.04,0; 0.04,0.04; 0.02,0.04".into(),
                angle_deg: "360".into(),
                plane: WorkPlane::XZ,
                fillet_radius: String::new(),
                segments: 16,
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let bad_fillet = GeometryFeature {
            name: "非法旋转倒角".into(),
            kind: GeometryKind::Fillet {
                source: Box::new(rev.clone()),
                radius: "0.002".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        assert!(resolve_single_feature(&bad_fillet, 0, DVec3::ZERO, &params, 1).is_err());

        let mirrored_bad = GeometryFeature {
            name: "镜像旋转倒角".into(),
            kind: GeometryKind::Fillet {
                source: Box::new(GeometryFeature {
                    name: "镜像旋转".into(),
                    kind: GeometryKind::Mirror {
                        source: Box::new(rev),
                        axis: MirrorAxis::X,
                        offset: "0".into(),
                    },
                    position: ["0".into(), "0".into(), "0".into()],
                    material: 0,
                }),
                radius: "0.002".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        assert!(resolve_single_feature(&mirrored_bad, 0, DVec3::ZERO, &params, 1).is_err());

        // Token-preserving parser keeps parameter expressions intact across CCW normalization
        let mut pmap = HashMap::new();
        pmap.insert("width".into(), 0.05);
        pmap.insert("height".into(), 0.03);
        let parsed = parse_polygon_2d_with_tokens("0,0; width,0; width,height; 0,height", &pmap, "test").unwrap();
        assert_eq!(parsed.tokens[1], ("width".to_owned(), "0".to_owned()));
        assert_eq!(parsed.tokens[2], ("width".to_owned(), "height".to_owned()));
    }

    #[test]
    fn revolve2d_multi_plane_boundary_classification_and_local_fillet_thickness_validation() {
        let params = HashMap::new();

        // 1. Multi-plane (XY, XZ, YZ) and partial-sweep (180°) Revolve2D winding consistency
        for plane in [WorkPlane::XY, WorkPlane::XZ, WorkPlane::YZ] {
            for deg in ["180", "360"] {
                let feat = GeometryFeature {
                    name: format!("rev_{}_{}", plane.label(), deg),
                    kind: GeometryKind::Revolve2D {
                        polygon: "0.02,0; 0.04,0; 0.04,0.05; 0.02,0.05".into(),
                        angle_deg: deg.into(),
                        plane,
                        fillet_radius: String::new(),
                        segments: 16,
                    },
                    position: ["0".into(), "0".into(), "0".into()],
                    material: 0,
                };
                let resolved = resolve_single_feature(&feat, 0, DVec3::ZERO, &params, 1).unwrap();
                let preview = build_preview(&[resolved.clone()]);
                assert!(!preview.tris.is_empty());
                for tri in &preview.tris {
                    let a = DVec3::from_array(tri.p[0].map(|v| v as f64));
                    let b = DVec3::from_array(tri.p[1].map(|v| v as f64));
                    let c = DVec3::from_array(tri.p[2].map(|v| v as f64));
                    let cross = (b - a).cross(c - a);
                    if cross.length_squared() > 1e-18 {
                        let n0 = DVec3::from_array(tri.n[0].map(|v| v as f64));
                        assert!(
                            cross.dot(n0) > 0.0,
                            "Revolve2D ({}, {deg}°) triangle winding disagrees with outward normal",
                            plane.label()
                        );
                    }
                }

                // Partial-sweep start & end cap classification must match analytical cap normals
                if deg == "180" {
                    let (_, _, w_ax) = workplane_basis(plane);
                    let start_pt = workplane_to_world(plane, DVec3::new(0.03, 0.025, 0.0));
                    assert_eq!(
                        classify_shape_boundary_bin(&resolved, start_pt, w_ax),
                        normal_to_bin(w_ax)
                    );
                    let end_pt = workplane_to_world(plane, DVec3::new(-0.03, 0.025, 0.0));
                    assert_eq!(
                        classify_shape_boundary_bin(&resolved, end_pt, w_ax),
                        normal_to_bin(w_ax)
                    );
                }
            }
        }

        // 2. Sloped XZ cone `0,0; 1,0; 0,2` revolved 360°: upward voxel step on sloped side
        // must classify into radial bins 0..3 (matching analytical preview), never bin 5 (+Z).
        let cone_rev = GeometryFeature {
            name: "斜圆锥旋转".into(),
            kind: GeometryKind::Revolve2D {
                polygon: "0,0; 1,0; 0,2".into(),
                angle_deg: "360".into(),
                plane: WorkPlane::XZ,
                fillet_radius: String::new(),
                segments: 24,
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let cone_res = resolve_single_feature(&cone_rev, 0, DVec3::ZERO, &params, 1).unwrap();
        let sloped_pt = DVec3::new(0.5, 0.0, 1.0);
        let bin = classify_shape_boundary_bin(&cone_res, sloped_pt, DVec3::Z);
        assert!(bin <= 3, "sloped cone voxel +Z step must map to radial bin 0..3, got {bin}");

        // 3. Diagonal thin rectangle (thickness ~0.00283m): r=0.02 must be rejected, r=0.001 accepted
        let diag_ext = GeometryFeature {
            name: "斜薄板".into(),
            kind: GeometryKind::Extrude2D {
                polygon: "0,0; 0.002,-0.002; 0.102,0.098; 0.1,0.1".into(),
                height: "0.1".into(),
                plane: WorkPlane::XY,
                fillet_radius: String::new(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let diag_bad = GeometryFeature {
            name: "斜薄板大圆角".into(),
            kind: GeometryKind::Fillet {
                source: Box::new(diag_ext.clone()),
                radius: "0.02".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        assert!(validate_feature(&diag_bad, &params, 1).is_err());
        let diag_ok = GeometryFeature {
            name: "斜薄板小圆角".into(),
            kind: GeometryKind::Fillet {
                source: Box::new(diag_ext),
                radius: "0.001".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        assert!(validate_feature(&diag_ok, &params, 1).is_ok());

        // 4. Concave L-shape (arm thickness 0.01m -> half-thickness 0.005m): r=0.015 rejected, r=0.003 accepted
        let l_ext = GeometryFeature {
            name: "L形拉伸".into(),
            kind: GeometryKind::Extrude2D {
                polygon: "0,0; 0.06,0; 0.06,0.01; 0.01,0.01; 0.01,0.06; 0,0.06".into(),
                height: "0.04".into(),
                plane: WorkPlane::XY,
                fillet_radius: String::new(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let l_bad = GeometryFeature {
            name: "L形过大圆角".into(),
            kind: GeometryKind::Fillet {
                source: Box::new(l_ext.clone()),
                radius: "0.015".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        assert!(validate_feature(&l_bad, &params, 1).is_err());
        let l_ok = GeometryFeature {
            name: "L形合理圆角".into(),
            kind: GeometryKind::Fillet {
                source: Box::new(l_ext),
                radius: "0.003".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        assert!(validate_feature(&l_ok, &params, 1).is_ok());

        // 5. Already 2D-filleted Extrude2D + 3D Fillet must not double-fillet the 12-segment chords
        let pre2d = GeometryFeature {
            name: "已圆角拉伸".into(),
            kind: GeometryKind::Extrude2D {
                polygon: "-0.02,-0.02; 0.02,-0.02; 0.02,0.02; -0.02,0.02".into(),
                height: "0.04".into(),
                plane: WorkPlane::XY,
                fillet_radius: "0.003".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let single_2d = validate_feature(&pre2d, &params, 1).unwrap();
        let single_count = match &single_2d.shape {
            Shape::Extrude2D { vertices, .. } => vertices.len(),
            _ => unreachable!(),
        };
        let filleted_3d = validate_feature(
            &GeometryFeature {
                name: "二次3D圆角".into(),
                kind: GeometryKind::Fillet {
                    source: Box::new(pre2d),
                    radius: "0.005".into(),
                },
                position: ["0".into(), "0".into(), "0".into()],
                material: 0,
            },
            &params,
            1,
        )
        .unwrap();
        let after_3d_count = match &filleted_3d.shape {
            Shape::Fillet { source, .. } => match &source.shape {
                Shape::Extrude2D { vertices, .. } => vertices.len(),
                _ => unreachable!(),
            },
            _ => unreachable!(),
        };
        assert_eq!(after_3d_count, single_count, "3D fillet must re-fillet raw_vertices once, not 12-seg chords");

        // 6. Mirror(Extrude2D) + 3D Fillet must validate and round longitudinal corners
        let sq = GeometryFeature {
            name: "方柱".into(),
            kind: GeometryKind::Extrude2D {
                polygon: "0.01,-0.02; 0.05,-0.02; 0.05,0.02; 0.01,0.02".into(),
                height: "0.04".into(),
                plane: WorkPlane::XY,
                fillet_radius: String::new(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let mir_fillet = validate_feature(
            &GeometryFeature {
                name: "镜像方柱圆角".into(),
                kind: GeometryKind::Fillet {
                    source: Box::new(GeometryFeature {
                        name: "镜像方柱".into(),
                        kind: GeometryKind::Mirror {
                            source: Box::new(sq),
                            axis: MirrorAxis::X,
                            offset: "0".into(),
                        },
                        position: ["0".into(), "0".into(), "0".into()],
                        material: 0,
                    }),
                    radius: "0.005".into(),
                },
                position: ["0".into(), "0".into(), "0".into()],
                material: 0,
            },
            &params,
            1,
        )
        .unwrap();
        assert!(shape_contains_point(&mir_fillet, DVec3::new(-0.03, 0.0, 0.0)));
        assert!(!shape_contains_point(&mir_fillet, DVec3::new(-0.0495, 0.0195, 0.0)));

        // 7. 90° partial-sweep Revolve2D end cap must classify to normal_to_bin(-u_ax) (distinct from w_ax)
        let rev90 = GeometryFeature {
            name: "rev_90".into(),
            kind: GeometryKind::Revolve2D {
                polygon: "0.02,0; 0.04,0; 0.04,0.05; 0.02,0.05".into(),
                angle_deg: "90".into(),
                plane: WorkPlane::XZ,
                fillet_radius: String::new(),
                segments: 16,
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let rev90_res = resolve_single_feature(&rev90, 0, DVec3::ZERO, &params, 1).unwrap();
        let (u_ax, _, w_ax) = workplane_basis(WorkPlane::XZ);
        let end90_pt = workplane_to_world(WorkPlane::XZ, DVec3::new(0.0, 0.025, -0.03));
        assert_eq!(
            classify_shape_boundary_bin(&rev90_res, end90_pt, -u_ax),
            normal_to_bin(-u_ax)
        );
        assert_ne!(normal_to_bin(-u_ax), normal_to_bin(w_ax));

        // 8. Equilateral triangle (12 mm sides, H=20 mm): adjacent edges must not trigger false
        // thickness rejection; 3 mm fillet is accepted, 3.5 mm is rejected.
        let tri_h = 0.012 * 0.8660254037844386;
        let tri_ext = GeometryFeature {
            name: "等边三角拉伸".into(),
            kind: GeometryKind::Extrude2D {
                polygon: format!("0,0; 0.012,0; 0.006,{tri_h:.9}"),
                height: "0.02".into(),
                plane: WorkPlane::XY,
                fillet_radius: String::new(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        let tri_ok = GeometryFeature {
            name: "三角3mm圆角".into(),
            kind: GeometryKind::Fillet { source: Box::new(tri_ext.clone()), radius: "0.003".into() },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        assert!(validate_feature(&tri_ok, &params, 1).is_ok());
        let tri_bad = GeometryFeature {
            name: "三角3.5mm圆角".into(),
            kind: GeometryKind::Fillet { source: Box::new(tri_ext), radius: "0.0035".into() },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        assert!(validate_feature(&tri_bad, &params, 1).is_err());

        // 9. 40x40 mm square (H=60 mm): 19 mm exceeds 0.45 setback clamp (18 mm) and must be
        // rejected so longitudinal & cap/Gmsh radii never diverge; 17 mm passes cleanly.
        let sq40 = GeometryFeature {
            name: "40mm方柱".into(),
            kind: GeometryKind::Extrude2D {
                polygon: "-0.02,-0.02; 0.02,-0.02; 0.02,0.02; -0.02,0.02".into(),
                height: "0.06".into(),
                plane: WorkPlane::XY,
                fillet_radius: String::new(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        };
        assert!(validate_feature(
            &GeometryFeature {
                name: "超夹紧圆角".into(),
                kind: GeometryKind::Fillet { source: Box::new(sq40.clone()), radius: "0.019".into() },
                position: ["0".into(), "0".into(), "0".into()],
                material: 0,
            },
            &params,
            1,
        ).is_err());
        assert!(validate_feature(
            &GeometryFeature {
                name: "17mm圆角".into(),
                kind: GeometryKind::Fillet { source: Box::new(sq40), radius: "0.017".into() },
                position: ["0".into(), "0".into(), "0".into()],
                material: 0,
            },
            &params,
            1,
        ).is_ok());

        // 10. Thin 40x40x4 mm box reports max_fillet_radius = 0.002 m so scaled default (0.5 mm) validates.
        let thin_box = GeometryFeature::box_feature("薄板", "0.04", "0.04", "0.004", 0);
        let thin_res = validate_feature(&thin_box, &params, 1).unwrap();
        let lim = max_fillet_radius(&thin_res.shape).unwrap();
        assert!((lim - 0.002).abs() < 1e-9);
        assert!(validate_feature(
            &GeometryFeature {
                name: "薄板默认圆角".into(),
                kind: GeometryKind::Fillet {
                    source: Box::new(thin_box),
                    radius: format!("{}", (0.003_f64).min(lim * 0.25)),
                },
                position: ["0".into(), "0".into(), "0".into()],
                material: 0,
            },
            &params,
            1,
        ).is_ok());
    }
}
