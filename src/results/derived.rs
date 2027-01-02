//! Derived-value evaluation (volume/surface integrals, fluxes, point probes, CSV export).

use super::*;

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

pub(super) fn derived_unit(kind: DerivedValueKind, physics: PhysicsKind) -> String {
    match kind {
        DerivedValueKind::VolumeIntegral => format!("{}·m³", physics.unit()),
        DerivedValueKind::SurfaceIntegral => format!("{}·m²", physics.unit()),
        DerivedValueKind::SurfaceFluxIntegral => physics.flux_unit().to_owned(),
        _ => physics.unit().to_owned(),
    }
}

pub(super) fn derived_scope_label(def: &DerivedValueDef, mesh: &MeshData) -> String {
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

pub(super) fn parse_material_diffusivities(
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

pub(super) fn eval_material_diffusivity_at(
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
pub(super) fn internal_interface_overlaps(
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

pub(super) fn poly_signed_area_2d(poly: &[[f64; 2]]) -> f64 {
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

pub(super) fn clip_poly_halfplane_2d(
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
/// Clip triangle `tri` against coplanar contact polygons `polys` and return each exposed
/// sub-triangle as `(bary_a, bary_b, bary_c, sub_area)` relative to `tri`.
fn exposed_subtriangles(
    tri: [DVec3; 3],
    area: f64,
    polys: &[Vec<DVec3>],
) -> Option<Vec<([f64; 3], [f64; 3], [f64; 3], f64)>> {
    if polys.is_empty() {
        return Some(vec![([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], area)]);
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
    let bary_2d = |q: [f64; 2]| -> [f64; 3] {
        triangle_barycentric(from_2d(q), tri[0], tri[1], tri[2]).unwrap_or([1.0 / 3.0; 3])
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
    let mut sub_tris = Vec::new();
    let mut exposed_raw_area = 0.0;
    for piece in &exposed_pieces {
        if piece.len() < 3 {
            continue;
        }
        let q0 = piece[0];
        let b0 = bary_2d(q0);
        for k in 1..piece.len() - 1 {
            let q1 = piece[k];
            let q2 = piece[k + 1];
            let da = 0.5 * ((q1[0] - q0[0]) * (q2[1] - q0[1]) - (q2[0] - q0[0]) * (q1[1] - q0[1])).abs();
            if da < 1e-26 || !da.is_finite() {
                continue;
            }
            exposed_raw_area += da;
            sub_tris.push((b0, bary_2d(q1), bary_2d(q2), da));
        }
    }
    if exposed_raw_area <= 1e-10 * area || sub_tris.is_empty() {
        None
    } else {
        Some(sub_tris)
    }
}

pub(super) fn exposed_triangle_contribution(
    tri: [DVec3; 3],
    u: [f64; 3],
    area: f64,
    polys: &[Vec<DVec3>],
    _tol: f64,
    axi_scale: Option<f64>,
) -> Result<Option<(f64, f64, f64, f64)>, String> {
    let Some(sub_tris) = exposed_subtriangles(tri, area, polys) else {
        return Ok(None);
    };
    let r_tri = [tri[0].x.max(0.0), tri[1].x.max(0.0), tri[2].x.max(0.0)];
    let eval_lin = |b: [f64; 3], v: [f64; 3]| b[0] * v[0] + b[1] * v[1] + b[2] * v[2];
    let mut exposed_area = 0.0f64;
    let mut exposed_int = 0.0f64;
    let mut smin = f64::INFINITY;
    let mut smax = f64::NEG_INFINITY;
    for &(b0, b1, b2, da) in &sub_tris {
        let u0 = eval_lin(b0, u);
        let u1 = eval_lin(b1, u);
        let u2 = eval_lin(b2, u);
        if !u0.is_finite() || !u1.is_finite() || !u2.is_finite() {
            return Err("选定边界内存在非有限场值".to_owned());
        }
        smin = smin.min(u0).min(u1).min(u2);
        smax = smax.max(u0).max(u1).max(u2);
        if let Some(scale) = axi_scale {
            let r0 = eval_lin(b0, r_tri).max(0.0);
            let r1 = eval_lin(b1, r_tri).max(0.0);
            let r2 = eval_lin(b2, r_tri).max(0.0);
            let r_sum = r0 + r1 + r2;
            exposed_area += da * (r_sum / 3.0) * scale;
            exposed_int += scale * (da / 12.0) * (u0 * (r0 + r_sum) + u1 * (r1 + r_sum) + u2 * (r2 + r_sum));
        } else {
            exposed_area += da;
            exposed_int += ((u0 + u1 + u2) / 3.0) * da;
        }
    }
    if exposed_area <= 1e-26 {
        return Ok(None);
    }
    if !smin.is_finite() || !smax.is_finite() {
        return Err("选定边界内存在非有限场值".to_owned());
    }
    Ok(Some((exposed_area, exposed_int, smin, smax)))
}

/// Diagnostic message prefix used when a valid conditional filter matches 0 entities.
pub const EMPTY_FILTER_HIT_PREFIX: &str = "条件过滤命中为空";

pub(super) type DerivedEvalTuple = (Option<f64>, Option<f64>, Option<String>);

pub(super) struct DerivedFluxContext<'a> {
    project: &'a Project,
    face_parent: &'a HashMap<[u32; 3], usize>,
    face_normals: &'a [Option<DVec3>],
    internal_overlaps: &'a [Vec<Vec<DVec3>>],
    parsed_materials: &'a [Result<(String, expr::Expr), String>],
    untagged_external_multi_domain: bool,
    axisymmetric: bool,
}

fn axisymmetric_inv_ty(mesh: &MeshData) -> Result<f64, String> {
    let y_min = mesh.bbox.min.y;
    let y_max = mesh.bbox.max.y;
    let ty = y_max - y_min;
    if !(ty > 1e-12 && ty.is_finite()) {
        return Err("2D 轴对称网格的 Y 方向厚度无效，无法计算 2πr 旋转测度".to_owned());
    }
    if mesh.domains.len() > 1 {
        let n_dom = mesh.domains.len();
        let mut dom_min = vec![f64::INFINITY; n_dom];
        let mut dom_max = vec![f64::NEG_INFINITY; n_dom];
        for (ti, tet) in mesh.tets.iter().enumerate() {
            let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
            if dom >= n_dom {
                continue;
            }
            for &ni in tet {
                let y = mesh.nodes[ni as usize][1];
                dom_min[dom] = dom_min[dom].min(y);
                dom_max[dom] = dom_max[dom].max(y);
            }
        }
        let tol = (1e-4 * ty).max(1e-9);
        for d in 0..n_dom {
            if !dom_min[d].is_finite() || !dom_max[d].is_finite() {
                continue;
            }
            if (dom_min[d] - y_min).abs() > tol || (dom_max[d] - y_max).abs() > tol {
                return Err(
                    "2D 轴对称多域网格各域的 Y 方向拉伸区间不一致，无法使用统一 2πr/t_y 旋转测度（请确保所有域具有相同的 Y 坐标范围）"
                        .to_owned(),
                );
            }
        }
    }
    Ok(std::f64::consts::TAU / ty)
}

pub(super) fn eval_derived_volume(
    def: &DerivedValueDef,
    mesh: &MeshData,
    values: &[f64],
    untagged_external_multi_domain: bool,
    axisymmetric: bool,
    tet_mask: Option<&[bool]>,
) -> DerivedEvalTuple {
    if def.domain.is_some() && untagged_external_multi_domain {
        return (
            None,
            None,
            Some("外部求解器返回的替换网格未保留多域映射，无法按单个域统计（请切换为“全部域”）".to_owned()),
        );
    }
    let inv_ty = if axisymmetric {
        match axisymmetric_inv_ty(mesh) {
            Ok(v) => Some(v),
            Err(e) => return (None, None, Some(e)),
        }
    } else {
        None
    };
    let mut vol_sum = 0.0f64;
    let mut int_sum = 0.0f64;
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    let mut count = 0usize;
    let mut candidates = 0usize;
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
        candidates += 1;
        if tet_mask.is_some_and(|m| !m.get(ti).copied().unwrap_or(false)) {
            continue;
        }
        let u = [
            values[tet[0] as usize],
            values[tet[1] as usize],
            values[tet[2] as usize],
            values[tet[3] as usize],
        ];
        if !u.iter().all(|v| v.is_finite()) {
            return (None, None, Some("选定域内存在非有限场值".to_owned()));
        }
        if let Some(scale) = inv_ty {
            let r = [p0.x.max(0.0), p1.x.max(0.0), p2.x.max(0.0), p3.x.max(0.0)];
            let r_sum = r[0] + r[1] + r[2] + r[3];
            vol_sum += vol * (0.25 * r_sum) * scale;
            let weighted_u = u[0] * (r[0] + r_sum)
                + u[1] * (r[1] + r_sum)
                + u[2] * (r[2] + r_sum)
                + u[3] * (r[3] + r_sum);
            int_sum += scale * (vol / 20.0) * weighted_u;
        } else {
            vol_sum += vol;
            int_sum += 0.25 * (u[0] + u[1] + u[2] + u[3]) * vol;
        }
        for &uv in &u {
            vmin = vmin.min(uv);
            vmax = vmax.max(uv);
        }
        count += 1;
    }
    if count == 0 || vol_sum <= 0.0 {
        if tet_mask.is_some() && candidates > 0 {
            return (
                None,
                Some(0.0),
                Some(format!("{EMPTY_FILTER_HIT_PREFIX}（0 个有效单元满足过滤条件）")),
            );
        }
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

pub(super) fn eval_derived_surface(
    def: &DerivedValueDef,
    mesh: &MeshData,
    values: &[f64],
    face_normals: &[Option<DVec3>],
    internal_overlaps: &[Vec<Vec<DVec3>>],
    axisymmetric: bool,
    face_mask: Option<&[bool]>,
) -> DerivedEvalTuple {
    let inv_ty = if axisymmetric {
        match axisymmetric_inv_ty(mesh) {
            Ok(v) => Some(v),
            Err(e) => return (None, None, Some(e)),
        }
    } else {
        None
    };
    let mut area_sum = 0.0f64;
    let mut int_sum = 0.0f64;
    let mut smin = f64::INFINITY;
    let mut smax = f64::NEG_INFINITY;
    let mut count = 0usize;
    let mut candidates = 0usize;
    let mut skipped_slab_faces = 0usize;
    for (fi, face) in mesh.boundary_faces.iter().enumerate() {
        if def.boundary.is_some_and(|target| face.boundary_id != target) {
            continue;
        }
        if axisymmetric
            && face_normals
                .get(fi)
                .copied()
                .flatten()
                .is_some_and(|n| n.y.abs() > 0.5)
        {
            skipped_slab_faces += 1;
            continue;
        }
        let p0 = mesh.node_vec(face.tri[0]);
        let p1 = mesh.node_vec(face.tri[1]);
        let p2 = mesh.node_vec(face.tri[2]);
        let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
        if area < 1e-26 || !area.is_finite() {
            continue;
        }
        candidates += 1;
        if face_mask.is_some_and(|m| !m.get(fi).copied().unwrap_or(false)) {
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
        let (exp_area, exp_int, fmin, fmax) = match exposed_triangle_contribution(
            [p0, p1, p2],
            u,
            area,
            polys,
            mesh.contact_tol,
            inv_ty,
        ) {
            Ok(Some(v)) => v,
            Ok(None) => continue,
            Err(e) => return (None, None, Some(e)),
        };
        area_sum += exp_area;
        int_sum += exp_int;
        smin = smin.min(fmin);
        smax = smax.max(fmax);
        count += 1;
    }
    if count == 0 || area_sum <= 0.0 {
        if face_mask.is_some() && candidates > 0 {
            return (
                None,
                Some(0.0),
                Some(format!("{EMPTY_FILTER_HIT_PREFIX}（0 个有效边界面满足过滤条件）")),
            );
        }
        let msg = if axisymmetric && skipped_slab_faces > 0 && def.boundary.is_some() {
            "选定边界为 2D 轴对称虚拟截面（±Y 平面），不参与 2πr 旋转边界积分"
        } else {
            "选定边界内没有有效面片"
        };
        return (None, None, Some(msg.to_owned()));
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

#[allow(clippy::too_many_arguments)]
fn eval_tet_elastic_and_thermal(
    formulation: crate::model::SolidFormulation,
    mesh: &MeshData,
    case: &CaseSolution,
    mat_exprs: &[(expr::Expr, expr::Expr)],
    thermal_ctx: Option<(&[f64], f64, &[expr::Expr])>,
    params: &HashMap<String, f64>,
    ti: usize,
) -> Result<([[f64; 6]; 6], f64), String> {
    let tet = mesh.tets[ti];
    let centroid = (mesh.node_vec(tet[0])
        + mesh.node_vec(tet[1])
        + mesh.node_vec(tet[2])
        + mesh.node_vec(tet[3]))
        * 0.25;
    let (_, mut d_mat) = crate::fem::eval_tet_elasticity_with_formulation(
        formulation,
        mesh,
        &case.features,
        mat_exprs,
        params,
        ti,
        centroid,
    )?;
    if let Some(scales) = case.result.topology_elem_scale.as_deref() {
        let s = scales[ti];
        for row in &mut d_mat {
            for cell in row.iter_mut() {
                *cell *= s;
            }
        }
    }
    let eps_th = if let Some((temp, t_ref, alpha_exprs)) = thermal_ctx {
        crate::fem::eval_tet_thermal_strain(
            mesh,
            &case.features,
            alpha_exprs,
            params,
            ti,
            tet,
            centroid,
            temp,
            t_ref,
        )?
    } else {
        0.0
    };
    Ok((d_mat, eps_th))
}

#[allow(clippy::too_many_arguments)]
fn eval_solid_face_normal_traction(
    formulation: crate::model::SolidFormulation,
    mesh: &MeshData,
    case: &CaseSolution,
    mat_exprs: &[(expr::Expr, expr::Expr)],
    thermal_ctx: Option<(&[f64], f64, &[expr::Expr])>,
    disp: &[[f64; 3]],
    params: &HashMap<String, f64>,
    ti: usize,
    outward: DVec3,
) -> Result<Option<f64>, String> {
    let (d_mat, eps_th) =
        eval_tet_elastic_and_thermal(formulation, mesh, case, mat_exprs, thermal_ctx, params, ti)?;
    let Some((_, s)) = crate::fem::tet_stress_voigt_for_formulation(
        formulation,
        mesh,
        disp,
        mesh.tets[ti],
        &d_mat,
        eps_th,
    ) else {
        return Ok(None);
    };
    Ok(Some(crate::fem::p2::voigt_normal_traction(s, outward)))
}

fn eval_scalar_face_normal_flux(
    ctx: &DerivedFluxContext<'_>,
    case: &CaseSolution,
    mesh: &MeshData,
    values: &[f64],
    params: &HashMap<String, f64>,
    ti: usize,
    outward: DVec3,
) -> Result<Option<f64>, String> {
    let Some((centroid, _vol, grad_u)) = tet_grad_vol_centroid(mesh, values, mesh.tets[ti]) else {
        return Ok(None);
    };
    let coeff = tet_diffusivity(ctx.project, case, ctx.parsed_materials, params, ti, centroid)?;
    Ok(Some(-coeff * grad_u.dot(outward)))
}

pub(super) fn eval_derived_surface_flux(
    def: &DerivedValueDef,
    case: &CaseSolution,
    params: &HashMap<String, f64>,
    ctx: &DerivedFluxContext<'_>,
    face_mask: Option<&[bool]>,
) -> DerivedEvalTuple {
    if ctx.untagged_external_multi_domain {
        return (
            None,
            None,
            Some("外部求解器返回的替换网格未保留多域材料映射，无法计算多域法向通量积分".to_owned()),
        );
    }
    let mesh = case.mesh.as_ref();
    let inv_ty = if ctx.axisymmetric {
        match axisymmetric_inv_ty(mesh) {
            Ok(v) => Some(v),
            Err(e) => return (None, None, Some(e)),
        }
    } else {
        None
    };
    let values = &case.result.values;
    let solid_formulation = ctx.project.physics.solid.formulation;
    let is_yielded_plastic = case
        .result
        .plastic_strain
        .as_deref()
        .is_some_and(|ep| ep.iter().any(|&v| v.abs() > 1e-12));
    // Axisymmetric2D J2 stores 2πr volume-averaged element stress, which cannot be extrapolated to
    // curved radial boundaries (R_i != r_centroid). Only use element_stress_voigt on Cartesian P1.
    let elem_stress_voigt = if case.physics.is_structural()
        && solid_formulation != crate::model::SolidFormulation::Axisymmetric2D
    {
        case.result
            .element_stress_voigt
            .as_deref()
            .filter(|v| v.len() == mesh.tets.len())
    } else {
        None
    };
    let mut p2_ctx: Option<(crate::fem::p2::P2Mesh, &[[f64; 3]])> = None;
    let solid_mats = if case.physics.is_structural() {
        if case.result.topology_density.is_some()
            && case
                .result
                .topology_elem_scale
                .as_deref()
                .is_none_or(|s| s.len() != mesh.tets.len())
        {
            return (
                None,
                None,
                Some("拓扑优化结果缺少逐单元 SIMP 刚度惩罚系数，暂不支持计算边界面法向合力".to_owned()),
            );
        }
        if is_yielded_plastic && elem_stress_voigt.is_none() {
            let msg = if solid_formulation == crate::model::SolidFormulation::Axisymmetric2D {
                "轴对称弹塑性结果已发生屈服，体高斯点平均应力无法外推至径向边界面，暂不支持边界面法向合力积分（请参考节点 von Mises 应力与等效塑性应变）"
            } else {
                "外部弹塑性结果已发生屈服且缺少收敛单元应力张量，暂不支持基于线弹性本构重构边界面法向合力"
            };
            return (None, None, Some(msg.to_owned()));
        }
        if case.result.is_p2 && elem_stress_voigt.is_none() {
            let Some(p2_disp) = case.result.p2_displacement.as_deref() else {
                return (
                    None,
                    None,
                    Some("该二阶 P2 结果缺少完整边中点位移场（如外部求解器或模态/频域结果），暂不支持边界面法向合力积分".to_owned()),
                );
            };
            let p2_mesh = crate::fem::p2::P2Mesh::from_mesh(mesh);
            if p2_disp.len() != p2_mesh.nodes.len() {
                return (
                    None,
                    None,
                    Some(format!(
                        "P2 位移场节点数 ({}) 与网格 P2 节点数 ({}) 不匹配",
                        p2_disp.len(),
                        p2_mesh.nodes.len()
                    )),
                );
            }
            p2_ctx = Some((p2_mesh, p2_disp));
        }
        if elem_stress_voigt.is_none() && p2_ctx.is_none() && case.result.displacement.is_none() {
            return (None, None, Some("缺少节点位移矢量场，无法计算面法向合力".to_owned()));
        }
        if elem_stress_voigt.is_some() {
            None
        } else {
            match crate::fem::parse_solid_materials(ctx.project) {
                Ok(m) => Some(m),
                Err(e) => return (None, None, Some(e)),
            }
        }
    } else {
        None
    };
    let thermal_ctx = if case.physics.is_structural() && elem_stress_voigt.is_none() {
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
    let formulation = ctx.project.physics.solid.formulation;
    let mut area_sum = 0.0f64;
    let mut flux_sum = 0.0f64;
    let mut count = 0usize;
    let mut candidates = 0usize;
    let mut skipped_slab_faces = 0usize;
    for (fi, face) in mesh.boundary_faces.iter().enumerate() {
        if def.boundary.is_some_and(|target| face.boundary_id != target) {
            continue;
        }
        let Some(outward) = ctx.face_normals.get(fi).copied().flatten() else {
            continue;
        };
        if ctx.axisymmetric && outward.y.abs() > 0.5 {
            skipped_slab_faces += 1;
            continue;
        }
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
        candidates += 1;
        if face_mask.is_some_and(|m| !m.get(fi).copied().unwrap_or(false)) {
            continue;
        }
        let polys: &[Vec<DVec3>] = if def.boundary.is_none() {
            ctx.internal_overlaps.get(fi).map(Vec::as_slice).unwrap_or(&[])
        } else {
            &[]
        };
        // Path 1: Nonlinear constitutive converged stress tensor (Cartesian P1 J2 elastoplasticity)
        if let Some(elem_sig) = elem_stress_voigt {
            let eff_area = match exposed_triangle_contribution(
                [p0, p1, p2], [0.0; 3], raw_area, polys, mesh.contact_tol, inv_ty,
            ) {
                Ok(Some((a, ..))) => a,
                Ok(None) => continue,
                Err(e) => return (None, None, Some(e)),
            };
            let density = crate::fem::p2::voigt_normal_traction(elem_sig[ti], outward);
            flux_sum += density * eff_area;
            area_sum += eff_area;
            count += 1;
            continue;
        }
        let th_ref = thermal_ctx.as_ref().map(|(t, tr, a)| (t.as_slice(), *tr, a.as_slice()));
        // Path 2: Exact face traction integration for quadratic P2 (tet10) and Axisymmetric2D P1 / below-yield J2
        if let Some(mat_exprs) = solid_mats.as_deref() {
            if p2_ctx.is_some() || inv_ty.is_some() {
                let (d_mat, eps_th) = match eval_tet_elastic_and_thermal(
                    formulation, mesh, case, mat_exprs, th_ref, params, ti,
                ) {
                    Ok(v) => v,
                    Err(e) => return (None, None, Some(e)),
                };
                if let Some(scale) = inv_ty {
                    let Some(sub_tris) = exposed_subtriangles([p0, p1, p2], raw_area, polys) else {
                        continue;
                    };
                    let axi_res = if let Some((ref p2_mesh, p2_disp)) = p2_ctx {
                        crate::fem::p2::p2_tet_face_axi_normal_traction_integral(
                            mesh, p2_mesh, p2_disp, ti, face.tri, &sub_tris, scale, &d_mat, eps_th, outward,
                        )
                    } else {
                        let disp = case.result.displacement.as_deref().unwrap();
                        crate::fem::p2::p1_tet_face_axi_normal_traction_integral(
                            mesh, disp, ti, face.tri, &sub_tris, scale, &d_mat, eps_th, outward,
                        )
                    };
                    let Some((eff_area, face_int)) = axi_res else {
                        continue;
                    };
                    flux_sum += face_int;
                    area_sum += eff_area;
                    count += 1;
                    continue;
                }
                if let Some((ref p2_mesh, p2_disp)) = p2_ctx {
                    let Some(tn_corners) = crate::fem::p2::p2_tet_face_normal_traction_corners(
                        formulation, mesh, p2_mesh, p2_disp, ti, face.tri, &d_mat, eps_th, outward,
                    ) else {
                        continue;
                    };
                    let (eff_area, eff_int) = match exposed_triangle_contribution(
                        [p0, p1, p2], tn_corners, raw_area, polys, mesh.contact_tol, None,
                    ) {
                        Ok(Some((a, i, ..))) => (a, i),
                        Ok(None) => continue,
                        Err(e) => return (None, None, Some(e)),
                    };
                    flux_sum += eff_int;
                    area_sum += eff_area;
                    count += 1;
                    continue;
                }
            }
        }
        let eff_area = match exposed_triangle_contribution(
            [p0, p1, p2], [0.0; 3], raw_area, polys, mesh.contact_tol, inv_ty,
        ) {
            Ok(Some((a, ..))) => a,
            Ok(None) => continue,
            Err(e) => return (None, None, Some(e)),
        };
        let density = if let Some(mat_exprs) = solid_mats.as_deref() {
            let disp = case.result.displacement.as_deref().unwrap();
            match eval_solid_face_normal_traction(
                formulation,
                mesh,
                case,
                mat_exprs,
                th_ref,
                disp,
                params,
                ti,
                outward,
            ) {
                Ok(Some(v)) => v,
                Ok(None) => continue,
                Err(e) => return (None, None, Some(e)),
            }
        } else if case.physics == PhysicsKind::LaminarFlow {
            if let Some(vel) = case.result.velocity.as_deref() {
                let u_avg = (DVec3::from_array(vel[face.tri[0] as usize])
                    + DVec3::from_array(vel[face.tri[1] as usize])
                    + DVec3::from_array(vel[face.tri[2] as usize]))
                    / 3.0;
                u_avg.dot(outward)
            } else {
                match eval_scalar_face_normal_flux(ctx, case, mesh, values, params, ti, outward) {
                    Ok(Some(v)) => v,
                    Ok(None) => continue,
                    Err(e) => return (None, None, Some(e)),
                }
            }
        } else {
            match eval_scalar_face_normal_flux(ctx, case, mesh, values, params, ti, outward) {
                Ok(Some(v)) => v,
                Ok(None) => continue,
                Err(e) => return (None, None, Some(e)),
            }
        };
        flux_sum += density * eff_area;
        area_sum += eff_area;
        count += 1;
    }
    if count == 0 || area_sum <= 0.0 {
        if face_mask.is_some() && candidates > 0 {
            (
                None,
                Some(0.0),
                Some(format!("{EMPTY_FILTER_HIT_PREFIX}（0 个有效边界面满足过滤条件）")),
            )
        } else {
            let msg = if ctx.axisymmetric && skipped_slab_faces > 0 && def.boundary.is_some() {
                "选定边界为 2D 轴对称虚拟截面（±Y 平面），不参与 2πr 旋转边界通量/合力积分"
            } else {
                "选定边界内没有有效面片"
            };
            (None, None, Some(msg.to_owned()))
        }
    } else if flux_sum.is_finite() {
        (Some(flux_sum), Some(area_sum), None)
    } else {
        (None, Some(area_sum), Some("通量积分结果非有限数值".to_owned()))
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

    let axisymmetric = if physics.is_structural() {
        project.physics.solid.formulation == crate::model::SolidFormulation::Axisymmetric2D
    } else if matches!(physics, PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating) {
        project.physics.heat.axisymmetric
    } else {
        false
    };
    let needs_flux = defs.iter().any(|d| d.kind == DerivedValueKind::SurfaceFluxIntegral);
    let needs_surface = defs.iter().any(|d| d.kind.is_surface());
    let needs_all_exterior_surface = defs.iter().any(|d| d.kind.is_surface() && d.boundary.is_none());
    let active_pairs = if needs_all_exterior_surface {
        project.active_identity_pairs(&mesh.identity_pairs)
    } else {
        Vec::new()
    };
    let untagged_external_multi_domain =
        case.stats.external && case.features.len() > 1 && mesh.domains.len() != case.features.len();

    let face_normals = if needs_flux || !active_pairs.is_empty() || (axisymmetric && needs_surface) {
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
        axisymmetric,
    };

    let mut out = Vec::with_capacity(defs.len());
    for def in defs {
        let custom_expr = def
            .expression
            .as_deref()
            .map(str::trim)
            .filter(|e| !e.is_empty());
        let unit = if custom_expr.is_some() {
            def.custom_unit.trim().to_owned()
        } else {
            derived_unit(def.kind, physics)
        };
        let scope_label = derived_scope_label(def, mesh);
        let name = if def.name.trim().is_empty() {
            def.kind.label().to_owned()
        } else {
            def.name.trim().to_owned()
        };
        let eval = if values.len() != mesh.nodes.len() {
            (None, None, Some("结果数组长度与网格节点数不匹配".to_owned()))
        } else if custom_expr.is_some() && def.kind == DerivedValueKind::SurfaceFluxIntegral {
            (
                None,
                None,
                Some("边界法向通量积分不支持自定义标量表达式，请改用「边界面积分」".to_owned()),
            )
        } else {
            let mut filter_eval = if def.filter_enabled {
                let f_trimmed = def.filter_expr.trim();
                if f_trimmed.is_empty() {
                    Err("已启用条件过滤，但过滤表达式为空".to_owned())
                } else {
                    super::fields::PointExpressionEvaluator::new(case, project, params, f_trimmed)
                        .map(Some)
                        .map_err(|e| format!("条件过滤表达式错误: {e}"))
                }
            } else {
                Ok(None)
            };
            match &mut filter_eval {
                Err(e) => (None, None, Some(e.clone())),
                Ok(f_opt) => match def.kind {
                    DerivedValueKind::PointProbe => {
                        let labels = ["x", "y", "z"];
                        let mut xyz = [0.0f64; 3];
                        let mut coord_err = None;
                        for k in 0..3 {
                            match expr::eval(&def.point[k], params) {
                                Ok(v) => xyz[k] = v,
                                Err(e) => {
                                    coord_err = Some(format!("探针坐标 {}: {e}", labels[k]));
                                    break;
                                }
                            }
                        }
                        if let Some(err) = coord_err {
                            (None, None, Some(err))
                        } else {
                            let pt = DVec3::new(xyz[0], xyz[1], xyz[2]);
                            let mut filter_pass = Ok(true);
                            if let Some(fe) = f_opt.as_mut() {
                                filter_pass = match fe.eval_at(pt) {
                                    Ok(Some(v)) => Ok(v != 0.0),
                                    Ok(None) => Err((None, None, Some("探针点位于几何域之外".to_owned()))),
                                    Err(e) => Err((None, None, Some(format!("条件过滤表达式错误: {e}")))),
                                };
                            }
                            match filter_pass {
                                Err(res) => res,
                                Ok(false) => (
                                    None,
                                    None,
                                    Some(format!("{EMPTY_FILTER_HIT_PREFIX}（探针点不满足过滤条件）")),
                                ),
                                Ok(true) => {
                                    if let Some(expr_str) = custom_expr {
                                        match super::evaluate_point_expression(case, project, params, expr_str, pt) {
                                            Ok(Some(v)) => (Some(v), None, None),
                                            Ok(None) => (None, None, Some("探针点位于几何域之外".to_owned())),
                                            Err(e) => (None, None, Some(e)),
                                        }
                                    } else {
                                        match mesh.interpolate(values, pt) {
                                            Some(v) => (Some(v), None, None),
                                            None => (None, None, Some("探针点位于几何域之外".to_owned())),
                                        }
                                    }
                                }
                            }
                        }
                    }
                    DerivedValueKind::VolumeAverage
                    | DerivedValueKind::VolumeIntegral
                    | DerivedValueKind::VolumeMax
                    | DerivedValueKind::VolumeMin => {
                        let tet_mask_res: Result<Option<Vec<bool>>, DerivedEvalTuple> =
                            if def.domain.is_some() && untagged_external_multi_domain {
                                Err((
                                    None,
                                    None,
                                    Some("外部求解器返回的替换网格未保留多域映射，无法按单个域统计（请切换为“全部域”）".to_owned()),
                                ))
                            } else if axisymmetric && axisymmetric_inv_ty(mesh).is_err() {
                                Err((None, None, Some(axisymmetric_inv_ty(mesh).unwrap_err())))
                            } else if let Some(fe) = f_opt.as_mut() {
                                let mut tmask = vec![false; mesh.tets.len()];
                                let mut candidates = 0usize;
                                let mut matched = 0usize;
                                let mut err_tuple = None;
                                for (ti, &tet) in mesh.tets.iter().enumerate() {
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
                                    candidates += 1;
                                    let c = (p0 + p1 + p2 + p3) * 0.25;
                                    match fe.eval_at_weighted(c, &tet, &[0.25; 4]) {
                                        Ok(v) if v != 0.0 => {
                                            tmask[ti] = true;
                                            matched += 1;
                                        }
                                        Ok(_) => {}
                                        Err(e) => {
                                            err_tuple = Some((None, None, Some(format!("条件过滤表达式错误: {e}"))));
                                            break;
                                        }
                                    }
                                }
                                if let Some(err) = err_tuple {
                                    Err(err)
                                } else if candidates == 0 {
                                    if let Err(e) = fe.validate_on_representative_point() {
                                        Err((None, None, Some(format!("条件过滤表达式错误: {e}"))))
                                    } else {
                                        Err((None, None, Some("选定域内没有有效单元".to_owned())))
                                    }
                                } else if matched == 0 {
                                    Err((
                                        None,
                                        Some(0.0),
                                        Some(format!("{EMPTY_FILTER_HIT_PREFIX}（0 个单元满足过滤条件）")),
                                    ))
                                } else {
                                    Ok(Some(tmask))
                                }
                            } else {
                                Ok(None)
                            };
                        match tet_mask_res {
                            Err(res) => res,
                            Ok(tet_mask) => {
                                if let Some(expr_str) = custom_expr {
                                    let mut nmask = vec![false; mesh.nodes.len()];
                                    for (ti, &tet) in mesh.tets.iter().enumerate() {
                                        if tet_mask.as_ref().is_some_and(|m| !m[ti]) {
                                            continue;
                                        }
                                        let dom = mesh.tet_domain.get(ti).copied().unwrap_or(0) as usize;
                                        if def.domain.is_none_or(|target| dom == target) {
                                            for ni in tet {
                                                if let Some(slot) = nmask.get_mut(ni as usize) {
                                                    *slot = true;
                                                }
                                            }
                                        }
                                    }
                                    match super::evaluate_nodal_expression_subset(
                                        case,
                                        project,
                                        params,
                                        expr_str,
                                        Some(&nmask),
                                    ) {
                                        Ok(expr_vals) => eval_derived_volume(
                                            def,
                                            mesh,
                                            &expr_vals,
                                            untagged_external_multi_domain,
                                            axisymmetric,
                                            tet_mask.as_deref(),
                                        ),
                                        Err(e) => (None, None, Some(e)),
                                    }
                                } else {
                                    eval_derived_volume(
                                        def,
                                        mesh,
                                        values,
                                        untagged_external_multi_domain,
                                        axisymmetric,
                                        tet_mask.as_deref(),
                                    )
                                }
                            }
                        }
                    }
                    DerivedValueKind::SurfaceAverage
                    | DerivedValueKind::SurfaceIntegral
                    | DerivedValueKind::SurfaceMax
                    | DerivedValueKind::SurfaceMin
                    | DerivedValueKind::SurfaceFluxIntegral => {
                        let face_mask_res: Result<Option<Vec<bool>>, DerivedEvalTuple> =
                            if axisymmetric && axisymmetric_inv_ty(mesh).is_err() {
                                Err((None, None, Some(axisymmetric_inv_ty(mesh).unwrap_err())))
                            } else if let Some(fe) = f_opt.as_mut() {
                                let mut fmask = vec![false; mesh.boundary_faces.len()];
                                let mut candidates = 0usize;
                                let mut skipped_slab_faces = 0usize;
                                let mut matched = 0usize;
                                let mut err_tuple = None;
                                for (fi, face) in mesh.boundary_faces.iter().enumerate() {
                                    if def.boundary.is_some_and(|target| face.boundary_id != target) {
                                        continue;
                                    }
                                    if axisymmetric
                                        && face_normals
                                            .get(fi)
                                            .copied()
                                            .flatten()
                                            .is_some_and(|n| n.y.abs() > 0.5)
                                    {
                                        skipped_slab_faces += 1;
                                        continue;
                                    }
                                    let p0 = mesh.node_vec(face.tri[0]);
                                    let p1 = mesh.node_vec(face.tri[1]);
                                    let p2 = mesh.node_vec(face.tri[2]);
                                    let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
                                    if area < 1e-26 || !area.is_finite() {
                                        continue;
                                    }
                                    if def.boundary.is_none() {
                                        let polys = internal_overlaps
                                            .get(fi)
                                            .map(Vec::as_slice)
                                            .unwrap_or(&[]);
                                        if !polys.is_empty()
                                            && exposed_subtriangles([p0, p1, p2], area, polys).is_none()
                                        {
                                            continue;
                                        }
                                    }
                                    candidates += 1;
                                    let c = (p0 + p1 + p2) / 3.0;
                                    // Evaluate directly on the face's 3 nodes to guarantee side
                                    // isolation on touching FormAssembly interfaces and avoid
                                    // thin-tet spatial locate misses.
                                    match fe.eval_at_weighted(c, &face.tri, &[1.0 / 3.0; 3]) {
                                        Ok(v) if v != 0.0 => {
                                            fmask[fi] = true;
                                            matched += 1;
                                        }
                                        Ok(_) => {}
                                        Err(e) => {
                                            err_tuple = Some((None, None, Some(format!("条件过滤表达式错误: {e}"))));
                                            break;
                                        }
                                    }
                                }
                                if let Some(err) = err_tuple {
                                    Err(err)
                                } else if candidates == 0 {
                                    if let Err(e) = fe.validate_on_representative_point() {
                                        Err((None, None, Some(format!("条件过滤表达式错误: {e}"))))
                                    } else {
                                        let msg = if axisymmetric
                                            && skipped_slab_faces > 0
                                            && def.boundary.is_some()
                                        {
                                            if def.kind == DerivedValueKind::SurfaceFluxIntegral {
                                                "选定边界为 2D 轴对称虚拟截面（±Y 平面），不参与 2πr 旋转边界通量/合力积分"
                                            } else {
                                                "选定边界为 2D 轴对称虚拟截面（±Y 平面），不参与 2πr 旋转边界积分"
                                            }
                                        } else {
                                            "选定边界内没有有效面片"
                                        };
                                        Err((None, None, Some(msg.to_owned())))
                                    }
                                } else if matched == 0 {
                                    Err((
                                        None,
                                        Some(0.0),
                                        Some(format!("{EMPTY_FILTER_HIT_PREFIX}（0 个边界面满足过滤条件）")),
                                    ))
                                } else {
                                    Ok(Some(fmask))
                                }
                            } else {
                                Ok(None)
                            };
                        match face_mask_res {
                            Err(res) => res,
                            Ok(face_mask) => {
                                if def.kind == DerivedValueKind::SurfaceFluxIntegral {
                                    eval_derived_surface_flux(
                                        def,
                                        case,
                                        params,
                                        &flux_ctx,
                                        face_mask.as_deref(),
                                    )
                                } else if let Some(expr_str) = custom_expr {
                                    let mut nmask = vec![false; mesh.nodes.len()];
                                    for (fi, face) in mesh.boundary_faces.iter().enumerate() {
                                        if face_mask.as_ref().is_some_and(|m| !m[fi]) {
                                            continue;
                                        }
                                        if def.boundary.is_some_and(|target| face.boundary_id != target) {
                                            continue;
                                        }
                                        if axisymmetric
                                            && face_normals
                                                .get(fi)
                                                .copied()
                                                .flatten()
                                                .is_some_and(|n| n.y.abs() > 0.5)
                                        {
                                            continue;
                                        }
                                        for ni in face.tri {
                                            if let Some(slot) = nmask.get_mut(ni as usize) {
                                                *slot = true;
                                            }
                                        }
                                    }
                                    match super::evaluate_nodal_expression_subset(
                                        case,
                                        project,
                                        params,
                                        expr_str,
                                        Some(&nmask),
                                    ) {
                                        Ok(expr_vals) => eval_derived_surface(
                                            def,
                                            mesh,
                                            &expr_vals,
                                            &face_normals,
                                            &internal_overlaps,
                                            axisymmetric,
                                            face_mask.as_deref(),
                                        ),
                                        Err(e) => (None, None, Some(e)),
                                    }
                                } else {
                                    eval_derived_surface(
                                        def,
                                        mesh,
                                        values,
                                        &face_normals,
                                        &internal_overlaps,
                                        axisymmetric,
                                        face_mask.as_deref(),
                                    )
                                }
                            }
                        }
                    }
                },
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
            let col_title = if ev.unit.trim().is_empty() {
                ev.name.clone()
            } else {
                format!("{} [{}]", ev.name, ev.unit.trim())
            };
            header.push(csv_escape(&col_title));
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
