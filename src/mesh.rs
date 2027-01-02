//! 3D tetrahedral mesh generation, surface extraction and point location.

use crate::geometry::{
    bin_normal, bin_of_boundary, boundary_id, boundary_name, classify_normal, features_bbox,
    resolve_features, shape_contains_point, shapes_provably_disjoint, Bounds, BoundaryInfo,
    ResolvedFeature, Shape, SurfaceTri,
};
use crate::model::{GeometryFinalization, IdentityPair, MeshPreset, Project};
use glam::{DMat3, DVec3};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct BoundaryFace {
    pub tri: [u32; 3],
    pub boundary_id: u32,
    pub domain: u32,
}

#[derive(Clone, Debug)]
pub struct DomainInfo {
    pub index: usize,
    pub name: String,
    pub material: usize,
    pub node_offset: u32,
    pub node_count: u32,
    /// Explicit sorted node indices belonging to this domain (accurate even after FormUnion welding).
    pub nodes: Vec<u32>,
    pub bbox: Bounds,
    pub native_tag: Option<i64>,
    pub native_name: Option<String>,
}

#[derive(Clone, Debug)]
pub struct TetLocator {
    pub min: DVec3,
    pub cell: DVec3,
    pub dims: [usize; 3],
    pub cells: Vec<Vec<u32>>,
}

impl TetLocator {
    pub fn build(nodes: &[[f64; 3]], tets: &[[u32; 4]], bbox: Bounds) -> Self {
        let res = ((tets.len() as f32).cbrt().round() as usize).clamp(3, 18);
        let ext = bbox.extents().max(DVec3::splat(1e-12));
        let cell = DVec3::new(ext.x / res as f64, ext.y / res as f64, ext.z / res as f64);
        let mut cells = vec![Vec::new(); res * res * res];
        for (ti, tet) in tets.iter().enumerate() {
            let mut tmin = DVec3::splat(f64::INFINITY);
            let mut tmax = DVec3::splat(f64::NEG_INFINITY);
            for &n in tet {
                let p = nodes[n as usize];
                let p = DVec3::new(p[0], p[1], p[2]);
                tmin = tmin.min(p);
                tmax = tmax.max(p);
            }
            let lo = Self::grid_index(tmin, bbox.min, cell, res);
            let hi = Self::grid_index(tmax, bbox.min, cell, res);
            for z in lo.2..=hi.2 {
                for y in lo.1..=hi.1 {
                    for x in lo.0..=hi.0 {
                        cells[x + res * (y + res * z)].push(ti as u32);
                    }
                }
            }
        }
        Self {
            min: bbox.min,
            cell,
            dims: [res, res, res],
            cells,
        }
    }

    fn grid_index(p: DVec3, min: DVec3, cell: DVec3, res: usize) -> (usize, usize, usize) {
        let ix = ((p.x - min.x) / cell.x).floor().clamp(0.0, (res - 1) as f64) as usize;
        let iy = ((p.y - min.y) / cell.y).floor().clamp(0.0, (res - 1) as f64) as usize;
        let iz = ((p.z - min.z) / cell.z).floor().clamp(0.0, (res - 1) as f64) as usize;
        (ix, iy, iz)
    }

    pub fn candidates(&self, p: DVec3) -> Option<&[u32]> {
        let (ix, iy, iz) = Self::grid_index(p, self.min, self.cell, self.dims[0]);
        Some(&self.cells[ix + self.dims[0] * (iy + self.dims[0] * iz)])
    }

    pub fn for_each_candidate_aabb(&self, lo: DVec3, hi: DVec3, mut f: impl FnMut(u32)) {
        let res = self.dims[0];
        let (x0, y0, z0) = Self::grid_index(lo, self.min, self.cell, res);
        let (x1, y1, z1) = Self::grid_index(hi, self.min, self.cell, res);
        for z in z0..=z1 {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    for &ti in &self.cells[x + res * (y + res * z)] {
                        f(ti);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct MeshData {
    pub nodes: Vec<[f64; 3]>,
    pub tets: Vec<[u32; 4]>,
    pub tet_domain: Vec<u32>,
    pub boundary_faces: Vec<BoundaryFace>,
    pub boundaries: Vec<BoundaryInfo>,
    pub domains: Vec<DomainInfo>,
    pub bbox: Bounds,
    /// Unique edges of the boundary surface, used for wireframe overlay.
    pub edges: Vec<[u32; 2]>,
    pub locator: TetLocator,
    pub generation_ms: f64,
    pub preset: MeshPreset,
    /// Automatically detected touching-interface identity pairs under FormAssembly.
    pub identity_pairs: Vec<IdentityPair>,
    /// Geometry-based coincidence tolerance used consistently for contact detection and coupling.
    pub contact_tol: f64,
    /// Four-level persistent topological entities (Domain/Face/Edge/Vertex) and geometric signatures.
    pub topology: crate::topology::TopologyTable,
}

impl MeshData {
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn tet_count(&self) -> usize {
        self.tets.len()
    }

    pub fn node_vec(&self, i: u32) -> DVec3 {
        let p = self.nodes[i as usize];
        DVec3::new(p[0], p[1], p[2])
    }

    /// Locate the tetrahedron containing `p` and return (tet index, barycentric weights).
    pub fn locate(&self, p: DVec3) -> Option<(usize, [f64; 4])> {
        let cands = self.locator.candidates(p)?;
        for &ti in cands {
            let tet = self.tets[ti as usize];
            let p0 = self.node_vec(tet[0]);
            let p1 = self.node_vec(tet[1]);
            let p2 = self.node_vec(tet[2]);
            let p3 = self.node_vec(tet[3]);
            let j = DMat3::from_cols(p1 - p0, p2 - p0, p3 - p0);
            let det = j.determinant();
            if det.abs() < 1e-28 {
                continue;
            }
            let l = j.inverse() * (p - p0);
            let l0 = 1.0 - l.x - l.y - l.z;
            let tol = -1e-6;
            if l0 >= tol && l.x >= tol && l.y >= tol && l.z >= tol {
                let b = [l0.max(0.0), l.x.max(0.0), l.y.max(0.0), l.z.max(0.0)];
                let s = b.iter().sum::<f64>();
                if s > 0.0 {
                    return Some((ti as usize, [b[0] / s, b[1] / s, b[2] / s, b[3] / s]));
                }
            }
        }
        None
    }

    /// Locate the tetrahedron containing `p`, or if `p` lies slightly outside (e.g. from
    /// `f32` render coordinates or curved/oblique surface ray hits), project it onto the
    /// closest containing tetrahedron within `max_dist`.
    pub fn locate_nearest_within(
        &self,
        p: DVec3,
        max_dist: f64,
    ) -> Option<(usize, [f64; 4], DVec3)> {
        if let Some((ti, b)) = self.locate(p) {
            return Some((ti, b, p));
        }
        if !p.is_finite() || !max_dist.is_finite() || max_dist < 0.0 {
            return None;
        }
        let pad = DVec3::splat(max_dist);
        let mut best: Option<(usize, [f64; 4], DVec3, f64)> = None;
        let max_d2 = max_dist * max_dist;
        self.locator.for_each_candidate_aabb(p - pad, p + pad, |ti_u32| {
            let ti = ti_u32 as usize;
            let tet = self.tets[ti];
            let p0 = self.node_vec(tet[0]);
            let p1 = self.node_vec(tet[1]);
            let p2 = self.node_vec(tet[2]);
            let p3 = self.node_vec(tet[3]);
            let j = DMat3::from_cols(p1 - p0, p2 - p0, p3 - p0);
            let det = j.determinant();
            if det.abs() < 1e-28 || !det.is_finite() {
                return;
            }
            let l = j.inverse() * (p - p0);
            let l0 = 1.0 - l.x - l.y - l.z;
            let b = [l0.max(0.0), l.x.max(0.0), l.y.max(0.0), l.z.max(0.0)];
            let s = b.iter().sum::<f64>();
            if s <= 0.0 || !s.is_finite() {
                return;
            }
            let inv = 1.0 / s;
            let bn = [b[0] * inv, b[1] * inv, b[2] * inv, b[3] * inv];
            let proj = p0 * bn[0] + p1 * bn[1] + p2 * bn[2] + p3 * bn[3];
            let d2 = proj.distance_squared(p);
            if d2 <= max_d2 && best.is_none_or(|(_, _, _, bd2)| d2 < bd2) {
                best = Some((ti, bn, proj, d2));
            }
        });
        best.map(|(ti, b, proj, _)| (ti, b, proj))
    }

    /// Interpolate a nodal field at a world point. Returns None outside the mesh.
    pub fn interpolate(&self, values: &[f64], p: DVec3) -> Option<f64> {
        if values.len() != self.nodes.len() {
            return None;
        }
        let (ti, b) = self.locate(p)?;
        let tet = self.tets[ti];
        Some(
            b[0] * values[tet[0] as usize]
                + b[1] * values[tet[1] as usize]
                + b[2] * values[tet[2] as usize]
                + b[3] * values[tet[3] as usize],
        )
    }

    /// Interpolate a nodal 3D vector field at a world point. Returns None outside the mesh.
    pub fn interpolate_vec3(&self, values: &[[f64; 3]], p: DVec3) -> Option<DVec3> {
        if values.len() != self.nodes.len() {
            return None;
        }
        let (ti, b) = self.locate(p)?;
        let tet = self.tets[ti];
        let mut out = DVec3::ZERO;
        for (k, &ni) in tet.iter().enumerate() {
            let v = values[ni as usize];
            out += DVec3::new(v[0], v[1], v[2]) * b[k];
        }
        Some(out)
    }

    /// Build the renderable boundary surface, optionally with nodal scalar values.
    pub fn surface_tris(
        &self,
        features: &[ResolvedFeature],
        values: Option<&[f64]>,
    ) -> Vec<SurfaceTri> {
        let mut out = Vec::with_capacity(self.boundary_faces.len());
        for face in &self.boundary_faces {
            let [ia, ib, ic] = face.tri;
            let pa = self.node_vec(ia);
            let pb = self.node_vec(ib);
            let pc = self.node_vec(ic);
            let cross = (pb - pa).cross(pc - pa);
            let fnorm = if cross.length_squared() > 1e-30 {
                cross.normalize()
            } else {
                DVec3::Z
            };
            let domain = face.domain as usize;
            let feat = features.get(domain);
            let bin = bin_of_boundary(face.boundary_id);
            let color = feat.map(|f| f.color).unwrap_or([0.55, 0.65, 0.78]);
            let mut normals = [[fnorm.x as f32, fnorm.y as f32, fnorm.z as f32]; 3];
            if let Some(f) = feat {
                match &f.shape {
                    Shape::Box { .. } => {
                        let n = bin_normal(bin);
                        let nf = [n.x as f32, n.y as f32, n.z as f32];
                        normals = [nf; 3];
                    }
                    Shape::Cylinder { .. } => {
                        if bin == 4 {
                            normals = [[0.0, 0.0, -1.0]; 3];
                        } else if bin == 5 {
                            normals = [[0.0, 0.0, 1.0]; 3];
                        } else {
                            for (k, p) in [pa, pb, pc].iter().enumerate() {
                                let d = DVec3::new(p.x - f.center.x, p.y - f.center.y, 0.0);
                                if d.length_squared() > 1e-24 {
                                    let n = d.normalize();
                                    normals[k] = [n.x as f32, n.y as f32, n.z as f32];
                                }
                            }
                        }
                    }
                    Shape::Sphere { .. } => {
                        for (k, p) in [pa, pb, pc].iter().enumerate() {
                            let d = *p - f.center;
                            if d.length_squared() > 1e-24 {
                                let n = d.normalize();
                                normals[k] = [n.x as f32, n.y as f32, n.z as f32];
                            }
                        }
                    }
                    Shape::Imported { .. } | Shape::Boolean { .. } | Shape::Cone { .. } | Shape::Torus { .. } | Shape::Extrude2D { .. } | Shape::Revolve2D { .. } | Shape::Fillet { .. } | Shape::Mirror { .. } => {}
                }
            }
            let scalar = match values {
                Some(v) if v.len() == self.nodes.len() => {
                    [v[ia as usize] as f32, v[ib as usize] as f32, v[ic as usize] as f32]
                }
                _ => [0.0; 3],
            };
            out.push(SurfaceTri {
                p: [
                    [pa.x as f32, pa.y as f32, pa.z as f32],
                    [pb.x as f32, pb.y as f32, pb.z as f32],
                    [pc.x as f32, pc.y as f32, pc.z as f32],
                ],
                n: normals,
                boundary_id: face.boundary_id,
                domain: face.domain,
                color,
                scalar,
            });
        }
        out
    }

    /// Wireframe segments of the boundary surface (slightly offset along an
    /// arbitrary direction is not needed; the line pipeline uses LessEqual depth).
    pub fn wire_segments(&self) -> Vec<([f32; 3], [f32; 3])> {
        let mut out = Vec::with_capacity(self.edges.len());
        for e in &self.edges {
            let a = self.nodes[e[0] as usize];
            let b = self.nodes[e[1] as usize];
            out.push(([a[0] as f32, a[1] as f32, a[2] as f32], [b[0] as f32, b[1] as f32, b[2] as f32]));
        }
        out
    }
}

/// Rebuild MeshData from arbitrary nodes/tets (used when an external solver
/// returns its own mesh). Boundary faces are derived from single-use faces and
/// tagged with boundary id 0 (not linked to model boundary conditions).
pub fn mesh_from_external(nodes: Vec<[f64; 3]>, tets: Vec<[u32; 4]>) -> Result<MeshData, String> {
    if nodes.is_empty() || tets.is_empty() {
        return Err("外部结果网格为空".to_owned());
    }
    let mut face_count: HashMap<[u32; 3], u32> = HashMap::new();
    for tet in &tets {
        if tet.iter().any(|&i| i as usize >= nodes.len()) {
            return Err("外部结果网格的单元引用了不存在的节点".to_owned());
        }
        for f in [[tet[0], tet[1], tet[2]], [tet[0], tet[1], tet[3]], [tet[0], tet[2], tet[3]], [tet[1], tet[2], tet[3]]] {
            let mut sorted = f;
            sorted.sort_unstable();
            *face_count.entry(sorted).or_insert(0) += 1;
        }
    }
    let mut boundary_faces = Vec::new();
    let mut seen: HashSet<[u32; 3]> = HashSet::new();
    for tet in &tets {
        let local_faces = [
            ([tet[0], tet[1], tet[2]], tet[3]),
            ([tet[0], tet[1], tet[3]], tet[2]),
            ([tet[0], tet[2], tet[3]], tet[1]),
            ([tet[1], tet[2], tet[3]], tet[0]),
        ];
        for (mut f, opp) in local_faces {
            let mut sorted = f;
            sorted.sort_unstable();
            if face_count.get(&sorted) == Some(&1) && seen.insert(sorted) {
                let p0 = DVec3::from_array(nodes[f[0] as usize]);
                let p1 = DVec3::from_array(nodes[f[1] as usize]);
                let p2 = DVec3::from_array(nodes[f[2] as usize]);
                let po = DVec3::from_array(nodes[opp as usize]);
                if (p1 - p0).cross(p2 - p0).dot(po - p0) > 0.0 {
                    f.swap(1, 2);
                }
                boundary_faces.push(BoundaryFace { tri: f, boundary_id: 0, domain: 0 });
            }
        }
    }
    let mut bbox = Bounds::empty();
    for p in &nodes {
        bbox.union_point(DVec3::new(p[0], p[1], p[2]));
    }
    let mut edge_set: HashSet<(u32, u32)> = HashSet::new();
    for f in &boundary_faces {
        for (a, b) in [(f.tri[0], f.tri[1]), (f.tri[1], f.tri[2]), (f.tri[2], f.tri[0])] {
            let e = if a < b { (a, b) } else { (b, a) };
            edge_set.insert(e);
        }
    }
    let edges: Vec<[u32; 2]> = edge_set.into_iter().map(|(a, b)| [a, b]).collect();
    let locator = TetLocator::build(&nodes, &tets, bbox);
    let tet_domain = vec![0u32; tets.len()];
    let domains = vec![DomainInfo {
        index: 0,
        name: "外部网格".into(),
        material: 0,
        node_offset: 0,
        node_count: nodes.len() as u32,
        nodes: (0..nodes.len() as u32).collect(),
        bbox,
        native_tag: None,
        native_name: None,
    }];
    let topology = crate::topology::TopologyTable::extract(
        &nodes,
        &tets,
        &tet_domain,
        &boundary_faces,
        &[],
        &domains,
        35.0,
    );
    Ok(MeshData {
        nodes,
        tets,
        tet_domain,
        boundary_faces,
        boundaries: Vec::new(),
        domains,
        bbox,
        edges,
        locator,
        generation_ms: 0.0,
        preset: MeshPreset::Normal,
        identity_pairs: Vec::new(),
        contact_tol: (bbox.extents().max_element() * 1e-6).max(1e-9),
        topology,
    })
}

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

struct MeshBuilder {
    nodes: Vec<[f64; 3]>,
    tets: Vec<[u32; 4]>,
    tet_domain: Vec<u32>,
    boundary_faces: Vec<BoundaryFace>,
    domains: Vec<DomainInfo>,
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            tets: Vec::new(),
            tet_domain: Vec::new(),
            boundary_faces: Vec::new(),
            domains: Vec::new(),
        }
    }

    fn add_node(&mut self, p: DVec3) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push([p.x, p.y, p.z]);
        id
    }

    fn add_tet(&mut self, a: u32, b: u32, c: u32, d: u32, domain: usize) {
        let pa = DVec3::from_array(self.nodes[a as usize]);
        let pb = DVec3::from_array(self.nodes[b as usize]);
        let pc = DVec3::from_array(self.nodes[c as usize]);
        let pd = DVec3::from_array(self.nodes[d as usize]);
        let vol6 = (pb - pa).dot((pc - pa).cross(pd - pa));
        if vol6.abs() < 1e-24 {
            return;
        }
        let tet = if vol6 > 0.0 { [a, b, c, d] } else { [a, c, b, d] };
        self.tets.push(tet);
        self.tet_domain.push(domain as u32);
    }

    fn add_face(&mut self, a: u32, b: u32, c: u32, domain: usize, bin: usize) {
        self.boundary_faces.push(BoundaryFace {
            tri: [a, b, c],
            boundary_id: boundary_id(domain, bin),
            domain: domain as u32,
        });
    }
}

/// Generate a 3D tetrahedral mesh for the project using the configured preset.
pub fn generate_mesh(project: &Project, params: &HashMap<String, f64>) -> Result<Arc<MeshData>, String> {
    project.mesh.validate_local_sizing(&project.named_selections)?;
    let imported = project.mesh.imported_mesh_path.trim();
    if !imported.is_empty() {
        let mut mesh = crate::mesh_import::import_mesh_file(
            std::path::Path::new(imported),
            project.mesh.preset,
            project.mesh.feature_angle_deg,
        )?;
        for (di, dom) in mesh.domains.iter_mut().enumerate() {
            let mat_idx = project
                .geometry
                .get(di)
                .map(|g| g.material)
                .unwrap_or(0);
            dom.material = if mat_idx < project.materials.len() { mat_idx } else { 0 };
        }
        if project.mesh.has_active_local_refinement() {
            let import_ms = mesh.generation_ms;
            let (refined, _) = crate::amr::refine_mesh_by_size_field(
                &mesh,
                project,
                params,
                &[],
                crate::amr::DEFAULT_LOCAL_REFINE_MAX_PASSES,
                crate::amr::DEFAULT_LOCAL_REFINE_MAX_TETS,
            )?;
            mesh = Arc::unwrap_or_clone(refined);
            mesh.generation_ms += import_ms;
        }
        populate_imported_identity_pairs(&mut mesh, project, params);
        return Ok(Arc::new(mesh));
    }
    let start = Instant::now();
    let features = resolve_features(project, params)?;
    if features.is_empty() {
        return Err("几何为空，无法生成网格".to_owned());
    }
    let bbox = features_bbox(&features);
    let ext = bbox.extents();
    let max_extent = ext.max_element();
    if !max_extent.is_finite() || max_extent <= 0.0 {
        return Err("几何包围盒无效，无法生成网格".to_owned());
    }
    let preset = project.mesh.preset;
    let h_target = max_extent / preset.factor();

    let min_box_factor = features
        .iter()
        .enumerate()
        .filter(|(_, f)| matches!(unwrap_mirrored_shape(&f.shape), Shape::Box { .. }))
        .map(|(d, _)| project.mesh.domain_factor(d))
        .fold(f64::INFINITY, f64::min);
    let box_factor = if min_box_factor.is_finite() { min_box_factor } else { 1.0 };
    let weld_tol = (h_target * 1e-4).max(1e-9);
    let box_grid = if project.geometry_finalization == GeometryFinalization::FormUnion && features.len() > 1 {
        build_conforming_box_grid(&features, h_target * box_factor)
    } else {
        None
    };
    let mut prepared_voxels = if project.geometry_finalization == GeometryFinalization::FormUnion && features.len() > 1 {
        build_conforming_voxel_states(&features, h_target, &project.mesh, weld_tol)?
    } else {
        HashMap::new()
    };

    let mut b = MeshBuilder::new();
    for (d, feat) in features.iter().enumerate() {
        let h_dom = h_target * project.mesh.domain_factor(d);
        match &feat.shape {
            Shape::Box { half } => mesh_box(&mut b, feat, *half, h_dom, box_grid.as_ref()),
            Shape::Cylinder { radius, half_height } => {
                let mut h_cap = h_dom;
                if project.geometry_finalization == GeometryFinalization::FormUnion {
                    let cap_tol = (h_target * 0.05).max(1e-5);
                    for (od, other) in features.iter().enumerate() {
                        if od == d {
                            continue;
                        }
                        if let Shape::Cylinder { radius: r2, half_height: hh2 } = other.shape {
                            let dx = (feat.center.x - other.center.x).abs();
                            let dy = (feat.center.y - other.center.y).abs();
                            let dz = (feat.center.z - other.center.z).abs();
                            if dx <= cap_tol && dy <= cap_tol && (radius - r2).abs() <= cap_tol
                                && (dz - (half_height + hh2)).abs() <= cap_tol
                            {
                                h_cap = h_cap.min(h_target * project.mesh.domain_factor(od));
                            }
                        }
                    }
                }
                mesh_cylinder(&mut b, feat, *radius, *half_height, h_dom, h_cap)
            }
            Shape::Sphere { radius } => mesh_sphere(&mut b, feat, *radius, h_dom),
            Shape::Mirror { .. } if matches!(unwrap_mirrored_shape(&feat.shape), Shape::Box { .. }) => {
                let mut box_feat = feat.clone();
                box_feat.center = feat.bbox.center();
                mesh_box(&mut b, &box_feat, feat.bbox.extents() * 0.5, h_dom, box_grid.as_ref());
            }
            Shape::Imported { .. } => {
                if let Some(vg) = prepared_voxels.remove(&d) {
                    emit_voxel_grid(&mut b, feat, &vg.xs, &vg.ys, &vg.zs, &vg.active);
                } else {
                    mesh_voxel_predicate(
                        &mut b,
                        feat,
                        h_dom,
                        |p| shape_contains_point(feat, p),
                        "无法在导入网格内部生成体素，请确认它是封闭表面或尝试更粗/更细的网格预设",
                    )?;
                }
            }
            Shape::Revolve2D { .. } => {
                if let Some(vg) = prepared_voxels.remove(&d) {
                    emit_voxel_grid(&mut b, feat, &vg.xs, &vg.ys, &vg.zs, &vg.active);
                } else {
                    mesh_voxel_predicate(
                        &mut b,
                        feat,
                        h_dom,
                        |p| shape_contains_point(feat, p),
                        "2D 旋转体体素化结果为空（可能壁厚过薄），请增大截面壁厚、改用更细网格预设或切换 Gmsh 外部网格器",
                    )?;
                }
            }
            Shape::Boolean { .. } | Shape::Cone { .. } | Shape::Torus { .. } | Shape::Extrude2D { .. } | Shape::Fillet { .. } | Shape::Mirror { .. } => {
                if let Some(vg) = prepared_voxels.remove(&d) {
                    emit_voxel_grid(&mut b, feat, &vg.xs, &vg.ys, &vg.zs, &vg.active);
                } else {
                    mesh_voxel_predicate(
                        &mut b,
                        feat,
                        h_dom,
                        |p| shape_contains_point(feat, p),
                        "体素化结果体积为空，请检查几何体位置、壁厚尺寸或改用更细网格预设",
                    )?;
                }
            }
        }
    }
    if b.tets.is_empty() {
        return Err("网格生成失败：没有得到有效的四面体单元".to_owned());
    }
    if project.geometry_finalization == GeometryFinalization::FormUnion && features.len() > 1 {
        weld_shared_nodes_and_interfaces(&mut b, &features, weld_tol)?;
    }

    // Boundary info with areas.
    let mut areas: HashMap<u32, f64> = HashMap::new();
    for f in &b.boundary_faces {
        let a = DVec3::from_array(b.nodes[f.tri[0] as usize]);
        let bb = DVec3::from_array(b.nodes[f.tri[1] as usize]);
        let c = DVec3::from_array(b.nodes[f.tri[2] as usize]);
        *areas.entry(f.boundary_id).or_insert(0.0) += (bb - a).cross(c - a).length() * 0.5;
    }
    let mut boundaries = Vec::new();
    for (d, feat) in features.iter().enumerate() {
        for bin in 0..6 {
            let id = boundary_id(d, bin);
            boundaries.push(BoundaryInfo {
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

    let mut edge_set: HashSet<(u32, u32)> = HashSet::new();
    for f in &b.boundary_faces {
        for (x, y) in [(f.tri[0], f.tri[1]), (f.tri[1], f.tri[2]), (f.tri[2], f.tri[0])] {
            let e = if x < y { (x, y) } else { (y, x) };
            edge_set.insert(e);
        }
    }
    let mut edges: Vec<[u32; 2]> = edge_set.into_iter().map(|(a, c)| [a, c]).collect();
    edges.sort_unstable();

    // Geometry-based coincidence tolerance independent of mesh preset so small positive clearances
    // are never turned into conducting interfaces by coarser meshing.
    let contact_tol = (max_extent * 1e-6).max(1e-9);
    let identity_pairs = if project.geometry_finalization == GeometryFinalization::FormAssembly && features.len() > 1 {
        detect_identity_pairs(
            &b.nodes,
            &b.tets,
            &b.boundary_faces,
            &features,
            &project.identity_pairs,
            project.identity_pairs_initialized,
            contact_tol,
        )
    } else {
        Vec::new()
    };

    let locator = TetLocator::build(&b.nodes, &b.tets, bbox);
    let topology = crate::topology::TopologyTable::extract(
        &b.nodes,
        &b.tets,
        &b.tet_domain,
        &b.boundary_faces,
        &boundaries,
        &b.domains,
        project.mesh.feature_angle_deg as f64,
    );
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    let base_mesh = MeshData {
        nodes: b.nodes,
        tets: b.tets,
        tet_domain: b.tet_domain,
        boundary_faces: b.boundary_faces,
        boundaries,
        domains: b.domains,
        bbox,
        edges,
        locator,
        generation_ms: ms,
        preset,
        identity_pairs,
        contact_tol,
        topology,
    };

    if project.mesh.has_active_local_refinement() {
        let (mut refined_arc, stats) = crate::amr::refine_mesh_by_size_field(
            &base_mesh,
            project,
            params,
            &features,
            crate::amr::DEFAULT_LOCAL_REFINE_MAX_PASSES,
            crate::amr::DEFAULT_LOCAL_REFINE_MAX_TETS,
        )?;
        if stats.passes_executed > 0 {
            if let Some(refined) = Arc::get_mut(&mut refined_arc) {
                refined.generation_ms = start.elapsed().as_secs_f64() * 1000.0;
                if project.geometry_finalization == GeometryFinalization::FormAssembly && features.len() > 1 {
                    refined.identity_pairs = detect_identity_pairs(
                        &refined.nodes,
                        &refined.tets,
                        &refined.boundary_faces,
                        &features,
                        &project.identity_pairs,
                        project.identity_pairs_initialized,
                        contact_tol,
                    );
                }
            }
        }
        return Ok(refined_arc);
    }

    Ok(Arc::new(base_mesh))
}

fn divisions(extent: f64, h: f64, max_div: usize) -> usize {
    ((extent / h).round() as usize).clamp(1, max_div)
}

struct ConformingBoxGrid {
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    tol: f64,
}

fn subdivide_planes(mut planes: Vec<f64>, h: f64, tol: f64, max_total: usize) -> Vec<f64> {
    planes.sort_by(|a, b| a.total_cmp(b));
    let mut uniq: Vec<f64> = Vec::with_capacity(planes.len());
    for v in planes {
        if uniq.last().is_none_or(|&prev| (v - prev).abs() > tol) {
            uniq.push(v);
        }
    }
    if uniq.len() < 2 {
        return uniq;
    }
    let mut seg_divs: Vec<usize> = uniq
        .windows(2)
        .map(|w| divisions(w[1] - w[0], h, 24))
        .collect();
    while seg_divs.iter().sum::<usize>() > max_total {
        if let Some((idx, &max_d)) = seg_divs.iter().enumerate().max_by_key(|&(_, d)| d) {
            if max_d <= 1 {
                break;
            }
            seg_divs[idx] -= 1;
        } else {
            break;
        }
    }
    let mut coords = Vec::with_capacity(seg_divs.iter().sum::<usize>() + 1);
    coords.push(uniq[0]);
    for (w, &d) in uniq.windows(2).zip(&seg_divs) {
        for s in 1..=d {
            coords.push(w[0] + (w[1] - w[0]) * (s as f64 / d as f64));
        }
    }
    coords
}

fn unwrap_mirrored_shape(shape: &Shape) -> &Shape {
    let mut cur = shape;
    while let Shape::Mirror { source, .. } = cur {
        cur = &source.shape;
    }
    cur
}

fn build_conforming_box_grid(features: &[ResolvedFeature], h: f64) -> Option<ConformingBoxGrid> {
    let mut px = Vec::new();
    let mut py = Vec::new();
    let mut pz = Vec::new();
    let mut box_count = 0usize;
    for feat in features {
        if matches!(unwrap_mirrored_shape(&feat.shape), Shape::Box { .. }) {
            box_count += 1;
            px.push(feat.bbox.min.x);
            px.push(feat.bbox.max.x);
            py.push(feat.bbox.min.y);
            py.push(feat.bbox.max.y);
            pz.push(feat.bbox.min.z);
            pz.push(feat.bbox.max.z);
        }
    }
    if box_count < 2 {
        return None;
    }
    let tol = (h * 1e-6).max(1e-11);
    let xs = subdivide_planes(px, h, tol, 40);
    let ys = subdivide_planes(py, h, tol, 40);
    let zs = subdivide_planes(pz, h, tol, 24);
    let cells = xs.len().saturating_sub(1)
        .saturating_mul(ys.len().saturating_sub(1))
        .saturating_mul(zs.len().saturating_sub(1));
    if cells == 0 || cells > 60_000 {
        return None;
    }
    Some(ConformingBoxGrid { xs, ys, zs, tol })
}

fn slice_coords(coords: &[f64], lo: f64, hi: f64, tol: f64) -> Option<Vec<f64>> {
    let sub: Vec<f64> = coords
        .iter()
        .copied()
        .filter(|&v| v >= lo - tol && v <= hi + tol)
        .collect();
    if sub.len() >= 2 { Some(sub) } else { None }
}

fn mesh_box(
    b: &mut MeshBuilder,
    feat: &ResolvedFeature,
    half: DVec3,
    h: f64,
    global_grid: Option<&ConformingBoxGrid>,
) {
    let domain = feat.index;
    let dims = half * 2.0;
    let min = feat.center - half;
    let max = feat.center + half;

    let (xs, ys, zs) = if let Some(g) = global_grid {
        if let (Some(sx), Some(sy), Some(sz)) = (
            slice_coords(&g.xs, min.x, max.x, g.tol),
            slice_coords(&g.ys, min.y, max.y, g.tol),
            slice_coords(&g.zs, min.z, max.z, g.tol),
        ) {
            (sx, sy, sz)
        } else {
            let mut nx = divisions(dims.x, h, 40);
            let mut ny = divisions(dims.y, h, 40);
            let mut nz = divisions(dims.z, h, 24);
            while nx * ny * nz > 36_000 {
                if nx >= ny && nx >= nz && nx > 2 {
                    nx -= 1;
                } else if ny >= nz && ny > 2 {
                    ny -= 1;
                } else if nz > 1 {
                    nz -= 1;
                } else {
                    break;
                }
            }
            (
                (0..=nx).map(|i| min.x + dims.x * (i as f64 / nx as f64)).collect(),
                (0..=ny).map(|j| min.y + dims.y * (j as f64 / ny as f64)).collect(),
                (0..=nz).map(|k| min.z + dims.z * (k as f64 / nz as f64)).collect(),
            )
        }
    } else {
        let mut nx = divisions(dims.x, h, 40);
        let mut ny = divisions(dims.y, h, 40);
        let mut nz = divisions(dims.z, h, 24);
        while nx * ny * nz > 36_000 {
            if nx >= ny && nx >= nz && nx > 2 {
                nx -= 1;
            } else if ny >= nz && ny > 2 {
                ny -= 1;
            } else if nz > 1 {
                nz -= 1;
            } else {
                break;
            }
        }
        (
            (0..=nx).map(|i| min.x + dims.x * (i as f64 / nx as f64)).collect(),
            (0..=ny).map(|j| min.y + dims.y * (j as f64 / ny as f64)).collect(),
            (0..=nz).map(|k| min.z + dims.z * (k as f64 / nz as f64)).collect(),
        )
    };
    let nx = xs.len() - 1;
    let ny = ys.len() - 1;
    let nz = zs.len() - 1;
    let base = b.nodes.len() as u32;
    let node_at = |i: usize, j: usize, k: usize| -> u32 {
        base + (i + (nx + 1) * (j + (ny + 1) * k)) as u32
    };
    for &z in &zs {
        for &y in &ys {
            for &x in &xs {
                b.add_node(DVec3::new(x, y, z));
            }
        }
    }
    let perms = [
        [0usize, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let c000 = node_at(i, j, k);
                let c100 = node_at(i + 1, j, k);
                let c010 = node_at(i, j + 1, k);
                let c001 = node_at(i, j, k + 1);
                let c110 = node_at(i + 1, j + 1, k);
                let c101 = node_at(i + 1, j, k + 1);
                let c011 = node_at(i, j + 1, k + 1);
                let c111 = node_at(i + 1, j + 1, k + 1);
                let steps = [c100, c010, c001];
                let corners = [c000, c100, c010, c110, c001, c101, c011, c111];
                for perm in perms {
                    let v1 = steps[perm[0]];
                    let v2 = corners[(1usize << perm[0]) | (1usize << perm[1])];
                    b.add_tet(c000, v1, v2, c111, domain);
                }
            }
        }
    }
    // Six boundary faces.
    for j in 0..ny {
        for k in 0..nz {
            // -X
            let (p0, p1, p2, p3) = (node_at(0, j, k), node_at(0, j + 1, k), node_at(0, j + 1, k + 1), node_at(0, j, k + 1));
            b.add_face(p0, p1, p2, domain, 0);
            b.add_face(p0, p2, p3, domain, 0);
            // +X
            let (p0, p1, p2, p3) = (node_at(nx, j, k), node_at(nx, j, k + 1), node_at(nx, j + 1, k + 1), node_at(nx, j + 1, k));
            b.add_face(p0, p1, p2, domain, 1);
            b.add_face(p0, p2, p3, domain, 1);
        }
    }
    for i in 0..nx {
        for k in 0..nz {
            // -Y
            let (p0, p1, p2, p3) = (node_at(i, 0, k), node_at(i, 0, k + 1), node_at(i + 1, 0, k + 1), node_at(i + 1, 0, k));
            b.add_face(p0, p1, p2, domain, 2);
            b.add_face(p0, p2, p3, domain, 2);
            // +Y
            let (p0, p1, p2, p3) = (node_at(i, ny, k), node_at(i + 1, ny, k), node_at(i + 1, ny, k + 1), node_at(i, ny, k + 1));
            b.add_face(p0, p1, p2, domain, 3);
            b.add_face(p0, p2, p3, domain, 3);
        }
    }
    for i in 0..nx {
        for j in 0..ny {
            // -Z
            let (p0, p1, p2, p3) = (node_at(i, j, 0), node_at(i + 1, j, 0), node_at(i + 1, j + 1, 0), node_at(i, j + 1, 0));
            b.add_face(p0, p1, p2, domain, 4);
            b.add_face(p0, p2, p3, domain, 4);
            // +Z
            let (p0, p1, p2, p3) = (node_at(i, j, nz), node_at(i, j + 1, nz), node_at(i + 1, j + 1, nz), node_at(i + 1, j, nz));
            b.add_face(p0, p1, p2, domain, 5);
            b.add_face(p0, p2, p3, domain, 5);
        }
    }
    let node_count = b.nodes.len() as u32 - base;
    b.domains.push(DomainInfo {
        index: domain,
        name: feat.name.clone(),
        material: feat.material,
        node_offset: base,
        node_count,
        nodes: (base..base + node_count).collect(),
        bbox: feat.bbox,
        native_tag: None,
        native_name: None,
    });
}

fn mesh_cylinder(b: &mut MeshBuilder, feat: &ResolvedFeature, radius: f64, half_height: f64, h_axial: f64, h_cap: f64) {
    let domain = feat.index;
    let mut n_theta = (((std::f64::consts::TAU * radius / h_cap).round() as usize + 2) / 4 * 4).clamp(16, 48);
    let mut nr = ((radius / h_cap).round() as usize).clamp(2, 10);
    let mut nz = ((2.0 * half_height / h_axial).round() as usize).clamp(1, 14);
    while (nz + 1) * (1 + nr * n_theta) > 26_000 {
        if nz > 2 {
            nz -= 1;
        } else if nr > 2 {
            nr -= 1;
        } else if n_theta > 12 {
            n_theta -= 4;
        } else {
            break;
        }
    }
    n_theta = (n_theta / 4 * 4).max(8);
    let layer_size = 1 + nr * n_theta;
    let base = b.nodes.len() as u32;
    let layer_base = |k: usize| -> u32 { base + (k * layer_size) as u32 };
    let ring_local = |ring: usize, j: usize| -> u32 { (1 + (ring - 1) * n_theta + (j % n_theta)) as u32 };

    for k in 0..=nz {
        let z = -half_height + 2.0 * half_height * k as f64 / nz as f64;
        b.add_node(feat.center + DVec3::new(0.0, 0.0, z));
        for ring in 1..=nr {
            let rr = radius * ring as f64 / nr as f64;
            for j in 0..n_theta {
                let a = std::f64::consts::TAU * j as f64 / n_theta as f64;
                b.add_node(feat.center + DVec3::new(rr * a.cos(), rr * a.sin(), z));
            }
        }
    }
    // Triangulation of a single disk layer (local indices).
    let mut disk: Vec<[u32; 3]> = Vec::new();
    for j in 0..n_theta {
        disk.push([0, ring_local(1, j), ring_local(1, j + 1)]);
    }
    for ring in 1..nr {
        for j in 0..n_theta {
            let i0 = ring_local(ring, j);
            let i1 = ring_local(ring, j + 1);
            let o0 = ring_local(ring + 1, j);
            let o1 = ring_local(ring + 1, j + 1);
            disk.push([i0, o0, o1]);
            disk.push([i0, o1, i1]);
        }
    }
    // Connect consecutive layers with 3-tet prisms.
    for k in 0..nz {
        let lb = layer_base(k);
        let lt = layer_base(k + 1);
        for [a, bb, c] in &disk {
            let (ak, bk, ck) = (lb + a, lb + bb, lb + c);
            let (at, bt, ct) = (lt + a, lt + bb, lt + c);
            b.add_tet(ak, bk, ck, ct, domain);
            b.add_tet(ak, bk, bt, ct, domain);
            b.add_tet(ak, at, bt, ct, domain);
        }
    }
    // Caps.
    let lb = layer_base(0);
    for [a, bb, c] in &disk {
        b.add_face(lb + a, lb + bb, lb + c, domain, 4);
    }
    let lt = layer_base(nz);
    for [a, bb, c] in &disk {
        b.add_face(lt + a, lt + bb, lt + c, domain, 5);
    }
    // Side surface.
    for k in 0..nz {
        for j in 0..n_theta {
            let bj = layer_base(k) + ring_local(nr, j);
            let bj1 = layer_base(k) + ring_local(nr, j + 1);
            let tj = layer_base(k + 1) + ring_local(nr, j);
            let tj1 = layer_base(k + 1) + ring_local(nr, j + 1);
            let mid = std::f64::consts::TAU * (j as f64 + 0.5) / n_theta as f64;
            let bin = classify_normal(DVec3::new(mid.cos(), mid.sin(), 0.0));
            b.add_face(bj, bj1, tj1, domain, bin);
            b.add_face(bj, tj1, tj, domain, bin);
        }
    }
    let node_count = b.nodes.len() as u32 - base;
    b.domains.push(DomainInfo {
        index: domain,
        name: feat.name.clone(),
        material: feat.material,
        node_offset: base,
        node_count,
        nodes: (base..base + node_count).collect(),
        bbox: feat.bbox,
        native_tag: None,
        native_name: None,
    });
}

fn mesh_sphere(b: &mut MeshBuilder, feat: &ResolvedFeature, radius: f64, h: f64) {
    let domain = feat.index;
    let level = ((std::f64::consts::SQRT_2 * radius / h).log2().ceil() as i32).clamp(2, 4) as u32;
    let mut n_shells = ((radius / h).round() as usize).clamp(2, 7);
    // Unit directions and outer triangles from a subdivided octahedron.
    let mut dirs: Vec<DVec3> = vec![
        DVec3::X,
        -DVec3::X,
        DVec3::Y,
        -DVec3::Y,
        DVec3::Z,
        -DVec3::Z,
    ];
    let mut tris: Vec<[u32; 3]> = vec![
        [4, 0, 2],
        [4, 2, 1],
        [4, 1, 3],
        [4, 3, 0],
        [5, 2, 0],
        [5, 1, 2],
        [5, 3, 1],
        [5, 0, 3],
    ];
    for _ in 0..level {
        let mut mid_cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next = Vec::with_capacity(tris.len() * 4);
        for [a, bb, c] in tris {
            let mid = |x: u32, y: u32, dirs: &mut Vec<DVec3>, cache: &mut HashMap<(u32, u32), u32>| -> u32 {
                let key = if x < y { (x, y) } else { (y, x) };
                if let Some(&m) = cache.get(&key) {
                    return m;
                }
                let d = (dirs[x as usize] + dirs[y as usize]).normalize();
                let id = dirs.len() as u32;
                dirs.push(d);
                cache.insert(key, id);
                id
            };
            let ab = mid(a, bb, &mut dirs, &mut mid_cache);
            let bc = mid(bb, c, &mut dirs, &mut mid_cache);
            let ca = mid(c, a, &mut dirs, &mut mid_cache);
            next.push([a, ab, ca]);
            next.push([ab, bb, bc]);
            next.push([ca, bc, c]);
            next.push([ab, bc, ca]);
        }
        tris = next;
    }
    // Keep mesh size bounded.
    while 1 + n_shells * dirs.len() > 28_000 && n_shells > 1 {
        n_shells -= 1;
    }
    let n_dirs = dirs.len() as u32;
    let base = b.nodes.len() as u32;
    let center_id = b.add_node(feat.center);
    let shell_node = |shell: usize, v: u32| -> u32 { base + 1 + ((shell - 1) as u32) * n_dirs + v };
    for s in 1..=n_shells {
        let rr = radius * s as f64 / n_shells as f64;
        for d in &dirs {
            b.add_node(feat.center + *d * rr);
        }
    }
    for [a, bb, c] in &tris {
        b.add_tet(center_id, shell_node(1, *a), shell_node(1, *bb), shell_node(1, *c), domain);
    }
    for s in 1..n_shells {
        for [a, bb, c] in &tris {
            let (a0, b0, c0) = (shell_node(s, *a), shell_node(s, *bb), shell_node(s, *c));
            let (a1, b1, c1) = (shell_node(s + 1, *a), shell_node(s + 1, *bb), shell_node(s + 1, *c));
            b.add_tet(a0, b0, c0, c1, domain);
            b.add_tet(a0, b0, b1, c1, domain);
            b.add_tet(a0, a1, b1, c1, domain);
        }
    }
    for [a, bb, c] in &tris {
        let n = (dirs[*a as usize] + dirs[*bb as usize] + dirs[*c as usize]).normalize();
        let bin = classify_normal(n);
        b.add_face(shell_node(n_shells, *a), shell_node(n_shells, *bb), shell_node(n_shells, *c), domain, bin);
    }
    let node_count = b.nodes.len() as u32 - base;
    b.domains.push(DomainInfo {
        index: domain,
        name: feat.name.clone(),
        material: feat.material,
        node_offset: base,
        node_count,
        nodes: (base..base + node_count).collect(),
        bbox: feat.bbox,
        native_tag: None,
        native_name: None,
    });
}

fn mesh_voxel_predicate<F: Fn(DVec3) -> bool>(
    b: &mut MeshBuilder,
    feat: &ResolvedFeature,
    h: f64,
    inside: F,
    err_hint: &str,
) -> Result<(), String> {
    let bbox = feat.bbox;
    let ext = bbox.extents().max(DVec3::splat(1e-9));
    let require_connected = matches!(unwrap_mirrored_shape(&feat.shape), Shape::Torus { .. });
    let (eff_h, max_div, max_cells) = match min_torus_minor_radius(&feat.shape) {
        Some(minor_radius) => (h.min((minor_radius * 0.75).max(1e-9)), 44usize, 16_000usize),
        None => (h, 28usize, 6000usize),
    };
    let mut nx = divisions(ext.x, eff_h, max_div);
    let mut ny = divisions(ext.y, eff_h, max_div);
    let mut nz = divisions(ext.z, eff_h, max_div);
    while nx * ny * nz > max_cells {
        if nx >= ny && nx >= nz && nx > 1 {
            nx -= 1;
        } else if ny >= nz && ny > 1 {
            ny -= 1;
        } else if nz > 1 {
            nz -= 1;
        } else {
            break;
        }
    }
    let cell = DVec3::new(ext.x / nx as f64, ext.y / ny as f64, ext.z / nz as f64);
    let mut active: HashSet<(usize, usize, usize)> = HashSet::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let c = bbox.min
                    + DVec3::new((i as f64 + 0.5) * cell.x, (j as f64 + 0.5) * cell.y, (k as f64 + 0.5) * cell.z);
                if inside(c) {
                    active.insert((i, j, k));
                }
            }
        }
    }
    if active.is_empty() {
        return Err(format!("[{}] {err_hint}", feat.name));
    }
    if require_connected && !is_voxel_set_connected(&active) {
        return Err(format!(
            "[{}] 网格尺寸过大导致圆环管壁离散断裂，请加密网格或增大管半径 minor_radius",
            feat.name
        ));
    }
    let xs: Vec<f64> = (0..=nx).map(|i| bbox.min.x + cell.x * i as f64).collect();
    let ys: Vec<f64> = (0..=ny).map(|j| bbox.min.y + cell.y * j as f64).collect();
    let zs: Vec<f64> = (0..=nz).map(|k| bbox.min.z + cell.z * k as f64).collect();
    emit_voxel_grid(b, feat, &xs, &ys, &zs, &active);
    Ok(())
}

struct PreparedVoxelGrid {
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    active: HashSet<(usize, usize, usize)>,
}

fn min_torus_minor_radius(shape: &Shape) -> Option<f64> {
    match shape {
        Shape::Torus { minor_radius, .. } => Some(*minor_radius),
        Shape::Mirror { source, .. } | Shape::Fillet { source, .. } => min_torus_minor_radius(&source.shape),
        Shape::Boolean { a, b, .. } => match (
            min_torus_minor_radius(&a.shape),
            min_torus_minor_radius(&b.shape),
        ) {
            (Some(ra), Some(rb)) => Some(ra.min(rb)),
            (Some(r), None) | (None, Some(r)) => Some(r),
            (None, None) => None,
        },
        _ => None,
    }
}

fn is_voxel_meshed_shape(shape: &Shape) -> bool {
    match shape {
        Shape::Box { .. } | Shape::Cylinder { .. } | Shape::Sphere { .. } => false,
        Shape::Mirror { .. } => !matches!(unwrap_mirrored_shape(shape), Shape::Box { .. }),
        Shape::Imported { .. }
        | Shape::Boolean { .. }
        | Shape::Cone { .. }
        | Shape::Torus { .. }
        | Shape::Extrude2D { .. }
        | Shape::Revolve2D { .. }
        | Shape::Fillet { .. } => true,
    }
}

fn tri_touches_shape(feat: &ResolvedFeature, p0: DVec3, p1: DVec3, p2: DVec3) -> bool {
    let c = (p0 + p1 + p2) / 3.0;
    let samples = [
        c,
        p0.lerp(c, 0.02),
        p1.lerp(c, 0.02),
        p2.lerp(c, 0.02),
        ((p0 + p1) * 0.5).lerp(c, 0.02),
        ((p1 + p2) * 0.5).lerp(c, 0.02),
        ((p2 + p0) * 0.5).lerp(c, 0.02),
    ];
    samples.iter().any(|&pt| shape_contains_point(feat, pt))
}

fn quad_touches_shape(feat: &ResolvedFeature, q: [DVec3; 4]) -> bool {
    tri_touches_shape(feat, q[0], q[1], q[2]) || tri_touches_shape(feat, q[0], q[2], q[3])
}

fn match_axis_intervals(a: &[f64], b: &[f64], tol: f64) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    let mut ib = 0usize;
    for ia in 0..a.len().saturating_sub(1) {
        while ib + 1 < b.len() && b[ib] < a[ia] - tol {
            ib += 1;
        }
        if ib + 1 < b.len() && (b[ib] - a[ia]).abs() <= tol && (b[ib + 1] - a[ia + 1]).abs() <= tol {
            pairs.push((ia, ib));
        }
    }
    pairs
}

fn is_voxel_set_connected(active: &HashSet<(usize, usize, usize)>) -> bool {
    let Some(&seed) = active.iter().next() else {
        return true;
    };
    let mut visited: HashSet<(usize, usize, usize)> = HashSet::with_capacity(active.len());
    let mut queue = std::collections::VecDeque::new();
    visited.insert(seed);
    queue.push_back(seed);
    while let Some((ci, cj, ck)) = queue.pop_front() {
        for (di, dj, dk) in [(-1i32, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
            let (ni, nj, nk) = (ci as i32 + di, cj as i32 + dj, ck as i32 + dk);
            if ni >= 0 && nj >= 0 && nk >= 0 {
                let nb = (ni as usize, nj as usize, nk as usize);
                if active.contains(&nb) && visited.insert(nb) {
                    queue.push_back(nb);
                }
            }
        }
    }
    visited.len() == active.len()
}

fn build_conforming_voxel_states(
    features: &[ResolvedFeature],
    h_target: f64,
    mesh_cfg: &crate::model::MeshSettings,
    weld_tol: f64,
) -> Result<HashMap<usize, PreparedVoxelGrid>, String> {
    let all_voxel: Vec<usize> = features
        .iter()
        .enumerate()
        .filter(|(_, f)| is_voxel_meshed_shape(&f.shape))
        .map(|(d, _)| d)
        .collect();
    if all_voxel.len() < 2 {
        return Ok(HashMap::new());
    }
    // Only enroll voxel-meshed domains that actually touch at least one other voxel-meshed
    // domain on a shared bbox plane; disjoint multi-body domains keep their standard path.
    let mut has_touching_partner = vec![false; all_voxel.len()];
    for ai in 0..all_voxel.len() {
        for bi in (ai + 1)..all_voxel.len() {
            if bboxes_touch_on_plane(features[all_voxel[ai]].bbox, features[all_voxel[bi]].bbox, weld_tol).is_some() {
                has_touching_partner[ai] = true;
                has_touching_partner[bi] = true;
            }
        }
    }
    let voxel_indices: Vec<usize> = all_voxel
        .into_iter()
        .zip(has_touching_partner)
        .filter_map(|(d, touches)| if touches { Some(d) } else { None })
        .collect();
    if voxel_indices.len() < 2 {
        return Ok(HashMap::new());
    }
    let mut px = Vec::with_capacity(voxel_indices.len() * 2);
    let mut py = Vec::with_capacity(voxel_indices.len() * 2);
    let mut pz = Vec::with_capacity(voxel_indices.len() * 2);
    let mut h_eff = f64::INFINITY;
    let mut has_torus = false;
    for &d in &voxel_indices {
        let f = &features[d];
        px.push(f.bbox.min.x);
        px.push(f.bbox.max.x);
        py.push(f.bbox.min.y);
        py.push(f.bbox.max.y);
        pz.push(f.bbox.min.z);
        pz.push(f.bbox.max.z);
        let mut h_dom = h_target * mesh_cfg.domain_factor(d);
        if let Some(minor_radius) = min_torus_minor_radius(&f.shape) {
            has_torus = true;
            h_dom = h_dom.min((minor_radius * 0.75).max(1e-9));
        }
        h_eff = h_eff.min(h_dom);
    }
    if !h_eff.is_finite() || h_eff <= 0.0 {
        return Ok(HashMap::new());
    }
    let max_div = if has_torus { 44 } else { 30 };
    let max_total = if has_torus { 48_000 } else { 30_000 };
    let grid_tol = (h_eff * 1e-6).max(1e-11);
    let xs_all = subdivide_planes(px, h_eff, grid_tol, max_div);
    let ys_all = subdivide_planes(py, h_eff, grid_tol, max_div);
    let zs_all = subdivide_planes(pz, h_eff, grid_tol, max_div);
    let total_cells = xs_all.len().saturating_sub(1)
        .saturating_mul(ys_all.len().saturating_sub(1))
        .saturating_mul(zs_all.len().saturating_sub(1));
    if total_cells == 0 || total_cells > max_total {
        return Ok(HashMap::new());
    }

    let mut prepared: HashMap<usize, PreparedVoxelGrid> = HashMap::new();
    for &d in &voxel_indices {
        let feat = &features[d];
        let (Some(xs), Some(ys), Some(zs)) = (
            slice_coords(&xs_all, feat.bbox.min.x, feat.bbox.max.x, grid_tol),
            slice_coords(&ys_all, feat.bbox.min.y, feat.bbox.max.y, grid_tol),
            slice_coords(&zs_all, feat.bbox.min.z, feat.bbox.max.z, grid_tol),
        ) else {
            continue;
        };
        let nx = xs.len() - 1;
        let ny = ys.len() - 1;
        let nz = zs.len() - 1;
        let mut active: HashSet<(usize, usize, usize)> = HashSet::new();
        for k in 0..nz {
            let zc = 0.5 * (zs[k] + zs[k + 1]);
            for j in 0..ny {
                let yc = 0.5 * (ys[j] + ys[j + 1]);
                for i in 0..nx {
                    let xc = 0.5 * (xs[i] + xs[i + 1]);
                    if shape_contains_point(feat, DVec3::new(xc, yc, zc)) {
                        active.insert((i, j, k));
                    }
                }
            }
        }
        if !active.is_empty() {
            prepared.insert(d, PreparedVoxelGrid { xs, ys, zs, active });
        }
    }

    // Synchronize boundary-layer voxels across touching cut planes so curved split solids
    // produce matching interface faces on both sides of the shared plane under FormUnion.
    let active_ids: Vec<usize> = voxel_indices
        .iter()
        .copied()
        .filter(|d| prepared.contains_key(d))
        .collect();
    for _pass in 0..3 {
        let mut changed = false;
        for ai in 0..active_ids.len() {
            for bi in (ai + 1)..active_ids.len() {
                let da = active_ids[ai];
                let db = active_ids[bi];
                let Some((axis, plane)) = bboxes_touch_on_plane(features[da].bbox, features[db].bbox, weld_tol) else {
                    continue;
                };
                let da_max = [features[da].bbox.max.x, features[da].bbox.max.y, features[da].bbox.max.z][axis];
                let (neg, pos) = if (da_max - plane).abs() <= weld_tol * 4.0 {
                    (da, db)
                } else {
                    (db, da)
                };
                let (neg_g, pos_g) = (&prepared[&neg], &prepared[&pos]);
                let (neg_u, neg_v, pos_u, pos_v, neg_layer) = match axis {
                    0 => (&neg_g.ys, &neg_g.zs, &pos_g.ys, &pos_g.zs, neg_g.xs.len() - 2),
                    1 => (&neg_g.xs, &neg_g.zs, &pos_g.xs, &pos_g.zs, neg_g.ys.len() - 2),
                    _ => (&neg_g.xs, &neg_g.ys, &pos_g.xs, &pos_g.ys, neg_g.zs.len() - 2),
                };
                let u_pairs = match_axis_intervals(neg_u, pos_u, grid_tol * 4.0);
                let v_pairs = match_axis_intervals(neg_v, pos_v, grid_tol * 4.0);
                let mut add_neg = Vec::new();
                let mut add_pos = Vec::new();
                for &(iu_n, iu_p) in &u_pairs {
                    let u0 = neg_u[iu_n];
                    let u1 = neg_u[iu_n + 1];
                    for &(iv_n, iv_p) in &v_pairs {
                        let v0 = neg_v[iv_n];
                        let v1 = neg_v[iv_n + 1];
                        let (cell_n, cell_p, quad) = match axis {
                            0 => (
                                (neg_layer, iu_n, iv_n),
                                (0usize, iu_p, iv_p),
                                [
                                    DVec3::new(plane, u0, v0),
                                    DVec3::new(plane, u1, v0),
                                    DVec3::new(plane, u1, v1),
                                    DVec3::new(plane, u0, v1),
                                ],
                            ),
                            1 => (
                                (iu_n, neg_layer, iv_n),
                                (iu_p, 0usize, iv_p),
                                [
                                    DVec3::new(u0, plane, v0),
                                    DVec3::new(u1, plane, v0),
                                    DVec3::new(u1, plane, v1),
                                    DVec3::new(u0, plane, v1),
                                ],
                            ),
                            _ => (
                                (iu_n, iv_n, neg_layer),
                                (iu_p, iv_p, 0usize),
                                [
                                    DVec3::new(u0, v0, plane),
                                    DVec3::new(u1, v0, plane),
                                    DVec3::new(u1, v1, plane),
                                    DVec3::new(u0, v1, plane),
                                ],
                            ),
                        };
                        let has_n = neg_g.active.contains(&cell_n);
                        let has_p = pos_g.active.contains(&cell_p);
                        if has_p && !has_n && quad_touches_shape(&features[neg], quad) {
                            add_neg.push(cell_n);
                        } else if has_n && !has_p && quad_touches_shape(&features[pos], quad) {
                            add_pos.push(cell_p);
                        }
                    }
                }
                if !add_neg.is_empty() {
                    if let Some(g) = prepared.get_mut(&neg) {
                        for c in add_neg {
                            if g.active.insert(c) {
                                changed = true;
                            }
                        }
                    }
                }
                if !add_pos.is_empty() {
                    if let Some(g) = prepared.get_mut(&pos) {
                        for c in add_pos {
                            if g.active.insert(c) {
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    // Enforce Torus 6-neighbor connectivity after boundary-layer synchronization.
    for &d in &active_ids {
        if matches!(unwrap_mirrored_shape(&features[d].shape), Shape::Torus { .. }) {
            if let Some(g) = prepared.get(&d) {
                if !is_voxel_set_connected(&g.active) {
                    return Err(format!(
                        "[{}] 网格尺寸过大导致圆环管壁离散断裂，请加密网格或增大管半径 minor_radius",
                        features[d].name
                    ));
                }
            }
        }
    }
    Ok(prepared)
}

fn emit_voxel_grid(
    b: &mut MeshBuilder,
    feat: &ResolvedFeature,
    xs: &[f64],
    ys: &[f64],
    zs: &[f64],
    active: &HashSet<(usize, usize, usize)>,
) {
    let domain = feat.index;
    let bbox = feat.bbox;
    let nx = xs.len().saturating_sub(1);
    let ny = ys.len().saturating_sub(1);
    let nz = zs.len().saturating_sub(1);
    let base = b.nodes.len() as u32;
    let mut corner_map: HashMap<(usize, usize, usize), u32> = HashMap::new();
    let corner = |i: usize, j: usize, k: usize, b: &mut MeshBuilder, map: &mut HashMap<(usize, usize, usize), u32>| -> u32 {
        if let Some(&id) = map.get(&(i, j, k)) {
            return id;
        }
        let p = DVec3::new(xs[i], ys[j], zs[k]);
        let id = b.add_node(p);
        map.insert((i, j, k), id);
        id
    };
    let dirs: [(i32, i32, i32); 6] = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)];
    let mut sorted_cells: Vec<(usize, usize, usize)> = active.iter().copied().collect();
    sorted_cells.sort_unstable();
    for &(i, j, k) in &sorted_cells {
        let c000 = corner(i, j, k, b, &mut corner_map);
        let c100 = corner(i + 1, j, k, b, &mut corner_map);
        let c010 = corner(i, j + 1, k, b, &mut corner_map);
        let c001 = corner(i, j, k + 1, b, &mut corner_map);
        let c110 = corner(i + 1, j + 1, k, b, &mut corner_map);
        let c101 = corner(i + 1, j, k + 1, b, &mut corner_map);
        let c011 = corner(i, j + 1, k + 1, b, &mut corner_map);
        let c111 = corner(i + 1, j + 1, k + 1, b, &mut corner_map);
        let steps = [c100, c010, c001];
        let corners = [c000, c100, c010, c110, c001, c101, c011, c111];
        for perm in [[0usize, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            let v1 = steps[perm[0]];
            let v2 = corners[(1usize << perm[0]) | (1usize << perm[1])];
            b.add_tet(c000, v1, v2, c111, domain);
        }
        for (d, (di, dj, dk)) in dirs.iter().enumerate() {
            let ni = i as i32 + di;
            let nj = j as i32 + dj;
            let nk = k as i32 + dk;
            let is_inside = ni >= 0
                && nj >= 0
                && nk >= 0
                && (ni as usize) < nx
                && (nj as usize) < ny
                && (nk as usize) < nz
                && active.contains(&(ni as usize, nj as usize, nk as usize));
            if is_inside {
                continue;
            }
            let (q0, mut q1, q2, mut q3) = match d {
                0 => (c000, c001, c011, c010),
                1 => (c100, c110, c111, c101),
                2 => (c000, c100, c101, c001),
                3 => (c010, c011, c111, c110),
                4 => (c000, c010, c110, c100),
                _ => (c001, c101, c111, c011),
            };
            let p0 = DVec3::from_array(b.nodes[q0 as usize]);
            let p1 = DVec3::from_array(b.nodes[q1 as usize]);
            let p2 = DVec3::from_array(b.nodes[q2 as usize]);
            let p3 = DVec3::from_array(b.nodes[q3 as usize]);
            let out_dir = crate::geometry::bin_normal(d);
            if (p1 - p0).cross(p2 - p0).dot(out_dir) < 0.0 {
                std::mem::swap(&mut q1, &mut q3);
            }
            let face_center = (p0 + p1 + p2 + p3) * 0.25;
            let bin = match &feat.shape {
                Shape::Cone { .. } | Shape::Torus { .. } | Shape::Extrude2D { .. } | Shape::Revolve2D { .. } | Shape::Fillet { .. } | Shape::Mirror { .. } => {
                    crate::geometry::classify_shape_boundary_bin(feat, face_center, out_dir)
                }
                _ => d.min(5),
            };
            b.add_face(q0, q1, q2, domain, bin);
            b.add_face(q0, q2, q3, domain, bin);
        }
    }
    let node_count = b.nodes.len() as u32 - base;
    b.domains.push(DomainInfo {
        index: domain,
        name: feat.name.clone(),
        material: feat.material,
        node_offset: base,
        node_count,
        nodes: (base..base + node_count).collect(),
        bbox,
        native_tag: None,
        native_name: None,
    });
}

/// Exact Separating Axis Theorem (SAT) test for 3D interior overlap between two tetrahedra.
/// Returns `false` if the two tetrahedra are disjoint or penetrate by at most `eps` (weld tolerance).
fn tets_strictly_overlap(a: [DVec3; 4], b: [DVec3; 4], eps: f64) -> bool {
    let separated_on_cross = |u: DVec3, v: DVec3| -> bool {
        let u2 = u.length_squared();
        let v2 = v.length_squared();
        if u2 == 0.0 || v2 == 0.0 {
            return false;
        }
        let axis = u.cross(v);
        let len2 = axis.length_squared();
        // Scale-relative degeneracy check: skip near-parallel vectors (sin(theta) <= 1e-9).
        if len2 <= 1e-18 * u2 * v2 {
            return false;
        }
        let n = axis / len2.sqrt();
        let (mut min_a, mut max_a) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_b, mut max_b) = (f64::INFINITY, f64::NEG_INFINITY);
        for &p in &a {
            let proj = p.dot(n);
            min_a = min_a.min(proj);
            max_a = max_a.max(proj);
        }
        for &p in &b {
            let proj = p.dot(n);
            min_b = min_b.min(proj);
            max_b = max_b.max(proj);
        }
        max_a <= min_b + eps || max_b <= min_a + eps
    };
    const FACES: [[usize; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
    const EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    for f in FACES {
        if separated_on_cross(a[f[1]] - a[f[0]], a[f[2]] - a[f[0]]) {
            return false;
        }
        if separated_on_cross(b[f[1]] - b[f[0]], b[f[2]] - b[f[0]]) {
            return false;
        }
    }
    for (ai, aj) in EDGES {
        let ea = a[aj] - a[ai];
        for (bi, bj) in EDGES {
            if separated_on_cross(ea, b[bj] - b[bi]) {
                return false;
            }
        }
    }
    true
}

/// Reusable 3D uniform spatial grid for AABB broad-phase queries (shared across overlap checks,
/// identity-pair detection, FEM interface coupling, and Elmer Mortar BC patch partitioning).
pub(crate) struct UniformGrid3D {
    origin: DVec3,
    extent: DVec3,
    dims: [usize; 3],
    cells: Vec<Vec<usize>>,
}

impl UniformGrid3D {
    pub(crate) fn new(min: DVec3, max: DVec3, item_count: usize, max_res: usize) -> Self {
        let extent = (max - min).max(DVec3::splat(1e-12));
        let max_ext = extent.max_element();
        let cap = max_res.max(1) as f64;
        let base_n = (item_count as f64 / 4.0).cbrt().ceil().clamp(2.0, cap);
        let nx = ((extent.x / max_ext) * base_n).ceil().clamp(1.0, cap) as usize;
        let ny = ((extent.y / max_ext) * base_n).ceil().clamp(1.0, cap) as usize;
        let nz = ((extent.z / max_ext) * base_n).ceil().clamp(1.0, cap) as usize;
        Self {
            origin: min,
            extent,
            dims: [nx, ny, nz],
            cells: vec![Vec::new(); nx * ny * nz],
        }
    }

    fn cell_range(&self, mn: DVec3, mx: DVec3) -> ((usize, usize), (usize, usize), (usize, usize)) {
        let axis_rng = |lo: f64, hi: f64, origin: f64, span: f64, n: usize| -> (usize, usize) {
            let c0 = (((lo - origin) / span) * n as f64).floor() as isize;
            let c1 = (((hi - origin) / span) * n as f64).floor() as isize;
            (
                c0.clamp(0, n as isize - 1) as usize,
                c1.clamp(0, n as isize - 1) as usize,
            )
        };
        (
            axis_rng(mn.x, mx.x, self.origin.x, self.extent.x, self.dims[0]),
            axis_rng(mn.y, mx.y, self.origin.y, self.extent.y, self.dims[1]),
            axis_rng(mn.z, mx.z, self.origin.z, self.extent.z, self.dims[2]),
        )
    }

    pub(crate) fn insert(&mut self, mn: DVec3, mx: DVec3, idx: usize) {
        let ((x0, x1), (y0, y1), (z0, z1)) = self.cell_range(mn, mx);
        let [nx, ny, _] = self.dims;
        for iz in z0..=z1 {
            for iy in y0..=y1 {
                for ix in x0..=x1 {
                    self.cells[(iz * ny + iy) * nx + ix].push(idx);
                }
            }
        }
    }

    pub(crate) fn query_unique(
        &self,
        mn: DVec3,
        mx: DVec3,
        visited: &mut [u32],
        stamp: &mut u32,
        mut f: impl FnMut(usize) -> bool,
    ) {
        *stamp = stamp.wrapping_add(1);
        if *stamp == 0 {
            visited.fill(0);
            *stamp = 1;
        }
        let s = *stamp;
        let ((x0, x1), (y0, y1), (z0, z1)) = self.cell_range(mn, mx);
        let [nx, ny, _] = self.dims;
        for iz in z0..=z1 {
            for iy in y0..=y1 {
                for ix in x0..=x1 {
                    for &idx in &self.cells[(iz * ny + iy) * nx + ix] {
                        if visited[idx] == s {
                            continue;
                        }
                        visited[idx] = s;
                        if f(idx) {
                            return;
                        }
                    }
                }
            }
        }
    }
}

fn domains_have_overlapping_tets(
    nodes: &[[f64; 3]],
    tets: &[[u32; 4]],
    dom_a_tets: &[usize],
    dom_b_tets: &[usize],
    ov_min: DVec3,
    ov_max: DVec3,
    eps: f64,
) -> bool {
    let collect_in_overlap = |indices: &[usize]| -> Vec<([DVec3; 4], DVec3, DVec3)> {
        indices
            .iter()
            .filter_map(|&ti| {
                let tet = tets[ti];
                let pts = [
                    DVec3::from_array(nodes[tet[0] as usize]),
                    DVec3::from_array(nodes[tet[1] as usize]),
                    DVec3::from_array(nodes[tet[2] as usize]),
                    DVec3::from_array(nodes[tet[3] as usize]),
                ];
                let mn = pts[0].min(pts[1]).min(pts[2]).min(pts[3]);
                let mx = pts[0].max(pts[1]).max(pts[2]).max(pts[3]);
                if mx.x > ov_min.x + eps
                    && mn.x < ov_max.x - eps
                    && mx.y > ov_min.y + eps
                    && mn.y < ov_max.y - eps
                    && mx.z > ov_min.z + eps
                    && mn.z < ov_max.z - eps
                {
                    Some((pts, mn, mx))
                } else {
                    None
                }
            })
            .collect()
    };
    let fa = collect_in_overlap(dom_a_tets);
    let fb = collect_in_overlap(dom_b_tets);
    if fa.is_empty() || fb.is_empty() {
        return false;
    }

    let mut grid = UniformGrid3D::new(ov_min, ov_max, fb.len(), 32);
    for (idx, &(_, mnb, mxb)) in fb.iter().enumerate() {
        grid.insert(mnb, mxb, idx);
    }
    let mut visited = vec![0u32; fb.len()];
    let mut stamp = 0u32;
    let mut found = false;
    for &(pa, mna, mxa) in &fa {
        grid.query_unique(mna, mxa, &mut visited, &mut stamp, |idx| {
            let (pb, mnb, mxb) = fb[idx];
            if mxa.x <= mnb.x + eps
                || mxb.x <= mna.x + eps
                || mxa.y <= mnb.y + eps
                || mxb.y <= mna.y + eps
                || mxa.z <= mnb.z + eps
                || mxb.z <= mna.z + eps
            {
                return false;
            }
            if tets_strictly_overlap(pa, pb, eps) {
                found = true;
                return true;
            }
            false
        });
        if found {
            return true;
        }
    }
    false
}

/// Compute barycentric coordinates `[u, v, w]` of point `p` projected onto triangle `(a, b, c)`.
pub(crate) fn triangle_barycentric(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> Option<[f64; 3]> {
    let ab = b - a;
    let ac = c - a;
    let ab2 = ab.length_squared();
    let ac2 = ac.length_squared();
    if ab2 == 0.0 || ac2 == 0.0 {
        return None;
    }
    let n = ab.cross(ac);
    let area2_sq = n.length_squared();
    if area2_sq <= 1e-18 * ab2 * ac2 {
        return None;
    }
    let area2 = area2_sq.sqrt();
    let unit_n = n / area2;
    let q = p - unit_n * (p - a).dot(unit_n);
    let u = (b - q).cross(c - q).dot(unit_n) / area2;
    let v = (c - q).cross(a - q).dot(unit_n) / area2;
    let w = 1.0 - u - v;
    if u >= -1e-4 && v >= -1e-4 && w >= -1e-4 {
        let u = u.max(0.0);
        let v = v.max(0.0);
        let w = w.max(0.0);
        let s = u + v + w;
        if s > 0.0 {
            return Some([u / s, v / s, w / s]);
        }
    }
    None
}

/// Compute the 2D Sutherland-Hodgman overlap polygon of two nearly coplanar triangles `a` and `b`
/// in 3D space. Returns `Some(polygon_3d)` only when the intersection has strictly positive area
/// (excluding edge-only or vertex-only touches) and every vertex of the overlap lies within `tol`
/// of both triangle planes.
pub(crate) fn coplanar_triangle_overlap(a: [DVec3; 3], b: [DVec3; 3], tol: f64) -> Option<Vec<DVec3>> {
    let ea1 = a[1] - a[0];
    let ea2 = a[2] - a[0];
    let na_raw = ea1.cross(ea2);
    let na2 = na_raw.length_squared();
    let scale_a = ea1.length_squared() * ea2.length_squared();
    if scale_a == 0.0 || na2 <= 1e-18 * scale_a {
        return None;
    }
    let area_a2 = na2.sqrt();
    let na = na_raw / area_a2;

    let eb1 = b[1] - b[0];
    let eb2 = b[2] - b[0];
    let nb_raw = eb1.cross(eb2);
    let nb2 = nb_raw.length_squared();
    let scale_b = eb1.length_squared() * eb2.length_squared();
    if scale_b == 0.0 || nb2 <= 1e-18 * scale_b {
        return None;
    }
    let area_b2 = nb2.sqrt();
    let nb = nb_raw / area_b2;

    // Quick plane rejection: if all vertices of b lie strictly on one side of plane a beyond tol.
    let db0 = (b[0] - a[0]).dot(na);
    let db1 = (b[1] - a[0]).dot(na);
    let db2 = (b[2] - a[0]).dot(na);
    if (db0 > tol && db1 > tol && db2 > tol) || (db0 < -tol && db1 < -tol && db2 < -tol) {
        return None;
    }

    // Orthonormal 2D basis in plane a.
    let t1 = ea1.normalize();
    let t2 = na.cross(t1);
    let to_2d = |p: DVec3| -> [f64; 2] {
        let d = p - a[0];
        [d.dot(t1), d.dot(t2)]
    };

    let mut poly: Vec<[f64; 2]> = b.iter().map(|&p| to_2d(p)).collect();
    // Ensure triangle b's 2D projection is counter-clockwise; triangle a is CCW in (t1, t2) since t1 x t2 = na.
    let tri_a2 = [to_2d(a[0]), to_2d(a[1]), to_2d(a[2])];
    let cross2 = |o: [f64; 2], p: [f64; 2], q: [f64; 2]| -> f64 {
        (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    };
    if cross2(poly[0], poly[1], poly[2]) < 0.0 {
        poly.reverse();
    }

    // Clip `poly` against the 3 directed half-planes of `tri_a2` using scale-relative slack.
    let clip_eps = 1e-12 * area_a2;
    let denom_eps = 1e-30 * area_a2;
    for e in 0..3 {
        let p0 = tri_a2[e];
        let p1 = tri_a2[(e + 1) % 3];
        if poly.is_empty() {
            return None;
        }
        let mut out = Vec::with_capacity(poly.len() + 1);
        let mut prev = *poly.last().unwrap();
        let mut prev_d = cross2(p0, p1, prev);
        for &curr in &poly {
            let curr_d = cross2(p0, p1, curr);
            let prev_in = prev_d >= -clip_eps;
            let curr_in = curr_d >= -clip_eps;
            if curr_in != prev_in {
                let denom = prev_d - curr_d;
                if denom.abs() > denom_eps {
                    let t = (prev_d / denom).clamp(0.0, 1.0);
                    out.push([prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])]);
                }
            }
            if curr_in {
                out.push(curr);
            }
            prev = curr;
            prev_d = curr_d;
        }
        poly = out;
    }
    if poly.len() < 3 {
        return None;
    }

    // Compute 2D overlap area; require strictly positive area to reject edge/vertex-only touches.
    let mut area2 = 0.0f64;
    for k in 1..(poly.len() - 1) {
        area2 += cross2(poly[0], poly[k], poly[k + 1]);
    }
    let min_area2 = 1e-10 * area_a2.min(area_b2);
    if area2.abs() <= min_area2 {
        return None;
    }

    // Map back to 3D on plane a and verify every overlap vertex lies within `tol` of plane b as well.
    let mut poly_3d = Vec::with_capacity(poly.len());
    for [u, v] in poly {
        let pt = a[0] + t1 * u + t2 * v;
        if (pt - b[0]).dot(nb).abs() > tol {
            return None;
        }
        poly_3d.push(pt);
    }
    Some(poly_3d)
}

/// Compute true winding-independent outward unit normals for every boundary face using the
/// opposite vertex of its parent tetrahedron.
pub(crate) fn boundary_face_outward_normals(
    nodes: &[[f64; 3]],
    tets: &[[u32; 4]],
    boundary_faces: &[BoundaryFace],
) -> Vec<Option<DVec3>> {
    let mut face_opp: HashMap<[u32; 3], DVec3> = HashMap::with_capacity(tets.len() * 2);
    const TET_FACES: [([usize; 3], usize); 4] = [
        ([0, 1, 2], 3),
        ([0, 1, 3], 2),
        ([0, 2, 3], 1),
        ([1, 2, 3], 0),
    ];
    for tet in tets {
        for (f, opp) in TET_FACES {
            let mut key = [tet[f[0]], tet[f[1]], tet[f[2]]];
            key.sort_unstable();
            face_opp
                .entry(key)
                .or_insert_with(|| DVec3::from_array(nodes[tet[opp] as usize]));
        }
    }
    boundary_faces
        .iter()
        .map(|f| {
            let p0 = DVec3::from_array(nodes[f.tri[0] as usize]);
            let p1 = DVec3::from_array(nodes[f.tri[1] as usize]);
            let p2 = DVec3::from_array(nodes[f.tri[2] as usize]);
            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let n = e1.cross(e2);
            let len2 = n.length_squared();
            let scale2 = e1.length_squared() * e2.length_squared();
            if scale2 == 0.0 || len2 <= 1e-18 * scale2 {
                return None;
            }
            let mut outward = n / len2.sqrt();
            let mut key = f.tri;
            key.sort_unstable();
            if let Some(&opp) = face_opp.get(&key) {
                if (opp - p0).dot(outward) > 0.0 {
                    outward = -outward;
                }
            }
            Some(outward)
        })
        .collect()
}

/// Automatically detect touching-interface Identity Pairs between distinct domains under FormAssembly.
/// Uses true outward normals (derived from parent tetrahedra), a 3D uniform spatial grid, and exact
/// 2D triangle-triangle overlap clipping so narrow partial-face strips are caught while edge-only
/// touches and positive clearances (> `tol`) are excluded.
/// Reconstruct FormAssembly identity-pair coupling metadata on an imported or Gmsh-generated mesh.
pub fn populate_imported_identity_pairs(
    mesh: &mut MeshData,
    project: &Project,
    params: &HashMap<String, f64>,
) {
    if project.geometry_finalization != GeometryFinalization::FormAssembly || mesh.domains.len() <= 1 {
        return;
    }
    if let Ok(features) = resolve_features(project, params) {
        if features.len() >= mesh.domains.len() {
            let max_ext = mesh.bbox.extents().max_element();
            let contact_tol = (max_ext * 1e-6).max(1e-9);
            mesh.identity_pairs = detect_identity_pairs(
                &mesh.nodes,
                &mesh.tets,
                &mesh.boundary_faces,
                &features,
                &project.identity_pairs,
                project.identity_pairs_initialized,
                contact_tol,
            );
        }
    }
}

fn detect_identity_pairs(
    nodes: &[[f64; 3]],
    tets: &[[u32; 4]],
    boundary_faces: &[BoundaryFace],
    features: &[ResolvedFeature],
    existing: &[IdentityPair],
    default_enabled: bool,
    tol: f64,
) -> Vec<IdentityPair> {
    let normals = boundary_face_outward_normals(nodes, tets, boundary_faces);

    struct FaceRec {
        pts: [DVec3; 3],
        outward: DVec3,
        boundary_id: u32,
        mn: DVec3,
        mx: DVec3,
    }

    let mut per_dom: Vec<Vec<FaceRec>> = (0..features.len()).map(|_| Vec::new()).collect();
    for (f, opt_n) in boundary_faces.iter().zip(normals) {
        let Some(outward) = opt_n else {
            continue;
        };
        let dom = f.domain as usize;
        if dom >= features.len() {
            continue;
        }
        let p0 = DVec3::from_array(nodes[f.tri[0] as usize]);
        let p1 = DVec3::from_array(nodes[f.tri[1] as usize]);
        let p2 = DVec3::from_array(nodes[f.tri[2] as usize]);
        per_dom[dom].push(FaceRec {
            pts: [p0, p1, p2],
            outward,
            boundary_id: f.boundary_id,
            mn: p0.min(p1).min(p2),
            mx: p0.max(p1).max(p2),
        });
    }

    let mut pairs = Vec::new();
    let mut next_id = 1u32;
    let pad = DVec3::splat(tol);

    for i in 0..features.len() {
        if per_dom[i].is_empty() {
            continue;
        }
        for j in (i + 1)..features.len() {
            if per_dom[j].is_empty() {
                continue;
            }
            let c_min = (features[i].bbox.min - pad).max(features[j].bbox.min - pad);
            let c_max = (features[i].bbox.max + pad).min(features[j].bbox.max + pad);
            if c_max.x < c_min.x || c_max.y < c_min.y || c_max.z < c_min.z {
                continue;
            }
            let in_box = |mn: DVec3, mx: DVec3| -> bool {
                mx.x >= c_min.x
                    && mn.x <= c_max.x
                    && mx.y >= c_min.y
                    && mn.y <= c_max.y
                    && mx.z >= c_min.z
                    && mn.z <= c_max.z
            };
            let fi: Vec<&FaceRec> = per_dom[i].iter().filter(|f| in_box(f.mn, f.mx)).collect();
            let fj: Vec<&FaceRec> = per_dom[j].iter().filter(|f| in_box(f.mn, f.mx)).collect();
            if fi.is_empty() || fj.is_empty() {
                continue;
            }

            let mut grid = UniformGrid3D::new(c_min, c_max, fj.len(), 24);
            for (ti, t) in fj.iter().enumerate() {
                grid.insert(t.mn - pad, t.mx + pad, ti);
            }
            let mut visited = vec![0u32; fj.len()];
            let mut stamp = 0u32;
            let mut src_set: HashSet<u32> = HashSet::new();
            let mut dst_set: HashSet<u32> = HashSet::new();

            for q in &fi {
                grid.query_unique(q.mn - pad, q.mx + pad, &mut visited, &mut stamp, |ti| {
                    let t = fj[ti];
                    if q.outward.dot(t.outward) > -0.7 {
                        return false;
                    }
                    if coplanar_triangle_overlap(q.pts, t.pts, tol).is_some() {
                        src_set.insert(q.boundary_id);
                        dst_set.insert(t.boundary_id);
                    }
                    false
                });
            }

            if !src_set.is_empty() && !dst_set.is_empty() {
                let mut source_boundaries: Vec<u32> = src_set.into_iter().collect();
                let mut destination_boundaries: Vec<u32> = dst_set.into_iter().collect();
                source_boundaries.sort_unstable();
                destination_boundaries.sort_unstable();
                let key = format!("{i}|{j}");
                let (enabled, name) = existing
                    .iter()
                    .find(|o| (!o.key.is_empty() && o.key == key) || (o.domain_a == i && o.domain_b == j))
                    .map(|o| {
                        let nm = if o.name.trim().is_empty() {
                            format!("一致对 {next_id} (ap{next_id})")
                        } else {
                            o.name.clone()
                        };
                        (o.enabled, nm)
                    })
                    .unwrap_or_else(|| (default_enabled, format!("一致对 {next_id} (ap{next_id})")));
                pairs.push(IdentityPair {
                    id: next_id,
                    name,
                    enabled,
                    domain_a: i,
                    domain_b: j,
                    source_boundaries,
                    destination_boundaries,
                    key,
                    thermal_conductance: String::new(),
                    contact_stiffness: String::new(),
                });
                next_id += 1;
            }
        }
    }
    pairs
}

/// Returns true only when two bounding boxes touch on *exactly one* axis (within `tol`)
/// while overlapping with positive area on the other two axes (true planar face contact).
fn bboxes_touch_on_plane(a: Bounds, b: Bounds, tol: f64) -> Option<(usize, f64)> {
    let min_a = [a.min.x, a.min.y, a.min.z];
    let max_a = [a.max.x, a.max.y, a.max.z];
    let min_b = [b.min.x, b.min.y, b.min.z];
    let max_b = [b.max.x, b.max.y, b.max.z];
    let ov = [
        max_a[0].min(max_b[0]) - min_a[0].max(min_b[0]),
        max_a[1].min(max_b[1]) - min_a[1].max(min_b[1]),
        max_a[2].min(max_b[2]) - min_a[2].max(min_b[2]),
    ];
    for axis in 0..3 {
        let other1 = (axis + 1) % 3;
        let other2 = (axis + 2) % 3;
        if ov[axis].abs() <= tol && ov[other1] > tol && ov[other2] > tol {
            let plane = if (max_a[axis] - min_b[axis]).abs() <= tol {
                0.5 * (max_a[axis] + min_b[axis])
            } else {
                0.5 * (min_a[axis] + max_b[axis])
            };
            return Some((axis, plane));
        }
    }
    None
}

/// COMSOL "形成联合体" finalization: weld coincident nodes *across distinct domains* within `tol`,
/// deduplicate identical tetrahedra, remove internal interface triangles via tet-face incidence
/// (winding-independent), and reject non-conforming planar contacts.
fn weld_shared_nodes_and_interfaces(
    b: &mut MeshBuilder,
    features: &[ResolvedFeature],
    tol: f64,
) -> Result<(), String> {
    let mut orig_domain = vec![u32::MAX; b.nodes.len()];
    for d in &b.domains {
        let start = d.node_offset as usize;
        let end = (start + d.node_count as usize).min(orig_domain.len());
        for slot in &mut orig_domain[start..end] {
            *slot = d.index as u32;
        }
    }

    let inv = 1.0 / tol.max(1e-12);
    let tol_sq = tol * tol;
    let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
    let mut new_nodes: Vec<[f64; 3]> = Vec::with_capacity(b.nodes.len());
    let mut canon_domains: Vec<Vec<u32>> = Vec::with_capacity(b.nodes.len());
    let mut remap: Vec<u32> = Vec::with_capacity(b.nodes.len());

    for (idx, &p) in b.nodes.iter().enumerate() {
        let dom = orig_domain[idx];
        let gx = (p[0] * inv).floor() as i64;
        let gy = (p[1] * inv).floor() as i64;
        let gz = (p[2] * inv).floor() as i64;
        let mut found = None;
        'search: for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                        for &cand in bucket {
                            if canon_domains[cand as usize].contains(&dom) {
                                continue;
                            }
                            let q = new_nodes[cand as usize];
                            let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
                            if d2 <= tol_sq {
                                found = Some(cand);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let id = match found {
            Some(existing) => {
                canon_domains[existing as usize].push(dom);
                existing
            }
            None => {
                let id = new_nodes.len() as u32;
                new_nodes.push(p);
                canon_domains.push(vec![dom]);
                grid.entry((gx, gy, gz)).or_default().push(id);
                id
            }
        };
        remap.push(id);
    }

    if new_nodes.len() < b.nodes.len() {
        b.nodes = new_nodes;
        // Remap and deduplicate identical tetrahedra (prevents double-counting overlapping identical solids).
        let mut seen_tets: HashSet<[u32; 4]> = HashSet::with_capacity(b.tets.len());
        let mut new_tets = Vec::with_capacity(b.tets.len());
        let mut new_tet_dom = Vec::with_capacity(b.tet_domain.len());
        for (mut tet, dom) in b.tets.drain(..).zip(b.tet_domain.drain(..)) {
            for v in &mut tet {
                *v = remap[*v as usize];
            }
            let mut key = tet;
            key.sort_unstable();
            if seen_tets.insert(key) {
                new_tets.push(tet);
                new_tet_dom.push(dom);
            }
        }
        b.tets = new_tets;
        b.tet_domain = new_tet_dom;

        // Count how many surviving tetrahedra share each triangle face (winding-independent).
        let mut tet_face_count: HashMap<[u32; 3], u8> = HashMap::with_capacity(b.tets.len() * 2);
        for tet in &b.tets {
            for tri in [
                [tet[0], tet[1], tet[2]],
                [tet[0], tet[1], tet[3]],
                [tet[0], tet[2], tet[3]],
                [tet[1], tet[2], tet[3]],
            ] {
                let mut key = tri;
                key.sort_unstable();
                let e = tet_face_count.entry(key).or_insert(0);
                *e = e.saturating_add(1);
            }
        }

        // Keep each exterior boundary face (incident to exactly 1 surviving tet) at most once.
        let mut seen_ext: HashSet<[u32; 3]> = HashSet::with_capacity(b.boundary_faces.len());
        b.boundary_faces.retain_mut(|face| {
            for v in &mut face.tri {
                *v = remap[*v as usize];
            }
            let mut key = face.tri;
            key.sort_unstable();
            tet_face_count.get(&key).copied().unwrap_or(0) == 1 && seen_ext.insert(key)
        });

        // Refresh per-domain explicit sorted node lists after node welding.
        let mut dom_nodes: Vec<Vec<u32>> = vec![Vec::new(); b.domains.len()];
        for (tet, &dom) in b.tets.iter().zip(&b.tet_domain) {
            if let Some(list) = dom_nodes.get_mut(dom as usize) {
                list.extend(tet.iter().copied());
            }
        }
        for (d, mut list) in b.domains.iter_mut().zip(dom_nodes) {
            list.sort_unstable();
            list.dedup();
            d.node_offset = list.first().copied().unwrap_or(0);
            d.node_count = list.len() as u32;
            d.nodes = list;
        }
    }

    // 1. Detect volumetric overlaps between distinct domains that still both hold surviving tetrahedra.
    // (Identical duplicated solids already had their second domain's tets deduplicated away.)
    let mut dom_has_tets = vec![false; features.len()];
    for &dom in &b.tet_domain {
        if let Some(slot) = dom_has_tets.get_mut(dom as usize) {
            *slot = true;
        }
    }
    let mut cached_domain_tets: Option<Vec<Vec<usize>>> = None;
    for i in 0..features.len() {
        if !dom_has_tets[i] {
            continue;
        }
        for j in (i + 1)..features.len() {
            if !dom_has_tets[j] {
                continue;
            }
            let ov_min = features[i].bbox.min.max(features[j].bbox.min);
            let ov_max = features[i].bbox.max.min(features[j].bbox.max);
            if ov_max.x - ov_min.x <= tol || ov_max.y - ov_min.y <= tol || ov_max.z - ov_min.z <= tol {
                continue;
            }
            if shapes_provably_disjoint(&features[i], &features[j]) {
                continue;
            }
            let both_primitives = matches!(
                features[i].shape,
                Shape::Box { .. } | Shape::Cylinder { .. } | Shape::Sphere { .. }
            ) && matches!(
                features[j].shape,
                Shape::Box { .. } | Shape::Cylinder { .. } | Shape::Sphere { .. }
            );
            // For analytic primitives, !shapes_provably_disjoint is exact 3D overlap.
            // For Boolean/Imported domains, use a spatial-grid-accelerated SAT tet-tet overlap test
            // so complementary voxelized Booleans never false-positive and overlaps deeper than the
            // weld tolerance `tol` are rejected (contacts within `tol` are treated as touching).
            let has_vol_overlap = if both_primitives {
                true
            } else {
                let per_dom = cached_domain_tets.get_or_insert_with(|| {
                    let mut grouped = vec![Vec::new(); features.len()];
                    for (ti, &dom) in b.tet_domain.iter().enumerate() {
                        if let Some(bucket) = grouped.get_mut(dom as usize) {
                            bucket.push(ti);
                        }
                    }
                    grouped
                });
                domains_have_overlapping_tets(&b.nodes, &b.tets, &per_dom[i], &per_dom[j], ov_min, ov_max, tol)
            };
            if has_vol_overlap {
                return Err(format!(
                    "形成联合体失败：域 {} ({}) 与域 {} ({}) 存在三维体积重叠。请先使用布尔并集/差集，或将几何完成方式切换为“形成装配”。",
                    i + 1, features[i].name, j + 1, features[j].name
                ));
            }
        }
    }

    // 2. Verify no planar-touching domain pair still has unmatched exterior contact faces
    // intersecting the neighbor solid (7-point triangle sampling catches partial cap overlaps too).
    for i in 0..features.len() {
        for j in (i + 1)..features.len() {
            let Some((axis, plane)) = bboxes_touch_on_plane(features[i].bbox, features[j].bbox, tol) else {
                continue;
            };
            let has_unmatched_contact = b.boundary_faces.iter().any(|face| {
                let other_idx = if face.domain as usize == i {
                    j
                } else if face.domain as usize == j {
                    i
                } else {
                    return false;
                };
                let p0 = DVec3::from_array(b.nodes[face.tri[0] as usize]);
                let p1 = DVec3::from_array(b.nodes[face.tri[1] as usize]);
                let p2 = DVec3::from_array(b.nodes[face.tri[2] as usize]);
                let c = (p0 + p1 + p2) / 3.0;
                if ([c.x, c.y, c.z][axis] - plane).abs() > tol * 4.0 {
                    return false;
                }
                let samples = [
                    c,
                    p0.lerp(c, 0.02),
                    p1.lerp(c, 0.02),
                    p2.lerp(c, 0.02),
                    ((p0 + p1) * 0.5).lerp(c, 0.02),
                    ((p1 + p2) * 0.5).lerp(c, 0.02),
                    ((p2 + p0) * 0.5).lerp(c, 0.02),
                ];
                samples.iter().any(|&pt| shape_contains_point(&features[other_idx], pt))
            });
            if has_unmatched_contact {
                return Err(format!(
                    "形成联合体失败：域 {} ({}) 与域 {} ({}) 的接触面网格不共形，无法完成完整界面焊接。请先使用布尔并集/组合，或将几何完成方式切换为“形成装配”。",
                    i + 1, features[i].name, j + 1, features[j].name
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::resolve_features;

    #[test]
    fn demo_box_mesh_is_consistent() {
        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        let params = project.param_map();
        let mesh = generate_mesh(&project, &params).unwrap();
        // 12 x 8 x 2 cells -> 13*9*3 nodes, 6 tets per cell.
        assert_eq!(mesh.nodes.len(), 13 * 9 * 3);
        assert_eq!(mesh.tets.len(), 12 * 8 * 2 * 6);
        assert_eq!(mesh.boundary_faces.len(), 4 * (12 * 8 + 12 * 2 + 8 * 2));
        let area: f64 = mesh.boundaries.iter().map(|b| b.area).sum();
        let (l, w, h) = (0.12, 0.08, 0.02);
        let expected = 2.0 * (l * w + l * h + w * h);
        assert!((area - expected).abs() < 1e-10, "area {area} vs {expected}");
        let center = DVec3::new(0.0, 0.0, 0.01);
        assert!(mesh.locate(center).is_some());
        let values: Vec<f64> = mesh.nodes.iter().map(|p| p[2] * 100.0).collect();
        let v = mesh.interpolate(&values, center).unwrap();
        assert!((v - 1.0).abs() < 1e-9);
    }

    #[test]
    fn imported_stl_cube_meshes() {
        use crate::geometry::import_mesh_file;
        use crate::model::{GeometryFeature, GeometryKind};
        // ASCII STL for a 40 mm cube [0, 0.04]^3: 12 outward-oriented triangles.
        let a = 0.04f32;
        let mut stl = String::from("solid cube\n");
        let quads: [[[f32; 3]; 4]; 6] = [
            [[0.0, 0.0, 0.0], [0.0, 0.0, a], [0.0, a, a], [0.0, a, 0.0]],
            [[a, 0.0, 0.0], [a, a, 0.0], [a, a, a], [a, 0.0, a]],
            [[0.0, 0.0, 0.0], [a, 0.0, 0.0], [a, 0.0, a], [0.0, 0.0, a]],
            [[0.0, a, 0.0], [0.0, a, a], [a, a, a], [a, a, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, a, 0.0], [a, a, 0.0], [a, 0.0, 0.0]],
            [[0.0, 0.0, a], [a, 0.0, a], [a, a, a], [0.0, a, a]],
        ];
        for q in quads {
            for tri in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                stl.push_str("  facet normal 0 0 1\n    outer loop\n");
                for v in tri {
                    stl.push_str(&format!("      vertex {} {} {}\n", v[0], v[1], v[2]));
                }
                stl.push_str("    endloop\n  endfacet\n");
            }
        }
        stl.push_str("endsolid cube\n");
        let dir = std::env::temp_dir().join("comsolui_stl_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cube.stl");
        std::fs::write(&path, stl).unwrap();
        let (source, triangles) = import_mesh_file(&path).unwrap();
        assert_eq!(triangles.len(), 12);
        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        project.geometry = vec![GeometryFeature {
            name: "导入立方体".into(),
            kind: GeometryKind::Imported { source, triangles, scale: "1".to_owned() },
            position: ["0".into(), "0".into(), "0".into()],
            material: 1,
        }];
        let params = project.param_map();
        let mesh = generate_mesh(&project, &params).unwrap();
        assert!(!mesh.tets.is_empty());
        assert!(mesh.locate(DVec3::new(0.02, 0.02, 0.02)).is_some());
        let area: f64 = mesh.boundaries.iter().map(|b| b.area).sum();
        assert!((area - 6.0 * 0.04 * 0.04).abs() < 1e-6, "voxel boundary area {area}");
        assert_eq!(mesh.nodes.len(), 13 * 13 * 13); // 40 mm cube / (40 mm / 12) = 12 cells per side
        assert_eq!(mesh.tets.len(), 12 * 12 * 12 * 6);
    }

    #[test]
    fn cylinder_and_sphere_meshes_generate() {
        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        project.geometry = vec![
            crate::model::GeometryFeature {
                name: "圆柱".into(),
                kind: crate::model::GeometryKind::Cylinder { radius: "0.04".into(), height: "0.06".into() },
                position: ["0".into(), "0".into(), "0".into()],
                material: 1,
            },
            crate::model::GeometryFeature {
                name: "球".into(),
                kind: crate::model::GeometryKind::Sphere { radius: "0.03".into() },
                position: ["0.12".into(), "0".into(), "0".into()],
                material: 0,
            },
        ];
        let params = project.param_map();
        let features = resolve_features(&project, &params).unwrap();
        assert_eq!(features.len(), 2);
        let mesh = generate_mesh(&project, &params).unwrap();
        assert!(mesh.tets.len() > 500);
        assert!(mesh.boundaries.iter().all(|b| b.area >= 0.0));
        let cyl_vol = std::f64::consts::PI * 0.04 * 0.04 * 0.06;
        let sph_vol = 4.0 / 3.0 * std::f64::consts::PI * 0.03f64.powi(3);
        let mut vol = 0.0;
        for tet in &mesh.tets {
            let p: Vec<DVec3> = tet.iter().map(|&i| mesh.node_vec(i)).collect();
            vol += (p[1] - p[0]).dot((p[2] - p[0]).cross(p[3] - p[0])).abs() / 6.0;
        }
        let expected = cyl_vol + sph_vol;
        assert!((vol - expected).abs() / expected < 0.06, "volume {vol} vs {expected}");
    }

    #[test]
    fn boolean_union_difference_intersection_volumes() {
        use crate::model::{BooleanOp, GeometryFeature, GeometryKind};

        let box_a = GeometryFeature {
            name: "A".into(),
            kind: GeometryKind::Box { width: "0.04".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0".into(), "0".into(), "0".into()],
            material: 1,
        };
        let box_b = GeometryFeature {
            name: "B".into(),
            kind: GeometryKind::Box { width: "0.04".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0.02".into(), "0".into(), "0".into()],
            material: 1,
        };
        let mesh_vol = |op: BooleanOp| -> f64 {
            let mut project = Project::demo();
            project.mesh.preset = MeshPreset::Coarser;
            project.geometry = vec![GeometryFeature {
                name: format!("bool_{}", op.code()),
                kind: GeometryKind::Boolean {
                    op,
                    a: Box::new(box_a.clone()),
                    b: Box::new(box_b.clone()),
                },
                position: ["0".into(), "0".into(), "0".into()],
                material: 1,
            }];
            let params = project.param_map();
            let mesh = generate_mesh(&project, &params).unwrap();
            assert!(!mesh.tets.is_empty());
            mesh.tets
                .iter()
                .map(|tet| {
                    let p0 = mesh.node_vec(tet[0]);
                    let p1 = mesh.node_vec(tet[1]);
                    let p2 = mesh.node_vec(tet[2]);
                    let p3 = mesh.node_vec(tet[3]);
                    (p1 - p0).dot((p2 - p0).cross(p3 - p0)).abs() / 6.0
                })
                .sum()
        };

        let v_box = 0.04 * 0.04 * 0.04;
        let v_union = mesh_vol(BooleanOp::Union);
        let v_diff = mesh_vol(BooleanOp::Difference);
        let v_inter = mesh_vol(BooleanOp::Intersection);
        // Overlapping 50% along X: Union = 1.5*V, Difference = 0.5*V, Intersection = 0.5*V.
        assert!((v_union - 1.5 * v_box).abs() / (1.5 * v_box) < 0.08, "union vol {v_union}");
        assert!((v_diff - 0.5 * v_box).abs() / (0.5 * v_box) < 0.12, "diff vol {v_diff}");
        assert!((v_inter - 0.5 * v_box).abs() / (0.5 * v_box) < 0.08, "inter vol {v_inter}");
    }

    #[test]
    fn form_union_welds_nodes_and_interfaces_vs_form_assembly() {
        use crate::model::{GeometryFeature, GeometryFinalization, GeometryKind};

        let make_project = |fin: GeometryFinalization| {
            let mut project = Project::demo();
            project.mesh.preset = MeshPreset::Coarser;
            project.geometry_finalization = fin;
            project.geometry = vec![
                GeometryFeature {
                    name: "左块".into(),
                    kind: GeometryKind::Box { width: "0.04".into(), depth: "0.04".into(), height: "0.04".into() },
                    position: ["-0.02".into(), "0".into(), "0".into()],
                    material: 1,
                },
                GeometryFeature {
                    name: "右块".into(),
                    kind: GeometryKind::Box { width: "0.04".into(), depth: "0.04".into(), height: "0.04".into() },
                    position: ["0.02".into(), "0".into(), "0".into()],
                    material: 0,
                },
            ];
            project
        };

        let p_union = make_project(GeometryFinalization::FormUnion);
        let p_asm = make_project(GeometryFinalization::FormAssembly);
        let m_union = generate_mesh(&p_union, &p_union.param_map()).unwrap();
        let m_asm = generate_mesh(&p_asm, &p_asm.param_map()).unwrap();

        assert_eq!(m_union.tets.len(), m_asm.tets.len());
        assert!(
            m_union.nodes.len() < m_asm.nodes.len(),
            "FormUnion should weld shared interface nodes: {} vs {}",
            m_union.nodes.len(),
            m_asm.nodes.len()
        );
        assert!(
            m_union.boundary_faces.len() < m_asm.boundary_faces.len(),
            "FormUnion should drop internal shared interface faces: {} vs {}",
            m_union.boundary_faces.len(),
            m_asm.boundary_faces.len()
        );
        // Domain explicit node lists remain exact after welding.
        assert!(!m_union.domains[0].nodes.is_empty());
        assert!(!m_union.domains[1].nodes.is_empty());
        assert_eq!(m_union.domains[1].nodes.len(), m_union.domains[1].node_count as usize);
    }

    #[test]
    fn form_union_conforms_touching_boxes_of_different_sizes() {
        use crate::model::{GeometryFeature, GeometryFinalization, GeometryKind};

        let mut project = Project::demo();
        project.mesh.preset = MeshPreset::Coarser;
        project.geometry_finalization = GeometryFinalization::FormUnion;
        // 0.04m cross-section touching 0.03m cross-section along X (HeyDeer/Gitar regression case).
        project.geometry = vec![
            GeometryFeature {
                name: "大块".into(),
                kind: GeometryKind::Box { width: "0.06".into(), depth: "0.04".into(), height: "0.04".into() },
                position: ["-0.03".into(), "0".into(), "0".into()],
                material: 1,
            },
            GeometryFeature {
                name: "小块".into(),
                kind: GeometryKind::Box { width: "0.06".into(), depth: "0.03".into(), height: "0.03".into() },
                position: ["0.03".into(), "0".into(), "0".into()],
                material: 0,
            },
        ];
        let m_union = generate_mesh(&project, &project.param_map()).unwrap();
        let mut p_asm = project.clone();
        p_asm.geometry_finalization = GeometryFinalization::FormAssembly;
        let m_asm = generate_mesh(&p_asm, &p_asm.param_map()).unwrap();

        let d0: HashSet<u32> = m_union.domains[0].nodes.iter().copied().collect();
        let shared = m_union.domains[1].nodes.iter().filter(|n| d0.contains(n)).count();
        assert!(shared >= 9, "different-size boxes should share welded interface nodes, got {shared}");
        assert_eq!(
            m_union.nodes.len(),
            m_union.domains[0].nodes.len() + m_union.domains[1].nodes.len() - shared
        );
        let asm_d0: HashSet<u32> = m_asm.domains[0].nodes.iter().copied().collect();
        let asm_shared = m_asm.domains[1].nodes.iter().filter(|n| asm_d0.contains(n)).count();
        assert_eq!(asm_shared, 0, "FormAssembly must keep domains disconnected");
    }

    #[test]
    fn form_union_does_not_collapse_thin_domain_and_keeps_coincident_exterior() {
        use crate::model::{GeometryFeature, GeometryFinalization, GeometryKind};

        // 1. Thin domain (0.5 um) alongside a 0.12 m domain must not collapse its own nodes.
        let mut p_thin = Project::demo();
        p_thin.mesh.preset = MeshPreset::Coarser;
        p_thin.geometry_finalization = GeometryFinalization::FormUnion;
        p_thin.geometry = vec![
            GeometryFeature {
                name: "厚块".into(),
                kind: GeometryKind::Box { width: "0.12".into(), depth: "0.04".into(), height: "0.04".into() },
                position: ["0".into(), "0".into(), "0".into()],
                material: 1,
            },
            GeometryFeature {
                name: "超薄层".into(),
                kind: GeometryKind::Box { width: "0.04".into(), depth: "0.04".into(), height: "5e-7".into() },
                position: ["0".into(), "0".into(), "0.05".into()],
                material: 0,
            },
        ];
        let m_thin = generate_mesh(&p_thin, &p_thin.param_map()).unwrap();
        for tet in &m_thin.tets {
            let uniq: HashSet<u32> = tet.iter().copied().collect();
            assert_eq!(uniq.len(), 4, "no tet may collapse onto repeated vertices");
        }

        // 2. Identical overlapping boxes must retain exterior boundary faces (not drop all).
        let mut p_dup = Project::demo();
        p_dup.mesh.preset = MeshPreset::Coarser;
        p_dup.geometry_finalization = GeometryFinalization::FormUnion;
        let b = GeometryFeature {
            name: "重叠块".into(),
            kind: GeometryKind::Box { width: "0.04".into(), depth: "0.04".into(), height: "0.04".into() },
            position: ["0".into(), "0".into(), "0".into()],
            material: 1,
        };
        p_dup.geometry = vec![b.clone(), b];
        let m_dup = generate_mesh(&p_dup, &p_dup.param_map()).unwrap();
        assert!(!m_dup.boundary_faces.is_empty(), "identical boxes must retain exterior boundary faces");
        let dup_vol: f64 = m_dup
            .tets
            .iter()
            .map(|tet| {
                let p0 = m_dup.node_vec(tet[0]);
                let p1 = m_dup.node_vec(tet[1]);
                let p2 = m_dup.node_vec(tet[2]);
                let p3 = m_dup.node_vec(tet[3]);
                (p1 - p0).dot((p2 - p0).cross(p3 - p0)).abs() / 6.0
            })
            .sum();
        let single_vol = 0.04 * 0.04 * 0.04;
        assert!(
            (dup_vol - single_vol).abs() / single_vol < 1e-6,
            "identical boxes must not double volume: {dup_vol} vs {single_vol}"
        );

        // 2b. Disjoint diagonal spheres with overlapping AABBs must NOT fail under FormUnion.
        let mut p_sph = Project::demo();
        p_sph.mesh.preset = MeshPreset::Coarser;
        p_sph.geometry_finalization = GeometryFinalization::FormUnion;
        p_sph.geometry = vec![
            GeometryFeature {
                name: "球A".into(),
                kind: GeometryKind::Sphere { radius: "0.01".into() },
                position: ["0".into(), "0".into(), "0".into()],
                material: 1,
            },
            GeometryFeature {
                name: "球B".into(),
                kind: GeometryKind::Sphere { radius: "0.01".into() },
                position: ["0.015".into(), "0.015".into(), "0".into()],
                material: 0,
            },
        ];
        assert!(generate_mesh(&p_sph, &p_sph.param_map()).is_ok());

        // 2c. Coaxial touching cylinders with mismatched radii must be rejected under FormUnion.
        let mut p_cyl = Project::demo();
        p_cyl.mesh.preset = MeshPreset::Coarser;
        p_cyl.geometry_finalization = GeometryFinalization::FormUnion;
        p_cyl.geometry = vec![
            GeometryFeature {
                name: "大圆柱".into(),
                kind: GeometryKind::Cylinder { radius: "0.019".into(), height: "0.06".into() },
                position: ["0".into(), "0".into(), "-0.03".into()],
                material: 1,
            },
            GeometryFeature {
                name: "小圆柱".into(),
                kind: GeometryKind::Cylinder { radius: "0.015".into(), height: "0.06".into() },
                position: ["0".into(), "0".into(), "0.03".into()],
                material: 0,
            },
        ];
        assert!(generate_mesh(&p_cyl, &p_cyl.param_map()).is_err());

        // 2d. Volumetrically overlapping offset cylinders must be rejected under FormUnion.
        let mut p_ov = Project::demo();
        p_ov.mesh.preset = MeshPreset::Coarser;
        p_ov.geometry_finalization = GeometryFinalization::FormUnion;
        p_ov.geometry = vec![
            GeometryFeature {
                name: "圆柱1".into(),
                kind: GeometryKind::Cylinder { radius: "0.02".into(), height: "0.04".into() },
                position: ["0".into(), "0".into(), "0".into()],
                material: 1,
            },
            GeometryFeature {
                name: "圆柱2".into(),
                kind: GeometryKind::Cylinder { radius: "0.02".into(), height: "0.04".into() },
                position: ["0.015".into(), "0".into(), "0".into()],
                material: 0,
            },
        ];
        assert!(generate_mesh(&p_ov, &p_ov.param_map()).is_err());

        // 2e. Empty Difference (B contains A) and disjoint Cylinder∩Box must be rejected by validate_feature.
        let params = p_ov.param_map();
        let empty_diff = GeometryFeature {
            name: "空差集".into(),
            kind: GeometryKind::Boolean {
                op: crate::model::BooleanOp::Difference,
                a: Box::new(GeometryFeature {
                    name: "小球".into(),
                    kind: GeometryKind::Sphere { radius: "0.01".into() },
                    position: ["0".into(), "0".into(), "0".into()],
                    material: 1,
                }),
                b: Box::new(GeometryFeature {
                    name: "大球".into(),
                    kind: GeometryKind::Sphere { radius: "0.03".into() },
                    position: ["0".into(), "0".into(), "0".into()],
                    material: 1,
                }),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 1,
        };
        assert!(crate::geometry::validate_feature(&empty_diff, &params, 2).is_err());

        let disjoint_cyl_box = GeometryFeature {
            name: "相离交集".into(),
            kind: GeometryKind::Boolean {
                op: crate::model::BooleanOp::Intersection,
                a: Box::new(GeometryFeature {
                    name: "圆柱".into(),
                    kind: GeometryKind::Cylinder { radius: "0.01".into(), height: "0.04".into() },
                    position: ["0".into(), "0".into(), "0".into()],
                    material: 1,
                }),
                b: Box::new(GeometryFeature {
                    name: "角块".into(),
                    kind: GeometryKind::Box { width: "0.002".into(), depth: "0.002".into(), height: "0.04".into() },
                    position: ["0.0095".into(), "0.0095".into(), "0".into()],
                    material: 1,
                }),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 1,
        };
        assert!(crate::geometry::validate_feature(&disjoint_cyl_box, &params, 2).is_err());

        // 3. Legacy JSON without geometry_finalization deserializes to FormAssembly.
        let mut v: serde_json::Value = serde_json::to_value(Project::demo()).unwrap();
        v.as_object_mut().unwrap().remove("geometry_finalization");
        let legacy = Project::from_json(&v.to_string()).unwrap();
        assert_eq!(legacy.geometry_finalization, GeometryFinalization::FormAssembly);
    }

    #[test]
    fn form_assembly_detects_identity_pair_and_gap_produces_none() {
        use crate::model::{GeometryFeature, GeometryFinalization, GeometryKind};
        let make_pair_project = |fin: GeometryFinalization, gap: f64| {
            let mut p = Project::demo();
            p.geometry = vec![
                GeometryFeature {
                    name: "左块".into(),
                    material: 0,
                    kind: GeometryKind::Box {
                        width: "0.05".into(),
                        depth: "0.04".into(),
                        height: "0.04".into(),
                    },
                    position: ["0.0".into(), "0.0".into(), "0.0".into()],
                },
                GeometryFeature {
                    name: "右块".into(),
                    material: 0,
                    kind: GeometryKind::Box {
                        width: "0.05".into(),
                        depth: "0.04".into(),
                        height: "0.04".into(),
                    },
                    position: [format!("{}", 0.05 + gap), "0.0".into(), "0.0".into()],
                },
            ];
            p.geometry_finalization = fin;
            p.mesh.preset = MeshPreset::Coarser;
            p
        };

        // Touching blocks under FormAssembly -> 1 identity pair on the +X (bin 1 -> id 2) / -X (bin 0 -> id 7) interface.
        let p_asm = make_pair_project(GeometryFinalization::FormAssembly, 0.0);
        let m_asm = generate_mesh(&p_asm, &p_asm.param_map()).unwrap();
        assert_eq!(m_asm.identity_pairs.len(), 1, "expected 1 identity pair for touching assembly blocks");
        let pair = &m_asm.identity_pairs[0];
        assert!(pair.enabled);
        assert_eq!(pair.domain_a, 0);
        assert_eq!(pair.domain_b, 1);
        assert_eq!(pair.source_boundaries, vec![2]);
        assert_eq!(pair.destination_boundaries, vec![7]);

        // Separated blocks (gap > 0) -> 0 identity pairs.
        let p_gap = make_pair_project(GeometryFinalization::FormAssembly, 0.01);
        let m_gap = generate_mesh(&p_gap, &p_gap.param_map()).unwrap();
        assert!(m_gap.identity_pairs.is_empty(), "separated blocks must not create an identity pair");

        // Touching blocks under FormUnion -> 0 identity pairs (already conformally welded).
        let p_union = make_pair_project(GeometryFinalization::FormUnion, 0.0);
        let m_union = generate_mesh(&p_union, &p_union.param_map()).unwrap();
        assert!(m_union.identity_pairs.is_empty(), "FormUnion should not emit identity pairs");
    }

    #[test]
    fn form_assembly_narrow_strip_small_gap_and_legacy_defaults() {
        use crate::model::{GeometryFeature, GeometryFinalization, GeometryKind};
        // 1. Narrow partial-face contact strip (0.001 x 0.001 m) where neither side's centroid lands inside:
        let mut p_strip = Project::demo();
        p_strip.geometry_finalization = GeometryFinalization::FormAssembly;
        p_strip.mesh.preset = MeshPreset::Coarser;
        p_strip.geometry = vec![
            GeometryFeature {
                name: "A".into(),
                material: 0,
                kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
                position: ["0.0".into(), "0.0".into(), "0.0".into()],
            },
            GeometryFeature {
                name: "B".into(),
                material: 0,
                kind: GeometryKind::Box { width: "0.05".into(), depth: "0.04".into(), height: "0.04".into() },
                position: ["0.05".into(), "0.039".into(), "0.039".into()],
            },
        ];
        let m_strip = generate_mesh(&p_strip, &p_strip.param_map()).unwrap();
        assert_eq!(m_strip.identity_pairs.len(), 1, "narrow positive-area contact strip must be detected");
        assert!(m_strip.identity_pairs[0].enabled);

        // 2. Small positive clearance (1e-5 m) between 0.1 m cubes under Coarser must NOT couple:
        let mut p_gap = Project::demo();
        p_gap.geometry_finalization = GeometryFinalization::FormAssembly;
        p_gap.mesh.preset = MeshPreset::Coarser;
        p_gap.geometry = vec![
            GeometryFeature {
                name: "A".into(),
                material: 0,
                kind: GeometryKind::Box { width: "0.1".into(), depth: "0.1".into(), height: "0.1".into() },
                position: ["0.0".into(), "0.0".into(), "0.0".into()],
            },
            GeometryFeature {
                name: "B".into(),
                material: 0,
                kind: GeometryKind::Box { width: "0.1".into(), depth: "0.1".into(), height: "0.1".into() },
                position: ["0.10001".into(), "0.0".into(), "0.0".into()],
            },
        ];
        let m_gap = generate_mesh(&p_gap, &p_gap.param_map()).unwrap();
        assert!(m_gap.identity_pairs.is_empty(), "1e-5 m positive gap must not create an identity pair");

        // 3. Legacy FormAssembly project (identity_pairs_initialized = false) defaults pairs to disabled:
        let mut p_legacy = p_strip.clone();
        p_legacy.identity_pairs_initialized = false;
        let m_legacy = generate_mesh(&p_legacy, &p_legacy.param_map()).unwrap();
        assert_eq!(m_legacy.identity_pairs.len(), 1);
        assert!(!m_legacy.identity_pairs[0].enabled, "legacy FormAssembly project must keep pairs disabled by default");
        assert!(p_legacy.active_identity_pairs(&m_legacy.identity_pairs).is_empty());
    }

    #[test]
    fn cone_torus_extrude2d_mirror_and_measure_work() {
        use crate::model::{GeometryFeature, GeometryKind, MeshPreset, MirrorAxis, Project};
        let mut p = Project::blank();
        p.mesh.preset = MeshPreset::Coarser;
        p.geometry = vec![
            GeometryFeature {
                name: "圆台".into(),
                kind: GeometryKind::Cone {
                    bottom_radius: "0.03".into(),
                    top_radius: "0.015".into(),
                    height: "0.05".into(),
                },
                position: ["0".into(), "0".into(), "0".into()],
                material: 0,
            },
            GeometryFeature {
                name: "圆环".into(),
                kind: GeometryKind::Torus {
                    major_radius: "0.03".into(),
                    minor_radius: "0.01".into(),
                },
                position: ["0.10".into(), "0".into(), "0".into()],
                material: 0,
            },
            GeometryFeature {
                name: "L型拉伸".into(),
                kind: GeometryKind::Extrude2D {
                    polygon: "-0.02,-0.02; 0.02,-0.02; 0.02,0.0; 0.0,0.0; 0.0,0.02; -0.02,0.02".into(),
                    height: "0.03".into(),
                    plane: crate::model::WorkPlane::XY,
                    fillet_radius: String::new(),
                },
                position: ["0".into(), "0.10".into(), "0".into()],
                material: 0,
            },
        ];
        let src_box = GeometryFeature {
            name: "源块".into(),
            kind: GeometryKind::Box {
                width: "0.02".into(),
                depth: "0.02".into(),
                height: "0.02".into(),
            },
            position: ["0.03".into(), "-0.08".into(), "0".into()],
            material: 0,
        };
        p.geometry.push(GeometryFeature {
            name: "镜像块".into(),
            kind: GeometryKind::Mirror {
                axis: MirrorAxis::X,
                offset: "0".into(),
                source: Box::new(src_box),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        });
        let params = crate::model::evaluate_project_parameters(&p).0;
        let feats = crate::geometry::resolve_features(&p, &params).unwrap();
        assert_eq!(feats.len(), 4);
        let prev = crate::geometry::build_preview(&feats);
        assert!(prev.tris.len() > 20);
        let mesh = generate_mesh(&p, &params).unwrap();
        assert!(!mesh.tets.is_empty());
        assert!(!mesh.boundary_faces.is_empty());
        let (dist, delta) = crate::geometry::measure_two_points(
            glam::DVec3::new(0.0, 0.0, 0.0),
            glam::DVec3::new(3.0, 4.0, 0.0),
        );
        assert!((dist - 5.0).abs() < 1e-12);
        assert!((delta.x - 3.0).abs() < 1e-12 && (delta.y - 4.0).abs() < 1e-12);
    }

    #[test]
    fn mesh_from_external_orients_boundary_faces_outward_without_false_crease() {
        // 2-tet square pyramid with base on z=0 (quad 0-1-2-3 split along diagonal 0-2) and apex 4.
        let nodes = vec![
            [0.0, 0.0, 0.0], // 0
            [1.0, 0.0, 0.0], // 1
            [1.0, 1.0, 0.0], // 2
            [0.0, 1.0, 0.0], // 3
            [0.5, 0.5, 1.0], // 4 (apex)
        ];
        let tets = vec![
            [0, 1, 2, 4],
            [0, 2, 3, 4],
        ];
        let mesh = mesh_from_external(nodes, tets).expect("pyramid mesh should build");
        // The shared coplanar base diagonal (0, 2) must NOT be extracted as a sharp crease edge.
        let has_base_diag = mesh.topology.edge_segments.iter().any(|seg| {
            let mut k = seg.nodes;
            k.sort_unstable();
            k == [0, 2]
        });
        assert!(
            !has_base_diag,
            "coplanar base diagonal [0, 2] must not be extracted as a sharp crease edge"
        );
        // All 8 true edges (4 base + 4 slant) should exist.
        assert_eq!(
            mesh.topology.edge_segments.len(),
            8,
            "expected exactly 8 crease edges on a square pyramid, got {}",
            mesh.topology.edge_segments.len()
        );
    }
}
