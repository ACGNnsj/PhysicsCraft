//! Error-driven Adaptive Mesh Refinement (AMR) using Zienkiewicz-Zhu gradient recovery
//! and conforming 3D Rivara Longest-Edge Bisection (LEB).

use crate::fem::FieldResult;
use crate::geometry::BoundaryInfo;
use crate::mesh::{BoundaryFace, DomainInfo, MeshData, TetLocator};
use glam::{DMat3, DVec3};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

/// Summary metrics for one AMR refinement pass.
#[derive(Clone, Debug)]
pub struct AmrStats {
    pub marked_tets: usize,
    pub tets_before: usize,
    pub tets_after: usize,
    pub nodes_before: usize,
    pub nodes_after: usize,
    pub max_indicator: f64,
    pub mean_indicator: f64,
}

#[inline]
fn canon_edge(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

#[inline]
fn tet_signed_vol6(nodes: &[[f64; 3]], t: [u32; 4]) -> f64 {
    let p0 = DVec3::from_array(nodes[t[0] as usize]);
    let p1 = DVec3::from_array(nodes[t[1] as usize]);
    let p2 = DVec3::from_array(nodes[t[2] as usize]);
    let p3 = DVec3::from_array(nodes[t[3] as usize]);
    (p1 - p0).cross(p2 - p0).dot(p3 - p0)
}

/// Compute per-tetrahedron Zienkiewicz-Zhu gradient-recovery error indicators `η_e`.
///
/// For structural results with von Mises stress available, recovers the stress gradient so
/// refinement targets stress-concentration regions; otherwise uses the primary scalar field.
pub fn compute_element_error_indicators(mesh: &MeshData, result: &FieldResult) -> Vec<f64> {
    let n_nodes = mesh.nodes.len();
    let n_tets = mesh.tets.len();
    if n_nodes == 0 || n_tets == 0 {
        return Vec::new();
    }

    let field: &[f64] = if let Some(vm) = result.von_mises.as_deref() {
        if vm.len() == n_nodes {
            vm
        } else {
            &result.values
        }
    } else {
        &result.values
    };
    if field.len() != n_nodes {
        return vec![0.0; n_tets];
    }

    let mut elem_grad = vec![DVec3::ZERO; n_tets];
    let mut elem_vol = vec![0.0f64; n_tets];
    let mut nodal_grad_sum = vec![DVec3::ZERO; n_nodes];
    let mut nodal_vol_sum = vec![0.0f64; n_nodes];

    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let p0 = DVec3::from_array(mesh.nodes[tet[0] as usize]);
        let p1 = DVec3::from_array(mesh.nodes[tet[1] as usize]);
        let p2 = DVec3::from_array(mesh.nodes[tet[2] as usize]);
        let p3 = DVec3::from_array(mesh.nodes[tet[3] as usize]);
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let e3 = p3 - p0;
        let det = e1.cross(e2).dot(e3);
        let vol = det.abs() / 6.0;
        if vol <= 1e-24 {
            continue;
        }
        let jac_t = DMat3::from_cols(e1, e2, e3).transpose();
        let inv_jac_t = jac_t.inverse();
        let u0 = field[tet[0] as usize];
        let du = DVec3::new(
            field[tet[1] as usize] - u0,
            field[tet[2] as usize] - u0,
            field[tet[3] as usize] - u0,
        );
        let g = inv_jac_t * du;
        if !g.is_finite() {
            continue;
        }
        elem_grad[ti] = g;
        elem_vol[ti] = vol;
        for &ni in &tet {
            nodal_grad_sum[ni as usize] += g * vol;
            nodal_vol_sum[ni as usize] += vol;
        }
    }

    let mut nodal_grad = vec![DVec3::ZERO; n_nodes];
    for i in 0..n_nodes {
        if nodal_vol_sum[i] > 1e-24 {
            nodal_grad[i] = nodal_grad_sum[i] / nodal_vol_sum[i];
        }
    }

    let mut indicators = vec![0.0f64; n_tets];
    for (ti, &tet) in mesh.tets.iter().enumerate() {
        let vol = elem_vol[ti];
        if vol <= 1e-24 {
            continue;
        }
        let g_e = elem_grad[ti];
        let mut diff_sq = 0.0f64;
        for &ni in &tet {
            diff_sq += (nodal_grad[ni as usize] - g_e).length_squared();
        }
        indicators[ti] = (vol * 0.25 * diff_sq).sqrt();
    }
    indicators
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct EdgeRank {
    /// Quantized squared edge length for deterministic tie-breaking across shared faces.
    len_bits: u64,
    edge: (u32, u32),
}

impl Ord for EdgeRank {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.len_bits
            .cmp(&other.len_bits)
            .then_with(|| self.edge.cmp(&other.edge))
    }
}

impl PartialOrd for EdgeRank {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn edge_rank(nodes: &[[f64; 3]], a: u32, b: u32) -> EdgeRank {
    let e = canon_edge(a, b);
    let pa = DVec3::from_array(nodes[e.0 as usize]);
    let pb = DVec3::from_array(nodes[e.1 as usize]);
    let l2 = (pb - pa).length_squared();
    // Round to ~1e-10 relative precision so geometrically congruent edges break ties identically.
    let q = (l2 * 1e10).round().max(0.0) as u64;
    EdgeRank { len_bits: q, edge: e }
}

fn tet_longest_edge(nodes: &[[f64; 3]], t: [u32; 4]) -> EdgeRank {
    const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let mut best = edge_rank(nodes, t[0], t[1]);
    for &(i, j) in &PAIRS[1..] {
        let r = edge_rank(nodes, t[i], t[j]);
        if r > best {
            best = r;
        }
    }
    best
}

fn split_tet_across_edge(
    nodes: &[[f64; 3]],
    t: [u32; 4],
    e: (u32, u32),
    mid: u32,
) -> Option<([u32; 4], [u32; 4])> {
    let pos_a = t.iter().position(|&v| v == e.0)?;
    let pos_b = t.iter().position(|&v| v == e.1)?;
    let mut t1 = t;
    t1[pos_b] = mid;
    let mut t2 = t;
    t2[pos_a] = mid;
    // Both children inherit the exact orientation of the parent tet (replacing vertex b with mid
    // scales the determinant by +0.5; replacing vertex a with mid scales it by +0.5).
    // Guard against degenerate numerical inversion just in case.
    if tet_signed_vol6(nodes, t1) * tet_signed_vol6(nodes, t) < 0.0 {
        t1.swap(2, 3);
    }
    if tet_signed_vol6(nodes, t2) * tet_signed_vol6(nodes, t) < 0.0 {
        t2.swap(2, 3);
    }
    Some((t1, t2))
}

fn split_bface_across_edge(bf: &BoundaryFace, e: (u32, u32), mid: u32) -> Option<(BoundaryFace, BoundaryFace)> {
    let pos_a = bf.tri.iter().position(|&v| v == e.0)?;
    let pos_b = bf.tri.iter().position(|&v| v == e.1)?;
    let mut f1 = bf.tri;
    f1[pos_b] = mid;
    let mut f2 = bf.tri;
    f2[pos_a] = mid;
    Some((
        BoundaryFace { tri: f1, boundary_id: bf.boundary_id, domain: bf.domain },
        BoundaryFace { tri: f2, boundary_id: bf.boundary_id, domain: bf.domain },
    ))
}

fn curve_meta_and_segs_into_groups(
    curve_meta: Vec<(i64, Option<String>)>,
    curve_segs: Vec<Option<(usize, [u32; 2])>>,
) -> Vec<crate::topology::NativeCurveGroup> {
    if curve_meta.is_empty() {
        return Vec::new();
    }
    let mut grouped: Vec<Vec<[u32; 2]>> = vec![Vec::new(); curve_meta.len()];
    for (gidx, seg) in curve_segs.into_iter().flatten() {
        if let Some(bucket) = grouped.get_mut(gidx) {
            bucket.push(seg);
        }
    }
    curve_meta
        .into_iter()
        .zip(grouped)
        .filter_map(|((tag, name), segments)| {
            if segments.is_empty() {
                None
            } else {
                Some(crate::topology::NativeCurveGroup { tag, name, segments })
            }
        })
        .collect()
}

struct LebState {
    nodes: Vec<[f64; 3]>,
    tets: Vec<Option<[u32; 4]>>,
    tet_domain: Vec<u32>,
    bfaces: Vec<Option<BoundaryFace>>,
    edge_tets: HashMap<(u32, u32), Vec<usize>>,
    edge_bfaces: HashMap<(u32, u32), Vec<usize>>,
    curve_segs: Vec<Option<(usize, [u32; 2])>>,
    curve_meta: Vec<(i64, Option<String>)>,
    edge_curve_segs: HashMap<(u32, u32), Vec<usize>>,
    active_tets: usize,
}

impl LebState {
    fn from_mesh(mesh: &MeshData) -> Self {
        let mut edge_tets: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(mesh.tets.len() * 3);
        let mut tets = Vec::with_capacity(mesh.tets.len() * 2);
        for (ti, &t) in mesh.tets.iter().enumerate() {
            tets.push(Some(t));
            for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
                edge_tets.entry(canon_edge(t[i], t[j])).or_default().push(ti);
            }
        }
        let mut edge_bfaces: HashMap<(u32, u32), Vec<usize>> =
            HashMap::with_capacity(mesh.boundary_faces.len() * 2);
        let mut bfaces = Vec::with_capacity(mesh.boundary_faces.len() * 2);
        for (bi, bf) in mesh.boundary_faces.iter().enumerate() {
            bfaces.push(Some(bf.clone()));
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                edge_bfaces.entry(canon_edge(bf.tri[i], bf.tri[j])).or_default().push(bi);
            }
        }
        let native_groups = mesh.topology.native_curve_groups();
        let mut curve_meta = Vec::with_capacity(native_groups.len());
        let mut curve_segs = Vec::new();
        let mut edge_curve_segs: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for group in native_groups {
            let gidx = curve_meta.len();
            curve_meta.push((group.tag, group.name));
            for seg in group.segments {
                let sidx = curve_segs.len();
                curve_segs.push(Some((gidx, seg)));
                edge_curve_segs
                    .entry(canon_edge(seg[0], seg[1]))
                    .or_default()
                    .push(sidx);
            }
        }
        Self {
            nodes: mesh.nodes.clone(),
            tets,
            tet_domain: mesh.tet_domain.clone(),
            bfaces,
            edge_tets,
            edge_bfaces,
            curve_segs,
            curve_meta,
            edge_curve_segs,
            active_tets: mesh.tets.len(),
        }
    }

    fn register_tet(&mut self, t: [u32; 4], dom: u32) -> usize {
        let idx = self.tets.len();
        self.tets.push(Some(t));
        self.tet_domain.push(dom);
        for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            self.edge_tets.entry(canon_edge(t[i], t[j])).or_default().push(idx);
        }
        self.active_tets += 1;
        idx
    }

    fn register_bface(&mut self, bf: BoundaryFace) {
        let idx = self.bfaces.len();
        let tri = bf.tri;
        self.bfaces.push(Some(bf));
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            self.edge_bfaces.entry(canon_edge(tri[i], tri[j])).or_default().push(idx);
        }
    }

    fn register_curve_seg(&mut self, gidx: usize, seg: [u32; 2]) {
        let idx = self.curve_segs.len();
        self.curve_segs.push(Some((gidx, seg)));
        self.edge_curve_segs
            .entry(canon_edge(seg[0], seg[1]))
            .or_default()
            .push(idx);
    }

    /// Conforming Rivara longest-edge bisection starting from `seed_tet`.
    /// Uses an explicit stack (no recursion overflow) and guarantees zero hanging nodes.
    fn bisect_tet_conforming(&mut self, seed_tet: usize) {
        let mut stack = vec![seed_tet];
        let mut guard = 0usize;
        while let Some(ti) = stack.pop() {
            guard += 1;
            if guard > 200_000 {
                break;
            }
            let Some(tet) = self.tets[ti] else { continue };
            let rank = tet_longest_edge(&self.nodes, tet);
            let e = rank.edge;

            // Check if any active incident tet has a strictly longer edge.
            let mut blocking_tet: Option<usize> = None;
            let mut blocking_rank = rank;
            if let Some(inc) = self.edge_tets.get(&e) {
                for &nb in inc {
                    if let Some(nb_tet) = self.tets[nb] {
                        let nb_rank = tet_longest_edge(&self.nodes, nb_tet);
                        if nb_rank > blocking_rank {
                            blocking_rank = nb_rank;
                            blocking_tet = Some(nb);
                        }
                    }
                }
            }
            if let Some(nb) = blocking_tet {
                // Defer `ti` until the strictly longer neighbor edge is split first.
                stack.push(ti);
                stack.push(nb);
                continue;
            }

            // `e` is a terminal longest edge across its entire edge star: bisect it now.
            let pa = self.nodes[e.0 as usize];
            let pb = self.nodes[e.1 as usize];
            let mid = self.nodes.len() as u32;
            self.nodes.push([
                0.5 * (pa[0] + pb[0]),
                0.5 * (pa[1] + pb[1]),
                0.5 * (pa[2] + pb[2]),
            ]);

            if let Some(inc) = self.edge_tets.remove(&e) {
                for idx in inc {
                    let Some(old_t) = self.tets[idx].take() else { continue };
                    self.active_tets -= 1;
                    let dom = self.tet_domain[idx];
                    if let Some((c1, c2)) = split_tet_across_edge(&self.nodes, old_t, e, mid) {
                        self.register_tet(c1, dom);
                        self.register_tet(c2, dom);
                    }
                }
            }
            if let Some(inc_bf) = self.edge_bfaces.remove(&e) {
                for bi in inc_bf {
                    let Some(old_bf) = self.bfaces[bi].take() else { continue };
                    if let Some((f1, f2)) = split_bface_across_edge(&old_bf, e, mid) {
                        self.register_bface(f1);
                        self.register_bface(f2);
                    }
                }
            }
            if let Some(inc_cs) = self.edge_curve_segs.remove(&e) {
                for si in inc_cs {
                    let Some((gidx, seg)) = self.curve_segs[si].take() else { continue };
                    self.register_curve_seg(gidx, [seg[0], mid]);
                    self.register_curve_seg(gidx, [mid, seg[1]]);
                }
            }
        }
    }
}

/// Adaptively refine the top `refine_fraction` highest-error tetrahedra using conforming
/// 3D Rivara Longest-Edge Bisection (LEB).
pub fn refine_mesh_adaptive(
    mesh: &MeshData,
    indicators: &[f64],
    refine_fraction: f64,
    max_tets: usize,
) -> Result<(Arc<MeshData>, AmrStats), String> {
    let start = Instant::now();
    let tets_before = mesh.tets.len();
    let nodes_before = mesh.nodes.len();
    if tets_before == 0 || indicators.len() != tets_before {
        return Err("AMR 误差指示子与四面体数量不匹配".to_owned());
    }
    if tets_before >= max_tets {
        return Err(format!("当前网格已达到自适应加密上限（{} 单元）", max_tets));
    }

    let frac = refine_fraction.clamp(0.05, 0.60);
    let mut ranked: Vec<(usize, f64)> = indicators
        .iter()
        .enumerate()
        .filter(|(_, &v)| v.is_finite() && v > 0.0)
        .map(|(i, &v)| (i, v))
        .collect();
    if ranked.is_empty() {
        return Err("误差指示子全为零（场分布均匀），无需进一步自适应加密".to_owned());
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let max_indicator = ranked[0].1;
    let mean_indicator = ranked.iter().map(|(_, v)| *v).sum::<f64>() / (tets_before as f64);

    let target_mark = ((tets_before as f64 * frac).ceil() as usize)
        .max(1)
        .min(ranked.len());

    let mut state = LebState::from_mesh(mesh);
    let mut marked_count = 0usize;
    for &(ti, _) in ranked.iter().take(target_mark) {
        if state.active_tets >= max_tets {
            break;
        }
        if state.tets[ti].is_some() {
            state.bisect_tet_conforming(ti);
            marked_count += 1;
        }
    }

    let out_nodes = state.nodes;
    let out_tets_ref = state.tets;
    let out_doms_ref = state.tet_domain;
    let out_bfaces_ref = state.bfaces;
    let out_curve_meta = state.curve_meta;
    let out_curve_segs = state.curve_segs;

    let mut out_tets = Vec::with_capacity(state.active_tets);
    let mut out_doms = Vec::with_capacity(state.active_tets);
    for (ti, opt) in out_tets_ref.into_iter().enumerate() {
        if let Some(t) = opt {
            out_tets.push(t);
            out_doms.push(out_doms_ref[ti]);
        }
    }
    let out_bfaces: Vec<BoundaryFace> = out_bfaces_ref.into_iter().flatten().collect();

    let native_curves = curve_meta_and_segs_into_groups(out_curve_meta, out_curve_segs);

    // Recompute boundary areas.
    let mut area_map: HashMap<u32, f64> = HashMap::new();
    for bf in &out_bfaces {
        let a = DVec3::from_array(out_nodes[bf.tri[0] as usize]);
        let b = DVec3::from_array(out_nodes[bf.tri[1] as usize]);
        let c = DVec3::from_array(out_nodes[bf.tri[2] as usize]);
        *area_map.entry(bf.boundary_id).or_insert(0.0) += (b - a).cross(c - a).length() * 0.5;
    }
    let out_boundaries: Vec<BoundaryInfo> = mesh
        .boundaries
        .iter()
        .map(|bi| BoundaryInfo {
            id: bi.id,
            domain: bi.domain,
            bin: bi.bin,
            name: bi.name.clone(),
            area: *area_map.get(&bi.id).unwrap_or(&0.0),
            native_tag: bi.native_tag,
            native_name: bi.native_name.clone(),
        })
        .collect();

    // Rebuild per-domain node lists.
    let mut dom_node_sets: Vec<HashSet<u32>> = vec![HashSet::new(); mesh.domains.len()];
    for (&t, &d) in out_tets.iter().zip(out_doms.iter()) {
        if let Some(set) = dom_node_sets.get_mut(d as usize) {
            for &ni in &t {
                set.insert(ni);
            }
        }
    }
    let out_domains: Vec<DomainInfo> = mesh
        .domains
        .iter()
        .enumerate()
        .map(|(di, dom)| {
            let mut nodes_vec: Vec<u32> = dom_node_sets[di].iter().copied().collect();
            nodes_vec.sort_unstable();
            let node_offset = nodes_vec.first().copied().unwrap_or(0);
            let node_count = nodes_vec.len() as u32;
            DomainInfo {
                index: dom.index,
                name: dom.name.clone(),
                material: dom.material,
                node_offset,
                node_count,
                nodes: nodes_vec,
                bbox: dom.bbox,
                native_tag: dom.native_tag,
                native_name: dom.native_name.clone(),
            }
        })
        .collect();

    // Rebuild unique boundary wireframe edges.
    let mut edge_set: HashSet<(u32, u32)> = HashSet::with_capacity(out_bfaces.len() * 2);
    for bf in &out_bfaces {
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            edge_set.insert(canon_edge(bf.tri[i], bf.tri[j]));
        }
    }
    let mut edges: Vec<[u32; 2]> = edge_set.into_iter().map(|(a, b)| [a, b]).collect();
    edges.sort_unstable();

    let locator = TetLocator::build(&out_nodes, &out_tets, mesh.bbox);
    let stats = AmrStats {
        marked_tets: marked_count,
        tets_before,
        tets_after: out_tets.len(),
        nodes_before,
        nodes_after: out_nodes.len(),
        max_indicator,
        mean_indicator,
    };

    let mut topology = crate::topology::TopologyTable::extract_with_native_curves(
        &out_nodes,
        &out_tets,
        &out_doms,
        &out_bfaces,
        &out_boundaries,
        &out_domains,
        mesh.topology.feature_angle_deg,
        &native_curves,
    );
    if !mesh.topology.extra_native_groups.is_empty() {
        for (&(dim, old_id), extras) in &mesh.topology.extra_native_groups {
            match dim {
                crate::topology::EntityDim::Domain | crate::topology::EntityDim::Face => {
                    if topology.entity(dim, old_id).is_some() {
                        topology
                            .extra_native_groups
                            .insert((dim, old_id), extras.clone());
                    }
                }
                crate::topology::EntityDim::Edge => {
                    if let Some(old_tag) = mesh
                        .topology
                        .entity(dim, old_id)
                        .and_then(|e| e.signature.native_tag)
                    {
                        for new_e in &topology.edges {
                            if new_e.signature.native_tag == Some(old_tag) {
                                let entry = topology
                                    .extra_native_groups
                                    .entry((dim, new_e.id))
                                    .or_default();
                                for g in extras {
                                    if !entry.contains(g) {
                                        entry.push(g.clone());
                                    }
                                }
                            }
                        }
                    }
                }
                crate::topology::EntityDim::Vertex => {
                    if let Some(old_tag) = mesh
                        .topology
                        .entity(dim, old_id)
                        .and_then(|e| e.signature.native_tag)
                    {
                        for new_v in &topology.vertices {
                            if new_v.signature.native_tag == Some(old_tag) {
                                let entry = topology
                                    .extra_native_groups
                                    .entry((dim, new_v.id))
                                    .or_default();
                                for g in extras {
                                    if !entry.contains(g) {
                                        entry.push(g.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let refined = MeshData {
        nodes: out_nodes,
        tets: out_tets,
        tet_domain: out_doms,
        boundary_faces: out_bfaces,
        boundaries: out_boundaries,
        domains: out_domains,
        bbox: mesh.bbox,
        edges,
        locator,
        generation_ms: start.elapsed().as_secs_f64() * 1000.0,
        preset: mesh.preset,
        identity_pairs: mesh.identity_pairs.clone(),
        contact_tol: mesh.contact_tol,
        topology,
    };
    Ok((Arc::new(refined), stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::generate_mesh;
    use crate::model::{MeshPreset, PhysicsKind, Project};

    #[test]
    fn amr_leb_preserves_volume_boundary_area_and_positive_orientation() {
        let mut proj = Project::demo_cantilever_frf();
        proj.mesh.preset = MeshPreset::Coarser;
        let params = crate::model::evaluate_project_parameters(&proj).0;
        let mesh = generate_mesh(&proj, &params).unwrap();

        let vol_before: f64 = mesh
            .tets
            .iter()
            .map(|&t| tet_signed_vol6(&mesh.nodes, t).abs() / 6.0)
            .sum();
        let area_before: f64 = mesh.boundaries.iter().map(|b| b.area).sum();

        // Synthetic quadratic field u(x,y,z) = x^3 + 0.2*y^2 so gradient jump is non-zero near +x.
        let vals: Vec<f64> = mesh
            .nodes
            .iter()
            .map(|p| p[0].powi(3) + 0.2 * p[1].powi(2))
            .collect();
        let field = FieldResult::from_values(vals, PhysicsKind::HeatTransfer).unwrap();
        let indicators = compute_element_error_indicators(&mesh, &field);
        assert!(indicators.iter().any(|&v| v > 0.0));

        let (refined, stats) = refine_mesh_adaptive(&mesh, &indicators, 0.25, 50_000).unwrap();
        assert!(stats.tets_after > stats.tets_before, "AMR should increase tet count");
        assert!(stats.nodes_after > stats.nodes_before, "AMR should add midpoint nodes");

        let vol_after: f64 = refined
            .tets
            .iter()
            .map(|&t| {
                let v6 = tet_signed_vol6(&refined.nodes, t);
                assert!(v6 > 0.0, "every refined tet must preserve positive volume");
                v6 / 6.0
            })
            .sum();
        let area_after: f64 = refined.boundaries.iter().map(|b| b.area).sum();

        assert!(
            (vol_after - vol_before).abs() / vol_before < 1e-10,
            "volume mismatch: before={vol_before} after={vol_after}"
        );
        assert!(
            (area_after - area_before).abs() / area_before < 1e-10,
            "boundary area mismatch: before={area_before} after={area_after}"
        );
    }

    #[test]
    fn amr_leb_preserves_and_splits_native_curve_groups() {
        // Two-tet unit-box slice with a physical 1D curve along edge (0,1).
        let msh = "\
$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
3
1 101 \"FrontEdge\"
2 201 \"BottomFace\"
3 301 \"Block\"
$EndPhysicalNames
$Nodes
5
1 0 0 0
2 3 0 0
3 1.5 1 0
4 1.5 0.3 1
5 1.5 -1 0
$EndNodes
$Elements
4
1 1 2 101 11 1 2
2 2 2 201 21 1 2 3
3 4 2 301 31 1 2 3 4
4 4 2 301 31 1 5 2 4
$EndElements
";
        let mesh = crate::mesh_import::parse_gmsh_msh_bytes(
            msh.as_bytes(),
            MeshPreset::Coarser,
            40.0,
        )
        .expect("import test msh");
        let curve_before = mesh
            .topology
            .entities_of_dim(crate::topology::EntityDim::Edge)
            .iter()
            .find(|e| e.signature.native_tag == Some(101))
            .expect("native curve 101 must exist before AMR");
        assert_eq!(curve_before.signature.native_name.as_deref(), Some("FrontEdge"));

        // Large indicator on every tet forces bisection of the longest edge (0, 1) -> length 3.0.
        let indicators = vec![10.0; mesh.tets.len()];
        let (refined, stats) = refine_mesh_adaptive(&mesh, &indicators, 0.9, 1000).unwrap();
        assert!(stats.tets_after > stats.tets_before, "AMR should refine tets");

        let curve_groups = refined.topology.native_curve_groups();
        let cg = curve_groups
            .iter()
            .find(|g| g.tag == 101)
            .expect("native curve 101 must survive AMR");
        assert_eq!(cg.name.as_deref(), Some("FrontEdge"));
        assert!(
            cg.segments.len() >= 2,
            "bisected longest edge on curve 101 should split into >= 2 segments, got {}",
            cg.segments.len()
        );
    }

    #[test]
    fn amr_leb_preserves_extra_native_groups_across_refinement() {
        let msh = "\
$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
3
1 101 \"FrontEdge\"
2 201 \"BottomFace\"
3 301 \"Block\"
$EndPhysicalNames
$Nodes
5
1 0 0 0
2 3 0 0
3 1.5 1 0
4 1.5 0.3 1
5 1.5 -1 0
$EndNodes
$Elements
4
1 1 2 101 11 1 2
2 2 2 201 21 1 2 3
3 4 2 301 31 1 2 3 4
4 4 2 301 31 1 5 2 4
$EndElements
";
        let mut mesh = crate::mesh_import::parse_gmsh_msh_bytes(
            msh.as_bytes(),
            MeshPreset::Coarser,
            40.0,
        )
        .expect("import test msh");
        let face_id = mesh
            .topology
            .entities_of_dim(crate::topology::EntityDim::Face)
            .iter()
            .find(|e| e.signature.native_tag == Some(201))
            .expect("face 201")
            .id;
        let edge_id = mesh
            .topology
            .entities_of_dim(crate::topology::EntityDim::Edge)
            .iter()
            .find(|e| e.signature.native_tag == Some(101))
            .expect("edge 101")
            .id;
        mesh.topology
            .extra_native_groups
            .insert((crate::topology::EntityDim::Face, face_id), vec![(202, Some("ExtraWall".into()))]);
        mesh.topology
            .extra_native_groups
            .insert((crate::topology::EntityDim::Edge, edge_id), vec![(102, Some("ExtraCurve".into()))]);

        let indicators = vec![10.0; mesh.tets.len()];
        let (refined, stats) = refine_mesh_adaptive(&mesh, &indicators, 0.9, 1000).unwrap();
        assert!(stats.tets_after > stats.tets_before);

        let sels = refined.topology.native_group_selections();
        assert!(
            sels.iter().any(|s| s.name == "ExtraWall" && s.resolved_ids.contains(&face_id)),
            "extra face group must survive AMR"
        );
        assert!(
            sels.iter().any(|s| s.name == "ExtraCurve" && !s.resolved_ids.is_empty()),
            "extra edge group must survive AMR"
        );
    }

}

