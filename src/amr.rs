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

fn edge_rank(nodes: &[[f64; 3]], a: u32, b: u32, inv_scale2: f64) -> EdgeRank {
    let e = canon_edge(a, b);
    let pa = DVec3::from_array(nodes[e.0 as usize]);
    let pb = DVec3::from_array(nodes[e.1 as usize]);
    let l2 = (pb - pa).length_squared();
    // Quantize relative to model scale^2 so micro- and macro-scale congruent edges break ties identically.
    let q = (l2 * inv_scale2 * 1e10).round().max(0.0) as u64;
    EdgeRank { len_bits: q, edge: e }
}

fn tet_longest_edge(nodes: &[[f64; 3]], t: [u32; 4], inv_scale2: f64) -> EdgeRank {
    const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let mut best = edge_rank(nodes, t[0], t[1], inv_scale2);
    for &(i, j) in &PAIRS[1..] {
        let r = edge_rank(nodes, t[i], t[j], inv_scale2);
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

type NativeCurveMeta = (i64, Option<String>, Vec<(i64, Option<String>)>);

fn curve_meta_and_segs_into_groups(
    curve_meta: Vec<NativeCurveMeta>,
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
        .filter_map(|((tag, name, extra_groups), segments)| {
            if segments.is_empty() {
                None
            } else {
                Some(crate::topology::NativeCurveGroup {
                    tag,
                    name,
                    segments,
                    extra_groups,
                })
            }
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BisectOutcome {
    Split,
    HitCap { did_split: bool },
    GuardOrNoOp,
}

struct LebState {
    nodes: Vec<[f64; 3]>,
    tets: Vec<Option<[u32; 4]>>,
    tet_domain: Vec<u32>,
    bfaces: Vec<Option<BoundaryFace>>,
    edge_tets: HashMap<(u32, u32), Vec<usize>>,
    edge_bfaces: HashMap<(u32, u32), Vec<usize>>,
    curve_segs: Vec<Option<(usize, [u32; 2])>>,
    curve_meta: Vec<NativeCurveMeta>,
    edge_curve_segs: HashMap<(u32, u32), Vec<usize>>,
    active_tets: usize,
    inv_scale2: f64,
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
            curve_meta.push((group.tag, group.name, group.extra_groups));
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
            inv_scale2: {
                let ext = mesh.bbox.extents().max_element();
                if ext.is_finite() && ext > 1e-15 { 1.0 / (ext * ext) } else { 1.0 }
            },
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
        let _ = self.bisect_tet_conforming_budgeted(seed_tet, usize::MAX);
    }

    /// Budgeted conforming Rivara LEB: stops cleanly without half-splitting an edge star if
    /// committing the next terminal edge-star split would exceed `max_tets`.
    fn bisect_tet_conforming_budgeted(&mut self, seed_tet: usize, max_tets: usize) -> BisectOutcome {
        let mut stack = vec![seed_tet];
        let mut guard = 0usize;
        let mut did_split = false;
        while let Some(ti) = stack.pop() {
            guard += 1;
            if guard > 200_000 {
                return if did_split { BisectOutcome::Split } else { BisectOutcome::GuardOrNoOp };
            }
            let Some(tet) = self.tets[ti] else { continue };
            let rank = tet_longest_edge(&self.nodes, tet, self.inv_scale2);
            let e = rank.edge;

            // Check if any active incident tet has a strictly longer edge.
            let mut blocking_tet: Option<usize> = None;
            let mut blocking_rank = rank;
            let mut star_len = 0usize;
            if let Some(inc) = self.edge_tets.get(&e) {
                for &nb in inc {
                    if let Some(nb_tet) = self.tets[nb] {
                        star_len += 1;
                        let nb_rank = tet_longest_edge(&self.nodes, nb_tet, self.inv_scale2);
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
            if star_len == 0 {
                return if did_split { BisectOutcome::Split } else { BisectOutcome::GuardOrNoOp };
            }
            if self.active_tets.saturating_add(star_len) > max_tets {
                return BisectOutcome::HitCap { did_split };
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
            did_split = true;
        }
        if did_split { BisectOutcome::Split } else { BisectOutcome::GuardOrNoOp }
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

    let refined = state.into_mesh_data(mesh, start.elapsed().as_secs_f64() * 1000.0);
    let stats = AmrStats {
        marked_tets: marked_count,
        tets_before,
        tets_after: refined.tets.len(),
        nodes_before,
        nodes_after: refined.nodes.len(),
        max_indicator,
        mean_indicator,
    };
    Ok((Arc::new(refined), stats))
}

impl LebState {
    fn into_mesh_data(self, mesh: &MeshData, elapsed_ms: f64) -> MeshData {
        let out_nodes = self.nodes;
        let out_tets_ref = self.tets;
        let out_doms_ref = self.tet_domain;
        let out_bfaces_ref = self.bfaces;
        let out_curve_meta = self.curve_meta;
        let out_curve_segs = self.curve_segs;

        let mut out_tets = Vec::with_capacity(self.active_tets);
        let mut out_doms = Vec::with_capacity(self.active_tets);
        for (ti, opt) in out_tets_ref.into_iter().enumerate() {
            if let Some(t) = opt {
                out_tets.push(t);
                out_doms.push(out_doms_ref[ti]);
            }
        }
        let out_bfaces: Vec<BoundaryFace> = out_bfaces_ref.into_iter().flatten().collect();
        let native_curves = curve_meta_and_segs_into_groups(out_curve_meta, out_curve_segs);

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

        let mut edge_set: HashSet<(u32, u32)> = HashSet::with_capacity(out_bfaces.len() * 2);
        for bf in &out_bfaces {
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                edge_set.insert(canon_edge(bf.tri[i], bf.tri[j]));
            }
        }
        let mut edges: Vec<[u32; 2]> = edge_set.into_iter().map(|(a, b)| [a, b]).collect();
        edges.sort_unstable();

        let locator = TetLocator::build(&out_nodes, &out_tets, mesh.bbox);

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
                    crate::topology::EntityDim::Edge => {}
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

        MeshData {
            nodes: out_nodes,
            tets: out_tets,
            tet_domain: out_doms,
            boundary_faces: out_bfaces,
            boundaries: out_boundaries,
            domains: out_domains,
            bbox: mesh.bbox,
            edges,
            locator,
            generation_ms: elapsed_ms,
            preset: mesh.preset,
            identity_pairs: mesh.identity_pairs.clone(),
            contact_tol: mesh.contact_tol,
            topology,
        }
    }
}

/// Default safety caps for built-in local size / curvature LEB refinement.
pub const DEFAULT_LOCAL_REFINE_MAX_PASSES: usize = 6;
pub const DEFAULT_LOCAL_REFINE_MAX_TETS: usize = 120_000;

/// Summary metrics for size-field / curvature-driven LEB refinement.
#[derive(Clone, Debug, Default)]
pub struct LocalRefineStats {
    pub passes_executed: usize,
    pub tets_before: usize,
    pub tets_after: usize,
    pub nodes_before: usize,
    pub nodes_after: usize,
    pub hit_tet_cap: bool,
}

/// Lightweight 3D uniform spatial hash grid for O(1) expected-time local size & curvature lookups.
struct SpatialGrid3D {
    inv_cell: f64,
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
    overflow: Vec<usize>,
}

impl SpatialGrid3D {
    fn new(cell_size: f64) -> Self {
        let cs = if cell_size.is_finite() && cell_size > 1e-12 { cell_size } else { 1.0 };
        Self {
            inv_cell: 1.0 / cs,
            cells: HashMap::new(),
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn cell_coord(&self, v: f64) -> i32 {
        (v * self.inv_cell).floor().clamp(-1_000_000.0, 1_000_000.0) as i32
    }

    fn insert_aabb(&mut self, idx: usize, bmin: DVec3, bmax: DVec3) {
        let x0 = self.cell_coord(bmin.x);
        let x1 = self.cell_coord(bmax.x);
        let y0 = self.cell_coord(bmin.y);
        let y1 = self.cell_coord(bmax.y);
        let z0 = self.cell_coord(bmin.z);
        let z1 = self.cell_coord(bmax.z);
        let nx = (x1 - x0 + 1).max(0) as i64;
        let ny = (y1 - y0 + 1).max(0) as i64;
        let nz = (z1 - z0 + 1).max(0) as i64;
        if nx * ny * nz > 64 {
            self.overflow.push(idx);
            return;
        }
        for ix in x0..=x1 {
            for iy in y0..=y1 {
                for iz in z0..=z1 {
                    self.cells.entry((ix, iy, iz)).or_default().push(idx);
                }
            }
        }
    }

    #[inline]
    fn for_each_candidate<F: FnMut(usize)>(&self, p: DVec3, mut f: F) {
        let key = (self.cell_coord(p.x), self.cell_coord(p.y), self.cell_coord(p.z));
        if let Some(bucket) = self.cells.get(&key) {
            for &idx in bucket {
                f(idx);
            }
        }
        for &idx in &self.overflow {
            f(idx);
        }
    }
}

enum RulePrimitives {
    Triangles(Vec<[DVec3; 3]>),
    Segments(Vec<[DVec3; 2]>),
    Points(Vec<DVec3>),
}

impl RulePrimitives {
    fn len(&self) -> usize {
        match self {
            Self::Triangles(v) => v.len(),
            Self::Segments(v) => v.len(),
            Self::Points(v) => v.len(),
        }
    }

    #[inline]
    fn dist_at(&self, idx: usize, p: DVec3) -> f64 {
        match self {
            Self::Triangles(tris) => {
                let t = tris[idx];
                dist_point_triangle(p, t[0], t[1], t[2])
            }
            Self::Segments(segs) => {
                let s = segs[idx];
                dist_point_segment(p, s[0], s[1])
            }
            Self::Points(pts) => p.distance(pts[idx]),
        }
    }
}

struct CompiledLocalRule {
    h_min: f64,
    dist_max: f64,
    aabb_min: DVec3,
    aabb_max: DVec3,
    primitives: RulePrimitives,
    grid: Option<SpatialGrid3D>,
}

struct CurvatureSample {
    pos: DVec3,
    h_target: f64,
    influence_radius: f64,
}

struct CurvatureField {
    samples: Vec<CurvatureSample>,
    grid: Option<SpatialGrid3D>,
}

impl CurvatureField {
    fn new(samples: Vec<CurvatureSample>, ext: f64) -> Self {
        let grid = if samples.len() > 24 {
            let max_r = samples
                .iter()
                .map(|s| s.influence_radius)
                .fold(0.0_f64, f64::max);
            let cell = max_r.max(ext / 32.0).max(1e-9);
            let mut g = SpatialGrid3D::new(cell);
            for (idx, s) in samples.iter().enumerate() {
                let r = DVec3::splat(s.influence_radius);
                g.insert_aabb(idx, s.pos - r, s.pos + r);
            }
            Some(g)
        } else {
            None
        };
        Self { samples, grid }
    }

    fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    #[inline]
    fn eval_sample(cs: &CurvatureSample, p: DVec3, h_base: f64) -> f64 {
        let d = p.distance(cs.pos);
        if d < cs.influence_radius {
            let t = (d / cs.influence_radius).clamp(0.0, 1.0);
            let h_max = h_base.max(cs.h_target);
            cs.h_target + (h_max - cs.h_target) * t
        } else {
            f64::INFINITY
        }
    }

    fn eval_size(&self, p: DVec3, h_base: f64) -> f64 {
        let mut h_req = f64::INFINITY;
        if let Some(g) = &self.grid {
            g.for_each_candidate(p, |idx| {
                h_req = h_req.min(Self::eval_sample(&self.samples[idx], p, h_base));
            });
        } else {
            for cs in &self.samples {
                h_req = h_req.min(Self::eval_sample(cs, p, h_base));
            }
        }
        h_req
    }
}

#[inline]
fn dist_point_segment(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 <= 1e-30 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Exact Euclidean distance from point `p` to triangle `(a, b, c)`.
#[inline]
fn dist_point_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return p.distance(a);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return p.distance(b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return p.distance(a + ab * v);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return p.distance(c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return p.distance(a + ac * w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return p.distance(b + (c - b) * w);
    }
    let sum = va + vb + vc;
    if !sum.is_finite() || sum.abs() <= 1e-30 {
        return p.distance(a).min(p.distance(b)).min(p.distance(c));
    }
    let denom = 1.0 / sum;
    let v = vb * denom;
    let w = vc * denom;
    p.distance(a + ab * v + ac * w)
}

impl CompiledLocalRule {
    fn eval_size(&self, p: DVec3, h_base: f64) -> f64 {
        if p.x < self.aabb_min.x
            || p.x > self.aabb_max.x
            || p.y < self.aabb_min.y
            || p.y > self.aabb_max.y
            || p.z < self.aabb_min.z
            || p.z > self.aabb_max.z
        {
            return f64::INFINITY;
        }
        let mut d = f64::INFINITY;
        if let Some(g) = &self.grid {
            g.for_each_candidate(p, |idx| {
                d = d.min(self.primitives.dist_at(idx, p));
            });
        } else {
            for idx in 0..self.primitives.len() {
                d = d.min(self.primitives.dist_at(idx, p));
            }
        }
        if d >= self.dist_max {
            return f64::INFINITY;
        }
        let t = (d / self.dist_max).clamp(0.0, 1.0);
        let h_max = h_base.max(self.h_min);
        self.h_min + (h_max - self.h_min) * t
    }
}

fn compile_local_rules(
    mesh: &MeshData,
    project: &crate::model::Project,
    params: &HashMap<String, f64>,
    ext: f64,
) -> Result<Vec<CompiledLocalRule>, String> {
    let mut resolved_project = project.clone();
    if project
        .mesh
        .local_size_rules
        .iter()
        .any(|r| r.enabled && matches!(r.target, crate::model::LocalSizeTarget::NamedSelection { .. }))
    {
        resolved_project.resolve_named_selections(&mesh.topology, mesh.bbox, params);
    }

    let mut out = Vec::new();
    for (ridx, rule) in resolved_project.mesh.local_size_rules.iter().enumerate() {
        if !rule.enabled {
            continue;
        }
        let label = if rule.name.trim().is_empty() {
            format!("#{}", ridx + 1)
        } else {
            format!("「{}」", rule.name.trim())
        };
        let (dim, ids): (crate::topology::EntityDim, Vec<u32>) = match &rule.target {
            crate::model::LocalSizeTarget::Entity { dim, entity_id } => (*dim, vec![*entity_id]),
            crate::model::LocalSizeTarget::NamedSelection { selection_id } => {
                let ns = resolved_project
                    .named_selections
                    .iter()
                    .find(|n| n.id == selection_id.trim())
                    .ok_or_else(|| {
                        format!("局部尺寸规则{label}引用的命名选择集 '{}' 不存在", selection_id)
                    })?;
                if ns.resolved_ids.is_empty() {
                    return Err(format!(
                        "局部尺寸规则{label}引用的命名选择集「{}」在当前网格上未匹配到任何{}实体",
                        ns.name,
                        ns.dim.label()
                    ));
                }
                (ns.dim, ns.resolved_ids.clone())
            }
        };
        let mut bmin = DVec3::splat(f64::INFINITY);
        let mut bmax = DVec3::splat(f64::NEG_INFINITY);
        let primitives = match dim {
            crate::topology::EntityDim::Face => {
                let mut tris = Vec::new();
                for id in &ids {
                    if let Some(ent) = mesh.topology.entity(dim, *id) {
                        for &fi in &ent.members {
                            if let Some(bf) = mesh.boundary_faces.get(fi as usize) {
                                let a = DVec3::from_array(mesh.nodes[bf.tri[0] as usize]);
                                let b = DVec3::from_array(mesh.nodes[bf.tri[1] as usize]);
                                let c = DVec3::from_array(mesh.nodes[bf.tri[2] as usize]);
                                bmin = bmin.min(a).min(b).min(c);
                                bmax = bmax.max(a).max(b).max(c);
                                tris.push([a, b, c]);
                            }
                        }
                    }
                }
                if tris.is_empty() {
                    return Err(format!(
                        "局部尺寸规则{label}的目标面实体 ({ids:?}) 在当前网格拓扑中不存在"
                    ));
                }
                RulePrimitives::Triangles(tris)
            }
            crate::topology::EntityDim::Edge => {
                let mut segs = Vec::new();
                for id in &ids {
                    if let Some(ent) = mesh.topology.entity(dim, *id) {
                        for &si in &ent.members {
                            if let Some(seg) = mesh.topology.edge_segments.get(si as usize) {
                                let a = DVec3::from_array(mesh.nodes[seg.nodes[0] as usize]);
                                let b = DVec3::from_array(mesh.nodes[seg.nodes[1] as usize]);
                                bmin = bmin.min(a).min(b);
                                bmax = bmax.max(a).max(b);
                                segs.push([a, b]);
                            }
                        }
                    }
                }
                if segs.is_empty() {
                    return Err(format!(
                        "局部尺寸规则{label}的目标边实体 ({ids:?}) 在当前网格拓扑中不存在"
                    ));
                }
                RulePrimitives::Segments(segs)
            }
            crate::topology::EntityDim::Vertex => {
                let mut pts = Vec::new();
                for id in &ids {
                    if let Some(ent) = mesh.topology.entity(dim, *id) {
                        for &ni in &ent.members {
                            if let Some(raw) = mesh.nodes.get(ni as usize) {
                                let q = DVec3::from_array(*raw);
                                bmin = bmin.min(q);
                                bmax = bmax.max(q);
                                pts.push(q);
                            }
                        }
                    }
                }
                if pts.is_empty() {
                    return Err(format!(
                        "局部尺寸规则{label}的目标顶点实体 ({ids:?}) 在当前网格拓扑中不存在"
                    ));
                }
                RulePrimitives::Points(pts)
            }
            crate::topology::EntityDim::Domain => {
                return Err(format!("局部尺寸规则{label}不支持 3D 域目标"));
            }
        };
        let pad = DVec3::splat(rule.dist_max);
        let grid = if primitives.len() > 32 {
            let cell = rule.dist_max.max(ext / 32.0).max(1e-9);
            let mut g = SpatialGrid3D::new(cell);
            match &primitives {
                RulePrimitives::Triangles(tris) => {
                    for (idx, t) in tris.iter().enumerate() {
                        let pmin = t[0].min(t[1]).min(t[2]) - pad;
                        let pmax = t[0].max(t[1]).max(t[2]) + pad;
                        g.insert_aabb(idx, pmin, pmax);
                    }
                }
                RulePrimitives::Segments(segs) => {
                    for (idx, s) in segs.iter().enumerate() {
                        let pmin = s[0].min(s[1]) - pad;
                        let pmax = s[0].max(s[1]) + pad;
                        g.insert_aabb(idx, pmin, pmax);
                    }
                }
                RulePrimitives::Points(pts) => {
                    for (idx, &q) in pts.iter().enumerate() {
                        g.insert_aabb(idx, q - pad, q + pad);
                    }
                }
            }
            Some(g)
        } else {
            None
        };
        out.push(CompiledLocalRule {
            h_min: rule.h_min,
            dist_max: rule.dist_max,
            aabb_min: bmin - pad,
            aabb_max: bmax + pad,
            primitives,
            grid,
        });
    }
    Ok(out)
}

#[inline]
fn bface_normal_centroid(nodes: &[[f64; 3]], tri: [u32; 3], area_eps: f64) -> Option<(DVec3, DVec3)> {
    let a = DVec3::from_array(nodes[tri[0] as usize]);
    let b = DVec3::from_array(nodes[tri[1] as usize]);
    let c = DVec3::from_array(nodes[tri[2] as usize]);
    let n = (b - a).cross(c - a);
    let len = n.length();
    if len <= area_eps {
        return None;
    }
    Some((n / len, (a + b + c) / 3.0))
}

fn unchanged_refine_result(mesh: &MeshData, hit_tet_cap: bool) -> (Arc<MeshData>, LocalRefineStats) {
    let tets = mesh.tets.len();
    let nodes = mesh.nodes.len();
    (
        Arc::new(mesh.clone()),
        LocalRefineStats {
            passes_executed: 0,
            tets_before: tets,
            tets_after: tets,
            nodes_before: nodes,
            nodes_after: nodes,
            hit_tet_cap,
        },
    )
}

fn build_curvature_samples(
    mesh: &MeshData,
    cr: &crate::model::CurvatureRefinement,
    features: &[crate::geometry::ResolvedFeature],
    ext: f64,
) -> CurvatureField {
    if !cr.enabled {
        return CurvatureField::new(Vec::new(), ext);
    }
    let n_2pi = cr.elements_per_2pi as f64;
    let h_floor = cr.min_size;
    let feature_angle_rad = mesh.topology.feature_angle_deg.to_radians();
    let area_eps = (1e-14 * ext * ext).max(1e-30);
    let len_eps = (1e-10 * ext).max(1e-18);
    let mut samples = Vec::new();

    // 1. Discrete dihedral curvature on smooth boundary face pairs (same boundary_id).
    let mut edge_to_tris: HashMap<(u32, u32), Vec<(u32, DVec3, DVec3)>> = HashMap::new();
    for bf in &mesh.boundary_faces {
        let Some((normal, centroid)) = bface_normal_centroid(&mesh.nodes, bf.tri, area_eps) else {
            continue;
        };
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            edge_to_tris
                .entry(canon_edge(bf.tri[i], bf.tri[j]))
                .or_default()
                .push((bf.boundary_id, normal, centroid));
        }
    }
    for ((u, v), inc) in edge_to_tris {
        if inc.len() != 2 || inc[0].0 != inc[1].0 {
            continue;
        }
        let cos_a = inc[0].1.dot(inc[1].1).clamp(-1.0, 1.0);
        let theta = cos_a.acos();
        if theta <= 1e-3 || theta >= feature_angle_rad {
            continue;
        }
        let p_u = DVec3::from_array(mesh.nodes[u as usize]);
        let p_v = DVec3::from_array(mesh.nodes[v as usize]);
        let mid = (p_u + p_v) * 0.5;
        let span = inc[0].2.distance(inc[1].2);
        if span <= len_eps {
            continue;
        }
        let radius_curv = span / theta;
        let h_curv = (2.0 * std::f64::consts::PI * radius_curv / n_2pi).max(h_floor);
        let influence = (span * 1.5).max(h_curv * 1.5);
        samples.push(CurvatureSample {
            pos: mid,
            h_target: h_curv,
            influence_radius: influence,
        });
    }

    // 2. Analytical surface curvature for built-in Cylinder / Sphere primitives.
    let mut bnd_dom: HashMap<u32, usize> = HashMap::new();
    for bi in &mesh.boundaries {
        bnd_dom.insert(bi.id, bi.domain);
    }
    for bf in &mesh.boundary_faces {
        let Some(&dom) = bnd_dom.get(&bf.boundary_id) else { continue };
        let Some(feat) = features.get(dom) else { continue };
        let Some((normal, centroid)) = bface_normal_centroid(&mesh.nodes, bf.tri, area_eps) else {
            continue;
        };
        let analytical_r = match &feat.shape {
            crate::geometry::Shape::Cylinder { radius, .. } if normal.z.abs() < 0.5 => Some(*radius),
            crate::geometry::Shape::Sphere { radius } => Some(*radius),
            _ => None,
        };
        if let Some(r) = analytical_r {
            if r > len_eps {
                let h_curv = (2.0 * std::f64::consts::PI * r / n_2pi).max(h_floor);
                let influence = (h_curv * 1.75).max(r * 0.25);
                samples.push(CurvatureSample {
                    pos: centroid,
                    h_target: h_curv,
                    influence_radius: influence,
                });
            }
        }
    }
    CurvatureField::new(samples, ext)
}

fn eval_target_size(
    p: DVec3,
    h_base: f64,
    rules: &[CompiledLocalRule],
    curv: &CurvatureField,
) -> f64 {
    let mut h_req = curv.eval_size(p, h_base);
    for r in rules {
        h_req = h_req.min(r.eval_size(p, h_base));
    }
    h_req
}

/// Evaluate the minimum required element size across a tetrahedron's centroid and 4 vertices so
/// narrow `dist_max` rules touching a face, edge, or vertex always seed refinement.
fn eval_tet_target_size(
    pts: [DVec3; 4],
    h_base: f64,
    rules: &[CompiledLocalRule],
    curv: &CurvatureField,
) -> f64 {
    let centroid = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25;
    let mut h_req = eval_target_size(centroid, h_base, rules, curv);
    for p in pts {
        h_req = h_req.min(eval_target_size(p, h_base, rules, curv));
    }
    for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
        let mid = (pts[i] + pts[j]) * 0.5;
        h_req = h_req.min(eval_target_size(mid, h_base, rules, curv));
    }
    for (i, j, k) in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)] {
        let fc = (pts[i] + pts[j] + pts[k]) / 3.0;
        h_req = h_req.min(eval_target_size(fc, h_base, rules, curv));
    }
    h_req
}

/// Safely project newly created boundary nodes on analytical curved surfaces (Cylinder lateral /
/// Sphere) onto the exact primitive radius `R`, accepting each move only when all incident tets
/// preserve strictly positive orientation and healthy Scaled Jacobian (>= 0.15).
fn project_curved_boundary_nodes_safely(
    state: &mut LebState,
    mesh: &MeshData,
    features: &[crate::geometry::ResolvedFeature],
    ext: f64,
) -> HashSet<u32> {
    let mut moved_nodes = HashSet::new();
    if features.is_empty() {
        return moved_nodes;
    }
    let len_eps = (1e-10 * ext).max(1e-18);
    let vol_eps = (1e-18 * ext * ext * ext).max(1e-36);
    let mut bnd_dom_bin: HashMap<u32, (usize, usize)> = HashMap::new();
    for bi in &mesh.boundaries {
        bnd_dom_bin.insert(bi.id, (bi.domain, bi.bin));
    }

    // Track every curved domain incident to each node (even when already on-surface) so
    // cross-domain curved seams are unconditionally blocked from projection.
    let mut node_curved_dom: HashMap<u32, usize> = HashMap::new();
    let mut candidates: HashMap<u32, (usize, [f64; 3])> = HashMap::new();
    let mut blocked_nodes: HashSet<u32> = HashSet::new();
    let mut non_curved_faces: Vec<(usize, usize, [u32; 3])> = Vec::new();
    for bf in state.bfaces.iter().flatten() {
        let Some(&(dom, bin)) = bnd_dom_bin.get(&bf.boundary_id) else { continue };
        let Some(feat) = features.get(dom) else { continue };
        let is_curved = match &feat.shape {
            crate::geometry::Shape::Cylinder { .. } => bin < 4,
            crate::geometry::Shape::Sphere { .. } => true,
            _ => false,
        };
        if !is_curved {
            non_curved_faces.push((dom, bin, bf.tri));
            continue;
        }
        for &ni in &bf.tri {
            if let Some(&prev_dom) = node_curved_dom.get(&ni) {
                if prev_dom != dom {
                    blocked_nodes.insert(ni);
                }
            } else {
                node_curved_dom.insert(ni, dom);
            }
            if blocked_nodes.contains(&ni) || candidates.contains_key(&ni) {
                continue;
            }
            let p = DVec3::from_array(state.nodes[ni as usize]);
            let target = match &feat.shape {
                crate::geometry::Shape::Cylinder { radius, .. } => {
                    let dx = p.x - feat.center.x;
                    let dy = p.y - feat.center.y;
                    let r = (dx * dx + dy * dy).sqrt();
                    if r > len_eps && (radius - r).abs() > 1e-9 * radius {
                        let s = radius / r;
                        Some([feat.center.x + dx * s, feat.center.y + dy * s, p.z])
                    } else {
                        None
                    }
                }
                crate::geometry::Shape::Sphere { radius } => {
                    let d = p - feat.center;
                    let r = d.length();
                    if r > len_eps && (radius - r).abs() > 1e-9 * radius {
                        let q = feat.center + d * (*radius / r);
                        Some([q.x, q.y, q.z])
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(pos) = target {
                candidates.insert(ni, (dom, pos));
            }
        }
    }
    if candidates.is_empty() {
        return moved_nodes;
    }

    // Only allow a curved node to touch a non-curved face when that non-curved face is a horizontal
    // end cap (`bin >= 4`) of the *exact same* Cylinder domain (radial projection keeps z intact).
    // Any other planar face (e.g. a Box vertical wall welded in FormUnion) blocks projection.
    for (nc_dom, nc_bin, tri) in non_curved_faces {
        let is_cyl_cap = features
            .get(nc_dom)
            .is_some_and(|f| matches!(f.shape, crate::geometry::Shape::Cylinder { .. }) && nc_bin >= 4);
        for ni in tri {
            if let Some(&c_dom) = node_curved_dom.get(&ni) {
                if !(is_cyl_cap && nc_dom == c_dom) {
                    blocked_nodes.insert(ni);
                }
            }
        }
    }

    // Build node -> incident active tet indices.
    let mut node_tets: HashMap<u32, Vec<usize>> = HashMap::new();
    for (ti, opt) in state.tets.iter().enumerate() {
        let Some(t) = opt else { continue };
        for &ni in t {
            if candidates.contains_key(&ni) && !blocked_nodes.contains(&ni) {
                node_tets.entry(ni).or_default().push(ti);
            }
        }
    }

    let mut ordered: Vec<(u32, [f64; 3])> = candidates
        .into_iter()
        .filter(|(ni, _)| !blocked_nodes.contains(ni))
        .map(|(ni, (_, pos))| (ni, pos))
        .collect();
    ordered.sort_by_key(|(ni, _)| *ni);
    for (ni, new_pos) in ordered {
        let old_pos = state.nodes[ni as usize];
        let Some(inc) = node_tets.get(&ni) else { continue };
        state.nodes[ni as usize] = new_pos;
        let mut ok = true;
        for &ti in inc {
            let Some(t) = state.tets[ti] else { continue };
            if tet_signed_vol6(&state.nodes, t) <= vol_eps {
                ok = false;
                break;
            }
            let sj = crate::mesh_quality::evaluate_tet(
                DVec3::from_array(state.nodes[t[0] as usize]),
                DVec3::from_array(state.nodes[t[1] as usize]),
                DVec3::from_array(state.nodes[t[2] as usize]),
                DVec3::from_array(state.nodes[t[3] as usize]),
            )
            .scaled_jacobian;
            if !sj.is_finite() || sj < 0.15 {
                ok = false;
                break;
            }
        }
        if ok {
            moved_nodes.insert(ni);
        } else {
            state.nodes[ni as usize] = old_pos;
        }
    }
    moved_nodes
}

/// Refine a tetrahedral mesh using conforming 3D Rivara Longest-Edge Bisection (LEB)
/// driven by `MeshSettings::local_size_rules` and `MeshSettings::curvature_refinement`.
///
/// Enforces positive tetrahedron orientation, boundary conformity, persistent topology
/// refresh, and strict `max_passes` / `max_tets` safety caps.
pub fn refine_mesh_by_size_field(
    mesh: &MeshData,
    project: &crate::model::Project,
    params: &HashMap<String, f64>,
    features: &[crate::geometry::ResolvedFeature],
    max_passes: usize,
    max_tets: usize,
) -> Result<(Arc<MeshData>, LocalRefineStats), String> {
    project.mesh.validate_local_sizing(&project.named_selections)?;
    let tets_before = mesh.tets.len();
    let nodes_before = mesh.nodes.len();
    if tets_before == 0 || !project.mesh.has_active_local_refinement() {
        return Ok(unchanged_refine_result(mesh, false));
    }

    let start = Instant::now();
    let raw_ext = mesh.bbox.extents().max_element();
    let ext = if raw_ext.is_finite() && raw_ext > 1e-15 { raw_ext } else { 1.0 };
    let compiled_rules = compile_local_rules(mesh, project, params, ext)?;
    let curv_field = build_curvature_samples(mesh, &project.mesh.curvature_refinement, features, ext);
    if compiled_rules.is_empty() && curv_field.is_empty() {
        return Ok(unchanged_refine_result(mesh, false));
    }

    let h_base = (ext / project.mesh.preset.factor()).max(ext * 1e-6);
    let mut state = LebState::from_mesh(mesh);
    let mut tet_h_cache: Vec<Option<f64>> = vec![None; state.tets.len()];
    let mut passes_executed = 0usize;
    let mut hit_tet_cap = state.active_tets >= max_tets;

    for _pass in 0..max_passes {
        if state.active_tets >= max_tets {
            hit_tet_cap = true;
            break;
        }
        if tet_h_cache.len() < state.tets.len() {
            tet_h_cache.resize(state.tets.len(), None);
        }
        let mut marked: Vec<(usize, f64)> = Vec::new();
        for (ti, opt) in state.tets.iter().enumerate() {
            let Some(t) = opt else { continue };
            let pts = [
                DVec3::from_array(state.nodes[t[0] as usize]),
                DVec3::from_array(state.nodes[t[1] as usize]),
                DVec3::from_array(state.nodes[t[2] as usize]),
                DVec3::from_array(state.nodes[t[3] as usize]),
            ];
            let l_max = pts[0]
                .distance_squared(pts[1])
                .max(pts[0].distance_squared(pts[2]))
                .max(pts[0].distance_squared(pts[3]))
                .max(pts[1].distance_squared(pts[2]))
                .max(pts[1].distance_squared(pts[3]))
                .max(pts[2].distance_squared(pts[3]))
                .sqrt();
            let h_req = match tet_h_cache[ti] {
                Some(cached) => cached,
                None => {
                    let v = eval_tet_target_size(pts, h_base, &compiled_rules, &curv_field);
                    tet_h_cache[ti] = Some(v);
                    v
                }
            };
            if h_req.is_finite() && l_max > h_req * 1.15 {
                marked.push((ti, l_max / h_req));
            }
        }
        if marked.is_empty() {
            break;
        }
        marked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut any_split = false;
        for (ti, _) in marked {
            if state.active_tets >= max_tets {
                hit_tet_cap = true;
                break;
            }
            if state.tets[ti].is_some() {
                match state.bisect_tet_conforming_budgeted(ti, max_tets) {
                    BisectOutcome::Split => any_split = true,
                    BisectOutcome::HitCap { did_split } => {
                        if did_split {
                            any_split = true;
                        }
                        hit_tet_cap = true;
                        break;
                    }
                    BisectOutcome::GuardOrNoOp => {}
                }
            }
        }
        if !any_split {
            break;
        }
        let moved_nodes = project_curved_boundary_nodes_safely(&mut state, mesh, features, ext);
        if !moved_nodes.is_empty() {
            for (ti, opt) in state.tets.iter().enumerate() {
                if let Some(t) = opt {
                    if ti < tet_h_cache.len() && t.iter().any(|ni| moved_nodes.contains(ni)) {
                        tet_h_cache[ti] = None;
                    }
                }
            }
        }
        passes_executed += 1;
    }

    if passes_executed == 0 {
        return Ok(unchanged_refine_result(mesh, hit_tet_cap));
    }

    let refined = state.into_mesh_data(mesh, start.elapsed().as_secs_f64() * 1000.0);
    let stats = LocalRefineStats {
        passes_executed,
        tets_before,
        tets_after: refined.tets.len(),
        nodes_before,
        nodes_after: refined.nodes.len(),
        hit_tet_cap,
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


    #[test]
    fn local_size_face_edge_vertex_and_named_selection_refinement_preserves_quality() {
        use crate::model::{
            GeometryFeature, GeometryKind, LocalSizeRule, LocalSizeTarget, NamedSelection,
            SelectionRule,
        };
        use crate::topology::{EntityDim, RebindStatus};

        let mut base = Project::blank();
        base.mesh.preset = MeshPreset::Coarser;
        base.geometry = vec![GeometryFeature {
            name: "Block".into(),
            kind: GeometryKind::Box {
                width: "0.20".into(),
                depth: "0.08".into(),
                height: "0.04".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        let params = HashMap::new();
        let mesh_coarse = generate_mesh(&base, &params).unwrap();
        let vol_coarse: f64 = mesh_coarse
            .tets
            .iter()
            .map(|&t| tet_signed_vol6(&mesh_coarse.nodes, t) / 6.0)
            .sum();
        let area_coarse: f64 = mesh_coarse.boundaries.iter().map(|b| b.area).sum();

        // 1. Face refinement via NamedSelection (-X face at x = -0.10)
        let mut p_face = base.clone();
        p_face.named_selections.push(NamedSelection {
            id: "ns_left".into(),
            name: "LeftFace".into(),
            dim: EntityDim::Face,
            rule: SelectionRule::BoundingBox {
                min: ["-0.105".into(), "-0.05".into(), "-0.03".into()],
                max: ["-0.095".into(), "0.05".into(), "0.03".into()],
            },
            resolved_ids: Vec::new(),
            status: RebindStatus::Unresolved,
            status_message: None,
        });
        p_face.mesh.local_size_rules.push(LocalSizeRule {
            id: "lsr_face".into(),
            name: "RefineLeftFace".into(),
            enabled: true,
            target: LocalSizeTarget::NamedSelection {
                selection_id: "ns_left".into(),
            },
            h_min: 0.012,
            dist_max: 0.045,
        });
        let mesh_face = generate_mesh(&p_face, &params).unwrap();
        assert!(
            mesh_face.tets.len() > mesh_coarse.tets.len(),
            "local face refinement must increase tet count ({} vs {})",
            mesh_face.tets.len(),
            mesh_coarse.tets.len()
        );

        // Near-field (-X: x < -0.06) elements must be significantly smaller than far-field (x > 0.04)
        let avg_edge = |m: &MeshData, x_pred: fn(f64) -> bool| -> f64 {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for &t in &m.tets {
                let p0 = DVec3::from_array(m.nodes[t[0] as usize]);
                let p1 = DVec3::from_array(m.nodes[t[1] as usize]);
                let p2 = DVec3::from_array(m.nodes[t[2] as usize]);
                let p3 = DVec3::from_array(m.nodes[t[3] as usize]);
                let cx = (p0.x + p1.x + p2.x + p3.x) * 0.25;
                if x_pred(cx) {
                    let lmax = p0
                        .distance(p1)
                        .max(p0.distance(p2))
                        .max(p0.distance(p3))
                        .max(p1.distance(p2))
                        .max(p1.distance(p3))
                        .max(p2.distance(p3));
                    sum += lmax;
                    cnt += 1;
                }
            }
            assert!(cnt > 0, "expected tets in sampled region");
            sum / cnt as f64
        };
        let near_h = avg_edge(&mesh_face, |x| x < -0.06);
        let far_h = avg_edge(&mesh_face, |x| x > 0.04);
        assert!(
            near_h < far_h * 0.75,
            "near-field mean edge {near_h:.5} should be < 0.75 * far-field {far_h:.5}"
        );

        // Positive orientation, volume & boundary area conservation, healthy quality, and NS rebinding
        for &t in &mesh_face.tets {
            assert!(tet_signed_vol6(&mesh_face.nodes, t) > 0.0, "inverted tet after LEB");
        }
        let vol_face: f64 = mesh_face
            .tets
            .iter()
            .map(|&t| tet_signed_vol6(&mesh_face.nodes, t) / 6.0)
            .sum();
        let area_face: f64 = mesh_face.boundaries.iter().map(|b| b.area).sum();
        assert!(((vol_face - vol_coarse) / vol_coarse).abs() < 1e-6);
        assert!(((area_face - area_coarse) / area_coarse).abs() < 1e-6);

        let report = crate::mesh_quality::evaluate_mesh(&mesh_face);
        assert_eq!(report.inverted_count, 0);
        assert!(
            report.scaled_jacobian.min > 0.15,
            "min scaled Jacobian {:.3} too low",
            report.scaled_jacobian.min
        );

        p_face.resolve_named_selections(&mesh_face.topology, mesh_face.bbox, &params);
        assert_eq!(p_face.named_selections[0].status, RebindStatus::Resolved);
        assert!(!p_face.named_selections[0].resolved_ids.is_empty());

        // 2. Direct Edge & Vertex entity refinement
        let edge_id = mesh_coarse.topology.edges[0].id;
        let vert_id = mesh_coarse.topology.vertices[0].id;
        let mut p_ev = base.clone();
        p_ev.mesh.local_size_rules = vec![
            LocalSizeRule {
                id: "lsr_e".into(),
                name: "Edge1".into(),
                enabled: true,
                target: LocalSizeTarget::Entity {
                    dim: EntityDim::Edge,
                    entity_id: edge_id,
                },
                h_min: 0.015,
                dist_max: 0.03,
            },
            LocalSizeRule {
                id: "lsr_v".into(),
                name: "Vert1".into(),
                enabled: true,
                target: LocalSizeTarget::Entity {
                    dim: EntityDim::Vertex,
                    entity_id: vert_id,
                },
                h_min: 0.010,
                dist_max: 0.025,
            },
        ];
        let mesh_ev = generate_mesh(&p_ev, &params).unwrap();
        assert!(mesh_ev.tets.len() > mesh_coarse.tets.len());
        let rep_ev = crate::mesh_quality::evaluate_mesh(&mesh_ev);
        assert_eq!(rep_ev.inverted_count, 0);
        assert!(rep_ev.scaled_jacobian.min > 0.15);
    }

    #[test]
    fn curvature_refinement_refines_cylinder_and_respects_max_tets_cap() {
        use crate::model::{CurvatureRefinement, GeometryFeature, GeometryKind};

        let mut p = Project::blank();
        p.mesh.preset = MeshPreset::ExtremelyCoarse;
        p.geometry = vec![GeometryFeature {
            name: "Cyl".into(),
            kind: GeometryKind::Cylinder {
                radius: "0.04".into(),
                height: "0.10".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        let params = HashMap::new();
        let features = crate::geometry::resolve_features(&p, &params).unwrap();
        let coarse = generate_mesh(&p, &params).unwrap();

        p.mesh.curvature_refinement = CurvatureRefinement {
            enabled: true,
            elements_per_2pi: 24,
            min_size: 0.005,
        };
        let refined = generate_mesh(&p, &params).unwrap();
        assert!(
            refined.tets.len() > coarse.tets.len(),
            "curvature refinement should refine cylinder ({} vs {})",
            refined.tets.len(),
            coarse.tets.len()
        );
        let rep = crate::mesh_quality::evaluate_mesh(&refined);
        assert_eq!(rep.inverted_count, 0);
        assert!(
            rep.scaled_jacobian.min > 0.15,
            "cylinder min SJ {:.3} too low",
            rep.scaled_jacobian.min
        );

        // Safety cap: tight max_tets stops cleanly with hit_tet_cap = true
        let cap = coarse.tets.len() + 20;
        let (capped, stats) =
            refine_mesh_by_size_field(&coarse, &p, &params, &features, 6, cap).unwrap();
        assert!(stats.hit_tet_cap, "expected hit_tet_cap=true under tight cap");
        assert!(
            capped.tets.len() <= cap,
            "capped tet count ({}) must not exceed max_tets ({cap})",
            capped.tets.len()
        );
        assert!(capped.tets.len() < refined.tets.len());
        assert_eq!(crate::mesh_quality::evaluate_mesh(&capped).inverted_count, 0);
    }

    #[test]
    fn narrow_dist_max_refines_via_vertices_and_missing_entity_fails_closed() {
        use crate::model::{LocalSizeRule, LocalSizeTarget};
        use crate::topology::EntityDim;

        let mut p = Project::blank();
        p.mesh.preset = MeshPreset::ExtremelyCoarse;
        let params = crate::model::evaluate_project_parameters(&p).0;
        let coarse = generate_mesh(&p, &params).unwrap();

        // dist_max = 0.002 is smaller than the distance from the face to any coarse tet centroid,
        // yet vertex sampling must still trigger refinement on boundary-touching tets.
        let mut p_narrow = p.clone();
        p_narrow.mesh.local_size_rules = vec![LocalSizeRule {
            id: "lsr_narrow".into(),
            name: "ThinZone".into(),
            enabled: true,
            target: LocalSizeTarget::Entity {
                dim: EntityDim::Face,
                entity_id: 1,
            },
            h_min: 0.005,
            dist_max: 0.002,
        }];
        let refined = generate_mesh(&p_narrow, &params).unwrap();
        assert!(
            refined.tets.len() > coarse.tets.len(),
            "narrow dist_max should still refine boundary-touching tets ({} vs {})",
            refined.tets.len(),
            coarse.tets.len()
        );

        // Nonexistent entity ID must fail closed instead of silently skipping.
        let mut p_missing = p.clone();
        p_missing.mesh.local_size_rules = vec![LocalSizeRule {
            id: "lsr_bad".into(),
            name: "MissingFace".into(),
            enabled: true,
            target: LocalSizeTarget::Entity {
                dim: EntityDim::Face,
                entity_id: 9999,
            },
            h_min: 0.005,
            dist_max: 0.02,
        }];
        assert!(generate_mesh(&p_missing, &params).is_err());
    }
}
