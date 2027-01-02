//! Persistent 4-level topological entity extraction, geometric signatures,
//! and deterministic rebinding engine.
//!
//! Extracts:
//! - **Domains (3D)**: tetrahedral volumes grouped by domain index
//! - **Faces (2D)**: boundary surfaces grouped by `boundary_id`
//! - **Edges (1D)**: sharp feature creases (dihedral angle > `feature_angle_deg`),
//!   domain-interface seams, and boundary-group seams
//! - **Vertices (0D)**: edge junctions (degree != 2) and sharp edge corners

use crate::geometry::{Bounds, BoundaryInfo};
use crate::mesh::{BoundaryFace, DomainInfo};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Topological entity dimension (0D vertex .. 3D domain).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EntityDim {
    Domain,
    Face,
    Edge,
    Vertex,
}

impl EntityDim {
    pub fn as_u8(self) -> u8 {
        match self {
            EntityDim::Vertex => 0,
            EntityDim::Edge => 1,
            EntityDim::Face => 2,
            EntityDim::Domain => 3,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            EntityDim::Domain => "域 (3D)",
            EntityDim::Face => "面 (2D)",
            EntityDim::Edge => "边 (1D)",
            EntityDim::Vertex => "点 (0D)",
        }
    }
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Deterministic geometric signature attached to every persistent entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometricSignature {
    pub dim: EntityDim,
    /// Volume [m³] for Domain, area [m²] for Face, length [m] for Edge, 0 for Vertex.
    pub measure: f64,
    /// Measure-weighted centroid [x, y, z].
    pub centroid: [f64; 3],
    /// Unit average normal for Face, unit tangent for Edge, None for Domain/Vertex.
    #[serde(default)]
    pub direction: Option<[f64; 3]>,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    /// Optional native CAD / physical group tag (e.g. from STEP/BREP/Gmsh).
    #[serde(default)]
    pub native_tag: Option<i64>,
    /// Optional native CAD / physical group name.
    #[serde(default)]
    pub native_name: Option<String>,
    /// Marks a signature loaded with corrupted / non-finite / negative geometry (strict fail-closed).
    #[serde(default, skip_serializing_if = "is_false")]
    pub invalid_geometry: bool,
}

/// Reference to a persistent entity stored in a `NamedSelection`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityRef {
    #[serde(default)]
    pub entity_id: Option<u32>,
    pub signature: GeometricSignature,
}

/// Persistent topological entity across one of the four dimensions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PersistentEntity {
    pub id: u32,
    pub dim: EntityDim,
    pub name: String,
    pub signature: GeometricSignature,
    /// Member indices:
    /// - Domain: `domain.index as u32`
    /// - Face: indices into `MeshData::boundary_faces`
    /// - Edge: indices into `TopologyTable::edge_segments`
    /// - Vertex: node index in `MeshData::nodes`
    pub members: Vec<u32>,
}

/// A single mesh segment belonging to a topological 1D edge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopologyEdgeSegment {
    pub nodes: [u32; 2],
    pub edge_id: u32,
}

/// Native 1D curve physical group imported from STEP/BREP/Gmsh MSH (element types 1 and 8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeCurveGroup {
    pub tag: i64,
    pub name: Option<String>,
    pub segments: Vec<[u32; 2]>,
    pub extra_groups: Vec<(i64, Option<String>)>,
}

/// Complete 4-level persistent topology table for a mesh.
#[derive(Clone, Debug, Default)]
pub struct TopologyTable {
    pub feature_angle_deg: f64,
    pub domains: Vec<PersistentEntity>,
    pub faces: Vec<PersistentEntity>,
    pub edges: Vec<PersistentEntity>,
    pub vertices: Vec<PersistentEntity>,
    pub edge_segments: Vec<TopologyEdgeSegment>,
    /// Additional native physical group memberships `(tag, name)` for entities belonging to
    /// multiple overlapping physical groups (e.g. MSH v4 `$Entities` with `numPhysicalTags > 1`).
    pub extra_native_groups: BTreeMap<(EntityDim, u32), Vec<(i64, Option<String>)>>,
}

/// Runtime resolution / rebinding status.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RebindStatus {
    Resolved,
    Partial,
    #[default]
    Unresolved,
}

impl RebindStatus {
    pub fn label(self) -> &'static str {
        match self {
            RebindStatus::Resolved => "已解析",
            RebindStatus::Partial => "部分解析",
            RebindStatus::Unresolved => "未解析",
        }
    }
}

/// Method used to match a persistent entity reference during rebinding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RebindMethod {
    NativeTag,
    NativeName,
    Signature,
    None,
}

/// Configurable thresholds for deterministic signature rebinding.
#[derive(Clone, Copy, Debug)]
pub struct RebindConfig {
    /// Minimum similarity score in `[0, 1]` required to accept a match.
    pub min_confidence: f64,
    /// Minimum gap between top-1 and top-2 scores to avoid an ambiguous tie.
    pub ambiguity_margin: f64,
    /// Minimum positional agreement score in `[0, 1]` required for geometric fallback.
    pub min_pos_score: f64,
}

impl Default for RebindConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.55,
            ambiguity_margin: 0.08,
            min_pos_score: 0.15,
        }
    }
}

/// Outcome of rebinding a single `EntityRef` against a `TopologyTable`.
#[derive(Clone, Debug, PartialEq)]
pub struct EntityRebindOutcome {
    pub status: RebindStatus,
    pub matched_id: Option<u32>,
    pub confidence: f64,
    pub method: RebindMethod,
    pub reason: Option<String>,
}

fn vec3(p: [f64; 3]) -> DVec3 {
    DVec3::new(p[0], p[1], p[2])
}

fn arr3(v: DVec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

fn unit_or_none(v: DVec3) -> Option<[f64; 3]> {
    let l = v.length();
    if l > 1e-12 && l.is_finite() {
        Some(arr3(v / l))
    } else {
        None
    }
}

fn signed_tet_vol6(nodes: &[[f64; 3]], tet: [u32; 4]) -> Option<f64> {
    let r0 = *nodes.get(tet[0] as usize)?;
    let r1 = *nodes.get(tet[1] as usize)?;
    let r2 = *nodes.get(tet[2] as usize)?;
    let r3 = *nodes.get(tet[3] as usize)?;
    if !is_finite_arr3(r0) || !is_finite_arr3(r1) || !is_finite_arr3(r2) || !is_finite_arr3(r3) {
        return None;
    }
    let p0 = vec3(r0);
    let p1 = vec3(r1);
    let p2 = vec3(r2);
    let p3 = vec3(r3);
    let v = (p1 - p0).dot((p2 - p0).cross(p3 - p0));
    v.is_finite().then_some(v)
}

fn face_geometry(nodes: &[[f64; 3]], tri: [u32; 3]) -> Option<(f64, DVec3, DVec3)> {
    let ra = *nodes.get(tri[0] as usize)?;
    let rb = *nodes.get(tri[1] as usize)?;
    let rc = *nodes.get(tri[2] as usize)?;
    if !is_finite_arr3(ra) || !is_finite_arr3(rb) || !is_finite_arr3(rc) {
        return None;
    }
    let pa = vec3(ra);
    let pb = vec3(rb);
    let pc = vec3(rc);
    let cross = (pb - pa).cross(pc - pa);
    let area = 0.5 * cross.length();
    let centroid = (pa + pb + pc) / 3.0;
    if !area.is_finite() || !is_finite_arr3(arr3(centroid)) {
        return None;
    }
    let normal = if cross.length_squared() > 1e-30 {
        cross.normalize()
    } else {
        DVec3::Z
    };
    Some((area, centroid, normal))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EdgeKey {
    a: u32,
    b: u32,
}

impl EdgeKey {
    fn new(u: u32, v: u32) -> Self {
        if u < v {
            Self { a: u, b: v }
        } else {
            Self { a: v, b: u }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SeamLabel {
    /// Sorted unique `(domain, boundary_id)` pairs of incident boundary faces.
    sides: Vec<(u32, u32)>,
}

impl TopologyTable {
    /// Extract a complete, deterministic 4-level topology table from mesh buffers.
    pub fn extract(
        nodes: &[[f64; 3]],
        tets: &[[u32; 4]],
        tet_domain: &[u32],
        boundary_faces: &[BoundaryFace],
        boundaries: &[BoundaryInfo],
        domains: &[DomainInfo],
        feature_angle_deg: f64,
    ) -> Self {
        Self::extract_with_native_curves(
            nodes,
            tets,
            tet_domain,
            boundary_faces,
            boundaries,
            domains,
            feature_angle_deg,
            &[],
        )
    }

    /// Extract a deterministic 4-level topology table, preserving imported native 1D curve
    /// physical groups verbatim instead of overwriting them via feature-angle heuristics.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_with_native_curves(
        nodes: &[[f64; 3]],
        tets: &[[u32; 4]],
        tet_domain: &[u32],
        boundary_faces: &[BoundaryFace],
        boundaries: &[BoundaryInfo],
        domains: &[DomainInfo],
        feature_angle_deg: f64,
        native_curves: &[NativeCurveGroup],
    ) -> Self {
        let angle_deg = if feature_angle_deg.is_finite() {
            feature_angle_deg.clamp(1.0, 89.0)
        } else {
            35.0
        };
        let angle_rad = angle_deg.to_radians();

        let dom_entities = extract_domains(nodes, tets, tet_domain, domains);
        let face_entities = extract_faces(nodes, boundary_faces, boundaries);
        let (edge_entities, edge_segments, vertex_entities, extra_native_groups) =
            if native_curves.is_empty() {
                let (e, s, v) = extract_edges_and_vertices(nodes, boundary_faces, angle_rad);
                (e, s, v, BTreeMap::new())
            } else {
                extract_native_edges_and_vertices(nodes, boundary_faces, native_curves, angle_rad)
            };

        Self {
            feature_angle_deg: angle_deg,
            domains: dom_entities,
            faces: face_entities,
            edges: edge_entities,
            vertices: vertex_entities,
            edge_segments,
            extra_native_groups,
        }
    }

    /// Return all native physical group `(tag, name)` pairs associated with `entity`
    /// (its primary signature tag/name plus any overlapping extra memberships).
    pub fn entity_native_groups<'a>(
        &'a self,
        entity: &'a PersistentEntity,
    ) -> Vec<(Option<i64>, Option<&'a str>)> {
        let mut groups = Vec::new();
        let primary_name = entity
            .signature
            .native_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if entity.signature.native_tag.is_some() || primary_name.is_some() {
            groups.push((entity.signature.native_tag, primary_name));
        }
        if let Some(extras) = self.extra_native_groups.get(&(entity.dim, entity.id)) {
            for (tag, name) in extras {
                let clean = name.as_deref().map(str::trim).filter(|s| !s.is_empty());
                groups.push((Some(*tag), clean));
            }
        }
        groups
    }

    /// Build initial `NamedSelection` (`SelectionRule::NativeGroup`) entries for every persistent
    /// entity carrying a native CAD/physical group tag or name, aggregating shared cross-domain
    /// physical groups and overlapping MSH v4 group memberships into unique IDs.
    pub fn native_group_selections(&self) -> Vec<crate::model::NamedSelection> {
        let mut out: Vec<crate::model::NamedSelection> = Vec::new();
        let mut id_to_idx: HashMap<String, usize> = HashMap::new();
        let groups: [(&str, &[PersistentEntity]); 4] = [
            ("vol", &self.domains),
            ("surf", &self.faces),
            ("curve", &self.edges),
            ("pt", &self.vertices),
        ];
        for (prefix, entities) in groups {
            for e in entities {
                for (native_tag, clean_name) in self.entity_native_groups(e) {
                    let ns_id = native_tag.map_or_else(
                        || format!("ns_native_{prefix}_id_{}", e.id),
                        |t| format!("ns_native_{prefix}_{t}"),
                    );
                    if let Some(&idx) = id_to_idx.get(&ns_id) {
                        let existing = &mut out[idx];
                        if !existing.resolved_ids.contains(&e.id) {
                            existing.resolved_ids.push(e.id);
                            existing.resolved_ids.sort_unstable();
                        }
                        continue;
                    }
                    let fallback_name = match (native_tag, prefix) {
                        (Some(t), "vol") => format!("物理域 {t}"),
                        (Some(t), "surf") => format!("物理面 {t}"),
                        (Some(t), "curve") => format!("物理边 {t}"),
                        (Some(t), _) => format!("物理点 {t}"),
                        (None, _) => e.name.clone(),
                    };
                    let group_name = clean_name.map_or_else(
                        || {
                            if native_tag == e.signature.native_tag {
                                e.name.clone()
                            } else {
                                fallback_name
                            }
                        },
                        str::to_owned,
                    );
                    let rule_name = clean_name.map(str::to_owned).unwrap_or_default();
                    let idx = out.len();
                    id_to_idx.insert(ns_id.clone(), idx);
                    out.push(crate::model::NamedSelection {
                        id: ns_id,
                        name: group_name,
                        dim: e.dim,
                        rule: crate::model::SelectionRule::NativeGroup {
                            tag: native_tag,
                            name: rule_name,
                        },
                        resolved_ids: vec![e.id],
                        status: RebindStatus::Resolved,
                        status_message: None,
                    });
                }
            }
        }
        out
    }

    /// Export any native 1D curve groups currently preserved in this table (used by AMR).
    pub(crate) fn native_curve_groups(&self) -> Vec<NativeCurveGroup> {
        let mut out = Vec::new();
        for e in &self.edges {
            let Some(tag) = e.signature.native_tag else {
                continue;
            };
            let segments: Vec<[u32; 2]> = e
                .members
                .iter()
                .filter_map(|&si| self.edge_segments.get(si as usize).map(|seg| seg.nodes))
                .collect();
            if !segments.is_empty() {
                let extra_groups = self
                    .extra_native_groups
                    .get(&(EntityDim::Edge, e.id))
                    .cloned()
                    .unwrap_or_default();
                out.push(NativeCurveGroup {
                    tag,
                    name: e.signature.native_name.clone(),
                    segments,
                    extra_groups,
                });
            }
        }
        out
    }

    pub fn entities_of_dim(&self, dim: EntityDim) -> &[PersistentEntity] {
        match dim {
            EntityDim::Domain => &self.domains,
            EntityDim::Face => &self.faces,
            EntityDim::Edge => &self.edges,
            EntityDim::Vertex => &self.vertices,
        }
    }

    pub fn entity(&self, dim: EntityDim, id: u32) -> Option<&PersistentEntity> {
        self.entities_of_dim(dim).iter().find(|e| e.id == id)
    }

    /// Approximate bounding-box diagonal of the extracted topology.
    pub fn bbox_diagonal(&self, fallback: Bounds) -> f64 {
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        for e in self
            .domains
            .iter()
            .chain(self.faces.iter())
            .chain(self.edges.iter())
            .chain(self.vertices.iter())
        {
            min = min.min(vec3(e.signature.bbox_min));
            max = max.max(vec3(e.signature.bbox_max));
        }
        if min.x.is_finite() && max.x.is_finite() {
            (max - min).length().max(1e-9)
        } else {
            fallback.extents().length().max(1e-9)
        }
    }

    /// Rebind a single `EntityRef` deterministically against this topology table.
    pub fn rebind_entity_ref(
        &self,
        eref: &EntityRef,
        bbox_diag: f64,
        config: &RebindConfig,
    ) -> EntityRebindOutcome {
        if eref.signature.invalid_geometry {
            return EntityRebindOutcome {
                status: RebindStatus::Unresolved,
                matched_id: None,
                confidence: 0.0,
                method: RebindMethod::None,
                reason: Some("几何签名包含非有限或无效数据，拒绝重绑定".into()),
            };
        }
        let candidates = self.entities_of_dim(eref.signature.dim);
        if candidates.is_empty() {
            return EntityRebindOutcome {
                status: RebindStatus::Unresolved,
                matched_id: None,
                confidence: 0.0,
                method: RebindMethod::None,
                reason: Some("当前网格中不存在该维度的拓扑实体".into()),
            };
        }

        // 1. Native CAD tag match first (skipping candidates with invalid geometry, checking extra_native_groups too).
        if let Some(tag) = eref.signature.native_tag {
            let tag_matches: Vec<&PersistentEntity> = candidates
                .iter()
                .filter(|c| {
                    !c.signature.invalid_geometry
                        && self
                            .entity_native_groups(c)
                            .iter()
                            .any(|(t, _)| *t == Some(tag))
                })
                .collect();
            if tag_matches.len() == 1 {
                return EntityRebindOutcome {
                    status: RebindStatus::Resolved,
                    matched_id: Some(tag_matches[0].id),
                    confidence: 1.0,
                    method: RebindMethod::NativeTag,
                    reason: None,
                };
            }
            if tag_matches.len() > 1 {
                return match_by_signature(
                    &eref.signature,
                    &tag_matches,
                    bbox_diag,
                    config,
                    RebindMethod::NativeTag,
                );
            }
        }

        // 2. Native CAD name match second (skipping candidates with invalid geometry, checking extra_native_groups too).
        if let Some(name) = eref.signature.native_name.as_deref().filter(|s| !s.is_empty()) {
            let name_matches: Vec<&PersistentEntity> = candidates
                .iter()
                .filter(|c| {
                    !c.signature.invalid_geometry
                        && self
                            .entity_native_groups(c)
                            .iter()
                            .any(|(_, n)| *n == Some(name))
                })
                .collect();
            if name_matches.len() == 1 {
                return EntityRebindOutcome {
                    status: RebindStatus::Resolved,
                    matched_id: Some(name_matches[0].id),
                    confidence: 0.98,
                    method: RebindMethod::NativeName,
                    reason: None,
                };
            }
            if name_matches.len() > 1 {
                return match_by_signature(
                    &eref.signature,
                    &name_matches,
                    bbox_diag,
                    config,
                    RebindMethod::NativeName,
                );
            }
        }

        // 3. Weighted geometric signature proximity fallback.
        let all_refs: Vec<&PersistentEntity> = candidates.iter().collect();
        match_by_signature(&eref.signature, &all_refs, bbox_diag, config, RebindMethod::Signature)
    }
}

fn match_by_signature(
    target: &GeometricSignature,
    candidates: &[&PersistentEntity],
    bbox_diag: f64,
    config: &RebindConfig,
    method: RebindMethod,
) -> EntityRebindOutcome {
    if target.invalid_geometry {
        return EntityRebindOutcome {
            status: RebindStatus::Unresolved,
            matched_id: None,
            confidence: 0.0,
            method: RebindMethod::None,
            reason: Some("几何签名包含非有限或无效数据，拒绝回退匹配".into()),
        };
    }
    if candidates.is_empty() {
        return EntityRebindOutcome {
            status: RebindStatus::Unresolved,
            matched_id: None,
            confidence: 0.0,
            method: RebindMethod::None,
            reason: Some("无候选拓扑实体".into()),
        };
    }
    if !config.min_confidence.is_finite()
        || !config.ambiguity_margin.is_finite()
        || !config.min_pos_score.is_finite()
    {
        return EntityRebindOutcome {
            status: RebindStatus::Unresolved,
            matched_id: None,
            confidence: 0.0,
            method: RebindMethod::None,
            reason: Some("重绑定阈值配置包含非有限数值".into()),
        };
    }
    let target_diag = (vec3(target.bbox_max) - vec3(target.bbox_min)).length();
    let base_scale = if bbox_diag.is_finite() { bbox_diag } else { 0.0 };
    let t_scale = if target_diag.is_finite() { target_diag } else { 0.0 };
    let scale = base_scale.max(t_scale).max(1e-9);

    let mut scored: Vec<(f64, f64, u32)> = candidates
        .iter()
        .map(|c| {
            let s = signature_similarity(target, &c.signature, scale);
            let p = position_score(target, &c.signature, scale);
            (
                if s.is_finite() { s.clamp(0.0, 1.0) } else { 0.0 },
                if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.0 },
                c.id,
            )
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));

    let eligible: Vec<(f64, f64, u32)> = scored
        .iter()
        .copied()
        .filter(|&(_, pos, _)| pos.is_finite() && pos >= config.min_pos_score)
        .collect();
    if eligible.is_empty() {
        let (top_score, top_pos, _) = scored[0];
        let safe_pos = if top_pos.is_finite() { top_pos } else { 0.0 };
        let safe_conf = if top_score.is_finite() { top_score } else { 0.0 };
        return EntityRebindOutcome {
            status: RebindStatus::Unresolved,
            matched_id: None,
            confidence: safe_conf,
            method: RebindMethod::None,
            reason: Some(format!(
                "位置相似度 {:.2} 低于阈值 {:.2}（实体位置偏移过大）",
                safe_pos, config.min_pos_score
            )),
        };
    }

    let (best_score, _best_pos, best_id) = eligible[0];
    if !best_score.is_finite() || best_score < config.min_confidence {
        let safe_conf = if best_score.is_finite() { best_score } else { 0.0 };
        return EntityRebindOutcome {
            status: RebindStatus::Unresolved,
            matched_id: None,
            confidence: safe_conf,
            method: RebindMethod::None,
            reason: Some(format!(
                "最佳匹配置信度 {:.2} 低于阈值 {:.2}",
                safe_conf, config.min_confidence
            )),
        };
    }

    if eligible.len() > 1 {
        let second_score = eligible[1].0;
        let gap = best_score - second_score;
        if !second_score.is_finite() || !gap.is_finite() || gap < config.ambiguity_margin {
            return EntityRebindOutcome {
                status: RebindStatus::Unresolved,
                matched_id: None,
                confidence: best_score,
                method: RebindMethod::None,
                reason: Some(format!(
                    "存在歧义平局：实体 #{} ({:.2}) 与实体 #{} ({:.2})",
                    best_id, best_score, eligible[1].2, second_score
                )),
            };
        }
    }

    EntityRebindOutcome {
        status: RebindStatus::Resolved,
        matched_id: Some(best_id),
        confidence: best_score,
        method,
        reason: None,
    }
}

fn position_score(a: &GeometricSignature, b: &GeometricSignature, scale: f64) -> f64 {
    if !scale.is_finite() || !is_finite_arr3(a.centroid) || !is_finite_arr3(b.centroid) {
        return 0.0;
    }
    let s = scale.max(1e-9);
    let dist = (vec3(a.centroid) - vec3(b.centroid)).length();
    if !dist.is_finite() {
        return 0.0;
    }
    let sigma = (0.25 * s).max(1e-9);
    (-(dist / sigma).powi(2)).exp()
}

fn is_finite_arr3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

/// Compute weighted similarity score in `[0.0, 1.0]` between two signatures of the same dimension.
pub fn signature_similarity(
    a: &GeometricSignature,
    b: &GeometricSignature,
    scale: f64,
) -> f64 {
    if !scale.is_finite()
        || !a.measure.is_finite()
        || !b.measure.is_finite()
        || !is_finite_arr3(a.centroid)
        || !is_finite_arr3(b.centroid)
    {
        return 0.0;
    }
    if a.direction.is_some_and(|d| !is_finite_arr3(d))
        || b.direction.is_some_and(|d| !is_finite_arr3(d))
    {
        return 0.0;
    }

    let s = scale.max(1e-9);
    let dist = (vec3(a.centroid) - vec3(b.centroid)).length();
    if !dist.is_finite() {
        return 0.0;
    }
    let sigma = (0.25 * s).max(1e-9);
    let s_pos = (-(dist / sigma).powi(2)).exp();

    let s_meas = match (a.measure.max(0.0), b.measure.max(0.0)) {
        (ma, mb) if ma <= 1e-18 && mb <= 1e-18 => 1.0,
        (ma, mb) if ma <= 1e-18 || mb <= 1e-18 => 0.0,
        (ma, mb) => (ma.min(mb) / ma.max(mb)).clamp(0.0, 1.0),
    };

    let score = match a.dim {
        EntityDim::Face => {
            let s_dir = match (a.direction, b.direction) {
                (Some(na), Some(nb)) => vec3(na).dot(vec3(nb)).clamp(0.0, 1.0),
                _ => 0.5,
            };
            0.45 * s_pos + 0.20 * s_meas + 0.35 * s_dir
        }
        EntityDim::Edge => {
            let s_dir = match (a.direction, b.direction) {
                (Some(ta), Some(tb)) => vec3(ta).dot(vec3(tb)).abs().clamp(0.0, 1.0),
                _ => 0.5,
            };
            0.50 * s_pos + 0.25 * s_meas + 0.25 * s_dir
        }
        EntityDim::Domain => 0.60 * s_pos + 0.40 * s_meas,
        EntityDim::Vertex => s_pos,
    };
    if score.is_finite() {
        score.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn extract_domains(
    nodes: &[[f64; 3]],
    tets: &[[u32; 4]],
    tet_domain: &[u32],
    domains: &[DomainInfo],
) -> Vec<PersistentEntity> {
    let mut vol_acc: HashMap<u32, f64> = HashMap::new();
    let mut cent_acc: HashMap<u32, DVec3> = HashMap::new();
    let mut bmin_acc: HashMap<u32, DVec3> = HashMap::new();
    let mut bmax_acc: HashMap<u32, DVec3> = HashMap::new();

    for (ti, &tet) in tets.iter().enumerate() {
        let Some(vol6) = signed_tet_vol6(nodes, tet) else {
            continue;
        };
        let dom = tet_domain.get(ti).copied().unwrap_or(0);
        let vol = vol6.abs() / 6.0;
        let mut c = DVec3::ZERO;
        let bmin = bmin_acc.entry(dom).or_insert(DVec3::splat(f64::INFINITY));
        let bmax = bmax_acc.entry(dom).or_insert(DVec3::splat(f64::NEG_INFINITY));
        for &ni in &tet {
            let Some(&raw_p) = nodes.get(ni as usize) else {
                continue;
            };
            if !is_finite_arr3(raw_p) {
                continue;
            }
            let p = vec3(raw_p);
            c += p;
            *bmin = bmin.min(p);
            *bmax = bmax.max(p);
        }
        c *= 0.25;
        *vol_acc.entry(dom).or_insert(0.0) += vol;
        *cent_acc.entry(dom).or_insert(DVec3::ZERO) += c * vol;
    }

    let mut dom_indices: BTreeSet<u32> = BTreeSet::new();
    for d in domains {
        dom_indices.insert(d.index as u32);
    }
    for &dom in vol_acc.keys() {
        dom_indices.insert(dom);
    }

    let info_map: HashMap<u32, &DomainInfo> =
        domains.iter().map(|d| (d.index as u32, d)).collect();

    let mut out = Vec::with_capacity(dom_indices.len());
    for dom in dom_indices {
        let info = info_map.get(&dom).copied();
        let vol = vol_acc.get(&dom).copied().unwrap_or(0.0);
        let (bmin, bmax) = match (bmin_acc.get(&dom), bmax_acc.get(&dom)) {
            (Some(&lo), Some(&hi)) if lo.x.is_finite() && hi.x.is_finite() => (lo, hi),
            _ => info.map_or((DVec3::ZERO, DVec3::ZERO), |d| (d.bbox.min, d.bbox.max)),
        };
        let centroid = if vol > 1e-18 {
            cent_acc.get(&dom).copied().unwrap_or(DVec3::ZERO) / vol
        } else {
            (bmin + bmax) * 0.5
        };
        let name = info
            .map(|d| d.name.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("域 {}", dom + 1));
        let native_tag = info.and_then(|d| d.native_tag);
        let native_name = info
            .and_then(|d| d.native_name.clone())
            .filter(|s| !s.is_empty());

        out.push(PersistentEntity {
            id: dom + 1,
            dim: EntityDim::Domain,
            name,
            signature: GeometricSignature {
                dim: EntityDim::Domain,
                measure: vol,
                centroid: arr3(centroid),
                direction: None,
                bbox_min: arr3(bmin),
                bbox_max: arr3(bmax),
                native_tag,
                native_name,
                invalid_geometry: false,
            },
            members: vec![dom],
        });
    }
    out
}

fn extract_faces(
    nodes: &[[f64; 3]],
    boundary_faces: &[BoundaryFace],
    boundaries: &[BoundaryInfo],
) -> Vec<PersistentEntity> {
    let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (fi, bf) in boundary_faces.iter().enumerate() {
        groups.entry(bf.boundary_id).or_default().push(fi as u32);
    }

    let info_map: HashMap<u32, &BoundaryInfo> =
        boundaries.iter().map(|b| (b.id, b)).collect();

    let mut out = Vec::with_capacity(groups.len());
    for (bid, members) in groups {
        let mut area_sum = 0.0;
        let mut cent_sum = DVec3::ZERO;
        let mut norm_sum = DVec3::ZERO;
        let mut bmin = DVec3::splat(f64::INFINITY);
        let mut bmax = DVec3::splat(f64::NEG_INFINITY);

        for &fi in &members {
            let Some(bf) = boundary_faces.get(fi as usize) else {
                continue;
            };
            let tri = bf.tri;
            let Some((area, centroid, normal)) = face_geometry(nodes, tri) else {
                continue;
            };
            area_sum += area;
            cent_sum += centroid * area;
            norm_sum += normal * area;
            for &ni in &tri {
                let Some(&raw_p) = nodes.get(ni as usize) else {
                    continue;
                };
                if !is_finite_arr3(raw_p) {
                    continue;
                }
                let p = vec3(raw_p);
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
        }

        let centroid = if area_sum > 1e-18 {
            cent_sum / area_sum
        } else if bmin.x.is_finite() {
            (bmin + bmax) * 0.5
        } else {
            DVec3::ZERO
        };

        let info = info_map.get(&bid).copied();
        let name = info
            .map(|b| b.name.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("面 {bid}"));
        let native_tag = info.and_then(|b| b.native_tag);
        let native_name = info
            .and_then(|b| b.native_name.clone())
            .filter(|s| !s.is_empty());

        out.push(PersistentEntity {
            id: bid,
            dim: EntityDim::Face,
            name,
            signature: GeometricSignature {
                dim: EntityDim::Face,
                measure: area_sum,
                centroid: arr3(centroid),
                direction: unit_or_none(norm_sum),
                bbox_min: arr3(if bmin.x.is_finite() { bmin } else { DVec3::ZERO }),
                bbox_max: arr3(if bmax.x.is_finite() { bmax } else { DVec3::ZERO }),
                native_tag,
                native_name,
                invalid_geometry: false,
            },
            members,
        });
    }
    out
}

fn collect_feature_segments(
    nodes: &[[f64; 3]],
    boundary_faces: &[BoundaryFace],
    cos_thresh: f64,
) -> Vec<(EdgeKey, SeamLabel)> {
    let face_normals: Vec<Option<DVec3>> = boundary_faces
        .iter()
        .map(|bf| face_geometry(nodes, bf.tri).map(|g| g.2))
        .collect();

    let mut edge_to_faces: BTreeMap<EdgeKey, Vec<usize>> = BTreeMap::new();
    for (fi, bf) in boundary_faces.iter().enumerate() {
        let [a, b, c] = bf.tri;
        let valid = |idx: u32| nodes.get(idx as usize).is_some_and(|&p| is_finite_arr3(p));
        if !valid(a) || !valid(b) || !valid(c) {
            continue;
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            edge_to_faces.entry(EdgeKey::new(u, v)).or_default().push(fi);
        }
    }

    let mut feat_segs: Vec<(EdgeKey, SeamLabel)> = Vec::new();
    for (key, faces) in &edge_to_faces {
        if faces.is_empty() {
            continue;
        }
        let mut sides: Vec<(u32, u32)> = faces
            .iter()
            .filter_map(|&fi| boundary_faces.get(fi).map(|bf| (bf.domain, bf.boundary_id)))
            .collect();
        sides.sort();
        sides.dedup();

        let is_non_manifold = faces.len() != 2;
        let is_seam = sides.len() > 1;
        let is_sharp = if faces.len() == 2 {
            match (
                face_normals.get(faces[0]).and_then(|n| *n),
                face_normals.get(faces[1]).and_then(|n| *n),
            ) {
                (Some(n0), Some(n1)) => n0.dot(n1).clamp(-1.0, 1.0) < cos_thresh,
                _ => false,
            }
        } else {
            false
        };

        if is_non_manifold || is_seam || is_sharp {
            feat_segs.push((*key, SeamLabel { sides }));
        }
    }
    feat_segs
}

fn find_vertex_nodes(
    nodes: &[[f64; 3]],
    feat_segs: &[(EdgeKey, SeamLabel)],
    node_adj: &BTreeMap<u32, Vec<usize>>,
    cos_thresh: f64,
) -> BTreeSet<u32> {
    let mut vertex_nodes: BTreeSet<u32> = BTreeSet::new();
    for (&ni, segs) in node_adj {
        if segs.len() != 2 {
            vertex_nodes.insert(ni);
            continue;
        }
        let (Some(seg0), Some(seg1)) = (feat_segs.get(segs[0]), feat_segs.get(segs[1])) else {
            vertex_nodes.insert(ni);
            continue;
        };
        let other0 = if seg0.0.a == ni { seg0.0.b } else { seg0.0.a };
        let other1 = if seg1.0.a == ni { seg1.0.b } else { seg1.0.a };
        let (Some(&p_raw), Some(&o0_raw), Some(&o1_raw)) = (
            nodes.get(ni as usize),
            nodes.get(other0 as usize),
            nodes.get(other1 as usize),
        ) else {
            continue;
        };
        if !is_finite_arr3(p_raw) || !is_finite_arr3(o0_raw) || !is_finite_arr3(o1_raw) {
            continue;
        }
        let p = vec3(p_raw);
        let d0 = vec3(o0_raw) - p;
        let d1 = p - vec3(o1_raw);
        if let (Some(u0), Some(u1)) = (unit_or_none(d0), unit_or_none(d1)) {
            if vec3(u0).dot(vec3(u1)).clamp(-1.0, 1.0) < cos_thresh {
                vertex_nodes.insert(ni);
            }
        }
    }
    vertex_nodes
}

fn walk_edge_direction(
    start_node: u32,
    forward: bool,
    label: &SeamLabel,
    feat_segs: &[(EdgeKey, SeamLabel)],
    node_adj: &BTreeMap<u32, Vec<usize>>,
    vertex_nodes: &BTreeSet<u32>,
    visited: &mut [bool],
) -> Vec<[u32; 2]> {
    let mut out = Vec::new();
    let mut cur = start_node;
    while !vertex_nodes.contains(&cur) {
        let next_si = node_adj.get(&cur).and_then(|adj| {
            adj.iter()
                .copied()
                .find(|&si| !visited[si] && feat_segs[si].1 == *label)
        });
        let Some(si) = next_si else { break };
        visited[si] = true;
        let k = feat_segs[si].0;
        let nxt = if k.a == cur { k.b } else { k.a };
        out.push(if forward { [cur, nxt] } else { [nxt, cur] });
        cur = nxt;
    }
    out
}

fn build_edge_entity(
    nodes: &[[f64; 3]],
    edge_id: u32,
    chain: Vec<[u32; 2]>,
    edge_segments: &mut Vec<TopologyEdgeSegment>,
) -> Option<PersistentEntity> {
    let start_raw = *chain.first().and_then(|s| nodes.get(s[0] as usize))?;
    let end_raw = *chain.last().and_then(|s| nodes.get(s[1] as usize))?;
    if !is_finite_arr3(start_raw) || !is_finite_arr3(end_raw) {
        return None;
    }
    let chain_start = vec3(start_raw);
    let chain_end = vec3(end_raw);

    let mut len_sum = 0.0;
    let mut cent_sum = DVec3::ZERO;
    let mut dir_sum = DVec3::ZERO;
    let mut bmin = DVec3::splat(f64::INFINITY);
    let mut bmax = DVec3::splat(f64::NEG_INFINITY);
    let mut members = Vec::with_capacity(chain.len());

    for seg in chain {
        let (Some(&pa_raw), Some(&pb_raw)) = (nodes.get(seg[0] as usize), nodes.get(seg[1] as usize))
        else {
            continue;
        };
        if !is_finite_arr3(pa_raw) || !is_finite_arr3(pb_raw) {
            continue;
        }
        let pa = vec3(pa_raw);
        let pb = vec3(pb_raw);
        let d = pb - pa;
        let l = d.length();
        len_sum += l;
        cent_sum += (pa + pb) * 0.5 * l;
        dir_sum += d;
        bmin = bmin.min(pa).min(pb);
        bmax = bmax.max(pa).max(pb);
        members.push(edge_segments.len() as u32);
        edge_segments.push(TopologyEdgeSegment { nodes: seg, edge_id });
    }

    let centroid = if len_sum > 1e-18 {
        cent_sum / len_sum
    } else {
        (chain_start + chain_end) * 0.5
    };
    let direction = unit_or_none(chain_end - chain_start).or_else(|| unit_or_none(dir_sum));

    Some(PersistentEntity {
        id: edge_id,
        dim: EntityDim::Edge,
        name: format!("边 {edge_id}"),
        signature: GeometricSignature {
            dim: EntityDim::Edge,
            measure: len_sum,
            centroid: arr3(centroid),
            direction,
            bbox_min: arr3(if bmin.x.is_finite() { bmin } else { DVec3::ZERO }),
            bbox_max: arr3(if bmax.x.is_finite() { bmax } else { DVec3::ZERO }),
            native_tag: None,
            native_name: None,
            invalid_geometry: false,
        },
        members,
    })
}

fn extract_edges_and_vertices(
    nodes: &[[f64; 3]],
    boundary_faces: &[BoundaryFace],
    feature_angle_rad: f64,
) -> (Vec<PersistentEntity>, Vec<TopologyEdgeSegment>, Vec<PersistentEntity>) {
    let cos_thresh = feature_angle_rad.cos();
    let feat_segs = collect_feature_segments(nodes, boundary_faces, cos_thresh);

    let mut node_adj: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (si, (key, _)) in feat_segs.iter().enumerate() {
        node_adj.entry(key.a).or_default().push(si);
        node_adj.entry(key.b).or_default().push(si);
    }

    let vertex_nodes = find_vertex_nodes(nodes, &feat_segs, &node_adj, cos_thresh);

    let mut visited = vec![false; feat_segs.len()];
    let mut edge_entities = Vec::new();
    let mut edge_segments = Vec::new();

    for start_si in 0..feat_segs.len() {
        if visited[start_si] {
            continue;
        }
        visited[start_si] = true;
        let (start_key, ref label) = feat_segs[start_si];
        let edge_id = (edge_entities.len() as u32) + 1;

        let forward = walk_edge_direction(
            start_key.b,
            true,
            label,
            &feat_segs,
            &node_adj,
            &vertex_nodes,
            &mut visited,
        );
        let backward = walk_edge_direction(
            start_key.a,
            false,
            label,
            &feat_segs,
            &node_adj,
            &vertex_nodes,
            &mut visited,
        );

        let mut chain: Vec<[u32; 2]> = Vec::with_capacity(backward.len() + 1 + forward.len());
        chain.extend(backward.into_iter().rev());
        chain.push([start_key.a, start_key.b]);
        chain.extend(forward);

        if let Some(entity) = build_edge_entity(nodes, edge_id, chain, &mut edge_segments) {
            edge_entities.push(entity);
        }
    }

    let mut vertex_entities = Vec::with_capacity(vertex_nodes.len());
    for ni in vertex_nodes {
        let Some(&p) = nodes.get(ni as usize) else {
            continue;
        };
        if !is_finite_arr3(p) {
            continue;
        }
        let vid = (vertex_entities.len() as u32) + 1;
        vertex_entities.push(PersistentEntity {
            id: vid,
            dim: EntityDim::Vertex,
            name: format!("点 {vid}"),
            signature: GeometricSignature {
                dim: EntityDim::Vertex,
                measure: 0.0,
                centroid: p,
                direction: None,
                bbox_min: p,
                bbox_max: p,
                native_tag: None,
                native_name: None,
                invalid_geometry: false,
            },
            members: vec![ni],
        });
    }

    (edge_entities, edge_segments, vertex_entities)
}

fn extract_native_edges_and_vertices(
    nodes: &[[f64; 3]],
    boundary_faces: &[BoundaryFace],
    native_curves: &[NativeCurveGroup],
    feature_angle_rad: f64,
) -> (
    Vec<PersistentEntity>,
    Vec<TopologyEdgeSegment>,
    Vec<PersistentEntity>,
    BTreeMap<(EntityDim, u32), Vec<(i64, Option<String>)>>,
) {
    let cos_thresh = feature_angle_rad.cos();
    let mut edge_entities = Vec::with_capacity(native_curves.len());
    let mut extra_native_groups: BTreeMap<(EntityDim, u32), Vec<(i64, Option<String>)>> =
        BTreeMap::new();
    let mut edge_segments = Vec::new();
    let mut all_segs: Vec<(EdgeKey, SeamLabel)> = Vec::new();
    let mut node_adj: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut covered_keys: BTreeSet<EdgeKey> = BTreeSet::new();

    for group in native_curves {
        let edge_id = (edge_entities.len() as u32) + 1;
        let mut valid_segs = Vec::with_capacity(group.segments.len());
        let mut len_sum = 0.0;
        let mut cent_sum = DVec3::ZERO;
        let mut dir_sum = DVec3::ZERO;
        let mut bmin = DVec3::splat(f64::INFINITY);
        let mut bmax = DVec3::splat(f64::NEG_INFINITY);
        let mut members = Vec::with_capacity(group.segments.len());

        for &seg in &group.segments {
            let (Some(&pa_raw), Some(&pb_raw)) =
                (nodes.get(seg[0] as usize), nodes.get(seg[1] as usize))
            else {
                continue;
            };
            if !is_finite_arr3(pa_raw) || !is_finite_arr3(pb_raw) {
                continue;
            }
            let pa = vec3(pa_raw);
            let pb = vec3(pb_raw);
            let d = pb - pa;
            let l = d.length();
            if !l.is_finite() {
                continue;
            }
            len_sum += l;
            cent_sum += (pa + pb) * 0.5 * l;
            dir_sum += d;
            bmin = bmin.min(pa).min(pb);
            bmax = bmax.max(pa).max(pb);
            members.push(edge_segments.len() as u32);
            edge_segments.push(TopologyEdgeSegment { nodes: seg, edge_id });
            valid_segs.push(seg);

            let key = EdgeKey::new(seg[0], seg[1]);
            if covered_keys.insert(key) {
                let si = all_segs.len();
                all_segs.push((key, SeamLabel { sides: vec![(0, edge_id)] }));
                node_adj.entry(key.a).or_default().push(si);
                node_adj.entry(key.b).or_default().push(si);
            }
        }

        if members.is_empty() {
            continue;
        }
        let centroid = if len_sum > 1e-18 {
            cent_sum / len_sum
        } else if bmin.x.is_finite() {
            (bmin + bmax) * 0.5
        } else {
            DVec3::ZERO
        };
        let direction = valid_segs
            .first()
            .zip(valid_segs.last())
            .and_then(|(s, e)| {
                let p0 = vec3(*nodes.get(s[0] as usize)?);
                let p1 = vec3(*nodes.get(e[1] as usize)?);
                unit_or_none(p1 - p0)
            })
            .or_else(|| unit_or_none(dir_sum));
        let clean_name = group
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let display_name = clean_name
            .clone()
            .unwrap_or_else(|| format!("物理边 {}", group.tag));

        edge_entities.push(PersistentEntity {
            id: edge_id,
            dim: EntityDim::Edge,
            name: display_name,
            signature: GeometricSignature {
                dim: EntityDim::Edge,
                measure: len_sum,
                centroid: arr3(centroid),
                direction,
                bbox_min: arr3(if bmin.x.is_finite() { bmin } else { DVec3::ZERO }),
                bbox_max: arr3(if bmax.x.is_finite() { bmax } else { DVec3::ZERO }),
                native_tag: Some(group.tag),
                native_name: clean_name,
                invalid_geometry: false,
            },
            members,
        });
        if !group.extra_groups.is_empty() {
            extra_native_groups.insert((EntityDim::Edge, edge_id), group.extra_groups.clone());
        }
    }

    // Layer uncovered feature edges from boundary faces so partial native 1D curves
    // never wipe out the remaining feature creases and vertices of the model.
    let fallback_segs: Vec<(EdgeKey, SeamLabel)> =
        collect_feature_segments(nodes, boundary_faces, cos_thresh)
            .into_iter()
            .filter(|(k, _)| !covered_keys.contains(k))
            .collect();
    if !fallback_segs.is_empty() {
        let mut fb_adj: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (si, (key, label)) in fallback_segs.iter().enumerate() {
            fb_adj.entry(key.a).or_default().push(si);
            fb_adj.entry(key.b).or_default().push(si);
            let combined_si = all_segs.len();
            all_segs.push((*key, label.clone()));
            node_adj.entry(key.a).or_default().push(combined_si);
            node_adj.entry(key.b).or_default().push(combined_si);
        }
        let vertex_nodes_all = find_vertex_nodes(nodes, &all_segs, &node_adj, cos_thresh);
        let mut visited = vec![false; fallback_segs.len()];
        for start_si in 0..fallback_segs.len() {
            if visited[start_si] {
                continue;
            }
            visited[start_si] = true;
            let (start_key, ref label) = fallback_segs[start_si];
            let edge_id = (edge_entities.len() as u32) + 1;
            let forward = walk_edge_direction(
                start_key.b,
                true,
                label,
                &fallback_segs,
                &fb_adj,
                &vertex_nodes_all,
                &mut visited,
            );
            let backward = walk_edge_direction(
                start_key.a,
                false,
                label,
                &fallback_segs,
                &fb_adj,
                &vertex_nodes_all,
                &mut visited,
            );
            let mut chain: Vec<[u32; 2]> = Vec::with_capacity(backward.len() + 1 + forward.len());
            chain.extend(backward.into_iter().rev());
            chain.push([start_key.a, start_key.b]);
            chain.extend(forward);
            if let Some(entity) = build_edge_entity(nodes, edge_id, chain, &mut edge_segments) {
                edge_entities.push(entity);
            }
        }
    }

    let vertex_nodes = find_vertex_nodes(nodes, &all_segs, &node_adj, cos_thresh);
    let mut vertex_entities = Vec::with_capacity(vertex_nodes.len());
    for ni in vertex_nodes {
        let Some(&p) = nodes.get(ni as usize) else {
            continue;
        };
        if !is_finite_arr3(p) {
            continue;
        }
        let vid = (vertex_entities.len() as u32) + 1;
        vertex_entities.push(PersistentEntity {
            id: vid,
            dim: EntityDim::Vertex,
            name: format!("点 {vid}"),
            signature: GeometricSignature {
                dim: EntityDim::Vertex,
                measure: 0.0,
                centroid: p,
                direction: None,
                bbox_min: p,
                bbox_max: p,
                native_tag: None,
                native_name: None,
                invalid_geometry: false,
            },
            members: vec![ni],
        });
    }

    (edge_entities, edge_segments, vertex_entities, extra_native_groups)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::generate_mesh;
    use crate::model::{
        evaluate_project_parameters, BoxSelectionDef, GeometryFeature, HeatBcKind, MeshPreset,
        NamedSelection, Project, SelectionRule, PROJECT_FORMAT, PROJECT_SCHEMA_VERSION,
    };

    fn single_box_project(l: &str, w: &str, h: &str, preset: MeshPreset) -> Project {
        let mut p = Project::blank();
        p.parameters.iter_mut().for_each(|par| match par.name.as_str() {
            "L" => par.expression = l.into(),
            "W" => par.expression = w.into(),
            "H" => par.expression = h.into(),
            _ => {}
        });
        p.mesh.preset = preset;
        p
    }

    #[test]
    fn extracts_four_level_topology_and_signatures_for_box() {
        let p = single_box_project("0.2", "0.1", "0.05", MeshPreset::Coarser);
        let (params, _) = evaluate_project_parameters(&p);
        let mesh = generate_mesh(&p, &params).expect("box mesh should generate");
        let topo = &mesh.topology;

        assert_eq!(topo.domains.len(), 1, "expected 1 domain");
        assert_eq!(topo.faces.len(), 6, "expected 6 faces on a box");
        assert_eq!(topo.edges.len(), 12, "expected 12 sharp edges on a box");
        assert_eq!(topo.vertices.len(), 8, "expected 8 corner vertices on a box");

        let dom = &topo.domains[0];
        let expected_vol = 0.2 * 0.1 * 0.05;
        assert!(
            (dom.signature.measure - expected_vol).abs() < expected_vol * 1e-3,
            "domain volume {} != {expected_vol}",
            dom.signature.measure
        );

        let total_area: f64 = topo.faces.iter().map(|f| f.signature.measure).sum();
        let expected_area = 2.0 * (0.2 * 0.1 + 0.2 * 0.05 + 0.1 * 0.05);
        assert!(
            (total_area - expected_area).abs() < expected_area * 1e-3,
            "total face area {total_area} != {expected_area}"
        );
        for f in &topo.faces {
            let n = f.signature.direction.expect("face must have unit normal");
            let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((nl - 1.0).abs() < 1e-6, "face normal must be unit length");
        }

        let total_edge_len: f64 = topo.edges.iter().map(|e| e.signature.measure).sum();
        let expected_len = 4.0 * (0.2 + 0.1 + 0.05);
        assert!(
            (total_edge_len - expected_len).abs() < expected_len * 1e-3,
            "total edge length {total_edge_len} != {expected_len}"
        );

        // Determinism: re-extracting gives identical entities.
        let topo2 = TopologyTable::extract(
            &mesh.nodes,
            &mesh.tets,
            &mesh.tet_domain,
            &mesh.boundary_faces,
            &mesh.boundaries,
            &mesh.domains,
            topo.feature_angle_deg,
        );
        assert_eq!(topo.domains, topo2.domains);
        assert_eq!(topo.faces, topo2.faces);
        assert_eq!(topo.edges, topo2.edges);
        assert_eq!(topo.vertices, topo2.vertices);
    }

    #[test]
    fn extracts_seams_for_two_touching_domains() {
        let mut p = single_box_project("0.1", "0.1", "0.1", MeshPreset::Coarser);
        p.geometry = vec![
            GeometryFeature::box_feature("Left", "0.1", "0.1", "0.1", 0),
            {
                let mut b = GeometryFeature::box_feature("Right", "0.1", "0.1", "0.1", 0);
                b.position = ["0.1".into(), "0".into(), "0".into()];
                b
            },
        ];
        let (params, _) = evaluate_project_parameters(&p);
        let mesh = generate_mesh(&p, &params).expect("two-box mesh should generate");
        assert_eq!(mesh.topology.domains.len(), 2, "expected 2 domains");
        assert!(
            mesh.topology.edges.len() >= 12,
            "expected domain seam + crease edges, got {}",
            mesh.topology.edges.len()
        );
        assert!(
            mesh.topology.vertices.len() >= 8,
            "expected junction vertices, got {}",
            mesh.topology.vertices.len()
        );
    }

    #[test]
    fn curved_cylinder_preserves_faces_and_rim_edges_without_facet_explosion() {
        let mut p = Project::blank();
        p.geometry = vec![GeometryFeature {
            name: "Cyl".into(),
            kind: crate::model::GeometryKind::Cylinder {
                radius: "0.05".into(),
                height: "0.1".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        p.mesh.preset = MeshPreset::Coarser;
        let (params, _) = evaluate_project_parameters(&p);
        let mesh = generate_mesh(&p, &params).expect("cylinder mesh should generate");
        let topo = &mesh.topology;

        assert_eq!(topo.domains.len(), 1);
        assert!(topo.faces.len() >= 3, "cylinder needs at least caps + side");
        assert!(!topo.edges.is_empty(), "cylinder rims should be extracted as edges");
        // Smooth curved surface should not turn every triangle edge into a feature edge.
        assert!(
            topo.edge_segments.len() < mesh.edges.len(),
            "feature edge segments ({}) must be strictly fewer than all surface edges ({})",
            topo.edge_segments.len(),
            mesh.edges.len()
        );
    }

    #[test]
    fn rebinds_explicit_selections_across_remesh_and_parameter_tweak() {
        let p_coarse = single_box_project("0.12", "0.08", "0.04", MeshPreset::Coarser);
        let (params_coarse, _) = evaluate_project_parameters(&p_coarse);
        let mesh_coarse = generate_mesh(&p_coarse, &params_coarse).unwrap();

        // Pick the +Z top face from the coarse mesh.
        let top_face = mesh_coarse
            .topology
            .faces
            .iter()
            .max_by(|a, b| a.signature.centroid[2].total_cmp(&b.signature.centroid[2]))
            .expect("top face must exist");

        let mut ns = NamedSelection {
            id: "ns_top".into(),
            name: "TopFace".into(),
            dim: EntityDim::Face,
            rule: SelectionRule::ExplicitEntities {
                entities: vec![EntityRef {
                    entity_id: Some(top_face.id),
                    signature: top_face.signature.clone(),
                }],
            },
            resolved_ids: vec![top_face.id],
            status: RebindStatus::Resolved,
            status_message: None,
        };

        // 1. Remesh to finer density and slightly tweak length L.
        let p_tweaked = single_box_project("0.13", "0.08", "0.04", MeshPreset::Normal);
        let (params_tweaked, _) = evaluate_project_parameters(&p_tweaked);
        let mesh_tweaked = generate_mesh(&p_tweaked, &params_tweaked).unwrap();

        let expected_top = mesh_tweaked
            .topology
            .faces
            .iter()
            .max_by(|a, b| a.signature.centroid[2].total_cmp(&b.signature.centroid[2]))
            .unwrap();

        let diag = mesh_tweaked.topology.bbox_diagonal(mesh_tweaked.bbox);
        ns.resolve(
            &mesh_tweaked.topology,
            &params_tweaked,
            diag,
            &RebindConfig::default(),
        );
        assert_eq!(ns.status, RebindStatus::Resolved);
        assert_eq!(ns.resolved_ids, vec![expected_top.id]);
    }

    #[test]
    fn native_tag_match_takes_priority_over_geometric_drift() {
        let sig_a = GeometricSignature {
            dim: EntityDim::Face,
            measure: 1.0,
            centroid: [0.0, 0.0, 0.0],
            direction: Some([0.0, 0.0, 1.0]),
            bbox_min: [-0.5, -0.5, 0.0],
            bbox_max: [0.5, 0.5, 0.0],
            native_tag: Some(42),
            native_name: Some("Inlet_CAD".into()),
            invalid_geometry: false,
        };
        let topo = TopologyTable {
            feature_angle_deg: 35.0,
            faces: vec![
                PersistentEntity {
                    id: 1,
                    dim: EntityDim::Face,
                    name: "F1".into(),
                    signature: GeometricSignature {
                        centroid: [10.0, 0.0, 0.0],
                        native_tag: Some(42),
                        native_name: Some("Inlet_CAD".into()),
                        ..sig_a.clone()
                    },
                    members: vec![0],
                },
                PersistentEntity {
                    id: 2,
                    dim: EntityDim::Face,
                    name: "F2".into(),
                    signature: GeometricSignature {
                        centroid: [0.0, 0.0, 0.0],
                        native_tag: Some(99),
                        native_name: Some("Other".into()),
                        ..sig_a.clone()
                    },
                    members: vec![1],
                },
            ],
            ..Default::default()
        };

        let eref = EntityRef {
            entity_id: Some(7),
            signature: sig_a,
        };
        let outcome = topo.rebind_entity_ref(&eref, 12.0, &RebindConfig::default());
        assert_eq!(outcome.status, RebindStatus::Resolved);
        assert_eq!(outcome.matched_id, Some(1));
        assert_eq!(outcome.method, RebindMethod::NativeTag);
    }

    #[test]
    fn marks_distant_and_ambiguous_entities_as_unresolved_and_mixed_as_partial() {
        let base_sig = GeometricSignature {
            dim: EntityDim::Face,
            measure: 1.0,
            centroid: [0.0, 0.0, 0.0],
            direction: Some([0.0, 0.0, 1.0]),
            bbox_min: [-0.5, -0.5, 0.0],
            bbox_max: [0.5, 0.5, 0.0],
            native_tag: None,
            native_name: None,
            invalid_geometry: false,
        };
        let topo = TopologyTable {
            feature_angle_deg: 35.0,
            faces: vec![
                PersistentEntity {
                    id: 1,
                    dim: EntityDim::Face,
                    name: "TwinA".into(),
                    signature: GeometricSignature {
                        centroid: [-0.1, 0.0, 0.0],
                        ..base_sig.clone()
                    },
                    members: vec![0],
                },
                PersistentEntity {
                    id: 2,
                    dim: EntityDim::Face,
                    name: "TwinB".into(),
                    signature: GeometricSignature {
                        centroid: [0.1, 0.0, 0.0],
                        ..base_sig.clone()
                    },
                    members: vec![1],
                },
                PersistentEntity {
                    id: 3,
                    dim: EntityDim::Face,
                    name: "UniqueTop".into(),
                    signature: GeometricSignature {
                        centroid: [0.0, 0.0, 5.0],
                        ..base_sig.clone()
                    },
                    members: vec![2],
                },
            ],
            ..Default::default()
        };

        // 1. Equidistant symmetric tie -> Unresolved (never silently picks TwinA or TwinB).
        let tie_ref = EntityRef {
            entity_id: Some(1),
            signature: base_sig.clone(),
        };
        let tie_out = topo.rebind_entity_ref(&tie_ref, 5.0, &RebindConfig::default());
        assert_eq!(tie_out.status, RebindStatus::Unresolved);
        assert_eq!(tie_out.matched_id, None);
        assert!(tie_out.reason.as_deref().unwrap_or("").contains("歧义"));

        // 2. Distant missing entity -> Unresolved.
        let far_ref = EntityRef {
            entity_id: Some(99),
            signature: GeometricSignature {
                centroid: [100.0, 100.0, 100.0],
                ..base_sig.clone()
            },
        };
        let far_out = topo.rebind_entity_ref(&far_ref, 5.0, &RebindConfig::default());
        assert_eq!(far_out.status, RebindStatus::Unresolved);
        assert_eq!(far_out.matched_id, None);

        // 3. One valid + one unresolved -> Partial.
        let valid_ref = EntityRef {
            entity_id: Some(3),
            signature: GeometricSignature {
                centroid: [0.0, 0.0, 5.0],
                ..base_sig
            },
        };
        let mut ns = NamedSelection {
            id: "ns_mix".into(),
            name: "Mixed".into(),
            dim: EntityDim::Face,
            rule: SelectionRule::ExplicitEntities {
                entities: vec![valid_ref, far_ref],
            },
            resolved_ids: Vec::new(),
            status: RebindStatus::Unresolved,
            status_message: None,
        };
        ns.resolve(&topo, &HashMap::new(), 5.0, &RebindConfig::default());
        assert_eq!(ns.status, RebindStatus::Partial);
        assert_eq!(ns.resolved_ids, vec![3]);
        assert!(ns.status_message.is_some());
    }

    #[test]
    fn schema_v2_migrates_legacy_box_selections_and_preserves_boundary_ids() {
        let mut p = Project::demo();
        p.schema_version = 2;
        p.named_selections.clear();
        // Set a legacy box selection matching the actual bottom face (z = 0) of box_feature.
        p.box_selections = vec![BoxSelectionDef {
            name: "sel_bottom_actual".into(),
            min: ["-L/2".into(), "-W/2".into(), "0".into()],
            max: ["L/2".into(), "W/2".into(), "0".into()],
            kind: HeatBcKind::Temperature,
            value: "T_base".into(),
            h: "0".into(),
            t_inf: "0".into(),
        }];
        let legacy_box_count = p.box_selections.len();
        let legacy_bc_count = p.physics.heat.boundaries.len();

        let json_v2 = p.to_json().unwrap();
        let migrated = Project::from_json(&json_v2).expect("v2 project must migrate cleanly");

        assert_eq!(PROJECT_SCHEMA_VERSION, 3);
        assert_eq!(migrated.schema_version, PROJECT_SCHEMA_VERSION);
        assert_eq!(
            migrated.box_selections.len(),
            legacy_box_count,
            "legacy box_selections must be preserved without data loss"
        );
        assert_eq!(
            migrated.physics.heat.boundaries.len(),
            legacy_bc_count,
            "legacy heat boundary IDs must be preserved without data loss"
        );
        assert_eq!(
            migrated.named_selections.len(),
            legacy_box_count,
            "legacy box_selections must migrate into NamedSelections"
        );

        let (params, _) = evaluate_project_parameters(&migrated);
        let mesh = generate_mesh(&migrated, &params).unwrap();
        let mut resolved_proj = migrated;
        resolved_proj.resolve_named_selections(&mesh.topology, mesh.bbox, &params);
        let ns = &resolved_proj.named_selections[0];
        assert_eq!(ns.status, RebindStatus::Resolved);
        assert_eq!(ns.resolved_ids.len(), 1);
        assert!(
            matches!(ns.rule, SelectionRule::BoundingBox { .. }),
            "migrated box selection should keep BoundingBox rule"
        );

        // Verify future schema version rejection contract.
        let future = format!(
            r#"{{
                "format": "{PROJECT_FORMAT}",
                "version": 1,
                "schema_version": 99,
                "name": "FutureV99",
                "materials": []
            }}"#
        );
        let err = Project::from_json(&future).expect_err("future schema must be rejected");
        assert!(err.contains("schema_version"));
    }

    #[test]
    fn extract_handles_out_of_bounds_node_and_face_indices_without_panic() {
        let nodes = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let tets = vec![[0, 1, 99, 100]];
        let tet_domain = vec![0];
        let boundary_faces = vec![
            BoundaryFace {
                tri: [0, 1, 50],
                boundary_id: 1,
                domain: 0,
            },
            BoundaryFace {
                tri: [10, 20, 30],
                boundary_id: 2,
                domain: 0,
            },
        ];
        let topo = TopologyTable::extract(
            &nodes,
            &tets,
            &tet_domain,
            &boundary_faces,
            &[],
            &[],
            35.0,
        );
        assert!(topo.edges.is_empty());
        assert!(topo.vertices.is_empty());
    }

    #[test]
    fn non_finite_signature_never_returns_resolved() {
        let good_sig = GeometricSignature {
            dim: EntityDim::Face,
            measure: 1.0,
            centroid: [0.0, 0.0, 0.0],
            direction: Some([0.0, 0.0, 1.0]),
            bbox_min: [-0.5, -0.5, 0.0],
            bbox_max: [0.5, 0.5, 0.0],
            native_tag: None,
            native_name: None,
            invalid_geometry: false,
        };
        let topo = TopologyTable {
            feature_angle_deg: 35.0,
            faces: vec![PersistentEntity {
                id: 1,
                dim: EntityDim::Face,
                name: "F1".into(),
                signature: good_sig.clone(),
                members: vec![0],
            }],
            ..Default::default()
        };

        let nan_sig = GeometricSignature {
            centroid: [f64::NAN, 0.0, 0.0],
            measure: f64::INFINITY,
            direction: Some([f64::NAN, 0.0, 1.0]),
            ..good_sig.clone()
        };
        assert_eq!(signature_similarity(&nan_sig, &good_sig, 2.0), 0.0);

        let nan_ref = EntityRef {
            entity_id: None,
            signature: nan_sig,
        };
        let out = topo.rebind_entity_ref(&nan_ref, 2.0, &RebindConfig::default());
        assert_eq!(out.status, RebindStatus::Unresolved);
        assert_eq!(out.matched_id, None);
        assert!(out.confidence.is_finite());

        // Extreme float exceeding f64::MAX in JSON must fail deserialization.
        let inf_json = format!(
            r#"{{
                "format": "{PROJECT_FORMAT}",
                "version": 1,
                "schema_version": {PROJECT_SCHEMA_VERSION},
                "name": "InfTest",
                "materials": [],
                "named_selections": [{{
                    "id": "ns_inf",
                    "name": "InfSel",
                    "dim": "Face",
                    "rule": {{
                        "ExplicitEntities": {{
                            "entities": [{{
                                "entity_id": 1,
                                "signature": {{
                                    "dim": "Face",
                                    "measure": 1e400,
                                    "centroid": [1e400, 0.0, 0.0],
                                    "direction": [1e400, 0.0, 0.0],
                                    "bbox_min": [0.0, 0.0, 0.0],
                                    "bbox_max": [1.0, 1.0, 1.0]
                                }}
                            }}]
                        }}
                    }}
                }}]
            }}"#
        );
        assert!(
            Project::from_json(&inf_json).is_err(),
            "JSON with 1e400 float must be rejected"
        );

        let mut bad_proj = Project::blank();
        bad_proj.schema_version = PROJECT_SCHEMA_VERSION;
        bad_proj.named_selections = vec![NamedSelection {
            id: "ns_inf".into(),
            name: "InfSel".into(),
            dim: EntityDim::Face,
            rule: SelectionRule::ExplicitEntities {
                entities: vec![EntityRef {
                    entity_id: Some(1),
                    signature: GeometricSignature {
                        centroid: [f64::NAN, 0.0, 0.0],
                        measure: f64::INFINITY,
                        direction: Some([f64::INFINITY, 0.0, 0.0]),
                        ..good_sig
                    },
                }],
            },
            resolved_ids: vec![1],
            status: RebindStatus::Unresolved,
            status_message: None,
        }];
        bad_proj.sanitize_loaded();
        // Sanitized invalid_geometry must survive to_json() -> from_json() cleanly and stay fail-closed.
        let saved_json = bad_proj.to_json().expect("sanitized invalid_geometry must serialize");
        let reloaded = Project::from_json(&saved_json)
            .expect("sanitized invalid_geometry must deserialize without null-float error");
        if let SelectionRule::ExplicitEntities { entities } = &reloaded.named_selections[0].rule {
            assert!(entities[0].signature.invalid_geometry);
            assert_eq!(entities[0].entity_id, None);
            assert!(entities[0].signature.measure.is_finite());
            assert!(entities[0].signature.centroid.iter().all(|v| v.is_finite()));
            let out = topo.rebind_entity_ref(&entities[0], 2.0, &RebindConfig::default());
            assert_eq!(out.status, RebindStatus::Unresolved);
            assert_eq!(out.matched_id, None);
        } else {
            panic!("expected ExplicitEntities");
        }
    }

    #[test]
    fn distant_candidate_does_not_block_valid_nearby_match() {
        let target_sig = GeometricSignature {
            dim: EntityDim::Face,
            measure: 1.0,
            centroid: [0.0, 0.0, 0.0],
            direction: Some([0.0, 0.0, 1.0]),
            bbox_min: [-0.5, -0.5, 0.0],
            bbox_max: [0.5, 0.5, 0.0],
            native_tag: None,
            native_name: None,
            invalid_geometry: false,
        };
        // With scale=2.0 (sigma=0.5):
        // far (x=0.72): s_pos=exp(-(0.72/0.5)^2)=0.126 < 0.15, total ~0.607
        // nearby (x=0.42, measure=0.35, dir=[0,0.6,0.8]): s_pos=0.494 >= 0.15, total ~0.572 >= 0.55
        // Far strictly outscores Nearby overall, so filtering by min_pos_score first is essential.
        let far_sig = GeometricSignature {
            centroid: [0.72, 0.0, 0.0],
            ..target_sig.clone()
        };
        let nearby_sig = GeometricSignature {
            measure: 0.35,
            centroid: [0.42, 0.0, 0.0],
            direction: Some([0.0, 0.6, 0.8]),
            ..target_sig.clone()
        };
        assert!(
            signature_similarity(&target_sig, &far_sig, 2.0)
                > signature_similarity(&target_sig, &nearby_sig, 2.0),
            "test precondition: far candidate must outscore nearby overall"
        );
        let topo = TopologyTable {
            faces: vec![
                PersistentEntity {
                    id: 1,
                    dim: EntityDim::Face,
                    name: "Far".into(),
                    signature: far_sig,
                    members: vec![0],
                },
                PersistentEntity {
                    id: 2,
                    dim: EntityDim::Face,
                    name: "Nearby".into(),
                    signature: nearby_sig,
                    members: vec![1],
                },
            ],
            ..Default::default()
        };
        let eref = EntityRef {
            entity_id: None,
            signature: target_sig,
        };
        let out = topo.rebind_entity_ref(&eref, 2.0, &RebindConfig::default());
        assert_eq!(out.status, RebindStatus::Resolved);
        assert_eq!(out.matched_id, Some(2));
    }

    #[test]
    fn schema_v3_round_trip_preserves_explicit_and_native_group_selections() {
        let mut p = Project::blank();
        p.schema_version = PROJECT_SCHEMA_VERSION;
        let sig = GeometricSignature {
            dim: EntityDim::Face,
            measure: 0.02,
            centroid: [0.1, 0.05, 0.025],
            direction: Some([0.0, 0.0, 1.0]),
            bbox_min: [0.0, 0.0, 0.025],
            bbox_max: [0.2, 0.1, 0.025],
            native_tag: Some(7),
            native_name: Some("TopFace".into()),
            invalid_geometry: false,
        };
        p.named_selections = vec![
            NamedSelection {
                id: "ns_explicit".into(),
                name: "ExplicitTop".into(),
                dim: EntityDim::Face,
                rule: SelectionRule::ExplicitEntities {
                    entities: vec![EntityRef {
                        entity_id: Some(6),
                        signature: sig.clone(),
                    }],
                },
                resolved_ids: vec![6],
                status: RebindStatus::Resolved,
                status_message: None,
            },
            NamedSelection {
                id: "ns_native".into(),
                name: "NativeInlet".into(),
                dim: EntityDim::Face,
                rule: SelectionRule::NativeGroup {
                    tag: Some(42),
                    name: "Inlet".into(),
                },
                resolved_ids: vec![1],
                status: RebindStatus::Resolved,
                status_message: None,
            },
        ];

        let json = p.to_json().expect("v3 serialize");
        let loaded = Project::from_json(&json).expect("v3 deserialize");
        assert_eq!(loaded.schema_version, PROJECT_SCHEMA_VERSION);
        assert_eq!(loaded.named_selections, p.named_selections);
    }

    #[test]
    fn single_distant_parallel_face_is_unresolved() {
        let target_sig = GeometricSignature {
            dim: EntityDim::Face,
            measure: 1.0,
            centroid: [0.0, 0.0, 0.0],
            direction: Some([0.0, 0.0, 1.0]),
            bbox_min: [-0.5, -0.5, 0.0],
            bbox_max: [0.5, 0.5, 0.0],
            native_tag: None,
            native_name: None,
            invalid_geometry: false,
        };
        // Single candidate with identical area & normal, but far away (s_pos ≈ 0).
        let topo = TopologyTable {
            feature_angle_deg: 35.0,
            faces: vec![PersistentEntity {
                id: 1,
                dim: EntityDim::Face,
                name: "FarParallel".into(),
                signature: GeometricSignature {
                    centroid: [0.0, 0.0, 50.0],
                    bbox_min: [-0.5, -0.5, 50.0],
                    bbox_max: [0.5, 0.5, 50.0],
                    ..target_sig.clone()
                },
                members: vec![0],
            }],
            ..Default::default()
        };
        let eref = EntityRef {
            entity_id: Some(1),
            signature: target_sig,
        };
        let out = topo.rebind_entity_ref(&eref, 2.0, &RebindConfig::default());
        assert_eq!(out.status, RebindStatus::Unresolved);
        assert_eq!(out.matched_id, None);
    }

    #[test]
    fn swapped_disjoint_boxes_rebind_by_geometry_not_display_name() {
        let make_two_boxes = |swapped: bool| {
            let mut p = Project::blank();
            p.mesh.preset = MeshPreset::Coarser;
            let mut b1 = GeometryFeature::box_feature("BoxA", "0.1", "0.1", "0.1", 0);
            b1.position = ["0.0".into(), "0.0".into(), "0.0".into()];
            let mut b2 = GeometryFeature::box_feature("BoxB", "0.1", "0.1", "0.1", 0);
            b2.position = ["1.0".into(), "0.0".into(), "0.0".into()];
            p.geometry = if swapped { vec![b2, b1] } else { vec![b1, b2] };
            let (params, _) = evaluate_project_parameters(&p);
            (generate_mesh(&p, &params).unwrap(), params)
        };

        let (mesh_before, _) = make_two_boxes(false);
        // Box 1 sits near x = 0.0; pick its +Z top face.
        let box1_top = mesh_before
            .topology
            .faces
            .iter()
            .filter(|f| f.signature.centroid[0].abs() < 0.2)
            .max_by(|a, b| a.signature.centroid[2].total_cmp(&b.signature.centroid[2]))
            .expect("box1 top face");
        assert!(box1_top.signature.native_name.is_none());

        let mut ns = NamedSelection {
            id: "ns_box1_top".into(),
            name: "Box1Top".into(),
            dim: EntityDim::Face,
            rule: SelectionRule::ExplicitEntities {
                entities: vec![EntityRef {
                    entity_id: Some(box1_top.id),
                    signature: box1_top.signature.clone(),
                }],
            },
            resolved_ids: vec![box1_top.id],
            status: RebindStatus::Resolved,
            status_message: None,
        };

        // Swap feature ordering: Box at x = 0.0 is now domain 1 (different display name).
        let (mesh_after, params_after) = make_two_boxes(true);
        let diag = mesh_after.topology.bbox_diagonal(mesh_after.bbox);
        ns.resolve(&mesh_after.topology, &params_after, diag, &RebindConfig::default());
        assert_eq!(ns.status, RebindStatus::Resolved);
        assert_eq!(ns.resolved_ids.len(), 1);
        let matched = mesh_after
            .topology
            .entity(EntityDim::Face, ns.resolved_ids[0])
            .expect("matched face");
        assert!(
            matched.signature.centroid[0].abs() < 0.2,
            "ref to box1 top face jumped to box2 at x={}",
            matched.signature.centroid[0]
        );
    }

    #[test]
    fn mismatched_dim_explicit_entity_resolves_unresolved() {
        let p = single_box_project("0.1", "0.1", "0.1", MeshPreset::Coarser);
        let (params, _) = evaluate_project_parameters(&p);
        let mesh = generate_mesh(&p, &params).unwrap();
        let dom = &mesh.topology.domains[0];

        let mut ns = NamedSelection {
            id: "ns_dim_mismatch".into(),
            name: "DomainInFaceSel".into(),
            dim: EntityDim::Face,
            rule: SelectionRule::ExplicitEntities {
                entities: vec![EntityRef {
                    entity_id: Some(dom.id),
                    signature: dom.signature.clone(),
                }],
            },
            resolved_ids: vec![dom.id],
            status: RebindStatus::Resolved,
            status_message: None,
        };
        let diag = mesh.topology.bbox_diagonal(mesh.bbox);
        ns.resolve(&mesh.topology, &params, diag, &RebindConfig::default());
        assert_eq!(ns.status, RebindStatus::Unresolved);
        assert!(ns.resolved_ids.is_empty());
        assert!(ns.status_message.is_some());
        if let SelectionRule::ExplicitEntities { entities } = &ns.rule {
            assert_eq!(entities[0].entity_id, None);
        }
    }

    #[test]
    fn oversized_named_selections_and_entities_rejected_by_from_json() {
        // 1. >512 legacy v2 box_selections migrated BEFORE size validation must return Err.
        let mut p_v2 = Project::demo();
        p_v2.schema_version = 2;
        p_v2.named_selections.clear();
        p_v2.box_selections = (0..513)
            .map(|i| BoxSelectionDef {
                name: format!("bs_{i}"),
                min: ["0".into(), "0".into(), "0".into()],
                max: ["1".into(), "1".into(), "1".into()],
                kind: HeatBcKind::Temperature,
                value: "300".into(),
                h: "0".into(),
                t_inf: "0".into(),
            })
            .collect();
        let json_v2 = p_v2.to_json().unwrap();
        let err_v2 = Project::from_json(&json_v2).expect_err("513 migrated selections must fail");
        assert!(err_v2.contains("512"), "unexpected error: {err_v2}");

        // 2. >4096 explicit entity refs inside a single NamedSelection must return Err.
        let mut p_refs = Project::blank();
        p_refs.schema_version = PROJECT_SCHEMA_VERSION;
        let dummy_sig = GeometricSignature {
            dim: EntityDim::Face,
            measure: 1.0,
            centroid: [0.0, 0.0, 0.0],
            direction: Some([0.0, 0.0, 1.0]),
            bbox_min: [-0.5, -0.5, 0.0],
            bbox_max: [0.5, 0.5, 0.0],
            native_tag: None,
            native_name: None,
            invalid_geometry: false,
        };
        p_refs.named_selections = vec![NamedSelection {
            id: "ns_huge".into(),
            name: "Huge".into(),
            dim: EntityDim::Face,
            rule: SelectionRule::ExplicitEntities {
                entities: (0..4097)
                    .map(|_| EntityRef {
                        entity_id: None,
                        signature: dummy_sig.clone(),
                    })
                    .collect(),
            },
            resolved_ids: Vec::new(),
            status: RebindStatus::Unresolved,
            status_message: None,
        }];
        let json_refs = p_refs.to_json().unwrap();
        let err_refs = Project::from_json(&json_refs).expect_err("4097 explicit refs must fail");
        assert!(err_refs.contains("4096"), "unexpected error: {err_refs}");
    }

    #[test]
    fn cross_domain_shared_physical_surface_deduplicates_named_selection_id() {
        let mut topo = TopologyTable::default();
        let mk_face = |id: u32, x: f64| PersistentEntity {
            id,
            dim: EntityDim::Face,
            name: "SharedWall".into(),
            signature: GeometricSignature {
                dim: EntityDim::Face,
                measure: 1.0,
                centroid: [x, 0.0, 0.0],
                direction: Some([0.0, 0.0, 1.0]),
                bbox_min: [x - 0.5, -0.5, 0.0],
                bbox_max: [x + 0.5, 0.5, 0.0],
                native_tag: Some(20),
                native_name: Some("SharedWall".into()),
                invalid_geometry: false,
            },
            members: vec![id],
        };
        topo.faces.push(mk_face(1, 0.0));
        topo.faces.push(mk_face(2, 2.0));

        let sels = topo.native_group_selections();
        assert_eq!(sels.len(), 1, "shared physical tag across domains must emit one merged NamedSelection");
        assert_eq!(sels[0].id, "ns_native_surf_20");
        assert_eq!(sels[0].resolved_ids, vec![1, 2]);
    }

    #[test]
    fn native_group_rule_requires_exact_match_and_flags_drift_as_partial() {
        let mut topo = TopologyTable::default();
        let mk_face = |id: u32, tag: i64, name: &str| PersistentEntity {
            id,
            dim: EntityDim::Face,
            name: name.into(),
            signature: GeometricSignature {
                dim: EntityDim::Face,
                measure: 1.0,
                centroid: [id as f64, 0.0, 0.0],
                direction: Some([0.0, 0.0, 1.0]),
                bbox_min: [0.0, 0.0, 0.0],
                bbox_max: [1.0, 1.0, 0.0],
                native_tag: Some(tag),
                native_name: Some(name.into()),
                invalid_geometry: false,
            },
            members: vec![id],
        };
        topo.faces.push(mk_face(1, 20, "Wall"));
        topo.faces.push(mk_face(2, 21, "Wall"));

        // Both tag=20 and name="Wall": must ONLY match face 1, NOT pull in face 2!
        let mut ns = crate::model::NamedSelection {
            id: "ns_1".into(),
            name: "Wall".into(),
            dim: EntityDim::Face,
            rule: crate::model::SelectionRule::NativeGroup {
                tag: Some(20),
                name: "Wall".into(),
            },
            resolved_ids: Vec::new(),
            status: RebindStatus::Unresolved,
            status_message: None,
        };
        ns.resolve(&topo, &HashMap::new(), 1.0, &RebindConfig::default());
        assert_eq!(ns.status, RebindStatus::Resolved);
        assert_eq!(ns.resolved_ids, vec![1]);

        // Drifted name with matching tag: must flag Partial, never silently Resolved
        ns.rule = crate::model::SelectionRule::NativeGroup {
            tag: Some(20),
            name: "RenamedWall".into(),
        };
        ns.resolve(&topo, &HashMap::new(), 1.0, &RebindConfig::default());
        assert_eq!(ns.status, RebindStatus::Partial);
        assert_eq!(ns.resolved_ids, vec![1]);
    }

    #[test]
    fn rebind_entity_ref_rejects_invalid_geometry_even_with_unique_native_tag() {
        let mut topo = TopologyTable::default();
        topo.faces.push(PersistentEntity {
            id: 1,
            dim: EntityDim::Face,
            name: "Inlet".into(),
            signature: GeometricSignature {
                dim: EntityDim::Face,
                measure: 1.0,
                centroid: [0.0, 0.0, 0.0],
                direction: Some([0.0, 0.0, 1.0]),
                bbox_min: [0.0, 0.0, 0.0],
                bbox_max: [1.0, 1.0, 0.0],
                native_tag: Some(99),
                native_name: Some("Inlet".into()),
                invalid_geometry: false,
            },
            members: vec![0],
        });
        let bad_ref = EntityRef {
            entity_id: Some(1),
            signature: GeometricSignature {
                dim: EntityDim::Face,
                measure: 1.0,
                centroid: [0.0, 0.0, 0.0],
                direction: Some([0.0, 0.0, 1.0]),
                bbox_min: [0.0, 0.0, 0.0],
                bbox_max: [1.0, 1.0, 0.0],
                native_tag: Some(99),
                native_name: Some("Inlet".into()),
                invalid_geometry: true,
            },
        };
        let out = topo.rebind_entity_ref(&bad_ref, 1.0, &RebindConfig::default());
        assert_eq!(out.status, RebindStatus::Unresolved);
        assert!(out.matched_id.is_none());
    }

    #[test]
    fn rebind_entity_ref_checks_candidate_invalid_geometry_and_extra_native_groups() {
        let mut topo = TopologyTable::default();
        // Candidate 1 has invalid_geometry = true and matching primary tag -> must be skipped.
        topo.faces.push(PersistentEntity {
            id: 1,
            dim: EntityDim::Face,
            name: "SharedWall".into(),
            signature: GeometricSignature {
                dim: EntityDim::Face,
                measure: 1.0,
                centroid: [0.0, 0.0, 0.0],
                direction: Some([0.0, 0.0, 1.0]),
                bbox_min: [0.0, 0.0, 0.0],
                bbox_max: [1.0, 1.0, 0.0],
                native_tag: Some(50),
                native_name: Some("SharedWall".into()),
                invalid_geometry: true,
            },
            members: vec![0],
        });
        // Candidate 2 is valid and carries tag 50 / "SharedWall" in extra_native_groups.
        topo.faces.push(PersistentEntity {
            id: 2,
            dim: EntityDim::Face,
            name: "PrimaryWall".into(),
            signature: GeometricSignature {
                dim: EntityDim::Face,
                measure: 1.0,
                centroid: [5.0, 0.0, 0.0],
                direction: Some([0.0, 0.0, 1.0]),
                bbox_min: [5.0, 0.0, 0.0],
                bbox_max: [6.0, 1.0, 0.0],
                native_tag: Some(10),
                native_name: Some("PrimaryWall".into()),
                invalid_geometry: false,
            },
            members: vec![1],
        });
        topo.extra_native_groups
            .insert((EntityDim::Face, 2), vec![(50, Some("SharedWall".into()))]);

        let target_ref = EntityRef {
            entity_id: Some(99),
            signature: GeometricSignature {
                dim: EntityDim::Face,
                measure: 1.0,
                centroid: [5.0, 0.0, 0.0],
                direction: Some([0.0, 0.0, 1.0]),
                bbox_min: [5.0, 0.0, 0.0],
                bbox_max: [6.0, 1.0, 0.0],
                native_tag: Some(50),
                native_name: Some("SharedWall".into()),
                invalid_geometry: false,
            },
        };
        let out = topo.rebind_entity_ref(&target_ref, 10.0, &RebindConfig::default());
        assert_eq!(out.status, RebindStatus::Resolved);
        assert_eq!(out.matched_id, Some(2));
    }

    #[test]
    fn native_group_selections_disambiguates_untagged_named_entity_from_tagged_id() {
        let mut topo = TopologyTable::default();
        topo.faces.push(PersistentEntity {
            id: 7,
            dim: EntityDim::Face,
            name: "UnnamedTagFace".into(),
            signature: GeometricSignature {
                dim: EntityDim::Face,
                measure: 1.0,
                centroid: [0.0, 0.0, 0.0],
                direction: Some([0.0, 0.0, 1.0]),
                bbox_min: [0.0, 0.0, 0.0],
                bbox_max: [1.0, 1.0, 0.0],
                native_tag: None,
                native_name: Some("UnnamedTagFace".into()),
                invalid_geometry: false,
            },
            members: vec![0],
        });
        topo.faces.push(PersistentEntity {
            id: 8,
            dim: EntityDim::Face,
            name: "TaggedFace7".into(),
            signature: GeometricSignature {
                dim: EntityDim::Face,
                measure: 1.0,
                centroid: [2.0, 0.0, 0.0],
                direction: Some([0.0, 0.0, 1.0]),
                bbox_min: [2.0, 0.0, 0.0],
                bbox_max: [3.0, 1.0, 0.0],
                native_tag: Some(7),
                native_name: Some("TaggedFace7".into()),
                invalid_geometry: false,
            },
            members: vec![1],
        });
        let sels = topo.native_group_selections();
        let untagged = sels.iter().find(|s| s.name == "UnnamedTagFace").expect("untagged");
        let tagged = sels.iter().find(|s| s.name == "TaggedFace7").expect("tagged");
        assert_ne!(untagged.id, tagged.id, "untagged id must not collide with numeric tag id");
        assert_eq!(untagged.id, "ns_native_surf_id_7");
        assert_eq!(tagged.id, "ns_native_surf_7");
    }
}
