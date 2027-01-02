//! Top-level Project model, templates, functions, coordinate systems, and selections.

use super::*;

pub const MAX_NAMED_SELECTIONS: usize = 512;
pub const MAX_SELECTION_ENTITIES: usize = 4096;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ExternalConfig {
    pub command: String,
    pub job_path: String,
}

impl Default for ExternalConfig {
    fn default() -> Self {
        Self {
            command: String::new(),
            job_path: "physiccraft_job/job.json".into(),
        }
    }
}

// ---------------------------------------------------------------------------
// Project
// ---------------------------------------------------------------------------

/// A user-defined function (COMSOL 全局定义 › 函数): name(a, b) = expression.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FunctionDef {
    pub name: String,
    pub args: Vec<String>,
    pub expression: String,
    #[serde(default)]
    pub description: String,
}

impl FunctionDef {
    pub fn new(name: &str, args: &[&str], expression: &str, description: &str) -> Self {
        Self {
            name: name.into(),
            args: args.iter().map(|a| a.to_string()).collect(),
            expression: expression.into(),
            description: description.into(),
        }
    }
}

/// A named coordinate system (COMSOL 全局定义 › 坐标系): origin and a
/// rotation about the Z axis. Used as the array direction when requested.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoordSystem {
    pub name: String,
    pub x0: String,
    pub y0: String,
    pub z0: String,
    #[serde(default)]
    pub rot_z_deg: String,
    #[serde(default)]
    pub description: String,
}

impl CoordSystem {
    pub fn new(name: &str, x0: &str, y0: &str, z0: &str, rot_z_deg: &str, description: &str) -> Self {
        Self {
            name: name.into(),
            x0: x0.into(),
            y0: y0.into(),
            z0: z0.into(),
            rot_z_deg: rot_z_deg.into(),
            description: description.into(),
        }
    }
}

/// Resolve a Box Selection to the boundary condition it defines. Boundary ids
/// are deliberately *not* stored: they are re-picked from the spatial box by
/// the caller after every geometry rebuild.
impl BoxSelectionDef {
    pub fn to_heat_bc(&self, id: u32) -> HeatBc {
        HeatBc {
            id,
            boundary: 1,
            kind: self.kind.clone(),
            value: self.value.clone(),
            h: self.h.clone(),
            t_inf: self.t_inf.clone(),
            selection: Some(self.name.clone()),
            named_selection_id: None,
        }
    }

    /// Pick the boundary whose centre is closest to the selection's centre,
    /// scanning the preview scene's boundaries (the same list the UI shows).
    /// Returns the boundary id, or None when nothing matches.
    pub fn resolve_boundary(&self, scene: &crate::geometry::PreviewScene, params: &HashMap<String, f64>) -> Option<u32> {
        let lo = crate::expr::eval(&self.min[0], params).ok()?;
        let hi = crate::expr::eval(&self.max[0], params).ok()?;
        let mut lo = [lo, lo, lo];
        let mut hi = [hi, hi, hi];
        for axis in 0..3 {
            let a = crate::expr::eval(&self.min[axis], params).ok()?;
            let b = crate::expr::eval(&self.max[axis], params).ok()?;
            lo[axis] = a.min(b);
            hi[axis] = a.max(b);
        }
        let target = [
            (lo[0] + hi[0]) * 0.5,
            (lo[1] + hi[1]) * 0.5,
            (lo[2] + hi[2]) * 0.5,
        ];
        let mut best: Option<(f64, u32)> = None;
        for b in &scene.boundaries {
            // Boundary centroid from the preview triangles carrying this id.
            let mut sum = [0.0f64; 3];
            let mut n = 0usize;
            for t in &scene.tris {
                if t.boundary_id == b.id {
                    for v in 0..3 {
                        sum[0] += t.p[v][0] as f64;
                        sum[1] += t.p[v][1] as f64;
                        sum[2] += t.p[v][2] as f64;
                    }
                    n += 3;
                }
            }
            if n == 0 {
                continue;
            }
            let centre = [sum[0] / n as f64, sum[1] / n as f64, sum[2] / n as f64];
            let d2 = (centre[0] - target[0]).powi(2)
                + (centre[1] - target[1]).powi(2)
                + (centre[2] - target[2]).powi(2);
            if best.map(|(d, _)| d2 < d).unwrap_or(true) {
                best = Some((d2, b.id));
            }
        }
        best.map(|(_, id)| id)
    }
}

impl NamedSelection {
    /// Resolve this selection against a `TopologyTable` using deterministic rules:
    /// - `ExplicitEntities`: native tag/name match first, weighted geometric signature second,
    ///   with strict confidence threshold and ambiguity-tie detection.
    /// - `BoundingBox`: evaluates parameter expressions and matches entity centroids inside box.
    /// - `NativeGroup`: matches native CAD tag or name.
    pub fn resolve(
        &mut self,
        topology: &crate::topology::TopologyTable,
        params: &HashMap<String, f64>,
        bbox_diag: f64,
        config: &crate::topology::RebindConfig,
    ) {
        use crate::topology::RebindStatus;

        match &mut self.rule {
            SelectionRule::ExplicitEntities { entities } => {
                if entities.is_empty() {
                    self.resolved_ids.clear();
                    self.status = RebindStatus::Unresolved;
                    self.status_message = Some("命名选择集不包含任何显式实体引用".into());
                    return;
                }
                let mut resolved = Vec::new();
                let mut unresolved_reasons = Vec::new();
                for eref in entities.iter_mut() {
                    if eref.signature.dim != self.dim {
                        eref.entity_id = None;
                        unresolved_reasons.push(format!(
                            "实体维度不匹配：选择集要求 {}，但引用为 {}",
                            self.dim.label(),
                            eref.signature.dim.label()
                        ));
                        continue;
                    }
                    let outcome = topology.rebind_entity_ref(eref, bbox_diag, config);
                    if let Some(id) = outcome.matched_id {
                        resolved.push(id);
                        eref.entity_id = Some(id);
                    } else {
                        eref.entity_id = None;
                        unresolved_reasons.push(
                            outcome
                                .reason
                                .unwrap_or_else(|| "无法置信匹配实体".into()),
                        );
                    }
                }
                resolved.sort();
                resolved.dedup();
                self.resolved_ids = resolved;
                if unresolved_reasons.is_empty() {
                    self.status = RebindStatus::Resolved;
                    self.status_message = None;
                } else if self.resolved_ids.is_empty() {
                    self.status = RebindStatus::Unresolved;
                    self.status_message = Some(format!(
                        "共 {} 个实体未解析: {}",
                        unresolved_reasons.len(),
                        unresolved_reasons.join("; ")
                    ));
                } else {
                    self.status = RebindStatus::Partial;
                    self.status_message = Some(format!(
                        "已解析 {} 个，未解析 {} 个: {}",
                        self.resolved_ids.len(),
                        unresolved_reasons.len(),
                        unresolved_reasons.join("; ")
                    ));
                }
            }
            SelectionRule::BoundingBox { min, max } => {
                let mut lo = [0.0f64; 3];
                let mut hi = [0.0f64; 3];
                for axis in 0..3 {
                    let a = match crate::expr::eval(&min[axis], params) {
                        Ok(v) if v.is_finite() => v,
                        _ => {
                            self.resolved_ids.clear();
                            self.status = RebindStatus::Unresolved;
                            self.status_message =
                                Some(format!("包围盒 min[{axis}] 表达式无法求值: {}", min[axis]));
                            return;
                        }
                    };
                    let b = match crate::expr::eval(&max[axis], params) {
                        Ok(v) if v.is_finite() => v,
                        _ => {
                            self.resolved_ids.clear();
                            self.status = RebindStatus::Unresolved;
                            self.status_message =
                                Some(format!("包围盒 max[{axis}] 表达式无法求值: {}", max[axis]));
                            return;
                        }
                    };
                    lo[axis] = a.min(b);
                    hi[axis] = a.max(b);
                }
                let tol = (bbox_diag * 1e-5).max(1e-8);
                let mut ids: Vec<u32> = topology
                    .entities_of_dim(self.dim)
                    .iter()
                    .filter(|e| {
                        let c = e.signature.centroid;
                        (0..3).all(|k| c[k] >= lo[k] - tol && c[k] <= hi[k] + tol)
                    })
                    .map(|e| e.id)
                    .collect();
                ids.sort();
                ids.dedup();
                self.resolved_ids = ids;
                if self.resolved_ids.is_empty() {
                    self.status = RebindStatus::Unresolved;
                    self.status_message = Some("包围盒规则未匹配到任何拓扑实体".into());
                } else {
                    self.status = RebindStatus::Resolved;
                    self.status_message = None;
                }
            }
            SelectionRule::NativeGroup { tag, name } => {
                let clean_name = name.trim();
                let has_tag = tag.is_some();
                let has_name = !clean_name.is_empty();
                let entities = topology.entities_of_dim(self.dim);
                let mut exact_ids = Vec::new();
                let mut tag_ids = Vec::new();
                let mut name_ids = Vec::new();

                for e in entities {
                    let groups = topology.entity_native_groups(e);
                    let mut matched_exact = false;
                    let mut matched_tag = false;
                    let mut matched_name = false;
                    for (g_tag, g_name) in groups {
                        let t_ok = has_tag && g_tag == *tag;
                        let n_ok = has_name && g_name == Some(clean_name);
                        if t_ok {
                            matched_tag = true;
                        }
                        if n_ok {
                            matched_name = true;
                        }
                        if has_tag && has_name && t_ok && n_ok {
                            matched_exact = true;
                        }
                    }
                    if matched_exact {
                        exact_ids.push(e.id);
                    }
                    if matched_tag {
                        tag_ids.push(e.id);
                    }
                    if matched_name {
                        name_ids.push(e.id);
                    }
                }

                let finish = |mut ids: Vec<u32>,
                              status: RebindStatus,
                              msg: Option<String>|
                 -> (Vec<u32>, RebindStatus, Option<String>) {
                    ids.sort_unstable();
                    ids.dedup();
                    (ids, status, msg)
                };

                let (ids, status, msg) = match (has_tag, has_name) {
                    (true, true) => {
                        if !exact_ids.is_empty() {
                            finish(exact_ids, RebindStatus::Resolved, None)
                        } else if !tag_ids.is_empty() {
                            finish(
                                tag_ids,
                                RebindStatus::Partial,
                                Some(format!(
                                    "原生分组标签 ({tag:?}) 匹配，但名称与 \"{clean_name}\" 不一致，请核对"
                                )),
                            )
                        } else if !name_ids.is_empty() {
                            finish(
                                name_ids,
                                RebindStatus::Partial,
                                Some(format!(
                                    "原生分组名称 (\"{clean_name}\") 匹配，但标签与 {tag:?} 不一致，请核对"
                                )),
                            )
                        } else {
                            finish(
                                Vec::new(),
                                RebindStatus::Unresolved,
                                Some(format!(
                                    "原生分组 (tag={tag:?}, name=\"{clean_name}\") 未匹配到任何拓扑实体"
                                )),
                            )
                        }
                    }
                    (true, false) => {
                        if !tag_ids.is_empty() {
                            finish(tag_ids, RebindStatus::Resolved, None)
                        } else {
                            finish(
                                Vec::new(),
                                RebindStatus::Unresolved,
                                Some(format!("原生分组 (tag={tag:?}) 未匹配到任何拓扑实体")),
                            )
                        }
                    }
                    (false, true) => {
                        if !name_ids.is_empty() {
                            finish(name_ids, RebindStatus::Resolved, None)
                        } else {
                            finish(
                                Vec::new(),
                                RebindStatus::Unresolved,
                                Some(format!("原生分组 (name=\"{clean_name}\") 未匹配到任何拓扑实体")),
                            )
                        }
                    }
                    (false, false) => finish(
                        Vec::new(),
                        RebindStatus::Unresolved,
                        Some("原生分组规则未指定标签或名称".into()),
                    ),
                };
                self.resolved_ids = ids;
                self.status = status;
                self.status_message = msg;
            }
        }
    }
}

/// A user-defined variable (COMSOL 组件 › 定义 › 变量): name = expression,
/// evaluated after the global parameters and functions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VariableDef {
    pub name: String,
    pub expression: String,
    #[serde(default)]
    pub description: String,
}

impl VariableDef {
    pub fn new(name: &str, expression: &str, description: &str) -> Self {
        Self { name: name.into(), expression: expression.into(), description: description.into() }
    }
}

/// User-defined functions (COMSOL 全局定义 › 函数).
fn default_project_version() -> u32 {
    PROJECT_VERSION
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Project {
    pub format: String,
    #[serde(default = "default_project_version")]
    pub version: u32,
    /// Schema revision for forward/backward-compatible project JSON migrations.
    /// Legacy files without this field deserialize as `0` and are upgraded in `Project::from_json`.
    #[serde(default)]
    pub schema_version: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub parameters: Vec<Parameter>,
    #[serde(default)]
    pub functions: Vec<FunctionDef>,
    #[serde(default)]
    pub variables: Vec<VariableDef>,
    #[serde(default)]
    pub coord_systems: Vec<CoordSystem>,
    #[serde(default)]
    pub box_selections: Vec<BoxSelectionDef>,
    /// Unified project-level Named Selections across Domain / Face / Edge / Vertex.
    #[serde(default)]
    pub named_selections: Vec<NamedSelection>,
    #[serde(default)]
    pub geometry: Vec<GeometryFeature>,
    #[serde(default = "default_finalization_legacy")]
    pub geometry_finalization: GeometryFinalization,
    #[serde(default)]
    pub identity_pairs: Vec<IdentityPair>,
    /// Distinguishes projects created/edited with Identity Pair support from legacy FormAssembly
    /// JSON files so legacy files keep disconnected domains until the user opts into continuity.
    #[serde(default)]
    pub identity_pairs_initialized: bool,
    #[serde(default)]
    pub materials: Vec<MaterialDef>,
    #[serde(default)]
    pub physics: PhysicsConfig,
    #[serde(default)]
    pub mesh: MeshSettings,
    #[serde(default)]
    pub study: StudyConfig,
    #[serde(default)]
    pub results: ResultsConfig,
    #[serde(default)]
    pub external: ExternalConfig,
}

impl Project {
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("序列化工程失败: {e}"))
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let raw: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("解析工程文件失败: {e}"))?;
        if let Some(fmt) = raw.get("format").and_then(|v| v.as_str()) {
            if fmt != PROJECT_FORMAT {
                return Err(format!("不是受支持的工程文件格式（format = {fmt}）"));
            }
        }
        if let Some(sv) = raw.get("schema_version") {
            match sv.as_u64() {
                Some(v) if v > PROJECT_SCHEMA_VERSION as u64 => {
                    return Err(format!(
                        "工程文件 schema_version={v} 高于当前软件支持的版本 ({PROJECT_SCHEMA_VERSION})，请升级 PhysicsCraft 后打开。"
                    ));
                }
                None => return Err("工程文件 schema_version 字段格式无效".to_owned()),
                _ => {}
            }
        }
        let has_current_section = raw
            .get("physics")
            .and_then(|ph| ph.get("current"))
            .is_some();
        let mut p: Project =
            serde_json::from_value(raw).map_err(|e| format!("解析工程文件失败: {e}"))?;
        if p.format != PROJECT_FORMAT {
            return Err(format!(
                "不是受支持的工程文件格式（format = {}）",
                p.format
            ));
        }
        if p.materials.is_empty() {
            return Err("工程文件缺少材料定义".to_owned());
        }
        p.ensure_domain_conditions(p.geometry.len().max(1));
        if !has_current_section && p.physics.current.boundaries.is_empty() && !p.geometry.is_empty() {
            let mut next_id = p.next_bc_id();
            for eb in &p.physics.electro.boundaries {
                match eb.kind {
                    ElectroBcKind::Ground => {
                        p.physics.current.boundaries.push(CurrentBc {
                            id: next_id,
                            boundary: eb.boundary,
                            kind: CurrentBcKind::Ground,
                            value: "0".into(),
                            selection: eb.selection.clone(),
                            named_selection_id: eb.named_selection_id.clone(),
                        });
                        next_id = next_id.saturating_add(1);
                    }
                    ElectroBcKind::Potential => {
                        p.physics.current.boundaries.push(CurrentBc {
                            id: next_id,
                            boundary: eb.boundary,
                            kind: CurrentBcKind::Potential,
                            value: eb.value.clone(),
                            selection: eb.selection.clone(),
                            named_selection_id: eb.named_selection_id.clone(),
                        });
                        next_id = next_id.saturating_add(1);
                    }
                    ElectroBcKind::SurfaceCharge => {}
                }
            }
            if p.physics.current.boundaries.is_empty() {
                let pot_val = if p.parameters.iter().any(|par| par.name == "V0") {
                    "V0".to_owned()
                } else {
                    "10".to_owned()
                };
                p.physics.current.boundaries.push(CurrentBc {
                    id: next_id,
                    boundary: 1,
                    kind: CurrentBcKind::Ground,
                    value: "0".into(),
                    selection: None,
                    named_selection_id: None,
                });
                p.physics.current.boundaries.push(CurrentBc {
                    id: next_id.saturating_add(1),
                    boundary: 2,
                    kind: CurrentBcKind::Potential,
                    value: pot_val,
                    selection: None,
                    named_selection_id: None,
                });
            }
        }
        p.results.ensure_defaults();
        if p.schema_version <= 2 {
            p.migrate_legacy_selections();
        }
        if p.named_selections.len() > MAX_NAMED_SELECTIONS {
            return Err(format!(
                "命名选择集数量 ({}) 超过上限 ({MAX_NAMED_SELECTIONS})",
                p.named_selections.len()
            ));
        }
        if p.mesh.local_size_rules.len() > MAX_LOCAL_SIZE_RULES {
            return Err(format!(
                "局部尺寸控制规则数量 ({}) 超过上限 ({MAX_LOCAL_SIZE_RULES})",
                p.mesh.local_size_rules.len()
            ));
        }
        for ns in &p.named_selections {
            if let SelectionRule::ExplicitEntities { entities } = &ns.rule {
                if entities.len() > MAX_SELECTION_ENTITIES {
                    return Err(format!(
                        "命名选择集 '{}' 的显式实体引用数量 ({}) 超过上限 ({MAX_SELECTION_ENTITIES})",
                        ns.name,
                        entities.len()
                    ));
                }
            }
        }
        p.sanitize_loaded();
        p.schema_version = PROJECT_SCHEMA_VERSION;
        Ok(p)
    }

    /// Migrate legacy `BoxSelectionDef` entries into unified `NamedSelection`s while
    /// preserving the original `box_selections` and legacy boundary IDs without data loss.
    pub fn migrate_legacy_selections(&mut self) {
        let mut used_ids: std::collections::HashSet<String> = self
            .named_selections
            .iter()
            .map(|ns| ns.id.clone())
            .collect();
        let existing_names: std::collections::HashSet<String> = self
            .named_selections
            .iter()
            .map(|ns| ns.name.clone())
            .collect();

        for bs in &self.box_selections {
            if existing_names.contains(&bs.name) {
                continue;
            }
            let base_id = format!("ns_box_{}", bs.name.trim().replace(' ', "_"));
            let mut id = base_id.clone();
            let mut suffix = 2u32;
            while used_ids.contains(&id) {
                id = format!("{base_id}_{suffix}");
                suffix += 1;
            }
            used_ids.insert(id.clone());
            self.named_selections.push(NamedSelection {
                id,
                name: bs.name.clone(),
                dim: crate::topology::EntityDim::Face,
                rule: SelectionRule::BoundingBox {
                    min: bs.min.clone(),
                    max: bs.max.clone(),
                },
                resolved_ids: Vec::new(),
                status: crate::topology::RebindStatus::Unresolved,
                status_message: None,
            });
        }
    }

    /// Resolve all project-level `NamedSelection`s against a mesh topology table.
    pub fn resolve_named_selections(
        &mut self,
        topology: &crate::topology::TopologyTable,
        bbox: crate::geometry::Bounds,
        params: &HashMap<String, f64>,
    ) {
        let bbox_diag = topology.bbox_diagonal(bbox);
        let cfg = crate::topology::RebindConfig::default();
        for ns in &mut self.named_selections {
            ns.resolve(topology, params, bbox_diag, &cfg);
        }
    }

    /// Merge native physical groups from `topology.native_group_selections()` into
    /// `self.named_selections` idempotently (skipping duplicates by ID or `(dim, tag, name)`)
    /// without exceeding `MAX_NAMED_SELECTIONS`.
    pub fn sync_native_group_selections(&mut self, topology: &crate::topology::TopologyTable) {
        let incoming = topology.native_group_selections();
        if incoming.is_empty() {
            return;
        }
        let mut used_ids: std::collections::HashSet<String> = self
            .named_selections
            .iter()
            .map(|n| n.id.clone())
            .collect();
        let dangling_bc_ids: std::collections::HashSet<String> = self
            .referenced_named_selection_ids()
            .into_iter()
            .filter(|id| !used_ids.contains(*id))
            .map(str::to_owned)
            .collect();
        let mut existing_keys: std::collections::HashSet<(u8, Option<i64>, String)> = self
            .named_selections
            .iter()
            .filter_map(|n| match &n.rule {
                SelectionRule::NativeGroup { tag, name } => {
                    Some((n.dim.as_u8(), *tag, name.trim().to_owned()))
                }
                _ => None,
            })
            .collect();

        for mut ns in incoming {
            if self.named_selections.len() >= MAX_NAMED_SELECTIONS {
                break;
            }
            if used_ids.contains(&ns.id) {
                continue;
            }
            if let SelectionRule::NativeGroup { tag, name } = &ns.rule {
                let key = (ns.dim.as_u8(), *tag, name.trim().to_owned());
                if existing_keys.contains(&key) {
                    continue;
                }
                existing_keys.insert(key);
            }
            if dangling_bc_ids.contains(&ns.id) {
                let base = ns.id.clone();
                let mut suffix = 2usize;
                loop {
                    let candidate = format!("{base}_{suffix}");
                    if !used_ids.contains(&candidate) && !dangling_bc_ids.contains(&candidate) {
                        ns.id = candidate;
                        break;
                    }
                    suffix = suffix.saturating_add(1);
                }
            }
            used_ids.insert(ns.id.clone());
            self.named_selections.push(ns);
        }
    }

    /// Collect all `named_selection_id` values currently referenced by any physics BC.
    pub fn referenced_named_selection_ids(&self) -> std::collections::HashSet<&str> {
        let mut out = std::collections::HashSet::new();
        for id in self
            .physics
            .heat
            .boundaries
            .iter()
            .filter_map(|b| b.named_selection_id.as_deref())
            .chain(
                self.physics
                    .electro
                    .boundaries
                    .iter()
                    .filter_map(|b| b.named_selection_id.as_deref()),
            )
            .chain(
                self.physics
                    .current
                    .boundaries
                    .iter()
                    .filter_map(|b| b.named_selection_id.as_deref()),
            )
            .chain(
                self.physics
                    .solid
                    .boundaries
                    .iter()
                    .filter_map(|b| b.named_selection_id.as_deref()),
            )
            .chain(
                self.physics
                    .fluid
                    .boundaries
                    .iter()
                    .filter_map(|b| b.named_selection_id.as_deref()),
            )
            .chain(self.mesh.local_size_rules.iter().filter_map(|r| match &r.target {
                LocalSizeTarget::NamedSelection { selection_id } => Some(selection_id.as_str()),
                LocalSizeTarget::Entity { .. } => None,
            }))
        {
            let trimmed = id.trim();
            if !trimmed.is_empty() {
                out.insert(trimmed);
            }
        }
        out
    }

    /// Return `true` if any physics boundary condition or local size rule currently binds to `ns_id`.
    pub fn is_named_selection_bound(&self, ns_id: &str) -> bool {
        let trimmed = ns_id.trim();
        !trimmed.is_empty() && self.referenced_named_selection_ids().contains(trimmed)
    }

    /// Return `true` if any local mesh size rule references `ns_id`.
    pub fn is_named_selection_used_by_local_sizing(&self, ns_id: &str) -> bool {
        let trimmed = ns_id.trim();
        !trimmed.is_empty()
            && self.mesh.local_size_rules.iter().any(|r| match &r.target {
                LocalSizeTarget::NamedSelection { selection_id } => selection_id.trim() == trimmed,
                LocalSizeTarget::Entity { .. } => false,
            })
    }

    /// Generate a unique stable ID for a new `NamedSelection`, never reusing an ID
    /// still referenced by any physics boundary condition.
    pub fn next_named_selection_id(&self) -> String {
        let mut used = self.referenced_named_selection_ids();
        for n in &self.named_selections {
            used.insert(n.id.as_str());
        }
        let max_num = used
            .iter()
            .filter_map(|s| s.strip_prefix("ns_")?.parse::<usize>().ok())
            .max()
            .unwrap_or(0);
        let mut idx = max_num
            .checked_add(1)
            .map(|n| n.max(self.named_selections.len().saturating_add(1)))
            .unwrap_or(1);
        loop {
            let candidate = format!("ns_{idx}");
            if !used.contains(candidate.as_str()) {
                return candidate;
            }
            idx = idx.checked_add(1).unwrap_or(1);
        }
    }

    /// Resolve all `NamedSelection`s against `mesh` and expand every active physics
    /// boundary condition referencing `named_selection_id` into concrete boundary IDs.
    ///
    /// Fails closed with a clear error if any referenced `NamedSelection` is missing,
    /// has an incompatible dimension (non-`Face` for surface BCs), is `Partial` or
    /// `Unresolved`, or resolves to an empty entity set.
    pub fn with_resolved_selection_bcs(
        &self,
        mesh: &crate::mesh::MeshData,
        params: &HashMap<String, f64>,
    ) -> Result<Project, String> {
        self.with_resolved_selection_bcs_for_kind(self.physics.kind, mesh, params)
    }

    /// Same as [`Self::with_resolved_selection_bcs`], but expands BCs for an explicit
    /// effective `PhysicsKind` (e.g. when Elmer export overrides the project's physics mode).
    pub fn with_resolved_selection_bcs_for_kind(
        &self,
        kind: PhysicsKind,
        mesh: &crate::mesh::MeshData,
        params: &HashMap<String, f64>,
    ) -> Result<Project, String> {
        let mut resolved = self.clone();
        resolved.resolve_named_selections(&mesh.topology, mesh.bbox, params);
        let mut next_id = resolved.next_bc_id();

        let ns_snapshot = resolved.named_selections.clone();
        if kind.uses_heat() {
            resolved.physics.heat.boundaries = expand_bc_list(
                "传热",
                &resolved.physics.heat.boundaries,
                &ns_snapshot,
                &mut next_id,
                |b| (b.id, b.named_selection_id.as_deref()),
                |b, id, bid| {
                    b.id = id;
                    b.boundary = bid;
                    b.named_selection_id = None;
                },
            )?;
        }
        if kind == PhysicsKind::Electrostatics {
            resolved.physics.electro.boundaries = expand_bc_list(
                "静电场",
                &resolved.physics.electro.boundaries,
                &ns_snapshot,
                &mut next_id,
                |b| (b.id, b.named_selection_id.as_deref()),
                |b, id, bid| {
                    b.id = id;
                    b.boundary = bid;
                    b.named_selection_id = None;
                },
            )?;
        }
        if kind.uses_current() {
            resolved.physics.current.boundaries = expand_bc_list(
                "静电流场",
                &resolved.physics.current.boundaries,
                &ns_snapshot,
                &mut next_id,
                |b| (b.id, b.named_selection_id.as_deref()),
                |b, id, bid| {
                    b.id = id;
                    b.boundary = bid;
                    b.named_selection_id = None;
                },
            )?;
        }
        if kind.is_structural() {
            resolved.physics.solid.boundaries = expand_bc_list(
                "固体力学",
                &resolved.physics.solid.boundaries,
                &ns_snapshot,
                &mut next_id,
                |b| (b.id, b.named_selection_id.as_deref()),
                |b, id, bid| {
                    b.id = id;
                    b.boundary = bid;
                    b.named_selection_id = None;
                },
            )?;
        }
        if kind.uses_fluid() {
            resolved.physics.fluid.boundaries = expand_bc_list(
                "流体",
                &resolved.physics.fluid.boundaries,
                &ns_snapshot,
                &mut next_id,
                |b| (b.id, b.named_selection_id.as_deref()),
                |b, id, bid| {
                    b.id = id;
                    b.boundary = bid;
                    b.named_selection_id = None;
                },
            )?;
        }
        Ok(resolved)
    }

    /// Return diagnostic warnings for active physics BCs whose `NamedSelection`
    /// binding is missing, wrong-dimension, `Partial`, or `Unresolved`.
    pub fn validate_selection_bcs(&self) -> Vec<String> {
        let mut issues = Vec::new();
        let kind = self.physics.kind;
        let check = |label: &str, bc_id: u32, ns_id: Option<&str>, out: &mut Vec<String>| {
            let Some(id) = ns_id.map(str::trim).filter(|s| !s.is_empty()) else {
                return;
            };
            if let Err(msg) = validate_surface_named_selection(label, bc_id, id, &self.named_selections) {
                out.push(msg);
            }
        };
        if kind.uses_heat() {
            for b in &self.physics.heat.boundaries {
                check("传热", b.id, b.named_selection_id.as_deref(), &mut issues);
            }
        }
        if kind == PhysicsKind::Electrostatics {
            for b in &self.physics.electro.boundaries {
                check("静电场", b.id, b.named_selection_id.as_deref(), &mut issues);
            }
        }
        if kind.uses_current() {
            for b in &self.physics.current.boundaries {
                check("静电流场", b.id, b.named_selection_id.as_deref(), &mut issues);
            }
        }
        if kind.is_structural() {
            for b in &self.physics.solid.boundaries {
                check("固体力学", b.id, b.named_selection_id.as_deref(), &mut issues);
            }
        }
        if kind.uses_fluid() {
            for b in &self.physics.fluid.boundaries {
                check("流体", b.id, b.named_selection_id.as_deref(), &mut issues);
            }
        }
        issues
    }

    /// Normalize untrusted numeric and count fields loaded from a `.pcraft` / JSON file
    /// so extreme values (e.g. `1e39` deserialized into `f32::INFINITY` or huge step counts)
    /// cannot poison rendering, bounding boxes, or resource allocation.
    pub fn sanitize_loaded(&mut self) {
        self.study.nonlinear.sanitize();
        self.study.aux_sweep.sanitize();
        self.study.steps.truncate(MAX_STUDY_STEPS);
        let mut seen_step_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut next_step_id = self
            .study
            .steps
            .iter()
            .map(|st| st.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
            .max(1);
        for st in &mut self.study.steps {
            if st.id == 0 || !seen_step_ids.insert(st.id) {
                while !seen_step_ids.insert(next_step_id) {
                    next_step_id = next_step_id.saturating_add(1);
                }
                st.id = next_step_id;
                next_step_id = next_step_id.saturating_add(1);
            }
            st.sanitize();
        }
        self.mesh.feature_angle_deg = if self.mesh.feature_angle_deg.is_finite() {
            self.mesh.feature_angle_deg.clamp(1.0, 89.0)
        } else {
            default_feature_angle_deg()
        };
        self.mesh.amr_max_passes = self.mesh.amr_max_passes.clamp(1, 3);
        self.mesh.amr_refine_fraction = if self.mesh.amr_refine_fraction.is_finite() {
            self.mesh.amr_refine_fraction.clamp(0.05, 0.6)
        } else {
            default_amr_refine_fraction()
        };
        for (_, factor) in &mut self.mesh.domain_size_factors {
            *factor = if factor.is_finite() { factor.clamp(0.25, 2.0) } else { 1.0 };
        }
        for ns in &mut self.named_selections {
            let trimmed = ns.id.trim();
            if trimmed.len() != ns.id.len() {
                ns.id = trimmed.to_owned();
            }
        }
        self.mesh.local_size_rules.truncate(MAX_LOCAL_SIZE_RULES);
        let ns_dims: HashMap<String, crate::topology::EntityDim> = self
            .named_selections
            .iter()
            .map(|ns| (ns.id.clone(), ns.dim))
            .collect();
        let mut reserved_lsr_ids: std::collections::HashSet<String> = self
            .mesh
            .local_size_rules
            .iter()
            .map(|r| r.id.trim().to_owned())
            .filter(|id| !id.is_empty())
            .collect();
        let mut seen_lsr_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut next_lsr = 1usize;
        for rule in &mut self.mesh.local_size_rules {
            let trimmed = rule.id.trim().to_owned();
            if trimmed.is_empty() || !seen_lsr_ids.insert(trimmed.clone()) {
                loop {
                    let cand = format!("lsr_{next_lsr}");
                    next_lsr = next_lsr.checked_add(1).unwrap_or(1);
                    if !reserved_lsr_ids.contains(&cand) {
                        reserved_lsr_ids.insert(cand.clone());
                        seen_lsr_ids.insert(cand.clone());
                        rule.id = cand;
                        break;
                    }
                }
            } else {
                rule.id = trimmed;
            }
            let bad_h = !rule.h_min.is_finite() || rule.h_min <= 0.0;
            let bad_d = !rule.dist_max.is_finite() || rule.dist_max <= 0.0;
            let bad_target = match &mut rule.target {
                LocalSizeTarget::Entity { dim, entity_id } => {
                    *dim == crate::topology::EntityDim::Domain || *entity_id == 0
                }
                LocalSizeTarget::NamedSelection { selection_id } => {
                    let trimmed_sid = selection_id.trim().to_owned();
                    *selection_id = trimmed_sid;
                    selection_id.is_empty()
                        || !ns_dims
                            .get(selection_id.as_str())
                            .is_some_and(|&d| d != crate::topology::EntityDim::Domain)
                }
            };
            if bad_h || bad_d || bad_target {
                rule.enabled = false;
                if bad_h {
                    rule.h_min = 0.005;
                }
                if bad_d {
                    rule.dist_max = 0.02;
                }
            }
        }
        {
            let cr = &mut self.mesh.curvature_refinement;
            let bad_n = cr.elements_per_2pi < MIN_CURVATURE_ELEMENTS_PER_2PI
                || cr.elements_per_2pi > MAX_CURVATURE_ELEMENTS_PER_2PI;
            let bad_ms = !cr.min_size.is_finite() || cr.min_size <= 0.0;
            if cr.enabled && (bad_n || bad_ms) {
                cr.enabled = false;
            }
            if bad_n {
                cr.elements_per_2pi = cr
                    .elements_per_2pi
                    .clamp(MIN_CURVATURE_ELEMENTS_PER_2PI, MAX_CURVATURE_ELEMENTS_PER_2PI);
            }
            if bad_ms {
                cr.min_size = 0.002;
            }
        }
        self.results.clip_offset = if self.results.clip_offset.is_finite() {
            self.results.clip_offset.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self.results.arrow_scale = if self.results.arrow_scale.is_finite() {
            self.results.arrow_scale.clamp(0.1, 10.0)
        } else {
            1.0
        };
        self.results.arrow_max_count = self.results.arrow_max_count.clamp(16, 4000);
        if !self.results.deform_scale.is_finite() || self.results.deform_scale < 0.0 {
            self.results.deform_scale = 0.0;
        }
        self.results.isosurface_levels = self.results.isosurface_levels.clamp(1, 24);
        self.results.streamline_count = self.results.streamline_count.clamp(4, 150);
        self.results.streamline_max_steps = self.results.streamline_max_steps.clamp(20, 400);
        self.results.axisym_revolve_angle_deg = if self.results.axisym_revolve_angle_deg.is_finite() {
            self.results.axisym_revolve_angle_deg.clamp(15.0, 360.0)
        } else {
            270.0
        };
        self.results.axisym_revolve_segments = self.results.axisym_revolve_segments.clamp(8, 128);
        self.results.cut_line.samples = self.results.cut_line.samples.clamp(2, 1000);
        let trim_in_place = |s: &mut String| {
            let trimmed = s.trim();
            if trimmed.len() != s.len() {
                *s = trimmed.to_owned();
            }
        };
        let cap_display = |s: &mut String, max_chars: usize| {
            let trimmed = s.trim();
            if trimmed.chars().count() > max_chars {
                *s = trimmed.chars().take(max_chars).collect();
            } else if trimmed.len() != s.len() {
                *s = trimmed.to_owned();
            }
        };
        // Never silently truncate executable formulas (which can alter their meaning);
        // evaluators reject oversized expressions fail-closed.
        trim_in_place(&mut self.results.custom_expr);
        cap_display(&mut self.results.custom_expr_unit, 32);
        trim_in_place(&mut self.results.filter_expr);
        self.results.animation.sanitize();
        for c in &mut self.results.clip_arbitrary.point {
            trim_in_place(c);
        }
        for c in &mut self.results.clip_arbitrary.normal {
            trim_in_place(c);
        }
        for dv in &mut self.results.derived_values {
            cap_display(&mut dv.custom_unit, 32);
            if let Some(expr) = &mut dv.expression {
                trim_in_place(expr);
                if expr.is_empty() {
                    dv.expression = None;
                }
            }
            trim_in_place(&mut dv.filter_expr);
        }
        for ds in &mut self.results.datasets {
            match &mut ds.kind {
                DatasetKind::CutPlane { offset, arbitrary, .. } => {
                    *offset = if offset.is_finite() { offset.clamp(-1.0, 1.0) } else { 0.0 };
                    for c in &mut arbitrary.point {
                        trim_in_place(c);
                    }
                    for c in &mut arbitrary.normal {
                        trim_in_place(c);
                    }
                }
                DatasetKind::CutLine3D { cut_line, .. } => {
                    cut_line.samples = cut_line.samples.clamp(2, 1000);
                }
                _ => {}
            }
        }
        if let Some(tol) = self.study.elmer_nonlinear_tol {
            if !tol.is_finite() || tol <= 0.0 {
                self.study.elmer_nonlinear_tol = None;
            } else {
                self.study.elmer_nonlinear_tol = Some(tol.clamp(1e-15, 1.0));
            }
        }
        if let Some(max_iter) = self.study.elmer_nonlinear_max_iter {
            self.study.elmer_nonlinear_max_iter = Some(max_iter.clamp(1, 10_000));
        }
        self.study.elmer_mpi_procs = self.study.elmer_mpi_procs.clamp(1, 64);

        for ns in &mut self.named_selections {
            ns.resolved_ids.truncate(MAX_SELECTION_ENTITIES);
            if let SelectionRule::ExplicitEntities { entities } = &mut ns.rule {
                for eref in entities.iter_mut() {
                    let sig = &mut eref.signature;
                    let measure_bad = !sig.measure.is_finite() || sig.measure < 0.0;
                    let centroid_bad = !sig.centroid.iter().all(|v| v.is_finite());
                    let bmin_bad = !sig.bbox_min.iter().all(|v| v.is_finite());
                    let bmax_bad = !sig.bbox_max.iter().all(|v| v.is_finite());
                    let dir_bad = sig
                        .direction
                        .is_some_and(|d| !d.iter().all(|v| v.is_finite()));
                    if measure_bad || centroid_bad || bmin_bad || bmax_bad || dir_bad {
                        sig.invalid_geometry = true;
                        eref.entity_id = None;
                        if measure_bad {
                            sig.measure = 0.0;
                        }
                        for v in &mut sig.centroid {
                            if !v.is_finite() {
                                *v = 0.0;
                            }
                        }
                        for v in &mut sig.bbox_min {
                            if !v.is_finite() {
                                *v = 0.0;
                            }
                        }
                        for v in &mut sig.bbox_max {
                            if !v.is_finite() {
                                *v = 0.0;
                            }
                        }
                        if dir_bad {
                            sig.direction = None;
                        }
                        continue;
                    }
                    for i in 0..3 {
                        if sig.bbox_min[i] > sig.bbox_max[i] {
                            std::mem::swap(&mut sig.bbox_min[i], &mut sig.bbox_max[i]);
                        }
                    }
                    sig.direction = sig.direction.and_then(|d| {
                        let v = glam::DVec3::new(d[0], d[1], d[2]);
                        let len = v.length();
                        if len > 1e-12 && len.is_finite() {
                            let u = v / len;
                            Some([u.x, u.y, u.z])
                        } else {
                            None
                        }
                    });
                }
            }
        }
    }

    /// Resolve parameter values into a map.
    /// Built-in engineering template: steel cantilever beam harmonic frequency sweep (FRF).
    pub fn demo_cantilever_frf() -> Self {
        let mut p = Self::demo();
        p.name = "悬臂梁频域谐响应 (FRF)".into();
        p.physics.kind = PhysicsKind::SolidMechanics;
        p.study.kind = StudyKind::FrequencyDomain;
        p.study.freq_start_hz = "30".into();
        p.study.freq_end_hz = "140".into();
        p.study.freq_steps = 12;
        p.study.freq_log_scale = false;
        p.study.damping_alpha = "2.0".into();
        p.study.damping_beta = "1e-4".into();
        p.mesh.preset = MeshPreset::Coarser;
        p.mesh.element_order = ElementOrder::QuadraticP2;
        p.geometry = vec![GeometryFeature {
            name: "悬臂钢梁".into(),
            kind: GeometryKind::Box {
                width: "1.0".into(),
                depth: "0.1".into(),
                height: "0.1".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 6.min(p.materials.len().saturating_sub(1)),
        }];
        p.physics.solid.domain_sources = vec![DomainCondition {
            domain: 0,
            expression: "0, 0, 0".into(),
        }];
        // Box domain 0 boundary IDs: 1(-X), 2(+X), 3(-Y), 4(+Y), 5(-Z), 6(+Z)
        p.physics.solid.boundaries = vec![
            SolidBc {
                id: 1,
                boundary: 1,
                selection: None,
                kind: SolidBcKind::FixedConstraint,
                values: ["0".into(), "0".into(), "0".into()],
                mask: [true; 3],
                named_selection_id: None,
            },
            SolidBc {
                id: 2,
                boundary: 2,
                selection: None,
                kind: SolidBcKind::BoundaryLoad,
                values: ["0".into(), "0".into(), "-1e4".into()],
                mask: [true; 3],
                named_selection_id: None,
            },
        ];
        p
    }

    /// Built-in engineering template: 3D microchannel laminar Poiseuille flow.
    pub fn demo_poiseuille_channel() -> Self {
        let mut p = Self::demo();
        p.name = "微流道层流 (Poiseuille)".into();
        p.physics.kind = PhysicsKind::LaminarFlow;
        p.study.kind = StudyKind::Stationary;
        p.mesh.preset = MeshPreset::Normal;
        p.geometry = vec![GeometryFeature {
            name: "流体微通道".into(),
            kind: GeometryKind::Box {
                width: "0.2".into(),
                depth: "0.04".into(),
                height: "0.04".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        if let Some(m) = p.materials.get_mut(0) {
            m.name = "流体介质".into();
            m.rho = "1000".into();
            m.mu = "0.05".into();
            m.k = "0.6".into();
            m.cp = "4180".into();
        }
        p.physics.fluid.domain_sources = vec![DomainCondition {
            domain: 0,
            expression: "0, 0, 0".into(),
        }];
        p.physics.fluid.fluid_domains.clear();
        p.physics.fluid.boundaries = vec![
            FluidBc { id: 1, boundary: 1, selection: None, kind: FluidBcKind::Inlet, velocity: ["0.02".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
            FluidBc { id: 2, boundary: 2, selection: None, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
            FluidBc { id: 3, boundary: 3, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
            FluidBc { id: 4, boundary: 4, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
            FluidBc { id: 5, boundary: 5, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
            FluidBc { id: 6, boundary: 6, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
        ];
        p
    }

    /// Built-in engineering template: 2-domain heatsink Conjugate Heat Transfer (solid + fluid).
    pub fn demo_heatsink_cht() -> Self {
        let mut p = Self::demo();
        p.name = "散热基板共轭传热 (CHT)".into();
        p.physics.kind = PhysicsKind::ConjugateHeatTransfer;
        p.study.kind = StudyKind::Stationary;
        p.mesh.preset = MeshPreset::Normal;
        // Keep builtin Aluminum (index 1) intact for the substrate and append a dedicated coolant material.
        let al_idx = 1.min(p.materials.len().saturating_sub(1));
        let mut coolant = p.materials[0].clone();
        coolant.name = "冷却液 (水)".into();
        coolant.rho = "1000".into();
        coolant.mu = "0.05".into();
        coolant.k = "0.6".into();
        coolant.cp = "4180".into();
        let coolant_idx = p.materials.len();
        p.materials.push(coolant);
        p.geometry = vec![
            GeometryFeature {
                name: "发热铝基板".into(),
                kind: GeometryKind::Box {
                    width: "0.2".into(),
                    depth: "0.04".into(),
                    height: "0.02".into(),
                },
                position: ["0".into(), "0".into(), "-0.02".into()],
                material: al_idx,
            },
            GeometryFeature {
                name: "冷却流道".into(),
                kind: GeometryKind::Box {
                    width: "0.2".into(),
                    depth: "0.04".into(),
                    height: "0.04".into(),
                },
                position: ["0".into(), "0".into(), "0.01".into()],
                material: coolant_idx,
            },
        ];
        // Domain 1 is fluid, domain 0 is solid heatsink
        p.physics.fluid.fluid_domains = vec![1];
        p.physics.fluid.domain_sources = vec![
            DomainCondition { domain: 0, expression: "0, 0, 0".into() },
            DomainCondition { domain: 1, expression: "0, 0, 0".into() },
        ];
        // Domain 1 boundaries: 7(-X), 8(+X), 9(-Y), 10(+Y), 11(-Z), 12(+Z)
        p.physics.fluid.boundaries = vec![
            FluidBc { id: 1, boundary: 7, selection: None, kind: FluidBcKind::Inlet, velocity: ["0.03".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
            FluidBc { id: 2, boundary: 8, selection: None, kind: FluidBcKind::Outlet, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
            FluidBc { id: 3, boundary: 9, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
            FluidBc { id: 4, boundary: 10, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
            FluidBc { id: 5, boundary: 12, selection: None, kind: FluidBcKind::Wall, velocity: ["0".into(), "0".into(), "0".into()], pressure: "0".into(), named_selection_id: None },
        ];
        p.physics.heat.domain_sources = vec![
            DomainCondition { domain: 0, expression: "5e5".into() },
            DomainCondition { domain: 1, expression: "0".into() },
        ];
        p.physics.heat.boundaries = vec![
            HeatBc { id: 1, boundary: 7, selection: None, kind: HeatBcKind::Temperature, value: "293.15".into(), h: "10".into(), t_inf: "293.15".into(), named_selection_id: None },
        ];
        p
    }

    pub fn param_map(&self) -> HashMap<String, f64> {
        evaluate_parameters(&self.parameters).0
    }

    fn default_parameters() -> Vec<Parameter> {
        vec![
            Parameter { name: "L".into(), expression: "0.10".into(), description: "模型长度 (X 方向) [m]".into() },
            Parameter { name: "W".into(), expression: "0.06".into(), description: "模型宽度 (Y 方向) [m]".into() },
            Parameter { name: "H".into(), expression: "0.02".into(), description: "模型高度 (Z 方向) [m]".into() },
            Parameter { name: "Q0".into(), expression: "8e6".into(), description: "热源功率密度 [W/m³]".into() },
            Parameter { name: "Rq".into(), expression: "0.025".into(), description: "高斯热源特征半径 [m]".into() },
            Parameter { name: "h_conv".into(), expression: "15".into(), description: "表面对流换热系数 [W/(m²·K)]".into() },
            Parameter { name: "T_amb".into(), expression: "293.15".into(), description: "环境温度 [K]".into() },
            Parameter { name: "T_base".into(), expression: "293.15".into(), description: "底面固定温度 [K]".into() },
            Parameter { name: "k_al".into(), expression: "205".into(), description: "铝的导热系数 [W/(m·K)]".into() },
            Parameter { name: "rho0".into(), expression: "1e-6".into(), description: "体电荷密度 [C/m³]".into() },
            Parameter { name: "V0".into(), expression: "10".into(), description: "电极电势 [V]".into() },
        ]
    }

    fn default_functions() -> Vec<FunctionDef> {
        vec![FunctionDef::new("f", &["x"], "x^2*exp(-x^2)", "示例：单变量解析函数 f(x)")]
    }

    fn default_heat(domain_sources: Vec<DomainCondition>, boundaries: Vec<HeatBc>) -> HeatPhysics {
        HeatPhysics { domain_sources, boundaries, axisymmetric: false }
    }

    fn default_electro(
        domain_sources: Vec<DomainCondition>,
        boundaries: Vec<ElectroBc>,
    ) -> ElectroPhysics {
        ElectroPhysics { domain_sources, boundaries }
    }

    fn default_cut_line() -> CutLineDef {
        CutLineDef {
            start: ["-L/2".into(), "0".into(), "H".into()],
            end: ["L/2".into(), "0".into(), "H".into()],
            samples: 80,
        }
    }

    fn default_probe() -> ProbeDef {
        ProbeDef { name: "探针 1 · 顶面中心".into(), x: "0".into(), y: "0".into(), z: "H".into() }
    }

    /// A new, simple, solvable block model.
    pub fn blank() -> Self {
        let materials = builtin_materials();
        let mut p = Self {
            format: PROJECT_FORMAT.into(),
            version: PROJECT_VERSION,
            schema_version: PROJECT_SCHEMA_VERSION,
            name: "未命名模型".into(),
            parameters: Self::default_parameters(),
            functions: Self::default_functions(),
            variables: vec![VariableDef::new("T_max", "T_amb + 50", "示例：由参数推导出的温度上限 [K]")],
            coord_systems: vec![CoordSystem::new("csys1", "0", "0", "0", "0", "默认全局坐标系")],
            box_selections: Vec::new(),
            named_selections: Vec::new(),
            geometry: vec![GeometryFeature::box_feature("金属块", "L", "W", "H", 1)],
            geometry_finalization: GeometryFinalization::FormUnion,
            identity_pairs: Vec::new(),
            identity_pairs_initialized: true,
            materials,
            physics: PhysicsConfig {
                kind: PhysicsKind::HeatTransfer,
                heat: Self::default_heat(
                    vec![DomainCondition { domain: 0, expression: "Q0".into() }],
                    vec![],
                ),
                electro: Self::default_electro(
                    vec![DomainCondition { domain: 0, expression: "0".into() }],
                    vec![],
                ),
                current: CurrentPhysics {
                    domain_sources: vec![DomainCondition { domain: 0, expression: "0".into() }],
                    boundaries: vec![],
                },
                solid: SolidPhysics {
                    domain_sources: vec![DomainCondition { domain: 0, expression: "0, 0, 0".into() }],
                    boundaries: vec![],
                    ref_temperature: default_ref_temperature(),
                    ..SolidPhysics::default()
                },
                fluid: FluidPhysics::default(),
            },
            mesh: MeshSettings::default(),
            study: StudyConfig::default(),
            results: ResultsConfig {
                probes: vec![Self::default_probe()],
                cut_line: Self::default_cut_line(),
                ..ResultsConfig::default()
            },
            external: ExternalConfig::default(),
        };
        p.add_domain_defaults(0);
        p.results.ensure_defaults();
        p
    }

    /// Built-in one-click demo: aluminium heat-spreader block with a localised
    /// Gaussian heat source on top of a fixed-temperature base and convective
    /// cooling on the remaining faces.
    pub fn demo() -> Self {
        let materials = builtin_materials();
        let mut p = Self {
            format: PROJECT_FORMAT.into(),
            version: PROJECT_VERSION,
            schema_version: PROJECT_SCHEMA_VERSION,
            name: "演示：带局部热源与对流散热的 3D 金属散热块".into(),
            parameters: vec![
                Parameter { name: "L".into(), expression: "0.12".into(), description: "散热块长度 (X) [m]".into() },
                Parameter { name: "W".into(), expression: "0.08".into(), description: "散热块宽度 (Y) [m]".into() },
                Parameter { name: "H".into(), expression: "0.02".into(), description: "散热块高度 (Z) [m]".into() },
                Parameter { name: "Q0".into(), expression: "4.0e7".into(), description: "热源峰值功率密度 [W/m³]".into() },
                Parameter { name: "Rq".into(), expression: "0.016".into(), description: "高斯热源特征半径 [m]".into() },
                Parameter { name: "h_conv".into(), expression: "28".into(), description: "表面对流换热系数 [W/(m²·K)]".into() },
                Parameter { name: "T_amb".into(), expression: "293.15".into(), description: "环境温度 [K]".into() },
                Parameter { name: "T_base".into(), expression: "293.15".into(), description: "底面固定温度 [K]".into() },
                Parameter { name: "k_al".into(), expression: "205".into(), description: "铝的导热系数 [W/(m·K)]".into() },
                Parameter { name: "rho0".into(), expression: "1e-6".into(), description: "体电荷密度 [C/m³]".into() },
                Parameter { name: "V0".into(), expression: "10".into(), description: "电极电势 [V]".into() },
                Parameter { name: "k_T_amb".into(), expression: "k_T(T_amb)".into(), description: "演示：由自定义函数 k_T(T) 求得的导热系数 [W/(m·K)]".into() },
            ],
            functions: vec![
                FunctionDef::new("f", &["x"], "x^2*exp(-x^2)", "示例：单变量解析函数 f(x)"),
                FunctionDef::new("k_T", &["T"], "205 - 0.1*(T - 293.15)", "示例：随温度变化的导热系数 k(T) [W/(m·K)]"),
            ],
            variables: vec![
                VariableDef::new("T_max", "T_amb + 50", "示例：由参数推导出的温度上限 [K]"),
                VariableDef::new("Q_avg", "Q0/2", "示例：高斯热源的平均功率密度 [W/m³]"),
            ],
            coord_systems: vec![
                CoordSystem::new("csys1", "0", "0", "0", "0", "全局坐标系（原点在模型中心）"),
                CoordSystem::new("csys_diag", "0", "0", "0", "45", "示例：绕 Z 轴旋转 45° 的坐标系"),
            ],
            box_selections: vec![
                BoxSelectionDef {
                    name: "sel_bottom".into(),
                    min: ["-L/2", "-W/2", "-H/2"].map(String::from),
                    max: ["L/2", "W/2", "-H/2"].map(String::from),
                    kind: HeatBcKind::Temperature,
                    value: "T_base".into(),
                    h: "0".into(),
                    t_inf: "0".into(),
                },
            ],
            named_selections: Vec::new(),
            geometry: vec![GeometryFeature::box_feature("散热块 (铝)", "L", "W", "H", 1)],
            geometry_finalization: GeometryFinalization::FormUnion,
            identity_pairs: Vec::new(),
            identity_pairs_initialized: true,
            materials,
            physics: PhysicsConfig {
                kind: PhysicsKind::HeatTransfer,
                heat: Self::default_heat(
                    vec![DomainCondition {
                        domain: 0,
                        expression: "Q0*exp(-(x^2+y^2)/(2*Rq^2))".into(),
                    }],
                    vec![],
                ),
                electro: Self::default_electro(
                    vec![DomainCondition { domain: 0, expression: "0".into() }],
                    vec![],
                ),
                current: CurrentPhysics {
                    domain_sources: vec![DomainCondition { domain: 0, expression: "0".into() }],
                    boundaries: vec![],
                },
                solid: SolidPhysics {
                    domain_sources: vec![DomainCondition { domain: 0, expression: "0, 0, 0".into() }],
                    boundaries: vec![],
                    ref_temperature: default_ref_temperature(),
                    ..SolidPhysics::default()
                },
                fluid: FluidPhysics::default(),
            },
            mesh: MeshSettings::default(),
            study: StudyConfig::default(),
            results: ResultsConfig {
                probes: vec![Self::default_probe()],
                cut_line: Self::default_cut_line(),
                ..ResultsConfig::default()
            },
            external: ExternalConfig::default(),
        };
        p.add_domain_defaults(0);
        p.results.ensure_defaults();
        p
    }

    pub fn next_bc_id(&self) -> u32 {
        let mut max_id = 0;
        for b in &self.physics.heat.boundaries {
            max_id = max_id.max(b.id);
        }
        for b in &self.physics.electro.boundaries {
            max_id = max_id.max(b.id);
        }
        for b in &self.physics.current.boundaries {
            max_id = max_id.max(b.id);
        }
        for b in &self.physics.solid.boundaries {
            max_id = max_id.max(b.id);
        }
        for b in &self.physics.fluid.boundaries {
            max_id = max_id.max(b.id);
        }
        max_id.saturating_add(1)
    }

    /// Append sensible default boundary conditions for a domain (boundary ids
    /// `domain*6+1 ..= domain*6+6`, bins -X,+X,-Y,+Y,-Z,+Z).
    pub fn add_domain_defaults(&mut self, domain: usize) {
        let base = (domain as u32) * 6;
        // Heat: bottom fixed temperature, everything else convective cooling.
        for bin in 0..6u32 {
            let boundary = base + bin + 1;
            let bc = if bin == 4 {
                HeatBc {
                    id: 0,
                    boundary,
                    kind: HeatBcKind::Temperature,
                    value: "T_base".into(),
                    h: "h_conv".into(),
                    t_inf: "T_amb".into(),
                    selection: None,
                    named_selection_id: None,
                }
            } else {
                HeatBc {
                    id: 0,
                    boundary,
                    kind: HeatBcKind::Convection,
                    value: "0".into(),
                    h: "h_conv".into(),
                    t_inf: "T_amb".into(),
                    selection: None,
                    named_selection_id: None,
                }
            };
            let id = self.next_bc_id();
            let mut bc = bc;
            bc.id = id;
            self.physics.heat.boundaries.push(bc);
        }
        // Electrostatics: ground on -X, potential on +X, neutral elsewhere.
        for (bin, kind, value) in [(0u32, ElectroBcKind::Ground, "0"), (1, ElectroBcKind::Potential, "V0")] {
            let id = self.next_bc_id();
            self.physics.electro.boundaries.push(ElectroBc {
                id,
                boundary: base + bin + 1,
                kind,
                value: value.into(),
                selection: None,
                named_selection_id: None,
            });
        }
        // Electric Currents: ground on -X, potential on +X, insulated elsewhere.
        for (bin, kind, value) in [(0u32, CurrentBcKind::Ground, "0"), (1, CurrentBcKind::Potential, "V0")] {
            let id = self.next_bc_id();
            self.physics.current.boundaries.push(CurrentBc {
                id,
                boundary: base + bin + 1,
                kind,
                value: value.into(),
                selection: None,
                named_selection_id: None,
            });
        }
        // Solid Mechanics: fixed constraint on -X, downward traction on +X (cantilever default).
        let id_fix = self.next_bc_id();
        self.physics.solid.boundaries.push(SolidBc {
            id: id_fix,
            boundary: base + 1,
            kind: SolidBcKind::FixedConstraint,
            values: ["0".into(), "0".into(), "0".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        });
        let id_load = self.next_bc_id();
        self.physics.solid.boundaries.push(SolidBc {
            id: id_load,
            boundary: base + 2,
            kind: SolidBcKind::BoundaryLoad,
            values: ["0".into(), "0".into(), "-1e6".into()],
            mask: [true, true, true],
            selection: None,
            named_selection_id: None,
        });
        // Laminar Flow: velocity inlet on -X, pressure outlet on +X, no-slip walls elsewhere.
        let id_in = self.next_bc_id();
        self.physics.fluid.boundaries.push(FluidBc {
            id: id_in,
            boundary: base + 1,
            kind: FluidBcKind::Inlet,
            velocity: ["0.05".into(), "0".into(), "0".into()],
            pressure: "0".into(),
            selection: None,
            named_selection_id: None,
        });
        let id_out = self.next_bc_id();
        self.physics.fluid.boundaries.push(FluidBc {
            id: id_out,
            boundary: base + 2,
            kind: FluidBcKind::Outlet,
            velocity: ["0".into(), "0".into(), "0".into()],
            pressure: "0".into(),
            selection: None,
            named_selection_id: None,
        });
        self.ensure_domain_conditions(domain + 1);
    }

    pub fn ensure_domain_conditions(&mut self, domains: usize) {
        for d in 0..domains {
            if !self.physics.heat.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.heat.domain_sources.push(DomainCondition { domain: d, expression: "0".into() });
            }
            if !self.physics.electro.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.electro.domain_sources.push(DomainCondition { domain: d, expression: "0".into() });
            }
            if !self.physics.current.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.current.domain_sources.push(DomainCondition { domain: d, expression: "0".into() });
            }
            if !self.physics.solid.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.solid.domain_sources.push(DomainCondition { domain: d, expression: "0, 0, 0".into() });
            }
            if !self.physics.fluid.domain_sources.iter().any(|c| c.domain == d) {
                self.physics.fluid.domain_sources.push(DomainCondition { domain: d, expression: "0, 0, 0".into() });
            }
        }
        self.physics.heat.domain_sources.retain(|c| c.domain < domains);
        self.physics.electro.domain_sources.retain(|c| c.domain < domains);
        self.physics.current.domain_sources.retain(|c| c.domain < domains);
        self.physics.solid.domain_sources.retain(|c| c.domain < domains);
        self.physics.fluid.domain_sources.retain(|c| c.domain < domains);
    }

    /// Remove boundary conditions and domain conditions belonging to a removed
    /// geometry feature, shifting later domains down by one.
    pub fn remove_domain(&mut self, removed: usize) {
        let base = (removed as u32) * 6;
        let lo = base + 1;
        let hi = base + 6;
        let is_bound = |ns_id: &Option<String>| {
            ns_id.as_deref().map(str::trim).is_some_and(|s| !s.is_empty())
        };
        self.physics
            .heat
            .boundaries
            .retain(|b| is_bound(&b.named_selection_id) || b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.heat.boundaries {
            if !is_bound(&b.named_selection_id) && b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.physics
            .electro
            .boundaries
            .retain(|b| is_bound(&b.named_selection_id) || b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.electro.boundaries {
            if !is_bound(&b.named_selection_id) && b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.physics
            .current
            .boundaries
            .retain(|b| is_bound(&b.named_selection_id) || b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.current.boundaries {
            if !is_bound(&b.named_selection_id) && b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.physics
            .solid
            .boundaries
            .retain(|b| is_bound(&b.named_selection_id) || b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.solid.boundaries {
            if !is_bound(&b.named_selection_id) && b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.physics
            .fluid
            .boundaries
            .retain(|b| is_bound(&b.named_selection_id) || b.boundary < lo || b.boundary > hi);
        for b in &mut self.physics.fluid.boundaries {
            if !is_bound(&b.named_selection_id) && b.boundary > hi {
                b.boundary -= 6;
            }
        }
        self.results.derived_values.retain(|dv| {
            let domain_removed = dv.kind.is_volume() && dv.domain == Some(removed);
            let boundary_removed =
                dv.kind.is_surface() && dv.boundary.is_some_and(|bid| bid >= lo && bid <= hi);
            !domain_removed && !boundary_removed
        });
        for dv in &mut self.results.derived_values {
            if let Some(d) = dv.domain {
                if d == removed {
                    dv.domain = None;
                } else if d > removed {
                    dv.domain = Some(d - 1);
                }
            }
            if let Some(bid) = dv.boundary {
                if bid >= lo && bid <= hi {
                    dv.boundary = None;
                } else if bid > hi {
                    dv.boundary = Some(bid - 6);
                }
            }
        }
        for conds in [
            &mut self.physics.heat.domain_sources,
            &mut self.physics.electro.domain_sources,
            &mut self.physics.current.domain_sources,
            &mut self.physics.solid.domain_sources,
            &mut self.physics.fluid.domain_sources,
        ] {
            conds.retain(|c| c.domain != removed);
            for c in conds.iter_mut() {
                if c.domain > removed {
                    c.domain -= 1;
                }
            }
        }
        self.physics.fluid.fluid_domains.retain(|&d| d != removed);
        for d in &mut self.physics.fluid.fluid_domains {
            if *d > removed {
                *d -= 1;
            }
        }
        self.mesh.domain_size_factors.retain(|(d, _)| *d != removed);
        for (d, _) in &mut self.mesh.domain_size_factors {
            if *d > removed {
                *d -= 1;
            }
        }
        self.identity_pairs.retain(|p| p.domain_a != removed && p.domain_b != removed);
        for p in &mut self.identity_pairs {
            if p.domain_a > removed {
                p.domain_a -= 1;
            }
            if p.domain_b > removed {
                p.domain_b -= 1;
            }
            for b in p.source_boundaries.iter_mut().chain(p.destination_boundaries.iter_mut()) {
                if *b > hi {
                    *b -= 6;
                }
            }
            let (lo_d, hi_d) = if p.domain_a <= p.domain_b {
                (p.domain_a, p.domain_b)
            } else {
                (p.domain_b, p.domain_a)
            };
            p.key = format!("{lo_d}|{hi_d}");
        }
    }

    /// Synchronize `project.identity_pairs` with newly detected assembly contact pairs,
    /// preserving each pair's `enabled` state and custom name when the domain-pair key matches.
    pub fn sync_identity_pairs(&mut self, detected: Vec<IdentityPair>) {
        if self.geometry_finalization != GeometryFinalization::FormAssembly {
            self.identity_pairs.clear();
            return;
        }
        let prev = std::mem::take(&mut self.identity_pairs);
        self.identity_pairs = detected
            .into_iter()
            .map(|mut p| {
                if let Some(old) = prev.iter().find(|o| {
                    (!o.key.is_empty() && o.key == p.key)
                        || (o.domain_a == p.domain_a && o.domain_b == p.domain_b)
                }) {
                    p.enabled = old.enabled;
                    if !old.name.trim().is_empty() {
                        p.name = old.name.clone();
                    }
                    p.thermal_conductance = old.thermal_conductance.clone();
                    p.contact_stiffness = old.contact_stiffness.clone();
                }
                p
            })
            .collect();
    }

    /// Return the active (enabled) identity pairs for solving / Elmer export, applying any
    /// `project.identity_pairs` enabled/disabled overrides onto `mesh_pairs`.
    pub fn active_identity_pairs(&self, mesh_pairs: &[IdentityPair]) -> Vec<IdentityPair> {
        if self.geometry_finalization != GeometryFinalization::FormAssembly {
            return Vec::new();
        }
        let default_en = self.identity_pairs_initialized;
        mesh_pairs
            .iter()
            .filter_map(|mp| {
                let matched = self.identity_pairs.iter().find(|pp| {
                    (!pp.key.is_empty() && pp.key == mp.key)
                        || (pp.domain_a == mp.domain_a && pp.domain_b == mp.domain_b)
                });
                let enabled = matched
                    .map(|pp| pp.enabled)
                    .unwrap_or(default_en && mp.enabled);
                if enabled && !mp.source_boundaries.is_empty() && !mp.destination_boundaries.is_empty() {
                    let mut p = mp.clone();
                    p.enabled = true;
                    if let Some(pp) = matched {
                        p.thermal_conductance = pp.thermal_conductance.clone();
                        p.contact_stiffness = pp.contact_stiffness.clone();
                    }
                    Some(p)
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn domain_condition_expr(&self, physics: PhysicsKind, domain: usize) -> &str {
        let list = match physics {
            PhysicsKind::HeatTransfer
            | PhysicsKind::JouleHeating
            | PhysicsKind::ConjugateHeatTransfer => &self.physics.heat.domain_sources,
            PhysicsKind::Electrostatics => &self.physics.electro.domain_sources,
            PhysicsKind::ElectricCurrents => &self.physics.current.domain_sources,
            PhysicsKind::SolidMechanics
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress => &self.physics.solid.domain_sources,
            PhysicsKind::LaminarFlow => &self.physics.fluid.domain_sources,
        };
        list.iter()
            .find(|c| c.domain == domain)
            .map(|c| c.expression.as_str())
            .unwrap_or(if physics.is_structural() || physics == PhysicsKind::LaminarFlow {
                "0, 0, 0"
            } else {
                "0"
            })
    }

    pub fn set_domain_condition(&mut self, physics: PhysicsKind, domain: usize, expr: String) {
        let list = match physics {
            PhysicsKind::HeatTransfer
            | PhysicsKind::JouleHeating
            | PhysicsKind::ConjugateHeatTransfer => &mut self.physics.heat.domain_sources,
            PhysicsKind::Electrostatics => &mut self.physics.electro.domain_sources,
            PhysicsKind::ElectricCurrents => &mut self.physics.current.domain_sources,
            PhysicsKind::SolidMechanics
            | PhysicsKind::ThermalStress
            | PhysicsKind::ElectroThermalStress => &mut self.physics.solid.domain_sources,
            PhysicsKind::LaminarFlow => &mut self.physics.fluid.domain_sources,
        };
        if let Some(c) = list.iter_mut().find(|c| c.domain == domain) {
            c.expression = expr;
        } else {
            list.push(DomainCondition { domain, expression: expr });
        }
    }
}

fn validate_surface_named_selection<'a>(
    physics_label: &str,
    bc_id: u32,
    ns_id: &str,
    named_selections: &'a [NamedSelection],
) -> Result<&'a NamedSelection, String> {
    let Some(ns) = named_selections.iter().find(|n| n.id == ns_id) else {
        return Err(format!(
            "{physics_label}边界条件 #{bc_id} 引用的命名选择集 '{ns_id}' 不存在"
        ));
    };
    if ns.dim != crate::topology::EntityDim::Face {
        return Err(format!(
            "{physics_label}边界条件 #{bc_id} 引用的命名选择集「{}」维度为 {}，表面边界条件需要面 (2D) 选择集",
            ns.name,
            ns.dim.label()
        ));
    }
    if ns.status != crate::topology::RebindStatus::Resolved {
        let diag = ns.status_message.as_deref().unwrap_or("无详细诊断");
        return Err(format!(
            "{physics_label}边界条件 #{bc_id} 引用的命名选择集「{}」状态为 {}（{diag}），已阻止静默使用错误边界",
            ns.name,
            ns.status.label()
        ));
    }
    if ns.resolved_ids.is_empty() {
        return Err(format!(
            "{physics_label}边界条件 #{bc_id} 引用的命名选择集「{}」未解析到任何边界实体",
            ns.name
        ));
    }
    Ok(ns)
}

fn expand_bc_list<T: Clone>(
    physics_label: &str,
    list: &[T],
    named_selections: &[NamedSelection],
    next_id: &mut u32,
    get_meta: impl Fn(&T) -> (u32, Option<&str>),
    set_meta: impl Fn(&mut T, u32, u32),
) -> Result<Vec<T>, String> {
    let mut out = Vec::with_capacity(list.len());
    for bc in list {
        let (bc_id, ns_id_opt) = get_meta(bc);
        let Some(ns_id) = ns_id_opt.map(str::trim).filter(|s| !s.is_empty()) else {
            out.push(bc.clone());
            continue;
        };
        let ns = validate_surface_named_selection(physics_label, bc_id, ns_id, named_selections)?;
        for (i, &bid) in ns.resolved_ids.iter().enumerate() {
            let mut copy = bc.clone();
            let copy_id = if i == 0 {
                bc_id
            } else {
                let id = *next_id;
                *next_id = next_id
                    .checked_add(1)
                    .ok_or_else(|| format!("{physics_label} 边界条件展开时 ID 超出 u32 上限"))?;
                id
            };
            set_meta(&mut copy, copy_id, bid);
            out.push(copy);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod schema_tests {
    use super::*;

    #[test]
    fn from_json_loads_minimal_legacy_schema_and_migrates() {
        let legacy = format!(
            r#"{{
                "format": "{PROJECT_FORMAT}",
                "version": 1,
                "name": "LegacyModel",
                "materials": [{{
                    "name": "Copper",
                    "k": "400",
                    "rho": "8960",
                    "cp": "385",
                    "eps_r": "1",
                    "sigma": "5.96e7"
                }}]
            }}"#
        );
        let p = Project::from_json(&legacy).expect("minimal legacy JSON should load cleanly");
        assert_eq!(p.schema_version, PROJECT_SCHEMA_VERSION);
        assert_eq!(p.name, "LegacyModel");
        assert_eq!(p.mesh.preset, MeshPreset::Normal);
        assert_eq!(p.study.kind, StudyKind::Stationary);
        assert_eq!(p.physics.kind, PhysicsKind::HeatTransfer);
        assert!(!p.results.datasets.is_empty(), "results defaults should be populated");
        let empty_params = std::collections::HashMap::new();
        for expr in p.results.cut_line.start.iter().chain(p.results.cut_line.end.iter()) {
            assert!(crate::expr::eval(expr, &empty_params).is_ok(), "migrated cut_line expr `{expr}` should not depend on undefined parameters");
        }
    }

    #[test]
    fn from_json_rejects_unsupported_future_schema_version() {
        let future = format!(
            r#"{{
                "format": "{PROJECT_FORMAT}",
                "version": 1,
                "schema_version": {},
                "name": "FutureModel",
                "physics": {{ "kind": "FuturePhysicsV3" }},
                "materials": []
            }}"#,
            PROJECT_SCHEMA_VERSION + 10
        );
        let err = Project::from_json(&future).expect_err("future schema_version must be rejected");
        assert!(err.contains("schema_version"), "expected upgrade guidance, got: {err}");
    }

    #[test]
    fn from_json_sanitizes_untrusted_extreme_floats_and_counts() {
        let mut p = Project::demo();
        p.results.datasets.push(DatasetDef {
            id: "ds_cut".into(),
            name: "Cut".into(),
            kind: DatasetKind::CutPlane {
                source: "ds1".into(),
                axis: ClipAxis::X,
                offset: 0.0,
                mode: CutPlaneMode::Orthogonal,
                arbitrary: ArbitraryPlaneDef::default(),
            },
        });
        let mut v: serde_json::Value = serde_json::to_value(&p).unwrap();
        v["mesh"]["amr_max_passes"] = serde_json::json!(999);
        v["mesh"]["amr_refine_fraction"] = serde_json::json!(1e300);
        v["mesh"]["feature_angle_deg"] = serde_json::json!(9999.0);
        v["results"]["clip_offset"] = serde_json::json!(1e39);
        v["results"]["arrow_scale"] = serde_json::json!(1e39);
        v["results"]["arrow_max_count"] = serde_json::json!(9_999_999);
        v["results"]["deform_scale"] = serde_json::json!(1e39);
        v["results"]["isosurface_levels"] = serde_json::json!(999_999);
        v["results"]["streamline_count"] = serde_json::json!(999_999);
        v["results"]["streamline_max_steps"] = serde_json::json!(999_999);
        v["results"]["axisym_revolve_angle_deg"] = serde_json::json!(1e39);
        v["results"]["axisym_revolve_segments"] = serde_json::json!(999_999);
        v["results"]["cut_line"]["samples"] = serde_json::json!(999_999);
        if let Some(arr) = v["results"]["datasets"].as_array_mut() {
            if let Some(last) = arr.last_mut() {
                last["kind"]["CutPlane"]["offset"] = serde_json::json!(1e39);
            }
        }
        let loaded = Project::from_json(&v.to_string()).unwrap();
        assert_eq!(loaded.mesh.amr_max_passes, 3);
        assert!((loaded.mesh.amr_refine_fraction - 0.6).abs() < 1e-12);
        assert!((loaded.mesh.feature_angle_deg - 89.0).abs() < 1e-12);
        assert_eq!(loaded.results.clip_offset, 0.0);
        assert_eq!(loaded.results.arrow_scale, 1.0);
        assert_eq!(loaded.results.arrow_max_count, 4000);
        assert_eq!(loaded.results.deform_scale, 0.0);
        assert_eq!(loaded.results.isosurface_levels, 24);
        assert_eq!(loaded.results.streamline_count, 150);
        assert_eq!(loaded.results.streamline_max_steps, 400);
        assert_eq!(loaded.results.axisym_revolve_angle_deg, 270.0);
        assert_eq!(loaded.results.axisym_revolve_segments, 128);
        assert_eq!(loaded.results.cut_line.samples, 1000);
        let cut_ds = loaded.results.datasets.iter().find(|d| d.id == "ds_cut").unwrap();
        match cut_ds.kind {
            DatasetKind::CutPlane { offset, .. } => assert_eq!(offset, 0.0),
            _ => panic!("expected CutPlane"),
        }

        // Imported mesh containing non-finite vertices (e.g. 1e39 -> f32::INFINITY) must be rejected
        let mut p_imp = Project::demo();
        p_imp.geometry = vec![GeometryFeature {
            name: "bad_imp".into(),
            kind: GeometryKind::Imported {
                source: "bad.stl".into(),
                triangles: vec![[[f32::INFINITY, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
                scale: "1".into(),
            },
            position: ["0".into(), "0".into(), "0".into()],
            material: 0,
        }];
        let params = p_imp.param_map();
        let err = crate::geometry::resolve_features(&p_imp, &params).unwrap_err();
        assert!(err.contains("非有限"), "expected non-finite imported vertex error, got: {err}");
    }

    #[test]
    fn named_selection_bc_matches_explicit_fem_solution_and_fails_closed() {
        use crate::fem::solve_case;
        use crate::geometry::resolve_features;
        use crate::mesh::generate_mesh;
        use crate::topology::{EntityDim, EntityRef, RebindStatus};
        use std::sync::atomic::AtomicBool;

        // Baseline explicit-boundary project
        let mut p_explicit = Project::demo();
        p_explicit.physics.kind = PhysicsKind::HeatTransfer;
        p_explicit.mesh.preset = MeshPreset::ExtremelyCoarse;
        let params = p_explicit.param_map();
        let features = resolve_features(&p_explicit, &params).unwrap();
        let mesh = generate_mesh(&p_explicit, &params).unwrap();
        assert!(p_explicit.physics.heat.boundaries.len() >= 2);
        let cancel = AtomicBool::new(false);
        let (res_explicit, _, _) =
            solve_case(&p_explicit, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();

        // Bind each HeatBc to a NamedSelection created from mesh.topology
        let mut p_ns = p_explicit.clone();
        p_ns.named_selections.clear();
        for bc in &mut p_ns.physics.heat.boundaries {
            let bid = bc.boundary;
            let ent = mesh
                .topology
                .entity(EntityDim::Face, bid)
                .expect("face entity should exist in topology");
            let ns_id = format!("ns_face_{bid}");
            p_ns.named_selections.push(NamedSelection {
                id: ns_id.clone(),
                name: format!("Face_{bid}"),
                dim: EntityDim::Face,
                rule: SelectionRule::ExplicitEntities {
                    entities: vec![EntityRef {
                        entity_id: Some(ent.id),
                        signature: ent.signature.clone(),
                    }],
                },
                resolved_ids: Vec::new(),
                status: RebindStatus::Unresolved,
                status_message: None,
            });
            // Intentionally set wrong explicit boundary id to prove NS resolution takes over
            bc.boundary = 9999;
            bc.named_selection_id = Some(ns_id);
        }

        let (res_ns, _, _) =
            solve_case(&p_ns, &params, &mesh, &features, &cancel, &mut |_, _, _| {}).unwrap();
        assert_eq!(res_explicit.values.len(), res_ns.values.len());
        let max_diff = res_explicit
            .values
            .iter()
            .zip(res_ns.values.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-10,
            "NamedSelection BC solution must match explicit BC solution, max_diff={max_diff}"
        );

        // Missing NamedSelection ID must fail closed
        let mut p_missing = p_ns.clone();
        p_missing.physics.heat.boundaries[0].named_selection_id = Some("ns_does_not_exist".into());
        let err = solve_case(&p_missing, &params, &mesh, &features, &cancel, &mut |_, _, _| {})
            .unwrap_err();
        assert!(err.contains("不存在"), "expected missing NS error, got: {err}");

        // Wrong-dimension NamedSelection (Domain bound to surface HeatBc) must fail closed
        let mut p_wrong_dim = p_ns.clone();
        let dom_ent = &mesh.topology.domains[0];
        p_wrong_dim.named_selections.push(NamedSelection {
            id: "ns_dom_wrong".into(),
            name: "WrongDimDomain".into(),
            dim: EntityDim::Domain,
            rule: SelectionRule::ExplicitEntities {
                entities: vec![EntityRef {
                    entity_id: Some(dom_ent.id),
                    signature: dom_ent.signature.clone(),
                }],
            },
            resolved_ids: Vec::new(),
            status: RebindStatus::Unresolved,
            status_message: None,
        });
        p_wrong_dim.physics.heat.boundaries[0].named_selection_id = Some("ns_dom_wrong".into());
        let err = solve_case(&p_wrong_dim, &params, &mesh, &features, &cancel, &mut |_, _, _| {})
            .unwrap_err();
        assert!(err.contains("维度为"), "expected wrong-dimension error, got: {err}");

        // Unresolved NamedSelection (empty/far-away bounding box) must fail closed
        let mut p_unres = p_ns.clone();
        p_unres.named_selections.push(NamedSelection {
            id: "ns_far_box".into(),
            name: "FarBox".into(),
            dim: EntityDim::Face,
            rule: SelectionRule::BoundingBox {
                min: ["100".into(), "100".into(), "100".into()],
                max: ["101".into(), "101".into(), "101".into()],
            },
            resolved_ids: Vec::new(),
            status: RebindStatus::Unresolved,
            status_message: None,
        });
        p_unres.physics.heat.boundaries[0].named_selection_id = Some("ns_far_box".into());
        let err = solve_case(&p_unres, &params, &mesh, &features, &cancel, &mut |_, _, _| {})
            .unwrap_err();
        assert!(err.contains("未解析"), "expected unresolved error, got: {err}");

        // External exporter (Elmer SIF) must also fail closed on unresolved NamedSelection
        let elmer_opts = crate::sif::ElmerExportOptions::default();
        let err = crate::sif::build_sif_text_with_options(&p_unres, &params, &mesh, &elmer_opts)
            .unwrap_err();
        assert!(err.contains("未解析"), "expected Elmer SIF unresolved error, got: {err}");

        // Round-trip JSON with named_selection_id preserves binding
        let json = p_ns.to_json().unwrap();
        let reloaded = Project::from_json(&json).unwrap();
        assert!(reloaded.physics.heat.boundaries[0].named_selection_id.is_some());
    }

    #[test]
    fn test_sync_native_group_selections_idempotent() {
        let msh = r#"$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
2
2 20 "InletFace"
3 10 "SolidBody"
$EndPhysicalNames
$Entities
0 0 1 1
1 0 0 0 1 1 1 1 20 0
1 0 0 0 1 1 1 1 10 0
$EndEntities
$Nodes
1 4 1 4
3 1 0 4
1
2
3
4
0 0 0
1 0 0
0 1 0
0 0 1
$EndNodes
$Elements
2 5 1 5
2 1 2 4
1 1 2 3
2 1 2 4
3 1 3 4
4 2 3 4
3 1 4 1
5 1 2 3 4
$EndElements
"#;
        let mesh = crate::mesh_import::parse_gmsh_msh(msh, MeshPreset::Coarser, 35.0)
            .expect("parse msh4");
        let mut p = Project::demo();
        p.named_selections.clear();
        p.sync_native_group_selections(&mesh.topology);
        let first_count = p.named_selections.len();
        assert!(first_count >= 2, "expected native volume and surface selections, got {first_count}");
        assert!(p.named_selections.iter().any(|n| n.name == "SolidBody"));
        assert!(p.named_selections.iter().any(|n| n.name == "InletFace"));

        // Calling again must be idempotent
        p.sync_native_group_selections(&mesh.topology);
        assert_eq!(p.named_selections.len(), first_count);

        // Must never exceed MAX_NAMED_SELECTIONS
        let mut p_full = Project::demo();
        p_full.named_selections = (0..MAX_NAMED_SELECTIONS)
            .map(|i| NamedSelection {
                id: format!("existing_{i}"),
                name: format!("E_{i}"),
                dim: crate::topology::EntityDim::Face,
                rule: SelectionRule::NativeGroup { tag: Some(i as i64 + 1000), name: format!("E_{i}") },
                resolved_ids: Vec::new(),
                status: crate::topology::RebindStatus::Unresolved,
                status_message: None,
            })
            .collect();
        p_full.sync_native_group_selections(&mesh.topology);
        assert_eq!(p_full.named_selections.len(), MAX_NAMED_SELECTIONS);
    }

    #[test]
    fn next_named_selection_id_handles_usize_max_without_hanging() {
        let mut p = Project::demo();
        p.named_selections.push(NamedSelection {
            id: format!("ns_{}", usize::MAX),
            name: "Extreme".into(),
            dim: crate::topology::EntityDim::Face,
            rule: SelectionRule::ExplicitEntities { entities: Vec::new() },
            resolved_ids: Vec::new(),
            status: crate::topology::RebindStatus::Unresolved,
            status_message: None,
        });
        let next = p.next_named_selection_id();
        assert_eq!(next, "ns_1", "must wrap to first free slot instead of hanging on usize::MAX");
    }

    #[test]
    fn remove_domain_preserves_named_selection_bound_bcs() {
        let mut p = Project::demo();
        p.add_domain_defaults(1);
        p.physics.heat.boundaries.push(HeatBc {
            id: 999,
            boundary: 1, // placeholder lies in removed domain 0 range 1..=6
            kind: HeatBcKind::Temperature,
            value: "400".into(),
            h: "10".into(),
            t_inf: "293.15".into(),
            selection: None,
            named_selection_id: Some("ns_domain_b".into()),
        });
        p.remove_domain(0);
        let kept = p
            .physics
            .heat
            .boundaries
            .iter()
            .find(|b| b.id == 999)
            .expect("bound BC must survive removal of unrelated domain");
        assert_eq!(kept.named_selection_id.as_deref(), Some("ns_domain_b"));
        assert_eq!(kept.boundary, 1, "bound BC placeholder boundary must not be shifted");
    }

    #[test]
    fn next_named_selection_id_never_reuses_id_referenced_by_bc() {
        let mut p = Project::demo();
        p.named_selections.clear();
        p.physics.heat.boundaries[0].named_selection_id = Some("ns_1".into());
        let next = p.next_named_selection_id();
        assert_ne!(next, "ns_1", "must not reuse ID still referenced by a physics BC");
        assert_eq!(next, "ns_2");
    }

        #[test]
        fn sync_native_group_selections_does_not_hijack_dangling_bc_id() {
            let mut project = Project::demo_heatsink_cht();
            project.named_selections.clear();
            project.physics.heat.boundaries = vec![HeatBc {
                id: 1,
                boundary: 1,
                kind: HeatBcKind::Temperature,
                value: "350".into(),
                h: "10".into(),
                t_inf: "300".into(),
                selection: None,
                named_selection_id: Some("ns_native_surf_20".into()),
            }];
            let mut topo = crate::topology::TopologyTable::default();
            topo.faces.push(crate::topology::PersistentEntity {
                id: 1,
                dim: crate::topology::EntityDim::Face,
                name: "Outlet".into(),
                signature: crate::topology::GeometricSignature {
                    dim: crate::topology::EntityDim::Face,
                    measure: 1.0,
                    centroid: [0.0, 0.0, 0.0],
                    direction: Some([0.0, 0.0, 1.0]),
                    bbox_min: [0.0, 0.0, 0.0],
                    bbox_max: [1.0, 1.0, 0.0],
                    native_tag: Some(20),
                    native_name: Some("Outlet".into()),
                    invalid_geometry: false,
                },
                members: vec![0],
            });
            project.sync_native_group_selections(&topo);
            assert_eq!(project.named_selections.len(), 1);
            assert_ne!(
                project.named_selections[0].id, "ns_native_surf_20",
                "dangling BC reference must not be silently hijacked by newly synced native group"
            );
            assert_eq!(project.named_selections[0].name, "Outlet");
            // Calling sync again must remain idempotent via existing_keys.
            project.sync_native_group_selections(&topo);
            assert_eq!(project.named_selections.len(), 1);
        }


    #[test]
    fn local_size_rules_and_curvature_serde_validation_and_sanitization() {
        let mut p = Project::blank();
        p.named_selections.push(NamedSelection {
            id: "ns_hot_face".into(),
            name: "HotFace".into(),
            dim: crate::topology::EntityDim::Face,
            rule: SelectionRule::BoundingBox {
                min: ["-0.1".into(), "-0.1".into(), "-0.1".into()],
                max: ["0.0".into(), "0.1".into(), "0.1".into()],
            },
            resolved_ids: Vec::new(),
            status: crate::topology::RebindStatus::Unresolved,
            status_message: None,
        });
        p.mesh.local_size_rules.push(LocalSizeRule {
            id: "lsr_1".into(),
            name: "FaceRefine".into(),
            enabled: true,
            target: LocalSizeTarget::Entity {
                dim: crate::topology::EntityDim::Face,
                entity_id: 1,
            },
            h_min: 0.004,
            dist_max: 0.025,
        });
        p.mesh.local_size_rules.push(LocalSizeRule {
            id: "lsr_2".into(),
            name: "NsRefine".into(),
            enabled: true,
            target: LocalSizeTarget::NamedSelection {
                selection_id: "ns_hot_face".into(),
            },
            h_min: 0.003,
            dist_max: 0.02,
        });
        p.mesh.curvature_refinement = CurvatureRefinement {
            enabled: true,
            elements_per_2pi: 24,
            min_size: 0.0015,
        };
        assert!(p.mesh.validate_local_sizing(&p.named_selections).is_ok());
        assert_eq!(p.mesh.smallest_active_size_floor(), Some(0.0015));

        // JSON round-trip
        let json = p.to_json().unwrap();
        let loaded = Project::from_json(&json).unwrap();
        assert_eq!(loaded.mesh.local_size_rules.len(), 2);
        assert_eq!(loaded.mesh.curvature_refinement.elements_per_2pi, 24);
        assert!((loaded.mesh.curvature_refinement.min_size - 0.0015).abs() < 1e-12);

        // Validation rejects non-positive / NaN / Inf / Domain / dangling NS / bad curvature
        let mut bad = p.clone();
        bad.mesh.local_size_rules[0].h_min = 0.0;
        assert!(bad.mesh.validate_local_sizing(&bad.named_selections).is_err());
        bad.mesh.local_size_rules[0].h_min = f64::NAN;
        assert!(bad.mesh.validate_local_sizing(&bad.named_selections).is_err());
        bad.mesh.local_size_rules[0].h_min = 0.004;
        bad.mesh.local_size_rules[0].dist_max = -0.01;
        assert!(bad.mesh.validate_local_sizing(&bad.named_selections).is_err());
        bad.mesh.local_size_rules[0].dist_max = f64::INFINITY;
        assert!(bad.mesh.validate_local_sizing(&bad.named_selections).is_err());
        bad.mesh.local_size_rules[0].dist_max = 0.02;
        bad.mesh.local_size_rules[0].target = LocalSizeTarget::Entity {
            dim: crate::topology::EntityDim::Domain,
            entity_id: 1,
        };
        assert!(bad.mesh.validate_local_sizing(&bad.named_selections).is_err());
        bad.mesh.local_size_rules[0].target = LocalSizeTarget::NamedSelection {
            selection_id: "ns_missing".into(),
        };
        assert!(bad.mesh.validate_local_sizing(&bad.named_selections).is_err());
        // Disabling a broken rule allows validation to pass
        bad.mesh.local_size_rules[0].enabled = false;
        assert!(bad.mesh.validate_local_sizing(&bad.named_selections).is_ok());

        bad.mesh.curvature_refinement.elements_per_2pi = 0;
        assert!(bad.mesh.validate_local_sizing(&bad.named_selections).is_err());
        bad.mesh.curvature_refinement.elements_per_2pi = 16;
        bad.mesh.curvature_refinement.min_size = -1.0;
        assert!(bad.mesh.validate_local_sizing(&bad.named_selections).is_err());

        // Sanitization disables corrupted JSON rules and deduplicates IDs
        let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
        v["mesh"]["local_size_rules"][0]["id"] = serde_json::json!("");
        v["mesh"]["local_size_rules"][0]["h_min"] = serde_json::json!(-5.0);
        v["mesh"]["curvature_refinement"]["min_size"] = serde_json::json!(-2.0);
        let sanitized = Project::from_json(&serde_json::to_string(&v).unwrap()).unwrap();
        assert!(!sanitized.mesh.local_size_rules[0].id.is_empty());
        assert!(!sanitized.mesh.local_size_rules[0].enabled);
        assert!(sanitized.mesh.local_size_rules[0].h_min > 0.0);
        assert!(!sanitized.mesh.curvature_refinement.enabled);
        assert!(sanitized.mesh.curvature_refinement.min_size > 0.0);

        // Cap enforcement in from_json
        let mut over = Project::blank();
        for i in 0..=MAX_LOCAL_SIZE_RULES {
            over.mesh.local_size_rules.push(LocalSizeRule {
                id: format!("lsr_{i}"),
                ..Default::default()
            });
        }
        assert!(Project::from_json(&over.to_json().unwrap()).is_err());
    }

    #[test]
    fn sizing_ns_id_not_reused_and_lsr_id_dedup_and_usize_max_safe() {
        let mut p = Project::blank();
        p.named_selections.push(NamedSelection {
            id: "ns_1".into(),
            name: "HotFace".into(),
            dim: crate::topology::EntityDim::Face,
            rule: SelectionRule::BoundingBox {
                min: ["-1".into(), "-1".into(), "-1".into()],
                max: ["1".into(), "1".into(), "1".into()],
            },
            resolved_ids: Vec::new(),
            status: crate::topology::RebindStatus::Unresolved,
            status_message: None,
        });
        p.mesh.local_size_rules.push(LocalSizeRule {
            id: format!("lsr_{}", usize::MAX),
            name: "MaxRule".into(),
            enabled: true,
            target: LocalSizeTarget::NamedSelection {
                selection_id: "ns_1".into(),
            },
            h_min: 0.005,
            dist_max: 0.02,
        });
        // next_local_size_rule_id must wrap cleanly without infinite loop
        assert_eq!(p.mesh.next_local_size_rule_id(), "lsr_1");

        // Deleting sizing-only ns_1 must not allow next_named_selection_id to reuse ns_1
        p.named_selections.clear();
        assert!(p.is_named_selection_bound("ns_1"));
        assert_ne!(p.next_named_selection_id(), "ns_1");

        // sanitize_loaded: earlier empty ID must not steal later explicit "lsr_1", and invalid targets disable
        let mut p2 = Project::blank();
        p2.mesh.local_size_rules = vec![
            LocalSizeRule {
                id: "".into(),
                name: "MissingId".into(),
                enabled: true,
                target: LocalSizeTarget::Entity {
                    dim: crate::topology::EntityDim::Domain,
                    entity_id: 1,
                },
                h_min: 0.005,
                dist_max: 0.02,
            },
            LocalSizeRule {
                id: "lsr_1".into(),
                name: "ExplicitLsr1".into(),
                enabled: true,
                target: LocalSizeTarget::Entity {
                    dim: crate::topology::EntityDim::Face,
                    entity_id: 1,
                },
                h_min: 0.005,
                dist_max: 0.02,
            },
        ];
        p2.sanitize_loaded();
        assert_eq!(p2.mesh.local_size_rules[1].id, "lsr_1");
        assert_ne!(p2.mesh.local_size_rules[0].id, "lsr_1");
        assert!(!p2.mesh.local_size_rules[0].enabled, "Domain target must be disabled on load");
        assert!(p2.mesh.local_size_rules[1].enabled);
    }

    #[test]
    fn phase2_1_backward_compat_and_sanitize_caps() {
        let mut proj = Project::demo();
        // Simulate oversized fields & whitespace-only derived expression
        proj.results.custom_expr = " ".repeat(10) + &"T".repeat(600);
        proj.results.custom_expr_unit = " ".repeat(4) + &"K".repeat(50);
        proj.results.clip_arbitrary.normal[0] = " ".repeat(4) + &"1".repeat(200);
        proj.results.derived_values.push(DerivedValueDef {
            id: "dv_empty".into(),
            name: "Empty".into(),
            kind: DerivedValueKind::VolumeAverage,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: Some("   ".into()),
            custom_unit: "U".repeat(50),
            filter_enabled: false,
            filter_expr: String::default(),
        });
        let json = proj.to_json().unwrap();
        let loaded = Project::from_json(&json).unwrap();
        // Executable formulas are trimmed but never silently truncated; evaluators reject oversized ones.
        assert_eq!(loaded.results.custom_expr.len(), 600);
        assert_eq!(loaded.results.custom_expr_unit.len(), 32);
        assert_eq!(loaded.results.clip_arbitrary.normal[0].len(), 200);
        assert!(crate::results::ResolvedClipPlane::from_arbitrary(
            &loaded.results.clip_arbitrary,
            &loaded.param_map(),
        )
        .is_err());
        let last_dv = loaded.results.derived_values.last().unwrap();
        assert_eq!(last_dv.expression, None);
        assert_eq!(last_dv.custom_unit.len(), 32);

        // Backward compat: strip new Phase 2.1 keys from serialized JSON
        let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
        if let Some(res) = v.get_mut("results").and_then(|r| r.as_object_mut()) {
            res.remove("clip_mode");
            res.remove("clip_arbitrary");
            res.remove("custom_expr");
            res.remove("custom_expr_unit");
        }
        let legacy_loaded = Project::from_json(&serde_json::to_string(&v).unwrap()).unwrap();
        assert_eq!(legacy_loaded.results.clip_mode, CutPlaneMode::Orthogonal);
        assert_eq!(legacy_loaded.results.custom_expr, "");
    }

    #[test]
    fn animation_export_config_legacy_json_compat_and_sanitize() {
        let mut proj = Project::blank();
        proj.results.animation = AnimationExportConfig {
            format: AnimationFormat::PngSequence,
            source: AnimationFrameSource::HarmonicPhase,
            fps: 24,
            loop_count: 3,
            resolution_scale: 1.5,
            phase_frame_count: 36,
        };
        let json = proj.to_json().expect("serialize");
        let reloaded = Project::from_json(&json).expect("reload");
        assert_eq!(reloaded.results.animation, proj.results.animation);

        // Legacy JSON missing `animation` field must default cleanly.
        let mut val: serde_json::Value = serde_json::from_str(&json).unwrap();
        val["results"].as_object_mut().unwrap().remove("animation");
        let legacy = Project::from_json(&val.to_string()).expect("legacy load");
        assert_eq!(legacy.results.animation, AnimationExportConfig::default());

        // Extreme / non-finite values must be clamped on load.
        val["results"]["animation"] = serde_json::json!({
            "format": "Gif",
            "source": "ParametricSweep",
            "fps": 999,
            "loop_count": 5000,
            "resolution_scale": 99.0,
            "phase_frame_count": 1
        });
        let clamped = Project::from_json(&val.to_string()).expect("clamped load");
        assert_eq!(clamped.results.animation.fps, ANIM_MAX_FPS);
        assert_eq!(clamped.results.animation.loop_count, ANIM_MAX_LOOP_COUNT);
        assert_eq!(clamped.results.animation.resolution_scale, ANIM_MAX_RES_SCALE);
        assert_eq!(clamped.results.animation.phase_frame_count, ANIM_MIN_PHASE_FRAMES);
    }

    #[test]
    fn conditional_filter_fields_legacy_json_compat_and_sanitize() {
        let mut proj = Project::blank();
        proj.results.filter_enabled = true;
        proj.results.filter_expr = "  T > 350 && x > 0  ".into();
        proj.results.filter_rescale_colorbar = false;
        proj.results.derived_values.clear();
        proj.results.derived_values.push(DerivedValueDef {
            id: "dv_f".into(),
            name: "F".into(),
            kind: DerivedValueKind::VolumeAverage,
            domain: None,
            boundary: None,
            point: ["0".into(), "0".into(), "0".into()],
            expression: None,
            custom_unit: String::default(),
            filter_enabled: true,
            filter_expr: "  x > 0.1  ".into(),
        });
        let json = proj.to_json().unwrap();
        let reloaded = Project::from_json(&json).unwrap();
        assert!(reloaded.results.filter_enabled);
        assert_eq!(reloaded.results.filter_expr, "T > 350 && x > 0");
        assert!(!reloaded.results.filter_rescale_colorbar);
        assert!(reloaded.results.derived_values[0].filter_enabled);
        assert_eq!(reloaded.results.derived_values[0].filter_expr, "x > 0.1");

        // Legacy JSON missing new filter fields must deserialize with safe defaults
        let mut val: serde_json::Value = serde_json::from_str(&json).unwrap();
        let res_obj = val["results"].as_object_mut().unwrap();
        res_obj.remove("filter_enabled");
        res_obj.remove("filter_expr");
        res_obj.remove("filter_rescale_colorbar");
        let dv0 = res_obj["derived_values"][0].as_object_mut().unwrap();
        dv0.remove("filter_enabled");
        dv0.remove("filter_expr");
        let legacy = Project::from_json(&serde_json::to_string(&val).unwrap()).unwrap();
        assert!(!legacy.results.filter_enabled);
        assert!(legacy.results.filter_expr.is_empty());
        assert!(legacy.results.filter_rescale_colorbar);
        assert!(!legacy.results.derived_values[0].filter_enabled);
        assert!(legacy.results.derived_values[0].filter_expr.is_empty());
    }
}

impl Project {
    /// Synchronize per-step named datasets (`dset_step1`, `dset_step2`, ...) for a completed
    /// multi-step study while binding `dset1` to the final active step's last case index.
    pub fn sync_step_datasets(&mut self, step_last_cases: &[(usize, String, usize)]) {
        self.results.datasets.retain(|d| !d.id.starts_with("dset_step"));
        if step_last_cases.is_empty() {
            return;
        }
        let final_case_idx = step_last_cases.last().map(|(_, _, idx)| *idx).unwrap_or(0);
        if let Some(d1) = self.results.datasets.iter_mut().find(|d| d.id == "dset1") {
            if let DatasetKind::Solution { case_index } = &mut d1.kind {
                *case_index = final_case_idx;
            }
        }
        let insert_pos = self
            .results
            .datasets
            .iter()
            .position(|d| d.id == "dset1")
            .map(|i| i + 1)
            .unwrap_or(0);
        for (offset, (step_idx, step_name, last_case_idx)) in step_last_cases.iter().enumerate() {
            let id = format!("dset_step{}", step_idx + 1);
            let name = format!("步骤 {}：{}", step_idx + 1, step_name);
            self.results.datasets.insert(
                insert_pos + offset,
                DatasetDef {
                    id,
                    name,
                    kind: DatasetKind::Solution {
                        case_index: *last_case_idx,
                    },
                },
            );
        }
    }
}
