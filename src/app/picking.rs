//! Pure-math 3D viewport entity picking (Domain / Face / Edge / Vertex)
//! and multi-select / NamedSelection conversion helpers.

use crate::geometry::SurfaceTri;
use crate::mesh::MeshData;
use crate::topology::{EntityDim, EntityRef, TopologyTable};
use glam::Vec3;

/// Default screen-space hit tolerance for picking 1D edges [px].
pub const EDGE_PICK_RADIUS_PX: f32 = 8.0;
/// Default screen-space hit tolerance for picking 0D vertices [px].
pub const VERTEX_PICK_RADIUS_PX: f32 = 10.0;

/// Moller-Trumbore ray-triangle intersection returning positive hit distance `t`.
/// Rejects non-finite inputs and near-parallel/degenerate triangles.
pub fn ray_triangle(origin: Vec3, dir: Vec3, p0: Vec3, p1: Vec3, p2: Vec3) -> Option<f32> {
    if !origin.is_finite() || !dir.is_finite() || !p0.is_finite() || !p1.is_finite() || !p2.is_finite()
    {
        return None;
    }
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let tvec = origin - p0;
    let u = tvec.dot(pvec) * inv;
    if !u.is_finite() || !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv;
    if !v.is_finite() || v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(qvec) * inv;
    if t.is_finite() && t > 0.0 {
        Some(t)
    } else {
        None
    }
}

/// Squared Euclidean distance from 2D point `p` to segment `[a, b]` in screen pixels.
pub fn point_to_segment_dist_sq(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    if !p[0].is_finite()
        || !p[1].is_finite()
        || !a[0].is_finite()
        || !a[1].is_finite()
        || !b[0].is_finite()
        || !b[1].is_finite()
    {
        return f32::INFINITY;
    }
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    let t = if len_sq <= 1e-9 {
        0.0
    } else {
        (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0)
    };
    let cx = a[0] + t * abx;
    let cy = a[1] + t * aby;
    let dx = p[0] - cx;
    let dy = p[1] - cy;
    dx * dx + dy * dy
}

/// Result of a 3D viewport entity pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PickedEntity {
    pub id: u32,
    pub boundary_id: u32,
    pub domain: u32,
}

/// Ray-pick a `Domain` (returns persistent ID `domain + 1`) or `Face` (returns `boundary_id`).
///
/// All visible triangles participate in the closest-hit `t` comparison BEFORE suppressing
/// non-selectable synthetic triangles (`boundary_id == 0`), so occluded faces behind a
/// synthetic or cap triangle cannot be accidentally picked through it.
pub fn pick_domain_or_face(
    origin: Vec3,
    dir: Vec3,
    tris: &[SurfaceTri],
    clip_plane: Option<(Vec3, f32)>,
    dim: EntityDim,
) -> Option<PickedEntity> {
    if tris.is_empty() || !origin.is_finite() || !dir.is_finite() || dir.length_squared() < 0.25 {
        return None;
    }
    let mut best: Option<(f32, u32, u32)> = None;
    for tri in tris {
        let p0 = Vec3::from_array(tri.p[0]);
        let p1 = Vec3::from_array(tri.p[1]);
        let p2 = Vec3::from_array(tri.p[2]);
        if let Some((cn, cd)) = clip_plane {
            let c = (p0 + p1 + p2) / 3.0;
            if c.dot(cn) > cd + 1e-5 {
                continue;
            }
        }
        if let Some(t) = ray_triangle(origin, dir, p0, p1, p2) {
            if best.is_none_or(|(bt, _, _)| t < bt) {
                best = Some((t, tri.boundary_id, tri.domain));
            }
        }
    }
    let (_t, bid, dom) = best?;
    match dim {
        EntityDim::Face => (bid > 0).then_some(PickedEntity {
            id: bid,
            boundary_id: bid,
            domain: dom,
        }),
        EntityDim::Domain => {
            if bid == 0 && tris.iter().all(|tr| tr.domain != dom || tr.boundary_id == 0) {
                None
            } else {
                Some(PickedEntity {
                    id: dom + 1,
                    boundary_id: bid,
                    domain: dom,
                })
            }
        }
        _ => None,
    }
}

/// Screen-space pick of a topological 1D edge from `mesh.topology.edge_segments`.
pub fn pick_edge_screen(
    cursor: [f32; 2],
    mesh: &MeshData,
    project_fn: impl Fn(Vec3) -> Option<[f32; 2]>,
    radius_px: f32,
) -> Option<u32> {
    if mesh.nodes.is_empty()
        || mesh.topology.edge_segments.is_empty()
        || !radius_px.is_finite()
        || !cursor[0].is_finite()
        || !cursor[1].is_finite()
    {
        return None;
    }
    let max_d2 = radius_px.max(1.0).powi(2);
    let mut best: Option<(f32, u32)> = None;
    for seg in &mesh.topology.edge_segments {
        let (Some(&na), Some(&nb)) = (
            mesh.nodes.get(seg.nodes[0] as usize),
            mesh.nodes.get(seg.nodes[1] as usize),
        ) else {
            continue;
        };
        let pa = Vec3::new(na[0] as f32, na[1] as f32, na[2] as f32);
        let pb = Vec3::new(nb[0] as f32, nb[1] as f32, nb[2] as f32);
        let (Some(sa), Some(sb)) = (project_fn(pa), project_fn(pb)) else {
            continue;
        };
        let d2 = point_to_segment_dist_sq(cursor, sa, sb);
        if d2 <= max_d2 && best.is_none_or(|(bd2, _)| d2 < bd2) {
            best = Some((d2, seg.edge_id));
        }
    }
    best.map(|(_, id)| id)
}

/// Screen-space pick of a topological 0D vertex from `mesh.topology.vertices`.
pub fn pick_vertex_screen(
    cursor: [f32; 2],
    mesh: &MeshData,
    project_fn: impl Fn(Vec3) -> Option<[f32; 2]>,
    radius_px: f32,
) -> Option<u32> {
    if mesh.nodes.is_empty()
        || mesh.topology.vertices.is_empty()
        || !radius_px.is_finite()
        || !cursor[0].is_finite()
        || !cursor[1].is_finite()
    {
        return None;
    }
    let max_d2 = radius_px.max(1.0).powi(2);
    let mut best: Option<(f32, u32)> = None;
    for v in &mesh.topology.vertices {
        let Some(&node_idx) = v.members.first() else {
            continue;
        };
        let Some(&n) = mesh.nodes.get(node_idx as usize) else {
            continue;
        };
        let p = Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32);
        let Some(sp) = project_fn(p) else {
            continue;
        };
        let dx = cursor[0] - sp[0];
        let dy = cursor[1] - sp[1];
        let d2 = dx * dx + dy * dy;
        if d2 <= max_d2 && best.is_none_or(|(bd2, _)| d2 < bd2) {
            best = Some((d2, v.id));
        }
    }
    best.map(|(_, id)| id)
}

/// Update the selected entity ID list for single-click or Shift/Ctrl multi-select toggle.
pub fn toggle_entity_selection(selected: &mut Vec<u32>, hit: Option<u32>, multi: bool) {
    match (hit, multi) {
        (Some(id), true) => {
            if let Some(pos) = selected.iter().position(|&x| x == id) {
                selected.remove(pos);
            } else {
                selected.push(id);
                selected.sort_unstable();
            }
        }
        (Some(id), false) => {
            selected.clear();
            selected.push(id);
        }
        (None, false) => {
            selected.clear();
        }
        (None, true) => {}
    }
}

/// Build a persistent `EntityRef` (with geometric signature) for a picked entity ID.
pub fn entity_ref_from_topology(
    topology: &TopologyTable,
    dim: EntityDim,
    id: u32,
) -> Option<EntityRef> {
    topology.entity(dim, id).map(|e| EntityRef {
        entity_id: Some(e.id),
        signature: e.signature.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::generate_mesh;
    use crate::model::{evaluate_project_parameters, MeshPreset, Project};

    fn make_tri(p: [[f32; 3]; 3], bid: u32, dom: u32) -> SurfaceTri {
        SurfaceTri {
            p,
            n: [[0.0, 0.0, 1.0]; 3],
            boundary_id: bid,
            domain: dom,
            color: [0.5, 0.5, 0.5],
            scalar: [0.0; 3],
        }
    }

    #[test]
    fn test_pick_face_respects_occluding_synthetic_triangle() {
        let front_synthetic = make_tri(
            [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [0.0, 1.0, 1.0]],
            0,
            0,
        );
        let back_real = make_tri(
            [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
            5,
            0,
        );
        let origin = Vec3::new(0.0, 0.0, 5.0);
        let dir = Vec3::new(0.0, 0.0, -1.0);
        let tris = [back_real, front_synthetic];
        let hit = pick_domain_or_face(origin, dir, &tris, None, EntityDim::Face);
        assert!(hit.is_none(), "synthetic front triangle must occlude real face behind it");

        let hit_dom = pick_domain_or_face(origin, dir, &tris, None, EntityDim::Domain);
        assert_eq!(hit_dom.map(|p| p.id), Some(1));
    }

    #[test]
    fn test_pick_face_and_domain_return_expected_ids() {
        let t1 = make_tri(
            [[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [0.0, 1.0, 2.0]],
            3,
            1,
        );
        let t2 = make_tri(
            [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
            7,
            0,
        );
        let origin = Vec3::new(0.0, 0.0, 5.0);
        let dir = Vec3::new(0.0, 0.0, -1.0);
        let tris = [t2, t1];
        assert_eq!(
            pick_domain_or_face(origin, dir, &tris, None, EntityDim::Face),
            Some(PickedEntity { id: 3, boundary_id: 3, domain: 1 })
        );
        assert_eq!(
            pick_domain_or_face(origin, dir, &tris, None, EntityDim::Domain),
            Some(PickedEntity { id: 2, boundary_id: 3, domain: 1 })
        );
    }

    #[test]
    fn test_pick_edge_and_vertex_screen_space() {
        let mut p = Project::demo();
        p.mesh.preset = MeshPreset::ExtremelyCoarse;
        let (params, _) = evaluate_project_parameters(&p);
        let mesh = generate_mesh(&p, &params).unwrap();
        assert!(!mesh.topology.edges.is_empty());
        assert!(!mesh.topology.vertices.is_empty());

        // Use an identity XY projection scaled to 1000 px/m.
        let proj = |v: Vec3| Some([v.x * 1000.0, v.y * 1000.0]);

        let target_v = &mesh.topology.vertices[0];
        let v_node = mesh.nodes[target_v.members[0] as usize];
        let v_cursor = [v_node[0] as f32 * 1000.0 + 2.0, v_node[1] as f32 * 1000.0 - 1.0];
        let picked_v = pick_vertex_screen(v_cursor, &mesh, proj, VERTEX_PICK_RADIUS_PX);
        assert!(picked_v.is_some(), "should pick vertex near projected node");

        let seg = &mesh.topology.edge_segments[0];
        let a = mesh.nodes[seg.nodes[0] as usize];
        let b = mesh.nodes[seg.nodes[1] as usize];
        let mid = [
            ((a[0] + b[0]) * 0.5) as f32 * 1000.0,
            ((a[1] + b[1]) * 0.5) as f32 * 1000.0,
        ];
        let picked_e = pick_edge_screen(mid, &mesh, proj, EDGE_PICK_RADIUS_PX);
        assert!(picked_e.is_some(), "should pick edge at segment midpoint");
    }

    #[test]
    fn test_toggle_entity_selection_single_and_multi() {
        let mut sel = Vec::new();
        toggle_entity_selection(&mut sel, Some(2), false);
        assert_eq!(sel, vec![2]);
        toggle_entity_selection(&mut sel, Some(5), true);
        assert_eq!(sel, vec![2, 5]);
        toggle_entity_selection(&mut sel, Some(2), true);
        assert_eq!(sel, vec![5]);
        toggle_entity_selection(&mut sel, None, true);
        assert_eq!(sel, vec![5]);
        toggle_entity_selection(&mut sel, None, false);
        assert!(sel.is_empty());
    }
}
