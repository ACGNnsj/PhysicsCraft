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

/// Moller-Trumbore ray-triangle intersection returning positive hit distance `t`
/// and barycentric coordinates `[w0, w1, w2]` corresponding to `(p0, p1, p2)`.
/// Rejects non-finite inputs and near-parallel/degenerate triangles.
pub fn ray_triangle_bary(
    origin: Vec3,
    dir: Vec3,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
) -> Option<(f32, [f32; 3])> {
    if !origin.is_finite() || !dir.is_finite() || !p0.is_finite() || !p1.is_finite() || !p2.is_finite()
    {
        return None;
    }
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    let scale = e1.length() * e2.length();
    let det_eps = (scale * 1e-7).max(1e-24);
    if !det.is_finite() || det.abs() < det_eps {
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
        let w0 = (1.0 - u - v).max(0.0);
        let w1 = u.max(0.0);
        let w2 = v.max(0.0);
        let sum = w0 + w1 + w2;
        if sum > 0.0 && sum.is_finite() {
            Some((t, [w0 / sum, w1 / sum, w2 / sum]))
        } else {
            None
        }
    } else {
        None
    }
}

/// Moller-Trumbore ray-triangle intersection returning positive hit distance `t`.
/// Rejects non-finite inputs and near-parallel/degenerate triangles.
pub fn ray_triangle(origin: Vec3, dir: Vec3, p0: Vec3, p1: Vec3, p2: Vec3) -> Option<f32> {
    ray_triangle_bary(origin, dir, p0, p1, p2).map(|(t, _)| t)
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

/// Result of a 3D viewport result surface/slice click-to-evaluate ray pick (#84).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickedSurfaceHit {
    pub tri_index: usize,
    pub t: f32,
    pub world_pos: Vec3,
    pub bary: [f32; 3],
    pub scalar: f64,
    pub boundary_id: u32,
    pub domain: u32,
}

/// Ray-pick the closest visible surface or slice triangle in `tris`, returning
/// the world hit position, barycentric coordinates, and barycentric-interpolated
/// scalar value. Strictly respects the active clip plane (`p·n <= d`).
pub fn pick_surface_point(
    origin: Vec3,
    dir: Vec3,
    tris: &[SurfaceTri],
    clip_plane: Option<(Vec3, f32)>,
) -> Option<PickedSurfaceHit> {
    if tris.is_empty() || !origin.is_finite() || !dir.is_finite() || dir.length_squared() < 0.25 {
        return None;
    }
    let mut best: Option<PickedSurfaceHit> = None;
    for (ti, tri) in tris.iter().enumerate() {
        let p0 = Vec3::from_array(tri.p[0]);
        let p1 = Vec3::from_array(tri.p[1]);
        let p2 = Vec3::from_array(tri.p[2]);
        if let Some((t, bary)) = ray_triangle_bary(origin, dir, p0, p1, p2) {
            let hit_p = origin + dir * t;
            // Synthetic slice/isosurface triangles (boundary_id == 0) are never clipped
            // by the viewport shader (viewport.wgsl:193-198); avoid f32 plane-rounding drops.
            if tri.boundary_id != 0 && point_clipped(hit_p, clip_plane) {
                continue;
            }
            if best.is_none_or(|b| t < b.t) {
                let scalar = bary[0] as f64 * tri.scalar[0] as f64
                    + bary[1] as f64 * tri.scalar[1] as f64
                    + bary[2] as f64 * tri.scalar[2] as f64;
                best = Some(PickedSurfaceHit {
                    tri_index: ti,
                    t,
                    world_pos: hit_p,
                    bary,
                    scalar,
                    boundary_id: tri.boundary_id,
                    domain: tri.domain,
                });
            }
        }
    }
    best
}

/// Ray-pick a `Domain` (returns persistent ID `domain + 1`) or `Face` (returns `boundary_id`).
///
/// All visible triangles participate in the closest-hit `t` comparison BEFORE suppressing
/// non-selectable synthetic triangles (`boundary_id == 0`), so occluded faces behind a
/// synthetic or cap triangle cannot be accidentally picked through it.
/// Return `true` if `p` is cut away by the active clip plane (`p·n > d`),
/// matching `viewport.wgsl` without a fixed world-space visibility band.
pub fn point_clipped(p: Vec3, clip_plane: Option<(Vec3, f32)>) -> bool {
    clip_plane.is_some_and(|(cn, cd)| p.dot(cn) > cd)
}

/// Clip a 3D line segment `[a, b]` against the visible half-space `p·n <= d`.
pub fn clip_segment_to_plane(
    a: Vec3,
    b: Vec3,
    clip_plane: Option<(Vec3, f32)>,
) -> Option<(Vec3, Vec3)> {
    let Some((cn, cd)) = clip_plane else {
        return Some((a, b));
    };
    let da = a.dot(cn) - cd;
    let db = b.dot(cn) - cd;
    if da > 0.0 && db > 0.0 {
        return None;
    }
    if da <= 0.0 && db <= 0.0 {
        return Some((a, b));
    }
    let denom = da - db;
    if !denom.is_finite() || denom.abs() < 1e-20 {
        return None;
    }
    let t = (da / denom).clamp(0.0, 1.0);
    let mid = a + (b - a) * t;
    if da > 0.0 {
        Some((mid, b))
    } else {
        Some((a, mid))
    }
}

/// Clip a 3D triangle `[v0, v1, v2]` against the visible half-space `p·n <= d`
/// using Sutherland-Hodgman clipping, returning 0, 3, or 4 vertices.
pub fn clip_triangle_to_plane(
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    clip_plane: Option<(Vec3, f32)>,
) -> Vec<Vec3> {
    let Some((cn, cd)) = clip_plane else {
        return vec![v0, v1, v2];
    };
    let verts = [v0, v1, v2];
    let dists = [
        v0.dot(cn) - cd,
        v1.dot(cn) - cd,
        v2.dot(cn) - cd,
    ];
    let mut out: Vec<Vec3> = Vec::with_capacity(4);
    let push_unique = |out: &mut Vec<Vec3>, pt: Vec3| {
        if out.last().is_none_or(|prev| prev.distance_squared(pt) > 1e-24) {
            out.push(pt);
        }
    };
    for i in 0..3 {
        let j = (i + 1) % 3;
        let (a, b) = (verts[i], verts[j]);
        let (da, db) = (dists[i], dists[j]);
        let a_in = da <= 0.0;
        let b_in = db <= 0.0;
        if a_in {
            push_unique(&mut out, a);
        }
        if a_in != b_in {
            let denom = da - db;
            if denom.is_finite() && denom.abs() >= 1e-20 {
                let t = (da / denom).clamp(0.0, 1.0);
                push_unique(&mut out, a + (b - a) * t);
            }
        }
    }
    if out.len() > 1 && out.first().unwrap().distance_squared(*out.last().unwrap()) <= 1e-24 {
        out.pop();
    }
    if out.len() < 3 {
        out.clear();
    }
    out
}

/// Closest point on 3D segment `[a, b]` to a perspective camera ray `(ray_origin, ray_dir)`.
fn closest_point_on_segment_to_ray(ray_origin: Vec3, ray_dir: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let v = b - a;
    let a0 = v.length_squared();
    let c0 = ray_dir.length_squared();
    if a0 <= 1e-24 || c0 <= 1e-24 {
        return a;
    }
    let w0 = a - ray_origin;
    let b0 = v.dot(ray_dir);
    let d0 = v.dot(w0);
    let e0 = ray_dir.dot(w0);
    let denom = a0 * c0 - b0 * b0;
    let t = if denom > 1e-12 * a0 * c0 {
        ((b0 * e0 - c0 * d0) / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    a + v * t
}

/// Return `true` if `target` is occluded from `cam_pos` by an opaque triangle in `tris`.
/// `scene_diag` caps the absolute depth bias so far-away cameras do not pierce thin walls,
/// while scaling proportionally with `dist` so micro-scale models remain occluded accurately.
pub(crate) fn is_point_occluded(
    target: Vec3,
    cam_pos: Vec3,
    tris: &[SurfaceTri],
    clip_plane: Option<(Vec3, f32)>,
    scene_diag: f32,
) -> bool {
    if tris.is_empty() || !target.is_finite() || !cam_pos.is_finite() {
        return false;
    }
    let to_pt = target - cam_pos;
    let dist = to_pt.length();
    if !dist.is_finite() || dist <= 1e-12 {
        return false;
    }
    let dir = to_pt / dist;
    let rel_eps = dist * 1e-4;
    let eps = if scene_diag.is_finite() && scene_diag > 0.0 {
        rel_eps.min(scene_diag * 1e-3).max(dist * 1e-6)
    } else {
        rel_eps.max(dist * 1e-6)
    };
    for tri in tris {
        let p0 = Vec3::from_array(tri.p[0]);
        let p1 = Vec3::from_array(tri.p[1]);
        let p2 = Vec3::from_array(tri.p[2]);
        if let Some(t) = ray_triangle(cam_pos, dir, p0, p1, p2) {
            if t < dist - eps {
                let hit_p = cam_pos + dir * t;
                if !point_clipped(hit_p, clip_plane) {
                    return true;
                }
            }
        }
    }
    false
}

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
        if let Some(t) = ray_triangle(origin, dir, p0, p1, p2) {
            let hit_p = origin + dir * t;
            if point_clipped(hit_p, clip_plane) {
                continue;
            }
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
        EntityDim::Domain => (bid > 0).then_some(PickedEntity {
            id: dom + 1,
            boundary_id: bid,
            domain: dom,
        }),
        _ => None,
    }
}

/// Screen-space pick of a topological 1D edge from `mesh.topology.edge_segments`,
/// respecting `clip_plane`, optional perspective cursor `ray`, and depth occlusion
/// against `occlusion = Some((cam_pos, tris))`.
pub fn pick_edge_screen(
    cursor: [f32; 2],
    mesh: &MeshData,
    project_fn: impl Fn(Vec3) -> Option<[f32; 2]>,
    radius_px: f32,
    clip_plane: Option<(Vec3, f32)>,
    ray: Option<(Vec3, Vec3)>,
    occlusion: Option<(Vec3, &[SurfaceTri])>,
) -> Option<u32> {
    if mesh.nodes.is_empty()
        || mesh.topology.edge_segments.is_empty()
        || !radius_px.is_finite()
        || !cursor[0].is_finite()
        || !cursor[1].is_finite()
    {
        return None;
    }
    let scene_diag = mesh.bbox.extents().length() as f32;
    let max_d2 = radius_px.max(1.0).powi(2);
    let mut candidates: Vec<(f32, f32, Vec3, u32)> = Vec::new();
    for seg in &mesh.topology.edge_segments {
        let (Some(&na), Some(&nb)) = (
            mesh.nodes.get(seg.nodes[0] as usize),
            mesh.nodes.get(seg.nodes[1] as usize),
        ) else {
            continue;
        };
        let raw_a = Vec3::new(na[0] as f32, na[1] as f32, na[2] as f32);
        let raw_b = Vec3::new(nb[0] as f32, nb[1] as f32, nb[2] as f32);
        let Some((pa, pb)) = clip_segment_to_plane(raw_a, raw_b, clip_plane) else {
            continue;
        };
        let (Some(sa), Some(sb)) = (project_fn(pa), project_fn(pb)) else {
            continue;
        };
        let d2 = point_to_segment_dist_sq(cursor, sa, sb);
        if d2 <= max_d2 {
            let hit_3d = if let Some((ray_o, ray_d)) = ray {
                closest_point_on_segment_to_ray(ray_o, ray_d, pa, pb)
            } else {
                let abx = sb[0] - sa[0];
                let aby = sb[1] - sa[1];
                let len_sq = abx * abx + aby * aby;
                let frac = if len_sq <= 1e-9 {
                    0.5
                } else {
                    (((cursor[0] - sa[0]) * abx + (cursor[1] - sa[1]) * aby) / len_sq)
                        .clamp(0.0, 1.0)
                };
                pa + (pb - pa) * frac
            };
            let cam_dist = occlusion.map_or(0.0, |(eye, _)| (hit_3d - eye).length());
            candidates.push((d2, cam_dist, hit_3d, seg.edge_id));
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    for (_, _, hit_3d, edge_id) in candidates {
        if let Some((eye, tris)) = occlusion {
            if is_point_occluded(hit_3d, eye, tris, clip_plane, scene_diag) {
                continue;
            }
        }
        return Some(edge_id);
    }
    None
}

/// Screen-space pick of a topological 0D vertex from `mesh.topology.vertices`,
/// respecting `clip_plane` and optional depth occlusion against `occlusion = Some((cam_pos, tris))`.
pub fn pick_vertex_screen(
    cursor: [f32; 2],
    mesh: &MeshData,
    project_fn: impl Fn(Vec3) -> Option<[f32; 2]>,
    radius_px: f32,
    clip_plane: Option<(Vec3, f32)>,
    occlusion: Option<(Vec3, &[SurfaceTri])>,
) -> Option<u32> {
    if mesh.nodes.is_empty()
        || mesh.topology.vertices.is_empty()
        || !radius_px.is_finite()
        || !cursor[0].is_finite()
        || !cursor[1].is_finite()
    {
        return None;
    }
    let scene_diag = mesh.bbox.extents().length() as f32;
    let max_d2 = radius_px.max(1.0).powi(2);
    let mut candidates: Vec<(f32, f32, Vec3, u32)> = Vec::new();
    for v in &mesh.topology.vertices {
        let Some(&node_idx) = v.members.first() else {
            continue;
        };
        let Some(&n) = mesh.nodes.get(node_idx as usize) else {
            continue;
        };
        let p = Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32);
        if point_clipped(p, clip_plane) {
            continue;
        }
        let Some(sp) = project_fn(p) else {
            continue;
        };
        let dx = cursor[0] - sp[0];
        let dy = cursor[1] - sp[1];
        let d2 = dx * dx + dy * dy;
        if d2 <= max_d2 {
            let cam_dist = occlusion.map_or(0.0, |(eye, _)| (p - eye).length());
            candidates.push((d2, cam_dist, p, v.id));
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    for (_, _, p, vid) in candidates {
        if let Some((eye, tris)) = occlusion {
            if is_point_occluded(p, eye, tris, clip_plane, scene_diag) {
                continue;
            }
        }
        return Some(vid);
    }
    None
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
        assert!(hit_dom.is_none(), "synthetic slice triangle must not be picked as Domain 1");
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
        let picked_v = pick_vertex_screen(v_cursor, &mesh, proj, VERTEX_PICK_RADIUS_PX, None, None);
        assert!(picked_v.is_some(), "should pick vertex near projected node");

        let seg = &mesh.topology.edge_segments[0];
        let a = mesh.nodes[seg.nodes[0] as usize];
        let b = mesh.nodes[seg.nodes[1] as usize];
        let mid = [
            ((a[0] + b[0]) * 0.5) as f32 * 1000.0,
            ((a[1] + b[1]) * 0.5) as f32 * 1000.0,
        ];
        let picked_e = pick_edge_screen(mid, &mesh, proj, EDGE_PICK_RADIUS_PX, None, None, None);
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

    #[test]
    fn test_ray_triangle_microscale_and_clip_plane_hit_point() {
        // 1e-5 m triangle (edge length 1e-5 -> area ~5e-11) would fail fixed 1e-12 det cutoff.
        let p0 = Vec3::new(0.0, 0.0, 0.0);
        let p1 = Vec3::new(1e-5, 0.0, 0.0);
        let p2 = Vec3::new(0.0, 1e-5, 0.0);
        let hit = ray_triangle(Vec3::new(2e-6, 2e-6, 1.0), Vec3::new(0.0, 0.0, -1.0), p0, p1, p2);
        assert!(hit.is_some(), "micro-scale triangle must be pickable");

        // Large triangle straddling clip plane x <= 0: centroid is at x = -0.33 (unclipped),
        // but ray hits at x = +0.5 (clipped) -> must NOT be picked!
        let tri = make_tri([[-2.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 2.0, 0.0]], 4, 0);
        let clip = Some((Vec3::X, 0.0));
        let clipped_hit = pick_domain_or_face(
            Vec3::new(0.5, 0.0, 5.0),
            Vec3::new(0.0, 0.0, -1.0),
            &[tri.clone()],
            clip,
            EntityDim::Face,
        );
        assert!(clipped_hit.is_none(), "ray hit on clipped side must be rejected even if centroid is unclipped");
        let visible_hit = pick_domain_or_face(
            Vec3::new(-0.5, 0.0, 5.0),
            Vec3::new(0.0, 0.0, -1.0),
            &[tri],
            clip,
            EntityDim::Face,
        );
        assert_eq!(visible_hit.map(|h| h.id), Some(4));
    }

    #[test]
    fn test_closest_point_on_segment_to_ray_and_scale_adaptive_occlusion() {
        // Perspective ray from (0, 0, 10) pointing toward (0.25, 0, 0) intersects segment (0,0,0)-(1,0,0) at x=0.25.
        let ray_origin = Vec3::new(0.0, 0.0, 10.0);
        let ray_dir = (Vec3::new(0.25, 0.0, 0.0) - ray_origin).normalize();
        let pt = closest_point_on_segment_to_ray(
            ray_origin,
            ray_dir,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        );
        assert!((pt.x - 0.25).abs() < 1e-4, "expected x ~= 0.25, got {}", pt.x);

        // Micro-scale occluder at z = 0 blocking a target at z = -2e-5 from camera at z = 1e-3.
        let wall = make_tri([[-1e-3, -1e-3, 0.0], [1e-3, -1e-3, 0.0], [0.0, 1e-3, 0.0]], 1, 0);
        assert!(
            is_point_occluded(
                Vec3::new(0.0, 0.0, -2e-5),
                Vec3::new(0.0, 0.0, 1e-3),
                &[wall],
                None,
                1e-3,
            ),
            "micro-scale occluder must block target behind it"
        );
    }


    #[test]
    fn test_microscale_clip_plane_and_triangle_polygon_clipping() {
        let clip = Some((Vec3::X, 0.0));
        // Point 5e-6 beyond clip plane must be clipped (matching shader), not accepted.
        assert!(point_clipped(Vec3::new(5e-6, 0.0, 0.0), clip));
        assert!(!point_clipped(Vec3::new(-5e-6, 0.0, 0.0), clip));
        assert!(!point_clipped(Vec3::new(0.0, 0.0, 0.0), clip));

        // Triangle (-2, -1, 0), (1, -1, 0), (0, 2, 0) straddling x <= 0 clips to a 3-vertex triangle with all x <= 0.
        let poly = clip_triangle_to_plane(
            Vec3::new(-2.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            clip,
        );
        assert_eq!(poly.len(), 3, "vertex at x=0 and one clipped vertex at x=1 yields a 3-vertex clipped triangle");
        for p in &poly {
            assert!(p.x <= 1e-6, "clipped vertex must lie in retained half-space, got x={}", p.x);
        }

        // Triangle (-2, -1, 0), (2, -1, 0), (2, 1, 0) has 1 vertex in, 2 out -> 3 vertices;
        // Triangle (-2, -1, 0), (-2, 1, 0), (2, 0, 0) has 2 vertices in, 1 out -> 4-vertex quad.
        let quad = clip_triangle_to_plane(
            Vec3::new(-2.0, -1.0, 0.0),
            Vec3::new(-2.0, 1.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            clip,
        );
        assert_eq!(quad.len(), 4);
        for p in &quad {
            assert!(p.x <= 1e-6);
        }
    }


    #[test]
    fn pick_surface_point_barycentric_surface_and_deformed() {
        let tri = SurfaceTri {
            p: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            n: [[0.0, 0.0, 1.0]; 3],
            boundary_id: 1,
            domain: 0,
            color: [0.8, 0.8, 0.8],
            scalar: [300.0, 400.0, 500.0],
        };
        // Barycentric (0.25, 0.50, 0.25) -> world (0.5, 0.25, 0.0), scalar = 400.0
        let hit = pick_surface_point(
            Vec3::new(0.5, 0.25, 2.0),
            Vec3::new(0.0, 0.0, -1.0),
            &[tri.clone()],
            None,
        )
        .expect("should hit undeformed surface");
        assert_eq!(hit.tri_index, 0);
        assert_eq!(hit.boundary_id, 1);
        assert!((hit.bary[0] - 0.25).abs() < 1e-5);
        assert!((hit.bary[1] - 0.50).abs() < 1e-5);
        assert!((hit.bary[2] - 0.25).abs() < 1e-5);
        assert!((hit.scalar - 400.0).abs() < 1e-4);

        // Deformed triangle shifted by (+0.3, +0.2, +0.4) preserves barycentric scalar at displaced point
        let mut def_tri = tri;
        for v in &mut def_tri.p {
            v[0] += 0.3;
            v[1] += 0.2;
            v[2] += 0.4;
        }
        let dhit = pick_surface_point(
            Vec3::new(0.8, 0.45, 2.0),
            Vec3::new(0.0, 0.0, -1.0),
            &[def_tri],
            None,
        )
        .expect("should hit deformed surface");
        assert!((dhit.world_pos.z - 0.4).abs() < 1e-5);
        assert!((dhit.scalar - 400.0).abs() < 1e-4);
    }

    #[test]
    fn pick_surface_point_oblique_slice_and_clip_plane_culling() {
        let make_yz_tri = |x: f32, boundary_id: u32, scalar: f32| SurfaceTri {
            p: [[x, -1.0, -1.0], [x, 1.0, -1.0], [x, 0.0, 1.0]],
            n: [[1.0, 0.0, 0.0]; 3],
            boundary_id,
            domain: 0,
            color: [0.8, 0.8, 0.8],
            scalar: [scalar; 3],
        };
        let tris = vec![
            make_yz_tri(0.8, 1, 500.0), // front surface (clipped when x <= 0.5)
            make_yz_tri(0.5, 0, 350.0), // oblique/cut slice (boundary_id == 0)
            make_yz_tri(0.1, 2, 300.0), // back surface
        ];
        let origin = Vec3::new(2.0, 0.0, 0.0);
        let dir = Vec3::new(-1.0, 0.0, 0.0);

        // Without clip plane: hits front surface
        let h_unclipped = pick_surface_point(origin, dir, &tris, None).unwrap();
        assert_eq!(h_unclipped.boundary_id, 1);
        assert!((h_unclipped.scalar - 500.0).abs() < 1e-4);

        // With clip plane x <= 0.5: clipped front face is rejected, slice (boundary_id=0) is picked
        let clip = Some((Vec3::new(1.0, 0.0, 0.0), 0.5));
        let h_clipped = pick_surface_point(origin, dir, &tris, clip).unwrap();
        assert_eq!(h_clipped.boundary_id, 0);
        assert!((h_clipped.world_pos.x - 0.5).abs() < 1e-5);
        assert!((h_clipped.scalar - 350.0).abs() < 1e-4);

        // Ray hitting only a clipped-away face must return None
        let only_clipped = vec![make_yz_tri(0.8, 1, 500.0)];
        assert!(pick_surface_point(origin, dir, &only_clipped, clip).is_none());
    }

    #[test]
    fn pick_surface_point_synthetic_oblique_slice_not_clipped_by_f32_rounding() {
        // Non-dyadic oblique plane: n = (1, 1, 1).normalize(), d = 0.3
        let n = Vec3::new(1.0, 1.0, 1.0).normalize();
        let d = 0.3_f32;
        // Construct a synthetic slice triangle (boundary_id == 0) slightly on the +eps side
        // of the clip plane due to f32 rounding (p.dot(n) = d + 2e-6 > d).
        let center = n * (d + 2e-6);
        let u = Vec3::new(1.0, -1.0, 0.0).normalize();
        let v = n.cross(u);
        let slice_tri = SurfaceTri {
            p: [
                (center - u - v).to_array(),
                (center + u - v).to_array(),
                (center + v).to_array(),
            ],
            n: [n.to_array(); 3],
            boundary_id: 0,
            domain: 0,
            color: [0.8, 0.8, 0.8],
            scalar: [320.0, 340.0, 360.0],
        };
        let origin = center + n * 2.0;
        let dir = (-n + Vec3::new(0.15, -0.1, 0.05)).normalize();
        let hit = pick_surface_point(origin, dir, &[slice_tri], Some((n, d)))
            .expect("synthetic slice triangle (boundary_id == 0) must not be dropped by f32 clip rounding");
        assert_eq!(hit.boundary_id, 0);
        assert!(hit.scalar >= 320.0 && hit.scalar <= 360.0);
    }
}
