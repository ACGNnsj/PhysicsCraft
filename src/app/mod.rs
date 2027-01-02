//! Application state, solver orchestration, docking layout and eframe entry.

mod actions;
mod bottom;
mod dialogs;
mod graphics;
mod history;
mod picking;
mod ribbon;
mod settings;
mod settings_advanced;
mod sketch_ui;
mod settings_physics;
mod settings_results;
mod settings_selections;
mod solve;
mod tree;
mod widgets;
mod toolchain_ui;
mod wizard;

use crate::external::{spawn_external_solver, write_job_file};
use crate::fem::{run_study_with_mesh, CaseSolution, ConvergencePoint, SolverMsg};
use crate::math_render::MathCache;
use crate::fonts;
use crate::geometry::{
    build_preview, features_bbox, geometry_signature, import_mesh_file, measure_domains, measure_preview, resolve_features, Bounds,
    DomainMeasure, Measurements, PreviewScene, ResolvedFeature, SurfaceTri,
};
use crate::mesh::{generate_mesh, MeshData};
use crate::model::{
    evaluate_project_parameters, evaluate_variables, BoxSelectionDef, ClipAxis, CoordSystem,
    CutPlaneMode, DisplayMode, FunctionDef, GeometryFeature, GeometryKind, HeatBcKind, ParamEval,
    Parameter, PhysicsKind, PlotGroupKind, PlotQuantity, Project, StudyKind, VariableDef,
};
use crate::render::{FrameUniforms, ViewportRenderer};
use crate::results::{
    build_axisymmetric_revolved_isosurface_tris, build_axisymmetric_revolved_slice_tris_plane,
    build_axisymmetric_revolved_streamline_segments, build_axisymmetric_revolved_tris,
    build_axisymmetric_revolved_vector_arrows, build_deformed_slice_tris_plane,
    build_deformed_surface_tris, build_deformed_wire_segments, build_isosurface_tris,
    build_slice_tris_plane, build_streamline_segments, build_vector_arrows,
    compute_auto_iso_levels, compute_cut_line, compute_cut_line_expression,
    compute_plot_nodal_values, deformed_bbox, evaluate_point_expression, evaluate_probes_expression,
    filter_tris_by_expression, fmt_smart, map_deformed_point_to_undeformed, tris_scalar_minmax,
    FilterStats,
    evaluate_plot_group, evaluate_probes, resolve_deform_scale, CutLineResult, DatasetSource,
    DerivedSweepRow, ProbeEval, ResolvedClipPlane, ResolvedDataset,
};
use crate::theme::{apply_theme, Palette, ThemeMode};
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Vec2};
use egui_dock::{DockArea, DockState, NodeIndex, TabViewer};
use glam::{DVec3, Mat4, Vec3};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StartupOptions {
    pub screenshot: Option<PathBuf>,
    pub open_project: Option<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RibbonTab {
    Home,
    Definitions,
    Geometry,
    Materials,
    Physics,
    Mesh,
    Study,
    Results,
}

impl RibbonTab {
    pub const ALL: [RibbonTab; 8] = [
        RibbonTab::Home,
        RibbonTab::Definitions,
        RibbonTab::Geometry,
        RibbonTab::Materials,
        RibbonTab::Physics,
        RibbonTab::Mesh,
        RibbonTab::Study,
        RibbonTab::Results,
    ];

    pub fn label(self) -> &'static str {
        match self {
            RibbonTab::Home => "主页",
            RibbonTab::Definitions => "定义",
            RibbonTab::Geometry => "几何",
            RibbonTab::Materials => "材料",
            RibbonTab::Physics => "物理场",
            RibbonTab::Mesh => "网格",
            RibbonTab::Study => "研究",
            RibbonTab::Results => "结果",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ResultView {
    Surface,
    Slice,
    Probes,
    CutLine,
    DerivedValues,
    Dataset(usize),
    PlotGroup(usize),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Selection {
    Parameters,
    Functions,
    Variables,
    EquationView,
    CoordSystems,
    IdentityPairs,
    NamedSelections,
    NamedSelection(usize),
    MaterialLibrary,
    Geometry,
    GeometryFeature(usize),
    Materials,
    Physics,
    Mesh,
    Study,
    Results(ResultView),
}

impl Selection {
    pub fn title(self) -> &'static str {
        match self {
            Selection::Parameters => "参数",
            Selection::Functions => "函数",
            Selection::Variables => "变量",
            Selection::EquationView => "方程视图",
            Selection::CoordSystems => "坐标系",
            Selection::IdentityPairs => "一致对",
            Selection::NamedSelections => "命名选择集",
            Selection::NamedSelection(_) => "命名选择集",
            Selection::MaterialLibrary => "材料库",
            Selection::Geometry => "几何",
            Selection::GeometryFeature(_) => "几何图元",
            Selection::Materials => "材料",
            Selection::Physics => "物理场",
            Selection::Mesh => "网格",
            Selection::Study => "研究",
            Selection::Results(ResultView::Surface) => "3D 表面云图",
            Selection::Results(ResultView::Slice) => "剖切面云图",
            Selection::Results(ResultView::Probes) => "点探针",
            Selection::Results(ResultView::CutLine) => "1D 剖线图",
            Selection::Results(ResultView::DerivedValues) => "衍生值",
            Selection::Results(ResultView::Dataset(_)) => "数据集",
            Selection::Results(ResultView::PlotGroup(_)) => "绘图组",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DockTab {
    ModelBuilder,
    Settings,
    Graphics,
    Messages,
    Plots,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LogLevel {
    Info,
    Success,
    Warn,
    Error,
}

#[derive(Clone, Debug)]
pub struct LogEntry {
    pub time: String,
    pub level: LogLevel,
    pub text: String,
}

fn next_solution_gen() -> u64 {
    use std::sync::atomic::AtomicU64;
    static NEXT_GEN: AtomicU64 = AtomicU64::new(1);
    NEXT_GEN.fetch_add(1, Ordering::Relaxed)
}

fn finite_minmax(vals: &[f64]) -> (f32, f32) {
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            mn = mn.min(v);
            mx = mx.max(v);
        }
    }
    (
        if mn.is_finite() { mn as f32 } else { 0.0 },
        if mx.is_finite() { mx as f32 } else { 1.0 },
    )
}

#[derive(Clone, Debug)]
pub struct SolutionData {
    pub generation: u64,
    pub cases: Vec<Arc<CaseSolution>>,
    pub physics: PhysicsKind,
    pub active_case: usize,
    pub external: bool,
    pub sweep_parameter: Option<String>,
    pub is_transient: bool,
}

#[derive(Clone, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y: f32,
    pub radius: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: -0.93,
            pitch: 0.52,
            distance: 0.35,
            fov_y: 0.5585,
            radius: 0.07,
        }
    }
}

impl OrbitCamera {
    pub fn fit(&mut self, center: [f64; 3], radius: f64, aspect: f32) {
        self.target = Vec3::new(center[0] as f32, center[1] as f32, center[2] as f32);
        self.radius = (radius as f32).max(1e-4);
        let half = self.fov_y * 0.5;
        let mut d = self.radius / half.tan() * 1.16;
        if aspect < 1.0 {
            d /= aspect.max(0.45);
        }
        self.distance = d.clamp(self.radius * 0.6, self.radius * 100.0);
        self.yaw = -0.93;
        self.pitch = 0.52;
    }

    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        self.target
            + self.distance * Vec3::new(cp * self.yaw.cos(), cp * self.yaw.sin(), self.pitch.sin())
    }

    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let forward = (self.target - self.eye()).normalize_or_zero();
        let right = forward.cross(Vec3::Z).normalize_or_zero();
        let up = right.cross(forward);
        (forward, right, up)
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye(), self.target, Vec3::Z)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        let near = (self.distance * 0.02).max(1e-5);
        let far = self.distance + self.radius * 12.0 + 1.0;
        Mat4::perspective_rh(self.fov_y, aspect.max(0.01), near, far)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.008;
        self.pitch = (self.pitch - dy * 0.008).clamp(-1.45, 1.45);
    }

    pub fn pan(&mut self, dx: f32, dy: f32, viewport_height: f32) {
        let (_, right, up) = self.basis();
        let wpp = 2.0 * self.distance * (self.fov_y * 0.5).tan() / viewport_height.max(1.0);
        self.target += (-right * dx + up * dy) * wpp;
    }

    pub fn zoom(&mut self, scroll: f32) {
        self.distance = (self.distance * (-scroll * 0.0015).exp())
            .clamp(self.radius * 0.08, self.radius * 60.0);
    }

    /// Build a world-space ray from normalised device coordinates (x right, y up).
    pub fn ray(&self, ndc_x: f32, ndc_y: f32, aspect: f32) -> (Vec3, Vec3) {
        let inv = self.view_proj(aspect).inverse();
        let near = inv * glam::Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far = inv * glam::Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let near = near.truncate() / near.w;
        let far = far.truncate() / far.w;
        (near, (far - near).normalize_or_zero())
    }

    pub fn project(&self, world: Vec3, rect: Rect, aspect: f32) -> Option<Pos2> {
        let clip = self.view_proj(aspect) * glam::Vec4::new(world.x, world.y, world.z, 1.0);
        if clip.w <= 1e-6 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.z < -0.1 || ndc.z > 1.1 {
            return None;
        }
        Some(Pos2::new(
            rect.left() + (ndc.x * 0.5 + 0.5) * rect.width(),
            rect.top() + (1.0 - (ndc.y * 0.5 + 0.5)) * rect.height(),
        ))
    }
}

pub struct SceneCache {
    pub rev: u64,
    pub tris: Vec<SurfaceTri>,
    pub wire: Vec<([f32; 3], [f32; 3])>,
    pub arrows: Vec<([f32; 3], [f32; 3])>,
    pub arrow_color: [f32; 4],
    pub colored_lines: Vec<([f32; 3], [f32; 3], [f32; 4])>,
    pub field_symbol: String,
    pub field_unit: String,
    pub contour: bool,
    pub vmin: f32,
    pub vmax: f32,
    pub mode: DisplayMode,
    pub clip_active: bool,
    pub clip_plane: Option<(ResolvedClipPlane, Bounds)>,
    pub clip_plane_ortho: Option<(ClipAxis, f32)>,
    pub display_bbox: Option<Bounds>,
    pub raw_topology_transformed: bool,
    pub wire_color: [f32; 4],
    pub highlight: f32,
    pub filter_stats: Option<FilterStats>,
    /// Precomputed camera-side `(stats, rescaled_range)` for `[+normal, -normal]` when
    /// both `clip_active` and `filter_enabled` are active, keeping both halves in `tris`.
    pub filter_clip_sides: Option<[ClipSideFilterCache; 2]>,
}

/// Per-camera-side filter hit statistics and optional rescaled scalar range under clipping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipSideFilterCache {
    pub stats: FilterStats,
    pub rescaled_range: Option<(f32, f32)>,
}

/// Single 3D viewport click-to-evaluate record (#84).
#[derive(Clone, Debug)]
pub struct ClickEvalRecord {
    pub world_pos: [f64; 3],
    /// Material (undeformed) coordinate for pinning as a persistent `ProbeDef`.
    pub probe_pos: [f64; 3],
    pub primary_label: String,
    pub primary_value: Option<f64>,
    pub primary_unit: String,
    pub active_label: String,
    pub active_value: Option<f64>,
    pub active_unit: String,
    pub active_error: Option<String>,
    pub boundary_id: u32,
    pub domain: u32,
}

impl Default for SceneCache {
    fn default() -> Self {
        Self {
            rev: u64::MAX,
            tris: Vec::new(),
            wire: Vec::new(),
            arrows: Vec::new(),
            arrow_color: [0.88, 0.22, 0.12, 0.92],
            colored_lines: Vec::new(),
            field_symbol: String::new(),
            field_unit: String::new(),
            contour: false,
            vmin: 0.0,
            vmax: 1.0,
            mode: DisplayMode::Geometry,
            clip_active: false,
            clip_plane: None,
            clip_plane_ortho: None,
            display_bbox: None,
            raw_topology_transformed: false,
            wire_color: [1.0, 1.0, 1.0, 0.3],
            highlight: 0.0,
            filter_stats: None,
            filter_clip_sides: None,
        }
    }
}

pub struct ScreenshotState {
    pub path: PathBuf,
    pub frame: u64,
    pub saved: bool,
    pub saved_at: u64,
    pub last_request: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct FrameExportRestoreState {
    pub active_case: usize,
    pub legacy_case: usize,
    pub dset1_case: Option<usize>,
    pub deform_enabled: bool,
    pub deform_anim_active: bool,
    pub deform_anim_playing: bool,
    pub deform_anim_phase: f32,
    pub deform_anim_case_ptr: usize,
    pub transient_playing: bool,
    pub active_click_eval: Option<ClickEvalRecord>,
    pub click_eval_history: Vec<ClickEvalRecord>,
}

pub struct FrameExportState {
    pub config: crate::model::AnimationExportConfig,
    pub source: crate::model::AnimationFrameSource,
    pub solution_generation: u64,
    pub output_path: PathBuf,
    pub writer: Option<crate::results::AnimationWriter>,
    pub total_frames: usize,
    pub current_frame: usize,
    pub wait_frames: u32,
    pub requested: bool,
    pub restore: FrameExportRestoreState,
}

#[derive(Clone, Debug)]
pub struct MeshQualityViewState {
    pub report: Option<std::sync::Arc<crate::mesh_quality::MeshQualityReport>>,
    pub report_revision: u64,
    pub mesh_revision: u64,
    pub view_enabled: bool,
    pub metric: crate::mesh_quality::QualityMetric,
    pub filter_enabled: bool,
    pub filter_threshold: f64,
    pub filter_below: bool,
    pub outer_wireframe: bool,
    pub filtered_count: usize,
}

impl Default for MeshQualityViewState {
    fn default() -> Self {
        Self {
            report: None,
            report_revision: 0,
            mesh_revision: 0,
            view_enabled: false,
            metric: crate::mesh_quality::QualityMetric::ScaledJacobian,
            filter_enabled: false,
            filter_threshold: crate::mesh_quality::SJ_WARNING_THRESHOLD,
            filter_below: true,
            outer_wireframe: true,
            filtered_count: 0,
        }
    }
}

impl MeshQualityViewState {
    pub fn bump_mesh_revision(&mut self) {
        self.mesh_revision = self.mesh_revision.wrapping_add(1);
        self.report = None;
        self.filtered_count = 0;
    }

    pub fn set_report(&mut self, report: crate::mesh_quality::MeshQualityReport) {
        self.report_revision = self.mesh_revision;
        self.report = Some(std::sync::Arc::new(report));
    }

    pub fn ensure_report(&mut self, mesh: &MeshData) -> std::sync::Arc<crate::mesh_quality::MeshQualityReport> {
        if self.report.is_none() || self.report_revision != self.mesh_revision {
            self.report = Some(std::sync::Arc::new(crate::mesh_quality::evaluate_mesh(mesh)));
            self.report_revision = self.mesh_revision;
        }
        std::sync::Arc::clone(self.report.as_ref().expect("report populated"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshSig {
    pub preset: crate::model::MeshPreset,
    pub feature_angle_bits: u64,
    pub domain_factors: Vec<(usize, u64)>,
    pub local_rules: Vec<(String, bool, crate::model::LocalSizeTarget, u64, u64)>,
    /// Snapshot of `(selection_id, serialized (dim, rule))` for every `NamedSelection`
    /// referenced by a local size rule so edits to the selection invalidate mesh state.
    pub referenced_ns_specs: Vec<(String, Option<String>)>,
    pub curvature: (bool, u32, u64),
}

impl Default for MeshSig {
    fn default() -> Self {
        Self {
            preset: crate::model::MeshPreset::Normal,
            feature_angle_bits: 35.0_f64.to_bits(),
            domain_factors: Vec::new(),
            local_rules: Vec::new(),
            referenced_ns_specs: Vec::new(),
            curvature: (false, 12, 0.002_f64.to_bits()),
        }
    }
}

pub struct WorkbenchApp {
    pub project: Project,
    pub history: history::UndoHistory,
    pub project_path: Option<PathBuf>,
    pub theme_mode: ThemeMode,
    pub pal: Palette,
    pub selection: Selection,
    pub active_ribbon: RibbonTab,
    /// Mirrors the COMSOL desktop ribbon behaviour: the ribbon can
    /// collapse to its tab strip and expand again on click/double-click.
    pub ribbon_minimized: bool,
    /// Model Builder "Filter Text" query (empty = full tree).
    pub tree_filter: String,
    pub expanded: HashSet<String>,
    pub dock: DockState<DockTab>,
    pub renderer: Option<ViewportRenderer>,
    pub render_error: Option<String>,
    pub camera: OrbitCamera,
    pub last_viewport_size: [f32; 2],
    pub params: HashMap<String, f64>,
    pub param_evals: Vec<ParamEval>,
    pub features: Vec<ResolvedFeature>,
    pub geometry_error: Option<String>,
    pub preview: Option<PreviewScene>,
    pub mesh: Option<Arc<MeshData>>,
    pub mesh_stale: bool,
    pub mesh_quality: MeshQualityViewState,
    pub amr_mesh_override: Option<Arc<MeshData>>,
    pub measure_pt_a: [String; 3],
    pub measure_pt_b: [String; 3],
    pub cutline_overlay_multi: bool,
    pub solution: Option<SolutionData>,
    pub solving: bool,
    pub solve_is_external: bool,
    pub solve_started_at: Option<Instant>,
    pub solver_rx: Option<Receiver<SolverMsg>>,
    pub cancel: Arc<AtomicBool>,
    pub live_convergence: Vec<ConvergencePoint>,
    pub live_case: (usize, usize),
    pub live_iter: usize,
    pub live_max_iter: u32,
    pub live_residual: f64,
    pub live_param_value: Option<f64>,
    pub logs: VecDeque<LogEntry>,
    pub start_time: Instant,
    pub selected_boundary: Option<u32>,
    pub selected_domain: Option<usize>,
    pub pick_mode: crate::topology::EntityDim,
    pub picked_entities: Vec<u32>,
    pub hovered_entity: Option<u32>,
    pub new_ns_name: String,
    pub target_ns_idx: usize,
    pub scene_rev: u64,
    pub result_cache_rev: u64,
    pub scene_cache: SceneCache,
    pub probes: Vec<ProbeEval>,
    pub probes_label: String,
    pub probes_unit: String,
    pub cut_line: CutLineResult,
    pub cut_line_label: String,
    pub cut_line_unit: String,
    pub active_cut_line_def: Option<crate::model::CutLineDef>,
    pub sweep_plot: Vec<(f64, f64)>,
    pub dataset_eval_cache: Option<(u64, String, Result<Arc<ResolvedDataset>, String>)>,
    pub derived_eval_cache: Option<(u64, u64, Vec<DerivedSweepRow>)>,
    pub plot_eval_error: Option<String>,
    pub filter_eval_error: Option<String>,
    pub sample_eval_error: Option<String>,
    pub result_click_eval_mode: bool,
    pub active_click_eval: Option<ClickEvalRecord>,
    pub click_eval_history: Vec<ClickEvalRecord>,
    pub active_solve_sweep_param: Option<String>,
    pub active_solve_is_transient: bool,
    pub deform_anim_playing: bool,
    pub deform_anim_active: bool,
    pub deform_anim_case_ptr: usize,
    pub deform_anim_tick_only: bool,
    pub deform_anim_phase: f32,
    pub deform_anim_speed: f32,
    pub deform_anim_last_tick: Instant,
    pub transient_playing: bool,
    pub transient_loop: bool,
    pub transient_speed: f32,
    pub transient_last_tick: Instant,
    pub frame_export: Option<FrameExportState>,
    pub last_viewport_rect: Option<egui::Rect>,
    pub plot_series_id: Option<String>,
    pub frf_db_scale: bool,
    pub frf_show_phase: bool,
    pub frf_phase_cache_gen: Option<u64>,
    pub frf_phase_cache: Vec<[f64; 2]>,
    solve_scene_rev: u64,
    pub screenshot: Option<ScreenshotState>,
    pub auto_solve_pending: bool,
    pub font_desc: String,
    pub show_help: bool,
    pub show_wizard: bool,
    pub wizard_cfg: crate::model::ModelWizardConfig,
    pub wizard_step: usize,
    pub show_library: bool,
    pub library_category: Option<crate::model::LibraryCategory>,
    pub library_query: String,
    pub show_toolchain: bool,
    pub elmer_bin: String,
    pub toolchain_reports: Vec<crate::toolchain::ToolProbeReport>,
    pub toolchain_probing: bool,
    pub toolchain_probe_rx: Option<std::sync::mpsc::Receiver<Vec<crate::toolchain::ToolProbeReport>>>,
    pub toolchain_override_dirty: [bool; 4],
    pub toolchain_probe_key: Option<[String; 4]>,
    pub toolchain_urls: [String; 4],
    pub toolchain_sha256s: [String; 4],
    pub toolchain_deploying: Option<crate::toolchain::ToolchainKind>,
    pub toolchain_deploy_rx: Option<std::sync::mpsc::Receiver<crate::toolchain::DeployMsg>>,
    pub toolchain_deploy_cancel: Arc<AtomicBool>,
    pub toolchain_log: Vec<String>,
    pub show_measure: bool,
    pub measure: Option<Measurements>,
    pub show_query: bool,
    pub query_domains: Vec<DomainMeasure>,
    pub show_array: bool,
    pub array_nx: usize,
    pub array_ny: usize,
    pub array_nz: usize,
    pub array_dx: String,
    pub array_dy: String,
    pub array_dz: String,
    pub array_use_csys: bool,
    pub show_split: bool,
    pub split_nx: usize,
    pub split_ny: usize,
    pub split_nz: usize,
    pub show_mirror: bool,
    pub mirror_axis: usize,
    pub show_scale: bool,
    pub scale_factor: String,
    pub show_boolean: bool,
    pub boolean_op: crate::model::BooleanOp,
    pub boolean_a: usize,
    pub boolean_b: usize,
    pub boolean_keep_inputs: bool,
    pub show_combine: bool,
    pub combine_selected: Vec<bool>,
    pub combine_keep_inputs: bool,
    pub math_cache: MathCache,
    pub show_box_selection: bool,
    pub sel_name: String,
    pub sel_min: [String; 3],
    pub sel_max: [String; 3],
    pub show_export: bool,
    pub export_dir: String,
    pub export_log: Vec<String>,
    pub elmer_mode: crate::sif::ElmerPhysicsMode,
    pub elmer_transient: bool,
    pub elmer_dt: String,
    pub elmer_steps: String,
    pub elmer_out_interval: String,
    pub elmer_bdf_order: u32,
    pub show_elmer_sif_preview: bool,
    pub elmer_sif_preview: String,
    pub elmer_sif_preview_error: Option<String>,
    pub show_calculix: bool,
    pub calculix_dir: String,
    pub calculix_bin: String,
    pub calculix_nlgeom: bool,
    pub calculix_log: Vec<String>,
    pub calculix_solver_cache: Option<(String, Result<String, String>)>,
    pub show_openfoam: bool,
    pub openfoam_dir: String,
    pub openfoam_bin: String,
    pub openfoam_turbulence: crate::openfoam::OpenFoamTurbulence,
    pub openfoam_max_iter: String,
    pub openfoam_log: Vec<String>,
    pub openfoam_solver_cache: Option<((String, String), Result<String, String>)>,
    pub show_gmsh: bool,
    pub gmsh_dir: String,
    pub gmsh_bin: String,
    pub gmsh_use_cad: bool,
    pub gmsh_cad_path: String,
    pub gmsh_target_size: String,
    pub gmsh_log: Vec<String>,
    pub gmsh_bin_cache: Option<(String, Result<String, String>)>,
    pub gmsh_running: bool,
    pub gmsh_rx: Option<std::sync::mpsc::Receiver<Result<(Arc<MeshData>, std::path::PathBuf, Vec<String>), String>>>,
    pub gmsh_cancel: Arc<AtomicBool>,
    pub gmsh_launch_rev: u64,
    pub gmsh_launched_parametric: bool,
    pub project_rev: u64,
    pub gmsh_bnds_need_review: bool,
    pub gmsh_launch_mesh_sig: MeshSig,
}

impl WorkbenchApp {
    pub fn new(cc: &eframe::CreationContext<'_>, opts: StartupOptions) -> Self {
        let theme_mode = ThemeMode::Light;
        let pal = apply_theme(&cc.egui_ctx, theme_mode);
        let font_desc = fonts::install_fonts(&cc.egui_ctx);

        let (renderer, render_error) = match cc.wgpu_render_state.as_ref() {
            Some(rs) => match ViewportRenderer::new(rs) {
                Ok(r) => (Some(r), None),
                Err(e) => (None, Some(e)),
            },
            None => (None, Some("eframe 未提供 wgpu 渲染状态，无法创建离屏视口".to_owned())),
        };

        let initial_project = Project::demo();
        let initial_history = history::UndoHistory::new(&initial_project);
        let mut app = Self {
            project: initial_project,
            history: initial_history,
            project_path: None,
            theme_mode,
            pal,
            selection: Selection::Parameters,
            active_ribbon: RibbonTab::Home,
            ribbon_minimized: false,
            tree_filter: String::new(),
            expanded: default_expanded(),
            dock: build_dock(),
            renderer,
            render_error,
            camera: OrbitCamera::default(),
            last_viewport_size: [800.0, 520.0],
            params: HashMap::new(),
            param_evals: Vec::new(),
            features: Vec::new(),
            geometry_error: None,
            preview: None,
            mesh: None,
            mesh_stale: false,
            mesh_quality: MeshQualityViewState::default(),
            amr_mesh_override: None,
            measure_pt_a: ["0".into(), "0".into(), "0".into()],
            measure_pt_b: ["0.1".into(), "0".into(), "0".into()],
            cutline_overlay_multi: false,
            solution: None,
            solving: false,
            solve_is_external: false,
            solve_started_at: None,
            solver_rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            live_convergence: Vec::new(),
            live_case: (0, 1),
            live_iter: 0,
            live_max_iter: 0,
            live_residual: 1.0,
            live_param_value: None,
            logs: VecDeque::new(),
            start_time: Instant::now(),
            selected_boundary: None,
            selected_domain: None,
            pick_mode: crate::topology::EntityDim::Face,
            picked_entities: Vec::new(),
            hovered_entity: None,
            new_ns_name: String::new(),
            target_ns_idx: 0,
            scene_rev: 1,
            result_cache_rev: 0,
            scene_cache: SceneCache::default(),
            probes: Vec::default(),
            probes_label: String::default(),
            probes_unit: String::default(),
            cut_line: CutLineResult::default(),
            cut_line_label: String::default(),
            cut_line_unit: String::default(),
            active_cut_line_def: None,
            sweep_plot: Vec::default(),
            dataset_eval_cache: None,
            derived_eval_cache: None,
            plot_eval_error: None,
            filter_eval_error: None,
            sample_eval_error: None,
            result_click_eval_mode: true,
            active_click_eval: None,
            click_eval_history: Vec::new(),
            active_solve_sweep_param: None,
            active_solve_is_transient: false,
            deform_anim_playing: false,
            deform_anim_active: false,
            deform_anim_case_ptr: 0,
            deform_anim_tick_only: false,
            deform_anim_phase: 0.0,
            deform_anim_speed: 1.0,
            deform_anim_last_tick: Instant::now(),
            transient_playing: false,
            transient_loop: true,
            transient_speed: 1.0,
            transient_last_tick: Instant::now(),
            frame_export: None,
            last_viewport_rect: None,
            plot_series_id: None,
            frf_db_scale: false,
            frf_show_phase: false,
            frf_phase_cache_gen: None,
            frf_phase_cache: Vec::new(),
            solve_scene_rev: 0,
            screenshot: opts.screenshot.clone().map(|path| ScreenshotState {
                path,
                frame: 0,
                saved: false,
                saved_at: 0,
                last_request: None,
            }),
            auto_solve_pending: opts.screenshot.is_some(),
            font_desc,
            show_help: false,
            show_wizard: false,
            wizard_cfg: crate::model::ModelWizardConfig::default(),
            wizard_step: 0,
            show_library: false,
            library_category: None,
            library_query: String::new(),
            show_toolchain: false,
            elmer_bin: String::new(),
            toolchain_reports: Vec::new(),
            toolchain_probing: false,
            toolchain_probe_rx: None,
            toolchain_override_dirty: [false; 4],
            toolchain_probe_key: None,
            toolchain_urls: crate::toolchain::ToolchainKind::ALL
                .map(|k| k.default_portable_spec().default_url.to_owned()),
            toolchain_sha256s: std::array::from_fn(|_| String::new()),
            toolchain_deploying: None,
            toolchain_deploy_rx: None,
            toolchain_deploy_cancel: Arc::new(AtomicBool::new(false)),
            toolchain_log: Vec::new(),
            show_measure: false,
            measure: None,
            show_query: false,
            query_domains: Vec::new(),
            show_array: false,
            array_nx: 2,
            array_ny: 1,
            array_nz: 1,
            array_dx: "0.02".into(),
            array_dy: "0".into(),
            array_dz: "0".into(),
            array_use_csys: false,
            show_split: false,
            split_nx: 2,
            split_ny: 1,
            split_nz: 1,
            show_mirror: false,
            mirror_axis: 0,
            show_scale: false,
            scale_factor: "0.5".into(),
            show_boolean: false,
            boolean_op: crate::model::BooleanOp::Union,
            boolean_a: 0,
            boolean_b: 1,
            boolean_keep_inputs: false,
            show_combine: false,
            combine_selected: Vec::new(),
            combine_keep_inputs: false,
            math_cache: MathCache::default(),
            show_box_selection: false,
            sel_name: "sel1".into(),
            sel_min: ["-L/2", "-W/2", "-H/2"].map(String::from),
            sel_max: ["L/2", "W/2", "-H/2"].map(String::from),
            show_export: false,
            export_dir: "physiccraft_elmer".into(),
            export_log: Vec::new(),
            elmer_mode: crate::sif::ElmerPhysicsMode::Auto,
            elmer_transient: false,
            elmer_dt: "0.1".into(),
            elmer_steps: "20".into(),
            elmer_out_interval: "1".into(),
            elmer_bdf_order: 2,
            show_elmer_sif_preview: false,
            elmer_sif_preview: String::default(),
            elmer_sif_preview_error: None,
            show_calculix: false,
            calculix_dir: "physiccraft_calculix".into(),
            calculix_bin: String::new(),
            calculix_nlgeom: false,
            calculix_log: Vec::new(),
            calculix_solver_cache: None,
            show_openfoam: false,
            openfoam_dir: "physiccraft_openfoam".into(),
            openfoam_bin: String::new(),
            openfoam_turbulence: crate::openfoam::OpenFoamTurbulence::Laminar,
            openfoam_max_iter: "400".into(),
            openfoam_log: Vec::new(),
            openfoam_solver_cache: None,
            show_gmsh: false,
            gmsh_dir: "physiccraft_gmsh".into(),
            gmsh_bin: String::new(),
            gmsh_use_cad: false,
            gmsh_cad_path: String::new(),
            gmsh_target_size: String::new(),
            gmsh_log: Vec::new(),
            gmsh_bin_cache: None,
            gmsh_running: false,
            gmsh_rx: None,
            gmsh_cancel: Arc::new(AtomicBool::new(false)),
            gmsh_launch_rev: 0,
            gmsh_launched_parametric: false,
            project_rev: 1,
            gmsh_bnds_need_review: false,
            gmsh_launch_mesh_sig: MeshSig::default(),
        };

        app.push_log(LogLevel::Info, format!("界面字体: {}", app.font_desc));
        app.push_log(
            LogLevel::Info,
            if app.renderer.is_some() {
                "wgpu 离屏渲染器已就绪（Rgba8Unorm + Depth32Float + 4×MSAA）".to_owned()
            } else {
                format!("wgpu 渲染器不可用: {}", app.render_error.clone().unwrap_or_default())
            },
        );

        let mut loaded = false;
        if let Some(path) = &opts.open_project {
            match std::fs::read_to_string(path)
                .map_err(|e| format!("无法读取工程文件: {e}"))
                .and_then(|t| Project::from_json(&t))
            {
                Ok(p) => {
                    app.load_project(p, Some(path.clone()));
                    app.push_log(LogLevel::Success, format!("已打开工程: {}", path.display()));
                    loaded = true;
                }
                Err(e) => app.push_log(LogLevel::Error, format!("打开工程失败: {e}")),
            }
        }
        if !loaded {
            app.load_project(Project::demo(), None);
            app.push_log(
                LogLevel::Info,
                "已加载内置演示案例：带局部热源与对流散热的 3D 金属散热块。点击“生成网格”→“计算”运行有限元求解。",
            );
        }
        // Optional deterministic scene selection for automated screenshot checks:
        // WB_SHOT_SCENE = slice | light | params | physics | geometry | mesh | electro | probes | cutline | filter
        if let Ok(scene) = std::env::var("WB_SHOT_SCENE") {
            match scene.trim() {
                "slice" => {
                    app.project.results.mode = DisplayMode::SliceContour;
                    app.project.results.clip_enabled = true;
                    app.project.results.clip_show_slice = true;
                    app.selection = Selection::Results(ResultView::Slice);
                    app.active_ribbon = RibbonTab::Results;
                }
                "light" => {
                    if app.theme_mode != ThemeMode::Light {
                        app.action_toggle_theme(&cc.egui_ctx);
                    }
                }
                "minimized" => {
                    app.ribbon_minimized = true;
                }
                "filter" => {
                    app.auto_solve_pending = false;
                    app.tree_filter = "网格".to_owned();
                    app.selection = Selection::Mesh;
                    app.active_ribbon = RibbonTab::Mesh;
                }
                "dark" => {
                    if app.theme_mode != ThemeMode::Dark {
                        app.action_toggle_theme(&cc.egui_ctx);
                    }
                }
                "params" => {
                    app.auto_solve_pending = false;
                    app.selection = Selection::Parameters;
                    app.active_ribbon = RibbonTab::Definitions;
                }
                "physics" => {
                    app.auto_solve_pending = false;
                    app.selection = Selection::Physics;
                    app.active_ribbon = RibbonTab::Physics;
                    app.selected_boundary = Some(6);
                }
                "geometry" => {
                    app.auto_solve_pending = false;
                    app.selection = Selection::Geometry;
                    app.active_ribbon = RibbonTab::Geometry;
                }
                "mesh" => {
                    app.auto_solve_pending = false;
                    app.do_generate_mesh();
                    app.selection = Selection::Mesh;
                    app.active_ribbon = RibbonTab::Mesh;
                }
                "electro" => {
                    app.project.physics.kind = PhysicsKind::Electrostatics;
                    app.selection = Selection::Physics;
                    app.active_ribbon = RibbonTab::Physics;
                    app.recompute_model(false);
                }
                "probes" => {
                    app.selection = Selection::Results(ResultView::Probes);
                    app.active_ribbon = RibbonTab::Results;
                }
                "cutline" => {
                    app.selection = Selection::Results(ResultView::CutLine);
                    app.active_ribbon = RibbonTab::Results;
                }
                "plots" => {
                    app.selection = Selection::Results(ResultView::CutLine);
                    app.active_ribbon = RibbonTab::Results;
                    app.focus_dock_tab(DockTab::Plots);
                }
                "sweep" => {
                    app.project.study.kind = StudyKind::Parametric;
                    app.project.study.sweep_parameter = "h_conv".into();
                    app.project.study.sweep_values = "10, 25, 50, 100".into();
                    app.selection = Selection::Results(ResultView::CutLine);
                    app.active_ribbon = RibbonTab::Results;
                    app.focus_dock_tab(DockTab::Plots);
                }
                "functions" => {
                    app.auto_solve_pending = false;
                    app.selection = Selection::Functions;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.expanded.insert("functions".into());
                }
                "variables" => {
                    app.auto_solve_pending = false;
                    app.selection = Selection::Variables;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.expanded.insert("variables".into());
                }
                "export" => {
                    app.auto_solve_pending = false;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.show_export = true;
                }
                "box_sel" => {
                    app.auto_solve_pending = false;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.show_box_selection = true;
                }
                "measure" => {
                    app.auto_solve_pending = false;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.action_measure();
                }
                "query" => {
                    app.auto_solve_pending = false;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.action_query();
                }
                "array" => {
                    app.auto_solve_pending = false;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.show_array = true;
                }
                "split" => {
                    app.auto_solve_pending = false;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.selection = Selection::GeometryFeature(0);
                    app.recompute_model(false);
                    app.show_split = true;
                }
                "split_done" => {
                    app.auto_solve_pending = false;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.selection = Selection::GeometryFeature(0);
                    app.recompute_model(false);
                    app.action_split(2, 1, 1);
                }
                "mirror" => {
                    app.auto_solve_pending = false;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.selection = Selection::GeometryFeature(0);
                    app.recompute_model(false);
                    app.show_mirror = true;
                }
                "mirror_done" => {
                    app.auto_solve_pending = false;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.selection = Selection::GeometryFeature(0);
                    app.recompute_model(false);
                    app.action_mirror(0);
                }
                "scale" => {
                    app.auto_solve_pending = false;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.selection = Selection::GeometryFeature(0);
                    app.recompute_model(false);
                    app.show_scale = true;
                }
                "scale_done" => {
                    app.auto_solve_pending = false;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.selection = Selection::GeometryFeature(0);
                    app.recompute_model(false);
                    app.action_scale("0.5");
                }
                "equations" => {
                    app.auto_solve_pending = false;
                    app.selection = Selection::EquationView;
                    app.active_ribbon = RibbonTab::Definitions;
                }
                "csys" => {
                    app.auto_solve_pending = false;
                    app.selection = Selection::CoordSystems;
                    app.active_ribbon = RibbonTab::Definitions;
                    app.expanded.insert("csys".into());
                }
                _ => {}
            }
            app.invalidate_results();
        }
        app
    }

    pub fn push_log(&mut self, level: LogLevel, text: impl Into<String>) {
        let time = format!("{:6.1}s", self.start_time.elapsed().as_secs_f32());
        self.logs.push_back(LogEntry { time, level, text: text.into() });
        while self.logs.len() > 600 {
            self.logs.pop_front();
        }
    }

    pub fn log_info(&mut self, text: impl Into<String>) {
        self.push_log(LogLevel::Info, text);
    }

    pub fn log_success(&mut self, text: impl Into<String>) {
        self.push_log(LogLevel::Success, text);
    }

    pub fn log_warn(&mut self, text: impl Into<String>) {
        self.push_log(LogLevel::Warn, text);
    }

    pub fn log_error(&mut self, text: impl Into<String>) {
        self.push_log(LogLevel::Error, text);
    }

    pub fn invalidate_results(&mut self) {
        self.deform_anim_tick_only = false;
        self.scene_rev = self.scene_rev.wrapping_add(1);
    }

    pub fn history_locked(&self) -> bool {
        self.solving || self.gmsh_running || self.frame_export.is_some()
    }

    pub fn can_undo(&self) -> bool {
        !self.history_locked() && self.history.can_undo()
    }

    pub fn can_redo(&self) -> bool {
        !self.history_locked() && self.history.can_redo()
    }

    pub fn action_undo(&mut self) {
        if self.history_locked() {
            self.push_log(LogLevel::Warn, "求解、网格生成或动画导出正在运行，暂不可撤销。");
            return;
        }
        if let Some(prev) = self.history.undo(&self.project) {
            self.restore_project_snapshot(prev);
            self.push_log(
                LogLevel::Info,
                format!(
                    "已撤销（剩余可撤销 {} 步，可重做 {} 步）",
                    self.history.undo_count(),
                    self.history.redo_count()
                ),
            );
        }
    }

    pub fn action_redo(&mut self) {
        if self.history_locked() {
            self.push_log(LogLevel::Warn, "求解、网格生成或动画导出正在运行，暂不可重做。");
            return;
        }
        if let Some(next) = self.history.redo(&self.project) {
            self.restore_project_snapshot(next);
            self.push_log(
                LogLevel::Info,
                format!(
                    "已重做（剩余可撤销 {} 步，可重做 {} 步）",
                    self.history.undo_count(),
                    self.history.redo_count()
                ),
            );
        }
    }

    fn restore_project_snapshot(&mut self, mut snapshot: Project) {
        let old_project = self.project.clone();
        let old_mesh_sig = self.current_mesh_sig();

        snapshot.results.ensure_defaults();
        let visual_only = history::solver_inputs_equal(&old_project, &snapshot);
        self.project = snapshot;

        // Clamp selections so indices never point past restored collections.
        match self.selection {
            Selection::GeometryFeature(i) if i >= self.project.geometry.len() => {
                self.selection = Selection::Geometry;
            }
            Selection::Results(ResultView::Dataset(i)) if i >= self.project.results.datasets.len() => {
                self.selection = Selection::Results(ResultView::Surface);
            }
            Selection::Results(ResultView::PlotGroup(i)) if i >= self.project.results.plot_groups.len() => {
                self.selection = Selection::Results(ResultView::Surface);
            }
            Selection::NamedSelection(i) if i >= self.project.named_selections.len() => {
                self.selection = Selection::NamedSelections;
            }
            _ => {}
        }
        if self.project.named_selections.is_empty() {
            self.target_ns_idx = 0;
        } else {
            self.target_ns_idx = self.target_ns_idx.min(self.project.named_selections.len() - 1);
        }
        if self.selected_domain.is_some_and(|d| d >= self.project.geometry.len()) {
            self.selected_domain = None;
        }

        self.dataset_eval_cache = None;
        self.derived_eval_cache = None;
        self.plot_eval_error = None;
        self.filter_eval_error = None;
        self.sample_eval_error = None;
        self.active_click_eval = None;

        if visual_only {
            // Display-only change (colormap, wireframe, clip, probe, cut line,
            // plot group, etc.): preserve the computed solution and mesh.
            if let Some(sol) = &mut self.solution {
                if !sol.cases.is_empty() {
                    let next_case = self.project.results.active_case.min(sol.cases.len() - 1);
                    if sol.active_case != next_case {
                        sol.active_case = next_case;
                        self.clear_click_eval_history();
                    }
                }
            }
            self.invalidate_results();
            return;
        }

        if self.project.mesh.imported_mesh_path != old_project.mesh.imported_mesh_path
            || self.project.geometry_finalization != old_project.geometry_finalization
        {
            self.clear_mesh();
            self.amr_mesh_override = None;
            self.mesh_stale = false;
        } else if self.current_mesh_sig() != old_mesh_sig && self.mesh.is_some() {
            self.mesh_stale = true;
        }

        self.solution = None;
        self.clear_click_eval_history();
        self.picked_entities.clear();
        self.hovered_entity = None;
        self.live_convergence.clear();
        self.transient_playing = false;
        self.deform_anim_playing = false;
        self.deform_anim_active = false;

        self.recompute_model(false);
        self.gmsh_bnds_need_review = self
            .mesh
            .as_ref()
            .is_some_and(|m| self.has_invalid_boundary_conditions(m.boundaries.len() as u32));
        self.invalidate_results();
        // Keep baseline aligned if recompute_model normalized domain conditions.
        self.history.absorb_restored(&self.project);
    }

    // -----------------------------------------------------------------------
    // Model state helpers
    // -----------------------------------------------------------------------

    pub fn set_mesh(&mut self, mesh: Arc<MeshData>) {
        self.mesh_quality.bump_mesh_revision();
        self.picked_entities.clear();
        self.hovered_entity = None;
        self.mesh = Some(mesh);
    }

    pub fn clear_mesh(&mut self) {
        self.mesh_quality.bump_mesh_revision();
        self.picked_entities.clear();
        self.hovered_entity = None;
        self.mesh = None;
    }

    pub fn solution_active(&self) -> bool {
        self.solution.is_some() && self.project.results.mode != DisplayMode::Geometry
    }

    /// True when primary viewport clicks should evaluate 3D result values instead of
    /// picking topology entities (#84). Strictly isolated to Results views.
    pub fn is_result_click_eval_active(&self) -> bool {
        self.solution_active()
            && self.result_click_eval_mode
            && self.scene_cache.contour
            && matches!(self.selection, Selection::Results(_))
    }

    pub fn clear_click_eval_history(&mut self) {
        self.active_click_eval = None;
        self.click_eval_history.clear();
    }

    /// Resolve the active displacement field (accounting for deformation animation phase
    /// and harmonic complex displacement `Re·cos(φ) - Im·sin(φ)`) and effective scale.
    /// Shared by both `rebuild_scene_cpu` and `evaluate_result_click_hit`.
    fn resolve_active_displacement(
        &self,
        case: &Arc<CaseSolution>,
        results: &crate::model::ResultsConfig,
    ) -> (bool, Option<Vec<[f64; 3]>>, f32) {
        let mesh = case.mesh.as_ref();
        let result = &case.result;
        let cur_case_ptr = Arc::as_ptr(case) as usize;
        let anim_for_case = self.deform_anim_case_ptr == cur_case_ptr
            && (self.deform_anim_playing || self.deform_anim_active);
        let harmonic_disp_owned: Option<Vec<[f64; 3]>> = if anim_for_case {
            match (result.displacement.as_deref(), result.displacement_imag.as_deref()) {
                (Some(re), Some(im)) if re.len() == mesh.nodes.len() && im.len() == mesh.nodes.len() => {
                    let c = (self.deform_anim_phase as f64).cos();
                    let s = (self.deform_anim_phase as f64).sin();
                    Some(
                        re.iter()
                            .zip(im.iter())
                            .map(|(r, q)| [r[0] * c - q[0] * s, r[1] * c - q[1] * s, r[2] * c - q[2] * s])
                            .collect(),
                    )
                }
                _ => None,
            }
        } else {
            None
        };
        let disp_ref: Option<&[[f64; 3]]> = harmonic_disp_owned
            .as_deref()
            .or_else(|| result.displacement.as_deref().map(|v| v.as_slice()));
        let deform_active =
            results.deform_enabled && disp_ref.is_some_and(|d| d.len() == mesh.nodes.len());
        let eff_deform_scale = if deform_active {
            let complex_amp_owned: Option<Vec<[f64; 3]>> = match (
                result.displacement.as_deref(),
                result.displacement_imag.as_deref(),
            ) {
                (Some(re), Some(im)) if re.len() == im.len() => Some(
                    re.iter()
                        .zip(im.iter())
                        .map(|(r, q)| [r[0].hypot(q[0]), r[1].hypot(q[1]), r[2].hypot(q[2])])
                        .collect(),
                ),
                _ => None,
            };
            let scale_ref: &[[f64; 3]] = complex_amp_owned
                .as_deref()
                .or_else(|| result.displacement.as_deref().map(|v| v.as_slice()))
                .unwrap_or_else(|| disp_ref.unwrap());
            let base = resolve_deform_scale(mesh, scale_ref, results.deform_scale);
            if anim_for_case && harmonic_disp_owned.is_none() {
                let factor = if result.eigenfrequency_hz.is_some()
                    || result.buckling_factor.is_some()
                {
                    self.deform_anim_phase.cos()
                } else {
                    0.5 * (1.0 - self.deform_anim_phase.cos())
                };
                base * factor
            } else {
                base
            }
        } else {
            0.0
        };
        (deform_active, harmonic_disp_owned, eff_deform_scale)
    }

    /// Evaluate the primary field and active plot quantity / custom expression at a
    /// picked 3D surface or slice hit point, storing the result in `click_eval_history`.
    pub fn evaluate_result_click_hit(
        &mut self,
        hit: picking::PickedSurfaceHit,
    ) -> Option<ClickEvalRecord> {
        let results = self.project.results.clone();
        let (_pg_mode, case, eff_params, _precomputed_slice) =
            self.resolve_3d_plot_scene(&results)?;
        let mesh = case.mesh.as_ref();
        let result = &case.result;

        let revolve_3d_active = self.project.physics.is_axisymmetric_active()
            && results.axisym_revolve_3d;
        let (deform_active, harmonic_disp_owned, eff_scale) =
            self.resolve_active_displacement(&case, &results);
        let disp_ref: Option<&[[f64; 3]]> = harmonic_disp_owned
            .as_deref()
            .or_else(|| result.displacement.as_deref().map(|v| v.as_slice()));

        let mut p_mat = DVec3::new(
            hit.world_pos.x as f64,
            hit.world_pos.y as f64,
            hit.world_pos.z as f64,
        );
        let y_mid = 0.5 * (mesh.bbox.min.y + mesh.bbox.max.y);
        if revolve_3d_active {
            // Interpolate vertex radii via hit barycentric weights to avoid chordal sagitta
            // on revolved wall facets, BEFORE inverse deformation so outward displacement
            // is not truncated by the undeformed bbox.
            let r = if let Some(tri) = self.scene_cache.tris.get(hit.tri_index) {
                let r0 = (tri.p[0][0] as f64).hypot(tri.p[0][1] as f64);
                let r1 = (tri.p[1][0] as f64).hypot(tri.p[1][1] as f64);
                let r2 = (tri.p[2][0] as f64).hypot(tri.p[2][1] as f64);
                hit.bary[0] as f64 * r0 + hit.bary[1] as f64 * r1 + hit.bary[2] as f64 * r2
            } else {
                p_mat.x.hypot(p_mat.y)
            };
            p_mat = DVec3::new(r, y_mid, p_mat.z);
        }
        if deform_active {
            if let Some(disp) = disp_ref {
                if let Some(u) = map_deformed_point_to_undeformed(mesh, disp, eff_scale, p_mat) {
                    p_mat = u;
                }
            }
        }
        // Project slightly-outside f32/curved/revolved hits onto the nearest containing tet
        // within a scale-aware tolerance so both field evaluation and pinned probes succeed.
        let diag = (mesh.bbox.max - mesh.bbox.min).length();
        let snap_tol = if diag.is_finite() && diag > 0.0 {
            diag * 1e-4
        } else {
            1e-7
        };
        if let Some((_, _, proj)) = mesh.locate_nearest_within(p_mat, snap_tol) {
            p_mat = proj;
        } else if revolve_3d_active {
            let qc = DVec3::new(
                p_mat.x.clamp(mesh.bbox.min.x, mesh.bbox.max.x),
                y_mid,
                p_mat.z.clamp(mesh.bbox.min.z, mesh.bbox.max.z),
            );
            if let Some((_, _, proj)) = mesh.locate_nearest_within(qc, snap_tol) {
                p_mat = proj;
            }
        }

        let primary_label = result.field.clone();
        let primary_unit = result.unit.clone();
        let primary_value = mesh.interpolate(&result.values, p_mat).or_else(|| {
            (results.plot_quantity == PlotQuantity::Primary).then_some(hit.scalar)
        });

        let (active_label, active_unit, active_value, active_error) = match results.plot_quantity {
            PlotQuantity::Primary => (
                primary_label.clone(),
                primary_unit.clone(),
                primary_value.or(Some(hit.scalar)),
                None,
            ),
            PlotQuantity::CustomExpression => {
                let lbl = if results.custom_expr.trim().is_empty() {
                    "自定义表达式".to_owned()
                } else {
                    results.custom_expr.trim().to_owned()
                };
                let unit = results.custom_expr_unit.trim().to_owned();
                match evaluate_point_expression(
                    &case,
                    &self.project,
                    &eff_params,
                    &results.custom_expr,
                    p_mat,
                ) {
                    Ok(Some(v)) => (lbl, unit, Some(v), None),
                    Ok(None) => (lbl, unit, Some(hit.scalar), None),
                    Err(e) => (lbl, unit, None, Some(e)),
                }
            }
            _ => (
                self.scene_cache.field_symbol.clone(),
                self.scene_cache.field_unit.clone(),
                Some(hit.scalar),
                None,
            ),
        };

        let rec = ClickEvalRecord {
            world_pos: [
                hit.world_pos.x as f64,
                hit.world_pos.y as f64,
                hit.world_pos.z as f64,
            ],
            probe_pos: [p_mat.x, p_mat.y, p_mat.z],
            primary_label,
            primary_value,
            primary_unit,
            active_label,
            active_value,
            active_unit,
            active_error,
            boundary_id: hit.boundary_id,
            domain: hit.domain,
        };
        self.active_click_eval = Some(rec.clone());
        self.click_eval_history.insert(0, rec.clone());
        if self.click_eval_history.len() > 50 {
            self.click_eval_history.truncate(50);
        }
        let val_str = if let Some(err) = &rec.active_error {
            format!("错误: {err}")
        } else if let Some(v) = rec.active_value {
            if rec.active_unit.trim().is_empty() {
                format!("{} = {}", rec.active_label, fmt_smart(v))
            } else {
                format!("{} = {} {}", rec.active_label, fmt_smart(v), rec.active_unit)
            }
        } else {
            "无值".to_owned()
        };
        self.push_log(
            LogLevel::Info,
            format!(
                "点击估值 ({:.4}, {:.4}, {:.4}): {val_str}",
                rec.world_pos[0], rec.world_pos[1], rec.world_pos[2]
            ),
        );
        Some(rec)
    }

    /// Pin a recorded click-evaluation point as a persistent `ProbeDef` (#84).
    pub fn pin_click_eval_as_probe(&mut self, idx: usize) -> Option<String> {
        let rec = self.click_eval_history.get(idx)?.clone();
        let name = format!("拾取探针 {}", self.project.results.probes.len() + 1);
        let probe = crate::model::ProbeDef {
            name: name.clone(),
            x: rec.probe_pos[0].to_string(),
            y: rec.probe_pos[1].to_string(),
            z: rec.probe_pos[2].to_string(),
        };
        self.project.results.probes.push(probe.clone());
        for ds in &mut self.project.results.datasets {
            if ds.id == "cpt1" {
                if let crate::model::DatasetKind::CutPoint3D { probes, .. } = &mut ds.kind {
                    probes.push(probe.clone());
                }
            }
        }
        self.invalidate_results();
        self.push_log(
            LogLevel::Success,
            format!(
                "已钉选探针「{name}」于 ({:.4}, {:.4}, {:.4})",
                rec.probe_pos[0], rec.probe_pos[1], rec.probe_pos[2]
            ),
        );
        Some(name)
    }

    pub fn active_case(&self) -> Option<&Arc<CaseSolution>> {
        let sol = self.solution.as_ref()?;
        if sol.cases.is_empty() {
            return None;
        }
        sol.cases.get(sol.active_case.min(sol.cases.len() - 1))
    }

    pub fn active_mesh(&self) -> Option<&Arc<MeshData>> {
        if self.solution_active() {
            if let Some(c) = self.active_case() {
                return Some(&c.mesh);
            }
        }
        self.mesh.as_ref()
    }

    pub fn active_features(&self) -> &[ResolvedFeature] {
        if self.solution_active() {
            if let Some(c) = self.active_case() {
                return &c.features;
            }
        }
        &self.features
    }

    pub fn active_values(&self) -> Option<&[f64]> {
        if self.solution_active() {
            self.active_case().map(|c| c.result.values.as_slice())
        } else {
            None
        }
    }

    /// Bounding box of the currently displayed geometry (uses revolved 3D bounds when
    /// 2D axisymmetric 3D revolution view is active, while `active_bbox()` retains slab bounds).
    pub fn display_bbox(&self) -> Bounds {
        self.scene_cache
            .display_bbox
            .filter(|b| self.scene_cache.rev == self.scene_rev && !b.is_empty())
            .unwrap_or_else(|| self.active_bbox())
    }

    pub fn active_bbox(&self) -> Bounds {
        if self.solution_active() {
            if let Some(c) = self.active_case() {
                if !c.mesh.bbox.is_empty() {
                    return c.mesh.bbox;
                }
            }
        }
        let b = features_bbox(&self.features);
        if b.is_empty() {
            if let Some(p) = &self.preview {
                return p.bbox;
            }
        }
        b
    }

    pub fn active_field_label(&self) -> String {
        if let Some(c) = self.active_case() {
            c.result.label_with_unit()
        } else {
            format!(
                "{} {} [{}]",
                self.project.physics.kind.field_name(),
                self.project.physics.kind.field_symbol(),
                self.project.physics.kind.unit()
            )
        }
    }

    /// Re-evaluate parameters, geometry and preview; invalidate mesh/solution as needed.
    pub fn recompute_model(&mut self, geometry_edit: bool) {
        self.project_rev = self.project_rev.wrapping_add(1);
        if self.project.geometry.is_empty() {
            let (params, evals) = evaluate_project_parameters(&self.project);
            self.params = params;
            self.param_evals = evals;
            self.geometry_error = None;
            self.features.clear();
            self.preview = None;
            self.clear_mesh();
            self.amr_mesh_override = None;
            self.mesh_stale = false;
            self.solution = None;
            self.live_convergence.clear();
            self.selected_boundary = None;
            self.selected_domain = None;
            if !matches!(self.selection, Selection::Geometry) {
                self.selection = Selection::Geometry;
            }
            self.invalidate_results();
            return;
        }
        let (params, evals) = evaluate_project_parameters(&self.project);
        self.params = params;
        self.param_evals = evals;
        match resolve_features(&self.project, &self.params) {
            Ok(new_features) => {
                self.geometry_error = None;
                let old_sig = geometry_signature(&self.features);
                let new_sig = geometry_signature(&new_features);
                let changed = geometry_edit
                    || self.features.len() != new_features.len()
                    || old_sig != new_sig;
                let new_count = new_features.len();
                self.features = new_features;
                if changed {
                    self.clear_mesh();
                    self.amr_mesh_override = None;
                    self.mesh_stale = false;
                    self.solution = None;
                    self.live_convergence.clear();
                    self.selected_boundary = self.selected_boundary.filter(|id| *id <= (new_count as u32) * 6);
                    self.selected_domain = self.selected_domain.filter(|d| *d < new_count);
                    self.preview = Some(build_preview(&self.features));
                    self.project.ensure_domain_conditions(new_count);
                } else if self.solution.is_some() {
                    self.solution = None;
                    self.live_convergence.clear();
                }
                if let Selection::GeometryFeature(i) = self.selection {
                    if i >= self.project.geometry.len() {
                        self.selection = Selection::Geometry;
                    }
                }
            }
            Err(e) => {
                self.geometry_error = Some(e);
                self.clear_mesh();
                self.amr_mesh_override = None;
                self.mesh_stale = false;
                self.solution = None;
                self.live_convergence.clear();
            }
        }
        // Box Selections: re-resolve their boundary ids from the current
        // preview scene so split / array / mirror / scale cannot shift a
        // boundary condition onto the wrong face (COMSOL Box Selection).
        if !self.project.box_selections.is_empty() {
            if let Some(scene) = &self.preview {
                let resolved: Vec<(String, Option<u32>)> = self
                    .project
                    .box_selections
                    .iter()
                    .map(|s| (s.name.clone(), s.resolve_boundary(scene, &self.params)))
                    .collect();
                for (name, id) in resolved {
                    for bc in &mut self.project.physics.heat.boundaries {
                        if bc.selection.as_deref() == Some(name.as_str()) {
                            if let Some(id) = id {
                                bc.boundary = id;
                            }
                        }
                    }
                }
            }
        }
        self.invalidate_results();
    }

    pub(super) fn dataset_source(&self) -> DatasetSource<'_> {
        let cases = self
            .solution
            .as_ref()
            .map_or(&[][..], |s| s.cases.as_slice());
        let sweep_parameter = self
            .solution
            .as_ref()
            .and_then(|s| s.sweep_parameter.as_deref());
        let axisym_revolve = if self.project.physics.is_axisymmetric_active()
            && self.project.results.axisym_revolve_3d
        {
            Some((
                self.project.results.axisym_revolve_angle_deg,
                self.project.results.axisym_revolve_segments,
            ))
        } else {
            None
        };
        DatasetSource {
            cases,
            fallback_mesh: self.mesh.as_deref(),
            sweep_parameter,
            axisym_revolve,
            custom_field: None,
            plot_quantity_ctx: Some((&self.project, self.project.results.plot_quantity)),
        }
    }

    pub(super) fn activate_plot_group(&mut self, pg_id: &str) {
        if self.frame_export.is_some() {
            self.push_log(
                LogLevel::Warn,
                "正在导出动画，请等待完成或先取消后再切换绘图组",
            );
            return;
        }
        let prev_case = self.solution.as_ref().map(|s| s.active_case);
        self.project.results.apply_plot_group(pg_id);
        if let Some(sol) = &mut self.solution {
            if !sol.cases.is_empty() {
                sol.active_case = self.project.results.active_case.min(sol.cases.len() - 1);
            }
        }
        if self.solution.as_ref().map(|s| s.active_case) != prev_case {
            self.clear_click_eval_history();
        } else {
            self.active_click_eval = None;
        }
        self.invalidate_results();
    }

    pub fn refresh_result_cache(&mut self) {
        let params = self.params.clone();
        let has_solution = self.solution.is_some();
        let active_case_arc = self.active_case().cloned();
        let legacy_params = active_case_arc
            .as_ref()
            .map(|c| self.effective_case_params(c))
            .unwrap_or_else(|| params.clone());
        let default_label = active_case_arc
            .as_ref()
            .map(|c| c.result.field_name.clone())
            .unwrap_or_else(|| self.project.physics.kind.field_name().to_owned());
        let default_unit = active_case_arc
            .as_ref()
            .map(|c| c.result.unit.clone())
            .unwrap_or_else(|| self.project.physics.kind.unit().to_owned());

        let probes_def = self.project.results.probes.clone();
        let cut_def = self.project.results.cut_line.clone();
        let qty = self.project.results.plot_quantity;

        let mut probes_label = default_label.clone();
        let mut probes_unit = default_unit.clone();
        let mut cut_label = default_label;
        let mut cut_unit = default_unit;

        self.sample_eval_error = None;
        let (mut probes, mut cut) = match (has_solution, active_case_arc.as_ref()) {
            (true, Some(case)) if qty == PlotQuantity::CustomExpression => {
                let expr_src = self.project.results.custom_expr.trim().to_owned();
                let cu = self.project.results.custom_expr_unit.trim().to_owned();
                probes_label.clone_from(&expr_src);
                probes_unit.clone_from(&cu);
                cut_label.clone_from(&expr_src);
                cut_unit.clone_from(&cu);
                let mut sample_err: Option<String> = None;
                let p = match evaluate_probes_expression(&probes_def, case, &self.project, &legacy_params, &expr_src) {
                    Ok(v) => v,
                    Err(e) => {
                        sample_err = Some(e.clone());
                        crate::results::make_error_probes(&probes_def, &e)
                    }
                };
                let c = match compute_cut_line_expression(&cut_def, case, &self.project, &legacy_params, &expr_src) {
                    Ok(v) => v,
                    Err(e) => {
                        if sample_err.is_none() {
                            sample_err = Some(e.clone());
                        }
                        CutLineResult { message: Some(e), ..CutLineResult::default() }
                    }
                };
                self.sample_eval_error = sample_err;
                (p, c)
            }
            (true, Some(case)) if qty != PlotQuantity::Primary => {
                match compute_plot_nodal_values(case, &self.project, &legacy_params, qty) {
                    Ok((vals, lbl, u)) if vals.len() == case.mesh.nodes.len() => {
                        probes_label.clone_from(&lbl);
                        probes_unit.clone_from(&u);
                        cut_label = lbl;
                        cut_unit = u;
                        (
                            evaluate_probes(&probes_def, &legacy_params, Some(case.mesh.as_ref()), Some(&vals)),
                            compute_cut_line(&cut_def, &legacy_params, Some(case.mesh.as_ref()), Some(&vals)),
                        )
                    }
                    Ok(_) => {
                        let e = "派生场节点数与网格不匹配".to_owned();
                        self.sample_eval_error = Some(e.clone());
                        (
                            crate::results::make_error_probes(&probes_def, &e),
                            CutLineResult { message: Some(e), ..CutLineResult::default() },
                        )
                    }
                    Err(e) => {
                        self.sample_eval_error = Some(e.clone());
                        (
                            crate::results::make_error_probes(&probes_def, &e),
                            CutLineResult { message: Some(e), ..CutLineResult::default() },
                        )
                    }
                }
            }
            (true, Some(case)) => (
                evaluate_probes(&probes_def, &legacy_params, Some(case.mesh.as_ref()), Some(&case.result.values)),
                compute_cut_line(&cut_def, &legacy_params, Some(case.mesh.as_ref()), Some(&case.result.values)),
            ),
            _ => (
                evaluate_probes(&probes_def, &legacy_params, self.mesh.as_deref(), None),
                compute_cut_line(&cut_def, &legacy_params, self.mesh.as_deref(), None),
            ),
        };

        let mut active_cut_def = self.project.results.cut_line.clone();
        let in_legacy_sampling = matches!(
            self.selection,
            Selection::Results(ResultView::CutLine | ResultView::Probes | ResultView::DerivedValues)
        );
        if !in_legacy_sampling {
            if let Some(pg_id) = self.project.results.active_plot_group.clone() {
                let pg_kind = self
                    .project
                    .results
                    .plot_groups
                    .iter()
                    .find(|p| p.id == pg_id)
                    .map(|p| p.kind.clone());
                if matches!(pg_kind, Some(PlotGroupKind::LineGraph1D | PlotGroupKind::PointEval)) {
                    let res = {
                        let src = self.dataset_source();
                        evaluate_plot_group(&pg_id, &self.project.results, &src, &params)
                    };
                    match res {
                        Ok(out) => {
                            self.sample_eval_error = None;
                            match out.dataset {
                                ResolvedDataset::CutLine { cut: ds_cut, unit, field_label } => {
                                    cut = ds_cut;
                                    if !field_label.is_empty() {
                                        cut_label = field_label;
                                        cut_unit = unit;
                                    }
                                    if let Some(ds_cut_def) = self
                                        .project
                                        .results
                                        .plot_groups
                                        .iter()
                                        .find(|p| p.id == pg_id)
                                        .and_then(|p| {
                                            self.project
                                                .results
                                                .datasets
                                                .iter()
                                                .find(|ds| ds.id == p.dataset_id)
                                        })
                                        .and_then(|ds| match &ds.kind {
                                            crate::model::DatasetKind::CutLine3D { cut_line, .. } => Some(cut_line.clone()),
                                            _ => None,
                                        })
                                    {
                                        active_cut_def = ds_cut_def;
                                    }
                                }
                                ResolvedDataset::Probes { evals, unit, field_label } => {
                                    probes = evals;
                                    if !field_label.is_empty() {
                                        probes_label = field_label;
                                        probes_unit = unit;
                                    }
                                }
                                _ => {}
                            }
                        }
                        Err(e) => {
                            self.sample_eval_error = Some(e.clone());
                            if matches!(pg_kind, Some(PlotGroupKind::LineGraph1D)) {
                                cut = CutLineResult { message: Some(e), ..CutLineResult::default() };
                            } else {
                                probes.clear();
                            }
                        }
                    }
                }
            }
        }
        self.probes = probes;
        self.probes_label = probes_label;
        self.probes_unit = probes_unit;
        self.cut_line = cut;
        self.cut_line_label = cut_label;
        self.cut_line_unit = cut_unit;
        self.active_cut_line_def = Some(active_cut_def);
        self.sweep_plot.clear();
        if let Some(sol) = &self.solution {
            if sol.cases.len() > 1 {
                let is_multi_param = sol.cases.iter().any(|c| c.param_values.len() > 1);
                for (idx, c) in sol.cases.iter().enumerate() {
                    if is_multi_param {
                        self.sweep_plot.push(((idx + 1) as f64, c.result.max));
                    } else if let Some(p) = c.param_value {
                        self.sweep_plot.push((p, c.result.max));
                    }
                }
            }
        }
        self.result_cache_rev = self.scene_rev;
    }

    fn effective_case_params(&self, case: &CaseSolution) -> HashMap<String, f64> {
        let legacy = self.solution.as_ref().and_then(|s| s.sweep_parameter.as_deref());
        case.apply_params_for_project(&self.project, &self.params, legacy)
    }

    #[allow(clippy::type_complexity)]
    fn resolve_3d_plot_scene(
        &mut self,
        results: &crate::model::ResultsConfig,
    ) -> Option<(
        DisplayMode,
        Arc<CaseSolution>,
        HashMap<String, f64>,
        Option<(CutPlaneMode, ClipAxis, f32, ResolvedClipPlane, Vec<SurfaceTri>)>,
    )> {
        let active_3d_pg = results.active_plot_group.as_deref().filter(|pg_id| {
            results
                .plot_groups
                .iter()
                .find(|p| p.id == *pg_id)
                .map(|p| p.kind.is_3d())
                .unwrap_or(false)
        });
        if let Some(pg_id) = active_3d_pg {
            let eval = {
                let src = self.dataset_source();
                evaluate_plot_group(pg_id, results, &src, &self.params)
            };
            match eval {
                Ok(out) => {
                    self.plot_eval_error = None;
                    match out.dataset {
                        ResolvedDataset::Volume { case, case_params, .. } => {
                            let eff = case_params.unwrap_or_else(|| self.effective_case_params(&case));
                            Some((out.mode, case, eff, None))
                        }
                        ResolvedDataset::Slice {
                            case,
                            case_params,
                            mode,
                            axis,
                            offset,
                            plane,
                            tris,
                            ..
                        } => {
                            let eff = case_params.unwrap_or_else(|| self.effective_case_params(&case));
                            Some((out.mode, case, eff, Some((mode, axis, offset, plane, tris))))
                        }
                        _ => None,
                    }
                }
                Err(e) => {
                    self.plot_eval_error = Some(e);
                    None
                }
            }
        } else {
            self.plot_eval_error = None;
            let case = self.active_case()?.clone();
            let eff = self.effective_case_params(&case);
            Some((results.mode, case, eff, None))
        }
    }

    pub fn rebuild_scene_cpu(&mut self) {
        let pal = self.pal;
        let sol_active = self.solution_active();
        let results = self.project.results.clone();
        let anim_only = std::mem::take(&mut self.deform_anim_tick_only);
        let mut tris: Vec<SurfaceTri> = Vec::new();
        let mut wire: Vec<([f32; 3], [f32; 3])> = Vec::new();
        let mut arrows: Vec<([f32; 3], [f32; 3])> = if anim_only {
            std::mem::take(&mut self.scene_cache.arrows)
        } else {
            Vec::new()
        };
        let mut colored_lines: Vec<([f32; 3], [f32; 3], [f32; 4])> = if anim_only {
            std::mem::take(&mut self.scene_cache.colored_lines)
        } else {
            Vec::new()
        };
        let mut field_symbol = String::new();
        let mut field_unit = String::new();
        let mut contour = false;
        let mut vmin = 0.0f32;
        let mut vmax = 1.0f32;
        let mut clip_active = false;
        let mut clip_plane: Option<(ResolvedClipPlane, Bounds)> = None;
        let mut clip_plane_ortho: Option<(ClipAxis, f32)> = None;
        let mut display_bbox: Option<Bounds> = None;
        let mut raw_topology_transformed = false;
        let mut mode = DisplayMode::Geometry;
        let mut highlight = 0.0f32;
        let mut used_solution = false;
        let mut filter_stats: Option<FilterStats> = None;
        let mut filter_clip_sides: Option<[ClipSideFilterCache; 2]> = None;

        if sol_active {
            if let Some((pg_mode, case, eff_params, precomputed_slice)) = self.resolve_3d_plot_scene(&results) {
                let mesh = &case.mesh;
                let features = &case.features;
                let result = &case.result;
                used_solution = true;
                mode = pg_mode;
                contour = true;
                field_symbol = result.field.clone();
                field_unit = result.unit.clone();
                let mut active_values = result.values.clone();
                let mut custom_qty_applied = false;
                if results.plot_quantity != PlotQuantity::Primary {
                    match compute_plot_nodal_values(&case, &self.project, &eff_params, results.plot_quantity) {
                        Ok((vals, lbl, unit)) if vals.len() == mesh.nodes.len() => {
                            active_values = vals;
                            field_symbol = lbl;
                            field_unit = unit;
                            custom_qty_applied = true;
                        }
                        Ok(_) => {
                            self.plot_eval_error = Some("派生场节点数与网格不匹配".to_owned());
                            contour = false;
                        }
                        Err(e) => {
                            self.plot_eval_error = Some(e);
                            if results.plot_quantity == PlotQuantity::CustomExpression {
                                contour = false;
                            }
                        }
                    }
                }
                (vmin, vmax) = if custom_qty_applied {
                    finite_minmax(&active_values)
                } else {
                    (result.min as f32, result.max as f32)
                };
                if (vmax - vmin).abs() < 1e-9 {
                    vmin -= 0.5;
                    vmax += 0.5;
                }
                let (deform_active, harmonic_disp_owned, eff_deform_scale) =
                    self.resolve_active_displacement(&case, &results);
                let disp_ref: Option<&[[f64; 3]]> = harmonic_disp_owned
                    .as_deref()
                    .or_else(|| result.displacement.as_deref().map(|v| v.as_slice()));
                let revolve_3d_active = self.project.physics.is_axisymmetric_active()
                    && results.axisym_revolve_3d;
                raw_topology_transformed = deform_active || revolve_3d_active;
                let disp_pair = if deform_active {
                    disp_ref.map(|d| (d, eff_deform_scale))
                } else {
                    None
                };
                let mut resolve_active_clip = |bbox: Bounds| -> Option<ResolvedClipPlane> {
                    if !(results.clip_enabled || mode == DisplayMode::SliceContour) {
                        return None;
                    }
                    match ResolvedClipPlane::resolve(
                        bbox,
                        results.clip_mode,
                        results.clip_axis,
                        results.clip_offset,
                        &results.clip_arbitrary,
                        &eff_params,
                    ) {
                        Ok(pl) => {
                            clip_active = true;
                            clip_plane = Some((pl, bbox));
                            clip_plane_ortho = (results.clip_mode == CutPlaneMode::Orthogonal)
                                .then_some((results.clip_axis, results.clip_offset));
                            Some(pl)
                        }
                        Err(e) => {
                            self.plot_eval_error = Some(e);
                            None
                        }
                    }
                };
                let iso_active = results.isosurface_enabled && contour;
                if iso_active && revolve_3d_active {
                    let levels = compute_auto_iso_levels(&active_values, results.isosurface_levels);
                    let (iso_tris, rev_bbox) = build_axisymmetric_revolved_isosurface_tris(
                        mesh,
                        &active_values,
                        &levels,
                        disp_pair,
                        results.axisym_revolve_angle_deg,
                        results.axisym_revolve_segments,
                    );
                    if self.project.mesh.show_wireframe {
                        let (rev_wire_tris, _) = build_axisymmetric_revolved_tris(
                            mesh,
                            features,
                            &active_values,
                            disp_pair,
                            results.axisym_revolve_angle_deg,
                            results.axisym_revolve_segments,
                        );
                        wire.reserve(rev_wire_tris.len() * 3);
                        for t in &rev_wire_tris {
                            wire.push((t.p[0], t.p[1]));
                            wire.push((t.p[1], t.p[2]));
                            wire.push((t.p[2], t.p[0]));
                        }
                    }
                    tris = iso_tris;
                    display_bbox = Some(rev_bbox);
                    let _ = resolve_active_clip(rev_bbox);
                } else if iso_active {
                    let levels = compute_auto_iso_levels(&active_values, results.isosurface_levels);
                    tris = build_isosurface_tris(mesh, &active_values, &levels, disp_pair);
                    wire = if deform_active {
                        build_deformed_wire_segments(mesh, disp_ref.unwrap(), eff_deform_scale)
                    } else {
                        mesh.wire_segments()
                    };
                    let active_bbox = if deform_active {
                        deformed_bbox(mesh, disp_ref.unwrap(), eff_deform_scale)
                    } else {
                        mesh.bbox
                    };
                    let _ = resolve_active_clip(active_bbox);
                } else if revolve_3d_active {
                    let (rev_tris, rev_bbox) = build_axisymmetric_revolved_tris(
                        mesh,
                        features,
                        &active_values,
                        disp_pair,
                        results.axisym_revolve_angle_deg,
                        results.axisym_revolve_segments,
                    );
                    if self.project.mesh.show_wireframe {
                        wire.reserve(rev_tris.len() * 3);
                        for t in &rev_tris {
                            wire.push((t.p[0], t.p[1]));
                            wire.push((t.p[1], t.p[2]));
                            wire.push((t.p[2], t.p[0]));
                        }
                    }
                    tris = rev_tris;
                    display_bbox = Some(rev_bbox);
                    let make_rev_slice = |plane: ResolvedClipPlane| {
                        build_axisymmetric_revolved_slice_tris_plane(
                            mesh,
                            &active_values,
                            disp_pair,
                            results.axisym_revolve_angle_deg,
                            results.axisym_revolve_segments,
                            plane,
                        )
                    };
                    if let Some((s_mode, s_axis, s_offset, s_plane, slice_tris)) = precomputed_slice {
                        let eff_plane = if deform_active && s_mode == CutPlaneMode::Orthogonal {
                            ResolvedClipPlane::from_axis_offset(rev_bbox, s_axis, s_offset)
                        } else {
                            s_plane
                        };
                        clip_active = true;
                        clip_plane = Some((eff_plane, rev_bbox));
                        clip_plane_ortho = (s_mode == CutPlaneMode::Orthogonal)
                            .then_some((s_axis, s_offset));
                        if custom_qty_applied || deform_active {
                            tris.extend(make_rev_slice(eff_plane));
                        } else {
                            tris.extend(slice_tris);
                        }
                    } else if let Some(pl) = resolve_active_clip(rev_bbox) {
                        if results.clip_show_slice || mode == DisplayMode::SliceContour {
                            tris.extend(make_rev_slice(pl));
                        }
                    }
                } else {
                    if deform_active {
                        let disp = disp_ref.unwrap();
                        tris = build_deformed_surface_tris(
                            mesh,
                            features,
                            &active_values,
                            disp,
                            eff_deform_scale,
                        );
                        if self.project.mesh.show_wireframe {
                            wire = build_deformed_wire_segments(mesh, disp, eff_deform_scale);
                        }
                        if results.deform_show_undeformed && !anim_only {
                            let ghost = if pal.dark {
                                [0.72, 0.78, 0.88, 0.28]
                            } else {
                                [0.32, 0.36, 0.44, 0.28]
                            };
                            for (a, b) in mesh.wire_segments() {
                                colored_lines.push((a, b, ghost));
                            }
                        }
                    } else {
                        tris = mesh.surface_tris(features, Some(&active_values));
                        if self.project.mesh.show_wireframe {
                            wire = mesh.wire_segments();
                        }
                    }
                    let active_bbox = if deform_active {
                        deformed_bbox(mesh, disp_ref.unwrap(), eff_deform_scale)
                    } else {
                        mesh.bbox
                    };
                    let make_slice = |plane: ResolvedClipPlane| {
                        if deform_active {
                            build_deformed_slice_tris_plane(
                                mesh,
                                &active_values,
                                plane,
                                disp_ref.unwrap(),
                                eff_deform_scale,
                            )
                        } else {
                            build_slice_tris_plane(mesh, &active_values, plane)
                        }
                    };
                    if let Some((s_mode, s_axis, s_offset, s_plane, slice_tris)) = precomputed_slice {
                        let eff_plane = if deform_active && s_mode == CutPlaneMode::Orthogonal {
                            ResolvedClipPlane::from_axis_offset(active_bbox, s_axis, s_offset)
                        } else {
                            s_plane
                        };
                        clip_active = true;
                        clip_plane = Some((eff_plane, active_bbox));
                        clip_plane_ortho = (s_mode == CutPlaneMode::Orthogonal)
                            .then_some((s_axis, s_offset));
                        if custom_qty_applied || deform_active {
                            tris.extend(make_slice(eff_plane));
                        } else {
                            tris.extend(slice_tris);
                        }
                    } else if let Some(pl) = resolve_active_clip(active_bbox) {
                        if results.clip_show_slice || mode == DisplayMode::SliceContour {
                            tris.extend(make_slice(pl));
                        }
                    }
                }
                if results.filter_enabled && contour {
                    match filter_tris_by_expression(
                        &tris,
                        &case,
                        &self.project,
                        &eff_params,
                        &results.filter_expr,
                        revolve_3d_active,
                        disp_pair,
                    ) {
                        Ok((kept_tris, stats)) => {
                            self.filter_eval_error = None;
                            if clip_active {
                                if let Some((pl, bbox)) = clip_plane {
                                    if !bbox.is_empty() {
                                        let pos = compute_clip_side_filter_cache(
                                            &tris,
                                            &kept_tris,
                                            pl.normal.as_vec3(),
                                            pl.d as f32,
                                            results.filter_rescale_colorbar,
                                        );
                                        let neg = compute_clip_side_filter_cache(
                                            &tris,
                                            &kept_tris,
                                            (-pl.normal).as_vec3(),
                                            (-pl.d) as f32,
                                            results.filter_rescale_colorbar,
                                        );
                                        filter_clip_sides = Some([pos, neg]);
                                    }
                                }
                            }
                            tris = kept_tris;
                            filter_stats = Some(stats);
                            if filter_clip_sides.is_none() && results.filter_rescale_colorbar {
                                if let Some((lo, hi)) = tris_scalar_minmax(&tris) {
                                    let (nlo, nhi) = normalize_scalar_range(lo, hi);
                                    vmin = nlo;
                                    vmax = nhi;
                                }
                            }
                        }
                        Err(e) => {
                            self.filter_eval_error = Some(e);
                            contour = false;
                            tris.clear();
                            filter_stats = None;
                        }
                    }
                } else {
                    self.filter_eval_error = None;
                }
                let refresh_revolved_deformed = anim_only && deform_active && revolve_3d_active;
                if !anim_only || refresh_revolved_deformed {
                    if results.vector_overlay {
                        let arrow_res = if revolve_3d_active {
                            build_axisymmetric_revolved_vector_arrows(
                                &case,
                                &self.project,
                                &eff_params,
                                disp_pair,
                                results.axisym_revolve_angle_deg,
                                results.arrow_scale,
                                results.arrow_max_count,
                            )
                        } else {
                            build_vector_arrows(
                                &case,
                                &self.project,
                                &eff_params,
                                results.arrow_scale,
                                results.arrow_max_count,
                            )
                        };
                        match arrow_res {
                            Ok(segs) => arrows = segs,
                            Err(e) => self.plot_eval_error = Some(e),
                        }
                    }
                    if results.streamline_enabled {
                        if refresh_revolved_deformed {
                            colored_lines.clear();
                        }
                        let stream_res = if revolve_3d_active {
                            build_axisymmetric_revolved_streamline_segments(
                                &case,
                                &self.project,
                                &eff_params,
                                disp_pair,
                                results.colormap,
                                results.axisym_revolve_angle_deg,
                                results.streamline_count,
                                results.streamline_max_steps,
                            )
                        } else {
                            build_streamline_segments(
                                &case,
                                &self.project,
                                &eff_params,
                                results.colormap,
                                results.streamline_count,
                                results.streamline_max_steps,
                            )
                        };
                        match stream_res {
                            Ok(segs) => colored_lines.extend(segs),
                            Err(e) => self.plot_eval_error = Some(e),
                        }
                    }
                }
                if self.selected_boundary.is_some() {
                    highlight = 0.62;
                }
            }
        } else {
            self.plot_eval_error = None;
            self.filter_eval_error = None;
            if self.solution.is_none() {
                self.clear_click_eval_history();
            }
        }
        if !used_solution {
            if let Some(mesh) = self.mesh.clone() {
                if self.mesh_quality.view_enabled {
                    let metric = self.mesh_quality.metric;
                    let filter_enabled = self.mesh_quality.filter_enabled;
                    let filter_threshold = self.mesh_quality.filter_threshold;
                    let filter_below = self.mesh_quality.filter_below;
                    let outer_wireframe = self.mesh_quality.outer_wireframe;
                    let show_wire = self.project.mesh.show_wireframe
                        || (filter_enabled && outer_wireframe);
                    let q_scene = {
                        let report = self.mesh_quality.ensure_report(&mesh);
                        crate::mesh_quality::build_quality_viewport_scene(
                            &mesh,
                            &report,
                            metric,
                            filter_enabled,
                            filter_threshold,
                            filter_below,
                            show_wire,
                        )
                    };
                    tris = q_scene.tris;
                    wire = q_scene.wire;
                    contour = true;
                    vmin = q_scene.vmin;
                    vmax = q_scene.vmax;
                    field_symbol = metric.short_label().to_owned();
                    field_unit = "质量".to_owned();
                    self.mesh_quality.filtered_count = q_scene.count;
                } else {
                    tris = mesh.surface_tris(&self.features, None);
                    if self.project.mesh.show_wireframe {
                        wire = mesh.wire_segments();
                    }
                    self.mesh_quality.filtered_count = mesh.tets.len();
                }
            } else if let Some(preview) = &self.preview {
                tris.clone_from(&preview.tris);
                if self.project.mesh.show_wireframe {
                    wire.clone_from(&preview.wire);
                }
            }
            if self.selected_boundary.is_some() && !tris.is_empty() {
                highlight = 0.55;
            }
        }

        let wire_color = if used_solution {
            pal.wire_color
        } else {
            [pal.wire_color[0], pal.wire_color[1], pal.wire_color[2], (pal.wire_color[3] + 0.14).min(0.8)]
        };
        let arrow_color = if pal.dark {
            [1.0, 0.86, 0.25, 0.94]
        } else {
            [0.88, 0.20, 0.10, 0.94]
        };
        self.scene_cache = SceneCache {
            rev: self.scene_rev,
            tris,
            wire,
            arrows,
            arrow_color,
            colored_lines,
            field_symbol,
            field_unit,
            contour,
            vmin,
            vmax,
            mode,
            clip_active,
            clip_plane,
            clip_plane_ortho,
            display_bbox,
            raw_topology_transformed,
            wire_color,
            highlight,
            filter_stats,
            filter_clip_sides,
        };
        if anim_only {
            self.result_cache_rev = self.scene_rev;
        } else if self.result_cache_rev != self.scene_rev {
            self.refresh_result_cache();
        }
    }

    /// Authoritative camera-oriented clip half-space `(normal, d)` shared by GPU clipping
    /// (`FrameUniforms`) and CPU viewport ray-picking / overlay culling.
    pub fn effective_clip_plane_for_camera(&self) -> Option<(Vec3, f32)> {
        if !self.scene_cache.clip_active {
            return None;
        }
        let (plane, bbox) = self.scene_cache.clip_plane?;
        if bbox.is_empty() {
            return None;
        }
        Some(plane.oriented_for_camera(self.camera.eye(), bbox.center()))
    }

    fn active_clip_side_index(&self) -> Option<usize> {
        if !self.scene_cache.clip_active {
            return None;
        }
        let (plane, bbox) = self.scene_cache.clip_plane?;
        if bbox.is_empty() {
            return None;
        }
        let eye = self.camera.eye();
        let eye_d = glam::DVec3::new(eye.x as f64, eye.y as f64, eye.z as f64);
        Some(usize::from((eye_d - bbox.center()).dot(plane.normal) < 0.0))
    }

    /// Filter hit statistics for the currently visible half-space when clipping is active,
    /// falling back to the full-scene filter statistics otherwise.
    pub fn effective_filter_stats(&self) -> Option<FilterStats> {
        if let (Some(sides), Some(idx)) = (
            self.scene_cache.filter_clip_sides,
            self.active_clip_side_index(),
        ) {
            Some(sides[idx].stats)
        } else {
            self.scene_cache.filter_stats
        }
    }

    /// Effective scalar colorbar `(vmin, vmax)` for the currently visible half-space when
    /// clipping + filter colorbar rescaling are both active.
    pub fn effective_scalar_range(&self) -> (f32, f32) {
        if let (Some(sides), Some(idx)) = (
            self.scene_cache.filter_clip_sides,
            self.active_clip_side_index(),
        ) {
            if let Some((lo, hi)) = sides[idx].rescaled_range {
                return (lo, hi);
            }
        }
        (self.scene_cache.vmin, self.scene_cache.vmax)
    }

    /// Build the wgpu frame uniforms from the current camera, clip plane and scene.
    pub fn frame_uniforms(&self, aspect: f32) -> FrameUniforms {
        let eye = self.camera.eye();
        let light_dir = (self.camera.eye() - self.camera.target).normalize_or_zero() * 0.45
            + Vec3::new(-0.35, -0.55, 0.75);
        let light_dir = light_dir.normalize_or_zero();
        let (active, clip_normal, clip_d) = match self.effective_clip_plane_for_camera() {
            Some((n, d)) => (true, [n.x, n.y, n.z], d),
            None => (false, [1.0f32, 0.0, 0.0], 0.0f32),
        };
        let (vmin, vmax) = self.effective_scalar_range();
        FrameUniforms {
            view_proj: self.camera.view_proj(aspect).to_cols_array_2d(),
            camera_pos: [eye.x, eye.y, eye.z],
            light_dir: [light_dir.x, light_dir.y, light_dir.z],
            clip_normal,
            clip_d,
            clip_enabled: active,
            selected_boundary: self.selected_boundary.unwrap_or(0),
            contour: self.scene_cache.contour,
            vmin,
            vmax,
            colormap: self.project.results.colormap.gpu_id(),
            highlight_strength: self.scene_cache.highlight,
            // Alpha carries the dark-theme flag for the viewport background shader.
            bg: [
                self.pal.viewport_bg[0],
                self.pal.viewport_bg[1],
                self.pal.viewport_bg[2],
                if self.pal.dark { 1.0 } else { 0.0 },
            ],
        }
    }

    pub fn fit_view(&mut self) {
        let bbox = self.display_bbox();
        let aspect = if self.last_viewport_size[1] > 1.0 {
            self.last_viewport_size[0] / self.last_viewport_size[1]
        } else {
            1.5
        };
        if bbox.is_empty() {
            self.camera.fit([0.0, 0.0, 0.0], 0.1, aspect);
        } else {
            let c = bbox.center();
            self.camera.fit([c.x, c.y, c.z], bbox.radius(), aspect);
        }
    }

    // -----------------------------------------------------------------------
    // Project / file actions
    // -----------------------------------------------------------------------

    fn cancel_background(&mut self) {
        if self.solving {
            self.cancel.store(true, Ordering::Relaxed);
            self.solving = false;
            self.solver_rx = None;
            self.cancel = Arc::new(AtomicBool::new(false));
        }
        self.cancel_gmsh_background();
    }

    fn cancel_gmsh_background(&mut self) {
        if self.gmsh_running {
            self.gmsh_cancel.store(true, Ordering::Relaxed);
            self.gmsh_running = false;
            self.gmsh_rx = None;
            self.gmsh_cancel = Arc::new(AtomicBool::new(false));
        }
    }

    pub(super) fn current_mesh_sig(&self) -> MeshSig {
        let factors = self
            .project
            .mesh
            .domain_size_factors
            .iter()
            .map(|&(d, f)| (d, f.to_bits()))
            .collect();
        let local_rules = self
            .project
            .mesh
            .local_size_rules
            .iter()
            .map(|r| (r.id.clone(), r.enabled, r.target.clone(), r.h_min.to_bits(), r.dist_max.to_bits()))
            .collect();
        let referenced_ns_specs = self
            .project
            .mesh
            .local_size_rules
            .iter()
            .filter_map(|r| match &r.target {
                crate::model::LocalSizeTarget::NamedSelection { selection_id } => {
                    let sid = selection_id.trim();
                    let spec = self
                        .project
                        .named_selections
                        .iter()
                        .find(|n| n.id == sid)
                        .and_then(|n| serde_json::to_string(&(n.dim, &n.rule)).ok());
                    Some((sid.to_owned(), spec))
                }
                crate::model::LocalSizeTarget::Entity { .. } => None,
            })
            .collect();
        let cr = &self.project.mesh.curvature_refinement;
        MeshSig {
            preset: self.project.mesh.preset,
            feature_angle_bits: self.project.mesh.feature_angle_deg.to_bits(),
            domain_factors: factors,
            local_rules,
            referenced_ns_specs,
            curvature: (cr.enabled, cr.elements_per_2pi, cr.min_size.to_bits()),
        }
    }

    pub(super) fn on_bound_named_selection_mutated(&mut self, ns_id: &str) {
        if self.project.is_named_selection_used_by_local_sizing(ns_id) && self.mesh.is_some() {
            self.mesh_stale = true;
        }
        if self.project.is_named_selection_bound(ns_id) {
            self.solution = None;
            self.live_convergence.clear();
            self.invalidate_results();
        }
    }

    pub(super) fn invalid_boundary_diagnostics(&self, max_bnd: u32) -> (Vec<u32>, Vec<String>) {
        use crate::model::PhysicsKind;
        let kind = self.project.physics.kind;
        let check_heat = matches!(
            kind,
            PhysicsKind::HeatTransfer
                | PhysicsKind::JouleHeating
                | PhysicsKind::ThermalStress
                | PhysicsKind::ElectroThermalStress
                | PhysicsKind::ConjugateHeatTransfer
        );
        let check_electro = kind == PhysicsKind::Electrostatics;
        let check_current = matches!(
            kind,
            PhysicsKind::ElectricCurrents
                | PhysicsKind::JouleHeating
                | PhysicsKind::ElectroThermalStress
        );
        let check_solid = matches!(
            kind,
            PhysicsKind::SolidMechanics
                | PhysicsKind::ThermalStress
                | PhysicsKind::ElectroThermalStress
        );
        let check_fluid = matches!(
            kind,
            PhysicsKind::LaminarFlow | PhysicsKind::ConjugateHeatTransfer
        );

        let mut bad_ids = Vec::new();
        let mut bad_selections = Vec::new();
        let mut check_bc = |boundary: u32, named_selection_id: Option<&str>| {
            if let Some(ns_id) = named_selection_id.map(str::trim).filter(|s| !s.is_empty()) {
                match self.project.named_selections.iter().find(|n| n.id == ns_id) {
                    Some(ns)
                        if ns.dim == crate::topology::EntityDim::Face
                            && !ns.resolved_ids.is_empty() =>
                    {
                        for &bid in &ns.resolved_ids {
                            if bid == 0 || bid > max_bnd {
                                bad_ids.push(bid);
                            }
                        }
                    }
                    Some(ns) if ns.dim != crate::topology::EntityDim::Face => {
                        bad_selections.push(format!("{}（维度为{}）", ns.name, ns.dim.label()));
                    }
                    Some(ns) => {
                        bad_selections.push(format!("{}（未解析）", ns.name));
                    }
                    None => {
                        bad_selections.push(format!("{ns_id}（已删除/缺失）"));
                    }
                }
                return;
            }
            if boundary == 0 || boundary > max_bnd {
                bad_ids.push(boundary);
            }
        };
        if check_heat {
            for bc in &self.project.physics.heat.boundaries {
                check_bc(bc.boundary, bc.named_selection_id.as_deref());
            }
        }
        if check_electro {
            for bc in &self.project.physics.electro.boundaries {
                check_bc(bc.boundary, bc.named_selection_id.as_deref());
            }
        }
        if check_current {
            for bc in &self.project.physics.current.boundaries {
                check_bc(bc.boundary, bc.named_selection_id.as_deref());
            }
        }
        if check_solid {
            for bc in &self.project.physics.solid.boundaries {
                check_bc(bc.boundary, bc.named_selection_id.as_deref());
            }
        }
        if check_fluid {
            for bc in &self.project.physics.fluid.boundaries {
                check_bc(bc.boundary, bc.named_selection_id.as_deref());
            }
        }
        bad_ids.sort_unstable();
        bad_ids.dedup();
        bad_selections.sort();
        bad_selections.dedup();
        (bad_ids, bad_selections)
    }

    pub(super) fn has_invalid_boundary_conditions(&self, max_bnd: u32) -> bool {
        let (bad_ids, bad_sels) = self.invalid_boundary_diagnostics(max_bnd);
        !bad_ids.is_empty() || !bad_sels.is_empty()
    }

    pub(super) fn format_invalid_boundary_reason(&self, max_bnd: u32) -> Option<String> {
        let (bad_ids, bad_sels) = self.invalid_boundary_diagnostics(max_bnd);
        let mut parts = Vec::new();
        if !bad_ids.is_empty() {
            let ids = bad_ids.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(", ");
            parts.push(format!("超出当前边界面组范围 (1..={max_bnd}) 的越界编号 [{ids}]"));
        }
        if !bad_sels.is_empty() {
            parts.push(format!("失效的命名选择集 [{}]", bad_sels.join("、")));
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join("，以及"))
        }
    }

    fn check_gmsh_boundaries_before_solve(&mut self) -> bool {
        if !self.gmsh_bnds_need_review {
            return true;
        }
        let max_bnd = self.mesh.as_ref().map(|m| m.boundaries.len() as u32).unwrap_or(0);
        let Some(reason) = self.format_invalid_boundary_reason(max_bnd) else {
            self.gmsh_bnds_need_review = false;
            return true;
        };
        self.push_log(
            LogLevel::Error,
            format!("无法求解：物理场边界条件包含{reason}，请先修正或删除这些边界条件。"),
        );
        false
    }

}

pub fn fmt_expr_num(v: f64) -> String {
    let s = format!("{v:.6}");
    let s = s.trim_end_matches('0').trim_end_matches('.').to_owned();
    if s == "-0" || s.is_empty() { "0".to_owned() } else { s }
}

fn sanitize_filename(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| if "\\/:*?\"<>|".contains(c) || c == '\n' || c == '\r' { '_' } else { c })
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() { "model".to_owned() } else { trimmed.chars().take(60).collect() }
}

fn default_expanded() -> HashSet<String> {
    // Materials stays collapsed by default (as in a fresh COMSOL model tree),
    // so the whole workflow — geometry, materials, physics, mesh, study,
    // results — remains visible without scrolling.
    ["global", "component", "geometry", "physics", "study", "results", "results_datasets", "results_plots"]
        .iter()
        .map(|s| s.to_string())
        .collect()
}

fn build_dock() -> DockState<DockTab> {
    let mut dock = DockState::new(vec![DockTab::ModelBuilder]);
    let tree = dock.main_surface_mut();
    let [_, settings] = tree.split_right(NodeIndex::root(), 0.21, vec![DockTab::Settings]);
    let [_, _graphics] = tree.split_right(settings, 0.36, vec![DockTab::Graphics]);
    let [_, _bottom] = tree.split_below(
        NodeIndex::root(),
        0.64,
        vec![DockTab::Messages, DockTab::Plots],
    );
    dock
}

struct WorkbenchTabs<'a> {
    app: &'a mut WorkbenchApp,
}

impl TabViewer for WorkbenchTabs<'_> {
    type Tab = DockTab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        egui::Id::new(("dock_tab", *tab as u8))
    }

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        let text = match tab {
            DockTab::ModelBuilder => "模型开发器",
            DockTab::Settings => "设置",
            DockTab::Graphics => "图形",
            DockTab::Messages => "消息与收敛",
            DockTab::Plots => "剖线 / 扫描图",
        };
        RichText::new(text).size(13.5).strong().color(self.app.pal.text).into()
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match tab {
            DockTab::ModelBuilder => self.app.ui_model_builder(ui),
            DockTab::Settings => self.app.ui_settings(ui),
            DockTab::Graphics => self.app.ui_graphics(ui),
            DockTab::Messages => self.app.ui_messages(ui),
            DockTab::Plots => self.app.ui_plots(ui),
        }
    }

    fn is_closeable(&self, _tab: &Self::Tab) -> bool {
        false
    }
}

impl eframe::App for WorkbenchApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_solver(&ctx);
        self.poll_gmsh(&ctx);
        if self.transient_playing {
            let mut stepped = None;
            if let Some(sol) = &mut self.solution {
                if sol.cases.len() > 1 {
                    let interval_ms = (180.0 / self.transient_speed.clamp(0.25, 4.0)).round() as u64;
                    if self.transient_last_tick.elapsed() >= std::time::Duration::from_millis(interval_ms.max(35)) {
                        if sol.active_case + 1 < sol.cases.len() {
                            sol.active_case += 1;
                            stepped = Some(sol.active_case);
                        } else if self.transient_loop {
                            sol.active_case = 0;
                            stepped = Some(0);
                        } else {
                            self.transient_playing = false;
                        }
                        self.transient_last_tick = Instant::now();
                    }
                    ctx.request_repaint_after(std::time::Duration::from_millis(40));
                } else {
                    self.transient_playing = false;
                }
            } else {
                self.transient_playing = false;
            }
            if let Some(idx) = stepped {
                self.history.apply_system_mutation(&mut self.project, |p| {
                    p.results.set_legacy_case(idx);
                });
                self.clear_click_eval_history();
                self.invalidate_results();
            }
        }
        if self.frame_export.is_some() {
            self.frame_export_tick(&ctx);
            self.last_viewport_rect = None;
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
        if self.deform_anim_active || self.deform_anim_playing {
            let cur_ptr = self
                .active_case()
                .filter(|c| c.result.displacement.is_some())
                .map_or(0, |c| Arc::as_ptr(c) as usize);
            if !self.project.results.deform_enabled
                || cur_ptr == 0
                || cur_ptr != self.deform_anim_case_ptr
            {
                self.deform_anim_playing = false;
                self.deform_anim_active = false;
                self.deform_anim_phase = 0.0;
                self.deform_anim_case_ptr = 0;
            } else if self.deform_anim_playing && self.solution_active() {
                let dt = self.deform_anim_last_tick.elapsed().as_secs_f32().min(0.1);
                if dt >= 0.03 {
                    self.deform_anim_phase =
                        (self.deform_anim_phase + dt * 2.6 * self.deform_anim_speed) % std::f32::consts::TAU;
                    self.deform_anim_last_tick = Instant::now();
                    let can_anim_only = self.scene_cache.rev == self.scene_rev
                        && self.result_cache_rev == self.scene_rev;
                    self.scene_rev = self.scene_rev.wrapping_add(1);
                    self.deform_anim_tick_only = can_anim_only;
                }
                ctx.request_repaint_after(std::time::Duration::from_millis(33));
            }
        }
        if self.auto_solve_pending {
            self.auto_solve_pending = false;
            if self.do_generate_mesh() {
                self.start_internal_solve(&ctx);
            }
        }

        // Global Undo / Redo shortcuts (skip while typing in a text field so
        // native text-box editing keeps its own Ctrl+Z/Ctrl+Y).
        if !ctx.egui_wants_keyboard_input() && !self.history_locked() {
            let (trigger_undo, trigger_redo) = ctx.input(|i| {
                let cmd = i.modifiers.command && !i.modifiers.alt;
                let redo = cmd
                    && ((i.modifiers.shift && i.key_pressed(egui::Key::Z))
                        || (!i.modifiers.shift && i.key_pressed(egui::Key::Y)));
                let undo = cmd && !i.modifiers.shift && i.key_pressed(egui::Key::Z);
                (undo, redo)
            });
            if trigger_redo {
                self.action_redo();
            } else if trigger_undo {
                self.action_undo();
            }
        }

        self.ui_ribbon(ui);
        if let Some((cur, total, fmt, src)) = self
            .frame_export
            .as_ref()
            .map(|f| (f.current_frame, f.total_frames, f.config.format, f.source))
        {
            let mut cancel_export = false;
            egui::Panel::bottom("frame_export_status_panel")
                .exact_size(28.0)
                .frame(
                    egui::Frame::new()
                        .fill(self.pal.ribbon_bg)
                        .inner_margin(egui::Margin::symmetric(10, 4)),
                )
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let shown = cur.min(total);
                        let frac = if total > 0 {
                            (shown as f32 / total as f32).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        ui.label(
                            RichText::new(format!(
                                "正在导出 {} · {} ({shown}/{total})",
                                fmt.label(),
                                src.label()
                            ))
                            .size(12.0)
                            .strong()
                            .color(self.pal.accent),
                        );
                        ui.add(
                            egui::ProgressBar::new(frac)
                                .desired_width(180.0)
                                .animate(true),
                        );
                        if ui
                            .button(RichText::new("取消导出").size(11.5).color(self.pal.error))
                            .clicked()
                        {
                            cancel_export = true;
                        }
                    });
                });
            if cancel_export {
                self.cancel_frame_export();
            }
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(self.pal.window_bg).inner_margin(0.0))
            .show(ui, |ui| {
                let pal = self.pal;
                let mut style = egui_dock::Style::from_egui(ui.style());
                style.dock_area_padding = Some(egui::Margin::same(0));
                style.separator.width = 1.0;
                style.separator.extra = 0.0;
                style.separator.color_idle = pal.stroke;
                style.separator.color_hovered = pal.accent;
                style.separator.color_dragged = pal.accent;
                style.main_surface_border_stroke = egui::Stroke::new(1.0, pal.stroke);
                style.main_surface_border_rounding = egui::CornerRadius::same(0);
                style.tab_bar.bg_fill = pal.dock_tab_bg;
                style.tab_bar.height = 30.0;
                style.tab_bar.hline_color = pal.stroke;
                style.tab.active.bg_fill = pal.dock_tab_active;
                style.tab.active.text_color = pal.text;
                style.tab.inactive.bg_fill = pal.dock_tab_bg;
                style.tab.inactive.text_color = pal.text_muted;
                style.tab.hovered.bg_fill = pal.hover_bg;
                style.tab.hovered.text_color = pal.text;
                style.tab.focused.bg_fill = pal.dock_tab_active;
                style.tab.focused.text_color = pal.text;
                let mut dock = std::mem::replace(&mut self.dock, DockState::new(Vec::new()));
                {
                    let mut viewer = WorkbenchTabs { app: self };
                    DockArea::new(&mut dock)
                        .style(style)
                        .show_close_buttons(false)
                        .show_add_buttons(false)
                        .show_add_popup(false)
                        .show_leaf_close_all_buttons(false)
                        .show_leaf_collapse_buttons(false)
                        .show_inside(ui, &mut viewer);
                }
                self.dock = dock;
            });

        self.ui_help_window(&ctx);
        self.ui_wizard_window(&ctx);
        self.ui_library_window(&ctx);
        self.ui_toolchain_window(&ctx);
        self.ui_measure_window(&ctx);
        self.ui_query_window(&ctx);
        self.ui_array_window(&ctx);
        self.ui_split_window(&ctx);
        self.ui_mirror_window(&ctx);
        self.ui_scale_window(&ctx);
        self.ui_boolean_window(&ctx);
        self.ui_combine_window(&ctx);
        self.ui_box_selection_window(&ctx);
        self.ui_export_window(&ctx);
        self.ui_calculix_window(&ctx);
        self.ui_openfoam_window(&ctx);
        self.ui_gmsh_window(&ctx);

        let editing_active =
            ctx.egui_wants_keyboard_input() || ctx.input(|i| i.pointer.any_down());
        self.history.sync_frame(&self.project, editing_active);

        if self.screenshot.is_some() {
            ctx.request_repaint();
            self.screenshot_tick(&ctx);
        }
    }
}

fn tri_visible_in_clip(tri: &SurfaceTri, cn: Vec3, cd: f32) -> bool {
    tri.boundary_id == 0
        || Vec3::from_array(tri.p[0]).dot(cn) <= cd
        || Vec3::from_array(tri.p[1]).dot(cn) <= cd
        || Vec3::from_array(tri.p[2]).dot(cn) <= cd
}

fn normalize_scalar_range(mut lo: f32, mut hi: f32) -> (f32, f32) {
    if (hi - lo).abs() < 1e-9 {
        lo -= 0.5;
        hi += 0.5;
    }
    (lo, hi)
}

fn accumulate_clipped_tri_scalar_minmax(
    tri: &SurfaceTri,
    cn: Vec3,
    cd: f32,
    lo: &mut f32,
    hi: &mut f32,
) {
    if tri.boundary_id == 0 {
        for &s in &tri.scalar {
            if s.is_finite() {
                *lo = lo.min(s);
                *hi = hi.max(s);
            }
        }
        return;
    }
    let dist = [
        Vec3::from_array(tri.p[0]).dot(cn) - cd,
        Vec3::from_array(tri.p[1]).dot(cn) - cd,
        Vec3::from_array(tri.p[2]).dot(cn) - cd,
    ];
    for i in 0..3 {
        if dist[i] <= 0.0 && tri.scalar[i].is_finite() {
            *lo = lo.min(tri.scalar[i]);
            *hi = hi.max(tri.scalar[i]);
        }
    }
    for (i, j) in [(0usize, 1usize), (1, 2), (2, 0)] {
        if (dist[i] <= 0.0) == (dist[j] <= 0.0) {
            continue;
        }
        let (si, sj) = (tri.scalar[i], tri.scalar[j]);
        if !si.is_finite() || !sj.is_finite() {
            continue;
        }
        let denom = dist[j] - dist[i];
        if !denom.is_finite() || denom == 0.0 {
            continue;
        }
        let frac = (-dist[i] / denom).clamp(0.0, 1.0);
        let s_int = si + frac * (sj - si);
        if s_int.is_finite() {
            *lo = lo.min(s_int);
            *hi = hi.max(s_int);
        }
    }
}

fn compute_clip_side_filter_cache(
    all_tris: &[SurfaceTri],
    kept_tris: &[SurfaceTri],
    cn: Vec3,
    cd: f32,
    rescale_colorbar: bool,
) -> ClipSideFilterCache {
    let total = all_tris
        .iter()
        .filter(|t| tri_visible_in_clip(t, cn, cd))
        .count();
    let mut kept = 0usize;
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for t in kept_tris {
        if !tri_visible_in_clip(t, cn, cd) {
            continue;
        }
        kept += 1;
        if rescale_colorbar {
            accumulate_clipped_tri_scalar_minmax(t, cn, cd, &mut lo, &mut hi);
        }
    }
    let rescaled_range = if rescale_colorbar && lo.is_finite() && hi.is_finite() {
        Some(normalize_scalar_range(lo, hi))
    } else {
        None
    };
    ClipSideFilterCache {
        stats: FilterStats { kept, total },
        rescaled_range,
    }
}

#[cfg(test)]
mod clip_filter_side_tests {
    use super::*;

    fn mk_tri(x: f32, scalar: f32, boundary_id: u32) -> SurfaceTri {
        SurfaceTri {
            p: [[x, 0.0, 0.0], [x, 1.0, 0.0], [x, 0.0, 1.0]],
            n: [[1.0, 0.0, 0.0]; 3],
            color: [1.0; 3],
            scalar: [scalar, scalar, scalar],
            boundary_id,
            domain: 1,
        }
    }

    #[test]
    fn clip_side_filter_cache_separates_halves_and_exempts_slice() {
        let neg_lo = mk_tri(0.2, 100.0, 1);
        let neg_hi = mk_tri(0.4, 200.0, 1);
        let pos_lo = mk_tri(0.6, 500.0, 2);
        let pos_hi = mk_tri(0.8, 900.0, 2);
        let slice = mk_tri(0.5, 350.0, 0);

        let all_tris = vec![
            neg_lo.clone(),
            neg_hi,
            pos_lo,
            pos_hi.clone(),
            slice.clone(),
        ];
        // Suppose expression kept neg_lo, pos_hi, and slice.
        let kept_tris = vec![neg_lo, pos_hi, slice];

        // Plane x = 0.5 with +X normal keeps x <= 0.5 (neg_lo, neg_hi, slice).
        let pos_side = compute_clip_side_filter_cache(
            &all_tris,
            &kept_tris,
            Vec3::X,
            0.5,
            true,
        );
        assert_eq!(pos_side.stats, FilterStats { kept: 2, total: 3 });
        assert_eq!(pos_side.rescaled_range, Some((100.0, 350.0)));

        // Flipped -X normal keeps x >= 0.5 (pos_lo, pos_hi, slice).
        let neg_side = compute_clip_side_filter_cache(
            &all_tris,
            &kept_tris,
            -Vec3::X,
            -0.5,
            true,
        );
        assert_eq!(neg_side.stats, FilterStats { kept: 2, total: 3 });
        assert_eq!(neg_side.rescaled_range, Some((350.0, 900.0)));

        // With rescale disabled, range stays None while stats still track visible side.
        let no_rescale = compute_clip_side_filter_cache(
            &all_tris,
            &kept_tris,
            Vec3::X,
            0.5,
            false,
        );
        assert_eq!(no_rescale.stats, FilterStats { kept: 2, total: 3 });
        assert_eq!(no_rescale.rescaled_range, None);
    }

    #[test]
    fn clip_side_filter_cache_interpolates_crossing_triangle_extrema() {
        let crossing = SurfaceTri {
            p: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
            n: [[0.0, 0.0, 1.0]; 3],
            color: [1.0; 3],
            scalar: [0.0, 1.0, 1.0],
            boundary_id: 1,
            domain: 1,
        };
        let all_tris = vec![crossing.clone()];
        let kept_tris = vec![crossing];

        // Keep x <= 0.25: visible scalar range must be [0.0, 0.25], not [0.0, 1.0].
        let pos = compute_clip_side_filter_cache(&all_tris, &kept_tris, Vec3::X, 0.25, true);
        assert_eq!(pos.stats, FilterStats { kept: 1, total: 1 });
        let (lo, hi) = pos.rescaled_range.expect("expected rescaled range");
        assert!((lo - 0.0).abs() < 1e-6, "lo={lo}");
        assert!((hi - 0.25).abs() < 1e-6, "hi={hi}");

        // Flipped -X normal keeps x >= 0.25: visible scalar range must be [0.25, 1.0].
        let neg = compute_clip_side_filter_cache(&all_tris, &kept_tris, -Vec3::X, -0.25, true);
        assert_eq!(neg.stats, FilterStats { kept: 1, total: 1 });
        let (lo, hi) = neg.rescaled_range.expect("expected rescaled range");
        assert!((lo - 0.25).abs() < 1e-6, "lo={lo}");
        assert!((hi - 1.0).abs() < 1e-6, "hi={hi}");

        // Microscale crossing edge (< f32::EPSILON) must still interpolate visible extrema.
        let micro = SurfaceTri {
            p: [[0.0, 0.0, 0.0], [1e-7, 0.0, 0.0], [1e-7, 1e-7, 0.0]],
            n: [[0.0, 0.0, 1.0]; 3],
            color: [1.0; 3],
            scalar: [0.0, 10.0, 10.0],
            boundary_id: 1,
            domain: 1,
        };
        let micro_cache = compute_clip_side_filter_cache(
            &[micro.clone()],
            &[micro],
            Vec3::X,
            5e-8,
            true,
        );
        let (mlo, mhi) = micro_cache.rescaled_range.expect("expected microscale range");
        assert!((mlo - 0.0).abs() < 1e-5, "mlo={mlo}");
        assert!((mhi - 5.0).abs() < 1e-4, "mhi={mhi}");
    }
}
