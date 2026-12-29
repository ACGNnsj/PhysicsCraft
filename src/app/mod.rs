//! Application state, solver orchestration, docking layout and eframe entry.

mod bottom;
mod graphics;
mod ribbon;
mod settings;
mod settings_advanced;
mod tree;
mod widgets;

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
    DisplayMode, FunctionDef, GeometryFeature, GeometryKind, HeatBcKind, ParamEval, Parameter,
    PhysicsKind, PlotGroupKind, PlotQuantity, Project, StudyKind, VariableDef,
};
use crate::render::{FrameUniforms, ViewportRenderer};
use crate::results::{
    build_deformed_slice_tris, build_deformed_surface_tris, build_deformed_wire_segments, deformed_bbox, build_isosurface_tris,
    build_slice_tris, build_streamline_segments, build_vector_arrows, compute_auto_iso_levels,
    compute_cut_line, compute_plot_nodal_values, evaluate_plot_group, evaluate_probes,
    resolve_deform_scale, slice_plane_coord, CutLineResult, DatasetSource, DerivedSweepRow,
    ProbeEval, ResolvedDataset,
};
use crate::theme::{apply_theme, Palette, ThemeMode};
use eframe::egui::{self, Color32, Pos2, Rect, RichText, Vec2};
use egui_dock::{DockArea, DockState, NodeIndex, TabViewer};
use glam::{Mat4, Vec3};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug, Default)]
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
    pub clip_plane: Option<(ClipAxis, f32, Bounds)>,
    pub wire_color: [f32; 4],
    pub highlight: f32,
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
            wire_color: [1.0, 1.0, 1.0, 0.3],
            highlight: 0.0,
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

pub struct FrameExportState {
    pub dir: PathBuf,
    pub total_frames: usize,
    pub current_frame: usize,
    pub phase_mode: bool,
    pub wait_frames: u32,
    pub requested: bool,
}

pub struct WorkbenchApp {
    pub project: Project,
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
    pub scene_rev: u64,
    pub result_cache_rev: u64,
    pub scene_cache: SceneCache,
    pub probes: Vec<ProbeEval>,
    pub cut_line: CutLineResult,
    pub active_cut_line_def: Option<crate::model::CutLineDef>,
    pub sweep_plot: Vec<(f64, f64)>,
    pub dataset_eval_cache: Option<(u64, String, Result<Arc<ResolvedDataset>, String>)>,
    pub derived_eval_cache: Option<(u64, u64, Vec<DerivedSweepRow>)>,
    pub plot_eval_error: Option<String>,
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
    pub gmsh_launch_mesh_sig: (crate::model::MeshPreset, u64, Vec<(usize, u64)>),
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

        let mut app = Self {
            project: Project::demo(),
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
            scene_rev: 1,
            result_cache_rev: 0,
            scene_cache: SceneCache::default(),
            probes: Vec::new(),
            cut_line: CutLineResult::default(),
            active_cut_line_def: None,
            sweep_plot: Vec::new(),
            dataset_eval_cache: None,
            derived_eval_cache: None,
            plot_eval_error: None,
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
            gmsh_launch_mesh_sig: (crate::model::MeshPreset::Normal, 35.0_f64.to_bits(), Vec::new()),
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

    // -----------------------------------------------------------------------
    // Model state helpers
    // -----------------------------------------------------------------------

    pub fn solution_active(&self) -> bool {
        self.solution.is_some() && self.project.results.mode != DisplayMode::Geometry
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
            self.mesh = None;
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
                    self.mesh = None;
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
                self.mesh = None;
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
            .map(|s| s.cases.as_slice())
            .unwrap_or(&[]);
        let sweep_parameter = self
            .solution
            .as_ref()
            .and_then(|s| s.sweep_parameter.as_deref());
        DatasetSource {
            cases,
            fallback_mesh: self.mesh.as_deref(),
            sweep_parameter,
        }
    }

    pub(super) fn activate_plot_group(&mut self, pg_id: &str) {
        self.project.results.apply_plot_group(pg_id);
        if let Some(sol) = &mut self.solution {
            if !sol.cases.is_empty() {
                sol.active_case = self.project.results.active_case.min(sol.cases.len() - 1);
            }
        }
        self.invalidate_results();
    }

    pub fn refresh_result_cache(&mut self) {
        let params = self.params.clone();
        let mut legacy_params = params.clone();
        if self.solution_active() {
            if let (Some(name), Some(val)) = (
                self.solution.as_ref().and_then(|s| s.sweep_parameter.as_deref()),
                self.active_case().and_then(|c| c.param_value),
            ) {
                legacy_params.insert(name.to_owned(), val);
            }
        }
        let probes_def = self.project.results.probes.clone();
        let cut_def = self.project.results.cut_line.clone();
        let (mut probes, mut cut) = {
            let mesh: Option<&MeshData> = if self.solution_active() {
                self.active_case().map(|c| c.mesh.as_ref())
            } else {
                self.mesh.as_deref()
            };
            let values: Option<&[f64]> = if self.solution_active() {
                self.active_case().map(|c| c.result.values.as_slice())
            } else {
                None
            };
            let probes = evaluate_probes(&probes_def, &legacy_params, mesh, values);
            let cut = compute_cut_line(&cut_def, &legacy_params, mesh, values);
            (probes, cut)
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
                        self.plot_eval_error = None;
                        match out.dataset {
                            ResolvedDataset::CutLine { cut: ds_cut, .. } => {
                                cut = ds_cut;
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
                            ResolvedDataset::Probes { evals, .. } => probes = evals,
                            _ => {}
                        }
                    }
                    Err(e) => {
                        self.plot_eval_error = Some(e.clone());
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
        self.cut_line = cut;
        self.active_cut_line_def = Some(active_cut_def);
        self.sweep_plot.clear();
        if let Some(sol) = &self.solution {
            if sol.cases.len() > 1 {
                for c in &sol.cases {
                    if let Some(p) = c.param_value {
                        self.sweep_plot.push((p, c.result.max));
                    }
                }
            }
        }
        self.result_cache_rev = self.scene_rev;
    }

    fn effective_case_params(&self, case: &CaseSolution) -> HashMap<String, f64> {
        let mut eff = self.params.clone();
        if let (Some(sol), Some(pval)) = (&self.solution, case.param_value) {
            if let Some(pname) = sol.sweep_parameter.as_deref() {
                if !pname.is_empty() {
                    eff.insert(pname.to_owned(), pval);
                }
            }
        }
        eff
    }

    #[allow(clippy::type_complexity)]
    fn resolve_3d_plot_scene(
        &mut self,
        results: &crate::model::ResultsConfig,
    ) -> Option<(
        DisplayMode,
        Arc<CaseSolution>,
        HashMap<String, f64>,
        Option<(ClipAxis, f32, Vec<SurfaceTri>)>,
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
                        ResolvedDataset::Slice { case, case_params, axis, offset, tris, .. } => {
                            let eff = case_params.unwrap_or_else(|| self.effective_case_params(&case));
                            Some((out.mode, case, eff, Some((axis, offset, tris))))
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
        let mut clip_plane: Option<(ClipAxis, f32, Bounds)> = None;
        let mut mode = DisplayMode::Geometry;
        let mut highlight = 0.0f32;
        let mut used_solution = false;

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
                        Ok(_) => {}
                        Err(e) => self.plot_eval_error = Some(e),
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
                let cur_case_ptr = Arc::as_ptr(&case) as usize;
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
                let deform_active = results.deform_enabled
                    && disp_ref.is_some_and(|d| d.len() == mesh.nodes.len());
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
                if results.isosurface_enabled {
                    let levels = compute_auto_iso_levels(&active_values, results.isosurface_levels);
                    let disp_pair = if deform_active {
                        disp_ref.map(|d| (d, eff_deform_scale))
                    } else {
                        None
                    };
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
                    clip_active = results.clip_enabled || mode == DisplayMode::SliceContour;
                    if clip_active {
                        clip_plane = Some((results.clip_axis, results.clip_offset, active_bbox));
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
                    let make_slice = |axis: ClipAxis, offset: f32| {
                        if deform_active {
                            build_deformed_slice_tris(mesh, &active_values, axis, offset, disp_ref.unwrap(), eff_deform_scale)
                        } else {
                            build_slice_tris(mesh, &active_values, axis, offset)
                        }
                    };
                    if let Some((s_axis, s_offset, slice_tris)) = precomputed_slice {
                        clip_active = true;
                        clip_plane = Some((s_axis, s_offset, active_bbox));
                        if custom_qty_applied || deform_active {
                            tris.extend(make_slice(s_axis, s_offset));
                        } else {
                            tris.extend(slice_tris);
                        }
                    } else {
                        clip_active = results.clip_enabled || mode == DisplayMode::SliceContour;
                        if clip_active {
                            clip_plane = Some((results.clip_axis, results.clip_offset, active_bbox));
                        }
                        if clip_active && (results.clip_show_slice || mode == DisplayMode::SliceContour) {
                            tris.extend(make_slice(results.clip_axis, results.clip_offset));
                        }
                    }
                }
                if !anim_only {
                    if results.vector_overlay {
                        match build_vector_arrows(
                            &case,
                            &self.project,
                            &eff_params,
                            results.arrow_scale,
                            results.arrow_max_count,
                        ) {
                            Ok(segs) => arrows = segs,
                            Err(e) => self.plot_eval_error = Some(e),
                        }
                    }
                    if results.streamline_enabled {
                        match build_streamline_segments(
                            &case,
                            &self.project,
                            &eff_params,
                            results.colormap,
                            results.streamline_count,
                            results.streamline_max_steps,
                        ) {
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
        }
        if !used_solution {
            if let Some(mesh) = &self.mesh {
                tris = mesh.surface_tris(&self.features, None);
                if self.project.mesh.show_wireframe {
                    wire = mesh.wire_segments();
                }
            } else if let Some(preview) = &self.preview {
                tris = preview.tris.clone();
                if self.project.mesh.show_wireframe {
                    wire = preview.wire.clone();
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
            wire_color,
            highlight,
        };
        if anim_only {
            self.result_cache_rev = self.scene_rev;
        } else if self.result_cache_rev != self.scene_rev {
            self.refresh_result_cache();
        }
    }

    /// Build the wgpu frame uniforms from the current camera, clip plane and scene.
    pub fn frame_uniforms(&self, aspect: f32) -> FrameUniforms {
        let (axis, clip_offset, bbox) = self
            .scene_cache
            .clip_plane
            .unwrap_or_else(|| (self.project.results.clip_axis, self.project.results.clip_offset, self.active_bbox()));
        let eye = self.camera.eye();
        let light_dir = (self.camera.eye() - self.camera.target).normalize_or_zero() * 0.45
            + Vec3::new(-0.35, -0.55, 0.75);
        let light_dir = light_dir.normalize_or_zero();
        let mut clip_normal = [1.0f32, 0.0, 0.0];
        let mut clip_d = 0.0f32;
        let active = self.scene_cache.clip_active;
        if active && !bbox.is_empty() {
            let ai = axis.index();
            let center = bbox.center();
            let plane_coord = slice_plane_coord(bbox, axis, clip_offset);
            let eye_axis = [eye.x as f64, eye.y as f64, eye.z as f64][ai];
            let s = if eye_axis >= center[ai] { 1.0 } else { -1.0 };
            clip_normal = [0.0; 3];
            clip_normal[ai] = s as f32;
            clip_d = (s * plane_coord) as f32;
        }
        FrameUniforms {
            view_proj: self.camera.view_proj(aspect).to_cols_array_2d(),
            camera_pos: [eye.x, eye.y, eye.z],
            light_dir: [light_dir.x, light_dir.y, light_dir.z],
            clip_normal,
            clip_d,
            clip_enabled: active,
            selected_boundary: self.selected_boundary.unwrap_or(0),
            contour: self.scene_cache.contour,
            vmin: self.scene_cache.vmin,
            vmax: self.scene_cache.vmax,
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
        let bbox = self.active_bbox();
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

    pub(super) fn current_mesh_sig(&self) -> (crate::model::MeshPreset, u64, Vec<(usize, u64)>) {
        let factors = self
            .project
            .mesh
            .domain_size_factors
            .iter()
            .map(|&(d, f)| (d, f.to_bits()))
            .collect();
        (
            self.project.mesh.preset,
            self.project.mesh.feature_angle_deg.to_bits(),
            factors,
        )
    }

    pub(super) fn out_of_range_boundary_ids(&self, max_bnd: u32) -> Vec<u32> {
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

        let mut bad = Vec::new();
        if check_heat {
            for bc in &self.project.physics.heat.boundaries {
                if bc.boundary == 0 || bc.boundary > max_bnd {
                    bad.push(bc.boundary);
                }
            }
        }
        if check_electro {
            for bc in &self.project.physics.electro.boundaries {
                if bc.boundary == 0 || bc.boundary > max_bnd {
                    bad.push(bc.boundary);
                }
            }
        }
        if check_current {
            for bc in &self.project.physics.current.boundaries {
                if bc.boundary == 0 || bc.boundary > max_bnd {
                    bad.push(bc.boundary);
                }
            }
        }
        if check_solid {
            for bc in &self.project.physics.solid.boundaries {
                if bc.boundary == 0 || bc.boundary > max_bnd {
                    bad.push(bc.boundary);
                }
            }
        }
        if check_fluid {
            for bc in &self.project.physics.fluid.boundaries {
                if bc.boundary == 0 || bc.boundary > max_bnd {
                    bad.push(bc.boundary);
                }
            }
        }
        bad.sort_unstable();
        bad.dedup();
        bad
    }

    fn check_gmsh_boundaries_before_solve(&mut self) -> bool {
        if !self.gmsh_bnds_need_review {
            return true;
        }
        let max_bnd = self.mesh.as_ref().map(|m| m.boundaries.len() as u32).unwrap_or(0);
        let bad = self.out_of_range_boundary_ids(max_bnd);
        if bad.is_empty() {
            self.gmsh_bnds_need_review = false;
            return true;
        }
        let ids = bad.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(", ");
        self.push_log(
            LogLevel::Error,
            format!(
                "无法求解：切换为 Gmsh 网格后，物理场边界条件包含超出当前边界面组范围 (1..={max_bnd}) 的失效编号 [{ids}]，请先修正或删除这些边界条件。"
            ),
        );
        false
    }

    pub fn load_project(&mut self, mut project: Project, path: Option<PathBuf>) {
        self.cancel_background();
        self.project_rev = self.project_rev.wrapping_add(1);
        self.gmsh_bnds_need_review = false;
        project.results.active_case = 0;
        project.results.ensure_defaults();
        self.project = project;
        self.project_path = path;
        self.mesh = None;
            self.amr_mesh_override = None;
        self.mesh_stale = false;
        self.solution = None;
        self.features.clear();
        self.preview = None;
        self.params.clear();
        self.param_evals.clear();
        self.geometry_error = None;
        self.selected_boundary = None;
        self.selected_domain = None;
        self.live_convergence.clear();
        self.sweep_plot.clear();
        self.dataset_eval_cache = None;
        self.derived_eval_cache = None;
        self.plot_eval_error = None;
        self.active_solve_sweep_param = None;
        self.solving = false;
        self.solve_is_external = false;
        self.expanded = default_expanded();
        self.selection = Selection::Parameters;
        self.active_ribbon = RibbonTab::Home;
        self.camera = OrbitCamera::default();
        self.recompute_model(true);
        self.fit_view();
        self.invalidate_results();
    }

    pub fn action_new_project(&mut self) {
        self.load_project(Project::blank(), None);
        self.push_log(LogLevel::Success, "已新建空白工程（金属块稳态传热）");
    }

    pub(super) fn action_load_template(&mut self, project: Project, desc: &str) {
        self.load_project(project, None);
        self.push_log(LogLevel::Success, format!("已加载工程模板：{desc}"));
    }

    pub fn action_load_demo(&mut self) {
        self.load_project(Project::demo(), None);
        self.push_log(
            LogLevel::Success,
            "已加载演示案例：带局部热源与对流散热的 3D 金属散热块（铝，L×W×H = 120×80×20 mm）",
        );
    }

    pub fn action_open_project(&mut self) {
        let picked = rfd::FileDialog::new()
            .add_filter("多物理场工程 (*.json)", &["json"])
            .pick_file();
        if let Some(path) = picked {
            match std::fs::read_to_string(&path)
                .map_err(|e| format!("无法读取文件: {e}"))
                .and_then(|t| Project::from_json(&t))
            {
                Ok(p) => {
                    self.load_project(p, Some(path.clone()));
                    self.push_log(LogLevel::Success, format!("已打开工程: {}", path.display()));
                }
                Err(e) => self.push_log(LogLevel::Error, format!("打开工程失败: {e}")),
            }
        }
    }

    pub fn action_save_project(&mut self, save_as: bool) {
        let path = if !save_as {
            self.project_path.clone()
        } else {
            None
        };
        let path = match path {
            Some(p) => p,
            None => {
                let default_name = format!("{}.json", sanitize_filename(&self.project.name));
                match rfd::FileDialog::new()
                    .add_filter("多物理场工程 (*.json)", &["json"])
                    .set_file_name(default_name)
                    .save_file()
                {
                    Some(p) => {
                        let mut p = p;
                        if p.extension().is_none() {
                            p.set_extension("json");
                        }
                        p
                    }
                    None => return,
                }
            }
        };
        self.project.results.active_case = self
            .solution
            .as_ref()
            .map(|s| s.active_case)
            .unwrap_or(0);
        match self.project.to_json() {
            Ok(text) => match std::fs::write(&path, text) {
                Ok(()) => {
                    self.project_path = Some(path.clone());
                    self.push_log(LogLevel::Success, format!("工程已保存: {}", path.display()));
                }
                Err(e) => self.push_log(LogLevel::Error, format!("保存工程失败: {e}")),
            },
            Err(e) => self.push_log(LogLevel::Error, e),
        }
    }

    // -----------------------------------------------------------------------
    // Geometry actions
    // -----------------------------------------------------------------------

    fn next_feature_name(&self, base: &str) -> String {
        let mut n = self.project.geometry.len() + 1;
        loop {
            let name = format!("{base} {n}");
            if !self.project.geometry.iter().any(|g| g.name == name) {
                return name;
            }
            n += 1;
        }
    }

    fn next_free_x(&self, half_width: f64) -> f64 {
        let b = features_bbox(&self.features);
        if b.is_empty() {
            0.0
        } else {
            b.max.x + 0.01 + half_width
        }
    }

    pub fn action_add_box(&mut self) {
        let idx = self.project.geometry.len();
        let half = 0.02;
        let x = self.next_free_x(half);
        let y = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().y };
        let z = if self.features.is_empty() { 0.02 } else { features_bbox(&self.features).center().z };
        let mat = if self.project.materials.len() > 1 { 1 } else { 0 };
        let feat = GeometryFeature {
            name: self.next_feature_name("长方体"),
            kind: GeometryKind::Box { width: "0.04".into(), depth: "0.04".into(), height: "0.04".into() },
            position: [fmt_expr_num(x), fmt_expr_num(y), fmt_expr_num(z)],
            material: mat,
        };
        self.project.geometry.push(feat);
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已添加参数化长方体（域 {}）", idx + 1));
    }

    pub fn action_add_cylinder(&mut self) {
        let idx = self.project.geometry.len();
        let half = 0.025;
        let x = self.next_free_x(half);
        let y = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().y };
        let z = if self.features.is_empty() { 0.03 } else { features_bbox(&self.features).center().z };
        let mat = if self.project.materials.len() > 1 { 1 } else { 0 };
        let feat = GeometryFeature {
            name: self.next_feature_name("圆柱体"),
            kind: GeometryKind::Cylinder { radius: "0.025".into(), height: "0.06".into() },
            position: [fmt_expr_num(x), fmt_expr_num(y), fmt_expr_num(z)],
            material: mat,
        };
        self.project.geometry.push(feat);
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已添加参数化圆柱体（域 {}）", idx + 1));
    }

    pub fn action_add_sphere(&mut self) {
        let idx = self.project.geometry.len();
        let half = 0.03;
        let x = self.next_free_x(half);
        let y = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().y };
        let z = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().z };
        let mat = if self.project.materials.len() > 1 { 1 } else { 0 };
        let feat = GeometryFeature {
            name: self.next_feature_name("球体"),
            kind: GeometryKind::Sphere { radius: "0.03".into() },
            position: [fmt_expr_num(x), fmt_expr_num(y), fmt_expr_num(z)],
            material: mat,
        };
        self.project.geometry.push(feat);
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已添加参数化球体（域 {}）", idx + 1));
    }

    pub fn action_add_cone(&mut self) {
        let idx = self.project.geometry.len();
        let x = self.next_free_x(0.03);
        let y = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().y };
        let z = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().z };
        self.project.geometry.push(GeometryFeature {
            name: self.next_feature_name("圆台"),
            kind: GeometryKind::Cone {
                bottom_radius: "0.03".into(),
                top_radius: "0.012".into(),
                height: "0.06".into(),
            },
            position: [fmt_expr_num(x), fmt_expr_num(y), fmt_expr_num(z)],
            material: 0,
        });
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已添加参数化圆台/圆锥（域 {}）", idx + 1));
    }

    pub fn action_add_torus(&mut self) {
        let idx = self.project.geometry.len();
        let x = self.next_free_x(0.045);
        let y = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().y };
        let z = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().z };
        self.project.geometry.push(GeometryFeature {
            name: self.next_feature_name("圆环"),
            kind: GeometryKind::Torus {
                major_radius: "0.035".into(),
                minor_radius: "0.01".into(),
            },
            position: [fmt_expr_num(x), fmt_expr_num(y), fmt_expr_num(z)],
            material: 0,
        });
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已添加参数化圆环（域 {}）", idx + 1));
    }

    pub fn action_add_extrude2d(&mut self) {
        let idx = self.project.geometry.len();
        let x = self.next_free_x(0.0);
        let y = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().y - 0.03 };
        let z = if self.features.is_empty() { 0.0 } else { features_bbox(&self.features).center().z };
        self.project.geometry.push(GeometryFeature {
            name: self.next_feature_name("2D 拉伸"),
            kind: GeometryKind::Extrude2D {
                polygon: "0,0; 0.06,0; 0.06,0.02; 0.02,0.02; 0.02,0.06; 0,0.06".into(),
                height: "0.03".into(),
            },
            position: [fmt_expr_num(x), fmt_expr_num(y), fmt_expr_num(z)],
            material: 0,
        });
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已添加 L 形 2D 拉伸图元（域 {}）", idx + 1));
    }

    pub fn action_export_vtu_pvd(&mut self) {
        let Some(sol) = self.solution.as_ref() else {
            self.push_log(LogLevel::Warn, "请先完成求解后再导出 VTU/PVD 文件".to_owned());
            return;
        };
        if sol.cases.len() <= 1 {
            let Some(case) = self.active_case().cloned() else { return };
            let Some(path) = rfd::FileDialog::new()
                .set_title("导出 ParaView VTU 文件")
                .add_filter("VTK UnstructuredGrid", &["vtu"])
                .set_file_name("solution.vtu")
                .save_file()
            else {
                return;
            };
            match crate::vtu_export::export_case_vtu(&path, &case) {
                Ok(()) => self.push_log(LogLevel::Success, format!("已导出 VTU 文件：{}", path.display())),
                Err(e) => self.push_log(LogLevel::Error, format!("导出 VTU 失败：{e}")),
            }
        } else {
            let cases = sol.cases.clone();
            let Some(dir) = rfd::FileDialog::new()
                .set_title("选择 ParaView PVD + VTU 序列输出目录")
                .pick_folder()
            else {
                return;
            };
            match crate::vtu_export::export_solution_pvd(&dir, &self.project.name, &cases) {
                Ok(pvd) => self.push_log(
                    LogLevel::Success,
                    format!("已导出 {} 个工况的 VTU 序列与索引：{}", cases.len(), pvd.display()),
                ),
                Err(e) => self.push_log(LogLevel::Error, format!("导出 PVD/VTU 失败：{e}")),
            }
        }
    }

    pub fn action_export_cutline_svg(&mut self, series: &[(String, Vec<[f64; 2]>)], xlabel: &str, ylabel: &str) {
        if series.is_empty() || series.iter().all(|(_, pts)| pts.is_empty()) {
            self.push_log(LogLevel::Warn, "当前无剖线数据可导出 SVG".to_owned());
            return;
        }
        let Some(path) = rfd::FileDialog::new()
            .set_title("导出 1D 曲线为 SVG 矢量图")
            .add_filter("SVG 矢量图", &["svg"])
            .set_file_name("cutline_plot.svg")
            .save_file()
        else {
            return;
        };
        let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
        for (_, pts) in series {
            for &[x, y] in pts {
                if x.is_finite() && y.is_finite() {
                    xmin = xmin.min(x);
                    xmax = xmax.max(x);
                    ymin = ymin.min(y);
                    ymax = ymax.max(y);
                }
            }
        }
        let dx = (xmax - xmin).max(1e-12);
        let dy = (ymax - ymin).max(1e-12);
        let (w, h, ml, mr, mt, mb) = (720.0f64, 400.0f64, 68.0, 24.0, 30.0, 48.0);
        let pw = w - ml - mr;
        let ph = h - mt - mb;
        let colors = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2"];
        let mut svg = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
<rect width="100%" height="100%" fill="#ffffff"/>
<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#cbd5e1"/>
"##
        );
        for (si, (name, pts)) in series.iter().enumerate() {
            let color = colors[si % colors.len()];
            let mut poly = String::new();
            for &[x, y] in pts {
                let sx = ml + ((x - xmin) / dx) * pw;
                let sy = mt + ph - ((y - ymin) / dy) * ph;
                poly.push_str(&format!("{sx:.2},{sy:.2} "));
            }
            svg.push_str(&format!(
                r##"<polyline fill="none" stroke="{color}" stroke-width="2" points="{poly}"/>
"##
            ));
            let ly = mt + 16.0 + si as f64 * 16.0;
            let safe_name = name.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
            svg.push_str(&format!(
                r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{color}" stroke-width="2.5"/><text x="{:.1}" y="{:.1}" font-size="11" fill="#1e293b">{safe_name}</text>
"##,
                ml + 10.0, ly - 4.0, ml + 28.0, ly - 4.0, ml + 34.0, ly
            ));
        }
        // Numeric axis ticks (min, mid, max) for both X and Y axes
        for (ti, frac) in [0.0f64, 0.5, 1.0].iter().enumerate() {
            let xv = xmin + frac * (xmax - xmin);
            let sx = ml + frac * pw;
            let anchor = match ti { 0 => "start", 2 => "end", _ => "middle" };
            svg.push_str(&format!(
                r##"<line x1="{sx:.1}" y1="{:.1}" x2="{sx:.1}" y2="{:.1}" stroke="#94a3b8"/>
<text x="{sx:.1}" y="{:.1}" text-anchor="{anchor}" font-size="10" fill="#475569">{}</text>
"##,
                mt + ph, mt + ph + 4.0, mt + ph + 16.0, crate::results::fmt_smart(xv)
            ));
            let yv = ymin + frac * (ymax - ymin);
            let sy = mt + ph - frac * ph;
            svg.push_str(&format!(
                r##"<line x1="{:.1}" y1="{sy:.1}" x2="{ml:.1}" y2="{sy:.1}" stroke="#94a3b8"/>
<text x="{:.1}" y="{:.1}" text-anchor="end" font-size="10" fill="#475569">{}</text>
"##,
                ml - 4.0, ml - 7.0, sy + 3.5, crate::results::fmt_smart(yv)
            ));
        }
        let safe_xl = xlabel.replace('&', "&amp;").replace('<', "&lt;");
        let safe_yl = ylabel.replace('&', "&amp;").replace('<', "&lt;");
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="12" fill="#334155">{safe_xl}</text>
<text x="14" y="{:.1}" transform="rotate(-90 14,{:.1})" text-anchor="middle" font-size="12" fill="#334155">{safe_yl}</text>
</svg>
"##,
            ml + pw * 0.5, h - 8.0, mt + ph * 0.5, mt + ph * 0.5
        ));
        match std::fs::write(&path, svg) {
            Ok(()) => self.push_log(LogLevel::Success, format!("已导出 SVG 矢量曲线图：{}", path.display())),
            Err(e) => self.push_log(LogLevel::Error, format!("导出 SVG 失败：{e}")),
        }
    }

    pub fn action_import_geometry(&mut self) {
        let picked = rfd::FileDialog::new()
            .add_filter("网格文件 (*.stl, *.obj)", &["stl", "obj"])
            .pick_file();
        let Some(path) = picked else { return };
        match import_mesh_file(&path) {
            Ok((source, triangles)) => {
                let idx = self.project.geometry.len();
                let mat = if self.project.materials.len() > 1 { 1 } else { 0 };
                let feat = GeometryFeature {
                    name: format!("导入: {source}"),
                    kind: GeometryKind::Imported { source, triangles: triangles.clone() },
                    position: ["0".into(), "0".into(), "0".into()],
                    material: mat,
                };
                self.project.geometry.push(feat);
                self.project.add_domain_defaults(idx);
                self.selection = Selection::GeometryFeature(idx);
                self.active_ribbon = RibbonTab::Geometry;
                self.recompute_model(true);
                self.fit_view();
                self.push_log(
                    LogLevel::Success,
                    format!("已导入 {}（{} 个三角形）。体积网格采用体素化剖分，建议使用“较粗/标准”预设。", path.display(), triangles.len()),
                );
            }
            Err(e) => self.push_log(LogLevel::Error, format!("导入网格失败: {e}")),
        }
    }

    pub fn action_delete_feature(&mut self, idx: usize) {
        if idx >= self.project.geometry.len() {
            return;
        }
        let name = self.project.geometry[idx].name.clone();
        self.project.remove_domain(idx);
        self.project.geometry.remove(idx);
        self.selected_boundary = None;
        self.selected_domain = None;
        self.selection = Selection::Geometry;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(LogLevel::Success, format!("已删除几何图元: {name}"));
    }

    pub fn action_assign_material(&mut self, mat_idx: usize) {
        if self.project.materials.is_empty() {
            return;
        }
        let mat_idx = mat_idx.min(self.project.materials.len() - 1);
        let domain = match self.selection {
            Selection::GeometryFeature(i) => i,
            _ => self.selected_domain.unwrap_or(0),
        };
        let Some(feat) = self.project.geometry.get_mut(domain) else {
            self.push_log(LogLevel::Warn, "没有可指派材料的几何域，请先添加几何图元");
            return;
        };
        feat.material = mat_idx;
        let mat_name = self.project.materials[mat_idx].name.clone();
        self.recompute_model(false);
        self.push_log(
            LogLevel::Success,
            format!("已为域 {} 指派材料: {mat_name}", domain + 1),
        );
    }

    pub fn action_add_parameter(&mut self) {
        let mut n = self.project.parameters.len() + 1;
        let name = loop {
            let candidate = format!("p{n}");
            if !self.project.parameters.iter().any(|p| p.name == candidate) {
                break candidate;
            }
            n += 1;
        };
        self.project.parameters.push(Parameter {
            name,
            expression: "1".into(),
            description: "新参数".into(),
        });
        self.selection = Selection::Parameters;
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(false);
    }

    pub fn action_add_function(&mut self) {
        let mut n = self.project.functions.len() + 1;
        let name = loop {
            let candidate = format!("f{n}");
            if !self
                .project
                .functions
                .iter()
                .any(|f| f.name.eq_ignore_ascii_case(&candidate))
            {
                break candidate;
            }
            n += 1;
        };
        self.project
            .functions
            .push(FunctionDef::new(&name, &["x"], "x", "新函数"));
        self.selection = Selection::Functions;
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(false);
    }

    pub fn action_add_variable(&mut self) {
        let mut n = self.project.variables.len() + 1;
        let name = loop {
            let candidate = format!("v{n}");
            if !self
                .project
                .variables
                .iter()
                .any(|v| v.name.eq_ignore_ascii_case(&candidate))
            {
                break candidate;
            }
            n += 1;
        };
        self.project
            .variables
            .push(VariableDef::new(&name, "1", "新变量"));
        self.selection = Selection::Variables;
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(false);
    }

    pub fn action_add_csys(&mut self) {
        let mut n = self.project.coord_systems.len() + 1;
        let name = loop {
            let candidate = format!("csys{n}");
            if !self
                .project
                .coord_systems
                .iter()
                .any(|c| c.name.eq_ignore_ascii_case(&candidate))
            {
                break candidate;
            }
            n += 1;
        };
        self.project
            .coord_systems
            .push(CoordSystem::new(&name, "0", "0", "0", "0", "新坐标系"));
        self.selection = Selection::CoordSystems;
        self.active_ribbon = RibbonTab::Definitions;
    }

    /// Definitions › 测量: measure the current geometry preview (bounding box,
    /// surface area, volume) and show the result window.
    pub fn action_measure(&mut self) {
        match &self.preview {
            Some(p) => {
                let m = measure_preview(p);
                self.push_log(
                    LogLevel::Info,
                    format!(
                        "测量: 包围盒 {:.4} × {:.4} × {:.4} m，表面积 {:.6e} m²，体积 {:.6e} m³（{} 个域，{} 个边界）",
                        m.size.x, m.size.y, m.size.z, m.surface_area, m.volume, m.domains, m.boundaries
                    ),
                );
                self.measure = Some(m);
            }
            None => {
                self.measure = None;
                self.push_log(LogLevel::Warn, "测量: 当前没有可测量的几何，请先在“几何”中添加图元。".to_owned());
            }
        }
        self.show_measure = true;
    }

    /// Definitions › 查询: list each domain with its material, bounding box,
    /// surface area and volume.
    pub fn action_query(&mut self) {
        match &self.preview {
            Some(p) => {
                let rows = measure_domains(p);
                self.push_log(
                    LogLevel::Info,
                    format!("查询: 共 {} 个域", rows.len()),
                );
                for r in &rows {
                    let name = self
                        .features
                        .iter()
                        .find(|f| f.index == r.domain as usize)
                        .map(|f| f.name.clone())
                        .unwrap_or_else(|| format!("域 {}", r.domain));
                    self.push_log(
                        LogLevel::Info,
                        format!(
                            "  域 {} ({}) · 表面积 {:.6e} m² · 体积 {:.6e} m³",
                            r.domain, name, r.area, r.volume
                        ),
                    );
                }
                self.query_domains = rows;
            }
            None => {
                self.query_domains.clear();
                self.push_log(LogLevel::Warn, "查询: 当前没有几何域。".to_owned());
            }
        }
        self.show_query = true;
    }

    /// Definitions › 阵列: duplicate the source feature (the selected geometry
    /// feature, or the first one) into an nx × ny × nz array with the given
    /// spacing. Each copy becomes its own geometry domain.
    pub fn action_array(&mut self, nx: usize, ny: usize, nz: usize, dx: &str, dy: &str, dz: &str, rot_deg: f64) {
        if self.project.geometry.is_empty() {
            self.push_log(LogLevel::Warn, "阵列: 当前没有可复制的几何图元。".to_owned());
            return;
        }
        let src = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => i,
            _ => 0,
        };
        let nx = nx.max(1);
        let ny = ny.max(1);
        let nz = nz.max(1);
        let total = nx.saturating_mul(ny).saturating_mul(nz);
        if total <= 1 {
            self.push_log(LogLevel::Warn, "阵列: 数量至少有一个方向大于 1。".to_owned());
            return;
        }
        if total > 13 {
            self.push_log(LogLevel::Warn, format!("阵列: 共 {total} 个副本，超过上限 13；请减少数量。"));
            return;
        }
        let base = self.project.geometry[src].clone();
        let mut added = 0usize;
        let deg = format!("{rot_deg}");
        let cos_t = format!("cos(({deg})*pi/180)");
        let sin_t = format!("sin(({deg})*pi/180)");
        for k in 0..nx {
            for j in 0..ny {
                for l in 0..nz {
                    if k == 0 && j == 0 && l == 0 {
                        continue;
                    }
                    let mut copy = base.clone();
                    copy.name = format!("{} ({},{},{})", base.name, k + 1, j + 1, l + 1);
                    let mut px = base.position[0].clone();
                    let mut py = base.position[1].clone();
                    let mut pz = base.position[2].clone();
                    if rot_deg == 0.0 {
                        if k > 0 {
                            px = format!("({px})+({dx})*{k}");
                        }
                        if j > 0 {
                            py = format!("({py})+({dy})*{j}");
                        }
                    } else {
                        if k > 0 {
                            px = format!("({px})+({dx})*{k}*{cos_t}");
                            py = format!("({py})+({dx})*{k}*{sin_t}");
                        }
                        if j > 0 {
                            px = format!("({px})+(-({dy})*{j}*{sin_t})");
                            py = format!("({py})+({dy})*{j}*{cos_t}");
                        }
                    }
                    if l > 0 {
                        pz = format!("({pz})+({dz})*{l}");
                    }
                    copy.position = [px, py, pz];
                    let idx = self.project.geometry.len();
                    self.project.geometry.push(copy);
                    self.project.add_domain_defaults(idx);
                    added += 1;
                }
            }
        }
        self.selection = Selection::Geometry;
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(
            LogLevel::Success,
            format!("阵列: 由“{}”生成了 {added} 个副本（共 {} 个域）", base.name, self.project.geometry.len()),
        );
    }

    /// Definitions › 分割: split the selected box feature into nx × ny × nz
    /// sub-boxes (replacing the original; each sub-box is its own domain).
    pub fn action_split(&mut self, nx: usize, ny: usize, nz: usize) {
        let src = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => i,
            _ => {
                self.push_log(LogLevel::Warn, "分割: 请先在模型树或几何中选择一个长方体图元。".to_owned());
                return;
            }
        };
        let nx = nx.max(1);
        let ny = ny.max(1);
        let nz = nz.max(1);
        let total = nx.saturating_mul(ny).saturating_mul(nz);
        if total <= 1 {
            self.push_log(LogLevel::Warn, "分割: 至少一个方向的分段数要大于 1。".to_owned());
            return;
        }
        if total > 27 {
            self.push_log(LogLevel::Warn, format!("分割: 共 {total} 个子块，超过上限 27；请减少分段数。"));
            return;
        }
        let base = self.project.geometry[src].clone();
        let GeometryKind::Box { width, depth, height } = base.kind.clone() else {
            self.push_log(LogLevel::Warn, "分割: 目前只支持长方体（圆柱、球、导入网格暂不支持分割）。".to_owned());
            return;
        };
        let name = base.name.clone();
        let pos = base.position.clone();
        let mat = base.material;
        self.project.remove_domain(src);
        self.project.geometry.remove(src);
        let mut added = 0usize;
        for k in 0..nx {
            for j in 0..ny {
                for l in 0..nz {
                    let feat = GeometryFeature {
                        name: format!("{name} ({},{},{})", k + 1, j + 1, l + 1),
                        kind: GeometryKind::Box {
                            width: format!("({width})/({nx})"),
                            depth: format!("({depth})/({ny})"),
                            height: format!("({height})/({nz})"),
                        },
                        position: [
                            format!("({})+(({width})/({nx}))*({k} + 0.5 - ({nx})/2.0)", pos[0]),
                            format!("({})+(({depth})/({ny}))*({j} + 0.5 - ({ny})/2.0)", pos[1]),
                            format!("({})+(({height})/({nz}))*({l} + 0.5 - ({nz})/2.0)", pos[2]),
                        ],
                        material: mat,
                    };
                    let idx = self.project.geometry.len();
                    self.project.geometry.push(feat);
                    self.project.add_domain_defaults(idx);
                    added += 1;
                }
            }
        }
        self.selection = Selection::Geometry;
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(
            LogLevel::Success,
            format!("分割: “{name}”已分成 {added} 个子块（共 {} 个域）", self.project.geometry.len()),
        );
    }

    /// Definitions › 变换 › 镜像: add a mirrored copy of the selected feature
    /// across the plane X = 0, Y = 0 or Z = 0.
    pub fn action_mirror(&mut self, axis: usize) {
        let src = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => i,
            _ => {
                self.push_log(LogLevel::Warn, "镜像: 请先在模型树或几何中选择一个几何图元。".to_owned());
                return;
            }
        };
        let axis = axis.min(2);
        let base = self.project.geometry[src].clone();
        let label = ["X", "Y", "Z"][axis];
        let is_symmetric_on_axis = matches!(
            base.kind,
            GeometryKind::Box { .. }
                | GeometryKind::Cylinder { .. }
                | GeometryKind::Sphere { .. }
                | GeometryKind::Torus { .. }
        ) || (matches!(base.kind, GeometryKind::Cone { .. }) && axis != 2);
        let copy = if is_symmetric_on_axis {
            let mut c = base.clone();
            c.name = format!("{} (镜像 {label})", base.name);
            c.position[axis] = format!("-({})", base.position[axis]);
            c
        } else {
            let mirror_axis = match axis {
                0 => crate::model::MirrorAxis::X,
                1 => crate::model::MirrorAxis::Y,
                _ => crate::model::MirrorAxis::Z,
            };
            GeometryFeature {
                name: format!("{} (镜像 {label})", base.name),
                position: ["0".to_owned(), "0".to_owned(), "0".to_owned()],
                material: base.material,
                kind: GeometryKind::Mirror {
                    source: Box::new(base.clone()),
                    axis: mirror_axis,
                    offset: "0".to_owned(),
                },
            }
        };
        let idx = self.project.geometry.len();
        self.project.geometry.push(copy);
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(
            LogLevel::Success,
            format!("镜像: 已添加“{}”关于 {label} = 0 平面的镜像副本（域 {}）", base.name, idx + 1),
        );
    }

    /// Definitions › 变换 › 缩放: add a copy of the selected feature scaled by
    /// the given factor about the origin (position, size and radius scale).
    pub fn action_scale(&mut self, factor: &str) {
        let src = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => i,
            _ => {
                self.push_log(LogLevel::Warn, "缩放: 请先在模型树或几何中选择一个几何图元。".to_owned());
                return;
            }
        };
        let f = factor.trim();
        if f.is_empty() {
            self.push_log(LogLevel::Warn, "缩放: 缩放因子不能为空。".to_owned());
            return;
        }
        match crate::expr::eval(f, &self.params) {
            Ok(v) if v > 0.0 => {}
            Ok(_) => {
                self.push_log(LogLevel::Warn, "缩放: 缩放因子必须为正数。".to_owned());
                return;
            }
            Err(e) => {
                self.push_log(LogLevel::Warn, format!("缩放: 缩放因子表达式错误: {e}"));
                return;
            }
        }
        fn scale_feature_rec(feat: &mut GeometryFeature, f: &str) -> bool {
            let ok = match &mut feat.kind {
                GeometryKind::Box { width, depth, height } => {
                    *width = format!("({width})*({f})");
                    *depth = format!("({depth})*({f})");
                    *height = format!("({height})*({f})");
                    true
                }
                GeometryKind::Cylinder { radius, height } => {
                    *radius = format!("({radius})*({f})");
                    *height = format!("({height})*({f})");
                    true
                }
                GeometryKind::Sphere { radius } => {
                    *radius = format!("({radius})*({f})");
                    true
                }
                GeometryKind::Cone { bottom_radius, top_radius, height } => {
                    *bottom_radius = format!("({bottom_radius})*({f})");
                    *top_radius = format!("({top_radius})*({f})");
                    *height = format!("({height})*({f})");
                    true
                }
                GeometryKind::Torus { major_radius, minor_radius } => {
                    *major_radius = format!("({major_radius})*({f})");
                    *minor_radius = format!("({minor_radius})*({f})");
                    true
                }
                GeometryKind::Mirror { source, offset, .. } => {
                    *offset = format!("({offset})*({f})");
                    scale_feature_rec(source, f)
                }
                GeometryKind::Extrude2D { .. } | GeometryKind::Imported { .. } | GeometryKind::Boolean { .. } => false,
            };
            if ok {
                for p in &mut feat.position {
                    *p = format!("({p})*({f})");
                }
            }
            ok
        }
        let base = self.project.geometry[src].clone();
        let mut copy = base.clone();
        copy.name = format!("{} (缩放 {f})", base.name);
        if !scale_feature_rec(&mut copy, f) {
            self.push_log(LogLevel::Warn, "缩放: 目前支持长方体、圆柱体、球体、圆台、圆环及其镜像（2D拉伸、导入网格与布尔体暂不支持直接缩放）。".to_owned());
            return;
        }
        let idx = self.project.geometry.len();
        self.project.geometry.push(copy);
        self.project.add_domain_defaults(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Definitions;
        self.recompute_model(true);
        self.fit_view();
        self.push_log(
            LogLevel::Success,
            format!("缩放: 已添加“{}”按因子 {f} 缩放并关于原点缩放的副本（域 {}）", base.name, idx + 1),
        );
    }

    /// Definitions › 更多 › 删除图元: delete the selected geometry feature.
    pub fn action_delete_selected_feature(&mut self) {
        match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => self.action_delete_feature(i),
            _ => self.push_log(LogLevel::Warn, "删除图元: 请先在模型树或几何中选择一个几何图元。".to_owned()),
        }
    }

    pub fn action_set_physics(&mut self, kind: PhysicsKind) {
        if self.project.physics.kind != kind {
            self.project.physics.kind = kind;
            if !PlotQuantity::available_for(kind).contains(&self.project.results.plot_quantity) {
                self.project.results.plot_quantity = PlotQuantity::Primary;
            }
            self.solution = None;
            self.live_convergence.clear();
            self.invalidate_results();
            self.push_log(
                LogLevel::Success,
                format!("已切换物理场接口: {}（物理场与材料表达式已联动）", kind.label()),
            );
        }
        self.selection = Selection::Physics;
        self.active_ribbon = RibbonTab::Physics;
    }

    pub fn action_toggle_theme(&mut self, ctx: &egui::Context) {
        self.theme_mode = self.theme_mode.toggled();
        self.pal = apply_theme(ctx, self.theme_mode);
        self.invalidate_results();
    }

    pub fn action_reset_layout(&mut self) {
        self.dock = build_dock();
        self.ribbon_minimized = false;
    }

    // -----------------------------------------------------------------------
    // Mesh / solver / external actions
    // -----------------------------------------------------------------------

    pub fn do_generate_mesh(&mut self) -> bool {
        self.cancel_gmsh_background();
        self.project_rev = self.project_rev.wrapping_add(1);
        let has_import = !self.project.mesh.imported_mesh_path.trim().is_empty();
        if !has_import {
            if let Some(err) = self.geometry_error.clone() {
                self.push_log(LogLevel::Error, format!("无法生成网格：{err}"));
                return false;
            }
            if self.project.geometry.is_empty() {
                self.push_log(LogLevel::Error, "无法生成网格：几何为空，请先添加几何图元或导入外部网格");
                return false;
            }
        }
        match generate_mesh(&self.project, &self.params) {
            Ok(mesh) => {
                let nodes = mesh.nodes.len();
                let tets = mesh.tets.len();
                let faces = mesh.boundary_faces.len();
                let ms = mesh.generation_ms;
                let preset = mesh.preset.label();
                let pair_count = mesh.identity_pairs.len();
                if !has_import {
                    self.project.sync_identity_pairs(mesh.identity_pairs.clone());
                }
                self.mesh = Some(mesh);
                self.amr_mesh_override = None;
                self.mesh_stale = false;
                self.solution = None;
                self.live_convergence.clear();
                self.project.mesh.show_wireframe = true;
                self.selected_boundary = None;
                let max_bnd = self.mesh.as_ref().map(|m| m.boundaries.len() as u32).unwrap_or(0);
                self.gmsh_bnds_need_review = !self.out_of_range_boundary_ids(max_bnd).is_empty();
                self.invalidate_results();
                let pair_note = if self.project.geometry_finalization == crate::model::GeometryFinalization::FormAssembly {
                    format!("，检测到 {pair_count} 个装配一致对")
                } else {
                    String::new()
                };
                self.push_log(
                    LogLevel::Success,
                    format!("网格生成完成（{preset}）：{nodes} 节点，{tets} 四面体单元，{faces} 边界三角形{pair_note}，耗时 {ms:.1} ms"),
                );
                true
            }
            Err(e) => {
                self.push_log(LogLevel::Error, format!("网格生成失败：{e}"));
                false
            }
        }
    }

    pub fn start_internal_solve(&mut self, ctx: &egui::Context) {
        if self.gmsh_running {
            self.push_log(LogLevel::Warn, "Gmsh 网格划分正在后台运行，请等待完成或取消后再求解");
            return;
        }
        if !self.check_gmsh_boundaries_before_solve() {
            return;
        }
        if self.solving {
            self.push_log(LogLevel::Warn, "已有求解任务正在运行");
            return;
        }
        if let Some(err) = self.geometry_error.clone() {
            self.push_log(LogLevel::Error, format!("无法求解：{err}"));
            return;
        }
        if self.project.geometry.is_empty() && self.project.mesh.imported_mesh_path.trim().is_empty() {
            self.push_log(LogLevel::Error, "无法求解：几何为空且未导入外部网格");
            return;
        }
        self.solution = None;
        self.sweep_plot.clear();
        self.live_convergence.clear();
        self.live_case = (0, 1);
        self.live_iter = 0;
        self.live_max_iter = self.project.study.max_iterations;
        self.live_residual = 1.0;
        self.live_param_value = None;
        self.active_solve_sweep_param = if self.project.study.kind == StudyKind::Parametric {
            let trimmed = self.project.study.sweep_parameter.trim();
            if trimmed.is_empty() { None } else { Some(trimmed.to_owned()) }
        } else if self.project.study.kind == StudyKind::FrequencyDomain {
            Some("频率 f [Hz]".to_owned())
        } else {
            None
        };
        self.active_solve_is_transient = self.project.study.kind == StudyKind::Transient;
        self.transient_playing = false;
        self.solving = true;
        self.solve_is_external = false;
        self.solve_started_at = Some(Instant::now());
        self.cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        self.solver_rx = Some(rx);
        let initial_mesh = if !self.mesh_stale && self.project.study.kind != StudyKind::Parametric {
            self.amr_mesh_override.clone()
        } else {
            None
        };
        let project = self.project.clone();
        let cancel = self.cancel.clone();
        let ctx2 = ctx.clone();
        std::thread::spawn(move || {
            run_study_with_mesh(project, initial_mesh, tx, cancel);
            ctx2.request_repaint();
        });
        self.invalidate_results();
        self.solve_scene_rev = self.scene_rev;
        let kind_label = self.project.physics.kind.label();
        let study_label = self.project.study.kind.label();
        self.push_log(
            LogLevel::Info,
            format!("开始内置有限元求解：{kind_label} · {study_label} · 网格预设“{}”", self.project.mesh.preset.label()),
        );
        ctx.request_repaint();
    }

    pub fn start_external_solve(&mut self, ctx: &egui::Context) {
        if self.gmsh_running {
            self.push_log(LogLevel::Warn, "Gmsh 网格划分正在后台运行，请等待完成或取消后再求解");
            return;
        }
        if !self.check_gmsh_boundaries_before_solve() {
            return;
        }
        if self.solving {
            self.push_log(LogLevel::Warn, "已有求解任务正在运行");
            return;
        }
        let command = self.project.external.command.trim().to_owned();
        if command.is_empty() {
            self.selection = Selection::Study;
            self.active_ribbon = RibbonTab::Study;
            self.push_log(
                LogLevel::Error,
                "尚未配置外部求解器命令。请在“设置 → 研究 → 外部求解器”中填写命令，例如：python external/example_solver.py {job}",
            );
            return;
        }
        if self.mesh.is_none() || self.mesh_stale {
            if !self.do_generate_mesh() {
                return;
            }
        }
        let mesh = match self.mesh.clone() {
            Some(m) => m,
            None => return,
        };
        let features = self.features.clone();
        let job_raw = PathBuf::from(self.project.external.job_path.trim());
        let abs_job = if job_raw.is_absolute() {
            job_raw
        } else {
            std::env::current_dir().unwrap_or_default().join(job_raw)
        };
        let result_path = match write_job_file(&self.project, &self.params, &mesh, &features, &abs_job) {
            Ok(p) => p,
            Err(e) => {
                self.push_log(LogLevel::Error, format!("导出 job.json 失败: {e}"));
                return;
            }
        };
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        match spawn_external_solver(
            &command,
            &abs_job,
            &result_path,
            mesh,
            features,
            self.project.physics.kind,
            tx,
            cancel.clone(),
        ) {
            Ok(()) => {
                self.begin_external_solve(rx, cancel, 0, self.project.study.kind == StudyKind::Transient);
                self.push_log(
                    LogLevel::Success,
                    format!("已导出 job.json: {}", abs_job.display()),
                );
                self.push_log(LogLevel::Info, format!("已启动外部求解器: {command}"));
                ctx.request_repaint();
            }
            Err(e) => self.push_log(LogLevel::Error, format!("启动外部求解器失败: {e}")),
        }
    }

    fn begin_external_solve(
        &mut self,
        rx: Receiver<SolverMsg>,
        cancel: Arc<AtomicBool>,
        max_iter: u32,
        is_transient: bool,
    ) {
        self.cancel = cancel;
        self.solver_rx = Some(rx);
        self.solving = true;
        self.solve_is_external = true;
        self.solve_started_at = Some(Instant::now());
        self.active_solve_is_transient = is_transient;
        self.transient_playing = false;
        self.solution = None;
        self.sweep_plot.clear();
        self.live_convergence.clear();
        self.live_case = (0, 1);
        self.live_iter = 0;
        self.live_max_iter = max_iter;
        self.live_residual = 1.0;
        self.live_param_value = None;
        self.invalidate_results();
    }

    pub fn start_elmer_solve(&mut self, ctx: &egui::Context) {
        if self.gmsh_running {
            self.push_log(LogLevel::Warn, "Gmsh 网格划分正在后台运行，请等待完成或取消后再求解");
            return;
        }
        if !self.check_gmsh_boundaries_before_solve() {
            return;
        }
        if self.solving {
            self.push_log(LogLevel::Warn, "已有求解任务正在运行");
            return;
        }
        let solver = match crate::sif::find_elmer_solver() {
            Ok(p) => p,
            Err(e) => {
                self.push_log(LogLevel::Error, e);
                return;
            }
        };
        if (self.mesh.is_none() || self.mesh_stale) && !self.do_generate_mesh() {
            return;
        }
        let Some(mesh) = self.mesh.clone() else { return };
        let features = self.features.clone();
        let dir_str = self.export_dir.trim();
        let raw_dir = PathBuf::from(if dir_str.is_empty() { "physiccraft_elmer" } else { dir_str });
        let abs_dir = if raw_dir.is_absolute() {
            raw_dir
        } else {
            std::env::current_dir().unwrap_or_default().join(raw_dir)
        };
        let elmer_options = match self.build_elmer_options() {
            Ok(opt) => opt,
            Err(e) => {
                self.push_log(LogLevel::Error, format!("Elmer 配置无效: {e}"));
                return;
            }
        };
        let sif_path = match crate::sif::write_elmer_case_with_options(
            &self.project,
            &self.params,
            &mesh,
            &abs_dir,
            &elmer_options,
        ) {
            Ok(p) => p,
            Err(e) => {
                self.push_log(LogLevel::Error, format!("导出 Elmer 案例失败: {e}"));
                return;
            }
        };
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        if matches!(
            self.project.study.kind,
            crate::model::StudyKind::Eigenfrequency | crate::model::StudyKind::FrequencyDomain
        ) {
            self.push_log(
                LogLevel::Warn,
                format!(
                    "已导出 Elmer 特征频率案例: {}（Elmer 一键运行暂不支持多阶模态 VTU 回读，请使用内置求解器或手动运行 ElmerSolver）",
                    sif_path.display()
                ),
            );
            return;
        }
        let elmer_is_transient = matches!(elmer_options.time, crate::sif::ElmerTimeMode::Transient { .. });
        match crate::sif::spawn_elmer_solver(
            &solver,
            &abs_dir,
            mesh,
            features,
            self.project.physics.kind,
            self.project.study.kind,
            elmer_options,
            tx,
            cancel.clone(),
        ) {
            Ok(()) => {
                self.begin_external_solve(rx, cancel, 1000, elmer_is_transient);
                self.push_log(
                    LogLevel::Success,
                    format!("已导出 Elmer 案例: {}", sif_path.display()),
                );
                self.push_log(LogLevel::Info, format!("已启动 ElmerSolver: {solver}"));
                ctx.request_repaint();
            }
            Err(e) => self.push_log(LogLevel::Error, format!("启动 ElmerSolver 失败: {e}")),
        }
    }

    pub fn start_calculix_solve(&mut self, ctx: &egui::Context) {
        if self.gmsh_running {
            self.push_log(LogLevel::Warn, "Gmsh 网格划分正在后台运行，请等待完成或取消后再求解");
            return;
        }
        if !self.check_gmsh_boundaries_before_solve() {
            return;
        }
        if self.solving {
            self.push_log(LogLevel::Warn, "已有求解任务正在运行");
            return;
        }
        let solver = match crate::calculix::find_calculix_solver(&self.calculix_bin) {
            Ok(p) => p,
            Err(e) => {
                self.push_log(LogLevel::Error, e);
                return;
            }
        };
        if (self.mesh.is_none() || self.mesh_stale) && !self.do_generate_mesh() {
            return;
        }
        let Some(mesh) = self.mesh.clone() else { return };
        let features = self.features.clone();
        let dir_str = self.calculix_dir.trim();
        let raw_dir = PathBuf::from(if dir_str.is_empty() {
            "physiccraft_calculix"
        } else {
            dir_str
        });
        let abs_dir = if raw_dir.is_absolute() {
            raw_dir
        } else {
            std::env::current_dir().unwrap_or_default().join(raw_dir)
        };
        let opts = crate::calculix::CalculixOptions {
            nlgeom: self.calculix_nlgeom,
            solver_path: self.calculix_bin.clone(),
        };
        let inp_path = match crate::calculix::write_calculix_case(
            &self.project,
            &self.params,
            &mesh,
            &abs_dir,
            &opts,
        ) {
            Ok(p) => p,
            Err(e) => {
                self.push_log(LogLevel::Error, format!("导出 CalculiX 案例失败: {e}"));
                return;
            }
        };
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        match crate::calculix::spawn_calculix_solver(
            &solver,
            &abs_dir,
            mesh,
            Arc::new(features),
            self.project.physics.kind,
            self.project.study.kind,
            tx,
            cancel.clone(),
        ) {
            Ok(()) => {
                self.begin_external_solve(rx, cancel, 100, self.project.study.kind == StudyKind::Transient);
                self.push_log(
                    LogLevel::Success,
                    format!("已导出 CalculiX 案例: {}", inp_path.display()),
                );
                self.push_log(LogLevel::Info, format!("已启动 CalculiX (ccx): {solver}"));
                ctx.request_repaint();
            }
            Err(e) => self.push_log(LogLevel::Error, format!("启动 CalculiX 失败: {e}")),
        }
    }

    pub fn start_openfoam_solve(&mut self, ctx: &egui::Context) {
        if self.gmsh_running {
            self.push_log(LogLevel::Warn, "Gmsh 网格划分正在后台运行，请等待完成或取消后再求解");
            return;
        }
        if !self.check_gmsh_boundaries_before_solve() {
            return;
        }
        if self.solving {
            self.push_log(LogLevel::Warn, "已有求解任务正在运行");
            return;
        }
        let solver_name = match crate::openfoam::openfoam_solver_name(
            self.project.physics.kind,
            self.project.study.kind,
        ) {
            Ok(n) => n,
            Err(e) => {
                self.push_log(LogLevel::Error, e);
                return;
            }
        };
        let solver_bin = match crate::openfoam::find_openfoam_solver(solver_name, &self.openfoam_bin) {
            Ok(p) => p,
            Err(e) => {
                self.push_log(LogLevel::Error, e);
                return;
            }
        };
        if (self.mesh.is_none() || self.mesh_stale) && !self.do_generate_mesh() {
            return;
        }
        let Some(mesh) = self.mesh.clone() else {
            return;
        };
        let features = Arc::new(self.features.clone());
        let raw_dir = self.openfoam_dir.trim();
        let dir_path = std::path::PathBuf::from(if raw_dir.is_empty() {
            "physiccraft_openfoam"
        } else {
            raw_dir
        });
        let abs_dir = if dir_path.is_absolute() {
            dir_path
        } else {
            std::env::current_dir().unwrap_or_default().join(dir_path)
        };
        let max_iter = self.openfoam_max_iter.trim().parse::<u32>().unwrap_or(400);
        let opts = crate::openfoam::OpenFoamOptions {
            turbulence: self.openfoam_turbulence,
            max_iterations: max_iter,
            bin_dir_override: self.openfoam_bin.clone(),
        };
        let summary = match crate::openfoam::write_openfoam_case(
            &self.project,
            &self.params,
            &mesh,
            &abs_dir,
            &opts,
        ) {
            Ok(s) => s,
            Err(e) => {
                self.push_log(LogLevel::Error, format!("导出 OpenFOAM 案例失败: {e}"));
                return;
            }
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let is_transient = self.project.study.kind == StudyKind::Transient;
        match crate::openfoam::spawn_openfoam_solver(
            &solver_bin,
            &abs_dir,
            mesh,
            features,
            self.project.physics.kind,
            self.project.study.kind,
            summary.rho,
            summary.max_steps,
            tx,
            cancel.clone(),
        ) {
            Ok(()) => {
                self.begin_external_solve(rx, cancel, summary.max_steps, is_transient);
                self.push_log(
                    LogLevel::Success,
                    format!(
                        "已导出 OpenFOAM 案例 ({} 单元, {} 边界) 并启动 {}",
                        summary.n_cells, summary.n_patches, summary.solver_name
                    ),
                );
                ctx.request_repaint();
            }
            Err(e) => self.push_log(LogLevel::Error, format!("启动 OpenFOAM 失败: {e}")),
        }
    }

    pub fn action_export_job(&mut self) {
        if self.mesh.is_none() || self.mesh_stale {
            if !self.do_generate_mesh() {
                return;
            }
        }
        let Some(mesh) = self.mesh.clone() else { return };
        let job_raw = PathBuf::from(self.project.external.job_path.trim());
        let abs_job = if job_raw.is_absolute() {
            job_raw
        } else {
            std::env::current_dir().unwrap_or_default().join(job_raw)
        };
        match write_job_file(&self.project, &self.params, &mesh, &self.features, &abs_job) {
            Ok(result_path) => {
                self.push_log(LogLevel::Success, format!("已导出 job.json: {}", abs_job.display()));
                self.push_log(LogLevel::Info, format!("外部求解器应写入结果文件: {}", result_path.display()));
            }
            Err(e) => self.push_log(LogLevel::Error, format!("导出 job.json 失败: {e}")),
        }
    }

    pub fn action_cancel_solve(&mut self) {
        if self.solving {
            self.cancel.store(true, Ordering::Relaxed);
            self.push_log(LogLevel::Warn, "已请求取消求解…");
        }
    }

    pub fn action_import_mesh(&mut self) {
        if self.solving {
            return;
        }
        let Some(path) = rfd::FileDialog::new()
            .set_title("导入外部 3D 网格 (.msh / .stl)")
            .add_filter("3D 网格文件 (.msh, .stl)", &["msh", "stl"])
            .pick_file()
        else {
            return;
        };
        let path_str = path.to_string_lossy().into_owned();
        let prev = std::mem::replace(&mut self.project.mesh.imported_mesh_path, path_str.clone());
        if self.do_generate_mesh() {
            self.push_log(LogLevel::Success, format!("已导入外部网格: {path_str}"));
        } else {
            self.project.mesh.imported_mesh_path = prev;
        }
    }

    pub fn action_clear_imported_mesh(&mut self) {
        if self.solving || self.project.mesh.imported_mesh_path.is_empty() {
            return;
        }
        self.project_rev = self.project_rev.wrapping_add(1);
        self.gmsh_bnds_need_review = false;
        self.project.mesh.imported_mesh_path.clear();
        self.mesh = None;
            self.amr_mesh_override = None;
        self.mesh_stale = true;
        self.solution = None;
        self.invalidate_results();
        self.push_log(LogLevel::Info, "已清除导入网格，恢复内置几何网格剖分。");
    }

    fn poll_gmsh(&mut self, ctx: &egui::Context) {
        if !self.gmsh_running {
            return;
        }
        ctx.request_repaint();
        let finished = if let Some(rx) = &self.gmsh_rx {
            match rx.try_recv() {
                Ok(res) => Some(res),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Some(Err("Gmsh 后台线程意外中断".to_owned()))
                }
            }
        } else {
            None
        };
        if let Some(res) = finished {
            self.gmsh_running = false;
            self.gmsh_rx = None;
            let was_cancelled = self.gmsh_cancel.load(Ordering::Relaxed);
            if was_cancelled {
                self.gmsh_log.push("已取消 Gmsh 网格划分，未修改当前网格。".to_owned());
                self.push_log(LogLevel::Info, "Gmsh 网格划分已取消");
                return;
            }
            if self.solving
                || self.project_rev != self.gmsh_launch_rev
                || self.current_mesh_sig() != self.gmsh_launch_mesh_sig
            {
                self.gmsh_log.push("当前工程或网格设置已变更，或正在求解，已丢弃过期的 Gmsh 网格结果。".to_owned());
                self.push_log(LogLevel::Warn, "Gmsh 网格划分完成但工程/网格设置已变更，已忽略过期结果");
                return;
            }
            match res {
                Ok((mesh, msh_path, logs)) => {
                    let n_nodes = mesh.nodes.len();
                    let n_tets = mesh.tets.len();
                    let n_bnds = mesh.boundaries.len();
                    if self.gmsh_launched_parametric {
                        if self.project.geometry_finalization == crate::model::GeometryFinalization::FormAssembly {
                            self.project.sync_identity_pairs(mesh.identity_pairs.clone());
                        }
                        // Keep parametric geometry authoritative so subsequent geometry edits do not reload stale `.msh`
                        self.project.mesh.imported_mesh_path.clear();
                    } else {
                        self.project.mesh.imported_mesh_path = msh_path.to_string_lossy().into_owned();
                    }
                    self.mesh = Some(mesh);
                    self.mesh_stale = false;
                    self.amr_mesh_override = None;
                    self.solution = None;
                    self.live_convergence.clear();
                    self.selected_boundary = None;
                    self.invalidate_results();
                    self.gmsh_log = logs;
                    self.gmsh_log.push(format!("已加载 Gmsh 网格: {n_nodes} 节点 / {n_tets} 四面体 / {n_bnds} 边界面组"));
                    self.push_log(
                        LogLevel::Success,
                        format!("Gmsh 网格划分完成并加载: {n_nodes} 节点 / {n_tets} 四面体"),
                    );
                    let bad_bnds = self.out_of_range_boundary_ids(n_bnds as u32);
                    if !bad_bnds.is_empty() {
                        self.gmsh_bnds_need_review = true;
                        let ids = bad_bnds.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(", ");
                        let src_lbl = if self.gmsh_launched_parametric { "Gmsh 参数化网格" } else { "导入的 CAD 网格" };
                        let err_msg = format!(
                            "警告：{src_lbl}共有 {n_bnds} 个边界面组（1..={n_bnds}），但当前激活物理场存在越界边界条件编号 [{ids}]；求解已暂时拦截，请修正或删除这些边界条件后再求解。"
                        );
                        self.gmsh_log.push(err_msg.clone());
                        self.push_log(LogLevel::Error, err_msg);
                    } else {
                        self.gmsh_bnds_need_review = false;
                        if self.gmsh_launched_parametric {
                            let warn_msg = format!(
                                "提示：Gmsh 网格已按特征角重新分组边界（共 {n_bnds} 个边界面组，编号 1..={n_bnds}），求解前请核对物理场边界条件编号。"
                            );
                            self.gmsh_log.push(warn_msg.clone());
                            self.push_log(LogLevel::Warn, warn_msg);
                        }
                    }
                }
                Err(e) => {
                    self.gmsh_log = vec![format!("网格划分失败: {e}")];
                    self.push_log(LogLevel::Error, format!("Gmsh 网格划分失败: {e}"));
                }
            }
        }
    }

    fn poll_solver(&mut self, ctx: &egui::Context) {
        loop {
            let msg = match self.solver_rx.as_ref() {
                Some(rx) => match rx.try_recv() {
                    Ok(m) => Some(m),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => None,
                },
                None => break,
            };
            match msg {
                Some(m) => self.handle_solver_msg(m, ctx),
                None => {
                    self.solver_rx = None;
                    if self.solving {
                        self.solving = false;
                        self.push_log(LogLevel::Warn, "求解线程已结束");
                    }
                    break;
                }
            }
        }
        if self.solving {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
    }

    fn handle_solver_msg(&mut self, msg: SolverMsg, ctx: &egui::Context) {
        match msg {
            SolverMsg::Log(text) => self.push_log(LogLevel::Info, text),
            SolverMsg::Progress { case, case_count, iter, max_iter, residual, rel_residual, param_value } => {
                if iter == 0 || self.live_case.0 != case {
                    self.live_convergence.clear();
                }
                self.live_case = (case, case_count);
                self.live_iter = iter;
                self.live_max_iter = max_iter;
                self.live_residual = rel_residual;
                self.live_param_value = param_value;
                self.live_convergence.push(ConvergencePoint { iter, residual, rel_residual });
                if self.live_convergence.len() > 20_000 {
                    let drop_n = self.live_convergence.len() - 20_000;
                    self.live_convergence.drain(0..drop_n);
                }
            }
            SolverMsg::CaseDone { index, solution } => {
                let external = solution.stats.external;
                let sweep_param = if external { None } else { self.active_solve_sweep_param.clone() };
                let is_transient = self.active_solve_is_transient;
                let mut sol = self.solution.take().unwrap_or(SolutionData {
                    generation: 0,
                    cases: Vec::new(),
                    physics: solution.physics,
                    active_case: 0,
                    external,
                    sweep_parameter: sweep_param.clone(),
                    is_transient,
                });
                if sol.external != external || (external && index == 0) {
                    sol = SolutionData {
                        generation: 0,
                        cases: Vec::new(),
                        physics: solution.physics,
                        active_case: 0,
                        external,
                        sweep_parameter: sweep_param.clone(),
                        is_transient,
                    };
                }
                sol.generation = next_solution_gen();
                sol.sweep_parameter = sweep_param;
                sol.is_transient = is_transient;
                if sol.cases.len() <= index {
                    sol.cases.resize(index + 1, solution.clone());
                }
                sol.cases[index] = solution.clone();
                sol.active_case = index;
                sol.physics = solution.physics;
                sol.external = external;
                let case_count = sol.cases.len();
                self.solution = Some(sol);
                if external || case_count <= 1 {
                    let is_sweep = self.active_solve_sweep_param.is_some() || solution.param_value.is_some();
                    if !external && !is_sweep && self.scene_rev == self.solve_scene_rev {
                        self.project.sync_identity_pairs(solution.mesh.identity_pairs.clone());
                    }
                    self.mesh = Some(solution.mesh.clone());
                    self.mesh_stale = false;
                }
                self.project.results.set_legacy_case(index);
                if self.project.results.plot_quantity == PlotQuantity::ElectricPotential
                    && solution.result.secondary_values.is_none()
                {
                    self.project.results.plot_quantity = PlotQuantity::Primary;
                }
                if self.project.results.mode == DisplayMode::Geometry {
                    self.project.results.mode = DisplayMode::SurfaceContour;
                }
                self.invalidate_results();
                if self.screenshot.is_some() && !external {
                    self.selection = Selection::Results(if self.project.results.mode == DisplayMode::SliceContour {
                        ResultView::Slice
                    } else {
                        ResultView::Surface
                    });
                    self.active_ribbon = RibbonTab::Results;
                }
            }
            SolverMsg::Finished { cases } => {
                self.solving = false;
                self.solve_is_external = false;
                self.solver_rx = None;
                if cases > 1 {
                    let is_transient = self.solution.as_ref().map(|s| s.is_transient).unwrap_or(false);
                    if is_transient {
                        let steps = cases.saturating_sub(1);
                        self.push_log(
                            LogLevel::Success,
                            format!("瞬态求解完成：共 {steps} 个时间步（{cases} 个时间点）。可在“结果 → 表面云图”中播放或切换时间步，或在“剖线 / 扫描图”查看随时间演化曲线。"),
                        );
                    } else {
                        self.push_log(
                            LogLevel::Success,
                            format!("参数扫描完成：共 {cases} 个工况。在“结果 → 表面云图”中切换工况，或在“剖线 / 扫描图”查看最大值随参数变化曲线。"),
                        );
                    }
                } else {
                    self.push_log(LogLevel::Success, "求解流程完成。已切换到结果云图，可在“结果”设置中调整色带、剖切与探针。");
                }
            }
            SolverMsg::Failed { message } => {
                self.solving = false;
                self.solve_is_external = false;
                self.solver_rx = None;
                self.push_log(LogLevel::Error, format!("求解失败：{message}"));
            }
            SolverMsg::Cancelled => {
                self.solving = false;
                self.solve_is_external = false;
                self.solver_rx = None;
                self.push_log(LogLevel::Warn, "求解已取消");
            }
        }
        ctx.request_repaint();
    }

    // -----------------------------------------------------------------------
    // Screenshot support
    // -----------------------------------------------------------------------

    pub fn action_amr_refine_now(&mut self) {
        let Some(case) = self.active_case().cloned() else {
            self.push_log(LogLevel::Warn, "请先完成一次求解后再执行自适应网格加密 (AMR)".to_owned());
            return;
        };
        let indicators = crate::amr::compute_element_error_indicators(&case.mesh, &case.result);
        match crate::amr::refine_mesh_adaptive(
            &case.mesh,
            &indicators,
            self.project.mesh.amr_refine_fraction,
            100_000,
        ) {
            Ok((refined, stats)) => {
                self.mesh = Some(refined.clone());
                self.amr_mesh_override = Some(refined);
                self.solution = None;
                self.mesh_stale = false;
                self.invalidate_results();
                self.push_log(
                    LogLevel::Success,
                    format!(
                        "AMR 自适应加密完成：标记 {} 个高误差单元，四面体 {} → {}，节点 {} → {}，最大误差指示子 {:.3e}（可重新点击计算）",
                        stats.marked_tets,
                        stats.tets_before,
                        stats.tets_after,
                        stats.nodes_before,
                        stats.nodes_after,
                        stats.max_indicator
                    ),
                );
            }
            Err(e) => {
                self.push_log(LogLevel::Warn, format!("AMR 加密未执行：{e}"));
            }
        }
    }

    pub fn start_frame_export(&mut self) {
        let Some(sol) = self.solution.as_ref() else {
            self.push_log(LogLevel::Warn, "当前无求解结果可导出动画帧".to_owned());
            return;
        };
        let Some(dir) = rfd::FileDialog::new()
            .set_title("选择动画 PNG 帧序列输出目录")
            .pick_folder()
        else {
            return;
        };
        let has_disp = self
            .active_case()
            .map(|c| c.result.displacement.is_some())
            .unwrap_or(false);
        let phase_mode = has_disp
            && (sol.cases.len() <= 1
                || self.deform_anim_active
                || self.deform_anim_playing
                || matches!(
                    self.project.study.kind,
                    StudyKind::Eigenfrequency | StudyKind::LinearBuckling
                ));
        let total_frames = if phase_mode { 24 } else { sol.cases.len() };
        if total_frames == 0 {
            return;
        }
        let mut out_dir = dir.join("anim_001");
        for idx in 1u32..=9999 {
            let candidate = dir.join(format!("anim_{idx:03}"));
            if !candidate.exists() {
                out_dir = candidate;
                break;
            }
        }
        if let Err(e) = std::fs::create_dir_all(&out_dir) {
            self.push_log(LogLevel::Error, format!("无法创建动画输出目录 {}: {e}", out_dir.display()));
            return;
        }
        self.transient_playing = false;
        self.deform_anim_playing = false;
        if phase_mode {
            self.project.results.deform_enabled = true;
            self.deform_anim_active = true;
            self.deform_anim_phase = 0.0;
            self.deform_anim_case_ptr = self
                .active_case()
                .map_or(0, |c| Arc::as_ptr(c) as usize);
            self.scene_rev = self.scene_rev.wrapping_add(1);
        } else if let Some(s) = &mut self.solution {
            s.active_case = 0;
            self.project.results.set_legacy_case(0);
            self.invalidate_results();
        }
        self.frame_export = Some(FrameExportState {
            dir: out_dir.clone(),
            total_frames,
            current_frame: 0,
            phase_mode,
            wait_frames: 0,
            requested: false,
        });
        self.push_log(
            LogLevel::Info,
            format!("开始导出 {} 帧 PNG 动画序列至 {}", total_frames, out_dir.display()),
        );
    }

    fn frame_export_tick(&mut self, ctx: &egui::Context) {
        let mut finished_msg: Option<(LogLevel, String)> = None;
        let mut advance_to: Option<(usize, bool)> = None;
        {
            let Some(fe) = self.frame_export.as_mut() else { return };
            if !fe.requested {
                fe.wait_frames += 1;
                if fe.wait_frames >= 2 {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
                    fe.requested = true;
                }
            } else {
                let mut image: Option<Arc<egui::ColorImage>> = None;
                ctx.input(|i| {
                    for ev in &i.events {
                        if let egui::Event::Screenshot { image: img, .. } = ev {
                            image = Some(img.clone());
                        }
                    }
                });
                if let Some(img) = image {
                    let path = fe.dir.join(format!("frame_{:03}.png", fe.current_frame));
                    if let Err(e) = save_png(&path, &img) {
                        finished_msg = Some((LogLevel::Error, format!("帧导出失败: {e}")));
                    } else {
                        fe.current_frame += 1;
                        if fe.current_frame >= fe.total_frames {
                            finished_msg = Some((
                                LogLevel::Success,
                                format!(
                                    "已成功导出 {} 帧 PNG 序列至 {}",
                                    fe.total_frames,
                                    fe.dir.display()
                                ),
                            ));
                        } else {
                            fe.requested = false;
                            fe.wait_frames = 0;
                            advance_to = Some((fe.current_frame, fe.phase_mode));
                        }
                    }
                }
            }
        }
        if let Some((idx, phase_mode)) = advance_to {
            if phase_mode {
                let total = self.frame_export.as_ref().map(|f| f.total_frames).unwrap_or(24).max(1);
                self.deform_anim_phase = (idx as f32 / total as f32) * std::f32::consts::TAU;
                self.scene_rev = self.scene_rev.wrapping_add(1);
            } else if let Some(sol) = &mut self.solution {
                sol.active_case = idx.min(sol.cases.len().saturating_sub(1));
                self.project.results.set_legacy_case(sol.active_case);
                self.invalidate_results();
            }
        }
        if let Some((lvl, msg)) = finished_msg {
            self.frame_export = None;
            self.push_log(lvl, msg);
        }
    }

    fn screenshot_tick(&mut self, ctx: &egui::Context) {
        let mut log: Option<(LogLevel, String)> = None;
        let mut close_now = false;
        {
            let Some(ss) = self.screenshot.as_mut() else { return };
            ss.frame += 1;
            if !ss.saved {
                let mut image: Option<Arc<egui::ColorImage>> = None;
                ctx.input(|i| {
                    for ev in &i.events {
                        if let egui::Event::Screenshot { image: img, .. } = ev {
                            image = Some(img.clone());
                        }
                    }
                });
                if let Some(img) = image {
                    match save_png(&ss.path, &img) {
                        Ok(()) => log = Some((LogLevel::Success, format!("截图已保存: {}", ss.path.display()))),
                        Err(e) => log = Some((LogLevel::Error, format!("截图保存失败: {e}"))),
                    }
                    ss.saved = true;
                    ss.saved_at = ss.frame;
                }
            }
            if ss.saved {
                if ss.frame >= ss.saved_at + 3 {
                    close_now = true;
                }
            } else {
                let request_frame = if self.solving { 124 } else { 104 };
                let can_request = ss.frame >= request_frame
                    && ss.last_request.map(|last| ss.frame >= last + 10).unwrap_or(true);
                if can_request {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
                    ss.last_request = Some(ss.frame);
                }
                if ss.frame > 180 {
                    log = Some((LogLevel::Error, "截图超时：窗口未在预期帧数内返回画面".to_owned()));
                    ss.saved = true;
                    ss.saved_at = ss.frame;
                }
            }
        }
        if let Some((level, text)) = log {
            self.push_log(level, text);
        }
        if close_now {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

fn save_png(path: &std::path::Path, image: &egui::ColorImage) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("无法创建目录: {e}"))?;
        }
    }
    let (w, h) = (image.size[0], image.size[1]);
    let mut raw = Vec::with_capacity(w * h * 4);
    for px in &image.pixels {
        raw.extend_from_slice(&px.to_array());
    }
    image::save_buffer_with_format(
        path,
        &raw,
        w as u32,
        h as u32,
        image::ExtendedColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .map_err(|e| format!("{e}"))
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
                self.project.results.set_legacy_case(idx);
                self.invalidate_results();
            }
        }
        if self.frame_export.is_some() {
            self.frame_export_tick(&ctx);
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

        self.ui_ribbon(ui);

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

        if self.screenshot.is_some() {
            ctx.request_repaint();
            self.screenshot_tick(&ctx);
        }
    }
}

impl WorkbenchApp {
    pub(super) fn action_set_finalization(&mut self, mode: crate::model::GeometryFinalization) {
        if self.project.geometry_finalization != mode {
            self.project_rev = self.project_rev.wrapping_add(1);
            self.project.geometry_finalization = mode;
            if mode == crate::model::GeometryFinalization::FormUnion {
                self.project.identity_pairs.clear();
            } else {
                self.project.identity_pairs_initialized = true;
            }
            if self.mesh.is_some() {
                self.mesh_stale = true;
            }
            self.invalidate_results();
            self.push_log(
                LogLevel::Info,
                format!("几何完成方式已切换为“{}”：{}。请重新生成网格以生效。", mode.label(), mode.short_desc()),
            );
        }
    }

    fn action_apply_boolean(&mut self) {
        let n = self.project.geometry.len();
        let a = self.boolean_a;
        let b = self.boolean_b;
        if a >= n || b >= n || a == b {
            self.push_log(LogLevel::Warn, "布尔运算: 请选择两个不同的几何对象。".to_owned());
            return;
        }
        let op = self.boolean_op;
        let fa = self.project.geometry[a].clone();
        let fb = self.project.geometry[b].clone();
        let diff_mat = fa.material != fb.material;
        let composite = GeometryFeature {
            name: format!("{} {} {}", fa.name, op.symbol(), fb.name),
            material: fa.material,
            kind: GeometryKind::Boolean {
                op,
                a: Box::new(fa),
                b: Box::new(fb),
            },
            position: ["0".to_owned(), "0".to_owned(), "0".to_owned()],
        };
        if let Err(err) = crate::geometry::validate_feature(&composite, &self.params, self.project.materials.len()) {
            self.push_log(LogLevel::Error, format!("布尔{}失败: {err}", op.label()));
            return;
        }
        if !self.boolean_keep_inputs {
            let hi = a.max(b);
            let lo = a.min(b);
            self.project.geometry.remove(hi);
            self.project.remove_domain(hi);
            self.project.geometry.remove(lo);
            self.project.remove_domain(lo);
            self.selected_boundary = None;
        }
        let idx = self.project.geometry.len();
        let name = composite.name.clone();
        self.project.geometry.push(composite);
        self.project.add_domain_defaults(idx);
        self.selected_domain = Some(idx);
        self.selection = Selection::GeometryFeature(idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        if diff_mat && op == crate::model::BooleanOp::Union {
            self.push_log(
                LogLevel::Warn,
                format!("布尔{}: 两个对象材料不同，已采用对象 A 的材料；如需保留不同材料域请改用“形成联合体”。", op.label()),
            );
        }
        self.push_log(LogLevel::Info, format!("布尔{}: 已生成复合几何体“{name}”。", op.label()));
    }

    fn action_apply_combine(&mut self) {
        let n = self.project.geometry.len();
        let mut indices: Vec<usize> = self
            .combine_selected
            .iter()
            .enumerate()
            .filter_map(|(i, &sel)| (sel && i < n).then_some(i))
            .collect();
        if indices.len() < 2 {
            self.push_log(LogLevel::Warn, "组合: 请至少勾选 2 个几何对象。".to_owned());
            return;
        }
        let first_mat = self.project.geometry[indices[0]].material;
        let diff_mat = indices.iter().any(|&i| self.project.geometry[i].material != first_mat);
        let count = indices.len();
        // Build a balanced binary union tree so nesting depth stays O(log N) for JSON roundtrip.
        let mut level: Vec<GeometryFeature> = indices
            .iter()
            .map(|&i| self.project.geometry[i].clone())
            .collect();
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut iter = level.into_iter();
            while let Some(lhs) = iter.next() {
                if let Some(rhs) = iter.next() {
                    next.push(GeometryFeature {
                        name: format!("{} ∪ {}", lhs.name, rhs.name),
                        material: first_mat,
                        kind: GeometryKind::Boolean {
                            op: crate::model::BooleanOp::Union,
                            a: Box::new(lhs),
                            b: Box::new(rhs),
                        },
                        position: ["0".to_owned(), "0".to_owned(), "0".to_owned()],
                    });
                } else {
                    next.push(lhs);
                }
            }
            level = next;
        }
        let mut acc = level.into_iter().next().unwrap();
        acc.name = format!("组合 ({count} 个对象)");
        if let Err(err) = crate::geometry::validate_feature(&acc, &self.params, self.project.materials.len()) {
            self.push_log(LogLevel::Error, format!("组合失败: {err}"));
            return;
        }
        if !self.combine_keep_inputs {
            indices.sort_unstable();
            for idx in indices.into_iter().rev() {
                self.project.geometry.remove(idx);
                self.project.remove_domain(idx);
            }
            self.selected_boundary = None;
        }
        let new_idx = self.project.geometry.len();
        let name = acc.name.clone();
        self.project.geometry.push(acc);
        self.project.add_domain_defaults(new_idx);
        self.selected_domain = Some(new_idx);
        self.selection = Selection::GeometryFeature(new_idx);
        self.active_ribbon = RibbonTab::Geometry;
        self.recompute_model(true);
        self.fit_view();
        if diff_mat {
            self.push_log(
                LogLevel::Warn,
                "组合: 选中对象材料不一致，已统一采用首个对象的材料；如需保留多材料域请改用“形成联合体”。".to_owned(),
            );
        }
        self.push_log(LogLevel::Info, format!("组合: 已将 {count} 个对象合并为“{name}”。"));
    }

    fn ui_boolean_window(&mut self, ctx: &egui::Context) {
        if !self.show_boolean {
            return;
        }
        let n = self.project.geometry.len();
        if n < 2 {
            self.show_boolean = false;
            return;
        }
        self.boolean_a = self.boolean_a.min(n - 1);
        self.boolean_b = self.boolean_b.min(n - 1);
        if self.boolean_a == self.boolean_b {
            self.boolean_b = (self.boolean_a + 1) % n;
        }
        let names: Vec<String> = self
            .project
            .geometry
            .iter()
            .enumerate()
            .map(|(i, g)| format!("{}（域 {}）", g.name, i + 1))
            .collect();
        let mut open = self.show_boolean;
        let mut apply = false;
        let mut cancel = false;
        let diff_mat = self.project.geometry[self.boolean_a].material != self.project.geometry[self.boolean_b].material;
        egui::Window::new(format!("几何布尔运算 — {}", self.boolean_op.label()))
            .open(&mut open)
            .resizable(false)
            .default_width(360.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("运算类型:");
                    for op in [
                        crate::model::BooleanOp::Union,
                        crate::model::BooleanOp::Difference,
                        crate::model::BooleanOp::Intersection,
                    ] {
                        ui.selectable_value(&mut self.boolean_op, op, format!("{} ({})", op.label(), op.symbol()));
                    }
                });
                ui.add_space(4.0);
                egui::Grid::new("boolean_grid").num_columns(2).spacing(Vec2::new(8.0, 6.0)).show(ui, |ui| {
                    ui.label(if self.boolean_op == crate::model::BooleanOp::Difference { "目标对象 A（被减）:" } else { "对象 A:" });
                    egui::ComboBox::from_id_salt("boolean_a_combo")
                        .selected_text(&names[self.boolean_a])
                        .width(210.0)
                        .show_ui(ui, |ui| {
                            for (i, label) in names.iter().enumerate() {
                                ui.selectable_value(&mut self.boolean_a, i, label);
                            }
                        });
                    ui.end_row();

                    ui.label(if self.boolean_op == crate::model::BooleanOp::Difference { "工具对象 B（减去）:" } else { "对象 B:" });
                    egui::ComboBox::from_id_salt("boolean_b_combo")
                        .selected_text(&names[self.boolean_b])
                        .width(210.0)
                        .show_ui(ui, |ui| {
                            for (i, label) in names.iter().enumerate() {
                                ui.selectable_value(&mut self.boolean_b, i, label);
                            }
                        });
                    ui.end_row();
                });
                ui.add_space(4.0);
                ui.checkbox(&mut self.boolean_keep_inputs, "保留输入对象（不删除原图元）");
                if self.boolean_a == self.boolean_b {
                    ui.colored_label(egui::Color32::from_rgb(200, 90, 40), "对象 A 与对象 B 不能相同。");
                } else if diff_mat && self.boolean_op == crate::model::BooleanOp::Union {
                    ui.colored_label(egui::Color32::from_rgb(190, 120, 30), "提示: 两对象材料不同，合并后将采用对象 A 的材料；如需多材料域请用“形成联合体”。");
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let valid = self.boolean_a != self.boolean_b;
                    if ui.add_enabled(valid, egui::Button::new("执行布尔运算")).clicked() {
                        apply = true;
                    }
                    if ui.button("取消").clicked() {
                        cancel = true;
                    }
                });
            });
        self.show_boolean = open && !apply && !cancel;
        if apply {
            self.action_apply_boolean();
        }
    }

    fn ui_combine_window(&mut self, ctx: &egui::Context) {
        if !self.show_combine {
            return;
        }
        let n = self.project.geometry.len();
        if n < 2 {
            self.show_combine = false;
            return;
        }
        if self.combine_selected.len() != n {
            self.combine_selected = vec![true; n];
        }
        let labels: Vec<String> = self
            .project
            .geometry
            .iter()
            .enumerate()
            .map(|(i, g)| format!("{}（域 {} · {}）", g.name, i + 1, g.kind.kind_label()))
            .collect();
        let mut open = self.show_combine;
        let mut apply = false;
        let mut cancel = false;
        let selected_mats: std::collections::HashSet<usize> = self
            .combine_selected
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (s && i < n).then_some(self.project.geometry[i].material))
            .collect();
        egui::Window::new("组合几何对象")
            .open(&mut open)
            .resizable(false)
            .default_width(340.0)
            .show(ctx, |ui| {
                ui.label("勾选要合并为单一复合体的几何对象（至少 2 个）：");
                ui.add_space(4.0);
                for (i, label) in labels.iter().enumerate() {
                    ui.checkbox(&mut self.combine_selected[i], label);
                }
                ui.add_space(4.0);
                ui.checkbox(&mut self.combine_keep_inputs, "保留输入对象（不删除原图元）");
                if selected_mats.len() > 1 {
                    ui.colored_label(egui::Color32::from_rgb(190, 120, 30), "提示: 选中对象包含不同材料，组合后将采用首个对象的材料。");
                }
                let count = self.combine_selected.iter().filter(|&&b| b).count();
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.add_enabled(count >= 2, egui::Button::new(format!("组合选中的 {count} 个对象"))).clicked() {
                        apply = true;
                    }
                    if ui.button("取消").clicked() {
                        cancel = true;
                    }
                });
            });
        self.show_combine = open && !apply && !cancel;
        if apply {
            self.action_apply_combine();
        }
    }

    fn ui_mirror_window(&mut self, ctx: &egui::Context) {
        if !self.show_mirror {
            return;
        }
        let mut open = self.show_mirror;
        let mut close_clicked = false;
        let mut apply_clicked = false;
        let pal = self.pal;
        let target = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => {
                format!("{}（域 {}）", self.project.geometry[i].name, i + 1)
            }
            _ => "（未选中几何图元，请先在模型树中点击一个图元）".to_owned(),
        };
        egui::Window::new("镜像")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(320.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("镜像").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 建模操作 › 镜像 · 把选中的图元关于经过原点的坐标平面镜像，生成一个新副本").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                ui.label(RichText::new(format!("目标：{target}")).size(12.0).color(pal.text));
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    for (i, label) in ["关于 X = 0 平面", "关于 Y = 0 平面", "关于 Z = 0 平面"].iter().enumerate() {
                        ui.selectable_value(&mut self.mirror_axis, i, *label);
                    }
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("生成镜像").clicked() {
                        apply_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
            });
        if close_clicked {
            open = false;
        }
        if apply_clicked {
            let axis = self.mirror_axis;
            self.action_mirror(axis);
            open = false;
        }
        self.show_mirror = open;
    }

    fn ui_scale_window(&mut self, ctx: &egui::Context) {
        if !self.show_scale {
            return;
        }
        let mut open = self.show_scale;
        let mut close_clicked = false;
        let mut apply_clicked = false;
        let pal = self.pal;
        let target = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => {
                format!("{}（域 {}）", self.project.geometry[i].name, i + 1)
            }
            _ => "（未选中几何图元，请先在模型树中点击一个图元）".to_owned(),
        };
        egui::Window::new("缩放")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(320.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("缩放").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 建模操作 › 缩放 · 把选中的图元按缩放因子（可为参数表达式）关于原点缩放，生成一个新副本").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                ui.label(RichText::new(format!("目标：{target}")).size(12.0).color(pal.text));
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("缩放因子").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.scale_factor)
                            .id_salt("scale_factor")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(90.0)
                            .hint_text("例如 0.5 或 L/2")
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                    let f = self.scale_factor.trim();
                    let val = crate::expr::eval(f, &self.params);
                    let txt = match &val {
                        Ok(v) if *v > 0.0 => format!("= {}", fmt_expr_num(*v)),
                        Ok(_) => "必须为正".to_owned(),
                        Err(_) => "表达式错误".to_owned(),
                    };
                    ui.label(RichText::new(txt).size(11.5).color(if val.map(|v| v > 0.0).unwrap_or(false) { pal.success } else { pal.error }));
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("生成缩放副本").clicked() {
                        apply_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
            });
        if close_clicked {
            open = false;
        }
        if apply_clicked {
            let f = self.scale_factor.clone();
            self.action_scale(&f);
            open = false;
        }
        self.show_scale = open;
    }

    fn build_elmer_options(&self) -> Result<crate::sif::ElmerExportOptions, String> {
        let resolved = self.elmer_mode.resolve(self.project.physics.kind);
        let time = if self.elmer_transient && resolved.supports_transient() {
            let dt = crate::expr::eval(self.elmer_dt.trim(), &self.params)
                .map_err(|e| format!("时间步长 Δt 解析失败: {e}"))?;
            let steps: u32 = self
                .elmer_steps
                .trim()
                .parse()
                .map_err(|_| "瞬态总步数必须为正整数".to_owned())?;
            let out_iv: u32 = self
                .elmer_out_interval
                .trim()
                .parse()
                .map_err(|_| "瞬态输出间隔必须为正整数".to_owned())?;
            crate::sif::ElmerTimeMode::Transient {
                timestep_size: dt,
                timestep_intervals: steps,
                output_interval: out_iv,
                bdf_order: self.elmer_bdf_order,
            }
        } else {
            crate::sif::ElmerTimeMode::SteadyState
        };
        let opts = crate::sif::ElmerExportOptions {
            mode: self.elmer_mode,
            time,
        };
        opts.validate(self.project.physics.kind)?;
        Ok(opts)
    }

    fn ui_export_window(&mut self, ctx: &egui::Context) {
        if !self.show_export {
            return;
        }
        let mut open = self.show_export;
        let mut close_clicked = false;
        let mut export_clicked = false;
        let mut solve_clicked = false;
        let mut cancel_clicked = false;
        let pal = self.pal;
        let has_mesh = self.mesh.is_some();
        let solving = self.solving;
        let elmer_solver = crate::sif::find_elmer_solver();
        let has_elmer = elmer_solver.is_ok();
        egui::Window::new("导出 / 运行 Elmer")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(480.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("Elmer 多物理场求解器").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 外部求解器 · 写出 case.sif、ELMERSOLVER_STARTINFO 与 mesh/ 原生网格，支持传热、静电场、静电流场与焦耳热多物理场耦合（含稳态/瞬态 BDF 与 Mortar BC）").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("工作目录").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.export_dir)
                            .id_salt("export_dir")
                            .font(egui::FontId::monospace(12.5))
                            .desired_width(240.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("物理场模式").size(12.5).color(pal.text_muted));
                    egui::ComboBox::from_id_salt("elmer_physics_mode")
                        .selected_text(self.elmer_mode.label())
                        .width(260.0)
                        .show_ui(ui, |ui| {
                            for m in crate::sif::ElmerPhysicsMode::ALL {
                                ui.selectable_value(&mut self.elmer_mode, m, m.label());
                            }
                        });
                });
                let resolved_mode = self.elmer_mode.resolve(self.project.physics.kind);
                if resolved_mode == crate::sif::ResolvedElmerPhysics::JouleHeating {
                    ui.label(
                        RichText::new("焦耳热耦合：同时导出静电流场边界（接地/固定电势/法向电流密度）与热学边界（温度/热通量/对流），使用材料电导率 σ 与热物性。")
                            .size(11.0)
                            .color(pal.text_muted),
                    );
                }
                if resolved_mode.supports_transient() {
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("时间模式").size(12.5).color(pal.text_muted));
                        ui.selectable_value(&mut self.elmer_transient, false, "稳态 (Steady state)");
                        ui.selectable_value(&mut self.elmer_transient, true, "瞬态 (Transient BDF)");
                    });
                    if self.elmer_transient {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Δt [s]").size(11.5).color(pal.text_muted));
                            ui.add(
                                egui::TextEdit::singleline(&mut self.elmer_dt)
                                    .id_salt("elmer_dt")
                                    .font(egui::FontId::monospace(11.5))
                                    .desired_width(64.0)
                                    .text_color(pal.text)
                                    .background_color(pal.input_bg),
                            );
                            ui.label(RichText::new("步数").size(11.5).color(pal.text_muted));
                            ui.add(
                                egui::TextEdit::singleline(&mut self.elmer_steps)
                                    .id_salt("elmer_steps")
                                    .font(egui::FontId::monospace(11.5))
                                    .desired_width(48.0)
                                    .text_color(pal.text)
                                    .background_color(pal.input_bg),
                            );
                            ui.label(RichText::new("输出间隔").size(11.5).color(pal.text_muted));
                            ui.add(
                                egui::TextEdit::singleline(&mut self.elmer_out_interval)
                                    .id_salt("elmer_out_iv")
                                    .font(egui::FontId::monospace(11.5))
                                    .desired_width(40.0)
                                    .text_color(pal.text)
                                    .background_color(pal.input_bg),
                            );
                            ui.label(RichText::new("BDF").size(11.5).color(pal.text_muted));
                            for order in 1..=5 {
                                ui.selectable_value(&mut self.elmer_bdf_order, order, order.to_string());
                            }
                        });
                    }
                }
                if !has_mesh {
                    ui.add_space(4.0);
                    ui.label(RichText::new("当前没有网格：请先生成网格再导出或求解。").size(11.5).color(pal.error));
                }
                match &elmer_solver {
                    Ok(p) => {
                        ui.add_space(4.0);
                        ui.label(RichText::new(format!("已找到 ElmerSolver: {p}")).size(11.5).color(pal.success));
                    }
                    Err(e) => {
                        ui.add_space(4.0);
                        ui.label(RichText::new(e).size(11.5).color(pal.text_muted));
                    }
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(has_mesh && has_elmer && !solving, egui::Button::new("用 Elmer 求解"))
                        .clicked()
                    {
                        solve_clicked = true;
                    }
                    if solving && ui.button("停止求解").clicked() {
                        cancel_clicked = true;
                    }
                    if ui.add_enabled(has_mesh, egui::Button::new("仅导出")).clicked() {
                        export_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
                if !self.export_log.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new("导出结果").size(12.0).strong().color(pal.text));
                    for line in &self.export_log {
                        ui.label(RichText::new(line).font(egui::FontId::monospace(11.0)).color(pal.text_muted));
                    }
                }
            });
        if close_clicked {
            open = false;
        }
        if cancel_clicked {
            self.action_cancel_solve();
        }
        if solve_clicked {
            open = false;
            self.start_elmer_solve(ctx);
        }
        if export_clicked {
            let dir = self.export_dir.trim().to_owned();
            match &self.mesh {
                Some(mesh) => {
                    let out = std::path::Path::new(&dir);
                    match self.build_elmer_options().and_then(|opts| {
                        crate::sif::write_elmer_case_with_options(
                            &self.project,
                            &self.params,
                            mesh,
                            out,
                            &opts,
                        )
                    }) {
                        Ok(sif) => {
                            let mut lines = vec![format!("已写出 {}", sif.display())];
                            for f in [
                                "ELMERSOLVER_STARTINFO",
                                "mesh/mesh.header",
                                "mesh/mesh.nodes",
                                "mesh/mesh.elements",
                                "mesh/mesh.boundary",
                                "mesh/mesh.names",
                            ] {
                                lines.push(format!("  {f}"));
                            }
                            if let Some(vtu) = crate::sif::find_latest_vtu(out, "case")
                                .or_else(|| crate::sif::find_latest_vtu(&out.join("mesh"), "case"))
                            {
                                lines.push(format!("已存在 VTU 结果: {}", vtu.display()));
                            }
                            self.push_log(LogLevel::Success, format!("已导出 Elmer 案例到 {dir}"));
                            self.export_log = lines;
                        }
                        Err(e) => {
                            self.push_log(LogLevel::Error, format!("Elmer 导出失败: {e}"));
                            self.export_log = vec![format!("导出失败: {e}")];
                        }
                    }
                }
                None => {
                    self.export_log = vec!["当前没有网格，无法导出。".to_owned()];
                }
            }
        }
        self.show_export = open;
    }

    fn ui_box_selection_window(&mut self, ctx: &egui::Context) {
        if !self.show_box_selection {
            return;
        }
        let mut open = self.show_box_selection;
        let mut close_clicked = false;
        let mut add_clicked = false;
        let pal = self.pal;
        let mono = egui::FontId::monospace(12.5);
        egui::Window::new("框选择")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(420.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("框选择").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 框选择 · 用空间包围盒选择边界；几何重建（分割 / 阵列 / 镜像 / 缩放）后按位置重新解析边界号").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("名称").size(12.5).color(pal.text_muted));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.sel_name)
                            .id_salt("sel_name")
                            .font(mono.clone())
                            .desired_width(90.0)
                            .text_color(pal.text)
                            .background_color(pal.input_bg),
                    );
                });
                ui.add_space(4.0);
                for (row, label) in ["最小 corner", "最大 corner"].iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(*label).size(12.0).color(pal.text_muted));
                        let vals = if row == 0 { &mut self.sel_min } else { &mut self.sel_max };
                        for (axis, name) in ["X", "Y", "Z"].iter().enumerate() {
                            ui.label(RichText::new(*name).size(11.5).color(pal.text_faint));
                            ui.add(
                                egui::TextEdit::singleline(&mut vals[axis])
                                    .id_salt(format!("sel_{row}_{axis}"))
                                    .font(mono.clone())
                                    .desired_width(70.0)
                                    .text_color(pal.text)
                                    .background_color(pal.input_bg),
                            );
                        }
                    });
                }
                ui.add_space(4.0);
                let ok = (0..3).all(|i| {
                    crate::expr::eval(&self.sel_min[i], &self.params).is_ok()
                        && crate::expr::eval(&self.sel_max[i], &self.params).is_ok()
                });
                ui.label(
                    RichText::new(if ok { "边界表达式可用" } else { "边界表达式无法求值" })
                        .size(11.5)
                        .color(if ok { pal.success } else { pal.error }),
                );
                if let Some(scene) = &self.preview {
                    let probe = BoxSelectionDef {
                        name: self.sel_name.trim().to_owned(),
                        min: self.sel_min.clone(),
                        max: self.sel_max.clone(),
                        kind: HeatBcKind::Temperature,
                        value: "0".into(),
                        h: "0".into(),
                        t_inf: "0".into(),
                    };
                    match probe.resolve_boundary(scene, &self.params) {
                        Some(id) => ui.label(RichText::new(format!("将解析到边界 #{id}")).size(11.5).color(pal.text_muted)),
                        None => ui.label(RichText::new("该范围内没有边界").size(11.5).color(pal.text_muted)),
                    };
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("添加选择集").clicked() {
                        add_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
                if !self.project.box_selections.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new("已有选择集").size(12.0).strong().color(pal.text));
                    let mut remove: Option<usize> = None;
                    egui::Grid::new("box_sel_grid").num_columns(4).spacing([10.0, 4.0]).show(ui, |ui| {
                        for (i, s) in self.project.box_selections.iter().enumerate() {
                            ui.label(RichText::new(&s.name).size(12.0).font(mono.clone()).color(pal.text));
                            let bound = self
                                .project
                                .physics
                                .heat
                                .boundaries
                                .iter()
                                .find(|b| b.selection.as_deref() == Some(s.name.as_str()))
                                .map(|b| b.boundary);
                            ui.label(RichText::new(format!("边界 #{}", bound.unwrap_or(0))).size(12.0).color(pal.text_muted));
                            ui.label(RichText::new(if s.value.trim() == "0" { "温度" } else { "自定义" }).size(11.5).color(pal.text_faint));
                            if ui.button("删除").clicked() {
                                remove = Some(i);
                            }
                            ui.end_row();
                        }
                    });
                    if let Some(i) = remove {
                        self.project.box_selections.remove(i);
                    }
                }
            });
        if close_clicked {
            open = false;
        }
        if add_clicked {
            let name = self.sel_name.trim();
            if name.is_empty() {
                self.push_log(LogLevel::Warn, "框选择: 名称不能为空。".to_owned());
            } else if self.project.box_selections.iter().any(|s| s.name == name) {
                self.push_log(LogLevel::Warn, format!("框选择: 已存在同名选择集 {name}。"));
            } else if !(0..3).all(|i| {
                crate::expr::eval(&self.sel_min[i], &self.params).is_ok()
                    && crate::expr::eval(&self.sel_max[i], &self.params).is_ok()
            }) {
                self.push_log(LogLevel::Warn, "框选择: 角点表达式无法求值。".to_owned());
            } else {
                let sel = BoxSelectionDef {
                    name: name.to_owned(),
                    min: self.sel_min.clone(),
                    max: self.sel_max.clone(),
                    kind: HeatBcKind::Temperature,
                    value: "T_base".into(),
                    h: "h_conv".into(),
                    t_inf: "T_amb".into(),
                };
                let id = self.project.next_bc_id();
                let bc = sel.to_heat_bc(id);
                self.project.physics.heat.boundaries.push(bc);
                self.project.box_selections.push(sel);
                self.push_log(
                    LogLevel::Success,
                    format!("框选择: 已添加 {name}（边界条件 #{id}），几何重建时会自动重新解析边界号"),
                );
            }
        }
        self.show_box_selection = open;
    }

    fn ui_split_window(&mut self, ctx: &egui::Context) {
        if !self.show_split {
            return;
        }
        let mut open = self.show_split;
        let mut close_clicked = false;
        let mut apply_clicked = false;
        let pal = self.pal;
        let target = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => {
                let g = &self.project.geometry[i];
                match &g.kind {
                    GeometryKind::Box { .. } => format!("{}（域 {}）", g.name, i + 1),
                    _ => format!("{}（不是长方体，无法分割）", g.name),
                }
            }
            _ => "（未选中几何图元，请先在模型树中点击一个长方体）".to_owned(),
        };
        let mono = egui::FontId::monospace(12.5);
        egui::Window::new("分割")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(330.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("分割").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 建模操作 › 分割 · 把选中的长方体沿 X / Y / Z 等分成多个子块，原图元被替换，每个子块成为独立域").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                ui.label(RichText::new(format!("目标：{target}")).size(12.0).color(pal.text));
                ui.add_space(4.0);
                egui::Grid::new("split_grid").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                    for (label, n) in [
                        ("X 方向分段", &mut self.split_nx),
                        ("Y 方向分段", &mut self.split_ny),
                        ("Z 方向分段", &mut self.split_nz),
                    ] {
                        ui.label(RichText::new(label).size(12.5).color(pal.text_muted));
                        ui.add(egui::DragValue::new(n).range(1..=9).speed(0.1).prefix("").suffix(" 段"));
                        ui.end_row();
                    }
                });
                let total = self.split_nx.max(1) * self.split_ny.max(1) * self.split_nz.max(1);
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!("将分成 {total} 个子块（{}）", if total > 27 { "超过上限 27" } else { "替换原图元" }))
                        .size(11.5)
                        .color(if total > 27 { pal.error } else { pal.text_muted }),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("执行分割").clicked() {
                        apply_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
                let _ = mono;
            });
        if close_clicked {
            open = false;
        }
        if apply_clicked {
            let (nx, ny, nz) = (self.split_nx, self.split_ny, self.split_nz);
            self.action_split(nx, ny, nz);
            open = false;
        }
        self.show_split = open;
    }

    fn ui_array_window(&mut self, ctx: &egui::Context) {
        if !self.show_array {
            return;
        }
        let mut open = self.show_array;
        let mut close_clicked = false;
        let mut apply_clicked = false;
        let pal = self.pal;
        let src = match self.selection {
            Selection::GeometryFeature(i) if i < self.project.geometry.len() => i,
            _ => 0,
        };
        let src_name = self
            .project
            .geometry
            .get(src)
            .map(|g| g.name.clone())
            .unwrap_or_else(|| "（无几何）".into());
        let mono = egui::FontId::monospace(12.5);
        egui::Window::new("阵列")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(360.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("阵列").size(15.0).strong().color(pal.text));
                ui.label(RichText::new(format!("定义 › 建模操作 › 阵列 · 沿 X / Y / Z 复制“{src_name}”，每个副本成为一个独立域")).size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                egui::Grid::new("array_grid").num_columns(4).spacing([10.0, 6.0]).show(ui, |ui| {
                    ui.label(RichText::new("方向").size(12.0).color(pal.text_muted));
                    ui.label(RichText::new("数量").size(12.0).color(pal.text_muted));
                    ui.label(RichText::new("间距 [m]").size(12.0).color(pal.text_muted));
                    ui.label(RichText::new("").size(12.0));
                    ui.end_row();
                    for (label, n, d) in [
                        ("X", &mut self.array_nx, &mut self.array_dx),
                        ("Y", &mut self.array_ny, &mut self.array_dy),
                        ("Z", &mut self.array_nz, &mut self.array_dz),
                    ] {
                        ui.label(RichText::new(label).size(12.5).font(mono.clone()).color(pal.text));
                        ui.add(egui::DragValue::new(n).range(1..=13).speed(0.1));
                        ui.add(
                            egui::TextEdit::singleline(d)
                                .id_salt(format!("arr_d{label}"))
                                .font(mono.clone())
                                .desired_width(90.0)
                                .text_color(pal.text)
                                .background_color(pal.input_bg),
                        );
                        ui.label(RichText::new("").size(12.0));
                        ui.end_row();
                    }
                });
                let total = self.array_nx.max(1) * self.array_ny.max(1) * self.array_nz.max(1);
                ui.add_space(4.0);
                let csys_label = self
                    .project
                    .coord_systems
                    .first()
                    .map(|c| format!("沿坐标系 {} 旋转 X/Y 间距（绕 Z 旋转 {}°）", c.name, c.rot_z_deg))
                    .unwrap_or_else(|| "沿坐标系旋转（尚无坐标系）".to_owned());
                ui.add_enabled(
                    !self.project.coord_systems.is_empty(),
                    egui::Checkbox::new(&mut self.array_use_csys, csys_label),
                );
                ui.label(
                    RichText::new(format!(
                        "将新增 {} 个副本（总计 {} 个域）",
                        total.saturating_sub(1),
                        self.project.geometry.len() + total.saturating_sub(1)
                    ))
                    .size(11.5)
                    .color(if total > 13 { pal.error } else { pal.text_muted }),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("生成阵列").clicked() {
                        apply_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
            });
        if close_clicked {
            open = false;
        }
        if apply_clicked {
            let (nx, ny, nz) = (self.array_nx, self.array_ny, self.array_nz);
            let (dx, dy, dz) = (self.array_dx.clone(), self.array_dy.clone(), self.array_dz.clone());
            let rot = if self.array_use_csys {
                self.project
                    .coord_systems
                    .first()
                    .and_then(|c| crate::expr::eval(&c.rot_z_deg, &self.params).ok())
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            self.action_array(nx, ny, nz, &dx, &dy, &dz, rot);
            open = false;
        }
        self.show_array = open;
    }

    fn ui_query_window(&mut self, ctx: &egui::Context) {
        if !self.show_query {
            return;
        }
        let mut open = self.show_query;
        let mut close_clicked = false;
        let mut recompute_clicked = false;
        let pal = self.pal;
        let mono = egui::FontId::monospace(12.0);
        egui::Window::new("查询")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(460.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("域查询").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 建模操作 › 查询 · 每个几何域的材料、包围盒、表面积与体积").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                if self.query_domains.is_empty() {
                    ui.label(RichText::new("当前没有几何域。").size(12.5).color(pal.text_muted));
                } else {
                    egui::ScrollArea::vertical().max_height(320.0).id_salt("query_scroll").show(ui, |ui| {
                        egui::Grid::new("query_grid").num_columns(5).spacing([12.0, 5.0]).striped(true).show(ui, |ui| {
                            for h in ["域", "名称 / 材料", "包围盒尺寸 [m]", "表面积 [m²]", "体积 [m³]"] {
                                ui.label(RichText::new(h).size(11.5).color(pal.text_muted));
                            }
                            ui.end_row();
                            for r in &self.query_domains {
                                let feat = self.features.iter().find(|f| f.index == r.domain as usize);
                                let name = feat.map(|f| f.name.clone()).unwrap_or_else(|| "—".into());
                                let mat = feat
                                    .and_then(|f| self.project.materials.get(f.material))
                                    .map(|m| m.name.clone())
                                    .unwrap_or_else(|| "—".into());
                                let size = r.bbox.extents();
                                ui.label(RichText::new(format!("{}", r.domain)).size(12.0).font(mono.clone()).color(pal.text));
                                ui.label(RichText::new(format!("{name} · {mat}")).size(12.0).color(pal.text));
                                ui.label(RichText::new(format!("{:.4} × {:.4} × {:.4}", size.x, size.y, size.z)).size(12.0).font(mono.clone()).color(pal.text));
                                ui.label(RichText::new(format!("{:.4e}", r.area)).size(12.0).font(mono.clone()).color(pal.text));
                                ui.label(RichText::new(format!("{:.4e}", r.volume)).size(12.0).font(mono.clone()).color(pal.text));
                                ui.end_row();
                            }
                        });
                    });
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("重新查询").clicked() {
                        recompute_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
            });
        if close_clicked {
            open = false;
        }
        if recompute_clicked {
            self.action_query();
            open = true;
        }
        self.show_query = open;
    }

    fn ui_measure_window(&mut self, ctx: &egui::Context) {
        if !self.show_measure {
            return;
        }
        let mut open = self.show_measure;
        let mut close_clicked = false;
        let mut recompute_clicked = false;
        let pal = self.pal;
        egui::Window::new("测量")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(360.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("几何测量").size(15.0).strong().color(pal.text));
                ui.label(RichText::new("定义 › 建模操作 › 测量 · 基于当前网格化几何的包围盒、表面积与体积").size(11.5).color(pal.text_muted));
                ui.add_space(6.0);
                match &self.measure {
                    Some(m) => {
                        let rows: [(&str, String); 9] = [
                            ("域数量", format!("{}", m.domains)),
                            ("边界数量", format!("{}", m.boundaries)),
                            ("X 范围", format!("{:.6} … {:.6} m", m.min.x, m.max.x)),
                            ("Y 范围", format!("{:.6} … {:.6} m", m.min.y, m.max.y)),
                            ("Z 范围", format!("{:.6} … {:.6} m", m.min.z, m.max.z)),
                            ("包围盒尺寸", format!("{:.6} × {:.6} × {:.6} m", m.size.x, m.size.y, m.size.z)),
                            ("对角线", format!("{:.6} m", m.size.length())),
                            ("表面积", format!("{:.6e} m²", m.surface_area)),
                            ("体积", format!("{:.6e} m³", m.volume)),
                        ];
                        egui::Grid::new("measure_grid").num_columns(2).spacing([16.0, 5.0]).show(ui, |ui| {
                            for (k, v) in rows {
                                ui.label(RichText::new(k).size(12.0).color(pal.text_muted));
                                ui.label(RichText::new(v).size(12.5).font(egui::FontId::monospace(12.5)).color(pal.text));
                                ui.end_row();
                            }
                        });
                    }
                    None => {
                        ui.label(RichText::new("当前没有可测量的几何。").size(12.5).color(pal.text_muted));
                    }
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("重新测量").clicked() {
                        recompute_clicked = true;
                    }
                    if ui.button("关闭").clicked() {
                        close_clicked = true;
                    }
                });
            });
        if close_clicked {
            open = false;
        }
        if recompute_clicked {
            self.action_measure();
            open = true;
        }
        self.show_measure = open;
    }

    fn ui_help_window(&mut self, ctx: &egui::Context) {
        if !self.show_help {
            return;
        }
        let mut open = self.show_help;
        let mut close_clicked = false;
        let pal = self.pal;
        egui::Window::new("使用说明")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(580.0)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .frame(
                egui::Frame::new()
                    .fill(pal.panel_bg)
                    .stroke(egui::Stroke::new(1.0, pal.stroke_strong))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(16)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("多物理场仿真工作台 · 快速上手").size(17.0).strong().color(pal.text));
                ui.add_space(4.0);
                let sections: [(&str, &str); 6] = [
                    ("1. 推荐工作流", "加载演示案例（或新建工程）→ 在“模型开发器”中检查参数与几何 → 点击“生成网格” → 点击“计算”。求解在后台线程中运行，日志和残差曲线实时刷新；完成后视口自动切换到 3D 温度（或电势）云图并显示 Colorbar。"),
                    ("2. 3D 视口操作", "左键拖动旋转，中键或右键拖动平移，滚轮缩放；单击面片可拾取边界并高亮，同时联动“物理场 → 边界条件”列表；双击视口或按 F / Home 归位。右上角按钮可快速归位、切换线框，并用 XY / XZ / YZ 一键切换俯视、前视与侧视。双击 Ribbon 选项卡、按 Ctrl+F1 或点击右侧“收起功能区”可折叠顶部命令区。"),
                    ("3. 模型开发器", "全局定义 → 参数：名称 / 表达式 / 计算值 / 描述，修改后几何、材料、源项、边界条件实时联动。组件 1 包含几何、材料、物理场（固体传热稳态 / 静电场）与网格。研究 1 支持稳态与单参数扫描；结果包含表面云图、剖切面云图、点探针与 1D 剖线图。"),
                    ("4. 结果与导出", "结果设置可切换 Viridis / Rainbow / Jet 色带、启用可拖动剖切平面（自动朝向相机裁剪，底部滑块可直接拖动），并配置探针与剖线。可导出节点场 CSV、legacy VTK（ParaView 可打开）与剖线 CSV。JSON 工程可保存并重新加载。"),
                    ("5. 表达式语法", "支持 + − × ÷ ^、括号、sin/cos/tan/exp/ln/sqrt/min/max/clamp 等函数与常数 pi、e；参数可互相引用并自动检测循环引用。物理场源项与边界条件还可使用空间变量 x、y、z。"),
                    ("6. 外部求解器协议", "在“研究 → 外部求解器”中配置命令（{job} 替换为 job.json 路径）。程序导出包含网格、材料、物理场与参数的 job.json；外部 CLI 在 stdout 输出 PROGRESS <iter> <residual>、LOG <消息>、RESULT <结果文件>；结果 JSON 至少包含 values[]（可附 field/unit/mesh）。详见 external/PROTOCOL.md 与示例脚本 external/example_solver.py。"),
                ];
                for (title, body) in sections {
                    ui.add_space(6.0);
                    ui.label(RichText::new(title).size(13.5).strong().color(pal.accent));
                    ui.label(RichText::new(body).size(12.5).color(pal.text));
                }
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui.button("知道了").clicked() {
                        close_clicked = true;
                    }
                    ui.label(RichText::new("提示：演示案例的“生成网格 → 计算”端到端流程无需安装任何外部软件。").size(11.5).color(pal.text_muted));
                });
            });
        if close_clicked {
            open = false;
        }
        self.show_help = open;
    }
}

