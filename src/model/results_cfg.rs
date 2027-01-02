//! Post-processing, dataset, plot-group, and derived-value configuration types.

use super::*;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum DisplayMode {
    Geometry,
    SurfaceContour,
    SliceContour,
}

impl DisplayMode {
    pub fn label(self) -> &'static str {
        match self {
            DisplayMode::Geometry => "几何/网格",
            DisplayMode::SurfaceContour => "3D 表面云图",
            DisplayMode::SliceContour => "剖切面云图",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum ColormapKind {
    Viridis,
    Rainbow,
    Jet,
}

impl ColormapKind {
    pub const ALL: [ColormapKind; 3] = [
        ColormapKind::Viridis,
        ColormapKind::Rainbow,
        ColormapKind::Jet,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ColormapKind::Viridis => "Viridis",
            ColormapKind::Rainbow => "Rainbow",
            ColormapKind::Jet => "Jet",
        }
    }

    pub fn gpu_id(self) -> f32 {
        match self {
            ColormapKind::Viridis => 0.0,
            ColormapKind::Rainbow => 1.0,
            ColormapKind::Jet => 2.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum ClipAxis {
    X,
    Y,
    Z,
}

impl ClipAxis {
    pub fn label(self) -> &'static str {
        match self {
            ClipAxis::X => "X",
            ClipAxis::Y => "Y",
            ClipAxis::Z => "Z",
        }
    }

    pub fn index(self) -> usize {
        match self {
            ClipAxis::X => 0,
            ClipAxis::Y => 1,
            ClipAxis::Z => 2,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ProbeDef {
    pub name: String,
    pub x: String,
    pub y: String,
    pub z: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CutLineDef {
    pub start: [String; 3],
    pub end: [String; 3],
    pub samples: u32,
}

impl Default for CutLineDef {
    fn default() -> Self {
        Self {
            start: ["-0.05".into(), "0".into(), "0".into()],
            end: ["0.05".into(), "0".into(), "0".into()],
            samples: 40,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum CutPlaneMode {
    #[default]
    Orthogonal,
    Arbitrary,
}

impl CutPlaneMode {
    pub fn label(self) -> &'static str {
        match self {
            CutPlaneMode::Orthogonal => "正交轴",
            CutPlaneMode::Arbitrary => "任意法向",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ArbitraryPlaneDef {
    /// Plane anchor point `(px, py, pz)` (parameter expressions allowed).
    pub point: [String; 3],
    /// Plane normal vector `(nx, ny, nz)` (normalized automatically; zero vector rejected).
    pub normal: [String; 3],
}

impl Default for ArbitraryPlaneDef {
    fn default() -> Self {
        Self {
            point: ["0".into(), "0".into(), "0".into()],
            normal: ["1".into(), "0".into(), "0".into()],
        }
    }
}

/// Decoupled post-processing dataset definition (COMSOL 结果 › 数据集).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum DatasetKind {
    Solution { case_index: usize },
    CutPlane {
        source: String,
        axis: ClipAxis,
        offset: f32,
        #[serde(default)]
        mode: CutPlaneMode,
        #[serde(default)]
        arbitrary: ArbitraryPlaneDef,
    },
    CutLine3D { source: String, cut_line: CutLineDef },
    CutPoint3D { source: String, probes: Vec<ProbeDef> },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DatasetDef {
    pub id: String,
    pub name: String,
    pub kind: DatasetKind,
}

impl DatasetDef {
    pub fn kind_badge(&self) -> &'static str {
        match self.kind {
            DatasetKind::Solution { .. } => "解",
            DatasetKind::CutPlane { .. } => "截平面",
            DatasetKind::CutLine3D { .. } => "截线",
            DatasetKind::CutPoint3D { .. } => "截点",
        }
    }

    pub fn source_id(&self) -> Option<&str> {
        match &self.kind {
            DatasetKind::Solution { .. } => None,
            DatasetKind::CutPlane { source, .. }
            | DatasetKind::CutLine3D { source, .. }
            | DatasetKind::CutPoint3D { source, .. } => Some(source.as_str()),
        }
    }
}

/// Decoupled plot group bound to a dataset by id (COMSOL 结果 › 绘图组).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum PlotGroupKind {
    Surface3D { colormap: ColormapKind, colorbar: bool },
    Slice3D { colormap: ColormapKind, colorbar: bool },
    LineGraph1D,
    PointEval,
}

impl PlotGroupKind {
    pub fn accepts_dataset(&self, ds: &DatasetKind) -> bool {
        matches!(
            (self, ds),
            (PlotGroupKind::Surface3D { .. }, DatasetKind::Solution { .. })
                | (PlotGroupKind::Slice3D { .. }, DatasetKind::CutPlane { .. })
                | (PlotGroupKind::LineGraph1D, DatasetKind::CutLine3D { .. })
                | (PlotGroupKind::PointEval, DatasetKind::CutPoint3D { .. })
        )
    }

    pub fn is_3d(&self) -> bool {
        matches!(self, PlotGroupKind::Surface3D { .. } | PlotGroupKind::Slice3D { .. })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PlotGroupDef {
    pub id: String,
    pub name: String,
    pub dataset_id: String,
    pub kind: PlotGroupKind,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum DerivedValueKind {
    VolumeAverage,
    VolumeIntegral,
    VolumeMax,
    VolumeMin,
    SurfaceAverage,
    SurfaceIntegral,
    SurfaceMax,
    SurfaceMin,
    SurfaceFluxIntegral,
    PointProbe,
}

impl DerivedValueKind {
    pub const ALL: [DerivedValueKind; 10] = [
        DerivedValueKind::VolumeAverage,
        DerivedValueKind::VolumeIntegral,
        DerivedValueKind::VolumeMax,
        DerivedValueKind::VolumeMin,
        DerivedValueKind::SurfaceAverage,
        DerivedValueKind::SurfaceIntegral,
        DerivedValueKind::SurfaceMax,
        DerivedValueKind::SurfaceMin,
        DerivedValueKind::SurfaceFluxIntegral,
        DerivedValueKind::PointProbe,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::VolumeAverage => "域体积平均",
            Self::VolumeIntegral => "域体积分",
            Self::VolumeMax => "域最大值",
            Self::VolumeMin => "域最小值",
            Self::SurfaceAverage => "边界面平均",
            Self::SurfaceIntegral => "边界面积分",
            Self::SurfaceMax => "边界面最大值",
            Self::SurfaceMin => "边界面最小值",
            Self::SurfaceFluxIntegral => "边界法向通量积分",
            Self::PointProbe => "点探针",
        }
    }

    pub fn is_volume(self) -> bool {
        matches!(
            self,
            Self::VolumeAverage | Self::VolumeIntegral | Self::VolumeMax | Self::VolumeMin
        )
    }

    pub fn is_surface(self) -> bool {
        matches!(
            self,
            Self::SurfaceAverage
                | Self::SurfaceIntegral
                | Self::SurfaceMax
                | Self::SurfaceMin
                | Self::SurfaceFluxIntegral
        )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DerivedValueDef {
    pub id: String,
    pub name: String,
    pub kind: DerivedValueKind,
    /// `None` = all domains; `Some(d)` = 0-based domain index.
    #[serde(default)]
    pub domain: Option<usize>,
    /// `None` = all exterior boundaries; `Some(bid)` = 1-based boundary ID.
    #[serde(default)]
    pub boundary: Option<u32>,
    /// World-space coordinates `(x, y, z)` for [`DerivedValueKind::PointProbe`].
    #[serde(default = "default_point_expr")]
    pub point: [String; 3],
    /// Optional custom post-processing expression (when `Some` and non-empty, overrides primary field).
    #[serde(default)]
    pub expression: Option<String>,
    /// Optional display unit label when `expression` is set.
    #[serde(default)]
    pub custom_unit: String,
    /// Enable conditional filter expression for this derived value.
    #[serde(default)]
    pub filter_enabled: bool,
    /// Conditional filter expression (nonzero = include cell/face/point).
    #[serde(default)]
    pub filter_expr: String,
}

pub(super) fn default_point_expr() -> [String; 3] {
    ["0".to_owned(), "0".to_owned(), "0".to_owned()]
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum PlotQuantity {
    #[default]
    Primary,
    Temperature,
    ElectricPotential,
    GradientMagnitude,
    FluxMagnitude,
    VonMisesStress,
    PlasticStrain,
    TopologyDensity,
    DisplacementX,
    DisplacementY,
    DisplacementZ,
    VelocityMag,
    Pressure,
    CustomExpression,
}

impl PlotQuantity {
    pub fn label(self, physics: PhysicsKind) -> &'static str {
        match (self, physics) {
            (PlotQuantity::Primary, PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating | PhysicsKind::ConjugateHeatTransfer) => "温度 T [K]",
            (PlotQuantity::Primary, PhysicsKind::Electrostatics | PhysicsKind::ElectricCurrents) => "电势 V [V]",
            (PlotQuantity::Primary, PhysicsKind::LaminarFlow) => "速度模长 |u| [m/s]",
            (PlotQuantity::Primary, p) if p.is_structural() => "位移模长 |u| [m]",
            (PlotQuantity::Temperature, _) => "温度 T [K]",
            (PlotQuantity::ElectricPotential, _) => "电势 V [V]",
            (PlotQuantity::VelocityMag, _) => "速度模长 |u| [m/s]",
            (PlotQuantity::Pressure, _) => "压力 p [Pa]",
            (PlotQuantity::GradientMagnitude, PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating | PhysicsKind::ConjugateHeatTransfer) => "温度梯度模长 |∇T| [K/m]",
            (PlotQuantity::GradientMagnitude, PhysicsKind::Electrostatics | PhysicsKind::ElectricCurrents) => "电场强度模长 |E| [V/m]",
            (PlotQuantity::GradientMagnitude, p) if p.is_structural() => "位移梯度模长 |∇|u|| [-]",
            (PlotQuantity::FluxMagnitude, PhysicsKind::HeatTransfer | PhysicsKind::JouleHeating | PhysicsKind::ConjugateHeatTransfer) => "热通量模长 |q| [W/m²]",
            (PlotQuantity::FluxMagnitude, PhysicsKind::Electrostatics) => "电位移模长 |D| [C/m²]",
            (PlotQuantity::FluxMagnitude, PhysicsKind::ElectricCurrents) => "电流密度模长 |J| [A/m²]",
            (PlotQuantity::FluxMagnitude, p) if p.is_structural() => "位移模长 |u| [m]",
            (PlotQuantity::VonMisesStress, _) => "von Mises 应力 σ_vM [Pa]",
            (PlotQuantity::PlasticStrain, _) => "等效塑性应变 ε_p [-]",
            (PlotQuantity::TopologyDensity, _) => "拓扑密度 ρ [-]",
            (PlotQuantity::DisplacementX, _) => "X 向位移 u_x [m]",
            (PlotQuantity::DisplacementY, _) => "Y 向位移 u_y [m]",
            (PlotQuantity::DisplacementZ, _) => "Z 向位移 u_z [m]",
            (PlotQuantity::CustomExpression, _) => "自定义表达式",
            _ => "物理场",
        }
    }

    pub fn available_for(physics: PhysicsKind) -> &'static [PlotQuantity] {
        match physics {
            PhysicsKind::JouleHeating => &[
                PlotQuantity::Primary,
                PlotQuantity::ElectricPotential,
                PlotQuantity::GradientMagnitude,
                PlotQuantity::FluxMagnitude,
                PlotQuantity::CustomExpression,
            ],
            PhysicsKind::SolidMechanics => &[
                PlotQuantity::Primary,
                PlotQuantity::VonMisesStress,
                PlotQuantity::PlasticStrain,
                PlotQuantity::TopologyDensity,
                PlotQuantity::DisplacementX,
                PlotQuantity::DisplacementY,
                PlotQuantity::DisplacementZ,
                PlotQuantity::CustomExpression,
            ],
            PhysicsKind::ThermalStress => &[
                PlotQuantity::Primary,
                PlotQuantity::VonMisesStress,
                PlotQuantity::PlasticStrain,
                PlotQuantity::TopologyDensity,
                PlotQuantity::Temperature,
                PlotQuantity::DisplacementX,
                PlotQuantity::DisplacementY,
                PlotQuantity::DisplacementZ,
                PlotQuantity::CustomExpression,
            ],
            PhysicsKind::ElectroThermalStress => &[
                PlotQuantity::Primary,
                PlotQuantity::VonMisesStress,
                PlotQuantity::PlasticStrain,
                PlotQuantity::TopologyDensity,
                PlotQuantity::Temperature,
                PlotQuantity::ElectricPotential,
                PlotQuantity::DisplacementX,
                PlotQuantity::DisplacementY,
                PlotQuantity::DisplacementZ,
                PlotQuantity::CustomExpression,
            ],
            PhysicsKind::LaminarFlow => &[
                PlotQuantity::Primary,
                PlotQuantity::Pressure,
                PlotQuantity::CustomExpression,
            ],
            PhysicsKind::ConjugateHeatTransfer => &[
                PlotQuantity::Primary,
                PlotQuantity::VelocityMag,
                PlotQuantity::Pressure,
                PlotQuantity::GradientMagnitude,
                PlotQuantity::FluxMagnitude,
                PlotQuantity::CustomExpression,
            ],
            _ => &[
                PlotQuantity::Primary,
                PlotQuantity::GradientMagnitude,
                PlotQuantity::FluxMagnitude,
                PlotQuantity::CustomExpression,
            ],
        }
    }
}

pub(super) fn default_arrow_scale() -> f32 {
    1.0
}

pub(super) fn default_arrow_max_count() -> usize {
    900
}

pub(super) fn default_iso_levels() -> usize {
    6
}

pub(super) fn default_streamline_count() -> usize {
    24
}

pub(super) fn default_streamline_steps() -> usize {
    120
}

pub(super) fn default_axisym_revolve_angle() -> f32 {
    270.0
}

pub(super) fn default_axisym_revolve_segments() -> usize {
    48
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ResultsConfig {
    pub mode: DisplayMode,
    pub colormap: ColormapKind,
    pub colorbar: bool,
    pub clip_enabled: bool,
    pub clip_axis: ClipAxis,
    /// Fraction in [-1, 1] of the bounding-box half extent along `clip_axis`.
    pub clip_offset: f32,
    pub clip_show_slice: bool,
    pub probes: Vec<ProbeDef>,
    pub cut_line: CutLineDef,
    #[serde(default)]
    pub active_case: usize,
    #[serde(default)]
    pub datasets: Vec<DatasetDef>,
    #[serde(default)]
    pub plot_groups: Vec<PlotGroupDef>,
    #[serde(default)]
    pub active_plot_group: Option<String>,
    #[serde(default)]
    pub next_ds_seq: usize,
    #[serde(default)]
    pub next_pg_seq: usize,
    #[serde(default)]
    pub derived_values: Vec<DerivedValueDef>,
    #[serde(default)]
    pub next_dv_seq: usize,
    #[serde(default)]
    pub plot_quantity: PlotQuantity,
    #[serde(default)]
    pub vector_overlay: bool,
    #[serde(default = "default_arrow_scale")]
    pub arrow_scale: f32,
    #[serde(default = "default_arrow_max_count")]
    pub arrow_max_count: usize,
    /// Enable 3D deformed mesh display for SolidMechanics results.
    #[serde(default = "default_true")]
    pub deform_enabled: bool,
    /// Deformation scale factor (<= 0.0 means automatic scaling to ~12% of bbox diagonal).
    #[serde(default)]
    pub deform_scale: f32,
    /// Show undeformed wireframe outline alongside deformed mesh.
    #[serde(default = "default_true")]
    pub deform_show_undeformed: bool,
    /// Enable 3D isosurface rendering (Marching Tetrahedra).
    #[serde(default)]
    pub isosurface_enabled: bool,
    /// Number of auto-spaced isosurface levels.
    #[serde(default = "default_iso_levels")]
    pub isosurface_levels: usize,
    /// Enable 3D RK4 streamline overlay.
    #[serde(default)]
    pub streamline_enabled: bool,
    /// Maximum number of 3D streamlines seeded in the volume.
    #[serde(default = "default_streamline_count")]
    pub streamline_count: usize,
    /// Maximum RK4 integration steps per direction.
    #[serde(default = "default_streamline_steps")]
    pub streamline_max_steps: usize,
    /// Enable 3D revolved post-processing view for 2D Axisymmetric (r-z) results.
    #[serde(default)]
    pub axisym_revolve_3d: bool,
    /// Revolution sweep angle in degrees (15..=360, default 270° cutaway).
    #[serde(default = "default_axisym_revolve_angle")]
    pub axisym_revolve_angle_deg: f32,
    /// Circumferential segments for 2D Axisymmetric 3D revolution view (8..=128).
    #[serde(default = "default_axisym_revolve_segments")]
    pub axisym_revolve_segments: usize,
    /// Cut-plane definition mode (orthogonal axis+offset or arbitrary point+normal).
    #[serde(default)]
    pub clip_mode: CutPlaneMode,
    /// Arbitrary cut-plane anchor point and normal vector (used when `clip_mode == Arbitrary`).
    #[serde(default)]
    pub clip_arbitrary: ArbitraryPlaneDef,
    /// Custom post-processing expression (used when `plot_quantity == PlotQuantity::CustomExpression`).
    #[serde(default)]
    pub custom_expr: String,
    /// Optional unit label for `custom_expr`.
    #[serde(default)]
    pub custom_expr_unit: String,
    /// Enable conditional visibility filtering on 3D contour / slice plots.
    #[serde(default)]
    pub filter_enabled: bool,
    /// Conditional filter expression for 3D plots (nonzero = visible).
    #[serde(default)]
    pub filter_expr: String,
    /// Rescale colorbar range `(vmin, vmax)` to the filtered triangle subset when filtering is active.
    #[serde(default = "default_true")]
    pub filter_rescale_colorbar: bool,
    /// Native GIF / PNG sequence animation export settings (#85).
    #[serde(default)]
    pub animation: AnimationExportConfig,
}

pub const ANIM_MIN_FPS: u16 = 1;
/// Capped at 50 FPS so GIF frame delays stay >= 2 centiseconds (20 ms).
pub const ANIM_MAX_FPS: u16 = 50;
pub const ANIM_DEFAULT_FPS: u16 = 12;
pub const ANIM_MAX_LOOP_COUNT: u16 = 100;
pub const ANIM_MIN_RES_SCALE: f32 = 0.25;
pub const ANIM_MAX_RES_SCALE: f32 = 2.0;
pub const ANIM_DEFAULT_RES_SCALE: f32 = 1.0;
pub const ANIM_MIN_PHASE_FRAMES: usize = 4;
pub const ANIM_MAX_PHASE_FRAMES: usize = 120;
pub const ANIM_DEFAULT_PHASE_FRAMES: usize = 24;

fn default_anim_fps() -> u16 {
    ANIM_DEFAULT_FPS
}

fn default_anim_res_scale() -> f32 {
    ANIM_DEFAULT_RES_SCALE
}

fn default_anim_phase_frames() -> usize {
    ANIM_DEFAULT_PHASE_FRAMES
}

/// Output format for animation export (#85).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum AnimationFormat {
    #[default]
    Gif,
    PngSequence,
}

impl AnimationFormat {
    pub const ALL: [Self; 2] = [Self::Gif, Self::PngSequence];

    pub fn label(self) -> &'static str {
        match self {
            AnimationFormat::Gif => "GIF 动图",
            AnimationFormat::PngSequence => "PNG 序列",
        }
    }
}

/// Frame source for offscreen animation export (#85).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum AnimationFrameSource {
    #[default]
    TransientSteps,
    HarmonicPhase,
    ParametricSweep,
}

impl AnimationFrameSource {
    pub const ALL: [Self; 3] = [Self::TransientSteps, Self::HarmonicPhase, Self::ParametricSweep];

    pub fn label(self) -> &'static str {
        match self {
            AnimationFrameSource::TransientSteps => "瞬态时间步",
            AnimationFrameSource::HarmonicPhase => "谐响应/变形相位",
            AnimationFrameSource::ParametricSweep => "参数扫描/多算例",
        }
    }
}

/// Persistent animation export configuration stored in `ResultsConfig` (#85).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct AnimationExportConfig {
    #[serde(default)]
    pub format: AnimationFormat,
    #[serde(default)]
    pub source: AnimationFrameSource,
    /// Target frames per second (`1..=50`, GIF 20 ms minimum delay).
    #[serde(default = "default_anim_fps")]
    pub fps: u16,
    /// GIF loop count: `0` = infinite loop, `1..=100` = finite repeat count.
    #[serde(default)]
    pub loop_count: u16,
    /// Resolution multiplier (`0.25..=2.0`) applied to captured viewport frames.
    #[serde(default = "default_anim_res_scale")]
    pub resolution_scale: f32,
    /// Number of phase frames (`4..=120`) for `HarmonicPhase` animation export.
    #[serde(default = "default_anim_phase_frames")]
    pub phase_frame_count: usize,
}

impl Default for AnimationExportConfig {
    fn default() -> Self {
        Self {
            format: AnimationFormat::Gif,
            source: AnimationFrameSource::TransientSteps,
            fps: ANIM_DEFAULT_FPS,
            loop_count: 0,
            resolution_scale: ANIM_DEFAULT_RES_SCALE,
            phase_frame_count: ANIM_DEFAULT_PHASE_FRAMES,
        }
    }
}

impl AnimationExportConfig {
    pub fn sanitize(&mut self) {
        self.fps = self.fps.clamp(ANIM_MIN_FPS, ANIM_MAX_FPS);
        self.loop_count = self.loop_count.min(ANIM_MAX_LOOP_COUNT);
        self.resolution_scale = if self.resolution_scale.is_finite() {
            self.resolution_scale.clamp(ANIM_MIN_RES_SCALE, ANIM_MAX_RES_SCALE)
        } else {
            ANIM_DEFAULT_RES_SCALE
        };
        self.phase_frame_count = self
            .phase_frame_count
            .clamp(ANIM_MIN_PHASE_FRAMES, ANIM_MAX_PHASE_FRAMES);
    }

    pub fn validate(&self) -> Result<(), String> {
        if !(ANIM_MIN_FPS..=ANIM_MAX_FPS).contains(&self.fps) {
            return Err(format!(
                "动画帧率 FPS ({}) 超出允许范围 {}..={}",
                self.fps, ANIM_MIN_FPS, ANIM_MAX_FPS
            ));
        }
        if self.loop_count > ANIM_MAX_LOOP_COUNT {
            return Err(format!(
                "GIF 循环次数 ({}) 超出上限 {}",
                self.loop_count, ANIM_MAX_LOOP_COUNT
            ));
        }
        if !self.resolution_scale.is_finite()
            || !(ANIM_MIN_RES_SCALE..=ANIM_MAX_RES_SCALE).contains(&self.resolution_scale)
        {
            return Err(format!(
                "分辨率倍率 ({}) 必须位于 {}..={} 之间",
                self.resolution_scale, ANIM_MIN_RES_SCALE, ANIM_MAX_RES_SCALE
            ));
        }
        if !(ANIM_MIN_PHASE_FRAMES..=ANIM_MAX_PHASE_FRAMES).contains(&self.phase_frame_count) {
            return Err(format!(
                "相位帧数 ({}) 超出允许范围 {}..={}",
                self.phase_frame_count, ANIM_MIN_PHASE_FRAMES, ANIM_MAX_PHASE_FRAMES
            ));
        }
        Ok(())
    }
}



impl Default for ResultsConfig {
    fn default() -> Self {
        Self {
            mode: DisplayMode::SurfaceContour,
            colormap: ColormapKind::Viridis,
            colorbar: true,
            clip_enabled: false,
            clip_axis: ClipAxis::X,
            clip_offset: 0.0,
            clip_show_slice: true,
            probes: Vec::new(),
            cut_line: CutLineDef::default(),
            active_case: 0,
            datasets: Vec::new(),
            plot_groups: Vec::new(),
            active_plot_group: None,
            next_ds_seq: 0,
            next_pg_seq: 0,
            derived_values: Vec::new(),
            next_dv_seq: 0,
            plot_quantity: PlotQuantity::Primary,
            vector_overlay: false,
            arrow_scale: default_arrow_scale(),
            arrow_max_count: default_arrow_max_count(),
            deform_enabled: true,
            deform_scale: 0.0,
            deform_show_undeformed: true,
            isosurface_enabled: false,
            isosurface_levels: default_iso_levels(),
            streamline_enabled: false,
            streamline_count: default_streamline_count(),
            streamline_max_steps: default_streamline_steps(),
            axisym_revolve_3d: false,
            axisym_revolve_angle_deg: default_axisym_revolve_angle(),
            axisym_revolve_segments: default_axisym_revolve_segments(),
            clip_mode: CutPlaneMode::Orthogonal,
            clip_arbitrary: ArbitraryPlaneDef::default(),
            custom_expr: String::default(),
            custom_expr_unit: String::default(),
            filter_enabled: false,
            filter_expr: String::default(),
            filter_rescale_colorbar: true,
            animation: AnimationExportConfig::default(),
        }
    }
}

impl ResultsConfig {
    /// Populate default COMSOL-style datasets (`dset1`, `cpl1`, `cln1`, `cpt1`)
    /// and plot groups (`pg1`..`pg4`) when missing (e.g. legacy JSON files).
    pub fn ensure_defaults(&mut self) {
        if self.datasets.is_empty() {
            self.datasets = vec![
                DatasetDef {
                    id: "dset1".into(),
                    name: "研究 1 / 解 1".into(),
                    kind: DatasetKind::Solution { case_index: self.active_case },
                },
                DatasetDef {
                    id: "cpl1".into(),
                    name: "三维截平面 1".into(),
                    kind: DatasetKind::CutPlane {
                        source: "dset1".into(),
                        axis: self.clip_axis,
                        offset: self.clip_offset,
                        mode: self.clip_mode,
                        arbitrary: self.clip_arbitrary.clone(),
                    },
                },
                DatasetDef {
                    id: "cln1".into(),
                    name: "三维截线 1".into(),
                    kind: DatasetKind::CutLine3D {
                        source: "dset1".into(),
                        cut_line: self.cut_line.clone(),
                    },
                },
                DatasetDef {
                    id: "cpt1".into(),
                    name: "三维截点 1".into(),
                    kind: DatasetKind::CutPoint3D {
                        source: "dset1".into(),
                        probes: self.probes.clone(),
                    },
                },
            ];
        }
        if self.plot_groups.is_empty() {
            self.plot_groups = vec![
                PlotGroupDef {
                    id: "pg1".into(),
                    name: "3D 表面云图".into(),
                    dataset_id: "dset1".into(),
                    kind: PlotGroupKind::Surface3D {
                        colormap: self.colormap,
                        colorbar: self.colorbar,
                    },
                },
                PlotGroupDef {
                    id: "pg2".into(),
                    name: "剖切面云图".into(),
                    dataset_id: "cpl1".into(),
                    kind: PlotGroupKind::Slice3D {
                        colormap: self.colormap,
                        colorbar: self.colorbar,
                    },
                },
                PlotGroupDef {
                    id: "pg3".into(),
                    name: "1D 剖线图".into(),
                    dataset_id: "cln1".into(),
                    kind: PlotGroupKind::LineGraph1D,
                },
                PlotGroupDef {
                    id: "pg4".into(),
                    name: "点探针求值".into(),
                    dataset_id: "cpt1".into(),
                    kind: PlotGroupKind::PointEval,
                },
            ];
        }
        if self.active_plot_group.is_none() {
            self.active_plot_group = Some(match self.mode {
                DisplayMode::SliceContour => "pg2".into(),
                _ => "pg1".into(),
            });
        }
        let max_ds = self
            .datasets
            .iter()
            .filter_map(|d| trailing_number(&d.id))
            .max()
            .unwrap_or(1);
        self.next_ds_seq = self.next_ds_seq.max(max_ds + 1);
        let max_pg = self
            .plot_groups
            .iter()
            .filter_map(|p| trailing_number(&p.id))
            .max()
            .unwrap_or(4);
        self.next_pg_seq = self.next_pg_seq.max(max_pg + 1);
        if self.derived_values.is_empty() && self.next_dv_seq == 0 {
            self.derived_values = vec![
                DerivedValueDef {
                    id: "dv1".into(),
                    name: "全域体积平均".into(),
                    kind: DerivedValueKind::VolumeAverage,
                    domain: None,
                    boundary: None,
                    point: default_point_expr(),
                    expression: None,
                    custom_unit: String::default(),
                    filter_enabled: false,
                    filter_expr: String::default(),
                },
                DerivedValueDef {
                    id: "dv2".into(),
                    name: "全域最大值".into(),
                    kind: DerivedValueKind::VolumeMax,
                    domain: None,
                    boundary: None,
                    point: default_point_expr(),
                    expression: None,
                    custom_unit: String::new(),
                    filter_enabled: false,
                    filter_expr: String::default(),
                },
                DerivedValueDef {
                    id: "dv3".into(),
                    name: "总边界法向通量".into(),
                    kind: DerivedValueKind::SurfaceFluxIntegral,
                    domain: None,
                    boundary: None,
                    point: default_point_expr(),
                    expression: None,
                    custom_unit: String::new(),
                    filter_enabled: false,
                    filter_expr: String::default(),
                },
            ];
        }
        let max_dv = self
            .derived_values
            .iter()
            .filter_map(|d| trailing_number(&d.id))
            .max()
            .unwrap_or(self.derived_values.len());
        self.next_dv_seq = self.next_dv_seq.max(max_dv + 1);
    }

    pub fn add_derived_value(&mut self, kind: DerivedValueKind) -> String {
        let mut n = self.next_dv_seq.max(self.derived_values.len() + 1);
        loop {
            let cand = format!("dv{n}");
            n += 1;
            if !self.derived_values.iter().any(|d| d.id == cand) {
                self.next_dv_seq = n;
                let name = format!("{} {}", kind.label(), n - 1);
                self.derived_values.push(DerivedValueDef {
                    id: cand.clone(),
                    name,
                    kind,
                    domain: None,
                    boundary: None,
                    point: default_point_expr(),
                    expression: None,
                    custom_unit: String::new(),
                    filter_enabled: false,
                    filter_expr: String::default(),
                });
                return cand;
            }
        }
    }

    /// Return names of datasets and plot groups referencing `dataset_id`.
    pub fn dataset_dependents(&self, dataset_id: &str) -> Vec<String> {
        self.datasets
            .iter()
            .filter(|d| d.id != dataset_id && d.source_id() == Some(dataset_id))
            .map(|d| format!("数据集“{}”", d.name))
            .chain(
                self.plot_groups
                    .iter()
                    .filter(|p| p.dataset_id == dataset_id)
                    .map(|p| format!("绘图组“{}”", p.name)),
            )
            .collect()
    }

    /// Walk upstream dataset links (with cycle guard) to resolve the effective solution case index.
    pub fn resolve_dataset_case_index(&self, dataset_id: &str) -> Option<usize> {
        let mut cur = dataset_id;
        let mut seen = std::collections::HashSet::new();
        while seen.insert(cur) {
            let ds = self.datasets.iter().find(|d| d.id == cur)?;
            match &ds.kind {
                DatasetKind::Solution { case_index } => return Some(*case_index),
                _ => cur = ds.source_id()?,
            }
        }
        None
    }

    /// Read the canonical `dset1` solution dataset's bound case index, if present.
    pub fn dset1_case_index(&self) -> Option<usize> {
        self.datasets.iter().find_map(|d| {
            if d.id == "dset1" {
                if let DatasetKind::Solution { case_index } = d.kind {
                    return Some(case_index);
                }
            }
            None
        })
    }

    /// Restore `active_case` and `dset1`'s bound case index independently.
    pub fn restore_legacy_and_dset1_case(&mut self, active_case: usize, dset1_case: Option<usize>) {
        self.active_case = active_case;
        if let Some(target_idx) = dset1_case {
            if let Some(ds) = self.datasets.iter_mut().find(|d| d.id == "dset1") {
                if let DatasetKind::Solution { case_index } = &mut ds.kind {
                    *case_index = target_idx;
                }
            }
        }
    }

    /// Update only the legacy active case and the canonical `dset1` solution dataset.
    pub fn set_legacy_case(&mut self, case_index: usize) {
        self.active_case = case_index;
        if let Some(ds) = self.datasets.iter_mut().find(|d| d.id == "dset1") {
            if let DatasetKind::Solution { case_index: idx } = &mut ds.kind {
                *idx = case_index;
            }
        }
    }

    /// Update colormap on the legacy field and only on the currently active 3D plot group.
    pub fn set_active_colormap(&mut self, cm: ColormapKind) {
        self.colormap = cm;
        if let Some(pg) = self.active_3d_plot_group_mut() {
            match &mut pg.kind {
                PlotGroupKind::Surface3D { colormap, .. }
                | PlotGroupKind::Slice3D { colormap, .. } => *colormap = cm,
                _ => {}
            }
        }
    }

    /// Update colorbar visibility on the legacy field and only on the currently active 3D plot group.
    pub fn set_active_colorbar(&mut self, show: bool) {
        self.colorbar = show;
        if let Some(pg) = self.active_3d_plot_group_mut() {
            match &mut pg.kind {
                PlotGroupKind::Surface3D { colorbar, .. }
                | PlotGroupKind::Slice3D { colorbar, .. } => *colorbar = show,
                _ => {}
            }
        }
    }

    /// Update clip axis on the legacy field and only on the active slice group's bound cut plane.
    pub fn set_active_clip_axis(&mut self, axis: ClipAxis) {
        self.clip_axis = axis;
        if let Some(ds) = self.active_cut_plane_dataset_mut() {
            if let DatasetKind::CutPlane { axis: a, .. } = &mut ds.kind {
                *a = axis;
            }
        }
    }

    /// Update clip offset on the legacy field and only on the active slice group's bound cut plane.
    pub fn set_active_clip_offset(&mut self, offset: f32) {
        self.clip_offset = offset;
        if let Some(ds) = self.active_cut_plane_dataset_mut() {
            if let DatasetKind::CutPlane { offset: o, .. } = &mut ds.kind {
                *o = offset;
            }
        }
    }

    /// Update cut-plane mode on the legacy field and active slice group's bound cut plane.
    pub fn set_active_clip_mode(&mut self, mode: CutPlaneMode) {
        self.clip_mode = mode;
        if let Some(ds) = self.active_cut_plane_dataset_mut() {
            if let DatasetKind::CutPlane { mode: m, .. } = &mut ds.kind {
                *m = mode;
            }
        }
    }

    /// Update arbitrary plane definition on the legacy field and active slice group's bound cut plane.
    pub fn set_active_clip_arbitrary(&mut self, arbitrary: ArbitraryPlaneDef) {
        self.clip_arbitrary = arbitrary.clone();
        if let Some(ds) = self.active_cut_plane_dataset_mut() {
            if let DatasetKind::CutPlane { arbitrary: a, .. } = &mut ds.kind {
                *a = arbitrary;
            }
        }
    }

    fn active_3d_plot_group_mut(&mut self) -> Option<&mut PlotGroupDef> {
        let target_id = self.active_plot_group.clone();
        if let Some(id) = target_id {
            if let Some(pos) = self.plot_groups.iter().position(|p| p.id == id && p.kind.is_3d()) {
                return self.plot_groups.get_mut(pos);
            }
        }
        let fallback_id = if self.mode == DisplayMode::SliceContour { "pg2" } else { "pg1" };
        self.plot_groups.iter_mut().find(|p| p.id == fallback_id)
    }

    fn active_cut_plane_dataset_mut(&mut self) -> Option<&mut DatasetDef> {
        let bound_id = self
            .active_plot_group
            .as_deref()
            .and_then(|pg_id| self.plot_groups.iter().find(|p| p.id == pg_id))
            .filter(|p| matches!(p.kind, PlotGroupKind::Slice3D { .. }))
            .map(|p| p.dataset_id.clone());
        if let Some(ds_id) = bound_id {
            if let Some(pos) = self
                .datasets
                .iter()
                .position(|d| d.id == ds_id && matches!(d.kind, DatasetKind::CutPlane { .. }))
            {
                return self.datasets.get_mut(pos);
            }
        }
        self.datasets
            .iter_mut()
            .find(|d| d.id == "cpl1" && matches!(d.kind, DatasetKind::CutPlane { .. }))
    }

    /// Mirror a chosen plot group and its bound dataset into legacy viewport fields.
    pub fn apply_plot_group(&mut self, plot_id: &str) {
        self.ensure_defaults();
        let Some(pg) = self.plot_groups.iter().find(|p| p.id == plot_id).cloned() else {
            return;
        };
        self.active_plot_group = Some(pg.id.clone());
        if let Some(case_idx) = self.resolve_dataset_case_index(&pg.dataset_id) {
            self.active_case = case_idx;
        }
        let ds = self.datasets.iter().find(|d| d.id == pg.dataset_id).cloned();
        match pg.kind {
            PlotGroupKind::Surface3D { colormap, colorbar } => {
                self.mode = DisplayMode::SurfaceContour;
                self.colormap = colormap;
                self.colorbar = colorbar;
            }
            PlotGroupKind::Slice3D { colormap, colorbar } => {
                self.mode = DisplayMode::SliceContour;
                self.colormap = colormap;
                self.colorbar = colorbar;
                self.clip_enabled = true;
                self.clip_show_slice = true;
                if let Some(DatasetDef {
                    kind: DatasetKind::CutPlane { axis, offset, mode, arbitrary, .. },
                    ..
                }) = ds
                {
                    self.clip_axis = axis;
                    self.clip_offset = offset;
                    self.clip_mode = mode;
                    self.clip_arbitrary = arbitrary;
                }
            }
            PlotGroupKind::LineGraph1D => {
                if let Some(DatasetDef { kind: DatasetKind::CutLine3D { cut_line, .. }, .. }) = ds {
                    self.cut_line = cut_line;
                }
            }
            PlotGroupKind::PointEval => {
                if let Some(DatasetDef { kind: DatasetKind::CutPoint3D { probes, .. }, .. }) = ds {
                    self.probes = probes;
                }
            }
        }
    }

    pub fn next_dataset_id(&mut self, prefix: &str) -> String {
        let mut n = self.next_ds_seq.max(2);
        loop {
            let cand = format!("{prefix}{n}");
            n += 1;
            if !self.datasets.iter().any(|d| d.id == cand) {
                self.next_ds_seq = n;
                return cand;
            }
        }
    }

    pub fn next_plot_group_id(&mut self) -> String {
        let mut n = self.next_pg_seq.max(5);
        loop {
            let cand = format!("pg{n}");
            n += 1;
            if !self.plot_groups.iter().any(|p| p.id == cand) {
                self.next_pg_seq = n;
                return cand;
            }
        }
    }
}

pub(super) fn trailing_number(s: &str) -> Option<usize> {
    let digits_start = s.rfind(|c: char| !c.is_ascii_digit()).map(|i| i + 1).unwrap_or(0);
    if digits_start < s.len() {
        s[digits_start..].parse().ok()
    } else {
        None
    }
}

