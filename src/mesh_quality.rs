//! Solver-agnostic tetrahedral mesh quality diagnostics.
//!
//! Computes per-tetrahedron Skewness (`[0, 1]`), Aspect Ratio (`[1, +∞)`), and
//! Scaled Jacobian (`[-1, 1]`, with `<= 0` flagging degenerate/inverted cells),
//! aggregate statistics (min/max/mean/P5/P95), fixed-bin histograms,
//! worst-element indices, health classification (`Good` / `Warning` / `Critical`),
//! and 3D viewport contour / threshold-filtered triangle builders.

use crate::geometry::SurfaceTri;
use crate::mesh::MeshData;
use glam::{DVec3, Vec3};
use serde::Serialize;
use std::collections::HashMap;

/// Number of fixed bins used for every metric histogram.
pub const HISTOGRAM_BINS: usize = 10;

/// Maximum number of worst-element indices stored per metric.
pub const MAX_WORST_INDICES: usize = 10;

/// Default warning threshold for minimum Scaled Jacobian.
pub const SJ_WARNING_THRESHOLD: f64 = 0.2;
/// Default warning threshold for maximum Skewness.
pub const SKEW_WARNING_THRESHOLD: f64 = 0.85;
/// Default critical threshold for maximum Skewness.
pub const SKEW_CRITICAL_THRESHOLD: f64 = 0.95;
/// Default warning threshold for maximum Aspect Ratio.
pub const AR_WARNING_THRESHOLD: f64 = 10.0;

/// Maximum aspect ratio used for histogram upper bound and viewport color scaling.
const AR_DISPLAY_MAX: f64 = 20.0;

/// Canonical tetrahedral mesh quality metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub enum QualityMetric {
    Skewness,
    AspectRatio,
    ScaledJacobian,
}

impl QualityMetric {
    pub const ALL: [QualityMetric; 3] = [
        QualityMetric::Skewness,
        QualityMetric::AspectRatio,
        QualityMetric::ScaledJacobian,
    ];

    pub fn label(self) -> &'static str {
        match self {
            QualityMetric::Skewness => "偏斜度 (Skewness)",
            QualityMetric::AspectRatio => "纵横比 (Aspect Ratio)",
            QualityMetric::ScaledJacobian => "归一化雅可比 (Scaled Jacobian)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            QualityMetric::Skewness => "Skewness",
            QualityMetric::AspectRatio => "Aspect Ratio",
            QualityMetric::ScaledJacobian => "Scaled Jacobian",
        }
    }

    pub fn range_hint(self) -> &'static str {
        match self {
            QualityMetric::Skewness => "[0, 1] · 越小越好",
            QualityMetric::AspectRatio => "[1, +∞) · 越小越好",
            QualityMetric::ScaledJacobian => "[-1, 1] · 越大越好",
        }
    }

    pub fn higher_is_better(self) -> bool {
        matches!(self, QualityMetric::ScaledJacobian)
    }

    /// Suggested default filter threshold for isolating poor tetrahedra.
    pub fn default_filter_threshold(self) -> f64 {
        match self {
            QualityMetric::Skewness => SKEW_WARNING_THRESHOLD,
            QualityMetric::AspectRatio => AR_WARNING_THRESHOLD,
            QualityMetric::ScaledJacobian => SJ_WARNING_THRESHOLD,
        }
    }

    /// True if filtering "bad" elements selects values `<= threshold`.
    pub fn default_filter_below(self) -> bool {
        self.higher_is_better()
    }

    /// Range `(min, max)` for the filter slider UI.
    pub fn slider_range(self) -> std::ops::RangeInclusive<f64> {
        match self {
            QualityMetric::Skewness => 0.0..=1.0,
            QualityMetric::AspectRatio => 1.0..=50.0,
            QualityMetric::ScaledJacobian => -1.0..=1.0,
        }
    }
}

/// Overall health classification of a tetrahedral mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum QualityHealth {
    Good,
    Warning,
    Critical,
}

impl QualityHealth {
    pub fn label(self) -> &'static str {
        match self {
            QualityHealth::Good => "Good",
            QualityHealth::Warning => "Warning",
            QualityHealth::Critical => "Critical",
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            QualityHealth::Good => "良好 (Good)",
            QualityHealth::Warning => "警告 (Warning)",
            QualityHealth::Critical => "严重 (Critical)",
        }
    }
}

/// Quality metrics for a single tetrahedron.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TetQuality {
    /// Equi-volume skewness in `[0, 1]` (`0` = regular, `1` = degenerate/inverted).
    pub skewness: f64,
    /// Circumradius / (3 * inradius) in `[1, +∞)` (`1` = regular, `+∞` = degenerate/inverted).
    pub aspect_ratio: f64,
    /// Minimum normalized corner Jacobian in `[-1, 1]` (`1` = regular, `<= 0` = degenerate/inverted).
    pub scaled_jacobian: f64,
    /// True if the cell is zero-volume, inverted, non-finite, or has invalid indices.
    pub degenerate: bool,
    /// True if the cell has strictly negative orientation (`signed_volume < 0`).
    pub inverted: bool,
}

impl TetQuality {
    pub fn value(self, metric: QualityMetric) -> f64 {
        match metric {
            QualityMetric::Skewness => self.skewness,
            QualityMetric::AspectRatio => self.aspect_ratio,
            QualityMetric::ScaledJacobian => self.scaled_jacobian,
        }
    }

    fn degenerate_cell(inverted: bool) -> Self {
        Self {
            skewness: 1.0,
            aspect_ratio: f64::INFINITY,
            scaled_jacobian: if inverted { -1.0 } else { 0.0 },
            degenerate: true,
            inverted,
        }
    }
}

/// Summary statistics and fixed-bin histogram for a single quality metric.
#[derive(Clone, Debug)]
pub struct MetricStats {
    pub metric: QualityMetric,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub p5: f64,
    pub p95: f64,
    pub histogram: [usize; HISTOGRAM_BINS],
    pub bin_edges: [f64; HISTOGRAM_BINS + 1],
}

/// JSON-serializable metric summary (non-finite values mapped to `None`).
#[derive(Clone, Debug, Serialize)]
pub struct MetricStatsJson {
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub mean: Option<f64>,
    pub p5: Option<f64>,
    pub p95: Option<f64>,
    pub histogram: [usize; HISTOGRAM_BINS],
}

impl MetricStats {
    fn empty(metric: QualityMetric) -> Self {
        let bin_edges = fixed_bin_edges(metric);
        Self {
            metric,
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            p5: 0.0,
            p95: 0.0,
            histogram: [0; HISTOGRAM_BINS],
            bin_edges,
        }
    }

    pub fn to_json(&self) -> MetricStatsJson {
        let fin = |v: f64| if v.is_finite() { Some(v) } else { None };
        MetricStatsJson {
            min: fin(self.min),
            max: fin(self.max),
            mean: fin(self.mean),
            p5: fin(self.p5),
            p95: fin(self.p95),
            histogram: self.histogram,
        }
    }
}

/// JSON-serializable concise mesh quality report for CLI summary output.
#[derive(Clone, Debug, Serialize)]
pub struct MeshQualitySummaryJson {
    pub health: String,
    pub tet_count: usize,
    pub degenerate_count: usize,
    pub inverted_count: usize,
    pub skewness: MetricStatsJson,
    pub aspect_ratio: MetricStatsJson,
    pub scaled_jacobian: MetricStatsJson,
    pub warnings: Vec<String>,
}

/// Complete mesh quality report for a tetrahedral mesh.
#[derive(Clone, Debug)]
pub struct MeshQualityReport {
    pub tet_count: usize,
    pub degenerate_count: usize,
    pub inverted_count: usize,
    pub skewness: MetricStats,
    pub aspect_ratio: MetricStats,
    pub scaled_jacobian: MetricStats,
    pub worst_skewness_indices: Vec<usize>,
    pub worst_aspect_ratio_indices: Vec<usize>,
    pub worst_jacobian_indices: Vec<usize>,
    pub health: QualityHealth,
    pub warnings: Vec<String>,
    pub per_tet: Vec<TetQuality>,
}

fn format_quality_summary_line(
    health: &str,
    tet_count: usize,
    skew_mean: Option<f64>,
    skew_max: Option<f64>,
    ar_mean: Option<f64>,
    ar_max: Option<f64>,
    sj_min: Option<f64>,
    sj_mean: Option<f64>,
    degenerate_count: usize,
    inverted_count: usize,
) -> String {
    if tet_count == 0 {
        return format!("网格质量: {health} (0 四面体)");
    }
    let fmt_opt = |v: Option<f64>, d: usize| {
        v.filter(|x| x.is_finite())
            .map_or_else(|| "∞".to_owned(), |x| format!("{x:.d$}"))
    };
    format!(
        "网格质量: {} | Skew(mean={}, max={}) | AR(mean={}, max={}) | SJ(min={}, mean={}) | 退化={} 翻转={}",
        health,
        fmt_opt(skew_mean, 3),
        fmt_opt(skew_max, 3),
        fmt_opt(ar_mean, 2),
        fmt_opt(ar_max, 2),
        fmt_opt(sj_min, 3),
        fmt_opt(sj_mean, 3),
        degenerate_count,
        inverted_count,
    )
}

impl MeshQualitySummaryJson {
    /// Concise single-line summary suitable for CLI stdout and logs.
    pub fn short_summary_line(&self) -> String {
        format_quality_summary_line(
            &self.health,
            self.tet_count,
            self.skewness.mean,
            self.skewness.max,
            self.aspect_ratio.mean,
            self.aspect_ratio.max,
            self.scaled_jacobian.min,
            self.scaled_jacobian.mean,
            self.degenerate_count,
            self.inverted_count,
        )
    }
}

fn tet_passes_filter(q: &TetQuality, metric: QualityMetric, threshold: f64, show_below: bool) -> bool {
    let v = q.value(metric);
    if !v.is_finite() {
        // Non-finite aspect ratio (degenerate/inverted) passes high-value bad-element filters.
        !show_below
    } else if show_below {
        v <= threshold
    } else {
        v >= threshold
    }
}

impl MeshQualityReport {
    pub fn stats(&self, metric: QualityMetric) -> &MetricStats {
        match metric {
            QualityMetric::Skewness => &self.skewness,
            QualityMetric::AspectRatio => &self.aspect_ratio,
            QualityMetric::ScaledJacobian => &self.scaled_jacobian,
        }
    }

    pub fn worst_indices(&self, metric: QualityMetric) -> &[usize] {
        match metric {
            QualityMetric::Skewness => &self.worst_skewness_indices,
            QualityMetric::AspectRatio => &self.worst_aspect_ratio_indices,
            QualityMetric::ScaledJacobian => &self.worst_jacobian_indices,
        }
    }

    pub fn has_warnings(&self) -> bool {
        !self.warnings.is_empty()
    }

    pub fn to_summary_json(&self) -> MeshQualitySummaryJson {
        MeshQualitySummaryJson {
            health: self.health.label().to_owned(),
            tet_count: self.tet_count,
            degenerate_count: self.degenerate_count,
            inverted_count: self.inverted_count,
            skewness: self.skewness.to_json(),
            aspect_ratio: self.aspect_ratio.to_json(),
            scaled_jacobian: self.scaled_jacobian.to_json(),
            warnings: self.warnings.clone(),
        }
    }

    /// Concise single-line summary suitable for CLI stdout and UI headers.
    pub fn short_summary_line(&self) -> String {
        let fin = |v: f64| v.is_finite().then_some(v);
        format_quality_summary_line(
            self.health.label(),
            self.tet_count,
            fin(self.skewness.mean),
            fin(self.skewness.max),
            fin(self.aspect_ratio.mean),
            fin(self.aspect_ratio.max),
            fin(self.scaled_jacobian.min),
            fin(self.scaled_jacobian.mean),
            self.degenerate_count,
            self.inverted_count,
        )
    }

    /// Count tetrahedra passing the threshold filter without allocating.
    pub fn count_filtered_tets(&self, metric: QualityMetric, threshold: f64, show_below: bool) -> usize {
        self.per_tet
            .iter()
            .filter(|q| tet_passes_filter(q, metric, threshold, show_below))
            .count()
    }

    /// Return indices of tetrahedra passing the threshold filter.
    pub fn filter_tets(&self, metric: QualityMetric, threshold: f64, show_below: bool) -> Vec<usize> {
        let mut out = Vec::new();
        for (i, q) in self.per_tet.iter().enumerate() {
            if tet_passes_filter(q, metric, threshold, show_below) {
                out.push(i);
            }
        }
        out
    }

    /// Safe `(vmin, vmax)` scalar range for viewport contour coloring.
    pub fn scalar_range(&self, metric: QualityMetric) -> (f32, f32) {
        match metric {
            QualityMetric::Skewness => (0.0, 1.0),
            QualityMetric::AspectRatio => {
                let max_fin = self
                    .per_tet
                    .iter()
                    .map(|q| q.aspect_ratio)
                    .filter(|v| v.is_finite())
                    .fold(1.0_f64, f64::max);
                let hi = max_fin.clamp(2.0, AR_DISPLAY_MAX);
                (1.0, hi as f32)
            }
            QualityMetric::ScaledJacobian => {
                let lo = if self.inverted_count > 0 || self.scaled_jacobian.min < 0.0 {
                    -1.0_f32
                } else {
                    0.0_f32
                };
                (lo, 1.0)
            }
        }
    }
}

fn fixed_bin_edges(metric: QualityMetric) -> [f64; HISTOGRAM_BINS + 1] {
    let mut edges = [0.0; HISTOGRAM_BINS + 1];
    let (lo, hi) = match metric {
        QualityMetric::Skewness => (0.0, 1.0),
        QualityMetric::AspectRatio => (1.0, AR_DISPLAY_MAX),
        QualityMetric::ScaledJacobian => (-1.0, 1.0),
    };
    let step = (hi - lo) / HISTOGRAM_BINS as f64;
    for (i, e) in edges.iter_mut().enumerate() {
        *e = lo + step * i as f64;
    }
    edges[HISTOGRAM_BINS] = hi;
    edges
}

fn is_finite_vec(v: DVec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

/// Evaluate Skewness, Aspect Ratio, and Scaled Jacobian for a single tetrahedron.
pub fn evaluate_tet(p0: DVec3, p1: DVec3, p2: DVec3, p3: DVec3) -> TetQuality {
    if !is_finite_vec(p0) || !is_finite_vec(p1) || !is_finite_vec(p2) || !is_finite_vec(p3) {
        return TetQuality::degenerate_cell(false);
    }

    let a = p1 - p0;
    let b = p2 - p0;
    let c = p3 - p0;
    let d = p2 - p1;
    let e = p3 - p1;
    let f = p3 - p2;

    let l_a = a.length();
    let l_b = b.length();
    let l_c = c.length();
    let l_d = d.length();
    let l_e = e.length();
    let l_f = f.length();

    if ![l_a, l_b, l_c, l_d, l_e, l_f].iter().all(|l| l.is_finite() && *l > 0.0) {
        return TetQuality::degenerate_cell(false);
    }

    let det = a.dot(b.cross(c));
    if !det.is_finite() {
        return TetQuality::degenerate_cell(false);
    }

    let v_signed = det / 6.0;
    let v_abs = v_signed.abs();
    let inverted = det < 0.0;

    // Characteristic scale based on max edge length to avoid scale-dependent degeneracy cutoffs.
    let h_max = [l_a, l_b, l_c, l_d, l_e, l_f].into_iter().fold(0.0_f64, f64::max);
    let vol_eps = 1e-18 * h_max * h_max * h_max;

    // Normalized corner Jacobians (sqrt(2) scales regular tet to exactly +1.0).
    let sqrt2 = std::f64::consts::SQRT_2;
    let prod0 = l_a * l_b * l_c;
    let prod1 = l_a * l_e * l_d;
    let prod2 = l_b * l_d * l_f;
    let prod3 = l_c * l_f * l_e;
    let mut min_sj = f64::INFINITY;
    for prod in [prod0, prod1, prod2, prod3] {
        let j = if prod > 0.0 && prod.is_finite() {
            (sqrt2 * det / prod).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        if j < min_sj {
            min_sj = j;
        }
    }
    let scaled_jacobian = if min_sj.is_finite() { min_sj.clamp(-1.0, 1.0) } else { 0.0 };

    if v_abs <= vol_eps || det <= 0.0 {
        return TetQuality {
            skewness: 1.0,
            aspect_ratio: f64::INFINITY,
            scaled_jacobian: if inverted { scaled_jacobian.min(-1e-15) } else { 0.0 },
            degenerate: true,
            inverted,
        };
    }

    // Surface area sum of the four triangular faces.
    let area0 = a.cross(b).length();
    let area1 = a.cross(c).length();
    let area2 = b.cross(c).length();
    let area3 = d.cross(e).length();
    let area_sum = 0.5 * (area0 + area1 + area2 + area3);

    if !area_sum.is_finite() || area_sum <= 0.0 {
        return TetQuality::degenerate_cell(inverted);
    }

    let r_in = 3.0 * v_abs / area_sum;

    // Circumradius via exact vector formula.
    let a2 = l_a * l_a;
    let b2 = l_b * l_b;
    let c2 = l_c * l_c;
    let num = (b.cross(c) * a2 + c.cross(a) * b2 + a.cross(b) * c2).length();
    let r_circ = num / (2.0 * det.abs());

    if !r_in.is_finite() || r_in <= 0.0 || !r_circ.is_finite() || r_circ <= 0.0 {
        return TetQuality::degenerate_cell(inverted);
    }

    let aspect_ratio = (r_circ / (3.0 * r_in)).max(1.0);

    // Optimal regular tet volume with circumradius r_circ: V_eq = (8 * sqrt(3) / 27) * r_circ^3.
    let v_eq = (8.0 * 3.0_f64.sqrt() / 27.0) * r_circ * r_circ * r_circ;
    let skewness = if v_eq.is_finite() && v_eq > 0.0 {
        (1.0 - v_abs / v_eq).clamp(0.0, 1.0)
    } else {
        1.0
    };

    TetQuality {
        skewness,
        aspect_ratio,
        scaled_jacobian,
        degenerate: scaled_jacobian <= 0.0,
        inverted,
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    let a = sorted[lo];
    let b = sorted[hi];
    if a.is_finite() && b.is_finite() {
        a + (b - a) * frac
    } else if frac < 0.5 {
        a
    } else {
        b
    }
}

fn compute_metric_stats(metric: QualityMetric, values: &[f64]) -> MetricStats {
    if values.is_empty() {
        return MetricStats::empty(metric);
    }
    let bin_edges = fixed_bin_edges(metric);
    let lo_edge = bin_edges[0];
    let hi_edge = bin_edges[HISTOGRAM_BINS];
    let span = (hi_edge - lo_edge).max(1e-12);

    let mut histogram = [0usize; HISTOGRAM_BINS];
    let mut sum = 0.0_f64;
    let mut fin_count = 0usize;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;

    let mut sorted = Vec::with_capacity(values.len());
    for &v in values {
        let s = if v.is_nan() {
            if metric.higher_is_better() { -1.0 } else { f64::INFINITY }
        } else {
            v
        };
        sorted.push(s);
        if s < min_v {
            min_v = s;
        }
        if s > max_v {
            max_v = s;
        }
        if s.is_finite() {
            sum += s;
            fin_count += 1;
            let norm = ((s - lo_edge) / span).clamp(0.0, 1.0);
            let bin = (norm * HISTOGRAM_BINS as f64).floor() as usize;
            histogram[bin.min(HISTOGRAM_BINS - 1)] += 1;
        } else {
            // Infinite aspect ratio goes into the rightmost bin.
            histogram[HISTOGRAM_BINS - 1] += 1;
        }
    }

    sorted.sort_by(|a, b| a.total_cmp(b));
    let mean = if fin_count == values.len() {
        if fin_count > 0 {
            sum / fin_count as f64
        } else {
            0.0
        }
    } else {
        f64::INFINITY
    };
    let p5 = percentile_sorted(&sorted, 0.05);
    let p95 = percentile_sorted(&sorted, 0.95);

    MetricStats {
        metric,
        min: min_v,
        max: max_v,
        mean,
        p5,
        p95,
        histogram,
        bin_edges,
    }
}

fn worst_indices(values: &[f64], higher_is_better: bool) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    if higher_is_better {
        idx.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    } else {
        idx.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    }
    idx.truncate(MAX_WORST_INDICES);
    idx
}

/// Evaluate mesh quality directly from raw node coordinates and tetrahedron indices.
pub fn evaluate_raw(nodes: &[[f64; 3]], tets: &[[u32; 4]]) -> MeshQualityReport {
    let tet_count = tets.len();
    if tet_count == 0 {
        return MeshQualityReport {
            tet_count: 0,
            degenerate_count: 0,
            inverted_count: 0,
            skewness: MetricStats::empty(QualityMetric::Skewness),
            aspect_ratio: MetricStats::empty(QualityMetric::AspectRatio),
            scaled_jacobian: MetricStats::empty(QualityMetric::ScaledJacobian),
            worst_skewness_indices: Vec::new(),
            worst_aspect_ratio_indices: Vec::new(),
            worst_jacobian_indices: Vec::new(),
            health: QualityHealth::Warning,
            warnings: vec!["网格为空（0 个四面体单元）".to_owned()],
            per_tet: Vec::new(),
        };
    }

    let mut per_tet = Vec::with_capacity(tet_count);
    let mut skew_vals = Vec::with_capacity(tet_count);
    let mut ar_vals = Vec::with_capacity(tet_count);
    let mut sj_vals = Vec::with_capacity(tet_count);
    let mut degenerate_count = 0usize;
    let mut inverted_count = 0usize;

    for tet in tets {
        let q = match (
            nodes.get(tet[0] as usize),
            nodes.get(tet[1] as usize),
            nodes.get(tet[2] as usize),
            nodes.get(tet[3] as usize),
        ) {
            (Some(a), Some(b), Some(c), Some(d)) => evaluate_tet(
                DVec3::from_array(*a),
                DVec3::from_array(*b),
                DVec3::from_array(*c),
                DVec3::from_array(*d),
            ),
            _ => TetQuality::degenerate_cell(false),
        };
        if q.degenerate {
            degenerate_count += 1;
        }
        if q.inverted {
            inverted_count += 1;
        }
        skew_vals.push(q.skewness);
        ar_vals.push(q.aspect_ratio);
        sj_vals.push(q.scaled_jacobian);
        per_tet.push(q);
    }

    let skewness = compute_metric_stats(QualityMetric::Skewness, &skew_vals);
    let aspect_ratio = compute_metric_stats(QualityMetric::AspectRatio, &ar_vals);
    let scaled_jacobian = compute_metric_stats(QualityMetric::ScaledJacobian, &sj_vals);

    let worst_skewness_indices = worst_indices(&skew_vals, false);
    let worst_aspect_ratio_indices = worst_indices(&ar_vals, false);
    let worst_jacobian_indices = worst_indices(&sj_vals, true);

    let mut warnings = Vec::new();
    let mut is_critical = false;
    let mut is_warning = false;

    if inverted_count > 0 {
        is_critical = true;
        warnings.push(format!(
            "检测到 {inverted_count} 个翻转四面体（Scaled Jacobian < 0），求解器可能发散或报错"
        ));
    }
    let zero_vol_only = degenerate_count.saturating_sub(inverted_count);
    if zero_vol_only > 0 {
        is_critical = true;
        warnings.push(format!(
            "检测到 {zero_vol_only} 个退化/零体积四面体（Scaled Jacobian <= 0）"
        ));
    }
    if skewness.max >= SKEW_CRITICAL_THRESHOLD {
        is_critical = true;
        warnings.push(format!(
            "最大偏斜度 Skewness = {:.3} >= {:.2}（严重畸变）",
            skewness.max, SKEW_CRITICAL_THRESHOLD
        ));
    } else if skewness.max > SKEW_WARNING_THRESHOLD {
        is_warning = true;
        warnings.push(format!(
            "最大偏斜度 Skewness = {:.3} > {:.2}（建议局部加密或优化网格）",
            skewness.max, SKEW_WARNING_THRESHOLD
        ));
    }
    if scaled_jacobian.min > 0.0 && scaled_jacobian.min < SJ_WARNING_THRESHOLD {
        is_warning = true;
        warnings.push(format!(
            "最小归一化雅可比 Scaled Jacobian = {:.3} < {:.2}",
            scaled_jacobian.min, SJ_WARNING_THRESHOLD
        ));
    }
    if (inverted_count == 0 && degenerate_count == 0 && !aspect_ratio.max.is_finite())
        || (aspect_ratio.max.is_finite() && aspect_ratio.max > AR_WARNING_THRESHOLD)
    {
        is_warning = true;
        let max_s = if aspect_ratio.max.is_finite() {
            format!("{:.2}", aspect_ratio.max)
        } else {
            "∞".to_owned()
        };
        warnings.push(format!(
            "最大纵横比 Aspect Ratio = {max_s} > {:.1}",
            AR_WARNING_THRESHOLD
        ));
    }

    let health = if is_critical {
        QualityHealth::Critical
    } else if is_warning {
        QualityHealth::Warning
    } else {
        QualityHealth::Good
    };

    MeshQualityReport {
        tet_count,
        degenerate_count,
        inverted_count,
        skewness,
        aspect_ratio,
        scaled_jacobian,
        worst_skewness_indices,
        worst_aspect_ratio_indices,
        worst_jacobian_indices,
        health,
        warnings,
        per_tet,
    }
}

/// Evaluate mesh quality for a `MeshData` instance.
pub fn evaluate_mesh(mesh: &MeshData) -> MeshQualityReport {
    evaluate_raw(&mesh.nodes, &mesh.tets)
}

fn sorted_tri_key(a: u32, b: u32, c: u32) -> [u32; 3] {
    let mut k = [a, b, c];
    k.sort_unstable();
    k
}

fn push_tet_face(
    out: &mut Vec<SurfaceTri>,
    nodes: &[[f64; 3]],
    face: [u32; 3],
    opposite: u32,
    scalar: f32,
) {
    let (Some(a), Some(b), Some(c), Some(opp)) = (
        nodes.get(face[0] as usize),
        nodes.get(face[1] as usize),
        nodes.get(face[2] as usize),
        nodes.get(opposite as usize),
    ) else {
        return;
    };
    let pa = Vec3::new(a[0] as f32, a[1] as f32, a[2] as f32);
    let mut pb = Vec3::new(b[0] as f32, b[1] as f32, b[2] as f32);
    let mut pc = Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32);
    let po = Vec3::new(opp[0] as f32, opp[1] as f32, opp[2] as f32);
    if !pa.is_finite() || !pb.is_finite() || !pc.is_finite() || !po.is_finite() {
        return;
    }
    let mut n = (pb - pa).cross(pc - pa);
    let center = (pa + pb + pc) / 3.0;
    if n.dot(center - po) < 0.0 {
        std::mem::swap(&mut pb, &mut pc);
        n = -n;
    }
    let nf = n.normalize_or_zero();
    let nf = if nf.length_squared() > 0.0 { nf } else { Vec3::Z };
    out.push(SurfaceTri {
        p: [pa.to_array(), pb.to_array(), pc.to_array()],
        n: [nf.to_array(); 3],
        color: [0.65, 0.70, 0.78],
        scalar: [scalar; 3],
        boundary_id: 0,
        domain: 0,
    });
}

fn filter_finite_wire(wire: Vec<([f32; 3], [f32; 3])>) -> Vec<([f32; 3], [f32; 3])> {
    wire.into_iter()
        .filter(|(a, b)| a.iter().all(|v| v.is_finite()) && b.iter().all(|v| v.is_finite()))
        .collect()
}

/// Named output of `build_quality_viewport_scene`.
#[derive(Clone, Debug)]
pub struct QualityViewportScene {
    pub tris: Vec<SurfaceTri>,
    pub wire: Vec<([f32; 3], [f32; 3])>,
    pub vmin: f32,
    pub vmax: f32,
    pub count: usize,
}

fn is_worse_quality(candidate: &TetQuality, current: &TetQuality, metric: QualityMetric) -> bool {
    let cv = candidate.value(metric);
    let pv = current.value(metric);
    if metric.higher_is_better() {
        cv.total_cmp(&pv).is_lt()
    } else {
        cv.total_cmp(&pv).is_gt()
    }
}

/// Build viewport triangles and wireframe segments for mesh quality visualization.
///
/// - When `threshold_enabled` is `false`, renders the mesh boundary faces colored
///   by their owning tetrahedron's quality metric (keeping the worse quality tet
///   if a boundary/interface triangle is shared by two tetrahedra).
/// - When `threshold_enabled` is `true`, renders all 4 faces of every qualifying
///   tetrahedron (including interior tets!) and optionally returns the outer
///   boundary wireframe as spatial reference.
pub fn build_quality_viewport_scene(
    mesh: &MeshData,
    report: &MeshQualityReport,
    metric: QualityMetric,
    threshold_enabled: bool,
    threshold: f64,
    show_below: bool,
    show_outer_wireframe: bool,
) -> QualityViewportScene {
    let (vmin, vmax) = report.scalar_range(metric);
    let clamp_scalar = |v: f64| -> f32 {
        if v.is_finite() {
            (v as f32).clamp(vmin, vmax)
        } else {
            vmax
        }
    };

    if threshold_enabled {
        let filtered = report.filter_tets(metric, threshold, show_below);
        let mut tris = Vec::with_capacity(filtered.len() * 4);
        for &ti in &filtered {
            let Some(&tet) = mesh.tets.get(ti) else { continue };
            let scalar = clamp_scalar(report.per_tet[ti].value(metric));
            let faces = [
                ([tet[0], tet[1], tet[2]], tet[3]),
                ([tet[0], tet[1], tet[3]], tet[2]),
                ([tet[0], tet[2], tet[3]], tet[1]),
                ([tet[1], tet[2], tet[3]], tet[0]),
            ];
            for (f, opp) in faces {
                push_tet_face(&mut tris, &mesh.nodes, f, opp, scalar);
            }
        }
        let wire = if show_outer_wireframe {
            filter_finite_wire(mesh.wire_segments())
        } else {
            Vec::new()
        };
        return QualityViewportScene {
            tris,
            wire,
            vmin,
            vmax,
            count: filtered.len(),
        };
    }

    // Build face -> owning tet lookup keeping the worse-quality tet on shared faces.
    let mut face_owner: HashMap<[u32; 3], usize> = HashMap::with_capacity(mesh.tets.len() * 4);
    for (ti, tet) in mesh.tets.iter().enumerate() {
        let cand_q = report.per_tet.get(ti);
        for key in [
            sorted_tri_key(tet[0], tet[1], tet[2]),
            sorted_tri_key(tet[0], tet[1], tet[3]),
            sorted_tri_key(tet[0], tet[2], tet[3]),
            sorted_tri_key(tet[1], tet[2], tet[3]),
        ] {
            match face_owner.get_mut(&key) {
                Some(owner) => {
                    if let (Some(cq), Some(pq)) = (cand_q, report.per_tet.get(*owner)) {
                        if is_worse_quality(cq, pq, metric) {
                            *owner = ti;
                        }
                    }
                }
                None => {
                    face_owner.insert(key, ti);
                }
            }
        }
    }

    let mut tris = Vec::with_capacity(mesh.boundary_faces.len());
    for bf in &mesh.boundary_faces {
        let [ia, ib, ic] = bf.tri;
        let (Some(a), Some(b), Some(c)) = (
            mesh.nodes.get(ia as usize),
            mesh.nodes.get(ib as usize),
            mesh.nodes.get(ic as usize),
        ) else {
            continue;
        };
        let pa = Vec3::new(a[0] as f32, a[1] as f32, a[2] as f32);
        let pb = Vec3::new(b[0] as f32, b[1] as f32, b[2] as f32);
        let pc = Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32);
        if !pa.is_finite() || !pb.is_finite() || !pc.is_finite() {
            continue;
        }
        let n = (pb - pa).cross(pc - pa).normalize_or_zero();
        let nf = if n.length_squared() > 0.0 { n } else { Vec3::Z };
        let key = sorted_tri_key(ia, ib, ic);
        let scalar = face_owner
            .get(&key)
            .and_then(|&ti| report.per_tet.get(ti))
            .map_or(vmin, |q| clamp_scalar(q.value(metric)));
        tris.push(SurfaceTri {
            p: [pa.to_array(), pb.to_array(), pc.to_array()],
            n: [nf.to_array(); 3],
            color: [0.65, 0.70, 0.78],
            scalar: [scalar; 3],
            boundary_id: bf.boundary_id,
            domain: bf.domain,
        });
    }

    let wire = if show_outer_wireframe {
        filter_finite_wire(mesh.wire_segments())
    } else {
        Vec::new()
    };
    QualityViewportScene {
        tris,
        wire,
        vmin,
        vmax,
        count: mesh.tets.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regular_tet() -> [DVec3; 4] {
        // Canonical regular tetrahedron centered at origin with edge length 2*sqrt(2).
        [
            DVec3::new(1.0, 1.0, 1.0),
            DVec3::new(1.0, -1.0, -1.0),
            DVec3::new(-1.0, 1.0, -1.0),
            DVec3::new(-1.0, -1.0, 1.0),
        ]
    }

    fn ensure_positive_orientation(mut p: [DVec3; 4]) -> [DVec3; 4] {
        let det = (p[1] - p[0]).dot((p[2] - p[0]).cross(p[3] - p[0]));
        if det < 0.0 {
            p.swap(2, 3);
        }
        p
    }

    #[test]
    fn regular_tetrahedron_has_ideal_metrics() {
        let [p0, p1, p2, p3] = ensure_positive_orientation(regular_tet());
        let q = evaluate_tet(p0, p1, p2, p3);
        assert!(!q.degenerate);
        assert!(!q.inverted);
        assert!(q.skewness.abs() < 1e-12, "skewness = {}", q.skewness);
        assert!((q.aspect_ratio - 1.0).abs() < 1e-12, "ar = {}", q.aspect_ratio);
        assert!((q.scaled_jacobian - 1.0).abs() < 1e-12, "sj = {}", q.scaled_jacobian);
    }

    #[test]
    fn sliver_tetrahedron_has_poor_metrics_and_warning_or_critical() {
        // Nearly coplanar unit-square vertices lifted by epsilon.
        let eps = 0.01;
        let [p0, p1, p2, p3] = ensure_positive_orientation([
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(1.0, 1.0, eps),
            DVec3::new(0.0, 1.0, 0.0),
        ]);
        let q = evaluate_tet(p0, p1, p2, p3);
        assert!(!q.inverted);
        assert!(q.skewness > 0.95, "sliver skewness = {}", q.skewness);
        assert!(q.aspect_ratio > 20.0, "sliver ar = {}", q.aspect_ratio);
        assert!(q.scaled_jacobian > 0.0 && q.scaled_jacobian < 0.05, "sliver sj = {}", q.scaled_jacobian);
    }

    #[test]
    fn needle_tetrahedron_has_high_aspect_ratio_and_low_jacobian() {
        // Long thin needle along +Z.
        let [p0, p1, p2, p3] = ensure_positive_orientation([
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.05, 0.0, 0.0),
            DVec3::new(0.0, 0.05, 0.0),
            DVec3::new(0.0, 0.0, 2.0),
        ]);
        let q = evaluate_tet(p0, p1, p2, p3);
        assert!(!q.degenerate);
        assert!(!q.inverted);
        assert!(q.aspect_ratio > 10.0, "needle ar = {}", q.aspect_ratio);
        assert!(q.skewness > 0.85, "needle skew = {}", q.skewness);
        assert!(q.scaled_jacobian > 0.0 && q.scaled_jacobian < 0.2, "needle sj = {}", q.scaled_jacobian);
    }

    #[test]
    fn inverted_tetrahedron_is_flagged_critical() {
        let mut p = ensure_positive_orientation(regular_tet());
        p.swap(2, 3); // flip orientation
        let q = evaluate_tet(p[0], p[1], p[2], p[3]);
        assert!(q.degenerate);
        assert!(q.inverted);
        assert!((q.skewness - 1.0).abs() < 1e-12);
        assert!(q.aspect_ratio.is_infinite());
        assert!(q.scaled_jacobian < 0.0);
        assert!((q.scaled_jacobian - (-1.0)).abs() < 1e-12);

        let nodes: Vec<[f64; 3]> = p.iter().map(|v| v.to_array()).collect();
        let tets = vec![[0, 1, 2, 3]];
        let report = evaluate_raw(&nodes, &tets);
        assert_eq!(report.health, QualityHealth::Critical);
        assert_eq!(report.inverted_count, 1);
        assert_eq!(report.degenerate_count, 1);
        assert!(report.has_warnings());
        assert!(
            !report.warnings.iter().any(|w| w.contains("最大纵横比")),
            "inverted tet must not emit redundant Aspect Ratio warning: {:?}",
            report.warnings
        );
    }

    #[test]
    fn zero_volume_and_nan_inputs_do_not_panic() {
        // Coplanar zero-volume tet.
        let flat = evaluate_tet(
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(1.0, 1.0, 0.0),
        );
        assert!(flat.degenerate);
        assert!(!flat.inverted);
        assert_eq!(flat.skewness, 1.0);
        assert!(flat.aspect_ratio.is_infinite());
        assert_eq!(flat.scaled_jacobian, 0.0);

        // NaN input.
        let nan_q = evaluate_tet(
            DVec3::new(f64::NAN, 0.0, 0.0),
            DVec3::X,
            DVec3::Y,
            DVec3::Z,
        );
        assert!(nan_q.degenerate);
        assert_eq!(nan_q.skewness, 1.0);
        assert!(nan_q.aspect_ratio.is_infinite());
        assert_eq!(nan_q.scaled_jacobian, 0.0);

        // Empty mesh.
        let empty = evaluate_raw(&[], &[]);
        assert_eq!(empty.tet_count, 0);
        assert_eq!(empty.health, QualityHealth::Warning);
        assert!(!empty.warnings.is_empty());

        // Out-of-bounds vertex index.
        let oob = evaluate_raw(&[[0.0, 0.0, 0.0]], &[[0, 1, 2, 3]]);
        assert_eq!(oob.degenerate_count, 1);
        assert_eq!(oob.health, QualityHealth::Critical);
    }

    #[test]
    fn report_percentiles_histogram_worst_indices_and_health_levels() {
        let reg = ensure_positive_orientation(regular_tet());
        let mut nodes: Vec<[f64; 3]> = reg.iter().map(|v| v.to_array()).collect();
        // Add an extreme needle tet (triggers Critical).
        let base = nodes.len() as u32;
        let needle = ensure_positive_orientation([
            DVec3::new(10.0, 0.0, 0.0),
            DVec3::new(10.05, 0.0, 0.0),
            DVec3::new(10.0, 0.05, 0.0),
            DVec3::new(10.0, 0.0, 2.0),
        ]);
        nodes.extend(needle.iter().map(|v| v.to_array()));

        let tets = vec![[0, 1, 2, 3], [base, base + 1, base + 2, base + 3]];
        let report = evaluate_raw(&nodes, &tets);
        assert_eq!(report.tet_count, 2);
        assert_eq!(report.inverted_count, 0);
        assert_eq!(report.degenerate_count, 0);
        assert_eq!(report.health, QualityHealth::Critical);
        assert_eq!(report.worst_skewness_indices[0], 1);
        assert_eq!(report.worst_aspect_ratio_indices[0], 1);
        assert_eq!(report.worst_jacobian_indices[0], 1);

        let skew_sum: usize = report.skewness.histogram.iter().sum();
        let ar_sum: usize = report.aspect_ratio.histogram.iter().sum();
        let sj_sum: usize = report.scaled_jacobian.histogram.iter().sum();
        assert_eq!(skew_sum, 2);
        assert_eq!(ar_sum, 2);
        assert_eq!(sj_sum, 2);
        assert!(report.scaled_jacobian.p5 <= report.scaled_jacobian.p95);
        assert!(report.skewness.p5 <= report.skewness.p95);

        // Threshold filter selects only the needle tet (index 1).
        let bad_sj = report.filter_tets(QualityMetric::ScaledJacobian, 0.5, true);
        assert_eq!(bad_sj, vec![1]);
        assert_eq!(report.count_filtered_tets(QualityMetric::ScaledJacobian, 0.5, true), 1);
        let bad_skew = report.filter_tets(QualityMetric::Skewness, 0.5, false);
        assert_eq!(bad_skew, vec![1]);
        assert_eq!(report.count_filtered_tets(QualityMetric::Skewness, 0.5, false), 1);

        // Good mesh health check.
        let good_report = evaluate_raw(&nodes[..4], &[[0, 1, 2, 3]]);
        assert_eq!(good_report.health, QualityHealth::Good);
        assert!(!good_report.has_warnings());
    }

    #[test]
    fn moderate_stretched_tet_triggers_warning_not_critical() {
        let reg = ensure_positive_orientation(regular_tet());
        let mut nodes: Vec<[f64; 3]> = reg.iter().map(|v| v.to_array()).collect();
        let base = nodes.len() as u32;
        // Stretched slightly: SJ should be in (0, 0.2) or AR > 10 while skew < 0.95.
        let stretched = ensure_positive_orientation([
            DVec3::new(10.0, 0.0, 0.0),
            DVec3::new(11.0, 0.0, 0.0),
            DVec3::new(10.0, 1.0, 0.0),
            DVec3::new(10.0, 0.0, 0.2),
        ]);
        nodes.extend(stretched.iter().map(|v| v.to_array()));
        let report = evaluate_raw(&nodes, &[[0, 1, 2, 3], [base, base + 1, base + 2, base + 3]]);
        assert_eq!(report.health, QualityHealth::Warning);
        assert!(report.has_warnings());
    }

    #[test]
    fn viewport_scene_threshold_filter_emits_tet_faces_and_outer_wireframe() {
        let p = crate::model::Project::demo_cantilever_frf();
        let params = crate::model::evaluate_project_parameters(&p).0;
        let mesh = crate::mesh::generate_mesh(&p, &params).expect("default mesh");
        let report = evaluate_mesh(&mesh);

        // Full contour mode emits boundary faces.
        let full = build_quality_viewport_scene(
            &mesh,
            &report,
            QualityMetric::ScaledJacobian,
            false,
            0.2,
            true,
            true,
        );
        assert_eq!(full.tris.len(), mesh.boundary_faces.len());
        assert_eq!(full.wire.len(), mesh.edges.len());
        assert_eq!(full.count, mesh.tets.len());
        assert!(full.vmin < full.vmax);

        // Threshold filter capturing all tets emits 4 faces per tet (including interior).
        let filt = build_quality_viewport_scene(
            &mesh,
            &report,
            QualityMetric::ScaledJacobian,
            true,
            1.0,
            true,
            true,
        );
        assert_eq!(filt.count, mesh.tets.len());
        assert_eq!(filt.tris.len(), mesh.tets.len() * 4);
        assert_eq!(filt.wire.len(), mesh.edges.len());
    }

    #[test]
    fn shared_boundary_face_keeps_worse_quality_tet() {
        let mut p = crate::model::Project::demo_cantilever_frf();
        p.mesh.preset = crate::model::MeshPreset::Coarser;
        let params = crate::model::evaluate_project_parameters(&p).0;
        let mut mesh = (*crate::mesh::generate_mesh(&p, &params).expect("mesh")).clone();
        // Duplicate the first tet with a shared face by appending a sliver-like node
        // sharing boundary_faces[0].tri so two tets share that triangle.
        let bf0 = mesh.boundary_faces[0].tri;
        let new_ni = mesh.nodes.len() as u32;
        let pa = DVec3::from_array(mesh.nodes[bf0[0] as usize]);
        let pb = DVec3::from_array(mesh.nodes[bf0[1] as usize]);
        let pc = DVec3::from_array(mesh.nodes[bf0[2] as usize]);
        let n = (pb - pa).cross(pc - pa).normalize_or_zero();
        let apex = (pa + pb + pc) / 3.0 + n * 1e-4;
        mesh.nodes.push(apex.to_array());
        mesh.tets.push([bf0[0], bf0[1], bf0[2], new_ni]);
        let bad_idx = mesh.tets.len() - 1;
        let report = evaluate_mesh(&mesh);

        let scene = build_quality_viewport_scene(
            &mesh,
            &report,
            QualityMetric::ScaledJacobian,
            false,
            0.2,
            true,
            false,
        );
        let expected = report.per_tet[bad_idx].scaled_jacobian as f32;
        let got = scene.tris[0].scalar[0];
        assert!(
            (got - expected).abs() < 1e-4,
            "shared face should keep worse tet SJ={expected}, got {got}"
        );
    }
}
