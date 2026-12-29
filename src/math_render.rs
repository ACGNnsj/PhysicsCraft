//! LaTeX math rendering via latex-rust (egui backend) with a bounded shape
//! cache, responsive panel-width scaling, theme-aware colouring and graceful
//! fallback to plain text.

use std::collections::HashMap;
use std::sync::OnceLock;

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Shape, Vec2};
use latex_rust::{latex_to_shapes, Color, Dim, EguiOptions, MathFont};

/// Minimum readable point size when shrinking a wide equation to fit a narrow panel.
const MIN_EQUATION_PT: f32 = 9.0;

/// Quantize adaptive font sizes to 0.25 pt steps so window resizing stays cache-friendly.
const SCALE_QUANT_STEP: f32 = 0.25;

/// The embedded STIX Two Math font is parsed once per process.
static MATH_FONT: OnceLock<Result<MathFont, String>> = OnceLock::new();

fn math_font() -> Result<&'static MathFont, String> {
    MATH_FONT
        .get_or_init(|| MathFont::stix_two_math().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(Clone::clone)
}

/// The shared math font, for tests outside this module.
#[cfg(test)]
pub(crate) fn test_font() -> &'static MathFont {
    math_font().expect("math font")
}

#[derive(Hash, PartialEq, Eq)]
struct CacheKey {
    latex: String,
    scale_bits: u32,
    color: [u8; 4],
}

/// Cache rendered shapes and layout bounds per (latex, point size, colour);
/// cleared wholesale when it grows past `MAX_ENTRIES` so a dynamic-formula
/// preview cannot grow forever.
#[derive(Default)]
pub struct MathCache {
    entries: HashMap<CacheKey, Result<(Vec<Shape>, Rect), String>>,
}

const MAX_ENTRIES: usize = 192;

fn build_egui_options(pt_size: f32, color: Color32) -> EguiOptions {
    let clamped = if pt_size.is_finite() && pt_size > 0.5 {
        pt_size
    } else {
        12.0
    };
    let mut opts = EguiOptions::new();
    opts.font_size_pt = Dim::from_ieee32_bits(clamped.to_bits());
    opts.color = Color::rgb(color.r(), color.g(), color.b());
    opts
}

/// Compute a quantized adaptive point size so an equation of `natural_width`
/// fits `max_width` on any screen resolution (1080p, 1440p, 2880x1800, 4K),
/// falling back to horizontal scrolling only below `MIN_EQUATION_PT`.
pub fn fit_scale_to_width(requested_pt: f32, natural_width: f32, max_width: f32) -> f32 {
    if !requested_pt.is_finite() || requested_pt <= 0.5 {
        return 12.0;
    }
    if !natural_width.is_finite()
        || !max_width.is_finite()
        || natural_width <= 0.0
        || max_width <= 0.0
        || natural_width <= max_width
    {
        return requested_pt;
    }
    let min_pt = MIN_EQUATION_PT.min(requested_pt);
    let raw = (requested_pt * (max_width / natural_width)).clamp(min_pt, requested_pt);
    ((raw / SCALE_QUANT_STEP).floor() * SCALE_QUANT_STEP).clamp(min_pt, requested_pt)
}

impl MathCache {
    fn get_or_render(
        &mut self,
        latex: &str,
        pt_size: f32,
        color: Color32,
    ) -> Result<&(Vec<Shape>, Rect), String> {
        if self.entries.len() > MAX_ENTRIES {
            self.entries.clear();
        }
        let key = CacheKey {
            latex: latex.to_owned(),
            scale_bits: pt_size.to_bits(),
            color: color.to_array(),
        };
        let entry = self.entries.entry(key).or_insert_with(|| {
            let font = math_font()?;
            let opts = build_egui_options(pt_size, color);
            // egui's Painter coordinates are in logical points (egui applies
            // `pixels_per_point` itself during tessellation), so we pass `1.0`
            // here and control physical size strictly via `opts.font_size_pt`.
            latex_to_shapes(latex, font, &opts, Pos2::ZERO, 1.0).map_err(|e| e.to_string())
        });
        entry.as_ref().map_err(Clone::clone)
    }

    /// Render one LaTeX formula at `scale` pt in `color`, or fall back to a
    /// monospace label carrying the reason in its tooltip.
    pub fn render_equation(&mut self, ui: &mut egui::Ui, latex: &str, scale: f32, color: Color32) {
        match self.get_or_render(latex, scale, color) {
            Ok((shapes, bounds)) => {
                let (rect, _) = ui.allocate_exact_size(bounds.size(), Sense::hover());
                let offset = rect.min - bounds.min;
                let shifted: Vec<Shape> = shapes
                    .iter()
                    .cloned()
                    .map(|mut s| {
                        s.translate(offset);
                        s
                    })
                    .collect();
                ui.painter().extend(shifted);
            }
            Err(err) => {
                ui.label(
                    egui::RichText::new(latex)
                        .font(egui::FontId::monospace(12.0))
                        .color(color),
                )
                .on_hover_text(format!("LaTeX 渲染回退: {err}"));
            }
        }
    }
}

/// A framed, resolution-adaptive display block for one formula — the
/// COMSOL-style equation presentation area. Automatically scales down wide
/// equations to fit narrower viewports/panels and enables horizontal scrolling
/// only if the equation still exceeds the box at the minimum readable size.
pub fn equation_box(
    ui: &mut egui::Ui,
    cache: &mut MathCache,
    latex: &str,
    scale: f32,
    color: Color32,
    bg: Color32,
    stroke: Color32,
) {
    let raw_inner = ui.available_width() - 22.0;
    let bounded_inner = (raw_inner.is_finite() && raw_inner > 0.0).then_some(raw_inner);
    let mut effective_scale = match (bounded_inner, cache.get_or_render(latex, scale, color)) {
        (Some(max_w), Ok((_, bounds))) => fit_scale_to_width(scale, bounds.width(), max_w),
        _ => scale,
    };
    // Fraction layouts include fixed horizontal padding that does not scale
    // strictly linearly with font size; re-measure and step down if still wide.
    if let Some(max_w) = bounded_inner {
        let min_pt = MIN_EQUATION_PT.min(scale);
        for _ in 0..4 {
            if effective_scale <= min_pt {
                break;
            }
            let Ok((_, bounds)) = cache.get_or_render(latex, effective_scale, color) else {
                break;
            };
            if bounds.width() <= max_w {
                break;
            }
            effective_scale = (effective_scale - SCALE_QUANT_STEP).max(min_pt);
        }
    }

    egui::Frame::new()
        .fill(bg)
        .stroke(egui::Stroke::new(1.0, stroke))
        .corner_radius(egui::CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(10, 6))
        .show(ui, |ui| {
            if let Some(min_w) = bounded_inner {
                ui.set_min_width(min_w);
            }
            egui::ScrollArea::horizontal()
                .id_salt(format!("math_scroll_{latex}"))
                .show(ui, |ui| {
                    cache.render_equation(ui, latex, effective_scale, color);
                });
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    const EQUATIONS: &[&str] = &[
        r"-\nabla \cdot (k \nabla T) = Q(x, y, z)",
        r"\int_{\Omega} k \nabla T \cdot \nabla v \,\mathrm{d}\Omega = \int_{\Omega} Q v \,\mathrm{d}\Omega + \int_{\partial\Omega} q_n v \,\mathrm{d}S",
        r"-\nabla \cdot (\varepsilon_0 \varepsilon_r \nabla V) = \rho(x, y, z)",
        r"\int_{\Omega} \varepsilon_0 \varepsilon_r \nabla V \cdot \nabla v \,\mathrm{d}\Omega = \int_{\Omega} \rho v \,\mathrm{d}\Omega + \int_{\partial\Omega} D_n v \,\mathrm{d}S",
        r"-\mathbf{n}\cdot(-k\nabla T) = h(T_{\mathrm{ext}} - T)",
        r"V = V_0",
        r"T = T_{\mathrm{base}}",
    ];

    /// Render one equation at `scale` pt the same way the UI does and return
    /// the allocated size, so a bad scale cannot slip through.
    fn render_size(eq: &str, scale: f32) -> Vec2 {
        let font = math_font().expect("font");
        let opts = build_egui_options(scale, Color32::from_rgb(0x20, 0x20, 0x20));
        let (_, rect) = latex_to_shapes(eq, font, &opts, Pos2::ZERO, 1.0)
            .unwrap_or_else(|e| panic!("LaTeX `{eq}` failed at {scale} pt: {e}"));
        rect.size()
    }

    #[test]
    fn builtin_equation_latex_renders() {
        for eq in EQUATIONS {
            let font = math_font().expect("font");
            let opts = build_egui_options(14.0, Color32::BLACK);
            let (shapes, rect) = latex_to_shapes(eq, font, &opts, Pos2::ZERO, 1.0)
                .unwrap_or_else(|e| panic!("LaTeX `{eq}` failed: {e}"));
            assert!(!shapes.is_empty(), "LaTeX `{eq}` produced no shapes");
            assert!(rect.size().x > 0.0, "LaTeX `{eq}` has empty width");
        }
    }

    /// A rendered formula's allocated size must track the requested point size
    /// (doubling it roughly doubles the width) and stay near body-text height
    /// instead of ballooning.
    #[test]
    fn rendered_size_tracks_requested_pt_size() {
        let small = render_size(r"\frac{a}{b} + c", 12.0);
        let large = render_size(r"\frac{a}{b} + c", 24.0);
        assert!(large.x > small.x * 1.8 && large.x < small.x * 2.2, "{large:?} vs {small:?}");
        assert!(small.x > 5.0 && small.x < 60.0, "{small:?}");
        assert!(small.y > 0.5 && small.y < 45.0, "{small:?}");
    }

    /// Every equation shown in the settings panel must fit a sane box at the
    /// point size the UI asks for: no balloon-sized glyph, no empty or
    /// sub-pixel allocation.
    #[test]
    fn builtin_equations_fit_panel_at_ui_scale() {
        for (eq, scale) in [
            (EQUATIONS[0], 14.0),
            (EQUATIONS[1], 14.0),
            (EQUATIONS[2], 14.0),
            (EQUATIONS[3], 14.0),
            (EQUATIONS[4], 14.0),
            (EQUATIONS[5], 12.5),
            (EQUATIONS[6], 12.5),
        ] {
            let size = render_size(eq, scale);
            let h_max = scale * 3.5;
            let w_max = 1000.0;
            assert!(
                size.y > 0.5 && size.y < h_max,
                "{eq} at {scale} pt: height {} outside 0.5..{h_max}",
                size.y
            );
            assert!(
                size.x > 0.5 && size.x < w_max,
                "{eq} at {scale} pt: width {} outside 0.5..{w_max}",
                size.x
            );
        }
    }

    /// Responsive scaling must preserve full requested size on wide displays
    /// (e.g. 2880x1800), shrink proportionally on narrower displays (e.g. 1080p),
    /// and never shrink below `MIN_EQUATION_PT`.
    #[test]
    fn responsive_scale_adapts_across_resolutions() {
        let wide_eq = EQUATIONS[1];
        let nat = render_size(wide_eq, 14.0);
        // Wide panel fits at requested size without shrinking.
        assert_eq!(fit_scale_to_width(14.0, nat.x, nat.x + 40.0), 14.0);
        // Medium panel shrinks proportionally so the rendered width fits.
        let medium_w = nat.x * 0.78;
        let scaled = fit_scale_to_width(14.0, nat.x, medium_w);
        assert!(scaled < 14.0 && scaled >= MIN_EQUATION_PT, "scaled={scaled}");
        let shrunk = render_size(wide_eq, scaled);
        assert!(
            shrunk.x <= medium_w + 1.0,
            "shrunk width {} should fit medium panel {medium_w}",
            shrunk.x
        );
        // Very narrow panel clamps at MIN_EQUATION_PT (scroll area handles remainder).
        assert_eq!(fit_scale_to_width(14.0, nat.x, 80.0), MIN_EQUATION_PT);
    }
}
