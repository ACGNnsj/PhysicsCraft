//! LaTeX math rendering via latex-rust (egui backend) with a bounded shape
//! cache, theme-aware colouring and graceful fallback to plain text.

use std::collections::HashMap;
use std::sync::OnceLock;

use eframe::egui::{self, Color32, Pos2, Sense, Shape, Vec2};
use latex_rust::{latex_to_shapes, EguiOptions, MathFont};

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

/// Cache rendered shapes per (latex, scale, colour); cleared wholesale when it
/// grows past `MAX_ENTRIES` so a dynamic-formula preview cannot grow forever.
#[derive(Default)]
pub struct MathCache {
    entries: HashMap<CacheKey, Result<(Vec<Shape>, Vec2), String>>,
}

const MAX_ENTRIES: usize = 128;

impl MathCache {
    /// Render one LaTeX formula at `scale` pt in `color`, or fall back to a
    /// monospace label carrying the reason in its tooltip.
    pub fn render_equation(&mut self, ui: &mut egui::Ui, latex: &str, scale: f32, color: Color32) {
        if self.entries.len() > MAX_ENTRIES {
            self.entries.clear();
        }
        let key = CacheKey {
            latex: latex.to_owned(),
            scale_bits: scale.to_bits(),
            color: color.to_array(),
        };
        let entry = self.entries.entry(key).or_insert_with(|| {
            let font = math_font()?;
            let hex = format!("{:02X}{:02X}{:02X}", color.r(), color.g(), color.b());
            let colored = format!(r"\color[HTML]{{{hex}}}{{{latex}}}");
            // `scale` is the target body font size in egui points; the last
            // argument of `latex_to_shapes` is an EM multiplier, so the EM size
            // has to be `scale` / 10 pt to get that on-screen size.
            let em = scale / 10.0;
            let (shapes, rect) =
                latex_to_shapes(&colored, font, &EguiOptions::new(), Pos2::ZERO, em)
                    .map_err(|e| e.to_string())?;
            Ok((shapes, rect.size()))
        });

        match entry {
            Ok((shapes, size)) => {
                let (rect, _) = ui.allocate_exact_size(*size, Sense::hover());
                let offset = rect.min.to_vec2();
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

/// A framed, horizontally scrollable display block for one formula — the
/// COMSOL-style equation presentation area.
pub fn equation_box(
    ui: &mut egui::Ui,
    cache: &mut MathCache,
    latex: &str,
    scale: f32,
    color: Color32,
    bg: Color32,
    stroke: Color32,
) {
    egui::Frame::new()
        .fill(bg)
        .stroke(egui::Stroke::new(1.0, stroke))
        .corner_radius(egui::CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(10, 6))
        .show(ui, |ui| {
            egui::ScrollArea::horizontal()
                .id_salt(format!("math_scroll_{latex}"))
                .show(ui, |ui| {
                    cache.render_equation(ui, latex, scale, color);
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
        let colored = format!(r"\color[HTML]{{202020}}{{{eq}}}");
        let em = scale / 10.0;
        let (_, rect) = latex_to_shapes(&colored, font, &EguiOptions::new(), Pos2::ZERO, em)
            .unwrap_or_else(|e| panic!("LaTeX `{eq}` failed at {scale} pt: {e}"));
        rect.size()
    }

    #[test]
    fn builtin_equation_latex_renders() {
        for eq in EQUATIONS {
            let font = math_font().expect("font");
            let (shapes, rect) = latex_to_shapes(eq, font, &EguiOptions::new(), Pos2::ZERO, 1.4)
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
        assert!(large.x > small.x * 1.7, "{large:?} vs {small:?}");
        assert!(small.x > 5.0 && small.x < 80.0, "{small:?}");
        assert!(small.y > 0.5 && small.y < 60.0, "{small:?}");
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
            let w_max = 1400.0;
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
}
