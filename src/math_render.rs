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
            let (shapes, rect) =
                latex_to_shapes(&colored, font, &EguiOptions::new(), Pos2::ZERO, scale)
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

    #[test]
    fn builtin_equation_latex_renders() {
        for eq in EQUATIONS {
            let font = match math_font() {
                Ok(f) => f,
                Err(e) => panic!("font load failed: {e}"),
            };
            let (shapes, rect) = match latex_to_shapes(eq, font, &EguiOptions::new(), Pos2::ZERO, 14.0) {
                Ok(r) => r,
                Err(e) => panic!("LaTeX `{eq}` failed: {e}"),
            };
            assert!(!shapes.is_empty(), "LaTeX `{eq}` produced no shapes");
            assert!(rect.size().x > 0.0, "LaTeX `{eq}` has empty width");
        }
    }
}
