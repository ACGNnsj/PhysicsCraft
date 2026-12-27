//! Colour palettes, egui visuals and typography for the dark/light themes.

use eframe::egui::{
    self, Color32, CornerRadius, FontFamily, FontId, Shadow, Stroke, TextStyle, Theme,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThemeMode {
    Dark,
    Light,
}

impl ThemeMode {
    pub fn label(self) -> &'static str {
        match self {
            ThemeMode::Dark => "深色",
            ThemeMode::Light => "浅色",
        }
    }

    pub fn toggled(self) -> Self {
        match self {
            ThemeMode::Dark => ThemeMode::Light,
            ThemeMode::Light => ThemeMode::Dark,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Palette {
    pub dark: bool,
    pub window_bg: Color32,
    pub ribbon_bg: Color32,
    pub ribbon_tab_bg: Color32,
    pub panel_bg: Color32,
    pub panel_alt: Color32,
    pub card_bg: Color32,
    pub input_bg: Color32,
    pub stroke: Color32,
    pub stroke_strong: Color32,
    pub text: Color32,
    pub text_muted: Color32,
    pub text_faint: Color32,
    pub accent: Color32,
    pub accent_hover: Color32,
    /// Deeper shade for filled primary buttons (keeps white label contrast
    /// while `accent` stays the real COMSOL #1291F3 highlight blue).
    pub accent_strong: Color32,
    pub accent_strong_hover: Color32,
    pub accent_text: Color32,
    pub accent_dim: Color32,
    pub selection_bg: Color32,
    pub hover_bg: Color32,
    pub success: Color32,
    pub warning: Color32,
    pub error: Color32,
    pub highlight: Color32,
    /// Category/theme hues from `data/colors/COMSOL.txt` (Blue high hue,
    /// Yellow low/high hue, Red high hue, Green high hue, Turquoise) and tones
    /// sampled from `data/icons/{plottypes,graphics,mesh,study}`.
    pub cat_blue: Color32,
    pub cat_orange: Color32,
    pub cat_amber: Color32,
    pub cat_red: Color32,
    pub cat_green: Color32,
    pub cat_cyan: Color32,
    pub cat_purple: Color32,
    pub cat_gray: Color32,
    pub viewport_bg: [f32; 4],
    pub wire_color: [f32; 4],
    pub dock_tab_bg: Color32,
    pub dock_tab_active: Color32,
    pub log_info: Color32,
    pub log_warn: Color32,
    pub log_error: Color32,
    pub log_success: Color32,
    pub axis_x: Color32,
    pub axis_y: Color32,
    pub axis_z: Color32,
    pub overlay_bg: Color32,
    pub overlay_stroke: Color32,
}

impl Palette {
    pub fn dark() -> Self {
        Self {
            dark: true,
            // Dark neutrals (#171719 / #252527 / #313134 / #484849).
            window_bg: Color32::from_rgb(23, 23, 25),
            ribbon_bg: Color32::from_rgb(37, 37, 39),
            ribbon_tab_bg: Color32::from_rgb(27, 27, 29),
            panel_bg: Color32::from_rgb(33, 33, 35),
            panel_alt: Color32::from_rgb(43, 43, 46),
            card_bg: Color32::from_rgb(38, 38, 40),
            input_bg: Color32::from_rgb(23, 23, 25),
            stroke: Color32::from_rgb(49, 49, 52),
            stroke_strong: Color32::from_rgb(72, 72, 73),
            text: Color32::from_rgb(240, 240, 240),
            text_muted: Color32::from_rgb(175, 175, 177),
            text_faint: Color32::from_rgb(132, 133, 137),
            accent: Color32::from_rgb(18, 145, 243),
            accent_hover: Color32::from_rgb(58, 165, 246),
            accent_strong: Color32::from_rgb(12, 116, 201),
            accent_strong_hover: Color32::from_rgb(18, 145, 243),
            accent_text: Color32::from_rgb(255, 255, 255),
            accent_dim: Color32::from_rgba_unmultiplied(18, 145, 243, 0x33),
            selection_bg: Color32::from_rgb(43, 87, 154),
            hover_bg: Color32::from_rgb(47, 47, 51),
            success: Color32::from_rgb(23, 170, 143),
            warning: Color32::from_rgb(243, 195, 59),
            error: Color32::from_rgb(255, 90, 100),
            highlight: Color32::from_rgb(234, 150, 41),
            cat_blue: Color32::from_rgb(54, 140, 203),
            cat_orange: Color32::from_rgb(242, 101, 34),
            cat_amber: Color32::from_rgb(253, 185, 19),
            cat_red: Color32::from_rgb(218, 57, 116),
            cat_green: Color32::from_rgb(112, 175, 26),
            cat_cyan: Color32::from_rgb(64, 180, 210),
            cat_purple: Color32::from_rgb(201, 123, 194),
            cat_gray: Color32::from_rgb(160, 165, 170),
            viewport_bg: [0.090, 0.090, 0.098, 1.0],
            wire_color: [0.88, 0.93, 1.0, 0.34],
            dock_tab_bg: Color32::from_rgb(37, 37, 39),
            dock_tab_active: Color32::from_rgb(49, 49, 52),
            log_info: Color32::from_rgb(216, 216, 218),
            log_warn: Color32::from_rgb(243, 195, 59),
            log_error: Color32::from_rgb(255, 107, 115),
            log_success: Color32::from_rgb(47, 196, 166),
            axis_x: Color32::from_rgb(255, 99, 99),
            axis_y: Color32::from_rgb(88, 206, 120),
            axis_z: Color32::from_rgb(86, 156, 255),
            overlay_bg: Color32::from_rgba_unmultiplied(23, 23, 25, 228),
            overlay_stroke: Color32::from_rgba_unmultiplied(163, 174, 185, 120),
        }
    }

    pub fn light() -> Self {
        Self {
            dark: false,
            // Light neutrals (#FEFEFE / #FAFBFE / #F0F0F1 / #EFF1F2 / #F5F5F5);
            // borders #D0D6DB and #A3AEB9; text #212121 / #575757 / #848589.
            window_bg: Color32::from_rgb(239, 241, 242),
            ribbon_bg: Color32::from_rgb(250, 251, 254),
            ribbon_tab_bg: Color32::from_rgb(240, 240, 241),
            panel_bg: Color32::from_rgb(254, 254, 254),
            panel_alt: Color32::from_rgb(245, 245, 245),
            card_bg: Color32::from_rgb(250, 251, 254),
            input_bg: Color32::from_rgb(255, 255, 255),
            stroke: Color32::from_rgb(208, 214, 219),
            stroke_strong: Color32::from_rgb(163, 174, 185),
            text: Color32::from_rgb(33, 33, 33),
            text_muted: Color32::from_rgb(87, 87, 87),
            text_faint: Color32::from_rgb(132, 133, 137),
            accent: Color32::from_rgb(18, 145, 243),
            accent_hover: Color32::from_rgb(58, 165, 246),
            accent_strong: Color32::from_rgb(12, 116, 201),
            accent_strong_hover: Color32::from_rgb(18, 145, 243),
            accent_text: Color32::from_rgb(255, 255, 255),
            accent_dim: Color32::from_rgba_unmultiplied(18, 145, 243, 0x33),
            selection_bg: Color32::from_rgb(223, 233, 245),
            hover_bg: Color32::from_rgb(239, 241, 242),
            success: Color32::from_rgb(23, 170, 143),
            warning: Color32::from_rgb(198, 146, 0),
            error: Color32::from_rgb(216, 31, 42),
            highlight: Color32::from_rgb(234, 150, 41),
            cat_blue: Color32::from_rgb(54, 140, 203),
            cat_orange: Color32::from_rgb(242, 101, 34),
            cat_amber: Color32::from_rgb(240, 144, 0),
            cat_red: Color32::from_rgb(191, 36, 94),
            cat_green: Color32::from_rgb(112, 175, 26),
            cat_cyan: Color32::from_rgb(32, 144, 176),
            cat_purple: Color32::from_rgb(176, 80, 160),
            cat_gray: Color32::from_rgb(128, 128, 128),
            // COMSOL light Graphics backdrop: #F7FAFF top → #E7F3FF bottom
            // (sampled from comsol_ref_environment.18.02.05.png).
            viewport_bg: [0.906, 0.953, 1.0, 1.0],
            wire_color: [0.10, 0.14, 0.20, 0.42],
            dock_tab_bg: Color32::from_rgb(240, 240, 241),
            dock_tab_active: Color32::from_rgb(250, 251, 254),
            log_info: Color32::from_rgb(49, 49, 52),
            log_warn: Color32::from_rgb(154, 115, 0),
            log_error: Color32::from_rgb(216, 31, 42),
            log_success: Color32::from_rgb(18, 138, 116),
            axis_x: Color32::from_rgb(222, 58, 58),
            axis_y: Color32::from_rgb(28, 158, 80),
            axis_z: Color32::from_rgb(40, 112, 226),
            overlay_bg: Color32::from_rgba_unmultiplied(254, 254, 254, 232),
            overlay_stroke: Color32::from_rgba_unmultiplied(120, 135, 155, 130),
        }
    }

    /// Hue of a real COMSOL 16/32 px icon — see `widgets::icon_hue`.
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Dark => Self::dark(),
            ThemeMode::Light => Self::light(),
        }
    }
}

pub fn apply_theme(ctx: &egui::Context, mode: ThemeMode) -> Palette {
    let p = Palette::for_mode(mode);
    let mut v = if p.dark { egui::Visuals::dark() } else { egui::Visuals::light() };
    v.override_text_color = Some(p.text);
    v.panel_fill = p.panel_bg;
    v.window_fill = p.panel_bg;
    v.window_stroke = Stroke::new(1.0, p.stroke_strong);
    v.window_corner_radius = CornerRadius::same(8);
    v.menu_corner_radius = CornerRadius::same(8);
    v.extreme_bg_color = p.input_bg;
    v.faint_bg_color = p.panel_alt;
    v.code_bg_color = p.input_bg;
    v.selection.bg_fill = p.selection_bg;
    v.selection.stroke = Stroke::new(1.0, p.accent);
    v.hyperlink_color = p.accent;
    v.warn_fg_color = p.warning;
    v.error_fg_color = p.error;
    v.window_shadow = Shadow {
        offset: [0, 6],
        blur: 22,
        spread: 0,
        color: Color32::from_black_alpha(if p.dark { 120 } else { 50 }),
    };
    v.popup_shadow = Shadow {
        offset: [0, 4],
        blur: 16,
        spread: 0,
        color: Color32::from_black_alpha(if p.dark { 110 } else { 45 }),
    };
    v.widgets.noninteractive.bg_fill = p.panel_bg;
    v.widgets.noninteractive.weak_bg_fill = p.panel_bg;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.stroke);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.text);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(5);
    v.widgets.inactive.bg_fill = p.input_bg;
    v.widgets.inactive.weak_bg_fill = p.panel_alt;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, p.stroke);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, p.text);
    v.widgets.inactive.corner_radius = CornerRadius::same(5);
    v.widgets.hovered.bg_fill = p.hover_bg;
    v.widgets.hovered.weak_bg_fill = p.hover_bg;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, p.accent);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, p.text);
    v.widgets.hovered.corner_radius = CornerRadius::same(5);
    v.widgets.active.bg_fill = p.selection_bg;
    v.widgets.active.weak_bg_fill = p.selection_bg;
    v.widgets.active.bg_stroke = Stroke::new(1.0, p.accent);
    v.widgets.active.fg_stroke = Stroke::new(1.0, p.text);
    v.widgets.active.corner_radius = CornerRadius::same(5);
    v.widgets.open.bg_fill = p.input_bg;
    v.widgets.open.weak_bg_fill = p.panel_alt;
    v.widgets.open.bg_stroke = Stroke::new(1.0, p.accent);
    v.widgets.open.fg_stroke = Stroke::new(1.0, p.text);
    v.widgets.open.corner_radius = CornerRadius::same(5);
    let theme = if p.dark { Theme::Dark } else { Theme::Light };
    ctx.set_theme(if p.dark { egui::ThemePreference::Dark } else { egui::ThemePreference::Light });
    ctx.set_visuals_of(theme, v);

    ctx.all_styles_mut(|style| {
        style.text_styles = [
            (TextStyle::Heading, FontId::new(18.0, FontFamily::Proportional)),
            (TextStyle::Body, FontId::new(14.0, FontFamily::Proportional)),
            (TextStyle::Button, FontId::new(14.0, FontFamily::Proportional)),
            (TextStyle::Small, FontId::new(12.0, FontFamily::Proportional)),
            (TextStyle::Monospace, FontId::new(12.5, FontFamily::Monospace)),
        ]
        .into();
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.interact_size = egui::vec2(36.0, 24.0);
        style.spacing.window_margin = egui::Margin::same(12);
        style.spacing.menu_margin = egui::Margin::same(8);
        style.spacing.combo_width = 130.0;
        style.spacing.scroll.bar_width = 7.0;
        style.spacing.scroll.floating = true;
        style.spacing.scroll.floating_width = 5.0;
        style.spacing.scroll.foreground_color = false;
        style.spacing.scroll.dormant_background_opacity = 0.0;
        style.spacing.scroll.active_background_opacity = 0.12;
        style.spacing.scroll.dormant_handle_opacity = 0.32;
        style.spacing.scroll.active_handle_opacity = 0.55;
        style.spacing.scroll.interact_handle_opacity = 0.75;
    });
    p
}
