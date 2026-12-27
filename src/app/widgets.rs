//! Shared UI helpers: vector-drawn icons, ribbon buttons, cards and badges.

use crate::theme::Palette;
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Response, Sense, Shape, Stroke,
    StrokeKind, Ui, Vec2,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    New,
    Open,
    Save,
    Demo,
    Cube,
    Cylinder,
    Sphere,
    Import,
    Mesh,
    Solve,
    Stop,
    Reset,
    Theme,
    Wireframe,
    Layout,
    Sigma,
    Material,
    Library,
    Heat,
    Bolt,
    Study,
    Sweep,
    Results,
    Surface,
    Slice,
    Probe,
    Curve,
    Export,
    Job,
    External,
    Folder,
    Component,
    Boundary,
    Add,
    Delete,
    Check,
    Info,
    Help,
    Colorbar,
    ProbePoint,
    Search,
    ExpandAll,
    CollapseAll,
    CmapViridis,
    CmapRainbow,
    CmapJet,
}

/// Same hue with a new alpha (0..=255), handy for soft icon fills.
pub fn with_alpha(color: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha)
}

/// Neutral grey used for the axis / cube-edge strokes inside COMSOL-style
/// glyphs (`mesh`, `study`, `plottypes` and `graphics` icon sets).
const ICON_GREY: Color32 = Color32::from_rgb(128, 128, 128);

/// Real COMSOL category hue for an icon — from `data/colors/COMSOL.txt`
/// (Blue high hue, Yellow low/high hue, Red high hue, Green high hue,
/// Turquoise) and tones sampled from `data/icons/{plottypes,graphics,mesh,study}`.
/// Ribbon and tree icons keep this colour; `None` falls back to the
/// button foreground.
pub fn category_color(icon: Icon, pal: &Palette) -> Option<Color32> {
    Some(match icon {
        Icon::Cube | Icon::Cylinder | Icon::Sphere | Icon::Import | Icon::Component => pal.cat_orange,
        Icon::Material | Icon::Library | Icon::Demo | Icon::Heat => pal.cat_amber,
        Icon::Bolt | Icon::Sigma | Icon::New | Icon::Save | Icon::Open | Icon::Folder => pal.cat_blue,
        Icon::Mesh => pal.cat_gray,
        Icon::Study | Icon::Sweep | Icon::Solve => pal.cat_cyan,
        Icon::Results | Icon::Surface | Icon::Slice | Icon::Curve | Icon::Probe | Icon::Colorbar
        | Icon::CmapViridis | Icon::CmapRainbow | Icon::CmapJet => pal.cat_purple,
        _ => return None,
    })
}

/// Draw a small line-art icon centred at `center`, fitting roughly `size` px.
/// Icons share one visual language: 1.7–2.1 px strokes, occasional soft
/// translucent fills and rounded joins, so the whole ribbon reads as a set.
pub fn draw_icon(painter: &egui::Painter, center: Pos2, size: f32, icon: Icon, color: Color32) {
    let s = size;
    let c = center;
    let w = (s * 0.09).clamp(1.35, 2.15);
    let stroke = Stroke::new(w, color);
    let thin = Stroke::new((w * 0.72).max(1.0), with_alpha(color, 190));
    let soft = with_alpha(color, 34);
    let softer = with_alpha(color, 20);
    let p = |x: f32, y: f32| Pos2::new(c.x + x * s, c.y + y * s);
    match icon {
        Icon::New => {
            let r = Rect::from_center_size(c, Vec2::new(s * 0.62, s * 0.78));
            painter.rect_stroke(r, 2.0, stroke, StrokeKind::Middle);
            painter.line_segment([p(0.0, -0.18), p(0.0, 0.18)], stroke);
            painter.line_segment([p(-0.16, 0.0), p(0.16, 0.0)], stroke);
        }
        Icon::Open | Icon::Folder => {
            let pts = vec![p(-0.42, -0.28), p(-0.1, -0.28), p(0.0, -0.16), p(0.42, -0.16), p(0.42, 0.32), p(-0.42, 0.32)];
            painter.add(Shape::closed_line(pts, stroke));
            painter.line_segment([p(-0.42, -0.08), p(0.42, -0.08)], thin);
        }
        Icon::Save => {
            let r = Rect::from_center_size(c, Vec2::new(s * 0.74, s * 0.74));
            painter.rect_stroke(r, 2.0, stroke, StrokeKind::Middle);
            let top = Rect::from_center_size(p(0.0, -0.2), Vec2::new(s * 0.36, s * 0.22));
            painter.rect_stroke(top, 1.0, thin, StrokeKind::Middle);
            let bottom = Rect::from_center_size(p(0.0, 0.18), Vec2::new(s * 0.46, s * 0.26));
            painter.rect_stroke(bottom, 1.0, thin, StrokeKind::Middle);
        }
        Icon::Demo | Icon::Cube | Icon::Component => {
            let top = vec![p(0.0, -0.45), p(0.4, -0.22), p(0.0, 0.0), p(-0.4, -0.22)];
            let left = vec![p(-0.4, -0.22), p(0.0, 0.0), p(0.0, 0.45), p(-0.4, 0.22)];
            let right = vec![p(0.4, -0.22), p(0.0, 0.0), p(0.0, 0.45), p(0.4, 0.22)];
            painter.add(Shape::convex_polygon(top, soft, Stroke::NONE));
            painter.add(Shape::convex_polygon(left, softer, Stroke::NONE));
            painter.add(Shape::convex_polygon(right, soft, Stroke::NONE));
            let hex = vec![p(0.0, -0.45), p(0.4, -0.22), p(0.4, 0.22), p(0.0, 0.45), p(-0.4, 0.22), p(-0.4, -0.22)];
            painter.add(Shape::closed_line(hex, stroke));
            painter.line_segment([p(0.0, -0.45), p(0.0, 0.0)], thin);
            painter.line_segment([p(-0.4, -0.22), p(0.0, 0.0)], thin);
            painter.line_segment([p(0.4, -0.22), p(0.0, 0.0)], thin);
            painter.line_segment([p(0.0, 0.0), p(0.0, 0.45)], thin);
            if icon == Icon::Demo {
                let star = p(0.37, -0.39);
                painter.line_segment([Pos2::new(star.x - 0.12 * s, star.y), Pos2::new(star.x + 0.12 * s, star.y)], stroke);
                painter.line_segment([Pos2::new(star.x, star.y - 0.12 * s), Pos2::new(star.x, star.y + 0.12 * s)], stroke);
                painter.line_segment([Pos2::new(star.x - 0.07 * s, star.y - 0.07 * s), Pos2::new(star.x + 0.07 * s, star.y + 0.07 * s)], thin);
                painter.line_segment([Pos2::new(star.x - 0.07 * s, star.y + 0.07 * s), Pos2::new(star.x + 0.07 * s, star.y - 0.07 * s)], thin);
            }
            if icon == Icon::Component {
                painter.circle_filled(p(0.4, -0.36), s * 0.11, color);
                painter.circle_stroke(p(0.4, -0.36), s * 0.11, Stroke::new(1.2, Color32::TRANSPARENT));
            }
        }
        Icon::Cylinder => {
            // COMSOL `geometry/cylinder`: horizontal cylinder, orange outline
            // and a light-grey body.
            let lc = p(-0.26, 0.0);
            let rc = p(0.24, 0.0);
            let rad = Vec2::new(s * 0.13, s * 0.32);
            painter.rect_filled(Rect::from_min_max(p(-0.26, -0.32), p(0.24, 0.32)), 0.0, soft);
            painter.add(Shape::ellipse_filled(rc, rad, soft));
            let body = vec![p(-0.26, -0.32), p(0.24, -0.32), p(0.24, 0.32), p(-0.26, 0.32)];
            painter.add(Shape::line(body, stroke));
            painter.add(Shape::ellipse_stroke(rc, rad, stroke));
            painter.add(Shape::ellipse_filled(lc, rad, with_alpha(color, 50)));
            painter.add(Shape::ellipse_stroke(lc, rad, stroke));
        }
        Icon::Sphere => {
            painter.circle_filled(c, s * 0.4, soft);
            painter.circle_stroke(c, s * 0.4, stroke);
            let r = Rect::from_center_size(c, Vec2::new(s * 0.4, s * 0.8));
            painter.add(Shape::ellipse_stroke(c, r.size() * 0.5, stroke));
            painter.line_segment([p(-0.4, 0.0), p(0.4, 0.0)], thin);
        }
        Icon::Import => {
            let pts = vec![p(-0.42, 0.05), p(-0.42, 0.38), p(0.42, 0.38), p(0.42, 0.05)];
            painter.add(Shape::line(pts, stroke));
            painter.line_segment([p(0.0, -0.42), p(0.0, 0.1)], stroke);
            painter.line_segment([p(0.0, 0.12), p(-0.18, -0.06)], stroke);
            painter.line_segment([p(0.0, 0.12), p(0.18, -0.06)], stroke);
        }
        Icon::Mesh => {
            // COMSOL `mesh/build_mesh`: iso cube subdivided into small cells.
            let hex = vec![p(0.0, -0.44), p(0.38, -0.22), p(0.38, 0.22), p(0.0, 0.44), p(-0.38, 0.22), p(-0.38, -0.22)];
            let top = vec![p(0.0, -0.44), p(0.38, -0.22), p(0.0, 0.0), p(-0.38, -0.22)];
            let left = vec![p(-0.38, -0.22), p(0.0, 0.0), p(0.0, 0.44), p(-0.38, 0.22)];
            let right = vec![p(0.38, -0.22), p(0.0, 0.0), p(0.0, 0.44), p(0.38, 0.22)];
            painter.add(Shape::convex_polygon(top, soft, Stroke::NONE));
            painter.add(Shape::convex_polygon(left, softer, Stroke::NONE));
            painter.add(Shape::convex_polygon(right, softer, Stroke::NONE));
            painter.add(Shape::closed_line(hex, stroke));
            painter.line_segment([p(0.0, -0.44), p(0.0, 0.0)], thin);
            painter.line_segment([p(-0.38, -0.22), p(0.0, 0.0)], thin);
            painter.line_segment([p(0.38, -0.22), p(0.0, 0.0)], thin);
            painter.line_segment([p(0.0, 0.0), p(0.0, 0.44)], thin);
            painter.line_segment([p(-0.19, -0.11), p(-0.19, 0.33)], thin);
            painter.line_segment([p(-0.38, 0.0), p(0.0, 0.22)], thin);
            painter.line_segment([p(0.19, -0.33), p(0.19, 0.11)], thin);
            painter.line_segment([p(0.0, -0.22), p(0.38, 0.0)], thin);
        }
        Icon::Wireframe => {
            let hex = vec![p(0.0, -0.45), p(0.4, -0.22), p(0.4, 0.22), p(0.0, 0.45), p(-0.4, 0.22), p(-0.4, -0.22)];
            painter.add(Shape::closed_line(hex, stroke));
            painter.line_segment([p(0.0, -0.45), p(0.0, 0.0)], thin);
            painter.line_segment([p(-0.4, -0.22), p(0.0, 0.0)], thin);
            painter.line_segment([p(0.4, -0.22), p(0.0, 0.0)], thin);
            painter.line_segment([p(0.0, 0.0), p(0.0, 0.45)], thin);
            painter.line_segment([p(-0.4, 0.0), p(0.0, 0.22)], thin);
            painter.line_segment([p(0.4, 0.0), p(0.0, 0.22)], thin);
        }
        Icon::Solve => {
            let tri = vec![p(-0.28, -0.38), p(0.38, 0.0), p(-0.28, 0.38)];
            painter.add(Shape::convex_polygon(tri, color, Stroke::NONE));
        }
        Icon::Stop => {
            let r = Rect::from_center_size(c, Vec2::splat(s * 0.58));
            painter.rect_filled(r, 2.0, color);
        }
        Icon::Reset => {
            let mut pts = Vec::new();
            for i in 0..=24 {
                let a = -2.3 + i as f32 / 24.0 * 4.6;
                pts.push(p(0.34 * a.cos(), 0.34 * a.sin()));
            }
            painter.add(Shape::line(pts, stroke));
            painter.line_segment([p(0.22, -0.42), p(0.35, -0.22)], stroke);
            painter.line_segment([p(0.02, -0.34), p(0.35, -0.22)], stroke);
        }
        Icon::Theme => {
            painter.circle_stroke(c, s * 0.2, stroke);
            for k in 0..8 {
                let a = k as f32 * std::f32::consts::FRAC_PI_4;
                painter.line_segment(
                    [p(0.31 * a.cos(), 0.31 * a.sin()), p(0.42 * a.cos(), 0.42 * a.sin())],
                    thin,
                );
            }
        }
        Icon::Layout => {
            let r = Rect::from_center_size(c, Vec2::new(s * 0.8, s * 0.68));
            painter.rect_stroke(r, 2.0, stroke, StrokeKind::Middle);
            painter.line_segment([p(-0.12, -0.34), p(-0.12, 0.34)], thin);
            painter.line_segment([p(0.2, -0.34), p(0.2, 0.34)], thin);
            painter.line_segment([p(-0.4, 0.14), p(0.4, 0.14)], thin);
        }
        Icon::Sigma => {
            // COMSOL Parameters icon is a blue "Pi" glyph.
            painter.text(c, Align2::CENTER_CENTER, "Pi", FontId::proportional(s * 0.82), color);
        }
        Icon::Material | Icon::Library => {
            let top = vec![p(0.0, -0.4), p(0.42, -0.16), p(0.0, 0.08), p(-0.42, -0.16)];
            painter.add(Shape::convex_polygon(top.clone(), soft, Stroke::NONE));
            painter.add(Shape::closed_line(top, stroke));
            let mid = vec![p(-0.42, 0.04), p(0.0, 0.28), p(0.42, 0.04)];
            painter.add(Shape::line(mid, stroke));
            let low = vec![p(-0.42, 0.22), p(0.0, 0.46), p(0.42, 0.22)];
            painter.add(Shape::line(low, thin));
            if icon == Icon::Library {
                painter.circle_filled(p(0.0, -0.16), s * 0.055, color);
            }
        }
        Icon::Heat => {
            // COMSOL `physics/heat_transfer`: three amber convection waves.
            for k in 0..3 {
                let x0 = -0.28 + k as f32 * 0.28;
                let mut pts = Vec::new();
                for i in 0..=14 {
                    let t = i as f32 / 14.0;
                    let y = 0.40 - t * 0.80;
                    let x = x0 + (t * std::f32::consts::TAU * 1.15 + k as f32 * 0.85).sin() * 0.07;
                    pts.push(p(x, y));
                }
                painter.add(Shape::line(pts, Stroke::new(w * 1.2, color)));
            }
        }
        Icon::Bolt => {
            // COMSOL `physics/electrostatics`: solid blue lightning bolt.
            let pts = vec![p(0.10, -0.46), p(-0.30, 0.04), p(-0.02, 0.04), p(-0.12, 0.46), p(0.32, -0.08), p(0.04, -0.08)];
            painter.add(Shape::convex_polygon(pts, color, Stroke::new(w * 0.6, color)));
            let glint = vec![p(0.04, -0.34), p(-0.14, 0.0), p(-0.04, 0.0)];
            painter.add(Shape::line(glint, Stroke::new(w * 0.55, with_alpha(Color32::WHITE, 120))));
        }
        Icon::Study => {
            // COMSOL `study/study_stationary`: grey axes + rising cyan curve.
            let ax = Stroke::new((w * 0.9).max(1.1), ICON_GREY);
            painter.line_segment([p(-0.36, 0.34), p(-0.36, -0.40)], ax);
            painter.line_segment([p(-0.36, -0.40), p(-0.46, -0.25)], ax);
            painter.line_segment([p(-0.36, -0.40), p(-0.24, -0.25)], ax);
            painter.line_segment([p(-0.36, 0.34), p(0.42, 0.34)], ax);
            painter.line_segment([p(0.42, 0.34), p(0.28, 0.26)], ax);
            painter.line_segment([p(0.42, 0.34), p(0.28, 0.42)], ax);
            let mut pts = Vec::new();
            for i in 0..=18 {
                let t = i as f32 / 18.0;
                let x = -0.30 + t * 0.66;
                let y = 0.24 - (t * t * 0.44 + t * 0.16);
                pts.push(p(x, y));
            }
            painter.add(Shape::line(pts, Stroke::new(w * 1.25, color)));
        }
        Icon::Sweep => {
            // COMSOL `study/study_parametric_sweep`: 1 2 3 over dotted traces.
            for (k, x) in [-0.27f32, 0.0, 0.27].iter().enumerate() {
                painter.text(
                    p(*x, -0.17),
                    Align2::CENTER_CENTER,
                    format!("{}", k + 1),
                    FontId::proportional(s * 0.5),
                    color,
                );
                for row in 0..3 {
                    let y = 0.06 + row as f32 * 0.13;
                    painter.line_segment([p(*x - 0.10, y), p(*x + 0.10, y)], thin);
                }
            }
        }
        Icon::Results | Icon::Surface => {
            // COMSOL `plottypes/3d_surface` (cube, purple top) and `3d_plot`
            // (solid purple cube). `Results` is solid; `Surface` keeps grey sides.
            let hex = vec![p(0.0, -0.44), p(0.38, -0.22), p(0.38, 0.22), p(0.0, 0.44), p(-0.38, 0.22), p(-0.38, -0.22)];
            let top = vec![p(0.0, -0.44), p(0.38, -0.22), p(0.0, 0.0), p(-0.38, -0.22)];
            let left = vec![p(-0.38, -0.22), p(0.0, 0.0), p(0.0, 0.44), p(-0.38, 0.22)];
            let right = vec![p(0.38, -0.22), p(0.0, 0.0), p(0.0, 0.44), p(0.38, 0.22)];
            let solid = icon == Icon::Results;
            let (fill_l, fill_r) = if solid {
                (with_alpha(color, 190), with_alpha(color, 130))
            } else {
                (softer, softer)
            };
            painter.add(Shape::convex_polygon(left, fill_l, Stroke::NONE));
            painter.add(Shape::convex_polygon(right, fill_r, Stroke::NONE));
            painter.add(Shape::convex_polygon(top, with_alpha(color, if solid { 235 } else { 200 }), Stroke::NONE));
            let edge = Stroke::new((w * 0.85).max(1.1), ICON_GREY);
            painter.add(Shape::closed_line(hex, edge));
            painter.line_segment([p(0.0, 0.0), p(0.0, 0.44)], edge);
        }
        Icon::Colorbar => {
            // Vertical mini ramp rendered from the real Viridis table.
            let bar = Rect::from_min_max(p(-0.12, -0.4), p(0.10, 0.4));
            let segs = 12usize;
            for i in 0..segs {
                let t = i as f32 / (segs - 1) as f32;
                let rgb = crate::results::colormap_rgb(crate::model::ColormapKind::Viridis, 1.0 - t);
                let col = Color32::from_rgb((rgb[0] * 255.0) as u8, (rgb[1] * 255.0) as u8, (rgb[2] * 255.0) as u8);
                let y0 = bar.top() + i as f32 * bar.height() / segs as f32;
                let y1 = bar.top() + (i + 1) as f32 * bar.height() / segs as f32;
                painter.rect_filled(Rect::from_min_max(Pos2::new(bar.left(), y0), Pos2::new(bar.right(), y1 + 0.5)), 0.0, col);
            }
            let outline = Stroke::new(1.0, with_alpha(color, 150));
            painter.rect_stroke(bar.expand(0.8), 1.0, outline, StrokeKind::Outside);
            for y in [-0.4f32, -0.2, 0.0, 0.2, 0.4] {
                painter.line_segment([p(0.2, y), p(0.34, y)], outline);
            }
        }
        Icon::Slice => {
            // COMSOL `plottypes/3d_slice`: grey cube crossed by a purple plane.
            let hex = vec![p(0.0, -0.44), p(0.38, -0.22), p(0.38, 0.22), p(0.0, 0.44), p(-0.38, 0.22), p(-0.38, -0.22)];
            let edge = Stroke::new((w * 0.85).max(1.1), ICON_GREY);
            painter.add(Shape::closed_line(hex, edge));
            painter.line_segment([p(0.0, 0.0), p(0.0, 0.44)], edge);
            let plane = vec![p(-0.26, 0.30), p(0.10, -0.38), p(0.36, -0.23), p(0.0, 0.45)];
            painter.add(Shape::convex_polygon(plane, with_alpha(color, 170), Stroke::new(1.0, color)));
        }
        Icon::Probe => {
            // COMSOL `plottypes/1d_point_graph`: grey axes, purple curve, sampled point.
            let ax = Stroke::new((w * 0.85).max(1.1), ICON_GREY);
            painter.line_segment([p(-0.40, 0.36), p(-0.40, -0.36)], ax);
            painter.line_segment([p(-0.40, 0.36), p(0.42, 0.36)], ax);
            let pts = vec![p(-0.34, 0.22), p(-0.16, -0.06), p(0.02, 0.06), p(0.18, -0.24), p(0.38, -0.12)];
            painter.add(Shape::line(pts, stroke));
            let pt = p(0.18, -0.24);
            painter.circle_filled(pt, s * 0.09, color);
            painter.circle_stroke(pt, s * 0.09, Stroke::new(1.0, with_alpha(Color32::WHITE, 160)));
        }
        Icon::ProbePoint => {
            painter.circle_stroke(p(0.0, -0.12), s * 0.22, stroke);
            painter.circle_filled(p(0.0, -0.12), s * 0.07, color);
            painter.line_segment([p(-0.12, 0.05), p(0.0, 0.4)], stroke);
            painter.line_segment([p(0.12, 0.05), p(0.0, 0.4)], stroke);
        }
        Icon::Curve => {
            // COMSOL `plottypes/1d_line_graph`: grey axes + purple curve.
            let ax = Stroke::new((w * 0.85).max(1.1), ICON_GREY);
            painter.line_segment([p(-0.42, 0.38), p(-0.42, -0.38)], ax);
            painter.line_segment([p(-0.42, 0.38), p(0.42, 0.38)], ax);
            let pts = vec![p(-0.32, 0.22), p(-0.14, -0.10), p(0.02, 0.04), p(0.18, -0.22), p(0.40, -0.14)];
            painter.add(Shape::line(pts, Stroke::new(w * 1.2, color)));
        }
        Icon::Export => {
            let pts = vec![p(-0.42, 0.12), p(-0.42, 0.4), p(0.42, 0.4), p(0.42, 0.12)];
            painter.add(Shape::line(pts, stroke));
            painter.line_segment([p(0.0, 0.16), p(0.0, -0.38)], stroke);
            painter.line_segment([p(0.0, -0.4), p(-0.18, -0.22)], stroke);
            painter.line_segment([p(0.0, -0.4), p(0.18, -0.22)], stroke);
        }
        Icon::Job => {
            let r = Rect::from_center_size(c, Vec2::new(s * 0.62, s * 0.8));
            painter.rect_stroke(r, 2.0, stroke, StrokeKind::Middle);
            painter.text(c, Align2::CENTER_CENTER, "{ }", FontId::monospace(s * 0.34), color);
        }
        Icon::External => {
            let r = Rect::from_center_size(c, Vec2::new(s * 0.8, s * 0.66));
            painter.rect_stroke(r, 2.0, stroke, StrokeKind::Middle);
            painter.text(p(-0.12, -0.02), Align2::CENTER_CENTER, ">", FontId::monospace(s * 0.44), color);
            painter.line_segment([p(0.06, 0.18), p(0.28, 0.18)], stroke);
        }
        Icon::Boundary => {
            let r = Rect::from_center_size(c, Vec2::splat(s * 0.72));
            painter.rect_stroke(r, 1.0, thin, StrokeKind::Middle);
            painter.line_segment([p(-0.36, -0.36), p(0.36, -0.36)], Stroke::new(w * 1.8, color));
        }
        Icon::Add => {
            painter.line_segment([p(0.0, -0.34), p(0.0, 0.34)], stroke);
            painter.line_segment([p(-0.34, 0.0), p(0.34, 0.0)], stroke);
        }
        Icon::Delete => {
            painter.line_segment([p(-0.3, -0.28), p(0.3, -0.28)], stroke);
            let pts = vec![p(-0.24, -0.28), p(-0.19, 0.36), p(0.19, 0.36), p(0.24, -0.28)];
            painter.add(Shape::line(pts, stroke));
            painter.line_segment([p(-0.1, -0.4), p(0.1, -0.4)], thin);
            painter.line_segment([p(-0.08, -0.14), p(-0.06, 0.22)], thin);
            painter.line_segment([p(0.08, -0.14), p(0.06, 0.22)], thin);
        }
        Icon::Check => {
            let pts = vec![p(-0.36, 0.02), p(-0.08, 0.28), p(0.38, -0.26)];
            painter.add(Shape::line(pts, Stroke::new(w * 1.25, color)));
        }
        Icon::Info | Icon::Help => {
            painter.circle_stroke(c, s * 0.4, stroke);
            let txt = if icon == Icon::Info { "i" } else { "?" };
            painter.text(c, Align2::CENTER_CENTER, txt, FontId::proportional(s * 0.62), color);
        }
        Icon::Search => {
            painter.circle_stroke(p(-0.1, -0.1), s * 0.24, stroke);
            painter.line_segment([p(0.08, 0.08), p(0.36, 0.36)], stroke);
        }
        Icon::ExpandAll => {
            for dy in [-0.2f32, 0.12] {
                painter.line_segment([p(-0.28, dy + 0.14), p(0.0, dy - 0.12)], stroke);
                painter.line_segment([p(0.0, dy - 0.12), p(0.28, dy + 0.14)], stroke);
            }
        }
        Icon::CollapseAll => {
            for dy in [-0.12f32, 0.2] {
                painter.line_segment([p(-0.28, dy - 0.14), p(0.0, dy + 0.12)], stroke);
                painter.line_segment([p(0.0, dy + 0.12), p(0.28, dy - 0.14)], stroke);
            }
        }
        Icon::CmapViridis | Icon::CmapRainbow | Icon::CmapJet => {
            let kind = match icon {
                Icon::CmapViridis => crate::model::ColormapKind::Viridis,
                Icon::CmapRainbow => crate::model::ColormapKind::Rainbow,
                _ => crate::model::ColormapKind::Jet,
            };
            let bar = Rect::from_center_size(c, Vec2::new(s * 0.86, s * 0.32));
            painter.rect_filled(bar.expand(1.8), 4.0, soft);
            let n = 14usize;
            let w = bar.width() / n as f32;
            for i in 0..n {
                let t = (i as f32 + 0.5) / n as f32;
                let rgb = crate::results::colormap_rgb(kind, t);
                let col = Color32::from_rgb((rgb[0] * 255.0) as u8, (rgb[1] * 255.0) as u8, (rgb[2] * 255.0) as u8);
                let seg = Rect::from_min_size(Pos2::new(bar.left() + i as f32 * w, bar.top()), Vec2::new(w + 0.5, bar.height()));
                painter.rect_filled(seg, 0.0, col);
            }
            painter.rect_stroke(bar, 2.0, Stroke::new(1.0, with_alpha(color, 110)), StrokeKind::Outside);
        }
    }
}

/// A ribbon-style button with icon above a short label.
#[allow(clippy::too_many_arguments)]
pub fn ribbon_button(
    ui: &mut Ui,
    pal: &Palette,
    icon: Icon,
    label: &str,
    enabled: bool,
    primary: bool,
    active: bool,
    tooltip: &str,
) -> Response {
    let size = Vec2::new(64.0, 50.0);
    let (rect, response) = ui.allocate_exact_size(size, if enabled { Sense::click() } else { Sense::hover() });
    let hovered = enabled && response.hovered();
    let pressed = enabled && response.is_pointer_button_down_on();
    let fill = if primary {
        if !enabled {
            pal.panel_alt
        } else if hovered {
            pal.accent_strong_hover
        } else {
            pal.accent_strong
        }
    } else if active {
        pal.accent_dim
    } else if hovered {
        pal.hover_bg
    } else {
        Color32::TRANSPARENT
    };
    if primary && enabled {
        // Soft drop shadow + top highlight give the primary command depth.
        ui.painter().rect_filled(rect.translate(Vec2::new(0.0, 1.5)), CornerRadius::same(7), with_alpha(pal.accent, 52));
        ui.painter().rect_filled(rect.shrink(1.0), CornerRadius::same(6), fill);
        let gloss = Rect::from_min_size(rect.min + Vec2::new(3.0, 1.0), Vec2::new(rect.width() - 6.0, 1.5));
        ui.painter().rect_filled(gloss, CornerRadius::same(1), Color32::from_white_alpha(if hovered { 60 } else { 36 }));
    } else if fill != Color32::TRANSPARENT {
        ui.painter().rect_filled(rect, CornerRadius::same(7), fill);
    }
    if active && !primary {
        ui.painter().rect_stroke(rect.shrink(0.5), CornerRadius::same(7), Stroke::new(1.0, with_alpha(pal.accent, 0x66)), StrokeKind::Inside);
        let bar = Rect::from_min_size(Pos2::new(rect.center().x - 10.0, rect.bottom() - 3.0), Vec2::new(20.0, 2.0));
        ui.painter().rect_filled(bar, CornerRadius::same(1), pal.accent);
    }
    if pressed && !primary {
        ui.painter().rect_filled(rect, CornerRadius::same(7), with_alpha(pal.accent, 26));
    }
    let fg = if !enabled {
        pal.text_faint
    } else if primary {
        pal.accent_text
    } else if active || hovered {
        pal.accent
    } else {
        pal.text
    };
    let icon_center = Pos2::new(rect.center().x, rect.top() + 17.5);
    let icon_color = if !enabled {
        pal.text_faint
    } else if primary {
        pal.accent_text
    } else {
        category_color(icon, pal).unwrap_or(fg)
    };
    draw_icon(ui.painter(), icon_center, 21.0, icon, icon_color);
    ui.painter().text(
        Pos2::new(rect.center().x, rect.top() + 39.0),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(11.8),
        fg,
    );
    if enabled {
        response.on_hover_text(tooltip)
    } else {
        response.on_hover_text(format!("{tooltip}（当前不可用）"))
    }
}

/// A small pill/toggle button.
pub fn pill_button(ui: &mut Ui, pal: &Palette, label: &str, selected: bool, enabled: bool) -> Response {
    let text_w = label.chars().map(|c| if c.is_ascii() { 7.0 } else { 13.0 }).sum::<f32>();
    let size = Vec2::new((text_w + 20.0).max(38.0), 26.0);
    let (rect, response) = ui.allocate_exact_size(size, if enabled { Sense::click() } else { Sense::hover() });
    let hovered = enabled && response.hovered();
    let fill = if selected {
        pal.accent
    } else if hovered {
        pal.hover_bg
    } else {
        pal.panel_alt
    };
    ui.painter().rect_filled(rect, CornerRadius::same(13), fill);
    if !selected {
        ui.painter().rect_stroke(rect.shrink(0.5), CornerRadius::same(13), Stroke::new(1.0, pal.stroke), StrokeKind::Inside);
    }
    let fg = if !enabled {
        pal.text_faint
    } else if selected {
        pal.accent_text
    } else {
        pal.text
    };
    ui.painter().text(rect.center(), Align2::CENTER_CENTER, label, FontId::proportional(13.0), fg);
    response
}

/// Small coloured status dot + label.
pub fn status_dot(ui: &mut Ui, pal: &Palette, color: Color32, text: &str) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(10.0, 18.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.6, color);
    ui.label(egui::RichText::new(text).size(12.5).color(pal.text_muted));
}

/// Paint a rounded tinted square with a centred icon — the shared visual
/// anchor for panel headings, the viewport mode pill and status cards.
pub fn paint_icon_tile(painter: &egui::Painter, rect: Rect, pal: &Palette, icon: Icon, color: Color32, strong: bool) {
    // 0x33 (20%) and 0x66 (40%) are the real COMSOL blue tint steps.
    let fill = if strong {
        with_alpha(color, 0x33)
    } else {
        pal.panel_alt
    };
    painter.rect_filled(rect, CornerRadius::same(6), fill);
    painter.rect_stroke(
        rect.shrink(0.5),
        CornerRadius::same(6),
        Stroke::new(1.0, with_alpha(color, if strong { 0x66 } else { 0x33 })),
        StrokeKind::Inside,
    );
    draw_icon(painter, rect.center(), rect.width() * 0.62, icon, color);
}

/// Panel heading used at the top of docked panels.
pub fn panel_header(ui: &mut Ui, pal: &Palette, icon: Icon, title: &str, right_text: Option<&str>) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(25.0, 25.0), Sense::hover());
        paint_icon_tile(ui.painter(), rect, pal, icon, pal.accent, true);
        ui.add_space(3.0);
        ui.label(egui::RichText::new(title).size(15.5).strong().color(pal.text));
        if let Some(t) = right_text {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let galley = ui.painter().layout_no_wrap(t.to_owned(), FontId::proportional(11.5), pal.text_muted);
                let (r, _) = ui.allocate_exact_size(Vec2::new(galley.size().x + 14.0, 20.0), Sense::hover());
                ui.painter().rect_filled(r, CornerRadius::same(10), pal.panel_alt);
                ui.painter().galley(Pos2::new(r.left() + 7.0, r.center().y - galley.size().y * 0.5), galley, pal.text_muted);
            });
        }
    });
    ui.add_space(4.0);
}

/// Section subheading with a small accent bar.
pub fn section_title(ui: &mut Ui, pal: &Palette, text: &str) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(Vec2::new(4.0, 16.0), Sense::hover());
        ui.painter().rect_filled(rect, CornerRadius::same(2), pal.accent);
        ui.add_space(2.0);
        ui.label(egui::RichText::new(text).size(13.5).strong().color(pal.text));
    });
}

/// Rounded card container.
pub fn card<R>(ui: &mut Ui, pal: &Palette, add: impl FnOnce(&mut Ui) -> R) -> R {
    egui::Frame::new()
        .fill(pal.card_bg)
        .stroke(Stroke::new(1.0, pal.stroke))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(10))
        .show(ui, add)
        .inner
}

/// Small tinted badge.
pub fn badge(ui: &mut Ui, pal: &Palette, text: &str, color: Color32) {
    let galley = ui.painter().layout_no_wrap(text.to_owned(), FontId::proportional(11.5), color);
    let size = Vec2::new(galley.size().x + 14.0, 19.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(9), pal.panel_alt);
    ui.painter().text(rect.center(), Align2::CENTER_CENTER, text, FontId::proportional(11.5), color);
}

/// Text edit styled for math expressions.
pub fn expr_edit(ui: &mut Ui, pal: &Palette, id: impl std::hash::Hash + std::fmt::Debug, value: &mut String, width: f32) -> Response {
    ui.add(
        egui::TextEdit::singleline(value)
            .id_salt(id)
            .font(FontId::monospace(12.5))
            .desired_width(width)
            .text_color(pal.text)
            .background_color(pal.input_bg)
            .hint_text("表达式"),
    )
}

/// Paint a horizontal colormap gradient swatch.
pub fn colormap_preview(ui: &mut Ui, kind: crate::model::ColormapKind, width: f32, height: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    let n = 32;
    let w = rect.width() / n as f32;
    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32;
        let c = crate::results::colormap_rgb(kind, t);
        let col = Color32::from_rgb((c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8);
        let r = Rect::from_min_size(Pos2::new(rect.left() + i as f32 * w, rect.top()), Vec2::new(w + 0.5, rect.height()));
        ui.painter().rect_filled(r, 0.0, col);
    }
    ui.painter().rect_stroke(rect, 2.0, Stroke::new(1.0, Color32::from_black_alpha(70)), StrokeKind::Inside);
}
