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
    Undo,
    Redo,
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
pub fn category_color(icon: Icon, _pal: &Palette) -> Option<Color32> {
    icon_hue(icon)
}

/// Hue of a real COMSOL 16/32 px icon, sampled from the installed
/// `data/icons/` PNGs: geometry block/cylinder/sphere/import are
/// #D84818 (RGB 216,72,24); material is #D89030 / #C07818; heat transfer
/// is #F09000; study, sweep and compute bars are #1890A8 (32,144,176);
/// files/new, file/save and select boundaries are #3078C0; the purple
/// plot-type family is #A84890 (168,72,144); meshes are grey #808080.
/// Icons that no COMSOL icon maps to fall back to the button foreground.
pub fn icon_hue(icon: Icon) -> Option<Color32> {
    use Icon as I;
    Some(match icon {
        I::Cube | I::Cylinder | I::Sphere | I::Import | I::Component => Color32::from_rgb(216, 72, 24),
        I::Material | I::Library | I::Demo => Color32::from_rgb(216, 144, 48),
        I::Heat => Color32::from_rgb(240, 144, 0),
        I::Bolt => Color32::from_rgb(72, 120, 168),
        I::New | I::Open | I::Save | I::Folder | I::Boundary | I::Solve | I::Help | I::Info => Color32::from_rgb(48, 120, 192),
        I::Study | I::Sweep | I::Stop => Color32::from_rgb(24, 144, 168),
        I::Mesh | I::Wireframe => Color32::from_rgb(128, 128, 128),
        I::Results | I::Surface | I::Slice | I::Curve | I::Probe | I::Colorbar => Color32::from_rgb(168, 72, 144),
        I::Add => Color32::from_rgb(48, 120, 192),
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
    let _softer = with_alpha(color, 20);
    let p = |x: f32, y: f32| Pos2::new(c.x + x * s, c.y + y * s);
    // Real COMSOL 32 px icon grids are mapped into `size` px by gx/gy, so
    // shapes below use pixel coordinates sampled from `data/icons/*_32.png`.
    let sc = s / 32.0;
    let gx = |x: f32| c.x + (x - 16.0) * sc;
    let gy = |y: f32| c.y + (y - 16.0) * sc;
    let g = |x: f32, y: f32| Pos2::new(gx(x), gy(y));
    let grect = |x0: f32, y0: f32, x1: f32, y1: f32| Rect::from_min_max(g(x0, y0), g(x1, y1));
    match icon {
        Icon::New => {
            // file/new: white page with a blue border and a folded corner
            // (vertical fold at px 13, horizontal fold at py 12..24).
            let body = grect(6.0, 2.0, 25.0, 28.5);
            painter.rect_filled(body, 0.0, Color32::WHITE);
            painter.rect_stroke(body, 0.0, Stroke::new(1.6 * sc.max(0.8), color), StrokeKind::Inside);
            let outline = Stroke::new(1.23f32.max(1.0) * sc.max(0.8) * 1.3, color);
            painter.line_segment([g(13.0, 2.0), g(13.0, 12.0)], outline);
            painter.line_segment([g(13.0, 12.0), g(25.0, 12.0)], outline);
        }
        Icon::Open | Icon::Folder => {
            // file/open: solid amber folder (#D89030), tab at top-left and a
            // slanted open front flap.
            let amber = Color32::from_rgb(216, 144, 48);
            painter.rect_filled(grect(3.0, 5.0, 9.0, 9.0), 0.0, amber);
            painter.rect_filled(grect(3.0, 7.0, 22.0, 14.0), 0.0, amber);
            let flap = vec![g(3.0, 13.0), g(9.0, 13.0), g(5.0, 26.0), g(2.0, 26.0)];
            painter.add(Shape::convex_polygon(flap, amber, Stroke::NONE));
            let front = vec![g(9.0, 14.0), g(31.0, 14.0), g(24.0, 26.0), g(5.0, 26.0)];
            painter.add(Shape::convex_polygon(front, amber, Stroke::NONE));
        }
        Icon::Save => {
            // file/save: blue floppy outline (#3078C0), white body, top label
            // slot (py 3..17) and bottom shutter with a notch.
            let blue = Color32::from_rgb(48, 120, 192);
            let white = Color32::from_rgb(255, 255, 255);
            let b = grect(3.0, 3.0, 28.0, 27.5);
            painter.rect_filled(b, 0.0, white);
            let s1 = Stroke::new((1.25 * sc).max(1.1), blue);
            painter.rect_stroke(b, 0.0, s1, StrokeKind::Inside);
            let slot = grect(6.0, 3.5, 23.0, 17.0);
            painter.rect_stroke(slot, 0.0, Stroke::new((0.95 * sc).max(0.9), blue), StrokeKind::Inside);
            let shutter = grect(7.0, 19.0, 24.0, 27.5);
            painter.rect_stroke(shutter, 0.0, Stroke::new((0.95 * sc).max(0.9), blue), StrokeKind::Inside);
            painter.line_segment([g(18.0, 20.0), g(18.0, 26.0)], Stroke::new((1.25 * sc).max(1.0), blue));
            // Top-left corner bevel of a floppy.
            painter.line_segment([g(3.0, 6.0), g(6.0, 3.0)], Stroke::new((1.6 * sc).max(1.1), blue));
        }
        Icon::Cube => {
            // geometry/block: white cube faces (#F0F0F0) inside a thick amber
            // outline (#D84818); horizontal mid / vertical mid / diagonal
            // seams split the two front faces.
            let co = Color32::from_rgb(216, 72, 24);
            let face = Color32::from_rgb(240, 240, 240);
            let back = Color32::from_rgb(204, 204, 204);
            let top = vec![g(10.0, 4.0), g(21.0, 4.0), g(29.0, 9.0), g(15.0, 10.0)];
            let left = vec![g(3.0, 9.0), g(15.0, 10.0), g(15.0, 27.0), g(6.0, 25.0)];
            let right = vec![g(15.0, 10.0), g(29.0, 9.0), g(25.0, 25.0), g(15.0, 27.0)];
            painter.add(Shape::convex_polygon(top, back, Stroke::NONE));
            painter.add(Shape::convex_polygon(left, face, Stroke::NONE));
            painter.add(Shape::convex_polygon(right, face, Stroke::NONE));
            let co_s = Stroke::new((2.0 * sc).max(1.3), co);
            let hex = vec![
                g(12.0, 3.0), g(21.0, 4.0), g(29.0, 9.0), g(25.0, 25.0), g(15.0, 27.0), g(3.0, 25.0),
                g(3.0, 9.0),
            ];
            painter.add(Shape::closed_line(hex, co_s));
            let seam = Stroke::new((1.37 * sc).max(1.0), co);
            painter.line_segment([g(3.0, 9.0), g(15.0, 12.0)], seam);
            painter.line_segment([g(15.0, 12.0), g(29.0, 9.0)], seam);
            painter.line_segment([g(15.0, 10.0), g(15.0, 27.0)], seam);
        }
        Icon::Demo | Icon::Component => {
            // geometry/build_all: solid amber brick grid (#D86030) with darker
            // mortar lines (#C06030).
            let co = Color32::from_rgb(216, 96, 48);
            if icon == Icon::Component {
                painter.rect_filled(grect(4.0, 4.0, 28.0, 28.0), 0.0, co);
            } else {
                // 2x2 brick wall: top two bricks inside a 20 px block and two
                // lower brick rows, as in geometry/build_all.
                let slate = Color32::from_rgb(200, 88, 44);
                painter.rect_filled(grect(6.0, 7.0, 22.0, 10.0), 0.0, slate);
                painter.rect_filled(grect(6.0, 10.0, 22.0, 18.0), 0.0, co);
                painter.rect_filled(grect(6.0, 18.0, 22.0, 25.5), 0.0, co);
                let mortar = Stroke::new((1.2 * sc).max(1.0), Color32::from_rgb(246, 200, 170));
                painter.line_segment([g(6.0, 10.0), g(22.0, 10.0)], mortar);
                painter.line_segment([g(6.0, 18.0), g(22.0, 18.0)], mortar);
                painter.line_segment([g(14.0, 10.0), g(14.0, 18.0)], mortar);
                painter.line_segment([g(14.0, 18.0), g(14.0, 25.5)], mortar);
                painter.line_segment([g(6.0, 7.0), g(6.0, 25.5)], mortar);
                painter.line_segment([g(6.0, 25.5), g(22.0, 25.5)], mortar);
            }
        }
        Icon::Cylinder => {
            // geometry/cylinder: horizontal cylinder with a white body
            // (#F0F0F0) and thick amber outline (#D84818), left end cap
            // ellipse at px 3..10, right cap at px 25..30.
            let co = Color32::from_rgb(216, 72, 24);
            let face = Color32::from_rgb(240, 240, 240);
            let top = g(5.0, 6.0);
            let bot = g(27.0, 23.0);
            painter.rect_filled(Rect::from_min_max(top, bot), 0.0, face);
            let rad = Vec2::new(s * 0.075, s * 0.53);
            painter.add(Shape::ellipse_filled(g(27.0, 14.5), rad, face));
            let co_s = Stroke::new((1.7 * sc).max(1.3), co);
            painter.add(Shape::ellipse_stroke(g(27.0, 14.5), rad, co_s));
            painter.line_segment([g(5.0, 6.0), g(27.0, 6.0)], co_s);
            painter.line_segment([g(5.0, 23.0), g(27.0, 23.0)], co_s);
            painter.add(Shape::ellipse_filled(g(5.5, 14.5), rad, face));
            painter.add(Shape::ellipse_stroke(g(5.5, 14.5), rad, co_s));
            let seam = Stroke::new((1.0 * sc).max(0.9), with_alpha(co, 170));
            painter.line_segment([g(8.0, 7.0), g(8.0, 22.0)], seam);
        }
        Icon::Sphere => {
            // geometry/sphere: white ball (#F0F0F0) with thick amber outline,
            // a horizontal equator line at py 14 and a longitudinal seam at px 22.
            let co = Color32::from_rgb(216, 72, 24);
            let face = Color32::from_rgb(240, 240, 240);
            let c0 = g(16.0, 15.0);
            let r = s * 0.38;
            painter.circle_filled(c0, r, face);
            let co_s = Stroke::new((1.65 * sc).max(1.3), co);
            painter.circle_stroke(c0, r, co_s);
            let seam = Stroke::new((1.3 * sc).max(1.0), co);
            painter.line_segment([g(4.0, 14.0), g(28.0, 14.0)], seam);
            painter.add(Shape::ellipse_stroke(c0, Vec2::new(s * 0.13, r), seam));
        }
        Icon::Import => {
            // geometry/import: grey plate with an amber arrow entering from
            // the left and pointing right.
            let co = Color32::from_rgb(216, 72, 24);
            let plate = grect(3.0, 6.0, 26.0, 22.5);
            painter.rect_filled(plate, 0.0, Color32::from_rgb(244, 244, 244));
            painter.rect_stroke(plate, 0.0, Stroke::new((1.2 * sc).max(1.0), Color32::from_rgb(128, 128, 128)), StrokeKind::Inside);
            painter.line_segment([g(6.0, 8.0), g(6.0, 21.0)], Stroke::new((1.25 * sc).max(1.0), Color32::from_rgb(128, 128, 128)));
            let shaft = grect(11.0, 14.0, 31.0, 17.5);
            painter.rect_filled(shaft, 0.0, co);
            let head = vec![g(12.0, 11.0), g(17.0, 8.5), g(17.0, 21.5), g(12.0, 19.0)];
            painter.add(Shape::convex_polygon(head, co, Stroke::NONE));
            painter.circle_filled(g(9.0, 15.8), s * 0.045, co);
        }
        Icon::Mesh => {
            // mesh/mesh: grey triangle mesh whose spacing tightens toward the
            // bottom (solid rows alternate with rows of 'w' highlights).
            let grey = Color32::from_rgb(128, 128, 128);
            let hi = Color32::from_rgb(214, 214, 214);
            let tri: [(f32, f32); 3] = [(16.0, 2.0), (31.0, 29.0), (1.0, 29.0)];
            let m = Stroke::new((1.25 * sc).max(1.0), grey);
            painter.add(Shape::closed_line(vec![g(tri[0].0, tri[0].1), g(tri[1].0, tri[1].1), g(tri[2].0, tri[2].1)], m));
            // Horizontal subdivision lines (py 8, 13, 18, 23, 29).
            for (k, &py) in [8.0f32, 13.0, 18.0, 22.8, 29.0].iter().enumerate() {
                let t = (py - 2.0) / 27.0;
                let xl = 16.0 - 15.0 * t;
                let xr = 16.0 + 15.0 * t;
                painter.line_segment([g(xl, py), g(xr, py)], m);
                if k < 4 {
                    // Mid-row highlight dashes (the 'w' zig-zags in the source).
                    let seg = (xr - xl) / 7.0;
                    for j in 0..7 {
                        if (j + k) % 2 == 0 {
                            let y2 = py + 5.0;
                            let t2 = (y2 - 2.0) / 27.0;
                            let _ = t2;
                            painter.line_segment([g(xl + j as f32 * seg, py + 0.8), g(xl + (j + 1) as f32 * seg, py + 3.6)], Stroke::new((1.1 * sc).max(0.9), hi));
                        }
                    }
                }
            }
            // Vertical-ish mesh ribs slanting to the apex (px 13 at py 29 to px 16 at py 2, etc.).
            for k in 0..4 {
                let x0 = 5.0 + k as f32 * 6.5;
                painter.line_segment([g(x0, 23.0), g(16.0 + (x0 - 16.0) * 0.36, 13.0)], Stroke::new((0.9 * sc).max(0.8), with_alpha(grey, 200)));
            }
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
            // compute: two solid cyan bars (#1890A8) at px 7..24, py 11..15
            // and py 18..22. On coloured primary buttons the caller passes a
            // white foreground, which the bars follow for contrast.
            let lum = 0.299 * color.r() as f32 + 0.587 * color.g() as f32 + 0.114 * color.b() as f32;
            let cyan = if lum > 200.0 { color } else { Color32::from_rgb(24, 144, 168) };
            let _ = w;
            painter.rect_filled(grect(7.0, 11.0, 24.0, 15.0), 0.0, cyan);
            painter.rect_filled(grect(7.0, 18.0, 24.0, 22.0), 0.0, cyan);
        }
        Icon::Stop => {
            let r = Rect::from_center_size(c, Vec2::splat(s * 0.58));
            painter.rect_filled(r, 2.0, color);
        }
        Icon::Undo => {
            // Curved counter-clockwise arrow pointing left.
            let mut arc = Vec::new();
            for i in 0..=18 {
                let t = i as f32 / 18.0;
                let a = 0.35 - t * 2.55;
                arc.push(p(0.04 + 0.30 * a.cos(), 0.14 + 0.30 * a.sin()));
            }
            let head = *arc.last().unwrap();
            painter.add(Shape::line(arc, stroke));
            painter.line_segment([head, Pos2::new(head.x + 0.20 * s, head.y - 0.05 * s)], stroke);
            painter.line_segment([head, Pos2::new(head.x + 0.04 * s, head.y - 0.22 * s)], stroke);
        }
        Icon::Redo => {
            // Curved clockwise arrow pointing right (mirror of Undo).
            let mut arc = Vec::new();
            for i in 0..=18 {
                let t = i as f32 / 18.0;
                let a = (std::f32::consts::PI - 0.35) + t * 2.55;
                arc.push(p(-0.04 + 0.30 * a.cos(), 0.14 + 0.30 * a.sin()));
            }
            let head = *arc.last().unwrap();
            painter.add(Shape::line(arc, stroke));
            painter.line_segment([head, Pos2::new(head.x - 0.20 * s, head.y - 0.05 * s)], stroke);
            painter.line_segment([head, Pos2::new(head.x - 0.04 * s, head.y - 0.22 * s)], stroke);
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
            if icon == Icon::Library {
                // library: blue frame with four coloured books (cyan, yellow,
                // green, magenta), each with a white stripe.
                let frame = Color32::from_rgb(48, 96, 144);
                painter.rect_filled(grect(4.0, 2.0, 28.0, 29.0), 0.0, frame);
                let cols = [
                    Color32::from_rgb(96, 192, 240),
                    Color32::from_rgb(240, 168, 0),
                    Color32::from_rgb(96, 192, 24),
                    Color32::from_rgb(216, 0, 144),
                ];
                for (k, col) in cols.iter().enumerate() {
                    let x0 = 6.0 + k as f32 * 5.5;
                    painter.rect_filled(grect(x0, 3.0, x0 + 4.5, 28.0), 0.0, *col);
                    painter.rect_filled(grect(x0, 8.0, x0 + 4.5, 12.0), 0.0, Color32::from_rgb(246, 246, 246));
                }
            } else {
                // material: amber tile checker (#D89030 upper, #C07818 lower).
                let hi = Color32::from_rgb(216, 144, 48);
                let lo = Color32::from_rgb(192, 120, 24);
                for &(x, y, c) in &[
                    (13.0f32, 5.0f32, hi),
                    (6.0, 9.0, hi), (13.0, 9.0, hi), (20.0, 9.0, hi),
                    (6.0, 12.0, hi), (20.0, 12.0, hi),
                    (13.0, 15.0, lo),
                    (6.0, 16.0, hi), (13.0, 19.0, lo), (20.0, 19.0, lo),
                    (6.0, 19.0, hi),
                    (13.0, 22.0, lo),
                ] {
                    painter.rect_filled(grect(x, y, x + 5.5, y + 3.0), 0.0, c);
                }
            }
        }
        Icon::Heat => {
            // physics/heat_transfer: three thick amber (#F09000) vertical
            // flame waves, the middle one taller.
            let amber = Color32::from_rgb(240, 144, 0);
            let hs = Stroke::new((2.4 * sc).max(1.5), amber);
            let waves: [(f32, f32, f32); 3] = [(9.5, 3.0, 28.0), (16.0, 1.0, 26.0), (22.0, 3.0, 28.0)];
            for (x0, y0, y1) in waves {
                let mut pts = Vec::new();
                let n = 14;
                for i in 0..=n {
                    let t = i as f32 / n as f32;
                    let y = y0 + (y1 - y0) * t;
                    let x = x0 + ((t * std::f32::consts::PI * 2.0).sin()) * 1.28;
                    pts.push(g(x, y));
                }
                painter.add(Shape::line(pts, hs));
            }
        }
        Icon::Bolt => {
            // physics/electrostatics: steel-blue (#4878A8) filled lightning bolt.
            let blue = Color32::from_rgb(72, 120, 168);
            let upper = vec![g(3.0, 1.0), g(6.0, 1.0), g(26.0, 14.0), g(7.0, 14.0)];
            painter.add(Shape::convex_polygon(upper, blue, Stroke::NONE));
            let lower = vec![g(5.0, 14.0), g(25.0, 14.0), g(29.0, 29.0), g(27.0, 29.5), g(9.0, 16.5)];
            painter.add(Shape::convex_polygon(lower, blue, Stroke::NONE));
        }
        Icon::Study => {
            // study/study_stationary: grey L axes with arrow tips and a cyan
            // (#1890A8) saturation curve.
            let grey = Color32::from_rgb(128, 128, 128);
            let ax = Stroke::new((1.25 * sc).max(1.0), grey);
            painter.line_segment([g(4.0, 26.0), g(4.0, 2.0)], ax);
            painter.line_segment([g(4.0, 26.0), g(28.0, 26.0)], ax);
            painter.add(Shape::convex_polygon(vec![g(4.0, 1.0), g(1.5, 5.5), g(6.5, 5.5)], grey, Stroke::NONE));
            painter.add(Shape::convex_polygon(vec![g(29.0, 26.0), g(24.5, 23.5), g(24.5, 28.5)], grey, Stroke::NONE));
            let cyan = Color32::from_rgb(24, 144, 168);
            let mut pts = Vec::new();
            for i in 0..=20 {
                let t = i as f32 / 20.0;
                let x = 5.0 + t * 20.0;
                let y = 22.0 - 9.0 * (1.0 - (-t * 3.2).exp()) / (1.0 - (-3.2f32).exp());
                pts.push(g(x, y));
            }
            painter.add(Shape::line(pts, Stroke::new((2.2 * sc).max(1.4), cyan)));
        }
        Icon::Sweep => {
            // study/study_parametric_sweep: "1 2 3" over a 3 x 2 grid of cyan
            // (#1890A8) blocks with 2 px gaps.
            let cyan = Color32::from_rgb(24, 144, 168);
            for (k, x) in [6.5f32, 14.0, 21.5].iter().enumerate() {
                painter.text(
                    g(*x, 6.5),
                    Align2::CENTER_CENTER,
                    format!("{}", k + 1),
                    FontId::proportional(s * 0.34),
                    cyan,
                );
            }
            for col in 0..3 {
                let x0 = 3.0 + col as f32 * 9.5;
                for row in 0..3 {
                    let y0 = 12.0 + row as f32 * 5.5;
                    painter.rect_filled(grect(x0, y0, x0 + 8.0, y0 + 3.2), 0.0, cyan);
                }
            }
        }
        Icon::Results => {
            // plot: magenta page (#A84890) with a white plot area and a pale
            // lilac curve cloud (#D8C0D8).
            let mag = Color32::from_rgb(168, 72, 144);
            let page = grect(3.0, 6.0, 28.0, 25.0);
            painter.rect_filled(page, 0.0, mag);
            painter.rect_stroke(page, 0.0, Stroke::new((1.2 * sc).max(1.0), Color32::from_rgb(128, 128, 128)), StrokeKind::Inside);
            let mut pts = Vec::new();
            for i in 0..=16 {
                let t = i as f32 / 16.0;
                let x = 7.0 + t * 17.0;
                let y = 18.0 - 7.0 * ((t - 0.5) * 2.0).powi(2) + (t * 7.0).sin() * 1.6;
                pts.push(g(x, y));
            }
            painter.add(Shape::line(pts, Stroke::new((2.0 * sc).max(1.2), Color32::from_rgb(248, 232, 246))));
        }
        Icon::Surface => {
            // plottypes/3d_surface: purple top face (#A84890) on a grey
            // wireframe box (transparent side faces).
            let mag = Color32::from_rgb(168, 72, 144);
            let grey = Color32::from_rgb(128, 128, 128);
            let top = vec![g(2.0, 3.0), g(21.0, 3.0), g(29.0, 10.0), g(10.0, 11.0)];
            painter.add(Shape::convex_polygon(top, mag, Stroke::NONE));
            let m = Stroke::new((1.25 * sc).max(1.0), grey);
            let hex = vec![g(2.0, 3.0), g(21.0, 3.0), g(29.0, 10.0), g(28.0, 28.0), g(9.0, 28.0), g(2.0, 21.0)];
            painter.add(Shape::closed_line(hex, m));
            painter.line_segment([g(10.0, 11.0), g(9.0, 28.0)], m);
            painter.line_segment([g(21.0, 3.0), g(21.0, 11.0)], Stroke::new((0.9 * sc).max(0.8), mag));
            painter.line_segment([g(21.0, 11.0), g(29.0, 10.0)], Stroke::new((0.9 * sc).max(0.8), mag));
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
            // plottypes/3d_slice: grey wireframe cube with the two front faces
            // filled light purple (#C090C0) and the top face striped magenta
            // (#A84890).
            let mag = Color32::from_rgb(168, 72, 144);
            let lilac = Color32::from_rgb(196, 152, 196);
            let grey = Color32::from_rgb(128, 128, 128);
            let top = vec![g(2.0, 3.0), g(21.0, 3.0), g(29.0, 10.0), g(10.0, 11.0)];
            painter.add(Shape::convex_polygon(top, mag, Stroke::NONE));
            let front = vec![g(10.0, 11.0), g(29.0, 10.0), g(28.0, 28.0), g(9.0, 28.0)];
            painter.add(Shape::convex_polygon(front, lilac, Stroke::NONE));
            let stripe = Stroke::new((1.5 * sc).max(1.1), Color32::from_rgb(208, 160, 208));
            for x in [14.0f32, 19.0, 24.0] {
                painter.line_segment([g(x, 11.0), g(x, 28.0)], stripe);
            }
            let m = Stroke::new((1.25 * sc).max(1.0), grey);
            let hex = vec![g(2.0, 3.0), g(21.0, 3.0), g(29.0, 10.0), g(28.0, 28.0), g(9.0, 28.0), g(2.0, 21.0)];
            painter.add(Shape::closed_line(hex, m));
            painter.line_segment([g(10.0, 11.0), g(9.0, 28.0)], m);
        }
        Icon::Probe | Icon::Curve => {
            // plottypes/1d_line_graph (Curve) and 1d_point_graph (Probe):
            // grey axes with arrow tips and a purple (#A84890) valley curve;
            // the point graph also marks three sample dots on the curve.
            let grey = Color32::from_rgb(128, 128, 128);
            let mag = Color32::from_rgb(168, 72, 144);
            let ax = Stroke::new((1.25 * sc).max(1.0), grey);
            painter.line_segment([g(4.0, 26.0), g(4.0, 2.0)], ax);
            painter.line_segment([g(4.0, 26.0), g(28.0, 26.0)], ax);
            painter.add(Shape::convex_polygon(vec![g(4.0, 1.0), g(1.5, 5.5), g(6.5, 5.5)], grey, Stroke::NONE));
            painter.add(Shape::convex_polygon(vec![g(29.0, 26.0), g(24.5, 23.5), g(24.5, 28.5)], grey, Stroke::NONE));
            let mut pts = Vec::new();
            for i in 0..=20 {
                let t = i as f32 / 20.0;
                let x = 6.0 + t * 20.0;
                let y = 10.0 + 11.0 * (1.0 - ((t - 0.5) * 2.0).powi(2));
                pts.push(g(x, y));
            }
            painter.add(Shape::line(pts, Stroke::new((2.1 * sc).max(1.4), mag)));
            if icon == Icon::Probe {
                for (x, y) in [(25.0f32, 6.0f32), (22.0, 16.0), (18.0, 20.0)] {
                    painter.circle_filled(g(x, y), s * 0.075, mag);
                }
            }
        }
        Icon::ProbePoint => {
            painter.circle_stroke(p(0.0, -0.12), s * 0.22, stroke);
            painter.circle_filled(p(0.0, -0.12), s * 0.07, color);
            painter.line_segment([p(-0.12, 0.05), p(0.0, 0.4)], stroke);
            painter.line_segment([p(0.12, 0.05), p(0.0, 0.4)], stroke);
        }
        Icon::Export => {
            // export: grey document outline with a solid blue arrow leaving to
            // the right.
            let blue = Color32::from_rgb(48, 120, 192);
            let grey = Color32::from_rgb(128, 128, 128);
            let doc = grect(1.0, 6.0, 25.0, 24.5);
            painter.rect_stroke(doc, 0.0, Stroke::new((1.2 * sc).max(1.0), grey), StrokeKind::Inside);
            painter.line_segment([g(5.0, 10.0), g(5.0, 24.0)], Stroke::new((1.2 * sc).max(1.0), grey));
            // Arrow: 5 px thick shaft at py 14..19, head px 26..32, py 11..21.
            painter.rect_filled(grect(10.0, 14.0, 26.0, 18.5), 0.0, blue);
            let head = vec![g(25.0, 11.0), g(32.0, 16.2), g(25.0, 22.0)];
            painter.add(Shape::convex_polygon(head, blue, Stroke::NONE));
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
            // graphics/select_boundaries: light-grey cube with its front-lower
            // face filled blue (#3078C0) and a light cyan edge highlight.
            let blue = Color32::from_rgb(48, 120, 192);
            let pale = Color32::from_rgb(238, 244, 250);
            let grey = Color32::from_rgb(120, 136, 152);
            let hex = vec![g(4.0, 6.0), g(21.0, 6.0), g(28.0, 11.0), g(28.0, 26.0), g(10.0, 26.0), g(4.0, 21.0)];
            painter.add(Shape::convex_polygon(hex.clone(), pale, Stroke::NONE));
            let face = vec![g(10.0, 14.0), g(28.0, 14.0), g(28.0, 26.0), g(10.0, 26.0)];
            painter.add(Shape::convex_polygon(face, blue, Stroke::NONE));
            let m = Stroke::new((1.2 * sc).max(1.0), grey);
            painter.add(Shape::closed_line(hex, m));
            painter.line_segment([g(4.0, 6.0), g(10.0, 11.0)], m);
            painter.line_segment([g(10.0, 11.0), g(28.0, 11.0)], m);
            painter.line_segment([g(10.0, 11.0), g(10.0, 26.0)], m);
        }
        Icon::Add => {
            // general/add_thick_blue: solid blue plus, 3 px arms.
            let blue = Color32::from_rgb(48, 120, 192);
            painter.rect_filled(grect(14.0, 6.0, 17.5, 25.0), 0.0, blue);
            painter.rect_filled(grect(6.0, 14.0, 25.0, 17.5), 0.0, blue);
        }
        Icon::Delete => {
            // general/remove_thick_blue: a thick horizontal bar, and the
            // orange twin is used for destructive actions in the ribbon.
            let bar = Rect::from_min_max(g(6.0, 14.0), g(25.0, 17.5));
            painter.rect_filled(bar, 0.0, color);
        }
        Icon::Check => {
            let pts = vec![p(-0.36, 0.02), p(-0.08, 0.28), p(0.38, -0.26)];
            painter.add(Shape::line(pts, Stroke::new((w * 1.25).max(1.6), color)));
        }
        Icon::Info => {
            // information: blue ring with a solid blue "i".
            let blue = Color32::from_rgb(48, 120, 192);
            let c0 = g(16.0, 16.0);
            painter.circle_stroke(c0, s * 0.43, Stroke::new((1.7 * sc).max(1.2), blue));
            painter.circle_filled(g(16.0, 9.2), s * 0.058, blue);
            painter.rect_filled(grect(14.6, 13.0, 17.4, 23.0), 0.0, blue);
        }
        Icon::Help => {
            // help: solid blue rounded square with a white '?'.
            let blue = Color32::from_rgb(48, 120, 192);
            painter.rect_filled(grect(5.0, 5.0, 23.0, 23.0), CornerRadius::same((2 * sc as u8).max(1)), blue);
            painter.text(g(14.0, 14.0), Align2::CENTER_CENTER, "?", FontId::proportional(s * 0.56), Color32::WHITE);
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
