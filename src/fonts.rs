//! Loads a common system CJK font and a Unicode math-symbol fallback font so
//! Chinese text and mathematical operators (`∇`, `∂`, `Ω`, `ε`, `σ`, `²`, `ᵀ`)
//! never render as tofu boxes.

use eframe::egui::{self, FontData, FontDefinitions, FontFamily};
use std::path::PathBuf;
use std::sync::Arc;

fn candidate_fonts() -> Vec<(PathBuf, u32)> {
    let mut out: Vec<(PathBuf, u32)> = Vec::new();
    #[cfg(target_os = "windows")]
    {
        let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_owned());
        let dir = PathBuf::from(windir).join("Fonts");
        for (name, index) in [
            ("msyh.ttc", 0),
            ("msyh.ttf", 0),
            ("simhei.ttf", 0),
            ("Deng.ttf", 0),
            ("simsun.ttc", 0),
            ("msjh.ttc", 0),
            ("NotoSansSC-VF.ttf", 0),
        ] {
            out.push((dir.join(name), index));
        }
    }
    #[cfg(target_os = "macos")]
    {
        for (path, index) in [
            ("/System/Library/Fonts/PingFang.ttc", 0),
            ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
            ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
            ("/Library/Fonts/Arial Unicode.ttf", 0),
        ] {
            out.push((PathBuf::from(path), index));
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        for (path, index) in [
            ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
            ("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", 2),
            ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
            ("/usr/share/fonts/wenquanyi/wqy-microhei/wqy-microhei.ttc", 0),
            ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 0),
            ("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", 2),
        ] {
            out.push((PathBuf::from(path), index));
        }
    }
    out
}

fn candidate_math_fallback_fonts() -> Vec<(PathBuf, u32)> {
    let mut out: Vec<(PathBuf, u32)> = Vec::new();
    #[cfg(target_os = "windows")]
    {
        let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_owned());
        let dir = PathBuf::from(windir).join("Fonts");
        for (name, index) in [
            ("seguisym.ttf", 0),
            ("cambria.ttc", 1),
            ("cambria.ttc", 0),
            ("arial.ttf", 0),
        ] {
            out.push((dir.join(name), index));
        }
    }
    #[cfg(target_os = "macos")]
    {
        for (path, index) in [
            ("/System/Library/Fonts/Apple Symbols.ttf", 0),
            ("/System/Library/Fonts/Supplemental/STIXTwoMath.otf", 0),
            ("/System/Library/Fonts/Supplemental/STIXGeneral.otf", 0),
        ] {
            out.push((PathBuf::from(path), index));
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        for (path, index) in [
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
            ("/usr/share/fonts/opentype/stix/STIXTwoMath-Regular.otf", 0),
            ("/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf", 0),
            ("/usr/share/fonts/truetype/freefont/FreeSans.ttf", 0),
        ] {
            out.push((PathBuf::from(path), index));
        }
    }
    out
}

fn load_first_font(candidates: Vec<(PathBuf, u32)>) -> Option<(FontData, String)> {
    for (path, index) in candidates {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        if bytes.len() < 1024 {
            continue;
        }
        let mut data = FontData::from_owned(bytes);
        data.index = index;
        return Some((data, path.to_string_lossy().to_string()));
    }
    None
}

/// Install the first readable CJK system font plus a Unicode math-symbol
/// fallback font. Returns a short description of which font(s) were loaded.
pub fn install_fonts(ctx: &egui::Context) -> String {
    let mut fonts = FontDefinitions::default();
    let mut loaded: Vec<String> = Vec::new();

    if let Some((data, path)) = load_first_font(candidate_fonts()) {
        fonts.font_data.insert("cjk_system".to_owned(), Arc::new(data));
        let prop = fonts.families.entry(FontFamily::Proportional).or_default();
        prop.insert(0, "cjk_system".to_owned());
        let mono = fonts.families.entry(FontFamily::Monospace).or_default();
        if mono.is_empty() {
            mono.push("cjk_system".to_owned());
        } else {
            mono.insert(1, "cjk_system".to_owned());
        }
        loaded.push(path);
    }

    if let Some((data, path)) = load_first_font(candidate_math_fallback_fonts()) {
        fonts
            .font_data
            .insert("math_symbol_fallback".to_owned(), Arc::new(data));
        fonts
            .families
            .entry(FontFamily::Proportional)
            .or_default()
            .push("math_symbol_fallback".to_owned());
        fonts
            .families
            .entry(FontFamily::Monospace)
            .or_default()
            .push("math_symbol_fallback".to_owned());
        loaded.push(format!("数学符号回退: {path}"));
    }

    ctx.set_fonts(fonts);
    if loaded.is_empty() {
        "未找到系统中文字体，使用内置字体".to_owned()
    } else {
        loaded.join(" | ")
    }
}
