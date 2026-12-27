//! Loads a common system CJK font as an egui fallback so Chinese text never
//! renders as tofu boxes. Windows prefers Microsoft YaHei (msyh.ttc) and
//! falls back to SimHei / DengXian / SimSun.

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

/// Install the first readable CJK system font. Returns a short description of
/// which font was loaded (for the startup log).
pub fn install_fonts(ctx: &egui::Context) -> String {
    let mut fonts = FontDefinitions::default();
    let mut loaded: Option<String> = None;
    for (path, index) in candidate_fonts() {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        if bytes.len() < 1024 {
            continue;
        }
        let mut data = FontData::from_owned(bytes);
        data.index = index;
        fonts.font_data.insert("cjk_system".to_owned(), Arc::new(data));
        let prop = fonts.families.entry(FontFamily::Proportional).or_default();
        prop.insert(0, "cjk_system".to_owned());
        let mono = fonts.families.entry(FontFamily::Monospace).or_default();
        if mono.is_empty() {
            mono.push("cjk_system".to_owned());
        } else {
            mono.insert(1, "cjk_system".to_owned());
        }
        loaded = Some(path.to_string_lossy().to_string());
        break;
    }
    ctx.set_fonts(fonts);
    loaded.unwrap_or_else(|| "未找到系统中文字体，使用内置字体".to_owned())
}
