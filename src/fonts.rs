//! Loads a common system CJK font and a Unicode math-symbol fallback font so
//! Chinese text and mathematical operators (`∇`, `∂`, `Ω`, `ε`, `σ`, `²`, `ᵀ`)
//! never render as tofu boxes.

use eframe::egui::{self, FontData, FontDefinitions, FontFamily};
use std::path::PathBuf;
use std::sync::Arc;

#[allow(unused_variables)]
fn collect_platform_fonts(
    win: &[(&str, u32)],
    mac: &[(&str, u32)],
    linux: &[(&str, u32)],
) -> Vec<(PathBuf, u32)> {
    #[cfg(target_os = "windows")]
    {
        let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_owned());
        let dir = PathBuf::from(windir).join("Fonts");
        win.iter()
            .map(|(name, idx)| (dir.join(name), *idx))
            .collect()
    }
    #[cfg(target_os = "macos")]
    {
        mac.iter()
            .map(|(path, idx)| (PathBuf::from(path), *idx))
            .collect()
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        linux
            .iter()
            .map(|(path, idx)| (PathBuf::from(path), *idx))
            .collect()
    }
}

fn candidate_fonts() -> Vec<(PathBuf, u32)> {
    collect_platform_fonts(
        &[
            ("msyh.ttc", 0),
            ("msyh.ttf", 0),
            ("simhei.ttf", 0),
            ("Deng.ttf", 0),
            ("simsun.ttc", 0),
            ("msjh.ttc", 0),
            ("NotoSansSC-VF.ttf", 0),
        ],
        &[
            ("/System/Library/Fonts/PingFang.ttc", 0),
            ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
            ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
            ("/Library/Fonts/Arial Unicode.ttf", 0),
        ],
        &[
            ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
            ("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", 2),
            ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
            ("/usr/share/fonts/wenquanyi/wqy-microhei/wqy-microhei.ttc", 0),
            ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 0),
            ("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", 2),
        ],
    )
}

fn candidate_math_fallback_fonts() -> Vec<(PathBuf, u32)> {
    collect_platform_fonts(
        &[
            ("seguisym.ttf", 0),
            ("cambria.ttc", 1),
            ("cambria.ttc", 0),
            ("arial.ttf", 0),
        ],
        &[
            ("/System/Library/Fonts/Apple Symbols.ttf", 0),
            ("/System/Library/Fonts/Supplemental/STIXTwoMath.otf", 0),
            ("/System/Library/Fonts/Supplemental/STIXGeneral.otf", 0),
        ],
        &[
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
            ("/usr/share/fonts/opentype/stix/STIXTwoMath-Regular.otf", 0),
            ("/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf", 0),
            ("/usr/share/fonts/truetype/freefont/FreeSans.ttf", 0),
        ],
    )
}

fn is_sfnt_tag(tag: &[u8]) -> bool {
    matches!(tag, b"\x00\x01\x00\x00" | b"OTTO" | b"true")
}

/// Validate SFNT / OpenType / TrueType Collection headers and face index so a
/// corrupted file or out-of-bounds TTC index is skipped instead of panicking
/// inside epaint on the first frame.
fn is_valid_font_candidate(bytes: &[u8], index: u32) -> bool {
    if bytes.len() < 12 {
        return false;
    }
    let tag = &bytes[0..4];
    if is_sfnt_tag(tag) {
        return index == 0;
    }
    if tag == b"ttcf" {
        let num_fonts = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if index >= num_fonts {
            return false;
        }
        let Some(entry_pos) = (index as usize)
            .checked_mul(4)
            .and_then(|off| 12usize.checked_add(off))
        else {
            return false;
        };
        let Some(entry_end) = entry_pos.checked_add(4) else {
            return false;
        };
        if entry_end > bytes.len() {
            return false;
        }
        let face_offset = u32::from_be_bytes([
            bytes[entry_pos],
            bytes[entry_pos + 1],
            bytes[entry_pos + 2],
            bytes[entry_pos + 3],
        ]) as usize;
        return face_offset
            .checked_add(4)
            .is_some_and(|end| end <= bytes.len() && is_sfnt_tag(&bytes[face_offset..end]));
    }
    false
}

fn load_first_font(candidates: Vec<(PathBuf, u32)>) -> Option<(FontData, String)> {
    for (path, index) in candidates {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        if bytes.len() < 1024 || !is_valid_font_candidate(&bytes, index) {
            continue;
        }
        let mut data = FontData::from_owned(bytes);
        data.index = index;
        return Some((data, path.to_string_lossy().to_string()));
    }
    None
}

fn format_loaded_fonts_summary(cjk_path: Option<&str>, math_path: Option<&str>) -> String {
    let primary = cjk_path.unwrap_or("未找到系统中文字体，使用内置字体");
    match math_path {
        Some(math) => format!("{primary} | 数学符号回退: {math}"),
        None => primary.to_owned(),
    }
}

/// Install the first readable CJK system font plus a Unicode math-symbol
/// fallback font. Returns a short description of which font(s) were loaded.
pub fn install_fonts(ctx: &egui::Context) -> String {
    let mut fonts = FontDefinitions::default();
    let mut cjk_path: Option<String> = None;
    let mut math_path: Option<String> = None;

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
        cjk_path = Some(path);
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
        math_path = Some(path);
    }

    ctx.set_fonts(fonts);
    format_loaded_fonts_summary(cjk_path.as_deref(), math_path.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn font_header_validation_checks_sfnt_and_ttc_bounds() {
        let ttf = b"\x00\x01\x00\x00\x00\x0c\x00\x80\x00\x03\x00\x40";
        assert!(is_valid_font_candidate(ttf, 0));
        assert!(!is_valid_font_candidate(ttf, 1));

        let otf = b"OTTO\x00\x0c\x00\x80\x00\x03\x00\x40";
        assert!(is_valid_font_candidate(otf, 0));
        assert!(!is_valid_font_candidate(b"NOTAFONT1234", 0));

        // Minimal TTC with 2 faces at offsets 20 and 24.
        let mut ttc = Vec::new();
        ttc.extend_from_slice(b"ttcf");
        ttc.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        ttc.extend_from_slice(&2u32.to_be_bytes());
        ttc.extend_from_slice(&20u32.to_be_bytes());
        ttc.extend_from_slice(&24u32.to_be_bytes());
        ttc.extend_from_slice(b"\x00\x01\x00\x00");
        ttc.extend_from_slice(b"OTTO");
        assert!(is_valid_font_candidate(&ttc, 0));
        assert!(is_valid_font_candidate(&ttc, 1));
        assert!(!is_valid_font_candidate(&ttc, 2));
    }

    #[test]
    fn loaded_fonts_summary_preserves_missing_cjk_diagnostic() {
        assert_eq!(
            format_loaded_fonts_summary(None, None),
            "未找到系统中文字体，使用内置字体"
        );
        assert_eq!(
            format_loaded_fonts_summary(None, Some("/usr/share/fonts/DejaVuSans.ttf")),
            "未找到系统中文字体，使用内置字体 | 数学符号回退: /usr/share/fonts/DejaVuSans.ttf"
        );
        assert_eq!(
            format_loaded_fonts_summary(Some("C:\\Windows\\Fonts\\msyh.ttc"), None),
            "C:\\Windows\\Fonts\\msyh.ttc"
        );
        assert_eq!(
            format_loaded_fonts_summary(
                Some("C:\\Windows\\Fonts\\msyh.ttc"),
                Some("C:\\Windows\\Fonts\\seguisym.ttf"),
            ),
            "C:\\Windows\\Fonts\\msyh.ttc | 数学符号回退: C:\\Windows\\Fonts\\seguisym.ttf"
        );
    }
}
