//! GPU-independent native GIF / PNG sequence frame encoder and atomic disk writer (#85).
//!
//! Decoupled from `egui`/`wgpu` so encoding, scaling, loop headers, error handling,
//! and temp-file cleanup can be verified in headless three-platform CI tests.

use crate::model::{
    AnimationExportConfig, AnimationFormat, AnimationFrameSource, StudyKind, ANIM_MAX_FPS,
    ANIM_MAX_LOOP_COUNT, ANIM_MAX_RES_SCALE, ANIM_MIN_FPS, ANIM_MIN_RES_SCALE,
};
use image::codecs::gif::{GifDecoder, GifEncoder, Repeat};
use image::codecs::png::PngEncoder;
use image::imageops::FilterType;
use image::{AnimationDecoder, Delay, ExtendedColorType, Frame, ImageEncoder, RgbaImage};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Upper bound on encoded frame width/height (stays safely within GIF's 16-bit header).
pub const MAX_ANIMATION_DIM: u32 = 8192;

static TEMP_NONCE: AtomicU64 = AtomicU64::new(1);

/// Validated in-memory 8-bit RGBA frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl RgbaFrame {
    /// Construct a validated RGBA frame (fail-closed on zero dimensions, overflow, or length mismatch).
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!("帧尺寸不能为 0 ({width}x{height})"));
        }
        if width > MAX_ANIMATION_DIM || height > MAX_ANIMATION_DIM {
            return Err(format!(
                "帧尺寸 ({width}x{height}) 超过最大限制 {MAX_ANIMATION_DIM}"
            ));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "帧缓冲区字节数溢出".to_owned())?;
        if rgba.len() != expected {
            return Err(format!(
                "RGBA 字节长度 ({}) 与尺寸 {width}x{height} 不匹配（期望 {expected}）",
                rgba.len()
            ));
        }
        Ok(Self { width, height, rgba })
    }

    /// Crop a sub-rectangle `[x..x+w, y..y+h]` clamped within frame bounds.
    pub fn crop(&self, x: u32, y: u32, w: u32, h: u32) -> Result<Self, String> {
        if x >= self.width || y >= self.height || w == 0 || h == 0 {
            return Err("裁剪区域无效或超出帧边界".to_owned());
        }
        let cw = w.min(self.width - x);
        let ch = h.min(self.height - y);
        if cw == 0 || ch == 0 {
            return Err("裁剪后帧尺寸为 0".to_owned());
        }
        let mut out = Vec::with_capacity((cw as usize) * (ch as usize) * 4);
        let src_stride = (self.width as usize) * 4;
        let row_bytes = (cw as usize) * 4;
        let x_off = (x as usize) * 4;
        for row in 0..(ch as usize) {
            let start = ((y as usize) + row) * src_stride + x_off;
            out.extend_from_slice(&self.rgba[start..start + row_bytes]);
        }
        Self::new(cw, ch, out)
    }

    /// Scale the frame by `scale` (`ANIM_MIN_RES_SCALE..=ANIM_MAX_RES_SCALE`).
    pub fn scaled(&self, scale: f32) -> Result<Self, String> {
        if !scale.is_finite() || !(ANIM_MIN_RES_SCALE..=ANIM_MAX_RES_SCALE).contains(&scale) {
            return Err(format!(
                "分辨率倍率 ({scale}) 必须位于 {ANIM_MIN_RES_SCALE}..={ANIM_MAX_RES_SCALE} 之间"
            ));
        }
        if (scale - 1.0).abs() < 1e-4 {
            return Ok(self.clone());
        }
        let max_w_scale = MAX_ANIMATION_DIM as f32 / self.width as f32;
        let max_h_scale = MAX_ANIMATION_DIM as f32 / self.height as f32;
        let eff_scale = scale.min(max_w_scale).min(max_h_scale);
        let target_w = ((self.width as f32) * eff_scale)
            .round()
            .clamp(1.0, MAX_ANIMATION_DIM as f32) as u32;
        let target_h = ((self.height as f32) * eff_scale)
            .round()
            .clamp(1.0, MAX_ANIMATION_DIM as f32) as u32;
        self.resize_exact(target_w, target_h)
    }

    /// Resize the frame to exact `(target_w, target_h)` using bilinear triangle filtering.
    pub fn resize_exact(&self, target_w: u32, target_h: u32) -> Result<Self, String> {
        if target_w == 0 || target_h == 0 {
            return Err(format!("目标帧尺寸不能为 0 ({target_w}x{target_h})"));
        }
        if target_w > MAX_ANIMATION_DIM || target_h > MAX_ANIMATION_DIM {
            return Err(format!(
                "目标帧尺寸 ({target_w}x{target_h}) 超过最大限制 {MAX_ANIMATION_DIM}"
            ));
        }
        if self.width == target_w && self.height == target_h {
            return Ok(self.clone());
        }
        let img = RgbaImage::from_raw(self.width, self.height, self.rgba.clone())
            .ok_or_else(|| "无法构造 RGBA 图像缓冲区".to_owned())?;
        let resized = image::imageops::resize(&img, target_w, target_h, FilterType::Triangle);
        Self::new(target_w, target_h, resized.into_raw())
    }
}

/// Summary returned upon successful completion of an animation export.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimationExportSummary {
    pub format: AnimationFormat,
    pub output_path: PathBuf,
    pub frames_written: usize,
    pub width: u32,
    pub height: u32,
}

/// Decoded GIF metadata used for verification and regression testing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GifMetadata {
    pub width: u16,
    pub height: u16,
    pub frame_count: usize,
    /// `None` if no NETSCAPE2.0 loop extension block was present; `Some(0)` = infinite loop;
    /// `Some(n)` = finite repeat count stored in the NETSCAPE2.0 header.
    pub repeat: Option<u16>,
    /// Per-frame delay in centiseconds (1/100 s), as encoded in GIF graphic control extensions.
    pub frame_delays_cs: Vec<u16>,
}

/// Resolved frame plan for one of the three supported animation frame sources.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimationFramePlan {
    pub source: AnimationFrameSource,
    pub total_frames: usize,
}

/// Availability summary of all three animation frame sources for the current solution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnimationSourceAvailability {
    pub transient_steps: Option<usize>,
    pub harmonic_phase: bool,
    pub parametric_sweep: Option<usize>,
}

impl AnimationSourceAvailability {
    pub fn from_solution(
        _study_kind: StudyKind,
        is_transient: bool,
        case_count: usize,
        has_displacement: bool,
    ) -> Self {
        // Use the solved solution's `is_transient` flag rather than the live editable
        // `project.study.kind`, so switching study type before re-solving cannot
        // misclassify an existing parametric sweep as transient steps.
        let transient_steps = if is_transient && case_count > 0 {
            Some(case_count)
        } else {
            None
        };
        let harmonic_phase = has_displacement && case_count > 0;
        let parametric_sweep = if !is_transient && case_count >= 2 {
            Some(case_count)
        } else {
            None
        };
        Self {
            transient_steps,
            harmonic_phase,
            parametric_sweep,
        }
    }

    pub fn is_supported(self, source: AnimationFrameSource) -> bool {
        match source {
            AnimationFrameSource::TransientSteps => self.transient_steps.is_some(),
            AnimationFrameSource::HarmonicPhase => self.harmonic_phase,
            AnimationFrameSource::ParametricSweep => self.parametric_sweep.is_some(),
        }
    }

    /// Pick the most natural default frame source for the current solution.
    pub fn preferred_source(self, study_kind: StudyKind) -> Option<AnimationFrameSource> {
        if matches!(
            study_kind,
            StudyKind::FrequencyDomain | StudyKind::Eigenfrequency | StudyKind::LinearBuckling
        ) && self.harmonic_phase
        {
            return Some(AnimationFrameSource::HarmonicPhase);
        }
        if self.transient_steps.is_some_and(|n| n >= 2) {
            return Some(AnimationFrameSource::TransientSteps);
        }
        if self.parametric_sweep.is_some() {
            return Some(AnimationFrameSource::ParametricSweep);
        }
        if self.harmonic_phase {
            return Some(AnimationFrameSource::HarmonicPhase);
        }
        if self.transient_steps.is_some() {
            return Some(AnimationFrameSource::TransientSteps);
        }
        None
    }
}

/// Resolve and validate the frame plan for a requested animation source (fail-closed).
pub fn resolve_animation_frame_plan(
    config: &AnimationExportConfig,
    study_kind: StudyKind,
    is_transient: bool,
    case_count: usize,
    has_displacement: bool,
) -> Result<AnimationFramePlan, String> {
    config.validate()?;
    if case_count == 0 {
        return Err("当前求解结果不包含任何算例，无法导出动画".to_owned());
    }
    let avail = AnimationSourceAvailability::from_solution(
        study_kind,
        is_transient,
        case_count,
        has_displacement,
    );
    match config.source {
        AnimationFrameSource::TransientSteps => match avail.transient_steps {
            Some(n) => Ok(AnimationFramePlan {
                source: AnimationFrameSource::TransientSteps,
                total_frames: n,
            }),
            None => Err("当前研究不是瞬态求解结果，无法使用“瞬态时间步”帧源".to_owned()),
        },
        AnimationFrameSource::HarmonicPhase => {
            if avail.harmonic_phase {
                Ok(AnimationFramePlan {
                    source: AnimationFrameSource::HarmonicPhase,
                    total_frames: config.phase_frame_count,
                })
            } else {
                Err("当前算例不含位移场，无法使用“谐响应/变形相位”帧源".to_owned())
            }
        }
        AnimationFrameSource::ParametricSweep => match avail.parametric_sweep {
            Some(n) => Ok(AnimationFramePlan {
                source: AnimationFrameSource::ParametricSweep,
                total_frames: n,
            }),
            None => Err(
                "当前结果少于 2 个非瞬态算例，无法使用“参数扫描/多算例”帧源".to_owned(),
            ),
        },
    }
}

fn validate_gif_params(fps: u16, loop_count: u16) -> Result<(), String> {
    if !(ANIM_MIN_FPS..=ANIM_MAX_FPS).contains(&fps) {
        return Err(format!(
            "GIF 帧率 FPS ({fps}) 超出允许范围 {ANIM_MIN_FPS}..={ANIM_MAX_FPS}"
        ));
    }
    if loop_count > ANIM_MAX_LOOP_COUNT {
        return Err(format!(
            "GIF 循环次数 ({loop_count}) 超出上限 {ANIM_MAX_LOOP_COUNT}"
        ));
    }
    Ok(())
}

fn gif_repeat(loop_count: u16) -> Repeat {
    if loop_count == 0 {
        Repeat::Infinite
    } else {
        Repeat::Finite(loop_count)
    }
}

/// Compute frame `frame_idx`'s GIF delay (in centiseconds, `>= 2` = 20 ms) from the
/// difference between rounded cumulative timestamps so average FPS stays accurate
/// even when `100 / fps` is not an integer.
fn gif_frame_delay_for_index(fps: u16, frame_idx: usize) -> Delay {
    let fps_u64 = (fps.max(1)) as u64;
    let i = frame_idx as u64;
    let t0_cs = (i * 100 + fps_u64 / 2) / fps_u64;
    let t1_cs = ((i + 1) * 100 + fps_u64 / 2) / fps_u64;
    let delay_cs = t1_cs.saturating_sub(t0_cs).clamp(2, u16::MAX as u64);
    Delay::from_numer_denom_ms((delay_cs * 10) as u32, 1)
}

#[derive(Clone)]
struct WriteErrorState {
    failed: Arc<AtomicBool>,
    first_err: Arc<Mutex<Option<String>>>,
}

impl WriteErrorState {
    fn new() -> Self {
        Self {
            failed: Arc::new(AtomicBool::new(false)),
            first_err: Arc::new(Mutex::new(None)),
        }
    }

    fn record(&self, err: &std::io::Error) {
        if !self.failed.swap(true, Ordering::SeqCst) {
            if let Ok(mut guard) = self.first_err.lock() {
                *guard = Some(err.to_string());
            }
        }
    }

    fn take_error(&self) -> Option<String> {
        if self.failed.load(Ordering::SeqCst) {
            let msg = self
                .first_err
                .lock()
                .ok()
                .and_then(|g| g.clone())
                .unwrap_or_else(|| "未知 I/O 错误".to_owned());
            Some(msg)
        } else {
            None
        }
    }
}

struct ErrFlagWriter<W> {
    inner: W,
    state: WriteErrorState,
}

impl<W: Write> Write for ErrFlagWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let res = self.inner.write(buf);
        if let Err(ref e) = res {
            self.state.record(e);
        }
        res
    }

    fn flush(&mut self) -> std::io::Result<()> {
        let res = self.inner.flush();
        if let Err(ref e) = res {
            self.state.record(e);
        }
        res
    }
}

/// Encode an in-memory sequence of RGBA frames into a native GIF byte buffer.
pub fn encode_gif_bytes(
    frames: &[RgbaFrame],
    fps: u16,
    loop_count: u16,
) -> Result<Vec<u8>, String> {
    validate_gif_params(fps, loop_count)?;
    if frames.is_empty() {
        return Err("GIF 编码失败：帧序列为空".to_owned());
    }
    let (w, h) = (frames[0].width, frames[0].height);
    if w == 0 || h == 0 || w > MAX_ANIMATION_DIM || h > MAX_ANIMATION_DIM {
        return Err(format!("GIF 帧尺寸无效 ({w}x{h})"));
    }
    for (idx, f) in frames.iter().enumerate() {
        if f.width != w || f.height != h {
            return Err(format!(
                "第 {idx} 帧尺寸 ({}x{}) 与首帧 ({w}x{h}) 不一致",
                f.width, f.height
            ));
        }
        let expected = (f.width as usize)
            .checked_mul(f.height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "帧缓冲区字节数溢出".to_owned())?;
        if f.rgba.len() != expected {
            return Err(format!("第 {idx} 帧 RGBA 字节数不匹配"));
        }
    }
    let mut out = Vec::new();
    {
        let mut encoder = GifEncoder::new_with_speed(&mut out, 10);
        encoder
            .set_repeat(gif_repeat(loop_count))
            .map_err(|e| format!("设置 GIF 循环头失败: {e}"))?;
        for (idx, f) in frames.iter().enumerate() {
            let img = RgbaImage::from_raw(f.width, f.height, f.rgba.clone())
                .ok_or_else(|| format!("第 {idx} 帧 RGBA 构造失败"))?;
            let gif_frame = Frame::from_parts(img, 0, 0, gif_frame_delay_for_index(fps, idx));
            encoder
                .encode_frame(gif_frame)
                .map_err(|e| format!("编码第 {idx} 帧 GIF 失败: {e}"))?;
        }
    }
    Ok(out)
}

/// Encode a single in-memory RGBA frame into PNG bytes.
pub fn encode_png_bytes(frame: &RgbaFrame) -> Result<Vec<u8>, String> {
    if frame.width == 0 || frame.height == 0 {
        return Err(format!("PNG 帧尺寸无效 ({}x{})", frame.width, frame.height));
    }
    let expected = (frame.width as usize)
        .checked_mul(frame.height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "PNG 缓冲区字节数溢出".to_owned())?;
    if frame.rgba.len() != expected {
        return Err("PNG 帧 RGBA 字节数不匹配".to_owned());
    }
    let mut out = Vec::new();
    let encoder = PngEncoder::new(&mut out);
    encoder
        .write_image(&frame.rgba, frame.width, frame.height, ExtendedColorType::Rgba8)
        .map_err(|e| format!("PNG 编码失败: {e}"))?;
    Ok(out)
}

/// Decode and inspect GIF metadata (dimensions, frame count, NETSCAPE2.0 loop header, frame delays).
pub fn inspect_gif_bytes(bytes: &[u8]) -> Result<GifMetadata, String> {
    if bytes.len() < 13 || (&bytes[0..6] != b"GIF89a" && &bytes[0..6] != b"GIF87a") {
        return Err("无效的 GIF 文件头".to_owned());
    }
    let width = u16::from_le_bytes([bytes[6], bytes[7]]);
    let height = u16::from_le_bytes([bytes[8], bytes[9]]);
    let repeat = parse_netscape_repeat(bytes);

    let decoder = GifDecoder::new(Cursor::new(bytes))
        .map_err(|e| format!("GIF 解码失败: {e}"))?;
    let frames = decoder
        .into_frames()
        .collect_frames()
        .map_err(|e| format!("GIF 帧读取失败: {e}"))?;
    let mut frame_delays_cs = Vec::with_capacity(frames.len());
    for f in &frames {
        let (num, den) = f.delay().numer_denom_ms();
        let ms = if den == 0 { 0 } else { (num + den / 2) / den };
        frame_delays_cs.push(((ms + 5) / 10).min(u16::MAX as u32) as u16);
    }
    Ok(GifMetadata {
        width,
        height,
        frame_count: frames.len(),
        repeat,
        frame_delays_cs,
    })
}

/// Scan raw GIF89a bytes for the `NETSCAPE2.0` application extension loop count (`0` = infinite).
fn parse_netscape_repeat(bytes: &[u8]) -> Option<u16> {
    let needle = b"\x21\xFF\x0BNETSCAPE2.0\x03\x01";
    bytes.windows(needle.len() + 2).find_map(|w| {
        if w.starts_with(needle) {
            Some(u16::from_le_bytes([w[needle.len()], w[needle.len() + 1]]))
        } else {
            None
        }
    })
}

fn unique_temp_path(target: &Path) -> PathBuf {
    let nonce = TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("animation");
    target.with_file_name(format!(".{file_name}.tmp.{pid}.{nonce}"))
}

fn atomic_replace(temp_path: &Path, target_path: &Path) -> Result<(), String> {
    // `std::fs::rename` atomically replaces an existing destination on POSIX and Windows
    // without deleting the existing file on failure.
    fs::rename(temp_path, target_path).map_err(|e| {
        format!(
            "无法重命名临时文件至 {}: {e}",
            target_path.display()
        )
    })
}

enum WriterBackend {
    Gif {
        target_path: PathBuf,
        temp_path: PathBuf,
        encoder: Option<GifEncoder<BufWriter<ErrFlagWriter<File>>>>,
        err_state: WriteErrorState,
        sync_handle: Option<File>,
        fps: u16,
    },
    PngSequence {
        target_dir: PathBuf,
        created_dir: bool,
        written_files: Vec<PathBuf>,
    },
}

/// Streaming atomic disk writer for native GIF or PNG sequence exports.
///
/// Guarantees that on cancellation (`abort`), write failure, or unexpected `Drop`,
/// all temporary or partial artifacts are cleaned up so no corrupted output remains.
pub struct AnimationWriter {
    backend: WriterBackend,
    resolution_scale: f32,
    locked_dims: Option<(u32, u32)>,
    frames_written: usize,
    finalized: bool,
}

impl AnimationWriter {
    /// Open a streaming GIF writer targeting `target_path` via an atomic sibling temp file.
    pub fn new_gif(
        target_path: PathBuf,
        fps: u16,
        loop_count: u16,
        resolution_scale: f32,
    ) -> Result<Self, String> {
        validate_gif_params(fps, loop_count)?;
        if !resolution_scale.is_finite()
            || !(ANIM_MIN_RES_SCALE..=ANIM_MAX_RES_SCALE).contains(&resolution_scale)
        {
            return Err(format!(
                "分辨率倍率 ({resolution_scale}) 必须位于 {ANIM_MIN_RES_SCALE}..={ANIM_MAX_RES_SCALE} 之间"
            ));
        }
        if let Some(parent) = target_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("无法创建输出目录 {}: {e}", parent.display()))?;
            }
        }
        let temp_path = unique_temp_path(&target_path);
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
            .map_err(|e| format!("无法创建临时 GIF 文件 {}: {e}", temp_path.display()))?;
        let sync_handle = file
            .try_clone()
            .map_err(|e| {
                let _ = fs::remove_file(&temp_path);
                format!("无法复制临时 GIF 文件句柄 {}: {e}", temp_path.display())
            })?;
        let err_state = WriteErrorState::new();
        let tracked = ErrFlagWriter {
            inner: file,
            state: err_state.clone(),
        };
        let mut encoder = GifEncoder::new_with_speed(BufWriter::new(tracked), 10);
        if let Err(e) = encoder.set_repeat(gif_repeat(loop_count)) {
            drop(encoder);
            drop(sync_handle);
            let _ = fs::remove_file(&temp_path);
            return Err(format!("设置 GIF 循环头失败: {e}"));
        }
        Ok(Self {
            backend: WriterBackend::Gif {
                target_path,
                temp_path,
                encoder: Some(encoder),
                err_state,
                sync_handle: Some(sync_handle),
                fps,
            },
            resolution_scale,
            locked_dims: None,
            frames_written: 0,
            finalized: false,
        })
    }

    /// Open a streaming PNG sequence writer targeting `target_dir`.
    pub fn new_png_sequence(target_dir: PathBuf, resolution_scale: f32) -> Result<Self, String> {
        if !resolution_scale.is_finite()
            || !(ANIM_MIN_RES_SCALE..=ANIM_MAX_RES_SCALE).contains(&resolution_scale)
        {
            return Err(format!(
                "分辨率倍率 ({resolution_scale}) 必须位于 {ANIM_MIN_RES_SCALE}..={ANIM_MAX_RES_SCALE} 之间"
            ));
        }
        if let Some(parent) = target_dir.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("无法创建父目录 {}: {e}", parent.display()))?;
            }
        }
        fs::create_dir(&target_dir).map_err(|e| {
            format!(
                "无法独占创建 PNG 输出目录 {}: {e}",
                target_dir.display()
            )
        })?;
        Ok(Self {
            backend: WriterBackend::PngSequence {
                target_dir,
                created_dir: true,
                written_files: Vec::new(),
            },
            resolution_scale,
            locked_dims: None,
            frames_written: 0,
            finalized: false,
        })
    }

    /// Scale (if configured), normalize dimensions to frame 0, and write one frame.
    pub fn push_frame(&mut self, frame: &RgbaFrame) -> Result<usize, String> {
        if self.finalized {
            return Err("动画写入器已结束，无法继续写入帧".to_owned());
        }
        let prepared = match self.locked_dims {
            None => {
                let scaled = frame.scaled(self.resolution_scale)?;
                self.locked_dims = Some((scaled.width, scaled.height));
                scaled
            }
            Some((tw, th)) => frame.resize_exact(tw, th)?,
        };
        let frame_idx = self.frames_written;
        match &mut self.backend {
            WriterBackend::Gif { encoder, fps, .. } => {
                let enc = encoder
                    .as_mut()
                    .ok_or_else(|| "GIF 编码器已关闭".to_owned())?;
                let img = RgbaImage::from_raw(prepared.width, prepared.height, prepared.rgba)
                    .ok_or_else(|| format!("第 {frame_idx} 帧 RGBA 构造失败"))?;
                let gif_frame = Frame::from_parts(img, 0, 0, gif_frame_delay_for_index(*fps, frame_idx));
                enc.encode_frame(gif_frame)
                    .map_err(|e| format!("写入第 {frame_idx} 帧 GIF 失败: {e}"))?;
            }
            WriterBackend::PngSequence {
                target_dir,
                written_files,
                ..
            } => {
                let png_bytes = encode_png_bytes(&prepared)?;
                let target_file = target_dir.join(format!("frame_{frame_idx:04}.png"));
                let tmp = unique_temp_path(&target_file);
                let write_res = (|| -> Result<(), String> {
                    {
                        let mut f = OpenOptions::new()
                            .write(true)
                            .create_new(true)
                            .open(&tmp)
                            .map_err(|e| format!("无法创建临时 PNG 文件 {}: {e}", tmp.display()))?;
                        f.write_all(&png_bytes)
                            .map_err(|e| format!("写入 PNG 数据失败: {e}"))?;
                        f.flush()
                            .map_err(|e| format!("刷新 PNG 文件失败: {e}"))?;
                    }
                    atomic_replace(&tmp, &target_file)
                })();
                if let Err(e) = write_res {
                    let _ = fs::remove_file(&tmp);
                    return Err(e);
                }
                written_files.push(target_file);
            }
        }
        self.frames_written += 1;
        Ok(self.frames_written)
    }

    /// Finalize the output atomically. Fails closed (and cleans up) if zero frames were written.
    pub fn finish(mut self) -> Result<AnimationExportSummary, String> {
        if self.frames_written == 0 {
            self.cleanup_partial();
            self.finalized = true;
            return Err("未写入任何动画帧，已取消生成输出文件".to_owned());
        }
        let (width, height) = self.locked_dims.unwrap_or((0, 0));
        let frames_written = self.frames_written;
        match &mut self.backend {
            WriterBackend::Gif {
                target_path,
                temp_path,
                encoder,
                err_state,
                sync_handle,
                ..
            } => {
                // Dropping the encoder writes the GIF trailer (0x3B) and flushes BufWriter.
                // Check `err_state` and call `sync_all()` so write/flush errors during Drop
                // fail closed instead of publishing a truncated GIF.
                if let Some(enc) = encoder.take() {
                    drop(enc);
                }
                let sync_res = sync_handle.take().map(|h| {
                    let res = h.sync_all();
                    drop(h);
                    res
                });
                if let Some(io_err) = err_state.take_error() {
                    let _ = fs::remove_file(&*temp_path);
                    self.finalized = true;
                    return Err(format!("GIF 尾字节或刷盘写入失败: {io_err}"));
                }
                if let Some(Err(e)) = sync_res {
                    let _ = fs::remove_file(&*temp_path);
                    self.finalized = true;
                    return Err(format!("GIF 落盘同步失败: {e}"));
                }
                if let Err(e) = atomic_replace(temp_path, target_path) {
                    let _ = fs::remove_file(&*temp_path);
                    self.finalized = true;
                    return Err(e);
                }
                let out = target_path.clone();
                self.finalized = true;
                Ok(AnimationExportSummary {
                    format: AnimationFormat::Gif,
                    output_path: out,
                    frames_written,
                    width,
                    height,
                })
            }
            WriterBackend::PngSequence { target_dir, .. } => {
                let out = target_dir.clone();
                self.finalized = true;
                Ok(AnimationExportSummary {
                    format: AnimationFormat::PngSequence,
                    output_path: out,
                    frames_written,
                    width,
                    height,
                })
            }
        }
    }

    /// Explicitly abort the export and clean up all temporary or partial files.
    pub fn abort(mut self) {
        self.cleanup_partial();
        self.finalized = true;
    }

    fn cleanup_partial(&mut self) {
        match &mut self.backend {
            WriterBackend::Gif {
                temp_path,
                encoder,
                sync_handle,
                ..
            } => {
                let _ = encoder.take();
                let _ = sync_handle.take();
                let _ = fs::remove_file(&*temp_path);
            }
            WriterBackend::PngSequence {
                target_dir,
                created_dir,
                written_files,
            } => {
                for f in written_files.drain(..) {
                    let _ = fs::remove_file(f);
                }
                if *created_dir {
                    let _ = fs::remove_dir(&*target_dir);
                }
            }
        }
    }
}

impl Drop for AnimationWriter {
    fn drop(&mut self) {
        if !self.finalized {
            self.cleanup_partial();
            self.finalized = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_solid_frame(w: u32, h: u32, rgba: [u8; 4]) -> RgbaFrame {
        let mut buf = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&rgba);
        }
        RgbaFrame::new(w, h, buf).expect("valid solid frame")
    }

    #[test]
    fn gif_in_memory_roundtrip_verifies_frames_dims_loop_header_and_delay() {
        let frames = vec![
            make_solid_frame(32, 24, [220, 40, 40, 255]),
            make_solid_frame(32, 24, [40, 200, 60, 255]),
            make_solid_frame(32, 24, [40, 80, 230, 255]),
            make_solid_frame(32, 24, [240, 210, 30, 255]),
        ];

        // Infinite loop (`loop_count = 0`), 10 fps -> 10 cs delay.
        let gif_inf = encode_gif_bytes(&frames, 10, 0).expect("encode infinite gif");
        let meta_inf = inspect_gif_bytes(&gif_inf).expect("inspect infinite gif");
        assert_eq!(meta_inf.width, 32);
        assert_eq!(meta_inf.height, 24);
        assert_eq!(meta_inf.frame_count, 4);
        assert_eq!(meta_inf.repeat, Some(0));
        assert_eq!(meta_inf.frame_delays_cs, vec![10, 10, 10, 10]);

        // Finite loop (`loop_count = 3`), 20 fps -> 5 cs delay.
        let gif_fin = encode_gif_bytes(&frames, 20, 3).expect("encode finite gif");
        let meta_fin = inspect_gif_bytes(&gif_fin).expect("inspect finite gif");
        assert_eq!(meta_fin.frame_count, 4);
        assert_eq!(meta_fin.repeat, Some(3));
        assert_eq!(meta_fin.frame_delays_cs, vec![5, 5, 5, 5]);
    }

    #[test]
    fn png_in_memory_roundtrip_and_crop_scale_preserve_pixels_and_dims() {
        let f = make_solid_frame(40, 20, [12, 34, 56, 255]);
        let cropped = f.crop(4, 2, 16, 10).expect("crop");
        assert_eq!((cropped.width, cropped.height), (16, 10));

        let scaled_down = cropped.scaled(0.5).expect("scale 0.5x");
        assert_eq!((scaled_down.width, scaled_down.height), (8, 5));

        let scaled_up = cropped.scaled(1.5).expect("scale 1.5x");
        assert_eq!((scaled_up.width, scaled_up.height), (24, 15));

        let png_bytes = encode_png_bytes(&scaled_down).expect("encode png");
        let decoded = image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png)
            .expect("decode png")
            .to_rgba8();
        assert_eq!(decoded.dimensions(), (8, 5));
        assert_eq!(decoded.get_pixel(0, 0).0, [12, 34, 56, 255]);
    }

    #[test]
    fn invalid_inputs_fail_closed() {
        assert!(RgbaFrame::new(0, 10, Vec::new()).is_err());
        assert!(RgbaFrame::new(10, 0, Vec::new()).is_err());
        assert!(RgbaFrame::new(4, 4, vec![0u8; 10]).is_err());

        let f1 = make_solid_frame(16, 16, [255, 0, 0, 255]);
        let f2 = make_solid_frame(12, 16, [0, 255, 0, 255]);
        assert!(encode_gif_bytes(&[], 12, 0).is_err());
        assert!(encode_gif_bytes(&[f1.clone()], 0, 0).is_err());
        assert!(encode_gif_bytes(&[f1.clone()], 51, 0).is_err());
        assert!(encode_gif_bytes(&[f1.clone()], 12, 101).is_err());
        assert!(encode_gif_bytes(&[f1.clone(), f2], 12, 0).is_err());
        assert!(f1.scaled(0.1).is_err());
        assert!(f1.scaled(2.5).is_err());
        assert!(f1.scaled(f32::NAN).is_err());
        assert!(inspect_gif_bytes(b"NOT_A_GIF_HEADER").is_err());
    }

    #[test]
    fn atomic_writer_gif_and_png_finish_and_abort_cleanup() {
        let target_root = PathBuf::from(
            std::env::var_os("CARGO_TARGET_DIR").unwrap_or_else(|| std::ffi::OsString::from("target")),
        );
        let base = target_root.join(format!(
            "test_anim_{}_{}",
            std::process::id(),
            TEMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&base).expect("create temp test dir");

        let f1 = make_solid_frame(20, 16, [200, 30, 30, 255]);
        let f2 = make_solid_frame(20, 16, [30, 30, 200, 255]);

        // 1. GIF normal finish with 0.5x scale.
        let gif_path = base.join("out.gif");
        let mut w = AnimationWriter::new_gif(gif_path.clone(), 12, 2, 0.5).expect("new gif");
        assert_eq!(w.push_frame(&f1).unwrap(), 1);
        assert_eq!(w.push_frame(&f2).unwrap(), 2);
        let summary = w.finish().expect("finish gif");
        assert_eq!(summary.frames_written, 2);
        assert_eq!((summary.width, summary.height), (10, 8));
        let meta = inspect_gif_bytes(&fs::read(&gif_path).unwrap()).expect("read gif");
        assert_eq!((meta.width, meta.height, meta.frame_count, meta.repeat), (10, 8, 2, Some(2)));

        // 2. GIF abort preserves pre-existing target and leaves no `.tmp` sibling.
        let original_bytes = fs::read(&gif_path).unwrap();
        let mut aborted = AnimationWriter::new_gif(gif_path.clone(), 12, 0, 1.0).expect("new gif 2");
        aborted.push_frame(&f1).unwrap();
        aborted.abort();
        assert_eq!(fs::read(&gif_path).unwrap(), original_bytes);
        let leftover_tmps: Vec<_> = fs::read_dir(&base)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftover_tmps.is_empty(), "temp files leaked: {leftover_tmps:?}");

        // 3. GIF drop without finish cleans up temp file automatically.
        let drop_path = base.join("dropped.gif");
        {
            let mut dropped = AnimationWriter::new_gif(drop_path.clone(), 12, 0, 1.0).unwrap();
            dropped.push_frame(&f1).unwrap();
        }
        assert!(!drop_path.exists());

        // 4. Zero-frame finish fails closed and cleans up.
        let empty_path = base.join("empty.gif");
        let empty_w = AnimationWriter::new_gif(empty_path.clone(), 12, 0, 1.0).unwrap();
        assert!(empty_w.finish().is_err());
        assert!(!empty_path.exists());

        // 5. PNG sequence finish & abort cleanup.
        let png_dir = base.join("png_ok");
        let mut pw = AnimationWriter::new_png_sequence(png_dir.clone(), 1.0).unwrap();
        pw.push_frame(&f1).unwrap();
        pw.push_frame(&f2).unwrap();
        let ps = pw.finish().unwrap();
        assert_eq!(ps.frames_written, 2);
        assert!(png_dir.join("frame_0000.png").exists());
        assert!(png_dir.join("frame_0001.png").exists());

        let png_abort_dir = base.join("png_aborted");
        let mut pa = AnimationWriter::new_png_sequence(png_abort_dir.clone(), 1.0).unwrap();
        pa.push_frame(&f1).unwrap();
        assert!(png_abort_dir.join("frame_0000.png").exists());
        pa.abort();
        assert!(!png_abort_dir.exists(), "aborted PNG dir should be removed");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_animation_frame_plan_handles_all_three_sources_and_fail_closed() {
        let mut cfg = AnimationExportConfig::default();

        // Transient steps
        cfg.source = AnimationFrameSource::TransientSteps;
        let plan = resolve_animation_frame_plan(&cfg, StudyKind::Transient, true, 15, false)
            .expect("transient plan");
        assert_eq!(plan.total_frames, 15);
        assert!(resolve_animation_frame_plan(&cfg, StudyKind::Stationary, false, 1, true).is_err());

        // Harmonic / deformation phase
        cfg.source = AnimationFrameSource::HarmonicPhase;
        cfg.phase_frame_count = 30;
        let plan = resolve_animation_frame_plan(&cfg, StudyKind::FrequencyDomain, false, 5, true)
            .expect("harmonic plan");
        assert_eq!(plan.total_frames, 30);
        assert!(
            resolve_animation_frame_plan(&cfg, StudyKind::FrequencyDomain, false, 5, false).is_err()
        );

        // Parametric sweep
        cfg.source = AnimationFrameSource::ParametricSweep;
        let plan = resolve_animation_frame_plan(&cfg, StudyKind::Parametric, false, 7, false)
            .expect("parametric plan");
        assert_eq!(plan.total_frames, 7);
        assert!(resolve_animation_frame_plan(&cfg, StudyKind::Parametric, false, 1, false).is_err());
        assert!(resolve_animation_frame_plan(&cfg, StudyKind::Transient, true, 7, false).is_err());
    }

    #[test]
    fn gif_cumulative_delays_preserve_24_30_and_50_fps() {
        let f1 = make_solid_frame(4, 4, [255, 0, 0, 255]);
        let f2 = make_solid_frame(4, 4, [0, 0, 255, 255]);
        for (fps, n_frames, expected_total_cs) in [(24u16, 24usize, 100u32), (30, 30, 100), (50, 10, 20)] {
            let frames: Vec<RgbaFrame> = (0..n_frames)
                .map(|i| if i % 2 == 0 { f1.clone() } else { f2.clone() })
                .collect();
            let bytes = encode_gif_bytes(&frames, fps, 0).expect("encode gif");
            let meta = inspect_gif_bytes(&bytes).expect("inspect gif");
            assert_eq!(meta.frame_count, n_frames);
            assert!(meta.frame_delays_cs.iter().all(|&d| d >= 2));
            let sum_cs: u32 = meta.frame_delays_cs.iter().map(|&d| d as u32).sum();
            assert_eq!(sum_cs, expected_total_cs, "fps={fps} delays={:?}", meta.frame_delays_cs);
        }
        assert!(encode_gif_bytes(&[f1], 51, 0).is_err());
    }

    #[test]
    fn scaled_preserves_aspect_ratio_and_source_uses_solved_transient_flag() {
        // 4500x2000 @ 2.0x would exceed 8192 on width; both axes must scale uniformly.
        let wide = RgbaFrame {
            width: 4500,
            height: 2000,
            rgba: vec![0u8; 4500 * 2000 * 4],
        };
        let scaled = wide.scaled(2.0).expect("uniform clamp scale");
        assert_eq!(scaled.width, 8192);
        let orig_ratio = 4500.0_f64 / 2000.0_f64;
        let scaled_ratio = scaled.width as f64 / scaled.height as f64;
        assert!((orig_ratio - scaled_ratio).abs() < 0.01);

        // Changing project.study.kind to Transient without re-solving must NOT reclassify
        // a non-transient parametric sweep as transient steps.
        let avail = AnimationSourceAvailability::from_solution(
            StudyKind::Transient,
            false,
            7,
            false,
        );
        assert_eq!(avail.transient_steps, None);
        assert_eq!(avail.parametric_sweep, Some(7));
    }

    #[test]
    fn atomic_replace_preserves_target_and_png_dir_must_be_exclusive() {
        let target_root = PathBuf::from(
            std::env::var_os("CARGO_TARGET_DIR").unwrap_or_else(|| std::ffi::OsString::from("target")),
        );
        let base = target_root.join(format!(
            "test_anim_excl_{}_{}",
            std::process::id(),
            TEMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&base).expect("create test base");
        let existing = base.join("keep.gif");
        fs::write(&existing, b"EXISTING").expect("seed existing");
        let missing = base.join("does_not_exist.tmp");
        assert!(atomic_replace(&missing, &existing).is_err());
        assert_eq!(fs::read(&existing).unwrap(), b"EXISTING");

        let occupied = base.join("occupied_png");
        fs::create_dir_all(&occupied).expect("create occupied dir");
        fs::write(occupied.join("frame_0000.png"), b"OLD_FRAME").expect("seed frame");
        assert!(AnimationWriter::new_png_sequence(occupied.clone(), 1.0).is_err());
        assert_eq!(fs::read(occupied.join("frame_0000.png")).unwrap(), b"OLD_FRAME");

        let _ = fs::remove_dir_all(&base);
    }
}
