//! Offscreen wgpu renderer for the 3D Graphics viewport.
//!
//! The scene is rendered into a standalone Rgba8Unorm texture with a 4x MSAA
//! colour target and a Depth32Float depth buffer, then registered with
//! `egui_wgpu::Renderer` as a native texture so egui can display it without
//! touching egui's main render pass.

use crate::geometry::SurfaceTri;
use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::RenderState;
use eframe::wgpu::{self, util::DeviceExt};
use std::borrow::Cow;

const SAMPLE_COUNT: u32 = 4;
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SurfaceVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
    scalar: f32,
    boundary_id: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    pos: [f32; 3],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SurfaceUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    light_dir: [f32; 4],
    clip_plane: [f32; 4],
    flags: [f32; 4],
    range: [f32; 4],
    misc: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineUniforms {
    view_proj: [[f32; 4]; 4],
    clip_plane: [f32; 4],
    flags: [f32; 4],
}

/// Per-frame uniforms supplied by the app/camera.
#[derive(Clone, Debug)]
pub struct FrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 3],
    pub light_dir: [f32; 3],
    pub clip_normal: [f32; 3],
    pub clip_d: f32,
    pub clip_enabled: bool,
    pub selected_boundary: u32,
    pub contour: bool,
    pub vmin: f32,
    pub vmax: f32,
    pub colormap: f32,
    pub highlight_strength: f32,
    pub bg: [f32; 4],
}

impl Default for FrameUniforms {
    fn default() -> Self {
        Self {
            view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
            camera_pos: [0.0, -1.0, 0.5],
            light_dir: [0.4, -0.6, 0.7],
            clip_normal: [1.0, 0.0, 0.0],
            clip_d: 0.0,
            clip_enabled: false,
            selected_boundary: 0,
            contour: false,
            vmin: 0.0,
            vmax: 1.0,
            colormap: 0.0,
            highlight_strength: 0.0,
            bg: [0.07, 0.09, 0.12, 1.0],
        }
    }
}

const SURFACE_ATTRS: [wgpu::VertexAttribute; 5] = [
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 24, shader_location: 2 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 36, shader_location: 3 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 40, shader_location: 4 },
];

const LINE_ATTRS: [wgpu::VertexAttribute; 2] = [
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 12, shader_location: 1 },
];

struct Offscreen {
    size: [u32; 2],
    msaa_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    #[allow(dead_code)]
    color_texture: wgpu::Texture,
    color_view: wgpu::TextureView,
    egui_id: egui::TextureId,
}

struct GpuScene {
    surface: Option<(wgpu::Buffer, u32)>,
    lines: Option<(wgpu::Buffer, u32)>,
}

pub struct ViewportRenderer {
    render_state: RenderState,
    bg_pipeline: wgpu::RenderPipeline,
    surface_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    surface_uniform: wgpu::Buffer,
    surface_bind_group: wgpu::BindGroup,
    line_uniform: wgpu::Buffer,
    line_bind_group: wgpu::BindGroup,
    offscreen: Option<Offscreen>,
    gpu_scene: Option<GpuScene>,
    uploaded_rev: u64,
}

impl ViewportRenderer {
    pub fn new(render_state: &RenderState) -> Result<Self, String> {
        let device = &render_state.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("viewport_shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("viewport.wgsl"))),
        });
        let surface_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surface_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let line_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("line_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let surface_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("surface_pipeline_layout"),
            bind_group_layouts: &[Some(&surface_bgl)],
            immediate_size: 0,
        });
        let line_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("line_pipeline_layout"),
            bind_group_layouts: &[Some(&line_bgl)],
            immediate_size: 0,
        });

        let surface_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("surface_pipeline"),
            layout: Some(&surface_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_surface"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SurfaceVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &SURFACE_ATTRS,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: SAMPLE_COUNT,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_surface"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("line_pipeline"),
            layout: Some(&line_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_line"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LineVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &LINE_ATTRS,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: SAMPLE_COUNT,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_line"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // Fullscreen gradient backdrop; shares the surface uniform buffer so
        // the viewport base colour and theme flag arrive through `misc`.
        let bg_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bg_pipeline"),
            layout: Some(&surface_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_bg"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            // The pass owns a Depth32Float attachment, so the pipeline must
            // declare a compatible state even though it never tests/writes depth.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: SAMPLE_COUNT,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_bg"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let surface_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("surface_uniform"),
            contents: bytemuck::bytes_of(&SurfaceUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let line_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("line_uniform"),
            contents: bytemuck::bytes_of(&LineUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let surface_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("surface_bind_group"),
            layout: &surface_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: surface_uniform.as_entire_binding(),
            }],
        });
        let line_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("line_bind_group"),
            layout: &line_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: line_uniform.as_entire_binding(),
            }],
        });

        Ok(Self {
            render_state: render_state.clone(),
            bg_pipeline,
            surface_pipeline,
            line_pipeline,
            surface_uniform,
            surface_bind_group,
            line_uniform,
            line_bind_group,
            offscreen: None,
            gpu_scene: None,
            uploaded_rev: u64::MAX,
        })
    }

    /// Upload CPU scene geometry if its revision changed.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_scene(
        &mut self,
        rev: u64,
        tris: &[SurfaceTri],
        wire: &[([f32; 3], [f32; 3])],
        wire_color: [f32; 4],
        arrows: &[([f32; 3], [f32; 3])],
        arrow_color: [f32; 4],
        colored_lines: &[([f32; 3], [f32; 3], [f32; 4])],
    ) {
        if self.uploaded_rev == rev {
            return;
        }
        let device = &self.render_state.device;
        let mut sv: Vec<SurfaceVertex> = Vec::with_capacity(tris.len() * 3);
        for t in tris {
            let bid = if t.boundary_id == 0 { -2.0 } else { t.boundary_id as f32 };
            for k in 0..3 {
                sv.push(SurfaceVertex {
                    pos: t.p[k],
                    normal: t.n[k],
                    color: t.color,
                    scalar: t.scalar[k],
                    boundary_id: bid,
                });
            }
        }
        let mut lv: Vec<LineVertex> =
            Vec::with_capacity((wire.len() + arrows.len() + colored_lines.len()) * 2);
        for (a, b) in wire {
            lv.push(LineVertex { pos: *a, color: wire_color });
            lv.push(LineVertex { pos: *b, color: wire_color });
        }
        for (a, b) in arrows {
            lv.push(LineVertex { pos: *a, color: arrow_color });
            lv.push(LineVertex { pos: *b, color: arrow_color });
        }
        for (a, b, col) in colored_lines {
            lv.push(LineVertex { pos: *a, color: *col });
            lv.push(LineVertex { pos: *b, color: *col });
        }
        let surface = if sv.is_empty() {
            None
        } else {
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("surface_vb"),
                contents: bytemuck::cast_slice(&sv),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            Some((buf, sv.len() as u32))
        };
        let lines = if lv.is_empty() {
            None
        } else {
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("line_vb"),
                contents: bytemuck::cast_slice(&lv),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            Some((buf, lv.len() as u32))
        };
        self.gpu_scene = Some(GpuScene { surface, lines });
        self.uploaded_rev = rev;
    }

    fn ensure_offscreen(&mut self, size_px: [u32; 2]) -> [u32; 2] {
        let max_dim = self.render_state.device.limits().max_texture_dimension_2d.max(16);
        let w = size_px[0].clamp(16, max_dim);
        let h = size_px[1].clamp(16, max_dim);
        let size = [w, h];
        if let Some(off) = &self.offscreen {
            if off.size == size {
                return size;
            }
        }
        let device = &self.render_state.device;
        let make = |label: &str, format: wgpu::TextureFormat, samples: u32, usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let msaa = make("viewport_msaa", COLOR_FORMAT, SAMPLE_COUNT, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let depth = make("viewport_depth", DEPTH_FORMAT, SAMPLE_COUNT, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let color = make(
            "viewport_color",
            COLOR_FORMAT,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let msaa_view = msaa.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
        let existing = self.offscreen.as_ref().map(|o| o.egui_id);
        let egui_id = match existing {
            Some(id) => {
                self.render_state.renderer.write().update_egui_texture_from_wgpu_texture(
                    device,
                    &color_view,
                    wgpu::FilterMode::Linear,
                    id,
                );
                id
            }
            None => self
                .render_state
                .renderer
                .write()
                .register_native_texture(device, &color_view, wgpu::FilterMode::Linear),
        };
        self.offscreen = Some(Offscreen {
            size,
            msaa_view,
            depth_view,
            color_texture: color,
            color_view,
            egui_id,
        });
        size
    }

    /// Render the scene offscreen and return the egui texture id to display.
    pub fn render(&mut self, size_px: [u32; 2], uniforms: &FrameUniforms) -> Option<egui::TextureId> {
        if size_px[0] == 0 || size_px[1] == 0 {
            return None;
        }
        let _ = self.ensure_offscreen(size_px);
        let device = &self.render_state.device;
        let queue = &self.render_state.queue;

        let su = SurfaceUniforms {
            view_proj: uniforms.view_proj,
            camera_pos: [uniforms.camera_pos[0], uniforms.camera_pos[1], uniforms.camera_pos[2], 1.0],
            light_dir: [uniforms.light_dir[0], uniforms.light_dir[1], uniforms.light_dir[2], 0.0],
            clip_plane: [
                uniforms.clip_normal[0],
                uniforms.clip_normal[1],
                uniforms.clip_normal[2],
                uniforms.clip_d,
            ],
            flags: [
                if uniforms.clip_enabled { 1.0 } else { 0.0 },
                uniforms.selected_boundary as f32,
                if uniforms.contour { 1.0 } else { 0.0 },
                uniforms.highlight_strength,
            ],
            range: [uniforms.vmin, uniforms.vmax, uniforms.colormap, 0.0],
            misc: [uniforms.bg[0], uniforms.bg[1], uniforms.bg[2], uniforms.bg[3]],
        };
        queue.write_buffer(&self.surface_uniform, 0, bytemuck::bytes_of(&su));
        let lu = LineUniforms {
            view_proj: uniforms.view_proj,
            clip_plane: su.clip_plane,
            flags: [if uniforms.clip_enabled { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.line_uniform, 0, bytemuck::bytes_of(&lu));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("viewport_encoder"),
        });
        let off = self.offscreen.as_ref()?;
        let clear = wgpu::Color {
            r: uniforms.bg[0] as f64,
            g: uniforms.bg[1] as f64,
            b: uniforms.bg[2] as f64,
            a: 1.0,
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("viewport_offscreen_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &off.msaa_view,
                    depth_slice: None,
                    resolve_target: Some(&off.color_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &off.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            // Studio-style gradient backdrop first; geometry and wireframe follow.
            pass.set_pipeline(&self.bg_pipeline);
            pass.set_bind_group(0, &self.surface_bind_group, &[]);
            pass.draw(0..3, 0..1);
            if let Some(scene) = &self.gpu_scene {
                if let Some((buf, count)) = &scene.surface {
                    pass.set_pipeline(&self.surface_pipeline);
                    pass.set_bind_group(0, &self.surface_bind_group, &[]);
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..*count, 0..1);
                }
                if let Some((buf, count)) = &scene.lines {
                    pass.set_pipeline(&self.line_pipeline);
                    pass.set_bind_group(0, &self.line_bind_group, &[]);
                    pass.set_vertex_buffer(0, buf.slice(..));
                    pass.draw(0..*count, 0..1);
                }
            }
        }
        queue.submit(Some(encoder.finish()));
        Some(off.egui_id)
    }
}
