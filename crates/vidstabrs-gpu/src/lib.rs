#![forbid(unsafe_code)]

//! Optional `wgpu` WGSL compute backend for `vidstabrs`.
//!
//! Provides GPU-accelerated Pass 1 local motion SAD grid search and Pass 2
//! bilinear/bicubic affine frame warping with zero `unsafe` code.

use bytemuck::{Pod, Zeroable};
use vidstabrs_core::{Field, Interpolation, LocalMotion, Vec2i};
use wgpu::util::DeviceExt;

const WARP_SHADER: &str = include_str!("shaders/warp_bicubic.wgsl");
const MOTION_SHADER: &str = include_str!("shaders/motion_sad.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WarpParams {
    width: u32,
    height: u32,
    ca: f32,
    sa: f32,
    tx: f32,
    ty: f32,
    mode: u32,
    border_val: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MotionParams {
    width: u32,
    height: u32,
    num_fields: u32,
    max_shift: i32,
    step_size: i32,
    field_size: i32,
    init_dx: i32,
    init_dy: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FieldDesc {
    x: i32,
    y: i32,
    size: i32,
    _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MotionOut {
    dx: i32,
    dy: i32,
    sad: u32,
    count: u32,
}

/// Persistent `wgpu` GPU context owning compiled Pass 1 & Pass 2 compute pipelines.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    warp_pipeline: wgpu::ComputePipeline,
    motion_pipeline: wgpu::ComputePipeline,
    adapter_name: String,
}

impl GpuContext {
    /// Initialize a `wgpu` adapter/device and compile both WGSL compute pipelines.
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "no suitable wgpu adapter found".to_string())?;

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("vidstabrs-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("request_device failed: {e}"))?;

        let warp_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vidstabrs-warp"),
            source: wgpu::ShaderSource::Wgsl(WARP_SHADER.into()),
        });
        let warp_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vidstabrs-warp-pipeline"),
            layout: None,
            module: &warp_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let motion_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vidstabrs-motion"),
            source: wgpu::ShaderSource::Wgsl(MOTION_SHADER.into()),
        });
        let motion_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vidstabrs-motion-pipeline"),
            layout: None,
            module: &motion_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            warp_pipeline,
            motion_pipeline,
            adapter_name,
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Run Pass 2 affine warp on the GPU for a single tightly packed grayscale plane.
    #[allow(clippy::too_many_arguments)]
    pub fn warp_plane(
        &self,
        src: &[u8],
        width: u32,
        height: u32,
        tx: f64,
        ty: f64,
        alpha: f64,
        zoom: f64,
        mode: Interpolation,
        border_val: u8,
    ) -> Result<Vec<u8>, String> {
        let total_px = (width as usize) * (height as usize);
        if src.len() < total_px {
            return Err("source buffer smaller than width*height".into());
        }
        let word_count = (total_px + 3) / 4;
        let padded_bytes = word_count * 4;
        let mut src_padded = vec![0u8; padded_bytes];
        src_padded[..total_px].copy_from_slice(&src[..total_px]);

        let z = (1.0 + zoom / 100.0).max(0.01);
        let inv_z = 1.0 / z;
        let ca = ((-alpha).cos() * inv_z) as f32;
        let sa = ((-alpha).sin() * inv_z) as f32;
        let params = WarpParams {
            width,
            height,
            ca,
            sa,
            tx: tx as f32,
            ty: ty as f32,
            mode: mode as u32,
            border_val: border_val as u32,
        };

        let ubuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("warp-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let sbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("warp-src"),
                contents: &src_padded,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let dbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp-dst"),
            size: padded_bytes as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp-readback"),
            size: padded_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = self.warp_pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("warp-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dbuf.as_entire_binding(),
                },
            ],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("warp-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("warp-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.warp_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(((word_count + 255) / 256) as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&dbuf, 0, &rbuf, 0, padded_bytes as u64);
        self.queue.submit(Some(enc.finish()));

        let slice = rbuf.slice(..);
        let (tx_done, rx_done) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_done.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx_done
            .recv()
            .map_err(|_| "map_async channel closed".to_string())?
            .map_err(|e| format!("map_async failed: {e}"))?;

        let data = slice.get_mapped_range();
        let out = data[..total_px].to_vec();
        drop(data);
        rbuf.unmap();
        Ok(out)
    }

    /// Create a persistent GPU warp session that reuses all GPU buffers, bind groups,
    /// and staging memory across frames at a fixed `(width, height)`.
    pub fn create_warp_session(&self, width: u32, height: u32) -> WarpSession<'_> {
        let total_px = (width as usize) * (height as usize);
        let word_count = (total_px + 3) / 4;
        let padded_bytes = (word_count * 4).max(4) as u64;

        let ubuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp-session-params"),
            size: std::mem::size_of::<WarpParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp-session-src"),
            size: padded_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp-session-dst"),
            size: padded_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp-session-readback"),
            size: padded_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = self.warp_pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("warp-session-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dbuf.as_entire_binding(),
                },
            ],
        });

        WarpSession {
            ctx: self,
            width,
            height,
            total_px,
            word_count,
            padded_bytes,
            ubuf,
            sbuf,
            dbuf,
            rbuf,
            bg,
        }
    }

    /// Run Pass 1 local motion SAD grid search on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn detect_fields(
        &self,
        prev: &[u8],
        curr: &[u8],
        width: u32,
        height: u32,
        fields: &[Field],
        max_shift: i32,
        step_size: i32,
        init_dx: i32,
        init_dy: i32,
    ) -> Result<Vec<LocalMotion>, String> {
        if fields.is_empty() {
            return Ok(Vec::new());
        }
        let total_px = (width as usize) * (height as usize);
        let word_count = (total_px + 3) / 4;
        let padded_bytes = word_count * 4;
        let mut prev_pad = vec![0u8; padded_bytes];
        let mut curr_pad = vec![0u8; padded_bytes];
        prev_pad[..total_px].copy_from_slice(&prev[..total_px]);
        curr_pad[..total_px].copy_from_slice(&curr[..total_px]);

        let params = MotionParams {
            width,
            height,
            num_fields: fields.len() as u32,
            max_shift,
            step_size,
            field_size: fields[0].size,
            init_dx,
            init_dy,
        };
        let fdesc: Vec<FieldDesc> = fields
            .iter()
            .map(|f| FieldDesc {
                x: f.x,
                y: f.y,
                size: f.size,
                _pad: 0,
            })
            .collect();
        let out_bytes = (fields.len() * std::mem::size_of::<MotionOut>()) as u64;

        let ubuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("motion-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let pbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("motion-prev"),
                contents: &prev_pad,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let cbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("motion-curr"),
                contents: &curr_pad,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let fbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("motion-fields"),
                contents: bytemuck::cast_slice(&fdesc),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let obuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("motion-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("motion-readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = self.motion_pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("motion-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: fbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: obuf.as_entire_binding(),
                },
            ],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("motion-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("motion-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.motion_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(((fields.len() + 63) / 64) as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&obuf, 0, &rbuf, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = rbuf.slice(..);
        let (tx_done, rx_done) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_done.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx_done
            .recv()
            .map_err(|_| "map_async channel closed".to_string())?
            .map_err(|e| format!("map_async failed: {e}"))?;

        let data = slice.get_mapped_range();
        let raw: &[MotionOut] = bytemuck::cast_slice(&data);
        let out = raw
            .iter()
            .zip(fields.iter())
            .map(|(m, &f)| LocalMotion {
                v: Vec2i { x: -m.dx, y: -m.dy },
                f,
                contrast: 1.0,
                match_quality: if m.count > 0 {
                    m.sad as f64 / m.count as f64
                } else {
                    f64::MAX
                },
            })
            .collect();
        drop(data);
        rbuf.unmap();
        Ok(out)
    }
}

/// Persistent GPU warp session avoiding per-frame buffer/bind-group allocations.
pub struct WarpSession<'a> {
    ctx: &'a GpuContext,
    width: u32,
    height: u32,
    total_px: usize,
    word_count: usize,
    padded_bytes: u64,
    ubuf: wgpu::Buffer,
    sbuf: wgpu::Buffer,
    dbuf: wgpu::Buffer,
    rbuf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

impl<'a> WarpSession<'a> {
    /// Upload `src` once into the reusable GPU storage buffer.
    pub fn upload_src(&self, src: &[u8]) -> Result<(), String> {
        if src.len() < self.total_px {
            return Err("source buffer smaller than width*height".into());
        }
        if self.total_px == self.padded_bytes as usize {
            self.ctx
                .queue
                .write_buffer(&self.sbuf, 0, &src[..self.total_px]);
        } else {
            let mut pad = vec![0u8; self.padded_bytes as usize];
            pad[..self.total_px].copy_from_slice(&src[..self.total_px]);
            self.ctx.queue.write_buffer(&self.sbuf, 0, &pad);
        }
        Ok(())
    }

    /// Warp `src` into caller-provided `dst` reusing all GPU buffers and bind groups.
    #[allow(clippy::too_many_arguments)]
    pub fn warp_into(
        &self,
        src: &[u8],
        dst: &mut [u8],
        tx: f64,
        ty: f64,
        alpha: f64,
        zoom: f64,
        mode: Interpolation,
        border_val: u8,
    ) -> Result<(), String> {
        if dst.len() < self.total_px {
            return Err("dest buffer smaller than width*height".into());
        }
        self.upload_src(src)?;
        let z = (1.0 + zoom / 100.0).max(0.01);
        let inv_z = 1.0 / z;
        let params = WarpParams {
            width: self.width,
            height: self.height,
            ca: ((-alpha).cos() * inv_z) as f32,
            sa: ((-alpha).sin() * inv_z) as f32,
            tx: tx as f32,
            ty: ty as f32,
            mode: mode as u32,
            border_val: border_val as u32,
        };

        self.ctx
            .queue
            .write_buffer(&self.ubuf, 0, bytemuck::bytes_of(&params));

        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("warp-session-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("warp-session-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.ctx.warp_pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(((self.word_count + 255) / 256) as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.dbuf, 0, &self.rbuf, 0, self.padded_bytes);
        self.ctx.queue.submit(Some(enc.finish()));

        let slice = self.rbuf.slice(..);
        let (tx_done, rx_done) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_done.send(r);
        });
        self.ctx.device.poll(wgpu::Maintain::Wait);
        rx_done
            .recv()
            .map_err(|_| "map_async channel closed".to_string())?
            .map_err(|e| format!("map_async failed: {e}"))?;

        let data = slice.get_mapped_range();
        dst[..self.total_px].copy_from_slice(&data[..self.total_px]);
        drop(data);
        self.rbuf.unmap();
        Ok(())
    }

    /// Execute pure GPU compute kernel without CPU readback (measures raw shader speed).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_gpu_only(
        &self,
        iters: usize,
        tx: f64,
        ty: f64,
        alpha: f64,
        zoom: f64,
        mode: Interpolation,
        border_val: u8,
    ) {
        let z = (1.0 + zoom / 100.0).max(0.01);
        let inv_z = 1.0 / z;
        let params = WarpParams {
            width: self.width,
            height: self.height,
            ca: ((-alpha).cos() * inv_z) as f32,
            sa: ((-alpha).sin() * inv_z) as f32,
            tx: tx as f32,
            ty: ty as f32,
            mode: mode as u32,
            border_val: border_val as u32,
        };
        self.ctx
            .queue
            .write_buffer(&self.ubuf, 0, bytemuck::bytes_of(&params));

        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("warp-gpu-only-enc"),
            });
        for _ in 0..iters {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("warp-gpu-only-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.ctx.warp_pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(((self.word_count + 255) / 256) as u32, 1, 1);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        self.ctx.device.poll(wgpu::Maintain::Wait);
    }
}
