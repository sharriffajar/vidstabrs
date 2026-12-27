//! Zero-allocation-per-frame scratch buffer pool and pure-Rust multi-threaded frame warp.
//!
//! Uses only `std::thread::scope` and `#![forbid(unsafe_code)]` — zero OpenMP (`libgomp.so.1`).

use std::sync::Mutex;

use crate::types::{BorderType, Frame, Interpolation, Transform};
use crate::warp::sample_plane;

/// Reusable scratch buffer for frame processing (`curr`, `tmp`, `prev`, or output planes).
#[derive(Debug, Clone, Default)]
pub struct ScratchBuffer {
    pub data: Vec<u8>,
}

impl ScratchBuffer {
    /// Ensure capacity for at least `len` bytes, resizing with zeros only when growing.
    pub fn ensure_len(&mut self, len: usize) -> &mut [u8] {
        if self.data.len() < len {
            self.data.resize(len, 0);
        }
        &mut self.data[..len]
    }
}

/// Thread-safe reusable pool of `ScratchBuffer`s to avoid repeated heap allocations
/// during steady-state 1080p/4K stabilization pipelines.
#[derive(Debug, Default)]
pub struct ScratchPool {
    buffers: Mutex<Vec<ScratchBuffer>>,
}

impl ScratchPool {
    /// Create an empty pool.
    pub fn new() -> Self {
        Self {
            buffers: Mutex::new(Vec::new()),
        }
    }

    /// Create a pool pre-warmed with `count` buffers of `byte_len` bytes each.
    pub fn with_capacity(count: usize, byte_len: usize) -> Self {
        let mut buffers = Vec::with_capacity(count);
        for _ in 0..count {
            buffers.push(ScratchBuffer {
                data: vec![0u8; byte_len],
            });
        }
        Self {
            buffers: Mutex::new(buffers),
        }
    }

    /// Acquire a buffer of at least `min_len` bytes from the pool (or allocate a new one).
    pub fn acquire(&self, min_len: usize) -> ScratchBuffer {
        let mut buf = self
            .buffers
            .lock()
            .ok()
            .and_then(|mut g| g.pop())
            .unwrap_or_default();
        buf.ensure_len(min_len);
        buf
    }

    /// Return a buffer to the pool for reuse.
    pub fn release(&self, buf: ScratchBuffer) {
        if let Ok(mut g) = self.buffers.lock() {
            g.push(buf);
        }
    }

    /// Number of idle buffers currently held in the pool.
    pub fn idle_count(&self) -> usize {
        self.buffers.lock().map(|g| g.len()).unwrap_or(0)
    }
}

/// Multi-threaded warp of a single 2D grayscale plane using `std::thread::scope`.
///
/// Splits destination rows into horizontal stripes across `num_threads` workers
/// with zero `unsafe` and zero `libgomp.so.1` dependency.
#[allow(clippy::too_many_arguments)]
pub fn warp_plane_parallel(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: i32,
    height: i32,
    tx: f64,
    ty: f64,
    alpha: f64,
    zoom: f64,
    mode: Interpolation,
    border: BorderType,
    border_val: u8,
    num_threads: usize,
) {
    if width <= 0 || height <= 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if src_stride < w || dst_stride < w || dst.len() < (h - 1) * dst_stride + w {
        return;
    }

    let threads = num_threads.max(1).min(h);
    if threads <= 1 || w * h < 64 * 1024 {
        crate::warp::warp_plane(
            src,
            src_stride,
            dst,
            dst_stride,
            width,
            height,
            tx,
            ty,
            alpha,
            zoom,
            mode,
            border,
            border_val,
        );
        return;
    }

    // Identity fast path.
    if tx.abs() < 1e-6 && ty.abs() < 1e-6 && alpha.abs() < 1e-9 && zoom.abs() < 1e-6 {
        for y in 0..h {
            let s0 = y * src_stride;
            let d0 = y * dst_stride;
            if s0 + w <= src.len() && d0 + w <= dst.len() {
                dst[d0..d0 + w].copy_from_slice(&src[s0..s0 + w]);
            }
        }
        return;
    }

    let z = (1.0 + zoom / 100.0).max(0.01);
    let inv_z = 1.0 / z;
    let ca = (-alpha).cos() * inv_z;
    let sa = (-alpha).sin() * inv_z;
    let cx = width as f64 * 0.5;
    let cy = height as f64 * 0.5;
    let dxs_dx_fp = (ca * 65536.0).round() as i64;
    let dys_dx_fp = (sa * 65536.0).round() as i64;

    let rows_per_chunk = (h + threads - 1) / threads;
    let chunk_bytes = rows_per_chunk * dst_stride;

    std::thread::scope(|scope| {
        for (chunk_idx, dst_chunk) in dst.chunks_mut(chunk_bytes).enumerate() {
            let y_start = chunk_idx * rows_per_chunk;
            let y_end = (y_start + rows_per_chunk).min(h);
            if y_start >= y_end {
                break;
            }
            scope.spawn(move || {
                for y in y_start..y_end {
                    let dy = y as f64 - cy;
                    let row_sx0 = cx + ca * (-cx) - sa * dy - tx;
                    let row_sy0 = cy + sa * (-cx) + ca * dy - ty;
                    let mut sx_fp = (row_sx0 * 65536.0).round() as i64;
                    let mut sy_fp = (row_sy0 * 65536.0).round() as i64;

                    let local_off = (y - y_start) * dst_stride;
                    if local_off + w > dst_chunk.len() {
                        break;
                    }
                    let dst_slice = &mut dst_chunk[local_off..local_off + w];
                    for px in dst_slice.iter_mut() {
                        let def = match border {
                            BorderType::KeepBorder => *px,
                            BorderType::CropBorder => border_val,
                        };
                        *px = sample_plane(
                            mode,
                            (sx_fp >> 8) as i32,
                            (sy_fp >> 8) as i32,
                            src,
                            src_stride,
                            width,
                            height,
                            def,
                        );
                        sx_fp = sx_fp.wrapping_add(dxs_dx_fp);
                        sy_fp = sy_fp.wrapping_add(dys_dx_fp);
                    }
                }
            });
        }
    });
}

/// Multi-threaded warp of an entire planar `Frame`.
pub fn transform_planar_parallel(
    src: &Frame,
    dst: &mut Frame,
    t: &Transform,
    mode: Interpolation,
    border: BorderType,
    num_threads: usize,
) {
    let fi = &src.info;
    let num_planes = fi.planes.clamp(1, 4) as usize;
    for p in 0..num_planes {
        if p >= src.planes.len() || p >= dst.planes.len() {
            break;
        }
        let ws = fi.plane_width_subs(p as i32);
        let hs = fi.plane_height_subs(p as i32);
        let pw = fi.plane_width(p as i32) as i32;
        let ph = fi.plane_height(p as i32) as i32;
        let ptx = t.x / (1 << ws) as f64;
        let pty = t.y / (1 << hs) as f64;
        let border_val = if p == 1 || p == 2 { 128 } else { 0 };
        warp_plane_parallel(
            &src.planes[p],
            src.linesize[p],
            &mut dst.planes[p],
            dst.linesize[p],
            pw,
            ph,
            ptx,
            pty,
            t.alpha,
            t.zoom,
            mode,
            border,
            border_val,
            num_threads,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::warp::warp_plane;

    #[test]
    fn scratch_pool_reuses_buffers() {
        let pool = ScratchPool::with_capacity(2, 1024);
        assert_eq!(pool.idle_count(), 2);
        let b1 = pool.acquire(512);
        assert_eq!(pool.idle_count(), 1);
        assert!(b1.data.len() >= 1024);
        pool.release(b1);
        assert_eq!(pool.idle_count(), 2);
    }

    #[test]
    fn parallel_warp_is_bit_exact_with_single_thread() {
        let (w, h) = (512, 256);
        let src: Vec<u8> = (0..(w * h))
            .map(|i: usize| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xFF) as u8)
            .collect();
        let mut dst_seq = vec![0u8; w * h];
        let mut dst_par = vec![0u8; w * h];

        warp_plane(
            &src,
            w,
            &mut dst_seq,
            w,
            w as i32,
            h as i32,
            4.25,
            -2.75,
            0.03,
            1.5,
            Interpolation::BiCubic,
            BorderType::CropBorder,
            0,
        );
        warp_plane_parallel(
            &src,
            w,
            &mut dst_par,
            w,
            w as i32,
            h as i32,
            4.25,
            -2.75,
            0.03,
            1.5,
            Interpolation::BiCubic,
            BorderType::CropBorder,
            0,
            4,
        );
        assert_eq!(dst_seq, dst_par);
    }
}
