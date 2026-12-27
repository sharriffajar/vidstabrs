//! CPU (1T / MT) vs GPU (`wgpu` WGSL) benchmark harness for 1080p and 4K frames.

use std::time::Instant;
use vidstabrs_core::{
    init_fields, warp_plane, warp_plane_parallel, BorderType, Interpolation, ScratchPool,
};
use vidstabrs_gpu::GpuContext;

fn bench_resolution(name: &str, w: usize, h: usize, iters: usize, gpu: Option<&GpuContext>) {
    let src: Vec<u8> = (0..(w * h))
        .map(|i: usize| ((i.wrapping_mul(37) ^ (i >> 4)) & 0xFF) as u8)
        .collect();
    let pool = ScratchPool::with_capacity(2, w * h);
    let mut dst_buf = pool.acquire(w * h);

    // 1. CPU 1-thread bicubic warp
    let t0 = Instant::now();
    for _ in 0..iters {
        warp_plane(
            &src,
            w,
            dst_buf.ensure_len(w * h),
            w,
            w as i32,
            h as i32,
            4.25,
            -2.75,
            0.025,
            1.5,
            Interpolation::BiCubic,
            BorderType::CropBorder,
            0,
        );
    }
    let cpu_1t_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let ref_cpu = dst_buf.data[..w * h].to_vec();

    // 2. CPU multi-thread (4 threads) bicubic warp
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let t1 = Instant::now();
    for _ in 0..iters {
        warp_plane_parallel(
            &src,
            w,
            dst_buf.ensure_len(w * h),
            w,
            w as i32,
            h as i32,
            4.25,
            -2.75,
            0.025,
            1.5,
            Interpolation::BiCubic,
            BorderType::CropBorder,
            0,
            threads,
        );
    }
    let cpu_mt_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    println!(
        "[{name} {w}x{h}] CPU 1T: {cpu_1t_ms:.2} ms/frame | CPU {threads}T: {cpu_mt_ms:.2} ms/frame ({:.2}x)",
        cpu_1t_ms / cpu_mt_ms.max(0.001)
    );

    if let Some(ctx) = gpu {
        // Warmup
        let _ = ctx.warp_plane(
            &src,
            w as u32,
            h as u32,
            4.25,
            -2.75,
            0.025,
            1.5,
            Interpolation::BiCubic,
            0,
        );
        let t2 = Instant::now();
        let mut gpu_out = Vec::new();
        for _ in 0..iters {
            gpu_out = ctx
                .warp_plane(
                    &src,
                    w as u32,
                    h as u32,
                    4.25,
                    -2.75,
                    0.025,
                    1.5,
                    Interpolation::BiCubic,
                    0,
                )
                .expect("gpu warp");
        }
        let gpu_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let max_diff = ref_cpu
            .iter()
            .zip(gpu_out.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let mean_diff: f64 = ref_cpu
            .iter()
            .zip(gpu_out.iter())
            .map(|(&a, &b)| a.abs_diff(b) as f64)
            .sum::<f64>()
            / (w * h) as f64;
        println!(
            "  -> GPU ({}): {gpu_ms:.2} ms/frame ({:.2}x vs 1T) | max_diff={max_diff} mean_diff={mean_diff:.4}",
            ctx.adapter_name(),
            cpu_1t_ms / gpu_ms.max(0.001)
        );

        // Pass 1 motion SAD grid check
        let mdf = init_fields(w as i32, h as i32, 24, 16, 4, 64, 0.25);
        let tm = Instant::now();
        let lms = ctx
            .detect_fields(&src, &src, w as u32, h as u32, &mdf.fields, 16, 4, 0, 0)
            .expect("gpu motion");
        let motion_ms = tm.elapsed().as_secs_f64() * 1000.0;
        println!(
            "  -> GPU Pass 1 SAD grid ({} fields): {motion_ms:.2} ms (exact zero-shift matches: {}/{})",
            lms.len(),
            lms.iter().filter(|m| m.v.x == 0 && m.v.y == 0).count(),
            lms.len()
        );
    }

    pool.release(dst_buf);
}

fn main() {
    let gpu = match GpuContext::new() {
        Ok(ctx) => {
            println!("GPU adapter initialized: {}", ctx.adapter_name());
            Some(ctx)
        }
        Err(e) => {
            println!("No GPU adapter available ({e}); running CPU-only benchmark.");
            None
        }
    };
    bench_resolution("1080p", 1920, 1080, 10, gpu.as_ref());
    bench_resolution("4K", 3840, 2160, 5, gpu.as_ref());
}
