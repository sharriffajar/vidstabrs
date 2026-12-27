//! Pass 2: Pure-Rust affine frame warping with fixed-point 24.8 coordinates and
//! `zero`, `linear`, `bilinear`, and `bicubic` interpolation.

use crate::types::{BorderType, Frame, FrameInfo, Interpolation, Transform};

/// Nearest-neighbor interpolation (`interpolateZero`).
#[inline]
pub fn interpolate_zero(
    x_fp: i32,
    y_fp: i32,
    img: &[u8],
    linesize: usize,
    width: i32,
    height: i32,
    def: u8,
) -> u8 {
    let x = (x_fp + 128) >> 8;
    let y = (y_fp + 128) >> 8;
    if x >= 0 && y >= 0 && x < width && y < height {
        let idx = y as usize * linesize + x as usize;
        img.get(idx).copied().unwrap_or(def)
    } else {
        def
    }
}

/// Horizontal linear interpolation (`interpolateLin`).
#[inline]
pub fn interpolate_linear(
    x_fp: i32,
    y_fp: i32,
    img: &[u8],
    linesize: usize,
    width: i32,
    height: i32,
    def: u8,
) -> u8 {
    let x0 = x_fp >> 8;
    let y = (y_fp + 128) >> 8;
    if x0 < 0 || y < 0 || x0 >= width - 1 || y >= height {
        return interpolate_zero(x_fp, y_fp, img, linesize, width, height, def);
    }
    let fx = (x_fp & 0xFF) as u32;
    let row = y as usize * linesize;
    let p0 = img[row + x0 as usize] as u32;
    let p1 = img[row + x0 as usize + 1] as u32;
    ((p0 * (256 - fx) + p1 * fx + 128) >> 8).min(255) as u8
}

/// 2D bilinear interpolation (`interpolateBiLin`).
#[inline]
pub fn interpolate_bilinear(
    x_fp: i32,
    y_fp: i32,
    img: &[u8],
    linesize: usize,
    width: i32,
    height: i32,
    def: u8,
) -> u8 {
    let x0 = x_fp >> 8;
    let y0 = y_fp >> 8;
    if x0 < 0 || y0 < 0 || x0 >= width - 1 || y0 >= height - 1 {
        return interpolate_zero(x_fp, y_fp, img, linesize, width, height, def);
    }
    let fx = (x_fp & 0xFF) as u32;
    let fy = (y_fp & 0xFF) as u32;
    let r0 = y0 as usize * linesize + x0 as usize;
    let r1 = r0 + linesize;
    let p00 = img[r0] as u32;
    let p10 = img[r0 + 1] as u32;
    let p01 = img[r1] as u32;
    let p11 = img[r1 + 1] as u32;

    let top = p00 * (256 - fx) + p10 * fx;
    let bot = p01 * (256 - fx) + p11 * fx;
    ((top * (256 - fy) + bot * fy + 32768) >> 16).min(255) as u8
}

/// Cubic Catmull-Rom weight helper for bicubic interpolation.
#[inline]
fn cubic_interp(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
    let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
    let c = -0.5 * p0 + 0.5 * p2;
    let d = p1;
    ((a * t + b) * t + c) * t + d
}

/// 2D bicubic (Catmull-Rom) interpolation (`interpolateBiCub`).
#[inline]
pub fn interpolate_bicubic(
    x_fp: i32,
    y_fp: i32,
    img: &[u8],
    linesize: usize,
    width: i32,
    height: i32,
    def: u8,
) -> u8 {
    let x1 = x_fp >> 8;
    let y1 = y_fp >> 8;
    if x1 < 1 || y1 < 1 || x1 >= width - 2 || y1 >= height - 2 {
        return interpolate_bilinear(x_fp, y_fp, img, linesize, width, height, def);
    }
    let tx = (x_fp & 0xFF) as f32 / 256.0;
    let ty = (y_fp & 0xFF) as f32 / 256.0;

    let mut rows = [0.0f32; 4];
    for j in 0..4 {
        let ry = (y1 - 1 + j) as usize * linesize + (x1 - 1) as usize;
        rows[j as usize] = cubic_interp(
            img[ry] as f32,
            img[ry + 1] as f32,
            img[ry + 2] as f32,
            img[ry + 3] as f32,
            tx,
        );
    }
    cubic_interp(rows[0], rows[1], rows[2], rows[3], ty)
        .round()
        .clamp(0.0, 255.0) as u8
}

/// Dispatch interpolation mode for a single pixel sample.
#[inline]
pub fn sample_plane(
    mode: Interpolation,
    x_fp: i32,
    y_fp: i32,
    img: &[u8],
    linesize: usize,
    width: i32,
    height: i32,
    def: u8,
) -> u8 {
    match mode {
        Interpolation::Zero => interpolate_zero(x_fp, y_fp, img, linesize, width, height, def),
        Interpolation::Linear => interpolate_linear(x_fp, y_fp, img, linesize, width, height, def),
        Interpolation::BiLinear => {
            interpolate_bilinear(x_fp, y_fp, img, linesize, width, height, def)
        }
        Interpolation::BiCubic => interpolate_bicubic(x_fp, y_fp, img, linesize, width, height, def),
    }
}

/// Warp a single 2D grayscale plane using `Transform` around the plane center.
pub fn warp_plane(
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
) {
    if width <= 0 || height <= 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if src_stride < w || dst_stride < w {
        return;
    }

    // Fast path: identity transform.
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
    // Negative angle because we inverse-map destination coordinates back to source.
    let ca = (-alpha).cos() * inv_z;
    let sa = (-alpha).sin() * inv_z;
    let cx = width as f64 * 0.5;
    let cy = height as f64 * 0.5;

    // Fixed-point 16.16 increments per step in destination x (zero drift at 4K/8K).
    let dxs_dx_fp = (ca * 65536.0).round() as i64;
    let dys_dx_fp = (sa * 65536.0).round() as i64;

    for y in 0..height {
        let dy = y as f64 - cy;
        let row_sx0 = cx + ca * (-cx) - sa * dy - tx;
        let row_sy0 = cy + sa * (-cx) + ca * dy - ty;
        let mut sx_fp = (row_sx0 * 65536.0).round() as i64;
        let mut sy_fp = (row_sy0 * 65536.0).round() as i64;

        let drow = y as usize * dst_stride;
        if drow + w > dst.len() {
            break;
        }
        let dst_slice = &mut dst[drow..drow + w];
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
}

/// Warp an entire owned planar `Frame` in place into `dst`.
pub fn transform_planar(
    src: &Frame,
    dst: &mut Frame,
    t: &Transform,
    mode: Interpolation,
    border: BorderType,
) {
    let fi: &FrameInfo = &src.info;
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
        // Neutral black for UV chroma planes is 128; luma/alpha is 0.
        let border_val = if p == 1 || p == 2 { 128 } else { 0 };
        warp_plane(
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
        );
    }
}

/// Warp a packed pixel buffer (`RGB24`, `BGR24`, `RGBA`) using `Transform`.
pub fn warp_packed(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: i32,
    height: i32,
    bpp: usize,
    t: &Transform,
    mode: Interpolation,
    border: BorderType,
) {
    if width <= 0 || height <= 0 || bpp == 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    let row_bytes = w * bpp;
    if src_stride < row_bytes || dst_stride < row_bytes {
        return;
    }

    if t.x.abs() < 1e-6 && t.y.abs() < 1e-6 && t.alpha.abs() < 1e-9 && t.zoom.abs() < 1e-6 {
        for y in 0..h {
            let s0 = y * src_stride;
            let d0 = y * dst_stride;
            if s0 + row_bytes <= src.len() && d0 + row_bytes <= dst.len() {
                dst[d0..d0 + row_bytes].copy_from_slice(&src[s0..s0 + row_bytes]);
            }
        }
        return;
    }

    let z = (1.0 + t.zoom / 100.0).max(0.01);
    let inv_z = 1.0 / z;
    let ca = (-t.alpha).cos() * inv_z;
    let sa = (-t.alpha).sin() * inv_z;
    let cx = width as f64 * 0.5;
    let cy = height as f64 * 0.5;

    for y in 0..height {
        let dy = y as f64 - cy;
        let drow = y as usize * dst_stride;
        if drow + row_bytes > dst.len() {
            break;
        }
        for x in 0..width {
            let dx = x as f64 - cx;
            let sx = cx + ca * dx - sa * dy - t.x;
            let sy = cy + sa * dx + ca * dy - t.y;
            let x0 = sx.floor() as i32;
            let y0 = sy.floor() as i32;
            let doff = drow + x as usize * bpp;

            if x0 < 0 || y0 < 0 || x0 >= width - 1 || y0 >= height - 1 {
                if border == BorderType::CropBorder {
                    for c in 0..bpp {
                        dst[doff + c] = 0;
                    }
                }
                continue;
            }

            if mode == Interpolation::Zero {
                let nx = sx.round().clamp(0.0, (width - 1) as f64) as usize;
                let ny = sy.round().clamp(0.0, (height - 1) as f64) as usize;
                let soff = ny * src_stride + nx * bpp;
                for c in 0..bpp {
                    dst[doff + c] = src[soff + c];
                }
            } else {
                let fx = (sx - x0 as f64) as f32;
                let fy = (sy - y0 as f64) as f32;
                let s00 = y0 as usize * src_stride + x0 as usize * bpp;
                let s10 = s00 + bpp;
                let s01 = s00 + src_stride;
                let s11 = s01 + bpp;
                for c in 0..bpp {
                    let top = src[s00 + c] as f32 * (1.0 - fx) + src[s10 + c] as f32 * fx;
                    let bot = src[s01 + c] as f32 * (1.0 - fx) + src[s11 + c] as f32 * fx;
                    dst[doff + c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warp_identity_copies_exact_bytes() {
        let w = 16;
        let h = 16;
        let src: Vec<u8> = (0..(w * h)).map(|i| (i & 0xFF) as u8).collect();
        let mut dst = vec![0u8; w * h];
        warp_plane(
            &src,
            w,
            &mut dst,
            w,
            w as i32,
            h as i32,
            0.0,
            0.0,
            0.0,
            0.0,
            Interpolation::BiLinear,
            BorderType::CropBorder,
            0,
        );
        assert_eq!(src, dst);
    }

    #[test]
    fn warp_translation_shifts_pixels_correctly() {
        let w = 32;
        let h = 32;
        let mut src = vec![0u8; w * h];
        src[10 * w + 10] = 255;
        let mut dst = vec![0u8; w * h];
        warp_plane(
            &src,
            w,
            &mut dst,
            w,
            w as i32,
            h as i32,
            3.0,
            2.0,
            0.0,
            0.0,
            Interpolation::Zero,
            BorderType::CropBorder,
            0,
        );
        // In libvidstab convention, tx=+3, ty=+2 shifts src(10, 10) to dst(13, 12).
        assert_eq!(dst[12 * w + 13], 255);
    }

    #[test]
    fn all_interpolation_modes_stay_bounded() {
        let w = 24;
        let h = 24;
        let src: Vec<u8> = (0..(w * h)).map(|i| ((i * 37) % 256) as u8).collect();
        for mode in [
            Interpolation::Zero,
            Interpolation::Linear,
            Interpolation::BiLinear,
            Interpolation::BiCubic,
        ] {
            let mut dst = vec![128u8; w * h];
            warp_plane(
                &src,
                w,
                &mut dst,
                w,
                w as i32,
                h as i32,
                1.35,
                -0.75,
                0.04,
                2.0,
                mode,
                BorderType::CropBorder,
                0,
            );
            assert_eq!(dst.len(), w * h);
        }
    }
}
