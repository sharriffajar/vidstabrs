//! Pass 1: Pure-Rust local motion detection mirroring `libvidstab`'s algorithm.

use crate::types::{
    Field, Frame, FrameInfo, LocalMotion, MotionDetectConfig, Transform, Vec2i,
};

/// Measurement field configuration for coarse or fine detection pass.
#[derive(Debug, Clone)]
pub struct MotionDetectFields {
    pub max_shift: i32,
    pub step_size: i32,
    pub max_fields: usize,
    pub contrast_threshold: f64,
    pub field_size: i32,
    pub field_rows: i32,
    pub fields: Vec<Field>,
    pub use_offset: bool,
    pub offset: Transform,
}

/// Stateful 2-frame motion detector (`VSMotionDetect`).
#[derive(Debug, Clone)]
pub struct MotionDetector {
    pub info: FrameInfo,
    pub conf: MotionDetectConfig,
    pub fields_coarse: MotionDetectFields,
    pub fields_fine: MotionDetectFields,
    pub prev_luma: Vec<u8>,
    pub curr_luma: Vec<u8>,
    pub tmp_luma: Vec<u8>,
    pub has_seen_one_frame: bool,
    pub frame_num: i32,
}

impl MotionDetector {
    /// Initialize a motion detector for frames matching `info` and `conf`.
    pub fn new(info: FrameInfo, conf: MotionDetectConfig) -> Self {
        let w = info.width;
        let h = info.height;
        let min_dim = w.min(h).max(16);

        let shakiness = conf.shakiness.clamp(1, 10);
        let accuracy = conf.accuracy.clamp(1, 15);
        let step_size = conf.step_size.max(1);

        // Mirror libvidstab field sizing:
        // coarse covers larger shifts; fine has higher density and smaller step.
        let fine_field_size = ((min_dim / 10).max(8) / 2) * 2;
        let fine_max_shift = ((min_dim as f64) * (shakiness as f64) / 24.0)
            .round()
            .max(4.0) as i32;
        let fine_max_shift = fine_max_shift.min((min_dim - fine_field_size) / 2 - 1).max(2);
        let fine_max_fields = (accuracy as usize * 8 + 8).min(200);

        let coarse_field_size = ((min_dim / 6).max(fine_field_size) / 2) * 2;
        let coarse_max_shift = (fine_max_shift * 2)
            .min((min_dim - coarse_field_size) / 2 - 1)
            .max(2);

        let fields_fine =
            init_fields(w, h, fine_field_size, fine_max_shift, step_size, fine_max_fields, conf.contrast_threshold);
        let fields_coarse =
            init_fields(w, h, coarse_field_size, coarse_max_shift, (step_size * 2).max(2), 16, conf.contrast_threshold);

        let n = (w.max(0) as usize) * (h.max(0) as usize);
        Self {
            info,
            conf,
            fields_coarse,
            fields_fine,
            prev_luma: vec![0u8; n],
            curr_luma: vec![0u8; n],
            tmp_luma: vec![0u8; n],
            has_seen_one_frame: false,
            frame_num: 0,
        }
    }

    /// Run motion detection on a raw luma plane (`width * height` with given `stride`).
    pub fn detect_luma(&mut self, luma: &[u8], stride: usize) -> Vec<LocalMotion> {
        let w = self.info.width as usize;
        let h = self.info.height as usize;
        self.frame_num += 1;

        if w == 0 || h == 0 || stride < w || luma.len() < (h - 1) * stride + w {
            return Vec::new();
        }

        // Copy + light 3x3 box blur for noise resilience.
        box_blur_luma(luma, stride, &mut self.tmp_luma, &mut self.curr_luma, w, h);

        if !self.has_seen_one_frame {
            self.prev_luma.copy_from_slice(&self.curr_luma);
            self.has_seen_one_frame = true;
            return Vec::new();
        }

        // Step 1: coarse global shift estimate (for fast pans / large shakiness).
        let coarse_motions = detect_fields(
            &self.prev_luma,
            &self.curr_luma,
            w,
            h,
            &self.fields_coarse,
            0,
            0,
        );
        let (init_dx, init_dy) = median_shift(&coarse_motions);

        // Step 2: fine local motion vectors seeded around coarse median shift.
        let mut motions = detect_fields(
            &self.prev_luma,
            &self.curr_luma,
            w,
            h,
            &self.fields_fine,
            init_dx,
            init_dy,
        );

        // Negate to match libvidstab's (prev - curr) sign convention.
        for m in &mut motions {
            m.v.x = -m.v.x;
            m.v.y = -m.v.y;
        }

        // In normal mode update prev_luma; in virtual tripod mode keep reference frame fixed.
        if self.conf.virtual_tripod <= 0 || self.frame_num <= self.conf.virtual_tripod {
            std::mem::swap(&mut self.prev_luma, &mut self.curr_luma);
        }

        motions
    }

    /// Run motion detection on an owned `Frame`.
    pub fn detect_frame(&mut self, frame: &Frame) -> Vec<LocalMotion> {
        if frame.planes.is_empty() {
            return Vec::new();
        }
        if self.info.format.is_packed() {
            let bpp = self.info.bytes_per_pixel.max(1) as usize;
            let w = self.info.width as usize;
            let h = self.info.height as usize;
            let stride = frame.linesize[0];
            let src = &frame.planes[0];
            let mut luma = vec![0u8; w * h];
            for y in 0..h {
                for x in 0..w {
                    let idx = y * stride + x * bpp;
                    if idx + 2 < src.len() {
                        let r = src[idx] as u32;
                        let g = src[idx + 1] as u32;
                        let b = src[idx + 2] as u32;
                        luma[y * w + x] = ((77 * r + 150 * g + 29 * b) >> 8) as u8;
                    }
                }
            }
            self.detect_luma(&luma, w)
        } else {
            self.detect_luma(&frame.planes[0], frame.linesize[0])
        }
    }
}

/// Initialize evenly spaced measurement fields inside the safe inner margin.
pub fn init_fields(
    width: i32,
    height: i32,
    field_size: i32,
    max_shift: i32,
    step_size: i32,
    max_fields: usize,
    contrast_threshold: f64,
) -> MotionDetectFields {
    let field_size = field_size.max(4);
    let max_shift = max_shift.max(1);
    let border = field_size / 2 + max_shift + 1;

    let mut fields = Vec::new();
    if width > border * 2 && height > border * 2 {
        let usable_w = width - border * 2;
        let usable_h = height - border * 2;

        // Target grid size based on max_fields and aspect ratio.
        let target_cols = ((max_fields as f64 * (usable_w as f64 / usable_h.max(1) as f64))
            .sqrt()
            .ceil() as i32)
            .clamp(3, (usable_w / (field_size / 2).max(1)).max(3));
        let target_rows = ((max_fields as f64 / target_cols as f64).ceil() as i32)
            .clamp(3, (usable_h / (field_size / 2).max(1)).max(3));

        let step_x = if target_cols > 1 {
            usable_w as f64 / (target_cols - 1) as f64
        } else {
            0.0
        };
        let step_y = if target_rows > 1 {
            usable_h as f64 / (target_rows - 1) as f64
        } else {
            0.0
        };

        for r in 0..target_rows {
            for c in 0..target_cols {
                let x = border + (c as f64 * step_x).round() as i32;
                let y = border + (r as f64 * step_y).round() as i32;
                fields.push(Field {
                    x,
                    y,
                    size: field_size,
                });
            }
        }
        return MotionDetectFields {
            max_shift,
            step_size,
            max_fields,
            contrast_threshold,
            field_size,
            field_rows: target_rows,
            fields,
            use_offset: false,
            offset: Transform::null(),
        };
    }

    // Fallback: single centered field for very small frames.
    if width >= 8 && height >= 8 {
        let fsize = (width.min(height) - 4).max(4);
        fields.push(Field {
            x: width / 2,
            y: height / 2,
            size: fsize,
        });
    }

    MotionDetectFields {
        max_shift,
        step_size,
        max_fields,
        contrast_threshold,
        field_size,
        field_rows: 1,
        fields,
        use_offset: false,
        offset: Transform::null(),
    }
}

/// 3x3 separable box blur on luma plane.
pub fn box_blur_luma(
    src: &[u8],
    src_stride: usize,
    tmp: &mut [u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
) {
    if w < 3 || h < 3 {
        for y in 0..h {
            dst[y * w..(y + 1) * w].copy_from_slice(&src[y * src_stride..y * src_stride + w]);
        }
        return;
    }

    // Horizontal pass
    for y in 0..h {
        let srow = &src[y * src_stride..y * src_stride + w];
        let trow = &mut tmp[y * w..(y + 1) * w];
        trow[0] = srow[0];
        for x in 1..w - 1 {
            trow[x] = ((srow[x - 1] as u16 + srow[x] as u16 + srow[x + 1] as u16 + 1) / 3) as u8;
        }
        trow[w - 1] = srow[w - 1];
    }

    // Vertical pass
    dst[..w].copy_from_slice(&tmp[..w]);
    for y in 1..h - 1 {
        let prev = &tmp[(y - 1) * w..y * w];
        let curr = &tmp[y * w..(y + 1) * w];
        let next = &tmp[(y + 1) * w..(y + 2) * w];
        let drow = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            drow[x] = ((prev[x] as u16 + curr[x] as u16 + next[x] as u16 + 1) / 3) as u8;
        }
    }
    dst[(h - 1) * w..h * w].copy_from_slice(&tmp[(h - 1) * w..h * w]);
}

/// Compute local contrast `(max - min) / 255.0` inside a square field.
#[inline]
pub fn field_contrast(img: &[u8], w: usize, h: usize, f: &Field) -> f64 {
    let half = f.size / 2;
    let x0 = (f.x - half).max(0) as usize;
    let y0 = (f.y - half).max(0) as usize;
    let x1 = (f.x + half).min(w as i32) as usize;
    let y1 = (f.y + half).min(h as i32) as usize;
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let mut min_v = 255u8;
    let mut max_v = 0u8;
    for y in y0..y1 {
        let row = &img[y * w + x0..y * w + x1];
        for &p in row {
            if p < min_v {
                min_v = p;
            }
            if p > max_v {
                max_v = p;
            }
        }
    }
    (max_v as f64 - min_v as f64) / 255.0
}

/// Compute mean absolute difference (SAD / pixel_count) between `prev` at `f`
/// and `curr` at `f + (dx, dy)` with optional early-exit threshold `best_sad`.
#[inline]
fn field_sad(
    prev: &[u8],
    curr: &[u8],
    w: usize,
    h: usize,
    f: &Field,
    dx: i32,
    dy: i32,
    best_sad: u64,
) -> (u64, u64) {
    let half = f.size / 2;
    let px0 = f.x - half;
    let py0 = f.y - half;
    let size = (half * 2).max(1);

    let mut sad = 0u64;
    let mut count = 0u64;

    // Clamp loop bounds so we avoid per-pixel branches.
    let y_start = 0.max(-py0).max(-(py0 + dy));
    let y_end = size.min(h as i32 - py0).min(h as i32 - (py0 + dy));
    let x_start = 0.max(-px0).max(-(px0 + dx));
    let x_end = size.min(w as i32 - px0).min(w as i32 - (px0 + dx));

    if x_end <= x_start || y_end <= y_start {
        return (u64::MAX, 0);
    }

    let x_len = (x_end - x_start) as usize;
    for ry in y_start..y_end {
        let py = (py0 + ry) as usize;
        let cy = (py0 + ry + dy) as usize;
        let p_off = py * w + (px0 + x_start) as usize;
        let c_off = cy * w + (px0 + dx + x_start) as usize;
        let prow = &prev[p_off..p_off + x_len];
        let crow = &curr[c_off..c_off + x_len];
        let mut row_sad = 0u64;
        for (&a, &b) in prow.iter().zip(crow.iter()) {
            row_sad += a.abs_diff(b) as u64;
        }
        sad += row_sad;
        count += x_len as u64;
        if sad > best_sad {
            return (sad, count);
        }
    }
    (sad, count)
}

/// Detect local motions for all selected high-contrast fields using multi-scale step search.
fn detect_fields(
    prev: &[u8],
    curr: &[u8],
    w: usize,
    h: usize,
    mdf: &MotionDetectFields,
    init_dx: i32,
    init_dy: i32,
) -> Vec<LocalMotion> {
    // Score and filter fields by local contrast.
    let mut scored: Vec<(Field, f64)> = mdf
        .fields
        .iter()
        .filter_map(|&f| {
            let c = field_contrast(prev, w, h, &f);
            if c >= mdf.contrast_threshold {
                Some((f, c))
            } else {
                None
            }
        })
        .collect();

    // Keep highest-contrast fields up to max_fields.
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(mdf.max_fields);

    let max_shift = mdf.max_shift.max(1);
    let step = mdf.step_size.max(1);

    let mut out = Vec::with_capacity(scored.len());
    for (f, contrast) in scored {
        let mut best_dx = init_dx.clamp(-max_shift, max_shift);
        let mut best_dy = init_dy.clamp(-max_shift, max_shift);
        let (mut best_sad, mut best_cnt) =
            field_sad(prev, curr, w, h, &f, best_dx, best_dy, u64::MAX);

        // Coarse grid scan around (init_dx, init_dy) using step_size.
        let mut dy = -max_shift;
        while dy <= max_shift {
            let mut dx = -max_shift;
            while dx <= max_shift {
                if dx != best_dx || dy != best_dy {
                    let (s, c) = field_sad(prev, curr, w, h, &f, dx, dy, best_sad);
                    if c > 0 && s < best_sad {
                        best_sad = s;
                        best_cnt = c;
                        best_dx = dx;
                        best_dy = dy;
                    }
                }
                dx += step;
            }
            dy += step;
        }

        // Local refinement around best coarse match down to 1-pixel precision.
        let mut cur_step = (step / 2).max(1);
        while cur_step >= 1 {
            let mut improved = true;
            let mut iters = 0;
            while improved && iters < 4 {
                improved = false;
                iters += 1;
                let cx = best_dx;
                let cy = best_dy;
                for &oy in &[-cur_step, 0, cur_step] {
                    for &ox in &[-cur_step, 0, cur_step] {
                        if ox == 0 && oy == 0 {
                            continue;
                        }
                        let nx = (cx + ox).clamp(-max_shift, max_shift);
                        let ny = (cy + oy).clamp(-max_shift, max_shift);
                        if nx == best_dx && ny == best_dy {
                            continue;
                        }
                        let (s, c) = field_sad(prev, curr, w, h, &f, nx, ny, best_sad);
                        if c > 0 && s < best_sad {
                            best_sad = s;
                            best_cnt = c;
                            best_dx = nx;
                            best_dy = ny;
                            improved = true;
                        }
                    }
                }
            }
            if cur_step == 1 {
                break;
            }
            cur_step /= 2;
        }

        let match_quality = if best_cnt > 0 {
            best_sad as f64 / best_cnt as f64
        } else {
            f64::MAX
        };
        out.push(LocalMotion {
            v: Vec2i {
                x: best_dx,
                y: best_dy,
            },
            f,
            contrast,
            match_quality,
        });
    }

    out
}

fn median_shift(motions: &[LocalMotion]) -> (i32, i32) {
    if motions.is_empty() {
        return (0, 0);
    }
    let mut xs: Vec<i32> = motions.iter().map(|m| m.v.x).collect();
    let mut ys: Vec<i32> = motions.iter().map(|m| m.v.y).collect();
    xs.sort_unstable();
    ys.sort_unstable();
    let mid = xs.len() / 2;
    (xs[mid], ys[mid])
}
