//! Global transform estimation, outlier rejection, camera path smoothing, and zoom calculation.

use crate::types::{
    CamPathAlgo, FrameInfo, LocalMotion, Transform, TransformConfig, Transformations,
};

/// Convert a `Transform` to a 3-element array `[x, y, alpha]`.
#[inline]
pub fn transform_to_array(t: &Transform) -> [f64; 3] {
    [t.x, t.y, t.alpha]
}

/// Convert a 3-element array `[x, y, alpha]` to a `Transform`.
#[inline]
pub fn array_to_transform(a: [f64; 3]) -> Transform {
    Transform {
        x: a[0],
        y: a[1],
        alpha: a[2],
        zoom: 0.0,
        barrel: 0.0,
        rshutter: 0.0,
        extra: 0,
    }
}

/// Compute the mean of a slice of `f64` values (0.0 if empty).
pub fn mean_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

/// Compute the median of a slice of `f64` values (0.0 if empty).
pub fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

/// Calculate rotation angle around `(cx, cy)` induced by local motion relative to a center translation.
pub fn calc_angle(lm: &LocalMotion, cx: f64, cy: f64, tx: f64, ty: f64) -> f64 {
    let rx = lm.f.x as f64 - cx;
    let ry = lm.f.y as f64 - cy;
    let r2 = rx * rx + ry * ry;
    if r2 < 16.0 {
        return 0.0;
    }
    let a1 = ry.atan2(rx);
    let a2 = (ry + lm.v.y as f64 - ty).atan2(rx + lm.v.x as f64 - tx);
    let mut da = a2 - a1;
    while da > std::f64::consts::PI {
        da -= 2.0 * std::f64::consts::PI;
    }
    while da < -std::f64::consts::PI {
        da += 2.0 * std::f64::consts::PI;
    }
    da
}

/// Simple robust motion-to-transform estimator (`vsSimpleMotionsToTransform`).
///
/// Uses median translation followed by median rotation angle over high-confidence matches.
pub fn simple_motions_to_transform(fi: &FrameInfo, motions: &[LocalMotion]) -> Transform {
    if motions.is_empty() {
        return Transform::null();
    }
    let cx = fi.width as f64 * 0.5;
    let cy = fi.height as f64 * 0.5;

    // Filter out poor matches if there are enough fields.
    let active: Vec<&LocalMotion> = if motions.len() >= 4 {
        let mut qs: Vec<f64> = motions.iter().map(|m| m.match_quality).collect();
        qs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let q_thr = (qs[(qs.len() * 3) / 4] * 1.5).max(5.0);
        let kept: Vec<&LocalMotion> = motions.iter().filter(|m| m.match_quality <= q_thr).collect();
        if kept.is_empty() {
            motions.iter().collect()
        } else {
            kept
        }
    } else {
        motions.iter().collect()
    };

    let xs: Vec<f64> = active.iter().map(|m| m.v.x as f64).collect();
    let ys: Vec<f64> = active.iter().map(|m| m.v.y as f64).collect();
    let tx = median_f64(&xs);
    let ty = median_f64(&ys);

    let angles: Vec<f64> = active
        .iter()
        .filter_map(|m| {
            let rx = m.f.x as f64 - cx;
            let ry = m.f.y as f64 - cy;
            if rx * rx + ry * ry > 100.0 {
                Some(calc_angle(m, cx, cy, tx, ty))
            } else {
                None
            }
        })
        .collect();
    let alpha = if angles.len() >= 3 {
        median_f64(&angles)
    } else {
        0.0
    };

    Transform {
        x: tx,
        y: ty,
        alpha,
        zoom: 0.0,
        barrel: 0.0,
        rshutter: 0.0,
        extra: 0,
    }
}

/// Residual objective function for 2D rigid motion `(tx, ty, alpha)` around `(cx, cy)`.
fn motion_residual_and_grad(
    motions: &[LocalMotion],
    cx: f64,
    cy: f64,
    tx: f64,
    ty: f64,
    alpha: f64,
    delta: f64,
) -> (f64, [f64; 3]) {
    let sa = alpha.sin();
    let ca = alpha.cos();
    let mut loss = 0.0;
    let mut gtx = 0.0;
    let mut gty = 0.0;
    let mut ga = 0.0;
    let mut total_w = 0.0;

    for m in motions {
        let rx = m.f.x as f64 - cx;
        let ry = m.f.y as f64 - cy;
        let px = ca * rx - sa * ry + tx;
        let py = sa * rx + ca * ry + ty;
        let ex = px - (rx + m.v.x as f64);
        let ey = py - (ry + m.v.y as f64);
        let err = (ex * ex + ey * ey).sqrt();

        // Huber loss weight for robustness against moving foreground objects.
        let w = if err <= delta {
            1.0
        } else {
            delta / err.max(1e-9)
        };
        let conf_w = m.contrast.clamp(0.1, 1.0);
        let weight = w * conf_w;

        loss += weight * err * err;
        gtx += weight * ex;
        gty += weight * ey;
        let dpx_da = -sa * rx - ca * ry;
        let dpy_da = ca * rx - sa * ry;
        ga += weight * (ex * dpx_da + ey * dpy_da);
        total_w += weight;
    }

    if total_w > 0.0 {
        let inv = 1.0 / total_w;
        (loss * inv, [gtx * inv, gty * inv, ga * inv])
    } else {
        (0.0, [0.0, 0.0, 0.0])
    }
}

/// Robust 2D rigid transform estimation from local motions (`vsMotionsToTransform`).
///
/// Initializes with `simple_motions_to_transform` and refines `(x, y, alpha)` via
/// iteratively reweighted Huber gradient descent.
pub fn motions_to_transform(fi: &FrameInfo, motions: &[LocalMotion]) -> Transform {
    if motions.is_empty() {
        return Transform::null();
    }
    let init = simple_motions_to_transform(fi, motions);
    if motions.len() < 4 {
        return init;
    }

    let cx = fi.width as f64 * 0.5;
    let cy = fi.height as f64 * 0.5;
    let mut tx = init.x;
    let mut ty = init.y;
    let mut alpha = init.alpha;
    let delta = 3.0;

    let mut step_t = 0.8;
    let mut step_a = 1e-4;
    let (mut prev_loss, _) = motion_residual_and_grad(motions, cx, cy, tx, ty, alpha, delta);

    for _ in 0..40 {
        let (_, grad) = motion_residual_and_grad(motions, cx, cy, tx, ty, alpha, delta);
        let ntx = tx - step_t * grad[0];
        let nty = ty - step_t * grad[1];
        let na = (alpha - step_a * grad[2]).clamp(-0.5, 0.5);
        let (loss, _) = motion_residual_and_grad(motions, cx, cy, ntx, nty, na, delta);
        if loss <= prev_loss {
            let improved = prev_loss - loss;
            tx = ntx;
            ty = nty;
            alpha = na;
            prev_loss = loss;
            if improved < 1e-6 {
                break;
            }
        } else {
            step_t *= 0.5;
            step_a *= 0.5;
            if step_t < 1e-4 {
                break;
            }
        }
    }

    // Clamp non-finite outputs safely.
    if !tx.is_finite() || !ty.is_finite() || !alpha.is_finite() {
        return init;
    }

    Transform {
        x: tx,
        y: ty,
        alpha,
        zoom: 0.0,
        barrel: 0.0,
        rshutter: 0.0,
        extra: 0,
    }
}

/// Convert a sequence of per-frame local motion lists into global transforms
/// (`vsLocalmotions2Transforms`).
pub fn local_motions_to_transforms(
    fi: &FrameInfo,
    conf: &TransformConfig,
    local_motions: &[Vec<LocalMotion>],
) -> Vec<Transform> {
    local_motions
        .iter()
        .map(|lms| {
            if conf.simple_motion_calculation != 0 {
                simple_motions_to_transform(fi, lms)
            } else {
                motions_to_transform(fi, lms)
            }
        })
        .collect()
}

/// Generic gradient descent optimizer used by `vsGradientDescent`.
pub fn gradient_descent(
    mut x: Vec<f64>,
    step_size: f64,
    max_iters: usize,
    tol: f64,
    mut eval: impl FnMut(&[f64]) -> f64,
) -> Vec<f64> {
    let n = x.len();
    if n == 0 || max_iters == 0 {
        return x;
    }
    let eps = 1e-6;
    let mut grad = vec![0.0; n];
    let mut step = step_size.max(1e-6);
    let mut cur_val = eval(&x);

    for _ in 0..max_iters {
        let mut gnorm2 = 0.0;
        for i in 0..n {
            let orig = x[i];
            x[i] = orig + eps;
            let f_plus = eval(&x);
            x[i] = orig - eps;
            let f_minus = eval(&x);
            x[i] = orig;
            let g = (f_plus - f_minus) / (2.0 * eps);
            grad[i] = g;
            gnorm2 += g * g;
        }
        if gnorm2.sqrt() < tol {
            break;
        }
        let mut next = x.clone();
        for i in 0..n {
            next[i] -= step * grad[i];
        }
        let next_val = eval(&next);
        if next_val < cur_val {
            x = next;
            if cur_val - next_val < tol {
                break;
            }
            cur_val = next_val;
        } else {
            step *= 0.5;
            if step < 1e-10 {
                break;
            }
        }
    }
    x
}

/// Calculate the minimum zoom percentage needed so that a frame transformed by `t`
/// has no visible black borders.
pub fn calc_required_zoom(fi: &FrameInfo, t: &Transform) -> f64 {
    let hw = fi.width as f64 * 0.5;
    let hh = fi.height as f64 * 0.5;
    if hw <= 0.0 || hh <= 0.0 {
        return 0.0;
    }
    let ca = t.alpha.cos();
    let sa = t.alpha.sin();
    let corners = [(-hw, -hh), (hw, -hh), (-hw, hh), (hw, hh)];
    let mut max_zx = 1.0f64;
    let mut max_zy = 1.0f64;
    for &(cx, cy) in &corners {
        let rx = (ca * cx - sa * cy + t.x).abs();
        let ry = (sa * cx + ca * cy + t.y).abs();
        // When we scale the source inside by z > 1, we need the inverse corners inside (-hw, hw).
        let zx = (cx.abs() + t.x.abs() + (hw * sa.abs() + hh * sa.abs() - hw * (1.0 - ca.abs())).max(0.0))
            / hw;
        let _ = (rx, ry, zx);
        let req_x = if rx > hw { rx / hw } else { 1.0 };
        let req_y = if ry > hh { ry / hh } else { 1.0 };
        if req_x > max_zx {
            max_zx = req_x;
        }
        if req_y > max_zy {
            max_zy = req_y;
        }
    }
    let z = max_zx.max(max_zy);
    ((z - 1.0) * 100.0).max(0.0)
}

/// Smooth a 1D trajectory using a Gaussian kernel with radius `smoothing`.
fn gaussian_smooth(path: &[f64], smoothing: usize) -> Vec<f64> {
    let n = path.len();
    if n == 0 || smoothing == 0 {
        return path.to_vec();
    }
    let sigma = (smoothing as f64 / 2.0).max(0.5);
    let two_sigma2 = 2.0 * sigma * sigma;
    let mut weights = Vec::with_capacity(2 * smoothing + 1);
    for k in -(smoothing as isize)..=(smoothing as isize) {
        let kf = k as f64;
        weights.push((-kf * kf / two_sigma2).exp());
    }

    let mut out = vec![0.0; n];
    for i in 0..n {
        let mut num = 0.0;
        let mut den = 0.0;
        for (idx, &w) in weights.iter().enumerate() {
            let k = idx as isize - smoothing as isize;
            let j = (i as isize + k).clamp(0, n as isize - 1) as usize;
            num += w * path[j];
            den += w;
        }
        out[i] = if den > 0.0 { num / den } else { path[i] };
    }
    out
}

/// Smooth a 1D trajectory using a box moving average with radius `smoothing`.
fn avg_smooth(path: &[f64], smoothing: usize) -> Vec<f64> {
    let n = path.len();
    if n == 0 || smoothing == 0 {
        return path.to_vec();
    }
    let mut out = vec![0.0; n];
    for i in 0..n {
        let start = i.saturating_sub(smoothing);
        let end = (i + smoothing + 1).min(n);
        let sum: f64 = path[start..end].iter().sum();
        out[i] = sum / (end - start) as f64;
    }
    out
}

/// Preprocess transforms in-place (`vsPreprocessTransforms`):
/// 1. Converts relative frame-to-frame transforms to absolute camera trajectory.
/// 2. Applies camera path smoothing (`Gaussian`, `Avg`, or `OptimalL1`).
/// 3. Computes stabilizing delta transforms `(smoothed - raw)` or `-raw` (tripod mode).
/// 4. Applies `max_shift`, `max_angle`, `opt_zoom`, and `zoom` settings.
pub fn preprocess_transforms(
    fi: &FrameInfo,
    conf: &TransformConfig,
    trans: &mut Transformations,
) {
    let n = trans.ts.len();
    if n == 0 {
        return;
    }

    // Apply invert if requested.
    if conf.invert != 0 {
        for t in &mut trans.ts {
            t.x = -t.x;
            t.y = -t.y;
            t.alpha = -t.alpha;
        }
    }

    // Accumulate relative -> absolute camera path.
    let mut cam_x = vec![0.0; n];
    let mut cam_y = vec![0.0; n];
    let mut cam_a = vec![0.0; n];
    let mut cam_z = vec![0.0; n];

    if conf.relative != 0 {
        let mut ax = 0.0;
        let mut ay = 0.0;
        let mut aa = 0.0;
        let mut az = 0.0;
        for i in 0..n {
            ax += trans.ts[i].x;
            ay += trans.ts[i].y;
            aa += trans.ts[i].alpha;
            az += trans.ts[i].zoom;
            cam_x[i] = ax;
            cam_y[i] = ay;
            cam_a[i] = aa;
            cam_z[i] = az;
        }
    } else {
        for i in 0..n {
            cam_x[i] = trans.ts[i].x;
            cam_y[i] = trans.ts[i].y;
            cam_a[i] = trans.ts[i].alpha;
            cam_z[i] = trans.ts[i].zoom;
        }
    }

    // Virtual tripod mode: relative == 0 && smoothing == 0 -> lock to reference frame 0.
    let (smooth_x, smooth_y, smooth_a) = if conf.relative == 0 && conf.smoothing == 0 {
        (vec![0.0; n], vec![0.0; n], vec![0.0; n])
    } else {
        let r = conf.smoothing.max(0) as usize;
        match conf.cam_path_algo {
            CamPathAlgo::Avg => (
                avg_smooth(&cam_x, r),
                avg_smooth(&cam_y, r),
                avg_smooth(&cam_a, r),
            ),
            CamPathAlgo::Gaussian | CamPathAlgo::OptimalL1 => {
                // Smooth camera path with Gaussian kernel (for OptimalL1 we run a second
                // gentle pass to suppress residual jitter).
                let sx = gaussian_smooth(&cam_x, r);
                let sy = gaussian_smooth(&cam_y, r);
                let sa = gaussian_smooth(&cam_a, r);
                if conf.cam_path_algo == CamPathAlgo::OptimalL1 && r > 0 {
                    (
                        gaussian_smooth(&sx, r / 2),
                        gaussian_smooth(&sy, r / 2),
                        gaussian_smooth(&sa, r / 2),
                    )
                } else {
                    (sx, sy, sa)
                }
            }
        }
    };

    let smooth_z = if conf.smooth_zoom != 0 && conf.smoothing > 0 {
        gaussian_smooth(&cam_z, conf.smoothing as usize)
    } else {
        cam_z.clone()
    };

    // Convert back to per-frame compensating transforms and enforce shift/angle limits.
    // Matches libvidstab's sign convention (cam - smooth).
    for i in 0..n {
        let mut dx = cam_x[i] - smooth_x[i];
        let mut dy = cam_y[i] - smooth_y[i];
        let mut da = cam_a[i] - smooth_a[i];

        if conf.max_shift >= 0 {
            let ms = conf.max_shift as f64;
            dx = dx.clamp(-ms, ms);
            dy = dy.clamp(-ms, ms);
        }
        if conf.max_angle >= 0.0 {
            let ma = conf.max_angle;
            da = da.clamp(-ma, ma);
        }

        trans.ts[i].x = dx;
        trans.ts[i].y = dy;
        trans.ts[i].alpha = da;
        trans.ts[i].zoom = smooth_z[i] - cam_z[i];
    }

    // Apply static/adaptive optimal zoom + user zoom offset.
    if conf.opt_zoom == 1 {
        let mut req_zooms: Vec<f64> = trans.ts.iter().map(|t| calc_required_zoom(fi, t)).collect();
        req_zooms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let static_zoom = if req_zooms.is_empty() {
            0.0
        } else {
            // 95th percentile prevents a single outlier frame from over-zooming the clip.
            req_zooms[((req_zooms.len() - 1) * 95) / 100]
        };
        for t in &mut trans.ts {
            t.zoom += static_zoom + conf.zoom;
        }
    } else if conf.opt_zoom == 2 {
        let speed = conf.zoom_speed.max(0.0);
        let mut cur_zoom = 0.0f64;
        for t in &mut trans.ts {
            let target = calc_required_zoom(fi, t);
            if target > cur_zoom {
                cur_zoom = target;
            } else if speed > 0.0 {
                cur_zoom = (cur_zoom - speed).max(target);
            }
            t.zoom += cur_zoom + conf.zoom;
        }
    } else if conf.zoom != 0.0 {
        for t in &mut trans.ts {
            t.zoom += conf.zoom;
        }
    }
}

/// Apply low-pass Gaussian smoothing directly to a `Transformations` sequence (`vsLowPassTransforms`).
pub fn low_pass_transforms(
    fi: &FrameInfo,
    conf: &TransformConfig,
    trans: &mut Transformations,
) {
    let mut cfg = conf.clone();
    cfg.cam_path_algo = CamPathAlgo::Gaussian;
    preprocess_transforms(fi, &cfg, trans);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_smoothing_reduces_jitter() {
        let fi = FrameInfo::init(320, 240, 1).unwrap();
        let conf = TransformConfig {
            relative: 1,
            smoothing: 5,
            opt_zoom: 0,
            cam_path_algo: CamPathAlgo::Gaussian,
            ..Default::default()
        };
        let mut ts = Vec::new();
        for i in 0..30 {
            let jitter = if i % 2 == 0 { 6.0 } else { -6.0 };
            ts.push(Transform {
                x: jitter,
                y: -jitter * 0.5,
                alpha: 0.0,
                zoom: 0.0,
                barrel: 0.0,
                rshutter: 0.0,
                extra: 0,
            });
        }
        let mut tr = Transformations::new(ts);
        preprocess_transforms(&fi, &conf, &mut tr);
        // Compensating transforms should be roughly opposite the jitter to cancel it out.
        let max_comp = tr.ts.iter().map(|t| t.x.abs()).fold(0.0f64, f64::max);
        assert!(max_comp > 2.0 && max_comp <= 7.0);
    }

    #[test]
    fn max_shift_and_max_angle_clamp() {
        let fi = FrameInfo::init(320, 240, 1).unwrap();
        let conf = TransformConfig {
            relative: 0,
            smoothing: 0,
            opt_zoom: 0,
            max_shift: 10,
            max_angle: 0.05,
            ..Default::default()
        };
        let mut tr = Transformations::new(vec![Transform {
            x: 50.0,
            y: -40.0,
            alpha: 0.4,
            zoom: 0.0,
            barrel: 0.0,
            rshutter: 0.0,
            extra: 0,
        }]);
        preprocess_transforms(&fi, &conf, &mut tr);
        assert_eq!(tr.ts[0].x, 10.0);
        assert_eq!(tr.ts[0].y, -10.0);
        assert!((tr.ts[0].alpha - 0.05).abs() < 1e-12);
    }
}
