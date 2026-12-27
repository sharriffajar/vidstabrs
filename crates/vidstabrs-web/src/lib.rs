#![forbid(unsafe_code)]

//! WebAssembly (`wasm-bindgen`) bindings for the `vidstabrs` Motion Vector Visualizer.
//!
//! 100% safe Rust (`#![forbid(unsafe_code)]`) running directly in the browser.

use std::fmt::Write as _;

use vidstabrs_core::{
    motions_to_transform, parse_local_motions_file, preprocess_transforms, warp_packed,
    BorderType, CamPathAlgo, Frame, FrameInfo, Interpolation, MotionDetectConfig, MotionDetector,
    Transform, TransformConfig, Transformations,
};
use wasm_bindgen::prelude::*;

/// Return the `vidstabrs` engine version.
#[wasm_bindgen]
pub fn version() -> String {
    vidstabrs_core::VERSION.to_string()
}

/// Parse a `VID.STAB 1` `.trf` file, compute raw & smoothed camera trajectories,
/// and return structured JSON for browser visualization.
#[wasm_bindgen]
pub fn analyze_trf_json(
    trf_text: &str,
    width: i32,
    height: i32,
    smoothing: i32,
    opt_algo: i32,
    opt_zoom: i32,
    max_shift: i32,
) -> Result<String, JsValue> {
    let fi = FrameInfo::init(width.max(16), height.max(16), 1)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let frames =
        parse_local_motions_file(trf_text).map_err(|e| JsValue::from_str(&e.to_string()))?;

    let raw_rel: Vec<Transform> = frames
        .iter()
        .map(|lms| motions_to_transform(&fi, lms))
        .collect();

    // Accumulate relative -> absolute raw camera path for plotting.
    let mut raw_abs = Vec::with_capacity(raw_rel.len());
    let (mut ax, mut ay, mut aa) = (0.0, 0.0, 0.0);
    for t in &raw_rel {
        ax += t.x;
        ay += t.y;
        aa += t.alpha;
        raw_abs.push((ax, ay, aa));
    }

    let conf = TransformConfig {
        relative: 1,
        smoothing: smoothing.max(0),
        cam_path_algo: CamPathAlgo::from_i32(opt_algo),
        opt_zoom: opt_zoom.clamp(0, 2),
        max_shift,
        ..Default::default()
    };

    let mut trans = Transformations::new(raw_rel.clone());
    preprocess_transforms(&fi, &conf, &mut trans);

    let mut out = String::with_capacity(trf_text.len() + 2048);
    let _ = write!(
        out,
        "{{\"width\":{},\"height\":{},\"frames\":[",
        fi.width, fi.height
    );
    for (i, lms) in frames.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let (rx, ry, ra) = raw_abs[i];
        let comp = trans.ts[i];
        // Smoothed absolute camera path = raw_abs - compensating delta
        let sx = rx - comp.x;
        let sy = ry - comp.y;
        let sa = ra - comp.alpha;
        let _ = write!(
            out,
            "{{\"idx\":{},\"raw\":{{\"x\":{:.4},\"y\":{:.4},\"a\":{:.6}}},\"smooth\":{{\"x\":{:.4},\"y\":{:.4},\"a\":{:.6}}},\"comp\":{{\"x\":{:.4},\"y\":{:.4},\"a\":{:.6},\"z\":{:.4}}},\"vectors\":[",
            i, rx, ry, ra, sx, sy, sa, comp.x, comp.y, comp.alpha, comp.zoom
        );
        for (j, lm) in lms.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "[{},{},{},{},{},{:.4},{:.4}]",
                lm.f.x, lm.f.y, lm.v.x, lm.v.y, lm.f.size, lm.contrast, lm.match_quality
            );
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    Ok(out)
}

/// Run Pass 1 local motion detection between two RGBA canvas frames.
#[wasm_bindgen]
pub fn detect_motion_rgba_json(
    prev_rgba: &[u8],
    curr_rgba: &[u8],
    width: i32,
    height: i32,
    shakiness: i32,
    accuracy: i32,
    contrast_threshold: f64,
) -> Result<String, JsValue> {
    let fi = FrameInfo::init(width, height, 11).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| JsValue::from_str("dimension overflow"))?;
    if prev_rgba.len() < expected || curr_rgba.len() < expected {
        return Err(JsValue::from_str("RGBA buffer too small"));
    }

    let conf = MotionDetectConfig {
        shakiness,
        accuracy,
        contrast_threshold,
        ..Default::default()
    };
    let mut det = MotionDetector::new(fi, conf);
    let f0 = Frame::from_planes(fi, &[(&prev_rgba[..expected], (width * 4) as usize)])
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let f1 = Frame::from_planes(fi, &[(&curr_rgba[..expected], (width * 4) as usize)])
        .map_err(|e| JsValue::from_str(&e.to_string()))?;

    let _ = det.detect_frame(&f0);
    let lms = det.detect_frame(&f1);
    let tr = motions_to_transform(&fi, &lms);

    let mut out = String::from("{\"transform\":");
    let _ = write!(
        out,
        "{{\"x\":{:.4},\"y\":{:.4},\"a\":{:.6}}},\"vectors\":[",
        tr.x, tr.y, tr.alpha
    );
    for (j, lm) in lms.iter().enumerate() {
        if j > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "[{},{},{},{},{},{:.4},{:.4}]",
            lm.f.x, lm.f.y, lm.v.x, lm.v.y, lm.f.size, lm.contrast, lm.match_quality
        );
    }
    out.push_str("]}");
    Ok(out)
}

/// Run Pass 2 affine warp directly on an RGBA buffer in WebAssembly.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn warp_rgba(
    src_rgba: &[u8],
    width: i32,
    height: i32,
    tx: f64,
    ty: f64,
    alpha: f64,
    zoom: f64,
    interpol: i32,
    crop_black: bool,
) -> Result<Vec<u8>, JsValue> {
    if width <= 0 || height <= 0 {
        return Err(JsValue::from_str("dimensions must be positive"));
    }
    let stride = (width as usize) * 4;
    let total = stride
        .checked_mul(height as usize)
        .ok_or_else(|| JsValue::from_str("dimension overflow"))?;
    if src_rgba.len() < total {
        return Err(JsValue::from_str("RGBA buffer too small"));
    }
    let mut dst = vec![0u8; total];
    let t = Transform {
        x: tx,
        y: ty,
        alpha,
        zoom,
        ..Transform::null()
    };
    let border = if crop_black {
        BorderType::CropBorder
    } else {
        BorderType::KeepBorder
    };
    warp_packed(
        &src_rgba[..total],
        stride,
        &mut dst,
        stride,
        width,
        height,
        4,
        &t,
        Interpolation::from_i32(interpol),
        border,
    );
    Ok(dst)
}
