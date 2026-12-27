#![forbid(unsafe_code)]

//! Core 2-pass video stabilization engine for `vidstabrs`.
//!
//! This crate is 100% safe Rust (`#![forbid(unsafe_code)]`) with zero OpenMP dependencies.

pub mod motion;
pub mod pool;
pub mod smooth;
pub mod trf;
pub mod types;
pub mod warp;

pub use motion::{box_blur_luma, field_contrast, init_fields, MotionDetectFields, MotionDetector};
pub use pool::{transform_planar_parallel, warp_plane_parallel, ScratchBuffer, ScratchPool};
pub use smooth::{
    array_to_transform, calc_angle, calc_required_zoom, gradient_descent,
    local_motions_to_transforms, low_pass_transforms, mean_f64, median_f64,
    motions_to_transform, preprocess_transforms, simple_motions_to_transform, transform_to_array,
};
pub use trf::{
    format_frame_motions, format_local_motion, format_trf_header, parse_file_version,
    parse_local_motion_str, parse_local_motions_file, parse_old_transforms,
    MAX_MOTIONS_PER_FRAME, MAX_TRF_FRAMES,
};
pub use types::{
    chroma_size, BorderType, CamPathAlgo, Field, Frame, FrameInfo, Interpolation, LocalMotion,
    MotionDetectConfig, PixelFormat, Transform, TransformConfig, Transformations, Vec2i, VsError,
};
pub use warp::{
    interpolate_bicubic, interpolate_bilinear, interpolate_linear, interpolate_zero, sample_plane,
    transform_planar, warp_packed, warp_plane,
};

/// Version string reported by `vidstabrs`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
