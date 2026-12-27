#![forbid(unsafe_code)]

//! Core 2-pass video stabilization abstractions for `vidstabrs`.

/// Global 2D similarity transform between consecutive frames.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Transform {
    pub x: f64,
    pub y: f64,
    pub alpha: f64,
    pub zoom: f64,
    pub extra: i32,
}

/// Interpolation mode used during Pass 2 frame warping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    Zero,
    Linear,
    BiLinear,
    BiCubic,
}

/// Version string reported by `vidstabrs`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
