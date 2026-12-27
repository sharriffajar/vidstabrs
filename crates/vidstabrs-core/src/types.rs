//! Core data types and configuration structs for `vidstabrs`.

use std::fmt;

/// Error type returned by safe `vidstabrs-core` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VsError {
    InvalidArgument(&'static str),
    UnsupportedFormat(i32),
    InvalidTrf(String),
    Io(String),
}

impl fmt::Display for VsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VsError::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            VsError::UnsupportedFormat(pf) => write!(f, "unsupported pixel format: {pf}"),
            VsError::InvalidTrf(msg) => write!(f, "invalid trf data: {msg}"),
            VsError::Io(msg) => write!(f, "io error: {msg}"),
        }
    }
}

impl std::error::Error for VsError {}

/// Global 2D similarity transform between consecutive frames.
///
/// Mirrors `VSTransform` in `libvidstab` v1.1.0.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Transform {
    pub x: f64,
    pub y: f64,
    pub alpha: f64,
    pub zoom: f64,
    pub barrel: f64,
    pub rshutter: f64,
    pub extra: i32,
}

impl Transform {
    pub const fn null() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            alpha: 0.0,
            zoom: 0.0,
            barrel: 0.0,
            rshutter: 0.0,
            extra: 0,
        }
    }

    pub fn add(self, other: Self) -> Self {
        Self {
            x: self.x + other.x,
            y: self.y + other.y,
            alpha: self.alpha + other.alpha,
            zoom: self.zoom + other.zoom,
            barrel: self.barrel + other.barrel,
            rshutter: self.rshutter + other.rshutter,
            extra: self.extra,
        }
    }

    pub fn sub(self, other: Self) -> Self {
        Self {
            x: self.x - other.x,
            y: self.y - other.y,
            alpha: self.alpha - other.alpha,
            zoom: self.zoom - other.zoom,
            barrel: self.barrel - other.barrel,
            rshutter: self.rshutter - other.rshutter,
            extra: self.extra,
        }
    }

    pub fn scale(self, s: f64) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
            alpha: self.alpha * s,
            zoom: self.zoom * s,
            barrel: self.barrel * s,
            rshutter: self.rshutter * s,
            extra: self.extra,
        }
    }
}

/// Measurement field center and square size.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Field {
    pub x: i32,
    pub y: i32,
    pub size: i32,
}

/// Integer 2D vector.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Vec2i {
    pub x: i32,
    pub y: i32,
}

/// Local motion detection measurement for a single field.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LocalMotion {
    pub v: Vec2i,
    pub f: Field,
    pub contrast: f64,
    pub match_quality: f64,
}

/// Pixel format enum matching `VSPixelFormat` in `libvidstab` v1.1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum PixelFormat {
    None = -1,
    Gray8 = 0,
    Yuv420P = 1,
    Yuv422P = 2,
    Yuv444P = 3,
    Yuv410P = 4,
    Yuv411P = 5,
    Yuv440P = 6,
    Yuva420P = 7,
    Packed = 8,
    Rgb24 = 9,
    Bgr24 = 10,
    Rgba = 11,
}

impl PixelFormat {
    pub fn from_i32(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Gray8),
            1 => Some(Self::Yuv420P),
            2 => Some(Self::Yuv422P),
            3 => Some(Self::Yuv444P),
            4 => Some(Self::Yuv410P),
            5 => Some(Self::Yuv411P),
            6 => Some(Self::Yuv440P),
            7 => Some(Self::Yuva420P),
            9 => Some(Self::Rgb24),
            10 => Some(Self::Bgr24),
            11 => Some(Self::Rgba),
            _ => None,
        }
    }

    pub fn is_packed(self) -> bool {
        matches!(self, Self::Rgb24 | Self::Bgr24 | Self::Rgba)
    }
}

/// Compute chroma plane dimension using libvidstab's ceiling shift formula.
#[inline]
pub fn chroma_size(dim: i32, log2_sub: i32) -> i32 {
    if log2_sub <= 0 {
        dim
    } else {
        -((-dim) >> log2_sub)
    }
}

/// Frame dimensions and pixel format metadata (`VSFrameInfo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameInfo {
    pub width: i32,
    pub height: i32,
    pub planes: i32,
    pub log2_chroma_w: i32,
    pub log2_chroma_h: i32,
    pub format: PixelFormat,
    pub bytes_per_pixel: i32,
}

impl FrameInfo {
    /// Initializes frame info for a given resolution and pixel format.
    /// Matches `vsFrameInfoInit` behavior observed on system `libvidstab.so.1.1`.
    pub fn init(width: i32, height: i32, format_raw: i32) -> Result<Self, VsError> {
        if width <= 0 || height <= 0 {
            return Err(VsError::InvalidArgument("width and height must be positive"));
        }
        let format = PixelFormat::from_i32(format_raw)
            .ok_or(VsError::UnsupportedFormat(format_raw))?;
        let (planes, log2_chroma_w, log2_chroma_h, bytes_per_pixel) = match format {
            PixelFormat::Gray8 => (1, 0, 0, 1),
            PixelFormat::Yuv420P => (3, 1, 1, 1),
            PixelFormat::Yuv422P => (3, 1, 0, 1),
            PixelFormat::Yuv444P => (3, 0, 0, 1),
            PixelFormat::Yuv410P => (3, 2, 2, 1),
            PixelFormat::Yuv411P => (3, 2, 0, 1),
            PixelFormat::Yuv440P => (3, 0, 1, 1),
            PixelFormat::Yuva420P => (4, 1, 1, 1),
            PixelFormat::Rgb24 | PixelFormat::Bgr24 => (0, 0, 0, 3),
            PixelFormat::Rgba => (0, 0, 0, 4),
            PixelFormat::None | PixelFormat::Packed => {
                return Err(VsError::UnsupportedFormat(format_raw))
            }
        };
        Ok(Self {
            width,
            height,
            planes,
            log2_chroma_w,
            log2_chroma_h,
            format,
            bytes_per_pixel,
        })
    }

    pub fn plane_width_subs(&self, plane: i32) -> i32 {
        match plane {
            1 | 2 => self.log2_chroma_w,
            _ => 0,
        }
    }

    pub fn plane_height_subs(&self, plane: i32) -> i32 {
        match plane {
            1 | 2 => self.log2_chroma_h,
            _ => 0,
        }
    }

    pub fn plane_width(&self, plane: i32) -> usize {
        if self.planes == 0 {
            return (self.width * self.bytes_per_pixel.max(1)).max(0) as usize;
        }
        chroma_size(self.width, self.plane_width_subs(plane)).max(0) as usize
    }

    pub fn plane_height(&self, plane: i32) -> usize {
        if self.planes == 0 {
            return self.height.max(0) as usize;
        }
        chroma_size(self.height, self.plane_height_subs(plane)).max(0) as usize
    }
}

/// Owned video frame supporting planar (up to 4 planes) and packed formats.
#[derive(Debug, Clone)]
pub struct Frame {
    pub info: FrameInfo,
    pub planes: Vec<Vec<u8>>,
    pub linesize: [usize; 4],
}

impl Frame {
    pub fn allocate(info: FrameInfo) -> Self {
        let num_planes = if info.planes == 0 {
            1
        } else {
            info.planes.clamp(1, 4) as usize
        };
        let mut planes = Vec::with_capacity(num_planes);
        let mut linesize = [0usize; 4];
        for p in 0..num_planes {
            let w = info.plane_width(p as i32);
            let h = info.plane_height(p as i32);
            planes.push(vec![0u8; w * h]);
            linesize[p] = w;
        }
        Self {
            info,
            planes,
            linesize,
        }
    }

    /// Construct a frame from borrowed plane slices (copies into owned storage).
    pub fn from_planes(info: FrameInfo, src_planes: &[(&[u8], usize)]) -> Result<Self, VsError> {
        let mut frame = Self::allocate(info);
        let num_planes = frame.planes.len();
        if src_planes.len() < num_planes {
            return Err(VsError::InvalidArgument("not enough source planes"));
        }
        for p in 0..num_planes {
            let (src, stride) = src_planes[p];
            let w = info.plane_width(p as i32);
            let h = info.plane_height(p as i32);
            if stride < w {
                return Err(VsError::InvalidArgument("source stride smaller than plane width"));
            }
            let dst_stride = frame.linesize[p];
            for y in 0..h {
                let s0 = y.checked_mul(stride).ok_or(VsError::InvalidArgument("stride overflow"))?;
                let s1 = s0.checked_add(w).ok_or(VsError::InvalidArgument("width overflow"))?;
                if s1 > src.len() {
                    return Err(VsError::InvalidArgument("source plane buffer too small"));
                }
                let d0 = y * dst_stride;
                frame.planes[p][d0..d0 + w].copy_from_slice(&src[s0..s1]);
            }
        }
        Ok(frame)
    }
}

/// Interpolation mode used during Pass 2 frame warping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum Interpolation {
    Zero = 0,
    Linear = 1,
    #[default]
    BiLinear = 2,
    BiCubic = 3,
}

impl Interpolation {
    pub fn from_i32(value: i32) -> Self {
        match value {
            0 => Self::Zero,
            1 => Self::Linear,
            3 => Self::BiCubic,
            _ => Self::BiLinear,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Zero => "No (0)",
            Self::Linear => "Linear only horizontal (1)",
            Self::BiLinear => "Bi-Linear (2)",
            Self::BiCubic => "Bi-Cubic (3)",
        }
    }
}

/// Border handling mode for Pass 2 warping (`VSBorderType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum BorderType {
    #[default]
    KeepBorder = 0,
    CropBorder = 1,
}

impl BorderType {
    pub fn from_i32(value: i32) -> Self {
        if value == 1 {
            Self::CropBorder
        } else {
            Self::KeepBorder
        }
    }
}

/// Camera path smoothing algorithm (`VSCamPathAlgo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum CamPathAlgo {
    #[default]
    OptimalL1 = 0,
    Gaussian = 1,
    Avg = 2,
}

impl CamPathAlgo {
    pub fn from_i32(value: i32) -> Self {
        match value {
            1 => Self::Gaussian,
            2 => Self::Avg,
            _ => Self::OptimalL1,
        }
    }
}

/// Configuration for Pass 1 motion detection (`VSMotionDetectConfig`).
#[derive(Debug, Clone, PartialEq)]
pub struct MotionDetectConfig {
    pub shakiness: i32,
    pub accuracy: i32,
    pub step_size: i32,
    pub algo: i32,
    pub virtual_tripod: i32,
    pub show: i32,
    pub contrast_threshold: f64,
    pub num_threads: i32,
}

impl Default for MotionDetectConfig {
    fn default() -> Self {
        Self {
            shakiness: 5,
            accuracy: 15,
            step_size: 6,
            algo: 0,
            virtual_tripod: 0,
            show: 0,
            contrast_threshold: 0.25,
            num_threads: 0,
        }
    }
}

/// Configuration for Pass 2 transform & stabilization (`VSTransformConfig`).
#[derive(Debug, Clone, PartialEq)]
pub struct TransformConfig {
    pub relative: i32,
    pub smoothing: i32,
    pub crop: BorderType,
    pub invert: i32,
    pub zoom: f64,
    pub opt_zoom: i32,
    pub zoom_speed: f64,
    pub interpol_type: Interpolation,
    pub max_shift: i32,
    pub max_angle: f64,
    pub verbose: i32,
    pub simple_motion_calculation: i32,
    pub store_transforms: i32,
    pub smooth_zoom: i32,
    pub cam_path_algo: CamPathAlgo,
}

impl Default for TransformConfig {
    fn default() -> Self {
        Self {
            relative: 1,
            smoothing: 15,
            crop: BorderType::KeepBorder,
            invert: 0,
            zoom: 0.0,
            opt_zoom: 1,
            zoom_speed: 0.25,
            interpol_type: Interpolation::BiLinear,
            max_shift: -1,
            max_angle: -1.0,
            verbose: 0,
            simple_motion_calculation: 0,
            store_transforms: 0,
            smooth_zoom: 0,
            cam_path_algo: CamPathAlgo::OptimalL1,
        }
    }
}

/// Sequence of frame transforms (`VSTransformations`).
#[derive(Debug, Clone, Default)]
pub struct Transformations {
    pub ts: Vec<Transform>,
    pub current: usize,
    pub warned_end: bool,
}

impl Transformations {
    pub fn new(ts: Vec<Transform>) -> Self {
        Self {
            ts,
            current: 0,
            warned_end: false,
        }
    }

    pub fn next_transform(&mut self) -> Option<Transform> {
        if self.current < self.ts.len() {
            let t = self.ts[self.current];
            self.current += 1;
            Some(t)
        } else {
            self.warned_end = true;
            None
        }
    }
}
