//! Exact `#[repr(C)]` ABI types mirroring `libvidstab.so.1.1` on x86_64 Linux.

use std::ffi::{c_char, c_double, c_int, c_short, c_void};

use vidstabrs_core::{
    BorderType, CamPathAlgo, Field, FrameInfo, Interpolation, LocalMotion, MotionDetectConfig,
    Transform, TransformConfig, Vec2i,
};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CVSFrameInfo {
    pub width: c_int,
    pub height: c_int,
    pub planes: c_int,
    pub log2_chroma_w: c_int,
    pub log2_chroma_h: c_int,
    pub p_format: c_int,
    pub bytes_per_pixel: c_int,
}

impl From<FrameInfo> for CVSFrameInfo {
    fn from(fi: FrameInfo) -> Self {
        Self {
            width: fi.width,
            height: fi.height,
            planes: fi.planes,
            log2_chroma_w: fi.log2_chroma_w,
            log2_chroma_h: fi.log2_chroma_h,
            p_format: fi.format as c_int,
            bytes_per_pixel: fi.bytes_per_pixel,
        }
    }
}

impl CVSFrameInfo {
    pub fn to_core(self) -> Option<FrameInfo> {
        FrameInfo::init(self.width, self.height, self.p_format).ok()
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CVSFrame {
    pub data: [*mut u8; 4],
    pub linesize: [c_int; 4],
}

impl Default for CVSFrame {
    fn default() -> Self {
        Self {
            data: [std::ptr::null_mut(); 4],
            linesize: [0; 4],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CVSTransform {
    pub x: c_double,
    pub y: c_double,
    pub alpha: c_double,
    pub zoom: c_double,
    pub barrel: c_double,
    pub rshutter: c_double,
    pub extra: c_int,
}

impl From<Transform> for CVSTransform {
    fn from(t: Transform) -> Self {
        Self {
            x: t.x,
            y: t.y,
            alpha: t.alpha,
            zoom: t.zoom,
            barrel: t.barrel,
            rshutter: t.rshutter,
            extra: t.extra,
        }
    }
}

impl From<CVSTransform> for Transform {
    fn from(t: CVSTransform) -> Self {
        Self {
            x: t.x,
            y: t.y,
            alpha: t.alpha,
            zoom: t.zoom,
            barrel: t.barrel,
            rshutter: t.rshutter,
            extra: t.extra,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CField {
    pub x: c_int,
    pub y: c_int,
    pub size: c_int,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CVec {
    pub x: c_int,
    pub y: c_int,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CLocalMotion {
    pub v: CVec,
    pub f: CField,
    pub contrast: c_double,
    pub match_quality: c_double,
}

impl From<LocalMotion> for CLocalMotion {
    fn from(lm: LocalMotion) -> Self {
        Self {
            v: CVec {
                x: lm.v.x,
                y: lm.v.y,
            },
            f: CField {
                x: lm.f.x,
                y: lm.f.y,
                size: lm.f.size,
            },
            contrast: lm.contrast,
            match_quality: lm.match_quality,
        }
    }
}

impl From<CLocalMotion> for LocalMotion {
    fn from(lm: CLocalMotion) -> Self {
        Self {
            v: Vec2i {
                x: lm.v.x,
                y: lm.v.y,
            },
            f: Field {
                x: lm.f.x,
                y: lm.f.y,
                size: lm.f.size,
            },
            contrast: lm.contrast,
            match_quality: lm.match_quality,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CVSVector {
    pub data: *mut *mut c_void,
    pub buffersize: c_int,
    pub nelems: c_int,
}

impl Default for CVSVector {
    fn default() -> Self {
        Self {
            data: std::ptr::null_mut(),
            buffersize: 0,
            nelems: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CVSArray {
    pub vs: *mut c_double,
    pub len: c_int,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CVSMotionDetectConfig {
    pub shakiness: c_int,
    pub accuracy: c_int,
    pub step_size: c_int,
    pub algo: c_int,
    pub virtual_tripod: c_int,
    pub show: c_int,
    pub contrast_threshold: c_double,
    pub mod_name: *const c_char,
    pub num_threads: c_int,
}

impl CVSMotionDetectConfig {
    pub fn default_with_name(mod_name: *const c_char) -> Self {
        let d = MotionDetectConfig::default();
        Self {
            shakiness: d.shakiness,
            accuracy: d.accuracy,
            step_size: d.step_size,
            algo: d.algo,
            virtual_tripod: d.virtual_tripod,
            show: d.show,
            contrast_threshold: d.contrast_threshold,
            mod_name,
            num_threads: d.num_threads,
        }
    }

    pub fn to_core(self) -> MotionDetectConfig {
        MotionDetectConfig {
            shakiness: self.shakiness,
            accuracy: self.accuracy,
            step_size: self.step_size,
            algo: self.algo,
            virtual_tripod: self.virtual_tripod,
            show: self.show,
            contrast_threshold: self.contrast_threshold,
            num_threads: self.num_threads,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CVSMotionDetectFields {
    pub max_shift: c_int,
    pub step_size: c_int,
    pub field_num: c_int,
    pub max_fields: c_int,
    pub contrast_threshold: c_double,
    pub field_size: c_int,
    pub field_rows: c_int,
    pub fields: *mut CField,
    pub use_offset: c_short,
    pub offset: CVSTransform,
}

#[repr(C)]
pub struct CVSMotionDetect {
    pub fi: CVSFrameInfo,
    pub conf: CVSMotionDetectConfig,
    pub fieldscoarse: CVSMotionDetectFields,
    pub fieldsfine: CVSMotionDetectFields,
    pub curr: CVSFrame,
    pub currorig: CVSFrame,
    pub currtmp: CVSFrame,
    pub prev: CVSFrame,
    pub has_seen_one_frame: c_short,
    pub initialized: c_int,
    pub frame_num: c_int,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CVSTransformConfig {
    pub relative: c_int,
    pub smoothing: c_int,
    pub crop: c_int,
    pub invert: c_int,
    pub zoom: c_double,
    pub opt_zoom: c_int,
    pub zoom_speed: c_double,
    pub interpol_type: c_int,
    pub max_shift: c_int,
    pub max_angle: c_double,
    pub mod_name: *const c_char,
    pub verbose: c_int,
    pub simple_motion_calculation: c_int,
    pub store_transforms: c_int,
    pub smooth_zoom: c_int,
    pub cam_path_algo: c_int,
}

impl CVSTransformConfig {
    pub fn default_with_name(mod_name: *const c_char) -> Self {
        let d = TransformConfig::default();
        Self {
            relative: d.relative,
            smoothing: d.smoothing,
            crop: d.crop as c_int,
            invert: d.invert,
            zoom: d.zoom,
            opt_zoom: d.opt_zoom,
            zoom_speed: d.zoom_speed,
            interpol_type: d.interpol_type as c_int,
            max_shift: d.max_shift,
            max_angle: d.max_angle,
            mod_name,
            verbose: d.verbose,
            simple_motion_calculation: d.simple_motion_calculation,
            store_transforms: d.store_transforms,
            smooth_zoom: d.smooth_zoom,
            cam_path_algo: d.cam_path_algo as c_int,
        }
    }

    pub fn to_core(self) -> TransformConfig {
        TransformConfig {
            relative: self.relative,
            smoothing: self.smoothing,
            crop: BorderType::from_i32(self.crop),
            invert: self.invert,
            zoom: self.zoom,
            opt_zoom: self.opt_zoom,
            zoom_speed: self.zoom_speed,
            interpol_type: Interpolation::from_i32(self.interpol_type),
            max_shift: self.max_shift,
            max_angle: self.max_angle,
            verbose: self.verbose,
            simple_motion_calculation: self.simple_motion_calculation,
            store_transforms: self.store_transforms,
            smooth_zoom: self.smooth_zoom,
            cam_path_algo: CamPathAlgo::from_i32(self.cam_path_algo),
        }
    }
}

#[repr(C)]
pub struct CVSTransformData {
    pub fi_src: CVSFrameInfo,
    pub fi_dest: CVSFrameInfo,
    pub src: CVSFrame,
    pub destbuf: CVSFrame,
    pub dest: CVSFrame,
    pub src_malloced: c_short,
    pub interpolate: *const c_void,
    pub conf: CVSTransformConfig,
    pub initialized: c_int,
}

#[repr(C)]
pub struct CVSTransformations {
    pub ts: *mut CVSTransform,
    pub current: c_int,
    pub len: c_int,
    pub warned_end: c_short,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn verify_struct_sizes_and_offsets_against_system_oracle() {
        // Verified directly against /lib/x86_64-linux-gnu/libvidstab.so.1.1
        assert_eq!(size_of::<CVSFrameInfo>(), 28);
        assert_eq!(offset_of!(CVSFrameInfo, width), 0);
        assert_eq!(offset_of!(CVSFrameInfo, height), 4);
        assert_eq!(offset_of!(CVSFrameInfo, planes), 8);
        assert_eq!(offset_of!(CVSFrameInfo, log2_chroma_w), 12);
        assert_eq!(offset_of!(CVSFrameInfo, log2_chroma_h), 16);
        assert_eq!(offset_of!(CVSFrameInfo, p_format), 20);
        assert_eq!(offset_of!(CVSFrameInfo, bytes_per_pixel), 24);

        assert_eq!(size_of::<CVSMotionDetectConfig>(), 48);
        assert_eq!(offset_of!(CVSMotionDetectConfig, contrast_threshold), 24);
        assert_eq!(offset_of!(CVSMotionDetectConfig, mod_name), 32);
        assert_eq!(offset_of!(CVSMotionDetectConfig, num_threads), 40);

        assert_eq!(size_of::<CVSTransformConfig>(), 88);
        assert_eq!(offset_of!(CVSTransformConfig, zoom), 16);
        assert_eq!(offset_of!(CVSTransformConfig, opt_zoom), 24);
        assert_eq!(offset_of!(CVSTransformConfig, zoom_speed), 32);
        assert_eq!(offset_of!(CVSTransformConfig, interpol_type), 40);
        assert_eq!(offset_of!(CVSTransformConfig, max_shift), 44);
        assert_eq!(offset_of!(CVSTransformConfig, max_angle), 48);
        assert_eq!(offset_of!(CVSTransformConfig, mod_name), 56);
        assert_eq!(offset_of!(CVSTransformConfig, cam_path_algo), 80);

        assert_eq!(size_of::<CVSTransform>(), 56);
        assert_eq!(size_of::<CVSVector>(), 16);
        assert_eq!(size_of::<CVSArray>(), 16);
    }
}
