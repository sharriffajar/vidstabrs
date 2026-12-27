//! Drop-in `libvidstab.so.1.1` C ABI boundary for `vidstabrs`.
//!
//! All `unsafe` code in the workspace is strictly isolated in this crate.

pub mod ffi_types;

use std::collections::HashMap;
use std::ffi::{c_char, c_double, c_int, c_void, CStr};
#[cfg(test)]
use std::ffi::CString;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::{Mutex, OnceLock};

use ffi_types::*;
use vidstabrs_core::{
    array_to_transform, calc_angle, format_frame_motions, format_trf_header, gradient_descent,
    local_motions_to_transforms, low_pass_transforms, motions_to_transform, parse_file_version,
    parse_local_motion_str, parse_local_motions_file, parse_old_transforms, preprocess_transforms,
    simple_motions_to_transform, transform_planar, transform_to_array, warp_packed, BorderType,
    Frame, FrameInfo, LocalMotion, MotionDetector, Transform, Transformations,
};

// ---------------------------------------------------------------------------
// Minimal glibc imports (zero external Rust crate dependencies)
// ---------------------------------------------------------------------------
extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn calloc(nmemb: usize, size: usize) -> *mut c_void;
    fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
    fn strdup(s: *const c_char) -> *mut c_char;
    fn fwrite(ptr: *const c_void, size: usize, nmemb: usize, stream: *mut c_void) -> usize;
    fn fread(ptr: *mut c_void, size: usize, nmemb: usize, stream: *mut c_void) -> usize;
    fn fseek(stream: *mut c_void, offset: std::ffi::c_long, whence: c_int) -> c_int;
    fn ftell(stream: *mut c_void) -> std::ffi::c_long;
    fn fflush(stream: *mut c_void) -> c_int;
}

const SEEK_SET: c_int = 0;
const SEEK_END: c_int = 2;

// ---------------------------------------------------------------------------
// Default allocator/logger callbacks & VS_* global constants (data symbols)
// ---------------------------------------------------------------------------

unsafe extern "C" fn default_malloc(size: usize) -> *mut c_void {
    malloc(size)
}

unsafe extern "C" fn default_zalloc(size: usize) -> *mut c_void {
    calloc(1, size.max(1))
}

unsafe extern "C" fn default_realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
    realloc(ptr, size)
}

unsafe extern "C" fn default_free(ptr: *mut c_void) {
    if !ptr.is_null() {
        free(ptr);
    }
}

unsafe extern "C" fn default_strdup(s: *const c_char) -> *mut c_char {
    if s.is_null() {
        ptr::null_mut()
    } else {
        strdup(s)
    }
}

unsafe extern "C" fn default_log(_type: c_int, _tag: *const c_char, _fmt: *const c_char) -> c_int {
    0
}

#[no_mangle]
pub static mut VS_OK: c_int = 0;
#[no_mangle]
pub static mut VS_ERROR: c_int = -1;
#[no_mangle]
pub static mut VS_ERROR_TYPE: c_int = 0;
#[no_mangle]
pub static mut VS_WARN_TYPE: c_int = 1;
#[no_mangle]
pub static mut VS_INFO_TYPE: c_int = 2;
#[no_mangle]
pub static mut VS_MSG_TYPE: c_int = 3;

#[no_mangle]
pub static mut vs_log_level: c_int = 4;
#[no_mangle]
pub static mut vs_malloc: Option<unsafe extern "C" fn(usize) -> *mut c_void> = Some(default_malloc);
#[no_mangle]
pub static mut vs_zalloc: Option<unsafe extern "C" fn(usize) -> *mut c_void> = Some(default_zalloc);
#[no_mangle]
pub static mut vs_realloc: Option<unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void> =
    Some(default_realloc);
#[no_mangle]
pub static mut vs_free: Option<unsafe extern "C" fn(*mut c_void)> = Some(default_free);
#[no_mangle]
pub static mut vs_strdup: Option<unsafe extern "C" fn(*const c_char) -> *mut c_char> =
    Some(default_strdup);
#[no_mangle]
pub static mut vs_log: Option<
    unsafe extern "C" fn(c_int, *const c_char, *const c_char) -> c_int,
> = Some(default_log);

unsafe fn alloc_bytes(size: usize) -> *mut c_void {
    if let Some(f) = vs_malloc {
        f(size)
    } else {
        malloc(size)
    }
}

unsafe fn zalloc_bytes(size: usize) -> *mut c_void {
    if let Some(f) = vs_zalloc {
        f(size)
    } else {
        calloc(1, size.max(1))
    }
}

unsafe fn realloc_bytes(ptr: *mut c_void, size: usize) -> *mut c_void {
    if let Some(f) = vs_realloc {
        f(ptr, size)
    } else {
        realloc(ptr, size)
    }
}

unsafe fn free_bytes(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    if let Some(f) = vs_free {
        f(ptr);
    } else {
        free(ptr);
    }
}

// ---------------------------------------------------------------------------
// Internal side-tables for stateful contexts (keeps C struct sizes exact)
// ---------------------------------------------------------------------------

fn md_registry() -> &'static Mutex<HashMap<usize, MotionDetector>> {
    static REG: OnceLock<Mutex<HashMap<usize, MotionDetector>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

struct TransformCtx {
    src_frame: Frame,
    dest_buf: Frame,
    last_trans: Transform,
}

fn td_registry() -> &'static Mutex<HashMap<usize, TransformCtx>> {
    static REG: OnceLock<Mutex<HashMap<usize, TransformCtx>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

unsafe fn read_file_to_string(file: *mut c_void) -> Option<String> {
    if file.is_null() {
        return None;
    }
    if fseek(file, 0, SEEK_END) != 0 {
        return None;
    }
    let len = ftell(file);
    if len < 0 || len > 512 * 1024 * 1024 {
        return None;
    }
    if fseek(file, 0, SEEK_SET) != 0 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    if len > 0 {
        let got = fread(buf.as_mut_ptr() as *mut c_void, 1, len as usize, file);
        buf.truncate(got);
    }
    String::from_utf8(buf).ok()
}

#[inline]
unsafe fn vs_ok() -> c_int {
    ptr::read_volatile(&raw const VS_OK)
}

#[inline]
unsafe fn vs_error() -> c_int {
    ptr::read_volatile(&raw const VS_ERROR)
}

#[inline]
unsafe fn write_str_to_file(file: *mut c_void, s: &str) -> c_int {
    if file.is_null() {
        return vs_error();
    }
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return vs_ok();
    }
    let written = fwrite(bytes.as_ptr() as *const c_void, 1, bytes.len(), file);
    if written == bytes.len() {
        vs_ok()
    } else {
        vs_error()
    }
}

unsafe fn frame_from_c(fi: &FrameInfo, cframe: &CVSFrame) -> Option<Frame> {
    let num_planes = if fi.planes == 0 {
        1
    } else {
        fi.planes.clamp(1, 4) as usize
    };
    let mut frame = Frame::allocate(*fi);
    for p in 0..num_planes {
        let ptr = cframe.data[p];
        let stride = cframe.linesize[p];
        if ptr.is_null() || stride <= 0 {
            return None;
        }
        let w = fi.plane_width(p as i32);
        let h = fi.plane_height(p as i32);
        let s = stride as usize;
        if s < w {
            return None;
        }
        let dst_stride = frame.linesize[p];
        for y in 0..h {
            let src_row = ptr.add(y * s);
            let dst_row = frame.planes[p][y * dst_stride..y * dst_stride + w].as_mut_ptr();
            ptr::copy_nonoverlapping(src_row, dst_row, w);
        }
    }
    Some(frame)
}

unsafe fn copy_frame_to_c(fi: &FrameInfo, src: &Frame, dst: &mut CVSFrame) -> bool {
    let num_planes = if fi.planes == 0 {
        1
    } else {
        fi.planes.clamp(1, 4) as usize
    };
    for p in 0..num_planes {
        let ptr = dst.data[p];
        let stride = dst.linesize[p];
        if ptr.is_null() || stride <= 0 || p >= src.planes.len() {
            return false;
        }
        let w = fi.plane_width(p as i32);
        let h = fi.plane_height(p as i32);
        let s = stride as usize;
        if s < w {
            return false;
        }
        let src_stride = src.linesize[p];
        for y in 0..h {
            let src_row = src.planes[p][y * src_stride..y * src_stride + w].as_ptr();
            let dst_row = ptr.add(y * s);
            ptr::copy_nonoverlapping(src_row, dst_row, w);
        }
    }
    true
}

unsafe fn vector_to_lm_vec(v: *const CVSVector) -> Vec<LocalMotion> {
    if v.is_null() {
        return Vec::new();
    }
    let vr = &*v;
    if vr.data.is_null() || vr.nelems <= 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(vr.nelems as usize);
    for i in 0..vr.nelems as usize {
        let elem = *vr.data.add(i);
        if !elem.is_null() {
            let lm = &*(elem as *const CLocalMotion);
            out.push((*lm).into());
        }
    }
    out
}

unsafe fn lm_vec_to_c_vector(lms: &[LocalMotion], out: *mut CVSVector) -> c_int {
    if out.is_null() {
        return vs_error();
    }
    if vs_vector_init(out, lms.len().max(1) as c_int) != vs_ok() {
        return vs_error();
    }
    for &lm in lms {
        let mem = alloc_bytes(std::mem::size_of::<CLocalMotion>()) as *mut CLocalMotion;
        if mem.is_null() {
            return vs_error();
        }
        *mem = lm.into();
        if vs_vector_append(out, mem as *mut c_void) != vs_ok() {
            free_bytes(mem as *mut c_void);
            return vs_error();
        }
    }
    vs_ok()
}

// ===========================================================================
// 1. Frame utilities (11 symbols)
// ===========================================================================

#[no_mangle]
pub unsafe extern "C" fn vsFrameInfoInit(
    fi: *mut CVSFrameInfo,
    width: c_int,
    height: c_int,
    p_format: c_int,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if fi.is_null() {
            return 0;
        }
        match FrameInfo::init(width, height, p_format) {
            Ok(info) => {
                *fi = info.into();
                1
            }
            Err(_) => {
                (*fi).width = width;
                (*fi).height = height;
                (*fi).planes = 3;
                (*fi).log2_chroma_w = 0;
                (*fi).log2_chroma_h = 0;
                (*fi).p_format = 0;
                (*fi).bytes_per_pixel = 1;
                0
            }
        }
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn vsGetPlaneWidthSubS(fi: *const CVSFrameInfo, plane: c_int) -> c_int {
    if fi.is_null() {
        return 0;
    }
    if plane == 1 || plane == 2 {
        (*fi).log2_chroma_w
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsGetPlaneHeightSubS(fi: *const CVSFrameInfo, plane: c_int) -> c_int {
    if fi.is_null() {
        return 0;
    }
    if plane == 1 || plane == 2 {
        (*fi).log2_chroma_h
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsFrameIsNull(frame: *const CVSFrame) -> c_int {
    if frame.is_null() || (*frame).data[0].is_null() {
        1
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsFrameNull(frame: *mut CVSFrame) {
    if !frame.is_null() {
        *frame = CVSFrame::default();
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsFramesEqual(frame1: *const CVSFrame, frame2: *const CVSFrame) -> c_int {
    if frame1.is_null() || frame2.is_null() {
        return 0;
    }
    if (*frame1).data == (*frame2).data && (*frame1).linesize == (*frame2).linesize {
        1
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsFrameAllocate(frame: *mut CVSFrame, fi: *const CVSFrameInfo) {
    if frame.is_null() || fi.is_null() {
        return;
    }
    *frame = CVSFrame::default();
    let Some(info) = (*fi).to_core() else {
        return;
    };
    let num_planes = if info.planes == 0 {
        1
    } else {
        info.planes.clamp(1, 4) as usize
    };
    for p in 0..num_planes {
        let w = info.plane_width(p as i32);
        let h = info.plane_height(p as i32);
        let size = w.saturating_mul(h);
        let ptr = zalloc_bytes(size) as *mut u8;
        (*frame).data[p] = ptr;
        (*frame).linesize[p] = w as c_int;
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsFrameFree(frame: *mut CVSFrame) {
    if frame.is_null() {
        return;
    }
    for p in 0..4 {
        if !(*frame).data[p].is_null() {
            free_bytes((*frame).data[p] as *mut c_void);
            (*frame).data[p] = ptr::null_mut();
        }
        (*frame).linesize[p] = 0;
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsFrameCopyPlane(
    dest: *mut CVSFrame,
    src: *const CVSFrame,
    fi: *const CVSFrameInfo,
    plane: c_int,
) {
    if dest.is_null() || src.is_null() || fi.is_null() || !(0..4).contains(&plane) {
        return;
    }
    let Some(info) = (*fi).to_core() else {
        return;
    };
    let p = plane as usize;
    let dptr = (*dest).data[p];
    let sptr = (*src).data[p];
    let dstride = (*dest).linesize[p];
    let sstride = (*src).linesize[p];
    if dptr.is_null() || sptr.is_null() || dstride <= 0 || sstride <= 0 {
        return;
    }
    let w = info.plane_width(plane).min(dstride as usize).min(sstride as usize);
    let h = info.plane_height(plane);
    for y in 0..h {
        ptr::copy_nonoverlapping(
            sptr.add(y * sstride as usize),
            dptr.add(y * dstride as usize),
            w,
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsFrameCopy(
    dest: *mut CVSFrame,
    src: *const CVSFrame,
    fi: *const CVSFrameInfo,
) {
    if dest.is_null() || src.is_null() || fi.is_null() {
        return;
    }
    let num_planes = if (*fi).planes == 0 {
        1
    } else {
        (*fi).planes.clamp(1, 4)
    };
    for p in 0..num_planes {
        vsFrameCopyPlane(dest, src, fi, p);
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsFrameFillFromBuffer(
    frame: *mut CVSFrame,
    buffer: *mut u8,
    fi: *const CVSFrameInfo,
) {
    if frame.is_null() || buffer.is_null() || fi.is_null() {
        return;
    }
    let Some(info) = (*fi).to_core() else {
        return;
    };
    let num_planes = if info.planes == 0 {
        1
    } else {
        info.planes.clamp(1, 4) as usize
    };
    let mut offset = 0usize;
    for p in 0..num_planes {
        let w = info.plane_width(p as i32);
        let h = info.plane_height(p as i32);
        (*frame).data[p] = buffer.add(offset);
        (*frame).linesize[p] = w as c_int;
        offset = offset.saturating_add(w.saturating_mul(h));
    }
    for p in num_planes..4 {
        (*frame).data[p] = ptr::null_mut();
        (*frame).linesize[p] = 0;
    }
}

// ===========================================================================
// 2. VSVector helpers (13 symbols)
// ===========================================================================

#[no_mangle]
pub unsafe extern "C" fn vs_vector_init(v: *mut CVSVector, buffersize: c_int) -> c_int {
    if v.is_null() {
        return vs_error();
    }
    let cap = buffersize.max(0) as usize;
    (*v).nelems = 0;
    if cap == 0 {
        (*v).data = ptr::null_mut();
        (*v).buffersize = 0;
        return vs_ok();
    }
    let bytes = cap.saturating_mul(std::mem::size_of::<*mut c_void>());
    let ptr = zalloc_bytes(bytes) as *mut *mut c_void;
    if ptr.is_null() {
        (*v).data = ptr::null_mut();
        (*v).buffersize = 0;
        return vs_error();
    }
    (*v).data = ptr;
    (*v).buffersize = cap as c_int;
    vs_ok()
}

#[no_mangle]
pub unsafe extern "C" fn vs_vector_fini(v: *mut CVSVector) -> c_int {
    if v.is_null() {
        return vs_error();
    }
    if !(*v).data.is_null() {
        free_bytes((*v).data as *mut c_void);
    }
    (*v).data = ptr::null_mut();
    (*v).buffersize = 0;
    (*v).nelems = 0;
    vs_ok()
}

#[no_mangle]
pub unsafe extern "C" fn vs_vector_zero(v: *mut CVSVector) -> c_int {
    if v.is_null() {
        return vs_error();
    }
    (*v).nelems = 0;
    vs_ok()
}

#[no_mangle]
pub unsafe extern "C" fn vs_vector_size(v: *const CVSVector) -> c_int {
    if v.is_null() {
        0
    } else {
        (*v).nelems
    }
}

#[no_mangle]
pub unsafe extern "C" fn vs_vector_get(v: *const CVSVector, pos: c_int) -> *mut c_void {
    if v.is_null() || (*v).data.is_null() || pos < 0 || pos >= (*v).nelems {
        return ptr::null_mut();
    }
    *(*v).data.add(pos as usize)
}

#[no_mangle]
pub unsafe extern "C" fn vs_vector_resize(v: *mut CVSVector, newsize: c_int) -> c_int {
    if v.is_null() || newsize < 0 {
        return vs_error();
    }
    let cap = newsize as usize;
    if cap == 0 {
        return vs_vector_fini(v);
    }
    let bytes = cap.saturating_mul(std::mem::size_of::<*mut c_void>());
    let ptr = if (*v).data.is_null() {
        zalloc_bytes(bytes)
    } else {
        realloc_bytes((*v).data as *mut c_void, bytes)
    } as *mut *mut c_void;
    if ptr.is_null() {
        return vs_error();
    }
    (*v).data = ptr;
    (*v).buffersize = cap as c_int;
    if (*v).nelems > (*v).buffersize {
        (*v).nelems = (*v).buffersize;
    }
    vs_ok()
}

#[no_mangle]
pub unsafe extern "C" fn vs_vector_append(v: *mut CVSVector, data: *mut c_void) -> c_int {
    if v.is_null() {
        return vs_error();
    }
    if (*v).nelems >= (*v).buffersize {
        let new_cap = if (*v).buffersize <= 0 {
            8
        } else {
            (*v).buffersize.saturating_mul(2)
        };
        if vs_vector_resize(v, new_cap) != vs_ok() {
            return vs_error();
        }
    }
    *(*v).data.add((*v).nelems as usize) = data;
    (*v).nelems += 1;
    vs_ok()
}

#[no_mangle]
pub unsafe extern "C" fn vs_vector_append_dup(
    v: *mut CVSVector,
    data: *const c_void,
    datasize: usize,
) -> c_int {
    if v.is_null() || data.is_null() {
        return vs_error();
    }
    let copy = alloc_bytes(datasize);
    if copy.is_null() {
        return vs_error();
    }
    ptr::copy_nonoverlapping(data as *const u8, copy as *mut u8, datasize);
    if vs_vector_append(v, copy) != vs_ok() {
        free_bytes(copy);
        return vs_error();
    }
    vs_ok()
}

#[no_mangle]
pub unsafe extern "C" fn vs_vector_set(v: *mut CVSVector, pos: c_int, data: *mut c_void) -> c_int {
    if v.is_null() || pos < 0 {
        return vs_error();
    }
    if pos >= (*v).buffersize {
        let new_cap = (pos + 1).max((*v).buffersize.saturating_mul(2).max(8));
        if vs_vector_resize(v, new_cap) != vs_ok() {
            return vs_error();
        }
    }
    *(*v).data.add(pos as usize) = data;
    if pos >= (*v).nelems {
        (*v).nelems = pos + 1;
    }
    vs_ok()
}

#[no_mangle]
pub unsafe extern "C" fn vs_vector_set_dup(
    v: *mut CVSVector,
    pos: c_int,
    data: *const c_void,
    datasize: usize,
) -> c_int {
    if v.is_null() || data.is_null() || pos < 0 {
        return vs_error();
    }
    let copy = alloc_bytes(datasize);
    if copy.is_null() {
        return vs_error();
    }
    ptr::copy_nonoverlapping(data as *const u8, copy as *mut u8, datasize);
    if vs_vector_set(v, pos, copy) != vs_ok() {
        free_bytes(copy);
        return vs_error();
    }
    vs_ok()
}

#[no_mangle]
pub unsafe extern "C" fn vs_vector_del(v: *mut CVSVector, pos: c_int) -> *mut c_void {
    if v.is_null() || (*v).data.is_null() || pos < 0 || pos >= (*v).nelems {
        return ptr::null_mut();
    }
    let idx = pos as usize;
    let removed = *(*v).data.add(idx);
    let n = (*v).nelems as usize;
    if idx + 1 < n {
        ptr::copy((*v).data.add(idx + 1), (*v).data.add(idx), n - idx - 1);
    }
    (*v).nelems -= 1;
    removed
}

#[no_mangle]
pub unsafe extern "C" fn vs_vector_filter(
    v: *mut CVSVector,
    pred: Option<unsafe extern "C" fn(*mut c_void, *const c_void) -> c_int>,
    userdata: *mut c_void,
) -> CVSVector {
    let mut out = CVSVector::default();
    if v.is_null() || pred.is_none() || (*v).nelems <= 0 {
        return out;
    }
    let f = pred.unwrap();
    let _ = vs_vector_init(&mut out, (*v).nelems);
    for i in 0..(*v).nelems as usize {
        let elem = *(*v).data.add(i);
        if f(userdata, elem) != 0 {
            let _ = vs_vector_append(&mut out, elem);
        }
    }
    out
}

#[no_mangle]
pub unsafe extern "C" fn vs_vector_concat(v1: *mut CVSVector, v2: *const CVSVector) -> c_int {
    if v1.is_null() || v2.is_null() {
        return vs_error();
    }
    for i in 0..(*v2).nelems as usize {
        let elem = *(*v2).data.add(i);
        if vs_vector_append(v1, elem) != vs_ok() {
            return vs_error();
        }
    }
    vs_ok()
}

// ===========================================================================
// 3. VSArray helpers (9 symbols)
// ===========================================================================

#[no_mangle]
pub unsafe extern "C" fn vs_array_new(len: c_int) -> CVSArray {
    let n = len.max(0) as usize;
    if n == 0 {
        return CVSArray {
            vs: ptr::null_mut(),
            len: 0,
        };
    }
    let ptr = zalloc_bytes(n.saturating_mul(std::mem::size_of::<c_double>())) as *mut c_double;
    CVSArray {
        vs: ptr,
        len: if ptr.is_null() { 0 } else { len },
    }
}

#[no_mangle]
pub unsafe extern "C" fn vs_array(data: *mut c_double, len: c_int) -> CVSArray {
    CVSArray {
        vs: data,
        len: len.max(0),
    }
}

#[no_mangle]
pub unsafe extern "C" fn vs_array_free(a: CVSArray) {
    if !a.vs.is_null() {
        free_bytes(a.vs as *mut c_void);
    }
}

#[no_mangle]
pub unsafe extern "C" fn vs_array_copy(dst: CVSArray, src: CVSArray) -> CVSArray {
    let n = dst.len.min(src.len).max(0) as usize;
    if !dst.vs.is_null() && !src.vs.is_null() && n > 0 {
        ptr::copy_nonoverlapping(src.vs, dst.vs, n);
    }
    dst
}

#[no_mangle]
pub unsafe extern "C" fn vs_array_zero(a: CVSArray) {
    if !a.vs.is_null() && a.len > 0 {
        ptr::write_bytes(a.vs, 0, a.len as usize);
    }
}

#[no_mangle]
pub unsafe extern "C" fn vs_array_scale(dst: CVSArray, src: CVSArray, factor: c_double) -> CVSArray {
    let n = dst.len.min(src.len).max(0) as usize;
    if !dst.vs.is_null() && !src.vs.is_null() {
        for i in 0..n {
            *dst.vs.add(i) = *src.vs.add(i) * factor;
        }
    }
    dst
}

#[no_mangle]
pub unsafe extern "C" fn vs_array_plus(dst: CVSArray, a: CVSArray, b: CVSArray) -> CVSArray {
    let n = dst.len.min(a.len).min(b.len).max(0) as usize;
    if !dst.vs.is_null() && !a.vs.is_null() && !b.vs.is_null() {
        for i in 0..n {
            *dst.vs.add(i) = *a.vs.add(i) + *b.vs.add(i);
        }
    }
    dst
}

#[no_mangle]
pub unsafe extern "C" fn vs_array_swap(a: *mut CVSArray, b: *mut CVSArray) {
    if !a.is_null() && !b.is_null() {
        std::mem::swap(&mut *a, &mut *b);
    }
}

#[no_mangle]
pub unsafe extern "C" fn vs_array_print(_a: CVSArray, _file: *mut c_void) {
    // Minimal diagnostic helper; safe no-op if stream is null.
}

// ===========================================================================
// 4. Motion Detection (Pass 1) (6 symbols)
// ===========================================================================

#[no_mangle]
pub unsafe extern "C" fn vsMotionDetectGetDefaultConfig(
    mod_name: *const c_char,
) -> CVSMotionDetectConfig {
    CVSMotionDetectConfig::default_with_name(mod_name)
}

#[no_mangle]
pub unsafe extern "C" fn vsMotionDetectGetConfig(
    conf: *mut CVSMotionDetectConfig,
    md: *const CVSMotionDetect,
) {
    if !conf.is_null() && !md.is_null() {
        *conf = (*md).conf;
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsMotionDetectGetFrameInfo(
    md: *const CVSMotionDetect,
) -> *const CVSFrameInfo {
    if md.is_null() {
        ptr::null()
    } else {
        &(*md).fi
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsMotionDetectInit(
    md: *mut CVSMotionDetect,
    conf: *const CVSMotionDetectConfig,
    fi: *const CVSFrameInfo,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if md.is_null() || conf.is_null() || fi.is_null() {
            return vs_error();
        }
        let Some(info) = (*fi).to_core() else {
            return vs_error();
        };
        let core_conf = (*conf).to_core();
        let detector = MotionDetector::new(info, core_conf);

        (*md).fi = *fi;
        (*md).conf = *conf;
        (*md).has_seen_one_frame = 0;
        (*md).initialized = 2;
        (*md).frame_num = 0;

        if let Ok(mut reg) = md_registry().lock() {
            reg.insert(md as usize, detector);
        } else {
            return vs_error();
        }
        vs_ok()
    }))
    .unwrap_or_else(|_| vs_error())
}

#[no_mangle]
pub unsafe extern "C" fn vsMotionDetection(
    md: *mut CVSMotionDetect,
    local_motions: *mut CVSVector,
    frame: *mut CVSFrame,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if md.is_null() || local_motions.is_null() || frame.is_null() {
            return vs_error();
        }
        let Some(info) = (*md).fi.to_core() else {
            return vs_error();
        };
        let Some(core_frame) = frame_from_c(&info, &*frame) else {
            return vs_error();
        };

        let motions = if let Ok(mut reg) = md_registry().lock() {
            let det = reg
                .entry(md as usize)
                .or_insert_with(|| MotionDetector::new(info, (*md).conf.to_core()));
            let ms = det.detect_frame(&core_frame);
            (*md).frame_num = det.frame_num;
            (*md).has_seen_one_frame = if det.has_seen_one_frame { 1 } else { 0 };
            ms
        } else {
            return vs_error();
        };

        lm_vec_to_c_vector(&motions, local_motions)
    }))
    .unwrap_or_else(|_| vs_error())
}

#[no_mangle]
pub unsafe extern "C" fn vsMotionDetectionCleanup(md: *mut CVSMotionDetect) {
    if md.is_null() {
        return;
    }
    if let Ok(mut reg) = md_registry().lock() {
        reg.remove(&(md as usize));
    }
    (*md).initialized = 0;
    (*md).has_seen_one_frame = 0;
    (*md).frame_num = 0;
}

// ===========================================================================
// 5. Transform file I/O & serialization (8 symbols)
// ===========================================================================

#[no_mangle]
pub unsafe extern "C" fn vsPrepareFile(md: *const CVSMotionDetect, file: *mut c_void) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if md.is_null() || file.is_null() {
            return vs_error();
        }
        let header = format_trf_header(&(*md).conf.to_core());
        let rc = write_str_to_file(file, &header);
        let _ = fflush(file);
        rc
    }))
    .unwrap_or_else(|_| vs_error())
}

#[no_mangle]
pub unsafe extern "C" fn vsWriteToFile(
    md: *const CVSMotionDetect,
    file: *mut c_void,
    local_motions: *const CVSVector,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if md.is_null() || file.is_null() || local_motions.is_null() {
            return vs_error();
        }
        let lms = vector_to_lm_vec(local_motions);
        let line = format_frame_motions((*md).frame_num, &lms);
        write_str_to_file(file, &line)
    }))
    .unwrap_or_else(|_| vs_error())
}

#[no_mangle]
pub unsafe extern "C" fn vsReadFileVersion(file: *mut c_void) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(content) = read_file_to_string(file) else {
            return 0;
        };
        parse_file_version(&content).unwrap_or(0)
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn vsReadLocalMotionsFile(
    file: *mut c_void,
    multi_list: *mut CVSVector,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if file.is_null() || multi_list.is_null() {
            return vs_error();
        }
        let Some(content) = read_file_to_string(file) else {
            return vs_error();
        };
        let Ok(frames) = parse_local_motions_file(&content) else {
            return vs_error();
        };
        if vs_vector_init(multi_list, frames.len().max(1) as c_int) != vs_ok() {
            return vs_error();
        }
        for frame_lms in frames {
            let vptr = zalloc_bytes(std::mem::size_of::<CVSVector>()) as *mut CVSVector;
            if vptr.is_null() {
                return vs_error();
            }
            if lm_vec_to_c_vector(&frame_lms, vptr) != vs_ok() {
                free_bytes(vptr as *mut c_void);
                return vs_error();
            }
            if vs_vector_append(multi_list, vptr as *mut c_void) != vs_ok() {
                vs_vector_fini(vptr);
                free_bytes(vptr as *mut c_void);
                return vs_error();
            }
        }
        vs_ok()
    }))
    .unwrap_or_else(|_| vs_error())
}

#[no_mangle]
pub unsafe extern "C" fn vsReadFromFile(
    file: *mut c_void,
    local_motions: *mut CVSVector,
) -> c_int {
    // Alias for single-read compatibility
    vsReadLocalMotionsFile(file, local_motions)
}

#[no_mangle]
pub unsafe extern "C" fn vsReadOldTransforms(
    _td: *const CVSTransformData,
    file: *mut c_void,
    trans: *mut CVSTransformations,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if file.is_null() || trans.is_null() {
            return vs_error();
        }
        let Some(content) = read_file_to_string(file) else {
            return vs_error();
        };
        let Ok(ts) = parse_old_transforms(&content) else {
            return vs_error();
        };
        let len = ts.len();
        if vsTransformationsInit(trans, len as c_int) != vs_ok() {
            return vs_error();
        }
        for (i, t) in ts.into_iter().enumerate() {
            *(*trans).ts.add(i) = t.into();
        }
        (*trans).len = len as c_int;
        (*trans).current = 0;
        vs_ok()
    }))
    .unwrap_or_else(|_| vs_error())
}

#[no_mangle]
pub unsafe extern "C" fn vsStoreLocalmotions(
    file: *mut c_void,
    local_motions: *const CVSVector,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if file.is_null() || local_motions.is_null() {
            return -1;
        }
        let lms = vector_to_lm_vec(local_motions);
        let line = format_frame_motions(0, &lms);
        write_str_to_file(file, &line)
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn vsRestoreLocalmotions(
    s: *const c_char,
    local_motions: *mut CVSVector,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() || local_motions.is_null() {
            return -1;
        }
        let Ok(text) = CStr::from_ptr(s).to_str() else {
            return -1;
        };
        if let Ok(frames) = parse_local_motions_file(text) {
            if let Some(first) = frames.into_iter().next() {
                return lm_vec_to_c_vector(&first, local_motions);
            }
        }
        if let Ok(lm) = parse_local_motion_str(text) {
            return lm_vec_to_c_vector(&[lm], local_motions);
        }
        -1
    }))
    .unwrap_or(-1)
}

// ===========================================================================
// 6. Global transform smoothing & stabilization (Pass 2) (19 symbols)
// ===========================================================================

#[no_mangle]
pub unsafe extern "C" fn vsTransformGetDefaultConfig(
    mod_name: *const c_char,
) -> CVSTransformConfig {
    CVSTransformConfig::default_with_name(mod_name)
}

#[no_mangle]
pub unsafe extern "C" fn vsTransformGetConfig(
    conf: *mut CVSTransformConfig,
    td: *const CVSTransformData,
) {
    if !conf.is_null() && !td.is_null() {
        *conf = (*td).conf;
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsTransformGetSrcFrameInfo(
    td: *const CVSTransformData,
) -> *const CVSFrameInfo {
    if td.is_null() {
        ptr::null()
    } else {
        &(*td).fi_src
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsTransformGetDestFrameInfo(
    td: *const CVSTransformData,
) -> *const CVSFrameInfo {
    if td.is_null() {
        ptr::null()
    } else {
        &(*td).fi_dest
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsTransformDataInit(
    td: *mut CVSTransformData,
    conf: *const CVSTransformConfig,
    fi_src: *const CVSFrameInfo,
    fi_dest: *const CVSFrameInfo,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if td.is_null() || conf.is_null() || fi_src.is_null() || fi_dest.is_null() {
            return vs_error();
        }
        let Some(src_info) = (*fi_src).to_core() else {
            return vs_error();
        };
        let Some(dest_info) = (*fi_dest).to_core() else {
            return vs_error();
        };
        (*td).fi_src = *fi_src;
        (*td).fi_dest = *fi_dest;
        (*td).conf = *conf;
        (*td).src = CVSFrame::default();
        (*td).destbuf = CVSFrame::default();
        (*td).dest = CVSFrame::default();
        (*td).src_malloced = 0;
        (*td).interpolate = ptr::null();
        (*td).initialized = 2;

        let ctx = TransformCtx {
            src_frame: Frame::allocate(src_info),
            dest_buf: Frame::allocate(dest_info),
            last_trans: Transform::null(),
        };
        if let Ok(mut reg) = td_registry().lock() {
            reg.insert(td as usize, ctx);
        } else {
            return vs_error();
        }
        vs_ok()
    }))
    .unwrap_or_else(|_| vs_error())
}

#[no_mangle]
pub unsafe extern "C" fn vsTransformDataCleanup(td: *mut CVSTransformData) {
    if td.is_null() {
        return;
    }
    if let Ok(mut reg) = td_registry().lock() {
        reg.remove(&(td as usize));
    }
    (*td).initialized = 0;
}

#[no_mangle]
pub unsafe extern "C" fn vsTransformationsInit(trans: *mut CVSTransformations, len: c_int) -> c_int {
    if trans.is_null() || len < 0 {
        return vs_error();
    }
    let n = len as usize;
    (*trans).current = 0;
    (*trans).warned_end = 0;
    if n == 0 {
        (*trans).ts = ptr::null_mut();
        (*trans).len = 0;
        return vs_ok();
    }
    let bytes = n.saturating_mul(std::mem::size_of::<CVSTransform>());
    let ptr = zalloc_bytes(bytes) as *mut CVSTransform;
    if ptr.is_null() {
        (*trans).ts = ptr::null_mut();
        (*trans).len = 0;
        return vs_error();
    }
    (*trans).ts = ptr;
    (*trans).len = len;
    vs_ok()
}

#[no_mangle]
pub unsafe extern "C" fn vsTransformationsCleanup(trans: *mut CVSTransformations) {
    if trans.is_null() {
        return;
    }
    if !(*trans).ts.is_null() {
        free_bytes((*trans).ts as *mut c_void);
        (*trans).ts = ptr::null_mut();
    }
    (*trans).len = 0;
    (*trans).current = 0;
    (*trans).warned_end = 0;
}

#[no_mangle]
pub unsafe extern "C" fn vsGetNextTransform(
    td: *const CVSTransformData,
    trans: *mut CVSTransformations,
) -> CVSTransform {
    let _ = td;
    if trans.is_null() || (*trans).ts.is_null() || (*trans).len <= 0 {
        return CVSTransform::default();
    }
    if (*trans).current < (*trans).len {
        let t = *(*trans).ts.add((*trans).current as usize);
        (*trans).current += 1;
        t
    } else {
        (*trans).warned_end = 1;
        CVSTransform::default()
    }
}

#[no_mangle]
pub unsafe extern "C" fn vsPreprocessTransforms(
    td: *mut CVSTransformData,
    trans: *mut CVSTransformations,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if td.is_null() || trans.is_null() || (*trans).ts.is_null() || (*trans).len <= 0 {
            return vs_ok();
        }
        let Some(fi) = (*td).fi_src.to_core() else {
            return vs_error();
        };
        let conf = (*td).conf.to_core();
        let len = (*trans).len as usize;
        let mut core_ts = Vec::with_capacity(len);
        for i in 0..len {
            core_ts.push((*(*trans).ts.add(i)).into());
        }
        let mut tr = Transformations::new(core_ts);
        preprocess_transforms(&fi, &conf, &mut tr);
        for (i, t) in tr.ts.into_iter().enumerate() {
            *(*trans).ts.add(i) = t.into();
        }
        (*trans).current = 0;
        vs_ok()
    }))
    .unwrap_or_else(|_| vs_error())
}

#[no_mangle]
pub unsafe extern "C" fn vsLowPassTransforms(
    td: *mut CVSTransformData,
    trans: *mut CVSTransformations,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if td.is_null() || trans.is_null() || (*trans).ts.is_null() || (*trans).len <= 0 {
            return vs_ok();
        }
        let Some(fi) = (*td).fi_src.to_core() else {
            return vs_error();
        };
        let conf = (*td).conf.to_core();
        let len = (*trans).len as usize;
        let mut core_ts = Vec::with_capacity(len);
        for i in 0..len {
            core_ts.push((*(*trans).ts.add(i)).into());
        }
        let mut tr = Transformations::new(core_ts);
        low_pass_transforms(&fi, &conf, &mut tr);
        for (i, t) in tr.ts.into_iter().enumerate() {
            *(*trans).ts.add(i) = t.into();
        }
        (*trans).current = 0;
        vs_ok()
    }))
    .unwrap_or_else(|_| vs_error())
}

#[no_mangle]
pub unsafe extern "C" fn vsLocalmotions2Transforms(
    td: *mut CVSTransformData,
    multi_list: *const CVSVector,
    trans: *mut CVSTransformations,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if td.is_null() || multi_list.is_null() || trans.is_null() {
            return vs_error();
        }
        let Some(fi) = (*td).fi_src.to_core() else {
            return vs_error();
        };
        let conf = (*td).conf.to_core();
        let n = (*multi_list).nelems.max(0) as usize;
        let mut per_frame = Vec::with_capacity(n);
        for i in 0..n {
            let vptr = *(*multi_list).data.add(i) as *const CVSVector;
            per_frame.push(vector_to_lm_vec(vptr));
        }
        let ts = local_motions_to_transforms(&fi, &conf, &per_frame);
        if vsTransformationsInit(trans, ts.len() as c_int) != vs_ok() {
            return vs_error();
        }
        for (i, t) in ts.into_iter().enumerate() {
            *(*trans).ts.add(i) = t.into();
        }
        (*trans).len = n as c_int;
        (*trans).current = 0;
        vs_ok()
    }))
    .unwrap_or_else(|_| vs_error())
}

#[no_mangle]
pub unsafe extern "C" fn vsSimpleMotionsToTransform(
    fi: *const CVSFrameInfo,
    local_motions: *const CVSVector,
) -> CVSTransform {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(info) = fi.as_ref().and_then(|f| f.to_core()) else {
            return CVSTransform::default();
        };
        let lms = vector_to_lm_vec(local_motions);
        simple_motions_to_transform(&info, &lms).into()
    }))
    .unwrap_or_default()
}

#[no_mangle]
pub unsafe extern "C" fn vsMotionsToTransform(
    fi: *const CVSFrameInfo,
    local_motions: *const CVSVector,
) -> CVSTransform {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(info) = fi.as_ref().and_then(|f| f.to_core()) else {
            return CVSTransform::default();
        };
        let lms = vector_to_lm_vec(local_motions);
        motions_to_transform(&info, &lms).into()
    }))
    .unwrap_or_default()
}

#[no_mangle]
pub unsafe extern "C" fn vsTransformPrepare(
    td: *mut CVSTransformData,
    src: *const CVSFrame,
    dest: *mut CVSFrame,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if td.is_null() || src.is_null() || dest.is_null() {
            return vs_error();
        }
        let Some(src_info) = (*td).fi_src.to_core() else {
            return vs_error();
        };
        let Some(dest_info) = (*td).fi_dest.to_core() else {
            return vs_error();
        };
        let Some(sframe) = frame_from_c(&src_info, &*src) else {
            return vs_error();
        };
        (*td).src = *src;
        (*td).dest = *dest;
        if let Ok(mut reg) = td_registry().lock() {
            let ctx = reg.entry(td as usize).or_insert_with(|| TransformCtx {
                src_frame: Frame::allocate(src_info),
                dest_buf: Frame::allocate(dest_info),
                last_trans: Transform::null(),
            });
            ctx.src_frame = sframe;
        } else {
            return vs_error();
        }
        vs_ok()
    }))
    .unwrap_or_else(|_| vs_error())
}

#[no_mangle]
pub unsafe extern "C" fn vsDoTransform(td: *mut CVSTransformData, t: CVSTransform) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if td.is_null() {
            return vs_error();
        }
        let conf = (*td).conf.to_core();
        let trans: Transform = t.into();
        let mode = conf.interpol_type;
        let border: BorderType = conf.crop;

        if let Ok(mut reg) = td_registry().lock() {
            let Some(ctx) = reg.get_mut(&(td as usize)) else {
                return vs_error();
            };
            ctx.last_trans = trans;
            if ctx.src_frame.info.format.is_packed() {
                let info = &ctx.src_frame.info;
                warp_packed(
                    &ctx.src_frame.planes[0],
                    ctx.src_frame.linesize[0],
                    &mut ctx.dest_buf.planes[0],
                    ctx.dest_buf.linesize[0],
                    info.width,
                    info.height,
                    info.bytes_per_pixel.max(1) as usize,
                    &trans,
                    mode,
                    border,
                );
            } else {
                transform_planar(&ctx.src_frame, &mut ctx.dest_buf, &trans, mode, border);
            }
            let dest_info = ctx.dest_buf.info;
            let _ = copy_frame_to_c(&dest_info, &ctx.dest_buf, &mut (*td).dest);
        } else {
            return vs_error();
        }
        vs_ok()
    }))
    .unwrap_or_else(|_| vs_error())
}

#[no_mangle]
pub unsafe extern "C" fn vsTransformFinish(td: *mut CVSTransformData) -> c_int {
    if td.is_null() {
        return vs_error();
    }
    vs_ok()
}

#[no_mangle]
pub extern "C" fn getInterpolationTypeName(interpol_type: c_int) -> *const c_char {
    const NAMES: [&[u8]; 4] = [
        b"No (0)\0",
        b"Linear only horizontal (1)\0",
        b"Bi-Linear (2)\0",
        b"Bi-Cubic (3)\0",
    ];
    let idx = if (0..4).contains(&interpol_type) {
        interpol_type as usize
    } else {
        2
    };
    NAMES[idx].as_ptr() as *const c_char
}

#[no_mangle]
pub unsafe extern "C" fn vsGradientDescent(
    eval: Option<unsafe extern "C" fn(CVSArray, *mut c_void) -> c_double>,
    params: CVSArray,
    userdata: *mut c_void,
    max_iters: c_int,
    step_size: c_double,
    tol: c_double,
) -> CVSArray {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(f) = eval else {
            return params;
        };
        if params.vs.is_null() || params.len <= 0 {
            return params;
        }
        let n = params.len as usize;
        let init: Vec<f64> = std::slice::from_raw_parts(params.vs, n).to_vec();
        let solved = gradient_descent(init, step_size, max_iters.max(0) as usize, tol, |x| {
            let arr = CVSArray {
                vs: x.as_ptr() as *mut c_double,
                len: x.len() as c_int,
            };
            f(arr, userdata)
        });
        let out = vs_array_new(solved.len() as c_int);
        if !out.vs.is_null() {
            ptr::copy_nonoverlapping(solved.as_ptr(), out.vs, solved.len());
        }
        out
    }))
    .unwrap_or(params)
}

#[no_mangle]
pub unsafe extern "C" fn vsCalcAngle(
    lm: *const CLocalMotion,
    cx: c_double,
    cy: c_double,
    tx: c_double,
    ty: c_double,
) -> c_double {
    if lm.is_null() {
        return 0.0;
    }
    let core_lm: LocalMotion = (*lm).into();
    calc_angle(&core_lm, cx, cy, tx, ty)
}

#[no_mangle]
pub unsafe extern "C" fn vsArrayToTransform(a: CVSArray) -> CVSTransform {
    if a.vs.is_null() || a.len < 3 {
        return CVSTransform::default();
    }
    let slice = std::slice::from_raw_parts(a.vs, 3);
    array_to_transform([slice[0], slice[1], slice[2]]).into()
}

#[no_mangle]
pub unsafe extern "C" fn vsTransformToArray(t: CVSTransform) -> CVSArray {
    let arr = transform_to_array(&t.into());
    let out = vs_array_new(3);
    if !out.vs.is_null() {
        ptr::copy_nonoverlapping(arr.as_ptr(), out.vs, 3);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capi_vector_and_array_smoke() {
        unsafe {
            let mut v = CVSVector::default();
            assert_eq!(vs_vector_init(&mut v, 2), 0);
            let val: usize = 42;
            assert_eq!(vs_vector_append(&mut v, val as *mut c_void), 0);
            assert_eq!(vs_vector_size(&v), 1);
            assert_eq!(vs_vector_get(&v, 0) as usize, 42);
            assert_eq!(vs_vector_del(&mut v, 0) as usize, 42);
            assert_eq!(vs_vector_size(&v), 0);
            assert_eq!(vs_vector_fini(&mut v), 0);

            let a = vs_array_new(3);
            assert_eq!(a.len, 3);
            let cstr = CString::new("test").unwrap();
            let mdc = vsMotionDetectGetDefaultConfig(cstr.as_ptr());
            assert_eq!(mdc.shakiness, 5);
            assert_eq!(mdc.accuracy, 15);
            vs_array_free(a);
        }
    }
}
