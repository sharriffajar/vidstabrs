//! Drop-in `libvidstab.so.1.1` C ABI boundary for `vidstabrs`.
//!
//! All `unsafe` code in the workspace is strictly isolated in this crate.

use std::ffi::c_int;

#[no_mangle]
pub extern "C" fn vsFrameIsNull(_frame: *const core::ffi::c_void) -> c_int {
    1
}
