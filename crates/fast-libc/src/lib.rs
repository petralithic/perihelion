//! `memcpy`, `memmove`, `memset`, `memcmp`, `sqrt` and `sqrtf` for the `MinGW` build on x86-64, and
//! `fma` for its build without AVX2.
//!
//! Zig, which compiles and links that build, brings its own of these for a baseline x86-64:
//! `memcmp` a byte at a time, a scalar `memset`, `sqrt` in software, and an `fma` that is wrong
//! where the sum nearly cancels. The renderer compares and clears constant blocks and vertex data
//! with them on every draw. Zig's are weak symbols, so these take their place in the whole
//! program, C and Rust alike.
//!
//! The crate is `no_builtins`: the compiler may not turn a loop here back into a call to itself.

#![no_std]
#![no_builtins]
#![cfg_attr(
    not(all(windows, target_env = "gnu", target_arch = "x86_64")),
    allow(dead_code, reason = "the exports are for that target")
)]
#![allow(clippy::many_single_char_names, reason = "the C library's own names")]

#[cfg(test)]
extern crate std;

#[cfg(any(not(feature = "avx2"), all(test, target_arch = "aarch64")))]
mod fma;
#[cfg(target_arch = "x86_64")]
mod mem;

#[cfg(all(windows, target_env = "gnu", target_arch = "x86_64"))]
mod export {
    //! The C library's names.
    use crate::mem;
    use core::arch::x86_64::{
        _mm_cvtsd_f64, _mm_cvtss_f32, _mm_set_sd, _mm_set_ss, _mm_sqrt_sd, _mm_sqrt_ss,
    };
    use core::ffi::{c_int, c_void};

    /// # Safety
    /// As the C library's.
    #[unsafe(no_mangle)]
    #[cfg_attr(feature = "avx2", target_feature(enable = "avx2,bmi1"))]
    pub unsafe extern "C" fn memcpy(d: *mut c_void, s: *const c_void, n: usize) -> *mut c_void {
        // SAFETY: the caller's contract; the build's CPU check covers the instructions.
        unsafe { mem::copy(d.cast(), s.cast(), n) };
        d
    }

    /// # Safety
    /// As the C library's.
    #[unsafe(no_mangle)]
    #[cfg_attr(feature = "avx2", target_feature(enable = "avx2,bmi1"))]
    pub unsafe extern "C" fn memmove(d: *mut c_void, s: *const c_void, n: usize) -> *mut c_void {
        // SAFETY: as memcpy.
        unsafe { mem::copy(d.cast(), s.cast(), n) };
        d
    }

    /// # Safety
    /// As the C library's.
    #[unsafe(no_mangle)]
    #[cfg_attr(feature = "avx2", target_feature(enable = "avx2,bmi1"))]
    pub unsafe extern "C" fn memset(d: *mut c_void, c: c_int, n: usize) -> *mut c_void {
        // SAFETY: as memcpy.
        unsafe { mem::fill(d.cast(), c as u8, n) };
        d
    }

    /// # Safety
    /// As the C library's.
    #[unsafe(no_mangle)]
    #[cfg_attr(feature = "avx2", target_feature(enable = "avx2,bmi1"))]
    pub unsafe extern "C" fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> c_int {
        // SAFETY: as memcpy.
        unsafe { mem::compare(a.cast(), b.cast(), n) }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn sqrt(x: f64) -> f64 {
        // SAFETY: SSE2 is part of x86-64.
        unsafe {
            let v = _mm_set_sd(x);
            _mm_cvtsd_f64(_mm_sqrt_sd(v, v))
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn sqrtf(x: f32) -> f32 {
        // SAFETY: SSE is part of x86-64.
        unsafe { _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x))) }
    }

    #[cfg(not(feature = "avx2"))]
    #[unsafe(no_mangle)]
    pub extern "C" fn fma(x: f64, y: f64, z: f64) -> f64 {
        crate::fma::fma(x, y, z)
    }
}
