//! Generated shader text, kept by what it was generated from.
//!
//! The draw engine turns a program pair (`rsx_prog_inputs` plus the vertex and fragment
//! microcode) into HLSL the first time a draw uses it, about 0.2 ms a pair on an M1 Pro. A new
//! area brings around a hundred at once: a 21 ms share of a 48 ms frame on a warm 2x run of A
//! Crack in Time, with every shader and pipeline already in the caches (2026-12-10). The start's
//! program-list rescan (`vk_rg_scan`) already generates that same text for every recorded pair,
//! so it keeps the result here and the draw engine looks it up before generating.
//!
//! The text is a function of the inputs and the two programs' bytes alone (the program list's
//! regenerate step relies on the same fact). `RSX_HLSL_MEMO=0` turns the lookup off;
//! `RSX_HLSL_MEMO=check` generates anyway on each hit and logs any difference.

use std::collections::HashMap;
use std::ffi::{CStr, c_char};
use std::sync::{Mutex, OnceLock};

struct Entry {
    vs: Box<[u8]>,
    ps: Box<[u8]>,
    vi: i32,
    fi: i32,
    nconst: u32,
    dbz: u32,
}

fn table() -> &'static Mutex<HashMap<u64, Entry>> {
    static T: OnceLock<Mutex<HashMap<u64, Entry>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}

/// 0 off, 1 on (the default), 2 check.
fn mode() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| match std::env::var("RSX_HLSL_MEMO").as_deref() {
        Ok("0") => 0,
        Ok("check") => 2,
        _ => 1,
    })
}

/// FNV-1a over the three parts, each preceded by its length so parts can't run together.
fn key(parts: [&[u8]; 3]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in parts {
        for b in (p.len() as u64).to_le_bytes().iter().chain(p) {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// # Safety
/// Each pointer is null (with length 0) or valid for its length.
unsafe fn slice<'a>(p: *const u8, n: u32) -> &'a [u8] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts(p, n as usize) }
    }
}

/// The key of a program pair: `inputs` is the `rsx_prog_inputs` struct's bytes (zeroed before it
/// was filled, so its padding is fixed), `vp` and `fp` the microcode the text is made from.
///
/// # Safety
/// Each pointer is null (with length 0) or valid for its length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_hlsl_memo_key(
    inputs: *const u8,
    inputs_len: u32,
    vp: *const u8,
    vp_len: u32,
    fp: *const u8,
    fp_len: u32,
) -> u64 {
    // SAFETY: the caller's contract.
    unsafe {
        key([
            slice(inputs, inputs_len),
            slice(vp, vp_len),
            slice(fp, fp_len),
        ])
    }
}

/// Keeps the text generated for `key` (the rescan). Does nothing while the memo is off, for a
/// failed generation (`vi` or `fi` not above 0) or when the key is already kept.
///
/// # Safety
/// `vs` and `ps` are null or NUL-terminated strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_hlsl_memo_put(
    key: u64,
    vs: *const c_char,
    ps: *const c_char,
    vi: i32,
    fi: i32,
    nconst: u32,
    dbz: u32,
) {
    if mode() == 0 || vs.is_null() || ps.is_null() || vi <= 0 || fi <= 0 {
        return;
    }
    // SAFETY: the caller's contract.
    let (vs, ps) = unsafe { (CStr::from_ptr(vs), CStr::from_ptr(ps)) };
    let entry = Entry {
        vs: vs.to_bytes_with_nul().into(),
        ps: ps.to_bytes_with_nul().into(),
        vi,
        fi,
        nconst,
        dbz,
    };
    table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entry(key)
        .or_insert(entry);
}

/// Copies the text kept for `key` into the caller's buffers and its outputs into the four
/// out-pointers: 1 when found (2 when `RSX_HLSL_MEMO=check`, so the caller generates as well and
/// calls [`rsx_hlsl_memo_check`]), 0 when not kept or a buffer is too small.
///
/// # Safety
/// `vs_out` and `ps_out` are valid for their sizes; the out-pointers are valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_hlsl_memo_get(
    key: u64,
    vs_out: *mut c_char,
    vs_size: u32,
    ps_out: *mut c_char,
    ps_size: u32,
    vi: *mut i32,
    fi: *mut i32,
    nconst: *mut u32,
    dbz: *mut u32,
) -> i32 {
    let m = mode();
    if m == 0 {
        return 0;
    }
    let t = table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(e) = t.get(&key) else { return 0 };
    if e.vs.len() > vs_size as usize || e.ps.len() > ps_size as usize {
        return 0;
    }
    // SAFETY: sizes checked above; the caller's contract for the out-pointers.
    unsafe {
        std::ptr::copy_nonoverlapping(e.vs.as_ptr().cast(), vs_out, e.vs.len());
        std::ptr::copy_nonoverlapping(e.ps.as_ptr().cast(), ps_out, e.ps.len());
        *vi = e.vi;
        *fi = e.fi;
        *nconst = e.nconst;
        *dbz = e.dbz;
    }
    if m == 2 { 2 } else { 1 }
}

/// Check mode: compares freshly generated text with what the memo returned for `key`; logs the
/// first differences. 1 when they match.
///
/// # Safety
/// `vs` and `ps` are NUL-terminated strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_hlsl_memo_check(
    key: u64,
    vs: *const c_char,
    ps: *const c_char,
    vi: i32,
    fi: i32,
    nconst: u32,
    dbz: u32,
) -> i32 {
    use std::sync::atomic::{AtomicU32, Ordering};
    static HITS: AtomicU32 = AtomicU32::new(0);
    static BAD: AtomicU32 = AtomicU32::new(0);
    let t = table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(e) = t.get(&key) else { return 0 };
    // SAFETY: the caller's contract.
    let (vs, ps) = unsafe { (CStr::from_ptr(vs), CStr::from_ptr(ps)) };
    let same = *e.vs == *vs.to_bytes_with_nul()
        && *e.ps == *ps.to_bytes_with_nul()
        && (e.vi, e.fi, e.nconst, e.dbz) == (vi, fi, nconst, dbz);
    // Relaxed: plain counters for the log line, nothing else is ordered by them.
    let hits = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    let bad = BAD.fetch_add(u32::from(!same), Ordering::Relaxed) + u32::from(!same);
    if !same && bad <= 8 {
        eprintln!("[hlsl-memo] key {key:016x}: kept text differs from a fresh generation");
    }
    if hits.is_power_of_two() {
        eprintln!("[hlsl-memo] check: {hits} hits, {bad} different");
    }
    i32::from(same)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_and_returns_text() {
        let k = key([b"in", b"vp", b"fp"]);
        // SAFETY: NUL-terminated literals and local out-buffers.
        unsafe {
            rsx_hlsl_memo_put(k, c"vs text".as_ptr(), c"ps text".as_ptr(), 1, 2, 3, 4);
            let (mut vs, mut ps) = ([0 as c_char; 16], [0 as c_char; 16]);
            let (mut vi, mut fi, mut nc, mut dz) = (0, 0, 0, 0);
            let got = rsx_hlsl_memo_get(
                k,
                vs.as_mut_ptr(),
                16,
                ps.as_mut_ptr(),
                16,
                &raw mut vi,
                &raw mut fi,
                &raw mut nc,
                &raw mut dz,
            );
            assert_eq!(got, 1);
            assert_eq!(CStr::from_ptr(vs.as_ptr()), c"vs text");
            assert_eq!(CStr::from_ptr(ps.as_ptr()), c"ps text");
            assert_eq!((vi, fi, nc, dz), (1, 2, 3, 4));
            // Too small a buffer: not found rather than cut short.
            assert_eq!(
                rsx_hlsl_memo_get(
                    k,
                    vs.as_mut_ptr(),
                    4,
                    ps.as_mut_ptr(),
                    16,
                    &raw mut vi,
                    &raw mut fi,
                    &raw mut nc,
                    &raw mut dz
                ),
                0
            );
        }
    }

    #[test]
    fn parts_do_not_run_together() {
        assert_ne!(key([b"ab", b"c", b""]), key([b"a", b"bc", b""]));
    }
}
