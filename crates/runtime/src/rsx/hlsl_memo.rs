//! Generated shader text, kept by what it was generated from.
//!
//! The draw engine turns a program pair (`rsx_prog_inputs` plus the vertex and fragment
//! microcode) into HLSL the first time a draw uses it, about 0.2 ms a pair on an M1 Pro. A new
//! area brings around a hundred at once: a 21 ms share of a 48 ms frame on a warm 2x run of A
//! Crack in Time, with every shader and pipeline already in the caches (2026-12-10). The start's
//! program-list rescan ([`super::vulkan::lists::regen`]) already generates that same text for every recorded pair,
//! so it keeps the result here and the draw engine looks it up before generating.
//!
//! The text is a function of the inputs and the two programs' bytes alone (the program list's
//! regenerate step relies on the same fact). `RSX_HLSL_MEMO=0` turns the lookup off;
//! `RSX_HLSL_MEMO=check` generates anyway on each hit and logs any difference.

use rustc_hash::FxHashMap as HashMap;
use std::ffi::{CStr, c_char};
use std::sync::{Mutex, OnceLock, PoisonError};

use super::draw::programs::text::Text;

fn table() -> &'static Mutex<HashMap<u64, Text>> {
    static T: OnceLock<Mutex<HashMap<u64, Text>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::default()))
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
#[must_use]
pub fn key(parts: [&[u8]; 3]) -> u64 {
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
    let [vs, ps] = [vs, ps].map(|p| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned());
    put(
        key,
        Text {
            vs,
            ps,
            vi,
            fi,
            constants: nconst,
            bounds: dbz,
        },
    );
}

/// Keeps `text` for `key`, unless the memo is off or has one.
pub fn put(key: u64, text: Text) {
    if mode() != 0 {
        let mut table = table().lock().unwrap_or_else(PoisonError::into_inner);
        table.entry(key).or_insert(text);
    }
}

/// The text kept for `key`.
#[must_use]
pub fn get(key: u64) -> Option<Text> {
    if mode() == 0 {
        return None;
    }
    let t = table().lock().unwrap_or_else(PoisonError::into_inner);
    t.get(&key).cloned()
}

/// `RSX_HLSL_MEMO=check`: kept text is generated all the same, for [`check`].
#[must_use]
pub fn checking() -> bool {
    mode() == 2
}

/// Compares text just generated with what is kept for `key`, and logs the first differences.
pub fn check(key: u64, text: &Text) -> bool {
    use std::sync::atomic::{AtomicU32, Ordering};
    static HITS: AtomicU32 = AtomicU32::new(0);
    static BAD: AtomicU32 = AtomicU32::new(0);
    let same = get(key).is_some_and(|kept| kept == *text);
    // Relaxed: plain counters for the log line, nothing else is ordered by them.
    let hits = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    let bad = BAD.fetch_add(u32::from(!same), Ordering::Relaxed) + u32::from(!same);
    if !same && bad <= 8 {
        eprintln!("[hlsl-memo] key {key:016x}: kept text differs from a fresh generation");
    }
    if hits.is_power_of_two() {
        eprintln!("[hlsl-memo] check: {hits} hits, {bad} different");
    }
    same
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_and_returns_text() {
        let k = key([b"in", b"vp", b"fp"]);
        // SAFETY: NUL-terminated literals.
        unsafe { rsx_hlsl_memo_put(k, c"vs text".as_ptr(), c"ps text".as_ptr(), 1, 2, 3, 4) };
        let text = Text {
            vs: "vs text".into(),
            ps: "ps text".into(),
            vi: 1,
            fi: 2,
            constants: 3,
            bounds: 4,
        };
        assert_eq!(get(k).as_ref(), Some(&text));
        assert!(check(k, &text));
        assert!(!check(k, &Text::default()));
        assert_eq!(get(k + 1), None);
    }

    #[test]
    fn parts_do_not_run_together() {
        assert_ne!(key([b"ab", b"c", b""]), key([b"a", b"bc", b""]));
    }
}
