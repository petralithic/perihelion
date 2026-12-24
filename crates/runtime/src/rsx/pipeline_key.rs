//! Which build and descriptor layout a pipeline cache file was saved by.
//!
//! On macOS the pipeline cache holds MoltenVK's MSL for each shader, and a file saved by a
//! build with another descriptor layout hands that MSL back to the next one: the cube-map
//! fragment programs came back with their 2D and cube texture arrays both at `texture(0)`,
//! Metal refused them ("cannot reserve 'texture' resource locations at index 0") and those
//! draws were lost, a wash over the scene (replays, 2026-12-16). The game keeps its cache in
//! the profile across installs, and the file's own header only names the driver. So a
//! `<cache>.key` file beside it holds the key of the build and layout that saved it, and a
//! cache whose key is missing or different is not loaded.

use std::ffi::{CStr, c_char};
use std::path::{Path, PathBuf};

/// FNV-1a over `bytes`, continuing from `h`.
fn fnv(h: u64, bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(h, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
}

const FNV_START: u64 = 0xcbf2_9ce4_8422_2325;

/// A descriptor layout's hash: each binding's words (binding, type, count, stages, and
/// whatever else the caller adds), in order.
#[must_use]
pub fn layout_hash(words: &[u32]) -> u64 {
    words
        .iter()
        .fold(FNV_START, |h, w| fnv(h, &w.to_le_bytes()))
}

/// This executable's identity: its size and modification time (a new install or build changes
/// it). 0 when it can't be read.
#[must_use]
pub fn build_id() -> u64 {
    let Some(meta) = std::env::current_exe()
        .ok()
        .and_then(|p| std::fs::metadata(p).ok())
    else {
        return 0;
    };
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    fnv(
        fnv(FNV_START, &meta.len().to_le_bytes()),
        &mtime.to_le_bytes(),
    )
}

/// The key a cache saved by build `build` with layout `layout` carries (never 0).
#[must_use]
pub fn key(build: u64, layout: u64) -> u64 {
    fnv(fnv(FNV_START, &build.to_le_bytes()), &layout.to_le_bytes()).max(1)
}

/// `<cache>.key`.
#[must_use]
pub fn key_path(cache: &Path) -> PathBuf {
    let mut s = cache.as_os_str().to_owned();
    s.push(".key");
    PathBuf::from(s)
}

/// Whether the cache at `cache` was saved with `key` (its key file names it).
#[must_use]
pub fn matches(cache: &Path, key: u64) -> bool {
    std::fs::read_to_string(key_path(cache))
        .ok()
        .and_then(|s| u64::from_str_radix(s.trim(), 16).ok())
        == Some(key)
}

/// Record that the cache at `cache` was saved with `key`.
///
/// # Errors
/// When the key file can't be written.
pub fn mark(cache: &Path, key: u64) -> std::io::Result<()> {
    std::fs::write(key_path(cache), format!("{key:016x}\n"))
}

/// The C string at `p` as a path; `None` for null, empty or not UTF-8.
unsafe fn path_arg<'a>(p: *const c_char) -> Option<&'a Path> {
    if p.is_null() {
        return None;
    }
    // SAFETY: the caller passes a NUL-terminated string that outlives the call.
    let s = unsafe { CStr::from_ptr(p) }.to_str().ok()?;
    (!s.is_empty()).then(|| Path::new(s))
}

/// `uint64_t rsx_pcache_key(const uint32_t* words, uint32_t n)`: the key for this build and the
/// layout described by `n` words.
///
/// # Safety
/// `words` holds `n` values (or is null with `n` 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_pcache_key(words: *const u32, n: u32) -> u64 {
    let w: &[u32] = if words.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: the caller's array holds n values.
        unsafe { std::slice::from_raw_parts(words, n as usize) }
    };
    key(build_id(), layout_hash(w))
}

/// `int rsx_pcache_key_matches(const char* cache, uint64_t key)`: 1 when the cache file at
/// `cache` was saved with `key`.
///
/// # Safety
/// `cache` is a NUL-terminated string or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_pcache_key_matches(cache: *const c_char, key: u64) -> i32 {
    // SAFETY: as the caller promises.
    i32::from(unsafe { path_arg(cache) }.is_some_and(|p| matches(p, key)))
}

/// `int rsx_pcache_key_mark(const char* cache, uint64_t key)`: records `key` for the cache file
/// at `cache`; 0 on success.
///
/// # Safety
/// `cache` is a NUL-terminated string or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_pcache_key_mark(cache: *const c_char, key: u64) -> i32 {
    // SAFETY: as the caller promises.
    match unsafe { path_arg(cache) } {
        Some(p) if mark(p, key).is_ok() => 0,
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("pcache-key-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join("pipelines-metal.bin")
    }

    #[test]
    fn a_layout_change_changes_the_key() {
        let a = layout_hash(&[0, 8, 1, 3, 48, 2, 16, 16]);
        let b = layout_hash(&[0, 8, 1, 3, 48, 2, 16, 16, 64, 2, 1, 16]);
        let c = layout_hash(&[0, 8, 1, 3, 49, 2, 16, 16]);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_eq!(a, layout_hash(&[0, 8, 1, 3, 48, 2, 16, 16]));
        assert_ne!(key(1, a), key(1, b));
        assert_ne!(key(1, a), key(2, a));
        assert_eq!(key(1, a), key(1, a));
        assert_ne!(key(0, 0), 0);
    }

    #[test]
    fn a_cache_without_its_key_or_with_another_is_refused() {
        let cache = scratch("refuse");
        let k = key(build_id(), layout_hash(&[1, 2, 3]));
        assert!(!matches(&cache, k), "no key file: refused");
        mark(&cache, k).unwrap();
        assert!(matches(&cache, k));
        assert!(!matches(&cache, key(build_id(), layout_hash(&[1, 2, 4]))));
        std::fs::write(key_path(&cache), "not hex").unwrap();
        assert!(!matches(&cache, k));
        std::fs::remove_dir_all(cache.parent().unwrap()).unwrap();
    }

    #[test]
    fn the_c_entry_points_agree() {
        let cache = scratch("ffi");
        let words = [3_u32, 7, 9];
        // SAFETY: a live array of 3 values.
        let k = unsafe { rsx_pcache_key(words.as_ptr(), 3) };
        assert_eq!(k, key(build_id(), layout_hash(&words)));
        let c = std::ffi::CString::new(cache.to_str().unwrap()).unwrap();
        // SAFETY: NUL-terminated strings, or null.
        unsafe {
            assert_eq!(rsx_pcache_key_matches(c.as_ptr(), k), 0);
            assert_eq!(rsx_pcache_key_mark(c.as_ptr(), k), 0);
            assert_eq!(rsx_pcache_key_matches(c.as_ptr(), k), 1);
            assert_eq!(rsx_pcache_key_matches(std::ptr::null(), k), 0);
            assert_eq!(rsx_pcache_key_mark(std::ptr::null(), k), -1);
        }
        std::fs::remove_dir_all(cache.parent().unwrap()).unwrap();
    }
}
