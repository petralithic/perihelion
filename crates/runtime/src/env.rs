//! The process environment as the runtime reads it: each variable looked up in the OS once,
//! then answered from a fixed table with no lock.
//!
//! ps3recomp's C has about 800 `getenv` calls, many of them diagnostic gates on per-draw and
//! per-syscall paths. The C library's `getenv` scans every variable on each call (and on
//! Windows takes the environment lock), and `setenv` on one thread while another thread scans
//! can hand that thread a freed pointer. `include/ps3_env.h`, force-included into the runtime,
//! sends `getenv` here. A value set after start goes through [`set`], which changes the table
//! and never the OS environment, so no thread ever walks an environment being rewritten.
//!
//! Each slot's value is published before its key (release, read with acquire), so a reader that
//! finds the key sees its value. Values are never freed: a pointer handed out stays valid for
//! the life of the process, as `getenv`'s does. A changed value leaks the old one, which only
//! a handful of settings do, once.

use std::ffi::{CStr, CString, c_char};
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicPtr, Ordering};

const SLOTS: usize = 1024;

struct Slot {
    key: AtomicPtr<c_char>,
    /// Null for a variable that is unset (once looked up, or after [`unset`]).
    val: AtomicPtr<c_char>,
}

static TABLE: [Slot; SLOTS] = [const {
    Slot {
        key: AtomicPtr::new(ptr::null_mut()),
        val: AtomicPtr::new(ptr::null_mut()),
    }
}; SLOTS];
/// Held while a slot is filled or changed. Readers never take it.
static WRITE: Mutex<()> = Mutex::new(());

/// Names compare as the OS compares them: ignoring ASCII case on Windows.
fn same(a: &[u8], b: &[u8]) -> bool {
    if cfg!(windows) {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

fn hash(name: &[u8]) -> usize {
    let mut h: u32 = 2_166_136_261;
    for &c in name {
        let c = if cfg!(windows) {
            c.to_ascii_uppercase()
        } else {
            c
        };
        h = (h ^ u32::from(c)).wrapping_mul(16_777_619);
    }
    h as usize
}

enum Found {
    /// The slot holding the name.
    At(usize),
    /// The first empty slot of its probe sequence.
    Free(usize),
    Full,
}

fn find(name: &[u8]) -> Found {
    let start = hash(name) % SLOTS;
    for n in 0..SLOTS {
        let i = (start + n) % SLOTS;
        let k = TABLE[i].key.load(Ordering::Acquire);
        if k.is_null() {
            return Found::Free(i);
        }
        // SAFETY: a published key is a leaked, NUL-terminated CString, never freed.
        if same(unsafe { CStr::from_ptr(k) }.to_bytes(), name) {
            return Found::At(i);
        }
    }
    Found::Full
}

fn leak(bytes: &[u8]) -> *mut c_char {
    match CString::new(bytes) {
        Ok(s) => s.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

fn os_lookup(name: &[u8]) -> Option<Vec<u8>> {
    let name = std::str::from_utf8(name).ok()?;
    if name.is_empty() || name.contains('=') {
        return None;
    }
    let v = std::env::var_os(name)?;
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(v.as_bytes().to_vec())
    }
    #[cfg(not(unix))]
    {
        Some(v.to_string_lossy().into_owned().into_bytes())
    }
}

/// The variable's value: the table's, else the OS's, looked up once and kept.
pub fn get(name: &[u8]) -> *mut c_char {
    if name.is_empty() {
        return ptr::null_mut();
    }
    if let Found::At(i) = find(name) {
        return TABLE[i].val.load(Ordering::Acquire);
    }
    let _w = WRITE.lock().unwrap_or_else(|e| e.into_inner());
    match find(name) {
        Found::At(i) => TABLE[i].val.load(Ordering::Acquire),
        Found::Free(i) => {
            let val = os_lookup(name).map_or(ptr::null_mut(), |v| leak(&v));
            let key = leak(name);
            if !key.is_null() {
                TABLE[i].val.store(val, Ordering::Release);
                TABLE[i].key.store(key, Ordering::Release);
            }
            val
        }
        // A full table: the OS answer, uncached (still never a pointer into the environment).
        Found::Full => os_lookup(name).map_or(ptr::null_mut(), |v| leak(&v)),
    }
}

/// The variable's value as [`get`] finds it.
pub fn value(name: &[u8]) -> Option<&'static [u8]> {
    let p = get(name);
    // SAFETY: a value of the table is NUL-terminated and never freed.
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_bytes())
}

/// Sets the variable for the runtime's readers, leaving the OS environment alone. `overwrite`
/// false keeps a value already set. False when the name is empty, has '=' or a NUL, or the
/// table is full.
pub fn set(name: &[u8], value: Option<&[u8]>, overwrite: bool) -> bool {
    if name.is_empty() || name.contains(&b'=') || name.contains(&0) {
        return false;
    }
    let _w = WRITE.lock().unwrap_or_else(|e| e.into_inner());
    let i = match find(name) {
        Found::At(i) => i,
        Found::Free(i) => {
            // First, the OS value, so `overwrite` false sees one set before start.
            let os = os_lookup(name).map_or(ptr::null_mut(), |v| leak(&v));
            let key = leak(name);
            if key.is_null() {
                return false;
            }
            TABLE[i].val.store(os, Ordering::Release);
            TABLE[i].key.store(key, Ordering::Release);
            i
        }
        Found::Full => return false,
    };
    if !overwrite && !TABLE[i].val.load(Ordering::Acquire).is_null() {
        return true;
    }
    let v = match value {
        Some(v) => {
            let p = leak(v);
            if p.is_null() {
                return false;
            }
            p
        }
        None => ptr::null_mut(),
    };
    TABLE[i].val.store(v, Ordering::Release);
    true
}

/// `char* ps3_getenv(const char* name)`: as `getenv`, from the table.
///
/// # Safety
///
/// `name` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ps3_getenv(name: *const c_char) -> *mut c_char {
    if name.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: the caller's contract.
    get(unsafe { CStr::from_ptr(name) }.to_bytes())
}

/// `int ps3_setenv(const char* name, const char* value, int overwrite)`: as `setenv`, for the
/// runtime's readers only (the OS environment is untouched). 0, or -1 for a bad name.
///
/// # Safety
///
/// `name` and `value` are null or NUL-terminated strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ps3_setenv(
    name: *const c_char,
    value: *const c_char,
    overwrite: std::ffi::c_int,
) -> std::ffi::c_int {
    if name.is_null() {
        return -1;
    }
    // SAFETY: the caller's contract.
    let (n, v) = unsafe {
        (
            CStr::from_ptr(name).to_bytes(),
            if value.is_null() {
                &b""[..]
            } else {
                CStr::from_ptr(value).to_bytes()
            },
        )
    };
    if set(n, Some(v), overwrite != 0) {
        0
    } else {
        -1
    }
}

/// `int ps3_unsetenv(const char* name)`: as `unsetenv`, for the runtime's readers only.
///
/// # Safety
///
/// `name` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ps3_unsetenv(name: *const c_char) -> std::ffi::c_int {
    if name.is_null() {
        return -1;
    }
    // SAFETY: the caller's contract.
    if set(unsafe { CStr::from_ptr(name) }.to_bytes(), None, true) {
        0
    } else {
        -1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(name: &str) -> Option<String> {
        let p = get(name.as_bytes());
        // SAFETY: get returns null or a leaked CString.
        (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }

    #[test]
    fn reads_the_os_once_and_keeps_it() {
        // SAFETY: this test alone uses the name, and no other thread reads it.
        unsafe { std::env::set_var("PH_ENV_TEST_ONCE", "a") };
        assert_eq!(read("PH_ENV_TEST_ONCE").as_deref(), Some("a"));
        let p = get(b"PH_ENV_TEST_ONCE");
        unsafe { std::env::set_var("PH_ENV_TEST_ONCE", "b") };
        assert_eq!(
            get(b"PH_ENV_TEST_ONCE"),
            p,
            "the same pointer, not a new lookup"
        );
        assert_eq!(read("PH_ENV_TEST_UNSET_X"), None);
    }

    #[test]
    fn set_changes_the_runtime_view_only() {
        assert!(set(b"PH_ENV_TEST_SET", Some(b"medium"), true));
        assert_eq!(read("PH_ENV_TEST_SET").as_deref(), Some("medium"));
        assert!(std::env::var_os("PH_ENV_TEST_SET").is_none());
        let old = get(b"PH_ENV_TEST_SET");
        assert!(set(b"PH_ENV_TEST_SET", Some(b"low"), false));
        assert_eq!(read("PH_ENV_TEST_SET").as_deref(), Some("medium"));
        assert!(set(b"PH_ENV_TEST_SET", Some(b"low"), true));
        assert_eq!(read("PH_ENV_TEST_SET").as_deref(), Some("low"));
        // SAFETY: the old value is never freed.
        assert_eq!(unsafe { CStr::from_ptr(old) }.to_bytes(), b"medium");
        assert!(set(b"PH_ENV_TEST_SET", None, true));
        assert_eq!(read("PH_ENV_TEST_SET"), None);
        assert!(!set(b"A=B", Some(b"x"), true));
        assert!(!set(b"", Some(b"x"), true));
    }

    #[test]
    fn many_threads_read_while_one_sets() {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let readers: Vec<_> = (0..4)
            .map(|t| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut n = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        let v = read("PH_ENV_TEST_RACE");
                        assert!(matches!(v.as_deref(), None | Some("x") | Some("y")));
                        let _ = read(&format!("PH_ENV_TEST_R{t}_{}", n % 64));
                        n += 1;
                    }
                })
            })
            .collect();
        for k in 0..2000 {
            set(
                b"PH_ENV_TEST_RACE",
                Some(if k % 2 == 0 { b"x" } else { b"y" }),
                true,
            );
        }
        stop.store(true, Ordering::Relaxed);
        for r in readers {
            r.join().unwrap();
        }
    }
}
