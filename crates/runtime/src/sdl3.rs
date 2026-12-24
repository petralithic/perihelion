//! SDL3, found at run time: the one sdl2-compat already loaded for the C side (or the app's own
//! on Android), so the runtime links no SDL itself and the Rust SDL3 calls and the C SDL2 calls
//! share one SDL3 underneath. The audio output (`audio::device`) and the pads (`pad`) look their
//! functions up here.

use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::OnceLock;

/// The library's handle (a `dlopen` handle, or an `HMODULE` on Windows), as an address.
fn library() -> Option<usize> {
    static LIB: OnceLock<Option<usize>> = OnceLock::new();
    *LIB.get_or_init(|| candidates().iter().find_map(|n| open(n)))
}

/// The names to try: on Apple platforms (macOS and iOS) first the loaded image whose name ends
/// in libSDL3, since sdl2-compat may have found it by a path of its own.
fn candidates() -> Vec<CString> {
    let mut names = Vec::new();
    #[cfg(target_vendor = "apple")]
    {
        unsafe extern "C" {
            fn _dyld_image_count() -> u32;
            fn _dyld_get_image_name(i: u32) -> *const c_char;
        }
        // SAFETY: dyld's image list; names stay valid while the image is loaded.
        for i in 0..unsafe { _dyld_image_count() } {
            let p = unsafe { _dyld_get_image_name(i) };
            if p.is_null() {
                continue;
            }
            // SAFETY: a NUL-terminated path from dyld.
            let name = unsafe { CStr::from_ptr(p) };
            let leaf = name
                .to_bytes()
                .rsplit(|&b| b == b'/')
                .next()
                .unwrap_or_default();
            if leaf.starts_with(b"libSDL3.") && leaf.ends_with(b".dylib") {
                names.push(name.to_owned());
            }
        }
    }
    let fixed: &[&str] = if cfg!(target_vendor = "apple") {
        &[
            "@executable_path/libSDL3.dylib",
            // An iOS app keeps its libraries in Frameworks/.
            "@executable_path/Frameworks/libSDL3.0.dylib",
            "libSDL3.0.dylib",
            "libSDL3.dylib",
        ]
    } else if cfg!(windows) {
        &["SDL3.dll"]
    } else {
        &["libSDL3.so", "libSDL3.so.0"]
    };
    names.extend(fixed.iter().filter_map(|s| CString::new(*s).ok()));
    names
}

#[cfg(unix)]
fn open(name: &CStr) -> Option<usize> {
    // SAFETY: a NUL-terminated name of a library to load or reuse.
    let h = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    (!h.is_null()).then_some(h as usize)
}

#[cfg(windows)]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
}

#[cfg(windows)]
fn open(name: &CStr) -> Option<usize> {
    // SAFETY: a NUL-terminated DLL name; an already loaded SDL3.dll comes back as it is.
    let h = unsafe { LoadLibraryA(name.as_ptr()) };
    (!h.is_null()).then_some(h as usize)
}

/// The address of SDL3 function `name` (NUL-terminated), or None without SDL3 or the symbol.
#[must_use]
pub fn sym(name: &CStr) -> Option<*mut c_void> {
    let h = library()? as *mut c_void;
    // SAFETY: a valid library handle and a NUL-terminated symbol name.
    #[cfg(unix)]
    let p = unsafe { libc::dlsym(h, name.as_ptr()) };
    // SAFETY: as above.
    #[cfg(windows)]
    let p = unsafe { GetProcAddress(h, name.as_ptr()) };
    (!p.is_null()).then_some(p)
}

/// Looks up SDL3 functions into a struct of typed fields: `sdl3_fns!(Name { field: Type =
/// "SDL_Function", ... })` defines `Name` and `Name::load() -> Option<Name>`, private to the
/// calling module (their types often are).
macro_rules! sdl3_fns {
    ($(#[$m:meta])* $name:ident { $($field:ident: $t:ty = $sym:literal),* $(,)? }) => {
        $(#[$m])*
        struct $name { $($field: $t),* }
        impl $name {
            fn load() -> Option<Self> {
                Some(Self { $($field: {
                    let p = $crate::sdl3::sym(
                        // SAFETY: a literal with one NUL at its end.
                        unsafe { std::ffi::CStr::from_bytes_with_nul_unchecked(concat!($sym, "\0").as_bytes()) },
                    )?;
                    // SAFETY: an SDL3 public API symbol with the signature of the field it fills.
                    unsafe { std::mem::transmute::<*mut std::ffi::c_void, $t>(p) }
                }),* })
            }
        }
    };
}
pub(crate) use sdl3_fns;

/// SDL3's error string for the last failure on this thread.
#[must_use]
pub fn error() -> String {
    static GET: OnceLock<Option<unsafe extern "C" fn() -> *const c_char>> = OnceLock::new();
    let f = GET.get_or_init(|| {
        // SAFETY: SDL_GetError's signature.
        sym(c"SDL_GetError").map(|p| unsafe {
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> *const c_char>(p)
        })
    });
    let Some(f) = f else {
        return String::from("SDL3 not loaded");
    };
    // SAFETY: SDL's thread-local error string, NUL-terminated.
    let p = unsafe { f() };
    if p.is_null() {
        String::new()
    } else {
        // SAFETY: as above.
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}
