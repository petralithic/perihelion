//! The Vulkan loader, found at run time: building needs no Vulkan library, and a machine without one says so instead
//! of failing to start.

#[cfg(target_vendor = "apple")]
use crate::env;
use ash::{Entry, LoadingError};
use std::ffi::CString;

pub struct Loader {
    pub entry: Entry,
    /// What it was found by.
    pub name: CString,
}

/// What to try, in order. `PS3RECOMP_VULKAN_LIBRARY` comes first where the loader is no part of the system: a bundled
/// app has its own, and otherwise it is the Vulkan SDK's or Homebrew's.
fn names() -> Vec<CString> {
    #[cfg(target_vendor = "apple")]
    {
        let own = env::value(b"PS3RECOMP_VULKAN_LIBRARY").filter(|v| !v.is_empty());
        let sdk = env::value(b"VULKAN_SDK").filter(|v| !v.is_empty());
        let sdk = sdk.map(|dir| [dir, b"/lib/libvulkan.1.dylib"].concat());
        let own = own.map(<[u8]>::to_vec).into_iter().chain(sdk);
        own.filter_map(|name| CString::new(name).ok())
            .chain([
                c"libvulkan.1.dylib".into(),
                c"libvulkan.dylib".into(),
                c"/opt/homebrew/lib/libvulkan.1.dylib".into(),
                c"/usr/local/lib/libvulkan.1.dylib".into(),
            ])
            .collect()
    }
    #[cfg(windows)]
    {
        vec![c"vulkan-1.dll".into()]
    }
    #[cfg(not(any(windows, target_vendor = "apple")))]
    {
        vec![c"libvulkan.so.1".into(), c"libvulkan.so".into()]
    }
}

/// The first there is. It stays loaded while its entry, or a copy of it, is there.
pub fn load() -> Option<Loader> {
    // A library's object nothing refers to is left out of the program, and the linker allows no reference to the entry
    // itself. This brings the object in.
    #[cfg(target_vendor = "apple")]
    std::hint::black_box(moltenvk::settings as extern "C" fn());
    let mut missing = String::new();
    for name in names() {
        // SAFETY: a Vulkan loader, whose start has no requirements.
        match unsafe { Entry::load_from(name.to_string_lossy().as_ref()) } {
            Ok(entry) => return Some(Loader { entry, name }),
            Err(LoadingError::MissingEntryPoint(_)) => {
                eprintln!("[RSX vulkan] {name:?} has no vkGetInstanceProcAddr");
                return None;
            }
            Err(e) => missing = e.to_string(),
        }
    }
    eprintln!("[RSX vulkan] no Vulkan loader found: {missing}");
    None
}

/// MoltenVK reads its settings from the system's environment, so they are set there, before `main` and before any
/// thread exists: setting one while another thread reads is a use after free. The player's own stay.
///
/// - Metal compiles a pipeline's shaders on as many threads as it has: the pre-warm builds on several.
/// - Resources are bound to each stage directly, not through Metal's argument buffers: a draw's 16 textures and
///   samplers fit Metal's limits for a stage, and every draw reads them through one more indirection otherwise (2x
///   replay on an M1 Pro, MoltenVK 1.4.2: the GPU's 6.6 to 6.0 ms a frame).
/// - A submit returns at once, and MoltenVK turns the batch into Metal's commands on its queue's own thread. That was
///   29 to 39% of the backend's thread. A Crack in Time on an M1 Pro: 77.8 to 82.0 fps at Galacton Ship, 252.7 to
///   263.2 at Zolar Forest.
#[cfg(target_vendor = "apple")]
mod moltenvk {
    /// Never inlined, so that it stays in one object with the entry.
    #[inline(never)]
    pub extern "C" fn settings() {
        for (name, value) in [
            (c"MVK_CONFIG_SHOULD_MAXIMIZE_CONCURRENT_COMPILATION", c"1"),
            (c"MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS", c"0"),
            (c"MVK_CONFIG_SYNCHRONOUS_QUEUE_SUBMITS", c"0"),
        ] {
            // SAFETY: C strings, and nothing else runs yet.
            unsafe { libc::setenv(name.as_ptr(), value.as_ptr(), 0) };
        }
    }

    /// Run by dyld as the program is loaded.
    #[used]
    // SAFETY: the section holds functions of this kind.
    #[unsafe(link_section = "__DATA,__mod_init_func,mod_init_funcs")]
    static BEFORE_MAIN: extern "C" fn() = settings;
}
