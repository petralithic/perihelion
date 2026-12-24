//! The C side of the up-front compile: the renderer's pre-warm through a thin shim
//! (`rsx_vk_prewarm_fg_*` in ps3recomp's Vulkan backend), and the calls the settings menu and
//! the boot hold make (`phl_prewarm_*`).
//!
//! One compile at a time for the whole process, behind a mutex: the menu and the boot hold
//! both call from the render thread, and the pre-warm workers never call in.
//!
//! The game links these through its own Rust static library, which depends on this crate
//! (Aphelion: crates/engine), so one copy of Rust's std serves both.

use super::{Backend, Counts, Foreground, Phase, Setting};
use std::ffi::{c_char, c_int};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

unsafe extern "C" {
    /// Joins the pre-warm of every listed variant at this run's resolution with workers up
    /// to `threads` in all; returns the number listed, 0 when there is nothing to build.
    fn rsx_vk_prewarm_fg_start(threads: u32) -> u32;
    /// The pre-warm's counters: built, failed, without programs, whether it still runs, and
    /// the kept pipelines and their limit.
    fn rsx_vk_prewarm_fg_counts(
        built: *mut u32,
        failed: *mut u32,
        absent: *mut u32,
        running: *mut c_int,
        kept: *mut u32,
        keep_cap: *mut u32,
    );
    /// Stops the pre-warm after the pipeline each worker is building.
    fn rsx_vk_prewarm_fg_stop();
    /// Clears an earlier skip, so workers may join again.
    fn rsx_vk_prewarm_fg_resume();
}

/// The renderer, through the shim.
struct Renderer;

impl Backend for Renderer {
    fn start(&mut self, threads: u32) -> u32 {
        // SAFETY: the shim takes and returns plain counts.
        unsafe { rsx_vk_prewarm_fg_start(threads) }
    }

    fn counts(&self) -> Counts {
        let (mut built, mut failed, mut absent, mut running, mut kept, mut keep_cap) =
            (0u32, 0u32, 0u32, 0 as c_int, 0u32, 0u32);
        // SAFETY: each pointer is to a local the shim writes once.
        unsafe {
            rsx_vk_prewarm_fg_counts(
                &mut built,
                &mut failed,
                &mut absent,
                &mut running,
                &mut kept,
                &mut keep_cap,
            )
        };
        let keys = crate::rsx::shader_keys::progress();
        Counts {
            built,
            failed,
            absent,
            running: running != 0,
            kept,
            keep_cap,
            keys_done: keys.done,
            keys_pending: keys.pending,
            keys_scanning: keys.scanning,
        }
    }

    fn stop(&mut self) {
        // SAFETY: no arguments; the shim only sets the pre-warm's stop flag.
        unsafe { rsx_vk_prewarm_fg_stop() }
    }
}

/// The first call of a compile clears an earlier skip; [`Backend::start`] is then called again
/// on every poll to join more workers.
fn resume() {
    // SAFETY: no arguments; the shim only clears the skip flag.
    unsafe { rsx_vk_prewarm_fg_resume() }
}

static JOB: Mutex<Option<Foreground>> = Mutex::new(None);

fn with_job<T>(f: impl FnOnce(&mut Foreground) -> T) -> T {
    let mut g = JOB.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Foreground::default))
}

/// The saved setting, from the environment settings.txt is loaded into: 0 while playing, 1
/// before playing (the default).
#[unsafe(no_mangle)]
pub extern "C" fn phl_prewarm_setting() -> c_int {
    c_int::from(Setting::from_env() == Setting::AtStartup)
}

/// The settings.txt value for a setting (0 while playing, 1 before playing): a static string.
#[unsafe(no_mangle)]
pub extern "C" fn phl_prewarm_setting_value(at_startup: c_int) -> *const c_char {
    if at_startup != 0 {
        c"startup".as_ptr()
    } else {
        c"background".as_ptr()
    }
}

/// Starts a foreground compile (`threads` 0: all cores but one) and returns its [`Phase`].
#[unsafe(no_mangle)]
pub extern "C" fn phl_prewarm_begin(threads: u32) -> c_int {
    // While playing (Compile now), compiles keep to the background's share of the cores
    // ([`super::GAMEPLAY_WORKERS`]): gameplay and audio keep the rest.
    let threads = if threads == 0 {
        super::GAMEPLAY_WORKERS
    } else {
        threads
    };
    begin(threads)
}

fn begin(threads: u32) -> c_int {
    resume();
    with_job(|j| j.begin(&mut Renderer, threads)) as c_int
}

/// Whether the game's input is held at rest: a compile begun at startup, still running.
/// Read on every pad poll from game threads, so a flag rather than the job's mutex
/// (Relaxed: it only gates input; nothing is published through it).
static HOLD: AtomicBool = AtomicBool::new(false);

/// "Compile shaders up front: At startup": like [`phl_prewarm_begin`], and the game sees its
/// controls at rest until the compile ends or is skipped, so it waits at the title screen.
#[unsafe(no_mangle)]
pub extern "C" fn phl_prewarm_begin_at_startup(threads: u32) -> c_int {
    // Held at the title screen nothing else needs the cores: all but one (`threads` 0).
    let p = begin(threads);
    HOLD.store(p == Phase::Running as c_int, Ordering::Relaxed);
    p
}

/// Called by a compile worker before each pipeline: while the game is held for the compile,
/// the worker runs at the class of work the player is waiting on, otherwise at the background
/// class its name gave it ([`crate::thread::compile_class`]). Cheap when nothing changes.
#[unsafe(no_mangle)]
pub extern "C" fn phl_compile_thread_qos() {
    crate::thread::compile_class(HOLD.load(Ordering::Relaxed));
}

/// A skip asked for from a game thread (the pad's Circle while input is held), taken by the
/// next [`phl_prewarm_poll`].
static SKIP: AtomicBool = AtomicBool::new(false);

/// Asks the running compile to skip at the next poll; callable from any thread.
#[unsafe(no_mangle)]
pub extern "C" fn phl_prewarm_request_skip() {
    SKIP.store(true, Ordering::Relaxed);
}

/// Whether the game is held for a compile begun at startup.
pub(crate) fn held() -> bool {
    HOLD.load(Ordering::Relaxed)
}

/// Nonzero while a compile begun at startup runs: the pad reads at rest meanwhile.
#[unsafe(no_mangle)]
pub extern "C" fn phl_prewarm_input_held() -> c_int {
    HOLD.load(Ordering::Relaxed) as c_int
}

/// Once a frame while it runs: `skip` nonzero ends it early. Returns its [`Phase`].
#[unsafe(no_mangle)]
pub extern "C" fn phl_prewarm_poll(skip: c_int) -> c_int {
    let skip = skip != 0 || SKIP.swap(false, Ordering::Relaxed);
    let p = with_job(|j| j.poll(&mut Renderer, skip));
    if p != Phase::Running {
        HOLD.store(false, Ordering::Relaxed);
    }
    p as c_int
}

/// How far it is, for the menu's row ([`Foreground::short`]).
pub(crate) fn short() -> String {
    with_job(|j| j.short())
}

/// The progress bar's share (0 to 1) and its line, NUL-terminated into `text` (`cap` bytes,
/// cut short to fit). Returns the [`Phase`]; [`Phase::Idle`] before any compile.
///
/// # Safety
/// `frac` is null or writable; `text` is null or `cap` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn phl_prewarm_progress(
    frac: *mut f32,
    text: *mut c_char,
    cap: usize,
) -> c_int {
    let (phase, f, label) = with_job(|j| (j.phase(), j.fraction(), j.label()));
    if !frac.is_null() {
        // SAFETY: the caller passes a writable float or null.
        unsafe { *frac = f };
    }
    if !text.is_null() && cap > 0 {
        let mut n = label.len().min(cap - 1);
        while !label.is_char_boundary(n) {
            n -= 1;
        }
        // SAFETY: `n + 1 <= cap` bytes are written into the caller's buffer of `cap`.
        unsafe {
            std::ptr::copy_nonoverlapping(label.as_ptr(), text.cast::<u8>(), n);
            *text.add(n) = 0;
        }
    }
    phase as c_int
}

/// No Vulkan backend (the `no-vulkan` feature, and the test binary): no pre-warm, the up-front
/// compile finds nothing listed. The game links the renderer's.
#[cfg(any(test, feature = "no-vulkan"))]
mod no_vulkan {
    use std::ffi::c_int;

    #[unsafe(no_mangle)]
    extern "C" fn rsx_vk_prewarm_fg_start(_threads: u32) -> u32 {
        0
    }
    /// # Safety
    /// Each pointer is null or writable.
    #[unsafe(no_mangle)]
    unsafe extern "C" fn rsx_vk_prewarm_fg_counts(
        b: *mut u32,
        f: *mut u32,
        a: *mut u32,
        r: *mut c_int,
        k: *mut u32,
        c: *mut u32,
    ) {
        // SAFETY: as the caller promises.
        unsafe {
            for p in [b, f, a, k, c] {
                if let Some(p) = p.as_mut() {
                    *p = 0;
                }
            }
            if let Some(r) = r.as_mut() {
                *r = 0;
            }
        }
    }
    #[unsafe(no_mangle)]
    extern "C" fn rsx_vk_prewarm_fg_stop() {}
    #[unsafe(no_mangle)]
    extern "C" fn rsx_vk_prewarm_fg_resume() {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setting_values_are_settings_txt_values() {
        // SAFETY: both are static NUL-terminated strings.
        let v = |on| unsafe { std::ffi::CStr::from_ptr(phl_prewarm_setting_value(on)) };
        assert_eq!(v(1).to_str().unwrap(), Setting::AtStartup.value());
        assert_eq!(v(0).to_str().unwrap(), Setting::Background.value());
    }

    #[test]
    fn progress_before_any_compile_is_idle_and_empty() {
        let mut f = 2.0f32;
        let mut buf = [b'x' as c_char; 8];
        // SAFETY: both buffers are local and writable.
        let p = unsafe { phl_prewarm_progress(&mut f, buf.as_mut_ptr(), buf.len()) };
        assert_eq!(p, Phase::Idle as c_int);
        assert_eq!((f, buf[0]), (0.0, 0));
    }
}
