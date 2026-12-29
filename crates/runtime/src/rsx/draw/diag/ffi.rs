//! The diagnostics as `rsx_draw_engine.c` calls them. It declares them itself, and tests
//! [`g_rsx_diag`] before each call.

use std::ffi::{CStr, c_char};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};

use super::counts::Counts;
use super::frame_log::FrameLog;
use super::hitch::{Hitch, Waits, ticks};
use super::pass_dump::PassDump;
use super::shader_dump::{self, Fragment};
use super::stats::{Held, Stats, Watch};
use super::units::Unbound;
use super::view::{Draw, Targets, View};
use super::{Config, flag};
use crate::rsx::writewatch as ww;

/// What was asked for ([`flag`]). 0 until the engine starts.
#[unsafe(no_mangle)]
pub static g_rsx_diag: AtomicU32 = AtomicU32::new(0);

/// The frame clock's microseconds draining the FIFO and presenting, which a port adds to.
#[unsafe(no_mangle)]
pub static g_rt_drain_total_us: AtomicU64 = AtomicU64::new(0);
#[unsafe(no_mangle)]
pub static g_rt_present_total_us: AtomicU64 = AtomicU64::new(0);
/// The Vulkan backend's microseconds waiting on the GPU.
#[unsafe(no_mangle)]
pub static g_rsx_gpu_wait_us: AtomicU64 = AtomicU64::new(0);

struct Diag {
    hitch: Mutex<Hitch>,
    stats: Mutex<Stats>,
    draws: Mutex<Draws>,
    shaders: Option<PathBuf>,
    failed_shaders: AtomicU32,
}

/// Those that see every draw.
struct Draws {
    passes: Option<PassDump>,
    frame: Option<FrameLog>,
    unbound: Option<Unbound>,
}

static DIAG: OnceLock<Diag> = OnceLock::new();

/// The walker's thread is the only one here, so nothing waits.
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `void rsx_diag_init(void)`: reads what is asked for, the first time.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_diag_init() {
    DIAG.get_or_init(|| {
        let config = Config::new(|k| std::env::var_os(k));
        let flags = config.flags();
        g_rsx_diag.store(flags, Relaxed);
        Diag {
            hitch: Mutex::new(Hitch::new(config.hitch_ms.unwrap_or(u64::MAX))),
            stats: Mutex::default(),
            draws: Mutex::new(Draws {
                passes: config.passes.map(PassDump::new),
                frame: config.frame_gate.map(FrameLog::new),
                unbound: (flags & flag::VERIFY_UNITS != 0).then(Unbound::default),
            }),
            shaders: config.shaders,
            failed_shaders: AtomicU32::new(0),
        }
    });
}

/// `void rsx_diag_draw(const rsx_diag_view* v, const rsx_diag_draw* d)`: a draw about to go to
/// the backend.
///
/// # Safety
///
/// Both are live, and what they point to is still during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_diag_draw(v: &View, d: &Draw) {
    let Some(diag) = DIAG.get() else { return };
    let mut to = lock(&diag.draws);
    if let Some(p) = to.passes.as_mut().filter(|p| !p.done()) {
        p.draw(v, d);
    }
    if let Some(line) = to.frame.as_mut().and_then(|f| f.draw(v, d)) {
        eprintln!("{line}");
    }
    for line in to.unbound.as_mut().map_or_else(Vec::new, |u| u.draw(v, d)) {
        eprintln!("{line}");
    }
}

/// `void rsx_diag_clear(const rsx_diag_view* v, const rsx_diag_targets* t)`: a clear about to go
/// to the backend. `t` names a depth buffer only when that is cleared.
///
/// # Safety
///
/// As [`rsx_diag_draw`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_diag_clear(v: &View, t: &Targets) {
    let Some(diag) = DIAG.get() else { return };
    if let Some(p) = lock(&diag.draws).passes.as_mut().filter(|p| !p.done()) {
        p.clear(v, t);
    }
}

/// `void rsx_diag_present(const rsx_diag_view* v, u32 shown)`: the frame ends with colour target
/// slot `shown`.
///
/// # Safety
///
/// As [`rsx_diag_draw`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_diag_present(v: &View, shown: u32) {
    let Some(diag) = DIAG.get() else { return };
    let mut to = lock(&diag.draws);
    if let Some(p) = to.passes.as_mut().filter(|p| !p.done()) {
        p.present(v, shown);
    }
    if let Some(line) = to.frame.as_mut().and_then(|f| f.present(v.frame)) {
        eprintln!("{line}");
    }
}

/// `void rsx_diag_stats(const rsx_diag_held* held)`: prints the counts since the last call.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_diag_stats(held: &Held) {
    let Some(diag) = DIAG.get() else { return };
    let take = |c: &AtomicU64| c.swap(0, Relaxed);
    let watch = Watch {
        polls: take(&ww::g_rsx_ww_polls),
        poll_us: take(&ww::g_rsx_ww_poll_us),
        pages: take(&ww::g_rsx_ww_pages),
        heap_polls: take(&ww::g_rsx_ww_heap_polls),
        heap_us: take(&ww::g_rsx_ww_heap_us),
        heap_mb: ww::rsx_ww_heap_span_mb(),
        range_us: std::array::from_fn(|i| take(&ww::g_rsx_ww_range_us[i])),
        first_checks: take(&ww::g_rsx_ww_demand_pulls),
    };
    let report = lock(&diag.stats).report(ticks(), Counts::now(), held, &watch);
    eprintln!("{report}");
    crate::rsx::ffi::rsx_fp_no_end_report();
}

/// `void rsx_diag_frame(u32 frame, u64 us)`: a guest flip, `us` after the one before.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_diag_frame(frame: u32, us: u64) {
    let Some(diag) = DIAG.get() else { return };
    let waits = Waits {
        drain: g_rt_drain_total_us.load(Relaxed),
        present: g_rt_present_total_us.load(Relaxed),
        gpu: g_rsx_gpu_wait_us.load(Relaxed),
    };
    if let Some(line) = lock(&diag.hitch).frame(frame, us, ticks(), Counts::now(), waits) {
        eprintln!("{line}");
    }
}

/// `int rsx_diag_verify_say(u32 kind)`: whether to log one more mismatch of this kind, a bit of
/// `RSX_ENG_VERIFY`: the first 40, then each 500th.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_diag_verify_say(kind: u32) -> i32 {
    static SEEN: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
    let n = SEEN[kind.trailing_zeros().min(3) as usize].fetch_add(1, Relaxed) + 1;
    i32::from(n <= 40 || n.is_multiple_of(500))
}

/// `rsx_diag_shader`: a pipeline just made.
#[repr(C)]
pub struct Shader {
    vs: *const c_char,
    ps: *const c_char,
    /// The guest's fragment program, null for the built-in one.
    fp: *const u8,
    fp_bytes: u32,
    fp_location: u32,
    fp_offset: u32,
    fp_control: u32,
    fp_hash: u64,
    /// 0 when it failed.
    handle: u32,
}

/// `void rsx_diag_shader_made(const rsx_diag_shader* s)`.
///
/// # Safety
///
/// `vs` and `ps` are C strings, and `fp` is null or points to `fp_bytes` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_diag_shader_made(s: &Shader) {
    let Some(diag) = DIAG.get() else { return };
    let Some(dir) = &diag.shaders else { return };
    // SAFETY: the caller's contract.
    let [vs, ps] = [s.vs, s.ps].map(|p| unsafe { CStr::from_ptr(p) }.to_bytes());
    let fp = (!s.fp.is_null() && s.fp_bytes != 0).then(|| Fragment {
        // SAFETY: the caller's contract.
        code: unsafe { std::slice::from_raw_parts(s.fp, s.fp_bytes as usize) },
        location: s.fp_location,
        offset: s.fp_offset,
        control: s.fp_control,
        hash: s.fp_hash,
    });
    if let Err(e) = shader_dump::write(dir, &diag.failed_shaders, s.handle, vs, ps, fp.as_ref()) {
        eprintln!("[rsx engine] shader dump to {}: {e}", dir.display());
    }
}
