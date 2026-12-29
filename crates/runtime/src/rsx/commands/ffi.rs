//! The command processor's C interface (`rsx_commands.h`), and the backend callbacks.

use std::cell::UnsafeCell;
use std::ffi::{c_int, c_void};
use std::mem::MaybeUninit;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use super::stats::Stats;
use super::{Channel, Outcome};
use crate::lv2::cell::first;
use crate::rsx::state::{State, Texture};

/// A callback that takes the changed state. The backend may keep the pointer.
type OnState = Option<unsafe extern "C" fn(*mut c_void, *const State)>;
type OnDraw = Option<unsafe extern "C" fn(*mut c_void, u32, u32, u32)>;
type OnUser = Option<unsafe extern "C" fn(*mut c_void)>;

/// `rsx_backend`: the vtable of a backend that draws from `rsx_state`.
#[repr(C)]
pub struct Backend {
    pub userdata: *mut c_void,
    pub init: Option<unsafe extern "C" fn(*mut c_void, u32, u32) -> c_int>,
    pub shutdown: OnUser,
    pub begin_frame: OnUser,
    pub end_frame: OnUser,
    pub present: Option<unsafe extern "C" fn(*mut c_void, u32)>,
    pub set_render_target: OnState,
    pub set_viewport: OnState,
    pub set_blend: OnState,
    pub set_depth_stencil: OnState,
    pub set_color_mask: OnState,
    pub set_alpha_test: OnState,
    pub set_shader: OnState,
    pub set_vertex_attribs: OnState,
    pub clear: Option<unsafe extern "C" fn(*mut c_void, u32, u32, f32, u8)>,
    pub draw_arrays: OnDraw,
    pub draw_indexed: OnDraw,
    pub bind_texture: Option<unsafe extern "C" fn(*mut c_void, u32, *const Texture)>,
}

// rsx_commands.h asserts the same numbers on the C side.
const _: () = {
    use std::mem::offset_of;
    let p = size_of::<usize>();
    assert!(size_of::<Backend>() == 18 * p && offset_of!(Backend, set_render_target) == 6 * p);
    assert!(offset_of!(Backend, clear) == 14 * p && offset_of!(Backend, bind_texture) == 17 * p);
};

static BACKEND: AtomicPtr<Backend> = AtomicPtr::new(std::ptr::null_mut());
static CHANNEL: Channel = Channel::new();

/// The registers behind the memory methods, for a capture: notify context, semaphore context,
/// semaphore offset.
pub fn channel_registers() -> [&'static AtomicU32; 3] {
    [
        &CHANNEL.notify,
        &CHANNEL.semaphore,
        &CHANNEL.semaphore_offset,
    ]
}
static STATS: Stats = Stats::new();

/// The last `SET_REFERENCE`. cellGcmSys reads it by this name, and a capture keeps it.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static g_rsx_last_reference: AtomicU32 = AtomicU32::new(0);

/// `RSX_TRACE=N` logs the first N methods (250 for a bare 1), after the first `RSX_TRACE_SKIP`,
/// and with `RSX_TRACE_IDLE` only once three flips in a row carried no draw (a movie, a loading
/// screen).
struct Trace {
    limit: u64,
    skip: u64,
    idle: bool,
    seen: AtomicU64,
    flips: AtomicU32,
    draws: AtomicU64,
    quiet: AtomicU32,
}

/// `None` when tracing is off.
fn trace() -> Option<&'static Trace> {
    static TRACE: OnceLock<Option<Trace>> = OnceLock::new();
    TRACE
        .get_or_init(|| {
            let number = |k| -> Option<u64> { std::env::var(k).ok()?.trim().parse().ok() };
            std::env::var_os("RSX_TRACE")?;
            Some(Trace {
                limit: number("RSX_TRACE").filter(|&n| n > 1).unwrap_or(250),
                skip: number("RSX_TRACE_SKIP").unwrap_or(0),
                idle: std::env::var_os("RSX_TRACE_IDLE").is_some(),
                seen: AtomicU64::new(0),
                flips: AtomicU32::new(0),
                draws: AtomicU64::new(0),
                quiet: AtomicU32::new(0),
            })
        })
        .as_ref()
}

impl Trace {
    #[cold]
    fn method(&self, method: u32, data: u32) {
        if self.idle {
            let flips = host::flips();
            if self.flips.swap(flips, Ordering::Relaxed) != flips {
                let draws = STATS.draws();
                if self.draws.swap(draws, Ordering::Relaxed) == draws {
                    self.quiet.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.quiet.store(0, Ordering::Relaxed);
                }
            }
            if self.quiet.load(Ordering::Relaxed) < 3 {
                return;
            }
        }
        let n = self.seen.fetch_add(1, Ordering::Relaxed);
        if (self.skip..self.skip.saturating_add(self.limit)).contains(&n) {
            eprintln!("[rsxm] method=0x{method:04X} data=0x{data:08X}");
        }
    }
}

#[cold]
fn stats_line() {
    static START: OnceLock<Instant> = OnceLock::new();
    if STATS.due(START.get_or_init(Instant::now).elapsed().as_secs() + 1) {
        let (uploads, bytes) = host::uploads();
        let us = crate::timeline::now_us();
        eprintln!("{}", STATS.line(host::flips(), uploads, bytes, us));
    }
}

#[cfg(not(test))]
mod host {
    use std::ffi::c_ulong;

    unsafe extern "C" {
        static g_eng_tex_uploads: c_ulong;
        static g_eng_tex_upload_bytes: c_ulong;
    }

    /// Flips the title has asked for.
    pub fn flips() -> u32 {
        crate::rsx::gcm::flips_so_far()
    }

    /// The draw engine's texture uploads: how many, how many bytes.
    #[allow(clippy::useless_conversion, reason = "32 bits on Windows")]
    pub fn uploads() -> (u64, u64) {
        // SAFETY: the draw engine's `volatile` counters; the walker's thread writes them.
        unsafe {
            (
                (&raw const g_eng_tex_uploads).read_volatile().into(),
                (&raw const g_eng_tex_upload_bytes).read_volatile().into(),
            )
        }
    }
}

/// Hands the backend the groups that changed, then the changed textures.
///
/// # Safety
/// As [`rsx_process_method`]; `b` is a registered backend.
unsafe fn begin(b: &Backend, state: *mut State) {
    // SAFETY: the caller's contract. The borrow ends before any callback.
    let (groups, textures) = unsafe {
        let s = &*state;
        let groups = [
            (s.surface_dirty != 0, b.set_render_target),
            (s.viewport_dirty != 0, b.set_viewport),
            (s.blend_dirty != 0, b.set_blend),
            (s.depth_dirty | s.stencil_dirty != 0, b.set_depth_stencil),
            (s.color_mask_dirty != 0, b.set_color_mask),
            (s.alpha_dirty != 0, b.set_alpha_test),
            (s.shader_dirty != 0, b.set_shader),
            (s.vertex_dirty != 0, b.set_vertex_attribs),
        ];
        (groups, s.texture_dirty != 0)
    };
    for f in groups.iter().filter_map(|&(dirty, f)| f.filter(|_| dirty)) {
        // SAFETY: the backend's own function and userdata; the state outlives it.
        unsafe { f(b.userdata, state) };
    }
    if let Some(bind) = b.bind_texture.filter(|_| textures) {
        for unit in 0..super::TEXTURES {
            // SAFETY: as above; `unit` is inside the array.
            unsafe {
                let t = (&raw mut (*state).textures).cast::<Texture>().add(unit);
                if (*t).dirty != 0 {
                    #[allow(clippy::cast_possible_truncation, reason = "below 16")]
                    bind(b.userdata, unit as u32, t);
                    (*t).dirty = 0;
                }
            }
        }
    }
    // SAFETY: the caller's contract.
    unsafe { (*state).mark(0) };
}

/// Does what a method asked of the backend. The log lines come without one too.
///
/// # Safety
/// As [`rsx_process_method`].
unsafe fn act(state: *mut State, outcome: Outcome) {
    static CLEARS: AtomicU32 = AtomicU32::new(0);
    static DRAWS: AtomicU32 = AtomicU32::new(0);
    static INDEXED: AtomicU32 = AtomicU32::new(0);
    // SAFETY: a registered backend stays valid until it is unregistered, on the same thread.
    let backend = unsafe { BACKEND.load(Ordering::Acquire).as_ref() };
    // SAFETY: the caller's contract; plain reads, no reference kept.
    let (prim, color, zeta) = unsafe {
        (
            (*state).primitive_type,
            (*state).color_clear_value,
            (*state).zstencil_clear_value,
        )
    };
    match outcome {
        Outcome::Done | Outcome::Unknown => {}
        Outcome::Flip => STATS.flip(),
        Outcome::Begin => {
            if let Some(b) = backend {
                // SAFETY: the caller's contract.
                unsafe { begin(b, state) };
            }
        }
        Outcome::Clear { mask } => {
            if first(&CLEARS, 12) {
                eprintln!("[RSX] CLEAR_SURFACE mask=0x{mask:X} color=0x{color:08X}");
            }
            if let Some((b, f)) = backend.and_then(|b| Some((b, b.clear?))) {
                #[allow(clippy::cast_precision_loss, reason = "24 bits")]
                let depth = (zeta >> 8) as f32 / 16_777_215.0;
                // SAFETY: the backend's own function and userdata.
                unsafe { f(b.userdata, mask, color, depth, zeta.to_le_bytes()[0]) };
            }
        }
        Outcome::Draw { first: at, count } => {
            if first(&DRAWS, 32) {
                eprintln!("[RSX] DRAW_ARRAYS prim={prim} first={at} count={count}");
            }
            if let Some((b, f)) = backend.and_then(|b| Some((b, b.draw_arrays?))) {
                // SAFETY: as above.
                unsafe { f(b.userdata, prim, at, count) };
            }
        }
        Outcome::DrawIndexed { first: at, count } => {
            if first(&INDEXED, 8) {
                eprintln!("[RSX] DRAW_INDEX_ARRAY prim={prim} first={at} count={count}");
            }
            if let Some((b, f)) = backend.and_then(|b| Some((b, b.draw_indexed?))) {
                // SAFETY: as above.
                unsafe { f(b.userdata, prim, at, count) };
            }
        }
    }
}

/// `void rsx_set_backend(rsx_backend*)`: the backend that draws from `rsx_state`, or null.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_set_backend(backend: *mut Backend) {
    BACKEND.store(backend, Ordering::Release);
}

/// `rsx_backend* rsx_get_backend(void)`.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_get_backend() -> *mut Backend {
    BACKEND.load(Ordering::Acquire)
}

/// `void rsx_state_init(rsx_state*)`.
///
/// # Safety
/// `state` is an `rsx_state` nothing else uses during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_state_init(state: *mut State) {
    // SAFETY: the caller's contract; every byte pattern C could leave there is a valid `State`.
    unsafe { (*state).reset() }
}

/// `int rsx_process_method(rsx_state*, u32 method, u32 data)`: 0, or -1 for an unknown method.
///
/// # Safety
/// `state` is an `rsx_state` that only this thread writes, valid for as long as the backend draws
/// from it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_process_method(state: *mut State, method: u32, data: u32) -> c_int {
    if STATS.count(method) {
        stats_line();
    }
    if let Some(t) = trace() {
        t.method(method, data);
    }
    if CHANNEL.run(method, data, &g_rsx_last_reference) {
        return 0;
    }
    // SAFETY: the caller's contract; the borrow ends before `act`.
    let outcome = unsafe { (*state).apply(method, data) };
    if outcome == Outcome::Unknown {
        static LOGS: AtomicU32 = AtomicU32::new(0);
        if cfg!(debug_assertions) && first(&LOGS, 50) {
            eprintln!("[RSX] unknown method 0x{method:04X} = 0x{data:08X}");
        }
        return -1;
    }
    if outcome != Outcome::Done {
        // SAFETY: the caller's contract.
        unsafe { act(state, outcome) };
    }
    0
}

/// The walker's state: what a backend of `rsx_state` draws from.
#[repr(transparent)]
struct Shared(UnsafeCell<MaybeUninit<State>>);

// SAFETY: only the thread in a pass touches it, with the walker's lock held.
unsafe impl Sync for Shared {}

static STATE: Shared = Shared(UnsafeCell::new(MaybeUninit::zeroed()));
/// It has its first values. A replay puts 1 here, with the state it recorded.
static READY: AtomicU32 = AtomicU32::new(0);

/// The state and whether it is set up, for a capture.
pub fn walker_state() -> (*mut State, &'static AtomicU32) {
    (STATE.0.get().cast(), &READY)
}

/// Called with the walker's lock held, as the two below.
pub fn state_ready() {
    if READY.load(Ordering::Relaxed) == 0 {
        // SAFETY: this thread alone uses it.
        unsafe { rsx_state_init(STATE.0.get().cast()) };
        READY.store(1, Ordering::Relaxed);
    }
}

/// `method` for the walker's state.
#[inline]
pub fn process(method: u32, data: u32) {
    // SAFETY: this thread alone writes the state, which lives for good.
    unsafe { rsx_process_method(STATE.0.get().cast(), method, data) };
}

/// A run of microcode or constants for it. Whether it was one.
///
/// # Safety
/// `src` has `count` big-endian words.
#[inline]
pub unsafe fn process_vp_run(method: u32, src: *const u8, count: u32) -> bool {
    // SAFETY: as `process`, and the caller's contract.
    unsafe { rsx_process_vp_run(STATE.0.get().cast(), method, src, count) != 0 }
}

/// `int rsx_process_vp_run(rsx_state*, u32 method, const u8* src, u32 count)`: 1 when the run was
/// microcode or constants and is done, else 0 (and always while tracing).
///
/// # Safety
/// As [`rsx_process_method`]; `src` has `count` big-endian words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_process_vp_run(
    state: *mut State,
    method: u32,
    src: *const u8,
    count: u32,
) -> c_int {
    if count == 0 || trace().is_some() {
        return 0;
    }
    // SAFETY: the caller's contract.
    let done = unsafe {
        let words = std::slice::from_raw_parts(src.cast::<[u8; 4]>(), count as usize);
        (*state).vp_run(method, words)
    };
    if done {
        rsx_stats_add(count, 0, 0);
    }
    c_int::from(done)
}

/// `void rsx_stats_add(u32 methods, u32 draws, u32 clears)`: counts methods that went straight to
/// the draw engine.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_stats_add(methods: u32, draws: u32, clears: u32) {
    if STATS.add(methods, draws, clears) {
        stats_line();
    }
}

/// `void rsx_stats_count(u32 method)`: one such method.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_stats_count(method: u32) {
    if STATS.count(method) {
        stats_line();
    }
}

#[cfg(test)]
mod host {
    pub fn flips() -> u32 {
        0
    }
    pub fn uploads() -> (u64, u64) {
        (0, 0)
    }
}
