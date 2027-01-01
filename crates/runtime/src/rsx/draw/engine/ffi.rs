//! The one engine there is, by its names in C (`rsx_draw_engine.h`).
//!
//! It belongs to the walker's thread: what takes [`drawing`] is called there, or by a replay that has
//! no other. What other threads may set or ask is atomic, and says so.

use std::cell::UnsafeCell;
use std::ffi::{c_int, c_void};
use std::mem::MaybeUninit;
use std::ptr::null_mut;
use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicI32, AtomicPtr,
    Ordering::{Acquire, Relaxed, Release},
};

use super::draw::{OBSERVER, Observer};
use super::frame::{DISPLAYS, WRAP, Wrap};
use super::memory::{self, Reader, guest, scales, world};
use super::{DEFAULT_ON, Drawing, FLUSH_GUEST_REFERENCE, LAST_DRAWS, LAST_FLIP, WIND};
use crate::rsx::be_proxy::backend::Backend;
use crate::rsx::dispatch::{NUM_CONSTANTS, Rsx, Sink};
use crate::rsx::draw::diag::{self, flag};
use crate::rsx::draw::geometry::streams::Range;
use crate::rsx::draw::held::{Copy, Side, World};
use crate::rsx::draw::watched::Watched;
use crate::rsx::{capture, gcm};

/// Something only the walker's thread touches.
struct Walkers<T>(UnsafeCell<T>);

// SAFETY: the functions here that reach into one are the walker's, by their contract.
unsafe impl<T> Sync for Walkers<T> {}

/// The registers. They call the engine while they change, so they are not part of it.
static REGISTERS: Walkers<MaybeUninit<Rsx>> = Walkers(UnsafeCell::new(MaybeUninit::zeroed()));
/// The engine, while the backend runs.
static DRAWING: Walkers<Option<Drawing>> = Walkers(UnsafeCell::new(None));

/// The table the engine draws through. Set and asked for from any thread.
static BACKEND: AtomicPtr<Backend> = AtomicPtr::new(null_mut());

/// `void (*)(void)`: what the backend adds to the statistics, or null.
static REPORT: AtomicPtr<()> = AtomicPtr::new(null_mut());

/// The running engine.
///
/// # Safety
///
/// On the walker's thread, where nothing else refers to it.
unsafe fn drawing<'a>() -> Option<&'a mut Drawing> {
    // SAFETY: the caller's contract.
    unsafe { (*DRAWING.0.get()).as_mut() }
}

/// The registers: all zero, which is a value of them, until [`rsx_draw_engine_init`].
const fn registers() -> *mut Rsx {
    REGISTERS.0.get().cast()
}

pub(super) fn set(be: &'static Backend) {
    BACKEND.store(std::ptr::from_ref(be).cast_mut(), Release);
}

pub(super) fn backend_report() -> Option<unsafe extern "C" fn()> {
    let f = REPORT.load(Acquire);
    // SAFETY: null is None, and only such functions are stored there.
    unsafe { std::mem::transmute::<*mut (), Option<unsafe extern "C" fn()>>(f) }
}

unsafe extern "C" fn clear(_: *mut c_void, rsx: *const Rsx, mask: u32) {
    // SAFETY: the dispatcher calls its sinks on the walker's thread, with itself.
    if let (Some(d), rsx) = unsafe { (drawing(), &*rsx) } {
        d.clear_surface(rsx, mask);
    }
}

unsafe extern "C" fn begin(_: *mut c_void, rsx: *const Rsx, _: u32) {
    // SAFETY: as in `clear`.
    if let (Some(d), rsx) = unsafe { (drawing(), &*rsx) } {
        d.geometry.group.begin(rsx);
    }
}

unsafe extern "C" fn end(_: *mut c_void, rsx: *const Rsx) {
    // SAFETY: as in `clear`.
    if let (Some(d), rsx) = unsafe { (drawing(), &*rsx) } {
        d.draw(rsx);
    }
}

unsafe extern "C" fn draw_arrays(_: *mut c_void, _: *const Rsx, first: u32, n: u32) {
    // SAFETY: as in `clear`.
    if let Some(d) = unsafe { drawing() } {
        d.geometry.group.draw_arrays(first, n);
    }
}

unsafe extern "C" fn draw_indices(_: *mut c_void, _: *const Rsx, first: u32, n: u32) {
    // SAFETY: as in `clear`.
    if let Some(d) = unsafe { drawing() } {
        d.geometry.group.draw_indices(first, n);
    }
}

unsafe extern "C" fn inline_array(_: *mut c_void, rsx: *const Rsx, data: *const u8, bytes: u32) {
    // SAFETY: as in `clear`; the dispatcher keeps the stream until the next BEGIN.
    unsafe {
        if let Some(d) = drawing() {
            d.geometry.group.inline_array(&*rsx, data, bytes);
        }
    }
}

unsafe extern "C" fn immediate_vertex(_: *mut c_void, rsx: *const Rsx) {
    // SAFETY: as in `clear`.
    if let (Some(d), rsx) = unsafe { (drawing(), &*rsx) } {
        d.geometry.group.immediate_vertex(rsx);
    }
}

/// GET_REPORT with `word`.
///
/// # Safety
/// On the walker's thread.
pub unsafe fn report(word: u32) {
    // SAFETY: the caller's contract; the registers are there from the start.
    if let (Some(d), rsx) = unsafe { (drawing(), &*registers()) }
        && let Some(v) = &mut d.visible
    {
        v.report(rsx, word, d.be);
    }
}

unsafe extern "C" fn flip(_: *mut c_void, rsx: *const Rsx, arg: u32) {
    let id = arg & 7;
    LAST_FLIP.store(id, Relaxed);
    // SAFETY: as in `clear`.
    if let (Some(d), rsx) = unsafe { (drawing(), &*rsx) } {
        d.present(rsx, id);
    }
}

const SINK: Sink = Sink {
    user: null_mut(),
    clear: Some(clear),
    begin: Some(begin),
    end: Some(end),
    draw_arrays: Some(draw_arrays),
    draw_index_array: Some(draw_indices),
    inline_array: Some(inline_array),
    flip: Some(flip),
    immediate_vertex: Some(immediate_vertex),
};

/// `void rsx_draw_engine_set_backend(const rsx_draw_backend* backend)`: null for none.
///
/// # Safety
///
/// On the walker's thread, or before there is one. The table outlives the engine's use of it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_set_backend(backend: *const Backend) {
    BACKEND.store(backend.cast_mut(), Release);
    // A running engine goes on with the new one, which draws into what the old one made.
    // SAFETY: the caller's contract.
    if let (Some(d), Some(be)) = unsafe { (drawing(), backend.as_ref()) } {
        d.take(be);
    }
}

/// `const rsx_draw_backend* rsx_draw_engine_backend(void)`: what the engine draws through, the
/// proxy of the backend's thread when there is one.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_backend() -> *const Backend {
    BACKEND.load(Acquire)
}

/// `void rsx_draw_engine_set_backend_wrap(rsx_backend_wrap_fn fn)`: called once, at the next
/// present. From any thread.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_backend_wrap(wrap: Option<Wrap>) {
    WRAP.store(wrap.map_or(null_mut(), |f| f as *mut ()), Release);
}

/// `void rsx_draw_engine_set_report(void (*fn)(void))`: what the backend adds to the statistics
/// (`RSX_ENG_STATS`). From any thread.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_report(report: Option<unsafe extern "C" fn()>) {
    REPORT.store(report.map_or(null_mut(), |f| f as *mut ()), Release);
}

/// `void rsx_draw_engine_set_draw_observer(rsx_draw_observer_fn fn)`. From any thread.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_draw_observer(observer: Option<Observer>) {
    OBSERVER.store(observer.map_or(null_mut(), |f| f as *mut ()), Release);
}

/// `void rsx_draw_engine_set_wind(float time, float strength)`. From any thread.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_wind(time: f32, strength: f32) {
    for (to, v) in WIND.iter().zip([time, strength]) {
        to.store(v.to_bits(), Relaxed);
    }
}

/// `void rsx_draw_engine_set_default(int on)`: whether the engine draws when the environment does
/// not say.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_default(on: c_int) {
    DEFAULT_ON.store(on, Relaxed);
}

/// `int rsx_draw_engine_enabled(void)`: whether the engine draws. `PS3RECOMP_RSX_ENGINE` says so in
/// both directions, or else the default. Decided once there is a backend. From any thread.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_enabled() -> c_int {
    static DECIDED: AtomicI32 = AtomicI32::new(-1);
    if BACKEND.load(Relaxed).is_null() {
        return 0;
    }
    let decided = DECIDED.load(Relaxed);
    if decided >= 0 {
        return decided;
    }
    static SAID: OnceLock<Option<bool>> = OnceLock::new();
    let said = SAID.get_or_init(|| {
        let v = super::var("PS3RECOMP_RSX_ENGINE")?;
        (!v.is_empty()).then(|| v == "dispatch")
    });
    let on = said.map_or_else(|| DEFAULT_ON.load(Relaxed), c_int::from);
    match DECIDED.compare_exchange(-1, on, Relaxed, Relaxed) {
        Ok(_) => on,
        Err(first) => first,
    }
}

/// `int rsx_draw_engine_init(u32 width, u32 height)`: starts the backend, then the engine, for a
/// picture of that size, 1280x720 when 0. -1 without a backend, or when it does not start.
///
/// # Safety
///
/// On the walker's thread. The backend stays until [`rsx_draw_engine_shutdown`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_init(width: u32, height: u32) -> c_int {
    // SAFETY: `rsx_draw_engine_set_backend`'s contract.
    let Some(be) = (unsafe { BACKEND.load(Acquire).as_ref() }) else {
        return -1;
    };
    let or = |v: u32, other| if v == 0 { other } else { v };
    let size = [or(width, 1280), or(height, 720)];
    diag::start();
    if let Some(f) = be.init {
        // SAFETY: the backend's function with its own `user`.
        if unsafe { f(be.user, size[0], size[1]) } != 0 {
            return -1;
        }
    }
    let drawing = Drawing::new(be, size);
    // SAFETY: the caller's contract: nothing refers to either.
    unsafe {
        let rsx = registers();
        // The stream's buffer stays for this one.
        let (data, cap) = ((*rsx).inline_data, (*rsx).inline_cap);
        Rsx::init(rsx, Some(&SINK));
        ((*rsx).inline_data, (*rsx).inline_cap) = (data, cap);
        *DRAWING.0.get() = Some(drawing);
    }
    // Those the title registered before.
    gcm::ffi::cellGcm_replay_display_buffers_to_engine();
    eprintln!(
        "[rsx engine] register-file draw engine up ({}x{})",
        size[0], size[1]
    );
    0
}

/// `void rsx_draw_engine_shutdown(void)`: lets everything go, then shuts the backend down. The
/// backend stays registered, for another start.
///
/// # Safety
///
/// On the walker's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_shutdown() {
    if BACKEND.load(Relaxed).is_null() {
        return;
    }
    // SAFETY: the caller's contract.
    if let Some(d) = unsafe { (*DRAWING.0.get()).take() } {
        d.end();
    }
    memory::set_reader(None, null_mut());
    for d in &DISPLAYS {
        d.set([0; 5]);
    }
    for v in [&LAST_FLIP, &LAST_DRAWS] {
        v.store(0, Relaxed);
    }
    DEFAULT_ON.store(0, Relaxed);
}

/// `void rsx_draw_engine_set_guest_memory(rsx_vertex_guest_ptr_fn reader, void* user)`: where guest
/// memory is, for a replay. None for the game's own.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_guest_memory(reader: Option<Reader>, user: *mut c_void) {
    memory::set_reader(reader, user);
}

/// `void rsx_draw_engine_method(u32 method, u32 arg)`.
///
/// The subchannel (bits 13 to 15) is a slot a title binds, not a name of the engine: one whose SPUs
/// write its command lists binds NV4097 to another. Only the driver's methods, from 0xE000, have
/// those bits in their address.
///
/// # Safety
///
/// On the walker's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_method(method: u32, arg: u32) {
    let method = method & if method >= 0xE000 { 0xFFFC } else { 0x1FFC };
    // SAFETY: the caller's contract. The engine is not referred to while the registers call it.
    unsafe {
        if drawing().is_some() {
            (*registers()).method(method, arg);
        }
    }
}

/// `void rsx_draw_engine_methods(u32 method, const u8* be, u32 count, int incrementing)`: `count`
/// words of a packet, as the guest has them.
///
/// # Safety
///
/// On the walker's thread; `words` holds `count` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_methods(
    method: u32,
    words: *const u8,
    count: u32,
    incrementing: c_int,
) {
    // SAFETY: the caller's contract, and as in `rsx_draw_engine_method`.
    unsafe {
        if drawing().is_some() && !words.is_null() {
            let words = std::slice::from_raw_parts(words.cast(), count as usize);
            (*registers()).methods(method, words, incrementing != 0);
        }
    }
}

/// `rsx_dispatch* rsx_draw_engine_dispatch(void)`: the registers, for the walker's runs of plain
/// packets, or null while the engine is not up.
///
/// # Safety
///
/// On the walker's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_dispatch() -> *mut Rsx {
    // SAFETY: the caller's contract.
    if unsafe { drawing() }.is_some() {
        registers()
    } else {
        null_mut()
    }
}

/// `void rsx_draw_engine_set_display_buffer(u32 id, u32 location, u32 offset, u32 pitch, u32 width,
/// u32 height)`. From any thread.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_set_display_buffer(
    id: u32,
    location: u32,
    offset: u32,
    pitch: u32,
    width: u32,
    height: u32,
) {
    if let Some(d) = DISPLAYS.get(id as usize) {
        d.set([location, offset, pitch, width, height]);
    }
}

/// `void rsx_draw_engine_flush(void)`: the guest refers to what was drawn, so it has to be.
///
/// # Safety
///
/// On the walker's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_flush() {
    // SAFETY: the caller's contract.
    if let Some(d) = unsafe { drawing() } {
        d.finish(FLUSH_GUEST_REFERENCE);
    }
}

/// Presents display buffer `id`.
///
/// # Safety
///
/// On the walker's thread.
unsafe fn present(id: u32) {
    LAST_FLIP.store(id, Relaxed);
    // SAFETY: the caller's contract.
    unsafe {
        if let Some(d) = drawing() {
            d.present(&*registers(), id);
        }
    }
}

/// `void rsx_draw_engine_present(void)`: a host that drives the flips itself shows the buffer that
/// the walker's last flip named. That may show one twice, which harms nothing.
///
/// # Safety
///
/// On the walker's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_present() {
    let current = gcm::ffi::cellGcmGetCurrentDisplayBufferId();
    let id = if current < 8 {
        current
    } else {
        LAST_FLIP.load(Relaxed)
    };
    // SAFETY: the caller's contract.
    unsafe { present(id) };
    capture::rsx_capture_present();
}

/// `void rsx_draw_engine_present_buffer(u32 id)`.
///
/// # Safety
///
/// On the walker's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_present_buffer(id: u32) {
    // SAFETY: the caller's contract.
    unsafe { present(id & 7) };
}

/// `void rsx_draw_engine_note_flip(u32 id)`: what the next [`rsx_draw_engine_present`] shows. From
/// any thread.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_note_flip(id: u32) {
    LAST_FLIP.store(id & 7, Relaxed);
}

/// `u32 rsx_draw_engine_guest_draws(void)`: the last frame's draws through the guest's own programs.
/// From any thread.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_draw_engine_guest_draws() -> u32 {
    LAST_DRAWS.load(Relaxed)
}

/// `void rsx_draw_engine_frame_mark(unsigned long long us)`: a flip of the guest's, so long after
/// the one before.
///
/// # Safety
///
/// On the walker's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_frame_mark(us: u64) {
    if diag::on(flag::HITCH) {
        // SAFETY: the caller's contract.
        diag::frame(unsafe { drawing() }.map_or(0, |d| d.frames), us);
    }
}

/// Runs `f` on the held images, if the backend can.
///
/// # Safety
///
/// On the walker's thread.
unsafe fn held<T: Default>(
    able: impl FnOnce(&Backend) -> bool,
    f: impl FnOnce(&mut crate::rsx::draw::held::Held, &mut World<'_, Watched<'_>>) -> T,
) -> T {
    // SAFETY: the caller's contract.
    let Some(d) = (unsafe { drawing() }).filter(|d| able(d.be)) else {
        return T::default();
    };
    let guest = guest();
    let mut mem = Watched(&guest);
    f(&mut d.held, &mut world(d.be, &mut mem, d.frames))
}

/// `void rsx_draw_engine_guest_read(u32 location, u32 offset, u32 pitch, u32 w, u32 h)`: the guest
/// is about to read `h` rows of `w` words there: what was drawn goes into its memory.
///
/// # Safety
///
/// On the walker's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_guest_read(
    location: u32,
    offset: u32,
    pitch: u32,
    w: u32,
    h: u32,
) {
    // SAFETY: the caller's contract.
    unsafe {
        held(
            |be| be.readback.is_some(),
            |held, world| held.guest_read(world, [location, offset], pitch, [w, h]),
        );
    }
}

/// `void rsx_draw_engine_guest_wrote(u32 location, u32 offset, u32 pitch, u32 w, u32 h)`: the guest
/// has written them.
///
/// # Safety
///
/// On the walker's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_guest_wrote(
    location: u32,
    offset: u32,
    pitch: u32,
    w: u32,
    h: u32,
) {
    // SAFETY: the caller's contract.
    unsafe {
        held(
            |be| be.color_target_write.is_some(),
            |held, world| held.guest_wrote(world, [location, offset], pitch, [w, h]),
        );
    }
}

/// The 2D or the copy engine wrote these bytes of guest memory.
///
/// # Safety
///
/// On the walker's thread.
pub unsafe fn copied(r: Range) {
    // SAFETY: the caller's contract.
    if let Some(d) = unsafe { drawing() }
        && d.textures.copied(r)
    {
        d.held.rebind();
    }
}

/// `int rsx_draw_engine_sync_range(u32 location, u32 offset, u32 bytes)`: for a copy out of guest
/// memory, puts every target there that it has not seen into it. How many.
///
/// # Safety
///
/// On the walker's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_sync_range(
    location: u32,
    offset: u32,
    bytes: u32,
) -> c_int {
    // SAFETY: the caller's contract.
    let synced = unsafe {
        held(
            |be| bytes != 0 && be.readback.is_some(),
            |held, world| held.sync_range(world, [location, offset], bytes),
        )
    };
    synced.cast_signed()
}

/// `int rsx_draw_engine_blit_pitched(...)`: a copy between two images the GPU holds. 0 when it is
/// for guest memory instead.
///
/// # Safety
///
/// On the walker's thread.
#[allow(clippy::too_many_arguments, reason = "C's")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_blit_pitched(
    src_location: u32,
    src_offset: u32,
    src_pitch: u32,
    sx: u32,
    sy: u32,
    sw: u32,
    sh: u32,
    dst_location: u32,
    dst_offset: u32,
    dst_pitch: u32,
    dx: u32,
    dy: u32,
    dw: u32,
    dh: u32,
) -> c_int {
    let copy = Copy {
        from: Side {
            location: src_location,
            offset: src_offset,
            pitch: src_pitch,
            x: sx,
            y: sy,
            w: sw,
            h: sh,
        },
        to: Side {
            location: dst_location,
            offset: dst_offset,
            pitch: dst_pitch,
            x: dx,
            y: dy,
            w: dw,
            h: dh,
        },
    };
    // SAFETY: the caller's contract.
    unsafe { held(|_| true, |held, world| held.blit(world, copy)) }.into()
}

/// `u32 rsx_draw_engine_readback_center(void)`: the middle pixel of the target last shown, ARGB as
/// the guest has its colours; 0 when it has none or is not of bytes.
///
/// # Safety
///
/// On the walker's thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_readback_center() -> u32 {
    /// `RSX_BE_FMT_R8G8B8A8`.
    const RGBA8: c_int = 3;
    // SAFETY: the caller's contract.
    let Some(d) = (unsafe { drawing() }) else {
        return 0;
    };
    let (Some(read), Some(slot)) = (d.be.readback, d.held.shown()) else {
        return 0;
    };
    let c = &d.held.colour()[slot];
    if c.format != RGBA8 || c.w == 0 || c.h == 0 {
        return 0;
    }
    let mut px = [0u8; 4];
    // SAFETY: the live backend's function with its own `user` and a handle it gave; one pixel.
    unsafe {
        read(
            d.be.user,
            c.handle,
            c.w / 2,
            c.h / 2,
            1,
            1,
            px.as_mut_ptr().cast(),
            4,
        );
    }
    let [r, g, b, a] = px;
    u32::from_be_bytes([a, r, g, b])
}

/// `float rsx_depth_target_scale(u32 w, u32 h)`: the scale a depth buffer of the guest's `w` x `h`
/// is drawn at, which the backend makes its images by. From any thread.
#[unsafe(no_mangle)]
pub extern "C" fn rsx_depth_target_scale(w: u32, h: u32) -> f32 {
    scales().depth(w, h)
}

/// `const void* rsx_draw_engine_capture_dispatch(uint32_t* bytes)`: the registers as they are, for a
/// capture.
///
/// # Safety
///
/// `bytes` is null or writable. The registers are the walker's.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_capture_dispatch(bytes: *mut u32) -> *const c_void {
    // SAFETY: the caller's contract.
    if let Some(bytes) = unsafe { bytes.as_mut() } {
        *bytes = size_of::<Rsx>() as u32;
    }
    registers().cast_const().cast()
}

/// `void rsx_draw_engine_capture_reset(const void* dispatch, uint32_t bytes)`: as after a start, with
/// the registers a capture has, or its own without any.
///
/// # Safety
///
/// On the walker's thread; `dispatch` is null or holds `bytes`, which
/// [`rsx_draw_engine_capture_dispatch`] gave.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_draw_engine_capture_reset(dispatch: *const c_void, bytes: u32) {
    // SAFETY: the caller's contract.
    unsafe {
        let Some(d) = drawing() else { return };
        d.restart();
        let rsx = registers();
        if !dispatch.is_null() && bytes as usize == size_of::<Rsx>() {
            // Another process's: its pointers mean nothing here.
            let (sink, data, cap) = ((*rsx).sink, (*rsx).inline_data, (*rsx).inline_cap);
            rsx.cast::<u8>()
                .copy_from_nonoverlapping(dispatch.cast(), size_of::<Rsx>());
            ((*rsx).sink, (*rsx).inline_data, (*rsx).inline_cap) = (sink, data, cap);
            (*rsx).inline_len = 0;
        }
        (*rsx).const_dirty_lo.set(0);
        (*rsx).const_dirty_hi.set(NUM_CONSTANTS as u32);
    }
}

/// `rsx_draw_info`.
#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<super::draw::Info>() == 64);
