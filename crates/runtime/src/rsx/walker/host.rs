//! The game's [`Host`]: guest memory, the draw engine and cellGcmSys, for the walker's loop. And
//! `cellGcm_rsx_process_fifo`, which runs a pass.

use std::cell::Cell;
use std::ffi::c_int;
use std::sync::atomic::{Ordering::Release, fence};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use super::super::dispatch::Rsx;
use super::super::fifo::{self, Run, Trace};
use super::super::fifo_edge;
use super::super::gcm::{self, Game, REFS, RING, World, ring, trail::Trail};
use super::super::writewatch::{rsx_ww_poll, rsx_ww_poll_heap};
use super::drain::{Env, Host, Local, REGS, Settings, drain};
use super::notes::{Hold, Pace};
use super::{nv4097_release_publishes_get, report_clock};
use crate::hle::guest;
use crate::lv2::cell::env_on;
use crate::rsx::commands::{ffi as commands, has_effect, nv};
use crate::rsx::draw::engine::ffi::{
    self as engine, rsx_draw_engine_dispatch, rsx_draw_engine_enabled, rsx_draw_engine_frame_mark,
    rsx_draw_engine_method, rsx_draw_engine_methods,
};
use crate::rsx::draw::geometry::ahead;
use crate::spurs::task_signal;
use crate::{clock, ftrace, timeline};

unsafe extern "C" {
    // Guest memory, `ppu/memory.rs`.
    safe fn vm_plain_span(ea: u32, n: u32, write: c_int) -> *const u8;
}

/// Bytes behind `put` past which a pass goes on after a flip. Far more than a frame's commands, so
/// a title that keeps up is presented flip by flip.
const CATCH_UP: u32 = 0x1_0000;

struct Walker {
    local: Local,
    kept: Kept,
}

/// What this keeps between passes, besides [`REGS`].
struct Kept {
    trail: Trail,
    hold: Hold,
    pace: Pace,
    /// The title has written past the end of its command buffer.
    overran: bool,
    flips: u64,
}

/// Held for a whole pass.
static WALKER: Mutex<Walker> = Mutex::new(Walker {
    local: Local::new(),
    kept: Kept {
        trail: Trail::new(),
        hold: Hold::new(),
        pace: Pace::new(),
        overran: false,
        flips: 0,
    },
});

thread_local! {
    /// This thread is in a pass: a flip in the FIFO may call the title's handler from there.
    static IN_PASS: Cell<bool> = const { Cell::new(false) };
}

fn lock() -> MutexGuard<'static, Walker> {
    WALKER.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The driver sets the FIFO's registers (`sys_rsx_context_attribute(1)`), and the walker with
/// them: from an old offset it would walk through whatever the driver has written there since.
/// Between passes, or the end of a pass would put `get` back.
pub fn set_fifo(put: u32, get: u32) {
    let set = |trail: Option<&mut Trail>| {
        let control = Game.control();
        guest::w32(control, put);
        guest::w32(control + 4, get);
        REGS.get_published.set(get);
        if let Some(t) = trail {
            t.push(b'S', REGS.getoff.get(), get, put);
        }
        REGS.getoff.set(get);
        REGS.calloff.set(0);
    };
    if IN_PASS.get() {
        set(None);
    } else {
        set(Some(&mut lock().kept.trail));
    }
}

/// Which of the parts that render there are, read once: they are up before a title's first pass.
struct Parts {
    engine: bool,
    trace: bool,
    run_ok: bool,
    fast_ok: bool,
    get_eq_put: bool,
}

fn parts() -> &'static Parts {
    static PARTS: OnceLock<Parts> = OnceLock::new();
    PARTS.get_or_init(|| {
        let set = |k| std::env::var_os(k).is_some();
        let (engine, trace) = (rsx_draw_engine_enabled() != 0, set("RSX_TRACE"));
        // The draw engine alone renders.
        let fast_ok = engine && !trace && commands::rsx_get_backend().is_null();
        Parts {
            engine,
            trace,
            run_ok: fast_ok && !set("GCM_REPORT_SPU_HOLD_MS"),
            fast_ok,
            get_eq_put: number("GCM_GET_EQ_PUT").is_some_and(|n| n != 0),
        }
    })
}

fn number(name: &str) -> Option<i64> {
    std::env::var(name).ok()?.trim().parse().ok()
}

/// One pass over the FIFO. The walker's thread calls it.
struct Pass<'a> {
    w: &'a mut Kept,
    get_eq_put: bool,
}

impl Pass<'_> {
    /// The RSX puts its 3D registers back to their first values at a flip. One title sets the
    /// depth to clear to once, to 0, for a single clear, and counts on the flip for the far plane
    /// after that. The one register a title has been seen to need is done.
    fn flip_resets(&self) {
        const ZSTENCIL_CLEAR: (u32, u32) = (0x1D8C, 0xFFFF_FF00);
        let (m, v) = ZSTENCIL_CLEAR;
        commands::process(m, v);
        if rsx_draw_engine_enabled() != 0 {
            // SAFETY: this is the walker's thread.
            unsafe { rsx_draw_engine_method(m, v) };
        }
    }
}

impl Host for Pass<'_> {
    /// A libgcm of the title's own (firmware modules: `ps1_netemu`) makes no context here. Its
    /// driver sets `put` and the IO table, which is all a pass needs.
    fn begin(&mut self) -> Option<Env> {
        if !RING.is_up() {
            return None;
        }
        commands::state_ready();
        let p = parts();
        Some(Env {
            ea_table: gcm::ea_table(),
            control: Game.control(),
            labels: gcm::window(),
            legacy_live: !p.engine || p.trace || !commands::rsx_get_backend().is_null(),
            engine: p.engine,
            run_ok: p.run_ok,
            fast_ok: p.fast_ok,
            get_eq_put: p.get_eq_put,
        })
    }
    fn read32(&mut self, ea: u32) -> u32 {
        guest::r32(ea)
    }
    /// `get` or a label: what the draws before it name is the title's again.
    fn write32(&mut self, ea: u32, v: u32) {
        ahead::settle();
        guest::w32(ea, v);
    }
    fn plain_span(&mut self, ea: u32, n: u32) -> *const u8 {
        vm_plain_span(ea, n, 0)
    }
    fn ms_now(&mut self) -> u64 {
        clock::ms()
    }
    fn ww_poll(&mut self) {
        rsx_ww_poll();
    }
    fn ww_poll_heap(&mut self) {
        rsx_ww_poll_heap();
    }
    fn cf_push(&mut self, kind: u8, from: u32, to: u32, put: u32) {
        self.w.trail.push(kind, from, to, put);
    }
    fn jump_taken(&mut self, tgt: u32) {
        fifo_edge::jumps().push(tgt);
    }
    fn plain_run(&mut self, span: &[u8], io: u32, max_headers: u32, trace: &Trace) -> Option<Run> {
        // SAFETY: no arguments; null when there is no engine.
        let rsx = unsafe { rsx_draw_engine_dispatch() };
        if rsx.is_null() {
            return None;
        }
        // SAFETY: `rsx` is the draw engine's live dispatcher, which only this thread touches
        // while the walker drains; `trace` points into `REGS`.
        let run = unsafe { fifo::plain_run(span, io, max_headers, &mut *rsx.cast::<Rsx>(), trace) };
        (run.bytes != 0).then_some(run)
    }
    fn stats_add(&mut self, methods: u32, draws: u32, clears: u32) {
        commands::rsx_stats_add(methods, draws, clears);
    }
    /// With a backlog the pass goes on past the flip: stopping at each would let the title's ring
    /// fill (Virtua Fighter 5's "Command Buffer Overflow", God of War HD at 1 KB a tick).
    fn flip(&mut self, w: u32, put: u32) -> bool {
        ahead::settle();
        self.flip_resets();
        let get = REGS.getoff.get();
        self.w.flips += 1;
        let n = self.w.flips;
        if flip_count() && (n <= 8 || n.is_multiple_of(200)) {
            eprintln!("[flipword] {n} FIFO flip words decoded");
        }
        if ftrace::on() {
            let t = ftrace::now();
            ftrace::span(ftrace::FLIP_FIFO, 0, w & 7, 0, t, t);
        }
        timeline::event(b'f', w, put.wrapping_sub(get));
        if let Some((since, line)) = self.w.pace.flip(timeline::now_us()) {
            if rsx_draw_engine_enabled() != 0 {
                // SAFETY: this is the walker's thread.
                unsafe { rsx_draw_engine_frame_mark(since) };
            }
            static ON: OnceLock<bool> = OnceLock::new();
            if let Some(line) = line.filter(|_| env_on(&ON, "RSX_FLIP_HIST")) {
                eprintln!("{line}");
            }
        }
        if ring::is_flip_marker(w) {
            // The title's half was done when it queued it.
            gcm::flip_reached(w & 7);
            RING.markers.reach();
        } else {
            gcm::flip_now(w & 0xFF);
        }
        RING.backlog(&Game, put, get) < CATCH_UP
    }
    fn flips_written_off(&mut self) {
        RING.markers.write_off();
    }
    fn bad_branch(&mut self, kind: &str, tgt: u32, w: u32) {
        self.w.trail.bad_branch(kind, tgt, w);
    }
    fn dump_around(&mut self, off: u32) {
        self.w.trail.dump(&Game, &REGS, off);
    }
    fn resync(&mut self, why: &str, put: u32) {
        ahead::settle();
        gcm::resync(why, put);
    }
    /// `GCM_PARK_GRACE_MS`. God of War HD has taken more than the 50 between moving `put` and
    /// writing over the park, and following `put` lost it a reference.
    fn park_grace_ms(&mut self) -> u64 {
        static MS: OnceLock<u64> = OnceLock::new();
        *MS.get_or_init(|| number("GCM_PARK_GRACE_MS").map_or(50, i64::cast_unsigned))
    }
    fn report_hold(&mut self) -> bool {
        static MS: OnceLock<u64> = OnceLock::new();
        let ms = *MS.get_or_init(|| {
            number("GCM_REPORT_SPU_HOLD_MS").map_or(0, |n| u64::try_from(n).unwrap_or(0))
        });
        ms != 0 && {
            let busy = task_signal::busy();
            self.w.hold.on(ms, REGS.getoff.get(), clock::ms(), busy)
        }
    }
    fn ft_now(&mut self) -> u64 {
        if ftrace::on() { ftrace::now() } else { 0 }
    }
    fn ft_sema(&mut self, off: u32, v: u32, t0: u64, t1: u64) {
        ftrace::span(ftrace::SEMA, 0, off, v, t0, t1);
    }
    fn method_3d(&mut self, m: u32, v: u32, legacy_live: bool, end: u32) {
        // The title sees each of these: a reference, a label, a notifier.
        if matches!(m, nv::SET_REFERENCE | nv::NOTIFY) || nv4097_release_publishes_get(m) {
            ahead::settle();
        }
        // Its label lands in `process`; who sees it must see `get` past the command too.
        if nv4097_release_publishes_get(m) && !self.get_eq_put {
            guest::w32(Game.control() + 4, end);
            fence(Release);
        }
        // Nothing reads the state with the draw engine up and no other backend.
        if legacy_live || has_effect(m) {
            commands::process(m, v);
        } else {
            commands::rsx_stats_count(m);
        }
        match m {
            nv::SET_REFERENCE => reference(v, REGS.getoff.get()),
            0x01A8 => gcm::report_method(m, v),
            0x1800 => {
                gcm::report_method(m, v);
                // SAFETY: this is the walker's thread.
                unsafe { engine::report(v) };
            }
            _ => {}
        }
    }
    fn vp_run(&mut self, method: u32, ea: u32, count: u32) -> bool {
        // SAFETY: the loop's packet is `count` words within one mapped IO page.
        unsafe { commands::process_vp_run(method, crate::vm::base().add(ea as usize), count) }
    }
    fn engine_methods(&mut self, method: u32, be: &[u8], count: u32, incrementing: bool) {
        // SAFETY: `be` holds the `count` words.
        unsafe { rsx_draw_engine_methods(method, be.as_ptr(), count, c_int::from(incrementing)) }
    }
    fn engine_method(&mut self, m: u32, v: u32) {
        // SAFETY: this is the walker's thread.
        unsafe { rsx_draw_engine_method(m, v) };
    }
    fn method_2d(&mut self, subch: u32, m: u32, v: u32) {
        gcm::method_2d(subch, m, v);
    }
    fn subch1_object(&mut self, handle: u32) {
        gcm::bind_subch1(handle);
    }
    fn nv0039(&mut self, m: u32, v: u32) -> bool {
        gcm::copy_method(m, v)
    }
    fn user_command(&mut self, v: u32) {
        ahead::settle();
        gcm::user_command(v);
    }
    fn queue_user_command(&mut self, v: u32) {
        ahead::settle();
        gcm::queue_user_command(v);
    }
    fn set_flip_command(&mut self, buffer: u32) {
        ahead::settle();
        gcm::flip_now(buffer);
    }
    fn recycle(&mut self, put: u32, stopped_at_flip: bool) -> u32 {
        ahead::settle();
        RING.recycle_for(&Game, &REGS, &mut self.w.overran, put, stopped_at_flip)
    }
    fn publish_ref(&mut self) {
        REFS.publish(clock::host_ns, |v| guest::w32(Game.control() + 8, v));
    }
}

/// `GCM_FLIPCOUNT`: counts of the flip words in the FIFO.
fn flip_count() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_on(&ON, "GCM_FLIPCOUNT")
}

/// Queues the reference the walker read before `get`. `GCM_REFLOG` logs each.
pub fn reference(value: u32, get: u32) {
    static LOG: OnceLock<bool> = OnceLock::new();
    if env_on(&LOG, "GCM_REFLOG") {
        eprintln!("[refq] drained fence 0x{value:X} at getoff={get:08X}");
    }
    REFS.push(value);
}

/// The walker's thread is in the samples of `PS3_TPROF`, kind `W`.
struct Sampled;

impl Sampled {
    fn new() -> Self {
        #[allow(clippy::cast_possible_wrap, reason = "ASCII")]
        crate::tprof::ps3_tprof_thread(b'W' as std::ffi::c_char, 0);
        Self
    }
}

impl Drop for Sampled {
    fn drop(&mut self) {
        crate::tprof::ps3_tprof_thread_exit();
    }
}

/// `void cellGcm_rsx_process_fifo(void)`: reads what the title has written, up to `put` or to
/// where the RSX would wait. Always from the thread that renders: from a guest thread that polls
/// it brought the process down.
#[unsafe(no_mangle)]
pub extern "C" fn cellGcm_rsx_process_fifo() {
    thread_local! {
        static SAMPLED: Sampled = Sampled::new();
    }
    SAMPLED.with(|_| {});
    let t0 = if ftrace::on() { ftrace::now() } else { 0 };
    {
        let mut w = lock();
        IN_PASS.set(true);
        gcm::capture_drain();
        let _timed = report_clock::in_drain();
        let Walker { local, kept } = &mut *w;
        let get_eq_put = parts().get_eq_put;
        let mut pass = Pass {
            w: kept,
            get_eq_put,
        };
        drain(&REGS, local, &Settings::get(), &mut pass);
        // Nothing is left to do meanwhile, and a replay changes guest memory between passes.
        ahead::settle();
        IN_PASS.set(false);
    }
    if t0 != 0 {
        let waits = u32::from(REGS.ft_sema_t0.get() != 0);
        ftrace::span(ftrace::DRAIN, 0, waits, 0, t0, ftrace::now());
    }
}
