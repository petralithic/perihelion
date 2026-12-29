//! `cellGcmInit`, `cellGcmTerminate`, and flips through every part they touch.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::flips::Via;
use super::iomap::Error;
use super::ring::World;
use super::{
    DISPLAYS, FLIPS, Game, HANDLERS, MAP, PUMP, REGIONS, REPORTS, RING, SPU_BLOCKS, USER, ffi,
    publish,
};
use crate::hle::{CELL_OK, guest};
use crate::lv2::cell::env_on;
use crate::rsx::walker::drain::REGS;
use crate::{clock, ftrace};

/// `CELL_GCM_MAX_LABEL_COUNT`.
const LABELS: u32 = 256;

/// `cellGcmInit`. Refuses a second call, and the first one's state stays.
pub fn init(cmd_size: u32, io_size: u32, io_address: u32) -> i32 {
    println!(
        "[cellGcmSys] Init(cmdSize=0x{cmd_size:X}, ioSize=0x{io_size:X}, ioAddr=0x{io_address:08X})"
    );
    if !MAP.init(io_address, io_size) {
        println!("[cellGcmSys] WARNING: already initialized");
        return Error::Failure.code();
    }
    reset(clock::guest_ns());
    SPU_BLOCKS.reset();
    #[cfg(not(test))]
    ffi::watch_spu_puts();
    for n in [0, 4, 8] {
        guest::w32(Game.control() + n, 0);
    }
    CELL_OK
}

pub fn terminate() {
    println!("[cellGcmSys] Terminate");
    MAP.terminate();
    HANDLERS.reset();
    reset(0);
}

/// What both ends of a run leave behind: no tiles, display buffers or reports, and nothing on its
/// way to a callback.
fn reset(now: u64) {
    REGIONS.reset(publish);
    DISPLAYS.reset();
    REPORTS.reset();
    USER.take();
    PUMP.reset();
    FLIPS.reset(RING.markers.executed(), now);
}

/// The walker has come to a flip of the command stream.
pub fn flip_reached(id: u32) {
    ffi::show_display(id);
    FLIPS.show(true);
}

/// A flip that is not in the command stream: from a title that makes its own, or a word the walker
/// has met. The RSX is taken to have done it.
pub fn flip_now(id: u32) -> i32 {
    if DISPLAYS.get(id).is_none() {
        return Error::InvalidValue.code();
    }
    ffi::show_display(id);
    FLIPS.show(true);
    requested(id, Via::Direct)
}

/// `_cellGcmSetFlipCommand`: the RSX flips after all the title has put into `context` so far, once
/// a label holds a value, if one is given. Past the stream when it cannot go there.
pub fn flip_in(context: u32, id: u32, after: Option<(u32, u32)>) -> i32 {
    let there = DISPLAYS.get(id).is_some();
    let queued = there
        && match after {
            None => RING.queue_flip(&Game, &REGS, context, id),
            Some((label, value)) if label < LABELS => {
                RING.queue_flip_after(&Game, &REGS, context, id, (label * 16, value))
            }
            Some(_) => false,
        };
    match after {
        _ if queued => requested(id, Via::Stream),
        None => flip_now(id),
        Some((label, value)) => flip_after(id, label, value),
    }
}

/// A flip past the stream does not wait: the label gets the value it was to wait for.
pub fn flip_after(id: u32, label: u32, value: u32) -> i32 {
    if label >= LABELS {
        return Error::InvalidValue.code();
    }
    guest::w32(super::window() + label * 16, value);
    flip_now(id)
}

/// The title's half of a flip.
fn requested(id: u32, via: Via) -> i32 {
    count();
    FLIPS.request(via, clock::guest_ns());
    if ftrace::on() {
        let t = ftrace::now();
        let in_stream = u32::from(via == Via::Stream);
        ftrace::span(ftrace::FLIP_REQ, 0, id, in_stream, t, t);
    }
    call_at_request();
    CELL_OK
}

/// The flip handler, at the request too and not only once the flip is done as on the PS3: some
/// titles need the early call. `GCM_FLIPCB_ONTICK` leaves it out, for one whose handler is not
/// ready at its first flip (Tokyo Jungle's faults).
fn call_at_request() {
    static LATE_ONLY: OnceLock<bool> = OnceLock::new();
    if env_on(&LATE_ONLY, "GCM_FLIPCB_ONTICK") {
        return;
    }
    let opd = HANDLERS.flip.get(super::handlers::restores());
    if opd != 0 {
        guest::call(opd, &[0]);
    }
}

/// `cellGcmSetPrepareFlip`: shown, and done at once. The buffer's id: MLB The Show 16 keeps it for
/// `cellGcmSetFlipImmediate`.
pub fn prepare_flip(id: u32) -> i32 {
    if DISPLAYS.get(id).is_none() {
        return Error::InvalidValue.code();
    }
    println!("[cellGcmSys] SetPrepareFlip(bufferId={id})");
    ffi::show_display(id);
    FLIPS.set_done();
    FLIPS.show(false);
    FLIPS.last_time.store(clock::guest_ns(), Relaxed);
    call_at_request();
    id.cast_signed()
}

/// `GCM_FLIPCOUNT`: when each flip was asked for. Whether a title still flips, and how fast.
fn count() {
    static ON: OnceLock<bool> = OnceLock::new();
    static N: AtomicU64 = AtomicU64::new(0);
    static START: OnceLock<u64> = OnceLock::new();
    if env_on(&ON, "GCM_FLIPCOUNT") {
        let now = clock::ms();
        let ms = now.saturating_sub(*START.get_or_init(|| now));
        let n = N.fetch_add(1, Relaxed) + 1;
        if n <= 400 || n.is_multiple_of(10) {
            eprintln!("[flip] {n} at {ms} ms");
        }
    }
}
