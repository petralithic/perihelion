//! The FIFO walker's drain pass.
//!
//! A pass chases the guest's `put` from the walker's `get` (IO offsets), decoding each command
//! word ([`super::decode`]) and following JUMP, CALL and RETURN, with a budget of a million
//! words. It ends caught up, parked on a self-JUMP, on a semaphore ACQUIRE the label does not
//! answer yet, on a held report, at a flip while `get` keeps up, or out of budget; then the
//! watchdogs (circling, a stuck `get`, a semaphore unanswered for 5 s) run and `get` is
//! published.
//!
//! [`Regs`] is what other threads read of the walker, [`Local`] what only it knows. What the loop
//! does to the rest (the legacy state, the draw engine, flips, the 2D engines, references, the
//! title's ring) goes through [`Host`], a trait the loop is generic over: the game's is
//! [`super::host`], and the tests use a recording one. No call is dynamic.
//!
//! Hot path: a run of plain packets goes to [`super::super::fifo::plain_run`]; other words are
//! read from a span of the current 1 MB IO page ([`Window`]), and methods are routed by a
//! `match` on the decoded word. Nothing allocates or locks per word.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering, fence};

use super::super::fifo::{Run, TRACE_N, Trace};
use super::super::fifo_edge::{Side, leads_to};
use super::{Word, decode};

/// "Nothing here" for offsets and words.
pub const NONE: u32 = u32::MAX;
/// Words a pass may decode.
pub const BUDGET: i32 = 0x10_0000;
/// The IO page size: one mapping, so one contiguous guest range.
const PAGE_MASK: u32 = 0xF_FFFF;
/// The lv1 flip word's top half.
const FLIP_WORD: u32 = 0xFEAD_0000;

/// A register of the walker. It writes them, holding its lock; the title's threads read some to
/// see where it is, so each is an atomic word. Nothing is ordered by them but by
/// [`Regs::back_jumps`].
#[derive(Default)]
#[repr(transparent)]
pub struct Reg<A>(pub A);

impl Reg<AtomicU32> {
    #[inline]
    pub fn get(&self) -> u32 {
        self.0.load(Ordering::Relaxed)
    }
    #[inline]
    pub fn set(&self, v: u32) {
        self.0.store(v, Ordering::Relaxed);
    }
}

impl Reg<AtomicU64> {
    #[inline]
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
    #[inline]
    pub fn set(&self, v: u64) {
        self.0.store(v, Ordering::Relaxed);
    }
}

/// The walker's registers. A capture records them by their old C names.
#[repr(C)]
pub struct Regs {
    /// `s_fifo_getoff`: the walker's `get`, an IO offset.
    pub getoff: Reg<AtomicU32>,
    /// `s_fifo_calloff`: the one-deep CALL return slot, 0 = none.
    pub calloff: Reg<AtomicU32>,
    /// `s_get_published`: the value the walker last wrote to the guest's `get` (the FIFO-reset
    /// syscall writes it too, from a guest thread, as before).
    pub get_published: Reg<AtomicU32>,
    /// `s_last_ring_off`: the last offset below `put` the walker consumed.
    pub last_ring_off: Reg<AtomicU32>,
    /// `s_sema_offset`: the NV406E semaphore offset in the label window.
    pub sema_offset: Reg<AtomicU32>,
    /// `s_fifo_sema_wait`: the walker is held on an ACQUIRE.
    pub sema_wait: Reg<AtomicU32>,
    /// `s_sema_blocked_pass`, `s_park_pass`, `s_report_hold_pass`: why this pass stopped.
    pub sema_blocked_pass: Reg<AtomicU32>,
    pub park_pass: Reg<AtomicU32>,
    pub report_hold_pass: Reg<AtomicU32>,
    /// `park_off`, `park_put`: the self-JUMP park waited on and the put seen there.
    pub park_off: Reg<AtomicU32>,
    pub park_put: Reg<AtomicU32>,
    /// `s_fifo_back_jumps`: backward JUMPs taken. The title's ring-recycle callback polls it
    /// from a guest thread.
    pub back_jumps: AtomicU32,
    /// `park_since`: when the park began, ms, 0 = none. The offset cannot say so: a ring starts
    /// at 0.
    pub park_since: Reg<AtomicU64>,
    /// `s_ft_sema_t0`: `PS3_FTRACE` time the walker began waiting on the current ACQUIRE.
    pub ft_sema_t0: Reg<AtomicU64>,
    /// `s_tr_off`, `s_tr_w`, `s_tr_i`: the last headers consumed, for the bad-word dump.
    pub tr_off: [Reg<AtomicU32>; TRACE_N as usize],
    pub tr_w: [Reg<AtomicU32>; TRACE_N as usize],
    pub tr_i: Reg<AtomicU32>,
}

impl Regs {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            getoff: Reg(AtomicU32::new(0)),
            calloff: Reg(AtomicU32::new(0)),
            get_published: Reg(AtomicU32::new(0)),
            last_ring_off: Reg(AtomicU32::new(0)),
            sema_offset: Reg(AtomicU32::new(0)),
            sema_wait: Reg(AtomicU32::new(0)),
            sema_blocked_pass: Reg(AtomicU32::new(0)),
            park_pass: Reg(AtomicU32::new(0)),
            report_hold_pass: Reg(AtomicU32::new(0)),
            park_off: Reg(AtomicU32::new(0)),
            park_put: Reg(AtomicU32::new(0)),
            back_jumps: AtomicU32::new(0),
            park_since: Reg(AtomicU64::new(0)),
            ft_sema_t0: Reg(AtomicU64::new(0)),
            tr_off: [const { Reg(AtomicU32::new(0)) }; TRACE_N as usize],
            tr_w: [const { Reg(AtomicU32::new(0)) }; TRACE_N as usize],
            tr_i: Reg(AtomicU32::new(0)),
        }
    }

    fn trace(&self) -> Trace {
        Trace {
            off: self.tr_off[0].0.as_ptr(),
            word: self.tr_w[0].0.as_ptr(),
            i: self.tr_i.0.as_ptr(),
        }
    }

    fn trace_push(&self, off: u32, w: u32) {
        let i = self.tr_i.get();
        let k = (i % TRACE_N) as usize;
        self.tr_off[k].set(off);
        self.tr_w[k].set(w);
        self.tr_i.set(i.wrapping_add(1));
    }

    fn advance(&self, bytes: u32) {
        self.getoff.set(self.getoff.get().wrapping_add(bytes));
    }
}

impl Default for Regs {
    fn default() -> Self {
        Self::new()
    }
}

/// The game's.
pub static REGS: Regs = Regs::new();

const _: () = assert!(std::mem::size_of::<Regs>() == 584);

/// What only the walker reads between passes (the old function-local statics).
pub struct Local {
    /// The title's side block at a frame's end.
    side: Side,
    last_put: u32,
    ww_put: u32,
    title_get_logs: u32,
    no_io_last: u32,
    no_io_logs: u32,
    acquires: u64,
    early: u64,
    last_early: u32,
    wait_get: u32,
    wait_label: u32,
    wait_want: u32,
    wait_had: u32,
    wait_t0: u64,
    wait_logs: u32,
    hold_off: u32,
    hold_val: u32,
    hold_t0: u64,
    gave_up_logs: u32,
    burned: i32,
    circle_logs: u32,
    stuck: u32,
    stuck_last: u32,
    sema_since: u64,
    sema_logs: u32,
}

impl Local {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            side: Side::new(),
            last_put: 0,
            ww_put: NONE,
            title_get_logs: 0,
            no_io_last: 0,
            no_io_logs: 0,
            acquires: 0,
            early: 0,
            last_early: NONE,
            wait_get: NONE,
            wait_label: 0,
            wait_want: 0,
            wait_had: 0,
            wait_t0: 0,
            wait_logs: 0,
            hold_off: 0,
            hold_val: 0,
            hold_t0: 0,
            gave_up_logs: 0,
            burned: 0,
            circle_logs: 0,
            stuck: 0,
            stuck_last: NONE,
            sema_since: 0,
            sema_logs: 0,
        }
    }
}

impl Default for Local {
    fn default() -> Self {
        Self::new()
    }
}

/// Settings read once from the environment.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// `GCM_SEMA_ACQUIRE` (default 1): an ACQUIRE holds the walker until its label matches.
    pub sema_acquire: bool,
    /// `GCM_SEMA_ACQUIRE_MS`: give up a hold after this long, 0 = never.
    pub sema_acquire_ms: u32,
    /// `GCM_SEMA_WW_POLL` (default on): poll the heap's write watch past an answered ACQUIRE.
    pub sema_ww_poll: bool,
    /// `GCM_SUBCH1_2D`: subchannel 1 is a 2D object, not the 3D one.
    pub subch1_2d: bool,
    /// `GCM_FIFO_CIRCLE_PASSES` (default 4): budget-burning passes before following put.
    pub circle_passes: i32,
    /// `GCM_SIDE_LATE_MS` (a test): the walker is this late after every side block.
    pub side_late_ms: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            sema_acquire: true,
            sema_acquire_ms: 0,
            sema_ww_poll: true,
            subch1_2d: false,
            circle_passes: 4,
            side_late_ms: 0,
        }
    }
}

/// C's `atoi`: optional blanks and sign, then digits; anything else stops it, nothing is 0.
fn atoi(s: &str) -> i32 {
    let s = s.trim_start();
    let (neg, digits) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let mut v = 0i32;
    for b in digits.bytes().take_while(u8::is_ascii_digit) {
        v = v.wrapping_mul(10).wrapping_add(i32::from(b - b'0'));
    }
    if neg { v.wrapping_neg() } else { v }
}

impl Settings {
    /// From the process environment, read once.
    pub fn get() -> Self {
        static S: OnceLock<Settings> = OnceLock::new();
        *S.get_or_init(|| Self::parse(|k| std::env::var(k).ok()))
    }

    /// From `var` (an environment lookup).
    pub fn parse(var: impl Fn(&str) -> Option<String>) -> Self {
        let d = Self::default();
        Self {
            sema_acquire: var("GCM_SEMA_ACQUIRE").is_none_or(|v| atoi(&v) != 0),
            #[allow(clippy::cast_sign_loss)]
            sema_acquire_ms: var("GCM_SEMA_ACQUIRE_MS").map_or(0, |v| atoi(&v) as u32),
            sema_ww_poll: var("GCM_SEMA_WW_POLL").is_none_or(|v| !v.starts_with('0')),
            subch1_2d: var("GCM_SUBCH1_2D").is_some_and(|v| atoi(&v) != 0),
            circle_passes: var("GCM_FIFO_CIRCLE_PASSES").map_or(d.circle_passes, |v| atoi(&v)),
            side_late_ms: var("GCM_SIDE_LATE_MS")
                .map_or(0, |v| u64::try_from(atoi(&v)).unwrap_or(0)),
        }
    }
}

/// What a pass needs to know.
#[derive(Clone, Copy)]
pub struct Env {
    /// `s_ea_address_table`: the guest EA page of each 1 MB IO page, 0xFFFF unmapped. 65536
    /// entries (only the first 4096 are reachable from a 32-bit offset).
    pub ea_table: &'static [AtomicU16; 65536],
    /// The control registers (`put`, `get`, `ref`) and the label window, guest EAs.
    pub control: u32,
    pub labels: u32,
    /// The legacy `rsx_state` is read (a vtable backend, no draw engine, or `RSX_TRACE`).
    pub legacy_live: bool,
    /// The draw engine is on: it mirrors every slow word.
    pub engine: bool,
    /// Plain-packet runs go to `fifo::plain_run` (the draw engine alone renders).
    pub run_ok: bool,
    /// Ordinary subchannel-0 words go straight to the draw engine.
    pub fast_ok: bool,
    /// `GCM_GET_EQ_PUT`: `get` is published as `put`.
    pub get_eq_put: bool,
}

impl Env {
    const fn wdiag(&self) -> bool {
        self.engine
    }

    /// The guest EA of IO offset `io`, 0 when unmapped (`gcm_io2ea`).
    #[inline]
    fn io2ea(&self, io: u32) -> u32 {
        let page = self.ea_table[(io >> 20) as usize].load(Ordering::Relaxed);
        if page == 0xFFFF {
            0
        } else {
            (u32::from(page) << 20) | (io & PAGE_MASK)
        }
    }
}

/// What a drain does to the rest of the runtime.
pub trait Host {
    /// The pass's environment; `None` when there is no GCM context yet (nothing to walk).
    fn begin(&mut self) -> Option<Env>;
    /// `vm_read32` / `vm_write32`: a guest word, big-endian, with the VM's slow paths.
    fn read32(&mut self, ea: u32) -> u32;
    fn write32(&mut self, ea: u32, v: u32);
    /// `vm_plain_span(ea, n, 0)`: `n` bytes of ordinary guest memory at `ea`, or null.
    fn plain_span(&mut self, ea: u32, n: u32) -> *const u8;
    fn ms_now(&mut self) -> u64;
    /// Stamp what the title wrote.
    fn ww_poll(&mut self);
    fn ww_poll_heap(&mut self);
    /// The control-flow ring (`gcm::trail`).
    fn cf_push(&mut self, kind: u8, from: u32, to: u32, put: u32);
    /// The JUMP history (`rsx::fifo_edge::Jumps`).
    fn jump_taken(&mut self, tgt: u32);
    /// Plain packets at the start of `span` (from IO `io`) into the draw engine.
    fn plain_run(&mut self, span: &[u8], io: u32, max_headers: u32, trace: &Trace) -> Option<Run>;
    fn stats_add(&mut self, methods: u32, draws: u32, clears: u32);
    /// An lv1 flip word, `get` already past it: true stops the pass (the walker keeps up).
    fn flip(&mut self, w: u32, put: u32) -> bool;
    /// Every flip queued in the commands a resync skips is written off.
    fn flips_written_off(&mut self);
    fn bad_branch(&mut self, kind: &str, tgt: u32, w: u32);
    fn dump_around(&mut self, off: u32);
    /// Resynchronise `get` (`Regs::getoff`) towards `put`.
    fn resync(&mut self, why: &str, put: u32);
    fn park_grace_ms(&mut self) -> u64;
    /// `GCM_REPORT_SPU_HOLD_MS`: hold this `GET_REPORT` while an SPU round runs.
    fn report_hold(&mut self) -> bool;
    /// `PS3_FTRACE`: the time now, 0 when tracing is off; a finished ACQUIRE wait.
    fn ft_now(&mut self) -> u64;
    fn ft_sema(&mut self, off: u32, v: u32, t0: u64, t1: u64);
    /// One word for the 3D object ; `end` is the offset past its command.
    fn method_3d(&mut self, m: u32, v: u32, legacy_live: bool, end: u32);
    /// A vertex-program run straight from guest memory at `ea`.
    fn vp_run(&mut self, method: u32, ea: u32, count: u32) -> bool;
    /// The draw engine: a packet's words (big-endian) or one word.
    fn engine_methods(&mut self, method: u32, be: &[u8], count: u32, incrementing: bool);
    fn engine_method(&mut self, m: u32, v: u32);
    /// The 2D engines (`gcm::transfer`), for non-zero subchannels.
    fn method_2d(&mut self, subch: u32, m: u32, v: u32);
    /// Subchannel 1: SET_OBJECT, and NV0039 copy methods (true when claimed).
    fn subch1_object(&mut self, handle: u32);
    fn nv0039(&mut self, m: u32, v: u32) -> bool;
    /// `GCM_SET_USER_COMMAND` (subchannel 7, 0x0B00), driver user commands and flips.
    fn user_command(&mut self, v: u32);
    fn queue_user_command(&mut self, v: u32);
    fn set_flip_command(&mut self, buffer: u32);
    /// Recycle the title's ring when its callback will not; the (maybe moved) put.
    fn recycle(&mut self, put: u32, stopped_at_flip: bool) -> u32;
    /// One reference value reaches the title.
    fn publish_ref(&mut self);
}

/// Reads command words from a span of the current IO page, refilled when `get` leaves it.
struct Window {
    io: u32,
    len: u32,
    ea: u32,
    ptr: *const u8,
}

impl Window {
    const fn new() -> Self {
        Self {
            io: 0,
            len: 0,
            ea: 0,
            ptr: std::ptr::null(),
        }
    }

    /// The word at IO `io` (guest EA `ea`).
    #[inline]
    fn word<H: Host>(&mut self, h: &mut H, io: u32, ea: u32) -> u32 {
        let d = io.wrapping_sub(self.io);
        if d >= self.len || self.len - d < 4 || ea != self.ea.wrapping_add(d) {
            let end = (io | PAGE_MASK).wrapping_add(1);
            let n = end.wrapping_sub(io);
            let p = if end == 0 {
                std::ptr::null()
            } else {
                h.plain_span(ea, n)
            };
            if p.is_null() {
                *self = Self::new();
                return h.read32(ea);
            }
            *self = Self {
                io,
                len: n,
                ea,
                ptr: p,
            };
            return self.at(0);
        }
        self.at(d)
    }

    #[inline]
    fn at(&self, d: u32) -> u32 {
        // SAFETY: `ptr` is `vm_plain_span(ea, len)`, `len` readable bytes of guest memory that
        // stays mapped for the run, and `d + 4 <= len`. The title writes the ring from other
        // threads; the read is volatile so a re-read is never folded away.
        u32::from_be_bytes(unsafe { self.ptr.add(d as usize).cast::<[u8; 4]>().read_volatile() })
    }
}

#[inline]
fn be(span: &[u8], i: u32) -> u32 {
    let i = i as usize * 4;
    span.get(i..i + 4)
        .map_or(0, |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// `count` bytes of ordinary guest memory at `ea` as a slice, if it is that.
fn span<H: Host>(h: &mut H, ea: u32, n: u32) -> Option<&'static [u8]> {
    let p = h.plain_span(ea, n);
    // SAFETY: `vm_plain_span` returned `n` readable bytes of guest memory, mapped for the run.
    (!p.is_null()).then(|| unsafe { std::slice::from_raw_parts(p, n as usize) })
}

/// The end of the run that starts at `off`: `put` when it lies ahead in this IO page, else
/// the page's end.
const fn page_limit(off: u32, put: u32) -> u32 {
    let end = (off | PAGE_MASK).wrapping_add(1);
    if put > off && put < end { put } else { end }
}

/// One drain pass.
#[allow(clippy::too_many_lines)]
pub fn drain<H: Host>(r: &Regs, l: &mut Local, s: &Settings, h: &mut H) {
    let Some(env) = h.begin() else { return };
    let ctl = env.control;
    let wdiag = env.wdiag();
    let legacy = env.legacy_live;
    let eq_put = env.get_eq_put;
    let mut put = h.read32(ctl);
    // The ring words behind `put` were stored before it: read them after it.
    fence(Ordering::Acquire);
    if put != l.ww_put {
        l.ww_put = put;
        h.ww_poll();
    }
    if put != l.last_put {
        h.cf_push(b'P', l.last_put, put, r.getoff.get());
        l.last_put = put;
    }
    // The title may write `get` itself (with the RSX idle, to move it to another buffer).
    let gget = h.read32(ctl + 4);
    if gget != r.get_published.get() {
        let mapped = env.io2ea(gget) != 0;
        if l.title_get_logs < 16 {
            l.title_get_logs += 1;
            eprintln!(
                "[cellGcmSys] title wrote get: 0x{gget:08X} (walker was at 0x{:08X}, put 0x{put:08X}){}",
                r.getoff.get(),
                if mapped { "" } else { " -- unmapped, ignored" }
            );
        }
        h.cf_push(b'G', r.getoff.get(), gget, put);
        if mapped {
            r.getoff.set(gget);
            r.calloff.set(0);
        }
        r.get_published.set(gget);
    }

    let mut win = Window::new();
    let mut edge_here = if l.side.pass_starts(r.getoff.get()) {
        r.getoff.get()
    } else {
        NONE
    };
    let mut budget = BUDGET;
    let mut at_flip = false;
    loop {
        let off = r.getoff.get();
        if off == put {
            break;
        }
        let b = budget;
        budget -= 1;
        if b <= 0 {
            break;
        }
        let ea = env.io2ea(off);
        if ea == 0 {
            // `get` has no IO mapping: nothing can ever move it. Follow put; what lay
            // between, flips included, is lost.
            if off != l.no_io_last || l.no_io_logs < 4 {
                l.no_io_last = off;
                if l.no_io_logs < 16 {
                    l.no_io_logs += 1;
                    eprintln!(
                        "[cellGcmSys] FIFO get=0x{off:08X} has no IO mapping -- resyncing to put=0x{put:08X}"
                    );
                }
            }
            r.getoff.set(put);
            h.flips_written_off();
            break;
        }
        // The end of a side block: the JUMP back as it was, whatever the title has put there
        // since (which could pass for a plain packet, so this comes first), unless that is a JUMP
        // into put's block.
        let back = if off == edge_here {
            l.side.back(off)
        } else {
            None
        };
        if env.run_ok && back.is_none() {
            let n = page_limit(off, put).wrapping_sub(off);
            if let Some(sp) = span(h, ea, n) {
                #[allow(clippy::cast_sign_loss)]
                let max = (budget as u32).wrapping_add(1);
                if let Some(run) = h.plain_run(sp, off, max, &r.trace()) {
                    if off < put {
                        r.last_ring_off
                            .set(off.wrapping_add(run.last).wrapping_add(4));
                    }
                    r.park_since.set(0);
                    if run.methods != 0 {
                        h.stats_add(run.methods, run.draws, run.clears);
                    }
                    #[allow(clippy::cast_possible_wrap)]
                    {
                        budget -= run.headers as i32 - 1;
                    }
                    r.advance(run.bytes);
                    edge_here = NONE;
                    continue;
                }
            }
        }
        let mut w = win.word(h, off, ea);
        if let Some(kept) = back
            && w != kept
            && !enters_puts_block(h, &env, w, put)
        {
            if let Some(line) = l.side.log_reused(off, w, kept, put) {
                eprintln!("{line}");
            }
            w = kept;
        }
        let at_edge = off == edge_here;
        edge_here = NONE;
        if off < put {
            r.last_ring_off.set(off.wrapping_add(4));
        }
        r.trace_push(off, w);
        // A run of NOPs (reserved space an SPU job left zero): passed over at once, each
        // still a word of budget, up to put or this IO page's end.
        if w == 0 && !wdiag {
            let lim = page_limit(off, put);
            let (mut o, mut nea) = (off.wrapping_add(4), ea.wrapping_add(4));
            while o < lim && budget > 0 && win.word(h, o, nea) == 0 {
                o = o.wrapping_add(4);
                nea = nea.wrapping_add(4);
                budget -= 1;
            }
            if off < put {
                r.last_ring_off.set(o);
            }
            r.getoff.set(o);
            continue;
        }
        let d = decode(w);
        // Reading something other than the park waited on: the walker has left it.
        if r.park_since.get() != 0 {
            let park = r.park_off.get();
            if off != park || d != Word::Jump(park) {
                r.park_since.set(0);
            }
        }
        if w & 0xFFFF_0000 == FLIP_WORD {
            r.advance(4);
            if h.flip(w, put) {
                at_flip = true;
                break;
            }
            continue;
        }
        match d {
            Word::Jump(tgt) => {
                if env.io2ea(tgt) == 0 {
                    h.bad_branch("JUMP", tgt, w);
                    h.dump_around(off);
                    h.resync("unmapped-JUMP", put);
                    break;
                }
                if tgt == off {
                    park_here(r, h, off, put, ea, w);
                    break;
                }
                h.cf_push(b'J', off, tgt, put);
                h.jump_taken(tgt);
                l.side.jumped(off, at_edge);
                r.getoff.set(tgt);
                if tgt < off {
                    // After the new place: a title that sees the JUMP counted and then the old
                    // place takes the walker for far into the lap it has yet to start.
                    r.back_jumps.fetch_add(1, Ordering::Release);
                }
                // A title polling `get` sees the RSX leave a segment as soon as it does.
                if !eq_put {
                    r.get_published.set(tgt);
                    publish_get(h, ctl, tgt);
                }
            }
            Word::Call(tgt) => {
                if env.io2ea(tgt) == 0 {
                    h.bad_branch("CALL", tgt, w);
                    h.resync("unmapped-CALL", put);
                    break;
                }
                h.cf_push(
                    if r.calloff.get() != 0 { b'N' } else { b'C' },
                    off,
                    tgt,
                    put,
                );
                r.calloff.set(off.wrapping_add(4));
                r.getoff.set(tgt);
            }
            Word::Ret => {
                h.cf_push(b'R', off, r.calloff.get(), put);
                r.getoff.set(r.calloff.get());
                r.calloff.set(0);
            }
            Word::Methods {
                method,
                count,
                subch,
                incrementing,
            } => {
                if subch == 0 && method == 0x1800 && h.report_hold() {
                    r.report_hold_pass.set(1);
                    break;
                }
                if subch == 0 && matches!(method, 0x64 | 0x68 | 0x6C) {
                    if semaphores(r, l, s, h, &env, off, put, method, count, incrementing) {
                        break;
                    }
                    continue;
                }
                let end = off.wrapping_add(4).wrapping_add(count * 4);
                // A 3D packet within one IO page with no mirror on: translated once.
                if !wdiag
                    && count != 0
                    && (subch == 0 || (subch == 1 && !s.subch1_2d))
                    && (off.wrapping_add(4) >> 20) == (off.wrapping_add(count * 4) >> 20)
                {
                    let dea = env.io2ea(off.wrapping_add(4));
                    if dea != 0 {
                        if !(incrementing && h.vp_run(method, dea, count)) {
                            let data = span(h, dea, count * 4);
                            for i in 0..count {
                                let m = if incrementing { method + i * 4 } else { method };
                                let v = data.map_or_else(
                                    || h.read32(dea.wrapping_add(i * 4)),
                                    |sp| be(sp, i),
                                );
                                h.method_3d(m, v, legacy, end);
                            }
                        }
                        r.advance(4 + count * 4);
                        continue;
                    }
                }
                packet(s, h, &env, off, method, count, subch, incrementing);
                r.advance(4 + count * 4);
            }
            Word::Other => r.advance(4),
        }
    }

    watchdogs(r, l, s, h, put, budget);
    if r.getoff.get() == put {
        if budget < BUDGET && l.side.unnoted() {
            note_side(l, h, &env, put);
        }
        l.side.caught_up(put);
    }
    let late = s.side_late_ms != 0 && budget < BUDGET && l.side.back(put).is_some();
    put = h.recycle(put, at_flip);
    let get = r.getoff.get();
    let published = if eq_put { put } else { get };
    r.get_published.set(published);
    publish_get(h, ctl, published);
    h.publish_ref();
    if late {
        std::thread::sleep(std::time::Duration::from_millis(s.side_late_ms));
    }
}

/// Tells the title where the walker is. It may write over what lies before, so the walker's reads
/// there come first: arm64 would let the store pass them.
#[inline]
fn publish_get<H: Host>(h: &mut H, control: u32, get: u32) {
    fence(Ordering::Release);
    h.write32(control + 4, get);
}

/// Whether `w`, found where a side block's JUMP back was, is a JUMP into the block put is in: the
/// title went on at the start of its ring instead of at F.
#[cold]
fn enters_puts_block<H: Host>(h: &mut H, env: &Env, w: u32, put: u32) -> bool {
    let Word::Jump(to) = decode(w) else {
        return false;
    };
    leads_to(to, put, |io| match env.io2ea(io) {
        0 => None,
        ea => Some(h.read32(ea)),
    })
}

/// Looks at the word at put, before a get of put lets the title reuse it.
fn note_side<H: Host>(l: &mut Local, h: &mut H, env: &Env, put: u32) {
    let ea = env.io2ea(put);
    let word = if ea == 0 { 0 } else { h.read32(ea) };
    // The word is read before the title sees get.
    fence(Ordering::SeqCst);
    l.side.note(put, word);
}

/// A self-JUMP at `off`: the title parks the RSX at its write head and patches the word when
/// it appends. Stop the pass; if put has moved elsewhere and stayed for the grace period with
/// the word unchanged, the title has left the park standing, so follow put.
#[cold]
fn park_here<H: Host>(r: &Regs, h: &mut H, off: u32, put: u32, ea: u32, w: u32) {
    if put != off {
        let now = h.ms_now().max(1);
        let since = r.park_since.get();
        if since == 0 || r.park_off.get() != off || r.park_put.get() != put {
            r.park_off.set(off);
            r.park_put.set(put);
            r.park_since.set(now);
        } else if now.wrapping_sub(since) >= h.park_grace_ms() && h.read32(ea) == w {
            // Re-read: an SPU job filling the hole may have landed since this pass read it.
            r.park_since.set(0);
            h.dump_around(off);
            h.resync("jump-park", put);
        }
    }
    r.park_pass.set(1);
}

/// The NV406E semaphore methods (OFFSET 0x64, ACQUIRE 0x68, RELEASE 0x6C) of the packet at
/// `off`. True stops the pass: an ACQUIRE whose label does not hold its value yet holds the
/// walker on the packet, as the RSX waits.
#[allow(clippy::too_many_arguments)]
fn semaphores<H: Host>(
    r: &Regs,
    l: &mut Local,
    s: &Settings,
    h: &mut H,
    env: &Env,
    off: u32,
    put: u32,
    method: u32,
    count: u32,
    incrementing: bool,
) -> bool {
    let ctl = env.control;
    let mut passed = false;
    for i in 0..count {
        let dea = env.io2ea(off.wrapping_add(4 + i * 4));
        if dea == 0 {
            break;
        }
        let m = if incrementing { method + i * 4 } else { method };
        let v = h.read32(dea);
        let la = env.labels.wrapping_add(r.sema_offset.get() & 0xFFFF);
        let t0 = r.ft_sema_t0.get();
        if m == 0x68 && t0 != 0 && h.read32(la) == v {
            let t1 = h.ft_now();
            h.ft_sema(r.sema_offset.get(), v, t0, t1);
            r.ft_sema_t0.set(0);
        }
        match m {
            0x64 => r.sema_offset.set(v),
            0x6C => {
                let past = off.wrapping_add(4 + count * 4);
                if past == put && l.side.unnoted() {
                    note_side(l, h, env, put);
                }
                // A guest that sees the label must also see `get` past the command.
                if !env.get_eq_put {
                    publish_get(h, ctl, past);
                }
                fence(Ordering::Release);
                h.write32(la, v);
            }
            0x68 => match acquire(r, l, s, h, off, la, v) {
                Acquire::Hold => {
                    r.sema_wait.set(1);
                    r.sema_blocked_pass.set(1);
                    return true;
                }
                Acquire::Passed => passed = true,
                Acquire::RunPast => {}
            },
            _ => {}
        }
    }
    // Past an answered ACQUIRE: what its releaser wrote (SPU vertex data, constants) is
    // stamped now; put did not move for it.
    if passed && s.sema_ww_poll {
        h.ww_poll_heap();
    }
    r.sema_wait.set(0);
    r.advance(4 + count * 4);
    false
}

/// What an ACQUIRE does.
enum Acquire {
    /// The label does not hold the value yet: the walker waits on the packet.
    Hold,
    /// The label holds it.
    Passed,
    /// It does not, but holding is off or has given up.
    RunPast,
}

/// One ACQUIRE of `v` at label `la`.
#[cold]
fn acquire<H: Host>(
    r: &Regs,
    l: &mut Local,
    s: &Settings,
    h: &mut H,
    off: u32,
    la: u32,
    v: u32,
) -> Acquire {
    let had = h.read32(la);
    let early = had != v;
    let label = r.sema_offset.get() & 0xFFFF;
    if off != l.last_early {
        l.acquires += 1;
        if early {
            l.early += 1;
            l.last_early = off;
            if l.early <= 4 || l.early.is_power_of_two() {
                eprintln!(
                    "[cellGcmSys] semaphore ACQUIRE at label 0x{label:X} wants 0x{v:08X}, label is 0x{had:08X} ({} of {} acquires reached early)",
                    l.early, l.acquires
                );
            }
        }
    }
    if !early {
        l.last_early = NONE;
    }
    // Name every wait of 50 ms or more when it is answered.
    if early && off != l.wait_get {
        l.wait_get = off;
        l.wait_t0 = h.ms_now();
        l.wait_label = label;
        l.wait_want = v;
        l.wait_had = had;
    } else if !early && off == l.wait_get {
        let ms = h.ms_now().wrapping_sub(l.wait_t0);
        if ms >= 50 && (l.wait_logs < 64 || l.wait_logs.is_power_of_two()) {
            eprintln!(
                "[cellGcmSys] semaphore wait at label 0x{:X} (wants 0x{:08X}, held 0x{:08X}) answered after {ms} ms (get=0x{:08X})",
                l.wait_label, l.wait_want, l.wait_had, l.wait_get
            );
        }
        if ms >= 50 {
            l.wait_logs += 1;
        }
        l.wait_get = NONE;
    }
    if !early {
        return Acquire::Passed;
    }
    if !s.sema_acquire {
        return Acquire::RunPast;
    }
    let now = h.ms_now();
    let so = r.sema_offset.get();
    if l.hold_t0 == 0 || l.hold_off != so || l.hold_val != v {
        l.hold_off = so;
        l.hold_val = v;
        l.hold_t0 = now;
    }
    if s.sema_acquire_ms == 0 || now.wrapping_sub(l.hold_t0) < u64::from(s.sema_acquire_ms) {
        if r.ft_sema_t0.get() == 0 {
            r.ft_sema_t0.set(h.ft_now());
        }
        return Acquire::Hold;
    }
    if l.gave_up_logs < 12 {
        l.gave_up_logs += 1;
        eprintln!(
            "[SEMA] acquire off=0x{so:X} == 0x{v:08X} gave up after {} ms (label 0x{:08X})",
            s.sema_acquire_ms,
            h.read32(la)
        );
    }
    l.hold_t0 = 0;
    Acquire::RunPast
}

/// Does `[method, last]` cover `[lo, hi]`?
const fn covers(method: u32, last: u32, lo: u32, hi: u32) -> bool {
    method <= hi && last >= lo
}

/// A method packet that is not a semaphore: ordinary 3D words straight to the draw engine
/// (the whole packet in one call when no word of it has effects of its own), the rest
/// word by word through [`slow_word`].
#[allow(clippy::too_many_arguments)]
#[inline]
fn packet<H: Host>(
    s: &Settings,
    h: &mut H,
    env: &Env,
    off: u32,
    method: u32,
    count: u32,
    subch: u32,
    incrementing: bool,
) {
    let fast = env.fast_ok && subch == 0;
    let (mut n, mut draws, mut clears) = (0u32, 0u32, 0u32);
    let data = off.wrapping_add(4);
    let hspan = if fast && count != 0 {
        let d0 = env.io2ea(data);
        let tail = (count - 1) * 4;
        if d0 != 0 && env.io2ea(data.wrapping_add(tail)) == d0.wrapping_add(tail) {
            span(h, d0, count * 4)
        } else {
            None
        }
    } else {
        None
    };
    let mut i0 = 0;
    if let Some(sp) = hspan {
        let last = if incrementing {
            method + (count - 1) * 4
        } else {
            method
        };
        let has = |lo, hi| covers(method, last, lo, hi);
        if last <= 0x1FFC
            && !has(0x50, 0x50)
            && !has(0x1A8, 0x1A8)
            && !has(0x1800, 0x1800)
            && !has(0x1D6C, 0x1D74)
        {
            h.engine_methods(method, sp, count, incrementing);
            n = count;
            if incrementing {
                draws = u32::from(has(0x1814, 0x1814)) + u32::from(has(0x1824, 0x1824));
                clears = u32::from(has(0x1D94, 0x1D94));
            } else if method == 0x1814 || method == 0x1824 {
                draws = count;
            } else if method == 0x1D94 {
                clears = count;
            }
            i0 = count;
        }
    }
    let end = data.wrapping_add(count * 4);
    for i in i0..count {
        let dea = env.io2ea(data.wrapping_add(i * 4));
        if dea == 0 {
            break;
        }
        let m = if incrementing { method + i * 4 } else { method };
        if fast && !matches!(m, 0x50 | 0x1800 | 0x1A8 | 0x1D6C..=0x1D74) {
            let v = hspan.map_or_else(|| h.read32(dea), |sp| be(sp, i));
            h.engine_method(m, v);
            n += 1;
            match m {
                0x1814 | 0x1824 => draws += 1,
                0x1D94 => clears += 1,
                _ => {}
            }
            continue;
        }
        let v = h.read32(dea);
        slow_word(s, h, env, subch, m, v, end);
    }
    if n != 0 {
        h.stats_add(n, draws, clears);
    }
}

/// A data word with effects of its own, or on a subchannel other than 0.
#[allow(clippy::too_many_arguments)]
fn slow_word<H: Host>(s: &Settings, h: &mut H, env: &Env, subch: u32, m: u32, v: u32, end: u32) {
    // Subchannel 1: SET_OBJECT says which engine it drives; NV0039's methods are the copy
    // engine's.
    if subch == 1 {
        if m == 0 {
            h.subch1_object(v);
        } else if h.nv0039(m, v) {
            return;
        }
    }
    // GCM_SET_USER_COMMAND (0xEB00) decodes as subchannel 7, method 0x0B00.
    if subch == 7 && m == 0x0B00 {
        h.user_command(v);
        return;
    }
    let full = (subch << 13) | m;
    if env.engine {
        h.engine_method(full, v);
    }
    // Driver methods (0xE9xx, 0xEBxx) need the subchannel bits back.
    match full {
        0xEB00 | 0xEB04 => h.queue_user_command(v),
        0xE920 | 0xE924 => h.set_flip_command(v & 7),
        // The subchannel is a binding slot: those the 2D path does not claim are 3D.
        _ if subch == 0 || (subch == 1 && !s.subch1_2d) => h.method_3d(m, v, env.legacy_live, end),
        _ => h.method_2d(subch, m, v),
    }
}

/// The end-of-pass watchdogs: a walker circling (whole budgets burned without reaching put),
/// a semaphore wait unanswered for 5 s, and a `get` stuck for 8 passes with no wait to
/// explain it. Each follows put, losing what lay between, so the FIFO lives.
#[cold]
fn watchdogs<H: Host>(r: &Regs, l: &mut Local, s: &Settings, h: &mut H, put: u32, budget: i32) {
    if s.circle_passes != 0 && budget <= 0 && r.getoff.get() != put {
        l.burned += 1;
        if l.burned >= s.circle_passes {
            if l.circle_logs < 8 {
                l.circle_logs += 1;
                eprintln!(
                    "[cellGcmSys] FIFO walker circling (get=0x{:08X}, put=0x{put:08X}, full budget burned x{}) -- following the write head",
                    r.getoff.get(),
                    l.burned
                );
            }
            h.resync("circling", put);
            l.burned = 0;
        }
    } else {
        l.burned = 0;
    }

    let clear_passes = || {
        r.sema_blocked_pass.set(0);
        r.park_pass.set(0);
        r.report_hold_pass.set(0);
    };
    if r.sema_wait.get() != 0 && r.getoff.get() != put {
        let now = h.ms_now();
        if l.sema_since == 0 {
            l.sema_since = now;
        }
        if now.wrapping_sub(l.sema_since) < 5000 {
            l.stuck = 0;
            l.stuck_last = r.getoff.get();
            clear_passes();
            return;
        }
        if l.sema_logs < 8 {
            l.sema_logs += 1;
            eprintln!(
                "[cellGcmSys] FIFO semaphore wait at get=0x{:08X} unanswered for 5 s -- skipping ahead",
                r.getoff.get()
            );
        }
        l.sema_since = 0;
        r.sema_wait.set(0);
        r.sema_blocked_pass.set(0);
    } else {
        l.sema_since = 0;
    }
    let get = r.getoff.get();
    if r.sema_blocked_pass.get() != 0 || r.park_pass.get() != 0 || r.report_hold_pass.get() != 0 {
        l.stuck = 0;
        l.stuck_last = get;
        clear_passes();
    } else if get == l.stuck_last && get != put {
        l.stuck += 1;
        if l.stuck >= 8 {
            h.dump_around(get);
            h.resync("stuck-get", put);
            l.stuck = 0;
        }
    } else {
        l.stuck = 0;
        l.stuck_last = get;
    }
}

#[cfg(test)]
mod tests;
