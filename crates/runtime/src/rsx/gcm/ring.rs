//! The title's command buffer: a ring its thread writes and the walker reads.
//!
//! A `CellGcmContextData` (`begin`, `end`, `current`, `callback`) says where the title writes.
//! When `current` reaches `end` its code calls the callback; the one [`Ring::set_up`] installs
//! comes back to [`Ring::recycle`], which ends the ring with a JUMP to its start and waits until
//! the walker has taken it. `end` is the word before the ring's last, so the JUMP has room.
//!
//! `GCM_FIFO_SEGMENT=<bytes>` hands the ring out in segments, as libgcm does (32 KB there), so
//! the walker starts on a frame while the title is still writing it ([`Ring::next_segment`]).
//! God of War HD moves `put` twice a frame, and without segments took turns with the walker.

use std::sync::atomic::{
    AtomicU32, AtomicU64, Ordering::Acquire, Ordering::Relaxed, Ordering::Release,
};
use std::sync::atomic::{Ordering::AcqRel, fence};
use std::time::Duration;

use super::MAP;
use super::kick::{before_put, cellGcm_fifo_wake, kick};
use crate::hle::guest;
use crate::lv2::cell::first;
use crate::rsx::walker::drain::Regs;

/// Where a context's words are.
const BEGIN: u32 = 0;
const END: u32 = 4;
const CURRENT: u32 = 8;
const CALLBACK: u32 = 12;
/// How near `end` `current` is when the runtime recycles for the title, and how much room a flip
/// leaves: the title's own reserve lies there.
const SLACK: u32 = 0x1000;
/// How far into the ring the walker must be before its start is written again. The title goes on
/// there, so this is the head start the walker has.
const MARGIN: u32 = 0x2_0000;
/// The ring's rest at which a flip ends it: far more than a frame's commands.
const FLIP_WRAP: u32 = 0x4_0000;
/// How long a title waits for a walker that does not move, and at all, in ms.
const STALLED: u32 = 2000;
const LONGEST: u32 = 60_000;
/// The code address of the callback, in the HLE window. No guest code is there; `sysprx`
/// registers it.
pub const CALLBACK_CODE: u32 = 0x2F00;
/// The control registers, in the HLE window: `put`, `get` and `ref`.
pub const CONTROL: u32 = 0x2000;
/// A flip the title queued, in the FIFO: the buffer is in the low bits. The driver's own flip word
/// is `0xFEAD0000 | id`.
pub const FLIP_MARKER: u32 = 0xFEAD_0100;

pub const fn is_flip_marker(w: u32) -> bool {
    w & 0xFFFF_FF00 == FLIP_MARKER
}

const fn jump(io: u32) -> u32 {
    0x2000_0000 | io
}

/// What this part sees of the outside; the tests have their own.
pub trait World {
    fn r32(&self, ea: u32) -> u32;
    fn w32(&self, ea: u32, v: u32);
    fn io(&self, ea: u32) -> Option<u32>;
    fn ea(&self, io: u32) -> Option<u32>;
    /// The control registers.
    fn control(&self) -> u32;
    /// The address of the runtime's own callback.
    fn callback(&self) -> u32;
    fn sleep(&self, ms: u32);
    /// Has the walker start now, not at its next tick.
    fn wake(&self);
}

/// The game's.
pub struct Game;

impl World for Game {
    fn r32(&self, ea: u32) -> u32 {
        guest::r32(ea)
    }
    fn w32(&self, ea: u32, v: u32) {
        guest::w32(ea, v);
    }
    fn io(&self, ea: u32) -> Option<u32> {
        MAP.ea_to_io(ea)
    }
    fn ea(&self, io: u32) -> Option<u32> {
        MAP.io_to_ea(io)
    }
    fn control(&self) -> u32 {
        super::window() + CONTROL
    }
    fn callback(&self) -> u32 {
        super::window() + CALLBACK_CODE
    }
    fn sleep(&self, ms: u32) {
        std::thread::sleep(Duration::from_millis(ms.into()));
    }
    fn wake(&self) {
        kick();
        cellGcm_fifo_wake();
    }
}

/// Flips in the command stream: how many the title has queued and how many of those the walker has
/// reached. The RSX does a flip when it gets there, so until then it has not happened, however
/// many vblanks go by.
#[derive(Default)]
#[repr(C)]
pub struct Markers {
    pub queued: AtomicU32,
    pub reached: AtomicU32,
}

impl Markers {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            queued: AtomicU32::new(0),
            reached: AtomicU32::new(0),
        }
    }

    /// Before the marker is written: a walker that reads it must find it counted.
    fn queue(&self) {
        self.queued.fetch_add(1, Relaxed);
        fence(Release);
    }

    /// The walker has read one, or skips it. False when a resync has already written it off.
    pub fn reach(&self) -> bool {
        fence(Acquire);
        let left = self.reached.load(Relaxed) != self.queued.load(Relaxed);
        if left {
            self.reached.fetch_add(1, Release);
        }
        left
    }

    /// How many the walker has come to.
    pub fn executed(&self) -> u32 {
        self.reached.load(Acquire)
    }

    /// The walker skips commands it cannot look at: no flip may wait for one in them.
    pub fn write_off(&self) {
        self.reached.store(self.queued.load(Acquire), Release);
    }
}

/// A size as C's `strtoul` reads it: hexadecimal after `0x`.
pub fn parse_size(s: &str) -> Option<u32> {
    let s = s.trim();
    s.strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .map_or_else(|| s.parse().ok(), |hex| u32::from_str_radix(hex, 16).ok())
}

/// The context the runtime made, and the ring behind it. Set once a title starts.
pub struct Ring {
    /// Our `CellGcmContextData`, 0 for none.
    pub context: AtomicU32,
    /// The title's `gCellGcmCurrentContext`, which it points elsewhere to write to a buffer of its
    /// own.
    pub current: AtomicU32,
    /// The lv2 driver drives the RSX (`sys_rsx`): there is no context, only `put`.
    pub driver: AtomicU32,
    /// The size of a segment, 0 for none, and the ring they divide.
    pub segment: AtomicU32,
    pub begin: AtomicU32,
    pub end: AtomicU32,
    /// Title threads waiting in [`Ring::recycle`]. Their contexts read full, which is what
    /// [`Ring::recycle_for`] looks for.
    pub waiting: AtomicU32,
    pub markers: Markers,
    /// [`Regs::back_jumps`] when a flip last ended the ring ([`Ring::queue_flip`]). While it is the
    /// same the walker has not taken that JUMP. [`NEVER`] at first.
    wrapped: AtomicU64,
}

const NEVER: u64 = u64::MAX;

/// A context's words, but for the callback.
struct Context {
    begin: u32,
    end: u32,
    current: u32,
}

impl Context {
    fn read(w: &impl World, ctx: u32) -> Self {
        Self {
            begin: w.r32(ctx + BEGIN),
            end: w.r32(ctx + END),
            current: w.r32(ctx + CURRENT),
        }
    }
}

impl Ring {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            context: AtomicU32::new(0),
            current: AtomicU32::new(0),
            driver: AtomicU32::new(0),
            segment: AtomicU32::new(0),
            begin: AtomicU32::new(0),
            end: AtomicU32::new(0),
            waiting: AtomicU32::new(0),
            markers: Markers::new(),
            wrapped: AtomicU64::new(NEVER),
        }
    }

    /// A flip has ended the ring, and the walker is still in the part before.
    fn walker_is_a_lap_behind(&self, walker: &Regs) -> bool {
        self.wrapped.load(Relaxed) == walker.back_jumps.load(Acquire).into()
    }

    /// Makes the context a title gets from `_cellGcmInitBody`, over `size` bytes at `begin`, and
    /// stores its address at `out`. `segment` is the size asked for, used when the ring holds two.
    /// 0 when `alloc` has nothing.
    pub fn set_up(
        &self,
        w: &impl World,
        out: u32,
        begin: u32,
        size: u32,
        segment: Option<u32>,
        alloc: impl Fn(u32, u32) -> u32,
    ) -> u32 {
        let segment = segment.filter(|&s| s >= 0x1000 && s.is_multiple_of(0x1000) && size / 2 >= s);
        self.segment.store(segment.unwrap_or(0), Relaxed);
        self.wrapped.store(NEVER, Relaxed);
        if let Some(s) = segment {
            self.begin.store(begin, Relaxed);
            self.end.store(begin + size - size % s, Relaxed);
            println!(
                "[cellGcmSys] command ring 0x{begin:08X}-0x{:08X} in {} KB segments",
                begin + size - size % s,
                s / 1024
            );
        }
        let ctx = alloc(16, 16);
        if ctx == 0 {
            return 0;
        }
        let callback = alloc(8, 8);
        if callback != 0 {
            w.w32(callback, w.callback());
            w.w32(callback + 4, 0);
        }
        w.w32(ctx + BEGIN, begin);
        w.w32(ctx + END, begin + segment.unwrap_or(size) - 4);
        w.w32(ctx + CURRENT, begin);
        w.w32(ctx + CALLBACK, callback);
        if out != 0 {
            w.w32(out, ctx);
        }
        self.current.store(out, Relaxed);
        self.context.store(ctx, Release);
        ctx
    }

    /// Points the title back at our context and rewinds that. False when there is none.
    pub fn use_default(&self, w: &impl World) -> bool {
        let (ctx, out) = (self.context.load(Relaxed), self.current.load(Relaxed));
        if ctx == 0 || out == 0 {
            return false;
        }
        w.w32(ctx + CURRENT, w.r32(ctx + BEGIN));
        w.w32(out, ctx);
        true
    }

    /// There is a FIFO to walk.
    pub fn is_up(&self) -> bool {
        self.context.load(Acquire) != 0 || self.driver.load(Relaxed) != 0
    }

    /// The size of the segments `ctx` is handed out in.
    fn segments(&self, ctx: u32) -> Option<u32> {
        let size = self.segment.load(Relaxed);
        (size != 0 && ctx == self.context.load(Relaxed)).then_some(size)
    }

    /// Bytes the walker at `get` is behind `put`. When the ring has wrapped `put` is below `get`,
    /// and that is the rest of the ring and its start: nearly all of it, not nothing. 0 when they
    /// are not both in our ring (segments a title links with JUMPs).
    pub fn backlog(&self, w: &impl World, put: u32, get: u32) -> u32 {
        if put >= get {
            return put - get;
        }
        let ctx = self.context.load(Relaxed);
        if ctx == 0 {
            return 0;
        }
        // In segments the context holds only the current one.
        let (begin, end) = if self.segment.load(Relaxed) == 0 {
            (w.r32(ctx + BEGIN), w.r32(ctx + END))
        } else {
            (self.begin.load(Relaxed), self.end.load(Relaxed))
        };
        match (w.io(begin), w.io(end)) {
            (Some(b), Some(e)) if b <= put && get <= e => (e - get) + (put - b),
            _ => 0,
        }
    }

    /// The buffer-full callback: ends the ring with a JUMP to its start, moves `put` there and
    /// waits until the walker has taken the JUMP, so that the title writes over nothing unread.
    pub fn recycle(&self, w: &impl World, walker: &Regs, ctx: u32) {
        if ctx == 0 {
            return;
        }
        if let Some(size) = self.segments(ctx) {
            self.next_segment(w, walker, ctx, size);
            return;
        }
        let Context { begin, current, .. } = Context::read(w, ctx);
        if current <= begin {
            return;
        }
        let Some(io) = w.io(begin) else {
            w.w32(ctx + CURRENT, begin);
            return;
        };
        // Before `put` moves: from there on the walker may see the ring full and drained at once.
        self.waiting.fetch_add(1, AcqRel);
        // `put` at the start would end the walker's reading there, a whole ring short, if it still
        // has a flip's JUMP to take, or has read nothing since it came to the start: `get` is
        // `put` then, as if all were read. It moves on first; a title that has not moved `put`
        // since is helped.
        let short = || self.walker_is_a_lap_behind(walker) || walker.getoff.get() == io;
        if short()
            && let Some(at) = w.io(current)
        {
            before_put();
            w.w32(w.control(), at);
            // Or it comes to `put` without: a resync took it past the JUMP.
            Patience::new(walker).until(w, || !short() || walker.getoff.get() == at);
            self.wrapped.store(NEVER, Relaxed);
        }
        let jumps = walker.back_jumps.load(Relaxed);
        w.w32(current, jump(io));
        // On arm64 the walker could otherwise see the new put and read the old word.
        before_put();
        w.w32(w.control(), io);
        // "Taken" is a backward JUMP counted since. Where the walker is says nothing: it may not
        // have moved yet, and its start is where the JUMP goes.
        let waited = Patience::new(walker);
        let taken = waited.until(w, || walker.back_jumps.load(Acquire) != jumps);
        if !taken {
            static LOGS: AtomicU32 = AtomicU32::new(0);
            if first(&LOGS, 4) {
                println!(
                    "[cellGcmSys] fifo recycle: drain stalled (get=0x{:08X} begin=0x{begin:08X})",
                    walker.getoff.get()
                );
            }
        }
        w.w32(ctx + CURRENT, begin);
        // After `current`, which no longer reads full.
        self.waiting.fetch_sub(1, AcqRel);
    }

    /// The callback on a ring in segments: ends this one with a JUMP to the next, moves `put` to
    /// the JUMP so the walker can start, and waits while it is still in the next one (it is a lap
    /// behind).
    fn next_segment(&self, w: &impl World, walker: &Regs, ctx: u32, size: u32) {
        let Context { end, current, .. } = Context::read(w, ctx);
        let begin = self.begin.load(Relaxed);
        let mut next = end.wrapping_add(4);
        if next < begin || next.wrapping_add(size) > self.end.load(Relaxed) {
            next = begin;
        }
        let (Some(io), Some(io_next)) = (w.io(current), w.io(next)) else {
            return;
        };
        if current > end {
            return;
        }
        w.w32(current, jump(io_next));
        before_put();
        w.w32(w.control(), io);
        w.wake();
        let there = |get: u32| get.wrapping_sub(io_next) < size;
        if !Patience::new(walker).until(w, || !there(walker.getoff.get())) {
            static LOGS: AtomicU32 = AtomicU32::new(0);
            if first(&LOGS, 4) {
                println!(
                    "[cellGcmSys] fifo segment: walker stalled in the next segment (get=0x{:08X})",
                    walker.getoff.get()
                );
            }
        }
        // The walker's reads there came before its get left.
        fence(Acquire);
        w.w32(ctx + BEGIN, next);
        w.w32(ctx + CURRENT, next);
        w.w32(ctx + END, next + size - 4);
    }

    /// Recycles the ring the title writes to when its own callback will not, at the end of a pass.
    /// Where `put` is after that.
    ///
    /// Virtua Fighter 5's callback only prints "Command Buffer Overflow", and the title goes on
    /// writing past `end`. This is for a title seen to do that (`overran`), once the walker has
    /// read the start of the ring; near `end` is also where a title whose callback works is
    /// (Tornado Outbreak). Not while a title waits in [`Ring::recycle`], and not when the pass
    /// stopped at a flip with more behind it: that is the next frame, its references included (The
    /// Simpsons Arcade Game).
    pub fn recycle_for(
        &self,
        w: &impl World,
        walker: &Regs,
        overran: &mut bool,
        put: u32,
        at_flip: bool,
    ) -> u32 {
        let out = self.current.load(Relaxed);
        if out == 0 {
            return put;
        }
        let ctx = w.r32(out);
        if ctx == 0 || self.segments(ctx).is_some() {
            return put;
        }
        let Context {
            begin,
            end,
            current,
        } = Context::read(w, ctx);
        if self.waiting.load(Acquire) != 0 || begin == 0 || end <= begin {
            return put;
        }
        // `end` is the last word: at it the ring is full, not overrun.
        let over = current > end;
        *overran |= over;
        let Some(io) = w.io(begin) else { return put };
        // In the ring: a walker in a list the title CALLs says nothing about it.
        let get = walker.getoff.get();
        let read = if get == put {
            true
        } else {
            !at_flip && (io.saturating_add(MARGIN)..=io.saturating_add(end - begin)).contains(&get)
        };
        let full = current >= begin && current.saturating_add(SLACK) >= end;
        if !*overran || !full || !(over || read) {
            return put;
        }
        w.w32(current.min(end), jump(io));
        w.w32(ctx + CURRENT, begin);
        w.w32(w.control(), io);
        walker.getoff.set(io);
        // The walker has taken the JUMP, as far as a title waiting for that can tell.
        walker.back_jumps.fetch_add(1, Release);
        static LOGS: AtomicU32 = AtomicU32::new(0);
        if first(&LOGS, 8) {
            eprintln!(
                "[cellGcmSys] recycled the title's own ring (ctx=0x{ctx:08X} begin=0x{begin:08X} end=0x{end:08X}) -- its callback does not"
            );
        }
        io
    }

    /// Room for `bytes` at the write head of `ctx`, with a flip's slack. A segment without it is
    /// ended, as the title's own reserve would.
    fn has_room(&self, w: &impl World, walker: &Regs, ctx: u32, bytes: u32) -> bool {
        let room = |slack| {
            let c = Context::read(w, ctx);
            c.current.saturating_add(bytes + slack) <= c.end
        };
        let Some(size) = self.segments(ctx) else {
            return room(SLACK);
        };
        if !room(0) {
            self.next_segment(w, walker, ctx, size);
        }
        room(0)
    }

    /// Queues the flip to buffer `id` in the command stream of `ctx`, as libgcm does: the RSX flips
    /// once it has done all that was queued before. At the call the title has not even moved `put`
    /// past the end of its frame. False, and nothing written, when there is no room or the context
    /// is not a mapped buffer.
    pub fn queue_flip(&self, w: &impl World, walker: &Regs, ctx: u32, id: u32) -> bool {
        if ctx == 0 || !self.has_room(w, walker, ctx, 8) {
            return false;
        }
        let Context {
            begin,
            end,
            current,
        } = Context::read(w, ctx);
        if w.io(current).is_none() {
            return false;
        }
        self.markers.queue();
        w.w32(current, FLIP_MARKER | id);
        // Go back to the start here, on the title's thread, when little of the ring is left.
        // Otherwise the walker does it ([`Ring::recycle_for`]), perhaps between the title's store
        // of `current` and of `put`; the frame's last reference is then never read. Only on a ring
        // of ours: Killzone 3 flips in a buffer whose `end` moves down as it allocates from the
        // top, and it lost a frame's tail, with the release it waits for.
        let next = current + 4;
        let callback = w.r32(ctx + CALLBACK);
        let ours = callback != 0 && w.r32(callback) == w.callback();
        if ours
            && self.segment.load(Relaxed) == 0
            && !self.walker_is_a_lap_behind(walker)
            && end - next < FLIP_WRAP
            && let Some(io) = w.io(begin)
            && (io + MARGIN..=io + (end - begin)).contains(&walker.getoff.get())
        {
            // The walker's reads of what the title writes over came before its get.
            fence(Acquire);
            self.wrapped
                .store(walker.back_jumps.load(Relaxed).into(), Relaxed);
            w.w32(next, jump(io));
            w.w32(ctx + CURRENT, begin);
        } else {
            w.w32(ctx + CURRENT, next);
        }
        true
    }

    /// The same, once the label `offset` bytes into the label window holds `value`: a semaphore
    /// ACQUIRE before the flip.
    pub fn queue_flip_after(
        &self,
        w: &impl World,
        walker: &Regs,
        ctx: u32,
        id: u32,
        (offset, value): (u32, u32),
    ) -> bool {
        if ctx == 0 || !self.has_room(w, walker, ctx, 16 + 8) {
            return false;
        }
        let at = w.r32(ctx + CURRENT);
        if w.io(at).is_none() {
            return false;
        }
        for (ea, v) in (at..)
            .step_by(4)
            .zip([0x0004_0064, offset, 0x0004_0068, value])
        {
            w.w32(ea, v);
        }
        w.w32(ctx + CURRENT, at + 16);
        let queued = self.queue_flip(w, walker, ctx, id);
        if !queued {
            w.w32(ctx + CURRENT, at);
        }
        queued
    }

    /// Writes a method with one word of data into `ctx`, asking its callback for room as the
    /// title's own code does (`full`: whether the title's callback made some). False when there is
    /// none, or the context is not a mapped buffer.
    pub fn write_method(
        &self,
        w: &impl World,
        walker: &Regs,
        ctx: u32,
        (method, data): (u32, u32),
        full: impl FnOnce(u32),
    ) -> bool {
        if ctx == 0 {
            return false;
        }
        let room = || {
            let c = Context::read(w, ctx);
            (c.current.saturating_add(8) <= c.end).then_some(c.current)
        };
        let at = room().or_else(|| {
            let callback = w.r32(ctx + CALLBACK);
            if callback != 0 && w.r32(callback) == w.callback() {
                self.recycle(w, walker, ctx);
            } else if callback != 0 {
                full(callback);
            }
            room()
        });
        let Some(at) = at.filter(|&at| w.io(at).is_some()) else {
            return false;
        };
        w.w32(at, 1 << 18 | method);
        w.w32(at + 4, data);
        w.w32(ctx + CURRENT, at + 8);
        true
    }
}

impl Default for Ring {
    fn default() -> Self {
        Self::new()
    }
}

/// A title's wait for the walker. It ends when the walker has not moved for [`STALLED`], not after
/// a time: God of War HD fills 3 MB with small frames at boot, which take the draw engine tens of
/// seconds, and lost them after 2 s.
struct Patience<'a> {
    walker: &'a Regs,
}

impl<'a> Patience<'a> {
    const fn new(walker: &'a Regs) -> Self {
        Self { walker }
    }

    fn until(&self, w: &impl World, done: impl Fn() -> bool) -> bool {
        let (mut get, mut idle) = (self.walker.getoff.get(), 0);
        for _ in 0..LONGEST {
            if done() {
                return true;
            }
            if idle >= STALLED {
                return false;
            }
            w.sleep(1);
            let now = self.walker.getoff.get();
            idle = if now == get { idle + 1 } else { 0 };
            get = now;
        }
        done()
    }
}
