//! The single-producer, single-consumer command ring between the render thread and the
//! backend worker.
//!
//! Records are variable-sized and 16-byte aligned: an 8-byte header (op, whole size) and a
//! body, then any small payloads inline. A payload over [`BIG`] goes in a heap block the
//! record points to, freed by the consumer. A record never wraps: when the end of the ring is
//! nearer than the record, a pad record fills the rest of the lap.
//!
//! Positions are monotonic byte counts, each on its own cache line. Both sides publish in
//! batches (the producer every [`PUB_CMDS`] commands or [`PUB_BYTES`] bytes and at each
//! present, the consumer every [`R_BATCH`] bytes and when it catches up), because a shared
//! line bounced per command cost more than the commands.
//!
//! Waking: each side sleeps on a condition variable only after announcing it (the worker's
//! `idle` flag, the producer's `waiting` flag) with a sequentially consistent store, and the
//! other side checks the flag with a sequentially consistent load after its own store of the
//! position. So at least one of the two sees the other: the sleeper sees the new position, or
//! the waker sees the flag and notifies under the lock. No wake is lost and no wait needs a
//! timeout, and neither side touches the lock while the other is awake.

use std::alloc::{Layout, alloc, dealloc};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering::*};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// Payloads above this live in a heap block.
pub const BIG: usize = 256 << 10;
/// The producer publishes after this many commands...
pub const PUB_CMDS: u32 = 48;
/// ...or this many bytes.
pub const PUB_BYTES: u64 = 64 << 10;
/// The consumer publishes its position after this many bytes.
pub const R_BATCH: u64 = 256 << 10;
/// Record alignment.
const ALIGN: u32 = 16;
/// The header: op and the whole record's size.
pub const HDR: u32 = 8;
/// The pad record's op.
pub const OP_PAD: u32 = 1;

const fn align(n: u32) -> u32 {
    (n + ALIGN - 1) & !(ALIGN - 1)
}

#[repr(align(64))]
pub struct Line<T>(T);

impl<T> std::ops::Deref for Line<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

/// The main run loop on iOS, for the render thread's long waits ([`Producer::wait`]).
#[cfg(target_os = "ios")]
mod ios_main {
    use std::ffi::c_void;
    use std::time::Duration;

    /// How long a wait goes before the run loop gets a turn: far above a frame's wait, so a
    /// running game never turns it here.
    pub const SLICE: Duration = Duration::from_millis(50);

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFRunLoopDefaultMode: *const c_void;
        fn CFRunLoopRunInMode(mode: *const c_void, seconds: f64, return_after_source: u8) -> i32;
    }

    pub fn on_main_thread() -> bool {
        // SAFETY: no arguments; 1 on the process's main thread.
        unsafe { libc::pthread_main_np() == 1 }
    }

    /// Runs the main run loop's pending sources once, without blocking.
    pub fn turn_run_loop() {
        // SAFETY: CoreFoundation's own mode constant, on the main thread (the caller checks).
        unsafe { CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.0, 0) };
    }
}

/// What both sides share.
pub struct Shared {
    buf: *mut u8,
    size: u64,
    /// Published write position (producer stores, consumer loads).
    w: Line<AtomicU64>,
    /// Published read position (consumer stores, producer loads).
    r: Line<AtomicU64>,
    /// The consumer sleeps (or is about to): the producer must notify `work`.
    idle: Line<AtomicBool>,
    /// The producer sleeps (or is about to) on `room`: the consumer must notify it.
    waiting: Line<AtomicBool>,
    /// Presents queued and not yet replayed.
    pub presents: Line<AtomicI32>,
    quit: AtomicBool,
    lock: Mutex<()>,
    work: Condvar,
    room: Condvar,
}

// SAFETY: the buffer is written only by the one Producer in [w published, r + size) and read
// only by the one Consumer in [r, w published), the positions handing each byte over with
// release/acquire (or stronger) ordering; everything else is atomics and a mutex.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

impl Shared {
    /// A ring of `size` bytes (a power of two, at least 64 KiB), or `None` without the memory.
    pub fn new(size: u32) -> Option<Self> {
        debug_assert!(size.is_power_of_two() && size >= 64 << 10);
        let layout = Layout::from_size_align(size as usize, 64).ok()?;
        // SAFETY: a non-zero size.
        let buf = unsafe { alloc(layout) };
        (!buf.is_null()).then(|| Self {
            buf,
            size: u64::from(size),
            w: Line(AtomicU64::new(0)),
            r: Line(AtomicU64::new(0)),
            idle: Line(AtomicBool::new(false)),
            waiting: Line(AtomicBool::new(false)),
            presents: Line(AtomicI32::new(0)),
            quit: AtomicBool::new(false),
            lock: Mutex::new(()),
            work: Condvar::new(),
            room: Condvar::new(),
        })
    }

    fn guard(&self) -> MutexGuard<'_, ()> {
        self.lock.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The two halves. Call once.
    pub const fn split(&self) -> (Producer<'_>, Consumer<'_>) {
        (
            Producer {
                sh: self,
                wl: 0,
                r_seen: 0,
                unpub: 0,
                pub_cmds: PUB_CMDS,
                before: None,
                room_waits: 0,
                room_us: 0,
            },
            Consumer {
                sh: self,
                r: 0,
                r_pub: 0,
                w: 0,
            },
        )
    }

    /// Tell the consumer to stop once the ring is empty.
    #[cold]
    pub fn quit(&self, on: bool) {
        self.quit.store(on, SeqCst);
        let _g = self.guard();
        self.work.notify_all();
    }

    /// Something the producer may wait for changed: wake it if it waits.
    fn wake_producer(&self) {
        if self.waiting.load(SeqCst) {
            let _g = self.guard();
            self.room.notify_all();
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout.
        unsafe {
            dealloc(
                self.buf,
                Layout::from_size_align_unchecked(self.size as usize, 64),
            )
        };
    }
}

/// A payload of a record: inline at `off` bytes into it, or in a heap block.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Blob {
    off: u32,
    len: u32,
    heap: *mut u8,
}

impl Blob {
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// The payload's size in bytes.
    #[must_use]
    pub const fn len(self) -> u32 {
        self.len
    }

    /// The heap block, owned, if the payload is in one (the consumer, instead of [`Self::free`]).
    pub fn take(self) -> Option<Box<[u8]>> {
        // SAFETY: as in `free`; taken instead of freed, once.
        (!self.heap.is_null()).then(|| unsafe {
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                self.heap,
                self.len as usize,
            ))
        })
    }

    /// Free the heap block, if any (the consumer, once the call is made).
    pub fn free(self) {
        if !self.heap.is_null() {
            // SAFETY: made by `Box::<[u8]>::into_raw` of `len` bytes in `Producer::push`, and
            // freed once: each record is replayed once.
            drop(unsafe {
                Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                    self.heap,
                    self.len as usize,
                ))
            });
        }
    }
}

/// The render thread's half.
pub struct Producer<'a> {
    sh: &'a Shared,
    /// Written, maybe not yet published.
    wl: u64,
    /// The last read position seen.
    r_seen: u64,
    /// Commands since the last publish.
    unpub: u32,
    /// Publish after this many commands ([`PUB_CMDS`]; `APH_PX_PUB_CMDS` on Android).
    pub_cmds: u32,
    /// Called before each publish: another queue whose entries the consumer waits for at records
    /// of this one publishes there first.
    pub before: Option<fn()>,
    /// Waits for room, and their microseconds (counted when the caller asks).
    pub room_waits: u64,
    pub room_us: u64,
}

impl Producer<'_> {
    /// Publish every `n` commands (1 to 4096; others keep the default). Each hand-off to an
    /// idle worker is a wake, so fewer, larger hand-offs trade wakes for a little latency.
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    pub fn set_pub_cmds(&mut self, n: u32) {
        if (1..=4096).contains(&n) {
            self.pub_cmds = n;
        }
    }

    /// Hand everything written so far to the consumer.
    pub fn publish(&mut self) {
        if let Some(f) = self.before {
            f();
        }
        self.unpub = 0;
        if self.sh.w.load(Relaxed) == self.wl {
            return;
        }
        self.sh.w.store(self.wl, SeqCst);
        if self.sh.idle.load(SeqCst) {
            let _g = self.sh.guard();
            self.sh.work.notify_one();
        }
    }

    /// Sleep until `done` holds (checked under the lock), announcing it to the consumer.
    #[cold]
    fn wait(&self, done: impl Fn(&Shared) -> bool) {
        let mut g = self.sh.guard();
        self.sh.waiting.store(true, SeqCst);
        while !done(self.sh) {
            #[cfg(target_os = "ios")]
            if ios_main::on_main_thread() {
                // iOS: the render thread is the app's main thread, and while the worker is
                // held (the app went inactive and its GPU work waits for it to come back) only
                // the main run loop hears the app return. Keep it turning on a long wait.
                let (back, timed_out) = self
                    .sh
                    .room
                    .wait_timeout(g, ios_main::SLICE)
                    .unwrap_or_else(PoisonError::into_inner);
                g = back;
                if timed_out.timed_out() && !done(self.sh) {
                    drop(g);
                    ios_main::turn_run_loop();
                    g = self.sh.guard();
                }
                continue;
            }
            g = self.sh.room.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
        self.sh.waiting.store(false, Relaxed);
    }

    /// Room for `n` contiguous bytes at the write position (a pad record first if the ring
    /// end is nearer); where to write.
    fn reserve(&mut self, n: u32, timed: bool) -> *mut u8 {
        let size = self.sh.size;
        loop {
            let w = self.wl;
            let off = (w & (size - 1)) as u32;
            let tail = (size as u32) - off;
            let need = u64::from(if tail < n { tail + n } else { n });
            if size - (w - self.r_seen) < need {
                self.r_seen = self.sh.r.load(Acquire);
            }
            if size - (w - self.r_seen) >= need {
                // SAFETY: `off` is inside the buffer, and the bytes from it are the producer's.
                let at = unsafe { self.sh.buf.add(off as usize) };
                if tail < n {
                    // SAFETY: a header fits: every record and the ring are 16-byte multiples.
                    unsafe { at.cast::<[u32; 2]>().write([OP_PAD, tail]) };
                    self.wl = w + u64::from(tail);
                    continue;
                }
                return at;
            }
            self.wait_room(need, timed);
        }
    }

    #[cold]
    fn wait_room(&mut self, need: u64, timed: bool) {
        self.publish();
        let t0 = timed.then(std::time::Instant::now);
        let wl = self.wl;
        self.wait(|sh| sh.size - (wl - sh.r.load(SeqCst)) >= need);
        if let Some(t0) = t0 {
            self.room_waits += 1;
            self.room_us += t0.elapsed().as_micros() as u64;
        }
    }

    fn commit(&mut self, n: u32) {
        let published = self.sh.w.load(Relaxed);
        self.wl += u64::from(n);
        self.unpub += 1;
        if self.unpub >= self.pub_cmds || self.wl - published >= PUB_BYTES {
            self.publish();
        }
    }

    /// Append a record of `op` with body `body`, no payloads.
    #[inline]
    pub fn push<T: Copy>(&mut self, op: u32, body: T, timed: bool) {
        const { assert!(align_of::<T>() <= 8) };
        let n = align(HDR + size_of::<T>() as u32);
        let at = self.reserve(n, timed);
        // SAFETY: `n` bytes at `at` are ours; the body sits 8 bytes in, aligned for T.
        unsafe {
            at.cast::<[u32; 2]>().write([op, n]);
            at.add(HDR as usize).cast::<T>().write(body);
        }
        self.commit(n);
    }

    /// Append a record of `op` whose body `make` builds from the descriptors of `datas`,
    /// copied in (inline up to [`BIG`] bytes each, else in a heap block). An empty slice is
    /// no payload: the consumer gets a null pointer for it.
    #[inline]
    pub fn push_with<T: Copy, const N: usize>(
        &mut self,
        op: u32,
        datas: [&[u8]; N],
        make: impl FnOnce([Blob; N]) -> T,
        timed: bool,
    ) {
        const { assert!(align_of::<T>() <= 8) };
        let mut n = align(HDR + size_of::<T>() as u32);
        let blobs = datas.map(|d| {
            let len = d.len() as u32;
            if d.is_empty() {
                Blob {
                    off: 0,
                    len: 0,
                    heap: std::ptr::null_mut(),
                }
            } else if d.len() > BIG {
                Self::big(d)
            } else {
                let off = n;
                n = align(n + len);
                Blob {
                    off,
                    len,
                    heap: std::ptr::null_mut(),
                }
            }
        });
        let at = self.reserve(n, timed);
        // SAFETY: `n` bytes at `at` are ours: the header, the body 8 bytes in (aligned for
        // T), and each inline payload at its offset, all inside the record.
        unsafe {
            at.cast::<[u32; 2]>().write([op, n]);
            for (d, b) in datas.iter().zip(&blobs) {
                if b.heap.is_null() && b.len != 0 {
                    std::ptr::copy_nonoverlapping(d.as_ptr(), at.add(b.off as usize), d.len());
                }
            }
            at.add(HDR as usize).cast::<T>().write(make(blobs));
        }
        self.commit(n);
    }

    #[cold]
    fn big(d: &[u8]) -> Blob {
        let heap = Box::into_raw(Box::<[u8]>::from(d)).cast::<u8>();
        Blob {
            off: 0,
            len: d.len() as u32,
            heap,
        }
    }

    /// Bytes written so far (published or not).
    #[cfg(test)]
    pub const fn written(&self) -> u64 {
        self.wl
    }

    /// Publish and wait until the consumer has replayed everything and sleeps.
    #[cold]
    pub fn sync(&mut self) {
        self.publish();
        let wl = self.wl;
        self.wait(|sh| sh.r.load(SeqCst) == wl && sh.idle.load(SeqCst));
    }

    /// Whether the consumer has yet to finish something written.
    #[inline]
    pub fn busy(&mut self) -> bool {
        if self.r_seen != self.wl {
            self.r_seen = self.sh.r.load(Acquire);
        }
        self.r_seen != self.wl
    }

    /// Bytes free, at least.
    pub fn room(&mut self) -> u64 {
        if self.wl - self.r_seen > self.sh.size / 2 {
            self.r_seen = self.sh.r.load(Acquire);
        }
        self.sh.size - (self.wl - self.r_seen)
    }

    /// Publish and wait until the consumer is through with everything, spinning up to `spin` pauses
    /// before it sleeps. Unlike [`Self::sync`] the consumer may still be awake.
    #[cold]
    pub fn drained(&mut self, spin: u32) {
        self.publish();
        for _ in 0..spin {
            if !self.busy() {
                return;
            }
            std::hint::spin_loop();
        }
        let wl = self.wl;
        self.wait(|sh| sh.r.load(SeqCst) == wl);
        self.r_seen = wl;
    }

    /// Wait while more than `max` presents are queued.
    #[cold]
    pub fn throttle(&self, max: i32) {
        self.wait(|sh| sh.presents.load(SeqCst) <= max);
    }

    /// The consumer is asleep (or about to be): a sync would not wait for a replay.
    pub fn quit_and_wake(&self) {
        self.sh.quit(true);
    }
}

/// One record in the ring, borrowed while the consumer replays it.
#[derive(Clone, Copy)]
pub struct Rec {
    at: *const u8,
    pub op: u32,
    pub bytes: u32,
}

impl Rec {
    /// The body as a `T`.
    ///
    /// # Safety
    ///
    /// The record was pushed with a body of type `T`.
    pub const unsafe fn body<T: Copy>(&self) -> T {
        // SAFETY: the caller's type; 8 bytes in, aligned for it (see `push`).
        unsafe { self.at.add(HDR as usize).cast::<T>().read() }
    }

    /// Where `b`'s bytes are, or null for an empty payload.
    pub const fn ptr(&self, b: Blob) -> *const u8 {
        if b.len == 0 {
            std::ptr::null()
        } else if !b.heap.is_null() {
            b.heap
        } else {
            // SAFETY: an inline payload lies inside this record.
            unsafe { self.at.add(b.off as usize) }
        }
    }
}

/// How long an idle consumer naps before it looks again: the most a producer that begins to wait for it
/// loses. 60 us saved half as much, 300 and 600 no more. Windows' timers are too coarse for it.
const NAP: Duration = Duration::from_micros(150);
/// Naps with nothing new before it sleeps until it is woken.
const NAPS: u32 = 3;

/// The worker's half.
pub struct Consumer<'a> {
    sh: &'a Shared,
    r: u64,
    r_pub: u64,
    w: u64,
}

// SAFETY: a Consumer moves to the worker thread once; the Shared it borrows is Sync.
unsafe impl Send for Consumer<'_> {}

impl Consumer<'_> {
    /// The next record, without waiting.
    #[inline]
    pub fn peek(&mut self) -> Option<Rec> {
        if self.r == self.w {
            self.w = self.sh.w.load(Acquire);
            if self.r == self.w {
                return None;
            }
        }
        let at = self
            .sh
            .buf
            .wrapping_add((self.r & (self.sh.size - 1)) as usize);
        // SAFETY: published bytes in [r, w): a whole record starts at r.
        let [op, bytes] = unsafe { at.cast::<[u32; 2]>().read() };
        Some(Rec { at, op, bytes })
    }

    /// Done with the record just peeked.
    #[inline]
    pub fn advance(&mut self, rec: Rec) {
        self.r += u64::from(rec.bytes);
        if self.r - self.r_pub >= R_BATCH {
            self.publish();
        }
    }

    /// Where the record being replayed ends, and whether more is published after it.
    pub fn more_behind(&self, rec: Rec) -> bool {
        self.sh.w.load(Acquire) > self.r + u64::from(rec.bytes)
    }

    fn publish(&mut self) {
        self.sh.r.store(self.r, SeqCst);
        self.r_pub = self.r;
        self.sh.wake_producer();
    }

    /// A present was replayed: one less queued.
    pub fn presented(&self) {
        self.sh.presents.fetch_sub(1, SeqCst);
        self.sh.wake_producer();
    }

    /// Nothing to replay: publish the position, then nap up to [`NAPS`] times, or on Windows spin up to
    /// `spin` pauses, for more; then sleep until there is. False once told to quit with the ring empty.
    ///
    /// A consumer faster than the producer runs out many times a frame. Asleep, it costs the producer a
    /// lock and a wake at its next batch, and itself a wait for that lock; a nap ends by itself with more
    /// batches there, and the producer never knew.
    #[cold]
    pub fn idle(&mut self, spin: u32) -> bool {
        if self.r_pub != self.r {
            self.publish();
        }
        for _ in 0..if cfg!(windows) { spin } else { NAPS } {
            if cfg!(windows) {
                std::hint::spin_loop();
            } else if self.sh.waiting.load(SeqCst) || self.sh.quit.load(SeqCst) {
                // One that waits for the ring to be empty waits for `idle` below, too.
                break;
            } else {
                std::thread::sleep(NAP);
            }
            if self.sh.w.load(Acquire) != self.r {
                return true;
            }
        }
        let mut g = self.sh.guard();
        self.sh.idle.store(true, SeqCst);
        self.sh.room.notify_all(); // a sync may be waiting for this
        while self.sh.w.load(SeqCst) == self.r && !self.sh.quit.load(SeqCst) {
            g = self.sh.work.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
        self.sh.idle.store(false, Release);
        drop(g);
        !(self.sh.quit.load(SeqCst) && self.sh.w.load(SeqCst) == self.r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drain(c: &mut Consumer<'_>, out: &mut Vec<(u32, Vec<u8>)>) {
        while let Some(rec) = c.peek() {
            if rec.op != OP_PAD {
                // SAFETY: the tests push Blob bodies.
                let b: Blob = unsafe { rec.body() };
                let p = rec.ptr(b);
                let v = if p.is_null() {
                    Vec::new()
                } else {
                    // SAFETY: the payload's bytes.
                    unsafe { std::slice::from_raw_parts(p, b.len() as usize) }.to_vec()
                };
                b.free();
                out.push((rec.op, v));
            }
            c.advance(rec);
        }
        c.publish();
    }

    /// A consumer that naps is in nobody's way: each sync ends, and nothing is lost or replayed twice.
    #[test]
    fn a_nap_loses_nothing_and_ends_for_a_sync() {
        let sh = Shared::new(64 << 10).unwrap();
        let (mut p, mut c) = sh.split();
        std::thread::scope(|s| {
            let all = s.spawn(move || {
                let mut out = Vec::new();
                while {
                    drain(&mut c, &mut out);
                    c.idle(0)
                } {}
                out
            });
            for i in 0..200u32 {
                p.push_with(10 + i, [&i.to_ne_bytes()], |[b]| b, false);
                p.publish();
                // Before, during and after its naps.
                std::thread::sleep(Duration::from_micros(u64::from(i % 8) * 90));
                if i % 5 == 0 {
                    p.sync();
                }
            }
            p.quit_and_wake();
            assert!(all.join().unwrap().iter().map(|r| r.0).eq(10..210));
        });
    }

    /// `drained` comes back once the consumer is through with the last record, not when it has
    /// taken it.
    #[test]
    fn drained_waits_for_the_last_record_to_be_done() {
        use std::sync::atomic::AtomicU32;
        let sh = Shared::new(64 << 10).unwrap();
        let (mut p, mut c) = sh.split();
        let done = AtomicU32::new(0);
        std::thread::scope(|s| {
            s.spawn(|| {
                loop {
                    let Some(r) = c.peek() else {
                        if c.idle(100) {
                            continue;
                        }
                        return;
                    };
                    if r.op != OP_PAD {
                        std::thread::sleep(Duration::from_micros(50));
                        done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    c.advance(r);
                }
            });
            let mut n = 0;
            for round in 0..200u32 {
                for _ in 0..round % 7 {
                    p.push(100, round, false);
                    n += 1;
                }
                p.drained(if round % 2 == 0 { 0 } else { 10_000 });
                assert!(!p.busy());
                assert_eq!(done.load(std::sync::atomic::Ordering::Relaxed), n);
            }
            p.quit_and_wake();
        });
    }

    #[test]
    fn wraps_with_pad_and_keeps_order() {
        let sh = Shared::new(64 << 10).unwrap();
        let (mut p, mut c) = sh.split();
        let mut got = Vec::new();
        let mut want = Vec::new();
        // Odd sizes over several laps, draining as it goes.
        for i in 0..2000u32 {
            let len = (i * 37 % 3000) as usize;
            let data: Vec<u8> = (0..len).map(|k| (k as u32 ^ i) as u8).collect();
            p.push_with(100 + i % 7, [&data], |[b]| b, false);
            want.push((100 + i % 7, data));
            if i % 5 == 0 {
                p.publish();
                drain(&mut c, &mut got);
            }
        }
        p.publish();
        drain(&mut c, &mut got);
        assert!(p.written() > 3 * (64 << 10), "several laps");
        assert_eq!(got, want);
    }

    #[test]
    fn big_payload_goes_to_heap() {
        let sh = Shared::new(64 << 10).unwrap();
        let (mut p, mut c) = sh.split();
        let big = vec![7u8; BIG + 1];
        p.push_with(9, [&big, &[1, 2, 3]], |b| b, false);
        p.publish();
        let rec = c.peek().unwrap();
        assert_eq!(
            rec.bytes, 64,
            "header and two descriptors, then three inline bytes"
        );
        // SAFETY: pushed as [Blob; 2].
        let [h, s]: [Blob; 2] = unsafe { rec.body() };
        assert!(!h.heap.is_null());
        // SAFETY: the payloads' bytes.
        unsafe {
            assert_eq!(
                std::slice::from_raw_parts(rec.ptr(h), h.len() as usize),
                &big[..]
            );
            assert_eq!(std::slice::from_raw_parts(rec.ptr(s), 3), &[1, 2, 3]);
        }
        h.free();
        c.advance(rec);
        assert!(c.peek().is_none());
    }

    #[test]
    fn full_ring_waits_and_idle_wakes() {
        let sh = Shared::new(64 << 10).unwrap();
        let (mut p, mut c) = sh.split();
        let n = 20_000u32;
        std::thread::scope(|s| {
            let worker = s.spawn(move || {
                let mut sum = 0u64;
                let mut count = 0u32;
                loop {
                    match c.peek() {
                        Some(rec) => {
                            if rec.op != OP_PAD {
                                // SAFETY: pushed as u64 bodies or [Blob; 1].
                                if rec.op == 2 {
                                    sum += unsafe { rec.body::<u64>() };
                                } else {
                                    let [b]: [Blob; 1] = unsafe { rec.body() };
                                    b.free();
                                }
                                count += 1;
                            }
                            c.advance(rec);
                        }
                        // Sleep at once, so every gap exercises the wake.
                        None if !c.idle(0) => return (sum, count),
                        None => {}
                    }
                }
            });
            let filler = vec![0u8; 3000];
            for i in 0..n {
                if i % 2 == 0 {
                    p.push(2, u64::from(i), true);
                } else {
                    p.push_with(3, [&filler], |b| b, true);
                }
                if i % 1000 == 0 {
                    p.sync(); // the worker drains and sleeps
                }
            }
            p.sync();
            assert!(p.room_waits > 0, "the producer outran a 64 KiB ring");
            p.quit_and_wake();
            let (sum, count) = worker.join().unwrap();
            assert_eq!(count, n);
            assert_eq!(sum, (0..n).step_by(2).map(u64::from).sum::<u64>());
        });
    }

    #[test]
    fn throttle_waits_for_presents() {
        let sh = Shared::new(64 << 10).unwrap();
        let (mut p, mut c) = sh.split();
        std::thread::scope(|s| {
            for _ in 0..3 {
                sh.presents.fetch_add(1, SeqCst);
                p.push(5, 0u32, false);
            }
            p.publish();
            s.spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                let rec = c.peek().unwrap();
                c.advance(rec);
                c.presented();
            });
            p.throttle(2);
            assert_eq!(sh.presents.load(SeqCst), 2);
        });
    }
}
