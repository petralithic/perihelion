//! Running the program of an lv2 SPU thread on a host thread.
//!
//! lv2 (`lv2/spu_group.rs`) keeps the thread groups, their events and who may start or free what.
//! This module owns what one SPU thread runs in: a [`Context`] with its registers, channels and
//! 256 KB local store. It lays the thread's image into the local store, sets the registers a new
//! thread starts with, runs the program until the SPU stops and says what that stop meant.
//!
//! The dispatcher, the channels a running program reads and the interpreter are still C
//! (`runtime/spu/spu_channels.c`, `spu_interp.c`). A test build links none of it: there a
//! program is a Rust function (`engine` below).

use std::ffi::c_int;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicI32, Ordering};

use super::ls::LS_SIZE;
use super::mfc::ctx::{Channel, SpuCtx};
use crate::hle::guest;

const LS_MASK: u32 = LS_SIZE as u32 - 1;
const STATUS_STOPPED: u32 = 0;
const STATUS_RUNNING: u32 = 1;
const STATUS_STOPPED_BY_STOP: u32 = 2;
/// `stop 0x102`: `sys_spu_thread_exit`, the thread's status in the outbound mailbox.
const STOP_THREAD_EXIT: u32 = 0x102;
/// `stop 0x101`: `sys_spu_thread_group_exit`, the group's status in the outbound mailbox.
const STOP_GROUP_EXIT: u32 = 0x101;
/// The words a PPU can leave in an SPU's mailbox.
const MAILBOX_DEPTH: usize = 4;

/// A lifted SPU function.
pub type SpuFn = unsafe extern "C" fn(*mut SpuCtx);

/// `spu_context_init`: zeroes the context, points `ls` at its own store, sets the id.
pub fn reset(ctx: &mut SpuCtx, spu_id: u32) {
    // SAFETY: every field of the mirror is valid as zeroes (integers, raw pointers, atomics).
    unsafe { std::ptr::write_bytes(std::ptr::from_mut(ctx), 0, 1) };
    ctx.ls = ctx.ls_store.as_mut_ptr();
    ctx.spu_id = spu_id;
    ctx.status = STATUS_STOPPED;
}

/// A `sys_spu_segment`: what one piece of an image puts in local store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    /// 1 copies `size` bytes from guest `src`, 2 fills with the low byte of `src`, 4 is
    /// information only.
    pub kind: u32,
    pub ls: u32,
    pub size: u32,
    pub src: u32,
}

/// What a thread starts with.
#[derive(Clone, Copy, Debug)]
pub struct Start<'a> {
    pub tid: u32,
    pub group: u32,
    /// The entry point, in local store.
    pub entry: u32,
    /// The registry's number for the lifted image, from its bytes; 0 asks the entry point.
    pub image_id: c_int,
    pub args: [u64; 4],
    pub segments: &'a [Segment],
}

/// How a program is run.
#[derive(Clone, Copy, Debug)]
pub enum Engine {
    /// Lifted code, found by the program counter.
    Dispatch,
    /// The lifted function registered for the image.
    Entry(SpuFn),
    /// The interpreter, on the code in local store.
    Interpret,
}

/// How a program stopped, as the thread group needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Exit(i32),
    GroupExit(i32),
    /// Outside the documented ways to exit, or stopped from outside.
    Fault,
}

/// One SPU thread's registers, channels and local store. The thread that runs the program owns
/// all of it but the channels, the stop request and the bytes of the local store, which lv2 calls
/// on other threads reach through the methods here.
pub struct Context(NonNull<SpuCtx>);

// SAFETY: see the type: what other threads reach is atomic, under a channel's own lock, or the
// local store, which the hardware shares the same way.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: made by `new`; the last owner is gone, and `run` took the context off the C
        // side's lists when the program ended.
        drop(unsafe { Box::from_raw(self.0.as_ptr()) });
    }
}

impl Default for Context {
    fn default() -> Self {
        Self::new()
    }
}

impl Context {
    #[must_use]
    pub fn new() -> Self {
        // SAFETY: every field of the mirror is valid as zeroes (integers, raw pointers, atomics).
        let ctx: Box<SpuCtx> = unsafe { Box::new_zeroed().assume_init() };
        let this = Self(NonNull::from(Box::leak(ctx)));
        // SAFETY: just made, and nobody else has it.
        unsafe { (*this.ptr()).ls = (&raw mut (*this.ptr()).ls_store).cast() };
        this
    }

    #[must_use]
    pub const fn ptr(&self) -> *mut SpuCtx {
        self.0.as_ptr()
    }

    /// The 256 KB local store.
    #[must_use]
    pub const fn ls(&self) -> *mut u8 {
        // SAFETY: a live context; `ls` is only ever its own store.
        unsafe { (*self.ptr()).ls }
    }

    /// Bytes `at..at + N` of local store, or `None` past its end.
    #[must_use]
    pub fn read_ls<const N: usize>(&self, at: u32) -> Option<[u8; N]> {
        let at = at as usize;
        // SAFETY: in bounds; an SPU that writes it meanwhile gives old or new bytes.
        (at.checked_add(N)? <= LS_SIZE)
            .then(|| unsafe { self.ls().add(at).cast::<[u8; N]>().read_volatile() })
    }

    /// Writes local store; false past its end.
    pub fn write_ls<const N: usize>(&self, at: u32, bytes: [u8; N]) -> bool {
        let fits = (at as usize)
            .checked_add(N)
            .is_some_and(|end| end <= LS_SIZE);
        if fits {
            // SAFETY: as `read_ls`.
            unsafe {
                self.ls()
                    .add(at as usize)
                    .cast::<[u8; N]>()
                    .write_volatile(bytes);
            }
        }
        fits
    }

    /// Puts a word in the SPU's inbound mailbox and wakes it; false when four wait already.
    #[must_use]
    pub fn mail(&self, v: u32) -> bool {
        // SAFETY: a live context.
        let taken = unsafe { Channel::push(&raw mut (*self.ptr()).ch_in_mbox, v, MAILBOX_DEPTH) };
        // When it is full, too: only the SPU can make room.
        self.wake();
        taken
    }

    /// Takes the words the SPU has not read.
    #[must_use]
    pub fn unread(&self) -> Vec<u32> {
        // SAFETY: a live context.
        unsafe { Channel::take_all(&raw mut (*self.ptr()).ch_in_mbox) }
    }

    /// How many words the SPU has not read.
    #[must_use]
    pub fn waiting(&self) -> usize {
        // SAFETY: a live context.
        unsafe { Channel::len(&raw mut (*self.ptr()).ch_in_mbox) }
    }

    /// Writes signal notification register `n` (0 or 1) and wakes the SPU. In OR mode the bits
    /// join those not read yet.
    pub fn signal(&self, n: usize, v: u32, or: bool) {
        // SAFETY: a live context.
        unsafe {
            Channel::set(&raw mut (*self.ptr()).ch_sig_notify[n], |waiting| {
                v | waiting.filter(|_| or).unwrap_or(0)
            });
        }
        self.wake();
    }

    /// Asks the program to stop. It does at its next channel access, waiting ones included.
    pub fn stop(&self) {
        // SAFETY: a live context; C reads the field as a volatile int.
        unsafe { AtomicI32::from_ptr(&raw mut (*self.ptr()).stop_request) }
            .store(1, Ordering::SeqCst);
        self.wake();
    }

    #[must_use]
    pub fn stopping(&self) -> bool {
        // SAFETY: as `stop`.
        unsafe { AtomicI32::from_ptr(&raw mut (*self.ptr()).stop_request) }.load(Ordering::SeqCst)
            != 0
    }

    fn wake(&self) {
        // SAFETY: a live context. The wake orders itself after the write it announces.
        unsafe { engine::spu_ch_wake(self.ptr().cast()) };
    }

    /// Zeroes everything but the local store.
    ///
    /// # Safety
    /// No program runs on the context.
    unsafe fn clear_registers(&self) {
        let ctx = self.ptr();
        // SAFETY: the caller's contract; every field is valid as zeroes.
        unsafe {
            let start = std::mem::offset_of!(SpuCtx, ls_store);
            let end = start + LS_SIZE;
            ctx.cast::<u8>().write_bytes(0, start);
            ctx.cast::<u8>()
                .add(end)
                .write_bytes(0, size_of::<SpuCtx>() - end);
            (*ctx).ls = (&raw mut (*ctx).ls_store).cast();
            (*ctx).status = STATUS_STOPPED;
        }
    }

    /// Brings the context to the state lv2 hands a new SPU thread: an empty local store with the
    /// image in it, the arguments in r3 to r6, the program counter at the entry.
    ///
    /// # Safety
    /// No program runs on the context.
    pub unsafe fn set_up(&self, s: &Start) {
        let ctx = self.ptr();
        // SAFETY: the caller's contract.
        unsafe {
            self.clear_registers();
            self.ls().write_bytes(0, LS_SIZE);
            self.deploy(s.segments);
            (*ctx).spu_id = s.tid;
            (*ctx).spu_group_id = s.group;
            (*ctx).pc = s.entry & LS_MASK;
            // Start in the image the bytes name. The entry point's is a guess: SPU programs all
            // start near the same addresses, so two can have code at one entry.
            let image = if s.image_id > 0 {
                s.image_id
            } else {
                engine::spu_image_of_function((*ctx).pc)
            };
            (*ctx).image_id = image.max(0);
            // Each argument in the preferred doubleword. r1 stays 0: an image's own start-up
            // code sets its stack up, and lv2 does not.
            for (n, a) in s.args.iter().enumerate() {
                (*ctx).gpr[3 + n] = [(a >> 32) as u32, *a as u32, 0, 0];
            }
        }
    }

    /// As [`Self::set_up`] for a program run by its registered function or the interpreter: the
    /// local store keeps what an earlier run left there, r1 is a stack at its top, and an
    /// argument's low word comes first, where that code looks for an address.
    ///
    /// # Safety
    /// No program runs on the context.
    pub unsafe fn set_up_worker(&self, s: &Start) {
        let ctx = self.ptr();
        // SAFETY: the caller's contract.
        unsafe {
            self.clear_registers();
            self.deploy(s.segments);
            (*ctx).spu_id = s.tid;
            (*ctx).spu_group_id = s.group;
            (*ctx).pc = s.entry & LS_MASK;
            (*ctx).image_id = s.image_id;
            (*ctx).gpr[1][0] = LS_SIZE as u32 - 0x10;
            for (n, a) in s.args.iter().enumerate() {
                (*ctx).gpr[3 + n] = [*a as u32, (a >> 32) as u32, 0, 0];
            }
        }
    }

    /// Lays an image's segments into local store.
    ///
    /// # Safety
    /// No program runs on the context.
    unsafe fn deploy(&self, segments: &[Segment]) {
        // SAFETY: the caller's contract: nothing else uses the store.
        deploy(unsafe { &mut *self.ls().cast::<[u8; LS_SIZE]>() }, segments);
    }

    /// Runs the program on this thread until it stops.
    ///
    /// # Safety
    /// The context is set up, and nothing else runs on it.
    pub unsafe fn run(&self, how: Engine) -> Ran {
        let ctx = self.ptr();
        // SAFETY (every block below): the caller's contract.
        unsafe { (*ctx).status = STATUS_RUNNING };
        unsafe { engine::run(ctx, how) };
        let (status, code) = unsafe { ((*ctx).status, (*ctx).stop_code) };
        let word = unsafe { Channel::pop(&raw mut (*ctx).ch_out_mbox) };
        let interrupt = unsafe { Channel::pop(&raw mut (*ctx).ch_out_intr_mbox) };
        // The run has ended: leave the observer set, then release the private engine, before a
        // restart resets the context or its last owner frees it.
        unsafe {
            engine::spu_coh_unregister(ctx);
            engine::spu_mfc_release(ctx);
        }
        Ran {
            outcome: outcome(status, code, word),
            code,
            word: word.filter(|_| interrupt.is_none()),
        }
    }
}

/// What a run left behind.
#[derive(Clone, Copy, Debug)]
pub struct Ran {
    pub outcome: Outcome,
    /// The code of the `stop` it ended on.
    pub code: u32,
    /// The word it left in the plain outbound mailbox, without raising the interrupting one.
    pub word: Option<u32>,
}

/// Copies and fills `segments` into `ls`, each cut at the store's end.
fn deploy(ls: &mut [u8; LS_SIZE], segments: &[Segment]) {
    for s in segments {
        let at = (s.ls & LS_MASK) as usize;
        let size = (s.size as usize).min(LS_SIZE - at);
        let dst = &mut ls[at..at + size];
        match s.kind {
            1 if s.src != 0 => dst.copy_from_slice(&guest::read(s.src, size as u32)),
            2 => dst.fill(s.src as u8),
            _ => {}
        }
    }
}

/// The SPU side of `sys_spu_thread_exit` writes the status to the outbound mailbox and stops with
/// 0x102 (0x101 for the group). Anything else is a fault: the thread still exits, with 0.
const fn outcome(status: u32, stop_code: u32, mbox: Option<u32>) -> Outcome {
    match (status, stop_code, mbox) {
        (STATUS_STOPPED_BY_STOP, STOP_THREAD_EXIT, Some(v)) => Outcome::Exit(v.cast_signed()),
        (STATUS_STOPPED_BY_STOP, STOP_GROUP_EXIT, Some(v)) => Outcome::GroupExit(v.cast_signed()),
        _ => Outcome::Fault,
    }
}

/// Whether there is lifted code for a program whose entry point is `entry`.
#[must_use]
pub fn available(entry: u32) -> bool {
    // SAFETY: a registry query.
    unsafe { engine::spu_have_function(entry & LS_MASK) != 0 }
}

/// Makes an SPU that reads an empty mailbox or signal register sleep, for the whole process: a
/// program that lives between the PPU's commands needs it.
pub fn block_on_empty_channels() {
    engine::block_on_empty_channels();
}

#[cfg(not(test))]
mod engine {
    use super::{AtomicI32, Engine, Ordering, SpuCtx, SpuFn, c_int};

    unsafe extern "C" {
        // spu_channels.c, spu_coherency.c, spu_interp.c.
        pub fn spu_have_function(addr: u32) -> c_int;
        pub fn spu_image_of_function(addr: u32) -> c_int;
        pub fn spu_coh_unregister(ctx: *mut SpuCtx);
        pub fn spu_mfc_release(ctx: *mut SpuCtx);
        pub fn spu_ch_wake(ctx: *mut std::ffi::c_void);
        fn spu_indirect_branch(ctx: *mut SpuCtx);
        fn spu_run_with_halt(entry: SpuFn, ctx: *mut SpuCtx) -> c_int;
        fn spu_interp_run(ctx: *mut SpuCtx, entry: u32) -> u32;
        static g_spu_force_ch_block: AtomicI32;
    }

    pub fn block_on_empty_channels() {
        // SAFETY: a C int, which `AtomicI32` has the layout of.
        unsafe { &g_spu_force_ch_block }.store(1, Ordering::Relaxed);
    }

    /// # Safety
    /// As [`super::Context::run`].
    pub unsafe fn run(ctx: *mut SpuCtx, how: Engine) {
        // SAFETY: the caller's contract. The landing pad these set is this thread's.
        unsafe {
            match how {
                Engine::Dispatch => {
                    spu_run_with_halt(spu_indirect_branch, ctx);
                }
                Engine::Entry(f) => {
                    spu_run_with_halt(f, ctx);
                }
                Engine::Interpret => {
                    spu_interp_run(ctx, (*ctx).pc);
                }
            }
        }
    }
}

/// The C runtime of a test build: programs are Rust functions, registered by entry point.
#[cfg(test)]
pub(crate) mod engine {
    use super::{Engine, SpuCtx, SpuFn, c_int};
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Entry point to (image id, program).
    pub static PROGRAMS: Mutex<Option<HashMap<u32, (c_int, SpuFn)>>> = Mutex::new(None);

    pub fn find(entry: u32) -> Option<(c_int, SpuFn)> {
        PROGRAMS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(|p| p.get(&entry).copied())
    }

    pub unsafe fn spu_have_function(addr: u32) -> c_int {
        c_int::from(find(addr).is_some())
    }
    pub unsafe fn spu_image_of_function(addr: u32) -> c_int {
        find(addr).map_or(0, |p| p.0)
    }
    pub const unsafe fn spu_coh_unregister(_: *mut SpuCtx) {}
    pub const unsafe fn spu_mfc_release(_: *mut SpuCtx) {}
    pub const unsafe fn spu_ch_wake(_: *mut std::ffi::c_void) {}
    pub const fn block_on_empty_channels() {}

    pub unsafe fn run(ctx: *mut SpuCtx, how: Engine) {
        // SAFETY: the tests' programs take a live context.
        unsafe {
            match how {
                Engine::Dispatch | Engine::Interpret => {
                    let f = find((*ctx).pc).expect("a registered program").1;
                    f(ctx);
                }
                Engine::Entry(f) => f(ctx),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn seg(kind: u32, ls: u32, size: u32, src: u32) -> Segment {
        Segment {
            kind,
            ls,
            size,
            src,
        }
    }

    #[test]
    fn deploys_copy_and_fill_segments() {
        guest::reset();
        guest::write(0x3000, &[1, 2, 3, 4, 5, 6]);
        let mut ls = Box::new([0u8; LS_SIZE]);
        deploy(
            &mut ls,
            &[
                seg(1, 0x100, 4, 0x3000),
                seg(2, 0x300, 3, 0xAB),
                seg(4, 0x400, 4, 0x3000), // information: not loaded
                seg(1, 0x500, 4, 0),      // no source
            ],
        );
        assert_eq!(&ls[0x100..0x105], &[1, 2, 3, 4, 0]);
        assert_eq!(&ls[0x300..0x304], &[0xAB, 0xAB, 0xAB, 0]);
        assert_eq!(&ls[0x400..0x404], &[0; 4]);
        assert_eq!(&ls[0x500..0x504], &[0; 4]);
    }

    #[test]
    fn a_segment_is_cut_at_the_end_of_local_store() {
        let mut ls = Box::new([0u8; LS_SIZE]);
        deploy(&mut ls, &[seg(2, LS_SIZE as u32 - 2, 100, 0x77)]);
        assert_eq!(&ls[LS_SIZE - 3..], &[0, 0x77, 0x77]);
        assert_eq!(ls[0], 0);
    }

    #[test]
    fn stop_codes_classify() {
        let by_stop = |code, word| outcome(STATUS_STOPPED_BY_STOP, code, word);
        assert_eq!(by_stop(STOP_THREAD_EXIT, Some(7)), Outcome::Exit(7));
        assert_eq!(
            by_stop(STOP_GROUP_EXIT, Some(u32::MAX)),
            Outcome::GroupExit(-1)
        );
        assert_eq!(by_stop(STOP_THREAD_EXIT, None), Outcome::Fault);
        assert_eq!(outcome(4, 0, Some(1)), Outcome::Fault);
    }

    const START: Start = Start {
        tid: 5,
        group: 9,
        entry: 0x4_0123,
        image_id: 6,
        args: [0x1111_2222_3333_4444, 1, 2, 3],
        segments: &[],
    };

    #[test]
    fn a_new_thread_has_its_arguments_and_an_empty_store() {
        let c = Context::new();
        assert!(c.write_ls(0x80, [9]));
        // SAFETY: nothing runs on the context.
        unsafe {
            c.set_up(&START);
            let p = &*c.ptr();
            assert_eq!(
                (p.spu_id, p.spu_group_id, p.pc, p.image_id),
                (5, 9, 0x123, 6)
            );
            assert_eq!(p.gpr[1], [0; 4]);
            assert_eq!(p.gpr[3], [0x1111_2222, 0x3333_4444, 0, 0]);
            assert_eq!(p.gpr[6], [0, 3, 0, 0]);
        }
        assert_eq!(c.read_ls(0x80), Some([0]));
    }

    #[test]
    fn a_worker_keeps_its_store_and_gets_a_stack() {
        let c = Context::new();
        assert!(c.write_ls(0x80, [9]));
        assert!(c.mail(1));
        // SAFETY: nothing runs on the context.
        unsafe {
            c.set_up_worker(&START);
            let p = &*c.ptr();
            assert_eq!(p.gpr[1][0], LS_SIZE as u32 - 16);
            assert_eq!(p.gpr[3], [0x3333_4444, 0x1111_2222, 0, 0]);
        }
        assert_eq!(c.read_ls(0x80), Some([9]));
        assert!(c.unread().is_empty());
    }

    #[test]
    fn local_store_has_an_end() {
        let c = Context::new();
        let last = LS_SIZE as u32 - 4;
        assert!(c.write_ls(last, [1, 2, 3, 4]));
        assert_eq!(c.read_ls(last), Some([1, 2, 3, 4]));
        assert!(!c.write_ls(last + 1, [0; 4]));
        assert_eq!(c.read_ls::<4>(last + 1), None);
        assert_eq!(c.read_ls::<1>(u32::MAX), None);
    }

    #[test]
    fn a_mailbox_holds_four_words_in_order() {
        let c = Context::new();
        assert!((1..=4).all(|v| c.mail(v)));
        assert!(!c.mail(5));
        assert_eq!(c.unread(), [1, 2, 3, 4]);
        assert!(c.mail(6));
        assert_eq!(c.unread(), [6]);
    }

    /// The bits were joined outside the register's lock: one written as the SPU read the register
    /// went into a word already taken, and the SPU slept on. Overwrite mode queued up to 64
    /// values, and the SPU read each old one.
    #[test]
    fn no_signal_bit_is_lost_to_a_reader() {
        use std::sync::atomic::AtomicU32;
        const EACH: u32 = 20_000;
        let c = Context::new();
        // How often each writer's bit was read. A writer waits for that before it sets it again.
        let read = [const { AtomicU32::new(0) }; 2];
        let end = std::time::Instant::now() + std::time::Duration::from_secs(60);
        std::thread::scope(|s| {
            for (w, read) in read.iter().enumerate() {
                let c = &c;
                s.spawn(move || {
                    for i in 0..EACH {
                        c.signal(0, 1 << w, true);
                        while read.load(Ordering::Acquire) == i {
                            assert!(std::time::Instant::now() < end, "bit {w} lost at {i}");
                            std::hint::spin_loop();
                        }
                    }
                });
            }
            while read.iter().any(|r| r.load(Ordering::Relaxed) < EACH) {
                assert!(std::time::Instant::now() < end, "a bit was lost");
                // SAFETY: a live context.
                let v = unsafe { Channel::pop(&raw mut (*c.ptr()).ch_sig_notify[0]) };
                for (w, r) in read.iter().enumerate() {
                    r.fetch_add(v.unwrap_or(0) >> w & 1, Ordering::Release);
                }
            }
        });
        c.signal(1, 5, false);
        c.signal(1, 6, false);
        // SAFETY: a live context.
        let reg = unsafe { Channel::take_all(&raw mut (*c.ptr()).ch_sig_notify[1]) };
        assert_eq!(reg, [6]);
    }
}
