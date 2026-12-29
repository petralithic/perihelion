//! The part of ps3recomp's `spu_context` (`runtime/spu/spu_context.h`) the MFC engine reads and
//! writes, laid out as C lays it out, and a handle that reaches it field by field.
//!
//! The whole struct is mirrored, so Rust can reset a context (`spu_context_init`) and reach the
//! fields past the MFC state (the lockstep gate's counters, the stop state). `spu_dma.h` checks
//! the MFC offsets with `_Static_assert` on LP64 targets, so a change to `spu_context` that
//! moves them fails the C build; the rest are checked below against clang's layout.
//! `spu_channel` holds a C `long`, so the mirror uses [`c_long`] and keeps the right layout on
//! Windows (LLP64) as well.

use std::ffi::{c_int, c_long, c_void};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::spu::ls::LS_SIZE;

/// `SPU_CHANNEL_CAP`.
const CHANNEL_CAP: usize = 64;

/// `spu_channel`: a mailbox or a signal register, between the SPU's own thread and the others.
#[repr(C)]
pub(crate) struct Channel {
    pub(crate) value: u32,
    pub(crate) count: u32,
    q: [u32; CHANNEL_CAP],
    head: u32,
    lock: c_long,
}

/// A channel's words, oldest first.
struct Queued {
    words: [u32; CHANNEL_CAP],
    len: usize,
}

/// C's `volatile long`.
#[cfg(any(windows, target_pointer_width = "32"))]
type Lock = std::sync::atomic::AtomicI32;
#[cfg(not(any(windows, target_pointer_width = "32")))]
type Lock = std::sync::atomic::AtomicI64;

impl Channel {
    /// Runs `f` on the queue under the channel's lock, as `SPU_CH_LOCK` takes it: the writer is a
    /// PPU thread or lv2, the reader the SPU's own thread, and both change `count`.
    ///
    /// # Safety
    /// `ch` is a channel of a live context.
    unsafe fn locked<R>(ch: *mut Self, f: impl FnOnce(&mut Queued) -> R) -> R {
        // SAFETY: the caller's contract. The lock and the count, which C reads without the lock,
        // are only ever reached as atomics; the rest is ours while the lock is held.
        unsafe {
            let lock = Lock::from_ptr(&raw mut (*ch).lock);
            while lock.swap(1, Ordering::Acquire) != 0 {
                while lock.load(Ordering::Relaxed) != 0 {
                    std::thread::yield_now();
                }
            }
            let count = AtomicU32::from_ptr(&raw mut (*ch).count);
            let (value, words, head) = ((*ch).value, (*ch).q, (*ch).head as usize);
            let mut q = Queued {
                words: std::array::from_fn(|i| {
                    if i == 0 {
                        value
                    } else {
                        words[(head + i) % CHANNEL_CAP]
                    }
                }),
                len: (count.load(Ordering::Relaxed) as usize).min(CHANNEL_CAP),
            };
            let r = f(&mut q);
            (*ch).head = 0;
            (*ch).value = q.words[0];
            (*ch).q = q.words;
            count.store(q.len as u32, Ordering::Release);
            lock.store(0, Ordering::Release);
            r
        }
    }

    /// How many words wait.
    ///
    /// # Safety
    /// As [`Self::locked`].
    pub(crate) unsafe fn len(ch: *mut Self) -> usize {
        // SAFETY: the caller's contract.
        unsafe { AtomicU32::from_ptr(&raw mut (*ch).count).load(Ordering::Acquire) as usize }
    }

    /// Queues `v` if fewer than `depth` words wait.
    ///
    /// # Safety
    /// As [`Self::locked`].
    pub(crate) unsafe fn push(ch: *mut Self, v: u32, depth: usize) -> bool {
        // SAFETY: the caller's contract.
        unsafe {
            Self::locked(ch, |q| {
                let room = q.len < depth.min(CHANNEL_CAP);
                if room {
                    q.words[q.len] = v;
                    q.len += 1;
                }
                room
            })
        }
    }

    /// Takes every word that waits.
    ///
    /// # Safety
    /// As [`Self::locked`].
    pub(crate) unsafe fn take_all(ch: *mut Self) -> Vec<u32> {
        // SAFETY: the caller's contract.
        unsafe {
            Self::locked(ch, |q| {
                let words = q.words[..q.len].to_vec();
                q.len = 0;
                words
            })
        }
    }

    /// Takes the oldest word.
    ///
    /// # Safety
    /// As [`Self::locked`].
    pub(crate) unsafe fn pop(ch: *mut Self) -> Option<u32> {
        // SAFETY: the caller's contract.
        unsafe {
            Self::locked(ch, |q| {
                let v = (q.len > 0).then_some(q.words[0])?;
                q.words.copy_within(1..q.len, 0);
                q.len -= 1;
                Some(v)
            })
        }
    }

    /// Makes `merge(what waits)` the one word that waits: a signal notification register.
    ///
    /// # Safety
    /// As [`Self::locked`].
    pub(crate) unsafe fn set(ch: *mut Self, merge: impl FnOnce(Option<u32>) -> u32) {
        // SAFETY: the caller's contract.
        unsafe {
            Self::locked(ch, |q| {
                q.words[0] = merge((q.len > 0).then_some(q.words[0]));
                q.len = 1;
            });
        }
    }
}

/// `resv_line`, 16-byte aligned as C declares it.
#[repr(C, align(16))]
struct Line([u8; 128]);

/// A tag group's list parked at a stall-and-notify element, kept per tag (`list_stall_*`).
#[repr(C)]
pub struct Parked {
    /// Bit `t`: tag `t` has a parked list.
    pub mask: u32,
    /// Tags that parked since `MFC_RdListStallStat` last read (and cleared) it.
    pub stat: u32,
    /// The next element's local store address.
    pub elem_lsa: [u32; 32],
    /// Elements left after the stall.
    pub remaining: [u32; 32],
    /// Where the next element's data lands.
    pub dest_lsa: [u32; 32],
    /// The list's guest address; only its high word carries into the elements.
    pub ea_base: [u64; 32],
    /// The list's command without the list bit.
    pub cmd: [u32; 32],
}

/// `spu_context`, up to and including the parked-list state.
#[repr(C, align(16))]
pub struct SpuCtx {
    pub gpr: [[u32; 4]; 128],
    pub(crate) ls_store: [u8; LS_SIZE],
    /// The local store: `ls_store`, or guest memory for a raw SPU.
    pub ls: *mut u8,
    pub pc: u32,
    pub(crate) status: u32,
    pub(crate) stop_code: u32,
    pub spu_id: u32,
    pub(crate) spu_group_id: u32,
    pub image_id: c_int,
    park_on_empty_inmbox: c_int,
    decrementer: u32,
    dec_base_ns: u64,
    srr0: u32,
    /// Raised from other threads too (`SPU_EVENT_SET` is an atomic fetch-or).
    pub event_status: AtomicU32,
    event_mask: u32,
    pub(crate) ch_out_mbox: Channel,
    pub(crate) ch_in_mbox: Channel,
    rcv_evt: [u32; 4],
    rcv_evt_n: c_int,
    rcv_evt_i: c_int,
    pub(crate) ch_out_intr_mbox: Channel,
    pub(crate) ch_sig_notify: [Channel; 2],
    pub mfc_lsa: u32,
    pub mfc_eah: u32,
    pub mfc_eal: u32,
    pub mfc_size: u32,
    pub mfc_tag: u32,
    pub mfc_tag_mask: u32,
    pub mfc_tag_status: u32,
    resv_ea: u32,
    resv_valid: c_int,
    pub atomic_stat: u32,
    dbg_getllar: u64,
    resv_line: Line,
    pub policy_mode: c_int,
    resident_ovl: c_int,
    resident_code: [[u32; 7]; 4],
    reloc_delta: i32,
    dcache_id: u32,
    dcache_residency: u32,
    resident_task: c_int,
    host_depth: u32,
    steps: u32,
    module_img_a00: c_int,
    pub(crate) lockstep_quantum_ctr: u64,
    pub(crate) lockstep_release_tb: u64,
    pub(crate) dec_start_tb: u64,
    ch_wait_cv: *mut c_void,
    ch_wait_lock: *mut c_void,
    int_enable: u32,
    irq_frame: *mut c_void,
    pub parked: Parked,
    irq_saved: c_int,
    irq_resume_pc: u32,
    irq_gpr: [[u32; 4]; 128],
    drain_ret_pc: u32,
    drain_ret_sp: u32,
    ls_delta: u32,
    /// Set by another host thread to stop this SPU (C `volatile int`).
    pub(crate) stop_request: c_int,
    coh_listed: c_int,
    ll_wake_refs: u32,
    tramp_owner: usize,
    tramp_epoch: u32,
    tramp_slot: *mut c_void,
    tramp_recent: *mut c_void,
    mfc_engine: *mut c_void,
    mfc_engine_for: *mut c_void,
    mfc_engine_generation: u64,
    chan_override: *const c_void,
    chan_user: *mut c_void,
}

/// The offsets `spu_dma.h` asserts on LP64 targets.
#[cfg(all(not(windows), target_pointer_width = "64"))]
const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(SpuCtx, ls) == 0x4_0800);
    assert!(offset_of!(SpuCtx, pc) == 0x4_0808);
    assert!(offset_of!(SpuCtx, spu_id) == 0x4_0814);
    assert!(offset_of!(SpuCtx, image_id) == 0x4_081C);
    assert!(offset_of!(SpuCtx, event_status) == 0x4_0834);
    assert!(offset_of!(SpuCtx, mfc_lsa) == 0x4_0DD0);
    assert!(offset_of!(SpuCtx, mfc_tag_status) == 0x4_0DE8);
    assert!(offset_of!(SpuCtx, atomic_stat) == 0x4_0DF4);
    assert!(offset_of!(SpuCtx, policy_mode) == 0x4_0E80);
    assert!(offset_of!(SpuCtx, parked) == 0x4_0F50);
    assert!(offset_of!(SpuCtx, parked) + offset_of!(Parked, ea_base) == 0x4_10D8);
    assert!(offset_of!(SpuCtx, parked) + offset_of!(Parked, cmd) == 0x4_11D8);
    // The rest, measured from spu_context.h with clang on macOS arm64 (LP64), so the whole
    // context can be sized and reset from Rust (`spu_context_init`).
    assert!(offset_of!(SpuCtx, status) == 0x4_080C);
    assert!(offset_of!(SpuCtx, stop_code) == 0x4_0810);
    assert!(offset_of!(SpuCtx, ch_out_mbox) == 0x4_0840);
    assert!(offset_of!(SpuCtx, lockstep_quantum_ctr) == 0x4_0F18);
    assert!(offset_of!(SpuCtx, dec_start_tb) == 0x4_0F28);
    assert!(offset_of!(SpuCtx, irq_saved) == 0x4_1258);
    assert!(offset_of!(SpuCtx, irq_gpr) == 0x4_1260);
    assert!(offset_of!(SpuCtx, drain_ret_pc) == 0x4_1A60);
    assert!(offset_of!(SpuCtx, stop_request) == 0x4_1A6C);
    assert!(offset_of!(SpuCtx, tramp_owner) == 0x4_1A78);
    assert!(offset_of!(SpuCtx, mfc_engine_generation) == 0x4_1AA8);
    assert!(offset_of!(SpuCtx, chan_user) == 0x4_1AB8);
    assert!(size_of::<SpuCtx>() == 0x4_1AC0);
};

/// The MFC registers a command reads (`MFC_LSA`, `MFC_EAH`, `MFC_EAL`, `MFC_Size`, `MFC_TagID`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Regs {
    pub lsa: u32,
    pub ea: u64,
    pub size: u32,
    pub tag: u32,
}

/// The issuing SPU's context, reached field by field.
///
/// The engine runs on the context's own host thread, which alone writes the fields it touches,
/// except `event_status`, which other threads raise bits in; so the handle never forms a
/// reference to the whole context, and that field is accessed atomically. The local store is
/// the SPU's own; a sibling lane can reach it through the 0xF0000000 window, as on hardware,
/// and the engine only ever copies through raw pointers there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spu(NonNull<SpuCtx>);

impl Spu {
    /// # Safety
    ///
    /// `p` is a live context whose MFC state only the calling thread touches while the handle
    /// is used, and its `ls` points to [`LS_SIZE`] readable and writable bytes.
    pub const unsafe fn new(p: NonNull<SpuCtx>) -> Self {
        Self(p)
    }

    /// The context, as C sees it.
    pub const fn as_ptr(self) -> *mut SpuCtx {
        self.0.as_ptr()
    }

    /// The context as the opaque pointer the C hooks take.
    pub const fn as_c(self) -> *mut c_void {
        self.0.as_ptr().cast()
    }

    pub fn regs(self) -> Regs {
        // SAFETY: the constructor's contract; plain field reads.
        unsafe {
            let p = self.as_ptr();
            Regs {
                lsa: (*p).mfc_lsa,
                ea: u64::from((*p).mfc_eah) << 32 | u64::from((*p).mfc_eal),
                size: (*p).mfc_size,
                tag: (*p).mfc_tag & 31,
            }
        }
    }

    pub fn pc(self) -> u32 {
        // SAFETY: the constructor's contract.
        unsafe { (*self.as_ptr()).pc & (LS_SIZE as u32 - 1) }
    }

    pub fn image_id(self) -> c_int {
        // SAFETY: the constructor's contract.
        unsafe { (*self.as_ptr()).image_id }
    }

    pub fn spu_id(self) -> u32 {
        // SAFETY: the constructor's contract.
        unsafe { (*self.as_ptr()).spu_id }
    }

    pub fn policy_mode(self) -> bool {
        // SAFETY: the constructor's contract.
        unsafe { (*self.as_ptr()).policy_mode != 0 }
    }

    /// The link register's preferred word.
    pub fn lr(self) -> u32 {
        // SAFETY: the constructor's contract.
        unsafe { (*self.as_ptr()).gpr[0][0] }
    }

    /// Raises SPU event bits, as `SPU_EVENT_SET` does (a sequentially consistent fetch-or).
    pub fn raise(self, bits: u32) {
        // SAFETY: the constructor's contract; the field is shared atomically.
        unsafe {
            (*self.as_ptr())
                .event_status
                .fetch_or(bits, Ordering::SeqCst)
        };
    }

    /// The local store's base, for copies.
    pub fn ls_ptr(self) -> *mut u8 {
        // SAFETY: the constructor's contract.
        unsafe { (*self.as_ptr()).ls }
    }

    /// The local store, for reading list elements and reports.
    pub fn ls(&self) -> &[u8; LS_SIZE] {
        // SAFETY: the constructor's contract: `ls` points to LS_SIZE bytes this thread owns.
        unsafe { &*self.ls_ptr().cast::<[u8; LS_SIZE]>() }
    }

    /// The parked-list state.
    pub fn parked(&mut self) -> &mut Parked {
        // SAFETY: the constructor's contract: only this thread touches it.
        unsafe { &mut (*self.as_ptr()).parked }
    }

    /// `MFC_RdListStallStat`: the tags that parked since the last read, cleared.
    pub fn take_stall_stat(&mut self) -> u32 {
        std::mem::take(&mut self.parked().stat)
    }

    /// Whether tag `tag` has a parked list.
    pub fn is_parked(mut self, tag: u32) -> bool {
        self.parked().mask & 1 << (tag & 31) != 0
    }
}

/// The big-endian word at `at` in local store, wrapping at its end as the SPU's addresses do.
pub fn ls_word(ls: &[u8; LS_SIZE], at: u32) -> u32 {
    let at = at as usize & (LS_SIZE - 1);
    match ls.get(at..at + 4) {
        Some(&[a, b, c, d]) => u32::from_be_bytes([a, b, c, d]),
        _ => u32::from_be_bytes(std::array::from_fn(|i| ls[(at + i) & (LS_SIZE - 1)])),
    }
}

#[cfg(test)]
pub mod test_ctx {
    use super::{LS_SIZE, NonNull, Spu, SpuCtx};

    /// A zeroed context whose local store is its own, as `spu_context_init` leaves it.
    pub struct Owned(Box<SpuCtx>);

    impl Owned {
        pub fn new(image_id: i32) -> Self {
            // SAFETY: every field of the mirror is valid as zeroes (integers, raw pointers,
            // an atomic).
            let mut b: Box<SpuCtx> = unsafe { Box::new_zeroed().assume_init() };
            b.ls = b.ls_store.as_mut_ptr();
            b.image_id = image_id;
            Self(b)
        }

        pub fn spu(&mut self) -> Spu {
            // SAFETY: owned by this test, its `ls` its own store.
            unsafe { Spu::new(NonNull::from(&mut *self.0)) }
        }

        pub fn ctx(&mut self) -> &mut SpuCtx {
            &mut self.0
        }

        pub fn ls_mut(&mut self) -> &mut [u8; LS_SIZE] {
            &mut self.0.ls_store
        }

        pub fn ls(&self) -> &[u8; LS_SIZE] {
            &self.0.ls_store
        }

        pub fn put32(&mut self, at: u32, v: u32) {
            self.0.ls_store[at as usize..at as usize + 4].copy_from_slice(&v.to_be_bytes());
        }

        /// Sets the MFC registers as the channel writes before `MFC_Cmd` do.
        pub fn regs(&mut self, lsa: u32, ea: u64, size: u32, tag: u32) {
            let c = &mut self.0;
            (c.mfc_lsa, c.mfc_eah, c.mfc_eal, c.mfc_size, c.mfc_tag) =
                (lsa, (ea >> 32) as u32, ea as u32, size, tag);
        }
    }
}
