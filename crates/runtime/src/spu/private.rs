//! Private SPU contexts: lifted SPU code run on a context of its own, on the calling host
//! thread, with its channels answered here instead of by the runtime's MFC and channel state.
//!
//! A game uses one to run an SPU job's functions where it needs them (on the PPU thread that
//! waits for the job, say) against a copy of a lane's context, or to check such a run against
//! the lane's. The context's DMA goes to a [`Memory`] the caller supplies, so a check can hold
//! its PUTs back and a direct run can make them.
//!
//! [`Channels`] is the channel model, plain Rust: GETs and PUTs (lists included) complete at
//! once, lock-line commands keep a reservation against the [`Memory`], the tag and atomic
//! status channels answer from that, and events are what the reservation says. Anything else
//! (mailboxes, signals, a wait on an event that can't come) stops the run with a reason.
//! [`Private`] owns a runtime context (ps3recomp's `spu_context`) wired to a `Channels`.

use std::ptr::{null, null_mut};

use super::ls::LS_SIZE;
use super::mfc::{MfcEngine, SpuCtx};
use super::run::{SpuFn, spu_private_call};

/// `SPU_STATUS_RUNNING`.
const RUNNING: u32 = 1;

/// Where a private context's DMA goes. EAs are guest addresses.
pub trait Memory {
    /// Reads `dst.len()` bytes at `ea`.
    fn get(&mut self, ea: u32, dst: &mut [u8]);
    /// Writes `src` at `ea`.
    fn put(&mut self, ea: u32, src: &[u8]);
}

/// SPU channel numbers the model answers.
pub mod ch {
    pub const RD_EVENT_STAT: u32 = 0;
    pub const WR_EVENT_MASK: u32 = 1;
    pub const WR_EVENT_ACK: u32 = 2;
    pub const RD_EVENT_MASK: u32 = 11;
    pub const RD_TAG_MASK: u32 = 12;
    pub const MFC_CMD: u32 = 21;
    pub const WR_TAG_UPDATE: u32 = 23;
    pub const RD_TAG_STAT: u32 = 24;
    pub const RD_ATOMIC_STAT: u32 = 27;
}

/// MFC commands with a meaning of their own here; GET and PUT forms go by their bits.
pub mod mfc {
    pub const GETLLAR: u32 = 0xD0;
    pub const PUTLLC: u32 = 0xB4;
    pub const PUTLLUC: u32 = 0xB0;
    pub const PUTQLLUC: u32 = 0xB8;
    /// The lock-line reservation was lost (SPU_RdEventStat bit).
    pub const EVENT_LR: u32 = 0x400;
    /// A tag-status update the SPU asked for (WrTagUpdate) is ready (SPU_RdEventStat bit).
    pub const EVENT_TG: u32 = 0x1;
}

const LINE: usize = 128;

/// The largest list the MFC takes: 2048 elements of 8 bytes.
pub const LIST_MAX: u32 = 0x4000;

/// Where a list command's elements ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListEnd {
    /// Every element was read.
    Whole,
    /// A stall-and-notify element at this index with more after it: on hardware the MFC holds
    /// the rest (and the tag group) until WrListStallAck.
    StallAt(u32),
}

/// The run stopped; [`Channels::stop`] says why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stopped;

/// The MFC parameters latched for a command.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Params {
    pub lsa: u32,
    pub eal: u32,
    pub size: u32,
    pub tag: u32,
    pub tag_mask: u32,
}

/// A private context's channels.
pub struct Channels<M> {
    pub mem: M,
    event_mask: u32,
    events: u32,
    /// The reserved line's EA and its bytes when GETLLAR took it.
    resv: Option<(u32, [u8; LINE])>,
    atomic_stat: u32,
    /// Why the run stopped, once it has.
    pub stop: Option<String>,
}

/// GET and PUT pieces of a list command: (LSA, EA, size) per element, each starting a new
/// quadword at its EA's offset, up to and including a stall-and-notify element, and whether
/// elements were left after that stall. `size` is clamped to [`LIST_MAX`].
pub fn list_pieces(
    ls: &[u8; LS_SIZE],
    lsa: u32,
    list: u32,
    size: u32,
) -> (Vec<(u32, u32, u32)>, ListEnd) {
    let w = |a: u32| {
        let a = (a as usize) & (LS_SIZE - 4);
        u32::from_be_bytes(ls[a..a + 4].try_into().unwrap())
    };
    let count = size.min(LIST_MAX) / 8;
    let mut pieces = Vec::new();
    let mut to = lsa;
    for e in 0..count {
        let el = list.wrapping_add(8 * e);
        let (word, ea) = (w(el), w(el.wrapping_add(4)));
        let n = word & 0x7FFF;
        if n != 0 {
            pieces.push(((to & !15) | (ea & 15), ea, n));
            to = (to & !15).wrapping_add((n + 15) & !15);
        }
        if word >> 31 != 0 {
            let end = if e + 1 < count {
                ListEnd::StallAt(e)
            } else {
                ListEnd::Whole
            };
            return (pieces, end);
        }
    }
    (pieces, ListEnd::Whole)
}

fn ls_range(lsa: u32, n: usize) -> (usize, usize) {
    let a = lsa as usize & (LS_SIZE - 1);
    (a, n.min(LS_SIZE - a))
}

impl<M: Memory> Channels<M> {
    pub fn new(mem: M) -> Self {
        Self {
            mem,
            event_mask: 0,
            events: 0,
            resv: None,
            atomic_stat: 0,
            stop: None,
        }
    }

    fn halt(&mut self, why: String) -> Result<(), Stopped> {
        self.stop.get_or_insert(why);
        Err(Stopped)
    }

    fn get(&mut self, ls: &mut [u8; LS_SIZE], lsa: u32, ea: u32, n: usize) {
        let (a, k) = ls_range(lsa, n);
        self.mem.get(ea, &mut ls[a..a + k]);
        if k < n {
            self.mem.get(ea.wrapping_add(k as u32), &mut ls[..n - k]);
        }
    }

    fn put(&mut self, ls: &[u8; LS_SIZE], lsa: u32, ea: u32, n: usize) {
        let (a, k) = ls_range(lsa, n);
        self.mem.put(ea, &ls[a..a + k]);
        if k < n {
            self.mem.put(ea.wrapping_add(k as u32), &ls[..n - k]);
        }
    }

    fn line(&mut self, ea: u32) -> [u8; LINE] {
        let mut l = [0; LINE];
        self.mem.get(ea, &mut l);
        l
    }

    /// One MFC command with the latched parameters.
    pub fn command(&mut self, ls: &mut [u8; LS_SIZE], p: Params, c: u32) -> Result<(), Stopped> {
        let (la, ea) = (p.lsa & !(LINE as u32 - 1), p.eal & !(LINE as u32 - 1));
        match c {
            mfc::GETLLAR => {
                let line = self.line(ea);
                let a = la as usize & (LS_SIZE - 1);
                ls[a..a + LINE].copy_from_slice(&line);
                self.resv = Some((ea, line));
                self.atomic_stat = 4;
                return Ok(());
            }
            mfc::PUTLLC => {
                let held = self.resv.take();
                let ok = held.is_some_and(|(r, line)| r == ea && self.line(ea) == line);
                if ok {
                    self.put(ls, la, ea, LINE);
                }
                self.atomic_stat = if ok { 0 } else { 1 };
                return Ok(());
            }
            mfc::PUTLLUC | mfc::PUTQLLUC => {
                // A write to the reserved line loses the reservation (and says so); one to
                // another line leaves it.
                if let Some((r, _)) = self.resv
                    && r == ea
                {
                    self.resv = None;
                    self.events |= mfc::EVENT_LR;
                }
                self.put(ls, la, ea, LINE);
                self.atomic_stat = 2;
                return Ok(());
            }
            _ => {}
        }
        let (get, put, list) = (c & 0xC0 == 0x40, c & 0xE0 == 0x20, c & 4 != 0);
        if !get && !put {
            // BARRIER, EIEIO and SYNC: every transfer is already done.
            return match c {
                0xC0 | 0xC8 | 0xCC => Ok(()),
                _ => self.halt(format!("MFC command {c:#X}")),
            };
        }
        if !list {
            self.transfer(ls, get, p.lsa, p.eal, p.size);
            return Ok(());
        }
        if p.size > LIST_MAX {
            return self.halt(format!("a list of {} bytes (the MFC takes 16 KiB)", p.size));
        }
        let (pieces, end) = list_pieces(ls, p.lsa, p.eal, p.size);
        for (at, ea, n) in pieces {
            self.transfer(ls, get, at, ea, n);
        }
        match end {
            ListEnd::Whole => Ok(()),
            ListEnd::StallAt(e) => self.halt(format!(
                "a list stalls at element {e} with more after it (WrListStallAck)"
            )),
        }
    }

    fn transfer(&mut self, ls: &mut [u8; LS_SIZE], get: bool, lsa: u32, ea: u32, n: u32) {
        if get {
            self.get(ls, lsa, ea, n as usize);
        } else {
            self.put(ls, lsa, ea, n as usize);
        }
    }

    /// A channel write past the MFC parameters.
    pub fn wrch(
        &mut self,
        ls: &mut [u8; LS_SIZE],
        p: Params,
        channel: u32,
        v: u32,
    ) -> Result<(), Stopped> {
        match channel {
            ch::MFC_CMD => self.command(ls, p, v),
            // Every transfer is done at once, so an update asked for (any or all) is ready
            // now, and raises its event when the mask has it, as the runtime's channels do.
            ch::WR_TAG_UPDATE => {
                if v != 0 && self.event_mask & mfc::EVENT_TG != 0 {
                    self.events |= mfc::EVENT_TG;
                }
                Ok(())
            }
            ch::WR_EVENT_MASK => {
                self.event_mask = v;
                Ok(())
            }
            ch::WR_EVENT_ACK => {
                self.events &= !v;
                Ok(())
            }
            _ => self.halt(format!("write of channel {channel}")),
        }
    }

    /// The pending events: a reservation whose line has changed since it was taken is lost.
    fn pending(&mut self) -> u32 {
        if let Some((ea, line)) = self.resv
            && self.line(ea) != line
        {
            self.resv = None;
            self.events |= mfc::EVENT_LR;
        }
        self.events & self.event_mask
    }

    /// A channel read.
    pub fn rdch(&mut self, p: Params, channel: u32) -> Result<u32, Stopped> {
        match channel {
            ch::RD_TAG_STAT | ch::RD_TAG_MASK => Ok(p.tag_mask),
            ch::RD_ATOMIC_STAT => Ok(self.atomic_stat),
            ch::RD_EVENT_MASK => Ok(self.event_mask),
            ch::RD_EVENT_STAT => match self.pending() {
                0 => self
                    .halt("waits on an event nothing here can raise".into())
                    .map(|_| 0),
                e => Ok(e),
            },
            _ => self.halt(format!("read of channel {channel}")).map(|_| 0),
        }
    }

    /// A channel count.
    pub fn rchcnt(&mut self, channel: u32) -> Result<u32, Stopped> {
        match channel {
            ch::RD_EVENT_STAT => Ok((self.pending() != 0) as u32),
            ch::MFC_CMD => Ok(16),
            ch::RD_TAG_STAT | ch::RD_ATOMIC_STAT | ch::WR_TAG_UPDATE => Ok(1),
            _ => self.halt(format!("count of channel {channel}")).map(|_| 0),
        }
    }
}

/// A runtime context (ps3recomp's `spu_context`) whose channels a [`Channels`] answers.
pub struct Private<M: Memory> {
    ctx: *mut ffi::Ctx,
    layout: std::alloc::Layout,
    /// What the context's `chan_override` points at (from `Box::into_raw`, freed in drop).
    ov: std::ptr::NonNull<ffi::Override>,
    /// The channels the context's callbacks answer through (from `Box::into_raw`, freed in
    /// drop). C holds this same pointer, so every access here goes through it too, never a
    /// `Box` or reference that would claim it alone.
    chans: std::ptr::NonNull<Channels<M>>,
}

pub(crate) mod ffi {
    use std::ffi::{c_int, c_void};

    pub use crate::spu::mfc::SpuCtx as Ctx;

    #[repr(C)]
    pub struct Override {
        pub wrch: unsafe extern "C" fn(*mut c_void, *mut Ctx, u32, u32) -> c_int,
        pub rdch: unsafe extern "C" fn(*mut c_void, *mut Ctx, u32, *mut u32) -> c_int,
        pub rchcnt: unsafe extern "C" fn(*mut c_void, *mut Ctx, u32, *mut u32) -> c_int,
    }
}

/// Sets up `ctx` as a fresh context of the runtime's own channels, for a harness that drives it.
///
/// # Safety
/// `ctx` is writable.
pub unsafe fn fresh(ctx: *mut SpuCtx) {
    // SAFETY: the caller's.
    unsafe { init(ctx, null(), null(), null_mut()) }
}

/// Sets up `ctx` as a private context: a copy of `src` (its registers, local store, image and
/// overlay state) or, without one, a fresh one. Either way it has none of the runtime's records of
/// a running context, and `ov` answers its channels with `user`; without `ov` they are the
/// runtime's own.
///
/// # Safety
/// `ctx` is writable, and `src` null or a live context that nothing changes during the copy. `ov`
/// and what `user` stands for outlive the context.
unsafe fn init(
    ctx: *mut SpuCtx,
    src: *const SpuCtx,
    ov: *const ffi::Override,
    user: *mut std::ffi::c_void,
) {
    // SAFETY: the caller's; every field of a context is valid as zeroes.
    unsafe {
        if src.is_null() {
            ctx.write_bytes(0, 1);
        } else {
            ctx.copy_from_nonoverlapping(src, 1);
            let own = (&raw const (*src).ls_store).cast();
            if !std::ptr::eq((*src).ls, own) {
                (&raw mut (*ctx).ls_store)
                    .cast::<u8>()
                    .copy_from_nonoverlapping((*src).ls, LS_SIZE);
            }
        }
        let c = &mut *ctx;
        c.ls = (&raw mut c.ls_store).cast();
        c.status = RUNNING;
        c.stop_request = 0;
        c.coh_listed = 0;
        c.tramp_fn = None;
        c.recent = null_mut();
        c.mfc = MfcEngine::new();
        c.int_enable = 0;
        c.irq_frame = null_mut();
        c.irq_saved = 0;
        *c.event_status.get_mut() = 0;
        *c.resv_valid.get_mut() = 0;
        c.parked.mask = 0;
        c.parked.stat = 0;
        c.host_depth = 0;
        c.drain_ret_pc = 0;
        c.drain_ret_sp = 0;
        c.chan_override = ov.cast();
        c.chan_user = user;
    }
}

/// A lifted SPU function as the runtime calls it.
pub type LiftedFn = unsafe extern "C" fn(*mut std::ffi::c_void);

impl<M: Memory> Private<M> {
    /// A private context: a copy of `src` (a runtime `spu_context*`, read only here) or, with
    /// null, a fresh one, its DMA going to `mem`.
    ///
    /// # Safety
    /// `src` is null or a live `spu_context` no other thread changes during the copy.
    pub unsafe fn new(src: *const std::ffi::c_void, mem: M) -> Self {
        let layout = std::alloc::Layout::new::<SpuCtx>().align_to(128).unwrap();
        // SAFETY: a non-zero size; `init` fills every byte.
        let ctx = unsafe { std::alloc::alloc(layout) }.cast::<SpuCtx>();
        assert!(!ctx.is_null(), "out of memory for a private SPU context");
        let ov = std::ptr::NonNull::from(Box::leak(Box::new(ffi::Override {
            wrch: wrch::<M>,
            rdch: rdch::<M>,
            rchcnt: rchcnt::<M>,
        })));
        let chans = std::ptr::NonNull::from(Box::leak(Box::new(Channels::new(mem))));
        // SAFETY: ctx has the context's size; the override and channels are heap
        // allocations owned by self until drop, so their addresses stay put for the
        // context's life.
        unsafe {
            init(ctx, src.cast(), ov.as_ptr(), chans.as_ptr().cast());
        }
        Self {
            ctx,
            layout,
            ov,
            chans,
        }
    }

    /// The context's local store.
    pub fn ls(&mut self) -> &mut [u8; LS_SIZE] {
        // SAFETY: the context's own local store, LS_SIZE bytes, borrowed through self.
        unsafe { &mut *(*self.ctx).ls.cast::<[u8; LS_SIZE]>() }
    }

    /// The context's registers, four words each.
    pub fn gpr(&mut self) -> &mut [[u32; 4]; 128] {
        // SAFETY: the context's 128 registers, borrowed through self.
        unsafe { &mut (*self.ctx).gpr }
    }

    pub fn channels(&mut self) -> &mut Channels<M> {
        // SAFETY: owned by self; no run is in progress while self is borrowed here, so no
        // callback holds it.
        unsafe { self.chans.as_mut() }
    }

    /// Calls lifted function `f` with the registers as set (r0 the return address). Err says
    /// why it stopped before returning.
    ///
    /// # Safety
    /// `f` is a lifted SPU function of the image this context's local store holds.
    pub unsafe fn call(&mut self, f: LiftedFn) -> Result<(), String> {
        let chans = self.chans.as_ptr();
        // SAFETY: owned by self; no callback runs outside spu_private_call.
        unsafe { (*chans).stop = None };
        // SAFETY: the caller's contract; the halt lands back in spu_private_call,
        // never across this frame.
        let halted =
            unsafe { spu_private_call(self.ctx, std::mem::transmute::<LiftedFn, SpuFn>(f)) };
        // SAFETY: as above; the run is over.
        let why = unsafe { (*chans).stop.take() };
        match (halted, why) {
            (0, None) => Ok(()),
            (_, Some(why)) => Err(why),
            (2, None) => Err(
                "the SPU reset its stack or restarted (a non-local return): the run left the function"
                    .into(),
            ),
            (_, None) => Err("the SPU stopped (a stop instruction or a halt)".into()),
        }
    }
}

impl<M: Memory> Drop for Private<M> {
    fn drop(&mut self) {
        // SAFETY: allocated in new with this layout, and the two boxes leaked there; no run
        // is in progress, so C holds none of them any more.
        unsafe {
            std::alloc::dealloc(self.ctx as *mut u8, self.layout);
            drop(Box::from_raw(self.ov.as_ptr()));
            drop(Box::from_raw(self.chans.as_ptr()));
        }
    }
}

/// # Safety
/// `user` is the context's `Channels<M>` and `ctx` the context, on the thread running it.
unsafe fn parts<'a, M>(
    user: *mut std::ffi::c_void,
    ctx: *mut ffi::Ctx,
) -> (&'a mut Channels<M>, &'a mut [u8; LS_SIZE], Params) {
    // SAFETY: the caller's contract.
    unsafe {
        (
            &mut *(user as *mut Channels<M>),
            &mut *(*ctx).ls.cast::<[u8; LS_SIZE]>(),
            Params {
                lsa: (*ctx).mfc_lsa,
                eal: (*ctx).mfc_eal,
                size: (*ctx).mfc_size,
                tag: (*ctx).mfc_tag,
                tag_mask: (*ctx).mfc_tag_mask,
            },
        )
    }
}

/// Runs `f` and turns a panic into a stop, so none crosses into C.
fn guard<M>(chans: *mut Channels<M>, f: impl FnOnce() -> Result<(), Stopped>) -> std::ffi::c_int {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(Stopped)) => 1,
        Err(_) => {
            // SAFETY: the run's channels, on its thread; the closure's borrow has ended.
            unsafe {
                (*chans)
                    .stop
                    .get_or_insert("a channel answer panicked".into())
            };
            1
        }
    }
}

unsafe extern "C" fn wrch<M: Memory>(
    user: *mut std::ffi::c_void,
    ctx: *mut ffi::Ctx,
    channel: u32,
    v: u32,
) -> std::ffi::c_int {
    guard(user as *mut Channels<M>, || {
        // SAFETY: the runtime calls with the context's own user and context.
        let (c, ls, p) = unsafe { parts::<M>(user, ctx) };
        c.wrch(ls, p, channel, v)
    })
}

unsafe extern "C" fn rdch<M: Memory>(
    user: *mut std::ffi::c_void,
    ctx: *mut ffi::Ctx,
    channel: u32,
    out: *mut u32,
) -> std::ffi::c_int {
    guard(user as *mut Channels<M>, || {
        // SAFETY: as in wrch; `out` is the runtime's word.
        let (c, _, p) = unsafe { parts::<M>(user, ctx) };
        let v = c.rdch(p, channel)?;
        unsafe { *out = v };
        Ok(())
    })
}

unsafe extern "C" fn rchcnt<M: Memory>(
    user: *mut std::ffi::c_void,
    _ctx: *mut ffi::Ctx,
    channel: u32,
    out: *mut u32,
) -> std::ffi::c_int {
    guard(user as *mut Channels<M>, || {
        // SAFETY: as in wrch.
        let c = unsafe { &mut *(user as *mut Channels<M>) };
        let n = c.rchcnt(channel)?;
        unsafe { *out = n };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guest memory as a flat buffer at EA 0x1000_0000.
    struct Flat(Vec<u8>);
    const BASE: u32 = 0x1000_0000;
    impl Memory for Flat {
        fn get(&mut self, ea: u32, dst: &mut [u8]) {
            let a = (ea - BASE) as usize;
            dst.copy_from_slice(&self.0[a..a + dst.len()]);
        }
        fn put(&mut self, ea: u32, src: &[u8]) {
            let a = (ea - BASE) as usize;
            self.0[a..a + src.len()].copy_from_slice(src);
        }
    }

    fn ls() -> Box<[u8; LS_SIZE]> {
        vec![0; LS_SIZE].into_boxed_slice().try_into().unwrap()
    }

    fn p(lsa: u32, eal: u32, size: u32) -> Params {
        Params {
            lsa,
            eal,
            size,
            tag: 1,
            tag_mask: 2,
        }
    }

    #[test]
    fn gets_and_puts_complete_at_once_and_wrap_local_store() {
        let mut c = Channels::new(Flat((0..=255).cycle().take(4096).collect()));
        let mut l = ls();
        c.wrch(&mut l, p(0x3FFF8, BASE + 16, 16), ch::MFC_CMD, 0x40)
            .unwrap();
        assert_eq!(&l[0x3FFF8..], &[16, 17, 18, 19, 20, 21, 22, 23]);
        assert_eq!(&l[..8], &[24, 25, 26, 27, 28, 29, 30, 31]);
        c.wrch(&mut l, p(0x3FFF8, BASE + 1024, 16), ch::MFC_CMD, 0x20)
            .unwrap();
        assert_eq!(c.mem.0[1024..1040], (16..32).collect::<Vec<u8>>()[..]);
        assert_eq!(c.rdch(p(0, 0, 0), ch::RD_TAG_STAT), Ok(2));
    }

    #[test]
    fn a_list_get_follows_its_elements_up_to_the_stall() {
        let mut c = Channels::new(Flat((0..=255).cycle().take(4096).collect()));
        let mut l = ls();
        // Two elements of 8 bytes, the second 4 bytes into its quadword and a stall; a third
        // after the stall is left alone.
        for (i, (w, ea)) in [(8, BASE), (0x8000_0008, BASE + 0x104), (8, BASE + 0x200)]
            .into_iter()
            .enumerate()
        {
            l[0x1000 + 8 * i..0x1004 + 8 * i].copy_from_slice(&u32::to_be_bytes(w));
            l[0x1004 + 8 * i..0x1008 + 8 * i].copy_from_slice(&u32::to_be_bytes(ea));
        }
        // On hardware the elements after the stall wait for WrListStallAck, so the run stops
        // there with a reason rather than read the tag group as complete.
        assert_eq!(
            c.wrch(&mut l, p(0x2000, 0x1000, 24), ch::MFC_CMD, 0x44),
            Err(Stopped)
        );
        assert!(c.stop.as_deref().unwrap().contains("stalls at element 1"));
        assert_eq!(&l[0x2000..0x2008], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&l[0x2014..0x201C], &[4, 5, 6, 7, 8, 9, 10, 11]);
        assert_eq!(&l[0x2020..0x2028], &[0; 8]);

        // A stall on the last element is the list's end.
        let mut c = Channels::new(Flat((0..=255).cycle().take(4096).collect()));
        c.wrch(&mut l, p(0x3000, 0x1000, 16), ch::MFC_CMD, 0x44)
            .unwrap();
        assert_eq!(c.stop, None);
    }

    #[test]
    fn a_list_over_16_kib_stops_the_run() {
        let mut c = Channels::new(Flat(vec![0; 4096]));
        let mut l = ls();
        assert_eq!(
            c.wrch(&mut l, p(0x2000, 0x1000, u32::MAX), ch::MFC_CMD, 0x44),
            Err(Stopped)
        );
        assert!(c.stop.as_deref().unwrap().contains("16 KiB"));
        let (_, end) = list_pieces(&l, 0, 0, u32::MAX);
        assert_eq!(end, ListEnd::Whole);
    }

    #[test]
    fn a_tag_update_raises_its_event_when_the_mask_has_it() {
        let mut c = Channels::new(Flat(vec![0; 4096]));
        let mut l = ls();
        let q = p(0, 0, 0);
        c.wrch(&mut l, q, ch::WR_EVENT_MASK, mfc::EVENT_TG).unwrap();
        c.wrch(&mut l, q, ch::WR_TAG_UPDATE, 2).unwrap();
        assert_eq!(c.rchcnt(ch::RD_EVENT_STAT), Ok(1));
        assert_eq!(c.rdch(q, ch::RD_EVENT_STAT), Ok(mfc::EVENT_TG));
        c.wrch(&mut l, q, ch::WR_EVENT_ACK, mfc::EVENT_TG).unwrap();
        assert_eq!(c.rchcnt(ch::RD_EVENT_STAT), Ok(0));
        // An immediate update (0) asks for no event.
        c.wrch(&mut l, q, ch::WR_TAG_UPDATE, 0).unwrap();
        assert_eq!(c.rchcnt(ch::RD_EVENT_STAT), Ok(0));
    }

    #[test]
    fn putlluc_loses_only_a_reservation_on_its_own_line() {
        let mut c = Channels::new(Flat(vec![0; 4096]));
        let mut l = ls();
        let lock = p(0x400, BASE + 0x80, 128);
        let other = p(0x500, BASE + 0x200, 128);
        c.wrch(&mut l, p(0, 0, 0), ch::WR_EVENT_MASK, mfc::EVENT_LR)
            .unwrap();
        c.wrch(&mut l, lock, ch::MFC_CMD, mfc::GETLLAR).unwrap();
        c.wrch(&mut l, other, ch::MFC_CMD, mfc::PUTLLUC).unwrap();
        assert_eq!(c.rchcnt(ch::RD_EVENT_STAT), Ok(0));
        c.wrch(&mut l, lock, ch::MFC_CMD, mfc::PUTLLC).unwrap();
        assert_eq!(c.rdch(lock, ch::RD_ATOMIC_STAT), Ok(0));

        c.wrch(&mut l, lock, ch::MFC_CMD, mfc::GETLLAR).unwrap();
        c.wrch(&mut l, lock, ch::MFC_CMD, mfc::PUTLLUC).unwrap();
        assert_eq!(c.rdch(lock, ch::RD_EVENT_STAT), Ok(mfc::EVENT_LR));
        c.wrch(&mut l, lock, ch::MFC_CMD, mfc::PUTLLC).unwrap();
        assert_eq!(c.rdch(lock, ch::RD_ATOMIC_STAT), Ok(1));
    }

    #[test]
    fn putllc_succeeds_on_an_untouched_line_and_fails_on_a_changed_one() {
        let mut c = Channels::new(Flat(vec![0; 4096]));
        let mut l = ls();
        let lock = p(0x400, BASE + 0x80, 128);
        c.wrch(&mut l, lock, ch::MFC_CMD, mfc::GETLLAR).unwrap();
        assert_eq!(c.rdch(lock, ch::RD_ATOMIC_STAT), Ok(4));
        l[0x400] = 7;
        c.wrch(&mut l, lock, ch::MFC_CMD, mfc::PUTLLC).unwrap();
        assert_eq!(c.rdch(lock, ch::RD_ATOMIC_STAT), Ok(0));
        assert_eq!(c.mem.0[0x80], 7);

        c.wrch(&mut l, lock, ch::MFC_CMD, mfc::GETLLAR).unwrap();
        c.wrch(&mut l, p(0, 0, 0), ch::WR_EVENT_MASK, mfc::EVENT_LR)
            .unwrap();
        assert_eq!(c.rchcnt(ch::RD_EVENT_STAT), Ok(0));
        c.mem.0[0x81] = 1; // someone else writes the line
        assert_eq!(c.rdch(lock, ch::RD_EVENT_STAT), Ok(mfc::EVENT_LR));
        l[0x400] = 9;
        c.wrch(&mut l, lock, ch::MFC_CMD, mfc::PUTLLC).unwrap();
        assert_eq!(c.rdch(lock, ch::RD_ATOMIC_STAT), Ok(1));
        assert_eq!(c.mem.0[0x80], 7);
    }

    #[test]
    fn what_it_cannot_answer_stops_the_run_with_the_reason() {
        let mut c = Channels::new(Flat(vec![0; 4096]));
        c.wrch(&mut ls(), p(0, 0, 0), ch::WR_EVENT_MASK, mfc::EVENT_LR)
            .unwrap();
        assert_eq!(c.rdch(p(0, 0, 0), ch::RD_EVENT_STAT), Err(Stopped));
        assert!(c.stop.as_deref().unwrap().contains("event"));
        let mut c = Channels::new(Flat(vec![0; 4096]));
        assert_eq!(c.rdch(p(0, 0, 0), 29), Err(Stopped));
        assert_eq!(c.stop.as_deref(), Some("read of channel 29"));
    }
}
