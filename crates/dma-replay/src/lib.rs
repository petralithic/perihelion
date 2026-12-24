//! Replays MFC command streams recorded in a game (`PERIHELION_DMA_REC`, see
//! `perihelion_runtime::spu::dma_rec`) through ps3recomp's own SPU DMA and lock-line path:
//! `spu_wrch` and `spu_rdch` on fresh SPU contexts, with everything under them (the plain
//! GET/PUT path in `perihelion-runtime`, `mfc_submit`, the list and atomic commands, the lock
//! line, the reservations) as the game links it.
//!
//! [`Replay::check`] puts each command's recorded inputs in place (the bytes it reads), issues
//! it, and compares what it wrote with the recorded hash; every status read must return what it
//! returned in the game. [`Replay::pass`] issues the same stream with only what steers the path
//! put in place (a list command's list, a lost reservation where the game lost it), for timing.

use std::ffi::c_void;
use std::ptr::null_mut;

use perihelion_runtime::spu::dma_rec::{self, F_NOCHECK, F_SKIP, Kind, Mfc, Op, W_LS, W_MEM, ch};

// ---------------------------------------------------------------------------------------------
// What the SPU runtime links against outside runtime/spu: the guest space and quiet stand-ins.

/// Exported globals, as the C reads and writes them.
macro_rules! globals {
    ($($(#[$m:meta])* $name:ident: $t:ty = $v:expr;)*) => {$(
        $(#[$m])*
        #[unsafe(no_mangle)]
        #[allow(non_upper_case_globals)]
        pub static mut $name: $t = $v;
    )*};
}

/// Exported functions that do nothing and return `$v`.
macro_rules! stubs {
    ($(fn $name:ident($($a:ident: $t:ty),*) $(-> $r:ty)? = $v:expr;)*) => {$(
        #[unsafe(no_mangle)]
        pub extern "C" fn $name($($a: $t),*) $(-> $r)? {
            $(let _ = $a;)*
            $v
        }
    )*};
}

globals! {
    /// `vm_base`: the guest space ([`Guest`] maps it).
    vm_base: *mut u8 = null_mut();
    g_barrier_sync_watch: u32 = 0;
    g_spu_image_ls_start: u32 = 0;
    g_spu_image_span: u32 = 0;
    g_spu_image_src_ea: u32 = 0;
}

stubs! {
    fn ps3_ms_now() -> u64 = 0;
    fn ps3_qpc_us() -> u64 = 0;
}

/// `vm_write16` (the game's is in `ppu_loader.cpp`): a big-endian guest halfword. SPURS event
/// flags, which SPU code sets through the runtime, store with it.
///
/// # Safety
/// [`Guest::map`] has run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vm_write16(a: u64, v: u16) {
    // SAFETY: the guest space spans every 32-bit address.
    unsafe {
        vm_base
            .add(a as u32 as usize)
            .cast::<u16>()
            .write_unaligned(v.to_be());
    }
}

/// The SPU runtime's 16-byte register value (`u128` in ps3types.h), passed as two words.
#[repr(C)]
#[derive(Clone, Copy)]
pub union U128 {
    pub w: [u32; 4],
    pub d: [u64; 2],
}

#[repr(C)]
pub struct Ctx {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn spu_wrch(ctx: *mut Ctx, channel: u32, value: U128);
    fn spu_rdch(ctx: *mut Ctx, channel: u32) -> U128;
    fn spu_private_size() -> usize;
    fn spu_private_ls(ctx: *mut Ctx) -> *mut u8;
    fn spu_private_init(ctx: *mut Ctx, src: *const Ctx, ov: *const c_void, user: *mut c_void);
    fn spu_lockline_lock();
    fn spu_lockline_unlock();
    fn spu_coh_notify_write(ea: u32);
    fn spu_mfc_release(ctx: *mut Ctx);
    fn spu_coh_unregister(ctx: *mut Ctx);
}

/// The MFC engine (Rust, `perihelion_runtime::spu::mfc`), which the C channel code calls by
/// name: named here so the link keeps it, as the game's does.
#[must_use]
pub fn keep() -> [*const (); 4] {
    use perihelion_runtime::spu::mfc;
    [
        mfc::mfc_submit as *const (),
        mfc::mfc_list_stall_ack as *const (),
        mfc::mfc_engine_init as *const (),
        mfc::spu_mfc_read_list_stall_stat as *const (),
    ]
}

const LS_SIZE: usize = 0x4_0000;
const GUEST: usize = 1 << 32;

/// The 4 GiB guest space, reserved; pages commit as the replay touches them.
pub struct Guest;

impl Guest {
    /// Maps the guest space and points `vm_base` at it. Once per process.
    pub fn map() -> Self {
        // SAFETY: an anonymous private reservation, never unmapped while the process runs.
        let p = unsafe {
            libc::mmap(
                null_mut(),
                GUEST + 0x1_0000,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        assert!(
            p != libc::MAP_FAILED,
            "cannot reserve the 4 GiB guest space"
        );
        // SAFETY: set once, before any SPU runtime call.
        unsafe { vm_base = p.cast() };
        Self
    }

    /// Marks [ea, ea + n) committed for the DMA guards.
    pub fn commit(&self, ea: u32, n: u32) {
        if n == 0 {
            return;
        }
        let last = (u64::from(ea) + u64::from(n) - 1).min(u64::from(u32::MAX)) as u32;
        for p in ea >> 16..=last >> 16 {
            perihelion_runtime::spu::pagemap::mark(p);
        }
    }

    #[allow(clippy::mut_from_ref, clippy::unused_self)] // the guest space is shared by design; one thread replays
    fn mem(&self, ea: u32, n: usize) -> &mut [u8] {
        // SAFETY: inside the reservation (EAs are 32-bit, the map has 64 KiB of slack).
        unsafe { std::slice::from_raw_parts_mut(vm_base.add(ea as usize), n) }
    }
}

/// An SPU context for one recorded slot.
struct Spu {
    ctx: *mut Ctx,
    layout: std::alloc::Layout,
}

impl Spu {
    fn new() -> Self {
        // SAFETY: a size query.
        let size = unsafe { spu_private_size() };
        let layout = std::alloc::Layout::from_size_align(size, 128).unwrap();
        // SAFETY: non-zero size; spu_private_init fills it.
        let ctx = unsafe { std::alloc::alloc(layout) }.cast::<Ctx>();
        assert!(!ctx.is_null());
        // SAFETY: a fresh context with no channel override: the runtime's own MFC path.
        unsafe { spu_private_init(ctx, std::ptr::null(), std::ptr::null(), null_mut()) };
        Self { ctx, layout }
    }

    #[allow(clippy::mut_from_ref)] // the context's local store, written by the runtime too
    fn ls(&self) -> &mut [u8] {
        // SAFETY: the context's own local store.
        unsafe { std::slice::from_raw_parts_mut(spu_private_ls(self.ctx), LS_SIZE) }
    }

    #[inline]
    fn wr(&self, channel: u32, v: u32) {
        // SAFETY: a live context, used by this thread only.
        unsafe { spu_wrch(self.ctx, channel, U128 { w: [v, 0, 0, 0] }) }
    }

    #[inline]
    fn rd(&self, channel: u32) -> u32 {
        // SAFETY: as wr.
        unsafe { spu_rdch(self.ctx, channel).w[0] }
    }
}

impl Drop for Spu {
    fn drop(&mut self) {
        // SAFETY: the context is done; its engine goes back, then its memory.
        unsafe {
            spu_mfc_release(self.ctx);
            spu_coh_unregister(self.ctx);
            std::alloc::dealloc(self.ctx.cast(), self.layout);
        }
    }
}

/// One step of a replay, decoded once.
enum Step {
    Cmd {
        slot: usize,
        cmd: u32,
        lsa: u32,
        eal: u32,
        size: u32,
        tag: u32,
        tag_mask: u32,
        check: bool,
        /// The game lost this PUTLLC's reservation.
        lose: bool,
        /// Index into `pre` of what steers the path, put in place for timing too: a list
        /// command's list, the line a GETLLAR reads (the runtime backs off a line that stays the
        /// same).
        steer: Option<usize>,
        pre: Vec<(u8, u32, Vec<u8>)>,
        post: Vec<(u8, u32, u32, u64)>,
    },
    Read {
        slot: usize,
        channel: u32,
        value: u32,
        tag_mask: u32,
    },
    Write {
        slot: usize,
        channel: u32,
        value: u32,
        tag_mask: u32,
    },
}

/// Which operations a replay keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    All,
    /// Plain GET and PUT.
    Plain,
    /// GET and PUT lists.
    List,
    /// The lock-line commands and the atomic status reads.
    Atomic,
}

impl Filter {
    fn keeps(self, op: &Op) -> bool {
        let status = if self == Self::Atomic {
            ch::RD_ATOMIC_STAT
        } else {
            ch::RD_TAG_STAT
        };
        match op {
            _ if self == Self::All => true,
            Op::Cmd { mfc, .. } => match dma_rec::kind(mfc.cmd) {
                Kind::Get | Kind::Put => self == Self::Plain,
                Kind::GetList | Kind::PutList => self == Self::List,
                k => k.lock_line() && self == Self::Atomic,
            },
            Op::Chan { write, chan, .. } => !write && chan.channel == status,
        }
    }
}

/// A recorded window, ready to replay.
pub struct Replay {
    pub thread: String,
    steps: Vec<Step>,
    slots: usize,
    /// Commands issued per pass.
    pub commands: usize,
    /// Bytes moved per pass.
    pub bytes: u64,
}

/// What [`Replay::check`] found.
#[derive(Clone, Copy, Debug, Default)]
pub struct Checked {
    pub commands: u64,
    pub checked: u64,
    pub differ: u64,
    pub reads: u64,
    pub reads_differ: u64,
    /// Differing reads by channel: tag status, list stall status, atomic status, other.
    pub reads_differ_by: [u64; 4],
    /// Digest of every replayed output, to compare two builds byte for byte.
    pub digest: u64,
}

impl Checked {
    /// This and `k` (another window's) together.
    #[must_use]
    pub fn and(mut self, k: Self) -> Self {
        self.commands += k.commands;
        self.checked += k.checked;
        self.differ += k.differ;
        self.reads += k.reads;
        self.reads_differ += k.reads_differ;
        for (a, b) in self.reads_differ_by.iter_mut().zip(k.reads_differ_by) {
            *a += b;
        }
        self.digest = self.digest.rotate_left(7) ^ k.digest;
        self
    }
}

impl Replay {
    /// Decodes a window file's bytes, keeping what `filter` keeps. None for a malformed file.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn new(guest: &Guest, file: &[u8], filter: Filter) -> Option<Self> {
        let (thread, ops) = dma_rec::read(file)?;
        let ops: Vec<Op> = ops.into_iter().filter(|o| filter.keeps(o)).collect();
        let mut steps = Vec::with_capacity(ops.len());
        let (mut slots, mut commands, mut bytes) = (0usize, 0usize, 0u64);
        // Slots that issued a lock-line command in this window: before one, an atomic status
        // read reports a command from before the window.
        let mut atomic = [false; 256];
        for (i, op) in ops.iter().enumerate() {
            let (Op::Cmd { slot, .. } | Op::Chan { slot, .. }) = *op;
            let at = usize::from(slot);
            let step = match op {
                Op::Cmd { flags, .. } if flags & F_SKIP != 0 => continue,
                Op::Cmd {
                    flags,
                    mfc,
                    pre,
                    post,
                    ..
                } => {
                    let Mfc { cmd, eal, size, .. } = *mfc;
                    let k = dma_rec::kind(cmd);
                    // The game's outcome: the next atomic status read on this slot.
                    let lose = k == Kind::Putllc
                        && ops[i + 1..].iter().find_map(|o| match o {
                            Op::Chan {
                                slot: s,
                                write: false,
                                chan,
                            } if *s == slot && chan.channel == ch::RD_ATOMIC_STAT => {
                                Some(chan.value != 0)
                            }
                            _ => None,
                        }) == Some(true);
                    for &(_, a, ref b) in pre.iter().filter(|s| s.0 == W_MEM) {
                        guest.commit(a, b.len() as u32);
                    }
                    for &(w, a, n, _) in post {
                        if w == W_MEM {
                            guest.commit(a, n);
                        }
                        bytes += u64::from(n);
                    }
                    if k.lock_line() {
                        guest.commit(eal & !127, 128);
                    }
                    let list = dma_rec::list_span(cmd, eal, size).map(|s| s.0);
                    let steer = match k {
                        Kind::GetList | Kind::PutList => pre
                            .first()
                            .is_some_and(|&(w, a, _)| w == W_LS && Some(a) == list),
                        Kind::Getllar => !pre.is_empty(),
                        _ => false,
                    };
                    atomic[at] |= k.lock_line();
                    commands += 1;
                    // A PUTLLC that succeeded in the game saw the line its GETLLAR loaded. The
                    // recorder snapshots the line before taking the lock-line lock, so a store
                    // racing in (and undone, or rewritten equal) before the compare can land in
                    // the snapshot: keep the line the reservation holds instead.
                    let pre = if k == Kind::Putllc && !lose {
                        pre.iter()
                            .filter(|&&(w, a, _)| w != W_MEM || a & !127 != eal & !127)
                            .cloned()
                            .collect()
                    } else {
                        pre.clone()
                    };
                    Step::Cmd {
                        slot: at,
                        cmd,
                        lsa: mfc.lsa,
                        eal,
                        size,
                        tag: mfc.tag,
                        tag_mask: mfc.tag_mask,
                        check: flags & F_NOCHECK == 0,
                        lose,
                        steer: steer.then_some(0),
                        pre,
                        post: post.clone(),
                    }
                }
                &Op::Chan {
                    write: true, chan, ..
                } if chan.channel == ch::WR_TAG_UPDATE || chan.channel == ch::WR_LIST_STALL_ACK => {
                    Step::Write {
                        slot: at,
                        channel: chan.channel,
                        value: chan.value,
                        tag_mask: chan.tag_mask,
                    }
                }
                &Op::Chan {
                    write: false, chan, ..
                } if chan.channel != ch::RD_ATOMIC_STAT || atomic[at] => Step::Read {
                    slot: at,
                    channel: chan.channel,
                    value: chan.value,
                    tag_mask: chan.tag_mask,
                },
                Op::Chan { .. } => continue,
            };
            slots = slots.max(at + 1);
            steps.push(step);
        }
        Some(Self {
            thread,
            steps,
            slots,
            commands,
            bytes,
        })
    }

    fn spus(&self) -> Vec<Spu> {
        (0..self.slots).map(|_| Spu::new()).collect()
    }

    /// Replays the window once with every input in place, checking every output.
    #[must_use]
    pub fn check(&self, guest: &Guest) -> Checked {
        let spus = self.spus();
        let mut r = Checked::default();
        let mix = |d: u64, v: u64| (d ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
        for s in &self.steps {
            match s {
                Step::Cmd {
                    slot,
                    eal,
                    pre,
                    post,
                    check,
                    lose,
                    ..
                } => {
                    let spu = &spus[*slot];
                    for seg in pre {
                        put(guest, spu, seg);
                    }
                    if *lose {
                        lose_reservation(*eal);
                    }
                    issue(spu, s);
                    r.commands += 1;
                    if *check {
                        r.checked += 1;
                        let mut same = true;
                        for &(w, a, n, h) in post {
                            let got = if w == W_LS {
                                &spu.ls()[a as usize..(a + n) as usize]
                            } else {
                                &*guest.mem(a, n as usize)
                            };
                            let g = dma_rec::hash(got);
                            r.digest = mix(r.digest, g);
                            same &= g == h;
                        }
                        r.differ += u64::from(!same);
                    }
                }
                Step::Read {
                    slot,
                    channel,
                    value,
                    ..
                } => {
                    r.reads += 1;
                    let got = read(&spus[*slot], s);
                    r.digest = mix(r.digest, u64::from(got) | u64::from(*channel) << 32);
                    if got != *value {
                        r.reads_differ += 1;
                        r.reads_differ_by[match *channel {
                            ch::RD_TAG_STAT => 0,
                            ch::RD_LIST_STALL_STAT => 1,
                            ch::RD_ATOMIC_STAT => 2,
                            _ => 3,
                        }] += 1;
                    }
                }
                Step::Write { slot, .. } => issue(&spus[*slot], s),
            }
        }
        r
    }

    /// Fresh contexts for one timed pass, outside the timing.
    #[must_use]
    pub fn contexts(&self) -> Contexts {
        Contexts(self.spus())
    }

    /// One pass over the window on `cx` (fresh from [`Self::contexts`]): with `issue` false, only
    /// the setup it does before each command, for subtracting.
    pub fn pass(&self, guest: &Guest, cx: &Contexts, issue_cmds: bool) {
        for s in &self.steps {
            match s {
                Step::Cmd {
                    slot,
                    steer,
                    pre,
                    lose,
                    eal,
                    ..
                } => {
                    let spu = &cx.0[*slot];
                    if let Some(i) = steer {
                        put(guest, spu, &pre[*i]);
                    }
                    if *lose {
                        lose_reservation(*eal);
                    }
                    if issue_cmds {
                        issue(spu, s);
                    }
                }
                Step::Read { slot, .. } => {
                    if issue_cmds {
                        std::hint::black_box(read(&cx.0[*slot], s));
                    }
                }
                Step::Write { slot, .. } => {
                    if issue_cmds {
                        issue(&cx.0[*slot], s);
                    }
                }
            }
        }
    }
}

/// Contexts for a timed pass.
pub struct Contexts(Vec<Spu>);

#[inline]
fn issue(spu: &Spu, s: &Step) {
    match *s {
        Step::Cmd {
            cmd,
            lsa,
            eal,
            size,
            tag,
            tag_mask,
            ..
        } => {
            spu.wr(16, lsa);
            spu.wr(17, 0);
            spu.wr(18, eal);
            spu.wr(19, size);
            spu.wr(20, tag);
            spu.wr(ch::WR_TAG_MASK, tag_mask);
            spu.wr(ch::MFC_CMD, cmd);
        }
        Step::Write {
            channel,
            value,
            tag_mask,
            ..
        } => {
            spu.wr(ch::WR_TAG_MASK, tag_mask);
            spu.wr(channel, value);
        }
        Step::Read { .. } => {}
    }
}

#[inline]
fn read(spu: &Spu, s: &Step) -> u32 {
    let Step::Read {
        channel, tag_mask, ..
    } = *s
    else {
        return 0;
    };
    spu.wr(ch::WR_TAG_MASK, tag_mask);
    spu.rd(channel)
}

/// What a PPU store to the line does: under the lock line, every reservation on it is lost.
fn lose_reservation(ea: u32) {
    // SAFETY: the runtime's own lock and notify, as its PPU store path calls them.
    unsafe {
        spu_lockline_lock();
        spu_coh_notify_write(ea & !127);
        spu_lockline_unlock();
    }
}

/// Puts a recorded input segment in place.
fn put(guest: &Guest, spu: &Spu, (w, a, b): &(u8, u32, Vec<u8>)) {
    let dst = if *w == W_LS {
        &mut spu.ls()[*a as usize..*a as usize + b.len()]
    } else {
        guest.mem(*a, b.len())
    };
    dst.copy_from_slice(b);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The recorder (linked in, hooked into the C path) records a synthetic stream; the replay
    /// of what it wrote must check clean.
    #[test]
    fn record_then_replay() {
        let dir = std::env::temp_dir().join(format!("dma-replay-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // SAFETY: set before any SPU call, on the only thread that makes them.
        unsafe {
            std::env::set_var("PERIHELION_DMA_REC", &dir);
            std::env::set_var("PERIHELION_DMA_REC_DELAY_S", "0");
            std::env::set_var("PERIHELION_DMA_REC_OPS", "11");
        }
        let guest = Guest::map();
        guest.commit(0x1000_0000, 0x1_0000);
        for (i, b) in guest.mem(0x1000_0000, 0x1_0000).iter_mut().enumerate() {
            *b = (i * 7 + 3) as u8;
        }
        let spu = Spu::new();
        let cmd = |lsa: u32, eal: u32, size: u32, c: u32| {
            spu.wr(16, lsa);
            spu.wr(18, eal);
            spu.wr(19, size);
            spu.wr(20, 1);
            spu.wr(ch::WR_TAG_MASK, 2);
            spu.wr(ch::MFC_CMD, c);
        };
        spu.ls()[0x2000..0x2080].fill(0x5A);
        cmd(0x1000, 0x1000_0100, 256, 0x40); // GET
        cmd(0x2000, 0x1000_1000, 128, 0x20); // PUT
        let list: [u32; 4] = [32, 0x1000_0200, 48, 0x1000_0300];
        for (i, w) in list.iter().enumerate() {
            spu.ls()[0x3000 + 4 * i..0x3004 + 4 * i].copy_from_slice(&w.to_be_bytes());
        }
        cmd(0x4000, 0x3000, 16, 0x44); // GETL
        spu.ls()[0x7000..0x7040].fill(0xC3);
        cmd(0x7000, 0x3000, 16, 0x24); // PUTL
        cmd(0x5000, 0x1000_2000, 128, 0xD0); // GETLLAR
        assert_eq!(spu.rd(ch::RD_ATOMIC_STAT), 4);
        spu.ls()[0x5000] ^= 0xFF;
        cmd(0x5000, 0x1000_2000, 128, 0xB4); // PUTLLC
        assert_eq!(spu.rd(ch::RD_ATOMIC_STAT), 0);
        cmd(0x6000, 0x1000_3000, 128, 0xB0); // PUTLLUC
        spu.wr(ch::WR_TAG_UPDATE, 2);
        assert_eq!(spu.rd(ch::RD_TAG_STAT), 2);
        let files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(files.len(), 1, "one window");
        let bytes = std::fs::read(&files[0]).unwrap();
        let r = Replay::new(&guest, &bytes, Filter::All).unwrap();
        assert_eq!(r.commands, 7);
        guest.mem(0x1000_0000, 0x1_0000).fill(0);
        let c = r.check(&guest);
        assert_eq!((c.commands, c.checked, c.differ), (7, 7, 0));
        assert_eq!((c.reads, c.reads_differ), (3, 0));
        let cx = r.contexts();
        r.pass(&guest, &cx, true);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
