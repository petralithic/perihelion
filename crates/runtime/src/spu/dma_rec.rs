//! A recorder for the MFC command stream: every MFC command an SPU thread issues, with the bytes
//! it reads and a hash of the bytes it writes, so a replay can drive the runtime's own DMA and
//! lock-line path (`spu_wrch` / `spu_rdch` and everything under them) with a route's real
//! commands and check every result byte for byte.
//!
//! `PERIHELION_DMA_REC=<dir>` switches it on. Each SPU thread then records windows of
//! `PERIHELION_DMA_REC_OPS` operations (default 20000), one every
//! `PERIHELION_DMA_REC_GAP_MS` (default 3000) from `PERIHELION_DMA_REC_DELAY_S` seconds after
//! the first MFC command (default 20), each window one file `dma-<pid>-<n>.bin` in `<dir>`,
//! until `PERIHELION_DMA_REC_MB` megabytes (default 400) are written. Unset, a command pays one
//! relaxed load and a predicted branch.
//!
//! The runtime calls [`spu_dma_rec_pre`] before an MFC channel write (other than the parameter
//! channels) and, when it returned 1, performs the write and calls [`spu_dma_rec_post`]; it
//! calls [`spu_dma_rec_rdch`] after every channel read.
//!
//! # File format
//!
//! `PDMAREC1`, the recording thread's name (`len: u16`, then UTF-8), then operations, little-endian, each starting with `kind: u8, slot: u8,
//! flags: u8, 0: u8` (`slot` numbers the window's SPU contexts from 0 in order of first use):
//!
//! - kind 1, a command: `cmd, lsa, eal, size, tag, tag_mask: u32`, `npre, npost: u16`, then
//!   `npre` segments `where: u8, 0: [u8; 3], addr: u32, len: u32, bytes` (the bytes the command
//!   reads, as they were just before it: `where` 0 is local store, 1 guest memory), then `npost`
//!   segments `where: u8, 0: [u8; 3], addr: u32, len: u32, hash: u64` ([`hash`] of what it
//!   wrote, read just after it).
//! - kind 2, a channel read: `channel, value, tag_mask: u32`.
//! - kind 3, another MFC channel write: `channel, value, tag_mask: u32`.
//!
//! Flags: [`F_NOCHECK`] (the bytes written aren't what the bytes read predict: another thread
//! wrote meanwhile, or a title hook copied, so a replay can't check them), [`F_SKIP`] (a
//! command a replay must not issue: uncommitted memory, a malformed range, a command other than
//! GET, PUT, their lists, the lock-line commands and the barriers).

use std::cell::RefCell;
use std::ffi::{c_int, c_void};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::ls::LS_SIZE;
use super::mfc::SpuCtx;
use super::private::list_pieces;

/// The file's first eight bytes.
pub const MAGIC: &[u8; 8] = b"PDMAREC1";
/// The bytes written aren't predicted by the bytes read; a replay doesn't check them.
pub const F_NOCHECK: u8 = 1;
/// A replay must not issue this command.
pub const F_SKIP: u8 = 2;
/// Segment in local store.
pub const W_LS: u8 = 0;
/// Segment in guest memory.
pub const W_MEM: u8 = 1;

/// MFC channel numbers.
pub mod ch {
    pub const MFC_CMD: u32 = 21;
    pub const WR_TAG_MASK: u32 = 22;
    pub const WR_TAG_UPDATE: u32 = 23;
    pub const RD_TAG_STAT: u32 = 24;
    pub const RD_LIST_STALL_STAT: u32 = 25;
    pub const WR_LIST_STALL_ACK: u32 = 26;
    pub const RD_ATOMIC_STAT: u32 = 27;
    pub const WR_MS_SYNC_REQ: u32 = 9;
    pub const RD_TAG_MASK: u32 = 12;
}

const LINE: u32 = 128;

/// The hash post segments carry: 64-bit, over the bytes in order.
pub fn hash(b: &[u8]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut h = (b.len() as u64).wrapping_mul(K);
    let (words, rest) = b.as_chunks::<8>();
    for c in words {
        h = (h ^ u64::from_le_bytes(*c)).wrapping_mul(K).rotate_left(29);
    }
    for &x in rest {
        h = (h ^ u64::from(x)).wrapping_mul(K).rotate_left(29);
    }
    h ^ (h >> 31)
}

/// What a command of this value does, for the recorder and a replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Get,
    Put,
    GetList,
    PutList,
    Getllar,
    Putllc,
    Putlluc,
    Barrier,
    Other,
}

impl Kind {
    /// GETLLAR, PUTLLC or PUTLLUC.
    #[must_use]
    pub const fn lock_line(self) -> bool {
        matches!(self, Self::Getllar | Self::Putllc | Self::Putlluc)
    }
}

/// An MFC command as the SPU wrote it: the command word and the parameter channels it ran with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mfc {
    pub cmd: u32,
    pub lsa: u32,
    pub eal: u32,
    pub size: u32,
    pub tag: u32,
    pub tag_mask: u32,
}

/// Classifies an MFC command word.
pub fn kind(cmd: u32) -> Kind {
    match cmd & 0xFFFF {
        0x40..=0x42 => Kind::Get,
        0x20..=0x22 => Kind::Put,
        0x44..=0x46 => Kind::GetList,
        0x24..=0x26 => Kind::PutList,
        0xD0 => Kind::Getllar,
        0xB4 => Kind::Putllc,
        0xB0 | 0xB8 => Kind::Putlluc,
        0xC0 | 0xC8 | 0xCC => Kind::Barrier,
        _ => Kind::Other,
    }
}

/// The (LSA, EA, size) pieces a command moves, from the local store as it is now. None for a
/// command that moves nothing or that this can't describe.
pub fn pieces(
    ls: &[u8; LS_SIZE],
    cmd: u32,
    lsa: u32,
    eal: u32,
    size: u32,
) -> Option<Vec<(u32, u32, u32)>> {
    match kind(cmd) {
        Kind::Get | Kind::Put => Some(vec![(lsa, eal, size)]),
        Kind::GetList | Kind::PutList => Some(list_pieces(ls, lsa, eal, size).0),
        Kind::Getllar | Kind::Putllc | Kind::Putlluc => {
            Some(vec![(lsa & !(LINE - 1), eal & !(LINE - 1), LINE)])
        }
        Kind::Barrier | Kind::Other => None,
    }
}

/// The list itself for a list command: (LSA, bytes).
pub fn list_span(cmd: u32, eal: u32, size: u32) -> Option<(u32, u32)> {
    matches!(kind(cmd), Kind::GetList | Kind::PutList).then(|| {
        (
            eal & (LS_SIZE as u32 - 1) & !7,
            size.min(super::private::LIST_MAX) & !7,
        )
    })
}

/// `g_spu_dma_rec_on`: 1 until the first call has read the environment, then 2 when recording
/// and 0 when not. The runtime tests it before calling in.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static g_spu_dma_rec_on: AtomicI32 = AtomicI32::new(1);

unsafe extern "C" {
    static vm_base: *mut u8;
}

struct Cfg {
    dir: PathBuf,
    ops: usize,
    gap: Duration,
    delay: Duration,
    max: u64,
    start: Instant,
}

static CFG: OnceLock<Option<Cfg>> = OnceLock::new();
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static FILES: AtomicU32 = AtomicU32::new(0);

fn cfg() -> Option<&'static Cfg> {
    CFG.get_or_init(|| {
        let dir = std::env::var_os("PERIHELION_DMA_REC").map(PathBuf::from);
        let num = |k: &str, d: u64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let c = dir.map(|dir| {
            let _ = std::fs::create_dir_all(&dir);
            Cfg {
                dir,
                ops: num("PERIHELION_DMA_REC_OPS", 20_000) as usize,
                gap: Duration::from_millis(num("PERIHELION_DMA_REC_GAP_MS", 3000)),
                delay: Duration::from_secs(num("PERIHELION_DMA_REC_DELAY_S", 20)),
                max: num("PERIHELION_DMA_REC_MB", 400) << 20,
                start: Instant::now(),
            }
        });
        g_spu_dma_rec_on.store(if c.is_some() { 2 } else { 0 }, Ordering::Relaxed);
        c
    })
    .as_ref()
}

#[derive(Default)]
struct Thread {
    busy: bool,
    on: bool,
    next: Option<Instant>,
    buf: Vec<u8>,
    ops: usize,
    ctxs: Vec<usize>,
    /// The open command: its flags byte's offset, its post segments and what they should hold.
    open: Option<(usize, Vec<Post>)>,
}

struct Post {
    w: u8,
    addr: u32,
    len: u32,
    /// The hash the bytes read predict, or None when nothing predicts them (PUTLLC: either).
    want: [Option<u64>; 2],
}

thread_local! {
    static T: RefCell<Thread> = RefCell::default();
}

fn committed(ea: u32, len: u32) -> bool {
    if len == 0 || u64::from(ea) + u64::from(len) > 1 << 32 {
        return false;
    }
    (ea >> 16..=(ea + len - 1) >> 16).all(super::pagemap::known)
}

fn ls_ok(lsa: u32, len: u32) -> bool {
    (lsa as usize) < LS_SIZE && lsa as usize + len as usize <= LS_SIZE
}

/// # Safety
/// `w`/`addr`/`len` name a range [`ls_ok`] or [`committed`] accepted.
unsafe fn bytes<'a>(ls: *const u8, w: u8, addr: u32, len: u32) -> &'a [u8] {
    // SAFETY: as this function's.
    unsafe {
        let p = if w == W_LS {
            ls.add(addr as usize)
        } else {
            vm_base.add(addr as usize)
        };
        std::slice::from_raw_parts(p, len as usize)
    }
}

impl Thread {
    fn slot(&mut self, ctx: *mut c_void) -> u8 {
        let k = ctx as usize;
        let i = self.ctxs.iter().position(|&c| c == k).unwrap_or_else(|| {
            self.ctxs.push(k);
            self.ctxs.len() - 1
        });
        i.min(255) as u8
    }

    fn head(&mut self, kind: u8, slot: u8, flags: u8) -> usize {
        self.buf.extend_from_slice(&[kind, slot, flags, 0]);
        self.buf.len() - 2
    }

    fn u32s(&mut self, v: &[u32]) {
        for x in v {
            self.buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    /// Whether this thread records now, opening a window when one is due.
    fn live(&mut self, c: &Cfg) -> bool {
        if self.on {
            return true;
        }
        let now = Instant::now();
        let due = *self.next.get_or_insert(c.start + c.delay);
        if now < due || WRITTEN.load(Ordering::Relaxed) >= c.max {
            return false;
        }
        self.on = true;
        self.buf.clear();
        self.buf.extend_from_slice(MAGIC);
        let name = thread_name();
        self.buf
            .extend_from_slice(&(name.len() as u16).to_le_bytes());
        self.buf.extend_from_slice(name.as_bytes());
        self.ops = 0;
        self.ctxs.clear();
        true
    }

    fn done_op(&mut self, c: &Cfg) {
        self.ops += 1;
        if self.ops < c.ops {
            return;
        }
        self.on = false;
        self.next = Some(Instant::now() + c.gap);
        let n = FILES.fetch_add(1, Ordering::Relaxed);
        let path = c.dir.join(format!("dma-{}-{n:04}.bin", std::process::id()));
        if WRITTEN.fetch_add(self.buf.len() as u64, Ordering::Relaxed) < c.max
            && let Ok(mut f) = std::fs::File::create(path)
        {
            let _ = f.write_all(&self.buf);
        }
        self.buf = Vec::new();
    }

    /// Records a channel operation (`kind` 2, a read; 3, a write) with the tag mask it ran under.
    ///
    /// # Safety
    /// `ctx` is the calling SPU thread's live context.
    unsafe fn chan(&mut self, ctx: *mut c_void, kind: u8, channel: u32, value: u32) {
        // SAFETY: as this function's.
        let mask = unsafe { (*ctx.cast::<SpuCtx>()).mfc_tag_mask };
        let slot = self.slot(ctx);
        self.head(kind, slot, 0);
        self.u32s(&[channel, value, mask]);
    }

    /// # Safety
    /// `ctx` is the live context issuing the command.
    unsafe fn command(&mut self, ctx: *mut c_void, cmd: u32) {
        let c = ctx.cast::<SpuCtx>();
        // SAFETY: the issuing thread's own live context.
        let (ls, lsa, eal, size, tag, mask) = unsafe {
            (
                (*c).ls,
                (*c).mfc_lsa,
                (*c).mfc_eal,
                (*c).mfc_size,
                (*c).mfc_tag,
                (*c).mfc_tag_mask,
            )
        };
        // SAFETY: LS_SIZE bytes of local store.
        let lsr = unsafe { &*(ls as *const [u8; LS_SIZE]) };
        let k = kind(cmd);
        let slot = self.slot(ctx);
        let at = self.head(1, slot, 0);
        self.u32s(&[cmd, lsa, eal, size, tag, mask]);
        let counts = self.buf.len();
        self.buf.extend_from_slice(&[0; 4]);
        let mut flags = 0u8;
        let mut pre: Vec<(u8, u32, u32)> = Vec::new();
        let mut posts = Vec::new();
        if let Some(ps) = pieces(lsr, cmd, lsa & (LS_SIZE as u32 - 1), eal, size) {
            if let Some((l, n)) = list_span(cmd, eal, size) {
                if ls_ok(l, n) {
                    pre.push((W_LS, l, n));
                } else {
                    flags |= F_SKIP;
                }
            }
            for (l, e, n) in ps {
                let l = l & (LS_SIZE as u32 - 1);
                if n > 0x4000 || !ls_ok(l, n) || !committed(e, n) {
                    flags |= F_SKIP;
                    break;
                }
                // SAFETY: both ranges checked just above.
                let (hl, hm) =
                    unsafe { (hash(bytes(ls, W_LS, l, n)), hash(bytes(ls, W_MEM, e, n))) };
                // What it reads (local store, guest memory), where it writes, and what that holds after.
                let (from_ls, from_mem, w, addr, want) = match k {
                    Kind::Get | Kind::GetList | Kind::Getllar => {
                        (false, true, W_LS, l, [Some(hm), None])
                    }
                    Kind::Put | Kind::PutList | Kind::Putlluc => {
                        (true, false, W_MEM, e, [Some(hl), None])
                    }
                    Kind::Putllc => (true, true, W_MEM, e, [Some(hl), Some(hm)]),
                    Kind::Barrier | Kind::Other => continue,
                };
                pre.extend(from_ls.then_some((W_LS, l, n)));
                pre.extend(from_mem.then_some((W_MEM, e, n)));
                posts.push(Post {
                    w,
                    addr,
                    len: n,
                    want,
                });
            }
        } else if k == Kind::Other {
            flags |= F_SKIP;
        }
        if flags & F_SKIP != 0 {
            pre.clear();
            posts.clear();
        }
        self.buf[at] = flags;
        self.buf[counts..counts + 2].copy_from_slice(&(pre.len() as u16).to_le_bytes());
        self.buf[counts + 2..counts + 4].copy_from_slice(&(posts.len() as u16).to_le_bytes());
        for (w, a, n) in pre {
            self.buf.extend_from_slice(&[w, 0, 0, 0]);
            self.u32s(&[a, n]);
            // SAFETY: ranges checked above.
            self.buf.extend_from_slice(unsafe { bytes(ls, w, a, n) });
        }
        self.open = Some((at, posts));
    }

    /// # Safety
    /// `ctx` is the live context that issued the open command.
    unsafe fn finish(&mut self, ctx: *mut c_void) {
        let Some((at, posts)) = self.open.take() else {
            return;
        };
        // SAFETY: the issuing thread's own live context.
        let ls = unsafe { (*ctx.cast::<SpuCtx>()).ls };
        for p in posts {
            // SAFETY: the range was checked when the command opened.
            let h = hash(unsafe { bytes(ls, p.w, p.addr, p.len) });
            if !p.want.contains(&Some(h)) {
                self.buf[at] |= F_NOCHECK;
            }
            self.buf.extend_from_slice(&[p.w, 0, 0, 0]);
            self.u32s(&[p.addr, p.len]);
            self.buf.extend_from_slice(&h.to_le_bytes());
        }
    }
}

/// `int spu_dma_rec_pre(spu_context*, uint32_t channel, uint32_t value)`: records the start of
/// an MFC channel write. 1: the caller performs the write and then calls [`spu_dma_rec_post`].
///
/// # Safety
/// `ctx` is the calling SPU thread's live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_dma_rec_pre(ctx: *mut c_void, channel: u32, value: u32) -> c_int {
    let Some(c) = cfg() else { return 0 };
    if !matches!(
        channel,
        ch::MFC_CMD | ch::WR_TAG_UPDATE | ch::WR_LIST_STALL_ACK | ch::WR_MS_SYNC_REQ
    ) {
        return 0;
    }
    T.with_borrow_mut(|t| {
        if t.busy || !t.live(c) {
            return 0;
        }
        t.busy = true;
        if channel == ch::MFC_CMD {
            // SAFETY: as this function's.
            unsafe { t.command(ctx, value) };
        } else {
            // SAFETY: as this function's.
            unsafe { t.chan(ctx, 3, channel, value) };
        }
        1
    })
}

/// `void spu_dma_rec_post(spu_context*)`: records the end of the write [`spu_dma_rec_pre`]
/// opened.
///
/// # Safety
/// As [`spu_dma_rec_pre`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_dma_rec_post(ctx: *mut c_void) {
    let Some(c) = cfg() else { return };
    T.with_borrow_mut(|t| {
        // SAFETY: as this function's.
        unsafe { t.finish(ctx) };
        t.busy = false;
        t.done_op(c);
    });
}

/// `void spu_dma_rec_rdch(spu_context*, uint32_t channel, uint32_t value)`: records an MFC
/// status channel read and the value it returned.
///
/// # Safety
/// As [`spu_dma_rec_pre`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_dma_rec_rdch(ctx: *mut c_void, channel: u32, value: u32) {
    let Some(c) = cfg() else { return };
    if !matches!(
        channel,
        ch::RD_TAG_STAT | ch::RD_LIST_STALL_STAT | ch::RD_ATOMIC_STAT | ch::RD_TAG_MASK
    ) {
        return;
    }
    T.with_borrow_mut(|t| {
        if t.busy || !t.live(c) {
            return;
        }
        // SAFETY: as this function's.
        unsafe { t.chan(ctx, 2, channel, value) };
        t.done_op(c);
    });
}

/// One recorded operation, as [`read`] gives it.
#[derive(Clone, Debug)]
pub enum Op {
    Cmd {
        slot: u8,
        flags: u8,
        mfc: Mfc,
        /// (where, addr, bytes)
        pre: Vec<(u8, u32, Vec<u8>)>,
        /// (where, addr, len, hash)
        post: Vec<(u8, u32, u32, u64)>,
    },
    /// A channel read (`write` false) and the value it returned, or another MFC channel write.
    Chan { slot: u8, write: bool, chan: Chan },
}

/// A channel operation: the channel, the value written or read, and the tag mask it ran under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chan {
    pub channel: u32,
    pub value: u32,
    pub tag_mask: u32,
}

/// Parses one recorded window: the recording thread's name and the operations. None for a
/// malformed file.
pub fn read(b: &[u8]) -> Option<(String, Vec<Op>)> {
    let rest = b.strip_prefix(MAGIC.as_slice())?;
    let n = usize::from(u16::from_le_bytes(rest.get(..2)?.try_into().ok()?));
    let name = String::from_utf8_lossy(rest.get(2..2 + n)?).into_owned();
    let rest = &rest[2 + n..];
    let mut p = 0usize;
    let take = |p: &mut usize, n: usize| -> Option<&[u8]> {
        let s = rest.get(*p..*p + n)?;
        *p += n;
        Some(s)
    };
    let u32_ =
        |p: &mut usize| -> Option<u32> { Some(u32::from_le_bytes(take(p, 4)?.try_into().ok()?)) };
    // A segment's head: where, then the address and length.
    let seg = |p: &mut usize| Some((take(p, 4)?[0], u32_(p)?, u32_(p)?));
    let mut ops = Vec::new();
    while p < rest.len() {
        let h = take(&mut p, 4)?;
        let (kind, slot, flags) = (h[0], h[1], h[2]);
        match kind {
            1 => {
                let mfc = Mfc {
                    cmd: u32_(&mut p)?,
                    lsa: u32_(&mut p)?,
                    eal: u32_(&mut p)?,
                    size: u32_(&mut p)?,
                    tag: u32_(&mut p)?,
                    tag_mask: u32_(&mut p)?,
                };
                let c = take(&mut p, 4)?;
                let (npre, npost) = (
                    u16::from_le_bytes([c[0], c[1]]),
                    u16::from_le_bytes([c[2], c[3]]),
                );
                let pre = (0..npre)
                    .map(|_| {
                        let (w, a, n) = seg(&mut p)?;
                        Some((w, a, take(&mut p, n as usize)?.to_vec()))
                    })
                    .collect::<Option<_>>()?;
                let post = (0..npost)
                    .map(|_| {
                        let (w, a, n) = seg(&mut p)?;
                        Some((
                            w,
                            a,
                            n,
                            u64::from_le_bytes(take(&mut p, 8)?.try_into().ok()?),
                        ))
                    })
                    .collect::<Option<_>>()?;
                ops.push(Op::Cmd {
                    slot,
                    flags,
                    mfc,
                    pre,
                    post,
                });
            }
            2 | 3 => ops.push(Op::Chan {
                slot,
                write: kind == 3,
                chan: Chan {
                    channel: u32_(&mut p)?,
                    value: u32_(&mut p)?,
                    tag_mask: u32_(&mut p)?,
                },
            }),
            _ => return None,
        }
    }
    Some((name, ops))
}

/// The calling thread's name, as the platform knows it (SPU threads are named in C).
fn thread_name() -> String {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let mut b = [0u8; 64];
        // SAFETY: a 64-byte buffer for the calling thread's name, NUL-terminated on success.
        let rc = unsafe {
            libc::pthread_getname_np(libc::pthread_self(), b.as_mut_ptr().cast(), b.len())
        };
        if rc == 0 {
            let n = b.iter().position(|&c| c == 0).unwrap_or(b.len());
            return String::from_utf8_lossy(&b[..n]).into_owned();
        }
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds() {
        assert_eq!(kind(0x40), Kind::Get);
        assert_eq!(kind(0x44), Kind::GetList);
        assert_eq!(kind(0x26), Kind::PutList);
        assert_eq!(kind(0xD0), Kind::Getllar);
        assert_eq!(kind(0xB4), Kind::Putllc);
        assert_eq!(kind(0xA0), Kind::Other);
    }

    #[test]
    fn hash_differs() {
        assert_ne!(hash(&[0; 16]), hash(&[0; 17]));
        assert_ne!(hash(&[1, 2, 3]), hash(&[1, 2, 4]));
    }
}
