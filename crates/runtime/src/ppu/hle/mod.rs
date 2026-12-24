//! Firmware imports: NID -> handler dispatch, ported from ps3recomp's
//! `runtime/ppu/ppu_hle.cpp` (MIT, see CREDITS.md).
//!
//! The lifter emits `ps3_hle_call(<NID>, ctx)` for each import stub. A call tries, in order:
//! the import's fast form ([`super::hle_fast`]), a loaded system PRX that exports the NID (the
//! real recompiled library), a context handler (reads and writes registers itself), then a
//! generic handler (r3..r10 in, r3 out). An import nothing implements answers 0 and is logged.
//!
//! Handlers come from three places: the generated unit (`ppu_hle_register_all`, the C
//! libraries' functions), `ps3_hle_register`/`ps3_hle_register_ctx` calls made at boot, and
//! the Rust ports of those libraries ([`crate::hle`] tables), which register here because the generator
//! only scans C sources.

#![allow(
    clippy::cast_possible_truncation,
    reason = "guest registers hold 32-bit words and addresses in 64-bit slots"
)]

mod host;
pub mod overrides;
mod table;

use std::ffi::{CStr, c_char, c_void};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use super::context::PpuContext;
pub use table::{CtxFn, GenericFn, Handler};
use table::{Kind, Resolved, TABLE};

/// Registers a Rust handler for `nid`. It wins over C handlers of the same NID; the first Rust
/// registration of a NID stays.
pub fn register(nid: u32, name: &'static CStr, f: Handler) {
    TABLE.set(Kind::Rust, nid, name.as_ptr(), f as *mut c_void);
}

/// Registers a C-form context handler (`void (*)(ppu_context*)`) from Rust.
pub fn register_c_ctx(nid: u32, name: &'static CStr, f: CtxFn) {
    TABLE.set(Kind::Ctx, nid, name.as_ptr(), f as *mut c_void);
}

/// Whether anything handles `nid`.
#[must_use]
pub fn has(nid: u32) -> bool {
    TABLE.find(nid).is_some_and(|s| s.resolve().is_some())
}

// ---------------------------------------------------------------------------
// Breadcrumbs the crash reporter and watchdogs read (C globals of the same layout). Every
// import writes them from whichever thread makes it, so each sits on cache lines of its own
// (128 bytes: Apple silicon's line, two of x86's) where the dispatcher's read-mostly state
// can't share a line with them.

/// A value alone on its cache lines; C sees the value at the symbol's address.
#[repr(C, align(128))]
pub struct Own<T>(pub T);

impl<T> std::ops::Deref for Own<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

/// `uint32_t g_last_hle_nid`: the last import dispatched.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static g_last_hle_nid: Own<AtomicU32> = Own(AtomicU32::new(0));

/// `const char* g_last_hle_name`: its name, `"(unimplemented)"` until a handler is found.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static g_last_hle_name: Own<AtomicPtr<c_char>> = Own(AtomicPtr::new(c"".as_ptr().cast_mut()));

const INFLIGHT: usize = 64;

/// `const char* g_hle_inflight[64]`: the import each guest thread is inside, by thread id.
#[unsafe(no_mangle)]
#[allow(non_upper_case_globals)]
pub static g_hle_inflight: Own<[AtomicPtr<c_char>; INFLIGHT]> =
    Own([const { AtomicPtr::new(std::ptr::null_mut()) }; INFLIGHT]);

fn inflight(tid: u64, name: *const c_char) {
    if let Some(s) = usize::try_from(tid)
        .ok()
        .and_then(|t| g_hle_inflight.get(t))
    {
        s.store(name.cast_mut(), Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// Diagnostics, read once.

struct Diag {
    /// `HLE_BT_EVERY=<n>`: the calling thread's guest stack every nth call it makes.
    bt_every: u32,
    /// `PS3_HLE_ARGS=<nid hex>`: r3..r10 of that import's first calls.
    args_nid: u32,
    /// `PS3_HLE_TOP=<seconds>`: the most-called imports per window.
    top_secs: u64,
    /// `PS3_HLE_PTRCHECK`: returns that look like host pointers.
    ptrcheck: bool,
    /// `PS3_EXIT_CHAIN`: the guest stack at a clean `sys_process_exit` too.
    exit_chain: bool,
}

fn env_u64(name: &str, radix: u32) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| {
            let v = v.trim();
            let v = if radix == 16 {
                v.trim_start_matches("0x").trim_start_matches("0X")
            } else {
                v
            };
            // atoi/strtoul read a leading number and stop at the rest.
            let end = v.find(|c: char| !c.is_digit(radix)).unwrap_or(v.len());
            u64::from_str_radix(&v[..end], radix).ok()
        })
        .unwrap_or(0)
}

fn diag() -> &'static Diag {
    static D: OnceLock<Diag> = OnceLock::new();
    D.get_or_init(|| Diag {
        bt_every: u32::try_from(env_u64("HLE_BT_EVERY", 10)).unwrap_or(u32::MAX),
        args_nid: env_u64("PS3_HLE_ARGS", 16) as u32,
        top_secs: env_u64("PS3_HLE_TOP", 10),
        ptrcheck: std::env::var_os("PS3_HLE_PTRCHECK").is_some(),
        exit_chain: std::env::var_os("PS3_EXIT_CHAIN").is_some(),
    })
}

/// `PS3_HLE_TRACE=N`: the first N calls from boot. -1 until read.
static TRACE_LEFT: AtomicI32 = AtomicI32::new(-1);

/// True for the first `limit` hits of `ctr` (`PS3_LOG_FIRST`).
fn log_first(ctr: &AtomicU32, limit: u32) -> bool {
    ctr.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
        (n < limit).then_some(n + 1)
    })
    .is_ok()
}

fn cname(p: *const c_char) -> String {
    if p.is_null() {
        return "?".into();
    }
    // SAFETY: names are registered C strings with static lifetime.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

#[cold]
fn bt_every(ctx: &mut PpuContext, nid: u32, every: u32) {
    static N: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
    let n = N[(ctx.thread_id & 7) as usize].fetch_add(1, Ordering::Relaxed);
    if n.is_multiple_of(every) {
        let tag = format!("hle#{n} tid={} nid=0x{nid:08X}\0", ctx.thread_id);
        let tag = CStr::from_bytes_with_nul(tag.as_bytes()).unwrap_or(c"hle");
        host::dump_stack(ctx, tag);
    }
}

#[cold]
fn trace(ctx: &PpuContext, nid: u32) {
    let g = |i: usize| ctx.gpr[i] as u32;
    eprintln!(
        "[HLETRACE] nid=0x{nid:08X} r3=0x{:08X} r4=0x{:08X} r5=0x{:08X} lr=0x{:08X}",
        g(3),
        g(4),
        g(5),
        ctx.lr as u32
    );
}

#[cold]
fn args(ctx: &PpuContext, nid: u32) {
    static N: AtomicU32 = AtomicU32::new(0);
    if log_first(&N, 6) {
        let g = |i: usize| ctx.gpr[i] as u32;
        eprintln!(
            "[hle-args] nid=0x{nid:08X} r3=0x{:08X} r4=0x{:08X} r5=0x{:08X} r6=0x{:08X} \
             r7=0x{:08X} r8=0x{:08X} r9=0x{:08X} r10=0x{:08X} lr=0x{:08X}",
            g(3),
            g(4),
            g(5),
            g(6),
            g(7),
            g(8),
            g(9),
            g(10),
            ctx.lr as u32
        );
    }
}

/// `sys_process_exit` with a nonzero code: the code pointers on the guest stack, so a log
/// says who aborted.
#[cold]
fn exit_chain(ctx: &PpuContext) {
    let sp = ctx.gpr[1] as u32;
    eprintln!(
        "[exit-chain] code=0x{:X} lr=0x{:08X} sp=0x{sp:08X}",
        ctx.gpr[3] as u32, ctx.lr as u32
    );
    let mut line = String::from("[exit-chain] codeptrs:");
    let (mut prev, mut found) = (0u32, 0);
    let mut a = sp;
    while a < sp.wrapping_add(0x3000) && a < 0x0FF0_0000 && found < 60 {
        let v = host::read32(a);
        let code =
            (0x0001_0000..0x0090_0000).contains(&v) || (0x3000_0000..0x3010_0000).contains(&v);
        if code && v != prev {
            let _ = write!(line, " {v:08X}");
            prev = v;
            found += 1;
        }
        a += 4;
    }
    eprintln!("{line}");
}

/// `PS3_HLE_TOP`: counts per import over a window, the top ten printed as it closes.
#[cold]
fn top_note(nid: u32, name: *const c_char, ctx: &PpuContext, window_s: u64) {
    struct Row {
        nid: u32,
        name: String,
        n: u32,
        tid: u32,
        lr: u32,
    }
    struct Top {
        rows: Vec<Row>,
        t0: Option<std::time::Instant>,
    }
    static TOP: Mutex<Top> = Mutex::new(Top {
        rows: Vec::new(),
        t0: None,
    });
    let mut t = TOP.lock().unwrap_or_else(PoisonError::into_inner);
    let i = match t.rows.iter().position(|r| r.nid == nid) {
        Some(i) => i,
        None if t.rows.len() < 256 => {
            t.rows.push(Row {
                nid,
                name: cname(name),
                n: 0,
                tid: 0,
                lr: 0,
            });
            t.rows.len() - 1
        }
        None => usize::MAX,
    };
    if let Some(r) = t.rows.get_mut(i) {
        r.n += 1;
        r.tid = ctx.thread_id as u32;
        r.lr = ctx.lr as u32;
    }
    let now = std::time::Instant::now();
    let Some(t0) = t.t0 else {
        t.t0 = Some(now);
        return;
    };
    if now.duration_since(t0).as_secs() < window_s {
        return;
    }
    t.t0 = Some(now);
    eprintln!("--- HLE calls (last {window_s}s) ---");
    let mut order: Vec<usize> = (0..t.rows.len()).filter(|&j| t.rows[j].n > 0).collect();
    order.sort_by_key(|&j| std::cmp::Reverse(t.rows[j].n));
    for &j in order.iter().take(10) {
        let r = &t.rows[j];
        eprintln!(
            "  {:8}  {:<36} tid={:<3} lr=0x{:08X}",
            r.n, r.name, r.tid, r.lr
        );
    }
    for r in &mut t.rows {
        r.n = 0;
    }
}

#[cold]
fn unresolved(nid: u32) {
    static N: AtomicU32 = AtomicU32::new(0);
    if log_first(&N, 40) {
        eprintln!("[hle] unresolved NID 0x{nid:08X}");
    }
}

#[cold]
fn ptrleak(nid: u32, name: *const c_char, r: u64) {
    let rv = r as u32;
    if rv >= 0x1000_0000 && rv & 0xFFFF_0000 != 0x8001_0000 && rv & 0xFFFF_0000 != 0x8002_0000 {
        static N: AtomicU32 = AtomicU32::new(0);
        if log_first(&N, 40) {
            eprintln!(
                "[PTRLEAK] NID 0x{nid:08X} {} returned 0x{rv:08X} (out-of-guest-RAM host ptr?)",
                cname(name)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch.

/// Restores the caller's TOC on every exit (`ELFv1`: the caller reloads r2 from `0x28(r1)` after
/// an import, and some handlers enter code that changes r2), clears the thread's in-flight
/// import and closes its `PS3_FTRACE` span.
struct TocGuard {
    ctx: *mut PpuContext,
    toc: u64,
    sp: u64,
    ft0: u64,
    nid: u32,
    lr: u32,
}

impl Drop for TocGuard {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: the context outlives the call it was passed to.
        let c = unsafe { &mut *self.ctx };
        c.gpr[2] = self.toc;
        host::write64(self.sp + 0x28, self.toc);
        inflight(c.thread_id, std::ptr::null());
        if self.ft0 != 0 {
            let t1 = crate::ftrace::now();
            crate::ftrace::span(
                crate::ftrace::HLE,
                c.thread_id as u32,
                self.nid,
                self.lr,
                self.ft0,
                t1,
            );
        }
    }
}

/// Dispatches one firmware import (`ps3_hle_call`).
///
/// # Safety
///
/// `ctx` is the calling thread's live context.
#[allow(
    clippy::many_single_char_names,
    reason = "c, d, f, g and r read as registers"
)]
pub unsafe fn call(nid: u32, ctx: *mut PpuContext) {
    // SAFETY: the caller's contract.
    let c = unsafe { &mut *ctx };

    if let Some(f) = super::hle_fast::lookup(nid) {
        // The fast form still writes the caller's TOC slot (upstream #805).
        let (toc, sp) = (c.gpr[2], c.gpr[1]);
        // SAFETY: a registered fast form takes the context.
        if unsafe { f(ctx.cast()) } != 0 {
            c.gpr[2] = toc;
            host::write64(sp + 0x28, toc);
            return;
        }
    }

    let d = diag();
    if d.bt_every > 0 {
        bt_every(c, nid, d.bt_every);
    }

    let _guard = TocGuard {
        ctx,
        toc: c.gpr[2],
        sp: c.gpr[1],
        ft0: if crate::ftrace::on() {
            crate::ftrace::now()
        } else {
            0
        },
        nid,
        lr: c.lr as u32,
    };
    // Vblank and flip ticks run here, on a guest thread, serialised with guest code.
    host::gcm_pump();
    g_last_hle_nid.store(nid, Ordering::Relaxed);

    let left = TRACE_LEFT.load(Ordering::Relaxed);
    if left != 0 {
        let left = if left < 0 {
            let n = i32::try_from(env_u64("PS3_HLE_TRACE", 10)).unwrap_or(i32::MAX);
            TRACE_LEFT.store(n, Ordering::Relaxed);
            n
        } else {
            left
        };
        if left > 0 {
            TRACE_LEFT.store(left - 1, Ordering::Relaxed);
            trace(c, nid);
        }
    }
    if d.args_nid != 0 && nid == d.args_nid {
        args(c, nid);
    }
    if nid == 0xE6F2_C1E7 && (c.gpr[3] as u32 != 0 || d.exit_chain) {
        exit_chain(c);
    }
    // The ABI TOC spill the real import trampoline made.
    host::write64(c.gpr[1] + 0x28, c.gpr[2]);

    // A loaded system PRX that exports this NID serves it with its real code.
    let opd = host::prx_export(nid);
    if opd != 0 {
        g_last_hle_name.store(c"(prx)".as_ptr().cast_mut(), Ordering::Relaxed);
        prx_call(c, nid, opd);
        return;
    }

    match TABLE.find(nid).and_then(table::Slot::resolve) {
        Some(Resolved::Rust(f, name)) => {
            g_last_hle_name.store(name.cast_mut(), Ordering::Relaxed);
            if d.top_secs > 0 {
                top_note(nid, name, c, d.top_secs);
            }
            inflight(c.thread_id, name);
            f(c);
            inflight(c.thread_id, std::ptr::null());
            if d.ptrcheck {
                ptrleak(nid, name, c.gpr[3]);
            }
        }
        Some(Resolved::Ctx(f, name)) => {
            g_last_hle_name.store(name.cast_mut(), Ordering::Relaxed);
            if d.top_secs > 0 {
                top_note(nid, name, c, d.top_secs);
            }
            inflight(c.thread_id, name);
            // SAFETY: a registered context handler takes the live context.
            unsafe { f(ctx) };
            inflight(c.thread_id, std::ptr::null());
        }
        Some(Resolved::Generic(f, name)) => {
            g_last_hle_name.store(name.cast_mut(), Ordering::Relaxed);
            if d.top_secs > 0 {
                top_note(nid, name, c, d.top_secs);
            }
            inflight(c.thread_id, name);
            if nid == 0xD0B1_D189 || nid == 0xDC09_357E {
                set_tile_trace(c, name);
            }
            let g = &c.gpr;
            // SAFETY: a registered generic handler; extra arguments are ignored by the callee.
            let r = unsafe { f(g[3], g[4], g[5], g[6], g[7], g[8], g[9], g[10]) };
            c.gpr[3] = r;
            if d.ptrcheck {
                ptrleak(nid, name, r);
            }
        }
        None => {
            g_last_hle_name.store(c"(unimplemented)".as_ptr().cast_mut(), Ordering::Relaxed);
            unresolved(nid);
            c.gpr[3] = 0;
        }
    }
}

/// `cellGcmSetTile` and `cellGcmSetDisplayBuffer`: their first calls' arguments, always
/// logged (display set-up is where a wrong prototype shows first).
#[cold]
fn set_tile_trace(c: &PpuContext, name: *const c_char) {
    static N: AtomicU32 = AtomicU32::new(0);
    if log_first(&N, 8) {
        let g = |i: usize| c.gpr[i] as u32;
        eprintln!(
            "[hle-trace] {} lr=0x{:08X} cia=0x{:08X} r3..r8={:08X} {:08X} {:08X} {:08X} {:08X} {:08X}",
            cname(name),
            c.lr as u32,
            c.cia as u32,
            g(3),
            g(4),
            g(5),
            g(6),
            g(7),
            g(8)
        );
    }
}

/// Runs a PRX export: its descriptor gives code and TOC; the call runs on a fresh 4 KiB-lower
/// stack slice so the library's prologue can't overwrite the caller's frame (its `std r2,
/// 40(r1)` would clobber the caller's TOC slot).
fn prx_call(c: &mut PpuContext, nid: u32, opd: u32) {
    /// Where the ninth argument is, and how many of the rest are carried over: libsre's calls
    /// have up to 14 in all.
    const STACK_ARG: u64 = 0x70;
    const STACK_ARGS: u64 = 8;
    static TRACE: OnceLock<bool> = OnceLock::new();
    let code = host::read32(opd);
    let toc = host::read32(opd + 4);
    let trace = *TRACE.get_or_init(|| std::env::var_os("SPURS_TRACE").is_some());
    if trace {
        eprintln!(
            "[SPURSTRACE] nid=0x{nid:08X} -> libsre code=0x{code:08X}  r3=0x{:08X} r4=0x{:08X} \
             r5=0x{:08X} r6=0x{:08X} lr=0x{:08X}",
            c.gpr[3] as u32, c.gpr[4] as u32, c.gpr[5] as u32, c.gpr[6] as u32, c.lr as u32
        );
    }
    c.gpr[2] = u64::from(toc);
    c.ctr = u64::from(code);
    let sp = c.gpr[1];
    let lower = (sp - 0x1000) & !0xF;
    // The callee finds its ninth argument and on above its own stack pointer, and a stack walk
    // its caller through the back chain.
    host::write64(lower, sp);
    for o in (0..8 * STACK_ARGS).step_by(8) {
        let from = (sp + STACK_ARG + o) as u32;
        let word = u64::from(host::read32(from)) << 32 | u64::from(host::read32(from + 4));
        host::write64(lower + STACK_ARG + o, word);
    }
    c.gpr[1] = lower;
    host::indirect_call(c);
    c.gpr[1] = sp;
    if trace {
        eprintln!(
            "[SPURSTRACE] nid=0x{nid:08X} RETURNED r3=0x{:08X}",
            c.gpr[3] as u32
        );
    }
}

/// Registers the generated C table and the Rust modules, and warns if nothing registered.
pub fn init() {
    host::register_generated();
    crate::hle::register_all(|nid, e| register(nid, e.name, e.handler));
    if TABLE.generic_count() == 0 {
        eprintln!(
            "\n[ps3] WARNING: no HLE handlers are registered.\n  \
             ppu_hle_register_all() registered nothing, so every firmware\n  \
             import will return 0 and the first indirect call through one lands on\n  \
             the import stub's own instruction word (a bare address like 0x39800000\n  \
             is `li r12,0`, not a function).\n  \
             Generate the table and add it to the build:\n      \
             python tools/gen_hle_nids.py --all --out src/gen/ppu_hle_nids.cpp\n  \
             See docs/GETTING_STARTED.md.\n"
        );
    }
}

pub mod ffi;

#[cfg(test)]
mod tests;
