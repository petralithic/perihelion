//! The MFC lock-line commands (GETLLAR, PUTLLC, PUTLLUC and PUTQLLUC) without the C path's
//! diagnostics.
//!
//! ps3recomp's `spu_mfc_atomic_run` (`runtime/spu/spu_channels.c`, MIT, Copyright (c) 2026 Ned
//! Heller / sp00nznet and contributors, notice in `ps3recomp/LICENSE`) runs every lock-line
//! command past about a dozen diagnostics, each gated on an environment variable read into a
//! static of its own, plus a thread-local spin counter (a call on Darwin) on every GETLLAR. An
//! SPU job that syncs its lanes through a lock line pays all of that on every poll.
//! [`spu_mfc_atomic_plain`] is that function with no diagnostic switched on: the same
//! reservation protocol (the lock-free fast reservation or the locked one), the same copies,
//! the same compare and commit of only the bytes the SPU changed, the same notices, hooks and
//! idle backoff, in the same order. Anything it doesn't take (a diagnostic on, uncommitted
//! guest memory) goes to the C path unchanged. Left out: the C path's `[spu-spin]` report after
//! four million GETLLARs of one line in a row, which is a message only.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};

const LINE: usize = 128;

/// What the runtime hands over for one lock-line command (`spu_mfc_atomic_args` in
/// `spu_channels.c`): the issuing context's state the command reads and writes, and the hooks
/// as they are now.
#[repr(C)]
pub struct AtomicArgs {
    pub spu: *mut c_void,
    /// The SPU's local store, 256 KiB.
    pub ls: *mut u8,
    pub vm_base: *mut u8,
    /// `g_vm_page_bitmap` (8 KiB).
    pub committed: *const u8,
    /// `ctx->resv_line`: the line as GETLLAR read it.
    pub resv_line: *mut u8,
    pub resv_ea: *mut u32,
    pub resv_valid: *mut c_int,
    pub atomic_stat: *mut u32,
    pub dbg_getllar: *mut u64,
    /// `g_spu_coh_soft_enter_fn`.
    pub soft_enter: Option<unsafe extern "C" fn(ea: u32, n: u32)>,
    /// `g_spu_line_commit_hook`.
    pub line_commit_hook: Option<unsafe extern "C" fn(line: u32)>,
    /// `g_spu_xfer_hook`.
    pub xfer_hook: Option<super::mfc::XferHook>,
    pub cmd: u32,
    pub lsa: u32,
    pub eal: u32,
}

unsafe extern "C" {
    fn spu_coh_reserve_fast(ctx: *mut c_void, ea: u32) -> c_int;
    fn spu_coh_reserve(ctx: *mut c_void, ea: u32);
    fn spu_lockline_lock();
    fn spu_lockline_unlock();
    fn spu_coh_notify_write(ea: u32);
    fn spu_getllar_idle_backoff(ctx: *const c_void, ea: u32, line: *const u8);
    fn yz_lockstep_tick(ctx: *mut c_void);
    fn spu_taskset_line_committed(line: u32);
}

/// The environment variables whose diagnostics sit on the lock-line path. With any set, the C
/// path takes every lock-line command. `SPU_ATOMIC_C` is this path's own switch.
const DIAG_ENV: &str = "SPU_POLLTRACE SPU_ATOMTRACE SPU_ATOM_EA SPU_LLARWATCH SPU_PUTLLC_WHY \
    SPU_LINEWATCH SPU_LOCKGUARD SPU_ATOMIC_C";

fn quiet() -> bool {
    static QUIET: OnceLock<bool> = OnceLock::new();
    *QUIET.get_or_init(|| {
        DIAG_ENV
            .split_whitespace()
            .all(|v| std::env::var_os(v).is_none())
    })
}

/// The 128-byte line at `p`, read as eight 16-byte words. Guest memory can change under a
/// lock-free PPU store while it is read, as in the C path; a torn read only makes a compare
/// fail, which the protocol allows.
///
/// # Safety
///
/// `p` is valid for 128 bytes.
#[inline(always)]
unsafe fn load(p: *const u8) -> [u128; 8] {
    // SAFETY: as this function's; unaligned reads.
    unsafe { std::array::from_fn(|i| p.add(i * 16).cast::<u128>().read_volatile()) }
}

/// # Safety
///
/// `p` is valid for 128 bytes of writes.
#[inline(always)]
unsafe fn store(p: *mut u8, v: &[u128; 8]) {
    for (i, w) in v.iter().enumerate() {
        // SAFETY: as this function's; unaligned writes.
        unsafe { p.add(i * 16).cast::<u128>().write_unaligned(*w) };
    }
}

/// PUTLLC's commit: only the bytes the SPU changed since GETLLAR (`ls` against `old`) go to
/// `mem`. A quadword whose every byte changed is stored whole; otherwise byte by byte, so a PPU
/// store racing into the unchanged bytes of the line survives (the C path's
/// `spu_putllc_commit_changed`, for the same reason).
///
/// # Safety
///
/// `mem` is valid for 128 bytes of writes.
unsafe fn commit_changed(mem: *mut u8, ls: &[u128; 8], old: &[u128; 8]) {
    for i in 0..8 {
        let d = ls[i] ^ old[i];
        if d == 0 {
            continue;
        }
        let every = (0..16).all(|k| (d >> (k * 8)) & 0xFF != 0);
        // SAFETY: inside the 128-byte line.
        unsafe {
            let q = mem.add(i * 16);
            if every {
                q.cast::<u128>().write_unaligned(ls[i]);
            } else {
                let (n, o) = (ls[i].to_ne_bytes(), old[i].to_ne_bytes());
                for k in 0..16 {
                    if n[k] != o[k] {
                        q.add(k).write_volatile(n[k]);
                    }
                }
            }
        }
    }
}

/// `int spu_mfc_atomic_plain(const spu_mfc_atomic_args*)`: runs a lock-line command as
/// `spu_mfc_atomic` would with no diagnostic on and returns 1, or does nothing and returns 0
/// (the C path then takes it). The caller passes only the four lock-line commands, and only
/// while the line ring, the watch address and the barrier watch are off.
///
/// # Safety
///
/// `a` points to valid arguments: the issuing context's own fields, used by this thread only
/// apart from the reservation fields (which other threads change only through the coherence
/// functions, as in C), `ls` its 256 KiB local store, `vm_base` the guest space, `committed`
/// the 8 KiB page bitmap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_mfc_atomic_plain(a: *const AtomicArgs) -> c_int {
    if !quiet() {
        return 0;
    }
    // SAFETY: the caller passes valid arguments.
    let a = unsafe { &*a };
    let ea = a.eal & !(LINE as u32 - 1);
    let lsa = a.lsa & (super::ls::LS_SIZE as u32 - 1) & !(LINE as u32 - 1);
    // SAFETY: the 8 KiB bitmap.
    let committed = unsafe { &*a.committed.cast::<[u8; 8192]>() };
    if committed[(ea >> 19) as usize] >> ((ea >> 16) & 7) & 1 == 0 {
        return 0;
    }
    // SAFETY: the line is inside local store and committed guest memory; the context's fields
    // are valid; the reservation fields are shared with the coherence functions, which use
    // relaxed atomics on them, as here.
    unsafe {
        let ls = a.ls.add(lsa as usize);
        let mem = a.vm_base.add(ea as usize);
        let resv_ea = AtomicU32::from_ptr(a.resv_ea);
        let resv_valid = AtomicI32::from_ptr(a.resv_valid);
        match a.cmd {
            0xD0 => {
                yz_lockstep_tick(a.spu);
                let fast = spu_coh_reserve_fast(a.spu, ea) != 0;
                if !fast {
                    spu_lockline_lock();
                    spu_coh_reserve(a.spu, ea);
                }
                let line = load(mem);
                store(ls, &line);
                store(a.resv_line, &line);
                if !fast {
                    resv_ea.store(ea, Ordering::Relaxed);
                    resv_valid.store(1, Ordering::Relaxed);
                }
                *a.atomic_stat = 4;
                AtomicU64::from_ptr(a.dbg_getllar).fetch_add(1, Ordering::Relaxed);
                if !fast {
                    spu_lockline_unlock();
                }
                spu_getllar_idle_backoff(a.spu, ea, ls);
            }
            0xB4 => {
                spu_lockline_lock();
                let old = load(a.resv_line);
                let ok = resv_valid.load(Ordering::Relaxed) != 0
                    && resv_ea.load(Ordering::Relaxed) == ea
                    && load(mem) == old;
                if ok {
                    commit_changed(mem, &load(ls), &old);
                    resv_valid.store(0, Ordering::Relaxed);
                    spu_coh_notify_write(ea);
                }
                *a.atomic_stat = u32::from(!ok);
                resv_valid.store(0, Ordering::Relaxed);
                spu_lockline_unlock();
                if ok {
                    committed_hooks(a, ea);
                }
            }
            0xB0 | 0xB8 => {
                spu_lockline_lock();
                if let Some(f) = a.soft_enter {
                    f(ea, LINE as u32);
                }
                store(mem, &load(ls));
                spu_coh_notify_write(ea);
                resv_valid.store(0, Ordering::Relaxed);
                *a.atomic_stat = 2;
                spu_lockline_unlock();
                committed_hooks(a, ea);
            }
            _ => return 0,
        }
        if let Some(h) = a.xfer_hook {
            h(a.spu, a.cmd, a.lsa & !(LINE as u32 - 1), ea, LINE as u32);
        }
    }
    1
}

/// After a committed PUTLLC or PUTLLUC: the taskset bookkeeping and the title's line hook.
///
/// # Safety
///
/// As [`spu_mfc_atomic_plain`].
unsafe fn committed_hooks(a: &AtomicArgs, ea: u32) {
    // SAFETY: valid functions.
    unsafe {
        spu_taskset_line_committed(ea);
        if let Some(h) = a.line_commit_hook {
            h(ea);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_changed_bytes_only() {
        let mut mem = [7u8; 128];
        let old = [0u128; 8];
        let mut ls = [0u128; 8];
        ls[0] = 0xFF; // one byte changed in quadword 0
        ls[1] = u128::MAX; // every byte changed in quadword 1
        // SAFETY: a 128-byte buffer.
        unsafe { commit_changed(mem.as_mut_ptr(), &ls, &old) };
        assert_eq!(mem[0], 0xFF);
        assert_eq!(&mem[1..16], &[7; 15]);
        assert_eq!(&mem[16..32], &[0xFF; 16]);
        assert_eq!(&mem[32..], &[7; 96]);
    }
}
