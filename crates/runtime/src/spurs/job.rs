//! Staging and entering one job-chain job the way Sony's job manager (jm2) does.
//!
//! A job binary is neither an SPU ELF nor a policy module: it is a raw image linked against the
//! SDK's job CRT, which runs `cellSpursJobMain2(CellSpursJobContext2*, CellSpursJob256*)`, both
//! local-store pointers. So the whole working set is laid out in local store before entry, with
//! the arithmetic of the SDK's `_cellSpursCheckJob` (1 KB alignment, scratch and stack unified,
//! 8 KB stack by default): binary, ioBuffer, oBuffer, scratch + stack, then up to four cache
//! buffers. The binary is position-independent and loads at LS 0, so the lifted code's
//! link-time addresses are exact.
//!
//! Ported from ps3recomp's `runtime/spu/spurs_job.c`, MIT, see CREDITS.md.

use std::cell::{Cell, RefCell};
use std::ffi::c_int;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};

use super::sys::{self, Entry};
use super::{env_on, first, guest, lock};
use crate::spu::lifted_thread;
use crate::spu::ls::LS_SIZE;
use crate::spu::mfc::ctx::SpuCtx;

// CellSpursJobHeader (48 bytes).
const JH_EA_BINARY: u32 = 0x00; // be u64; bit 0 = cache inhibit
const JH_SIZE_BINARY: u32 = 0x08; // be u16; bytes >> 4
const JH_SIZE_DMA_LIST: u32 = 0x0A; // be u16; bytes
const JH_USE_INOUT_BUFFER: u32 = 0x10;
const JH_SIZE_IN_OR_INOUT: u32 = 0x14;
const JH_SIZE_OUT: u32 = 0x18;
const JH_SIZE_STACK: u32 = 0x1C; // be u16; quadwords
const JH_SIZE_SCRATCH: u32 = 0x1E; // be u16; quadwords
const JH_SIZE_CACHE_DMA_LIST: u32 = 0x24; // be u32; bytes
const JH_SIZE: u32 = 0x30;

// CellSpursJobContext2 (48 bytes, in local store, big-endian).
const JC_IO_BUFFER: usize = 0x00;
const JC_CACHE_BUFFER: usize = 0x04;
const JC_SIZE_JOB_DESC: usize = 0x14;
const JC_NUM_IO_BUFFER: usize = 0x18;
const JC_NUM_CACHE_BUFFER: usize = 0x1A;
const JC_O_BUFFER: usize = 0x1C;
const JC_S_BUFFER: usize = 0x20;
const JC_DMA_TAG: usize = 0x24;
const JC_EA_JOB_DESCRIPTOR: usize = 0x28;

const JOB_DMA_TAG: u32 = 20;
const JOB_STACK_DEFAULT: u32 = 8192;
/// Where the job returns when done (a job manager would pass an address inside itself; 0
/// would re-enter the job's own entry).
const JOB_RETURN_LS: u32 = 0x3FF00;
const LS: u32 = LS_SIZE as u32;

/// `x` in whole KB; more than a local store stays that, whatever the guest says.
const fn align1k(x: u32) -> u32 {
    if x > LS { 2 * LS } else { (x + 1023) & !1023 }
}

thread_local! {
    /// The last job's outbound and interrupt mailboxes, whether it posted one, and the
    /// command it ran: the completion event that follows it on this walker carries them.
    static MBOX: Cell<Option<(u32, u32)>> = const { Cell::new(None) };
    static CMD: Cell<u32> = const { Cell::new(0) };
    /// The SPU number jobs on this thread see (`cellSpursGetCurrentSpuId`, LS 0x1C8): titles
    /// key per-SPU resources on it.
    static SPU_NUM: Cell<u32> = const { Cell::new(0) };
    /// This thread's context, reused job after job.
    static SCRATCH: RefCell<Option<Box<SpuCtx>>> = const { RefCell::new(None) };
}

/// Sets the SPU number jobs run on this thread see.
pub fn set_spu_num(n: u32) {
    SPU_NUM.with(|c| c.set(n));
}

/// Takes the mailbox the last job on this thread posted: (outbound, interrupt).
pub fn take_mbox() -> Option<(u32, u32)> {
    MBOX.with(Cell::take)
}

/// The command the last job on this thread ran (word 0 of its command block, high half).
pub fn last_cmd() -> u32 {
    CMD.with(Cell::get)
}

/// The chain whose job last ran ([`spurs_job_ls_for_handle`]).
pub static LS_HANDLE: AtomicU32 = AtomicU32::new(0);
/// The context of the most recent job, kept past its run: a title may poll the SPU that runs a
/// chain with `sys_spu_thread_read_LS`, naming it by the chain handle.
static LAST: Mutex<Option<Kept>> = Mutex::new(None);

/// A finished job's context, parked for readers of its local store.
struct Kept(Box<SpuCtx>);
// SAFETY: the context is owned outright; its raw pointers (the local store, the wait
// handles) are only dereferenced by whichever thread runs it next, after taking it back.
unsafe impl Send for Kept {}
static LAST_LS: AtomicPtr<u8> = AtomicPtr::new(std::ptr::null_mut());
static LAST_VALID: AtomicBool = AtomicBool::new(false);

/// The local store of the last job, if `handle` is the chain that ran it; null otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn spurs_job_ls_for_handle(handle: u32) -> *const u8 {
    if handle == 0
        || handle != LS_HANDLE.load(Ordering::Relaxed)
        || !LAST_VALID.load(Ordering::Acquire)
    {
        return std::ptr::null();
    }
    LAST_LS.load(Ordering::Acquire)
}

fn new_ctx() -> Box<SpuCtx> {
    // SAFETY: every field of the mirror is valid as zeroes.
    unsafe { Box::new_zeroed().assume_init() }
}

fn put32(ls: &mut [u8; LS_SIZE], o: usize, v: u32) {
    ls[o..o + 4].copy_from_slice(&v.to_be_bytes());
}

fn put16(ls: &mut [u8; LS_SIZE], o: usize, v: u16) {
    ls[o..o + 2].copy_from_slice(&v.to_be_bytes());
}

/// Lays the job's working set out in `ls`: (context LS, descriptor LS, stack top).
fn stage(
    ls: &mut [u8; LS_SIZE],
    job: u32,
    desc_size: u32,
    spu_num: u32,
) -> Option<(u32, u32, u32)> {
    let ea_bin = (guest::r64(job + JH_EA_BINARY) & !1) as u32;
    let size_bin = u32::from(guest::r16(job + JH_SIZE_BINARY)) << 4;
    let n_dma = u32::from(guest::r16(job + JH_SIZE_DMA_LIST)) / 8;
    let use_io = guest::r32(job + JH_USE_INOUT_BUFFER);
    let size_io = guest::r32(job + JH_SIZE_IN_OR_INOUT);
    let size_out = guest::r32(job + JH_SIZE_OUT);
    let size_stk = match u32::from(guest::r16(job + JH_SIZE_STACK)) << 4 {
        0 => JOB_STACK_DEFAULT,
        s => s,
    };
    let size_scr = u32::from(guest::r16(job + JH_SIZE_SCRATCH)) << 4;
    let n_cache = (guest::r32(job + JH_SIZE_CACHE_DMA_LIST) / 8).min(4);
    if size_bin == 0 || size_bin > LS {
        eprintln!("[spurs-job] job 0x{job:08X}: bad sizeBinary={size_bin} -- not run");
        return None;
    }
    guest::read(ea_bin, &mut ls[..size_bin as usize]);

    // Region bases stay valid when a region is empty: a null base would make the job read
    // its own code (it loads at LS 0) as data.
    let mut p = align1k(size_bin);
    let io_ls = p;
    p = p.saturating_add(align1k(size_io));
    let mut out_ls = p;
    p = p.saturating_add(align1k(size_out));
    if use_io != 0 && size_out == 0 {
        out_ls = io_ls;
    }
    let s_ls = p;
    let stack_top = p.saturating_add(align1k(size_scr.saturating_add(size_stk)));
    p = stack_top;

    // Cache-hinted read-only inputs, then the input DMA list into ioBuffer (16-aligned).
    let dma_base = job + JH_SIZE;
    let cache_base = dma_base + n_dma * 8;
    let mut cache_ls = [0u32; 4];
    for (k, c) in cache_ls.iter_mut().enumerate().take(n_cache as usize) {
        let e = guest::r64(cache_base + 8 * k as u32);
        let (sz, eal) = ((e >> 32) as u32, e as u32);
        if sz == 0 || eal == 0 {
            continue;
        }
        if p.saturating_add(sz) > LS {
            break;
        }
        *c = p;
        guest::read(eal, &mut ls[p as usize..(p + sz) as usize]);
        p += align1k(sz);
    }
    let mut io_cur = io_ls;
    for k in 0..n_dma {
        let e = guest::r64(dma_base + 8 * k);
        let (sz, eal) = (((e >> 32) & 0x7FFF) as u32, e as u32);
        if sz == 0 || eal == 0 {
            continue;
        }
        if io_cur + sz > LS {
            break;
        }
        guest::read(eal, &mut ls[io_cur as usize..(io_cur + sz) as usize]);
        io_cur += (sz + 15) & !15;
    }

    // The context and descriptor sit at the top of local store, where jm2's own bss would be.
    let desc_ls = LS - 0x400;
    let ctx_ls = desc_ls - 0x40;
    let dsz = if desc_size == 0 {
        256
    } else {
        desc_size.min(0x400)
    };
    if stack_top > ctx_ls {
        eprintln!(
            "[spurs-job] job 0x{job:08X}: its buffers and stack end at 0x{stack_top:X}, past its context at 0x{ctx_ls:X} -- not run"
        );
        return None;
    }
    if p > ctx_ls {
        eprintln!(
            "[spurs-job] job 0x{job:08X}: WARNING regions reach 0x{p:X}, past the context at 0x{ctx_ls:X}"
        );
    }
    guest::read(job, &mut ls[desc_ls as usize..(desc_ls + dsz) as usize]);
    let c = ctx_ls as usize;
    put32(ls, c + JC_IO_BUFFER, io_ls);
    for (k, &v) in cache_ls.iter().enumerate() {
        put32(ls, c + JC_CACHE_BUFFER + 4 * k, v);
    }
    // A "JOBCRT Ver13" crt reads an LS pointer to jm2's kernel block from the low 28 bits of
    // sizeJobDescriptor and refuses to run when it is 0; hand it the 16 free bytes after the
    // context. The same crt reads the kernel's context with absolute loads (spuNum at 0x1C8,
    // trace state at 0x175 and 0x210): overlay jm2's view there.
    let jm_iface = if &ls[0x30..0x3C] == b"JOBCRT Ver13" {
        ctx_ls + 0x30
    } else {
        0
    };
    if jm_iface != 0 {
        ls[0x170..0x180].fill(0);
        ls[0x1C0..0x1D0].fill(0);
        put32(ls, 0x1C8, spu_num);
        put32(ls, 0x1CC, JOB_DMA_TAG);
        ls[0x210..0x220].fill(0);
    }
    // sizeJobDescriptor:4 is the top nibble: 0 means 64 bytes, otherwise n * 128.
    let nib = if dsz == 64 { 0 } else { (dsz / 128) & 0xF };
    put32(ls, c + JC_SIZE_JOB_DESC, (nib << 28) | jm_iface);
    put16(ls, c + JC_NUM_IO_BUFFER, n_dma as u16);
    put16(ls, c + JC_NUM_CACHE_BUFFER, n_cache as u16);
    put32(ls, c + JC_O_BUFFER, out_ls);
    put32(ls, c + JC_S_BUFFER, s_ls);
    put32(ls, c + JC_DMA_TAG, JOB_DMA_TAG);
    put32(ls, c + JC_EA_JOB_DESCRIPTOR, 0);
    put32(ls, c + JC_EA_JOB_DESCRIPTOR + 4, job);

    static LOGS: AtomicU32 = AtomicU32::new(0);
    if first(&LOGS, 4) {
        eprintln!(
            "[spurs-job] job 0x{job:08X}: bin 0x{ea_bin:08X}+{size_bin} -> LS 0 | io=0x{io_ls:05X}({size_io}, {n_dma} dma) out=0x{out_ls:05X}({size_out}) scratch=0x{s_ls:05X}({size_scr}) stack_top=0x{stack_top:05X}({size_stk}) cache={n_cache} ctx=0x{ctx_ls:05X} desc=0x{desc_ls:05X}({dsz})"
        );
    }
    // SPURS_JOB_DESCDUMP=1: the guest descriptor, where a job's DMA addresses come from.
    static DUMPS: AtomicU32 = AtomicU32::new(0);
    if env_on("SPURS_JOB_DESCDUMP") && first(&DUMPS, 4) {
        let w: Vec<String> = (0..dsz.min(128))
            .step_by(4)
            .map(|o| format!("{:08X}", guest::r32(job + o)))
            .collect();
        eprintln!(
            "[spurs-job] desc @0x{job:08X} ({dsz} bytes): {}",
            w.join(" ")
        );
    }
    // The stack keeps the caller's 32-byte frame: the entry saves its link 16 bytes above
    // $sp, and the cache buffers start right at stack_top.
    Some((ctx_ls, desc_ls, stack_top))
}

/// Runs the job at `job` on the calling thread (`spu_workload_dispatch_job`'s runner): 0, or
/// -1 when it could not be staged.
#[unsafe(no_mangle)]
pub extern "C" fn spu_run_spurs_job(
    entry: Option<Entry>,
    image_id: c_int,
    job: u32,
    desc_size: u32,
) -> c_int {
    let Some(entry) = entry.filter(|_| job != 0) else {
        return -1;
    };
    let mut ctx = SCRATCH
        .with(|s| s.borrow_mut().take())
        .unwrap_or_else(new_ctx);
    lifted_thread::reset(&mut ctx, 0);
    let spu_num = SPU_NUM.with(Cell::get);
    let Some((ctx_ls, desc_ls, stack_top)) = stage(&mut ctx.ls_store, job, desc_size, spu_num)
    else {
        SCRATCH.with(|s| *s.borrow_mut() = Some(ctx));
        return -1;
    };
    ctx.image_id = image_id;
    ctx.gpr[1][0] = (stack_top - 32) & !15;
    ctx.gpr[0][0] = JOB_RETURN_LS;
    ctx.gpr[3][0] = ctx_ls;
    ctx.gpr[4][0] = desc_ls;
    // After its work the job's runtime jumps to LS 0 ("back to the kernel"), re-enters its
    // own crt with dead registers and halts on its parameter guard: that halt is the normal
    // end of a job.
    sys::run_lifted(entry, &mut ctx);

    let posted = |c: &crate::spu::mfc::ctx::Channel| if c.count > 0 { c.value } else { 0 };
    let (out, intr) = (posted(&ctx.ch_out_mbox), posted(&ctx.ch_out_intr_mbox));
    MBOX.with(|m| m.set((out != 0 || intr != 0).then_some((out, intr))));
    let cb = guest::r32(job + 0x4C);
    CMD.with(|c| c.set(if cb == 0 { 0 } else { guest::r32(cb) >> 16 }));
    static MBOX_LOGS: AtomicU32 = AtomicU32::new(0);
    if (out != 0 || intr != 0) && env_on("SPURS_JOB_MBOX") && first(&MBOX_LOGS, 16) {
        eprintln!("[spurs-job] job 0x{job:08X} posted mbox=0x{out:08X} intr=0x{intr:08X}");
    }
    // Keep this context readable by the chain handle; the one it replaces is this thread's
    // next scratch.
    let ls = ctx.ls_store.as_mut_ptr();
    let old = lock(&LAST).replace(Kept(ctx)).map(|k| k.0);
    LAST_LS.store(ls, Ordering::Release);
    LAST_VALID.store(true, Ordering::Release);
    SCRATCH.with(|s| *s.borrow_mut() = old);
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_regions_as_check_job_does() {
        guest::reset();
        let job = 0x1_0000;
        let bin = 0x2_0000;
        guest::st64(job, u64::from(bin) | 1);
        guest::st16(job + JH_SIZE_BINARY, 0x100 >> 4); // 256-byte binary
        guest::st16(job + JH_SIZE_DMA_LIST, 8);
        guest::st32(job + JH_SIZE_IN_OR_INOUT, 0x500);
        guest::st32(job + JH_SIZE_OUT, 0x10);
        guest::st64(job + JH_SIZE, (0x20u64 << 32) | 0x3_0000); // 32 bytes from 0x30000
        guest::fill(0x3_0000, 0xAB, 0x20);
        guest::write(bin + 0x30, b"JOBCRT Ver13");
        let mut ls = Box::new([0u8; LS_SIZE]);
        let (ctx, desc, stack_top) = stage(&mut ls, job, 0, 3).expect("staged");
        assert_eq!((ctx, desc), (LS - 0x440, LS - 0x400));
        assert_eq!(stack_top, 0x1000 + 8192);
        let rd = |o: usize| u32::from_be_bytes([ls[o], ls[o + 1], ls[o + 2], ls[o + 3]]);
        assert_eq!(rd(ctx as usize + JC_IO_BUFFER), 0x400);
        assert_eq!(rd(ctx as usize + JC_O_BUFFER), 0xC00);
        assert_eq!(rd(ctx as usize + JC_S_BUFFER), 0x1000);
        assert_eq!(ls[0x400], 0xAB);
        assert_eq!(rd(0x1C8), 3);
        // 256-byte descriptor: nibble 2, and the crt's kernel-block pointer.
        assert_eq!(
            rd(ctx as usize + JC_SIZE_JOB_DESC),
            (2 << 28) | (ctx + 0x30)
        );
        assert_eq!(rd(ctx as usize + JC_EA_JOB_DESCRIPTOR + 4), job);

        // One buffer for in and out.
        guest::st32(job + JH_USE_INOUT_BUFFER, 1);
        guest::st32(job + JH_SIZE_OUT, 0);
        stage(&mut ls, job, 0, 3).expect("staged");
        let rd = |o: usize| u32::from_be_bytes([ls[o], ls[o + 1], ls[o + 2], ls[o + 3]]);
        assert_eq!(rd(ctx as usize + JC_O_BUFFER), 0x400);
        // Sizes that don't fit, or wrap to none.
        for size in [0x4_0000, u32::MAX - 100] {
            guest::st32(job + JH_SIZE_IN_OR_INOUT, size);
            assert!(stage(&mut ls, job, 0, 3).is_none(), "{size:#X}");
        }
    }
}
