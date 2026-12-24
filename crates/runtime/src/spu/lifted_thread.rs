//! Running an SPU thread's own code, lifted, on a host thread (ported from ps3recomp's
//! `runtime/spu/spu_lifted_thread.c`).
//!
//! When a title registered lifted code for the image an SPU thread was initialised with,
//! `sys_spu_thread_group_start` runs that: a real context whose local store holds the image's
//! segments, whose r3 to r6 hold the arguments lv2 captured, and whose pc is the image's entry.
//! lv2 (`lv2_register.c`) keeps the thread group's state machine, host threads and completion
//! events; this module lays the image into local store, sets the registers and the image the
//! registry dispatches in, and says what the stop the SPU finished on meant.

use std::ffi::c_int;

use super::ls::LS_SIZE;
use super::mfc::ctx::SpuCtx;

const LS_MASK: u32 = LS_SIZE as u32 - 1;
const STATUS_STOPPED: u32 = 0;
const STATUS_RUNNING: u32 = 1;
const STATUS_STOPPED_BY_STOP: u32 = 2;
/// `stop 0x102`: `sys_spu_thread_exit`, the thread's status in the outbound mailbox.
const STOP_THREAD_EXIT: u32 = 0x102;
/// `stop 0x101`: `sys_spu_thread_group_exit`, the group's status in the outbound mailbox.
const STOP_GROUP_EXIT: u32 = 0x101;

/// `spu_lifted_thread_desc`: what lv2 knows about an SPU thread when its group starts.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Desc {
    pub tid: u32,
    pub group_id: u32,
    /// The local store entry point, from the `sys_spu_image`.
    pub entry: u32,
    /// The guest `sys_spu_image`; 0 deploys nothing.
    pub img_ea: u32,
    /// `sys_spu_thread_argument`, as captured at initialise.
    pub args: [u64; 4],
    /// The registry id of the image, from its content; 0 asks the entry point.
    pub image_id: c_int,
}

/// `spu_lifted_thread_result`: how the thread stopped, as the group state machine needs it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub exit_status: i32,
    pub group_exit: c_int,
    pub group_status: i32,
    /// Stopped outside the documented exit protocol.
    pub faulted: c_int,
}

type SpuFn = unsafe extern "C" fn(*mut SpuCtx);

unsafe extern "C" {
    // The lifted-code registry, the dispatcher and the per-context engines (spu_channels.c,
    // spu_coherency.c).
    fn spu_have_function(addr: u32) -> c_int;
    fn spu_image_of_function(addr: u32) -> c_int;
    fn spu_indirect_branch(ctx: *mut SpuCtx);
    fn spu_run_with_halt(entry: SpuFn, ctx: *mut SpuCtx) -> c_int;
    fn spu_coh_unregister(ctx: *mut SpuCtx);
    fn spu_mfc_release(ctx: *mut SpuCtx);
}

/// `spu_context_init`: zeroes the context, points `ls` at its own store, sets the id.
pub fn reset(ctx: &mut SpuCtx, spu_id: u32) {
    // SAFETY: every field of the mirror is valid as zeroes (integers, raw pointers, atomics).
    unsafe { std::ptr::write_bytes(std::ptr::from_mut(ctx), 0, 1) };
    ctx.ls = ctx.ls_store.as_mut_ptr();
    ctx.spu_id = spu_id;
    ctx.status = STATUS_STOPPED;
}

/// Lays a `sys_spu_image`'s segments into `ls`, reading guest memory through `guest`.
///
/// `sys_spu_image { u32 type; u32 entry; sys_spu_segment* segs; s32 nsegs }` and
/// `sys_spu_segment { s32 type; u32 ls_start; s32 size; u64 src }` (0x18 bytes). COPY (1)
/// copies from the source address, FILL (2) writes the low byte of that field, INFO (4) is
/// metadata. `_sys_spu_image_import` writes the source at both +0x10 and +0x14 (readers disagree
/// on whether it is a u32 or the low half of a u64), so +0x10 is read first and +0x14 when it
/// is 0.
pub fn deploy(ls: &mut [u8; LS_SIZE], img_ea: u32, guest: impl Fn(u32, &mut [u8])) {
    let word = |ea: u32| {
        let mut b = [0u8; 4];
        guest(ea, &mut b);
        u32::from_be_bytes(b)
    };
    let segs = word(img_ea.wrapping_add(8));
    let n = word(img_ea.wrapping_add(12)).cast_signed();
    if segs == 0 {
        return;
    }
    for i in 0..n.max(0).cast_unsigned() {
        let s = segs.wrapping_add(i.wrapping_mul(0x18));
        let kind = word(s);
        let at = (word(s.wrapping_add(4)) & LS_MASK) as usize;
        let size = (word(s.wrapping_add(8)) as usize).min(LS_SIZE - at);
        let src = match word(s.wrapping_add(0x10)) {
            0 => word(s.wrapping_add(0x14)),
            v => v,
        };
        let dst = &mut ls[at..at + size];
        match kind {
            1 if src != 0 => guest(src, dst),
            2 => dst.fill(src as u8),
            _ => {}
        }
    }
}

/// Copies guest memory at `ea` into `out`.
fn guest_read(ea: u32, out: &mut [u8]) {
    let base = crate::vm::base();
    if base.is_null() {
        return;
    }
    // SAFETY: the guest space is mapped and spans every 32-bit address; byte copy.
    unsafe {
        std::ptr::copy_nonoverlapping(base.add(ea as usize), out.as_mut_ptr(), out.len());
    }
}

/// Classifies how the SPU stopped. The SPU side of `sys_spu_thread_exit` writes the status to
/// the outbound mailbox and stops with 0x102 (0x101 for the group); the stop code selects, the
/// mailbox carries the status. Anything else is a fault: the thread still exits with 0.
fn outcome(status: u32, stop_code: u32, mbox: Option<u32>) -> Outcome {
    match (status, stop_code, mbox) {
        (STATUS_STOPPED_BY_STOP, STOP_THREAD_EXIT, Some(v)) => Outcome {
            exit_status: v.cast_signed(),
            ..Outcome::default()
        },
        (STATUS_STOPPED_BY_STOP, STOP_GROUP_EXIT, Some(v)) => Outcome {
            group_exit: 1,
            group_status: v.cast_signed(),
            ..Outcome::default()
        },
        _ => Outcome {
            faulted: 1,
            ..Outcome::default()
        },
    }
}

/// `spu_lifted_thread_available`: whether there is lifted code for an image whose entry point
/// is `entry`.
#[unsafe(no_mangle)]
pub extern "C" fn spu_lifted_thread_available(entry: u32) -> c_int {
    // SAFETY: a registry query.
    unsafe { spu_have_function(entry & LS_MASK) }
}

/// `spu_lifted_thread_setup`: brings `ctx` to the state lv2 hands a freshly started SPU thread
/// (reset first, so it may be a context an earlier run left behind).
///
/// # Safety
///
/// `ctx` is null or a context no other thread uses; `d` is null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_lifted_thread_setup(ctx: *mut SpuCtx, d: *const Desc) {
    // SAFETY: the caller's contract.
    let (Some(ctx), Some(d)) = (unsafe { ctx.as_mut() }, unsafe { d.as_ref() }) else {
        return;
    };
    reset(ctx, d.tid);
    ctx.spu_group_id = d.group_id;
    ctx.pc = d.entry & LS_MASK;
    // Start in the image the entry point belongs to, not the id-0 wildcard: SPURS loads its
    // kernel, policy modules and job binaries at overlapping addresses.
    let img = if d.image_id > 0 {
        d.image_id
    } else {
        // SAFETY: a registry query.
        unsafe { spu_image_of_function(ctx.pc) }
    };
    ctx.image_id = img.max(0);
    if d.img_ea != 0 {
        // SAFETY: `ls` is the context's own store, just set by `reset`.
        let ls = unsafe { &mut *ctx.ls.cast::<[u8; LS_SIZE]>() };
        deploy(ls, d.img_ea, guest_read);
    }
    // Each u64 argument in the preferred doubleword of r3..r6; the rest stays zero. r1 stays
    // 0: an SPU image's own crt sets its stack up, and lv2 does not.
    for (r, &a) in ctx.gpr[3..7].iter_mut().zip(&d.args) {
        r[0] = (a >> 32) as u32;
        r[1] = a as u32;
    }
}

/// `spu_lifted_thread_run`: runs a context prepared by [`spu_lifted_thread_setup`] until the
/// SPU stops and classifies the stop into `out`. Called on the SPU thread's own host thread:
/// the halt landing pad and the trampoline are per thread.
///
/// # Safety
///
/// `ctx` is null or a prepared context owned by the calling thread; `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_lifted_thread_run(ctx: *mut SpuCtx, out: *mut Outcome) {
    let r = if ctx.is_null() {
        Outcome::default()
    } else {
        // SAFETY: the caller's contract; the dispatcher runs the context on this thread.
        unsafe { run(ctx) }
    };
    // SAFETY: the caller's contract.
    if let Some(out) = unsafe { out.as_mut() } {
        *out = r;
    }
}

unsafe fn run(ctx: *mut SpuCtx) -> Outcome {
    // SAFETY (every block below): `ctx` is owned by this thread, per `spu_lifted_thread_run`.
    let (id, pc, img) = unsafe { ((*ctx).spu_id, (*ctx).pc, (*ctx).image_id) };
    eprintln!("[SPU] tid=0x{id:X} RUNNING lifted image entry=0x{pc:05X} (image {img})");
    unsafe { (*ctx).status = STATUS_RUNNING };
    crate::tprof::ps3_tprof_thread(b'S' as std::ffi::c_char, id);
    // The dispatcher resolves pc in image_id and runs it; the halt pad catches a stop from
    // inside a nested call and drains the transfer chain when it returns normally.
    unsafe { spu_run_with_halt(spu_indirect_branch, ctx) };

    let c = unsafe { &mut *ctx };
    let mbox = (c.ch_out_mbox.count != 0).then_some(c.ch_out_mbox.value);
    let r = outcome(c.status, c.stop_code, mbox);
    if r.faulted == 0 {
        c.ch_out_mbox.count = 0;
    }
    eprintln!(
        "[SPU] tid=0x{:X} stopped (status=0x{:X} pc=0x{:05X} code=0x{:X}) -> status={}{}{}",
        c.spu_id,
        c.status,
        c.pc,
        c.stop_code,
        r.exit_status,
        if r.group_exit != 0 { " group-exit" } else { "" },
        if r.faulted != 0 { " FAULT" } else { "" }
    );
    // The run has ended: leave the observer set and release the private engine before a
    // restart resets the context or a destroy frees it.
    unsafe {
        spu_coh_unregister(ctx);
        spu_mfc_release(ctx);
    }
    crate::tprof::ps3_tprof_thread_exit();
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A sparse guest: word-aligned big-endian writes, zeros elsewhere.
    struct Guest(HashMap<u32, u8>);
    impl Guest {
        fn put(&mut self, ea: u32, bytes: &[u8]) {
            for (i, &b) in bytes.iter().enumerate() {
                self.0.insert(ea + i as u32, b);
            }
        }
        fn read(&self, ea: u32, out: &mut [u8]) {
            for (i, o) in out.iter_mut().enumerate() {
                *o = self.0.get(&(ea + i as u32)).copied().unwrap_or(0);
            }
        }
    }

    fn seg(kind: u32, ls: u32, size: u32, src_hi: u32, src_lo: u32) -> Vec<u8> {
        [kind, ls, size, 0, src_hi, src_lo]
            .iter()
            .flat_map(|w| w.to_be_bytes())
            .collect()
    }

    #[test]
    fn deploys_copy_and_fill_segments() {
        let mut g = Guest(HashMap::new());
        let (img, segs) = (0x1000u32, 0x2000u32);
        g.put(img + 8, &segs.to_be_bytes());
        g.put(img + 12, &4u32.to_be_bytes());
        g.put(segs, &seg(1, 0x100, 4, 0x3000, 0)); // source at +0x10
        g.put(segs + 0x18, &seg(1, 0x200, 2, 0, 0x3004)); // source only at +0x14
        g.put(segs + 0x30, &seg(2, 0x300, 3, 0xAB, 0)); // fill
        g.put(segs + 0x48, &seg(4, 0x400, 4, 0x3000, 0)); // info: not loaded
        g.put(0x3000, &[1, 2, 3, 4, 5, 6]);
        let mut ls = Box::new([0u8; LS_SIZE]);
        deploy(&mut ls, img, |ea, out| g.read(ea, out));
        assert_eq!(&ls[0x100..0x104], &[1, 2, 3, 4]);
        assert_eq!(&ls[0x200..0x203], &[5, 6, 0]);
        assert_eq!(&ls[0x300..0x304], &[0xAB, 0xAB, 0xAB, 0]);
        assert_eq!(&ls[0x400..0x404], &[0; 4]);
    }

    #[test]
    fn segment_clipped_at_local_store_end() {
        let mut g = Guest(HashMap::new());
        g.put(0x1008, &0x2000u32.to_be_bytes());
        g.put(0x100C, &1u32.to_be_bytes());
        g.put(0x2000, &seg(2, LS_SIZE as u32 - 2, 100, 0x77, 0));
        let mut ls = Box::new([0u8; LS_SIZE]);
        deploy(&mut ls, 0x1000, |ea, out| g.read(ea, out));
        assert_eq!(&ls[LS_SIZE - 3..], &[0, 0x77, 0x77]);
    }

    #[test]
    fn stop_codes_classify() {
        assert_eq!(
            outcome(STATUS_STOPPED_BY_STOP, STOP_THREAD_EXIT, Some(7)).exit_status,
            7
        );
        let g = outcome(STATUS_STOPPED_BY_STOP, STOP_GROUP_EXIT, Some(0xFFFF_FFFF));
        assert_eq!((g.group_exit, g.group_status, g.faulted), (1, -1, 0));
        assert_eq!(
            outcome(STATUS_STOPPED_BY_STOP, STOP_THREAD_EXIT, None).faulted,
            1
        );
        assert_eq!(outcome(4, 0, Some(1)).faulted, 1);
    }

    #[test]
    fn setup_sets_registers_without_image() {
        let mut o = crate::spu::mfc::ctx::test_ctx::Owned::new(0);
        let d = Desc {
            tid: 5,
            group_id: 9,
            entry: 0x4_0123,
            img_ea: 0,
            args: [0x1111_2222_3333_4444, 1, 2, 3],
            image_id: 6,
        };
        // SAFETY: an owned context and a valid descriptor.
        unsafe { spu_lifted_thread_setup(o.ctx(), &raw const d) };
        let c = o.ctx();
        assert_eq!(
            (c.spu_id, c.spu_group_id, c.pc, c.image_id),
            (5, 9, 0x123, 6)
        );
        assert_eq!(c.gpr[3], [0x1111_2222, 0x3333_4444, 0, 0]);
        assert_eq!(c.gpr[6], [0, 3, 0, 0]);
        assert_eq!(c.ls, c.ls_store.as_mut_ptr());
    }
}

/// The registry the unit tests link against (the C runtime isn't in the test binary).
#[cfg(test)]
mod test_registry {
    #[unsafe(no_mangle)]
    extern "C" fn spu_image_of_function(_addr: u32) -> std::ffi::c_int {
        0
    }
}
