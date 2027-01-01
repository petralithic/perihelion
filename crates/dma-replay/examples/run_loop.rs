//! Times the SPU run loop (`spu::run`) on stand-ins for lifted functions: a run that halts, a
//! lifted call whose callee queues a transfer, a halt from deep inside nested calls, and indirect
//! branches into images registered over each other. The DMA replay calls the channels directly and never runs it.
//!
//! `cargo run --release -p perihelion-dma-replay --example run_loop`

#![allow(
    clippy::cast_ptr_alignment,
    reason = "the context is aligned, and so are its fields"
)]

use std::alloc::{Layout, alloc_zeroed};
use std::ffi::c_int;
use std::hint::black_box;
use std::time::Instant;

// Its C library has the rest of the run loop.
use perihelion_dma_replay as _;
use perihelion_runtime::spu::mfc::SpuCtx;
use perihelion_runtime::spu::private;

type Fun = unsafe extern "C-unwind" fn(*mut u8);

unsafe extern "C-unwind" {
    fn spu_run_with_halt(entry: Fun, ctx: *mut u8) -> c_int;
    fn spu_halt(ctx: *mut u8);
    fn spu_drain_call_full(ctx: *mut u8, ret: u32);
    fn spu_register_function(addr: u32, f: Fun);
    fn spu_begin_image(image: c_int);
    fn spu_register_overlay_image(image: c_int, base: u32, bytes: *const u8, size: u32);
    fn spu_indirect_branch(ctx: *mut u8);
}

// `spu_context` offsets (checked in `spu::mfc::ctx`).
const PC: usize = 0x4_0808;
const HOST_DEPTH: usize = 0x4_0F08;
const TRAMP_FN: usize = 0x4_1A68;

const IMAGE: usize = 0x4_081C;
const LS: usize = 0x4_0800;

const CALLS: u32 = 1000;
const DEPTH: u32 = 20;

unsafe fn word<'a>(ctx: *mut u8, at: usize) -> &'a mut u32 {
    unsafe { &mut *ctx.add(at).cast() }
}

unsafe fn queue(ctx: *mut u8, f: Fun) {
    unsafe { *ctx.add(TRAMP_FN).cast::<Option<Fun>>() = Some(f) };
}

/// As the lifter brackets a `brsl`.
unsafe fn call(ctx: *mut u8, f: Fun, to: u32, ret: u32) {
    unsafe {
        *word(ctx, 0) = ret;
        *word(ctx, PC) = to;
        *word(ctx, HOST_DEPTH) += 1;
        f(ctx);
        spu_drain_call_full(ctx, ret);
        *word(ctx, HOST_DEPTH) -= 1;
    }
}

unsafe extern "C-unwind" fn halts(ctx: *mut u8) {
    unsafe { spu_halt(ctx) }
}

unsafe extern "C-unwind" fn tail(ctx: *mut u8) {
    unsafe {
        *word(ctx, 16) = black_box(*word(ctx, 16)) + 1;
        *word(ctx, PC) = *word(ctx, 0);
    }
}

unsafe extern "C-unwind" fn callee(ctx: *mut u8) {
    unsafe {
        *word(ctx, PC) = 0x300;
        queue(ctx, tail);
    }
}

unsafe extern "C-unwind" fn calls(ctx: *mut u8) {
    for _ in 0..CALLS {
        unsafe { call(ctx, callee, 0x200, 0x104) };
    }
    unsafe { spu_halt(ctx) }
}

unsafe extern "C-unwind" fn nests(ctx: *mut u8) {
    unsafe {
        if *word(ctx, HOST_DEPTH) == DEPTH {
            spu_halt(ctx);
        }
        call(ctx, nests, 0x400, 0x404);
    }
}

const LOW: u32 = 0x1_0000;
const HIGH: u32 = 0x2_0000;
const LAST: c_int = 20;

unsafe extern "C-unwind" fn lands(ctx: *mut u8) {
    unsafe { *word(ctx, 16) = black_box(*word(ctx, 16)) + 1 };
}

/// Branches to `N` functions in turn from `BASE`, 16 bytes apart.
unsafe extern "C-unwind" fn branches<const BASE: u32, const N: u32>(ctx: *mut u8) {
    unsafe {
        for i in 0..CALLS {
            *word(ctx, PC) = BASE + i.wrapping_mul(0x9E37_79B1) % N * 16;
            spu_indirect_branch(ctx);
        }
        spu_halt(ctx);
    }
}

/// Images 10 to 20 with 4096 functions each at the same places, and image 21, an overlay that is
/// in local store.
unsafe fn images(ctx: *mut u8) {
    unsafe {
        for image in 10..=LAST {
            spu_begin_image(image);
            for i in 0..4096 {
                spu_register_function(LOW + i * 16, lands);
            }
        }
        let ls = *ctx.add(LS).cast::<*mut u8>();
        let code: Vec<u8> = (0..0x4000_u32).map(|i| (i * 7) as u8 | 1).collect();
        let code = &*code.leak();
        ls.add(HIGH as usize)
            .copy_from_nonoverlapping(code.as_ptr(), code.len());
        spu_begin_image(LAST + 1);
        for i in 0..0x400 {
            spu_register_function(HIGH + i * 16, lands);
        }
        spu_register_overlay_image(LAST + 1, HIGH, code.as_ptr(), code.len() as u32);
        spu_begin_image(0);
        *word(ctx, IMAGE) = LAST.cast_unsigned();
    }
}

fn main() {
    // SAFETY: a context used by this thread only.
    let ctx = unsafe {
        let c = alloc_zeroed(Layout::new::<SpuCtx>().align_to(128).unwrap());
        private::fresh(c.cast());
        for (a, f) in [(0x200, callee as Fun), (0x300, tail), (0x400, nests)] {
            spu_register_function(a, f);
        }
        c
    };
    let time = |name: &str, entry: Fun, runs: u32, per: u32| {
        let mut best = f64::MAX;
        for _ in 0..40 {
            let t = Instant::now();
            for _ in 0..runs {
                // SAFETY: as above.
                assert_eq!(unsafe { spu_run_with_halt(entry, ctx) }, 1);
            }
            best = best.min(t.elapsed().as_secs_f64() * 1e9 / f64::from(runs * per));
        }
        println!("| {name} | {best:.1} |");
    };
    time("run and halt", halts, 20_000, 1);
    time("call with a transfer", calls, 100, CALLS);
    time("halt 20 calls deep", nests, 5_000, 1);
    // SAFETY: as above.
    unsafe { images(ctx) };
    time("branch, 16 targets", branches::<LOW, 16>, 100, CALLS);
    time("branch, 4096 targets", branches::<LOW, 4096>, 100, CALLS);
    time(
        "branch into an overlay, 16 targets",
        branches::<HIGH, 16>,
        100,
        CALLS,
    );
    time(
        "branch into an overlay, 1024 targets",
        branches::<HIGH, 1024>,
        100,
        CALLS,
    );
    // SAFETY: as above.
    assert_eq!(unsafe { *word(ctx, 16) }, 40 * 100 * CALLS * 5);
}
