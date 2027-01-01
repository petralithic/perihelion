//! The C interface: lifted code registers itself through it, and the interpreter looks code up.

use std::ffi::c_int;
use std::sync::atomic::{AtomicI32, Ordering};

use super::source::{Exact, Key, Source};
use super::table::Builder;
use super::{LS_MASK, STREAMED, branch, loaded, register, registry, resolve};
use crate::spu::ls::LS_SIZE;
use crate::spu::mfc::ctx::SpuCtx;
use crate::spu::run::SpuFn;

/// Set before `main` by lifted code that addresses the context's own local store directly
/// (`SPU_LS_IN_CONTEXT` in `spu_context.h`).
#[unsafe(no_mangle)]
pub static g_spu_ls_in_context: AtomicI32 = AtomicI32::new(0);

/// The functions registered from here on are `image`'s; 0: any image's.
#[unsafe(no_mangle)]
pub extern "C" fn spu_begin_image(image: c_int) {
    registry().image = image;
}

/// `f` is the lifted code at local store address `addr` of the image last begun.
#[unsafe(no_mangle)]
pub extern "C" fn spu_register_function(addr: u32, f: SpuFn) {
    let mut r = registry();
    let image = r.image;
    r.change(|b| {
        b.function(addr, image, f);
        true
    });
}

/// The function `image` has at `addr`.
#[unsafe(no_mangle)]
pub extern "C" fn spu_lookup(addr: u32, image: c_int) -> Option<SpuFn> {
    super::lookup(addr & LS_MASK, image)
}

/// The function a branch to `lsa` runs, or null.
///
/// # Safety
/// `ctx` is this thread's context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_lifted_lookup(ctx: *mut SpuCtx, lsa: u32) -> Option<SpuFn> {
    // SAFETY: the caller's.
    unsafe { resolve(ctx, lsa & LS_MASK) }
}

/// The functions registered for `image` are an overlay's, `size` bytes at `bytes` that are loaded
/// at `base`: they answer while that is what local store holds.
///
/// # Safety
/// `bytes` is readable for `size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_register_overlay_image(
    image: c_int,
    base: u32,
    bytes: *const u8,
    size: u32,
) {
    // SAFETY: the caller's.
    unsafe { spu_register_overlay_image_at(image, base, bytes, size, 0) }
}

/// The same, told from others by the 16 bytes at `anchor` in it instead of its first.
///
/// # Safety
/// As [`spu_register_overlay_image`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_register_overlay_image_at(
    image: c_int,
    base: u32,
    bytes: *const u8,
    size: u32,
    anchor: u32,
) {
    // Overlays stay for the life of the program. `bytes` is often guest memory, which the game
    // may write to later.
    // SAFETY: the caller's.
    let copy = unsafe { std::slice::from_raw_parts(bytes, size as usize) }.to_vec();
    register(|b| b.overlay(image, base, copy, anchor));
}

/// The overlay `image` was lifted so that it can run at any address.
#[unsafe(no_mangle)]
pub extern "C" fn spu_mark_overlay_relocatable(image: c_int) {
    register(|b| b.relocatable(image));
}

fn stream(s: Source) {
    register(|b| b.sources.push(s));
    // After the table: whoever sees it finds the source.
    STREAMED.store(true, Ordering::Release);
}

/// A load from guest address `ea` makes `image` the resident overlay.
#[unsafe(no_mangle)]
pub extern "C" fn spu_overlay_register_source(ea: u32, image: c_int) {
    stream(Source::new(Key::Address(ea), image, 0));
}

/// A load that starts with the 16 bytes at `sig` makes `image` the resident overlay.
///
/// # Safety
/// `sig` is readable for 16 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_overlay_register_sig(sig: *const [u8; 16], image: c_int) {
    // SAFETY: the caller's.
    let sig = unsafe { sig.read() };
    stream(Source::new(Key::Signature(sig), image, 0));
}

/// A load from `ea` puts `span` bytes of `image` in local store, beside other such code.
#[unsafe(no_mangle)]
pub extern "C" fn spu_overlay_register_region(ea: u32, span: u32, image: c_int) {
    if (1..=LS_SIZE).contains(&(span as usize)) {
        stream(Source::new(Key::Address(ea), image, span));
    }
}

/// The same for code lifted at `lifted_at` that can run anywhere.
#[unsafe(no_mangle)]
pub extern "C" fn spu_overlay_register_region_reloc(
    ea: u32,
    span: u32,
    lifted_at: u32,
    image: c_int,
) {
    let end = lifted_at as usize + span as usize;
    if lifted_at != 0 && span != 0 && end <= LS_SIZE {
        let s = Source::new(Key::Address(ea), image, span);
        stream(Source { lifted_at, ..s });
    }
}

/// `spu_overlay_code_segment`.
#[repr(C)]
pub struct Segment {
    lsa: u32,
    size: u32,
    bytes: *const u8,
}

/// The same for code loaded at `lsa`, with the bytes it was lifted from: it runs only while local
/// store holds those. 1 when registered, 0 when a segment is outside the span.
///
/// # Safety
/// `code` is readable for `count` segments, and each for its size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_overlay_register_verified_region(
    ea: u32,
    lsa: u32,
    span: u32,
    image: c_int,
    code: *const Segment,
    count: u32,
) -> c_int {
    let end = lsa as usize + span as usize;
    if span == 0 || end > LS_SIZE || image <= 0 || code.is_null() || count == 0 {
        return 0;
    }
    // SAFETY: the caller's.
    let code = unsafe { std::slice::from_raw_parts(code, count as usize) };
    let inside = |s: &Segment| {
        !s.bytes.is_null() && s.size != 0 && s.lsa >= lsa && s.lsa as usize + s.size as usize <= end
    };
    if !code.iter().all(inside) {
        return 0;
    }
    let parts = code
        .iter()
        // SAFETY: the caller's.
        .map(|s| unsafe {
            (
                s.lsa,
                std::slice::from_raw_parts(s.bytes, s.size as usize).into(),
            )
        })
        .collect();
    stream(Source {
        exact: Some(Exact { lsa, parts }),
        ..Source::new(Key::Address(ea), image, span)
    });
    1
}

/// `size` bytes were read from `ea` to `ls` in `ctx`'s local store.
///
/// # Safety
/// `ctx` is this thread's context, and `ls` points into its local store.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spu_overlay_note_get(ctx: *mut SpuCtx, ea: u32, ls: *const u8, size: u32) {
    // SAFETY: the caller's.
    unsafe { loaded(ctx, ea, ls.offset_from((*ctx).ls) as u32, size) }
}

/// The taskset task that starts at `entry` is `image`.
#[unsafe(no_mangle)]
pub extern "C" fn spu_taskset_register_task_entry(entry: u32, image: c_int) {
    task(|b| b.tasks.entries.push((entry & LS_MASK, image)));
}

/// The task whose ELF is at guest address `elf` is `image` while `policy` is resident.
#[unsafe(no_mangle)]
pub extern "C" fn spu_taskset_register_task_elf(elf: u32, image: c_int, policy: c_int) {
    task(|b| b.tasks.elves.push((elf & !7, image, policy)));
}

fn task(f: impl FnOnce(&mut Builder)) {
    register(f);
    branch::task_registered();
}

/// `entry` of `image` starts on another stack and never returns to its callers.
#[unsafe(no_mangle)]
pub extern "C" fn spu_register_stack_reset_entry(entry: u32, image: c_int) {
    branch::register_stack_reset(entry, image);
}
