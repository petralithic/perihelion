//! The C names of [`super`] (`libs/video/rsx_vertex_compact.h`) for the draw engine and the
//! D3D12 renderer, which are still C.

use std::ffi::{c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::remap::Remap;
use super::{GuestPtrFn, Layout, NUM_ATTR, Plan, Ref, Regs, topology_indexed};

/// `rsx_vertex_remap`: the occurrence map the draw engine reads, and the Rust tables behind it
/// (null until the first build). All-zero is empty.
#[repr(C)]
pub struct CRemap {
    occurrence_to_unique: *const u32,
    state: *mut Remap,
}

/// `void rsx_vertex_layout_plan_init(rsx_vertex_layout_plan* plan, u32 input_mask)`.
///
/// # Safety
///
/// `plan` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vertex_layout_plan_init(plan: *mut Layout, input_mask: u32) {
    // SAFETY: the caller's contract.
    if let Some(p) = unsafe { plan.as_mut() } {
        *p = Layout::new(input_mask);
    }
}

/// `void rsx_vertex_fetch_plan_init(rsx_vertex_fetch_plan* plan, const rsx_dispatch* rsx,
/// const rsx_vertex_layout_plan* layout, rsx_vertex_guest_ptr_fn guest_ptr, void* user)`.
///
/// # Safety
///
/// Each pointer is null or valid; `rsx` is a live dispatcher.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vertex_fetch_plan_init(
    plan: *mut Plan,
    rsx: *const c_void,
    layout: *const Layout,
    guest_ptr: Option<GuestPtrFn>,
    guest_user: *mut c_void,
) {
    if rsx.is_null() {
        return;
    }
    // SAFETY: the caller's contract.
    if let (Some(p), Some(l)) = unsafe { (plan.as_mut(), layout.as_ref()) } {
        // SAFETY: a live dispatcher.
        *p = Plan::new(&unsafe { Regs::of(rsx) }, l, guest_ptr, guest_user);
    }
}

/// `u32 rsx_vertex_inline_layout(const rsx_dispatch* rsx, u32 offsets[16])`: the inline vertex
/// size, and each attribute's offset when `offsets` is not null.
///
/// # Safety
///
/// `rsx` is a live dispatcher; `offsets` is null or holds 16 words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vertex_inline_layout(rsx: *const c_void, offsets: *mut u32) -> u32 {
    // SAFETY: the caller's contract.
    let (off, stride) = unsafe { Regs::of(rsx) }.inline_layout();
    // SAFETY: 16 words.
    if let Some(o) = unsafe { offsets.cast::<[u32; NUM_ATTR]>().as_mut() } {
        *o = off;
    }
    stride
}

/// `void rsx_vertex_fetch_plan_set_inline(rsx_vertex_fetch_plan* plan,
/// const rsx_dispatch* rsx, const u8* data, u32 bytes)`.
///
/// # Safety
///
/// `plan` is null or valid; `rsx` null or a live dispatcher; `data` holds `bytes` bytes for
/// as long as the plan is used.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vertex_fetch_plan_set_inline(
    plan: *mut Plan,
    rsx: *const c_void,
    data: *const u8,
    bytes: u32,
) {
    // SAFETY: the caller's contract.
    let Some(p) = (unsafe { plan.as_mut() }) else {
        return;
    };
    // SAFETY: a live dispatcher when not null.
    let r = (!rsx.is_null()).then(|| unsafe { Regs::of(rsx) });
    p.set_inline(r.as_ref(), data, bytes);
}

/// References `refs[..count]` as a slice (empty when null).
///
/// # Safety
///
/// `refs` is null or holds `count` references.
unsafe fn refs_of<'a>(refs: *const Ref, count: u32) -> &'a [Ref] {
    if refs.is_null() || count == 0 {
        &[]
    } else {
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts(refs, count as usize) }
    }
}

/// `void rsx_vertex_fetch_plan_prepare(rsx_vertex_fetch_plan* plan, const rsx_vertex_ref*
/// refs, u32 count)`.
///
/// # Safety
///
/// `plan` is null or an initialised plan; `refs` is null or holds `count` references.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vertex_fetch_plan_prepare(
    plan: *mut Plan,
    refs: *const Ref,
    count: u32,
) {
    // SAFETY: the caller's contract.
    if let Some(p) = unsafe { plan.as_mut() } {
        p.prepare(unsafe { refs_of(refs, count) });
    }
}

/// `int rsx_vertex_fetch_attr_value(const rsx_vertex_fetch_plan* plan, u32 attr,
/// const rsx_vertex_ref* ref, float* value)`: 0 when attribute 0 has no data.
///
/// # Safety
///
/// `plan` is a prepared plan, `r` a reference, `value` 4 writable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vertex_fetch_attr_value(
    plan: *const Plan,
    attr: u32,
    r: *const Ref,
    value: *mut f32,
) -> c_int {
    // SAFETY: the caller's contract.
    let v = unsafe { (*plan).attr_value(attr as usize & (NUM_ATTR - 1), *r) };
    v.map_or(0, |v| {
        // SAFETY: 4 floats.
        unsafe { value.cast::<[f32; 4]>().write_unaligned(v) };
        1
    })
}

/// `int rsx_vertex_fetch_one(const rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* ref,
/// u8* out)`: one vertex in layout order; 0 when a pointer is missing or attribute 0 has no
/// data.
///
/// # Safety
///
/// `plan` is null or prepared; `r` null or a reference; `out` null or `layout.stride` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vertex_fetch_one(
    plan: *const Plan,
    r: *const Ref,
    out: *mut u8,
) -> c_int {
    // SAFETY: the caller's contract.
    let (Some(p), Some(r)) = (unsafe { plan.as_ref() }, unsafe { r.as_ref() }) else {
        return 0;
    };
    let stride = p.layout.stride as usize;
    let out: &mut [u8] = match (out.is_null(), stride) {
        (_, 0) => &mut [],
        (true, _) => return 0,
        // SAFETY: `stride` writable bytes.
        (false, _) => unsafe { std::slice::from_raw_parts_mut(out, stride) },
    };
    // SAFETY: a prepared plan.
    c_int::from(unsafe { p.fetch_one(*r, out) })
}

/// `int rsx_vertex_fetch_many(const rsx_vertex_fetch_plan* plan, const rsx_vertex_ref* refs,
/// u32 count, u8* out)`: [`rsx_vertex_fetch_one`] for each reference into consecutive
/// vertices. 0 when a pointer is missing or attribute 0 has no data for some vertex.
///
/// # Safety
///
/// `plan` is null or prepared for these references; `refs` holds `count` references; `out`
/// holds `count * layout.stride` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vertex_fetch_many(
    plan: *const Plan,
    refs: *const Ref,
    count: u32,
    out: *mut u8,
) -> c_int {
    // SAFETY: the caller's contract.
    let Some(p) = (unsafe { plan.as_ref() }) else {
        return 0;
    };
    if (refs.is_null() && count != 0) || (out.is_null() && p.layout.stride != 0 && count != 0) {
        return 0;
    }
    // SAFETY: the caller's contract.
    c_int::from(unsafe { super::fetch_many(p, refs_of(refs, count), out) })
}

/// `int rsx_vertex_remap_build(rsx_vertex_remap* remap, rsx_vertex_ref* refs, u32 count,
/// u32* unique_count)`: [`Remap::build`]; 0 on a missing pointer or too many references.
///
/// # Safety
///
/// `remap` is null or zeroed or built here; `refs` holds `count` references; `unique_count`
/// is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vertex_remap_build(
    remap: *mut CRemap,
    refs: *mut Ref,
    count: u32,
    unique_count: *mut u32,
) -> c_int {
    // SAFETY: the caller's contract.
    let (Some(c), Some(unique)) = (unsafe { remap.as_mut() }, unsafe { unique_count.as_mut() })
    else {
        return 0;
    };
    if refs.is_null() && count != 0 {
        return 0;
    }
    *unique = count;
    let refs: &mut [Ref] = if count == 0 {
        &mut []
    } else {
        // SAFETY: `count` references.
        unsafe { std::slice::from_raw_parts_mut(refs, count as usize) }
    };
    if c.state.is_null() {
        c.state = Box::into_raw(Box::default());
    }
    // SAFETY: made by Box::into_raw above or in an earlier build.
    let state = unsafe { &mut *c.state };
    let Ok(Some(n)) = catch_unwind(AssertUnwindSafe(|| state.build(refs))) else {
        return 0;
    };
    *unique = n;
    c.occurrence_to_unique = state.occurrences().as_ptr();
    1
}

/// `void rsx_vertex_remap_destroy(rsx_vertex_remap* remap)`: frees the tables and zeroes it.
///
/// # Safety
///
/// `remap` is null or a remap of [`rsx_vertex_remap_build`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vertex_remap_destroy(remap: *mut CRemap) {
    // SAFETY: the caller's contract.
    let Some(c) = (unsafe { remap.as_mut() }) else {
        return;
    };
    if !c.state.is_null() {
        // SAFETY: made by Box::into_raw in a build.
        drop(unsafe { Box::from_raw(c.state) });
    }
    c.state = std::ptr::null_mut();
    c.occurrence_to_unique = std::ptr::null();
}

/// `int rsx_vertex_topology_plan(u32 primitive, int refs_remapped, int* indexed)`: 0 for a
/// primitive the renderer does not draw.
///
/// # Safety
///
/// `indexed` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsx_vertex_topology_plan(
    primitive: u32,
    refs_remapped: c_int,
    indexed: *mut c_int,
) -> c_int {
    // SAFETY: the caller's contract.
    let Some(out) = (unsafe { indexed.as_mut() }) else {
        return 0;
    };
    let i = topology_indexed(primitive, refs_remapped != 0);
    *out = c_int::from(i == Some(true));
    c_int::from(i.is_some())
}
