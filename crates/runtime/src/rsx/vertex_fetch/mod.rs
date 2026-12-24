//! The draw engine's vertex input: which attributes a draw reads, where each one's elements
//! sit in guest memory (or in an INLINE_ARRAY stream), and their conversion into the engine's
//! float4-per-attribute layout. Ported from ps3recomp's `libs/video/rsx_vertex_compact.c`,
//! MIT, Copyright (c) 2026 Ned Heller / sp00nznet and contributors (notice in
//! `ps3recomp/LICENSE`).
//!
//! A draw builds a [`Plan`] from the registers once ([`Plan::new`]), maps one contiguous span
//! per attribute for the draw's references ([`Plan::prepare`]), then converts every vertex
//! ([`fetch_many`]). Each (type, component count) pair gets its own loop there, a vertex is
//! built in registers and stored once, and an element outside its attribute's mapped span goes
//! through [`Plan::attr_value`], which asks the guest for that one element. [`remap`] collapses
//! repeated references before the fetch.
//!
//! The plan stays a C struct (`rsx_vertex_fetch_plan`) while the draw engine that owns it is C.

// INLINE_ARRAY and VERTEX_DATA are register names; counts here are bounded (16 attributes, a
// draw's references, 32-bit guest offsets) so the narrowing casts cannot truncate; the
// per-element helpers are forced inline into each type's monomorphised loop; the C entry
// points are plain extern fns, where const adds nothing.
#![allow(
    clippy::doc_markdown,
    clippy::too_long_first_doc_paragraph,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::inline_always,
    clippy::similar_names,
    clippy::missing_const_for_fn
)]

mod ffi;
pub mod remap;
#[cfg(test)]
mod tests;

use std::ffi::c_void;

use super::dispatch::{Head, NUM_REGS, OFFSET_SEEN};

/// `RSX_DSP_NUM_VERTEX_ATTR`.
pub const NUM_ATTR: usize = 16;

/// `RSX_VTX_TYPE_*`.
const SNORM16: u32 = 1;
const FLOAT: u32 = 2;
const HALF: u32 = 3;
const UNORM8: u32 = 4;
const SINT16: u32 = 5;
const CMP32: u32 = 6;
const UINT8: u32 = 7;

/// The registers a plan reads (`rsx_dispatch.c`).
const M_VTXBUF_OFFSET: u32 = 0x1680;
const M_VERTEX_DATA_BASE: u32 = 0x1738;
const M_VTXFMT: u32 = 0x1740;
const M_VTX_ATTR_4F: u32 = 0x1C00;
const M_FREQUENCY_DIVIDER: u32 = 0x1FC0;

/// The value of an attribute nothing supplies.
const DEFAULT: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// `rsx_dsp_vertex_attr`: one attribute's array format (`VTXFMT`, `VTXBUF_OFFSET`).
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Desc {
    pub ty: u32,
    pub size: u32,
    pub stride: u32,
    pub frequency: u32,
    pub offset: u32,
    pub location: u32,
}

/// `rsx_vertex_layout_plan`: the attributes a draw reads, in ascending register order, each a
/// float4 slot of the output vertex.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Layout {
    pub mask: u32,
    pub stride: u32,
    pub count: u8,
    pub attrs: [u8; NUM_ATTR],
    pub slot_by_attr: [i8; NUM_ATTR],
}

impl Layout {
    /// `rsx_vertex_layout_plan_init`: the attributes of `input_mask` (its low 16 bits).
    #[must_use]
    pub fn new(input_mask: u32) -> Self {
        let mut l = Self {
            mask: input_mask & 0xFFFF,
            slot_by_attr: [-1; NUM_ATTR],
            ..Self::default()
        };
        for attr in (0..NUM_ATTR).filter(|a| l.mask & (1 << a) != 0) {
            l.attrs[usize::from(l.count)] = attr as u8;
            l.slot_by_attr[attr] = l.count as i8;
            l.count += 1;
        }
        l.stride = u32::from(l.count) * 16;
        l
    }
}

/// `rsx_vertex_fetch_attr`: one attribute's format, default, and the span of its elements the
/// draw mapped (`stable_base` holds elements `stable_first..=stable_last`, `stride` apart).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Attr {
    pub desc: Desc,
    pub elem_size: u32,
    pub stride: u32,
    pub default_value: [f32; 4],
    pub stable_base: *const u8,
    pub stable_first: u32,
    pub stable_last: u32,
}

impl Default for Attr {
    fn default() -> Self {
        Self {
            desc: Desc::default(),
            elem_size: 0,
            stride: 0,
            default_value: [0.0; 4],
            stable_base: std::ptr::null(),
            stable_first: 0,
            stable_last: 0,
        }
    }
}

/// `rsx_vertex_guest_ptr_fn`: `min_bytes` readable bytes at `offset` in `location`, or null.
pub type GuestPtrFn = unsafe extern "C" fn(
    user: *mut c_void,
    location: u32,
    offset: u32,
    min_bytes: u32,
) -> *const u8;

/// `rsx_vertex_fetch_plan`: a draw's vertex input.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub layout: Layout,
    pub attr: [Attr; NUM_ATTR],
    pub base_offset: u32,
    pub divider_mask: u32,
    pub guest_ptr: Option<GuestPtrFn>,
    pub guest_user: *mut c_void,
    /// An INLINE_ARRAY stream: every attribute reads from it instead of guest memory.
    pub inline_data: *const u8,
    pub inline_bytes: u32,
    /// Each attribute's byte offset within an inline vertex.
    pub inline_off: [u32; NUM_ATTR],
    pub inline_stride: u32,
}

impl Default for Plan {
    fn default() -> Self {
        Self {
            layout: Layout::default(),
            attr: [Attr::default(); NUM_ATTR],
            base_offset: 0,
            divider_mask: 0,
            guest_ptr: None,
            guest_user: std::ptr::null_mut(),
            inline_data: std::ptr::null(),
            inline_bytes: 0,
            inline_off: [0; NUM_ATTR],
            inline_stride: 0,
        }
    }
}

/// `rsx_vertex_ref`: one vertex of a draw.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Ref {
    pub vertex_id: u32,
    pub base_index: u32,
}

/// The register file and write counts of an `rsx_dispatch`.
#[derive(Clone, Copy)]
pub struct Regs<'a> {
    regs: &'a [u32; NUM_REGS],
    seen: &'a [u32; NUM_REGS],
}

impl Regs<'_> {
    /// # Safety
    ///
    /// `rsx` points to a live `rsx_dispatch` that nothing writes during `'a`.
    #[must_use]
    pub const unsafe fn of(rsx: *const c_void) -> Self {
        // SAFETY: the caller's contract; the struct starts with `Head` and holds `seen` at
        // OFFSET_SEEN (checked on both sides).
        unsafe {
            Self {
                regs: &(*rsx.cast::<Head>()).regs,
                seen: &*rsx.byte_add(OFFSET_SEEN).cast(),
            }
        }
    }

    const fn reg(&self, method: u32) -> u32 {
        self.regs[(method & 0xFFFC) as usize >> 2]
    }

    /// `rsx_dsp_get_vertex_attr`.
    #[must_use]
    pub const fn desc(&self, attr: u32) -> Desc {
        let fmt = self.reg(M_VTXFMT + attr * 4);
        let off = self.reg(M_VTXBUF_OFFSET + attr * 4);
        Desc {
            ty: fmt & 7,
            size: (fmt >> 4) & 0xF,
            stride: (fmt >> 8) & 0xFF,
            frequency: fmt >> 16,
            offset: off & 0x7FFF_FFFF,
            location: off >> 31,
        }
    }

    /// `rsx_vertex_fetch_default`: the current value of a disabled attribute (its
    /// `VERTEX_DATA` registers, (0, 0, 0, 1) when never written). An unwritten colour
    /// (attribute 3) is white, but an explicit (0, 0, 0, 1) stays: a shader may swizzle x
    /// into the output alpha.
    #[must_use]
    pub fn default_value(&self, attr: u32) -> [f32; 4] {
        let base = M_VTX_ATTR_4F + attr * 0x10;
        let w: [u32; 4] = std::array::from_fn(|i| self.reg(base + i as u32 * 4));
        let mut out = if w.iter().any(|&x| x != 0) {
            w.map(f32::from_bits)
        } else {
            DEFAULT
        };
        let idx = base as usize >> 2;
        if attr == 3 && self.seen[idx..idx + 4].iter().all(|&n| n == 0) && out == DEFAULT {
            out = [1.0; 4];
        }
        out
    }

    /// `rsx_vertex_inline_layout`: each attribute's offset within an INLINE_ARRAY vertex, and
    /// the vertex size. Enabled attributes pack in ascending register order; the largest
    /// declared stride wins over the packed size.
    #[must_use]
    pub fn inline_layout(&self) -> ([u32; NUM_ATTR], u32) {
        let (mut packed, mut declared) = (0u32, 0u32);
        let mut off = [0; NUM_ATTR];
        for (attr, o) in (0u32..).zip(&mut off) {
            *o = packed;
            let d = self.desc(attr);
            if d.ty != 0 && d.size != 0 {
                packed = packed.wrapping_add(attrib_size(d.ty, d.size));
                declared = declared.max(d.stride);
            }
        }
        (off, if declared != 0 { declared } else { packed })
    }
}

/// `rsx_vertex_attrib_size`: bytes of one element.
#[must_use]
pub const fn attrib_size(ty: u32, size: u32) -> u32 {
    match ty {
        CMP32 => 4,
        FLOAT => 4 * size,
        SNORM16 | HALF | SINT16 => 2 * size,
        UNORM8 | UINT8 => size,
        _ => 0,
    }
}

/// `rsx_vertex_freq_plain`: an ordinary per-vertex array.
const fn freq_plain(frequency: u32, modulo: u32) -> bool {
    frequency == 0 || (frequency == 1 && modulo == 0)
}

/// `rsx_vertex_element_index` for a plain attribute.
const fn element_plain(r: Ref) -> u32 {
    r.vertex_id.wrapping_add(r.base_index) & 0x000F_FFFF
}

/// `rsx_vertex_element_index` for a non-plain attribute.
fn element_divided(r: Ref, frequency: u32, modulo: u32) -> u32 {
    // `frequency` is never 0 here (0 is plain); checked forms keep a panic out of the loop.
    if modulo != 0 {
        r.vertex_id.checked_rem(frequency)
    } else {
        r.vertex_id.checked_div(frequency)
    }
    .unwrap_or(0)
}

/// `rsx_vertex_element_index`.
fn element(r: Ref, frequency: u32, modulo: u32) -> u32 {
    if freq_plain(frequency, modulo) {
        element_plain(r)
    } else {
        element_divided(r, frequency, modulo)
    }
}

/// The lowest and highest element of `refs`.
#[inline(always)]
fn span(refs: &[Ref], el: impl Fn(Ref) -> u32) -> (u32, u32) {
    refs.iter().fold((u32::MAX, 0), |(lo, hi), &r| {
        let e = el(r);
        (lo.min(e), hi.max(e))
    })
}

/// `rsx_dsp_resolve_vertex_offset`: base + array offset, wrapped to a location's 2^28 bytes.
const fn resolve_offset(base: u32, offset: u32) -> u32 {
    base.wrapping_add(offset) & 0x0FFF_FFFF
}

impl Plan {
    /// `rsx_vertex_fetch_plan_init`: every attribute's format and default, from the registers.
    #[must_use]
    pub fn new(
        r: &Regs,
        layout: &Layout,
        guest_ptr: Option<GuestPtrFn>,
        guest_user: *mut c_void,
    ) -> Self {
        let mut p = Self {
            layout: *layout,
            base_offset: r.reg(M_VERTEX_DATA_BASE),
            divider_mask: r.reg(M_FREQUENCY_DIVIDER),
            guest_ptr,
            guest_user,
            ..Self::default()
        };
        for (attr, f) in (0u32..).zip(&mut p.attr) {
            f.desc = r.desc(attr);
            f.elem_size = attrib_size(f.desc.ty, f.desc.size);
            // Stride 0 is not "tightly packed": every vertex reads the same element, a
            // per-draw constant (A Crack in Time's particle centres, sizes and colours).
            f.stride = f.desc.stride;
            f.default_value = r.default_value(attr);
        }
        p
    }

    /// `rsx_vertex_fetch_plan_set_inline`: read every attribute from the INLINE_ARRAY stream
    /// `data` instead of guest memory; an empty stream leaves the plan reading guest memory.
    pub fn set_inline(&mut self, r: Option<&Regs>, data: *const u8, bytes: u32) {
        self.inline_data = std::ptr::null();
        self.inline_bytes = 0;
        let Some(r) = r.filter(|_| !data.is_null() && bytes != 0) else {
            return;
        };
        (self.inline_off, self.inline_stride) = r.inline_layout();
        self.inline_data = data;
        self.inline_bytes = bytes;
    }

    /// `rsx_vertex_fetch_plan_prepare`: map each read attribute's elements for `refs` as one
    /// span, where the guest has them contiguous; the others are fetched element by element.
    pub fn prepare(&mut self, refs: &[Ref]) {
        // Plain attributes all span the same elements: found once for the draw.
        let mut plain: Option<(u32, u32)> = None;
        for slot in 0..usize::from(self.layout.count).min(NUM_ATTR) {
            let attr = usize::from(self.layout.attrs[slot]) & (NUM_ATTR - 1);
            let modulo = (self.divider_mask >> attr) & 1;
            let (inline, inline_bytes, guest_ptr) =
                (self.inline_data, self.inline_bytes, self.guest_ptr);
            let (inline_stride, inline_off) = (self.inline_stride, self.inline_off[attr]);
            let (base_offset, user) = (self.base_offset, self.guest_user);
            let f = &mut self.attr[attr];
            f.stable_base = std::ptr::null();
            f.stable_first = 0;
            f.stable_last = 0;
            if refs.is_empty() || f.desc.ty == 0 || f.desc.size == 0 || f.elem_size == 0 {
                continue;
            }
            // INLINE_ARRAY: the stream is already one strided array per attribute.
            if !inline.is_null() {
                let stride = [inline_stride, f.stride, f.elem_size]
                    .into_iter()
                    .find(|&s| s != 0)
                    .unwrap_or(0);
                if stride == 0 || inline_off.wrapping_add(f.elem_size) > stride {
                    continue;
                }
                let verts = inline_bytes / stride;
                if verts == 0 {
                    continue;
                }
                f.stride = stride;
                f.stable_base = inline.wrapping_add(inline_off as usize);
                f.stable_last = verts - 1;
                continue;
            }
            let Some(guest_ptr) = guest_ptr else {
                continue;
            };
            let (first, last) = if freq_plain(f.desc.frequency, modulo) {
                *plain.get_or_insert_with(|| span(refs, element_plain))
            } else {
                let freq = f.desc.frequency;
                span(refs, |r| element_divided(r, freq, modulo))
            };
            let prefix = u64::from(resolve_offset(base_offset, f.desc.offset));
            let start = prefix + u64::from(first) * u64::from(f.stride);
            let end = prefix + u64::from(last) * u64::from(f.stride) + u64::from(f.elem_size);
            let (Ok(start32), Ok(len)) =
                (u32::try_from(start), u32::try_from(end.wrapping_sub(start)))
            else {
                continue;
            };
            if end > 1 << 32 || end <= start {
                continue;
            }
            // SAFETY: the plan's guest callback, with its own user pointer.
            let base = unsafe { guest_ptr(user, f.desc.location, start32, len) };
            if base.is_null() {
                continue;
            }
            f.stable_base = base;
            f.stable_first = first;
            f.stable_last = last;
        }
    }

    /// `rsx_vertex_fetch_attr_value`: attribute `attr` of vertex `r`, from the mapped span or
    /// the guest; the attribute's default when it has no data, except attribute 0 (None: the
    /// draw is dropped).
    ///
    /// # Safety
    ///
    /// The plan's spans hold their elements (as [`Self::prepare`] maps them) and its guest
    /// callback returns `min_bytes` readable bytes or null.
    #[must_use]
    pub unsafe fn attr_value(&self, attr: usize, r: Ref) -> Option<[f32; 4]> {
        let f = &self.attr[attr];
        if f.desc.ty == 0 || f.desc.size == 0 {
            return Some(f.default_value);
        }
        let modulo = (self.divider_mask >> attr) & 1;
        let el = element(r, f.desc.frequency, modulo);
        let src = if !f.stable_base.is_null() && (f.stable_first..=f.stable_last).contains(&el) {
            f.stable_base
                .wrapping_add((el - f.stable_first) as usize * f.stride as usize)
        } else if !self.inline_data.is_null() {
            // An inline draw has no array to fall back to (the offsets are the last ordinary
            // draw's): what the stream does not supply is the default.
            std::ptr::null()
        } else if let Some(guest_ptr) = self.guest_ptr {
            // An element past 4 GiB has no data (the C wrapped it to a low offset).
            let offset = u64::from(resolve_offset(self.base_offset, f.desc.offset))
                + u64::from(el) * u64::from(f.stride);
            u32::try_from(offset).map_or(std::ptr::null(), |o| {
                // SAFETY: the plan's guest callback.
                unsafe { guest_ptr(self.guest_user, f.desc.location, o, f.elem_size) }
            })
        } else {
            std::ptr::null()
        };
        // SAFETY: a span element or the guest's `elem_size` bytes, which hold the components
        // the decode reads.
        let v = (!src.is_null())
            .then(|| unsafe { decode_element(f.desc.ty, f.desc.size, src) })
            .flatten();
        v.or_else(|| (attr != 0).then_some(f.default_value))
    }

    /// `rsx_vertex_fetch_one`: every attribute of the layout for vertex `r` into `out` (16
    /// bytes a slot). False when attribute 0 has no data.
    ///
    /// # Safety
    ///
    /// As [`Self::attr_value`].
    pub unsafe fn fetch_one(&self, r: Ref, out: &mut [u8]) -> bool {
        let n = usize::from(self.layout.count).min(NUM_ATTR);
        for (slot, dst) in out.as_chunks_mut::<16>().0.iter_mut().take(n).enumerate() {
            let attr = usize::from(self.layout.attrs[slot]) & (NUM_ATTR - 1);
            // SAFETY: the caller's contract.
            let Some(v) = (unsafe { self.attr_value(attr, r) }) else {
                return false;
            };
            for (d, x) in dst.as_chunks_mut::<4>().0.iter_mut().zip(v) {
                *d = x.to_ne_bytes();
            }
        }
        true
    }
}

/// `rsx_vertex_topology_plan`: whether a primitive draws through an index buffer (a remapped
/// triangle list, strips, fans and quads), or None when the renderer does not draw it.
#[must_use]
pub const fn topology_indexed(primitive: u32, refs_remapped: bool) -> Option<bool> {
    match primitive {
        5 => Some(refs_remapped),
        6..=8 => Some(true),
        _ => None,
    }
}

/// `rsx_compact_be_f16`: half to float with subnormals flushed to a signed zero.
#[inline(always)]
fn be_f16(p: [u8; 2]) -> f32 {
    let h = u32::from(u16::from_be_bytes(p));
    let sign = (h >> 15) << 31;
    let exp = (h >> 10) & 0x1F;
    let man = h & 0x3FF;
    let bits = match exp {
        0 => sign,
        31 => sign | 0x7F80_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// Component `c` of a vertex of type `T` at `src`.
///
/// # Safety
///
/// `src` points to at least `c + 1` components of the type.
#[inline(always)]
unsafe fn component<const T: u32>(src: *const u8, c: usize) -> f32 {
    // SAFETY: the caller's contract; reads are unaligned (guest vertex data).
    let half = || unsafe { src.add(c * 2).cast::<[u8; 2]>().read() };
    match T {
        FLOAT => f32::from_bits(u32::from_be_bytes(unsafe {
            src.add(c * 4).cast::<[u8; 4]>().read()
        })),
        HALF => be_f16(half()),
        UNORM8 => f32::from(unsafe { *src.add(c) }) / 255.0,
        UINT8 => f32::from(unsafe { *src.add(c) }),
        SNORM16 => f32::from(i16::from_be_bytes(half())) / 32767.0,
        _ => f32::from(i16::from_be_bytes(half())), // SINT16
    }
}

/// An in-range element of type `T` with `N` components, the rest (0, 0, 0, 1).
///
/// # Safety
///
/// `src` points to at least `N` components of the type.
#[inline(always)]
unsafe fn decode<const T: u32, const N: usize>(src: *const u8) -> [f32; 4] {
    let mut v = DEFAULT;
    for (c, x) in v.iter_mut().enumerate().take(N) {
        // SAFETY: the caller's contract.
        *x = unsafe { component::<T>(src, c) };
    }
    v
}

/// [`decode`] with a run-time component count (1 to 4).
///
/// # Safety
///
/// As [`decode`].
unsafe fn decode_n<const T: u32>(src: *const u8, n: u32) -> [f32; 4] {
    // SAFETY (each arm): the caller's contract.
    unsafe {
        match n {
            1 => decode::<T, 1>(src),
            2 => decode::<T, 2>(src),
            3 => decode::<T, 3>(src),
            _ => decode::<T, 4>(src),
        }
    }
}

/// The CMP32 word at `src` (11, 11 and 10 signed bits).
///
/// # Safety
///
/// `src` points to 4 readable bytes.
#[inline(always)]
unsafe fn cmp32(src: *const u8) -> [f32; 4] {
    // SAFETY: the caller's contract.
    let w = u32::from_be_bytes(unsafe { src.cast::<[u8; 4]>().read() });
    // Sign-extend each field by shifting it to the top and back.
    #[allow(clippy::cast_possible_wrap)]
    let (x, y, z) = (
        ((w << 21) as i32) >> 21,
        ((w << 10) as i32) >> 21,
        (w as i32) >> 22,
    );
    #[allow(clippy::cast_precision_loss)]
    [x as f32 / 1023.0, y as f32 / 1023.0, z as f32 / 511.0, 1.0]
}

/// `rsx_vertex_decode_element`: one element of type `ty` with `size` components (the first
/// four read; none is (0, 0, 0, 1)). None for an unknown type.
///
/// # Safety
///
/// `src` points to `attrib_size(ty, size)` readable bytes.
#[must_use]
pub unsafe fn decode_element(ty: u32, size: u32, src: *const u8) -> Option<[f32; 4]> {
    if size == 0 {
        return Some(DEFAULT);
    }
    let n = size.min(4);
    // SAFETY (each arm): the caller's contract.
    unsafe {
        Some(match ty {
            FLOAT => decode_n::<FLOAT>(src, n),
            HALF => decode_n::<HALF>(src, n),
            UNORM8 => decode_n::<UNORM8>(src, n),
            UINT8 => decode_n::<UINT8>(src, n),
            SNORM16 => decode_n::<SNORM16>(src, n),
            SINT16 => decode_n::<SINT16>(src, n),
            CMP32 => cmp32(src),
            _ => return None,
        })
    }
}

/// One attribute's pass over a draw.
struct Job<'a> {
    plan: &'a Plan,
    attr: usize,
    f: &'a Attr,
    modulo: u32,
    refs: &'a [Ref],
    /// The attribute's slot in the first vertex; vertices are `stride` bytes apart.
    out: *mut u8,
    stride: usize,
}

impl Job<'_> {
    /// [`Plan::attr_value`] for `r` into `dst`: false when it fails.
    #[inline(always)]
    fn one(&self, r: &Ref, dst: *mut u8) -> bool {
        // SAFETY: the plan is prepared ([`fetch_many`]'s contract).
        let Some(v) = (unsafe { self.plan.attr_value(self.attr, *r) }) else {
            return false;
        };
        // SAFETY: `dst` is this vertex's 16-byte slot, maybe unaligned.
        unsafe { dst.cast::<[f32; 4]>().write_unaligned(v) };
        true
    }

    /// `put` for each reference and its vertex's 16-byte slot; false as soon as one fails.
    #[inline(always)]
    fn each(&self, mut put: impl FnMut(&Ref, *mut u8) -> bool) -> bool {
        let mut dst = self.out;
        for r in self.refs {
            if !put(r, dst) {
                return false;
            }
            // One vertex further, inside (or one past) the output.
            dst = dst.wrapping_add(self.stride);
        }
        true
    }

    /// Every vertex: `decode` reads an in-range element at a pointer, the rest go one by one.
    /// False when the one-vertex path fails (attribute 0 without data).
    #[inline(always)]
    fn pass<const PLAIN: bool>(&self, decode: impl Fn(*const u8) -> [f32; 4]) -> bool {
        let f = self.f;
        let (first, span) = (f.stable_first, f.stable_last.wrapping_sub(f.stable_first));
        self.each(|r, dst| {
            let element = if PLAIN {
                element_plain(*r)
            } else {
                element_divided(*r, f.desc.frequency, self.modulo)
            };
            let rel = element.wrapping_sub(first);
            if rel > span {
                return self.one(r, dst);
            }
            // SAFETY: inside the stable range [first, last] of `stable_base`, which
            // `Plan::prepare` mapped for every element in it; the slot holds 16 bytes and may
            // be unaligned.
            unsafe {
                let v = decode(f.stable_base.add(rel as usize * f.stride as usize));
                dst.cast::<[f32; 4]>().write_unaligned(v);
            }
            true
        })
    }

    /// [`Self::pass`] with the plain or divided element rule.
    #[inline(always)]
    fn run(&self, plain: bool, decode: impl Fn(*const u8) -> [f32; 4]) -> bool {
        if plain {
            self.pass::<true>(decode)
        } else {
            self.pass::<false>(decode)
        }
    }

    /// Type `T` with `n` (1 to 4) components.
    fn typed<const T: u32>(&self, n: u32, plain: bool) -> bool {
        // SAFETY (each arm): an in-range element holds `size` >= N components.
        match n {
            1 => self.run(plain, |s| unsafe { decode::<T, 1>(s) }),
            2 => self.run(plain, |s| unsafe { decode::<T, 2>(s) }),
            3 => self.run(plain, |s| unsafe { decode::<T, 3>(s) }),
            _ => self.run(plain, |s| unsafe { decode::<T, 4>(s) }),
        }
    }
}

/// `rsx_vertex_fetch_many`: every attribute of the plan's layout for each of `refs`, into
/// `out` (`layout.stride` bytes a vertex, 16 an attribute). False when attribute 0 has no data
/// for some vertex.
///
/// # Safety
///
/// `plan` is prepared for these `refs` ([`Plan::prepare`]) and its guest callback honours
/// `min_bytes`; `out` holds `refs.len() * layout.stride` writable bytes.
pub unsafe fn fetch_many(plan: &Plan, refs: &[Ref], out: *mut u8) -> bool {
    (0..usize::from(plan.layout.count).min(NUM_ATTR)).all(|slot| {
        let attr = usize::from(plan.layout.attrs[slot]) & (NUM_ATTR - 1);
        let f = &plan.attr[attr];
        let modulo = (plan.divider_mask >> attr) & 1;
        let job = Job {
            plan,
            attr,
            f,
            modulo,
            refs,
            out: out.wrapping_add(slot * 16),
            stride: plan.layout.stride as usize,
        };
        let (n, plain) = (f.desc.size.min(4), freq_plain(f.desc.frequency, modulo));
        if n == 0 || f.stable_base.is_null() {
            return job.each(|r, dst| job.one(r, dst));
        }
        match f.desc.ty {
            FLOAT => job.typed::<FLOAT>(n, plain),
            HALF => job.typed::<HALF>(n, plain),
            UNORM8 => job.typed::<UNORM8>(n, plain),
            UINT8 => job.typed::<UINT8>(n, plain),
            SNORM16 => job.typed::<SNORM16>(n, plain),
            SINT16 => job.typed::<SINT16>(n, plain),
            // SAFETY: an in-range element holds its 4 bytes.
            CMP32 => job.run(plain, |s| unsafe { cmp32(s) }),
            _ => job.each(|r, dst| job.one(r, dst)),
        }
    })
}

// The C layout (`rsx_vertex_compact.h`) on 64-bit hosts, checked on the C side too.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<Attr>() == 64);
    assert!(std::mem::offset_of!(Plan, attr) == 48);
    assert!(std::mem::offset_of!(Plan, divider_mask) == 1076);
    assert!(std::mem::size_of::<Plan>() == 1176);
};
