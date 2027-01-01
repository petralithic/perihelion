//! The NV4097 method dispatcher (`libs/video/rsx_dispatch.c`, ported here whole): the RSX
//! register file, the transform program and constants the FIFO uploads, the per-unit texture
//! and state generations a draw engine caches against, immediate-mode and inline vertex
//! streams, and the calls into the draw engine (the [`Sink`]) for the methods that do
//! something: CLEAR, BEGIN_END, the draw batches, INLINE_ARRAY's end, the flips.
//!
//! [`Rsx`] is `struct rsx_dispatch` field for field: the draw engine and the backends are
//! still C and read it directly. Most words of a frame are plain register stores, so
//! [`Rsx::methods`] classifies a method once, through a table built at compile time, and stores
//! the plain ones without the tests [`Rsx::method`] makes for the rest. The transform-constant
//! window is a byte-swapping copy.
//!
//! Register facts (envytools rnndb nv30-40_3d, Mesa nv30, psdevwiki): see the `M_*`
//! constants. Ported from ps3recomp's `libs/video/rsx_dispatch.c` and `rsx_draw_engine.c`
//! (`rsx_draw_engine_methods`), MIT, Copyright (c) 2026 Ned Heller / sp00nznet and
//! contributors (notice in `ps3recomp/LICENSE`).

use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Methods a FIFO packet can name here (`rsx_draw_engine_methods` masks with 0x1FFC).
const METHODS: usize = 0x2000 / 4;
/// Registers in the file (`RSX_DSP_NUM_REGS`): methods 0..0xFFFC, subchannel bits included.
pub const NUM_REGS: usize = 0x10000 / 4;
/// Transform program words (`RSX_DSP_VP_WORDS`).
pub const VP_WORDS: usize = 544 * 4;
/// Transform constants (`RSX_DSP_NUM_CONSTANTS`).
pub const NUM_CONSTANTS: usize = 512;
/// Vertex attributes (`RSX_DSP_NUM_VERTEX_ATTR`).
pub const NUM_ATTR: usize = 16;
/// Fragment texture units (`RSX_DSP_NUM_TEXTURES`).
pub const NUM_TEXTURES: usize = 16;
/// Vertex texture units (`RSX_DSP_NUM_VERTEX_TEXTURES`).
pub const NUM_VERTEX_TEXTURES: usize = 4;
/// ZSTENCIL_CLEAR_VALUE after a reset: depth 1.0, stencil 0 in Z24S8.
pub const ZSTENCIL_CLEAR_RESET: u32 = 0xFFFF_FF00;
/// Cap on one INLINE_ARRAY stream (`RSX_DSP_INLINE_MAX_BYTES`): the buffer grows to fit, and
/// a stream past this is dropped whole, as half a vertex stream is worse than no draw.
pub const INLINE_MAX: u32 = 64 << 20;

/// `RSX_LOCATION_*`.
pub const LOCAL: u32 = 0;
pub const MAIN: u32 = 1;

const M_DMA_COLOR1: u32 = 0x018C;
const M_DMA_COLOR0: u32 = 0x0194;
const M_DMA_ZETA: u32 = 0x0198;
const M_DMA_COLOR2: u32 = 0x01B4;
const M_DMA_COLOR3: u32 = 0x01B8;
const M_RT_HORIZ: u32 = 0x0200;
const M_RT_VERT: u32 = 0x0204;
const M_RT_FORMAT: u32 = 0x0208;
const M_COLOR0_PITCH: u32 = 0x020C;
const M_COLOR0_OFFSET: u32 = 0x0210;
const M_ZETA_OFFSET: u32 = 0x0214;
const M_COLOR1_OFFSET: u32 = 0x0218;
const M_COLOR1_PITCH: u32 = 0x021C;
const M_RT_ENABLE: u32 = 0x0220;
const M_ZETA_PITCH: u32 = 0x022C;
const M_COLOR2_PITCH: u32 = 0x0280;
const M_COLOR3_PITCH: u32 = 0x0284;
const M_COLOR2_OFFSET: u32 = 0x0288;
const M_COLOR3_OFFSET: u32 = 0x028C;
const M_ALPHA_FUNC_FUNC: u32 = 0x0308;
const M_COLOR_MASK: u32 = 0x0324;
const M_FP_ACTIVE_PROGRAM: u32 = 0x08E4;
const M_VERTEX_TEXTURE: u32 = 0x0900;
const M_WINDOW_OFFSET: u32 = 0x02B8;
const M_VIEWPORT_HORIZ: u32 = 0x0A00;
const M_VIEWPORT_VERT: u32 = 0x0A04;
const M_VIEWPORT_TRANSLATE: u32 = 0x0A20;
const M_VIEWPORT_SCALE: u32 = 0x0A30;
const M_VP_UPLOAD_INST: u32 = 0x0B80;
const M_VTXBUF_OFFSET: u32 = 0x1680;
const M_VERTEX_DATA_BASE: u32 = 0x1738;
const M_VB_ELEMENT_BASE: u32 = 0x173C;
const M_VTXFMT: u32 = 0x1740;
const M_VERTEX_BEGIN_END: u32 = 0x1808;
const M_VB_VERTEX_BATCH: u32 = 0x1814;
const M_INLINE_ARRAY: u32 = 0x1818;
const M_IDXBUF_OFFSET: u32 = 0x181C;
const M_IDXBUF_FORMAT: u32 = 0x1820;
const M_VB_INDEX_BATCH: u32 = 0x1824;
const M_FRONT_FACE: u32 = 0x1834;
const M_TEX_SIZE1: u32 = 0x1840;
const M_TEX_OFFSET: u32 = 0x1A00;
const M_VTX_ATTR_4F: u32 = 0x1C00;
const M_FP_CONTROL: u32 = 0x1D60;
const M_ZMIN_MAX_CONTROL: u32 = 0x1D78;
const M_CLEAR_DEPTH_VALUE: u32 = 0x1D8C;
const M_CLEAR_COLOR_VALUE: u32 = 0x1D90;
const M_CLEAR_BUFFERS: u32 = 0x1D94;
const M_RESTART_INDEX_ENABLE: u32 = 0x1DAC;
const M_RESTART_INDEX: u32 = 0x1DB0;
const M_RENDER_ENABLE: u32 = 0x1E98;
const M_VP_UPLOAD_FROM_ID: u32 = 0x1E9C;
const M_VP_START_FROM_ID: u32 = 0x1EA0;
const M_VP_UPLOAD_CONST_ID: u32 = 0x1EFC;
const M_VP_UPLOAD_CONST: u32 = 0x1F00;
const M_VP_ATTRIB_EN: u32 = 0x1FF0;
const M_GCM_FLIP_HEAD_0: u32 = 0xE920;
const M_GCM_FLIP_HEAD_1: u32 = 0xE924;
const M_GCM_DRIVER_FLIP: u32 = 0xE944;

/// DMA handle of main (IO-mapped) memory; anything else is RSX local memory.
const DMA_HANDLE_MAIN: u32 = 0xFEED_0001;

const fn ix(m: u32) -> usize {
    (m >> 2) as usize
}

/// `rsx_dispatch_sink`: what the dispatcher calls when a method does something. Each reads
/// the state back through the dispatcher it is given. Any may be null.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Sink {
    pub user: *mut c_void,
    pub clear: Option<unsafe extern "C" fn(*mut c_void, *const Rsx, u32)>,
    pub begin: Option<unsafe extern "C" fn(*mut c_void, *const Rsx, u32)>,
    pub end: Option<unsafe extern "C" fn(*mut c_void, *const Rsx)>,
    /// DRAW_ARRAYS batch: vertices `[first, first + count)`.
    pub draw_arrays: Option<unsafe extern "C" fn(*mut c_void, *const Rsx, u32, u32)>,
    /// DRAW_INDEX_ARRAY batch: indices `[first, first + count)`.
    pub draw_index_array: Option<unsafe extern "C" fn(*mut c_void, *const Rsx, u32, u32)>,
    /// An INLINE_ARRAY stream (guest byte order, the ordinary VTXFMT layout), at END.
    pub inline_array: Option<unsafe extern "C" fn(*mut c_void, *const Rsx, *const u8, u32)>,
    pub flip: Option<unsafe extern "C" fn(*mut c_void, *const Rsx, u32)>,
    /// A completed attribute-0 word inside BEGIN/END: one immediate-mode vertex, carrying the
    /// current value of every attribute.
    pub immediate_vertex: Option<unsafe extern "C" fn(*mut c_void, *const Rsx)>,
}

/// `struct rsx_dispatch`.
#[repr(C)]
pub struct Rsx {
    /// The register file: `regs[method >> 2]`.
    pub regs: [u32; NUM_REGS],
    /// The transform (vertex) program.
    pub vp: [u32; VP_WORDS],
    /// Bumped when a `vp` word takes a new value.
    pub vp_gen: u32,
    /// The transform constants, vec4 f32 bit patterns.
    pub constants: [[u32; 4]; NUM_CONSTANTS],
    /// Constants written since a consumer last took them, `[lo, hi)`; empty when equal.
    pub const_dirty_lo: Cell<u32>,
    pub const_dirty_hi: Cell<u32>,
    /// Per fragment texture unit: bumped when one of its registers takes a new value (the
    /// 8-word block at 0x1A00 + 0x20u, CONTROL3 at 0x1840 + 4u).
    pub tex_gen: [u32; NUM_TEXTURES],
    /// Bumped with any `tex_gen`.
    pub tex_gen_all: u32,
    /// Bumped when a vertex texture register takes a new value.
    pub vtex_gen: u32,
    /// Bumped when a register other than the per-draw geometry ones ([`Class::Geometry`]),
    /// the immediate and vertex-data words, the texture units and the upload windows takes a
    /// new value: a draw engine that derived its state at its last draw can tell it holds.
    pub state_gen: u32,
    pub sink: Sink,
    pub in_begin_end: c_int,
    pub current_primitive: u32,
    /// Bytes of this primitive's inline stream.
    pub inline_len: u32,
    /// Streams dropped past [`INLINE_MAX`].
    pub inline_dropped: u32,
    /// This primitive's stream went past it.
    pub inline_overflow: u32,
    /// Immediate-mode vertices this primitive, and the attributes each carries.
    pub imm_vertices: u32,
    pub imm_attr_mask: u32,
    /// Writes per register.
    pub seen: [u32; NUM_REGS],
    /// The inline stream, grown as one needs it (Rust's allocator, `inline_cap` bytes).
    pub inline_data: *mut u8,
    pub inline_cap: u32,
}

/// What a method write needs besides the store.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum Class {
    /// Count it and store it.
    Plain,
    /// A fragment texture unit's register: a new value bumps the unit's generation.
    Texture,
    /// A vertex texture unit's register (0x0900 + 0x20u): a new value bumps `vtex_gen`.
    VertexTexture,
    /// Where a draw's vertices and indices come from, which changes draw after draw: the
    /// vertex array offsets (0x1680), the vertex data base offset and index (0x1738, 0x173C),
    /// the index array (0x181C, 0x1820), the attribute defaults (0x1C00), and the two upload
    /// pointers whose effects `vp_gen` and the constants' dirty range track (0x1E9C, 0x1EFC).
    /// Stored without bumping `state_gen`.
    Geometry,
    /// The transform program upload window (0x0B80, 32 words).
    VpInst,
    /// What every draw writes, with an effect: BEGIN_END and the two draw batches.
    Draw,
    /// Anything else with effects of its own: [`Rsx::method`].
    Slow,
}

/// The class of method `m` (a multiple of 4 below 0x2000).
const fn class_of(m: u32) -> Class {
    match m {
        // Vertex-data constants (fold), the immediate-mode position words, the constant
        // upload window (const_words takes its bursts), CLEAR_BUFFERS, INLINE_ARRAY.
        0x1500..0x1600
        | 0x1880..0x1A00
        | 0x1E40..0x1E80
        | 0x0A80..0x0B00
        | 0x1C0C
        | 0x1F00..0x1F80
        | M_CLEAR_BUFFERS
        | M_INLINE_ARRAY => Class::Slow,
        M_VERTEX_BEGIN_END | M_VB_VERTEX_BATCH | M_VB_INDEX_BATCH => Class::Draw,
        M_VP_UPLOAD_INST..0x0C00 => Class::VpInst,
        // OFFSET..BORDER_COLOR of the 16 units, and their CONTROL3 words.
        M_TEX_OFFSET..0x1C00 | M_TEX_SIZE1..0x1880 => Class::Texture,
        0x0900..0x0980 => Class::VertexTexture,
        0x1680..0x16C0
        | M_VERTEX_DATA_BASE
        | M_VB_ELEMENT_BASE
        | M_IDXBUF_OFFSET
        | M_IDXBUF_FORMAT
        | 0x1C00..0x1D00
        | M_VP_UPLOAD_FROM_ID
        | M_VP_UPLOAD_CONST_ID
        // What a draw reads of these it reads anew: the fragment program's address, the blend
        // constant, and GET_REPORT, which is no state of a draw. They were most of what ended runs
        // of reusable draws.
        | M_FP_ACTIVE_PROGRAM
        | 0x031C
        | 0x1800
        // SET_RENDER_ENABLE (conditional rendering on a report): nothing here reads it, and
        // A Crack in Time moves it between most draws of one material (about 30% of all
        // state changes), so it would end every run of reusable draws.
        | M_RENDER_ENABLE => Class::Geometry,
        _ => Class::Plain,
    }
}

static CLASS: [Class; METHODS] = {
    let mut t = [Class::Plain; METHODS];
    let mut i = 0;
    while i < METHODS {
        t[i] = class_of(i as u32 * 4);
        i += 1;
    }
    t
};

/// Whether a new value of method `m` leaves `state_gen` alone: the geometry class, the
/// immediate and vertex-data words, the upload windows, the draw batches, BEGIN_END and
/// CLEAR's trigger.
const fn keeps_state(m: u32) -> bool {
    m < 0x2000
        && match CLASS[ix(m)] {
            Class::Geometry | Class::VpInst | Class::Draw | Class::Slow => true,
            Class::Plain | Class::Texture | Class::VertexTexture => false,
        }
}

/// Whether method `m` is the last word of attribute 0 in one of its immediate encodings
/// (DATA1F X, DATA2F Y, DATA3F Z, DATA2S, DATA4UB, DATA4S's second word, SCALED4S's second
/// word, DATA4F W): completing a position.
const fn ends_position(m: u32) -> bool {
    matches!(
        m,
        0x1E40 | 0x1884 | 0x1508 | 0x1900 | 0x1940 | 0x1984 | 0x0A84 | 0x1C0C
    )
}

/// The diagnostics `RSX_DSP_WATCH=<hex method>` (every write to it, `RSX_DSP_WATCH_MAX`
/// lines, 400 by default) and `RSX_CONST_LOG=<lo>,<hi>` (the first 400 constant uploads into
/// that slot range). With either on, every word takes [`Rsx::method`].
struct Diag {
    watch: Option<u32>,
    watch_max: u32,
    consts: Option<(u32, u32)>,
}

#[inline]
fn diag() -> &'static Diag {
    static D: OnceLock<Diag> = OnceLock::new();
    D.get_or_init(|| {
        let var = |k| std::env::var(k).ok();
        Diag {
            watch: var("RSX_DSP_WATCH")
                .and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok()),
            watch_max: var("RSX_DSP_WATCH_MAX")
                .and_then(|v| v.parse().ok())
                .unwrap_or(400),
            consts: var("RSX_CONST_LOG").and_then(|v| {
                let (lo, hi) = v.split_once(',')?;
                Some((lo.trim().parse().ok()?, hi.trim().parse().ok()?))
            }),
        }
    })
}

/// Whether either diagnostic is on: then every word takes [`Rsx::method`].
#[inline]
pub(super) fn diag_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| diag().watch.is_some() || diag().consts.is_some())
}

/// True the first `limit` times it is asked with `n`.
fn log_first(n: &AtomicU32, limit: u32) -> bool {
    n.fetch_add(1, Relaxed) < limit
}

/// C sees this struct (`rsx_dispatch.h`), and `crates/ctests/tests/rsx_layouts.rs` checks the
/// same numbers.
#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<Rsx>() == 148_176);
    assert!(offset_of!(Rsx, const_dirty_lo) == 82_436 && offset_of!(Rsx, tex_gen) == 82_444);
    assert!(offset_of!(Rsx, vtex_gen) == 82_512 && offset_of!(Rsx, state_gen) == 82_516);
    assert!(offset_of!(Rsx, sink) == 82_520 && offset_of!(Rsx, in_begin_end) == 82_592);
    assert!(offset_of!(Rsx, imm_attr_mask) == 82_616 && offset_of!(Rsx, seen) == 82_620);
    assert!(offset_of!(Rsx, inline_data) == 148_160 && offset_of!(Rsx, inline_cap) == 148_168);
};

impl Rsx {
    /// `rsx_dispatch_init` on `rsx`, which may be uninitialised: all zero, then the nv40 reset
    /// values a raw register read relies on.
    ///
    /// # Safety
    ///
    /// `rsx` is valid for writes of an `Rsx`. An inline buffer it held is not freed (its
    /// contents are not known to be a dispatcher).
    pub unsafe fn init(rsx: *mut Self, sink: Option<&Sink>) {
        // SAFETY: the caller's contract; all-zero is a valid Rsx (integers, null pointers,
        // None callbacks).
        let r = unsafe {
            rsx.write_bytes(0, 1);
            &mut *rsx
        };
        if let Some(s) = sink {
            r.sink = *s;
        }
        // COLOR_MASK resets to all channels on, so a game-written 0 (write no colour, the
        // depth-prime passes) is told apart from never written.
        r.regs[ix(M_COLOR_MASK)] = 0x0101_0101;
        // Colour target A: 0 would be none.
        r.regs[ix(M_RT_ENABLE)] = 1;
        // Counter-clockwise front winding.
        r.regs[ix(M_FRONT_FACE)] = 0x0901;
        r.regs[ix(M_CLEAR_DEPTH_VALUE)] = ZSTENCIL_CLEAR_RESET;
        // ZMIN_MAX_CONTROL: clip at near and far, no depth clamp (the GCM default).
        r.regs[ix(M_ZMIN_MAX_CONTROL)] = 1;
        // ALPHA_FUNC ALWAYS, so a written 0 (NEVER) is told apart.
        r.regs[ix(M_ALPHA_FUNC_FUNC)] = 0x0207;
    }

    /// Loads a captured register image: no effects, no callbacks.
    pub fn seed_registers(&mut self, regs: &[u32]) {
        let n = regs.len().min(NUM_REGS);
        self.regs[..n].copy_from_slice(&regs[..n]);
        self.state_gen = self.state_gen.wrapping_add(1);
    }

    pub fn seed_program(&mut self, words: &[u32]) {
        let n = words.len().min(VP_WORDS);
        self.vp[..n].copy_from_slice(&words[..n]);
    }

    pub fn seed_constants(&mut self, words: &[u32]) {
        let flat = self.constants.as_flattened_mut();
        let n = words.len().min(flat.len());
        flat[..n].copy_from_slice(&words[..n]);
        self.const_dirty_lo.set(0);
        self.const_dirty_hi.set(NUM_CONSTANTS as u32);
    }

    #[must_use]
    pub const fn reg(&self, m: u32) -> u32 {
        self.regs[ix(m & 0xF_FFFC)]
    }

    /// Every SET_VERTEX_DATA* variant writes the constant ("current") value of an attribute,
    /// which a disabled array feeds: fold each into the 4F words `vertex_default` reads.
    /// Packing from the SDK (x is the low byte or half).
    fn vtx_const_fold(&mut self, m: u32, arg: u32) {
        let f = f32::from_bits(arg);
        let lo = f32::from((arg & 0xFFFF) as u16 as i16);
        let hi = f32::from((arg >> 16) as u16 as i16);
        match m {
            // DATA3F: (x, y, z, 1).
            0x1500..0x1600 => {
                let (a, w) = ((m - 0x1500) >> 4, ((m - 0x1500) >> 2) & 3);
                if w < 3 {
                    self.vtx_word(a, w, f);
                }
                if w == 0 {
                    self.vtx_word(a, 3, 1.0);
                }
            }
            // DATA2F: (x, y, 0, 1).
            0x1880..0x1900 => {
                let (a, w) = ((m - 0x1880) >> 3, ((m - 0x1880) >> 2) & 1);
                self.vtx_word(a, w, f);
                if w == 0 {
                    self.vtx_word(a, 2, 0.0);
                    self.vtx_word(a, 3, 1.0);
                }
            }
            // DATA1F: (x, 0, 0, 1).
            0x1E40..0x1E80 => self.vtx_words((m - 0x1E40) >> 2, [f, 0.0, 0.0, 1.0]),
            // DATA2S: (x, y, 0, 1), not normalised.
            0x1900..0x1940 => self.vtx_words((m - 0x1900) >> 2, [lo, hi, 0.0, 1.0]),
            // DATA4UB: normalised bytes.
            0x1940..0x1980 => self.vtx_words(
                (m - 0x1940) >> 2,
                arg.to_le_bytes().map(|v| f32::from(v) / 255.0),
            ),
            // DATA4S (not normalised) and DATA_SCALED4S (normalised): two halves a word.
            0x1980..0x1A00 | 0x0A80..0x0B00 => {
                let (base, k) = if m >= 0x1980 {
                    (0x1980, 1.0)
                } else {
                    (0x0A80, 1.0 / 32767.0)
                };
                let (a, w) = ((m - base) >> 3, ((m - base) >> 2) & 1);
                self.vtx_word(a, w * 2, lo * k);
                self.vtx_word(a, w * 2 + 1, hi * k);
            }
            _ => {}
        }
    }

    fn vtx_words(&mut self, attr: u32, v: [f32; 4]) {
        for (c, x) in (0..).zip(v) {
            self.vtx_word(attr, c, x);
        }
    }

    /// One folded component (`attr` below 16). Counted as written even when zero: an
    /// immediate snapshot needs to know a value is there.
    #[inline]
    fn vtx_word(&mut self, attr: u32, c: u32, v: f32) {
        let i = ix(M_VTX_ATTR_4F) + (attr as usize & 15) * 4 + c as usize;
        self.regs[i] = v.to_bits();
        self.seen[i] = self.seen[i].wrapping_add(1);
    }

    /// Room for `more` bytes of inline stream; false past [`INLINE_MAX`], when the stream is
    /// dropped.
    #[inline]
    fn inline_reserve(&mut self, more: u32) -> bool {
        self.inline_overflow == 0
            && (u64::from(self.inline_len) + u64::from(more) <= u64::from(self.inline_cap)
                || self.inline_grow(more))
    }

    /// [`Self::inline_reserve`] past the buffer: grow it, or drop the stream past the cap.
    #[cold]
    #[inline(never)]
    fn inline_grow(&mut self, more: u32) -> bool {
        let need = u64::from(self.inline_len) + u64::from(more);
        if need <= u64::from(INLINE_MAX) {
            let cap = need
                .next_power_of_two()
                .clamp(65_536, u64::from(INLINE_MAX)) as usize;
            // SAFETY: `inline_data` is null or `inline_cap` bytes from this allocator.
            let grown = unsafe {
                if self.inline_data.is_null() {
                    std::alloc::alloc(std::alloc::Layout::from_size_align_unchecked(cap, 1))
                } else {
                    std::alloc::realloc(
                        self.inline_data,
                        std::alloc::Layout::from_size_align_unchecked(self.inline_cap as usize, 1),
                        cap,
                    )
                }
            };
            if !grown.is_null() {
                self.inline_data = grown;
                self.inline_cap = cap as u32;
                return true;
            }
        }
        self.inline_overflow = 1;
        self.inline_len = 0;
        self.inline_dropped += 1;
        static SAID: AtomicU32 = AtomicU32::new(0);
        if log_first(&SAID, 4) {
            eprintln!(
                "[rsx-dispatch] inline vertex stream past {INLINE_MAX} bytes: dropped ({} so far)",
                self.inline_dropped
            );
        }
        false
    }

    /// Appends to the inline stream; false when it was dropped.
    #[inline]
    fn inline_push(&mut self, bytes: &[u8]) -> bool {
        let ok = self.inline_reserve(bytes.len() as u32);
        if ok {
            // SAFETY: reserved: `inline_len + bytes.len() <= inline_cap`.
            unsafe {
                self.inline_data
                    .add(self.inline_len as usize)
                    .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            }
            self.inline_len += bytes.len() as u32;
        }
        ok
    }

    /// One immediate-mode vertex for a sink without `immediate_vertex`: the current value of
    /// each attribute the vertex program reads (at most 15, so the stride fits 8 bits), as
    /// big-endian float4s in an inline stream that END declares.
    fn imm_emit_vertex(&mut self) {
        if self.imm_vertices == 0 {
            let mut mask = (self.reg(M_VP_ATTRIB_EN) & 0xFFFF) | 1;
            while mask.count_ones() > 15 {
                mask &= !(1 << (31 - mask.leading_zeros()));
            }
            self.imm_attr_mask = mask;
            self.inline_len = 0;
            self.inline_overflow = 0;
        }
        let mut v = [0u8; 16 * 16];
        let mut n = 0;
        for a in 0..NUM_ATTR as u32 {
            if self.imm_attr_mask & (1 << a) != 0 {
                for x in self.vertex_default(a) {
                    v[n..n + 4].copy_from_slice(&x.to_bits().to_be_bytes());
                    n += 4;
                }
            }
        }
        if self.inline_push(&v[..n]) {
            self.imm_vertices += 1;
        }
    }

    /// `rsx_dispatch_method`: one register write. Kept out of line, so the bulk loop over
    /// plain stores stays small.
    #[inline(never)]
    pub fn method(&mut self, method: u32, arg: u32) {
        let method = method & 0xF_FFFC;
        let idx = ix(method);
        if idx >= NUM_REGS {
            // Not a method: Tornado Outbreak's c[461] once held FIFO command headers this way.
            static N: AtomicU32 = AtomicU32::new(0);
            if log_first(&N, 8) {
                eprintln!(
                    "[rsx-dispatch] method 0x{method:05X} (arg 0x{arg:08X}) out of range -- dropped"
                );
            }
            return;
        }
        self.seen[idx] = self.seen[idx].wrapping_add(1);
        if diag_on() && diag().watch == Some(method) {
            static N: AtomicU32 = AtomicU32::new(0);
            if log_first(&N, diag().watch_max) {
                let changed = if self.regs[idx] == arg {
                    ""
                } else {
                    " (changed)"
                };
                eprintln!("[rsx watch] method 0x{method:04X} = 0x{arg:08X}{changed}");
            }
        }
        if self.regs[idx] != arg {
            match method {
                M_TEX_OFFSET..0x1C00 => self.bump_tex((method - M_TEX_OFFSET) >> 5),
                M_TEX_SIZE1..0x1880 => self.bump_tex((method - M_TEX_SIZE1) >> 2),
                M_VERTEX_TEXTURE..0x0980 => self.vtex_gen = self.vtex_gen.wrapping_add(1),
                _ if !keeps_state(method) => self.state_gen = self.state_gen.wrapping_add(1),
                _ => {}
            }
        }
        self.regs[idx] = arg;
        if matches!(method, 0x1500..0x1A00 | 0x1E40..0x1E80 | 0x0A80..0x0B00) {
            self.vtx_const_fold(method, arg);
        }
        if self.in_begin_end != 0 && ends_position(method) {
            match self.sink.immediate_vertex {
                // SAFETY: the sink's contract (`rsx_dispatch_sink`).
                Some(f) => unsafe { f(self.sink.user, self) },
                // Aphelion's emulation, only without the hook: with both, every immediate draw
                // arrived twice and the draw engine rejected it as mixed.
                None => self.imm_emit_vertex(),
            }
        }
        match method {
            M_VP_UPLOAD_INST..0x0C00 => self.vp_word(method, arg),
            M_VP_UPLOAD_CONST..0x1F80 => {
                let word = (method - M_VP_UPLOAD_CONST) >> 2;
                let slot = self.regs[ix(M_VP_UPLOAD_CONST_ID)].wrapping_add(word >> 2);
                if let Some(c) = self.constants.get_mut(slot as usize) {
                    c[(word & 3) as usize] = arg;
                    self.mark_dirty(slot, slot + 1);
                }
                if diag_on() {
                    self.log_consts(word, &[arg.to_be_bytes()]);
                }
            }
            M_CLEAR_BUFFERS => {
                if let Some(f) = self.sink.clear {
                    // SAFETY: the sink's contract.
                    unsafe { f(self.sink.user, self, arg) };
                }
            }
            M_VERTEX_BEGIN_END | M_VB_VERTEX_BATCH | M_VB_INDEX_BATCH => self.draw(method, arg),
            // The vertex stream travels in the FIFO: every word between BEGIN and END, kept
            // in guest byte order for the same readers a vertex array uses. Past the cap the
            // whole stream is dropped.
            M_INLINE_ARRAY => {
                self.inline_push(&arg.to_be_bytes());
            }
            M_GCM_FLIP_HEAD_0 | M_GCM_FLIP_HEAD_1 | M_GCM_DRIVER_FLIP => {
                if let Some(f) = self.sink.flip {
                    // SAFETY: the sink's contract.
                    unsafe { f(self.sink.user, self, arg) };
                }
            }
            _ => {}
        }
    }

    /// The effect of a [`Class::Draw`] word. A batch has the first vertex or index in its low 24
    /// bits, the count less one above them.
    #[inline]
    fn draw(&mut self, m: u32, v: u32) {
        let batch = match m {
            M_VERTEX_BEGIN_END if v != 0 => return self.begin(v),
            M_VERTEX_BEGIN_END => return self.end(),
            M_VB_INDEX_BATCH => self.sink.draw_index_array,
            _ => self.sink.draw_arrays,
        };
        if let Some(f) = batch {
            // SAFETY: the sink's contract.
            unsafe { f(self.sink.user, self, v & 0xFF_FFFF, (v >> 24) + 1) };
        }
    }

    #[inline]
    fn bump_tex(&mut self, unit: u32) {
        let g = &mut self.tex_gen[unit as usize];
        *g = g.wrapping_add(1);
        self.tex_gen_all = self.tex_gen_all.wrapping_add(1);
    }

    fn begin(&mut self, primitive: u32) {
        self.in_begin_end = 1;
        self.current_primitive = primitive;
        self.inline_len = 0;
        self.inline_overflow = 0;
        self.imm_vertices = 0;
        if let Some(f) = self.sink.begin {
            // SAFETY: the sink's contract.
            unsafe { f(self.sink.user, self, primitive) };
        }
    }

    /// BEGIN_END(0).
    fn end(&mut self) {
        self.in_begin_end = 0;
        match self.imm_vertices {
            0 => self.finish(),
            _ => self.finish_immediate(),
        }
    }

    /// Immediate-mode vertices are declared as float4 attributes for this one draw, and the
    /// title's formats come back after it. Out of line: most draws have none, and pay for its
    /// frame.
    #[inline(never)]
    fn finish_immediate(&mut self) {
        let fmt = ix(M_VTXFMT);
        let mut saved = [0u32; NUM_ATTR];
        self.state_gen = self.state_gen.wrapping_add(1);
        let mask = self.imm_attr_mask;
        let stride = mask.count_ones() * 16;
        saved.copy_from_slice(&self.regs[fmt..fmt + NUM_ATTR]);
        for (a, r) in (0..).zip(&mut self.regs[fmt..fmt + NUM_ATTR]) {
            // F32, 4 components, the stream's stride; size 0 disables the rest.
            *r = if mask & (1 << a) != 0 {
                2 | (4 << 4) | (stride << 8)
            } else {
                2
            };
        }
        static SAID: AtomicU32 = AtomicU32::new(0);
        if log_first(&SAID, 1) {
            eprintln!(
                "[rsx-dispatch] immediate-mode primitive {}: {} vertices, attrs 0x{mask:04X}",
                self.current_primitive, self.imm_vertices
            );
        }
        self.finish();
        self.regs[fmt..fmt + NUM_ATTR].copy_from_slice(&saved);
        self.state_gen = self.state_gen.wrapping_add(1);
        self.imm_vertices = 0;
    }

    /// An inline stream goes to the sink before `end`, which draws what it has.
    #[inline]
    fn finish(&mut self) {
        if self.inline_len != 0
            && let Some(f) = self.sink.inline_array
        {
            // SAFETY: the sink's contract; `inline_len` bytes of `inline_data` are the stream.
            unsafe { f(self.sink.user, self, self.inline_data, self.inline_len) };
        }
        self.inline_len = 0;
        if let Some(f) = self.sink.end {
            // SAFETY: the sink's contract.
            unsafe { f(self.sink.user, self) };
        }
    }

    /// A transform program window word: instruction slot VP_UPLOAD_FROM_ID, lane by method,
    /// and the load pointer moves on after lane 3.
    fn vp_word(&mut self, m: u32, v: u32) {
        let lane = (ix(m)) & 3;
        let load = ix(M_VP_UPLOAD_FROM_ID);
        let pos = self.regs[load] as usize * 4 + lane;
        if pos < VP_WORDS && self.vp[pos] != v {
            self.vp[pos] = v;
            self.vp_gen = self.vp_gen.wrapping_add(1);
        }
        if lane == 3 {
            self.regs[load] = self.regs[load].wrapping_add(1);
        }
    }

    /// Words `[first, first + be.len())` of the transform-constant window (within its 32),
    /// big-endian: word i lands at `constants[VP_UPLOAD_CONST_ID + i / 4][i % 4]` as far as the
    /// file reaches, and the load pointer stays. The window's own registers and write counts
    /// are not kept on this bulk path: nothing reads them, and these words are about 70% of a
    /// frame's FIFO.
    fn const_words(&mut self, first: u32, be: &[[u8; 4]]) {
        debug_assert!(first as usize + be.len() <= 32);
        let id = self.regs[ix(M_VP_UPLOAD_CONST_ID)];
        let start = id as usize * 4 + first as usize;
        let flat = self.constants.as_flattened_mut();
        if start >= flat.len() {
            return;
        }
        let cnt = (flat.len() - start).min(be.len());
        for (d, b) in flat[start..].iter_mut().zip(be) {
            *d = u32::from_be_bytes(*b);
        }
        self.mark_dirty((start >> 2) as u32, (start + cnt).div_ceil(4) as u32);
    }

    /// Grows the constants' dirty range to cover `[lo, hi)`; an empty range takes it.
    #[inline]
    fn mark_dirty(&mut self, lo: u32, hi: u32) {
        let (from, to) = (self.const_dirty_lo.get(), self.const_dirty_hi.get());
        let (lo, hi) = if from == to {
            (lo, hi)
        } else {
            (from.min(lo), to.max(hi))
        };
        self.const_dirty_lo.set(lo);
        self.const_dirty_hi.set(hi);
    }

    /// `RSX_CONST_LOG`: the uploads of words `[first, first + be.len())` of the window into
    /// the logged slot range.
    #[cold]
    fn log_consts(&self, first: u32, be: &[[u8; 4]]) {
        let id = self.regs[ix(M_VP_UPLOAD_CONST_ID)];
        if let Some((lo, hi)) = diag().consts {
            static N: AtomicU32 = AtomicU32::new(0);
            for (i, b) in (first..).zip(be) {
                let slot = id + (i >> 2);
                if (lo..=hi).contains(&slot) && log_first(&N, 400) {
                    let lane = b"xyzw"[(i & 3) as usize] as char;
                    eprintln!(
                        "[const-load] c[{slot}].{lane} = 0x{:08X} (method 0x{:04X} id={id})",
                        u32::from_be_bytes(*b),
                        M_VP_UPLOAD_CONST + i * 4
                    );
                }
            }
        }
    }

    /// One plain-class write on the bulk path ([`Class`] other than `Slow` and `VpInst`).
    #[inline(always)]
    fn store(&mut self, idx: usize, class: Class, v: u32) {
        self.seen[idx] = self.seen[idx].wrapping_add(1);
        if self.regs[idx] != v {
            match class {
                Class::Texture => {
                    let m = (idx as u32) << 2;
                    self.bump_tex(if m >= M_TEX_OFFSET {
                        (m - M_TEX_OFFSET) >> 5
                    } else {
                        (m - M_TEX_SIZE1) >> 2
                    });
                }
                Class::VertexTexture => self.vtex_gen = self.vtex_gen.wrapping_add(1),
                Class::Plain => self.state_gen = self.state_gen.wrapping_add(1),
                _ => {}
            }
            self.regs[idx] = v;
        }
    }

    /// A packet's big-endian data words: method `method` (masked to 0x1FFC) and, when
    /// `incrementing`, the methods after it, one per word (`rsx_draw_engine_methods`).
    pub fn methods(&mut self, method: u32, be: &[[u8; 4]], incrementing: bool) {
        if diag_on() {
            for (i, b) in (0u32..).zip(be) {
                let m = if incrementing { method + i * 4 } else { method } & 0x1FFC;
                self.method(m, u32::from_be_bytes(*b));
            }
            return;
        }
        self.words(method, be, incrementing);
    }

    /// [`Self::methods`] with the diagnostics known to be off ([`diag_on`]). Most packets are one
    /// word, and most of those a plain store: that much is inlined, without a call.
    #[inline(always)]
    pub(super) fn words(&mut self, method: u32, be: &[[u8; 4]], incrementing: bool) {
        if let [b] = be {
            self.word(ix(method & 0x1FFC), u32::from_be_bytes(*b));
        } else {
            self.packet(method, be, incrementing);
        }
    }

    /// One word for register `i`, of the 3D class's. What every draw writes goes straight to its
    /// effect, the rest that has one to [`Self::method`], which asks for each effect in turn.
    #[inline(always)]
    fn word(&mut self, i: usize, v: u32) {
        let m = (i as u32) << 2;
        match CLASS[i] {
            Class::Slow | Class::VpInst => self.method(m, v),
            Class::Draw => self.drawn(m, v),
            class => self.store(i, class, v),
        }
    }

    /// A [`Class::Draw`] word, counted and stored.
    #[inline(never)]
    fn drawn(&mut self, m: u32, v: u32) {
        self.seen[ix(m)] = self.seen[ix(m)].wrapping_add(1);
        self.regs[ix(m)] = v;
        self.draw(m, v);
    }

    /// A packet of several words, the windows' bursts at once: constants, mostly after their load
    /// pointer, and program instructions.
    #[inline(never)]
    fn packet(&mut self, method: u32, be: &[[u8; 4]], incrementing: bool) {
        const CONSTANTS: usize = ix(M_VP_UPLOAD_CONST);
        let first = ix(method & 0x1FFC);
        let end = first + be.len();
        match be {
            _ if !incrementing && first == ix(M_INLINE_ARRAY) => self.inline_words(be),
            _ if !incrementing => {
                for b in be {
                    self.word(first, u32::from_be_bytes(*b));
                }
            }
            [id, words @ ..] if first + 1 == CONSTANTS && end <= CONSTANTS + 32 => {
                self.store(first, Class::Geometry, u32::from_be_bytes(*id));
                self.const_words(0, words);
            }
            _ if first >= CONSTANTS && end <= CONSTANTS + 32 => {
                self.const_words((first - CONSTANTS) as u32, be);
            }
            _ if first >= ix(M_VP_UPLOAD_INST) && end <= ix(0x0C00) => {
                self.vp_words(first, be);
            }
            _ => {
                for (i, b) in (first..).zip(be) {
                    self.word(i % METHODS, u32::from_be_bytes(*b));
                }
            }
        }
    }

    /// A run of INLINE_ARRAY words: what [`Self::method`] does for each, with one append.
    fn inline_words(&mut self, be: &[[u8; 4]]) {
        let Some(last) = be.last() else { return };
        let i = ix(M_INLINE_ARRAY);
        self.seen[i] = self.seen[i].wrapping_add(be.len() as u32);
        self.regs[i] = u32::from_be_bytes(*last);
        self.inline_push(be.as_flattened());
    }

    /// Words of the program upload window from register `idx0` on (all within it), with the
    /// window's bookkeeping held in locals.
    fn vp_words(&mut self, idx0: usize, be: &[[u8; 4]]) {
        for c in &mut self.seen[idx0..idx0 + be.len()] {
            *c = c.wrapping_add(1);
        }
        let load = ix(M_VP_UPLOAD_FROM_ID);
        let (mut at, mut vgen) = (self.regs[load], self.vp_gen);
        for (idx, b) in (idx0..).zip(be) {
            let v = u32::from_be_bytes(*b);
            self.regs[idx] = v;
            let lane = idx & 3;
            let pos = at as usize * 4 + lane;
            if pos < VP_WORDS && self.vp[pos] != v {
                self.vp[pos] = v;
                vgen = vgen.wrapping_add(1);
            }
            if lane == 3 {
                at = at.wrapping_add(1);
            }
        }
        (self.regs[load], self.vp_gen) = (at, vgen);
    }

    /// What a disabled attribute reads (the VTX_ATTR_4F block): (0, 0, 0, 1) while the block
    /// was never written.
    #[must_use]
    pub fn vertex_default(&self, attr: u32) -> [f32; 4] {
        if attr as usize >= NUM_ATTR {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let i = ix(M_VTX_ATTR_4F + attr * 0x10);
        let w: [u32; 4] = self.regs[i..i + 4].try_into().unwrap_or_default();
        if w == [0; 4] {
            [0.0, 0.0, 0.0, 1.0]
        } else {
            w.map(f32::from_bits)
        }
    }
}

pub mod ffi;
#[cfg(test)]
pub(in crate::rsx) mod tests;
