//! The RSX register file's method writes in bulk: a FIFO packet's data words into
//! ps3recomp's `rsx_dispatch` (`libs/video/rsx_dispatch.h`), the RSX walker's busiest loop.
//!
//! `rsx_dispatch_method` (C) handles one word: it counts the write, keeps the per-unit texture
//! generations, stores the register, and then tests a dozen ranges and cases for the few
//! methods that do more (vertex-data constants, the program and constant upload windows,
//! immediate-mode vertices, BEGIN_END, the draw batches, CLEAR). Most words of a frame are
//! plain register stores, so this module classifies a method once, through a table built at
//! compile time, stores the plain ones itself and hands only the others to the C function.
//! The transform-constant window (`rsx_dispatch_const_words` in C, ported here) is a
//! byte-swapping copy. Ported from ps3recomp's `libs/video/rsx_dispatch.c` and
//! `rsx_draw_engine.c` (`rsx_draw_engine_methods`), MIT, Copyright (c) 2026 Ned Heller /
//! sp00nznet and contributors (notice in `ps3recomp/LICENSE`).

use std::ffi::c_void;
use std::sync::OnceLock;

/// Methods a packet can name here (`rsx_draw_engine_methods` masks with 0x1FFC).
const METHODS: usize = 0x2000 / 4;
/// Registers in the file (`RSX_DSP_NUM_REGS`).
pub const NUM_REGS: usize = 0x10000 / 4;
/// Transform program words (`RSX_DSP_VP_WORDS`).
const VP_WORDS: usize = 544 * 4;
/// Transform constants (`RSX_DSP_NUM_CONSTANTS`).
pub const NUM_CONSTANTS: usize = 512;
/// Fragment texture units (`RSX_DSP_NUM_TEXTURES`).
const NUM_TEXTURES: usize = 16;

/// `struct rsx_dispatch` up to `state_gen`, field for field (all `u32`, so no padding); the C
/// side checks the offsets this relies on at compile time (`rsx_draw_engine.c`).
#[repr(C)]
pub struct Head {
    pub regs: [u32; NUM_REGS],
    pub vp: [u32; VP_WORDS],
    pub vp_gen: u32,
    pub constants: [[u32; 4]; NUM_CONSTANTS],
    pub const_dirty_lo: u32,
    pub const_dirty_hi: u32,
    pub tex_gen: [u32; NUM_TEXTURES],
    pub tex_gen_all: u32,
    pub vtex_gen: u32,
    /// Bumped when any register outside the per-draw geometry ones ([`Class::Geometry`]), the
    /// texture units and the upload windows takes a new value: a draw engine that derived its
    /// render state, targets, programs and bindings from the registers can tell they are the
    /// same as at its last draw.
    pub state_gen: u32,
}

/// `offsetof(rsx_dispatch, vtex_gen)`, checked by the C side.
pub const OFFSET_VTEX_GEN: usize = std::mem::offset_of!(Head, vtex_gen);
/// `offsetof(rsx_dispatch, seen)`: the per-register write counts, past the sink and the
/// begin/end state this module never touches. Checked by the C side.
pub const OFFSET_SEEN: usize = 82_620;

const _: () = assert!(OFFSET_VTEX_GEN == 82_512);
const _: () = assert!(OFFSET_SEEN >= std::mem::size_of::<Head>());

/// What a method write needs besides the store.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum Class {
    /// Count it and store it.
    Plain,
    /// A fragment texture unit's register (the 8-word block at 0x1A00 + 0x20u, CONTROL3 at
    /// 0x1840 + 4u): a new value bumps the unit's generation.
    Texture,
    /// A vertex texture unit's register (0x0900 + 0x20u): a new value bumps `vtex_gen`.
    VertexTexture,
    /// Where a draw's vertices and indices come from, which changes draw after draw: the
    /// vertex array offsets (0x1680), the vertex data base offset and index (0x1738, 0x173C),
    /// the index array (0x181C, 0x1820), the attribute defaults (0x1C00), and the two upload
    /// pointers whose effects `vp_gen` and the constants' dirty range track (0x1E9C, 0x1EFC).
    /// Stored without bumping `state_gen`.
    Geometry,
    /// The transform program upload window (0x0B80, 32 words): the word goes to instruction
    /// slot VP_UPLOAD_FROM_ID, lane by method, and the load pointer moves on after lane 3.
    VpInst,
    /// Anything with effects of its own: through `rsx_dispatch_method`.
    Slow,
}

const M_VP_UPLOAD_INST: u32 = 0x0B80;
const M_TEX_SIZE1: u32 = 0x1840;
const M_TEX_OFFSET: u32 = 0x1A00;
const M_VP_UPLOAD_CONST_ID: u32 = 0x1EFC;
const M_VP_UPLOAD_FROM_ID: u32 = 0x1E9C;
const M_VP_UPLOAD_CONST: u32 = 0x1F00;
const M_RENDER_ENABLE: u32 = 0x1E98;

/// The class of method `m` (a multiple of 4 below 0x2000), as `rsx_dispatch_method` treats it.
const fn class_of(m: u32) -> Class {
    match m {
        // Vertex-data constants (vtx_const_fold), the immediate-mode position words, the
        // constant upload window (const_words takes its bursts), and the switch: CLEAR_BUFFERS,
        // BEGIN_END, the two draw batches, INLINE_ARRAY.
        0x1500..0x1600
        | 0x1880..0x1A00
        | 0x1E40..0x1E80
        | 0x0A80..0x0B00
        | 0x1C0C
        | 0x1F00..0x1F80
        | 0x1D94
        | 0x1808
        | 0x1814
        | 0x1824
        | 0x1818 => Class::Slow,
        M_VP_UPLOAD_INST..0x0C00 => Class::VpInst,
        // OFFSET..CONTROL of the 16 units, and their CONTROL3 words.
        M_TEX_OFFSET..0x1C00 | M_TEX_SIZE1..0x1880 => Class::Texture,
        0x0900..0x0980 => Class::VertexTexture,
        0x1680..0x16C0
        | 0x1738
        | 0x173C
        | 0x181C
        | 0x1820
        | 0x1C00..0x1D00
        | M_VP_UPLOAD_FROM_ID
        | M_VP_UPLOAD_CONST_ID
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

/// The C side's one-word path: `void rsx_dispatch_method(rsx_dispatch*, u32 method, u32 arg)`.
pub type SlowFn = unsafe extern "C" fn(*mut c_void, u32, u32);

/// Whether a diagnostic the C path implements is on (`RSX_DSP_WATCH`, a watch on every
/// write; `RSX_CONST_LOG`, every constant upload): then every word goes through it.
fn diagnostics_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("RSX_DSP_WATCH").is_some() || std::env::var_os("RSX_CONST_LOG").is_some()
    })
}

/// The register file a packet writes.
///
/// # Safety (of every method)
///
/// `rsx` points to a live `rsx_dispatch` that nothing else touches during the call, and `slow`
/// is `rsx_dispatch_method` (or behaves like it) for that dispatcher.
pub struct Dispatch {
    rsx: *mut c_void,
    slow: SlowFn,
}

impl Dispatch {
    /// # Safety
    ///
    /// See [`Dispatch`].
    pub unsafe fn new(rsx: *mut c_void, slow: SlowFn) -> Self {
        Self { rsx, slow }
    }

    fn head(&mut self) -> &mut Head {
        // SAFETY: `rsx` is a live `rsx_dispatch` (struct Dispatch), which starts with `Head`.
        unsafe { &mut *self.rsx.cast::<Head>() }
    }

    fn seen(&mut self) -> &mut [u32; NUM_REGS] {
        // SAFETY: `seen` is `u32[RSX_DSP_NUM_REGS]` at OFFSET_SEEN, disjoint from `Head`.
        unsafe { &mut *self.rsx.byte_add(OFFSET_SEEN).cast() }
    }

    fn slow(&mut self, m: u32, v: u32) {
        // SAFETY: struct Dispatch.
        unsafe { (self.slow)(self.rsx, m, v) }
    }

    /// One method write, as `rsx_dispatch_method` makes it.
    #[inline(always)]
    fn method(&mut self, m: u32, v: u32) {
        let idx = (m >> 2) as usize;
        let class = CLASS[idx & (METHODS - 1)];
        match class {
            Class::Slow => return self.slow(m, v),
            Class::VpInst => return self.vp_words(m, &[v.to_be_bytes()]),
            _ => {}
        }
        let c = &mut self.seen()[idx];
        *c = c.wrapping_add(1);
        let h = self.head();
        if h.regs[idx] != v {
            match class {
                Class::Texture => {
                    let unit = if m >= M_TEX_OFFSET {
                        (m - M_TEX_OFFSET) >> 5
                    } else {
                        (m - M_TEX_SIZE1) >> 2
                    };
                    h.tex_gen[unit as usize] = h.tex_gen[unit as usize].wrapping_add(1);
                    h.tex_gen_all = h.tex_gen_all.wrapping_add(1);
                }
                Class::VertexTexture => h.vtex_gen = h.vtex_gen.wrapping_add(1),
                Class::Plain => h.state_gen = h.state_gen.wrapping_add(1),
                _ => {}
            }
            h.regs[idx] = v;
        }
    }

    /// Words `[first, first + be.len())` of the transform-constant window (within its 32),
    /// big-endian, straight into `constants` (`rsx_dispatch_const_words`). The window's own
    /// registers and write counts are not kept: nothing reads them, and these words are about
    /// 70% of a frame's FIFO (A Crack in Time's per-draw matrices), so each is now one
    /// byte-swapping store instead of three passes.
    fn const_words(&mut self, first: u32, be: &[[u8; 4]]) {
        debug_assert!(first as usize + be.len() <= 32);
        let h = self.head();
        // constants[] is one row-major array: word i of the burst lands at
        // constants[id][0] + first + i, as far as the file reaches.
        let start = h.regs[(M_VP_UPLOAD_CONST_ID >> 2) as usize] as usize * 4 + first as usize;
        let flat = h.constants.as_flattened_mut();
        if start >= flat.len() {
            return;
        }
        let cnt = (flat.len() - start).min(be.len());
        for (d, b) in flat[start..].iter_mut().zip(be) {
            *d = u32::from_be_bytes(*b);
        }
        let (slo, shi) = ((start >> 2) as u32, (start + cnt).div_ceil(4) as u32);
        // An empty dirty range takes the burst's; a range grows to cover it.
        let (lo, hi) = (h.const_dirty_lo, h.const_dirty_hi);
        (h.const_dirty_lo, h.const_dirty_hi) = if lo == hi {
            (slo, shi)
        } else {
            (lo.min(slo), hi.max(shi))
        };
    }

    /// Words of the program upload window from method `m` on (all within it), big-endian: what
    /// [`Self::method`] does for each, with the window's bookkeeping held in locals.
    fn vp_words(&mut self, m: u32, be: &[[u8; 4]]) {
        let idx0 = (m >> 2) as usize;
        for c in &mut self.seen()[idx0..idx0 + be.len()] {
            *c = c.wrapping_add(1);
        }
        let h = self.head();
        let load = (M_VP_UPLOAD_FROM_ID >> 2) as usize;
        let (mut at, mut vgen) = (h.regs[load], h.vp_gen);
        for (k, b) in be.iter().enumerate() {
            let v = u32::from_be_bytes(*b);
            let idx = idx0 + k;
            h.regs[idx] = v;
            let lane = idx & 3;
            let pos = at as usize * 4 + lane;
            if pos < VP_WORDS && h.vp[pos] != v {
                h.vp[pos] = v;
                vgen = vgen.wrapping_add(1);
            }
            if lane == 3 {
                at = at.wrapping_add(1);
            }
        }
        (h.regs[load], h.vp_gen) = (at, vgen);
    }

    /// A packet's data words: method `method` (masked to 0x1FFC) and, when `incrementing`,
    /// the methods after it, one per word (`rsx_draw_engine_methods`).
    pub fn methods(&mut self, method: u32, be: &[[u8; 4]], incrementing: bool) {
        if diagnostics_on() {
            for (i, b) in (0u32..).zip(be) {
                let m = if incrementing { method + i * 4 } else { method } & 0x1FFC;
                self.slow(m, u32::from_be_bytes(*b));
            }
            return;
        }
        if !incrementing {
            let m = method & 0x1FFC;
            for b in be {
                self.method(m, u32::from_be_bytes(*b));
            }
            return;
        }
        let mut i = 0;
        while i < be.len() {
            let (m, rest) = ((method + i as u32 * 4) & 0x1FFC, be.len() - i);
            i += if (M_VP_UPLOAD_CONST..M_VP_UPLOAD_CONST + 0x80).contains(&m) {
                let first = (m - M_VP_UPLOAD_CONST) >> 2;
                let n = ((32 - first) as usize).min(rest);
                self.const_words(first, &be[i..i + n]);
                n
            } else if (M_VP_UPLOAD_INST..0x0C00).contains(&m) {
                let n = (((0x0C00 - m) >> 2) as usize).min(rest);
                self.vp_words(m, &be[i..i + n]);
                n
            } else {
                self.method(m, u32::from_be_bytes(be[i]));
                1
            };
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::cell::RefCell;

    /// A whole `rsx_dispatch` worth of bytes, so `seen` is in bounds.
    #[repr(C, align(8))]
    pub(in crate::rsx) struct File {
        pub(in crate::rsx) head: Head,
        rest: [u8; 164_560 - std::mem::size_of::<Head>()],
    }

    pub(in crate::rsx) fn file() -> Box<File> {
        // SAFETY: all-zero is a valid File (plain integers).
        unsafe { Box::new_zeroed().assume_init() }
    }

    // The words the C path got, per test thread.
    thread_local!(static SLOW: RefCell<Vec<(u32, u32)>> = const { RefCell::new(Vec::new()) });

    unsafe extern "C" fn record(_: *mut c_void, m: u32, v: u32) {
        SLOW.with_borrow_mut(|s| s.push((m, v)));
    }

    fn seen(f: &File, idx: usize) -> u32 {
        // SAFETY: inside File.
        unsafe {
            (&raw const *f)
                .byte_add(OFFSET_SEEN + idx * 4)
                .cast::<u32>()
                .read()
        }
    }

    pub(in crate::rsx) fn dispatch(f: &mut File) -> Dispatch {
        // SAFETY: f is a whole file and `record` stands in for the C path.
        unsafe { Dispatch::new((f as *mut File).cast(), record) }
    }

    fn w(v: u32) -> [u8; 4] {
        v.to_be_bytes()
    }

    #[test]
    fn classes_and_constants() {
        let all = |c, ms: &[u32]| ms.iter().all(|&m| class_of(m) == c);
        assert!(all(
            Class::Texture,
            &[0x1A00, 0x1A1C, 0x1BFC, 0x1840, 0x187C]
        ));
        assert!(all(Class::VertexTexture, &[0x0900, 0x097C]));
        assert!(all(Class::Plain, &[0x0980, 0x1740, 0x1EA0, 0x0208]));
        let geometry = [
            0x1680, 0x16BC, 0x1738, 0x173C, 0x181C, 0x1820, 0x1C08, 0x1E98, 0x1E9C, 0x1EFC,
        ];
        assert!(all(Class::Geometry, &geometry));
        assert!(all(Class::Slow, &[0x1808, 0x1508, 0x1C0C]));

        let mut f = file();
        let mut d = dispatch(&mut f);
        // Unit 1: two new words (two bumps), the offset again unchanged (none), then a new one.
        d.methods(0x1A20, &[w(5), w(7)], true);
        d.methods(0x1A20, &[w(5)], false);
        d.methods(0x1A20, &[w(6)], false);
        assert_eq!((f.head.tex_gen[1], f.head.tex_gen_all), (3, 3));
        assert_eq!((f.head.regs[0x1A24 >> 2], seen(&f, 0x1A20 >> 2)), (7, 3));
        // Constants: id 3, a burst from word 2 that crosses into constant 4.
        d.methods(0x1EFC, &[w(3)], false);
        d.methods(0x1F00 + 2 * 4, &[w(0x11), w(0x22), w(0x33)], true);
        assert_eq!(f.head.constants[3][2..], [0x11, 0x22]);
        assert_eq!(f.head.constants[4][0], 0x33);
        assert_eq!((f.head.const_dirty_lo, f.head.const_dirty_hi), (3, 5));
        // A slow method goes to the C path with its value, in order with the rest.
        d.methods(0x1804, &[w(1), w(9), w(0)], true);
        assert_eq!((f.head.regs[0x1804 >> 2], f.head.regs[0x180C >> 2]), (1, 0));
        assert_eq!(seen(&f, 0x180C >> 2), 1);
        assert_eq!(SLOW.take(), [(0x1808, 9)]);
    }

    #[test]
    fn state_generation() {
        let mut f = file();
        let mut d = dispatch(&mut f);
        // A state register: a new value bumps it, the same value again does not.
        d.methods(0x0208, &[w(5)], false);
        d.methods(0x0208, &[w(5)], false);
        assert_eq!(f.head.state_gen, 1);
        // Geometry, texture and constant-window words leave it alone.
        d.methods(0x1680, &[w(1), w(2)], true);
        d.methods(0x181C, &[w(9)], false);
        d.methods(0x1A00, &[w(3)], false);
        d.methods(0x1EFC, &[w(4)], false);
        d.methods(0x1F00, &[w(4)], false);
        assert_eq!(f.head.state_gen, 1);
        d.methods(0x1740, &[w(0x22)], false);
        assert_eq!(f.head.state_gen, 2);
    }

    #[test]
    fn program_upload() {
        assert!([0x0B80, 0x0BFC].map(class_of) == [Class::VpInst; 2]);
        assert_eq!(class_of(0x0C00), Class::Plain);
        let mut f = file();
        let mut d = dispatch(&mut f);
        let load = (M_VP_UPLOAD_FROM_ID >> 2) as usize;
        // Load from instruction 2: two instructions, then the same first word again.
        d.methods(M_VP_UPLOAD_FROM_ID, &[w(2)], false);
        let words: Vec<[u8; 4]> = (1..=8).map(w).collect();
        d.methods(M_VP_UPLOAD_INST, &words, true);
        assert_eq!(f.head.vp[8..16], [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!((f.head.regs[load], f.head.vp_gen), (4, 8));
        assert_eq!((f.head.regs[0x0B9C >> 2], seen(&f, 0x0B80 >> 2)), (8, 1));
        d.methods(M_VP_UPLOAD_FROM_ID, &[w(2)], false);
        d.methods(M_VP_UPLOAD_INST, &words[..4], true);
        assert_eq!((f.head.vp_gen, f.head.regs[load]), (8, 3));
    }
}
