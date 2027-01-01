//! RSX fragment programs (the NV40 fragment ISA) as HLSL pixel shaders.
//!
//! Ported from ps3recomp's `libs/video/rsx_fp_decompiler.c`, MIT, Copyright (c) 2026 Ned Heller /
//! sp00nznet and contributors (notice in `ps3recomp/LICENSE`).
//!
//! An instruction is four words, each stored big-endian with its 16-bit halves swapped
//! ([`read_word`]). A source of type CONST pulls the next 16 bytes in as an inline constant.
//! The field layout (Mesa/nouveau `nvfx_shader.h`):
//!
//! - OPDEST (word 0): end [0], output register [1:6], half output [7], set CC [8], write mask
//!   x/y/z/w [9:12], input [13:16], texture unit [17:20], EXP_TEX (`_bx2`) [21], opcode [24:29],
//!   no output [30], saturate [31].
//! - SRC0/1/2 (words 1-3): register type [0:1] (0 temp, 1 input, 2 constant), register [2:7],
//!   half [8], swizzle [9:16], negate [17]. Word 1 also holds the execution condition (exec_if
//!   lt/eq/gt [18:20], CC swizzle [21:28], CC written [30], CC read [31]) and SRC0's abs [29];
//!   word 2 SRC1's abs [18], the input precisions [19:27], the result scale [28:30] and the
//!   branch flag [31]; word 3's bit 31 is the perspective correction of an input read.
//!
//! [`decompile`] writes the body first and the preamble after it, because the return type
//! (one colour or a struct of targets) is only known once every instruction is decoded.

#![allow(
    clippy::doc_markdown,
    reason = "ISA and HLSL names (TXP, SV_TARGET, PSConstants) read as words"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    reason = "programs are at most a few KiB and the C ABI counts in u32 and int"
)]
#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools,
    reason = "a, b, c are the three sources and w0..w3 the four words, as the ISA names them; \
              one arm per opcode"
)]

mod ffi;
mod post;
#[cfg(test)]
mod tests;

pub(crate) use ffi::rsx_fp_cube_array_style;
pub use post::{
    Patched, Unpatchable, alpha_test, alpha_test_buffered, depth_bounds, discard_clipped,
    srgb_output, unnorm_scale, wpos_grid,
};

use std::fmt::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use super::{fp_div, fp_regs, fp_srgb};

const END: u32 = 1;
const OUT_HALF: u32 = 1 << 7;
const COND_WRITE: u32 = 1 << 8;
const EXP_TEX: u32 = 1 << 21;
const OUT_NONE: u32 = 1 << 30;
const OUT_SAT: u32 = 1 << 31;
const SRC_HALF: u32 = 1 << 8;
const SRC_NEGATE: u32 = 1 << 17;
const SRC0_ABS: u32 = 1 << 29;
const SRC1_ABS: u32 = 1 << 18;
const BRANCH: u32 = 1 << 31;
const EXEC_LT: u32 = 1 << 18;
const EXEC_EQ: u32 = 1 << 19;
const EXEC_GR: u32 = 1 << 20;
const COND_MOD_REG: u32 = 1 << 30;
const COND_REG: u32 = 1 << 31;
const TYPE_TEMP: u32 = 0;
const TYPE_INPUT: u32 = 1;
const TYPE_CONST: u32 = 2;
/// SHADER_CONTROL: 32-bit exports (colour in r0) rather than 16-bit (h0).
const CTRL_32BIT_EXPORTS: u32 = 0x40;
/// `RSX_FP_CTRL_AUTO`: no control word; the export file is whichever of r0/h0 was written.
pub const CTRL_AUTO: u32 = 0xFFFF_FFFF;
/// `RSX_FP_MAX_INLINE_CONSTANTS`.
pub const MAX_CONSTANTS: usize = 2048;
/// The four colour exports' registers, `[half][target]`: r0/r2/r3/r4 with 32-bit exports,
/// h0/h4/h6/h8 with 16-bit ones.
const EXPORT_REG: [[u32; 4]; 2] = [[0, 2, 3, 4], [0, 4, 6, 8]];

mod op {
    pub const NOP: u32 = 0x00;
    pub const MOV: u32 = 0x01;
    pub const MUL: u32 = 0x02;
    pub const ADD: u32 = 0x03;
    pub const MAD: u32 = 0x04;
    pub const DP3: u32 = 0x05;
    pub const DP4: u32 = 0x06;
    pub const DST: u32 = 0x07;
    pub const MIN: u32 = 0x08;
    pub const MAX: u32 = 0x09;
    pub const SLT: u32 = 0x0A;
    pub const SGE: u32 = 0x0B;
    pub const SLE: u32 = 0x0C;
    pub const SGT: u32 = 0x0D;
    pub const SNE: u32 = 0x0E;
    pub const SEQ: u32 = 0x0F;
    pub const FRC: u32 = 0x10;
    pub const FLR: u32 = 0x11;
    pub const KIL: u32 = 0x12;
    pub const PK4B: u32 = 0x13;
    pub const UP4B: u32 = 0x14;
    pub const DDX: u32 = 0x15;
    pub const DDY: u32 = 0x16;
    pub const TEX: u32 = 0x17;
    pub const TXP: u32 = 0x18;
    pub const TXD: u32 = 0x19;
    pub const RCP: u32 = 0x1A;
    pub const RSQ: u32 = 0x1B;
    pub const EX2: u32 = 0x1C;
    pub const LG2: u32 = 0x1D;
    pub const LIT: u32 = 0x1E;
    pub const LRP: u32 = 0x1F;
    pub const STR: u32 = 0x20;
    pub const SFL: u32 = 0x21;
    pub const COS: u32 = 0x22;
    pub const SIN: u32 = 0x23;
    pub const PK2H: u32 = 0x24;
    pub const UP2H: u32 = 0x25;
    pub const POW: u32 = 0x26;
    pub const PK4UB: u32 = 0x27;
    pub const UP4UB: u32 = 0x28;
    pub const PK2US: u32 = 0x29;
    pub const UP2US: u32 = 0x2A;
    pub const PKG: u32 = 0x2C;
    pub const UPG: u32 = 0x2D;
    pub const DP2A: u32 = 0x2E;
    pub const TXL: u32 = 0x2F;
    pub const TXB: u32 = 0x31;
    pub const TEXBEM: u32 = 0x33;
    pub const TXPBEM: u32 = 0x34;
    pub const RFL: u32 = 0x36;
    pub const DP2: u32 = 0x38;
    pub const NRM: u32 = 0x39;
    pub const DIV: u32 = 0x3A;
    pub const DIVSQ: u32 = 0x3B;
    pub const LIF: u32 = 0x3C;
    pub const FENCT: u32 = 0x3D;
    pub const FENCB: u32 = 0x3E;
}

/// `rsx_fp_opcode_name`: the mnemonic, or "?".
#[must_use]
pub const fn opcode_name(o: u32) -> &'static str {
    match o {
        op::NOP => "NOP",
        op::MOV => "MOV",
        op::MUL => "MUL",
        op::ADD => "ADD",
        op::MAD => "MAD",
        op::DP3 => "DP3",
        op::DP4 => "DP4",
        op::DST => "DST",
        op::MIN => "MIN",
        op::MAX => "MAX",
        op::SLT => "SLT",
        op::SGE => "SGE",
        op::SLE => "SLE",
        op::SGT => "SGT",
        op::SNE => "SNE",
        op::SEQ => "SEQ",
        op::FRC => "FRC",
        op::FLR => "FLR",
        op::KIL => "KIL",
        op::DDX => "DDX",
        op::DDY => "DDY",
        op::TEX => "TEX",
        op::TXP => "TXP",
        op::TXD => "TXD",
        op::RCP => "RCP",
        op::RSQ => "RSQ",
        op::EX2 => "EX2",
        op::LG2 => "LG2",
        op::LIT => "LIT",
        op::LRP => "LRP",
        op::STR => "STR",
        op::SFL => "SFL",
        op::COS => "COS",
        op::SIN => "SIN",
        op::POW => "POW",
        op::DP2A => "DP2A",
        op::TXL => "TXL",
        op::TXB => "TXB",
        op::RFL => "RFL",
        op::DIV => "DIV",
        op::DP2 => "DP2",
        op::NRM => "NRM",
        op::DIVSQ => "DIVSQ",
        op::LIF => "LIF",
        op::PK4B => "PK4B",
        op::UP4B => "UP4B",
        op::PK2H => "PK2H",
        op::UP2H => "UP2H",
        op::PK4UB => "PK4UB",
        op::UP4UB => "UP4UB",
        op::PK2US => "PK2US",
        op::UP2US => "UP2US",
        op::PKG => "PKG",
        op::UPG => "UPG",
        op::FENCT => "FENCT",
        op::FENCB => "FENCB",
        _ => "?",
    }
}

/// `rsx_fp_read_word`: one word as the RSX reads it (big-endian, halves swapped).
#[must_use]
pub const fn read_word(p: &[u8]) -> u32 {
    u32::from_be_bytes([p[0], p[1], p[2], p[3]]).rotate_left(16)
}

/// The four words of the instruction at `off` (16 bytes there).
fn words(code: &[u8], off: usize) -> [u32; 4] {
    let p = &code[off..off + 16];
    [
        read_word(p),
        read_word(&p[4..]),
        read_word(&p[8..]),
        read_word(&p[12..]),
    ]
}

const fn has_const(w: &[u32; 4]) -> bool {
    w[1] & 3 == TYPE_CONST || w[2] & 3 == TYPE_CONST || w[3] & 3 == TYPE_CONST
}

const fn opcode(w0: u32) -> u32 {
    (w0 >> 24) & 0x3F
}

const fn unit(w0: u32) -> u32 {
    (w0 >> 17) & 15
}

const fn is_fetch(o: u32) -> bool {
    matches!(o, op::TEX | op::TXP | op::TXB | op::TXL | op::TXD)
}

/// `rsx_fp_program_size`: the bytes up to and including the END instruction (with its
/// constant, when that fits), or 0 when there is none.
#[must_use]
pub fn program_size(code: &[u8]) -> u32 {
    let mut off = 0;
    while off + 16 <= code.len() {
        let w = words(code, off);
        off += 16;
        if has_const(&w) && off + 16 <= code.len() {
            off += 16;
        }
        if w[0] & END != 0 {
            return off as u32;
        }
    }
    0
}

/// All a draw has to know of a program, in one walk over it as it arrives: where it ends,
/// [`texture_mask`], [`constants`] and [`structural_hash`]. A title that writes its constants
/// into the program has it read again for every other draw.
pub struct Walk {
    off: usize,
    hash: u64,
    instrs: u32,
    consts: u32,
    /// The units it samples so far.
    pub sampled: u32,
    /// More constants than a program can have.
    over: bool,
}

impl Walk {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            off: 0,
            hash: hash_bytes(&0x3153_5046u32.to_ne_bytes(), seed),
            instrs: 0,
            consts: 0,
            sampled: 0,
            over: false,
        }
    }

    /// The whole of `code`; None when its END, or a constant, is not there or it has too many.
    fn whole(code: &[u8], seed: u64, constant: impl FnMut([u32; 4])) -> Option<Self> {
        let mut walk = Self::new(seed);
        walk.on(code, constant)?;
        (!walk.over).then_some(walk)
    }

    /// Goes on through `code`, which starts as it did the last time, and gives its constants to
    /// `constant` as they are. The program's bytes once its END is there, with its constant.
    pub fn on(&mut self, code: &[u8], mut constant: impl FnMut([u32; 4])) -> Option<usize> {
        while let Some(at) = code.get(self.off..).and_then(<[u8]>::first_chunk::<16>) {
            let w = words(at, 0);
            let mut next = self.off + 16;
            if has_const(&w) {
                let raw = code.get(next..).and_then(<[u8]>::first_chunk::<16>)?;
                next += 16;
                self.over |= self.consts as usize >= MAX_CONSTANTS;
                if !self.over {
                    self.consts += 1;
                    constant(words(raw, 0));
                }
            }
            self.hash = hash_bytes(at, self.hash);
            self.instrs += 1;
            if w[2] & BRANCH == 0 && is_fetch(opcode(w[0])) {
                self.sampled |= 1 << unit(w[0]);
            }
            self.off = next;
            if w[0] & END != 0 {
                return Some(next);
            }
        }
        None
    }

    /// [`structural_hash`] of a program that has ended.
    #[must_use]
    pub fn structure(&self) -> u64 {
        if self.over {
            return 0;
        }
        let h = hash_bytes(&self.instrs.to_ne_bytes(), self.hash);
        hash_bytes(&self.consts.to_ne_bytes(), h)
    }
}

/// `rsx_fp_sanitize_constant_word`: an inline constant word, or 0 for a non-finite one
/// (counted in `g_rsx_fp_nonfinite_constants`). A NaN constant poisons every pixel.
#[must_use]
pub fn sanitize(w: u32) -> u32 {
    let f = f32::from_bits(w);
    if (-3.0e38..=3.0e38).contains(&f) {
        w
    } else {
        ffi::g_rsx_fp_nonfinite_constants.fetch_add(1, Relaxed);
        0
    }
}

/// `rsx_fp_collect_constants`: the inline constants in order, or None for a program with no
/// end, a constant that does not fit, or more than [`MAX_CONSTANTS`].
#[must_use]
pub fn constants(code: &[u8]) -> Option<Vec<[u32; 4]>> {
    let mut out = Vec::new();
    Walk::whole(code, 0, |c| out.push(c.map(sanitize)))?;
    Some(out)
}

/// `rsx_fp_texture_mask`: the units a TEX, TXP, TXD, TXB or TXL samples, or 0xFFFF for a
/// program with no end.
#[must_use]
pub fn texture_mask(code: &[u8]) -> u32 {
    let mut mask = 0;
    let mut off = 0;
    while off + 16 <= code.len() {
        let w = words(code, off);
        off += 16;
        if w[2] & BRANCH == 0 && is_fetch(opcode(w[0])) {
            mask |= 1 << unit(w[0]);
        }
        if has_const(&w) {
            off += 16;
        }
        if w[0] & END != 0 {
            return mask;
        }
    }
    0xFFFF
}

/// The units the non-branch instructions for which `hit` holds read, the constant after a
/// non-branch instruction skipped; `Some` once the walk reaches END.
fn units_where(code: &[u8], hit: impl Fn(u32, u32) -> bool) -> (u32, bool) {
    let mut units = 0;
    let mut off = 0;
    while off + 16 <= code.len() {
        let w = words(code, off);
        let plain = w[2] & BRANCH == 0;
        if plain && hit(w[0], opcode(w[0])) {
            units |= 1 << unit(w[0]);
        }
        off += 16;
        if plain && has_const(&w) {
            off += 16;
        }
        if w[0] & END != 0 {
            return (units, true);
        }
    }
    (units, false)
}

/// `rsx_fp_texture_units`: every unit a fetch (TEXBEM and TXPBEM too) reads, ended or not.
#[must_use]
pub fn texture_units(code: &[u8]) -> u32 {
    units_where(code, |_, o| {
        is_fetch(o) || o == op::TEXBEM || o == op::TXPBEM
    })
    .0
}

/// `rsx_fp_texture_gamma_units`: units a fetch without `_bx2` reads that `gamma` marks; 0 for
/// a program with no end.
#[must_use]
pub fn gamma_units(code: &[u8], gamma: &[u8; 16]) -> u32 {
    match units_where(code, |w0, o| {
        w0 & EXP_TEX == 0
            && gamma[unit(w0) as usize] != 0
            && (is_fetch(o) || o == op::TEXBEM || o == op::TXPBEM)
    }) {
        (u, true) => u,
        _ => 0,
    }
}

const fn plain_fetch(o: u32) -> bool {
    matches!(o, op::TEX | op::TXP | op::TXB | op::TXL)
}

/// `rsx_fp_texture_expand_units`: units a TEX, TXP, TXB or TXL reads that `expand` marks.
#[must_use]
pub fn expand_units(code: &[u8], expand: &[u8; 16]) -> u32 {
    match units_where(code, |w0, o| {
        expand[unit(w0) as usize] != 0 && plain_fetch(o)
    }) {
        (u, true) => u,
        _ => 0,
    }
}

/// `rsx_fp_texture_bx2_units`: units a TEX, TXP, TXB or TXL reads with `_bx2`.
#[must_use]
pub fn bx2_units(code: &[u8]) -> u32 {
    match units_where(code, |w0, o| w0 & EXP_TEX != 0 && plain_fetch(o)) {
        (u, true) => u,
        _ => 0,
    }
}

/// FNV-1a 64 over `data`, eight bytes at a time (a cache key), then the rest bytewise.
#[inline]
fn hash_bytes(data: &[u8], mut h: u64) -> u64 {
    const PRIME: u64 = 1_099_511_628_211;
    let (chunks, rest) = data.as_chunks::<8>();
    for c in chunks {
        h = (h ^ u64::from_ne_bytes(*c)).wrapping_mul(PRIME);
    }
    for &b in rest {
        h = (h ^ u64::from(b)).wrapping_mul(PRIME);
    }
    h
}

/// `rsx_fp_structural_hash`: the instruction bytes and their order, constants skipped; 0 for
/// a malformed program.
#[must_use]
pub fn structural_hash(code: &[u8], seed: u64) -> u64 {
    Walk::whole(code, seed, |_| {}).map_or(0, |walk| walk.structure())
}

/// `float4(%g,%g,%g,%g)`.
fn literal(k: [f32; 4]) -> String {
    format!(
        "float4({},{},{},{})",
        fmt_g(k[0].into(), 6),
        fmt_g(k[1].into(), 6),
        fmt_g(k[2].into(), 6),
        fmt_g(k[3].into(), 6)
    )
}

/// `rsx_fp_shadow_desc`.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct ShadowDesc {
    /// 0 off, 1 supported, 2 an active layout this cannot do.
    pub enabled: u8,
    pub func: u8,
    pub linear: u8,
    pub unnormalized: u8,
}

impl ShadowDesc {
    /// `rsx_fp_shadow_desc_from_texture`.
    #[must_use]
    pub const fn from_texture(
        format: u32,
        dimension: u32,
        cube: u32,
        mips: u32,
        filter: u32,
        address: u32,
        control0: u32,
    ) -> Self {
        let base = format & 0x9F;
        let func = (address >> 28) & 15;
        if control0 & 0x8000_0000 == 0
            || control0 & 4 != 0
            || !matches!(base, 0x90..=0x93)
            || func == 0
            || func == 7
        {
            return Self {
                enabled: 0,
                func: 0,
                linear: 0,
                unnormalized: 0,
            };
        }
        let (minf, magf) = ((filter >> 16) & 7, (filter >> 24) & 7);
        let minlin = matches!(minf, 2 | 4 | 6);
        let maglin = magf == 2;
        let odd = base == 0x91
            || base == 0x93
            || func > 7
            || dimension != 2
            || cube != 0
            || mips > 1
            || minf < 1
            || minf > 6
            || magf < 1
            || magf > 2
            || minlin != maglin;
        Self {
            enabled: if odd { 2 } else { 1 },
            func: func as u8,
            linear: minlin as u8,
            unnormalized: (format & 0x40 != 0) as u8,
        }
    }
}

/// `CELL_GCM_SURFACE_F_*`, the colour targets that hold halves or floats. The formats above them,
/// 14 to 16, are the 8-bit `X8B8G8R8` and `A8B8G8R8`.
const F_W16Z16Y16X16: u32 = 11;
const F_W32Z32Y32X32: u32 = 12;
const F_X32: u32 = 13;

/// `rsx_fp_alpha_scale`: `fp_alpha.z` for the surface format, the levels a UNORM8 target
/// stores alpha in (255), or 0 on half and float targets, which store it as it is.
#[must_use]
pub const fn alpha_scale(surface_color_format: u32) -> f32 {
    match surface_color_format {
        F_W16Z16Y16X16 | F_W32Z32Y32X32 | F_X32 => 0.0,
        _ => 255.0,
    }
}

/// `rsx_fp_alpha_ref`: SET_ALPHA_REF for the surface format (UNORM8, or a half for
/// W16Z16Y16X16, or a float for X32 and W32Z32Y32X32).
#[must_use]
pub fn alpha_ref(raw: u32, surface_color_format: u32) -> f32 {
    match surface_color_format {
        F_W16Z16Y16X16 => half_to_float(raw as u16),
        F_W32Z32Y32X32 | F_X32 => f32::from_bits(raw),
        _ => f32::from(raw.to_le_bytes()[0]) / 255.0,
    }
}

fn half_to_float(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let (exp, man) = (u32::from(h >> 10) & 0x1F, u32::from(h) & 0x3FF);
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            // Subnormal: normalise.
            let shift = man.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | (((man << shift) & 0x3FF) << 13)
        }
        0x1F => sign | 0x7F80_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// `rsx_fp_srgb_output_enabled`: SHADER_PACKER's sRGB conversion applies (16-bit exports to an
/// integer surface).
#[must_use]
pub const fn srgb_output_enabled(packer: u32, ctrl: u32, color_format: u32) -> bool {
    packer != 0 && ctrl & CTRL_32BIT_EXPORTS == 0 && !matches!(color_format, F_W16Z16Y16X16..=F_X32)
}

/// C's `%.{p}g` for a finite or non-finite double.
#[must_use]
pub fn fmt_g(v: f64, p: usize) -> String {
    if !v.is_finite() {
        let s = if v.is_nan() { "nan" } else { "inf" };
        return if v.is_sign_negative() {
            format!("-{s}")
        } else {
            s.into()
        };
    }
    let p = p.max(1);
    let e = format!("{:.*e}", p - 1, v);
    let (m, x) = e.split_once('e').unwrap_or((&e, "0"));
    let x: i32 = x.parse().unwrap_or(0);
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            s.to_owned()
        }
    };
    if x < -4 || x >= p as i32 {
        format!(
            "{}e{}{:02}",
            strip(m),
            if x < 0 { '-' } else { '+' },
            x.abs()
        )
    } else {
        strip(&format!("{:.*}", (p as i32 - 1 - x) as usize, v))
    }
}

/// The texture state a program is translated for.
#[derive(Clone, Copy, Default, Debug)]
pub struct TexState {
    /// `rsx_fp_cube_array_style`: cube units from a second array at t48 (Vulkan's fixed
    /// layout) instead of one register each.
    pub cube_array: bool,
    /// Depth-compare units and their ZFUNC.
    pub shadow_mask: u32,
    pub shadow_func: [u8; 16],
    /// Units returning 2x-1 (TEXTURE_ADDRESS BIASED).
    pub biased_mask: u32,
    /// Four bits a unit: channels decoded from sRGB on read.
    pub gamma_mask: u64,
    /// Colour outputs encoded to sRGB.
    pub srgb_out: bool,
    /// Texture modes from `fp_texp` constants (buffered programs).
    pub dynamic: bool,
    pub tex3d_mask: u32,
    pub layered_mask: u32,
    pub msdf_mask: u32,
}

/// One decompile's inputs besides the program.
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    /// The SHADER_CONTROL word, or [`CTRL_AUTO`].
    pub ctrl: u32,
    /// Units bound as cube maps and as volumes.
    pub cube_mask: u32,
    pub vol_mask: u32,
    /// Constants from the PSConstants block instead of literals.
    pub buffered: bool,
    pub shadow: Option<&'a [ShadowDesc; 16]>,
    pub gamma: Option<&'a [u8; 16]>,
    pub expand: Option<&'a [u8; 16]>,
    pub tex: TexState,
    /// The caller's buffer, NUL included: the body must fit it before its registers are
    /// made plain variables, and those only replace it when they fit.
    pub cap: usize,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Self {
            ctrl: CTRL_AUTO,
            cube_mask: 0,
            vol_mask: 0,
            buffered: false,
            shadow: None,
            gamma: None,
            expand: None,
            tex: TexState::default(),
            cap: usize::MAX,
        }
    }
}

/// A decompiled program.
#[derive(Debug)]
pub struct Shader {
    pub hlsl: String,
    /// Instructions decoded, branches included.
    pub instrs: i32,
    /// Inline constant slots of a buffered program (0 otherwise).
    pub constants: u32,
}

/// Why a program was refused; `constants` is the buffered slot count when it was known
/// (the C wrote it before failing).
#[derive(Debug, Default)]
pub struct Refused {
    pub constants: Option<u32>,
}

/// `PS3_LOG_FIRST`: true for the first `limit` calls.
fn first(n: &AtomicU32, limit: u32) -> bool {
    n.try_update(Relaxed, Relaxed, |v| (v < limit).then_some(v + 1))
        .is_ok()
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// C's `atoi`: the leading decimal integer.
fn atoi(s: &str) -> i64 {
    let s = s.trim_start();
    let (neg, d) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let n = d.bytes().take_while(u8::is_ascii_digit).fold(0i64, |n, c| {
        n.saturating_mul(10).saturating_add(i64::from(c - b'0'))
    });
    if neg { -n } else { n }
}

/// `RSX_FP_DEBUG=<structural hash hex>:<n>:<reg[.swz]>`: that program exports register `reg`
/// as it is after its `n`-th translated instruction.
struct Probe {
    hash: u64,
    n: u32,
    reg: String,
}

fn probe() -> Option<&'static Probe> {
    static P: OnceLock<Option<Probe>> = OnceLock::new();
    P.get_or_init(|| {
        let e = env("RSX_FP_DEBUG")?;
        let e = e.trim_start();
        let h = e
            .strip_prefix("0x")
            .or_else(|| e.strip_prefix("0X"))
            .unwrap_or(e);
        let hex = h.bytes().take_while(u8::is_ascii_hexdigit).count();
        let hash = if hex == 0 {
            0
        } else {
            u64::from_str_radix(&h[..hex], 16).unwrap_or(u64::MAX)
        };
        let rest = h[hex..].strip_prefix(':')?;
        let n = atoi(rest);
        let digits = rest
            .trim_start()
            .bytes()
            .take_while(|c| c.is_ascii_digit() || *c == b'-' || *c == b'+')
            .count();
        let reg = rest.trim_start()[digits..].strip_prefix(':')?;
        let reg: String = reg.chars().take(31).collect();
        (n >= 0 && (reg.starts_with('r') || reg.starts_with('h'))).then_some(Probe {
            hash,
            n: n as u32,
            reg,
        })
    })
    .as_ref()
}

/// `RSX_FP_SHADOW_DEBUG`: set (any value), and its mode.
fn shadow_debug() -> Option<i64> {
    static D: OnceLock<Option<i64>> = OnceLock::new();
    *D.get_or_init(|| env("RSX_FP_SHADOW_DEBUG").map(|v| atoi(&v)))
}

/// `RSX_FP_SHADOW_OUT`: the expression a depth-compare program returns instead.
fn shadow_out() -> Option<&'static str> {
    static O: OnceLock<Option<String>> = OnceLock::new();
    O.get_or_init(|| env("RSX_FP_SHADOW_OUT").filter(|s| !s.is_empty()))
        .as_deref()
}

/// `RSX_SHADOW_FILTER=console` (or any `RSX_FP_SHADOW_DEBUG`): the hardware's single bilinear
/// PCF instead of the smoother 3x3.
fn smooth_shadows() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| {
        env("RSX_SHADOW_FILTER").as_deref() != Some("console") && shadow_debug().is_none()
    })
}

macro_rules! w {
    ($s:expr, $($t:tt)*) => {
        let _ = write!($s, $($t)*);
    };
}

/// One decoded source operand.
struct Src {
    kind: u32,
    index: u32,
    half: bool,
    negate: bool,
    abs: bool,
    /// Input precision: 1 half, 2 fixed12, 3 fixed9, 4 saturate, else none.
    prec: u32,
    swz: [u8; 4],
}

const XYZW: [u8; 4] = *b"xyzw";

impl Src {
    fn new(w: u32, abs: bool) -> Self {
        Self {
            kind: w & 3,
            index: (w >> 2) & 63,
            half: w & SRC_HALF != 0,
            negate: w & SRC_NEGATE != 0,
            abs,
            prec: 0,
            swz: [0, 1, 2, 3].map(|i| XYZW[((w >> (9 + 2 * i)) & 3) as usize]),
        }
    }
}

const fn prec_clamp(p: u32) -> Option<&'static str> {
    match p {
        1 => Some("-65504.0, 65504.0"),
        2 => Some("-2.0, 2.0"),
        3 => Some("-1.0, 1.0"),
        4 => Some("0.0, 1.0"),
        _ => None,
    }
}

/// The interpolated input `input_src` names.
const fn input_expr(i: u32, buffered: bool) -> &'static str {
    match i {
        // WPOS in guest pixels: a buffered program scales SV_POSITION by fp_alpha.yw (the
        // backend's pixels over the guest's), so its text is the same at every resolution.
        0x0 if buffered => "(input.position * float4(fp_alpha.yw, 1.0, 1.0))",
        0x0 => "input.position",
        // The RSX clamps colour inputs before swizzle, abs and negate.
        0x1 => "saturate(input.col0)",
        0x2 => "saturate(input.col1)",
        0x3 => "input.fog",
        0x4 => "input.tc0",
        0x5 => "input.tc1",
        0x6 => "input.tc2",
        0x7 => "input.tc3",
        0x8 => "input.tc4",
        0x9 => "input.tc5",
        0xA => "input.tc6",
        0xB => "input.tc7",
        0xC => "input.tc8",
        0xD => "input.tc9",
        // FACING: +1 on a front face, -1 on a back face.
        0xE => "(input._rsx_front ? float4(1,1,1,1) : float4(-1,-1,-1,-1))",
        _ => "float4(0,0,0,0)",
    }
}

/// What one instruction's sources read besides registers.
struct SrcCtx<'a> {
    input: u32,
    persp: bool,
    k: Option<&'a [f32; 4]>,
    buffered: bool,
    slot: u32,
}

/// The HLSL of one source, swizzled, with abs, precision clamp and negate.
fn emit_src(out: &mut String, s: &Src, c: &SrcCtx<'_>) {
    out.clear();
    let mut base = String::new();
    match s.kind {
        TYPE_TEMP => {
            w!(base, "{}[{}]", if s.half { 'h' } else { 'r' }, s.index);
        }
        TYPE_INPUT if c.persp && (0x4..=0xD).contains(&c.input) => {
            w!(
                base,
                "({} * _rsx_inv_w(input.position))",
                input_expr(c.input, c.buffered)
            );
        }
        TYPE_INPUT => base.push_str(input_expr(c.input, c.buffered)),
        _ => match c.k {
            Some(_) if c.buffered => {
                w!(base, "fp_constants[{}]", c.slot);
            }
            Some(k) => base = literal(*k),
            None => base.push_str("float4(0,0,0,0)"),
        },
    }
    let swz = std::str::from_utf8(&s.swz).unwrap_or("xyzw");
    let (pre, post) = if s.abs { ("abs(", ")") } else { ("", "") };
    match (prec_clamp(s.prec), s.negate) {
        (Some(r), true) => {
            w!(out, "-(clamp({pre}({base}).{swz}{post}, {r}))");
        }
        (Some(r), false) => {
            w!(out, "clamp({pre}({base}).{swz}{post}, {r})");
        }
        (None, true) => {
            w!(out, "-({pre}({base}).{swz}{post})");
        }
        (None, false) => {
            w!(out, "{pre}({base}).{swz}{post}");
        }
    }
}

/// The write mask letters of OPDEST bits 9..12, all four when none is set.
fn dest_mask(w0: u32) -> String {
    let m: String = (0..4)
        .filter(|i| w0 & (1 << (9 + i)) != 0)
        .map(|i| XYZW[i as usize] as char)
        .collect();
    if m.is_empty() { "xyzw".into() } else { m }
}

/// The HLSL naming texture unit `u`.
fn tex_name(t: &TexState, sep_mask: u32, u: u32) -> String {
    if t.cube_array {
        if (sep_mask >> u) & 1 != 0 {
            format!("rsx_texcube[{u}]")
        } else {
            format!("rsx_tex[{u}]")
        }
    } else if sep_mask != 0 {
        format!("rsx_tex{u}")
    } else {
        format!("rsx_tex[{u}]")
    }
}

/// Logged once each: a TXD, a cube map or TXB/TXL on a depth-compare unit.
static SAID: [AtomicU32; 3] = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
static N_LAYOUT_ERRORS: AtomicU32 = AtomicU32::new(0);
static N_FETCH_ERRORS: AtomicU32 = AtomicU32::new(0);
static N_GAMMA_BEM: AtomicU32 = AtomicU32::new(0);
static N_EXPAND_BEM: AtomicU32 = AtomicU32::new(0);
static N_PROBE: AtomicU32 = AtomicU32::new(0);

/// `rsx_fp_decompile_internal`: `code` (at most the bytes the caller bounds) as an HLSL pixel
/// shader.
///
/// # Errors
///
/// [`Refused`] for a depth comparison this cannot do, a buffered program whose constants do
/// not collect, a gamma fetch through TEXBEM/TXPBEM, or text that does not fit `o.cap`.
pub fn decompile(code: &[u8], o: &Options<'_>) -> Result<Shader, Refused> {
    // Open IFE/LOOP/REP blocks: where each one's else starts (0: none) and where it ends.
    struct Block {
        else_at: u32,
        end: u32,
        is_loop: bool,
    }
    const MAX_BLOCKS: usize = 32;
    let t = &o.tex;
    let sep_mask = o.cube_mask | o.vol_mask;
    let gamma_units = o.gamma.map_or(0, |g| gamma_units(code, g));
    let expand_units = o.expand.map_or(0, |e| expand_units(code, e));
    let bx2_units = bx2_units(code);
    let sampled = texture_units(code);
    let shadow_on = |u: u32| o.shadow.is_some_and(|s| s[u as usize].enabled != 0);
    if let Some(sh) = o.shadow {
        for u in 0..16 {
            let d = sh[u as usize];
            if sampled & (1 << u) != 0
                && d.enabled != 0
                && (d.enabled != 1
                    || d.func > 7
                    || d.linear > 1
                    || d.unnormalized > 1
                    || sep_mask & (1 << u) != 0)
            {
                if first(&N_LAYOUT_ERRORS, 32) {
                    eprintln!("[RSX fp] unsupported depth comparison layout on texture unit {u}");
                }
                return Err(Refused::default());
            }
        }
    }
    let dynamic = t.dynamic && o.buffered;
    let buffered_count = if o.buffered {
        constants(code).ok_or_else(Refused::default)?.len() as u32
    } else {
        0
    };
    let refuse = || Refused {
        constants: Some(buffered_count),
    };

    let mut b = String::with_capacity(4096);
    b.push_str(
        "    float4 r[48]; float4 h[48];\n    [unroll] for (int _i = 0; _i < 48; _i++) { r[_i] = (float4)0; h[_i] = (float4)0; }\n    float4 cc0 = (float4)0; float4 cc1 = (float4)0;\n",
    );
    let probe = probe().filter(|p| structural_hash(code, 0xcbf2_9ce4_8422_2325) == p.hash);
    let (mut probe_count, mut probe_done) = (0u32, false);
    if probe.is_some() {
        b.push_str("    float4 _rsx_dbg = (float4)0;\n");
    }

    let mut uses_pack = false;
    let mut wrote = [[false; 4]; 2];
    let (mut count, mut off, mut slot) = (0i32, 0usize, 0u32);
    let mut blocks: Vec<Block> = Vec::new();
    let (mut n_loop, mut loops_open) = (0u32, 0u32);
    let (mut a, mut bb, mut c) = (String::new(), String::new(), String::new());
    let mut rhs = String::new();

    while off + 16 <= code.len() {
        // Close the blocks ending here, innermost first, then open an else.
        while blocks.last().is_some_and(|k| k.end as usize == off) {
            b.push_str("    }\n");
            loops_open -= u32::from(blocks.pop().is_some_and(|k| k.is_loop));
        }
        if let Some(k) = blocks.last_mut().filter(|k| k.else_at as usize == off) {
            b.push_str("    } else {\n");
            k.else_at = 0;
        }
        let [w0, w1, w2, w3] = words(code, off);
        off += 16;
        count += 1;

        let opc = opcode(w0);
        let input = (w0 >> 13) & 15;
        let tu = unit(w0);
        let is_branch = w2 & BRANCH != 0;
        if !is_branch
            && shadow_on(tu)
            && matches!(opc, op::TXB | op::TXL | op::TXD | op::TEXBEM | op::TXPBEM)
        {
            if first(&N_FETCH_ERRORS, 32) {
                eprintln!("[RSX fp] unsupported depth comparison fetch on texture unit {tu}");
            }
            return Err(refuse());
        }
        if !is_branch && (is_fetch(opc)) {
            let shadow = (t.shadow_mask >> tu) & 1 != 0;
            let cube = (o.cube_mask >> tu) & 1 != 0;
            let kind = if opc == op::TXD {
                Some(0)
            } else if shadow && cube {
                Some(1)
            } else if shadow && matches!(opc, op::TXB | op::TXL) {
                Some(2)
            } else {
                None
            };
            if let Some(k) = kind
                && SAID[k].swap(1, Relaxed) == 0
            {
                eprintln!(
                    "[rsx fp] {} on texture unit {tu}{}: {}",
                    opcode_name(opc),
                    if shadow { " (depth compare)" } else { "" },
                    if cube { "cube map" } else { "2D" }
                );
            }
        }

        // The execution condition: all three set is unconditional, none never, else a
        // per-component select gated by a sign test of the condition register.
        let (lt, eq, gr) = (w1 & EXEC_LT != 0, w1 & EXEC_EQ != 0, w1 & EXEC_GR != 0);
        let uncond = lt && eq && gr;
        let never = !lt && !eq && !gr;
        let set_cond = w0 & COND_WRITE != 0;
        let cc_read = u32::from(w1 & COND_REG != 0);
        let cc_write = u32::from(w1 & COND_MOD_REG != 0);
        let cswz: String = (0..4)
            .map(|i| XYZW[((w1 >> (21 + 2 * i)) & 3) as usize] as char)
            .collect();
        let cmp = match (lt, eq, gr) {
            (_, true, true) => ">=",
            (true, true, _) => "<=",
            (true, _, true) => "!=",
            (_, _, true) => ">",
            (true, _, _) => "<",
            _ => "==",
        };

        let mut s0 = Src::new(w1, w1 & SRC0_ABS != 0);
        let mut s1 = Src::new(w2, w2 & SRC1_ABS != 0);
        let mut s2 = Src::new(w3, false);
        if !is_branch {
            s0.prec = (w2 >> 19) & 7;
            s1.prec = (w2 >> 22) & 7;
            s2.prec = (w2 >> 25) & 7;
        }
        let k =
            (s0.kind == TYPE_CONST || s1.kind == TYPE_CONST || s2.kind == TYPE_CONST).then(|| {
                if off + 16 <= code.len() {
                    off += 16;
                    words(code, off - 16).map(|x| f32::from_bits(sanitize(x)))
                } else {
                    [0f32; 4]
                }
            });
        let ctx = SrcCtx {
            input,
            persp: !is_branch && w3 >> 31 != 0,
            k: k.as_ref(),
            buffered: o.buffered,
            slot,
        };
        emit_src(&mut a, &s0, &ctx);
        emit_src(&mut bb, &s1, &ctx);
        emit_src(&mut c, &s2, &ctx);
        if k.is_some() {
            slot += 1;
        }

        // Flow control: IFE carries the else and end addresses in SRC1/SRC2 as word offsets;
        // LOOP/REP the end, init and increment counters in SRC1 and the end in SRC2. The
        // condition tests the first component of the condition swizzle.
        if is_branch {
            let cond = if uncond {
                "true".to_owned()
            } else if never {
                "false".to_owned()
            } else {
                format!("cc{cc_read}.{} {cmp} 0.0", &cswz[..1])
            };
            let end_at = (w3 & 0x7FFF_FFFF) << 2;
            match opc {
                0x02..=0x04 => {
                    if blocks.len() == MAX_BLOCKS || end_at as usize <= off {
                        b.push_str("    /* TODO: malformed flow-control op skipped */\n");
                    } else if opc == 0x02 {
                        let else_at = (w2 & 0x7FFF_FFFF) << 2;
                        blocks.push(Block {
                            else_at: if else_at == end_at { 0 } else { else_at },
                            end: end_at,
                            is_loop: false,
                        });
                        w!(b, "    if ({cond}) {{\n");
                    } else {
                        let (end_n, init, inc) =
                            ((w2 >> 2) & 0xFF, (w2 >> 10) & 0xFF, (w2 >> 19) & 0xFF);
                        blocks.push(Block {
                            else_at: 0,
                            end: end_at,
                            is_loop: true,
                        });
                        let l = n_loop;
                        w!(
                            b,
                            "    if ({cond}) [loop] for (int _l{l} = {init}; _l{l} < {end_n}; _l{l} += {}) {{\n",
                            inc.max(1)
                        );
                        n_loop += 1;
                        loops_open += 1;
                    }
                }
                0x00 => {
                    if loops_open > 0 {
                        w!(b, "    if ({cond}) break;\n");
                    }
                }
                _ => b.push_str("    /* TODO: CAL/RET flow-control op skipped */\n"),
            }
            if w0 & END != 0 {
                break;
            }
            continue;
        }

        let gamma_lanes = o.gamma.map_or(0, |g| g[tu as usize]);
        if gamma_lanes != 0 && w0 & EXP_TEX == 0 && matches!(opc, op::TEXBEM | op::TXPBEM) {
            if first(&N_GAMMA_BEM, 32) {
                eprintln!("[RSX fp] gamma fetch opcode {opc} unsupported on unit {tu}");
            }
            return Err(refuse());
        }

        if let Some(p) = probe
            && !probe_done
            && probe_count == p.n
        {
            let (head, dot) = p
                .reg
                .split_once('.')
                .map_or((p.reg.as_str(), ""), |(h, _)| (h, &p.reg[h.len()..]));
            let idx = atoi(&head[1..]);
            let idx = if (0..48).contains(&idx) { idx } else { 0 };
            w!(
                b,
                "    _rsx_dbg = (float4)(({}[{idx}]){dot});\n",
                &p.reg[..1]
            );
            probe_done = true;
        }

        rhs.clear();
        let mut handled = true;
        let (a, bv, c) = (a.as_str(), bb.as_str(), c.as_str());
        match opc {
            op::NOP | op::FENCT | op::FENCB => handled = false,
            op::MOV => rhs.push_str(a),
            op::MUL => {
                w!(rhs, "({a}) * ({bv})");
            }
            op::ADD => {
                w!(rhs, "({a}) + ({bv})");
            }
            op::MAD => {
                w!(rhs, "({a}) * ({bv}) + ({c})");
            }
            op::DP3 => {
                w!(rhs, "dot(({a}).xyz, ({bv}).xyz)");
            }
            op::DP4 => {
                w!(rhs, "dot(({a}), ({bv}))");
            }
            op::MIN => {
                w!(rhs, "min(({a}), ({bv}))");
            }
            op::MAX => {
                w!(rhs, "max(({a}), ({bv}))");
            }
            op::FRC => {
                w!(rhs, "frac({a})");
            }
            op::FLR => {
                w!(rhs, "floor({a})");
            }
            op::DDX => {
                w!(rhs, "ddx({a})");
            }
            op::DDY => {
                w!(rhs, "ddy({a})");
            }
            op::RCP => fp_div::rcp(&mut rhs, a, fp_div::safe()),
            op::PK4UB => {
                uses_pack = true;
                w!(rhs, "asfloat(_rsx_pk4ub({a}))");
            }
            op::UP4UB => {
                uses_pack = true;
                w!(rhs, "_rsx_up4ub(({a}).x)");
            }
            op::PKG => {
                uses_pack = true;
                w!(rhs, "asfloat(_rsx_pk4ub(_rsx_lin2srgb({a})))");
            }
            op::UPG => {
                uses_pack = true;
                w!(rhs, "_rsx_srgb2lin(_rsx_up4ub(({a}).x))");
            }
            op::PK4B => {
                uses_pack = true;
                w!(rhs, "asfloat(_rsx_pk4b({a}))");
            }
            op::UP4B => {
                uses_pack = true;
                w!(rhs, "_rsx_up4b(({a}).x)");
            }
            op::PK2US => {
                uses_pack = true;
                w!(rhs, "asfloat(_rsx_pk2us({a}))");
            }
            op::UP2US => {
                uses_pack = true;
                w!(rhs, "_rsx_up2us(({a}).x)");
            }
            op::PK2H => {
                uses_pack = true;
                w!(rhs, "asfloat(_rsx_pk2h({a}))");
            }
            op::UP2H => {
                uses_pack = true;
                w!(rhs, "_rsx_up2h(({a}).x)");
            }
            // RSQ ignores the input's sign: 1/sqrt(|x|).
            op::RSQ => {
                w!(rhs, "rsqrt(abs(({a}).x))");
            }
            op::EX2 => {
                w!(rhs, "exp2(({a}).x)");
            }
            op::LG2 => {
                w!(rhs, "log2(({a}).x)");
            }
            op::COS => {
                w!(rhs, "cos(({a}).x)");
            }
            op::SIN => {
                w!(rhs, "sin(({a}).x)");
            }
            op::POW => {
                w!(rhs, "pow(({a}).x, ({bv}).x)");
            }
            op::DIV => fp_div::div(&mut rhs, a, bv, fp_div::safe()),
            // DIVSQ: sign-ignoring sqrt of the denominator, and exactly 0 wherever the
            // numerator is 0, by a select rather than a blend (0/0 must not leak a NaN).
            op::DIVSQ => {
                w!(
                    rhs,
                    "(abs({a}) > 0.0 ? ({a}) / sqrt(abs(({bv}).x)) : (float4)0.0)"
                );
            }
            op::DP2 => {
                w!(rhs, "dot(({a}).xy, ({bv}).xy)");
            }
            op::NRM => {
                w!(rhs, "float4(normalize(({a}).xyz), 1.0)");
            }
            op::LRP => {
                w!(rhs, "lerp(({c}), ({bv}), ({a}))");
            }
            // Lighting coefficients: (1, y, y > 0 ? 2^w : 0, 1).
            op::LIF => {
                w!(
                    rhs,
                    "float4(1.0, ({a}).y, ({a}).y > 0.0 ? exp2(({a}).w) : 0.0, 1.0)"
                );
            }
            op::SLT => {
                w!(rhs, "(float4)(({a}) <  ({bv}))");
            }
            op::SGE => {
                w!(rhs, "(float4)(({a}) >= ({bv}))");
            }
            op::SLE => {
                w!(rhs, "(float4)(({a}) <= ({bv}))");
            }
            op::SGT => {
                w!(rhs, "(float4)(({a}) >  ({bv}))");
            }
            op::SNE => {
                w!(rhs, "(float4)(({a}) != ({bv}))");
            }
            op::SEQ => {
                w!(rhs, "(float4)(({a}) == ({bv}))");
            }
            op::TEX | op::TXP | op::TXB | op::TXL | op::TXD => {
                let bx2 = w0 & EXP_TEX != 0;
                fetch(&mut rhs, opc, tu, a, bv, c, o, dynamic, bx2);
            }
            op::RFL => {
                w!(rhs, "reflect(({a}), ({bv}))");
            }
            op::DP2A => {
                w!(rhs, "dot(({a}).xy, ({bv}).xy) + ({c}).x");
            }
            op::DST => {
                w!(rhs, "float4(1.0, ({a}).y * ({bv}).y, ({a}).z, ({bv}).w)");
            }
            op::STR => rhs.push_str("1.0"),
            op::SFL => rhs.push_str("0.0"),
            op::LIT => {
                w!(
                    rhs,
                    "float4(1.0, max(({a}).x, 0.0), ({a}).x > 0.0 ? exp2(({a}).w * log2(max(({a}).y, 1e-10))) : 0.0, 1.0)"
                );
            }
            op::KIL => {
                // Predicated like any other instruction.
                if uncond {
                    b.push_str("    discard;\n");
                } else if !never {
                    w!(
                        b,
                        "    if (any(cc{cc_read}.{cswz} {cmp} (float4)0)) discard;\n"
                    );
                }
                handled = false;
            }
            _ => {
                w!(
                    b,
                    "    /* TODO: unhandled FP opcode 0x{opc:02X} ({}) words {w0:08X} {w1:08X} {w2:08X} {w3:08X} */\n",
                    opcode_name(opc)
                );
                handled = false;
            }
        }

        if gamma_lanes != 0 && w0 & EXP_TEX == 0 && is_fetch(opc) {
            rhs = format!("_rsx_gamma_input({rhs}, {}u)", gamma_lanes & 15);
        }
        // Sign expansion: a BIASED unit's fetches re-centred on its lanes (after gamma, not on
        // gamma lanes); `_bx2` gives x*2-1 on every lane on any unit. Not for a comparison.
        let bx2 = w0 & EXP_TEX != 0;
        let expand_lanes = o.expand.map_or(0, |e| e[tu as usize]);
        if (bx2 || expand_lanes != 0) && !shadow_on(tu) && is_fetch(opc) {
            let mut mask = if bx2 {
                15
            } else {
                u32::from(expand_lanes) & 0x1F
            };
            if !bx2 {
                mask &= !(u32::from(gamma_lanes) & 15);
            }
            if mask & 15 != 0 {
                rhs = format!("_rsx_expand_input({rhs}, {mask}u, {bx2})");
            }
        } else if (bx2 || expand_lanes != 0)
            && matches!(opc, op::TEXBEM | op::TXPBEM)
            && first(&N_EXPAND_BEM, 32)
        {
            eprintln!(
                "[RSX fp] sign-expand fetch opcode {opc} unsupported on unit {tu} (read unexpanded)"
            );
        }

        let has_dest = w0 & OUT_NONE == 0;
        if probe.is_some() && handled && !probe_done {
            probe_count += 1;
        }
        if handled && (has_dest || set_cond) {
            let dst = (w0 >> 1) & 63;
            let half = w0 & OUT_HALF != 0;
            let reg = if half { 'h' } else { 'r' };
            let m = dest_mask(w0);
            let sat = if w0 & OUT_SAT != 0 {
                " _v = saturate(_v);"
            } else {
                ""
            };
            // The result scale (SRC1 bits 28-30): *2/*4/*8 or /2//4//8, before saturate.
            let scale = [
                "", " * 2.0", " * 4.0", " * 8.0", "", " / 2.0", " / 4.0", " / 8.0",
            ][((w2 >> 28) & 7) as usize];
            // The result goes through a float4 so the mask picks the matching components.
            if has_dest && uncond && !set_cond {
                w!(
                    b,
                    "    {{ float4 _v = (float4)({rhs}){scale};{sat} {reg}[{dst}].{m} = _v.{m}; }}\n"
                );
            } else {
                w!(b, "    {{ float4 _v = (float4)({rhs}){scale};{sat}\n");
                if has_dest {
                    if uncond {
                        w!(b, "      {reg}[{dst}].{m} = _v.{m};\n");
                    } else if never {
                        b.push_str("      /* exec_if=none: write suppressed */\n");
                    } else {
                        // A select, not a lerp: an Inf or NaN in the unselected operand must
                        // not leak, and packed bits must pass unchanged.
                        w!(
                            b,
                            "      float4 _p = (float4)((cc{cc_read}).{cswz} {cmp} (float4)0.0);\n      {reg}[{dst}].{m} = (_p.{m} != 0.0) ? _v.{m} : {reg}[{dst}].{m};\n"
                        );
                    }
                }
                if set_cond {
                    if has_dest {
                        w!(b, "      cc{cc_write}.{m} = {reg}[{dst}].{m};\n");
                    } else {
                        w!(b, "      cc{cc_write}.{m} = _v.{m};\n");
                    }
                }
                b.push_str("    }\n");
            }
            if has_dest
                && let Some(t) = EXPORT_REG[usize::from(half)].iter().position(|&r| r == dst)
            {
                wrote[usize::from(half)][t] = true;
            }
        }
        if w0 & END != 0 {
            break;
        }
    }
    // A block ending at or past END never saw its end.
    for _ in &blocks {
        b.push_str("    }\n");
    }

    // The export file comes from SHADER_CONTROL's 32-bit exports bit, not from whichever
    // register was written; with no control word, the old guess.
    let half_exports = if o.ctrl == CTRL_AUTO {
        !wrote[0][0] && wrote[1][0]
    } else {
        o.ctrl & CTRL_32BIT_EXPORTS == 0
    };
    let file = if half_exports { 'h' } else { 'r' };
    // SHADER_CONTROL depth export: depth from r1.z (h2.z with 16-bit exports).
    let depth_export = o.ctrl != CTRL_AUTO && o.ctrl & 0xE != 0;
    // One past the highest export of the selected file written.
    let targets = (1..4)
        .rev()
        .find(|&i| wrote[usize::from(half_exports)][i])
        .map_or(1, |i| i + 1);

    if let Some(p) = probe {
        if first(&N_PROBE, 8) {
            eprintln!(
                "[RSX fp] RSX_FP_DEBUG {:016x}: {} after instruction {}{}",
                p.hash,
                p.reg,
                p.n,
                if probe_done {
                    ""
                } else {
                    " not reached (program is shorter)"
                }
            );
        }
        if probe_done {
            b.push_str("    { float4 _d = _rsx_dbg; _d.w = 1.0; r[0] = _d; h[0] = _d; }\n");
        }
    }
    if targets == 1 && !depth_export {
        // This text is every program's shader-cache key: change it only with new caches.
        match shadow_out() {
            Some(e) if t.shadow_mask != 0 => {
                w!(b, "    return {e};\n}}\n");
            }
            _ => {
                let v = if shadow_debug().is_some() && t.shadow_mask != 0 {
                    "rsx_dbg"
                } else if half_exports {
                    "h[0]"
                } else {
                    "r[0]"
                };
                if t.srgb_out {
                    w!(b, "    float4 _o = rsx_srgb_enc({v});\n");
                } else {
                    w!(b, "    float4 _o = {v};\n");
                }
                b.push_str("    return (_o == _o) ? _o : (float4)0;\n}\n");
            }
        }
    } else {
        // A NaN guard per target: a poisoned G-buffer plane is as fatal as a colour one.
        b.push_str("    PSOutput _out;\n");
        for (i, reg) in EXPORT_REG[usize::from(half_exports)]
            .iter()
            .enumerate()
            .take(targets)
        {
            if t.srgb_out {
                w!(b, "    float4 _o{i} = rsx_srgb_enc({file}[{reg}]);\n");
            } else {
                w!(b, "    float4 _o{i} = {file}[{reg}];\n");
            }
            w!(b, "    _out.t{i} = (_o{i} == _o{i}) ? _o{i} : (float4)0;\n");
        }
        // Stored one 24-bit step up, as the console's 24-bit buffer would round it.
        if depth_export {
            b.push_str(if half_exports {
                "    _out.d = min((round(saturate(h[2].z) * 16777215.0) + 1.0) / 16777215.0, 1.0);\n"
            } else {
                "    _out.d = min((round(saturate(r[1].z) * 16777215.0) + 1.0) / 16777215.0, 1.0);\n"
            });
        }
        b.push_str("    return _out;\n}\n");
    }

    if b.len() >= o.cap {
        return Err(refuse());
    }
    // The register files as plain variables, only those the body names.
    if let Some(s) = scalar_regs(&b).filter(|s| s.len() < o.cap) {
        b = s;
    }

    let p = preamble(
        &b,
        o,
        &PreambleIn {
            dynamic,
            sampled,
            gamma_units,
            expand_units,
            bx2_units,
            uses_pack,
            buffered_count,
            targets,
            depth_export,
        },
    );
    if p.len() + b.len() + 1 > o.cap {
        return Err(refuse());
    }
    let mut hlsl = p;
    hlsl.push_str(&b);
    Ok(Shader {
        hlsl,
        instrs: count,
        constants: buffered_count,
    })
}

/// The right-hand side of a TEX, TXP, TXB, TXL or TXD.
#[allow(
    clippy::too_many_arguments,
    reason = "the instruction's decoded fields"
)]
fn fetch(
    rhs: &mut String,
    opc: u32,
    u: u32,
    a: &str,
    b: &str,
    c: &str,
    o: &Options<'_>,
    dynamic: bool,
    bx2: bool,
) {
    let t = &o.tex;
    let sep = o.cube_mask | o.vol_mask;
    let is_sep = (sep >> u) & 1 != 0;
    let cube = (o.cube_mask >> u) & 1 != 0;
    let shadow = (t.shadow_mask >> u) & 1 != 0;
    let compare = o.shadow.is_some_and(|s| s[u as usize].enabled != 0);
    let func = t.shadow_func[u as usize];
    let layered = dynamic && (t.layered_mask >> u) & 1 != 0 && !is_sep;
    let tex3d = dynamic && (t.tex3d_mask >> u) & 1 != 0;
    let tn = tex_name(t, sep, u);
    let tex3d_rhs = |rhs: &mut String, coord: &str| {
        w!(rhs, "rsx_tex3d({tn}, rsx_samp[{u}], {coord}, {u}u)");
    };
    match opc {
        op::TEX => {
            if compare {
                w!(rhs, "_rsx_shadow{u}(({a}).xyz)");
                return;
            }
            if shadow && !cube {
                w!(rhs, "rsx_shadow_{u}(({a}).xyz, {func})");
                return;
            }
            if tex3d {
                tex3d_rhs(rhs, &format!("({a}).xyz"));
            } else if layered {
                w!(rhs, "rsx_tex2d_{u}(({a}).xy)");
                return;
            } else {
                w!(
                    rhs,
                    "{tn}.Sample(rsx_samp[{u}], ({a}).{})",
                    if is_sep { "xyz" } else { "xy" }
                );
            }
        }
        op::TXP => {
            if compare {
                w!(rhs, "_rsx_shadow{u}(({a}).xyz / ({a}).w)");
                return;
            }
            if shadow && !cube {
                w!(rhs, "rsx_shadow_{u}(({a}).xyz / ({a}).w, {func})");
                return;
            }
            if cube {
                // The projective divide means nothing for a direction.
                w!(rhs, "{tn}.Sample(rsx_samp[{u}], ({a}).xyz)");
            } else if (o.vol_mask >> u) & 1 != 0 {
                w!(rhs, "{tn}.Sample(rsx_samp[{u}], ({a}).xyz / ({a}).w)");
            } else if tex3d {
                tex3d_rhs(rhs, &format!("({a}).xyz / ({a}).w"));
            } else if layered {
                w!(rhs, "rsx_tex2d_{u}(({a}).xy / ({a}).w)");
                return;
            } else {
                w!(rhs, "{tn}.Sample(rsx_samp[{u}], ({a}).xy / ({a}).w)");
            }
        }
        op::TXB | op::TXL => {
            if tex3d {
                tex3d_rhs(rhs, &format!("({a}).xyz"));
            } else {
                w!(
                    rhs,
                    "{tn}.{}(rsx_samp[{u}], ({a}).{}, ({b}).x)",
                    if opc == op::TXB {
                        "SampleBias"
                    } else {
                        "SampleLevel"
                    },
                    if is_sep { "xyz" } else { "xy" }
                );
            }
        }
        _ => {
            // TXD: coordinate a, gradients b and c.
            if shadow && !is_sep {
                w!(rhs, "rsx_shadow_{u}(({a}).xyz, {func})");
                return;
            }
            if tex3d {
                tex3d_rhs(rhs, &format!("({a}).xyz"));
            } else {
                let sw = if is_sep { "xyz" } else { "xy" };
                w!(
                    rhs,
                    "{tn}.SampleGrad(rsx_samp[{u}], ({a}).{sw}, ({b}).{sw}, ({c}).{sw})"
                );
            }
        }
    }
    // `_bx2` is x*2-1 of the stored value on any unit (applied by the caller): the unit's own
    // remaps would expand it twice. The dynamic mode's remap is not known here.
    if dynamic || !bx2 {
        tex_remap(rhs, u, t, dynamic);
    }
}

/// A fetch's value as the unit returns it: the dynamic mode's `rsx_texmode`, else the gamma
/// mask's decode and then the BIASED remap.
fn tex_remap(rhs: &mut String, u: u32, t: &TexState, dynamic: bool) {
    if dynamic {
        *rhs = format!("rsx_texmode({rhs}, {u}u)");
        return;
    }
    let gm = (t.gamma_mask >> (u * 4)) & 0xF;
    if gm != 0 {
        *rhs = format!(
            "rsx_gamma({rhs}, float4({}, {}, {}, {}))",
            gm & 1,
            (gm >> 1) & 1,
            (gm >> 2) & 1,
            (gm >> 3) & 1
        );
    }
    if (t.biased_mask >> u) & 1 != 0 {
        *rhs = format!("(({rhs}) * 2.0 - 1.0)");
    }
}

/// What the preamble needs to know about the body.
struct PreambleIn {
    dynamic: bool,
    sampled: u32,
    gamma_units: u32,
    expand_units: u32,
    bx2_units: u32,
    uses_pack: bool,
    buffered_count: u32,
    targets: usize,
    depth_export: bool,
}

/// The declarations and helpers in front of `body`, ending with main's signature.
fn preamble(body: &str, o: &Options<'_>, q: &PreambleIn) -> String {
    let t = &o.tex;
    let sep = o.cube_mask | o.vol_mask;
    let mut p = String::with_capacity(4096);
    p.push_str(
        "struct PSInput {\n    float4 position : SV_POSITION; float4 col0 : COLOR0; float4 col1 : COLOR1;\n    float4 fog : FOG;\n    float4 tc0:TEXCOORD0; float4 tc1:TEXCOORD1; float4 tc2:TEXCOORD2; float4 tc3:TEXCOORD3;\n    float4 tc4:TEXCOORD4; float4 tc5:TEXCOORD5; float4 tc6:TEXCOORD6; float4 tc7:TEXCOORD7;\n",
    );
    // TC8/TC9 and the face flag only where read, so other programs keep their text.
    if body.contains("input.tc8") || body.contains("input.tc9") {
        p.push_str("    float4 tc8:TEXCOORD8; float4 tc9:TEXCOORD9;\n");
    }
    if body.contains("input._rsx_front") {
        p.push_str("    bool _rsx_front : SV_IsFrontFace;\n");
    }
    p.push_str("};\n");
    if body.contains("_rsx_inv_w(") {
        p.push_str(fp_div::inv_w_define(fp_div::safe()).to_str().unwrap_or(""));
    }
    if sep == 0 || t.cube_array {
        p.push_str("Texture2D    rsx_tex[16] : register(t0);\n");
        if o.cube_mask != 0 {
            p.push_str("TextureCube  rsx_texcube[16] : register(t48);\n");
        }
    } else {
        for u in 0..16 {
            let kind = if (o.cube_mask >> u) & 1 != 0 {
                "TextureCube"
            } else if (o.vol_mask >> u) & 1 != 0 {
                "Texture3D  "
            } else {
                "Texture2D  "
            };
            w!(p, "{kind} rsx_tex{u} : register(t{u});\n");
        }
    }
    p.push_str("SamplerState rsx_samp[16] : register(s0);\n");
    if t.srgb_out
        || t.gamma_mask != 0
        || q.dynamic
        || q.uses_pack
        || q.gamma_units != 0
        || body.contains("_rsx_gamma_input(")
    {
        p.push_str(fp_srgb::hlsl().trim_end_matches('\0'));
    }
    if t.srgb_out {
        p.push_str(
            "float4 rsx_srgb_enc(float4 c) {\n    float3 v = saturate(c.rgb);\n    float3 e = lerp(_rsx_srgb_enc_hi(float4(v, 0.0)).rgb, v * 12.92, step(v, 0.0031308));\n    return float4(e, c.a);\n}\n",
        );
    }
    if t.gamma_mask != 0 {
        p.push_str(
            "float4 rsx_gamma(float4 c, float4 m) {\n    float4 hi = _rsx_srgb_dec_hi(c);\n    float4 l = lerp(hi, c / 12.92, step(c, 0.04045));\n    return lerp(c, l, m);\n}\n",
        );
    }
    // Depth compare: the RSX puts the stored texel on the left (depth OP ref), the reference
    // clamped to [0,1].
    let debug = shadow_debug();
    let smooth = smooth_shadows();
    if t.shadow_mask != 0 {
        p.push_str(
            "float rsx_zcmp(float r, float d, int f) {\n    return f == 1 ? (float)(d <  r) : f == 2 ? (float)(d == r) : f == 3 ? (float)(d <= r) :\n           f == 4 ? (float)(d >  r) : f == 5 ? (float)(d != r) : f == 6 ? (float)(d >= r) :\n           f == 7 ? 1.0 : 0.0;\n}\nstatic float4 rsx_dbg = (float4)0;\n",
        );
        w!(
            p,
            "static const int rsx_dbg_mode = {};\n",
            debug.unwrap_or(0) as i32
        );
        if smooth {
            p.push_str(
                "float4 rsx_zcmp4(float r, float4 d, int f) {\n    return float4(rsx_zcmp(r, d.x, f), rsx_zcmp(r, d.y, f), rsx_zcmp(r, d.z, f), rsx_zcmp(r, d.w, f));\n}\n",
            );
        }
    }
    // One function per shadow unit naming its texture and sampler directly (a Texture2D
    // passed as an argument becomes invalid SPIR-V without legalisation).
    for su in 0..16 {
        if (t.shadow_mask >> su) & 1 == 0 || (o.cube_mask >> su) & 1 != 0 {
            continue;
        }
        w!(
            p,
            "#define RSX_SH_FN rsx_shadow_{su}\n#define RSX_SH_T {}\n#define RSX_SH_S rsx_samp[{su}]\n",
            tex_name(t, sep, su)
        );
        if smooth {
            // A 3x3 PCF of bilinear taps: four gathers over the 4x4 texels around the
            // lookup, weighted (1-f, 1, 1, f)/3 each way.
            p.push_str(
                "float4 RSX_SH_FN(float3 c, int f) {\n    float2 sz; RSX_SH_T.GetDimensions(sz.x, sz.y);\n    float2 p = c.xy * sz - 0.5; float2 fr = frac(p); float2 b = floor(p);\n    float r = saturate(c.z);\n    float4 q00 = rsx_zcmp4(r, RSX_SH_T.GatherRed(RSX_SH_S, b / sz), f);\n    float4 q10 = rsx_zcmp4(r, RSX_SH_T.GatherRed(RSX_SH_S, (b + float2(2.0, 0.0)) / sz), f);\n    float4 q01 = rsx_zcmp4(r, RSX_SH_T.GatherRed(RSX_SH_S, (b + float2(0.0, 2.0)) / sz), f);\n    float4 q11 = rsx_zcmp4(r, RSX_SH_T.GatherRed(RSX_SH_S, (b + 2.0) / sz), f);\n    float4 wx = float4(1.0 - fr.x, 1.0, 1.0, fr.x), wy = float4(1.0 - fr.y, 1.0, 1.0, fr.y);\n    float4 rows = float4(dot(wx, float4(q00.w, q00.z, q10.w, q10.z)),\n                         dot(wx, float4(q00.x, q00.y, q10.x, q10.y)),\n                         dot(wx, float4(q01.w, q01.z, q11.w, q11.z)),\n                         dot(wx, float4(q01.x, q01.y, q11.x, q11.y)));\n    return (float4)(dot(wy, rows) / 9.0);\n}\n",
            );
        } else {
            p.push_str(
                "float4 RSX_SH_FN(float3 c, int f) {\n    float2 sz; RSX_SH_T.GetDimensions(sz.x, sz.y);\n    float2 p = c.xy * sz - 0.5; float2 fr = frac(p);\n    float4 d = RSX_SH_T.GatherRed(RSX_SH_S, (floor(p) + 1.0) / sz);\n",
            );
            if debug.is_some() {
                p.push_str(
                    "    rsx_dbg = rsx_dbg_mode == 2 ? d : rsx_dbg_mode == 3 ? float4(c.z, c.z / 4.0, c.z / 16.0, c.z / 64.0) :\n              rsx_dbg_mode == 4 ? float4(RSX_SH_T.Sample(RSX_SH_S, c.xy).r, sz.x / 1024.0, sz.y / 1024.0, 1.0) :\n              float4(c.x * 0.015625 + 0.5, c.y * 0.015625 + 0.5, c.z, d.x);\n",
                );
            }
            p.push_str(
                "    float r = saturate(c.z);\n    float a = rsx_zcmp(r, d.w, f), b = rsx_zcmp(r, d.z, f);\n    float e = rsx_zcmp(r, d.x, f), g = rsx_zcmp(r, d.y, f);\n",
            );
            if debug.is_some() {
                p.push_str(
                    "    if (rsx_dbg_mode == 5) rsx_dbg = float4(a, b, e, g);\n    if (rsx_dbg_mode == 6) rsx_dbg = float4(r, d.x, fr.x, fr.y);\n",
                );
            }
            p.push_str("    return (float4)lerp(lerp(a, b, fr.x), lerp(e, g, fr.x), fr.y);\n}\n");
        }
        p.push_str("#undef RSX_SH_FN\n#undef RSX_SH_T\n#undef RSX_SH_S\n");
    }
    if o.buffered {
        w!(
            p,
            "cbuffer PSConstants : register(b1) {{\n    float4 fp_constants[{}];\n    float4 fp_alpha;\n{}}};\n",
            q.buffered_count.max(1),
            if q.dynamic {
                "    float4 fp_texp[16];\n"
            } else {
                ""
            }
        );
    }
    if let Some(sh) = o.shadow {
        for u in 0..16 {
            if q.sampled & (1 << u) != 0 && sh[u as usize].enabled != 0 {
                shadow_helper(&mut p, u, &tex_name(t, sep, u), sh[u as usize]);
            }
        }
    }
    // Also wherever the body calls one: the unit scans and the body can disagree on a
    // program with branches.
    if q.gamma_units != 0 || body.contains("_rsx_gamma_input(") {
        p.push_str(
            "float4 _rsx_gamma_input(float4 v, uint mask) {\n    float4 lo = v / 12.92;\n    float4 hi = _rsx_srgb_dec_hi(v);\n    float4 decoded = float4(v.r > 0.04045 ? hi.r : lo.r,\n                            v.g > 0.04045 ? hi.g : lo.g,\n                            v.b > 0.04045 ? hi.b : lo.b,\n                            v.a > 0.04045 ? hi.a : lo.a);\n    return float4((mask & 1u) ? decoded.r : v.r,\n                  (mask & 2u) ? decoded.g : v.g,\n                  (mask & 4u) ? decoded.b : v.b,\n                  (mask & 8u) ? decoded.a : v.a);\n}\n",
        );
    }
    if q.expand_units != 0 || q.bx2_units != 0 || body.contains("_rsx_expand_input(") {
        p.push_str(
            "float4 _rsx_expand_input(float4 v, uint mask, bool bx2) {\n    float4 e = bx2 ? v * 2.0 - 1.0\n             : (mask & 16u) ? (floor(v * 65535.0 + 0.5) - 32768.0) / 32767.0\n                            : (floor(v * 255.0 + 0.5) - 128.0) / 127.0;\n    return float4((mask & 1u) ? e.r : v.r,\n                  (mask & 2u) ? e.g : v.g,\n                  (mask & 4u) ? e.b : v.b,\n                  (mask & 8u) ? e.a : v.a);\n}\n",
        );
    }
    // NV40 pack/unpack: a packed word travels in a float's bits.
    if q.uses_pack {
        p.push_str(PACK_HELPERS);
    }
    if q.dynamic {
        p.push_str(
            "float _rsx_k(uint i, float ka, float kb) { return i == 0u ? ka : i == 1u ? kb : (i == 3u || i == 5u) ? 1.0 : 0.0; }\nfloat4 rsx_texmode(float4 c, uint u) {\n    float4 tp = fp_texp[u];\n    if (tp.z == 0.0 && tp.w == 0.0) return c;\n    float4 c0 = c;\n",
        );
        if t.msdf_mask != 0 {
            // An MSDF unit: the median of its channels is the distance to the edge, one
            // screen pixel wide at any size.
            p.push_str(
                "    if (tp.w == 16777216.0) {\n        float d = max(min(c.r, c.g), min(max(c.r, c.g), c.b)) - 0.5;\n        float a = saturate(d / max(fwidth(d), 1e-5) + 0.5);\n        return float4(1.0, 1.0, 1.0, a);\n    }\n",
            );
        }
        p.push_str(TEXMODE_REST);
        for u in 0..16 {
            if (t.layered_mask >> u) & 1 == 0
                || (q.sampled >> u) & 1 == 0
                || (sep >> u) & 1 != 0
                || (t.tex3d_mask >> u) & 1 != 0
            {
                continue;
            }
            layered_helper(&mut p, u, &tex_name(t, sep, u));
        }
        if t.tex3d_mask != 0 {
            p.push_str(TEX3D_HELPER);
        }
    }
    if q.targets == 1 && !q.depth_export {
        p.push_str("float4 main(PSInput input) : SV_TARGET {\n");
    } else {
        p.push_str("struct PSOutput {\n");
        for i in 0..q.targets {
            w!(p, "    float4 t{i} : SV_TARGET{i};\n");
        }
        if q.depth_export {
            p.push_str("    float d : SV_Depth;\n");
        }
        p.push_str("};\nPSOutput main(PSInput input) {\n");
    }
    p
}

/// `_rsx_shadow<u>`: a depth comparison through a [`ShadowDesc`] (the reference is the
/// coordinate's z, compared against the stored depth as `depth FUNC reference`).
fn shadow_helper(p: &mut String, u: u32, tex: &str, d: ShadowDesc) {
    const CMP: [&str; 8] = [
        "0.0",
        "depth < reference",
        "depth == reference",
        "depth <= reference",
        "depth > reference",
        "depth != reference",
        "depth >= reference",
        "1.0",
    ];
    w!(
        p,
        "float _rsx_shadow_cmp{u}(float reference, float depth) {{ return (float)({}); }}\nfloat4 _rsx_shadow{u}(float3 coordinate) {{\n    float reference = saturate(coordinate.z);\n",
        CMP[usize::from(d.func & 7)]
    );
    if d.linear != 0 || d.unnormalized != 0 {
        w!(
            p,
            "    uint width, height; {tex}.GetDimensions(width, height);\n    float2 size = float2(width, height);\n"
        );
    }
    p.push_str(if d.unnormalized != 0 {
        "    float2 uv = coordinate.xy / size;\n"
    } else {
        "    float2 uv = coordinate.xy;\n"
    });
    if d.linear == 0 {
        w!(
            p,
            "    float depth = {tex}.SampleLevel(rsx_samp[{u}], uv, 0.0).r;\n    return (float4)_rsx_shadow_cmp{u}(reference, depth);\n}}\n"
        );
        return;
    }
    p.push_str(
        "    float2 position = uv * size - 0.5;\n    float2 base = floor(position); float2 fraction = position - base;\n",
    );
    for tap in 0..4 {
        w!(
            p,
            "    float d{tap} = {tex}.SampleLevel(rsx_samp[{u}], (base + float2({}, {})) / size, 0.0).r;\n    float c{tap} = _rsx_shadow_cmp{u}(reference, d{tap});\n",
            if tap & 1 != 0 { "1.5" } else { "0.5" },
            if tap & 2 != 0 { "1.5" } else { "0.5" }
        );
    }
    p.push_str(
        "    return (float4)lerp(lerp(c0, c1, fraction.x), lerp(c2, c3, fraction.x), fraction.y);\n}\n",
    );
}

const PACK_HELPERS: &str = "uint   _rsx_pk4ub(float4 v) { uint4 b = (uint4)round(saturate(v) * 255.0); return b.x | (b.y << 8) | (b.z << 16) | (b.w << 24); }\n\
float4 _rsx_up4ub(float v) { uint u = asuint(v); return float4(u & 255u, (u >> 8) & 255u, (u >> 16) & 255u, (u >> 24) & 255u) / 255.0; }\n\
uint   _rsx_pk4b(float4 v) { uint4 b = (uint4)((int4)round(clamp(v, -1.0, 1.0) * 127.0)) & 255u; return b.x | (b.y << 8) | (b.z << 16) | (b.w << 24); }\n\
float4 _rsx_up4b(float v) { uint u = asuint(v); int4 b = int4(u & 255u, (u >> 8) & 255u, (u >> 16) & 255u, (u >> 24) & 255u); b = (b << 24) >> 24; return clamp((float4)b / 127.0, -1.0, 1.0); }\n\
uint   _rsx_pk2us(float4 v) { uint2 b = (uint2)round(saturate(v.xy) * 65535.0); return b.x | (b.y << 16); }\n\
float4 _rsx_up2us(float v) { uint u = asuint(v); return float4(u & 65535u, u >> 16, u & 65535u, u >> 16) / 65535.0; }\n\
uint   _rsx_pk2h(float4 v) { return f32tof16(v.x) | (f32tof16(v.y) << 16); }\n\
float4 _rsx_up2h(float v) { uint u = asuint(v); return float4(f16tof32(u & 65535u), f16tof32(u >> 16), f16tof32(u & 65535u), f16tof32(u >> 16)); }\n\
float4 _rsx_lin2srgb(float4 cl) { cl = saturate(cl); float4 low = cl * 12.92; float4 high = _rsx_srgb_enc_hi(cl); return saturate((cl < 0.0031308) ? low : high); }\n\
float4 _rsx_srgb2lin(float4 cs) { float4 a = cs / 12.92; float4 b = _rsx_srgb_dec_hi(cs); return (cs > 0.04045) ? b : a; }\n";

/// The rest of `rsx_texmode` after the MSDF case: RGBA8 read as Y16_X16, the gamma channels,
/// BIASED and the signed channels.
const TEXMODE_REST: &str = "    if (tp.z >= 16.0) {\n        uint q = (uint)tp.z;\n        float4 b = round(saturate(c) * 255.0);\n        float ka = (b.a * 256.0 + b.r) / 65535.0, kb = (b.g * 256.0 + b.b) / 65535.0;\n        return float4(_rsx_k((q >> 8) & 7u, ka, kb), _rsx_k((q >> 11) & 7u, ka, kb), _rsx_k((q >> 14) & 7u, ka, kb), _rsx_k((q >> 5) & 7u, ka, kb));\n    }\n    if (tp.z != 0.0) {\n        uint g = (uint)tp.z;\n        float4 m = float4(g & 1u, (g >> 1) & 1u, (g >> 2) & 1u, (g >> 3) & 1u);\n        float4 hi = _rsx_srgb_dec_hi(c);\n        c = lerp(c, lerp(hi, c / 12.92, step(c, 0.04045)), m);\n    }\n    uint w = (uint)tp.w;\n    if ((w & 1u) != 0u) c = c * 2.0 - 1.0;\n    if ((w & 62u) != 0u) {\n        uint s = (w >> 1) & 15u;\n        float4 m = float4(s & 1u, (s >> 1) & 1u, (s >> 2) & 1u, (s >> 3) & 1u);\n        float4 sv;\n        if ((w & 32u) != 0u) sv = (c0 * 255.0 - 128.0) / 127.0;\n        else sv = (float4)(((int4)((uint4)floor(saturate(c0) * 255.0 + 0.5) << 24)) >> 24) / 127.0;\n        c = lerp(c, sv, m);\n    }\n    return c;\n}\n";

/// A 3D unit bound as its slices stacked: the two slices around r, blended.
const TEX3D_HELPER: &str = "float4 rsx_tex3d(Texture2D t, SamplerState s, float3 c, uint u) {\n    float4 tp = fp_texp[u];\n    uint w = (uint)tp.w;\n    float d = max((float)((w >> 6) & 4095u), 1.0);\n    float tw, th; t.GetDimensions(tw, th);\n    float hs = max(th / d, 1.0);\n    float2 uv = c.xy * tp.xy;\n    float zt = (((w >> 18) & 1u) != 0u ? c.z : c.z * d) - 0.5;\n    float l0 = floor(zt); float f = zt - l0; float l1 = l0 + 1.0;\n    uint wr = (w >> 19) & 15u;\n    bool o0 = l0 < 0.0 || l0 > d - 1.0, o1 = l1 < 0.0 || l1 > d - 1.0;\n    if (wr == 1u) { l0 -= d * floor(l0 / d); l1 -= d * floor(l1 / d); o0 = false; o1 = false; }\n    else { l0 = clamp(l0, 0.0, d - 1.0); l1 = clamp(l1, 0.0, d - 1.0); }\n    bool bd = wr == 4u || wr == 5u;\n    float4 bc = (w & 32u) != 0u ? (float4)(128.0 / 255.0) : (float4)0;\n    float v = ((w >> 23) & 1u) != 0u ? frac(uv.y) : saturate(uv.y);\n    v = clamp(v, 0.5 / hs, 1.0 - 0.5 / hs);\n    float4 a = bd && o0 ? bc : t.SampleLevel(s, float2(uv.x, (l0 + v) / d), 0.0);\n    float4 b = bd && o1 ? bc : t.SampleLevel(s, float2(uv.x, (l1 + v) / d), 0.0);\n    return lerp(a, b, f);\n}\n";

/// `rsx_tex2d_<u>`: a layered replacement (a smooth base and four distance-field layers) or a
/// vector decal (blocks of MTSDF layers, marked in the last texel), each edge one screen pixel
/// wide. The definition has a space before its parenthesis so the unnormalised-coordinate pass
/// does not scale it a second time.
fn layered_helper(p: &mut String, u: u32, tn: &str) {
    w!(
        p,
        "float4 rsx_tex2d_{u} (float2 uv) {{\n    SamplerState s = rsx_samp[{u}];\n    uint w, h; {tn}.GetDimensions(w, h);\n    float2 px = 1.0 / float2(w, h);\n    float hb = (float)h - 1.0;\n    float4 c;\n    float4 mt = {tn}.Load(int3(w - 1u, h - 1u, 0));\n    if (abs(mt.a * 255.0 - 213.0) < 0.5) {{\n        uint k = min((uint)round(mt.r * 255.0), 8u);\n        uint bb = mt.g > 0.5 ? 1u : 0u;\n        float range = mt.b * 255.0;\n        float bw = (float)(w / (k + 1u + bb));\n        float2 tsz = float2(bw, hb);\n        float2 gx = ddx(uv * tsz), gy = ddy(uv * tsz);\n        float tpp = 0.5 * (length(gx) + length(gy));\n        float mg = 0.5 * max(tpp, 1.0);\n        float2 t = clamp(frac(uv) * tsz, mg, tsz - mg);\n        float2 sx = gx * px, sy = gy * px;\n        float4 base = bb != 0u ? {tn}.SampleGrad(s, t * px, sx, sy) : (float4)0.0;\n        c = float4(base.rgb * base.a, base.a);\n        float4 r = {tn}.SampleGrad(s, float2((float)bb * bw + t.x, t.y) * px, sx, sy);\n        float mx = saturate(tpp - 1.0), keep = 1.0;\n        [loop] for (uint i = 0u; i < k; i++) {{\n            float4 f = {tn}.SampleGrad(s, float2((float)(bb + 1u + i) * bw + t.x, t.y) * px, sx, sy);\n            float med = max(min(f.r, f.g), min(max(f.r, f.g), f.b));\n            float a = saturate((lerp(med, f.a, mx) - 0.5) * range / max(tpp, 1e-3) + 0.5);\n            float4 col = {tn}.Load(int3(i, h - 1u, 0));\n            c = lerp(c, float4(col.rgb * col.a, col.a), a);\n            keep *= 1.0 - a;\n        }}\n        c.rgb /= max(c.a, 1e-5);\n        c.rgb = saturate(c.rgb * (1.0 + (2.0 * r.rgb - 1.0) * (1.0 - keep)));\n    }} else {{\n    float2 q = float2(clamp(saturate(uv.x) * 0.5, 0.5 * px.x, 0.5 - 0.5 * px.x),\n                      clamp(saturate(uv.y) * hb * px.y, 0.5 * px.y, (hb - 0.5) * px.y));\n    c = {tn}.Sample(s, q);\n    float4 d = {tn}.Sample(s, q + float2(0.5, 0.0)) - 0.5;\n    float4 a = saturate(d / max(fwidth(d), 1e-5) + 0.5);\n    c = lerp(c, {tn}.Load(int3(0, h - 1u, 0)), a.x);\n    c = lerp(c, {tn}.Load(int3(1, h - 1u, 0)), a.y);\n    c = lerp(c, {tn}.Load(int3(2, h - 1u, 0)), a.z);\n    c = lerp(c, {tn}.Load(int3(3, h - 1u, 0)), a.w);\n    }}\n    float g = fp_texp[{u}].z;\n    if (g != 0.0 && g < 16.0) {{\n        uint gb = (uint)g;\n        float4 m = float4(gb & 1u, (gb >> 1) & 1u, (gb >> 2) & 1u, (gb >> 3) & 1u);\n        c = lerp(c, lerp(_rsx_srgb_dec_hi(c), c / 12.92, step(c, 0.04045)), m);\n    }}\n    return c;\n}}\n"
    );
}

/// The registers as plain variables ([`fp_regs::scalarize`]) unless `RSX_FP_SCALAR_REGS=0`.
fn scalar_regs(body: &str) -> Option<String> {
    static OFF: OnceLock<bool> = OnceLock::new();
    let off = *OFF.get_or_init(|| env("RSX_FP_SCALAR_REGS").is_some_and(|v| v.starts_with('0')));
    if off { None } else { fp_regs::scalarize(body) }
}
