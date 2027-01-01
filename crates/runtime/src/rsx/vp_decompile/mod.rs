//! RSX vertex programs (the NV40 vertex ISA) as HLSL vertex shaders. Ported from ps3recomp's
//! `libs/video/rsx_vp_decompiler.c`, MIT, Copyright (c) 2026 Ned Heller / sp00nznet and
//! contributors (notice in `ps3recomp/LICENSE`).
//!
//! An instruction is four little-endian words that co-issue one vector and one scalar op. The
//! field layout follows the public NV40 vertex program layout (NV_vertex_program3 and the
//! envytools rnndb):
//!
//! - D0: CC swizzle [2:9], cond [10:12], cond test [13], CC update [14] and [29], dst_tmp
//!   [15:20], src0/1/2 abs [21:23], address register [24], CC register [25], saturate [26],
//!   vec_result [30].
//! - D1: src0 high [0:7], input [8:11], constant [12:21], vec op [22:26], sca op [27:31].
//! - D2: src2 high [0:5], src1 [6:22], src0 low [23:31].
//! - D3: end [0], indexed constant [1], output [2:6], sca dst_tmp [7:12], vec mask w/z/y/x
//!   [13:16], sca mask w/z/y/x [17:20], src2 low [21:31].
//! - A source (17 bits): register type [0:1] (1 temp, 2 input, 3 constant), temp [2:7],
//!   swizzle w/z/y/x [8:15], negate [16].
//!
//! The vector result goes to output `o[dst]` when vec_result (31 = none) and to temp
//! `r[dst_tmp]` (63 = none); the scalar result, which reads src2, goes to the output when the
//! vector unit does not own it, and to `r[sca_dst_tmp]`. Outputs: o0 position, o1/o2 colours,
//! o5.x fog, o6 TEX9 (and the point size), o7..o14 TEX0..7, o15 TEX8; unwritten ones are
//! (0, 0, 0, 1). A program with branches becomes a block state machine ([`super::vp_flow`]).

#![allow(
    clippy::doc_markdown,
    reason = "ISA mnemonics (DP4, BRB, SV_ClipDistance) read as words"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "program sizes are at most 544 slots and the C ABI counts in u32 and int"
)]
#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "a, b, c are the three sources, d0..d3 the four words, as the ISA names them"
)]
#![allow(
    clippy::verbose_bit_mask,
    clippy::struct_excessive_bools,
    clippy::items_after_statements,
    clippy::too_long_first_doc_paragraph,
    reason = "field tests read as the bit layout; per-instruction flag tables"
)]

mod ffi;
#[cfg(test)]
mod tests;

use std::fmt::Write;
use std::sync::OnceLock;

use super::vp_flow::{self, MAX_INSTR};

/// What a decompile depends on besides the microcode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// Bit N declares 2D vertex-texture unit N; TXL on an undeclared unit is zero.
    pub vtex_mask: u32,
    /// Declare only these inputs (checked against [`analyze_inputs`]; any doubt declares
    /// all 16); None declares all 16 the full way.
    pub inputs: Option<u32>,
    /// The VP slot the program starts at (branch targets are absolute slots).
    pub branch_base: u32,
    /// SET_TRANSFORM_BRANCH_BITS, baked into BRB and CLB.
    pub branch_bits: u32,
}

/// Instruction `i`'s words.
fn words(ucode: &[u8], i: usize) -> [u32; 4] {
    std::array::from_fn(|w| {
        let o = i * 16 + w * 4;
        u32::from_le_bytes([ucode[o], ucode[o + 1], ucode[o + 2], ucode[o + 3]])
    })
}

/// Whole instructions in `ucode`.
const fn slots(ucode: &[u8]) -> usize {
    ucode.len() / 16
}

/// `rsx_vp_vec_name`.
#[must_use]
pub fn vec_name(op: u32) -> &'static str {
    const N: [&str; 26] = [
        "NOP", "MOV", "MUL", "ADD", "MAD", "DP3", "DPH", "DP4", "DST", "MIN", "MAX", "SLT", "SGE",
        "ARL", "FRC", "FLR", "SEQ", "SFL", "SGT", "SLE", "SNE", "STR", "SSG", "?", "?", "TXL",
    ];
    N.get(op as usize).copied().unwrap_or("?")
}

/// `rsx_vp_sca_name`.
#[must_use]
pub fn sca_name(op: u32) -> &'static str {
    const N: [&str; 21] = [
        "NOP", "MOV", "RCP", "RCC", "RSQ", "EXP", "LOG", "LIT", "BRA", "BRI", "CAL", "CLI", "RET",
        "LG2", "EX2", "SIN", "COS", "BRB", "CLB", "PSH", "POP",
    ];
    N.get(op as usize).copied().unwrap_or("?")
}

/// `rsx_vp_program_size_instrs`: instructions up to and including the end bit; 0 when none
/// has it.
#[must_use]
pub fn program_size(ucode: &[u8]) -> u32 {
    (0..slots(ucode))
        .find(|&i| words(ucode, i)[3] & 1 != 0)
        .map_or(0, |i| i as u32 + 1)
}

/// `rsx_vp_uses_branch_bits`: whether the program has a BRB or CLB.
#[must_use]
pub fn uses_branch_bits(ucode: &[u8]) -> bool {
    for i in 0..slots(ucode) {
        let d = words(ucode, i);
        if matches!((d[1] >> 27) & 0x1F, 0x11 | 0x12) {
            return true;
        }
        if d[3] & 1 != 0 {
            break;
        }
    }
    false
}

/// The sources (bit 0..2 = src0..2) a vector op reads; None for an op the analysis does not
/// know.
const fn vec_source_use(op: u32) -> Option<u32> {
    Some(match op {
        0x00 | 0x11 | 0x15 => 0,
        0x01 | 0x0D..=0x0F | 0x16 | 0x19 => 1,
        0x02 | 0x05..=0x0C | 0x10 | 0x12..=0x14 => 3,
        0x03 => 5,
        0x04 => 7,
        _ => return None,
    })
}

/// The sources a scalar op reads (src2); None for flow control and unknown ops.
const fn sca_source_use(op: u32) -> Option<u32> {
    match op {
        0x00 => Some(0),
        0x01..=0x07 | 0x0D..=0x10 => Some(4),
        _ => None,
    }
}

/// The three 17-bit source fields.
const fn sources(d: [u32; 4]) -> [u32; 3] {
    [
        ((d[2] >> 23) & 0x1FF) | ((d[1] & 0xFF) << 9),
        (d[2] >> 6) & 0x1_FFFF,
        ((d[3] >> 21) & 0x7FF) | ((d[2] & 0x3F) << 11),
    ]
}

/// `rsx_vp_analyze_inputs`: the inputs the program reads, and whether that is exact (when it
/// is not, all 16); None when no instruction ends it.
#[must_use]
pub fn analyze_inputs(ucode: &[u8]) -> Option<(u32, bool, u32)> {
    let (mut mask, mut exact) = (0u32, true);
    for i in 0..slots(ucode) {
        let d = words(ucode, i);
        let (vec_op, sca_op) = ((d[1] >> 22) & 0x1F, (d[1] >> 27) & 0x1F);
        let mut used = 0;
        if (d[3] >> 13) & 0xF != 0 && vec_op != 0 {
            used |= vec_source_use(vec_op).unwrap_or_else(|| {
                exact = false;
                0
            });
        }
        if (d[3] >> 17) & 0xF != 0 && sca_op != 0 {
            used |= sca_source_use(sca_op).unwrap_or_else(|| {
                exact = false;
                0
            });
        }
        for (s, src) in sources(d).iter().enumerate() {
            if used & (1 << s) != 0 && src & 3 == 2 {
                mask |= 1 << ((d[1] >> 8) & 0xF);
            }
        }
        if d[3] & 1 != 0 {
            return Some((if exact { mask } else { 0xFFFF }, exact, i as u32 + 1));
        }
    }
    None
}

/// Exact (Dot2) dot products only where they reach the position, by default on Apple;
/// `RSX_VP_EXACT_DOTS=1` makes every one exact, `=0` turns the slice on elsewhere.
fn all_exact_dots() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        let e = std::env::var_os("RSX_VP_EXACT_DOTS");
        let first = e
            .as_ref()
            .and_then(|v| v.as_encoded_bytes().first().copied());
        if cfg!(any(target_vendor = "apple", target_os = "android")) {
            first == Some(b'1')
        } else {
            first != Some(b'0')
        }
    })
}

/// Android: no exact dot and no `precise` by default (a phone GPU; measured on the Thor,
/// Adreno 740: 43.5 against 36.3 fps). `RSX_VP_EXACT_DOTS=0` or `=1` turns them back on.
fn plain_dots() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    cfg!(target_os = "android")
        && *V.get_or_init(|| {
            let e = std::env::var_os("RSX_VP_EXACT_DOTS");
            !matches!(
                e.as_ref()
                    .and_then(|v| v.as_encoded_bytes().first().copied()),
                Some(b'0' | b'1')
            )
        })
}

/// Whether the text keeps `precise` (SPIR-V NoContraction). Not on Apple, where
/// SPIRV-Cross makes every add and multiply an optnone call (`RSX_VP_PRECISE=1` keeps it).
fn keep_precise() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    if cfg!(target_vendor = "apple") {
        *V.get_or_init(|| {
            std::env::var_os("RSX_VP_PRECISE")
                .is_some_and(|v| v.as_encoded_bytes().first() == Some(&b'1'))
        })
    } else {
        !plain_dots()
    }
}

/// `RSX_VP_Z_DEBUG`: every vertex at mid depth (a diagnostic).
fn z_debug() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var_os("RSX_VP_Z_DEBUG").is_some())
}

/// Text with `precise ` dropped where the platform does not keep it.
struct Out {
    s: String,
    precise: bool,
}

impl Out {
    fn new(capacity: usize) -> Self {
        Self {
            s: String::with_capacity(capacity),
            precise: keep_precise(),
        }
    }

    fn emit(&mut self, t: &str) {
        if self.precise || !t.contains("precise ") {
            self.s.push_str(t);
        } else {
            self.s.push_str(&t.replace("precise ", ""));
        }
    }
}

/// `emit` of formatted text, filtered whole (a fragment could split `precise `).
macro_rules! out {
    ($o:expr, $($t:tt)*) => { $o.emit(&format!($($t)*)) };
}

const SWZ: [char; 4] = ['x', 'y', 'z', 'w'];

/// One instruction's fields the operands need.
#[derive(Clone, Copy)]
struct Operands {
    input: u32,
    constant: u32,
    indexed: bool,
    addr: u32,
    addr_swz: u32,
    /// The temp index bits in use ([`temps`] - 1).
    temp_mask: u32,
}

impl Operands {
    /// The expression for one 17-bit source.
    fn src(&self, src: u32, abs: bool) -> String {
        let base = match src & 3 {
            2 => format!("v[{}]", self.input & 15),
            3 if self.indexed => format!(
                "vp_c[({}u + a{}.{}) & 511u]",
                self.constant,
                self.addr & 1,
                SWZ[(self.addr_swz & 3) as usize]
            ),
            3 => format!("vp_c[{}]", self.constant & 511),
            _ => format!("r[{}]", (src >> 2) & self.temp_mask),
        };
        let s = |shift: u32| SWZ[((src >> shift) & 3) as usize];
        let neg = if (src >> 16) & 1 != 0 { "-" } else { "" };
        let abs = if abs { "abs" } else { "" };
        format!("{neg}{abs}({base}).{}{}{}{}", s(14), s(12), s(10), s(8))
    }
}

/// The components of a 4-bit write mask (x at bit 3), "xyzw" order.
fn mask(bits: u32) -> String {
    (0..4)
        .filter(|i| bits & (8 >> i) != 0)
        .map(|i| SWZ[i])
        .collect()
}

/// The temps to declare: 32, or 64 (the whole 6-bit field) for a program that names one past
/// r31, as the RSX has 48. Only what an instruction uses counts: idle fields hold anything.
fn temps(ucode: &[u8]) -> u32 {
    for i in 0..slots(ucode) {
        let d = words(ucode, i);
        let (vop, sop) = ((d[1] >> 22) & 0x1F, (d[1] >> 27) & 0x1F);
        let (von, son) = (
            (d[3] >> 13) & 0xF != 0 && vop != 0,
            (d[3] >> 17) & 0xF != 0 && sop != 0,
        );
        let mut used = 0;
        if von {
            used |= vec_source_use(vop).unwrap_or(0);
        }
        if son {
            used |= sca_source_use(sop).unwrap_or(0);
        }
        let reads = sources(d)
            .iter()
            .enumerate()
            .any(|(s, src)| used & (1 << s) != 0 && src & 3 <= 1 && (src >> 2) & 63 > 31);
        let past = |t: u32| (32..63).contains(&t);
        if reads || (von && past((d[0] >> 15) & 63)) || (son && past((d[3] >> 7) & 63)) {
            return 64;
        }
        if d[3] & 1 != 0 {
            break;
        }
    }
    32
}

/// The condition test of one instruction: a write lands only in the components whose CC
/// component (through the CC swizzle) compares true against zero.
struct Cond {
    test: bool,
    relation: u32,
    sel: u32,
    swz: [char; 4],
}

const CMP: [&str; 8] = ["", "<", "==", "<=", ">", "!=", ">=", ""];

impl Cond {
    /// Whether a write under mask `m` tests a CC component in `changed`.
    fn reads(&self, m: &str, changed: &str) -> bool {
        self.test
            && self.relation != 0
            && m.chars()
                .any(|c| changed.contains(self.swz[SWZ.iter().position(|&s| s == c).unwrap_or(3)]))
    }

    /// `cc[sel].m = _v.m`, every component tested against the CC as it was before the write.
    fn store_cc(&self, b: &mut Out, m: &str) {
        let dst = format!("cc[{}]", self.sel);
        // A component tested after it was written: test a copy.
        if (1..m.len()).any(|i| self.reads(&m[i..=i], &m[..i])) {
            out!(b, "        float4 _c = {dst};\n");
            self.store(b, &dst, m, "_c");
        } else {
            self.store(b, &dst, m, &dst);
        }
    }

    /// `dst.m = _v.m`, per component when the test is on (never when its condition is 0).
    /// `cc`: the condition codes to test, `cc[sel]` or a copy of them.
    fn store(&self, b: &mut Out, dst: &str, m: &str, cc: &str) {
        if m.is_empty() {
            return;
        }
        if !self.test {
            out!(b, "        {dst}.{m} = _v.{m};\n");
            return;
        }
        if self.relation == 0 {
            return;
        }
        for c in m.chars() {
            let ci = SWZ.iter().position(|&s| s == c).unwrap_or(3);
            out!(
                b,
                "        if ({cc}.{} {} 0.0) {dst}.{c} = _v.{c};\n",
                self.swz[ci],
                CMP[self.relation as usize]
            );
        }
    }
}

/// Which instructions' dot products must be exact: those that reach the position (a backward
/// slice from the writes to o[0] over the temps), unless the program branches or uses
/// condition codes, when all are. Instructions past the table are exact.
fn exact_dots(ucode: &[u8], has_flow: bool) -> Vec<bool> {
    let plain = plain_dots();
    let n_slots = slots(ucode);
    let mut exact = vec![!plain; n_slots.max(1)];
    // The slice below follows the first 32 temps.
    if plain || has_flow || all_exact_dots() || temps(ucode) > 32 {
        return exact;
    }
    struct Ins {
        reads: [u32; 2],
        vt: u32,
        st: u32,
        vpos: bool,
        spos: bool,
        vfull: bool,
        sfull: bool,
    }
    let tmp_bit = |sr: u32| {
        if sr & 3 <= 1 {
            1u32 << ((sr >> 2) & 31)
        } else {
            0
        }
    };
    let mut ins = Vec::new();
    for i in 0..n_slots.min(MAX_INSTR) {
        let d = words(ucode, i);
        if (d[0] >> 13) & 3 != 0 {
            return exact; // CC test or update
        }
        let (vop, sop) = ((d[1] >> 22) & 0x1F, (d[1] >> 27) & 0x1F);
        let (vm, sm) = ((d[3] >> 13) & 0xF, (d[3] >> 17) & 0xF);
        let [s0, s1, s2] = sources(d);
        let (dout, dtmp, stmp) = ((d[3] >> 2) & 0x1F, (d[0] >> 15) & 0x3F, (d[3] >> 7) & 0x3F);
        let vres = (d[0] >> 30) & 1 != 0;
        let (von, son) = (vm != 0 && vop != 0, sm != 0 && sop != 0);
        let pos = dout != 0x1F && dout & 15 == 0;
        ins.push(Ins {
            reads: [
                if von {
                    tmp_bit(s0) | tmp_bit(s1) | tmp_bit(s2)
                } else {
                    0
                },
                if son { tmp_bit(s2) } else { 0 },
            ],
            vt: if von && dtmp != 0x3F { dtmp & 31 } else { 32 },
            st: if son && stmp != 0x3F { stmp & 31 } else { 32 },
            vpos: von && vres && pos,
            spos: son && !vres && pos,
            vfull: vm == 0xF,
            sfull: sm == 0xF,
        });
        if d[3] & 1 != 0 {
            break;
        }
    }
    if !ins.iter().any(|i| i.vpos || i.spos) {
        return exact;
    }
    let live = |need: u32, t: u32| t < 32 && (need >> t) & 1 != 0;
    let mut need = 0u32;
    for (i, x) in ins.iter().enumerate().rev() {
        let vneed = x.vpos || live(need, x.vt);
        let sneed = x.spos || live(need, x.st);
        exact[i] = vneed;
        if x.vt < 32 && x.vfull {
            need &= !(1 << x.vt);
        }
        if x.st < 32 && x.sfull && x.st != x.vt {
            need &= !(1 << x.st);
        }
        if vneed {
            need |= x.reads[0];
        }
        if sneed {
            need |= x.reads[1];
        }
    }
    exact
}

/// The body: every instruction's statements, as a block state machine when it branches.
/// Returns the text and the instructions decompiled.
#[allow(clippy::too_many_lines)] // one arm per opcode, as the ISA lists them
fn body(ucode: &[u8], o: &Options, flow: &vp_flow::Flow) -> (String, i32) {
    let mut b = Out::new(ucode.len() * 24);
    let exact = exact_dots(ucode, flow.has_flow);
    let temp_mask = temps(ucode) - 1;
    let prog_len = flow.len as i64;
    let mut block_open = false;
    let mut instrs = 0usize;
    while instrs < slots(ucode) {
        let d = words(ucode, instrs);
        let [d0, d1, d2, d3] = d;
        if flow.has_flow && instrs < MAX_INSTR && flow.leader[instrs] {
            if block_open {
                out!(b, "        _pc = {instrs};\n    }}\n");
            }
            out!(b, "    if (_pc == {instrs}) {{\n");
            block_open = true;
        }
        let at = instrs;
        instrs += 1;

        let (vec_op, sca_op) = ((d1 >> 22) & 0x1F, (d1 >> 27) & 0x1F);
        let ops = Operands {
            input: (d1 >> 8) & 0xF,
            constant: (d1 >> 12) & 0x3FF,
            indexed: (d3 >> 1) & 1 != 0,
            addr: (d0 >> 24) & 1,
            addr_swz: d0 & 3,
            temp_mask,
        };
        let [s0, s1, s2] = sources(d);
        let a = ops.src(s0, (d0 >> 21) & 1 != 0);
        let bb = ops.src(s1, (d0 >> 22) & 1 != 0);
        let mut c = ops.src(s2, (d0 >> 23) & 1 != 0);
        let (dst_tmp, dst_out, sca_tmp) = ((d0 >> 15) & 0x3F, (d3 >> 2) & 0x1F, (d3 >> 7) & 0x3F);
        let vec_result = (d0 >> 30) & 1 != 0;
        let saturate = if (d0 >> 26) & 1 != 0 {
            " _v = saturate(_v);"
        } else {
            ""
        };
        let (cond_test, cond) = ((d0 >> 13) & 1 != 0, (d0 >> 10) & 7);
        let cc_swz = |k: u32| SWZ[((d0 >> k) & 3) as usize];
        let cc = Cond {
            test: cond_test && cond != 7,
            relation: cond,
            sel: (d0 >> 25) & 1,
            swz: [cc_swz(8), cc_swz(6), cc_swz(4), cc_swz(2)],
        };
        let cc_update = (d0 >> 14) & 1 != 0 && (d0 >> 29) & 1 != 0;
        let (vm, sm) = (mask((d3 >> 13) & 0xF), mask((d3 >> 17) & 0xF));
        let cc_now = format!("cc[{}]", cc.sel);

        // Both units read before either writes. The vector unit's writes come first in the text,
        // so a scalar op that reads one of them reads a copy taken here.
        let vec_on = !vm.is_empty() && vec_op != 0;
        let mut sca_cc = cc_now.clone();
        if vec_on && !sm.is_empty() && sca_source_use(sca_op).is_some_and(|u| u != 0) {
            let lanes = match sca_op {
                0x01 => sm.as_str(),
                0x07 => "xyw",
                _ => "x",
            };
            let read = |l: char| {
                let at = SWZ.iter().position(|&s| s == l).unwrap_or(3);
                SWZ[((s2 >> (14 - 2 * at)) & 3) as usize]
            };
            let stale = match s2 & 3 {
                0 | 1 => {
                    vec_op != 0x0D
                        && dst_tmp != 0x3F
                        && (s2 >> 2) & temp_mask == dst_tmp & temp_mask
                        && lanes.chars().any(|l| vm.contains(read(l)))
                }
                3 => ops.indexed && vec_op == 0x0D && vm.contains(SWZ[(ops.addr_swz & 3) as usize]),
                _ => false,
            };
            if stale {
                out!(b, "    precise float4 _s{at} = (float4)({c});\n");
                c = format!("_s{at}");
            }
            if cc_update && vec_op != 0x0D && cc.reads(&sm, &vm) {
                out!(b, "    float4 _t{at} = {cc_now};\n");
                sca_cc = format!("_t{at}");
            }
        }

        // ---- vector ALU
        if vec_on {
            let dot = |e: &'static str, f: &'static str| {
                if exact.get(at).copied().unwrap_or(true) {
                    e
                } else {
                    f
                }
            };
            let rhs = match vec_op {
                0x01 => Some(a),
                0x02 => Some(format!("vp_mul(({a}),({bb}))")),
                0x03 => Some(format!("({a})+({c})")),
                0x04 => Some(format!("vp_mul(({a}),({bb}))+({c})")),
                0x05 => Some(format!("{}(({a}),({bb}))", dot("vp_dot3", "vp_dot3f"))),
                0x06 => Some(format!(
                    "{}(float4(({a}).xyz,1.0),({bb}))",
                    dot("vp_dot4", "vp_dot4f")
                )),
                0x07 => Some(format!("{}(({a}),({bb}))", dot("vp_dot4", "vp_dot4f"))),
                0x08 => Some(format!("float4(1,({a}).y*({bb}).y,({a}).z,({bb}).w)")),
                0x09 => Some(format!("min(({a}),({bb}))")),
                0x0A => Some(format!("max(({a}),({bb}))")),
                0x0B => Some(format!("(float4)(({a})<({bb}))")),
                0x0C => Some(format!("(float4)(({a})>=({bb}))")),
                0x0E => Some(format!("frac({a})")),
                0x0F => Some(format!("floor({a})")),
                0x10 => Some(format!("(float4)(({a})==({bb}))")),
                0x11 => Some("(float4)0".to_owned()),
                0x12 => Some(format!("(float4)(({a})>({bb}))")),
                0x13 => Some(format!("(float4)(({a})<=({bb}))")),
                0x14 => Some(format!("(float4)(({a})!=({bb}))")),
                0x15 => Some("float4(1,1,1,1)".to_owned()),
                0x16 => Some(format!("sign({a})")),
                0x19 => {
                    let unit = (d2 >> 8) & 3;
                    Some(if (o.vtex_mask >> unit) & 1 != 0 {
                        format!("rsx_vtex{unit}.SampleLevel(rsx_vsamp{unit}, ({a}).xy, 0.0)")
                    } else {
                        "float4(0,0,0,0)".to_owned()
                    })
                }
                0x0D => {
                    // ARL: address register load, rounding down.
                    if cc.test {
                        out!(b, "    {{ int4 _v = (int4)floor({a});\n");
                        cc.store(&mut b, &format!("a{}", ops.addr), &vm, &cc_now);
                        b.emit("    }\n");
                    } else {
                        out!(
                            b,
                            "    {{ int4 _a = (int4)floor({a}); a{}.{vm} = _a.{vm}; }}\n",
                            ops.addr
                        );
                    }
                    None
                }
                _ => {
                    b.emit("    /* TODO: unhandled VP vec op */\n");
                    None
                }
            };
            if let Some(rhs) = rhs {
                out!(b, "    {{ precise float4 _v = (float4)({rhs});{saturate}\n");
                if vec_result && dst_out != 0x1F {
                    cc.store(&mut b, &format!("o[{}]", dst_out & 15), &vm, &cc_now);
                }
                if dst_tmp != 0x3F {
                    cc.store(&mut b, &format!("r[{}]", dst_tmp & temp_mask), &vm, &cc_now);
                }
                if cc_update {
                    cc.store_cc(&mut b, &vm);
                }
                b.emit("    }\n");
            }
        }

        // ---- flow control: a marker with the decoded target, then the block's exit
        let flow_term = if matches!(sca_op, 0x08..=0x0C | 0x11 | 0x12) {
            let t = (((d0 >> 23) & 1) << 9) | ((d2 & 0x3F) << 3) | ((d3 >> 29) & 7);
            let tgt = if t >= o.branch_base {
                t - o.branch_base
            } else {
                t
            };
            out!(
                b,
                "    /* FLOW {} @{at} -> {tgt} cond={cond} test={} swz={}{}{}{} */\n",
                sca_name(sca_op),
                u32::from(cond_test),
                cc_swz(8),
                cc_swz(6),
                cc_swz(4),
                cc_swz(2)
            );
            // The condition applies whether or not the test bit is set.
            let c = match cond {
                7 => "true".to_owned(),
                0 => "false".to_owned(),
                _ => format!(
                    "(cc[{}].{} {} 0.0)",
                    (d0 >> 25) & 1,
                    cc_swz(8),
                    CMP[cond as usize]
                ),
            };
            // A destination at or past the program's end ends it (-1).
            let next = if (instrs as i64) < prog_len {
                instrs as i64
            } else {
                -1
            };
            let tgt_i = if i64::from(tgt) < prog_len {
                i64::from(tgt)
            } else {
                -1
            };
            match sca_op {
                0x08 | 0x09 => format!("        _pc = {c} ? {tgt_i} : {next};\n"),
                0x0A | 0x0B => format!(
                    "        if ({c}) {{ if (_csp < 8) _cs[_csp++] = {next}; _pc = {tgt_i}; }} else _pc = {next};\n"
                ),
                0x0C => format!(
                    "        if ({c}) {{ if (_csp > 0) {{ _csp--; _pc = _cs[_csp]; }} else _pc = -1; }} else _pc = {next};\n"
                ),
                _ => {
                    // BRB, CLB: bit D3[23:27] of the branch bits against D3[28]; the CC
                    // condition is ignored and the bits are baked in.
                    let bit = (o.branch_bits >> ((d3 >> 23) & 0x1F)) & 1;
                    if bit != (d3 >> 28) & 1 {
                        format!("        _pc = {next};\n")
                    } else if sca_op == 0x11 {
                        format!("        _pc = {tgt_i};\n")
                    } else {
                        format!("        if (_csp < 8) _cs[_csp++] = {next}; _pc = {tgt_i};\n")
                    }
                }
            }
        } else {
            String::new()
        };

        // ---- scalar ALU (reads src2)
        if !sm.is_empty() && sca_op != 0 {
            let rhs = match sca_op {
                0x01 => Some(c),
                0x02 => Some(format!("(1.0/({c}).x)")),
                // RCC clamps the size and keeps the sign.
                0x03 => Some(format!(
                    "((1.0/({c}).x < 0.0) ? clamp(1.0/({c}).x, -1.884467e19, -5.42101e-20) : clamp(1.0/({c}).x, 5.42101e-20, 1.884467e19))"
                )),
                0x04 => Some(format!("rsqrt(max(abs(({c}).x), 1e-10))")),
                0x05 | 0x0E => Some(format!("exp2(({c}).x)")),
                0x06 | 0x0D => Some(format!("log2(max(abs(({c}).x), 1e-10))")),
                0x0F => Some(format!("sin(({c}).x)")),
                0x10 => Some(format!("cos(({c}).x)")),
                0x07 => Some(format!(
                    "float4(1.0, max(({c}).x, 0.0), (({c}).x > 0.0) ? exp2(clamp(({c}).w, -127.996, 127.996) * log2(max(({c}).y, 1e-10))) : 0.0, 1.0)"
                )),
                _ => {
                    b.emit("    /* TODO: VP flow-control op skipped */\n");
                    None
                }
            };
            if let Some(rhs) = rhs {
                out!(b, "    {{ precise float4 _v = (float4)({rhs});{saturate}\n");
                if !vec_result && dst_out != 0x1F {
                    cc.store(&mut b, &format!("o[{}]", dst_out & 15), &sm, &sca_cc);
                }
                if sca_tmp != 0x3F {
                    cc.store(&mut b, &format!("r[{}]", sca_tmp & temp_mask), &sm, &sca_cc);
                }
                // The condition codes take the vector result when there is one.
                if cc_update && !vec_on {
                    cc.store_cc(&mut b, &sm);
                }
                b.emit("    }\n");
            }
        }

        if flow.has_flow && !flow_term.is_empty() {
            b.emit(&flow_term);
            b.emit("    }\n");
            block_open = false;
        }
        if d3 & 1 != 0 {
            break;
        }
    }
    if block_open {
        b.emit("        _pc = -1;\n    }\n");
    }
    (b.s, instrs as i32)
}

/// The VSInput struct and the copy into `v[]`.
fn inputs(inputs: Option<u32>) -> (String, String) {
    let Some(mask) = inputs else {
        return (
            "struct VSInput {\n    float4 a0:ATTR0;  float4 a1:ATTR1;  float4 a2:ATTR2;  float4 a3:ATTR3;\n    float4 a4:ATTR4;  float4 a5:ATTR5;  float4 a6:ATTR6;  float4 a7:ATTR7;\n    float4 a8:ATTR8;  float4 a9:ATTR9;  float4 a10:ATTR10; float4 a11:ATTR11;\n    float4 a12:ATTR12; float4 a13:ATTR13; float4 a14:ATTR14; float4 a15:ATTR15;\n};\n".to_owned(),
            "    float4 v[16];\n    v[0]=input.a0;  v[1]=input.a1;  v[2]=input.a2;  v[3]=input.a3;\n    v[4]=input.a4;  v[5]=input.a5;  v[6]=input.a6;  v[7]=input.a7;\n    v[8]=input.a8;  v[9]=input.a9;  v[10]=input.a10; v[11]=input.a11;\n    v[12]=input.a12; v[13]=input.a13; v[14]=input.a14; v[15]=input.a15;\n".to_owned(),
        );
    };
    let mut decl = "struct VSInput {\n".to_owned();
    let mut copy =
        "    float4 v[16];\n    [unroll] for (int _k=0;_k<16;_k++) v[_k]=float4(0,0,0,1);\n"
            .to_owned();
    if mask & 0xFFFF == 0 {
        decl.push_str("    uint vertex_id:SV_VertexID;\n");
    }
    for attr in (0..16).filter(|a| mask & (1 << a) != 0) {
        let _ = writeln!(decl, "    float4 a{attr}:ATTR{attr};");
        let _ = writeln!(copy, "    v[{attr}]=input.a{attr};");
    }
    decl.push_str("};\n");
    (decl, copy)
}

/// The shared declarations: VSOutput, the constants, and the multiply and dot helpers (the
/// legacy 0*x = 0 rule, and Dot2 sums for the exact dots).
const DECLS: &str = "struct VSOutput {\n    float4 pos:SV_Position; float4 col0:COLOR0; float4 col1:COLOR1;\n    float4 fog:FOG;\n    float4 t0:TEXCOORD0; float4 t1:TEXCOORD1; float4 t2:TEXCOORD2; float4 t3:TEXCOORD3;\n    float4 t4:TEXCOORD4; float4 t5:TEXCOORD5; float4 t6:TEXCOORD6; float4 t7:TEXCOORD7;\n    float4 t8:TEXCOORD8; float4 t9:TEXCOORD9;\n};\ncbuffer VPConst : register(b0) {\n    float4 vp_c[512];\n    float4 vp_posscale;\n    float4 vp_posoffset;\n};\nfloat vp_mul1(float a, float b) { precise float p = a * b; return (a == 0.0 || b == 0.0) ? 0.0 : p; }\nfloat4 vp_mul(float4 a, float4 b) { return float4(vp_mul1(a.x, b.x), vp_mul1(a.y, b.y), vp_mul1(a.z, b.z), vp_mul1(a.w, b.w)); }\n";

/// The exact product error. Apple: one `mad` (Metal's fma is correctly rounded); elsewhere
/// Dekker's product from Veltkamp halves (an FMA need not be fused in Vulkan).
const MUL_ERR: &str = if cfg!(target_vendor = "apple") {
    "float vp_mul_err(float a, float b, float p) {\n    precise float e = mad(a, b, -p);\n    return (a == 0.0 || b == 0.0) ? 0.0 : e; }\n"
} else {
    "float vp_mul_err(float a, float b, float p) {\n    precise float ca = 4097.0 * a; precise float ah = ca - (ca - a); precise float al = a - ah;\n    precise float cb = 4097.0 * b; precise float bh = cb - (cb - b); precise float bl = b - bh;\n    precise float e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;\n    return (a == 0.0 || b == 0.0) ? 0.0 : e; }\n"
};

const DOTS: &str = "void vp_dot_step(inout float p, inout float s, float a, float b) {\n    precise float h = vp_mul1(a, b); precise float r = vp_mul_err(a, b, h);\n    precise float t = p + h; precise float z = t - p;\n    precise float q = (p - (t - z)) + (h - z);\n    p = t; precise float s2 = s + (q + r); s = s2; }\nfloat vp_dot3(float4 a, float4 b) {\n    precise float p = vp_mul1(a.x, b.x); precise float s = vp_mul_err(a.x, b.x, p);\n    vp_dot_step(p, s, a.y, b.y); vp_dot_step(p, s, a.z, b.z);\n    precise float d = p + s;\n    float4 m = vp_mul(a, b); precise float plain = m.x + m.y + m.z;\n    return isfinite(d) ? d : plain; }\nfloat vp_dot4(float4 a, float4 b) {\n    precise float p = vp_mul1(a.x, b.x); precise float s = vp_mul_err(a.x, b.x, p);\n    vp_dot_step(p, s, a.y, b.y); vp_dot_step(p, s, a.z, b.z); vp_dot_step(p, s, a.w, b.w);\n    precise float d = p + s;\n    float4 m = vp_mul(a, b); precise float plain = m.x + m.y + m.z + m.w;\n    return isfinite(d) ? d : plain; }\n";

const PLAIN_DOTS: &str = "float vp_dot3f(float4 a, float4 b) { float4 m = vp_mul(a, b); return m.x + m.y + m.z; }\nfloat vp_dot4f(float4 a, float4 b) { float4 m = vp_mul(a, b); return m.x + m.y + m.z + m.w; }\n";

/// `rsx_vp_decompile*`: the HLSL vertex shader for the program in `ucode` (`VSOutput
/// main(VSInput input)`), and the instructions decompiled.
#[must_use]
pub fn decompile(ucode: &[u8], o: &Options) -> (String, i32) {
    let inputs_mask = o.inputs.map(|want| match analyze_inputs(ucode) {
        Some((got, true, _)) if got & !(want & 0xFFFF) == 0 => got,
        _ => 0xFFFF,
    });
    let flow = vp_flow::scan(ucode, o.branch_base, o.branch_bits);
    let (body, instrs) = body(ucode, o, &flow);
    let (decl, copy) = inputs(inputs_mask);
    let mut s = Out::new(body.len() + 6 * 1024);
    s.emit(&decl);
    s.emit(DECLS);
    s.emit(MUL_ERR);
    s.emit(DOTS);
    if !all_exact_dots() {
        s.emit(PLAIN_DOTS);
    }
    for unit in (0..4).filter(|u| (o.vtex_mask >> u) & 1 != 0) {
        out!(
            s,
            "Texture2D rsx_vtex{unit} : register(t{});\nSamplerState rsx_vsamp{unit} : register(s{unit});\n",
            16 + unit
        );
    }
    s.emit("VSOutput main(VSInput input) {\n");
    s.emit(&copy);
    let temps = temps(ucode);
    out!(
        s,
        "    precise float4 r[{temps}]; precise float4 o[16];\n    [unroll] for (int _i=0;_i<{temps};_i++) r[_i]=(float4)0;\n"
    );
    s.emit("    [unroll] for (int _j=0;_j<16;_j++) o[_j]=float4(0,0,0,1);\n    int4 a0 = (int4)0; int4 a1 = (int4)0;\n    float4 cc[2]; cc[0] = (float4)0; cc[1] = (float4)0;\n");
    if flow.has_flow {
        let rounds = if flow.loops {
            vp_flow::rounds()
        } else {
            vp_flow::OLD_ROUNDS
        };
        out!(
            s,
            "    int _pc = 0; int _cs[8]; int _csp = 0;\n    [loop] for (int _it = 0; _it < {rounds} && _pc >= 0; _it++) {{\n"
        );
    }
    // The body went through the same filter already.
    s.s.push_str(&body);
    if flow.has_flow {
        s.emit("    }\n");
    }
    s.emit("    VSOutput Out;\n    float4 _p = o[0];\n    precise float4 _hpos = float4(_p.xyz * vp_posscale.xyz + _p.w * vp_posoffset.xyz, _p.w);\n    Out.pos = _hpos;\n");
    if z_debug() {
        s.emit("    Out.pos.z = Out.pos.w * 0.5;\n");
    }
    s.emit("    Out.col0 = o[1]; Out.col1 = o[2]; Out.fog = o[5].xxxx;\n    Out.t0=o[7];  Out.t1=o[8];  Out.t2=o[9];  Out.t3=o[10];\n    Out.t4=o[11]; Out.t5=o[12]; Out.t6=o[13]; Out.t7=o[14];\n    Out.t8=o[15]; Out.t9=o[6];\n    return Out;\n}\n");
    (s.s, instrs)
}

/// `rsx_vp_apply_user_clip`: SV_ClipDistance outputs for the user clip planes in `ops` (two
/// bits a plane: 0 off, 1 keeps d <= 0, 2 keeps d >= 0; o5.yzw and o6.yzw hold the
/// distances). None when the text is not the decompiler's.
#[must_use]
pub fn apply_user_clip(hlsl: &str, ops: u32) -> Option<String> {
    user_clip(
        hlsl,
        ops,
        [
            ("clipd0", "SV_ClipDistance0"),
            ("clipd1", "SV_ClipDistance1"),
        ],
    )
}

/// The same distances as ordinary outputs, for a GPU without `shaderClipDistance` (many Mali): the
/// pixel program discards by them ([`crate::rsx::fp_decompile::discard_clipped`]).
#[must_use]
pub fn user_clip_as_varyings(hlsl: &str, ops: u32) -> Option<String> {
    user_clip(
        hlsl,
        ops,
        [("rsx_clip0", "TEXCOORD12"), ("rsx_clip1", "TEXCOORD13")],
    )
}

/// [`apply_user_clip`] with the outputs' names and semantics.
fn user_clip(hlsl: &str, ops: u32, [first, second]: [(&str, &str); 2]) -> Option<String> {
    const DECL_AT: &str = "    float4 t8:TEXCOORD8; float4 t9:TEXCOORD9;\n";
    const RET_AT: &str = "    return Out;\n";
    if ops == 0 {
        return Some(hlsl.to_owned());
    }
    let d = hlsl.find(DECL_AT)?;
    let r = hlsl.rfind(RET_AT)?;
    if r < d {
        return None;
    }
    let d = d + DECL_AT.len();
    let hi = ops >> 8 != 0;
    let more = if hi {
        format!(" float2 {}:{};", second.0, second.1)
    } else {
        String::new()
    };
    let decl = format!("    float4 {}:{};{more}\n", first.0, first.1);
    let lane = |p: u32| {
        let comp = ["o[5].y", "o[5].z", "o[5].w", "o[6].y", "o[6].z", "o[6].w"][p as usize];
        match (ops >> (p * 2)) & 3 {
            2 => comp.to_owned(),
            1 => format!("-({comp})"),
            _ => "0.5".to_owned(),
        }
    };
    let mut body = format!(
        "    Out.{} = float4({}, {}, {}, {});\n",
        first.0,
        lane(0),
        lane(1),
        lane(2),
        lane(3)
    );
    if hi {
        let _ = writeln!(
            body,
            "    Out.{} = float2({}, {});",
            second.0,
            lane(4),
            lane(5)
        );
    }
    Some([&hlsl[..d], &decl, &hlsl[d..r], &body, &hlsl[r..]].concat())
}
