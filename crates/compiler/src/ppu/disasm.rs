//! The PPU (PowerPC 64, Cell) disassembler, ported from ps3recomp's `tools/ppu_disasm.py`.
//!
//! Every instruction decodes to the mnemonic and operand text the Python printed, byte for
//! byte: the lifter and the function finder key on that text, and their output must stay
//! the same. The text lives inline in each [`Insn`] (no allocation per instruction), so a
//! whole game's text segment, three million instructions, is about 170 MB.

#![warn(clippy::pedantic, clippy::nursery)]

use std::fmt::{self, Write as _};
use std::ops::Deref;

/// A short string held inline: a mnemonic or an operand list.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Inline<const N: usize> {
    len: u8,
    buf: [u8; N],
}

impl<const N: usize> Inline<N> {
    pub const EMPTY: Self = Self {
        len: 0,
        buf: [0; N],
    };

    /// `s`, which must fit (the decoder's strings are all short).
    #[must_use]
    pub fn new(s: &str) -> Self {
        let mut out = Self::EMPTY;
        out.push_str(s);
        out
    }

    fn push_str(&mut self, s: &str) {
        let at = usize::from(self.len);
        let end = at + s.len();
        assert!(end <= N, "inline text overflow: {s:?}");
        self.buf[at..end].copy_from_slice(s.as_bytes());
        self.len = u8::try_from(end).unwrap_or(u8::MAX);
    }
}

impl<const N: usize> Deref for Inline<N> {
    type Target = str;
    fn deref(&self) -> &str {
        // Only whole `&str`s are ever copied in, so the bytes are UTF-8.
        std::str::from_utf8(&self.buf[..usize::from(self.len)]).unwrap_or_default()
    }
}

impl<const N: usize> fmt::Write for Inline<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if usize::from(self.len) + s.len() > N {
            return Err(fmt::Error);
        }
        self.push_str(s);
        Ok(())
    }
}

impl<const N: usize> fmt::Debug for Inline<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl<const N: usize> fmt::Display for Inline<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self)
    }
}

impl<const N: usize> PartialEq<str> for Inline<N> {
    fn eq(&self, other: &str) -> bool {
        **self == *other
    }
}

impl<const N: usize> PartialEq<&str> for Inline<N> {
    fn eq(&self, other: &&str) -> bool {
        **self == **other
    }
}

pub type Mnem = Inline<15>;
pub type Ops = Inline<31>;

/// One decoded instruction (`ppu_disasm.Instruction`; its `comment` was always empty).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Insn {
    pub addr: u32,
    pub raw: u32,
    pub mnem: Mnem,
    pub ops: Ops,
}

impl fmt::Display for Insn {
    /// `Instruction.__str__`: `ADDR:  RAW  mnemonic   operands`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:08X}:  {:08X}  {:<10} {}",
            self.addr, self.raw, self.mnem, self.ops
        )
    }
}

/// Bits `start..=end` of `insn`, PowerPC numbering (bit 0 is the MSB).
#[must_use]
pub const fn bits(insn: u32, start: u32, end: u32) -> u32 {
    (insn >> (31 - end)) & ((1u32 << (end - start + 1)) - 1)
}

/// Bit `pos` of `insn`, PowerPC numbering.
#[must_use]
pub const fn bit(insn: u32, pos: u32) -> u32 {
    (insn >> (31 - pos)) & 1
}

/// `value` sign-extended from `width` bits.
#[must_use]
pub const fn sign_extend(value: u32, width: u32) -> i64 {
    let v = value as i64;
    if v & (1 << (width - 1)) != 0 {
        v - (1 << width)
    } else {
        v
    }
}

const SPR_NAMES: [(u32, &str); 21] = [
    (1, "XER"),
    (8, "LR"),
    (9, "CTR"),
    (18, "DSISR"),
    (19, "DAR"),
    (22, "DEC"),
    (25, "SDR1"),
    (256, "VRSAVE"),
    (26, "SRR0"),
    (27, "SRR1"),
    (268, "TBL"),
    (269, "TBU"),
    (272, "SPRG0"),
    (273, "SPRG1"),
    (274, "SPRG2"),
    (275, "SPRG3"),
    (287, "PVR"),
    (1008, "HID0"),
    (1009, "HID1"),
    (1013, "DABR"),
    (u32::MAX, ""),
];

fn spr_name(spr: u32) -> Ops {
    SPR_NAMES
        .iter()
        .find(|(n, _)| *n == spr)
        .map_or_else(|| text(format_args!("spr{spr}")), |(_, s)| Ops::new(s))
}

/// `format!` into inline text.
fn text<const N: usize>(args: fmt::Arguments<'_>) -> Inline<N> {
    let mut out = Inline::EMPTY;
    out.write_fmt(args).expect("decoder text fits inline");
    out
}

/// `(suffix, "crN, ")` of a conditional branch (`_branch_cond_mnemonic`).
const fn branch_cond(bo: u32, bi: u32) -> (&'static str, &'static str, &'static str) {
    const TRUE: [&str; 4] = ["lt", "gt", "eq", "so"];
    const FALSE: [&str; 4] = ["ge", "le", "ne", "ns"];
    const CR: [&str; 8] = [
        "", "cr1, ", "cr2, ", "cr3, ", "cr4, ", "cr5, ", "cr6, ", "cr7, ",
    ];
    let cr = CR[(bi >> 2) as usize];
    let cond = (bi & 3) as usize;
    let decr = bo & 0x04 == 0;
    let cond_flag = bo & 0x10 == 0;
    let name = if bo & 0x08 != 0 {
        TRUE[cond]
    } else {
        FALSE[cond]
    };
    let ctr = if bo & 0x02 == 0 { "dnz" } else { "dz" };
    match (cond_flag, decr) {
        (false, false) => ("", "", ""),
        (true, false) => ("", name, cr),
        (false, true) => (ctr, "", ""),
        (true, true) => (ctr, name, cr),
    }
}

/// `-0x10` / `0x10` as the load/store displacements print.
fn disp(d: i64) -> Ops {
    if d < 0 {
        text(format_args!("-0x{:X}", -d))
    } else {
        text(format_args!("0x{d:X}"))
    }
}

struct Out {
    mnem: Mnem,
    ops: Ops,
}

impl Out {
    fn m(mnem: &str) -> Self {
        Self {
            mnem: Mnem::new(mnem),
            ops: Ops::EMPTY,
        }
    }
    fn mo(mnem: &str, ops: Ops) -> Self {
        Self {
            mnem: Mnem::new(mnem),
            ops,
        }
    }
}

/// Decode one instruction word at `addr` (`ppu_disasm.decode`).
#[must_use]
pub fn decode(insn: u32, addr: u32) -> Insn {
    let out = decode_text(insn, addr);
    Insn {
        addr,
        raw: insn,
        mnem: out.mnem,
        ops: out.ops,
    }
}

/// A `.`-suffixed mnemonic when `rc` is set.
fn dot(base: &str, rc: u32) -> Mnem {
    let mut m = Mnem::new(base);
    if rc != 0 {
        m.push_str(".");
    }
    m
}

#[allow(
    clippy::too_many_lines,
    reason = "ppu_disasm.decode's opcode switch, in its order"
)]
fn decode_text(insn: u32, addr: u32) -> Out {
    let opcd = bits(insn, 0, 5);
    match opcd {
        18 => {
            let li = bits(insn, 6, 29);
            let (aa, lk) = (bit(insn, 30), bit(insn, 31));
            let mut target = sign_extend(li << 2, 26);
            if aa == 0 {
                target += i64::from(addr);
            }
            let mut mne = Mnem::new("b");
            if lk != 0 {
                mne.push_str("l");
            }
            if aa != 0 {
                mne.push_str("a");
            }
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "the & 0xFFFFFFFF of the Python"
            )]
            let t = target as u32;
            return Out {
                mnem: mne,
                ops: text(format_args!("0x{t:X}")),
            };
        }
        16 => {
            let (bo, bi, bd) = (bits(insn, 6, 10), bits(insn, 11, 15), bits(insn, 16, 29));
            let (aa, lk) = (bit(insn, 30), bit(insn, 31));
            let mut target = sign_extend(bd << 2, 16);
            if aa == 0 {
                target += i64::from(addr);
            }
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "the & 0xFFFFFFFF of the Python"
            )]
            let t = target as u32;
            let (ctr, cond, cr) = branch_cond(bo, bi);
            let suffixed = !ctr.is_empty() || !cond.is_empty();
            let mut mne = Mnem::new("b");
            if suffixed {
                mne.push_str(ctr);
                mne.push_str(cond);
            } else {
                mne.push_str("c");
            }
            if lk != 0 {
                mne.push_str("l");
            }
            if aa != 0 {
                mne.push_str("a");
            }
            let ops = if suffixed {
                text(format_args!("{cr}0x{t:X}"))
            } else {
                text(format_args!("{bo}, {bi}, 0x{t:X}"))
            };
            return Out { mnem: mne, ops };
        }
        17 if bit(insn, 30) != 0 => return Out::m("sc"),
        19 => {
            if let Some(out) = decode_19(insn) {
                return out;
            }
        }
        _ => {}
    }
    let rd = bits(insn, 6, 10);
    let ra = bits(insn, 11, 15);
    let si = sign_extend(bits(insn, 16, 31), 16);
    let ui = bits(insn, 16, 31);
    let r = |f: fmt::Arguments<'_>| text::<31>(f);
    match opcd {
        14 => {
            return if ra == 0 {
                Out::mo("li", r(format_args!("r{rd}, {si}")))
            } else {
                Out::mo("addi", r(format_args!("r{rd}, r{ra}, {si}")))
            };
        }
        15 => {
            return if ra == 0 {
                Out::mo("lis", r(format_args!("r{rd}, 0x{ui:X}")))
            } else {
                Out::mo("addis", r(format_args!("r{rd}, r{ra}, 0x{ui:X}")))
            };
        }
        24 if rd == 0 && ra == 0 && ui == 0 => return Out::m("nop"),
        24..=29 => {
            let m = ["ori", "oris", "xori", "xoris", "andi.", "andis."][(opcd - 24) as usize];
            return Out::mo(m, r(format_args!("r{ra}, r{rd}, 0x{ui:X}")));
        }
        7 => return Out::mo("mulli", r(format_args!("r{rd}, r{ra}, {si}"))),
        8 => return Out::mo("subfic", r(format_args!("r{rd}, r{ra}, {si}"))),
        10 | 11 => {
            let bf = bits(insn, 6, 8);
            let l = bit(insn, 10) != 0;
            let m = match (opcd, l) {
                (10, true) => "cmpldi",
                (10, false) => "cmplwi",
                (_, true) => "cmpdi",
                (_, false) => "cmpwi",
            };
            let cr = if bf != 0 {
                text::<8>(format_args!("cr{bf}, "))
            } else {
                Inline::EMPTY
            };
            return if opcd == 10 {
                Out::mo(m, r(format_args!("{cr}r{ra}, 0x{ui:X}")))
            } else {
                Out::mo(m, r(format_args!("{cr}r{ra}, {si}")))
            };
        }
        12 => return Out::mo("addic", r(format_args!("r{rd}, r{ra}, {si}"))),
        13 => return Out::mo("addic.", r(format_args!("r{rd}, r{ra}, {si}"))),
        32..=55 => {
            const LS: [&str; 24] = [
                "lwz", "lwzu", "lbz", "lbzu", "stw", "stwu", "stb", "stbu", "lhz", "lhzu", "lha",
                "lhau", "sth", "sthu", "lmw", "stmw", "lfs", "lfsu", "lfd", "lfdu", "stfs",
                "stfsu", "stfd", "stfdu",
            ];
            let d = disp(sign_extend(bits(insn, 16, 31), 16));
            return Out::mo(
                LS[(opcd - 32) as usize],
                r(format_args!("r{rd}, {d}(r{ra})")),
            );
        }
        58 | 62 => {
            let ds = sign_extend(bits(insn, 16, 29) << 2, 16);
            let sub = bits(insn, 30, 31);
            let m = match (opcd, sub) {
                (58, 0) => "ld",
                (58, 1) => "ldu",
                (58, 2) => "lwa",
                (58, _) => "ld?",
                (_, 0) => "std",
                (_, 1) => "stdu",
                _ => "std?",
            };
            let d = disp(ds);
            return Out::mo(m, r(format_args!("r{rd}, {d}(r{ra})")));
        }
        21 | 23 | 20 => {
            let rb_sh = bits(insn, 16, 20);
            let (mb, me, rc) = (bits(insn, 21, 25), bits(insn, 26, 30), bit(insn, 31));
            let base = match opcd {
                21 => "rlwinm",
                23 => "rlwnm",
                _ => "rlwimi",
            };
            let ops = if opcd == 23 {
                r(format_args!("r{ra}, r{rd}, r{rb_sh}, {mb}, {me}"))
            } else {
                r(format_args!("r{ra}, r{rd}, {rb_sh}, {mb}, {me}"))
            };
            return Out {
                mnem: dot(base, rc),
                ops,
            };
        }
        30 => return decode_30(insn, rd, ra),
        31 => return decode_31(insn, rd, ra),
        63 => {
            if let Some(out) = decode_63(insn, rd, ra) {
                return out;
            }
        }
        59 => {
            if let Some(out) = decode_59(insn, rd, ra) {
                return out;
            }
        }
        4 => return decode_4(insn, rd, ra),
        3 => return Out::mo("twi", r(format_args!("{rd}, r{ra}, {si}"))),
        2 => return Out::mo("tdi", r(format_args!("{rd}, r{ra}, {si}"))),
        _ => {}
    }
    Out::mo(".word", r(format_args!("0x{insn:08X}")))
}

fn decode_19(insn: u32) -> Option<Out> {
    let xo = bits(insn, 21, 30);
    let (bo, bi, lk) = (bits(insn, 6, 10), bits(insn, 11, 15), bit(insn, 31));
    if xo == 16 || xo == 528 {
        let tail = if xo == 16 { "lr" } else { "ctr" };
        let (ctr, cond, cr) = branch_cond(bo, bi);
        let suffixed = !ctr.is_empty() || !cond.is_empty();
        let mut mne;
        let mut ops = Ops::EMPTY;
        if bo == 20 && bi == 0 {
            mne = Mnem::new("b");
            mne.push_str(tail);
        } else if suffixed {
            mne = Mnem::new("b");
            mne.push_str(ctr);
            mne.push_str(cond);
            mne.push_str(tail);
            if !cr.is_empty() {
                ops = Ops::new(cr.trim_end_matches([',', ' ']));
            }
        } else {
            mne = Mnem::new("bc");
            mne.push_str(tail);
            ops = text(format_args!("{bo}, {bi}"));
        }
        if lk != 0 {
            mne.push_str("l");
        }
        return Some(Out { mnem: mne, ops });
    }
    let (bt, ba, bb) = (bits(insn, 6, 10), bits(insn, 11, 15), bits(insn, 16, 20));
    let cr_op = match xo {
        257 => "crand",
        449 => "cror",
        193 => "crxor",
        33 => "crnor",
        225 => "crnand",
        289 => "creqv",
        129 => "crandc",
        417 => "crorc",
        0 => "mcrf",
        50 => return Some(Out::m("rfi")),
        150 => return Some(Out::m("isync")),
        _ => return None,
    };
    let ops = if xo == 0 {
        text(format_args!("cr{}, cr{}", bt >> 2, ba >> 2))
    } else {
        text(format_args!("{bt}, {ba}, {bb}"))
    };
    Some(Out::mo(cr_op, ops))
}

fn decode_30(insn: u32, rd: u32, ra: u32) -> Out {
    let rc = bit(insn, 31);
    let sub4 = bits(insn, 27, 30);
    let sub3 = bits(insn, 27, 29);
    let sh = bits(insn, 16, 20) | (bit(insn, 30) << 5);
    let mb = bits(insn, 21, 25) | (bit(insn, 26) << 5);
    let rb = bits(insn, 16, 20);
    let (base, ops) = match (sub3, sub4) {
        (0..=3, _) => (
            ["rldicl", "rldicr", "rldic", "rldimi"][sub3 as usize],
            text(format_args!("r{ra}, r{rd}, {sh}, {mb}")),
        ),
        (_, 8) => ("rldcl", text(format_args!("r{ra}, r{rd}, r{rb}, {mb}"))),
        (_, 9) => ("rldcr", text(format_args!("r{ra}, r{rd}, r{rb}, {mb}"))),
        _ => {
            return Out::mo("rld??", text(format_args!("r{ra}, r{rd}, {sh}, {mb}")));
        }
    };
    Out {
        mnem: dot(base, rc),
        ops,
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "opcode 31's extended opcodes, in the Python's order"
)]
fn decode_31(insn: u32, rd: u32, ra: u32) -> Out {
    let xo = bits(insn, 21, 30);
    let xo9 = bits(insn, 22, 30);
    let rb = bits(insn, 16, 20);
    let rc = bit(insn, 31);
    let oe = bit(insn, 21);
    let r = |f: fmt::Arguments<'_>| text::<31>(f);
    let arith2 = match xo9 {
        202 => Some("addze"),
        234 => Some("addme"),
        200 => Some("subfze"),
        232 => Some("subfme"),
        104 => Some("neg"),
        _ => None,
    };
    let arith3 = match xo9 {
        266 => Some("add"),
        10 => Some("addc"),
        138 => Some("adde"),
        40 => Some("subf"),
        8 => Some("subfc"),
        136 => Some("subfe"),
        235 => Some("mullw"),
        75 => Some("mulhw"),
        11 => Some("mulhwu"),
        491 => Some("divw"),
        459 => Some("divwu"),
        233 => Some("mulld"),
        73 => Some("mulhd"),
        9 => Some("mulhdu"),
        489 => Some("divd"),
        457 => Some("divdu"),
        _ => None,
    };
    if let Some(base) = arith2.or(arith3) {
        let mut m = Mnem::new(base);
        if oe != 0 {
            m.push_str("o");
        }
        if rc != 0 {
            m.push_str(".");
        }
        let ops = if arith2.is_some() {
            r(format_args!("r{rd}, r{ra}"))
        } else {
            r(format_args!("r{rd}, r{ra}, r{rb}"))
        };
        return Out { mnem: m, ops };
    }
    let logical = match xo {
        28 => Some("and"),
        444 => Some("or"),
        316 => Some("xor"),
        476 => Some("nand"),
        124 => Some("nor"),
        284 => Some("eqv"),
        60 => Some("andc"),
        412 => Some("orc"),
        954 => Some("extsb"),
        922 => Some("extsh"),
        986 => Some("extsw"),
        26 => Some("cntlzw"),
        58 => Some("cntlzd"),
        _ => None,
    };
    if let Some(base) = logical {
        let ops = if matches!(xo, 954 | 922 | 986 | 26 | 58) {
            r(format_args!("r{ra}, r{rd}"))
        } else {
            r(format_args!("r{ra}, r{rd}, r{rb}"))
        };
        return Out {
            mnem: dot(base, rc),
            ops,
        };
    }
    let shift = match xo {
        24 => Some("slw"),
        536 => Some("srw"),
        792 => Some("sraw"),
        824 => Some("srawi"),
        27 => Some("sld"),
        539 => Some("srd"),
        794 => Some("srad"),
        826 | 827 => Some("sradi"),
        _ => None,
    };
    if let Some(base) = shift {
        let ops = if matches!(xo, 824 | 826 | 827) {
            let sh = rb + if xo == 827 { 32 } else { 0 };
            r(format_args!("r{ra}, r{rd}, {sh}"))
        } else {
            r(format_args!("r{ra}, r{rd}, r{rb}"))
        };
        return Out {
            mnem: dot(base, rc),
            ops,
        };
    }
    if xo == 0 || xo == 32 {
        let bf = bits(insn, 6, 8);
        let l = bit(insn, 10) != 0;
        let m = match (xo, l) {
            (0, true) => "cmpd",
            (0, false) => "cmpw",
            (_, true) => "cmpld",
            (_, false) => "cmplw",
        };
        let cr = if bf != 0 {
            text::<8>(format_args!("cr{bf}, "))
        } else {
            Inline::EMPTY
        };
        return Out::mo(m, r(format_args!("{cr}r{ra}, r{rb}")));
    }
    let ldst = match xo {
        23 => Some("lwzx"),
        55 => Some("lwzux"),
        87 => Some("lbzx"),
        119 => Some("lbzux"),
        151 => Some("stwx"),
        183 => Some("stwux"),
        215 => Some("stbx"),
        247 => Some("stbux"),
        279 => Some("lhzx"),
        311 => Some("lhzux"),
        343 => Some("lhax"),
        375 => Some("lhaux"),
        407 => Some("sthx"),
        439 => Some("sthux"),
        21 => Some("ldx"),
        53 => Some("ldux"),
        149 => Some("stdx"),
        181 => Some("stdux"),
        20 => Some("lwarx"),
        150 => Some("stwcx."),
        84 => Some("ldarx"),
        214 => Some("stdcx."),
        535 => Some("lfsx"),
        567 => Some("lfsux"),
        599 => Some("lfdx"),
        631 => Some("lfdux"),
        663 => Some("stfsx"),
        695 => Some("stfsux"),
        727 => Some("stfdx"),
        759 => Some("stfdux"),
        983 => Some("stfiwx"),
        _ => None,
    };
    if let Some(m) = ldst {
        return Out::mo(m, r(format_args!("r{rd}, r{ra}, r{rb}")));
    }
    if xo == 339 || xo == 467 {
        let raw = bits(insn, 11, 20);
        let spr = ((raw & 0x1F) << 5) | ((raw >> 5) & 0x1F);
        let mf = xo == 339;
        return match (spr, mf) {
            (8, true) => Out::mo("mflr", r(format_args!("r{rd}"))),
            (9, true) => Out::mo("mfctr", r(format_args!("r{rd}"))),
            (8, false) => Out::mo("mtlr", r(format_args!("r{rd}"))),
            (9, false) => Out::mo("mtctr", r(format_args!("r{rd}"))),
            (_, true) => Out::mo("mfspr", r(format_args!("r{rd}, {}", spr_name(spr)))),
            (_, false) => Out::mo("mtspr", r(format_args!("{}, r{rd}", spr_name(spr)))),
        };
    }
    if xo == 19 {
        return Out::mo("mfcr", r(format_args!("r{rd}")));
    }
    if xo == 144 {
        let crm = bits(insn, 12, 19);
        return if crm == 0xFF {
            Out::mo("mtcr", r(format_args!("r{rd}")))
        } else {
            Out::mo("mtcrf", r(format_args!("0x{crm:02X}, r{rd}")))
        };
    }
    if xo == 598 {
        return Out::m(match bits(insn, 9, 10) {
            1 => "lwsync",
            2 => "ptesync",
            _ => "sync",
        });
    }
    let misc = match xo {
        854 => Some("eieio"),
        278 => Some("dcbt"),
        246 => Some("dcbtst"),
        86 => Some("dcbf"),
        54 => Some("dcbst"),
        982 => Some("icbi"),
        758 => Some("dcba"),
        1014 => Some("dcbz"),
        _ => None,
    };
    if let Some(m) = misc {
        return if xo == 854 {
            Out::m(m)
        } else {
            Out::mo(m, r(format_args!("r{ra}, r{rb}")))
        };
    }
    let rrr = |m: &str| Out::mo(m, text(format_args!("r{rd}, r{ra}, r{rb}")));
    let vrr = |m: &str| Out::mo(m, text(format_args!("v{rd}, r{ra}, r{rb}")));
    match xo {
        4 => Out::mo("tw", r(format_args!("{rd}, r{ra}, r{rb}"))),
        534 => rrr("lwbrx"),
        662 => rrr("stwbrx"),
        790 => rrr("lhbrx"),
        918 => rrr("sthbrx"),
        341 => rrr("lwax"),
        373 => rrr("lwaux"),
        371 => {
            let raw = bits(insn, 11, 20);
            let tbr = ((raw & 0x1F) << 5) | ((raw >> 5) & 0x1F);
            Out::mo(
                if tbr == 269 { "mftbu" } else { "mftb" },
                r(format_args!("r{rd}")),
            )
        }
        597 => Out::mo("lswi", r(format_args!("r{rd}, r{ra}, {rb}"))),
        725 => Out::mo("stswi", r(format_args!("r{rd}, r{ra}, {rb}"))),
        6 => vrr("lvsl"),
        38 => vrr("lvsr"),
        103 => vrr("lvx"),
        231 => vrr("stvx"),
        7 => vrr("lvebx"),
        39 => vrr("lvehx"),
        71 => vrr("lvewx"),
        135 => vrr("stvebx"),
        167 => vrr("stvehx"),
        199 => vrr("stvewx"),
        359 => vrr("lvxl"),
        487 => vrr("stvxl"),
        519 => vrr("lvlx"),
        551 => vrr("lvrx"),
        775 => vrr("lvlxl"),
        807 => vrr("lvrxl"),
        660 => rrr("stdbrx"),
        533 => rrr("lswx"),
        661 => rrr("stswx"),
        68 => Out::mo("td", r(format_args!("{rd}, r{ra}, r{rb}"))),
        342 | 374 => Out::mo(
            if xo == 342 { "dst" } else { "dstst" },
            r(format_args!("r{ra}, r{rb}, {}", rd & 3)),
        ),
        822 => Out::mo("dss", r(format_args!("{}", rd & 3))),
        532 => rrr("ldbrx"),
        647 => vrr("stvlx"),
        679 => vrr("stvrx"),
        903 => vrr("stvlxl"),
        935 => vrr("stvrxl"),
        _ => Out {
            mnem: text(format_args!("op31_x{xo}")),
            ops: r(format_args!("r{rd}, r{ra}, r{rb}")),
        },
    }
}

fn decode_63(insn: u32, frd: u32, fra: u32) -> Option<Out> {
    let xo = bits(insn, 21, 30);
    let xo5 = bits(insn, 26, 30);
    let frb = bits(insn, 16, 20);
    let frc = bits(insn, 21, 25);
    let rc = bit(insn, 31);
    let r = |f: fmt::Arguments<'_>| text::<31>(f);
    let a = match xo5 {
        21 => Some("fadd"),
        20 => Some("fsub"),
        25 => Some("fmul"),
        18 => Some("fdiv"),
        29 => Some("fmadd"),
        28 => Some("fmsub"),
        31 => Some("fnmadd"),
        30 => Some("fnmsub"),
        23 => Some("fsel"),
        22 => Some("fsqrt"),
        26 => Some("frsqrte"),
        24 => Some("fre"),
        _ => None,
    };
    if let Some(base) = a {
        let ops = match xo5 {
            25 => r(format_args!("f{frd}, f{fra}, f{frc}")),
            29 | 28 | 31 | 30 | 23 => r(format_args!("f{frd}, f{fra}, f{frc}, f{frb}")),
            26 | 24 | 22 => r(format_args!("f{frd}, f{frb}")),
            _ => r(format_args!("f{frd}, f{fra}, f{frb}")),
        };
        return Some(Out {
            mnem: dot(base, rc),
            ops,
        });
    }
    let base = match xo {
        0 => "fcmpu",
        32 => "fcmpo",
        12 => "frsp",
        14 => "fctiw",
        15 => "fctiwz",
        814 => "fctid",
        815 => "fctidz",
        846 => "fcfid",
        40 => "fneg",
        72 => "fmr",
        264 => "fabs",
        136 => "fnabs",
        64 => "mcrfs",
        583 => "mffs",
        711 => "mtfsf",
        70 => "mtfsb0",
        38 => "mtfsb1",
        134 => "mtfsfi",
        _ => return None,
    };
    let ops = match xo {
        0 | 32 => r(format_args!("cr{}, f{fra}, f{frb}", bits(insn, 6, 8))),
        583 => r(format_args!("f{frd}")),
        711 => r(format_args!("0x{:02X}, f{frb}", bits(insn, 7, 14))),
        _ => r(format_args!("f{frd}, f{frb}")),
    };
    Some(Out {
        mnem: dot(base, rc),
        ops,
    })
}

fn decode_59(insn: u32, frd: u32, fra: u32) -> Option<Out> {
    let xo5 = bits(insn, 26, 30);
    let frb = bits(insn, 16, 20);
    let frc = bits(insn, 21, 25);
    let rc = bit(insn, 31);
    let base = match xo5 {
        21 => "fadds",
        20 => "fsubs",
        25 => "fmuls",
        18 => "fdivs",
        29 => "fmadds",
        28 => "fmsubs",
        31 => "fnmadds",
        30 => "fnmsubs",
        22 => "fsqrts",
        24 => "fres",
        26 => "frsqrtes",
        _ => return None,
    };
    let ops = match xo5 {
        25 => text(format_args!("f{frd}, f{fra}, f{frc}")),
        28..=31 => text(format_args!("f{frd}, f{fra}, f{frc}, f{frb}")),
        24 | 26 | 22 => text(format_args!("f{frd}, f{frb}")),
        _ => text(format_args!("f{frd}, f{fra}, f{frb}")),
    };
    Some(Out {
        mnem: dot(base, rc),
        ops,
    })
}

/// The opcode-4 VX names the disassembler knows (`vmx_vx` in `ppu_disasm.py`), by 11-bit XO.
#[allow(clippy::too_many_lines, reason = "one table")]
const fn vmx_vx(xo: u32) -> Option<&'static str> {
    Some(match xo {
        10 => "vaddfp",
        74 => "vsubfp",
        1034 => "vmaxfp",
        1098 => "vminfp",
        266 => "vrefp",
        330 => "vrsqrtefp",
        394 => "vexptefp",
        458 => "vlogefp",
        522 => "vrfin",
        586 => "vrfiz",
        650 => "vrfip",
        714 => "vrfim",
        0 => "vaddubm",
        64 => "vadduhm",
        128 => "vadduwm",
        1024 => "vsububm",
        1088 => "vsubuhm",
        1152 => "vsubuwm",
        512 => "vaddubs",
        576 => "vadduhs",
        640 => "vadduws",
        768 => "vaddsbs",
        832 => "vaddshs",
        896 => "vaddsws",
        1536 => "vsububs",
        1600 => "vsubuhs",
        1664 => "vsubuws",
        1792 => "vsubsbs",
        1856 => "vsubshs",
        1920 => "vsubsws",
        2 => "vmaxub",
        66 => "vmaxuh",
        130 => "vmaxuw",
        258 => "vmaxsb",
        322 => "vmaxsh",
        386 => "vmaxsw",
        514 => "vminub",
        578 => "vminuh",
        642 => "vminuw",
        770 => "vminsb",
        834 => "vminsh",
        898 => "vminsw",
        1028 => "vand",
        1092 => "vandc",
        1156 => "vor",
        1220 => "vxor",
        1284 => "vnor",
        260 => "vslb",
        324 => "vslh",
        388 => "vslw",
        516 => "vsrb",
        580 => "vsrh",
        644 => "vsrw",
        772 => "vsrab",
        836 => "vsrah",
        900 => "vsraw",
        12 => "vmrghb",
        76 => "vmrghh",
        140 => "vmrghw",
        268 => "vmrglb",
        332 => "vmrglh",
        396 => "vmrglw",
        14 => "vpkuhum",
        78 => "vpkuwum",
        142 => "vpkuhus",
        206 => "vpkuwus",
        270 => "vpkshus",
        334 => "vpkswus",
        398 => "vpkshss",
        462 => "vpkswss",
        526 => "vupkhsb",
        590 => "vupkhsh",
        654 => "vupklsb",
        718 => "vupklsh",
        4 => "vrlb",
        68 => "vrlh",
        132 => "vrlw",
        1026 => "vavgub",
        1090 => "vavguh",
        1154 => "vavguw",
        1282 => "vavgsb",
        1346 => "vavgsh",
        1410 => "vavgsw",
        8 => "vmuloub",
        72 => "vmulouh",
        264 => "vmulosb",
        328 => "vmulosh",
        520 => "vmuleub",
        584 => "vmuleuh",
        776 => "vmulesb",
        840 => "vmulesh",
        1928 => "vsumsws",
        1672 => "vsum2sws",
        1544 => "vsum4ubs",
        1800 => "vsum4sbs",
        1608 => "vsum4shs",
        _ => return None,
    })
}

fn decode_4(insn: u32, vd: u32, va: u32) -> Out {
    let vb = bits(insn, 16, 20);
    let vc = bits(insn, 21, 25);
    let xo = bits(insn, 21, 31);
    let xo6 = bits(insn, 26, 31);
    let r = |f: fmt::Arguments<'_>| text::<31>(f);
    let va_form = match xo6 {
        32 => Some("vmhaddshs"),
        33 => Some("vmhraddshs"),
        34 => Some("vmladduhm"),
        36 => Some("vmsumubm"),
        37 => Some("vmsummbm"),
        38 => Some("vmsumuhm"),
        39 => Some("vmsumuhs"),
        40 => Some("vmsumshm"),
        41 => Some("vmsumshs"),
        42 => Some("vsel"),
        43 => Some("vperm"),
        44 => Some("vsldoi"),
        46 => Some("vmaddfp"),
        47 => Some("vnmsubfp"),
        _ => None,
    };
    if let Some(m) = va_form {
        let ops = if xo6 == 44 {
            r(format_args!("v{vd}, v{va}, v{vb}, {vc}"))
        } else {
            r(format_args!("v{vd}, v{va}, v{vb}, v{vc}"))
        };
        return Out::mo(m, ops);
    }
    let cmp = match xo & !(1 << 10) {
        6 => Some("vcmpequb"),
        70 => Some("vcmpequh"),
        134 => Some("vcmpequw"),
        198 => Some("vcmpeqfp"),
        966 => Some("vcmpbfp"),
        454 => Some("vcmpgefp"),
        710 => Some("vcmpgtfp"),
        774 => Some("vcmpgtsb"),
        838 => Some("vcmpgtsh"),
        902 => Some("vcmpgtsw"),
        518 => Some("vcmpgtub"),
        582 => Some("vcmpgtuh"),
        646 => Some("vcmpgtuw"),
        _ => None,
    };
    if let Some(base) = cmp {
        return Out {
            mnem: dot(base, bit(insn, 21)),
            ops: r(format_args!("v{vd}, v{va}, v{vb}")),
        };
    }
    if let Some(m) = vmx_vx(xo) {
        return Out::mo(m, r(format_args!("v{vd}, v{va}, v{vb}")));
    }
    let uimm = match xo {
        524 => Some("vspltb"),
        588 => Some("vsplth"),
        652 => Some("vspltw"),
        778 => Some("vcfux"),
        842 => Some("vcfsx"),
        906 => Some("vctuxs"),
        970 => Some("vctsxs"),
        _ => None,
    };
    if let Some(m) = uimm {
        return Out::mo(m, r(format_args!("v{vd}, v{vb}, {va}")));
    }
    let simm = match xo {
        780 => Some("vspltisb"),
        844 => Some("vspltish"),
        908 => Some("vspltisw"),
        _ => None,
    };
    if let Some(m) = simm {
        let s = if va >= 16 {
            i64::from(va) - 32
        } else {
            i64::from(va)
        };
        return Out::mo(m, r(format_args!("v{vd}, {s}")));
    }
    match xo {
        1540 => Out::mo("mfvscr", r(format_args!("v{vd}"))),
        1604 => Out::mo("mtvscr", r(format_args!("v{vb}"))),
        _ => Out {
            mnem: text(format_args!("vmx_x{xo}")),
            ops: r(format_args!("v{vd}, v{va}, v{vb}")),
        },
    }
}

/// Every whole word of `data` from `base` (`disassemble_bytes`).
#[must_use]
pub fn disassemble(data: &[u8], base: u32, big_endian: bool) -> Vec<Insn> {
    data.as_chunks::<4>()
        .0
        .iter()
        .zip((0u32..).map(|i| base.wrapping_add(i * 4)))
        .map(|(w, addr)| {
            let raw = if big_endian {
                u32::from_be_bytes(*w)
            } else {
                u32::from_le_bytes(*w)
            };
            decode(raw, addr)
        })
        .collect()
}

/// A function `detect_functions` found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Detected {
    pub start: u32,
    pub end: u32,
}

/// Prologue/epilogue function boundaries (`detect_functions`): from an `mflr r0` followed
/// within three instructions by an `stw`/`std r0, X(r1)`, to the next `blr`, or to a `bctr`
/// right before another `mflr`.
#[must_use]
pub fn detect_functions(insns: &[Insn]) -> Vec<Detected> {
    let mut out = Vec::new();
    let mut cur = None;
    let n = insns.len();
    for (i, insn) in insns.iter().enumerate() {
        if insn.mnem == "mflr" && insn.ops == "r0" {
            for nxt in insns.iter().skip(i + 1).take(3.min(n - i - 1)) {
                if (nxt.mnem == "stw" || nxt.mnem == "std")
                    && nxt.ops.contains("r0,")
                    && nxt.ops.contains("(r1)")
                {
                    cur = Some(insn.addr);
                    break;
                }
            }
        }
        if let Some(start) = cur {
            let end_here = insn.mnem == "blr"
                || (insn.mnem == "bctr" && insns.get(i + 1).is_some_and(|x| x.mnem == "mflr"));
            if end_here {
                out.push(Detected {
                    start,
                    end: insn.addr + 4,
                });
                cur = None;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(raw: u32, addr: u32) -> String {
        let i = decode(raw, addr);
        format!("{} {}", &*i.mnem, &*i.ops)
    }

    #[test]
    fn decodes_common_forms_as_the_python_printed_them() {
        assert_eq!(d(0x3860_0001, 0), "li r3, 1");
        assert_eq!(d(0x3C60_8000, 0), "lis r3, 0x8000");
        assert_eq!(d(0x6000_0000, 0), "nop ");
        assert_eq!(d(0x4E80_0020, 0), "blr ");
        assert_eq!(d(0x4E80_0420, 0), "bctr ");
        assert_eq!(d(0x4BFF_FFFC, 0x100), "b 0xFC");
        assert_eq!(d(0x4800_0005, 0x100), "bl 0x104");
        assert_eq!(d(0x4182_0010, 0x100), "beq 0x110");
        assert_eq!(d(0x409E_FFF0, 0x100), "bne cr7, 0xF0");
        assert_eq!(d(0x4200_FFF8, 0x100), "bdnz 0xF8");
        assert_eq!(d(0x4D9E_0020, 0), "beqlr cr7");
        assert_eq!(d(0xF821_FF91, 0), "stdu r1, -0x70(r1)");
        assert_eq!(d(0x7C08_02A6, 0), "mflr r0");
        assert_eq!(d(0x7C69_03A6, 0), "mtctr r3");
        assert_eq!(d(0x2F83_0000, 0), "cmpwi cr7, r3, 0");
        assert_eq!(d(0x7C63_2214, 0), "add r3, r3, r4");
        assert_eq!(d(0x5463_103A, 0), "rlwinm r3, r3, 2, 0, 29");
        assert_eq!(d(0x7863_0020, 0), "rldicl r3, r3, 0, 32");
        assert_eq!(d(0x7C00_04AC, 0), "sync ");
        assert_eq!(d(0x7C20_04AC, 0), "lwsync ");
        assert_eq!(d(0x1000_04C4, 0), "vxor v0, v0, v0");
        assert_eq!(d(0x1003_1806, 0), "vcmpequb v0, v3, v3");
        assert_eq!(d(0x1003_1C06, 0), "vcmpequb. v0, v3, v3");
        assert_eq!(d(0x1060_038C, 0), "vspltisw v3, 0");
        assert_eq!(d(0x107F_038C, 0), "vspltisw v3, -1");
        assert_eq!(d(0xFC20_0890, 0), "fmr f1, f1");
        assert_eq!(d(0x0000_0000, 0), ".word 0x00000000");
        assert_eq!(d(0x7C00_0000 | (1013 << 1), 0), "op31_x1013 r0, r0, r0");
    }

    #[test]
    fn prints_like_instruction_str() {
        let i = decode(0x3860_0001, 0x10000);
        assert_eq!(i.to_string(), "00010000:  38600001  li         r3, 1");
        assert_eq!(
            decode(0x4E80_0020, 0x10004).to_string(),
            "00010004:  4E800020  blr        "
        );
    }

    #[test]
    fn detects_a_prologue_to_its_blr() {
        let words = [0x7C08_02A6u32, 0xF801_0010, 0x3860_0000, 0x4E80_0020];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
        let f = detect_functions(&disassemble(&bytes, 0x100, true));
        assert_eq!(
            f,
            [Detected {
                start: 0x100,
                end: 0x110
            }]
        );
    }
}
