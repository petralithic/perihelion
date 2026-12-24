//! The SPU disassembler (ps3recomp's `tools/spu_disasm.py`): one 32-bit word to a mnemonic
//! and the operand text the Python printed, decode order and quirks included, since the
//! lifter and the function finder read that text.
//!
//! Formats are tried in the Python's order: RRR (4-bit opcode), RI18 (7), RI16 (9), the
//! channel ops (11, before RI10 because `wrch` shares its top byte with `shli`), RI10 (8),
//! RI8 (10), RR (11), RI7 (11). A word no table claims is `.word`.

// Local-store values follow the Python's integer arithmetic (casts covered by the parity
// runs), and functions keep the Python's shapes.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::must_use_candidate,
    clippy::missing_errors_doc,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    reason = "local-store casts and Python-shaped functions"
)]

use std::fmt::Write;

macro_rules! mnemonics {
    ($($v:ident = $s:literal),* $(,)?) => {
        /// An SPU instruction, as the disassembler names it.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum Mnemonic { $($v),* }

        impl Mnemonic {
            /// The mnemonic's text (`.word` for an undecodable word).
            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$v => $s),* }
            }
        }
    };
}

mnemonics! {
    // RRR
    Selb = "selb", Shufb = "shufb", Mpya = "mpya", Fnms = "fnms", Fma = "fma", Fms = "fms",
    // RI18
    Ila = "ila", Hbra = "hbra", Hbrr = "hbrr",
    // RI16
    Il = "il", Ilhu = "ilhu", Ilh = "ilh", Iohl = "iohl", Bra = "bra", Lqa = "lqa",
    Brasl = "brasl", Br = "br", Fsmbi = "fsmbi", Brsl = "brsl", Lqr = "lqr", Brz = "brz",
    Stqa = "stqa", Brnz = "brnz", Brhz = "brhz", Brhnz = "brhnz", Stqr = "stqr",
    // channels
    Rdch = "rdch", Wrch = "wrch", Rchcnt = "rchcnt",
    // RI10
    Lqd = "lqd", Stqd = "stqd", Ai = "ai", Sfi = "sfi", Ahi = "ahi", Sfhi = "sfhi",
    Andi = "andi", Ori = "ori", Orhi = "orhi", Orbi = "orbi", Andhi = "andhi", Andbi = "andbi",
    Xori = "xori", Xorhi = "xorhi", Xorbi = "xorbi", Ceqi = "ceqi", Ceqhi = "ceqhi",
    Ceqbi = "ceqbi", Cgti = "cgti", Cgthi = "cgthi", Cgtbi = "cgtbi", Clgti = "clgti",
    Clgthi = "clgthi", Clgtbi = "clgtbi", Mpyi = "mpyi", Mpyui = "mpyui", Heqi = "heqi",
    Hgti = "hgti", Hlgti = "hlgti",
    // RI8
    Cflts = "cflts", Cfltu = "cfltu", Csflt = "csflt", Cuflt = "cuflt",
    // RR
    Stop = "stop", Lnop = "lnop", Sync = "sync", Syncc = "syncc", Dsync = "dsync",
    Mfspr = "mfspr", Mtspr = "mtspr", Nop = "nop", Stopd = "stopd", Sf = "sf", Or = "or",
    Bg = "bg", Sfh = "sfh", Nor = "nor", Absdb = "absdb", A = "a", And = "and", Cg = "cg",
    Ah = "ah", Nand = "nand", Avgb = "avgb", Addx = "addx", Sfx = "sfx", Cgx = "cgx",
    Bgx = "bgx", Mpyhha = "mpyhha", Mpyhhau = "mpyhhau", Rot = "rot", Rotm = "rotm",
    Rotma = "rotma", Shl = "shl", Roth = "roth", Rothm = "rothm", Rotmah = "rotmah",
    Shlh = "shlh", Rotqbybi = "rotqbybi", Rotqmbybi = "rotqmbybi", Shlqbybi = "shlqbybi",
    Rotqbi = "rotqbi", Rotqmbi = "rotqmbi", Shlqbi = "shlqbi", Rotqby = "rotqby",
    Rotqmby = "rotqmby", Shlqby = "shlqby", Gb = "gb", Gbh = "gbh", Gbb = "gbb", Fsm = "fsm",
    Fsmh = "fsmh", Fsmb = "fsmb", Clz = "clz", Xswd = "xswd", Xshw = "xshw", Cntb = "cntb",
    Xsbh = "xsbh", Orx = "orx", Cbx = "cbx", Chx = "chx", Cwx = "cwx", Cdx = "cdx",
    Lqx = "lqx", Stqx = "stqx", Bi = "bi", Bisl = "bisl", Iret = "iret", Bisled = "bisled",
    Biz = "biz", Binz = "binz", Bihz = "bihz", Bihnz = "bihnz", Hbr = "hbr", Xor = "xor",
    Eqv = "eqv", Andc = "andc", Orc = "orc", Cgt = "cgt", Cgth = "cgth", Cgtb = "cgtb",
    Sumb = "sumb", Hgt = "hgt", Clgt = "clgt", Clgth = "clgth", Clgtb = "clgtb",
    Hlgt = "hlgt", Ceq = "ceq", Ceqh = "ceqh", Ceqb = "ceqb", Heq = "heq", Mpy = "mpy",
    Mpyh = "mpyh", Mpyhh = "mpyhh", Mpys = "mpys", Mpyu = "mpyu", Mpyhhu = "mpyhhu",
    Fcgt = "fcgt", Dfcgt = "dfcgt", Fa = "fa", Fs = "fs", Fm = "fm", Fcmgt = "fcmgt",
    Dfcmgt = "dfcmgt", Dfa = "dfa", Dfs = "dfs", Dfm = "dfm", Dfma = "dfma", Dfms = "dfms",
    Dfnms = "dfnms", Dfnma = "dfnma", Fceq = "fceq", Dfceq = "dfceq", Fcmeq = "fcmeq",
    Dfcmeq = "dfcmeq", Fesd = "fesd", Frds = "frds", Fscrrd = "fscrrd", Fscrwr = "fscrwr",
    Dftsv = "dftsv", Fi = "fi", Frest = "frest", Frsqest = "frsqest",
    // RI7
    Roti = "roti", Rotmi = "rotmi", Rotmai = "rotmai", Shli = "shli", Rothi = "rothi",
    Rothmi = "rothmi", Rotmahi = "rotmahi", Shlhi = "shlhi", Cbd = "cbd", Chd = "chd",
    Cwd = "cwd", Cdd = "cdd", Rotqbii = "rotqbii", Rotqmbii = "rotqmbii",
    Shlqbii = "shlqbii", Rotqbyi = "rotqbyi", Rotqmbyi = "rotqmbyi", Shlqbyi = "shlqbyi",
    // fallback
    Word = ".word",
}

use Mnemonic as M;

/// A decoded SPU instruction: its local-store address, the word, the mnemonic and the
/// operand text exactly as `spu_disasm.py` printed it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Insn {
    pub addr: u32,
    pub raw: u32,
    pub mn: Mnemonic,
    pub operands: String,
}

impl Insn {
    /// The operands split on commas, trimmed, empty ones dropped (the Python's `_ops`).
    pub fn ops(&self) -> Vec<&str> {
        self.operands
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// The register the instruction writes: bits 21-27 for the RRR ops, the low 7 bits
    /// for every other format.
    pub const fn dest_reg(&self) -> u32 {
        match self.mn {
            M::Selb | M::Shufb | M::Mpya | M::Fnms | M::Fma | M::Fms => (self.raw >> 21) & 0x7F,
            _ => self.raw & 0x7F,
        }
    }
}

/// The channel names of `rdch`/`wrch`/`rchcnt` (CBEA v1.02).
pub const fn channel_name(n: u32) -> Option<&'static str> {
    Some(match n {
        0 => "SPU_RdEventStat",
        1 => "SPU_WrEventMask",
        2 => "SPU_WrEventAck",
        3 => "SPU_RdSigNotify1",
        4 => "SPU_RdSigNotify2",
        7 => "SPU_WrDec",
        8 => "SPU_RdDec",
        9 => "MFC_WrMSSyncReq",
        11 => "SPU_RdEventMask",
        13 => "SPU_RdMachStat",
        14 => "SPU_WrSRR0",
        15 => "SPU_RdSRR0",
        16 => "MFC_LSA",
        17 => "MFC_EAH",
        18 => "MFC_EAL",
        19 => "MFC_Size",
        20 => "MFC_TagID",
        21 => "MFC_Cmd",
        22 => "MFC_WrTagMask",
        23 => "MFC_WrTagUpdate",
        24 => "MFC_RdTagStat",
        25 => "MFC_RdListStallStat",
        26 => "MFC_WrListStallAck",
        27 => "MFC_RdAtomicStat",
        28 => "SPU_WrOutMbox",
        29 => "SPU_RdInMbox",
        30 => "SPU_WrOutIntrMbox",
        _ => return None,
    })
}

/// Whether `s` is one of [`channel_name`]'s names.
pub fn is_channel_name(s: &str) -> bool {
    (0..31).any(|n| channel_name(n) == Some(s))
}

const fn sign_extend(value: u32, bits: u32) -> i64 {
    let v = value as i64;
    if v & (1 << (bits - 1)) != 0 {
        v - (1 << bits)
    } else {
        v
    }
}

const fn rrr(op4: u32) -> Option<Mnemonic> {
    Some(match op4 {
        0b1000 => M::Selb,
        0b1011 => M::Shufb,
        0b1100 => M::Mpya,
        0b1101 => M::Fnms,
        0b1110 => M::Fma,
        0b1111 => M::Fms,
        _ => return None,
    })
}

const fn ri18(op7: u32) -> Option<Mnemonic> {
    Some(match op7 {
        0x21 => M::Ila,
        0x08 => M::Hbra,
        0x09 => M::Hbrr,
        _ => return None,
    })
}

const fn ri16(op9: u32) -> Option<Mnemonic> {
    Some(match op9 {
        0x081 => M::Il,
        0x082 => M::Ilhu,
        0x083 => M::Ilh,
        0x0C1 => M::Iohl,
        0x060 => M::Bra,
        0x061 => M::Lqa,
        0x062 => M::Brasl,
        0x064 => M::Br,
        0x065 => M::Fsmbi,
        0x066 => M::Brsl,
        0x067 => M::Lqr,
        0x040 => M::Brz,
        0x041 => M::Stqa,
        0x042 => M::Brnz,
        0x044 => M::Brhz,
        0x046 => M::Brhnz,
        0x047 => M::Stqr,
        _ => return None,
    })
}

const fn ri10(op8: u32) -> Option<Mnemonic> {
    Some(match op8 {
        0x34 => M::Lqd,
        0x24 => M::Stqd,
        0x1C => M::Ai,
        0x0C => M::Sfi,
        0x1D => M::Ahi,
        0x0D => M::Sfhi,
        0x14 => M::Andi,
        0x04 => M::Ori,
        0x05 => M::Orhi,
        0x06 => M::Orbi,
        0x15 => M::Andhi,
        0x16 => M::Andbi,
        0x44 => M::Xori,
        0x45 => M::Xorhi,
        0x46 => M::Xorbi,
        0x7C => M::Ceqi,
        0x7D => M::Ceqhi,
        0x7E => M::Ceqbi,
        0x4C => M::Cgti,
        0x4D => M::Cgthi,
        0x4E => M::Cgtbi,
        0x5C => M::Clgti,
        0x5D => M::Clgthi,
        0x5E => M::Clgtbi,
        0x74 => M::Mpyi,
        0x75 => M::Mpyui,
        0x7F => M::Heqi,
        0x4F => M::Hgti,
        0x5F => M::Hlgti,
        _ => return None,
    })
}

const fn ri8(op10: u32) -> Option<Mnemonic> {
    Some(match op10 {
        0x1D8 => M::Cflts,
        0x1D9 => M::Cfltu,
        0x1DA => M::Csflt,
        0x1DB => M::Cuflt,
        _ => return None,
    })
}

/// The RR opcodes (11 bits). `rdch`/`wrch`/`rchcnt` are listed for completeness but the
/// channel check claims them first.
const fn rr(op11: u32) -> Option<Mnemonic> {
    Some(match op11 {
        0x000 => M::Stop,
        0x001 => M::Lnop,
        0x002 => M::Sync,
        0x003 => M::Dsync,
        0x00c => M::Mfspr,
        0x00d => M::Rdch,
        0x00f => M::Rchcnt,
        0x10c => M::Mtspr,
        0x10d => M::Wrch,
        0x201 => M::Nop,
        0x140 => M::Stopd,
        0x040 => M::Sf,
        0x041 => M::Or,
        0x042 => M::Bg,
        0x048 => M::Sfh,
        0x049 => M::Nor,
        0x053 => M::Absdb,
        0x0c0 => M::A,
        0x0c1 => M::And,
        0x0c2 => M::Cg,
        0x0c8 => M::Ah,
        0x0c9 => M::Nand,
        0x0d3 => M::Avgb,
        0x340 => M::Addx,
        0x341 => M::Sfx,
        0x342 => M::Cgx,
        0x343 => M::Bgx,
        0x346 => M::Mpyhha,
        0x34e => M::Mpyhhau,
        0x058 => M::Rot,
        0x059 => M::Rotm,
        0x05a => M::Rotma,
        0x05b => M::Shl,
        0x05c => M::Roth,
        0x05d => M::Rothm,
        0x05e => M::Rotmah,
        0x05f => M::Shlh,
        0x1cc => M::Rotqbybi,
        0x1cd => M::Rotqmbybi,
        0x1cf => M::Shlqbybi,
        0x1d8 => M::Rotqbi,
        0x1d9 => M::Rotqmbi,
        0x1db => M::Shlqbi,
        0x1dc => M::Rotqby,
        0x1dd => M::Rotqmby,
        0x1df => M::Shlqby,
        0x1b0 => M::Gb,
        0x1b1 => M::Gbh,
        0x1b2 => M::Gbb,
        0x1b4 => M::Fsm,
        0x1b5 => M::Fsmh,
        0x1b6 => M::Fsmb,
        0x2a5 => M::Clz,
        0x2a6 => M::Xswd,
        0x2ae => M::Xshw,
        0x2b4 => M::Cntb,
        0x2b6 => M::Xsbh,
        0x1f0 => M::Orx,
        0x1d4 => M::Cbx,
        0x1d5 => M::Chx,
        0x1d6 => M::Cwx,
        0x1d7 => M::Cdx,
        0x1c4 => M::Lqx,
        0x144 => M::Stqx,
        0x1a8 => M::Bi,
        0x1a9 => M::Bisl,
        0x1aa => M::Iret,
        0x1ab => M::Bisled,
        0x128 => M::Biz,
        0x129 => M::Binz,
        0x12a => M::Bihz,
        0x12b => M::Bihnz,
        0x1ac => M::Hbr,
        0x241 => M::Xor,
        0x249 => M::Eqv,
        0x2c1 => M::Andc,
        0x2c9 => M::Orc,
        0x240 => M::Cgt,
        0x248 => M::Cgth,
        0x250 => M::Cgtb,
        0x253 => M::Sumb,
        0x258 => M::Hgt,
        0x2c0 => M::Clgt,
        0x2c8 => M::Clgth,
        0x2d0 => M::Clgtb,
        0x2d8 => M::Hlgt,
        0x3c0 => M::Ceq,
        0x3c8 => M::Ceqh,
        0x3d0 => M::Ceqb,
        0x3d8 => M::Heq,
        0x3c4 => M::Mpy,
        0x3c5 => M::Mpyh,
        0x3c6 => M::Mpyhh,
        0x3c7 => M::Mpys,
        0x3cc => M::Mpyu,
        0x3ce => M::Mpyhhu,
        0x2c2 => M::Fcgt,
        0x2c3 => M::Dfcgt,
        0x2c4 => M::Fa,
        0x2c5 => M::Fs,
        0x2c6 => M::Fm,
        0x2ca => M::Fcmgt,
        0x2cb => M::Dfcmgt,
        0x2cc => M::Dfa,
        0x2cd => M::Dfs,
        0x2ce => M::Dfm,
        0x35c => M::Dfma,
        0x35d => M::Dfms,
        0x35e => M::Dfnms,
        0x35f => M::Dfnma,
        0x3c2 => M::Fceq,
        0x3c3 => M::Dfceq,
        0x3ca => M::Fcmeq,
        0x3cb => M::Dfcmeq,
        0x3b8 => M::Fesd,
        0x3b9 => M::Frds,
        0x398 => M::Fscrrd,
        0x3ba => M::Fscrwr,
        0x3bf => M::Dftsv,
        0x3d4 => M::Fi,
        0x1b8 => M::Frest,
        0x1b9 => M::Frsqest,
        _ => return None,
    })
}

const fn ri7(op11: u32) -> Option<Mnemonic> {
    Some(match op11 {
        0x078 => M::Roti,
        0x079 => M::Rotmi,
        0x07a => M::Rotmai,
        0x07b => M::Shli,
        0x07c => M::Rothi,
        0x07d => M::Rothmi,
        0x07e => M::Rotmahi,
        0x07f => M::Shlhi,
        0x1f4 => M::Cbd,
        0x1f5 => M::Chd,
        0x1f6 => M::Cwd,
        0x1f7 => M::Cdd,
        0x1f8 => M::Rotqbii,
        0x1f9 => M::Rotqmbii,
        0x1fb => M::Shlqbii,
        0x1fc => M::Rotqbyi,
        0x1fd => M::Rotqmbyi,
        0x1ff => M::Shlqbyi,
        _ => return None,
    })
}

/// A hint's branch-instruction address: `sign_extend(R0H||RT, 9) * 4 + pc`, as 32 bits.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the Python masks to 32 bits"
)]
const fn hint_brinst(r0h: u32, rt: u32, addr: u32) -> u32 {
    (sign_extend((r0h << 7) | rt, 9) * 4 + addr as i64) as u32
}

/// Decodes one big-endian SPU word at `addr` (`spu_decode`).
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the Python's decode in its order; masked address arithmetic"
)]
pub fn decode(insn: u32, addr: u32) -> Insn {
    let op4 = (insn >> 28) & 0xF;
    let op7 = (insn >> 25) & 0x7F;
    let op8 = (insn >> 24) & 0xFF;
    let op9 = (insn >> 23) & 0x1FF;
    let op11 = (insn >> 21) & 0x7FF;
    let rt = insn & 0x7F;
    let ra = (insn >> 7) & 0x7F;
    let rb = (insn >> 14) & 0x7F;
    let rc = (insn >> 21) & 0x7F;
    let i10 = sign_extend((insn >> 14) & 0x3FF, 10);
    let i16 = sign_extend((insn >> 7) & 0xFFFF, 16);
    let i18 = (insn >> 7) & 0x3FFFF;
    let pc = i64::from(addr);
    let mk = |mn: Mnemonic, operands: String| Insn {
        addr,
        raw: insn,
        mn,
        operands,
    };

    if let Some(mn) = rrr(op4) {
        return mk(mn, format!("$r{rc}, $r{ra}, $r{rb}, $r{rt}"));
    }
    if let Some(mn) = ri18(op7) {
        let ops = match mn {
            M::Hbra => {
                let brinst = hint_brinst((i18 >> 16) & 3, rt, addr);
                format!("0x{brinst:X}, 0x{:X}", (i18 & 0xFFFF) * 4)
            }
            M::Hbrr => {
                let brinst = hint_brinst((i18 >> 16) & 3, rt, addr);
                let brtarg = (sign_extend(i18, 18) * 4 + pc) & 0x3FFFF;
                format!("0x{brinst:X}, 0x{brtarg:X}")
            }
            _ => format!("$r{rt}, 0x{i18:X}"),
        };
        return mk(mn, ops);
    }
    if let Some(mn) = ri16(op9) {
        let u16v = i16 & 0xFFFF;
        let ops = match mn {
            M::Lqa | M::Stqa => format!("$r{rt}, 0x{:X}", (u16v << 2) & 0x3FFF0),
            M::Il => format!("$r{rt}, {i16}"),
            M::Brz | M::Brnz | M::Brhz | M::Brhnz | M::Brsl => {
                format!("$r{rt}, 0x{:X}", (i16 * 4 + pc) & 0x3FFFF)
            }
            M::Br => format!("0x{:X}", (i16 * 4 + pc) & 0x3FFFF),
            M::Bra => format!("0x{:X}", (i16 * 4) & 0x3FFFF),
            M::Brasl => format!("$r{rt}, 0x{:X}", (i16 * 4) & 0x3FFFF),
            M::Lqr | M::Stqr => format!("$r{rt}, 0x{:X}", (i16 * 4 + pc) & 0x3FFF0),
            _ => format!("$r{rt}, 0x{u16v:X}"),
        };
        return mk(mn, ops);
    }
    let channel = || channel_name(ra).map_or_else(|| format!("ch{ra}"), str::to_string);
    match op11 {
        0x00D => return mk(M::Rdch, format!("$r{rt}, {}", channel())),
        0x10D => return mk(M::Wrch, format!("{}, $r{rt}", channel())),
        0x00F => return mk(M::Rchcnt, format!("$r{rt}, {}", channel())),
        _ => {}
    }
    if let Some(mn) = ri10(op8) {
        let ops = if matches!(mn, M::Lqd | M::Stqd) {
            let offset = i10 << 4;
            let disp = if offset < 0 {
                format!("-0x{:X}", -offset)
            } else {
                format!("0x{offset:X}")
            };
            format!("$r{rt}, {disp}($r{ra})")
        } else {
            format!("$r{rt}, $r{ra}, {i10}")
        };
        return mk(mn, ops);
    }
    if let Some(mn) = ri8((insn >> 22) & 0x3FF) {
        return mk(mn, format!("$r{rt}, $r{ra}, {}", (insn >> 14) & 0xFF));
    }
    if let Some(mn) = rr(op11) {
        return match mn {
            M::Bi => mk(mn, format!("$r{ra}")),
            M::Bisl | M::Biz | M::Binz | M::Bihz | M::Bihnz => mk(mn, format!("$r{rt}, $r{ra}")),
            M::Hbr => {
                let brinst = hint_brinst((insn >> 14) & 3, rt, addr);
                mk(mn, format!("0x{brinst:X}, $r{ra}"))
            }
            M::Stop => mk(mn, format!("0x{:X}", insn & 0x3FFF)),
            M::Sync if insn & 0x0010_0000 != 0 => mk(M::Syncc, String::new()),
            M::Lnop | M::Nop | M::Sync | M::Dsync => mk(mn, String::new()),
            M::Clz | M::Cntb | M::Gb | M::Gbh | M::Fscrrd | M::Orx | M::Fsm | M::Fsmb => {
                mk(mn, format!("$r{rt}, $r{ra}"))
            }
            _ => mk(mn, format!("$r{rt}, $r{ra}, $r{rb}")),
        };
    }
    if let Some(mn) = ri7(op11) {
        let i7 = if matches!(mn, M::Cbd | M::Chd | M::Cwd | M::Cdd) {
            i64::from(rb)
        } else {
            sign_extend(rb, 7)
        };
        return mk(mn, format!("$r{rt}, $r{ra}, {i7}"));
    }
    // The Python's indexed load/store table (lqx/stqx) is unreachable: RR claims both.
    mk(M::Word, format!("0x{insn:08X}"))
}

/// Disassembles big-endian words from `data` at `base` (`disassemble_spu`); a trailing
/// partial word is ignored.
#[allow(clippy::cast_possible_truncation, reason = "local-store addresses")]
pub fn disassemble(data: &[u8], base: u32) -> Vec<Insn> {
    data.as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .map(|(i, w)| {
            decode(
                u32::from_be_bytes([w[0], w[1], w[2], w[3]]),
                base.wrapping_add((i * 4) as u32),
            )
        })
        .collect()
}

/// One instruction as the Python's `str(SPUInstruction)` prints it.
pub fn line(i: &Insn) -> String {
    let mut s = String::new();
    let _ = write!(
        s,
        "{:08X}:  {:08X}  {:<12} {}",
        i.addr,
        i.raw,
        i.mn.as_str(),
        i.operands
    );
    s
}

fn int0_arg(s: &str) -> Result<i64, String> {
    super::spu_functions::parse_int0(s.trim())
        .ok_or_else(|| format!("invalid <lambda> value: '{s}'"))
}

/// `ps3-tools spu-disasm INPUT [--base A] [--offset N] [--length N] [--json]`, as
/// `spu_disasm.py`.
pub fn main(argv: &[String]) -> u8 {
    let run = || -> Result<String, String> {
        let (mut input, mut base, mut offset, mut length, mut json) = (None, 0, 0, 0, false);
        let mut it = argv.iter();
        while let Some(arg) = it.next() {
            let (key, inline) = match arg.split_once('=') {
                Some((k, v)) if k.starts_with("--") => (k, Some(v.to_string())),
                _ => (arg.as_str(), None),
            };
            let mut val = || {
                inline
                    .clone()
                    .or_else(|| it.next().cloned())
                    .ok_or_else(|| format!("argument {key}: expected one argument"))
            };
            match key {
                "--base" => base = int0_arg(&val()?)?,
                "--offset" => offset = int0_arg(&val()?)?,
                "--length" => length = int0_arg(&val()?)?,
                "--json" => json = true,
                s if !s.starts_with('-') && input.is_none() => input = Some(s.to_string()),
                s => return Err(format!("unrecognized arguments: {s}")),
            }
        }
        let input = input.ok_or("the following arguments are required: input")?;
        let file = std::fs::read(&input).map_err(|e| format!("{input}: {e}"))?;
        let lo = usize::try_from(offset.max(0))
            .unwrap_or(usize::MAX)
            .min(file.len());
        let mut data = &file[lo..];
        if length != 0 {
            data = &data[..usize::try_from(length.max(0)).unwrap_or(0).min(data.len())];
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "LS address"
        )]
        let insns = disassemble(data, base as u32);
        let mut out = String::new();
        if json {
            use super::pyjson::{Json, Obj, dumps_indent};
            let list = insns
                .iter()
                .map(|i| {
                    Json::Obj(
                        Obj::new()
                            .with("addr", format!("0x{:08X}", i.addr).into())
                            .with("hex", format!("{:08X}", i.raw).into())
                            .with("mnemonic", i.mn.as_str().into())
                            .with("operands", i.operands.as_str().into()),
                    )
                })
                .collect();
            out.push_str(&dumps_indent(&Json::List(list), Some(2)));
            out.push('\n');
        } else {
            for i in &insns {
                out.push_str(&line(i));
                out.push('\n');
            }
        }
        Ok(out)
    };
    match run() {
        Ok(s) => {
            print!("{s}");
            0
        }
        Err(e) => {
            eprintln!("spu_disasm: error: {e}");
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ri10_word(op8: u32, i10: u32, ra: u32, rt: u32) -> u32 {
        (op8 << 24) | ((i10 & 0x3FF) << 14) | ((ra & 0x7F) << 7) | (rt & 0x7F)
    }

    /// `test_spu_disasm_ri10.py`: every RI10 form decodes, and the four `orbi` words of a
    /// real job (the case that was missing) give their fields.
    #[test]
    fn every_ri10_form_decodes() {
        let forms = [
            ("ori", 0x04),
            ("orhi", 0x05),
            ("orbi", 0x06),
            ("sfi", 0x0C),
            ("sfhi", 0x0D),
            ("andi", 0x14),
            ("andhi", 0x15),
            ("andbi", 0x16),
            ("ai", 0x1C),
            ("ahi", 0x1D),
            ("stqd", 0x24),
            ("lqd", 0x34),
            ("xori", 0x44),
            ("xorhi", 0x45),
            ("xorbi", 0x46),
            ("cgti", 0x4C),
            ("cgthi", 0x4D),
            ("cgtbi", 0x4E),
            ("hgti", 0x4F),
            ("clgti", 0x5C),
            ("clgthi", 0x5D),
            ("clgtbi", 0x5E),
            ("hlgti", 0x5F),
            ("mpyi", 0x74),
            ("mpyui", 0x75),
            ("ceqi", 0x7C),
            ("ceqhi", 0x7D),
            ("ceqbi", 0x7E),
            ("heqi", 0x7F),
        ];
        for (mn, op8) in forms {
            assert_eq!(decode(ri10_word(op8, 5, 24, 17), 0).mn.as_str(), mn);
        }
        for (word, want) in [
            (0x0600_4C11, "orbi $r17, $r24, 1"),
            (0x0602_0B0D, "orbi $r13, $r22, 8"),
            (0x0601_0B10, "orbi $r16, $r22, 4"),
            (0x0603_0B2A, "orbi $r42, $r22, 12"),
        ] {
            let i = decode(word, 0);
            assert_eq!(format!("{} {}", i.mn.as_str(), i.operands), want);
        }
    }

    #[test]
    fn operand_text_matches_python() {
        // il with a negative immediate, a backward relative branch, lqd with a negative
        // displacement, rdch of a named and an unnamed channel, a stop code and .word.
        let il = (0x081 << 23) | ((0xFFFC_u32 & 0xFFFF) << 7) | 0x11;
        assert_eq!(decode(il, 0).operands, "$r17, -4");
        let brz = (0x040 << 23) | (((-3i32 as u32) & 0xFFFF) << 7) | 7;
        assert_eq!(decode(brz, 0x10).operands, "$r7, 0x4");
        let lqd = ri10_word(0x34, (-2i32) as u32, 1, 3);
        assert_eq!(decode(lqd, 0).operands, "$r3, -0x20($r1)");
        assert_eq!(
            decode((0x00D << 21) | (29 << 7) | 4, 0).operands,
            "$r4, SPU_RdInMbox"
        );
        assert_eq!(
            decode((0x00D << 21) | (40 << 7) | 4, 0).operands,
            "$r4, ch40"
        );
        assert_eq!(decode(0x0000_2102, 0).operands, "0x2102");
        let w = decode(0x0100_0000, 0);
        assert_eq!((w.mn, w.operands.as_str()), (M::Word, "0x01000000"));
        assert_eq!(decode((0x002 << 21) | 0x0010_0000, 0).mn, M::Syncc);
    }
}
