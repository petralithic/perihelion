//! PPU lifter conformance, from ps3recomp's `tools/test_ppu_lift.py`.
//!
//! Tests the lifter's actual emissions: each case encodes a real instruction word, checks it
//! decodes to the mnemonic the case names (so an encoding mistake here fails as ENCODING and
//! never as a false lifter failure), asks the lifter for the C statement, and wraps every
//! statement in a generated C++ driver that runs it on edge-case register inputs and compares
//! the result with the `PowerISA` definition computed here. Two single-instruction semantics
//! bugs (`il` double sign-extension, `cntlzw(0)` undefined) were multi-session hunts that a
//! suite like this catches in milliseconds.
//!
//! Every case must reach the driver: one the decoder names differently or the lifter leaves
//! as a comment fails the test (the Python printed a note and dropped it).

mod common;

use perihelion_compiler::ppu::disasm::decode;
use perihelion_compiler::ppu::emit::HELPERS;
use perihelion_compiler::ppu::lift::translate::{In, Tr};
use perihelion_compiler::ppu::lift::{HEADER_PREAMBLE, SOURCE_PREAMBLE, Settings};
use std::fmt::Write as _;

const M64: u64 = u64::MAX;
const M32: u64 = 0xFFFF_FFFF;

// ---- instruction encoders -------------------------------------------------------------

const fn xo_form(xo: u32, rt: u32, ra: u32, rb: u32, oe: u32, rc: u32) -> u32 {
    (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (oe << 10) | (xo << 1) | rc
}
const fn x_logic(xo: u32, rs: u32, ra: u32, rb: u32) -> u32 {
    (31 << 26) | (rs << 21) | (ra << 16) | (rb << 11) | (xo << 1)
}
const fn d_form(op: u32, rt: u32, ra: u32, imm: i32) -> u32 {
    (op << 26) | (rt << 21) | (ra << 16) | (imm.cast_unsigned() & 0xFFFF)
}
const fn m_form(op: u32, rs: u32, ra: u32, sh: u32, mb: u32, me: u32) -> u32 {
    (op << 26) | (rs << 21) | (ra << 16) | (sh << 11) | (mb << 6) | (me << 1)
}
const fn md_form(xo3: u32, rs: u32, ra: u32, sh: u32, mbe: u32) -> u32 {
    (30 << 26)
        | (rs << 21)
        | (ra << 16)
        | ((sh & 31) << 11)
        | ((mbe & 31) << 6)
        | ((mbe >> 5) << 5)
        | (xo3 << 2)
        | ((sh >> 5) << 1)
}
const fn xs_sradi(rs: u32, ra: u32, sh: u32) -> u32 {
    (31 << 26) | (rs << 21) | (ra << 16) | ((sh & 31) << 11) | (413 << 2) | ((sh >> 5) << 1)
}
const fn cmp_form(xo: u32, bf: u32, l: u32, ra: u32, rb: u32) -> u32 {
    (31 << 26) | (bf << 23) | (l << 21) | (ra << 16) | (rb << 11) | (xo << 1)
}
const fn cmpi_form(op: u32, bf: u32, l: u32, ra: u32, imm: u32) -> u32 {
    (op << 26) | (bf << 23) | (l << 21) | (ra << 16) | (imm & 0xFFFF)
}
const fn vx_form(xo: u32, vd: u32, va: u32, vb: u32) -> u32 {
    (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | xo
}
const fn va_form(xo6: u32, vd: u32, va: u32, vb: u32, vc: u32) -> u32 {
    (4 << 26) | (vd << 21) | (va << 16) | (vb << 11) | (vc << 6) | xo6
}
const fn fp_x_form(xo: u32, bt: u32) -> u32 {
    (63 << 26) | (bt << 21) | (xo << 1)
}
const fn spr_form(xo: u32, rt: u32, spr: u32) -> u32 {
    let raw = ((spr & 0x1F) << 5) | ((spr >> 5) & 0x1F);
    (31 << 26) | (rt << 21) | (raw << 11) | (xo << 1)
}
const fn sync_form(l: u32) -> u32 {
    (31 << 26) | ((l & 3) << 21) | (598 << 1)
}
const EIEIO_WORD: u32 = (31 << 26) | (854 << 1);
const ISYNC_WORD: u32 = (19 << 26) | (150 << 1);

// ---- PowerISA reference semantics (independent of the lifter) -------------------------

#[allow(clippy::cast_possible_wrap, reason = "two's complement views")]
const fn s64(v: u64) -> i64 {
    v as i64
}
#[allow(clippy::cast_possible_truncation, reason = "the low word")]
const fn s32(v: u64) -> i64 {
    (v as u32).cast_signed() as i64
}
const fn sxw(v: u64) -> u64 {
    s32(v).cast_unsigned()
}
#[allow(clippy::cast_possible_truncation, reason = "carry out of a 64-bit sum")]
const fn carry(s: u128) -> (u64, Option<u64>) {
    (s as u64, Some((s >> 64) as u64))
}
const fn w(v: u64) -> u128 {
    v as u128
}

fn rotl32(v: u64, n: u32) -> u64 {
    #[allow(clippy::cast_possible_truncation, reason = "the low word")]
    u64::from((v as u32).rotate_left(n & 31))
}
const fn rotl64(v: u64, n: u32) -> u64 {
    v.rotate_left(n & 63)
}
const fn mask32(mb: u32, me: u32) -> u64 {
    let (hi, lo) = ((M32 >> mb), (M32 << (31 - me)) & M32);
    if mb <= me { hi & lo } else { hi | lo }
}
const fn mask64(mb: u32, me: u32) -> u64 {
    let (hi, lo) = (M64 >> mb, M64 << (63 - me));
    if mb <= me { hi & lo } else { hi | lo }
}
const fn cr_signed(a: i64, b: i64) -> u32 {
    if a < b {
        8
    } else if a > b {
        4
    } else {
        2
    }
}

/// `(result, carry)`, or `None` for an architecturally undefined result.
type Ref = Option<(u64, Option<u64>)>;

fn ref_xo(name: &str, a: u64, b: u64, ca: u64) -> Ref {
    Some(match name {
        "add" => (a.wrapping_add(b), None),
        "subf" => (b.wrapping_sub(a), None),
        "addc" => carry(w(a) + w(b)),
        "subfc" => carry(w(!a) + w(b) + 1),
        "adde" => carry(w(a) + w(b) + w(ca)),
        "subfe" => carry(w(!a) + w(b) + w(ca)),
        "mullw" => (s32(a).wrapping_mul(s32(b)).cast_unsigned(), None),
        "mulld" => (s64(a).wrapping_mul(s64(b)).cast_unsigned(), None),
        "mulhw" => (
            (s32(a).wrapping_mul(s32(b)) >> 32).cast_unsigned() & M32,
            None,
        ),
        "mulhwu" => (((a & M32) * (b & M32)) >> 32, None),
        #[allow(clippy::cast_possible_truncation, reason = "the high doubleword")]
        "mulhd" => (
            ((i128::from(s64(a)) * i128::from(s64(b))) >> 64) as u64,
            None,
        ),
        #[allow(clippy::cast_possible_truncation, reason = "the high doubleword")]
        "mulhdu" => (((w(a) * w(b)) >> 64) as u64, None),
        "addme" => carry(w(a) + w(M64) + w(ca)),
        "addze" => carry(w(a) + w(ca)),
        "subfme" => carry(w(!a) + w(M64) + w(ca)),
        "subfze" => carry(w(!a) + w(ca)),
        "divw" => {
            let (d, n) = (s32(a), s32(b));
            if n == 0 || (d == -(1 << 31) && n == -1) {
                return None;
            }
            ((d / n).cast_unsigned() & M32, None)
        }
        "divwu" => {
            let (d, n) = (a & M32, b & M32);
            if n == 0 {
                return None;
            }
            (d / n, None)
        }
        "divd" => {
            let (d, n) = (s64(a), s64(b));
            if n == 0 || (d == i64::MIN && n == -1) {
                return None;
            }
            ((d / n).cast_unsigned(), None)
        }
        "divdu" => {
            if b == 0 {
                return None;
            }
            (a / b, None)
        }
        _ => unreachable!("{name}"),
    })
}

fn ref_unary(name: &str, a: u64) -> u64 {
    match name {
        "extsb" => i64::from((a as u8).cast_signed()).cast_unsigned(),
        "extsh" => i64::from((a as u16).cast_signed()).cast_unsigned(),
        "extsw" => sxw(a),
        "cntlzw" => u64::from((a as u32).leading_zeros()),
        "cntlzd" => u64::from(a.leading_zeros()),
        _ => unreachable!("{name}"),
    }
}

fn ref_logic(op: &str, a: u64, b: u64) -> u64 {
    match op {
        "and" => a & b,
        "or" => a | b,
        "xor" => a ^ b,
        "nand" => !(a & b),
        "nor" => !(a | b),
        "andc" => a & !b,
        "orc" => a | !b,
        "eqv" => !(a ^ b),
        _ => unreachable!("{op}"),
    }
}

fn ref_shift(op: &str, a: u64, b: u64) -> u64 {
    match op {
        "slw" => {
            let n = b & 0x3F;
            if n & 0x20 != 0 {
                0
            } else {
                ((a & M32) << n) & M32
            }
        }
        "srw" => {
            let n = b & 0x3F;
            if n & 0x20 != 0 { 0 } else { (a & M32) >> n }
        }
        "sld" => {
            let n = b & 0x7F;
            if n & 0x40 != 0 { 0 } else { a << n }
        }
        "srd" => {
            let n = b & 0x7F;
            if n & 0x40 != 0 { 0 } else { a >> n }
        }
        _ => unreachable!("{op}"),
    }
}

fn ref_srawi(a: u64, sh: u32) -> (u64, u64) {
    let rs = s32(a);
    if sh == 0 {
        return (sxw(a), 0);
    }
    let out = (a & M32) & ((1 << sh) - 1);
    ((rs >> sh).cast_unsigned(), u64::from(rs < 0 && out != 0))
}
fn ref_sraw(a: u64, b: u64) -> (u64, u64) {
    let n = b & 0x3F;
    let rs = s32(a);
    if n == 0 {
        return (sxw(a), 0);
    }
    if n >= 32 {
        return ((rs >> 31).cast_unsigned(), u64::from(rs < 0));
    }
    let out = (a & M32) & ((1 << n) - 1);
    ((rs >> n).cast_unsigned(), u64::from(rs < 0 && out != 0))
}
fn ref_sradi(a: u64, sh: u32) -> (u64, u64) {
    let rs = s64(a);
    if sh == 0 {
        return (a, 0);
    }
    let out = a & ((1 << sh) - 1);
    ((rs >> sh).cast_unsigned(), u64::from(rs < 0 && out != 0))
}

// ---- cases ------------------------------------------------------------------------------

#[derive(Default)]
struct Case {
    name: String,
    word: u32,
    in_regs: Vec<(u32, u64)>,
    expects: Vec<(u32, u64, u64)>,
    in_ca: bool,
    exp_ca: Option<u64>,
    exp_cr: Option<(u32, u32)>,
    may_trap: bool,
    in_mem: Vec<(u32, Vec<u8>)>,
    exp_mem: Vec<(u32, Vec<u8>)>,
    in_fpr: Vec<(u32, u64)>,
    exp_fpr: Vec<(u32, u64)>,
}

const R: (u32, u32, u32) = (3, 4, 5);

fn e64() -> Vec<u64> {
    let mut v = vec![
        0,
        1,
        2,
        M64,
        0x7FFF_FFFF_FFFF_FFFF,
        0x8000_0000_0000_0000,
        0xFFFF_FFFF,
        0x8000_0000,
        0x7FFF_FFFF,
        0x1_0000_0000,
        0x1234_5678_9ABC_DEF0,
        0xFEDC_BA98_7654_3210,
    ];
    let mut rng = common::Rng::new(0x5941_4B5A);
    v.extend((0..4).map(|_| rng.next_u64()));
    v
}

fn pairs(e: &[u64], n: usize) -> Vec<(u64, u64)> {
    let mut ps: Vec<_> = (0..n)
        .map(|i| (e[i * 3 % e.len()], e[(i * 5 + 2) % e.len()]))
        .collect();
    ps.extend([
        (0, 0),
        (M64, 1),
        (0x7FFF_FFFF_FFFF_FFFF, 1),
        (0x8000_0000_0000_0000, M64),
        (0xFFFF_FFFF, 1),
        (0x8000_0000, 0x8000_0000),
    ]);
    ps
}

fn ca_str(ca: Option<u64>) -> String {
    ca.map_or_else(|| "None".into(), |c| c.to_string())
}

#[allow(clippy::too_many_lines, reason = "the case table")]
fn build_cases() -> Vec<Case> {
    let e = e64();
    let mut cases = Vec::new();
    let gpr = |name: String, word, in_regs: Vec<(u32, u64)>, expects| Case {
        name,
        word,
        in_regs,
        expects,
        ..Case::default()
    };

    // XO-form arithmetic and the carry family, then the OE forms (lifted like the plain
    // forms: this lifter tracks no XER[OV] or [SO] for any OE op; mulhw/mulhwu have no
    // architected OE form, and the reserved encoding must still not fall to the catch-all).
    let xo_ops = [
        ("add", 266),
        ("subf", 40),
        ("addc", 10),
        ("subfc", 8),
        ("adde", 138),
        ("subfe", 136),
        ("mullw", 235),
        ("mulld", 233),
        ("mulhw", 75),
        ("mulhwu", 11),
        ("mulhd", 73),
        ("mulhdu", 9),
    ];
    let oe_ops = [("adde", 138), ("subfe", 136), ("mulhw", 75), ("mulhwu", 11)];
    for (oe, ops) in [(0, &xo_ops[..]), (1, &oe_ops[..])] {
        for &(name, xo) in ops {
            let uses_ca = matches!(name, "adde" | "subfe");
            let sets_ca = matches!(name, "addc" | "subfc" | "adde" | "subfe");
            let mask = if name.starts_with("mulhw") { M32 } else { M64 };
            for (a, b) in pairs(&e, 6) {
                let cas: &[Option<u64>] = if uses_ca {
                    &[Some(0), Some(1)]
                } else {
                    &[None]
                };
                for &ca in cas {
                    let (v, cout) = ref_xo(name, a, b, ca.unwrap_or(0)).expect("defined");
                    let suffix = if oe == 1 { "o" } else { "" };
                    let mut c = gpr(
                        format!("{name}{suffix} a={a:#x} b={b:#x} ca={}", ca_str(ca)),
                        xo_form(xo, R.0, R.1, R.2, oe, 0),
                        vec![(R.1, a), (R.2, b)],
                        vec![(R.0, v, mask)],
                    );
                    c.in_ca = ca == Some(1);
                    c.exp_ca = if sets_ca { cout } else { None };
                    cases.push(c);
                }
            }
        }
    }

    for (name, xo) in [
        ("addme", 234),
        ("addze", 202),
        ("subfme", 232),
        ("subfze", 200),
    ] {
        for &a in &e[..8] {
            for ca in [0, 1] {
                let (v, cout) = ref_xo(name, a, 0, ca).expect("defined");
                let mut c = gpr(
                    format!("{name} a={a:#x} ca={ca}"),
                    xo_form(xo, R.0, R.1, 0, 0, 0),
                    vec![(R.1, a)],
                    vec![(R.0, v, M64)],
                );
                c.in_ca = ca == 1;
                c.exp_ca = cout;
                cases.push(c);
            }
        }
    }

    for a in [0, 1, M64, 0x8000_0000_0000_0000] {
        cases.push(gpr(
            format!("neg a={a:#x}"),
            xo_form(104, R.0, R.1, 0, 0, 0),
            vec![(R.1, a)],
            vec![(R.0, a.wrapping_neg(), M64)],
        ));
    }

    // Divides: defined results, and undefined ones as no-crash probes.
    for (name, xo, m) in [
        ("divw", 491, M32),
        ("divwu", 459, M32),
        ("divd", 489, M64),
        ("divdu", 457, M64),
    ] {
        for (a, b) in [
            (100, 7),
            (M64, 3),
            (0x8000_0000, 0xFFFF_FFFF),
            (0x7FFF_FFFF, 2),
            (5, M64),
        ] {
            if let Some((v, _)) = ref_xo(name, a, b, 0) {
                cases.push(gpr(
                    format!("{name} a={a:#x} b={b:#x}"),
                    xo_form(xo, R.0, R.1, R.2, 0, 0),
                    vec![(R.1, a), (R.2, b)],
                    vec![(R.0, v, m)],
                ));
            }
        }
        for (a, b) in [(1, 0), (0x8000_0000_0000_0000, M64), (0x8000_0000, M64)] {
            let mut c = gpr(
                format!("{name} UNDEF a={a:#x} b={b:#x}"),
                xo_form(xo, R.0, R.1, R.2, 0, 0),
                vec![(R.1, a), (R.2, b)],
                vec![],
            );
            c.may_trap = true;
            cases.push(c);
        }
    }

    // X-form logicals, extends and counts.
    for (name, xo) in [
        ("and", 28),
        ("or", 444),
        ("xor", 316),
        ("nand", 476),
        ("nor", 124),
        ("andc", 60),
        ("orc", 412),
        ("eqv", 284),
    ] {
        for (a, b) in pairs(&e, 3) {
            cases.push(gpr(
                format!("{name} a={a:#x} b={b:#x}"),
                x_logic(xo, R.0, R.1, R.2),
                vec![(R.0, a), (R.2, b)],
                vec![(R.1, ref_logic(name, a, b), M64)],
            ));
        }
    }
    for (name, xo) in [
        ("extsb", 954),
        ("extsh", 922),
        ("extsw", 986),
        ("cntlzw", 26),
        ("cntlzd", 58),
    ] {
        for a in [
            0,
            1,
            0x80,
            0x7F,
            0xFF,
            0x8000,
            0xFFFF,
            0x8000_0000,
            M32,
            0x8000_0000_0000_0000,
            M64,
            0x4000_0000,
            0x1_0000_0000,
        ] {
            cases.push(gpr(
                format!("{name} a={a:#x}"),
                x_logic(xo, R.0, R.1, 0),
                vec![(R.0, a)],
                vec![(R.1, ref_unary(name, a), M64)],
            ));
        }
    }

    // Shifts.
    for (name, xo) in [("slw", 24), ("srw", 536), ("sld", 27), ("srd", 539)] {
        for a in [0x1, 0x8000_0000, M32, 0x8000_0000_0000_0000, M64] {
            for n in [0, 1, 31, 32, 33, 63, 64] {
                cases.push(gpr(
                    format!("{name} a={a:#x} n={n}"),
                    x_logic(xo, R.0, R.1, R.2),
                    vec![(R.0, a), (R.2, n)],
                    vec![(R.1, ref_shift(name, a, n), M64)],
                ));
            }
        }
    }
    for a in [
        0x1,
        0x8000_0000,
        0xFFFF_FFFF,
        0x8000_0001,
        0x7FFF_FFFF,
        0xFFFF_FFFF_8000_0000,
    ] {
        for sh in [0, 1, 4, 31] {
            let (v, ca) = ref_srawi(a, sh);
            let mut c = gpr(
                format!("srawi a={a:#x} sh={sh}"),
                (31 << 26) | (R.0 << 21) | (R.1 << 16) | (sh << 11) | (824 << 1),
                vec![(R.0, a)],
                vec![(R.1, v, M64)],
            );
            c.exp_ca = Some(ca);
            cases.push(c);
        }
        for n in [0, 1, 31, 32, 40] {
            let (v, ca) = ref_sraw(a, n);
            let mut c = gpr(
                format!("sraw a={a:#x} n={n}"),
                x_logic(792, R.0, R.1, R.2),
                vec![(R.0, a), (R.2, n)],
                vec![(R.1, v, M64)],
            );
            c.exp_ca = Some(ca);
            cases.push(c);
        }
    }
    for a in [0x1, 0x8000_0000_0000_0000, M64, 0x8000_0000_0000_0001] {
        for sh in [0, 1, 32, 63] {
            let (v, ca) = ref_sradi(a, sh);
            let mut c = gpr(
                format!("sradi a={a:#x} sh={sh}"),
                xs_sradi(R.0, R.1, sh),
                vec![(R.0, a)],
                vec![(R.1, v, M64)],
            );
            c.exp_ca = Some(ca);
            cases.push(c);
        }
    }

    // Rotates, including mb > me wraps.
    for a in [0x1234_5678, 0x8000_0001, M32, 0xFEDC_BA98_7654_3210] {
        for (sh, mb, me) in [
            (0, 0, 31),
            (1, 0, 31),
            (13, 5, 20),
            (16, 16, 31),
            (4, 28, 3),
            (31, 31, 0),
            (0, 31, 31),
        ] {
            cases.push(gpr(
                format!("rlwinm a={a:#x} sh={sh} mb={mb} me={me}"),
                m_form(21, R.0, R.1, sh, mb, me),
                vec![(R.0, a)],
                vec![(R.1, rotl32(a, sh) & mask32(mb, me), M32)],
            ));
            let r0: u64 = 0xAAAA_AAAA_BBBB_BBBB;
            let m = mask32(mb, me);
            cases.push(gpr(
                format!("rlwimi a={a:#x} sh={sh} mb={mb} me={me}"),
                m_form(20, R.0, R.1, sh, mb, me),
                vec![(R.0, a), (R.1, r0)],
                vec![(R.1, ((rotl32(a, sh) & m) | (r0 & M32 & !m)) & M32, M32)],
            ));
        }
    }
    for a in [0x1234_5678_9ABC_DEF0, 0x8000_0000_0000_0001, M64] {
        for (sh, mbe) in [
            (0, 0),
            (0, 63),
            (1, 0),
            (17, 5),
            (32, 31),
            (63, 1),
            (40, 63),
        ] {
            cases.push(gpr(
                format!("rldicl a={a:#x} sh={sh} mb={mbe}"),
                md_form(0, R.0, R.1, sh, mbe),
                vec![(R.0, a)],
                vec![(R.1, rotl64(a, sh) & mask64(mbe, 63), M64)],
            ));
            cases.push(gpr(
                format!("rldicr a={a:#x} sh={sh} me={mbe}"),
                md_form(1, R.0, R.1, sh, mbe),
                vec![(R.0, a)],
                vec![(R.1, rotl64(a, sh) & mask64(0, mbe), M64)],
            ));
        }
        for (sh, mb) in [(8, 4), (0, 0), (32, 16)] {
            if mb <= 63 - sh {
                let r0: u64 = 0xCCCC_CCCC_DDDD_DDDD;
                let m = mask64(mb, 63 - sh);
                cases.push(gpr(
                    format!("rldimi a={a:#x} sh={sh} mb={mb}"),
                    md_form(3, R.0, R.1, sh, mb),
                    vec![(R.0, a), (R.1, r0)],
                    vec![(R.1, (rotl64(a, sh) & m) | (r0 & !m), M64)],
                ));
            }
        }
    }

    // D-form immediates (the negative-immediate class).
    for a in [0, 5, M64, 0x7FFF_FFFF_FFFF_FFFF] {
        for imm in [0i32, 1, -1, -4, 0x7FFF, -0x8000] {
            let i = i64::from(imm).cast_unsigned();
            cases.push(gpr(
                format!("addi a={a:#x} imm={imm}"),
                d_form(14, R.0, R.1, imm),
                vec![(R.1, a)],
                vec![(R.0, a.wrapping_add(i), M64)],
            ));
            cases.push(gpr(
                format!("addis a={a:#x} imm={imm}"),
                d_form(15, R.0, R.1, imm),
                vec![(R.1, a)],
                vec![(R.0, a.wrapping_add(i << 16), M64)],
            ));
            let (v, ca) = carry(w(a) + w(i));
            let mut c = gpr(
                format!("addic a={a:#x} imm={imm}"),
                d_form(12, R.0, R.1, imm),
                vec![(R.1, a)],
                vec![(R.0, v, M64)],
            );
            c.exp_ca = ca;
            cases.push(c);
            let (v, ca) = carry(w(!a) + w(i) + 1);
            let mut c = gpr(
                format!("subfic a={a:#x} imm={imm}"),
                d_form(8, R.0, R.1, imm),
                vec![(R.1, a)],
                vec![(R.0, v, M64)],
            );
            c.exp_ca = ca;
            cases.push(c);
            cases.push(gpr(
                format!("mulli a={a:#x} imm={imm}"),
                d_form(7, R.0, R.1, imm),
                vec![(R.1, a)],
                vec![(
                    R.0,
                    s64(a).wrapping_mul(i64::from(imm)).cast_unsigned(),
                    M64,
                )],
            ));
        }
    }

    // Compares: CR field placement in cr0 and cr7.
    for (a, b) in [
        (0, 0),
        (1, 2),
        (2, 1),
        (M64, 1),
        (0x8000_0000, 0x7FFF_FFFF),
        (0xFFFF_FFFF_8000_0000, 0x7FFF_FFFF),
    ] {
        let cmp = |name: String, word, nib| Case {
            name,
            word,
            in_regs: vec![(R.1, a), (R.2, b)],
            exp_cr: Some(nib),
            ..Case::default()
        };
        for bf in [0, 7] {
            let shift = 28 - bf * 4;
            cases.push(cmp(
                format!("cmpd bf={bf} a={a:#x} b={b:#x}"),
                cmp_form(0, bf, 1, R.1, R.2),
                (cr_signed(s64(a), s64(b)), shift),
            ));
            cases.push(cmp(
                format!("cmpw bf={bf} a={a:#x} b={b:#x}"),
                cmp_form(0, bf, 0, R.1, R.2),
                (cr_signed(s32(a), s32(b)), shift),
            ));
            cases.push(cmp(
                format!("cmpld bf={bf} a={a:#x} b={b:#x}"),
                cmp_form(32, bf, 1, R.1, R.2),
                (unsigned_nib(a, b, M64), shift),
            ));
            cases.push(cmp(
                format!("cmplw bf={bf} a={a:#x} b={b:#x}"),
                cmp_form(32, bf, 0, R.1, R.2),
                (unsigned_nib(a, b, M32), shift),
            ));
        }
        cases.push(cmp(
            format!("cmpdi a={a:#x}"),
            cmpi_form(11, 0, 1, R.1, 1),
            (cr_signed(s64(a), 1), 28),
        ));
        cases.push(cmp(
            format!("cmpwi a={a:#x}"),
            cmpi_form(11, 0, 0, R.1, 1),
            (cr_signed(s32(a), 1), 28),
        ));
    }

    // Rc=1 records CR0.
    for (a, b) in [(1, 1), (0, 0), (M64, 1), (0x8000_0000_0000_0000, 0)] {
        let v = a.wrapping_add(b);
        let mut c = gpr(
            format!("add. a={a:#x} b={b:#x}"),
            xo_form(266, R.0, R.1, R.2, 0, 1),
            vec![(R.1, a), (R.2, b)],
            vec![(R.0, v, M64)],
        );
        c.exp_cr = Some((cr_signed(s64(v), 0), 28));
        cases.push(c);
    }

    // FP D-form load/store with update writes EA back to RA (PowerISA v2.03 p.129-133).
    let pi = std::f64::consts::PI.to_bits();
    let two_half = 2.5f64.to_bits();
    let two_half_f = 2.5f32.to_be_bytes().to_vec();
    cases.push(Case {
        name: "lfsu loaded single widened and ra writeback".into(),
        word: d_form(49, 7, 3, 0x10),
        in_regs: vec![(3, 0x4000)],
        expects: vec![(3, 0x4010, M64)],
        in_mem: vec![(0x4010, two_half_f.clone())],
        exp_fpr: vec![(7, two_half)],
        ..Case::default()
    });
    cases.push(Case {
        name: "lfdu loaded double and ra writeback".into(),
        word: d_form(51, 8, 4, 0x40),
        in_regs: vec![(4, 0x5000)],
        expects: vec![(4, 0x5040, M64)],
        in_mem: vec![(0x5040, pi.to_be_bytes().to_vec())],
        exp_fpr: vec![(8, pi)],
        ..Case::default()
    });
    cases.push(Case {
        name: "stfsu stored float and ra writeback".into(),
        word: d_form(53, 9, 5, 0x30),
        in_regs: vec![(5, 0x6000)],
        expects: vec![(5, 0x6030, M64)],
        in_fpr: vec![(9, two_half)],
        exp_mem: vec![(0x6030, two_half_f)],
        ..Case::default()
    });
    cases.push(Case {
        name: "stfdu stored double and ra writeback".into(),
        word: d_form(55, 11, 12, 0x20),
        in_regs: vec![(12, 0x8000)],
        expects: vec![(12, 0x8020, M64)],
        in_fpr: vec![(11, pi)],
        exp_mem: vec![(0x8020, pi.to_be_bytes().to_vec())],
        ..Case::default()
    });
    cases.push(Case {
        name: "lfd non-update leaves ra untouched".into(),
        word: d_form(50, 10, 6, 0x20),
        in_regs: vec![(6, 0x7000)],
        expects: vec![(6, 0x7000, M64)],
        in_mem: vec![(0x7020, pi.to_be_bytes().to_vec())],
        exp_fpr: vec![(10, pi)],
        ..Case::default()
    });

    // Barriers: one thread can't see what a fence orders, but it can see that the fence
    // compiles beside the lifted code, runs, and leaves every architected register alone.
    for (nm, word) in BARRIERS.iter().map(|&(w, m, _)| (m, w)) {
        cases.push(Case {
            name: format!("{nm} leaves gprs, ca and cr alone"),
            word,
            in_regs: vec![(3, 0x0123_4567_89AB_CDEF), (4, M64), (5, 0)],
            expects: vec![(3, 0x0123_4567_89AB_CDEF, M64), (4, M64, M64), (5, 0, M64)],
            in_ca: true,
            exp_ca: Some(1),
            exp_cr: Some((0, 28)),
            ..Case::default()
        });
    }
    cases
}

const fn unsigned_nib(a: u64, b: u64, m: u64) -> u32 {
    let (a, b) = (a & m, b & m);
    if a < b {
        8
    } else if a > b {
        4
    } else {
        2
    }
}

// ---- vector cases -----------------------------------------------------------------------

struct VCase {
    name: &'static str,
    word: u32,
    vb: (u32, Vec<u8>),
    vd: (u32, Vec<u8>),
    va: Option<(u32, Vec<u8>)>,
    vc: Option<(u32, Vec<u8>)>,
}

fn be_w(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_be_bytes()).collect()
}
fn be_h(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_be_bytes()).collect()
}
fn be_f(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_be_bytes()).collect()
}
/// Signed lanes of `n` bytes from big-endian `src`, sign-extended and re-packed at `2n`.
fn unpack(src: &[u8], n: usize) -> Vec<u8> {
    src.chunks(n)
        .flat_map(|c| {
            let v = if n == 2 {
                i32::from(i16::from_be_bytes([c[0], c[1]]))
            } else {
                i32::from(c[0].cast_signed())
            };
            if n == 2 {
                v.to_be_bytes().to_vec()
            } else {
                #[allow(clippy::cast_possible_truncation, reason = "a sign-extended byte")]
                (v as i16).to_be_bytes().to_vec()
            }
        })
        .collect()
}

#[allow(clippy::too_many_lines, reason = "the case table")]
fn build_vcases() -> Vec<VCase> {
    let (vd, vb) = (2, 5);
    let mut out = Vec::new();
    let h_mix: Vec<u8> = [1i16, -1, 0x7FFF, -0x8000, 0, -2, 100, -100]
        .iter()
        .flat_map(|x| x.to_be_bytes())
        .collect();
    let b_mix = vec![
        1, 0xFF, 0x7F, 0x80, 0, 2, 0xFE, 3, 0x81, 0x01, 0x7E, 0x00, 0xFF, 0x02, 0x80, 0x10,
    ];
    let pos: Vec<u8> = (1..=16).collect();
    let unpacks: [(&str, Vec<u8>, &str, Vec<u8>); 3] = [
        ("pos", pos.clone(), "pos", pos),
        ("neg", [0xFF, 0x80].repeat(8), "neg", vec![0x80; 16]),
        ("mix", h_mix, "mix", b_mix),
    ];
    let names: [[&'static str; 4]; 3] = [
        ["vupkhsh pos", "vupklsh pos", "vupkhsb pos", "vupklsb pos"],
        ["vupkhsh neg", "vupklsh neg", "vupkhsb neg", "vupklsb neg"],
        ["vupkhsh mix", "vupklsh mix", "vupkhsb mix", "vupklsb mix"],
    ];
    for ((_, h, _, b), n) in unpacks.into_iter().zip(names) {
        for (name, xo, src, width, half) in [
            (n[0], 590, &h, 2, 0..8),
            (n[1], 718, &h, 2, 8..16),
            (n[2], 526, &b, 1, 0..8),
            (n[3], 654, &b, 1, 8..16),
        ] {
            out.push(VCase {
                name,
                word: vx_form(xo, vd, 0, vb),
                vb: (vb, src.clone()),
                vd: (vd, unpack(&src[half], width)),
                va: None,
                vc: None,
            });
        }
    }

    // Per-lane byte order: each pair gives different results on a native-cast (wrong)
    // lowering and a big-endian (right) one, except the splats, kept as controls.
    let nan = f32::from_bits(0x7FC0_0000);
    let mut v = |name, word, vb: Vec<u8>, vd: Vec<u8>, va: Option<Vec<u8>>, vc: Option<Vec<u8>>| {
        out.push(VCase {
            name,
            word,
            vb: (if name.starts_with("vsplt") { 5 } else { 1 }, vb),
            vd: (2, vd),
            va: va.map(|b| (0, b)),
            vc: vc.map(|b| (3, b)),
        });
    };
    v(
        "vcmpgtsw mixed",
        vx_form(902, 2, 0, 1),
        be_w(&[2, 10, 1, 7]),
        be_w(&[0xFFFF_FFFF, 0, 0, 0]),
        Some(be_w(&[256, 10, 0, 7])),
        None,
    );
    v(
        "vcmpgtsh mixed",
        vx_form(838, 2, 0, 1),
        be_h(&[2, 10, 1, 7, 5, 5, 5, 5]),
        be_h(&[0xFFFF, 0, 0, 0, 0, 0, 0, 0]),
        Some(be_h(&[256, 10, 0, 7, 5, 5, 5, 5])),
        None,
    );
    v(
        "vadduwm canary",
        vx_form(128, 2, 0, 1),
        be_w(&[0x01, 0x100, 1, 0]),
        be_w(&[0x100, 0x200, 0, 0]),
        Some(be_w(&[0xFF, 0x100, 0xFFFF_FFFF, 0])),
        None,
    );
    v(
        "vmaddfp canary",
        va_form(46, 2, 0, 1, 3),
        be_f(&[1.0; 4]),
        be_f(&[7.0; 4]),
        Some(be_f(&[2.0; 4])),
        Some(be_f(&[3.0; 4])),
    );
    v(
        "vspltw w=1 canary",
        vx_form(652, 2, 1, 5),
        be_w(&[0x1234_5678, 0x9ABC_DEF0, 0x1111_1111, 0x2222_2222]),
        be_w(&[0x9ABC_DEF0; 4]),
        None,
        None,
    );
    v(
        "vsplth w=3 canary",
        vx_form(588, 2, 3, 5),
        be_h(&[
            0x1234, 0x5678, 0x9ABC, 0xDEF0, 0x1111, 0x2222, 0x3333, 0x4444,
        ]),
        be_h(&[0xDEF0; 8]),
        None,
        None,
    );
    // vmaxfp/vminfp: NaN propagates; max prefers +0, min prefers -0.
    v(
        "vmaxfp canary",
        vx_form(1034, 2, 0, 1),
        be_f(&[2.0, -2.0, 5.0, -0.0]),
        be_f(&[2.0, -1.0, nan, 0.0]),
        Some(be_f(&[1.0, -1.0, nan, 0.0])),
        None,
    );
    v(
        "vminfp canary",
        vx_form(1098, 2, 0, 1),
        be_f(&[2.0, -2.0, nan, -0.0]),
        be_f(&[1.0, -2.0, nan, -0.0]),
        Some(be_f(&[1.0, -1.0, 5.0, 0.0])),
        None,
    );
    // vrfin rounds ties to even; vrfiz truncates.
    v(
        "vrfin",
        vx_form(522, 2, 0, 1),
        be_f(&[1.5, 2.5, -1.5, 2.4]),
        be_f(&[2.0, 2.0, -2.0, 2.0]),
        None,
        None,
    );
    v(
        "vrfiz",
        vx_form(586, 2, 0, 1),
        be_f(&[1.5, 2.5, -1.5, -2.7]),
        be_f(&[1.0, 2.0, -1.0, -2.0]),
        None,
        None,
    );
    // vcmpbfp: lane 0 in bounds, 1 above, 2 below, 3 NaN (both).
    v(
        "vcmpbfp",
        vx_form(966, 2, 0, 1),
        be_f(&[2.0; 4]),
        be_w(&[0, 0x8000_0000, 0x4000_0000, 0xC000_0000]),
        Some(be_f(&[1.0, 3.0, -3.0, nan])),
        None,
    );
    out
}

// ---- the lifter --------------------------------------------------------------------------

/// The decoded mnemonic, operands and the lifter's statement for `word`.
fn lift(word: u32, addr: u32) -> (String, String, String) {
    let s = Settings::default();
    let insn = decode(word, addr);
    let mut tr = Tr {
        s: &s,
        start: 0,
        end: 0x10000,
        calls: Vec::new(),
        call_targets: Vec::new(),
        branch_targets: Vec::new(),
    };
    let code = tr.translate(&In::new(addr, word, &insn.mnem, &insn.ops));
    (insn.mnem.to_string(), insn.ops.to_string(), code)
}

const BARRIERS: [(u32, &str, &str); 5] = [
    (sync_form(0), "sync", "PPU_FENCE(seq_cst)"),
    (sync_form(1), "lwsync", "PPU_FENCE(acq_rel)"),
    (sync_form(2), "ptesync", "PPU_FENCE(seq_cst)"),
    (EIEIO_WORD, "eieio", "PPU_FENCE(release)"),
    (ISYNC_WORD, "isync", "PPU_FENCE(acquire)"),
];

/// FPSCR bit ops and the VRSAVE moves decode and lift to the context's model.
#[test]
fn fpscr_and_vrsave_lift() {
    for (label, word, mn, operand, code_has) in [
        (
            "mtfsb0",
            fp_x_form(70, 5),
            "mtfsb0",
            None,
            "ppu_mtfsb(ctx, 5, 0)",
        ),
        (
            "mtfsb1",
            fp_x_form(38, 5),
            "mtfsb1",
            None,
            "ppu_mtfsb(ctx, 5, 1)",
        ),
        (
            "mtfsfi",
            fp_x_form(134, 5),
            "mtfsfi",
            None,
            "ppu_mtfsf(ctx, 0x40u, 0x00000000u)",
        ),
        (
            "mfspr VRSAVE",
            spr_form(339, 3, 256),
            "mfspr",
            Some("VRSAVE"),
            "ctx->gpr[3] = ctx->vrsave",
        ),
        (
            "mtspr VRSAVE",
            spr_form(467, 3, 256),
            "mtspr",
            Some("VRSAVE"),
            "ctx->vrsave = (uint32_t)ctx->gpr[3]",
        ),
    ] {
        let (got, ops, code) = lift(word, 0x30000);
        assert_eq!(got.trim_end_matches('.'), mn, "{label}: {got} {ops}");
        if let Some(o) = operand {
            assert!(ops.contains(o), "{label}: operands {ops:?}");
        }
        assert!(!code.starts_with("/* TODO"), "{label}: {code}");
        assert!(code.contains(code_has), "{label}: {code}");
    }
}

/// Each barrier decodes apart from the others and lowers to its fence; the header carries the
/// macro in both spellings (the split output is C++, the single file and smoke title C).
#[test]
fn barriers_lower_to_fences() {
    for (word, mn, fence) in BARRIERS {
        let (got, _, code) = lift(word, 0x30000);
        assert_eq!(got, mn, "{word:#010x}");
        assert!(
            code.contains(fence),
            "{mn} lifted to {code:?}: a barrier that lowers to nothing is the bug this checks"
        );
    }
    for want in [
        "define PPU_FENCE(o)",
        "std::atomic_thread_fence",
        "atomic_thread_fence(memory_order_##o)",
        "<atomic>",
        "<stdatomic.h>",
    ] {
        assert!(
            HEADER_PREAMBLE.contains(want),
            "header preamble lacks {want:?}"
        );
    }
}

/// `HEADER_PREAMBLE`'s text from the line starting `from` up to the one starting `to`.
fn header_section(from: &str, to: &str) -> &'static str {
    let a = HEADER_PREAMBLE.find(from).expect(from);
    let b = a + HEADER_PREAMBLE[a..].find(to).expect(to);
    &HEADER_PREAMBLE[a..b]
}

fn carr(b: &[u8]) -> String {
    b.iter()
        .map(|x| format!("0x{x:02X}"))
        .collect::<Vec<_>>()
        .join(", ")
}

const DRIVER_HEAD: &str = r#"
static int g_fail = 0, g_pass = 0;
static ppu_context g_ctx;
static void check_reg(const char* name, int reg, uint64_t got, uint64_t want, uint64_t mask) {
    if ((got & mask) != (want & mask)) {
        printf("FAIL %s: r%d = 0x%016llX want 0x%016llX (mask 0x%016llX)\n",
               name, reg, (unsigned long long)got, (unsigned long long)want, (unsigned long long)mask);
        g_fail++;
    } else g_pass++;
}
static void check_ca(const char* name, uint32_t xer, int want) {
    int got = (xer >> 29) & 1;
    if (got != want) { printf("FAIL %s: XER[CA] = %d want %d\n", name, got, want); g_fail++; }
    else g_pass++;
}
static void check_cr(const char* name, uint32_t cr, int nib, int shift) {
    int got = (cr >> shift) & 0xF;
    /* LT/GT/EQ only (the top 3 bits of the nibble); SO is not asserted */
    if ((got & 0xE) != (nib & 0xE)) { printf("FAIL %s: CR nibble@%d = %X want %X\n", name, shift, got, nib); g_fail++; }
    else g_pass++;
}
static void check_vr(const char* name, const uint8_t* got, const uint8_t* want) {
    if (memcmp(got, want, 16) != 0) {
        printf("FAIL %s: vr =", name);
        for (int i = 0; i < 16; i++) printf(" %02X", got[i]);
        printf(" want");
        for (int i = 0; i < 16; i++) printf(" %02X", want[i]);
        printf("\n");
        g_fail++;
    } else g_pass++;
}
static void check_mem(const char* name, uint64_t addr, const uint8_t* got, const uint8_t* want, int n) {
    for (int i = 0; i < n; i++)
        if (got[i] != want[i]) {
            printf("FAIL %s: mem[0x%llX] byte %d = 0x%02X want 0x%02X\n",
                   name, (unsigned long long)addr, i, got[i], want[i]);
            g_fail++;
            return;
        }
    g_pass++;
}
static void check_fpr(const char* name, int reg, uint64_t got, uint64_t want) {
    if (got != want) {
        printf("FAIL %s: f%d raw bits = 0x%016llX want 0x%016llX\n",
               name, reg, (unsigned long long)got, (unsigned long long)want);
        g_fail++;
    } else g_pass++;
}
/* Guest memory: a 64 KiB page the EAs are masked into, with the raw, vector and dcbz
 * accessors the header preamble would give over it. */
#include <stdlib.h>
static uint8_t g_vm_stub[65536];
extern "C" { uint8_t* vm_base = g_vm_stub; }
#define VMOFF(a) ((uint32_t)(a) & 0xFFFFu)
template <class T> static inline T vm_raw_ld_(uint64_t ea) { T v; memcpy(&v, g_vm_stub + VMOFF(ea), sizeof(T)); return v; }
#define VM_RAW_LD(T, ea) vm_raw_ld_<T>(ea)
#define VM_RAW_ST(T, ea, val) do { T _v = (val); memcpy(g_vm_stub + VMOFF(ea), &_v, sizeof(T)); } while (0)
static inline void vm_raw_ld16(void* dst, uint64_t ea) { memcpy(dst, g_vm_stub + VMOFF(ea), 16); }
static inline void vm_raw_st16(uint64_t ea, const void* src) { memcpy(g_vm_stub + VMOFF(ea), src, 16); }
static inline void ppu_vld(void* dst, uint32_t ea, uint32_t n) { memcpy(dst, g_vm_stub + VMOFF(ea), n); }
static inline void ppu_vst(uint32_t ea, const void* src, uint32_t n) { memcpy(g_vm_stub + VMOFF(ea), src, n); }
static inline void ppu_vzero(uint32_t ea, uint32_t n) { memset(g_vm_stub + VMOFF(ea), 0, n); }
/* A may_trap case proves lifted code does not fault (divw by zero must lower to a defined
 * result): catch the signal and siglongjmp back so the rest still report. */
#include <setjmp.h>
#include <signal.h>
static sigjmp_buf g_conf_jmp;
static volatile sig_atomic_t g_conf_armed = 0;
static void conf_trap_handler(int sig) {
    (void)sig;
    if (g_conf_armed) { g_conf_armed = 0; siglongjmp(g_conf_jmp, 1); }
    abort();
}
#define CONF_TRY                                                          \
     { struct sigaction _sa, _ofpe, _osegv, _oill;                        \
       _sa.sa_handler = conf_trap_handler;                                \
       sigemptyset(&_sa.sa_mask); _sa.sa_flags = 0;                       \
       sigaction(SIGFPE,  &_sa, &_ofpe);                                  \
       sigaction(SIGSEGV, &_sa, &_osegv);                                 \
       sigaction(SIGILL,  &_sa, &_oill);                                  \
       g_conf_armed = 1;                                                  \
       if (sigsetjmp(g_conf_jmp, 1) == 0) {
#define CONF_EXCEPT  } else {
#define CONF_ENDTRY                                                       \
       }                                                                  \
       g_conf_armed = 0;                                                  \
       sigaction(SIGFPE,  &_ofpe,  0);                                    \
       sigaction(SIGSEGV, &_osegv, 0);                                    \
       sigaction(SIGILL,  &_oill,  0); }
extern "C" uint32_t vm_read32(uint64_t a) { uint32_t v; memcpy(&v, g_vm_stub + VMOFF(a), 4); return __builtin_bswap32(v); }
extern "C" void vm_write32(uint64_t a, uint32_t v) { v = __builtin_bswap32(v); memcpy(g_vm_stub + VMOFF(a), &v, 4); }
extern "C" uint64_t vm_read64(uint64_t a) { uint64_t v; memcpy(&v, g_vm_stub + VMOFF(a), 8); return __builtin_bswap64(v); }
extern "C" void vm_write64(uint64_t a, uint64_t v) { v = __builtin_bswap64(v); memcpy(g_vm_stub + VMOFF(a), &v, 8); }
"#;

/// The C++ driver over every case, and how many cases it holds. Panics on a case that does
/// not decode as named or that the lifter leaves unhandled.
#[allow(
    clippy::too_many_lines,
    reason = "one generator, as the Python's emit_c"
)]
fn driver() -> (String, usize) {
    // The driver includes the runtime's ppu_context.h rather than a generated header (it has
    // its own memory), so the header's SO and fence sections come in from the lifter's text:
    // the fence can't be spelt differently from the code under test.
    let pre = SOURCE_PREAMBLE.replace(
        "#include \"ppu_recomp.h\"",
        &format!(
            "#include \"ppu_context.h\"\n#include <stdint.h>\n{}{}",
            header_section("/* Guest memory barriers", "/* 128-bit vector register"),
            header_section("/* XER[SO] as compares", "/* Lifted functions take")
        ),
    );
    let mut out = String::from(
        "/* Generated by crates/compiler/tests/ppu_conformance.rs. */\n#define PPU_NO_INLINE_LOADS\n",
    );
    out.push_str(&pre);
    out.push_str(HELPERS);
    out.push_str(DRIVER_HEAD);
    out.push_str("int main(void) {\n    ppu_context* ctx = &g_ctx;\n");
    let mut bad = Vec::new();
    let mut n = 0;
    for (i, c) in (0u32..).zip(build_cases()) {
        let (mn, ops, code) = lift(c.word, 0x10000 + i * 4);
        let want = c.name.split(' ').next().unwrap_or("").trim_end_matches('.');
        if mn.trim_end_matches('.') != want {
            bad.push(format!(
                "ENCODING {:?}: decoded as {mn} {ops} (word {:#010x})",
                c.name, c.word
            ));
            continue;
        }
        if code.starts_with("/*") {
            bad.push(format!("UNHANDLED {:?}: {code}", c.name));
            continue;
        }
        n += 1;
        let nm = c.name.replace('"', "'");
        let _ = writeln!(out, "    {{ /* case {i}: {nm} | {mn} {ops} */");
        out.push_str("      memset(ctx, 0, sizeof(*ctx));\n");
        if !c.in_mem.is_empty() || !c.exp_mem.is_empty() {
            out.push_str("      memset(g_vm_stub, 0, sizeof(g_vm_stub));\n");
        }
        for (r, v) in &c.in_regs {
            let _ = writeln!(out, "      ctx->gpr[{r}] = 0x{v:016X}ULL;");
        }
        if c.in_ca {
            out.push_str("      ctx->xer |= (1u << 29);\n");
        }
        for (a, b) in &c.in_mem {
            let _ = writeln!(
                out,
                "      {{ static const uint8_t _m[{}] = {{ {} }}; memcpy(g_vm_stub + VMOFF(0x{a:X}), _m, {}); }}",
                b.len(),
                carr(b),
                b.len()
            );
        }
        for (r, bits) in &c.in_fpr {
            let _ = writeln!(
                out,
                "      {{ uint64_t _b = 0x{bits:016X}ULL; memcpy(&ctx->fpr[{r}], &_b, 8); }}"
            );
        }
        let mut body = format!("        {code}\n");
        for (r, v, m) in &c.expects {
            let _ = writeln!(
                body,
                "        check_reg(\"{nm}\", {r}, ctx->gpr[{r}], 0x{v:016X}ULL, 0x{m:016X}ULL);"
            );
        }
        for (a, b) in &c.exp_mem {
            let _ = writeln!(
                body,
                "        {{ static const uint8_t _want[{}] = {{ {} }}; check_mem(\"{nm}\", 0x{a:X}ULL, g_vm_stub + VMOFF(0x{a:X}), _want, {}); }}",
                b.len(),
                carr(b),
                b.len()
            );
        }
        for (r, bits) in &c.exp_fpr {
            let _ = writeln!(
                body,
                "        {{ uint64_t _got; memcpy(&_got, &ctx->fpr[{r}], 8); check_fpr(\"{nm}\", {r}, _got, 0x{bits:016X}ULL); }}"
            );
        }
        if let Some(ca) = c.exp_ca {
            let _ = writeln!(
                body,
                "        check_ca(\"{nm}\", ctx->xer, {});",
                u8::from(ca != 0)
            );
        }
        if let Some((nib, shift)) = c.exp_cr {
            let _ = writeln!(body, "        check_cr(\"{nm}\", ctx->cr, {nib}, {shift});");
        }
        if c.may_trap {
            let _ = write!(
                out,
                "      CONF_TRY\n{body}        g_pass++;\n      CONF_EXCEPT\n        printf(\"FAIL {nm}: HOST TRAP (div?) -- lifted code must not fault\\n\");\n        g_fail++;\n      CONF_ENDTRY\n"
            );
        } else {
            out.push_str(&body);
        }
        out.push_str("    }\n");
    }

    for (i, c) in (0u32..).zip(build_vcases()) {
        let (mn, ops, code) = lift(c.word, 0x20000 + i * 4);
        if mn != c.name.split(' ').next().unwrap_or("") {
            bad.push(format!(
                "ENCODING {:?}: decoded as {mn} {ops} (word {:#010x})",
                c.name, c.word
            ));
            continue;
        }
        if code.starts_with("/*") {
            bad.push(format!("UNHANDLED {:?}: {code}", c.name));
            continue;
        }
        n += 1;
        let _ = writeln!(out, "    {{ /* vcase {i}: {} | {mn} {ops} */", c.name);
        out.push_str("      memset(ctx, 0, sizeof(*ctx));\n");
        for (r, b) in [Some(&c.vb), c.va.as_ref(), c.vc.as_ref()]
            .into_iter()
            .flatten()
        {
            let _ = writeln!(
                out,
                "      {{ uint8_t _v[16] = {{ {} }}; memcpy(&ctx->vr[{r}], _v, 16); }}",
                carr(b)
            );
        }
        let _ = writeln!(out, "      {code}");
        let _ = writeln!(
            out,
            "      {{ uint8_t _want[16] = {{ {} }}; check_vr(\"{}\", (const uint8_t*)&ctx->vr[{}], _want); }}\n    }}",
            carr(&c.vd.1),
            c.name,
            c.vd.0
        );
    }

    // AltiVec element loads and stores at every byte offset: lane selection and natural
    // alignment, RA=0 with a nonzero r0 included. A load leaves the other lanes undefined.
    for (stem, load_xo, store_xo, width) in [("b", 7, 135, 1), ("h", 39, 167, 2), ("w", 71, 199, 4)]
    {
        for ra in [0, 3] {
            for offset in 0..16u32 {
                let ea = 0x220 + offset;
                let lane = offset - offset % width;
                for load in [true, false] {
                    let want_mn = format!("{}e{stem}x", if load { "lv" } else { "stv" });
                    let word = xo_form(if load { load_xo } else { store_xo }, 2, ra, 4, 0, 0);
                    let (mn, _, code) = lift(word, 0x30000);
                    assert_eq!(mn, want_mn);
                    assert!(!code.starts_with("/*"), "{code}");
                    let nm = format!("{want_mn} RA={ra} offset={offset}");
                    out.push_str("    { memset(ctx, 0, sizeof(*ctx));\n      memset(g_vm_stub, 0xCC, sizeof(g_vm_stub));\n      for (int k=0; k<16; ++k) { ((uint8_t*)&ctx->vr[2])[k] = (uint8_t)(0x10+k); g_vm_stub[0x220+k] = (uint8_t)(0xA0+k); }\n");
                    let _ = writeln!(
                        out,
                        "      ctx->gpr[0]=0x1000; ctx->gpr[3]=0x200; ctx->gpr[4]={};\n      {code}",
                        if ra == 0 { ea } else { ea - 0x200 }
                    );
                    let check = if load {
                        let want: Vec<String> =
                            (0..width).map(|k| (0xA0 + lane + k).to_string()).collect();
                        let _ =
                            writeln!(out, "      const uint8_t want[] = {{{}}};", want.join(","));
                        format!("memcmp((uint8_t*)&ctx->vr[2]+{lane}, want, {width}) == 0")
                    } else {
                        let mut want: Vec<u32> = (0..16).map(|k| 0xA0 + k).collect();
                        for k in 0..width {
                            want[(lane + k) as usize] = 0x10 + lane + k;
                        }
                        let w: Vec<String> = want.iter().map(ToString::to_string).collect();
                        let _ = writeln!(out, "      const uint8_t want[] = {{{}}};", w.join(","));
                        "memcmp(g_vm_stub+0x220, want, 16) == 0 && g_vm_stub[0x21F] == 0xCC && g_vm_stub[0x230] == 0xCC".into()
                    };
                    let _ = writeln!(
                        out,
                        "      if ({check}) ++g_pass; else {{ printf(\"FAIL {nm}: wrong element or address\\n\"); ++g_fail; }} }}"
                    );
                    n += 1;
                }
            }
        }
    }
    out.push_str(
        "    printf(\"\\n[ppu-conformance] %d checks passed, %d FAILED\\n\", g_pass, g_fail);\n    return g_fail ? 1 : 0;\n}\n",
    );
    assert!(
        bad.is_empty(),
        "cases that never reach the driver:\n{}",
        bad.join("\n")
    );
    (out, n)
}

/// A barrier lifted back to a no-op would be dropped from the driver without failing
/// anything, so every fence must reach it.
#[test]
fn every_barrier_reaches_the_driver() {
    let (text, _) = driver();
    let fences: usize = [
        "PPU_FENCE(seq_cst)",
        "PPU_FENCE(acq_rel)",
        "PPU_FENCE(release)",
        "PPU_FENCE(acquire)",
    ]
    .iter()
    .map(|f| text.matches(f).count())
    .sum();
    // The fence macro's own definition spells none of these.
    assert!(fences >= BARRIERS.len(), "{fences} fences in the driver");
}

/// Compiles the driver and runs every case against the reference semantics.
#[cfg(unix)]
#[test]
fn lifted_statements_match_the_isa() {
    let (src, n) = driver();
    let inc = common::ps3recomp().join("runtime/ppu");
    let run = common::compile_run(
        "ppu_conformance",
        true,
        &src,
        &[
            "-std=c++17",
            "-O1",
            "-w",
            "-I",
            inc.to_str().expect("utf-8 path"),
        ],
    );
    let fails: Vec<&str> = run
        .stdout
        .lines()
        .filter(|l| l.starts_with("FAIL"))
        .collect();
    assert!(
        run.code == Some(0) && fails.is_empty(),
        "{} of the driver's checks failed (exit {:?}):\n{}\n{}",
        fails.len(),
        run.code,
        fails.join("\n"),
        run.stderr
    );
    let summary = run
        .stdout
        .lines()
        .find(|l| l.contains("[ppu-conformance]"))
        .expect("summary line");
    println!("{n} cases; {summary}");
}
