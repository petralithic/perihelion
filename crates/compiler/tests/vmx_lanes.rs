//! VMX lowering against the `AltiVec` PEM, from ps3recomp's `tools/test_ppu_vmx_lanes.py` and
//! `tools/test_ppu_vcmp_record_cr6.py`.
//!
//! `ctx->vr` holds raw big-endian guest bytes, so an op that reads halfword or word values must
//! assemble each lane in big-endian order. Each test lifts one instruction, compiles the
//! emitted C with the lifter's own lane accessors, runs it and compares with a model here.

#![cfg_attr(not(unix), allow(dead_code, reason = "the C-running tests need POSIX"))]

mod common;

use perihelion_compiler::ppu::disasm::decode;
use perihelion_compiler::ppu::lift::{SOURCE_PREAMBLE, Settings, lift_function};

const BLR: u32 = 0x4E80_0020;

/// The lifted body of `word` (then a `blr`), without its returns.
fn lift_one(word: u32, mn: &str) -> String {
    let insns = [decode(word, 0x1000), decode(BLR, 0x1004)];
    assert_eq!(&*insns[0].mnem, mn, "{word:#010x} decodes as {}", insns[0]);
    let f = lift_function(&Settings::default(), &insns, 0x1000, 0x1008).expect("lift");
    f.lines
        .iter()
        .filter(|l| !l.contains("return"))
        .cloned()
        .collect::<Vec<_>>()
        .join("\n")
}

/// The source preamble's VMX lane accessors.
fn accessors() -> &'static str {
    let a = SOURCE_PREAMBLE
        .find("/* AltiVec register byte order")
        .expect("accessors");
    let b = SOURCE_PREAMBLE
        .find("/* The guest timebase")
        .expect("timebase");
    &SOURCE_PREAMBLE[a..b]
}

fn carr(b: &[u8]) -> String {
    format!(
        "{{{}}}",
        b.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",")
    )
}

// ---- ten integer ops: big-endian lanes -----------------------------------------------

const CASES_PER_OP: usize = 300;
/// `(mnemonic, extended opcode)` for vD=4, vA=1, vB=2, vC=3; the lifter routes VMX by raw XO.
const OPS: [(&str, u32); 10] = [
    ("vmulouh", 72),
    ("vmsumshm", (3 << 6) | 40),
    ("vmsumuhm", (3 << 6) | 38),
    ("vadduws", 640),
    ("vsubuws", 1664),
    ("vadduhs", 576),
    ("vpkuwum", 78),
    ("vpkswss", 462),
    ("vsrb", 516),
    ("vsrab", 772),
];

fn h(v: &[u8; 16]) -> [u16; 8] {
    std::array::from_fn(|i| u16::from_be_bytes([v[2 * i], v[2 * i + 1]]))
}
fn wd(v: &[u8; 16]) -> [u32; 4] {
    std::array::from_fn(|i| {
        u32::from_be_bytes([v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]])
    })
}
fn ph(x: impl IntoIterator<Item = u16>) -> Vec<u8> {
    x.into_iter().flat_map(u16::to_be_bytes).collect()
}
fn pw(x: impl IntoIterator<Item = u32>) -> Vec<u8> {
    x.into_iter().flat_map(u32::to_be_bytes).collect()
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "modular and saturated lanes"
)]
fn model(mn: &str, a: &[u8; 16], b: &[u8; 16], c: &[u8; 16]) -> Vec<u8> {
    let (ha, hb, wa, wb, wc) = (h(a), h(b), wd(a), wd(b), wd(c));
    match mn {
        "vmulouh" => pw((0..4).map(|i| u32::from(ha[2 * i + 1]) * u32::from(hb[2 * i + 1]))),
        "vmsumshm" | "vmsumuhm" => pw((0..4).map(|i| {
            let p = |k: usize| -> u32 {
                if mn == "vmsumshm" {
                    (i32::from(ha[k].cast_signed()) * i32::from(hb[k].cast_signed()))
                        .cast_unsigned()
                } else {
                    u32::from(ha[k]) * u32::from(hb[k])
                }
            };
            wc[i].wrapping_add(p(2 * i)).wrapping_add(p(2 * i + 1))
        })),
        "vadduws" => pw((0..4).map(|i| wa[i].saturating_add(wb[i]))),
        "vsubuws" => pw((0..4).map(|i| wa[i].saturating_sub(wb[i]))),
        "vadduhs" => ph((0..8).map(|i| ha[i].saturating_add(hb[i]))),
        "vpkuwum" => ph(wa.iter().chain(&wb).map(|&x| x as u16)),
        "vpkswss" => ph(wa
            .iter()
            .chain(&wb)
            .map(|&x| (x.cast_signed().clamp(-32768, 32767) as i16).cast_unsigned())),
        "vsrb" => (0..16).map(|i| a[i] >> (b[i] & 7)).collect(),
        "vsrab" => (0..16)
            .map(|i| (a[i].cast_signed() >> (b[i] & 7)).cast_unsigned())
            .collect(),
        _ => unreachable!("{mn}"),
    }
}

fn vectors(rng: &mut common::Rng) -> Vec<[[u8; 16]; 3]> {
    let mut alt = [0u8; 16];
    alt.copy_from_slice(&[0x00, 0x01, 0x80, 0x00, 0xff, 0xfe, 0x7f, 0xff].repeat(2));
    let edge: [[u8; 16]; 6] = [
        [0; 16],
        [0xFF; 16],
        std::array::from_fn(|i| if i % 4 == 0 { 0x7F } else { 0xFF }),
        std::array::from_fn(|i| if i % 4 == 0 { 0x80 } else { 0 }),
        alt,
        std::array::from_fn(|i| u8::try_from(i).expect("byte")),
    ];
    let mut out = Vec::new();
    for x in &edge {
        for y in &edge {
            for z in &edge[..2] {
                out.push([*x, *y, *z]);
            }
        }
    }
    while out.len() < CASES_PER_OP {
        out.push([rng.bytes16(), rng.bytes16(), rng.bytes16()]);
    }
    out
}

/// None, or what went wrong with `mn`.
fn check_op(mn: &str, xo: u32, rng: &mut common::Rng) -> Option<String> {
    let word = (4 << 26) | (4 << 21) | (1 << 16) | (2 << 11) | xo;
    let body = lift_one(word, mn);
    if body.contains("TODO") {
        return Some(format!("{mn}: no lowering ({body})"));
    }
    let vecs = vectors(rng);
    let table: Vec<String> = vecs
        .iter()
        .map(|t| {
            format!(
                "{{{}}}",
                t.iter().map(|v| carr(v)).collect::<Vec<_>>().join(",")
            )
        })
        .collect();
    let src = format!(
        "#include <stdint.h>\n#include <string.h>\n#include <stdio.h>\n{}\n#include \"ppu_vmx.h\"\n\
         typedef struct {{ uint8_t vr[32][16]; uint32_t vscr; }} ctx_t;\n\
         static const unsigned char IN[{n}][3][16] = {{{}}};\n\
         int main(void) {{ static ctx_t c; ctx_t* ctx = &c;\n  for (int n = 0; n < {n}; n++) {{\n\
         memcpy(ctx->vr[1], IN[n][0], 16); memcpy(ctx->vr[2], IN[n][1], 16);\n\
         memcpy(ctx->vr[3], IN[n][2], 16); memset(ctx->vr[4], 0xCD, 16);\n{body}\n\
         for (int i = 0; i < 16; i++) printf(\"%02x\", ctx->vr[4][i]); printf(\"\\n\"); }}\n  return 0; }}\n",
        accessors(),
        table.join(","),
        n = vecs.len()
    );
    let inc = common::ps3recomp().join("runtime/ppu");
    let run = common::compile_run(
        &format!("vmx_{mn}"),
        false,
        &src,
        &["-std=c11", "-O1", "-I", inc.to_str().expect("utf-8 path")],
    );
    let mut bad = 0;
    let mut first = None;
    for ([a, b, c], got) in vecs.iter().zip(run.stdout.split_whitespace()) {
        let want: String = model(mn, a, b, c)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect();
        if got != want {
            bad += 1;
            first.get_or_insert_with(|| {
                format!("a={a:02x?} b={b:02x?} c={c:02x?} got={got} want={want}")
            });
        }
    }
    let lines = run.stdout.split_whitespace().count();
    if lines != vecs.len() {
        return Some(format!("{mn}: {lines} results for {} inputs", vecs.len()));
    }
    first.map(|f| format!("{mn}: {bad}/{} cases differ, first: {f}", vecs.len()))
}

#[cfg(unix)]
#[test]
fn vmx_integer_ops_use_big_endian_lanes() {
    let mut rng = common::Rng::new(214);
    let errors: Vec<String> = OPS
        .iter()
        .filter_map(|&(mn, xo)| check_op(mn, xo, &mut rng))
        .collect();
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

// ---- record-form compares set CR6 ----------------------------------------------------

/// The VC-form compare `mn` (with or without its record dot) on v3 = v1 ? v2.
fn vc_word(mn: &str) -> u32 {
    let xo = match mn.trim_end_matches('.') {
        "vcmpequb" => 6,
        "vcmpequh" => 70,
        "vcmpequw" => 134,
        "vcmpeqfp" => 198,
        "vcmpgefp" => 454,
        "vcmpgtsw" => 902,
        "vcmpgtfp" => 710,
        "vcmpbfp" => 966,
        m => unreachable!("{m}"),
    };
    let rc = u32::from(mn.ends_with('.'));
    (4 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | (rc << 10) | xo
}

enum Lanes {
    W([u32; 4]),
    F([f32; 4]),
}

impl Lanes {
    fn bytes(&self) -> Vec<u8> {
        match self {
            Self::W(v) => pw(*v),
            Self::F(v) => v.iter().flat_map(|x| x.to_be_bytes()).collect(),
        }
    }
}

#[allow(clippy::too_many_lines, reason = "the case table")]
fn vcmp_cases() -> Vec<(&'static str, Lanes, Lanes, u32)> {
    use Lanes::{F, W};
    let nan = f32::NAN;
    vec![
        ("vcmpequw.", W([1, 2, 3, 4]), W([1, 2, 3, 4]), 0x8),
        ("vcmpequw.", W([1, 2, 3, 4]), W([5, 6, 7, 8]), 0x2),
        ("vcmpequw.", W([1, 2, 3, 4]), W([1, 0, 3, 0]), 0x0),
        (
            "vcmpeqfp.",
            F([1.0, -2.0, 0.5, 3.0]),
            F([1.0, -2.0, 0.5, 3.0]),
            0x8,
        ),
        ("vcmpeqfp.", F([1.0, -2.0, 0.5, 3.0]), F([9.0; 4]), 0x2),
        ("vcmpgtfp.", F([2.0; 4]), F([1.0; 4]), 0x8),
        ("vcmpgtfp.", F([0.0; 4]), F([1.0; 4]), 0x2),
        ("vcmpgtfp.", F([2.0, 0.0, 2.0, 0.0]), F([1.0; 4]), 0x0),
        ("vcmpgefp.", F([1.0; 4]), F([1.0; 4]), 0x8),
        ("vcmpgefp.", F([0.0; 4]), F([1.0; 4]), 0x2),
        // vcmpequh. and vcmpequb. left CR6 stale before the fix.
        (
            "vcmpequh.",
            W([0x0001_0002, 3, 4, 5]),
            W([0x0001_0002, 3, 4, 5]),
            0x8,
        ),
        ("vcmpequh.", W([0x0001_0002; 4]), W([0x0003_0004; 4]), 0x2),
        ("vcmpequh.", W([0x0001_0002; 4]), W([0x0001_0004; 4]), 0x0),
        ("vcmpequb.", W([0x0102_0304; 4]), W([0x0102_0304; 4]), 0x8),
        ("vcmpequb.", W([0; 4]), W([0x0101_0101; 4]), 0x2),
        ("vcmpequb.", W([0x0102_0304; 4]), W([0x0102_0305; 4]), 0x0),
        // vcmpbfp.: a NaN lane is out of bounds on both sides; all in bounds is 0b0010.
        ("vcmpbfp.", F([0.5, nan, 1.0, 0.0]), F([1.0; 4]), 0x0),
        ("vcmpbfp.", F([0.5, -0.5, 1.0, 0.0]), F([1.0; 4]), 0x2),
        ("vcmpbfp.", F([0.5, -2.0, 1.0, 0.0]), F([1.0; 4]), 0x0),
        // Already right: the integer vcmpgt* handlers set CR6 themselves.
        ("vcmpgtsw.", W([5; 4]), W([1; 4]), 0x8),
    ]
}

#[cfg(unix)]
#[test]
fn vcmp_record_forms_set_cr6() {
    let mut errors = Vec::new();
    let inc = common::ps3recomp().join("runtime/ppu");
    for (i, (mn, a, b, cr6)) in vcmp_cases().into_iter().enumerate() {
        let body = lift_one(vc_word(mn), mn);
        let src = format!(
            "#include <stdint.h>\n#include <string.h>\n#include <stdio.h>\n{}\n#include \"ppu_vmx.h\"\n\
             typedef struct {{ uint8_t vr[32][16]; uint32_t cr; }} ctx_t;\n\
             int main(void) {{ static ctx_t c; ctx_t* ctx = &c;\n\
             const unsigned char A[16] = {}; const unsigned char B[16] = {};\n\
             memcpy(ctx->vr[1], A, 16); memcpy(ctx->vr[2], B, 16);\n\
             ctx->cr = 0xFFFFFFFFu;  /* a stale CR6 of 0xF must be overwritten */\n{body}\n\
             printf(\"%X\\n\", (unsigned)((ctx->cr >> 4) & 0xF));\n\
             return (ctx->cr & ~0xF0u) == (0xFFFFFFFFu & ~0xF0u) ? 0 : 3; }}\n",
            accessors(),
            carr(&a.bytes()),
            carr(&b.bytes())
        );
        let run = common::compile_run(
            &format!("vcmp_{i}"),
            false,
            &src,
            &["-std=c11", "-O1", "-I", inc.to_str().expect("utf-8 path")],
        );
        let got = u32::from_str_radix(run.stdout.trim(), 16).ok();
        if run.code != Some(0) {
            errors.push(format!("{mn} case {i}: other CR fields were touched"));
        } else if got != Some(cr6) {
            errors.push(format!(
                "{mn} case {i}: CR6={} want {cr6:X}\n{body}",
                run.stdout.trim()
            ));
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

#[test]
fn non_record_compare_leaves_cr_alone() {
    assert!(!lift_one(vc_word("vcmpequw"), "vcmpequw").contains("ctx->cr"));
}
