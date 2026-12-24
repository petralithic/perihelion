//! Compare-and-branch fusion keeps the branch's meaning.
//!
//! For every compare form (signed and unsigned, word and doubleword, register and immediate,
//! and `fcmpu`), every CR bit of the field and both branch senses, the lifter's own compare
//! and `bc` statements go into a small body, once as lifted and once through
//! `crfuse::fuse_cr`, both bodies are compiled into one C++ driver and run on edge-case
//! operands, and the branch taken must match every time. The fusable cases must also have
//! fused, with and without a line scheduled between the compare and the branch.

mod common;

use perihelion_compiler::ppu::crfuse::fuse_cr;
use perihelion_compiler::ppu::disasm::decode;
use perihelion_compiler::ppu::lift::Settings;
use perihelion_compiler::ppu::lift::translate::{In, Tr};
use std::fmt::Write as _;

const ADDR: u32 = 0x1000;

fn lift(word: u32, addr: u32) -> String {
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
    tr.translate(&In::new(addr, word, &insn.mnem, &insn.ops))
}

/// `bc bo, bi, +disp`.
const fn bc(bo: u32, bi: u32, disp: u32) -> u32 {
    (16 << 26) | (bo << 21) | (bi << 16) | (disp & 0xFFFC)
}

struct Case {
    name: &'static str,
    word: u32,
    fp: bool,
}

/// Compares into cr1 of r5 against r4 (or an immediate), and f1 against f2.
fn compares() -> Vec<Case> {
    let bf = 1u32 << 23;
    let x = |xo: u32, l: u32| (31 << 26) | bf | (l << 21) | (5 << 16) | (4 << 11) | (xo << 1);
    let d = |op: u32, l: u32, imm: u32| (op << 26) | bf | (l << 21) | (5 << 16) | (imm & 0xFFFF);
    vec![
        Case {
            name: "cmpw",
            word: x(0, 0),
            fp: false,
        },
        Case {
            name: "cmpd",
            word: x(0, 1),
            fp: false,
        },
        Case {
            name: "cmplw",
            word: x(32, 0),
            fp: false,
        },
        Case {
            name: "cmpld",
            word: x(32, 1),
            fp: false,
        },
        Case {
            name: "cmpwi",
            word: d(11, 0, 0xFFFD),
            fp: false,
        },
        Case {
            name: "cmpdi",
            word: d(11, 1, 7),
            fp: false,
        },
        Case {
            name: "cmplwi",
            word: d(10, 0, 0x8000),
            fp: false,
        },
        Case {
            name: "cmpldi",
            word: d(10, 1, 3),
            fp: false,
        },
        Case {
            name: "fcmpu",
            word: (63 << 26) | bf | (1 << 16) | (2 << 11),
            fp: true,
        },
    ]
}

const INTS: [u64; 12] = [
    0,
    1,
    3,
    7,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFD,
    0xFFFF_FFFF,
    0x1_0000_0000,
    0x7FFF_FFFF_FFFF_FFFF,
    0x8000_0000_0000_0000,
    u64::MAX,
];
const FLOATS: [&str; 9] = [
    "0.0",
    "-0.0",
    "1.0",
    "-1.0",
    "1e-310",
    "INFINITY",
    "-INFINITY",
    "NAN",
    "2.5",
];

#[test]
fn fused_branches_take_the_same_path() {
    let mut src = String::from(
        "#include <stdint.h>\n#include <stdio.h>\n#include <math.h>\n\
         struct ppu_context { uint64_t gpr[32]; double fpr[32]; uint32_t cr; uint64_t xer; };\n\
         #define PPU_SO(ctx) ((uint32_t)(((ctx)->xer >> 31) & 1u))\n\
         typedef void (*body_fn)(ppu_context*);\n",
    );
    let mut pairs = Vec::new();
    let mut fused_count = 0;
    for (ci, c) in compares().iter().enumerate() {
        let cmp = lift(c.word, ADDR);
        assert!(cmp.contains("cr_val"), "{}: {cmp}", c.name);
        for k in 0..4 {
            for bo in [12, 4] {
                for between in [false, true] {
                    let br_at = ADDR + if between { 8 } else { 4 };
                    let branch = lift(bc(bo, 4 + k, 0x10), br_at);
                    let label = format!("loc_{:08X}:", br_at + 0x10);
                    assert!(branch.contains(&label[..label.len() - 1]), "{branch}");
                    let mut body = vec![cmp.clone()];
                    if between {
                        body.push("ctx->gpr[9] = ctx->gpr[9] + 1;".into());
                    }
                    body.extend([
                        branch,
                        "ctx->gpr[3] = 1;".into(),
                        "return;".into(),
                        label,
                        "ctx->gpr[3] = 2;".into(),
                        "return;".into(),
                    ]);
                    let fused = fuse_cr(&body);
                    // Integer compares never fuse their SO bit (it comes from XER).
                    let fusable = c.fp || k != 3;
                    assert_eq!(
                        fused.iter().any(|l| l.contains("CR fusion")),
                        fusable,
                        "{} bit {k} bo {bo}: {fused:#?}",
                        c.name
                    );
                    fused_count += usize::from(fusable);
                    let id = pairs.len();
                    for (tag, lines) in [("orig", &body), ("fused", &fused)] {
                        let _ = writeln!(
                            src,
                            "static void {tag}_{id}(ppu_context* ctx) {{\n{}\n}}",
                            lines.join("\n")
                        );
                    }
                    pairs.push((
                        ci,
                        c.fp,
                        format!("{} bit {k} bo {bo} between {between}", c.name),
                    ));
                }
            }
        }
    }
    let ints = INTS.map(|v| format!("{v}ull")).join(", ");
    let floats = FLOATS.join(", ");
    let _ = write!(
        src,
        "static const uint64_t ints[] = {{ {ints} }};\nstatic const double floats[] = {{ {floats} }};\n\
         static int check(body_fn a, body_fn b, int fp, const char* name) {{\n\
           int bad = 0; int n = fp ? {nf} : {ni};\n\
           for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (int so = 0; so < 2; so++) {{\n\
             ppu_context x = {{}}, y = {{}};\n\
             x.gpr[5] = ints[i % {ni}]; x.gpr[4] = ints[j % {ni}];\n\
             x.fpr[1] = floats[i % {nf}]; x.fpr[2] = floats[j % {nf}];\n\
             x.xer = so ? 0x80000000ull : 0; x.cr = 0x12345678u; y = x;\n\
             a(&x); b(&y);\n\
             if (x.gpr[3] != y.gpr[3] || x.gpr[9] != y.gpr[9]) {{ if (bad++ < 3) printf(\"%s: %d %d so %d\\n\", name, i, j, so); }}\n\
           }}\n\
           return bad;\n\
         }}\nint main(void) {{\n  int bad = 0;\n",
        ni = INTS.len(),
        nf = FLOATS.len(),
    );
    for (id, (_, fp, name)) in pairs.iter().enumerate() {
        let _ = writeln!(
            src,
            "  bad += check(orig_{id}, fused_{id}, {}, \"{name}\");",
            i32::from(*fp)
        );
    }
    src.push_str("  printf(\"mismatches %d\\n\", bad);\n  return bad != 0;\n}\n");
    let run = common::compile_run("cr_fusion", true, &src, &["-std=c++17", "-O1", "-w"]);
    assert_eq!(
        run.code,
        Some(0),
        "fused branches differ:\n{}{}",
        run.stdout,
        run.stderr
    );
    assert!(fused_count >= 9 * 3 * 2 * 2, "{fused_count}");
}
