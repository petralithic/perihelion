//! The negating multiply-adds negate the rounded result, so an exact zero comes out as the
//! PowerPC manual says, in the flags a game build uses and without them.
#![cfg(unix)]

mod common;

use perihelion_compiler::ppu::disasm::decode;
use perihelion_compiler::ppu::lift::Settings;
use perihelion_compiler::ppu::lift::translate::{In, Tr};
use std::fmt::Write as _;

const PREAMBLE: &str = include_str!("../src/ppu/lift/source_preamble.h");

fn lift(word: u32) -> String {
    let s = Settings::default();
    let insn = decode(word, 0x1000);
    let mut tr = Tr {
        s: &s,
        start: 0,
        end: 0x10000,
        calls: Vec::new(),
        call_targets: Vec::new(),
        branch_targets: Vec::new(),
    };
    tr.translate(&In::new(0x1000, word, &insn.mnem, &insn.ops))
}

#[test]
fn an_exact_zero_is_negated() {
    let floats = {
        let from = PREAMBLE.find("static inline double ppu_fp_quiet").unwrap();
        let to = PREAMBLE.find("/* FPSCR (Book I").unwrap();
        &PREAMBLE[from..to]
    };
    let mut src = format!(
        "#include <stdio.h>\n#include <stdint.h>\n#include <string.h>\n#include <math.h>\nstruct ppu_context {{ double fpr[32]; }};\n{floats}\n"
    );
    // (a, c, b), then the bits of fmsub, fmadd, fnmsub and fnmadd, whose operand b is negated
    // for the two that subtract.
    let cases = [
        ("2.0", "3.0", "6.0", [0.0, 12.0, -0.0, -12.0]),
        ("2.0", "-3.0", "6.0", [-12.0, 0.0, 12.0, -0.0]),
        ("0.0", "3.0", "0.0", [0.0, 0.0, -0.0, -0.0]),
        ("-0.0", "3.0", "0.0", [-0.0, 0.0, 0.0, -0.0]),
        ("-0.0", "3.0", "-0.0", [0.0, -0.0, -0.0, 0.0]),
        ("1.5", "2.0", "1.0", [2.0, 4.0, -2.0, -4.0_f64]),
    ];
    let mut main = String::new();
    for op in [59u32, 63] {
        for (k, xo) in [28u32, 29, 30, 31].into_iter().enumerate() {
            // f1 = f2 * f3 and f4; then a use of the result, which clang may merge with it.
            let word = op << 26 | 1 << 21 | 2 << 16 | 4 << 11 | 3 << 6 | xo << 1;
            let code = lift(word);
            assert!(code.contains("ppu_fmadd_core"), "{code}");
            let _ = writeln!(
                src,
                "__attribute__((noinline)) void f{op}_{xo}(ppu_context* ctx) {{ {code} ctx->fpr[5] = ctx->fpr[1] * ctx->fpr[2]; }}"
            );
            for (a, c, b, want) in &cases {
                let _ = writeln!(
                    main,
                    "  {{ ppu_context x = {{}}; x.fpr[2] = {a}; x.fpr[3] = {c}; x.fpr[4] = {b}; f{op}_{xo}(&x); uint64_t v; memcpy(&v, &x.fpr[1], 8); if (v != 0x{:016X}ull) {{ printf(\"op {op} xo {xo}: {a} * {c}, {b}: %016llX\\n\", (unsigned long long)v); bad++; }} }}",
                    want[k].to_bits()
                );
            }
        }
    }
    let _ = writeln!(
        src,
        "int main() {{ int bad = 0;\n{main}  return bad != 0; }}"
    );
    for (name, flags) in [
        ("fnmadd_sign", &[][..]),
        ("fnmadd_sign_fast", &["-DPPU_FAST_FP"]),
    ] {
        let flags = [&["-std=c++17", "-O3", "-w", "-ffp-contract=off"], flags].concat();
        let run = common::compile_run(name, true, &src, &flags);
        assert!(run.code == Some(0), "{name}: {}{}", run.stdout, run.stderr);
    }
}
