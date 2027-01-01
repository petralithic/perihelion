//! The scalar float helpers test only the result for NaN. They give the same bits as testing
//! every operand first, which is how Book I 4.6.5.2 words it.
#![cfg(unix)]

mod common;

const PREAMBLE: &str = include_str!("../src/ppu/lift/source_preamble.h");

/// Every operand looked at before the operation, in the manual's order.
const REFERENCE: &str = r"
static double ref_bin(double a, double b, double r)
{
    if (a != a) return ppu_fp_quiet(a);
    if (b != b) return ppu_fp_quiet(b);
    if (r != r) return ppu_fp_default_qnan();
    return r;
}
static double ref_fmadd(double a, double c, double b, int neg_b, int neg_res)
{
    if (a != a) return ppu_fp_quiet(a);
    if (b != b) return ppu_fp_quiet(b);
    if (c != c) return ppu_fp_quiet(c);
    double r = fma(a, c, neg_b ? -b : b);
    if (r != r) return ppu_fp_default_qnan();
    return neg_res ? ppu_fp_negate(r) : r;
}
";

/// All pairs and triples of the values, both signs of each: zeros, denormals, numbers whose
/// product and addend cancel, the singles' and doubles' limits, infinities, and quiet and
/// signalling NaNs with different payloads.
const MAIN: &str = r#"
static double num(uint64_t b) { double d; memcpy(&d, &b, 8); return d; }
static uint64_t bits(double d) { uint64_t b; memcpy(&b, &d, 8); return b; }
static long checked, nans, zeros, bad;
static void same(const char* op, double got, double want, double a, double c, double b)
{
    checked++;
    nans += want != want;
    zeros += want == 0;
    if (bits(got) == bits(want)) return;
    if (bad++ < 10)
        printf("%s %016llX %016llX %016llX: %016llX, not %016llX\n", op, (unsigned long long)bits(a),
               (unsigned long long)bits(c), (unsigned long long)bits(b), (unsigned long long)bits(got),
               (unsigned long long)bits(want));
}
static volatile uint64_t values[] = {
    0, 1, 0x000FFFFFFFFFFFFF, 0x0010000000000000,
    0x3FF0000000000000, 0x3FF0000000000001, 0x3FF8000000000000, 0x4000000000000000,
    0x4008000000000000, 0x4018000000000000, 0x3FB999999999999A,
    0x36A0000000000000, 0x380FFFFFC0000000, 0x47EFFFFFE0000000, 0x47EFFFFFF0000000,
    0x7FEFFFFFFFFFFFFF, 0x7FF0000000000000,
    0x7FF8000000000000, 0x7FF8000000000001, 0x7FF8000020000000, 0x7FFC0DE012345678, 0x7FFFFFFFFFFFFFFF,
    0x7FF0000000000001, 0x7FF0000020000000, 0x7FF4000000000000, 0x7FF7FFFFFFFFFFFF,
};
int main()
{
    const int n = sizeof values / sizeof *values;
    double v[2 * n];
    for (int i = 0; i < n; i++) { v[i] = num(values[i]); v[n + i] = num(values[i] | 1ull << 63); }
    for (double a : v) for (double b : v) {
        same("fadd", ppu_fadd(a, b), ref_bin(a, b, a + b), a, b, 0);
        same("fsub", ppu_fsub(a, b), ref_bin(a, b, a - b), a, b, 0);
        same("fmul", ppu_fmul(a, b), ref_bin(a, b, a * b), a, b, 0);
        same("fdiv", ppu_fdiv(a, b), ref_bin(a, b, a / b), a, b, 0);
        same("fadds", ppu_fp_single(ppu_fadd(a, b)), ppu_fp_single(ref_bin(a, b, a + b)), a, b, 0);
        same("fmuls", ppu_fp_single(ppu_fmul(a, b)), ppu_fp_single(ref_bin(a, b, a * b)), a, b, 0);
        for (double c : v) {
            same("fmadd", ppu_fmadd_core(a, c, b, 0, 0), ref_fmadd(a, c, b, 0, 0), a, c, b);
            same("fmsub", ppu_fmadd_core(a, c, b, 1, 0), ref_fmadd(a, c, b, 1, 0), a, c, b);
            same("fnmadd", ppu_fmadd_core(a, c, b, 0, 1), ref_fmadd(a, c, b, 0, 1), a, c, b);
            same("fnmsub", ppu_fmadd_core(a, c, b, 1, 1), ref_fmadd(a, c, b, 1, 1), a, c, b);
        }
    }
    printf("%ld checked, %ld NaN, %ld zero, %ld wrong\n", checked, nans, zeros, bad);
    return bad != 0 || !nans || !zeros;
}
"#;

#[test]
fn testing_the_result_alone_gives_the_same_bits() {
    let floats = {
        let from = PREAMBLE.find("static inline double ppu_fp_quiet").unwrap();
        let to = PREAMBLE.find("/* FPSCR (Book I").unwrap();
        &PREAMBLE[from..to]
    };
    let src = format!(
        "#include <stdio.h>\n#include <stdint.h>\n#include <string.h>\n#include <math.h>\n{floats}\n{REFERENCE}\n{MAIN}"
    );
    for (name, level) in [("scalar_nans_o3", "-O3"), ("scalar_nans_o0", "-O0")] {
        let flags = ["-std=c++17", level, "-w", "-ffp-contract=off"];
        let run = common::compile_run(name, true, &src, &flags);
        assert!(run.code == Some(0), "{name}: {}{}", run.stdout, run.stderr);
    }
}
