//! The SPU interpreter and the SPU lifter's C against RPCS3's own SPU interpreter, bit for bit,
//! one instruction at a time (`harness/spu_diff/`, whose README has the licence rules).
//!
//! Opt-in: it needs a local RPCS3 checkout, named by `RPCS3_SRC`. RPCS3's code is read from there
//! at test time and never leaves the scratch directory.
//!
//! RPCS3's single-precision model is not exact, so where the two disagree on a float operation the
//! SPU ISA decides ([`isa`], in exact arithmetic). Everything else has to match RPCS3.
#![cfg(unix)]

use perihelion_compiler::tools::{spu_disasm, spu_lifter::Lifter};
use perihelion_ctests::{Build, Run, Scratch, harness};
use regex::Regex;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

const TMP: &str = env!("CARGO_TARGET_TMPDIR");

/// Builds the oracle's translation unit from an RPCS3 checkout.
mod oracle {
    use super::{Path, Regex, Scratch};
    use std::fmt::Write as _;

    /// Handlers taken from RPCS3's precise float interpreter instead of the default one.
    const PRECISE: [&str; 25] = [
        "FCGT", "FA", "FS", "FM", "FCMGT", "DFA", "DFS", "DFM", "DFMA", "DFMS", "DFNMS", "DFNMA",
        "FSCRRD", "FESD", "FRDS", "FSCRWR", "FCEQ", "FCMEQ", "CFLTS", "CFLTU", "CSFLT", "CUFLT",
        "FNMS", "FMA", "FMS",
    ];

    fn re(pattern: &str) -> Regex {
        Regex::new(pattern).expect("pattern")
    }

    /// The end of the brace-delimited block that opens at or after `from`.
    fn block_end(text: &str, from: usize) -> usize {
        let mut depth = 0u32;
        for (i, c) in text[from..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return from + i + 1;
                    }
                }
                _ => {}
            }
        }
        panic!("unclosed block");
    }

    /// The offset of the line that starts with `start`.
    fn line_at(text: &str, start: &str) -> usize {
        text.find(&format!("\n{start}"))
            .unwrap_or_else(|| panic!("RPCS3 has no line `{start}...` any more"))
            + 1
    }

    /// The declaration that starts a line with `start`, through its closing `};`.
    fn declaration<'a>(text: &'a str, start: &str) -> &'a str {
        let from = line_at(text, start);
        let end = block_end(text, from);
        let semi = text[end..].find(';').expect("declaration ends with `;`");
        &text[from..=end + semi]
    }

    /// Removes the block that starts at `from`, with the rest of its last line.
    fn cut(text: &mut String, from: usize) {
        let end = block_end(text, from);
        let line = text[end..].find('\n').map_or(text.len(), |n| end + n + 1);
        text.replace_range(from..line, "");
    }

    /// Writes `oracle_src.cpp`, `rpcs3_decls.h` and `spu_optab.h` to `s`.
    ///
    /// The instruction functions are RPCS3's, unmodified, with three mechanical edits: the asmjit
    /// helpers and everything from the dispatch table on are dropped, the `#if 0` around the
    /// precise float functions becomes `#if 1`, and `_mm_getcsr` reads the host's float flags.
    pub fn write(rpcs3: &Path, s: &Scratch) {
        let read = |name: &str| {
            let p = rpcs3.join("rpcs3/Emu/Cell").join(name);
            std::fs::read_to_string(&p)
                .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
                .replace("\r\n", "\n")
        };
        let interpreter = read("SPUInterpreter.cpp");
        let thread = read("SPUThread.cpp");
        let thread_h = read("SPUThread.h");
        let opcodes = read("SPUOpcodes.h");

        let mut decls = String::from("#pragma once\n");
        let luts = re(r"(?m)^extern const u32 spu_fr(est|sqest)_(fraction|exponent)_lut.*$");
        for m in luts.find_iter(&thread_h) {
            let _ = writeln!(decls, "{}", m.as_str());
        }
        for (start, after) in [
            (
                "struct spu_imm_table_t",
                "extern const spu_imm_table_t g_spu_imm;\n",
            ),
            ("enum FPSCR_EX", ""),
            ("class SPU_FPSCR", ""),
        ] {
            let _ = write!(decls, "{}\n{after}", declaration(&thread_h, start));
        }
        s.write("rpcs3_decls.h", decls);

        // The interpreter, from after its includes to its dispatch table.
        let mut body = interpreter[line_at(&interpreter, "#if !defined(_MSC_VER)")..].to_string();
        body.truncate(line_at(&body, "template <typename IT>"));
        body = re(r"(?m)^const extern spu_decoder.*\n")
            .replace_all(&body, "")
            .into_owned();
        let asmjit = line_at(&body, "namespace asmjit");
        cut(&mut body, asmjit);
        // Its `template <...>` line goes too.
        let select = line_at(&body, "struct spu_exec_select");
        let template = body[..select - 1].rfind('\n').expect("a line above") + 1;
        cut(&mut body, template);
        assert_eq!(body.matches("\n#if 0\n").count(), 1, "the precise block");
        let body = body.replace("\n#if 0\n", "\n#if 1\n");

        let tables = [
            r"(?s)const u32 spu_frest_fraction_lut\[32\].*?spu_frsqest_exponent_lut\[256\]\s*=\s*\{.*?\n\};\n",
            r"(?s)const spu_imm_table_t g_spu_imm;.*?\nvoid spu_thread::dump_regs",
        ]
        .map(|p| {
            let m = re(p).find(&thread).expect("RPCS3's SPU tables");
            m.as_str().trim_end_matches("void spu_thread::dump_regs")
        });

        // RPCS3's own decoder over a table of wrappers. FI has no oracle: RPCS3's interpreter
        // only approximates it.
        let mut dispatch = String::from(
            "struct oracle_ops {\n  static bool UNK(spu_thread&, spu_opcode_t) { throw std::runtime_error(\"unk\"); }\n",
        );
        let mut optab = String::from(
            "/* X(magn, value, NAME): insn >> 21 == value << magn | low magn bits */\n#define SPU_OPTAB(X)",
        );
        for e in re(r"\{ (\d), (0x[0-9a-f]+), GET\((\w+)\) \}").captures_iter(&opcodes) {
            let (magn, value, name) = (&e[1], &e[2], &e[3]);
            let call = match name {
                "FI" => "UNK(s, o)".to_string(),
                n if PRECISE.contains(&n) => format!("spu_interpreter_precise::{n}(s, o)"),
                n => format!("::{n}<>(s, o)"),
            };
            let _ = writeln!(
                dispatch,
                "  static bool {name}(spu_thread& s, spu_opcode_t o) {{ return {call}; }}"
            );
            let _ = write!(optab, " \\\n    X({magn}, {value}, {name})");
        }
        dispatch.push_str("};\n#include \"oracle_run.inc\"\n");
        optab.push('\n');
        s.write("spu_optab.h", optab);
        s.write(
            "oracle_src.cpp",
            format!(
                "#include \"oracle_shim.h\"\n#define _mm_getcsr() oracle_getcsr()\n{}\n{}\n{body}\n{dispatch}",
                tables[0], tables[1]
            ),
        );
    }
}

/// What the SPU ISA (v1.2) says one 32-bit lane of an operation gives, exactly:
///
/// - Single precision has an extended range: exponent 255 is an ordinary binade and the largest
///   magnitude is 0x7FFFFFFF. Exponent 0 reads as zero, and every zero result is +0.
/// - The exact result is truncated toward zero once (the fused forms too). Overflow saturates,
///   and anything below 2^-126 becomes +0.
/// - Conversions scale by a power of two, truncate and saturate. A scale outside 0 to 127 is
///   undefined.
mod isa {
    /// `m * 2^e`, exactly.
    #[derive(Clone, Copy)]
    struct Exact {
        m: i128,
        e: i32,
    }

    impl Exact {
        fn from_single(w: u32) -> Self {
            let exp = (w >> 23 & 0xFF).cast_signed();
            if exp == 0 {
                return Self { m: 0, e: 0 };
            }
            let m = i128::from(w & 0x7F_FFFF | 0x80_0000);
            Self {
                m: if w >> 31 == 0 { m } else { -m },
                e: exp - 150,
            }
        }

        const fn abs(self) -> Self {
            Self {
                m: self.m.abs(),
                e: self.e,
            }
        }

        const fn neg(self) -> Self {
            Self {
                m: -self.m,
                e: self.e,
            }
        }

        const fn mul(self, o: Self) -> Self {
            Self {
                m: self.m * o.m,
                e: self.e + o.e,
            }
        }

        /// The sum. Operands (at most 48 bits each) too far apart to line up in 128 bits give
        /// the larger one nudged by one unit 28 bits below it, in the smaller one's direction:
        /// the same sign, and the same 24 bits after truncation, as the exact sum.
        const fn add(self, o: Self) -> Self {
            if self.m == 0 {
                return o;
            }
            if o.m == 0 {
                return self;
            }
            let (hi, lo) = if self.e >= o.e { (self, o) } else { (o, self) };
            let gap = hi.e - lo.e;
            if gap <= 76 {
                Self {
                    m: (hi.m << gap) + lo.m,
                    e: lo.e,
                }
            } else {
                Self {
                    m: (hi.m << 28) + lo.m.signum(),
                    e: hi.e - 28,
                }
            }
        }

        /// Truncated to single precision.
        fn to_single(self) -> u32 {
            if self.m == 0 {
                return 0;
            }
            let sign = u32::from(self.m < 0) << 31;
            let a = self.m.unsigned_abs();
            let top = a.ilog2().cast_signed();
            let exp = top + self.e + 127;
            if exp > 255 {
                return sign | 0x7FFF_FFFF;
            }
            if exp < 1 {
                return 0;
            }
            let frac = if top >= 23 {
                a >> (top - 23)
            } else {
                a << (23 - top)
            };
            let frac = u32::try_from(frac & 0x7F_FFFF).expect("23 bits");
            sign | exp.cast_unsigned() << 23 | frac
        }

        /// `self * 2^scale` truncated to an integer. `self` is a single, so past 2^64 it is only
        /// known to be large.
        fn to_int(self, scale: i32) -> i128 {
            let shift = self.e + scale;
            if shift >= 0 {
                self.m << shift.min(64)
            } else {
                let a = self.m.abs().checked_shr(shift.unsigned_abs()).unwrap_or(0);
                a * self.m.signum()
            }
        }
    }

    /// The ISA's answer for one lane.
    #[derive(Debug, PartialEq, Eq)]
    pub enum Lane {
        Exact(u32),
        /// The ISA leaves the result undefined.
        Undefined,
        /// Not an operation judged here: it has to match RPCS3.
        NotJudged,
    }

    #[allow(
        clippy::many_single_char_names,
        reason = "the operands, as the ISA names them"
    )]
    pub fn lane(op: &str, insn: u32, [a, b, c]: [u32; 3]) -> Lane {
        let [x, y, z] = [a, b, c].map(Exact::from_single);
        let mask = |t: bool| Lane::Exact(if t { u32::MAX } else { 0 });
        let difference = |x: Exact, y: Exact| x.add(y.neg()).m;
        let i8 = (insn >> 14 & 0xFF).cast_signed();
        let scale = |bias: i32| Some(bias - i8).filter(|s| (0..=127).contains(s));
        match op {
            "fa" => Lane::Exact(x.add(y).to_single()),
            "fs" => Lane::Exact(x.add(y.neg()).to_single()),
            "fm" => Lane::Exact(x.mul(y).to_single()),
            "fma" => Lane::Exact(x.mul(y).add(z).to_single()),
            "fms" => Lane::Exact(x.mul(y).add(z.neg()).to_single()),
            "fnms" => Lane::Exact(z.add(x.mul(y).neg()).to_single()),
            "fceq" => mask(difference(x, y) == 0),
            "fcgt" => mask(difference(x, y) > 0),
            "fcmeq" => mask(difference(x.abs(), y.abs()) == 0),
            "fcmgt" => mask(difference(x.abs(), y.abs()) > 0),
            // Not a float operation: RPCS3's arm64 build gets it wrong, through an unparenthesised
            // argument in sse2neon's _mm_srai_epi32 macro.
            "rotmai" => {
                let count = (insn >> 14 & 0x7F).wrapping_neg() & 0x3F;
                Lane::Exact((a.cast_signed() >> count.min(31)).cast_unsigned())
            }
            "cflts" => scale(173).map_or(Lane::Undefined, |s| {
                let t = x.to_int(s).clamp(i32::MIN.into(), i32::MAX.into());
                Lane::Exact(i32::try_from(t).expect("clamped").cast_unsigned())
            }),
            "cfltu" => scale(173).map_or(Lane::Undefined, |s| {
                let t = x.to_int(s).clamp(0, u32::MAX.into());
                Lane::Exact(u32::try_from(t).expect("clamped"))
            }),
            "csflt" | "cuflt" => scale(155).map_or(Lane::Undefined, |s| {
                let m = if op == "cuflt" {
                    i128::from(a)
                } else {
                    i128::from(a.cast_signed())
                };
                Lane::Exact(Exact { m, e: -s }.to_single())
            }),
            _ => Lane::NotJudged,
        }
    }
}

/// How the mismatches of a run were settled, by lane.
#[derive(Debug, Default)]
struct Verdict {
    /// Ours is the ISA's exact result and RPCS3's is not.
    ours: u32,
    undefined: u32,
    unresolved: Vec<String>,
}

/// Judges every `MISMATCH` line (and the operands on the line after it) of a run's output.
fn judge(log: &str) -> Verdict {
    let mismatch =
        Regex::new(r"MISMATCH (\w+) insn=([0-9A-F]+) .*?: r\d+ got ([0-9A-F_]+) exp ([0-9A-F_]+)")
            .expect("pattern");
    let operands =
        Regex::new(r"ra=([0-9A-F_]+) rb=([0-9A-F_]+) rt/rc=([0-9A-F_]+)").expect("pattern");
    let words = |s: &str| -> Vec<u32> {
        s.split('_')
            .map(|w| u32::from_str_radix(w, 16).expect("hex word"))
            .collect()
    };
    let mut verdict = Verdict::default();
    let mut lines = log.lines().peekable();
    while let Some(line) = lines.next() {
        if !line.contains("MISMATCH") {
            continue;
        }
        let next = lines.peek().copied().unwrap_or_default();
        let (Some(result), Some(inputs)) = (mismatch.captures(line), operands.captures(next))
        else {
            verdict.unresolved.push(line.trim().into());
            continue;
        };
        let op = &result[1];
        let insn = u32::from_str_radix(&result[2], 16).expect("hex insn");
        let (got, exp) = (words(&result[3]), words(&result[4]));
        let regs = [1, 2, 3].map(|r| words(&inputs[r]));
        for k in (0..4).filter(|&k| got[k] != exp[k]) {
            match isa::lane(op, insn, regs.each_ref().map(|r| r[k])) {
                isa::Lane::Undefined => verdict.undefined += 1,
                isa::Lane::Exact(w) if w == got[k] => verdict.ours += 1,
                other => verdict.unresolved.push(format!(
                    "{op} insn={insn:08X} lane {k}: ours {:08X} rpcs3 {:08X} isa {other:X?}",
                    got[k], exp[k]
                )),
            }
        }
    }
    verdict
}

/// Each `<insn hex> <pc hex>` line of `cases` lifted on its own, as the C functions and the
/// `g_lc_cases` table that `spu_interp_diff_test.c --lifted` runs. A function the lifted code
/// refers to becomes a stub that records the call.
fn lifted_cases(cases: &str) -> String {
    let symbol = Regex::new(r"c\d+_spu_func_([0-9A-Fa-f]{8})").expect("pattern");
    let mut out = String::new();
    let mut table = String::new();
    let mut n = 0;
    for (i, line) in cases.lines().enumerate() {
        let hex = |s: &str| u32::from_str_radix(s, 16).expect("hex");
        let (insn, pc) = line.split_once(' ').expect("`insn pc`");
        let (insn, pc) = (hex(insn), hex(pc));
        let mut l = Lifter::new(false, &format!("c{i}_"), false);
        l.func_starts.insert(pc + 4);
        let k = l.lift_function(&[spu_disasm::decode(insn, pc)], pc, pc + 4, &[], None);
        let f = &l.functions[k];
        let body = f.body.join("\n");
        let callees: BTreeSet<(&str, &str)> = symbol
            .captures_iter(&body)
            .map(|c| c.extract::<1>())
            .map(|(name, [target])| (name, target))
            .filter(|(name, _)| *name != f.name)
            .collect();
        for (name, target) in callees {
            let _ = writeln!(
                out,
                "static void {name}(spu_context* ctx) {{ ctx->pc = 0x{target}u; g_lc_called = 1; g_lc_target = 0x{target}u; }}"
            );
        }
        let _ = writeln!(
            out,
            "static void {}(spu_context* ctx) {{\n{body}\n}}",
            f.name
        );
        let _ = writeln!(table, "    {{ 0x{insn:08X}u, 0x{pc:X}u, {} }},", f.name);
        n += 1;
    }
    format!(
        "{out}static const struct {{ uint32_t insn, pc; void (*fn)(spu_context*); }} g_lc_cases[] = {{\n{table}}};\n#define LC_NCASES {n}\n"
    )
}

/// Runs a differential binary and fails on any mismatch the ISA doesn't settle in our favour.
fn check(exe: &Path, args: &[&str]) {
    // Every mismatch goes to the judge, not the first few of each operation.
    let o = Run::new(exe)
        .args(args)
        .env("SPU_DIFF_SHOW", "1000000")
        .timeout(600)
        .output();
    let summary: Vec<&str> = o
        .stdout
        .lines()
        .filter(|l| l.contains("trials:") || l.contains("corrupted"))
        .collect();
    assert!(
        o.status.code().is_some_and(|c| c < 2) && !summary.is_empty(),
        "the run did not finish: {}\n{}",
        o.status,
        o.stderr
    );
    println!("{}", summary.join("\n"));
    assert!(
        !o.stdout.contains("corrupted"),
        "an instruction wrote outside its quadword"
    );
    let v = judge(&o.stdout);
    println!(
        "{} lane(s) where ours is the ISA's exact result and RPCS3's is not, {} the ISA leaves undefined",
        v.ours, v.undefined
    );
    assert!(
        v.unresolved.is_empty(),
        "{} unresolved mismatch(es):\n{}",
        v.unresolved.len(),
        v.unresolved[..v.unresolved.len().min(20)].join("\n")
    );
}

#[test]
#[ignore = "needs a local RPCS3 checkout in RPCS3_SRC"]
fn spu_interpreter_and_lifter_match_rpcs3() {
    let rpcs3 = std::env::var_os("RPCS3_SRC").expect("RPCS3_SRC names an RPCS3 checkout");
    let rpcs3 = Path::new(&rpcs3);
    let s = Scratch::new(TMP, "spu_diff");
    oracle::write(rpcs3, &s);
    let oracle = Build::cxx()
        .std("c++20")
        .opt("-O2")
        .arg(&["-ffp-model=strict"])
        .inc_path(harness("spu_diff"))
        .inc_path(s.path())
        .inc_path(rpcs3.join("rpcs3"))
        .inc_path(rpcs3)
        .inc_path(rpcs3.join("3rdparty/asmjit/asmjit/src"))
        .path(s.join("oracle_src.cpp"))
        .object(&s.join("oracle.o"));
    let differ = Build::cxx()
        .opt("-O2")
        .inc(&["runtime/spu", "runtime/spu/tests"])
        .inc_path(harness("spu_diff"))
        .inc_path(s.path())
        .path(oracle)
        .path(harness("spu_diff/spu_interp_diff_test.c"))
        .fixture();

    let interp = differ.clone().rust().build(&s.join("interp"));
    let cases = Run::new(&interp).arg("--emit-cases").ok().stdout;
    check(&interp, &[]);

    s.write("lifted_cases.inc", lifted_cases(&cases));
    let lifted = differ
        .arg(&["-fwrapv", "-DLIFTED_CASES_INC=\"lifted_cases.inc\""])
        .build(&s.join("lifted"));
    check(&lifted, &["--lifted"]);
}

#[test]
fn isa_float_results() {
    use isa::{Lane, lane};
    let one = 0x3F80_0000;
    let max = 0x7FFF_FFFF;
    let min = 0x0080_0000;
    let exact = |op, args| match lane(op, 0, args) {
        Lane::Exact(w) => w,
        other => panic!("{op}: {other:?}"),
    };
    assert_eq!(exact("fa", [one, one, 0]), 0x4000_0000);
    // Truncated, however small the other operand: 1 - 2^-126 and 1 + 2^-126.
    assert_eq!(exact("fs", [one, min, 0]), 0x3F7F_FFFF);
    assert_eq!(exact("fa", [one, min, 0]), one);
    assert_eq!(exact("fa", [max, max, 0]), max);
    assert_eq!(exact("fm", [max, max | 1 << 31, 0]), u32::MAX);
    assert_eq!(exact("fm", [min, 0x3F00_0000, 0]), 0);
    // The product is not truncated before the sum: (1 + 2^-23)^2 - (1 + 2^-22) = 2^-46.
    assert_eq!(
        exact("fms", [0x3F80_0001, 0x3F80_0001, 0x3F80_0002]),
        0x2880_0000
    );
    assert_eq!(exact("fceq", [0, 1 << 31, 0]), u32::MAX);
    assert_eq!(exact("fcgt", [max, 0x7F80_0000, 0]), u32::MAX);
    let conv = |op, i8: u32, a| lane(op, i8 << 14, [a, 0, 0]);
    assert_eq!(conv("cflts", 173, 0xBFC0_0000), Lane::Exact(u32::MAX));
    assert_eq!(conv("cflts", 173, max), Lane::Exact(0x7FFF_FFFF));
    assert_eq!(conv("cflts", 173, u32::MAX), Lane::Exact(0x8000_0000));
    assert_eq!(conv("cfltu", 173, 0xBF80_0000), Lane::Exact(0));
    assert_eq!(conv("cfltu", 174, one), Lane::Undefined);
    assert_eq!(conv("csflt", 155, u32::MAX), Lane::Exact(0xBF80_0000));
    assert_eq!(conv("cuflt", 155, u32::MAX), Lane::Exact(0x4F7F_FFFF));
    assert_eq!(lane("a", 0, [0; 3]), Lane::NotJudged);
}
