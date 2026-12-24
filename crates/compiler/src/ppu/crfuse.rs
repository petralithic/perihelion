//! Compare-and-branch fusion with real liveness, for the Rust lifter's output.
//!
//! A PPU compare writes a CR field and the conditional branch after it tests one bit of it.
//! Lifted literally that is a read-modify-write of `ctx->cr` in memory and a reload, for
//! every compare, even when nothing reads the field again. When the field is dead after the
//! branch on both paths, the two lines become one C comparison and the CR write goes.
//!
//! The Python lifter's `_fuse_cr` (kept as [`super::emit::fuse_cr`] for `--compat`) never
//! fired: it expects branches that test a field with a mask, but the lifter writes every
//! conditional branch as a one-bit test. Its liveness scan was also linear, so a loop back
//! to a read above the compare would have slipped through.
//!
//! Liveness here is a backward data-flow over the body's lines, per CR bit:
//! - a line reads the bits it shifts out of `ctx->cr`, or all of them when it uses the
//!   register any other way (`mfcr`);
//! - a full write of a field (a compare, a record form, `stwcx.`, `mcrf`) kills it;
//! - `return` keeps the non-volatile fields cr2 to cr4 live (the caller may read them); the
//!   volatile ones are dead there, as the ABI makes them;
//! - a call reads the non-volatile fields and leaves the volatile ones alone (no callee reads
//!   its caller's volatile fields);
//! - a tail transfer to another fragment (`g_trampoline_fn`), an indirect jump, or running
//!   off the end of the body keeps everything live, since the code there is the same
//!   function's.

use regex::Regex;
use std::collections::HashMap;
use std::sync::LazyLock;

/// cr2, cr3 and cr4: the fields a callee must preserve.
const NONVOLATILE: u32 = 0x00FF_F000;
const ALL: u32 = u32::MAX;

static CRSET: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^\{ (?P<ta>[A-Za-z0-9_]+) a = (?P<a>.*?); (?P<tb>[A-Za-z0-9_]+) b = (?P<b>.*?); uint32_t cr_val = (?P<val>.*?); ctx->cr = \(ctx->cr & ~\(0xFu << (?P<shift>\d+)\)\) \| \(cr_val << (?P<shift2>\d+)\); \}$",
    )
    .expect("regex")
});
static GOTO: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"goto (loc_[0-9A-Fa-f]+);").expect("regex"));
static WORD_A: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\ba\b").expect("regex"));
static WORD_B: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\bb\b").expect("regex"));

/// What one body line does to the CR, as the data-flow sees it.
#[derive(Default, Clone)]
struct Line {
    gen_bits: u32,
    kill: u32,
    /// Bits live after the line however control leaves it (an exit's demand).
    exit: u32,
    falls_through: bool,
    targets: Vec<usize>,
    /// A `goto` to a label this body doesn't have: treat as everything live.
    unknown_target: bool,
}

/// Bits `ctx->cr` reads and full-field writes in `line`, as `(reads, kills)`.
pub(super) fn cr_uses(line: &str) -> (u32, u32) {
    let mut reads = 0u32;
    let mut kills = 0u32;
    let conditional = line.starts_with("if ");
    let mut from = 0;
    while let Some(p) = line[from..].find("ctx->cr") {
        let at = from + p;
        from = at + "ctx->cr".len();
        let rest = &line[from..];
        let before = &line[..at];
        if rest.starts_with('_') || rest.starts_with(|c: char| c.is_ascii_alphanumeric()) {
            continue;
        }
        if before.ends_with("ctx->cr = (") && rest.starts_with(" & ") {
            // The read half of a read-modify-write: it keeps the other fields.
            continue;
        }
        if let Some(r) = rest.strip_prefix(" = ") {
            if !conditional {
                kills |= field_write(r);
            }
            continue;
        }
        if let Some(r) = rest.strip_prefix(" >> (31 - ") {
            let n: String = r.chars().take_while(char::is_ascii_digit).collect();
            match n.parse::<u32>() {
                Ok(n) if n < 32 => reads |= 1 << (31 - n),
                _ => reads = ALL,
            }
            continue;
        }
        if let Some(r) = rest.strip_prefix(" >> ") {
            let n: String = r.chars().take_while(char::is_ascii_digit).collect();
            let tail = &r[n.len()..];
            match n.parse::<u32>() {
                Ok(n) if n < 32 && tail.starts_with(") & 1)") => reads |= 1 << n,
                Ok(n) if n < 32 => reads |= 0xFu32 << n,
                _ => reads = ALL,
            }
            continue;
        }
        reads = ALL;
    }
    (reads, kills & !reads)
}

/// The field mask a `ctx->cr = (ctx->cr & ...) | ...` assignment fully replaces.
fn field_write(rhs: &str) -> u32 {
    if let Some(r) = rhs.strip_prefix("(ctx->cr & ~(0xFu << ") {
        let n: String = r.chars().take_while(char::is_ascii_digit).collect();
        if let Ok(n) = n.parse::<u32>()
            && n < 32
            && n % 4 == 0
        {
            return 0xF << n;
        }
        return 0;
    }
    if rhs.starts_with("(ctx->cr & 0x0FFFFFFFu) | ") {
        return 0xF000_0000;
    }
    if rhs.starts_with("(ctx->cr & ~0x0F000000u) | ") {
        return 0x0F00_0000;
    }
    0
}

fn is_label(line: &str) -> bool {
    line.ends_with(':') && line.starts_with("loc_")
}

fn facts(body: &[&str]) -> Vec<Line> {
    let labels: HashMap<&str, usize> = body
        .iter()
        .enumerate()
        .filter(|(_, l)| is_label(l))
        .map(|(i, l)| (l.trim_end_matches(':'), i))
        .collect();
    body.iter()
        .map(|&l| {
            if is_label(l) {
                return Line {
                    falls_through: true,
                    ..Line::default()
                };
            }
            let (reads, kill) = cr_uses(l);
            let conditional = l.starts_with("if ");
            let tramp = l.contains("g_trampoline_fn");
            let indirect = l.contains("ps3_indirect_call");
            let ret = l.contains("return");
            let call = !tramp
                && (l.contains("func_")
                    || (indirect && !ret)
                    || l.contains("ps3_hle_call")
                    || l.contains("lv2_syscall"));
            let exit = if !ret {
                0
            } else if tramp || indirect || l.contains("ppu_straight_run") {
                ALL
            } else {
                NONVOLATILE
            };
            let terminator = !conditional
                && (l.starts_with("return")
                    || l.starts_with("goto ")
                    || l.starts_with("{ g_trampoline_fn")
                    || l.starts_with("switch ")
                    || (indirect && ret));
            let mut unknown_target = false;
            let targets = GOTO
                .captures_iter(l)
                .filter_map(|c| {
                    let t = labels.get(&c[1]).copied();
                    unknown_target |= t.is_none();
                    t
                })
                .collect();
            Line {
                gen_bits: reads | if call { NONVOLATILE } else { 0 },
                kill,
                exit,
                falls_through: !terminator,
                targets,
                unknown_target,
            }
        })
        .collect()
}

/// The CR bits live on entry to each line.
fn live_in(lines: &[Line]) -> Vec<u32> {
    let n = lines.len();
    let mut live = vec![0u32; n];
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            let l = &lines[i];
            let mut out = if l.unknown_target { ALL } else { l.exit };
            if l.falls_through {
                out |= if i + 1 < n { live[i + 1] } else { ALL };
            }
            for &t in &l.targets {
                out |= live[t];
            }
            let new = l.gen_bits | (out & !l.kill);
            if new != live[i] {
                live[i] = new;
                changed = true;
            }
        }
    }
    live
}

/// `if (((ctx->cr >> B) & 1)) goto T;` (or `return;`) or its negation, as
/// `(negated, B, "goto T;" or "return;")`.
fn bit_branch(line: &str) -> Option<(bool, u32, &str)> {
    let (neg, rest) = if let Some(r) = line.strip_prefix("if (((ctx->cr >> ") {
        (false, r)
    } else {
        (true, line.strip_prefix("if ((!((ctx->cr >> ")?)
    };
    let digits = rest.find(|c: char| !c.is_ascii_digit())?;
    let bit = rest[..digits].parse::<u32>().ok().filter(|&b| b < 32)?;
    let tail = if neg { ") & 1))) " } else { ") & 1)) " };
    let stmt = rest[digits..].strip_prefix(tail)?;
    let ok = stmt == "return;"
        || stmt
            .strip_prefix("goto loc_")
            .and_then(|t| t.strip_suffix(';'))
            .is_some_and(|t| !t.is_empty() && t.bytes().all(|b| b.is_ascii_hexdigit()));
    ok.then_some((neg, bit, stmt))
}

/// The C condition for the CR bit `mask` of a compare whose `cr_val` is `val`, with the
/// operands cast to the compare's own declared types so the comparison is the same one.
fn condition(val: &str, mask: u32, ta: &str, a: &str, tb: &str, b: &str) -> Option<String> {
    let val = val.strip_suffix(" | PPU_SO(ctx)").map_or(val, |v| {
        v.strip_prefix('(')
            .and_then(|v| v.strip_suffix(')'))
            .unwrap_or(v)
    });
    let a = format!("(({ta})({a}))");
    let b = format!("(({tb})({b}))");
    if matches!(ta, "float" | "double") {
        let (u, rest) = val.strip_prefix('(')?.split_once(") ? 1 : ")?;
        if val.contains("PPU_SO") || u != "a != a || b != b" {
            return None;
        }
        let sub = |e: &str| {
            let e = WORD_A.replace_all(e, regex::NoExpand(&a)).into_owned();
            WORD_B.replace_all(&e, regex::NoExpand(&b)).into_owned()
        };
        if rest != "(a < b) ? 8 : (a > b) ? 4 : 2" {
            return None;
        }
        // An unordered compare sets only bit 1, and C's <, > and == are false on a NaN.
        return Some(match mask {
            8 => format!("({a} < {b})"),
            4 => format!("({a} > {b})"),
            2 => format!("({a} == {b})"),
            1 => sub("(a != a || b != b)"),
            _ => return None,
        });
    }
    if val != "(a < b) ? 8 : (a > b) ? 4 : 2" || ta != tb {
        return None;
    }
    let op = match mask {
        8 => "<",
        4 => ">",
        2 => "==",
        _ => return None,
    };
    Some(format!("({a} {op} {b})"))
}

/// At most this many lines may sit between a compare and its branch.
const MAX_BETWEEN: usize = 8;

static REG: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"ctx->(gpr|fpr)\[(\d+)\]").expect("regex"));

/// Whether `line` can run before a fused compare's condition instead of after it: it
/// touches no CR, doesn't branch, call or leave, and writes none of the registers in `regs`.
fn movable(line: &str, regs: &[(String, String)]) -> bool {
    if line.starts_with("if ")
        || line.ends_with(':')
        || [
            "ctx->cr",
            "goto",
            "return",
            "func_",
            "ps3_",
            "lv2_",
            "g_trampoline_fn",
            "DRAIN",
        ]
        .iter()
        .any(|k| line.contains(k))
    {
        return false;
    }
    // A register indexed by a variable (lswi, lmw loops) could be any of them.
    for kind in ["ctx->gpr[", "ctx->fpr["] {
        let mut from = 0;
        while let Some(p) = line[from..].find(kind) {
            from += p + kind.len();
            if !line[from..].starts_with(|c: char| c.is_ascii_digit()) {
                return false;
            }
        }
    }
    regs.iter().all(|(kind, n)| {
        let reg = format!("ctx->{kind}[{n}]");
        !line.contains(&format!("&{reg}"))
            && line.match_indices(&reg).all(|(at, _)| {
                let rest = line[at + reg.len()..].trim_start();
                (!rest.starts_with('=') || rest.starts_with("=="))
                    && ![
                        "+=", "-=", "*=", "/=", "|=", "&=", "^=", "<<=", ">>=", "++", "--",
                    ]
                    .iter()
                    .any(|op| rest.starts_with(op))
            })
    })
}

/// Fuse each compare whose field is dead after the one-bit branch that reads it, right
/// below it or after a few lines that don't touch its operands or the CR.
#[must_use]
pub fn fuse_cr<S: AsRef<str>>(body: &[S]) -> Vec<String> {
    let trimmed: Vec<&str> = body.iter().map(|l| l.as_ref().trim()).collect();
    let n = trimmed.len();
    let candidates: Vec<usize> = (0..n.saturating_sub(1))
        .filter(|&i| trimmed[i].starts_with("{ ") && trimmed[i].contains("cr_val"))
        .collect();
    if candidates.is_empty() {
        return body.iter().map(|l| l.as_ref().to_owned()).collect();
    }
    let lines = facts(&trimmed);
    let live = live_in(&lines);
    let labels: HashMap<&str, usize> = trimmed
        .iter()
        .enumerate()
        .filter(|(_, l)| is_label(l))
        .map(|(i, l)| (l.trim_end_matches(':'), i))
        .collect();
    let mut fused: HashMap<usize, (usize, String)> = HashMap::new();
    for i in candidates {
        let Some(set) = CRSET.captures(trimmed[i]) else {
            continue;
        };
        let regs: Vec<(String, String)> = REG
            .captures_iter(&format!("{} {}", &set["a"], &set["b"]))
            .map(|c| (c[1].to_string(), c[2].to_string()))
            .collect();
        let mut j = i + 1;
        while j < n && j - i <= MAX_BETWEEN && bit_branch(trimmed[j]).is_none() {
            if !movable(trimmed[j], &regs) {
                break;
            }
            j += 1;
        }
        if j >= n {
            continue;
        }
        let Some((neg, bit, target)) = bit_branch(trimmed[j]) else {
            continue;
        };
        let Ok(shift) = set["shift"].parse::<u32>() else {
            continue;
        };
        if set["shift2"] != set["shift"] || shift % 4 != 0 || bit < shift || bit >= shift + 4 {
            continue;
        }
        let taken = match target.strip_prefix("goto ") {
            Some(label) => match labels.get(label.trim_end_matches(';')) {
                Some(&t) => live[t],
                None => continue,
            },
            None => NONVOLATILE,
        };
        let after = if j + 1 < n { live[j + 1] } else { ALL };
        if (after | taken) & (0xF << shift) != 0 {
            continue;
        }
        let Some(cond) = condition(
            &set["val"],
            1 << (bit - shift),
            &set["ta"],
            &set["a"],
            &set["tb"],
            &set["b"],
        ) else {
            continue;
        };
        let cond = if neg { format!("(!{cond})") } else { cond };
        let branch = body[j].as_ref();
        let ind = &branch[..branch.len() - branch.trim_start().len()];
        let note = format!("/* CR fusion: {} cmp, field shift {shift} */", &set["ta"]);
        let text = if j == i + 1 {
            format!("{ind}if {cond} {target}  {note}")
        } else {
            let between = trimmed[i + 1..j].join(" ");
            format!("{ind}{{ const bool _cf = {cond}; {between} if (_cf) {target} }}  {note}")
        };
        fused.insert(i, (j, text));
    }
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        if let Some((j, line)) = fused.remove(&i) {
            out.push(line);
            i = j + 1;
        } else {
            out.push(body[i].as_ref().to_owned());
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const CMPW: &str = "{ int64_t a = (int32_t)ctx->gpr[5]; int64_t b = (int32_t)ctx->gpr[4]; uint32_t cr_val = ((a < b) ? 8 : (a > b) ? 4 : 2) | PPU_SO(ctx); ctx->cr = (ctx->cr & ~(0xFu << 28)) | (cr_val << 28); }";
    const CMPLWI7: &str = "{ uint64_t a = (uint32_t)ctx->gpr[3]; uint64_t b = (uint64_t)0x372; uint32_t cr_val = ((a < b) ? 8 : (a > b) ? 4 : 2) | PPU_SO(ctx); ctx->cr = (ctx->cr & ~(0xFu << 0)) | (cr_val << 0); }";
    const FCMPU1: &str = "{ double a = ctx->fpr[0]; double b = ctx->fpr[13]; uint32_t cr_val = (a != a || b != b) ? 1 : (a < b) ? 8 : (a > b) ? 4 : 2; ctx->cr = (ctx->cr & ~(0xFu << 24)) | (cr_val << 24); }";
    const CMPW_CR2: &str = "{ int64_t a = (int32_t)ctx->gpr[5]; int64_t b = (int64_t)0; uint32_t cr_val = ((a < b) ? 8 : (a > b) ? 4 : 2) | PPU_SO(ctx); ctx->cr = (ctx->cr & ~(0xFu << 20)) | (cr_val << 20); }";

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| (*x).to_string()).collect()
    }

    /// The lifter's real branch shape (a one-bit test); the Python pass never matched it.
    #[test]
    fn fuses_the_one_bit_branch_the_lifter_writes() {
        let body = s(&[
            CMPW,
            "if (((ctx->cr >> 29) & 1)) goto loc_10;",
            "ctx->gpr[4] = 1;",
            "loc_10:",
            "return;",
        ]);
        let out = fuse_cr(&body);
        assert_eq!(
            out[0],
            "if (((int64_t)((int32_t)ctx->gpr[5])) == ((int64_t)((int32_t)ctx->gpr[4]))) goto loc_10;  /* CR fusion: int64_t cmp, field shift 28 */"
        );
        assert_eq!(out.len(), 4);
        // The old pass leaves the same body alone.
        assert_eq!(super::super::emit::fuse_cr(&body), body);
    }

    #[test]
    fn negated_unsigned_and_fp_branches() {
        let body = s(&[
            CMPLWI7,
            "if ((!((ctx->cr >> 3) & 1))) goto loc_10;",
            FCMPU1,
            "if (((ctx->cr >> 26) & 1)) goto loc_10;",
            "loc_10:",
            "return;",
        ]);
        let out = fuse_cr(&body);
        assert_eq!(out.len(), 4);
        assert_eq!(
            out[0],
            "if (!(((uint64_t)((uint32_t)ctx->gpr[3])) < ((uint64_t)((uint64_t)0x372)))) goto loc_10;  /* CR fusion: uint64_t cmp, field shift 0 */"
        );
        assert_eq!(
            out[1],
            "if (((double)(ctx->fpr[0])) > ((double)(ctx->fpr[13]))) goto loc_10;  /* CR fusion: double cmp, field shift 24 */"
        );
    }

    #[test]
    fn keeps_a_field_a_loop_reads_above_the_compare() {
        let body = s(&[
            "loc_8:",
            "if (((ctx->cr >> 30) & 1)) goto loc_20;",
            CMPW,
            "if (((ctx->cr >> 29) & 1)) goto loc_10;",
            "loc_10:",
            "goto loc_8;",
            "loc_20:",
            "return;",
        ]);
        assert_eq!(fuse_cr(&body), body);
    }

    #[test]
    fn keeps_a_field_read_later_or_by_mfcr() {
        let later = s(&[
            CMPW,
            "if (((ctx->cr >> 29) & 1)) goto loc_10;",
            "loc_10:",
            "if (((ctx->cr >> 31) & 1)) goto loc_20;",
            "loc_20:",
            "return;",
        ]);
        assert_eq!(fuse_cr(&later), later);
        let mfcr = s(&[
            CMPW,
            "if (((ctx->cr >> 29) & 1)) goto loc_10;",
            "ctx->gpr[12] = ctx->cr;",
            "loc_10:",
            "return;",
        ]);
        assert_eq!(fuse_cr(&mfcr), mfcr);
    }

    #[test]
    fn volatile_fields_die_at_calls_and_returns_but_not_at_fragment_exits() {
        let call = s(&[
            CMPW,
            "if (((ctx->cr >> 29) & 1)) goto loc_10;",
            "ctx->lr = 0x0002A218; func_0016ACA8(ctx); DRAIN_TRAMPOLINE(ctx);",
            "loc_10:",
            "return;",
        ]);
        assert_eq!(fuse_cr(&call).len(), 4);
        let tramp = s(&[
            CMPW,
            "if (((ctx->cr >> 29) & 1)) goto loc_10;",
            "loc_10:",
            "{ g_trampoline_fn = (void(*)(void*))func_00010000; return; }",
        ]);
        assert_eq!(fuse_cr(&tramp), tramp);
        let off_the_end = s(&[CMPW, "if (((ctx->cr >> 29) & 1)) goto loc_10;", "loc_10:"]);
        assert_eq!(fuse_cr(&off_the_end), off_the_end);
    }

    #[test]
    fn nonvolatile_fields_stay_live_at_returns_and_calls() {
        let ret = s(&[
            CMPW_CR2,
            "if (((ctx->cr >> 21) & 1)) goto loc_10;",
            "loc_10:",
            "return;",
        ]);
        assert_eq!(fuse_cr(&ret), ret);
        let killed = s(&[
            CMPW_CR2,
            "if (((ctx->cr >> 21) & 1)) goto loc_10;",
            "loc_10:",
            CMPW_CR2,
            "ctx->gpr[3] = (ctx->cr >> 20) & 0xF;",
            "return;",
        ]);
        // The first compare's field is written again before anything reads it, so it goes even
        // though cr2 is live at the return.
        let out = fuse_cr(&killed);
        assert_eq!(out.len(), killed.len() - 1);
        assert!(out[0].contains("CR fusion"));
    }

    /// Compilers schedule work between a compare and its branch; the lifter keeps that order.
    #[test]
    fn fuses_across_lines_that_leave_the_operands_alone() {
        let body = s(&[
            CMPW,
            "vm_write32(ctx->gpr[4] + 0x14, ctx->gpr[6]);",
            "ctx->gpr[9] = ppc_rldicl(ctx->gpr[4], 0, 32);",
            "if (((ctx->cr >> 29) & 1)) goto loc_10;",
            "ctx->gpr[3] = 0;",
            "loc_10:",
            "return;",
        ]);
        let out = fuse_cr(&body);
        assert_eq!(
            out[0],
            "{ const bool _cf = (((int64_t)((int32_t)ctx->gpr[5])) == ((int64_t)((int32_t)ctx->gpr[4]))); vm_write32(ctx->gpr[4] + 0x14, ctx->gpr[6]); ctx->gpr[9] = ppc_rldicl(ctx->gpr[4], 0, 32); if (_cf) goto loc_10; }  /* CR fusion: int64_t cmp, field shift 28 */"
        );
        assert_eq!(out.len(), 4);
    }

    #[test]
    fn stops_at_a_line_that_writes_an_operand_or_the_cr() {
        for mid in [
            "ctx->gpr[4] = ctx->gpr[3] | ctx->gpr[3];",
            "ctx->gpr[5] += 0x10;",
            "{ uint64_t tmp = vm_read64(ctx->gpr[1]); memcpy(&ctx->gpr[5], &tmp, 8); }",
            "{ uint32_t r = 3; ctx->gpr[r] = 0; }",
            "ctx->cr = (ctx->cr & 0x0FFFFFFFu) | 0;",
            "ctx->lr = 0x10; func_00010000(ctx); DRAIN_TRAMPOLINE(ctx);",
        ] {
            let body = s(&[
                CMPW,
                mid,
                "if (((ctx->cr >> 29) & 1)) goto loc_10;",
                "loc_10:",
                "return;",
            ]);
            assert_eq!(fuse_cr(&body), body, "{mid}");
        }
    }

    #[test]
    fn fuses_a_conditional_return_on_a_volatile_field() {
        let body = s(&[CMPW, "if ((!((ctx->cr >> 30) & 1))) return;", "return;"]);
        assert_eq!(
            fuse_cr(&body)[0],
            "if (!(((int64_t)((int32_t)ctx->gpr[5])) > ((int64_t)((int32_t)ctx->gpr[4])))) return;  /* CR fusion: int64_t cmp, field shift 28 */"
        );
        let cr2 = s(&[
            CMPW_CR2,
            "if (((ctx->cr >> 21) & 1)) return;",
            "ctx->gpr[3] = 0;",
            "loc_10:",
        ]);
        assert_eq!(fuse_cr(&cr2), cr2);
    }

    #[test]
    fn reads_and_writes_are_classified() {
        assert_eq!(cr_uses("ctx->gpr[12] = ctx->cr;"), (ALL, 0));
        assert_eq!(cr_uses(CMPW), (0, 0xF000_0000));
        assert_eq!(
            cr_uses(
                "{ uint32_t field = (ctx->cr >> 24) & 0xF; ctx->cr = (ctx->cr & ~(0xFu << 4)) | (field << 4); }"
            ),
            (0x0F00_0000, 0xF0)
        );
        assert_eq!(
            cr_uses(
                "{ uint32_t a = (ctx->cr >> (31 - 0)) & 1; uint32_t b = (ctx->cr >> (31 - 8)) & 1; ctx->cr = (ctx->cr & ~(1u << (31 - 0))) | ((a ^ b) << (31 - 0)); }"
            ),
            (0x8080_0000, 0)
        );
        assert_eq!(cr_uses("if (((ctx->cr >> 2) & 1)) goto loc_1;"), (4, 0));
    }
}
