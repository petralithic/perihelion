//! The SPU lifter (ps3recomp's `tools/spu_lifter.py`): SPU code to C for the runtime's
//! `spu_context`, one C function per detected function, written byte for byte as the
//! Python wrote it.
//!
//! - [`analysis`]: which `bi` sites are returns or computed jumps, and `--merge-chunks`
//!   groups.
//! - [`passes`]: the optional body rewrites (`--reg-cache`, `--fx-blocks`, `--st-fuse`).
//! - [`cli`]: the command line, the boundary options and the output files.
//!
//! Each instruction becomes one C statement wiring guest registers to the runtime's
//! `spu_*` helpers (`runtime/spu/spu_helpers.h`); control flow leaves a function through
//! the trampoline (`SPU_TRAMP_OF`) so the host stack stays bounded.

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
    clippy::struct_excessive_bools,
    reason = "local-store casts, Python-shaped functions and the Python's flag sets"
)]

pub mod analysis;
pub mod cli;
pub mod passes;

use super::spu_disasm::{Insn, Mnemonic as M, is_channel_name};
use super::spu_functions::is_resuming_stop_code;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write;

/// Whether `[start, end)` is a halt (`br .`): NOPs and an unconditional branch back into itself.
fn is_halt_loop(insns: &[Insn], start: u32, end: u32) -> bool {
    let lo = insns.partition_point(|i| i.addr < start);
    let hi = insns.partition_point(|i| i.addr < end);
    let body = &insns[lo..hi.max(lo)];
    body.iter()
        .all(|i| matches!(i.mn, M::Nop | M::Lnop | M::Br | M::Bra))
        && body.last().is_some_and(|last| {
            matches!(last.mn, M::Br | M::Bra)
                && branch_target(last).is_some_and(|t| start <= t && t < end)
        })
}

/// One lifted C function: a guest function, a `--regions` region (static, entered by
/// address) or a region's per-entry stub.
#[derive(Clone, Debug, Default)]
pub struct LiftedFunction {
    pub name: String,
    pub start: u32,
    pub end: u32,
    pub body: Vec<String>,
    pub region_entries: Vec<u32>,
    pub is_region: bool,
}

/// The lifter's state across functions.
#[derive(Debug, Default)]
pub struct Lifter {
    /// `--reloc`: every address derived from the code's own position moves with it.
    pub reloc: bool,
    pub trace: bool,
    /// Symbol prefix, always ending in `_` when set.
    pub prefix: String,
    pub functions: Vec<LiftedFunction>,
    pub call_targets: BTreeSet<u32>,
    pub branch_targets: BTreeSet<u32>,
    /// Unsupported mnemonics in first-seen order with their counts.
    pub unsupported: Vec<(&'static str, u64)>,
    /// `bi $r0` sites that are computed jumps ([`analysis::bi_r0_jumps`]).
    pub bi_r0_jump: HashSet<u32>,
    /// `bi $rN` sites that are link-register returns ([`analysis::link_returns`]).
    pub link_return: HashSet<u32>,
    /// Every function start, for fall-through chaining and merged-entry checks.
    pub func_starts: HashSet<u32>,
    pub reg_cache: bool,
    pub fx_blocks: bool,
    pub st_fuse: bool,
    /// What the Python wrote to stderr.
    pub stderr: String,
}

const HEADER_PREAMBLE: &str = include_str!("header_preamble.txt");

/// `'$r12'` → `"12"`; anything else comes back trimmed.
fn reg(token: &str) -> &str {
    let t = token.trim();
    t.strip_prefix("$r")
        .map(|r| &r[..r.bytes().take_while(u8::is_ascii_digit).count()])
        .filter(|d| !d.is_empty())
        .unwrap_or(t)
}

/// `'0x10($r4)'` → `("0x10", "4")`.
fn disp_base(token: &str) -> Option<(&str, &str)> {
    let t = token.trim();
    let digits_end = |s: &str, hex: bool| {
        s.bytes()
            .take_while(|b| {
                if hex {
                    b.is_ascii_hexdigit()
                } else {
                    b.is_ascii_digit()
                }
            })
            .count()
    };
    let neg = usize::from(t.starts_with('-'));
    let body = &t[neg..];
    let n = if let Some(h) = body.strip_prefix("0x") {
        let n = digits_end(h, true);
        (n > 0).then_some(2 + n)?
    } else {
        let n = digits_end(body, false);
        (n > 0).then_some(n)?
    };
    let disp = &t[..neg + n];
    let rest = t[neg + n..].strip_prefix("($r")?;
    let d = digits_end(rest, false);
    (d > 0 && rest[d..].starts_with(')')).then(|| (disp, &rest[..d]))
}

/// An immediate operand as a C constant (`_imm`): hex kept, decimal normalised, a
/// register token's number, else `0`.
fn imm(token: &str) -> String {
    let t = token.trim();
    if t.starts_with("0x") || t.starts_with("-0x") {
        return t.to_string();
    }
    if let Ok(v) = t.parse::<i128>() {
        return v.to_string();
    }
    if let Some(d) = t.strip_prefix("$r")
        && !d.is_empty()
        && d.bytes().all(|b| b.is_ascii_digit())
    {
        return d.to_string();
    }
    "0".into()
}

/// A channel operand as a C expression: its macro, or the number of a `chN`.
fn chan(token: &str) -> &str {
    let t = token.trim();
    if is_channel_name(t) {
        return t;
    }
    t.strip_prefix("ch")
        .map(|r| &r[..r.bytes().take_while(u8::is_ascii_digit).count()])
        .filter(|d| !d.is_empty())
        .unwrap_or(t)
}

/// The parameter channels lifted code latches itself instead of calling `spu_wrch`.
fn wrch_latch(ch: &str, v: &str) -> Option<String> {
    Some(match ch {
        "MFC_LSA" | "16" => format!("ctx->mfc_lsa = {v};"),
        "MFC_EAH" | "17" => format!("ctx->mfc_eah = {v};"),
        "MFC_EAL" | "18" => format!("ctx->mfc_eal = {v};"),
        "MFC_Size" | "19" => format!("ctx->mfc_size = {v};"),
        "MFC_TagID" | "20" => format!("ctx->mfc_tag = {v} & 0x1Fu;"),
        "MFC_WrTagMask" | "22" => format!("ctx->mfc_tag_mask = {v};"),
        _ => return None,
    })
}

fn g(r: impl std::fmt::Display) -> String {
    format!("ctx->gpr[{r}]")
}

/// Instructions that do not write their `rt` field.
pub const fn no_rt_write(mn: M) -> bool {
    matches!(
        mn,
        M::Stop
            | M::Stopd
            | M::Lnop
            | M::Nop
            | M::Sync
            | M::Syncc
            | M::Dsync
            | M::Bi
            | M::Iret
            | M::Biz
            | M::Binz
            | M::Bihz
            | M::Bihnz
            | M::Br
            | M::Bra
            | M::Brz
            | M::Brnz
            | M::Brhz
            | M::Brhnz
            | M::Hbr
            | M::Hbra
            | M::Hbrr
            | M::Stqd
            | M::Stqa
            | M::Stqr
            | M::Stqx
            | M::Wrch
            | M::Hgt
            | M::Hlgt
            | M::Heq
            | M::Hgti
            | M::Hlgti
            | M::Heqi
    )
}

/// The literal target of a direct branch (its last operand), or `None`.
pub fn branch_target(i: &Insn) -> Option<u32> {
    if !matches!(
        i.mn,
        M::Br | M::Brsl | M::Bra | M::Brasl | M::Brz | M::Brnz | M::Brhz | M::Brhnz
    ) {
        return None;
    }
    let ops = i.ops();
    let h = ops.last()?.strip_prefix("0x")?;
    u32::from_str_radix(h, 16).ok()
}

/// The condition on a register's preferred slot for a conditional branch.
fn cond(mn: M, r: &str) -> String {
    let word = format!("ctx->gpr[{r}]._u32[0]");
    let half = format!("ctx->gpr[{r}]._u16[0]");
    match mn {
        M::Brz | M::Biz => format!("{word} == 0"),
        M::Brhz | M::Bihz => format!("{half} == 0"),
        M::Brhnz | M::Bihnz => format!("{half} != 0"),
        _ => format!("{word} != 0"),
    }
}

/// The C helper of a two-register op, a one-register op, a register-and-immediate op, or
/// a shift/rotate by an immediate.
enum Form {
    Binary,
    Unary,
    Immediate,
    Shift,
}

const fn form(mn: M) -> Option<Form> {
    Some(match mn {
        M::A
        | M::Sf
        | M::Ah
        | M::Sfh
        | M::And
        | M::Or
        | M::Xor
        | M::Nand
        | M::Nor
        | M::Andc
        | M::Orc
        | M::Ceq
        | M::Ceqh
        | M::Ceqb
        | M::Cgt
        | M::Cgth
        | M::Cgtb
        | M::Clgt
        | M::Clgth
        | M::Clgtb
        | M::Mpy
        | M::Mpyu
        | M::Mpyh
        | M::Mpyhh
        | M::Mpys
        | M::Fa
        | M::Fs
        | M::Fm
        | M::Fi
        | M::Fceq
        | M::Fcgt
        | M::Fcmeq
        | M::Fcmgt
        | M::Dfa
        | M::Dfs
        | M::Dfm
        | M::Dfceq
        | M::Dfcmeq
        | M::Dfcgt
        | M::Dfcmgt
        | M::Mpyhhu
        | M::Eqv
        | M::Absdb
        | M::Avgb
        | M::Cg
        | M::Bg
        | M::Sumb
        | M::Shl
        | M::Shlh
        | M::Rot
        | M::Roth
        | M::Shlqbi
        | M::Rotqbi
        | M::Shlqby
        | M::Rotqby
        | M::Shlqbybi
        | M::Rotqbybi
        | M::Rotm
        | M::Rotma
        | M::Rothm
        | M::Rotmah
        | M::Rotqmbi
        | M::Rotqmby
        | M::Rotqmbybi
        | M::Cbx
        | M::Chx
        | M::Cwx
        | M::Cdx => Form::Binary,
        M::Clz
        | M::Cntb
        | M::Fscrrd
        | M::Gb
        | M::Gbh
        | M::Gbb
        | M::Fesd
        | M::Frds
        | M::Frsqest
        | M::Frest
        | M::Xsbh
        | M::Xshw
        | M::Xswd
        | M::Orx
        | M::Fsm
        | M::Fsmh
        | M::Fsmb
        | M::Mfspr => Form::Unary,
        M::Ai
        | M::Ahi
        | M::Sfi
        | M::Sfhi
        | M::Andi
        | M::Ori
        | M::Xori
        | M::Ceqi
        | M::Cgti
        | M::Clgti
        | M::Ceqbi
        | M::Ceqhi
        | M::Clgtbi
        | M::Clgthi
        | M::Cgthi
        | M::Cgtbi
        | M::Mpyi
        | M::Mpyui
        | M::Andhi
        | M::Andbi
        | M::Orhi
        | M::Orbi
        | M::Xorhi
        | M::Xorbi
        | M::Dftsv
        | M::Cflts
        | M::Cfltu
        | M::Csflt
        | M::Cuflt => Form::Immediate,
        M::Shli
        | M::Shlhi
        | M::Roti
        | M::Rothi
        | M::Rotmi
        | M::Rotmai
        | M::Rotmahi
        | M::Shlqbyi
        | M::Rotqbyi
        | M::Shlqbii
        | M::Rotqbii
        | M::Rothmi
        | M::Rotqmbii
        | M::Rotqmbyi
        | M::Cbd
        | M::Chd
        | M::Cwd
        | M::Cdd => Form::Shift,
        _ => return None,
    })
}

fn helper(mn: M) -> String {
    // The one helper not named after its mnemonic.
    if mn == M::Rotmah {
        "spu_rothma".into()
    } else {
        format!("spu_{}", mn.as_str())
    }
}

/// The `goto loc_XXXXXXXX;` statements in `c`: `(byte range, target)`.
fn gotos(c: &str) -> Vec<(std::ops::Range<usize>, u32)> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(p) = c[from..].find("goto loc_") {
        let at = from + p;
        let hex = &c[at + 9..];
        if hex.len() >= 9
            && hex.as_bytes()[..8]
                .iter()
                .all(|b| b.is_ascii_digit() || (b'A'..=b'F').contains(b))
            && hex.as_bytes()[8] == b';'
            && let Ok(t) = u32::from_str_radix(&hex[..8], 16)
        {
            out.push((at..at + 18, t));
            from = at + 18;
        } else {
            from = at + 1;
        }
    }
    out
}

impl Lifter {
    /// A lifter; a prefix without a trailing `_` gets one, with a note on stderr.
    pub fn new(trace: bool, prefix: &str, reloc: bool) -> Self {
        let mut l = Self {
            reloc,
            trace,
            ..Self::default()
        };
        l.prefix = prefix.to_string();
        if !prefix.is_empty() && !prefix.ends_with('_') {
            let _ = writeln!(
                l.stderr,
                "[spu_lifter] symbol prefix '{prefix}' has no trailing underscore; using '{prefix}_'"
            );
            l.prefix.push('_');
        }
        l
    }

    /// An address the code computed from its own position (`_A`/`_pc`).
    fn addr(&self, x: u32) -> String {
        if self.reloc {
            format!("((0x{x:X}u + ctx->ls_delta + (uint32_t)ctx->reloc_delta) & 0x3FFFFu)")
        } else {
            format!("0x{x:X}")
        }
    }

    /// Before a call that returns to `ret`: what keeps where this code is, and the address the call
    /// comes back to. In code that moves that is worked out here, since the called code can leave its
    /// own place in the context.
    fn save_deltas(&self, ret: u32) -> (String, String) {
        let ret = self.addr(ret);
        if self.reloc {
            let save = format!(
                "uint32_t _sd = ctx->ls_delta; const int32_t _rd = ctx->reloc_delta; const uint32_t _ret = {ret}; "
            );
            (save, "_ret".into())
        } else {
            (String::new(), ret)
        }
    }

    const fn restore_deltas(&self) -> &'static str {
        if self.reloc {
            " ctx->ls_delta = _sd; ctx->reloc_delta = _rd;"
        } else {
            ""
        }
    }

    fn tramp(&self, t: u32) -> String {
        format!(
            "ctx->pc = {}; SPU_TRAMP_OF(ctx) = {}spu_func_{t:08X}; return;",
            self.addr(t),
            self.prefix
        )
    }

    /// Lifts the instructions of `insns` (sorted by address) in `[start, end)`.
    /// `labels` are extra entry labels; `name` names a region function.
    pub fn lift_function(
        &mut self,
        insns: &[Insn],
        start: u32,
        end: u32,
        labels: &[u32],
        name: Option<String>,
    ) -> usize {
        let is_region = name.is_some();
        let mut func = LiftedFunction {
            name: name.unwrap_or_else(|| format!("{}spu_func_{start:08X}", self.prefix)),
            start,
            end,
            ..LiftedFunction::default()
        };
        let lo = insns.partition_point(|i| i.addr < start);
        let hi = insns.partition_point(|i| i.addr < end);
        let body_insns = &insns[lo..hi.max(lo)];
        let in_range = |a: u32| start <= a && a < end;
        let mut internal: HashSet<u32> = labels.iter().copied().filter(|&a| in_range(a)).collect();
        internal.extend(
            body_insns
                .iter()
                .filter_map(branch_target)
                .filter(|&t| in_range(t)),
        );
        let merged: HashSet<u32> = self
            .func_starts
            .iter()
            .copied()
            .filter(|&a| start < a && a < end)
            .collect();
        let by_addr: HashMap<u32, &Insn> = body_insns.iter().map(|i| (i.addr, i)).collect();
        let mut fill_ends = HashSet::new();
        for insn in body_insns {
            let a = insn.addr;
            if internal.contains(&a) || merged.contains(&a) {
                func.body.push(format!("loc_{a:08X}:"));
            }
            if merged.contains(&a) {
                func.body.push(format!(
                    "    if (ctx->int_enable && (ctx->event_status & ctx->event_mask)) {{ ctx->pc = {}; SPU_TRAMP_OF(ctx) = {}spu_func_{a:08X}; return; }}",
                    self.addr(a),
                    self.prefix
                ));
            }
            if let Some(fill) = fill_idiom(insn, &by_addr) {
                func.body.push(fill);
                fill_ends.insert(a.wrapping_add(16));
            }
            let mut c = self.translate(insn, start, end);
            if is_region {
                c = self.region_back_edge(insn, &c);
            }
            if self.trace {
                func.body
                    .push(format!("    spu_trace_pc(ctx, {});", self.addr(a)));
            }
            func.body.push(format!("    {c}"));
            if self.trace && !no_rt_write(insn.mn) {
                func.body
                    .push(format!("    spu_trace_rt(ctx, {});", insn.raw & 0x7F));
            }
            if fill_ends.contains(&a.wrapping_add(4)) {
                func.body
                    .push(format!("loc_fill_{:08X}: ;", a.wrapping_add(4)));
            }
        }
        if let Some(last) = body_insns.last() {
            let terminates = matches!(
                last.mn,
                M::Br | M::Bra | M::Bi | M::Iret | M::Stop | M::Stopd
            );
            let resuming = last.mn == M::Stop && is_resuming_stop_code(last.raw & 0x3FFF);
            if (!terminates || resuming) && self.func_starts.contains(&end) {
                func.body.push(format!("    {{ {} }}", self.tramp(end)));
            }
            // An infinite no-op self-loop (the SPU `br .` halt idiom) aborts instead.
            if is_halt_loop(insns, start, end) {
                func.body = vec![
                    "    /* infinite no-op self-loop (SPU halt idiom) -> abort */".into(),
                    "    spu_halt(ctx); return;".into(),
                ];
            }
        }
        func.is_region = is_region;
        self.functions.push(func);
        self.functions.len() - 1
    }

    /// In a region a backward goto to a block start first leaves through the trampoline
    /// when an SPU interrupt is pending.
    fn region_back_edge(&self, insn: &Insn, c: &str) -> String {
        let mut out = String::with_capacity(c.len());
        let mut last = 0;
        for (r, t) in gotos(c) {
            if t > insn.addr || !self.func_starts.contains(&t) {
                continue;
            }
            out.push_str(&c[last..r.start]);
            let _ = write!(
                out,
                "{{ if (__builtin_expect(ctx->int_enable && (ctx->event_status & ctx->event_mask), 0)) {{ {} }} goto loc_{t:08X}; }}",
                self.tramp(t)
            );
            last = r.end;
        }
        out.push_str(&c[last..]);
        out
    }

    fn uncond_branch(&mut self, tgt: Option<u32>, start: u32, end: u32) -> String {
        let Some(t) = tgt else {
            return "/* TODO spu: unresolved branch */;".into();
        };
        if start <= t && t < end {
            return format!("goto loc_{t:08X};");
        }
        self.branch_targets.insert(t);
        format!("{{ {} }}", self.tramp(t))
    }

    fn unsupported(&mut self, insn: &Insn) -> String {
        let mn = insn.mn.as_str();
        match self.unsupported.iter_mut().find(|(m, _)| *m == mn) {
            Some(e) => e.1 += 1,
            None => self.unsupported.push((mn, 1)),
        }
        format!(
            "/* TODO spu: {mn} {} */ spu_unsupported(0x{:X}, \"{mn}\");",
            insn.operands, insn.addr
        )
    }

    /// One instruction as C (`_translate`).
    #[allow(
        clippy::too_many_lines,
        reason = "one arm per instruction class, as the Python"
    )]
    fn translate(&mut self, insn: &Insn, start: u32, end: u32) -> String {
        let mn = insn.mn;
        let ops = insn.ops();
        let op = |i: usize| ops.get(i).copied().unwrap_or("");
        let addr = insn.addr;
        let (rt, ra, rb) = (reg(op(0)), reg(op(1)), reg(op(2)));
        let ied = if insn.raw & 0x40000 != 0 {
            "ctx->int_enable = 1; "
        } else if insn.raw & 0x80000 != 0 {
            "ctx->int_enable = 0; "
        } else {
            ""
        };
        let link = |l: &Self, link_rt: u32| {
            format!(
                "{} = spu_link({});",
                g(link_rt),
                l.addr(addr.wrapping_add(4) & 0x3FFFC)
            )
        };
        let ret_site = |l: &Self, tgt_reg: &str| {
            (tgt_reg == "0" && !l.bi_r0_jump.contains(&addr)) || l.link_return.contains(&addr)
        };
        if let Some(f) = form(mn) {
            let h = helper(mn);
            return match f {
                Form::Binary => format!("{} = {h}({}, {});", g(rt), g(ra), g(rb)),
                Form::Unary => format!("{} = {h}({});", g(rt), g(ra)),
                Form::Immediate => format!("{} = {h}({}, {});", g(rt), g(ra), imm(op(2))),
                Form::Shift => {
                    let tok = op(2);
                    let tok = tok
                        .strip_prefix("$r")
                        .map_or_else(|| imm(tok), str::to_string);
                    format!("{} = {h}({}, {tok});", g(rt), g(ra))
                }
            };
        }
        match mn {
            M::Nop | M::Lnop => "/* nop */;".into(),
            M::Sync | M::Dsync | M::Syncc => "spu_arch_fence();".into(),
            M::Fscrwr => "/* fscrwr: FP status/control write (no-op in recomp) */;".into(),
            M::Stop => {
                let code = insn.raw & 0x3FFF;
                let tail = if is_resuming_stop_code(code) {
                    "if (ctx->status != SPU_STATUS_RUNNING) return;"
                } else {
                    "return;"
                };
                format!(
                    "ctx->stop_code = 0x{code:X}u; ctx->status = SPU_STATUS_STOPPED_BY_STOP; spu_stop(ctx); {tail}"
                )
            }
            M::Stopd => "ctx->stop_code = 0x3FFFu; ctx->status = SPU_STATUS_STOPPED_BY_STOP; spu_stop(ctx); return;".into(),
            M::Il | M::Ila | M::Ilh | M::Ilhu | M::Fsmbi => {
                format!("{} = spu_{}({});", g(rt), mn.as_str(), imm(op(1)))
            }
            M::Iohl => format!("{} = spu_iohl({}, {});", g(rt), g(rt), imm(op(1))),
            M::Addx | M::Bgx | M::Sfx | M::Cgx | M::Dfma | M::Dfms | M::Dfnms | M::Dfnma
            | M::Mpyhha | M::Mpyhhau => format!(
                "{} = spu_{}({}, {}, {});",
                g(rt),
                mn.as_str(),
                g(ra),
                g(rb),
                g(rt)
            ),
            M::Hgti | M::Hlgti | M::Heqi | M::Hgt | M::Hlgt | M::Heq => {
                let pw = |r: &str| format!("ctx->gpr[{r}]._u32[0]");
                let c = match mn {
                    M::Heqi => format!("(int32_t){} == (int32_t)({})", pw(ra), imm(op(2))),
                    M::Hgti => format!("(int32_t){} > (int32_t)({})", pw(ra), imm(op(2))),
                    M::Hlgti => format!("{} > (uint32_t)({})", pw(ra), imm(op(2))),
                    M::Heq => format!("{} == {}", pw(ra), pw(rb)),
                    M::Hgt => format!("(int32_t){} > (int32_t){}", pw(ra), pw(rb)),
                    _ => format!("{} > {}", pw(ra), pw(rb)),
                };
                format!(
                    "if ({c}) {{ extern void spu_halt(spu_context*); fprintf(stderr, \"[spu] HALT-ASSERT {} pc=0x{addr:05X} img=%d\\n\", ctx->image_id); ctx->status = SPU_STATUS_STOPPED_BY_HALT; spu_halt(ctx); return; }}",
                    mn.as_str()
                )
            }
            M::Selb | M::Shufb | M::Fma | M::Fms | M::Fnms | M::Mpya => format!(
                "{} = spu_{}({}, {}, {});",
                g(rt),
                mn.as_str(),
                g(ra),
                g(rb),
                g(reg(op(3)))
            ),
            M::Lqd => match disp_base(op(1)) {
                Some((disp, base)) => format!(
                    "{} = spu_ls_read128(ctx, {}._u32[0] + {disp});",
                    g(rt),
                    g(base)
                ),
                None => self.unsupported(insn),
            },
            M::Stqd => match disp_base(op(1)) {
                Some((disp, base)) => format!(
                    "spu_ls_write128(ctx, {}._u32[0] + {disp}, {});",
                    g(base),
                    g(rt)
                ),
                None => self.unsupported(insn),
            },
            M::Lqa | M::Lqr | M::Stqa | M::Stqr => {
                let a = imm(op(1));
                let a = match super::spu_functions::parse_int0(&a) {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "LS")]
                    Some(v) if self.reloc && matches!(mn, M::Lqr | M::Stqr) => self.addr(v as u32),
                    _ => a,
                };
                if matches!(mn, M::Lqa | M::Lqr) {
                    format!("{} = spu_ls_read128(ctx, {a});", g(rt))
                } else {
                    format!("spu_ls_write128(ctx, {a}, {});", g(rt))
                }
            }
            M::Lqx => format!(
                "{} = spu_ls_read128(ctx, {}._u32[0] + {}._u32[0]);",
                g(rt),
                g(ra),
                g(rb)
            ),
            M::Stqx => format!(
                "spu_ls_write128(ctx, {}._u32[0] + {}._u32[0], {});",
                g(ra),
                g(rb),
                g(rt)
            ),
            M::Rdch => format!("{} = spu_rdch(ctx, {});", g(rt), chan(op(1))),
            M::Rchcnt => format!(
                "{} = spu_pref_u32(spu_rchcnt(ctx, {}));",
                g(rt),
                chan(op(1))
            ),
            M::Wrch => {
                let ch = chan(op(0));
                let val = g(reg(op(1)));
                wrch_latch(ch, &format!("{val}._u32[0]")).map_or_else(
                    || format!("spu_wrch(ctx, {ch}, {val});"),
                    |latch| format!(
                        "if (__builtin_expect(__atomic_load_n(&g_spu_chhist_wr, __ATOMIC_RELAXED) != 0, 0)) spu_wrch(ctx, {ch}, {val}); else {{ {latch} }}"
                    ),
                )
            }
            M::Br | M::Bra => {
                let tgt = branch_target(insn);
                if tgt == Some(addr) {
                    "ctx->status = SPU_STATUS_STOPPED_BY_HALT; return;".into()
                } else {
                    self.uncond_branch(tgt, start, end)
                }
            }
            M::Brsl | M::Brasl => {
                let l = link(self, insn.raw & 0x7F);
                match branch_target(insn) {
                    Some(t) if t == addr => {
                        format!("{l} ctx->status = SPU_STATUS_STOPPED_BY_HALT; return;")
                    }
                    Some(t) if t == addr.wrapping_add(4) => {
                        format!("{l} {}", self.uncond_branch(Some(t), start, end))
                    }
                    Some(t) => {
                        self.call_targets.insert(t);
                        let (save, ret) = self.save_deltas(addr.wrapping_add(4));
                        format!(
                            "{l} {{ int32_t _si = (int32_t)ctx->image_id; {save}ctx->host_depth++; {}spu_func_{t:08X}(ctx); spu_drain_call(ctx, {ret}); ctx->host_depth--; spu_img_restore(ctx, _si);{} }}",
                            self.prefix,
                            self.restore_deltas()
                        )
                    }
                    None => format!("{l} /* TODO spu: brsl unresolved target */;"),
                }
            }
            M::Brz | M::Brnz | M::Brhz | M::Brhnz => {
                let c = cond(mn, reg(op(0)));
                match branch_target(insn) {
                    None => format!(
                        "/* TODO spu: {} {} */ spu_unsupported(0x{addr:X}, \"{}\");",
                        mn.as_str(),
                        insn.operands,
                        mn.as_str()
                    ),
                    Some(t) if start <= t && t < end => format!("if ({c}) goto loc_{t:08X};"),
                    Some(t) => {
                        self.branch_targets.insert(t);
                        format!("if ({c}) {{ {} }}", self.tramp(t))
                    }
                }
            }
            M::Bi => {
                let tr = reg(op(0));
                if ret_site(self, tr) {
                    if tr == "0" {
                        format!("{ied}SPU_RET(ctx);")
                    } else {
                        format!("{ied}SPU_RET_REG(ctx, {tr});")
                    }
                } else {
                    format!(
                        "{ied}ctx->pc = {}._u32[0]; SPU_TRAMP_OF(ctx) = spu_indirect_branch; return;",
                        g(tr)
                    )
                }
            }
            M::Iret => format!(
                "{ied}ctx->pc = ctx->srr0; SPU_TRAMP_OF(ctx) = spu_indirect_branch; return;"
            ),
            M::Bisl => {
                let tr = reg(ops.last().copied().unwrap_or(""));
                let (save, ret) = self.save_deltas(addr.wrapping_add(4));
                format!(
                    "{{ uint32_t _tg = {}._u32[0]; {} int32_t _si = (int32_t)ctx->image_id; {save}{ied}ctx->pc = _tg; ctx->host_depth++; spu_call_indirect(ctx); spu_drain_call(ctx, {ret}); ctx->host_depth--; spu_img_restore(ctx, _si);{} }}",
                    g(tr),
                    link(self, insn.raw & 0x7F),
                    self.restore_deltas()
                )
            }
            M::Bisled => format!(
                "{{ uint32_t _tg = {}._u32[0]; {} if ((ctx->event_status & ctx->event_mask) != 0) {{ {ied}ctx->pc = _tg; SPU_TRAMP_OF(ctx) = spu_indirect_branch; return; }} }}",
                g((insn.raw >> 7) & 0x7F),
                link(self, insn.raw & 0x7F)
            ),
            M::Biz | M::Binz | M::Bihz | M::Bihnz => {
                let c = cond(mn, reg(op(0)));
                let tr = reg(op(1));
                if ret_site(self, tr) {
                    if tr == "0" {
                        format!("if ({c}) {{ {ied}SPU_RET(ctx); }}")
                    } else {
                        format!("if ({c}) {{ {ied}SPU_RET_REG(ctx, {tr}); }}")
                    }
                } else {
                    format!(
                        "if ({c}) {{ {ied}ctx->pc = {}._u32[0]; SPU_TRAMP_OF(ctx) = spu_indirect_branch; return; }}",
                        g(tr)
                    )
                }
            }
            M::Hbr | M::Hbra | M::Hbrr => "/* branch hint (ignored) */;".into(),
            M::Mtspr => "/* mtspr: SPR write ignored */;".into(),
            _ => self.unsupported(insn),
        }
    }

    /// The header (`emit_header`).
    pub fn emit_header(&self) -> String {
        let mut lines = vec![HEADER_PREAMBLE.to_string(), String::new()];
        for f in self.functions.iter().filter(|f| !f.is_region) {
            lines.push(format!("void {}(spu_context* ctx);", f.name));
        }
        let defined: HashSet<u32> = self.functions.iter().map(|f| f.start).collect();
        for t in self.call_targets.union(&self.branch_targets) {
            if !defined.contains(t) {
                lines.push(format!(
                    "void {}spu_func_{t:08X}(spu_context* ctx); /* external */",
                    self.prefix
                ));
            }
        }
        lines.push(String::new());
        lines.push("/* Runtime glue (crates/runtime spu) */".into());
        lines.push("void spu_register_function(uint32_t addr, void (*fn)(spu_context*));".into());
        lines.push("/* Call once at init to register this image's functions for".into());
        lines.push(" * indirect-branch dispatch (spu_indirect_branch). */".into());
        lines.push(format!("void {}spu_recomp_register(void);", self.prefix));
        lines.push(String::new());
        lines.join("\n")
    }

    /// The source (`emit_source`).
    pub fn emit_source(&self, header_name: &str) -> String {
        let mut lines = vec![
            format!(
                "/* Auto-generated by spu_lifter.py -- do not edit by hand. */\n#include \"{header_name}\"\n#include \"../../runtime/spu/spu_helpers.h\"\n"
            ),
            String::new(),
        ];
        for f in &self.functions {
            let (body, prologue) = if self.reg_cache {
                passes::reg_cache(&f.body)
            } else {
                let mut body = f.body.clone();
                if self.st_fuse {
                    body = passes::st_fuse(&body);
                }
                if self.fx_blocks {
                    body = passes::fx_blocks(&body);
                }
                (body, Vec::new())
            };
            if f.is_region {
                lines.push(format!(
                    "static void {}(spu_context* SPU_RESTRICT ctx, uint32_t entry) {{",
                    f.name
                ));
                lines.extend(prologue);
                lines.push("    switch (entry) {".into());
                for &a in f.region_entries.iter().filter(|&&a| a != f.start) {
                    lines.push(format!("    case 0x{a:X}u: goto loc_{a:08X};"));
                }
                lines.push("    default: break;".into());
                lines.push("    }".into());
            } else {
                lines.push(format!("void {}(spu_context* SPU_RESTRICT ctx) {{", f.name));
                lines.extend(prologue);
            }
            for b in body {
                lines.push(if b.ends_with(':') {
                    b
                } else {
                    format!("    {b}")
                });
            }
            lines.push("}".into());
            lines.push(String::new());
        }
        let defined: HashSet<u32> = self
            .functions
            .iter()
            .filter(|f| !f.is_region)
            .map(|f| f.start)
            .collect();
        let externs: Vec<u32> = self
            .call_targets
            .union(&self.branch_targets)
            .copied()
            .filter(|t| !defined.contains(t))
            .collect();
        if !externs.is_empty() {
            lines.push("/* Indirect-dispatch stubs for cross-function targets the".into());
            lines.push(" * function detector did not seed (typically conditional".into());
            lines.push(" * branches that escape a function's range). */".into());
            for t in externs {
                lines.push(format!(
                    "void {}spu_func_{t:08X}(spu_context* SPU_RESTRICT ctx) {{",
                    self.prefix
                ));
                lines.push(format!(
                    "    ctx->pc = {}; SPU_TRAMP_OF(ctx) = spu_indirect_branch; return;",
                    self.addr(t)
                ));
                lines.push("}".into());
            }
            lines.push(String::new());
        }
        lines.push("/* Function table */".into());
        lines.push("typedef struct { uint32_t addr; void (*func)(spu_context*); const char* name; } spu_func_entry;".into());
        lines.push("static const spu_func_entry spu_function_table[] = {".into());
        for f in self.functions.iter().filter(|f| !f.is_region) {
            lines.push(format!(
                "    {{ 0x{:08X}u, {}, \"{}\" }},",
                f.start, f.name, f.name
            ));
        }
        lines.push("    { 0, NULL, NULL }".into());
        lines.push("};".into());
        lines.push(String::new());
        lines.push(format!("void {}spu_recomp_register(void) {{", self.prefix));
        lines.push("    for (const spu_func_entry* e = spu_function_table; e->func; ++e)".into());
        lines.push("        spu_register_function(e->addr, e->func);".into());
        lines.push("}".into());
        lines.push(String::new());
        lines.join("\n")
    }
}

/// The fill loop `ai rC,rC,-16; stqd rV,0(rP); ai rP,rP,16; brnz rC,A` at `insn` as one
/// block fill, or `None`.
fn fill_idiom(insn: &Insn, by_addr: &HashMap<u32, &Insn>) -> Option<String> {
    let a = insn.addr;
    let i1 = by_addr.get(&a.wrapping_add(4))?;
    let i2 = by_addr.get(&a.wrapping_add(8))?;
    let i3 = by_addr.get(&a.wrapping_add(12))?;
    if insn.mn != M::Ai || i1.mn != M::Stqd || i2.mn != M::Ai || i3.mn != M::Brnz {
        return None;
    }
    let ops = |i: &Insn| -> Vec<String> {
        i.operands
            .split(',')
            .map(|t| t.trim().to_string())
            .collect()
    };
    let (o0, o1, o2, o3) = (ops(insn), ops(i1), ops(i2), ops(i3));
    let m = (o1.len() == 2)
        .then(|| o1[1].strip_prefix("0x0($r")?.strip_suffix(')'))
        .flatten()
        .filter(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
    let target_ok = o3.len() == 2
        && o3[1].starts_with("0x")
        && u32::from_str_radix(&o3[1][2..], 16).is_ok_and(|t| t == a);
    let m = m?;
    if o0.len() != 3
        || o0[0] != o0[1]
        || o0[2] != "-16"
        || o2.len() != 3
        || o2[0] != o2[1]
        || o2[2] != "16"
        || o3[0] != o0[0]
        || !target_ok
    {
        return None;
    }
    let (rc, rv, rp) = (reg(&o0[0]), reg(&o1[0]), m);
    if rp != reg(&o2[0]) || rc == rv || rc == rp || rv == rp {
        return None;
    }
    Some(format!(
        "{{ const uint32_t _n = {gc}._u32[0], _p = {gp}._u32[0]; if (_n && !(_n & 15u) && !(_p & 15u) && _p < SPU_LS_SIZE && _n <= SPU_LS_SIZE - _p) {{ uint32_t _w[4]; for (int _k = 0; _k < 4; _k++) _w[_k] = SPU_BSWAP32({gv}._u32[_k]); uint8_t* _d = &ctx->ls[_p]; for (uint32_t _o = 0; _o < _n; _o += 16u) memcpy(_d + _o, _w, 16); for (int _k = 0; _k < 4; _k++) {{ {gc}._u32[_k] -= _n; {gp}._u32[_k] += _n; }} goto loc_fill_{:08X}; }} }}",
        a.wrapping_add(16),
        gc = g(rc),
        gp = g(rp),
        gv = g(rv),
    ))
}

#[cfg(test)]
mod tests;
