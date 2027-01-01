//! The PPU lifter: PPU machine code to C (`ppu_lifter.py`), output byte for byte the same.
//!
//! [`run`] is the command: it reads the ELF or raw image, settles the function list (the
//! given or detected bounds, then the prologue split, jump tables, fall-through repair and
//! import-stub split), lifts every function on all cores ([`lift_function`]), adds the
//! mid-function entries the lift found branches into, and writes the header and sources
//! through [`crate::ppu::emit`].

#![allow(clippy::verbose_bit_mask, reason = "the masks the Python tested")]

pub mod jumptables;
mod ops;
pub mod translate;

use crate::ppu::disasm::{Insn, detect_functions, disassemble};
use crate::ppu::emit::{self, Body, Function, Lift};
use crate::tools::ppu_loader::Elf;
use ops::{parse_operands, py_hex, py_int0};
use rayon::prelude::*;
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use translate::{In, Tr};

/// `HEADER_PREAMBLE` and `SOURCE_PREAMBLE`.
pub const HEADER_PREAMBLE: &str = include_str!("header_preamble.h");
pub const SOURCE_PREAMBLE: &str = include_str!("source_preamble.h");

/// `_MAX_MID_TAIL`: the longest span a mid-function or gap entry is lifted over.
const MAX_MID_TAIL: i128 = 0x6000;
/// The size of an import stub split out as its own function.
const STUB: i128 = 0x20;
const PT_LOAD: u32 = 1;

/// What every function's lift reads (the `PPULifter` attributes `main` sets).
#[derive(Debug, Default)]
pub struct Settings {
    /// Symbol prefix (`libsre_`), ending in `_`.
    pub prefix: String,
    /// Prologue starts: a `b` to one is a tail call even inside the current range.
    pub function_entries: HashSet<u32>,
    /// Switch dispatchers and their cases.
    pub jump_tables: HashMap<u32, Vec<u32>>,
    pub code_lo: i128,
    pub code_hi: Option<i128>,
    /// Import stub address to NID.
    pub hle_stub_nids: HashMap<u32, u32>,
    /// The module's one TOC, or 0.
    pub toc_base: u64,
    /// Address to `(original word, replacement word, guard)`.
    pub insn_patches: HashMap<u32, (u32, u32, String)>,
    /// `PS3RECOMP_STRAIGHT_MIN`.
    pub straight_min: i64,
}

impl Settings {
    /// `_outside_code`: outside the `[code_lo, code_hi)` window and not an import stub.
    #[must_use]
    pub fn outside_code(&self, t: i128) -> bool {
        let Some(hi) = self.code_hi else { return false };
        if u32::try_from(t).is_ok_and(|a| self.hle_stub_nids.contains_key(&a)) {
            return false;
        }
        !(self.code_lo <= t && t < hi)
    }
}

/// One lifted function and what its lift recorded.
pub struct Lifted {
    pub name: String,
    pub start: u32,
    pub end: u32,
    pub lines: Vec<String>,
    pub calls: Vec<u32>,
    pub fallthrough_to: u32,
    pub straight: bool,
    pub call_targets: Vec<u32>,
    pub branch_targets: Vec<u32>,
}

macro_rules! re {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).expect("regex"));
    };
}
re!(CS_ANY_DEF, r"ctx->gpr\[(\d+)\]\s*(?:[-+*/|&^%]|<<|>>)?=");
re!(
    CS_SAVE,
    r"vm_write64\(ctx->gpr\[1\] \+ (-?0x[0-9A-Fa-f]+|-?\d+), ctx->gpr\[(1[4-9]|2[0-9]|3[01])\]\);"
);
re!(
    CS_REST,
    r"ctx->gpr\[(1[4-9]|2[0-9]|3[01])\] = vm_read64\(ctx->gpr\[1\] \+ (-?0x[0-9A-Fa-f]+|-?\d+)\);"
);
re!(
    CS_ANY_STORE,
    r"vm_write(?:8|16|32|64)\(ctx->gpr\[1\] \+ (-?0x[0-9A-Fa-f]+|-?\d+),"
);
re!(
    CS_ADDR_OF,
    r"ctx->gpr\[\d+\] = ctx->gpr\[1\] \+ \(int64_t\)\((-?0x[0-9A-Fa-f]+|-?\d+)\);"
);
re!(
    CS_CALL,
    r"\bfunc_[0-9A-Fa-f]+\(ctx\)|ps3_indirect_call|ps3_hle_call"
);
re!(CS_COND_RETURN, r"^if \(.*\) return;(?:\s*/\*.*\*/)?$");
re!(CS_TAIL_TRAMP, r"^\{ g_trampoline_fn = [^;]*; return; \}$");
re!(
    FP_STORE,
    r"vm_write\d+\(ctx->gpr\[(\d+)\] \+ (-?(?:0x)?[0-9a-fA-F]+)"
);
re!(
    FP_ADDR,
    r"^\s*ctx->gpr\[(\d+)\] = ctx->gpr\[1\] \+ \(int64_t\)\((-?(?:0x)?[0-9a-fA-F]+)\);"
);
re!(
    FP_COPY,
    r"^\s*ctx->gpr\[(\d+)\] = ppc_rldicl\(ctx->gpr\[(\d+)\], 0, 32\);"
);
re!(GPR_DEF, r"^\s*ctx->gpr\[(\d+)\] = ");
re!(C_IDENT, r"^[A-Za-z_]\w*$");
re!(INSN_PATCH_MARK, r"/\* insn patch 0x([0-9A-F]{8}): ");

/// `_FRAME_ALLOC`: a lifted `stdu r1,-N(r1)`.
const FRAME_ALLOC: &str = "ctx->gpr[1] += -0x";

/// Python's `hex(n)`.
fn py_hex_str(n: i128) -> String {
    if n < 0 {
        format!("-0x{:x}", -n)
    } else {
        format!("0x{n:x}")
    }
}

/// The registers `_CS_ANY_DEF_RE` finds written in a line (`=` but not `==`).
fn defs(line: &str) -> impl Iterator<Item = usize> + '_ {
    CS_ANY_DEF.captures_iter(line).filter_map(move |c| {
        let end = c.get(0)?.end();
        if line.as_bytes().get(end) == Some(&b'=') {
            return None;
        }
        c[1].parse().ok()
    })
}

/// `_last_line_is_terminator`.
fn last_line_is_terminator(lines: &[String]) -> bool {
    for line in lines.iter().rev() {
        let s = line.trim();
        if s.is_empty() || s.ends_with(':') || (s.starts_with("loc_") && s.ends_with(": ;")) {
            continue;
        }
        let t = s.trim_end_matches(';');
        if t.starts_with("if (") {
            return false;
        }
        return t.starts_with("return")
            || t.contains("goto ")
            || t.starts_with("func_")
            || t.contains("{ func_")
            || t.starts_with("{ g_trampoline_fn");
    }
    false
}

/// `_is_epilogue_restore`: nothing after `lines[i]` reads rREG before the body returns.
fn is_epilogue_restore(lines: &[String], i: usize, reg: usize, off: &str) -> bool {
    let tok = format!("ctx->gpr[{reg}]");
    let mut popped = off.trim_start().starts_with('-');
    for line in &lines[i + 1..] {
        let s = line.trim();
        if s == "return;" {
            return true;
        }
        if s.contains(&tok) {
            return false;
        }
        if CS_COND_RETURN.is_match(s) {
            continue;
        }
        if CS_TAIL_TRAMP.is_match(s) {
            return popped;
        }
        if s.starts_with("ctx->gpr[1] =") {
            popped = true;
            continue;
        }
        if s.starts_with("loc_")
            || s.starts_with("goto ")
            || s.starts_with("if ")
            || s.starts_with("switch")
            || s.contains("g_trampoline_fn")
            || CS_CALL.is_match(s)
        {
            return false;
        }
    }
    false
}

/// The callee-save snapshot pass of `lift_function`: a restore of r14-r31 from a slot the
/// body saved it to (or, frameless, an epilogue reload) reads an entry snapshot instead.
#[allow(clippy::too_many_lines, reason = "one pass of the Python")]
fn callee_save_pass(lines: &mut Vec<String>) {
    let has_stdu = lines.iter().any(|l| l.contains(FRAME_ALLOC));
    let mut write_counts: HashMap<String, usize> = HashMap::new();
    for l in lines.iter() {
        if let Some(m) = CS_ANY_STORE.captures(l) {
            *write_counts.entry(m[1].to_string()).or_default() += 1;
        }
    }
    let mut first_def: HashMap<usize, usize> = HashMap::new();
    for (i, l) in lines.iter().enumerate() {
        for r in defs(l) {
            first_def.entry(r).or_insert(i);
        }
    }
    let mut fp: HashMap<usize, i128> = HashMap::new();
    for l in lines.iter() {
        if let Some(m) = FP_STORE.captures(l)
            && let Ok(r) = m[1].parse::<usize>()
            && let Some(&base) = fp.get(&r)
            && let Some(d) = py_int0(&m[2])
        {
            *write_counts.entry(py_hex_str(base + d)).or_default() += 1;
        }
        if let Some(m) = FP_ADDR.captures(l) {
            let d: usize = m[1].parse().unwrap_or(usize::MAX);
            match py_int0(&m[2]) {
                Some(v) => fp.insert(d, v),
                None => fp.remove(&d),
            };
            continue;
        }
        if let Some(m) = FP_COPY.captures(l) {
            let d: usize = m[1].parse().unwrap_or(usize::MAX);
            let s: usize = m[2].parse().unwrap_or(usize::MAX);
            match fp.get(&s).copied() {
                Some(v) => fp.insert(d, v),
                None => fp.remove(&d),
            };
            continue;
        }
        if let Some(m) = GPR_DEF.captures(l) {
            fp.remove(&m[1].parse().unwrap_or(usize::MAX));
        }
    }
    let count = |wc: &HashMap<String, usize>, k: &str| wc.get(k).copied().unwrap_or(0);
    let mut saved: HashSet<(String, String)> = HashSet::new();
    for (i, l) in lines.iter().enumerate() {
        if let Some(m) = CS_SAVE.captures(l)
            && count(&write_counts, &m[1]) == 1
            && i <= first_def
                .get(&m[2].parse().unwrap_or(0))
                .copied()
                .unwrap_or(1 << 30)
        {
            saved.insert((m[1].to_string(), m[2].to_string()));
        }
    }
    let addr_taken: HashSet<i128> = lines
        .iter()
        .filter_map(|l| CS_ADDR_OF.captures(l).and_then(|m| py_int0(&m[1])))
        .collect();
    let mut reg_snap: BTreeSet<usize> = BTreeSet::new();
    let mut mem_snap: BTreeMap<usize, String> = BTreeMap::new();
    for i in 0..lines.len() {
        let Some(m) = CS_REST.captures(&lines[i]) else {
            continue;
        };
        let reg: usize = m[1].parse().unwrap_or(0);
        let off = m[2].to_string();
        let reg_s = m[1].to_string();
        if saved.contains(&(off.clone(), reg_s)) {
            reg_snap.insert(reg);
            lines[i] = format!("    ctx->gpr[{reg}] = _cs_{reg};");
        } else if !has_stdu
            && count(&write_counts, &off) == 0
            && !py_int0(&off).is_some_and(|v| addr_taken.contains(&v))
            && !reg_snap.contains(&reg)
            && is_epilogue_restore(lines, i, reg, &off)
            && *mem_snap.entry(reg).or_insert_with(|| off.clone()) == off
        {
            lines[i] = format!("    ctx->gpr[{reg}] = _cs_{reg};");
        }
    }
    if !reg_snap.is_empty() || !mem_snap.is_empty() {
        let mut decls: Vec<String> = reg_snap
            .iter()
            .map(|n| format!("    uint64_t _cs_{n} = ctx->gpr[{n}];"))
            .collect();
        decls.extend(
            mem_snap
                .iter()
                .filter(|(n, _)| !reg_snap.contains(n))
                .map(|(n, off)| format!("    uint64_t _cs_{n} = vm_read64(ctx->gpr[1] + {off});")),
        );
        decls.append(lines);
        *lines = decls;
    }
}

/// `_STRAIGHT_OPS` and `_straight_ok`: an instruction `ppu_straight_run` can run.
const fn straight_ok(raw: u32) -> bool {
    let op = raw >> 26;
    match op {
        14 | 15 | 24 | 25 | 32 | 34 | 36 | 38 | 40 | 44 | 48 | 50 | 52 | 54 => true,
        18 => raw & 3 == 1,
        30 => (raw >> 2) & 7 == 0 && raw & 1 == 0,
        31 => {
            let xo = (raw >> 1) & 0x3FF;
            let spr = ((raw >> 16) & 0x1F) | (((raw >> 11) & 0x1F) << 5);
            raw & 1 == 0 && (xo == 444 || ((xo == 339 || xo == 467) && spr == 8))
        }
        58 => raw & 3 == 0,
        62 => raw & 3 <= 1,
        63 => (raw >> 1) & 0x3FF == 72 && raw & 1 == 0,
        _ => false,
    }
}

/// `_straight_line`: a long branch-free leaf `ppu_straight_run` runs whole.
fn straight_line(s: &Settings, insns: &[Insn], start: u32, end: u32, has_internal: bool) -> bool {
    let least = s.straight_min;
    let n = (i64::from(end) - i64::from(start)).div_euclid(4);
    #[allow(clippy::cast_possible_wrap, reason = "a function's instruction count")]
    if least <= 0 || !s.prefix.is_empty() || n < least || has_internal || insns.len() as i64 != n {
        return false;
    }
    if s.insn_patches.keys().any(|&a| start <= a && a < end) {
        return false;
    }
    for (i, insn) in insns.iter().enumerate() {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "a function's instruction count"
        )]
        if insn.addr != start.wrapping_add(4 * i as u32) {
            return false;
        }
        #[allow(clippy::cast_possible_wrap, reason = "a function's instruction count")]
        if i as i64 == n - 1 {
            return insn.raw == 0x4E80_0020;
        }
        if !straight_ok(insn.raw) {
            return false;
        }
        if insn.raw >> 26 == 18 {
            let li = insn.raw & 0x03FF_FFFC;
            let rel = if li & 0x0200_0000 != 0 {
                i64::from(li) - 0x0400_0000
            } else {
                i64::from(li)
            };
            let tgt = (i64::from(insn.addr) + rel) & 0xFFFF_FFFF;
            if tgt == i64::from(insn.addr) + 4 || s.outside_code(i128::from(tgt)) {
                return false;
            }
        }
    }
    false
}

/// `lift_function`: the instructions of `[start, end)` as one C function.
///
/// # Errors
/// An instruction patch that does not match the input.
pub fn lift_function(s: &Settings, insns: &[Insn], start: u32, end: u32) -> Result<Lifted, String> {
    let name = format!("{}func_{start:08X}", s.prefix);
    let mut out = Lifted {
        name,
        start,
        end,
        lines: Vec::new(),
        calls: Vec::new(),
        fallthrough_to: 0,
        straight: false,
        call_targets: Vec::new(),
        branch_targets: Vec::new(),
    };
    if let Some(nid) = s.hle_stub_nids.get(&start) {
        out.lines.push(format!(
            "    ps3_hle_call(0x{nid:08X}u, ctx); return;  /* import stub */"
        ));
        return Ok(out);
    }
    let mut internal: BTreeSet<u32> = BTreeSet::new();
    for insn in insns {
        if insn.mnem.starts_with('b')
            && !matches!(&*insn.mnem, "blr" | "bctr" | "bctrl" | "bl" | "blrl")
        {
            for op in parse_operands(&insn.ops) {
                if op.starts_with("0x")
                    && let Some(t) = py_hex(op)
                    && i128::from(start) <= t
                    && t < i128::from(end)
                {
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "in range"
                    )]
                    internal.insert(t as u32);
                }
            }
        }
    }
    for (&disp, cases) in &s.jump_tables {
        if start <= disp && disp < end {
            internal.extend(cases.iter().copied().filter(|&c| start <= c && c < end));
        }
    }
    let mut tr = Tr {
        s,
        start,
        end,
        calls: Vec::new(),
        call_targets: Vec::new(),
        branch_targets: Vec::new(),
    };
    let mut labelled: HashSet<u32> = HashSet::new();
    for insn in insns {
        if internal.contains(&insn.addr) {
            out.lines.push(format!("loc_{:08X}:", insn.addr));
            labelled.insert(insn.addr);
        }
        let i = In::new(insn.addr, insn.raw, &insn.mnem, &insn.ops);
        let c = match s.insn_patches.get(&insn.addr) {
            Some((orig, new, guard)) => tr.patched(&i, *orig, *new, guard)?,
            None => tr.translate(&i),
        };
        if !c.is_empty() {
            out.lines.push(format!("    {c}"));
        }
    }
    for t in internal.iter().filter(|t| !labelled.contains(t)) {
        out.lines.push(format!(
            "    loc_{t:08X}: ; /* branch into undecoded region */"
        ));
    }
    if !last_line_is_terminator(&out.lines) {
        out.fallthrough_to = end;
    }
    callee_save_pass(&mut out.lines);
    out.straight = straight_line(s, insns, start, end, !internal.is_empty());
    out.calls = tr.calls;
    out.call_targets = tr.call_targets;
    out.branch_targets = tr.branch_targets;
    Ok(out)
}

/// `load_insn_patches`: `{"patches": [{addr, orig, new, guard}]}`.
///
/// # Errors
/// An unreadable file, a guard that is not a C identifier, a bad or duplicate address.
pub fn load_insn_patches(path: &str) -> Result<HashMap<u32, (u32, u32, String)>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let spec: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let mut out = HashMap::new();
    for e in spec
        .get("patches")
        .and_then(|p| p.as_array())
        .into_iter()
        .flatten()
    {
        let addr = json_int(&e["addr"]).ok_or_else(|| format!("{path}: bad addr"))?;
        let guard = match &e["guard"] {
            serde_json::Value::String(s) => s.clone(),
            v => v.to_string(),
        };
        if !C_IDENT.is_match(&guard) {
            return Err(format!(
                "[ppu_lifter] {path}: guard '{guard}' is not a C identifier"
            ));
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "masked to 32 bits"
        )]
        let a = addr as u32;
        if addr & 3 != 0 || out.contains_key(&a) {
            return Err(format!(
                "[ppu_lifter] {path}: bad or duplicate address 0x{addr:08X}"
            ));
        }
        let word = |k: &str| -> Result<u32, String> {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "masked to 32 bits"
            )]
            json_int(&e[k])
                .map(|v| (v & 0xFFFF_FFFF) as u32)
                .ok_or_else(|| format!("{path}: bad {k}"))
        };
        out.insert(a, (word("orig")?, word("new")?, guard));
    }
    Ok(out)
}

/// `int(str(v), 0)` of a JSON number or string.
fn json_int(v: &serde_json::Value) -> Option<i128> {
    match v {
        serde_json::Value::Number(n) => n
            .as_i64()
            .map(i128::from)
            .or_else(|| n.as_u64().map(i128::from)),
        serde_json::Value::String(s) => py_int0(s),
        _ => None,
    }
}

/// The lifter's options (`ppu_lifter.py`'s arguments).
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools, reason = "the command's flags")]
pub struct Args {
    pub input: String,
    pub output: String,
    pub header_name: String,
    pub source_name: String,
    pub single_file: bool,
    pub raw: bool,
    pub base: u64,
    pub little_endian: bool,
    pub functions: Option<String>,
    pub names: Option<String>,
    pub jobs: usize,
    pub chunk_lines: usize,
    pub chunks: usize,
    pub code_end: Option<u64>,
    pub toc: Option<u64>,
    pub symbol_prefix: String,
    pub weak: bool,
    pub hle_stubs: Option<String>,
    pub insn_patches: Option<String>,
    /// `--compat`: write exactly what `ppu_lifter.py` wrote, without the Rust lifter's
    /// output improvements (for hook recipes hashed against the Python's output).
    pub compat: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            input: String::new(),
            output: ".".into(),
            header_name: "ppu_recomp.h".into(),
            source_name: "ppu_recomp.c".into(),
            single_file: false,
            raw: false,
            base: 0,
            little_endian: false,
            functions: None,
            names: None,
            jobs: std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
            chunk_lines: 600_000,
            chunks: 0,
            code_end: None,
            toc: None,
            symbol_prefix: String::new(),
            weak: false,
            hle_stubs: None,
            insn_patches: None,
            compat: false,
        }
    }
}

/// A file the lifted bodies are appended to while they are made, so the whole game's C
/// (about 2.5 GB) is not held at once; removed when dropped.
struct Bodies {
    path: PathBuf,
    out: Option<BufWriter<fs::File>>,
    at: u64,
}

impl Bodies {
    fn new() -> Result<Self, String> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!("ppu-bodies-{}-{nanos}", std::process::id()));
        let f = fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self {
            path,
            out: Some(BufWriter::with_capacity(1 << 20, f)),
            at: 0,
        })
    }

    fn put(&mut self, text: &str) -> Result<Body, String> {
        let out = self.out.as_mut().ok_or("bodies file closed")?;
        out.write_all(text.as_bytes())
            .map_err(|e| format!("{}: {e}", self.path.display()))?;
        let body = Body::At {
            file: 0,
            at: self.at,
            len: text.len(),
        };
        self.at += text.len() as u64;
        Ok(body)
    }

    fn finish(&mut self) -> Result<(), String> {
        if let Some(mut out) = self.out.take() {
            out.flush()
                .map_err(|e| format!("{}: {e}", self.path.display()))?;
        }
        Ok(())
    }
}

impl Drop for Bodies {
    fn drop(&mut self) {
        self.out = None;
        let _ = fs::remove_file(&self.path);
    }
}

/// The lift in progress (`PPULifter`'s state across functions).
struct Lifter<'a> {
    s: Settings,
    segs: &'a [(u64, &'a [u8])],
    big_endian: bool,
    functions: Vec<Function>,
    call_targets: BTreeSet<u32>,
    branch_targets: BTreeSet<u32>,
    landed: HashSet<u32>,
    bodies: Bodies,
}

impl Lifter<'_> {
    /// `_worker_lift`'s instructions: `[start, end)` decoded from the segment holding `start`.
    fn insns(&self, start: u32, end: u32) -> Vec<Insn> {
        for &(va, d) in self.segs {
            let (s, e) = (u64::from(start), u64::from(end));
            if va <= s && s < va + d.len() as u64 {
                #[allow(clippy::cast_possible_truncation, reason = "within the segment")]
                let lo = (s - va) as usize;
                #[allow(clippy::cast_possible_truncation, reason = "clamped to the segment")]
                let hi = (e.saturating_sub(va)).min(d.len() as u64) as usize;
                return if hi > lo {
                    disassemble(&d[lo..hi], start, self.big_endian)
                } else {
                    Vec::new()
                };
            }
        }
        Vec::new()
    }

    /// Lift `bounds` on all cores, in order; adds the functions and returns their indices.
    fn lift_all(&mut self, bounds: &[(u32, u32)], progress: bool) -> Result<Vec<usize>, String> {
        const BATCH: usize = 2048;
        let mut added = Vec::with_capacity(bounds.len());
        let t0 = std::time::Instant::now();
        let mut done = 0;
        for batch in bounds.chunks(BATCH) {
            let lifted: Vec<Result<(Lifted, String), String>> = batch
                .par_iter()
                .map(|&(s, e)| {
                    let l = lift_function(&self.s, &self.insns(s, e), s, e)?;
                    let text = l.lines.join("\n");
                    Ok((l, text))
                })
                .collect();
            for r in lifted {
                let (l, text) = r?;
                if !self.s.insn_patches.is_empty() {
                    for m in INSN_PATCH_MARK.captures_iter(&text) {
                        if let Ok(a) = u32::from_str_radix(&m[1], 16) {
                            self.landed.insert(a);
                        }
                    }
                }
                self.call_targets.extend(&l.call_targets);
                self.branch_targets.extend(&l.branch_targets);
                let body = self.bodies.put(&text)?;
                added.push(self.functions.len());
                self.functions.push(Function {
                    name: l.name,
                    start: l.start,
                    end: l.end,
                    body,
                    calls: l.calls,
                    fallthrough_to: l.fallthrough_to,
                    straight: l.straight,
                });
            }
            done += batch.len();
            if progress {
                let el = t0.elapsed().as_secs_f64();
                #[allow(clippy::cast_precision_loss, reason = "a progress estimate")]
                let eta = el / done as f64 * (bounds.len() - done) as f64;
                println!(
                    "  ... lifted {done}/{} functions ({}%) elapsed {:.1}m eta {:.1}m",
                    bounds.len(),
                    100 * done / bounds.len().max(1),
                    el / 60.0,
                    eta / 60.0
                );
            }
        }
        Ok(added)
    }

    /// `generate_mid_function_entries`: functions for branch targets inside lifted bodies
    /// (to the containing function's end) or in gaps between them (to the next start).
    fn mid_function_entries(&mut self) -> Result<usize, String> {
        let defined: HashSet<u32> = self.functions.iter().map(|f| f.start).collect();
        let refs: BTreeSet<u32> = self
            .call_targets
            .union(&self.branch_targets)
            .copied()
            .filter(|t| !defined.contains(t))
            .collect();
        if refs.is_empty() {
            return Ok(0);
        }
        let mut intervals: Vec<(i128, i128)> = self
            .functions
            .iter()
            .map(|f| (i128::from(f.start), i128::from(f.end)))
            .collect();
        intervals.sort_unstable();
        let mut tasks: Vec<(i128, i128)> = Vec::new();
        let mut gap: Vec<i128> = Vec::new();
        let mut mid: BTreeSet<i128> = BTreeSet::new();
        for &t in &refs {
            let target = i128::from(t);
            let mut container = None;
            let (mut lo, mut hi) = (0i64, i64::try_from(intervals.len()).unwrap_or(0) - 1);
            while lo <= hi {
                let m = i64::midpoint(lo, hi);
                let (fs, fe) = intervals[usize::try_from(m).unwrap_or(0)];
                if target < fs {
                    hi = m - 1;
                } else if target >= fe {
                    lo = m + 1;
                } else {
                    if target != fs {
                        container = Some(fe);
                    }
                    break;
                }
            }
            let Some(fe) = container else {
                gap.push(target);
                continue;
            };
            tasks.push((target, fe.min(target + MAX_MID_TAIL)));
            mid.insert(target);
        }
        if !gap.is_empty() {
            let mut bounds: BTreeSet<i128> =
                self.functions.iter().map(|f| i128::from(f.start)).collect();
            bounds.extend(&mid);
            bounds.extend(&gap);
            let bounds: Vec<i128> = bounds.into_iter().collect();
            let text_hi = self
                .functions
                .iter()
                .map(|f| i128::from(f.end))
                .max()
                .unwrap_or(0);
            for &t in &gap {
                let idx = bounds.partition_point(|&b| b <= t);
                let b = bounds
                    .get(idx)
                    .copied()
                    .unwrap_or(text_hi)
                    .min(t + MAX_MID_TAIL);
                if b <= t {
                    continue;
                }
                tasks.push((t, b));
            }
        }
        let count = tasks.len();
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "32-bit addresses"
        )]
        let tasks: Vec<(u32, u32)> = tasks.iter().map(|&(s, e)| (s as u32, e as u32)).collect();
        for k in self.lift_all(&tasks, false)? {
            let next = self.functions[k].fallthrough_to;
            if next == 0 {
                continue;
            }
            let at = i128::from(next);
            if self
                .s
                .code_hi
                .is_some_and(|hi| !(self.s.code_lo <= at && at < hi))
            {
                continue;
            }
            self.branch_targets.insert(next);
        }
        Ok(count)
    }
}

/// An insertion-ordered counter's `most_common`.
fn most_common(counts: &[(i128, usize)], n: usize) -> Vec<(i128, usize)> {
    let mut v = counts.to_vec();
    v.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    v.truncate(n);
    v
}

/// A `Counter` that keeps first-insertion order.
#[derive(Default)]
struct Counter {
    index: HashMap<i128, usize>,
    items: Vec<(i128, usize)>,
}

impl Counter {
    fn add(&mut self, k: i128) {
        if let Some(&i) = self.index.get(&k) {
            self.items[i].1 += 1;
        } else {
            self.index.insert(k, self.items.len());
            self.items.push((k, 1));
        }
    }
}

/// The TOC bases that at least 64 function descriptors (code, TOC) in the data segments name, the
/// most used first. A base is 0x8000 past its table's start, so a table near the end of a segment
/// has one past the end.
fn descriptor_tocs(segments: &[(i128, i128, &[u8])], text_lo: i128, text_hi: i128) -> Vec<i128> {
    let mut freq = Counter::default();
    for &(v0, v1, d) in segments {
        if v0 <= text_lo && text_lo < v1 {
            continue;
        }
        for pair in d.as_chunks::<8>().0 {
            let c = be_uint(&pair[..4], true);
            let t = be_uint(&pair[4..], true);
            let code = text_lo <= c && c < text_hi && c & 3 == 0;
            if code && v0 <= t && t < v1 + 0x8000 && t & 3 == 0 {
                freq.add(t);
            }
        }
    }
    let most = most_common(&freq.items, 8);
    most.iter().filter(|m| m.1 >= 64).map(|m| m.0).collect()
}

fn be_uint(b: &[u8], big: bool) -> i128 {
    let mut v: u128 = 0;
    if big {
        for &x in b {
            v = (v << 8) | u128::from(x);
        }
    } else {
        for &x in b.iter().rev() {
            v = (v << 8) | u128::from(x);
        }
    }
    v.cast_signed()
}

/// `ppu_lifter.py`'s `main`.
///
/// # Errors
/// Unreadable inputs, an unwritable output, a bad patch, or no functions.
#[allow(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "the Python's one main"
)]
pub fn run(args: &Args) -> Result<(), String> {
    let mut hle: HashMap<u32, u32> = HashMap::new();
    if let Some(p) = &args.hle_stubs {
        let v: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?)
                .map_err(|e| format!("{p}: {e}"))?;
        for e in v.as_array().into_iter().flatten() {
            let stub = json_int(&e["stub"]).ok_or_else(|| format!("{p}: bad stub"))?;
            let nid = json_int(&e["nid"]).ok_or_else(|| format!("{p}: bad nid"))?;
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "32-bit values"
            )]
            hle.insert(stub as u32, (nid & 0xFFFF_FFFF) as u32);
        }
    }
    let file = fs::read(&args.input).map_err(|e| format!("{}: {e}", args.input))?;
    let mut big = !args.little_endian;
    let base = args.base;
    #[allow(clippy::cast_possible_truncation, reason = "PS3 addresses are 32-bit")]
    let base32 = base as u32;
    let mut elf = None;
    let mut all: Vec<Insn> = Vec::new();
    let mut segs: Vec<(u64, &[u8])> = Vec::new();
    if args.raw {
        all = disassemble(&file, base32, big);
        segs.push((base, &file));
    } else {
        match Elf::parse(file.clone()) {
            Ok(e) => elf = Some(e),
            Err(e) => {
                eprintln!("Warning: ELF parse failed ({e}), treating as raw");
                all = disassemble(&file, base32, big);
                segs.push((base, &file));
            }
        }
    }
    if let Some(e) = &elf {
        big = e.big_endian;
        for ph in &e.program_headers {
            if ph.p_type == PT_LOAD && ph.p_flags & 1 != 0 {
                let d = e.segment(ph);
                #[allow(clippy::cast_possible_truncation, reason = "PS3 addresses are 32-bit")]
                all.extend(disassemble(d, ph.p_vaddr as u32, big));
                segs.push((ph.p_vaddr, d));
            }
        }
        if all.is_empty()
            && let Some(ph) = e
                .program_headers
                .iter()
                .find(|ph| ph.p_type == PT_LOAD && ph.p_filesz > 0)
        {
            let d = e.segment(ph);
            #[allow(clippy::cast_possible_truncation, reason = "PS3 addresses are 32-bit")]
            all.extend(disassemble(d, ph.p_vaddr as u32, big));
            segs.push((ph.p_vaddr, d));
        }
    }

    let mut bounds: Vec<(i128, i128)> = if let Some(p) = &args.functions {
        let v: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?)
                .map_err(|e| format!("{p}: {e}"))?;
        v.as_array()
            .into_iter()
            .flatten()
            .map(|e| Some((json_int(&e["start"])?, json_int(&e["end"])?)))
            .collect::<Option<_>>()
            .ok_or_else(|| format!("{p}: bad function entry"))?
    } else {
        detect_functions(&all)
            .iter()
            .map(|f| (i128::from(f.start), i128::from(f.end)))
            .collect()
    };
    if bounds.is_empty() {
        return Err("No functions found. Use --functions to provide a function list.".into());
    }

    let mut by_addr: HashMap<u32, &Insn> = HashMap::new();
    for i in &all {
        by_addr.insert(i.addr, i);
    }
    let mut ordered: Vec<u32> = by_addr.keys().copied().collect();
    ordered.sort_unstable();
    let idx_of: HashMap<u32, usize> = ordered.iter().enumerate().map(|(k, &a)| (a, k)).collect();
    let is_frame = |i: &Insn| {
        let o = i.ops.replace(' ', "");
        o.starts_with("r1,-") && o.ends_with("(r1)")
    };
    let is_mflr_r0 = |i: &Insn| &*i.mnem == "mflr" && i.ops.trim() == "r0";
    let mut func_entries: HashSet<u32> = HashSet::new();
    for (&a, ins) in &by_addr {
        if &*ins.mnem == "stdu" && is_frame(ins) {
            let mut ent = match by_addr.get(&a.wrapping_sub(4)) {
                Some(pp) if is_mflr_r0(pp) => a.wrapping_sub(4),
                _ => a,
            };
            for _ in 0..3 {
                match by_addr.get(&ent.wrapping_sub(4)) {
                    Some(prev)
                        if !matches!(
                            &*prev.mnem,
                            "b" | "ba" | "blr" | "blrl" | "bctr" | "bctrl" | "rfid" | "rfi"
                        ) =>
                    {
                        ent = ent.wrapping_sub(4);
                    }
                    _ => break,
                }
            }
            func_entries.insert(ent);
        }
    }

    // Boundary recovery: split a function at a later prologue past its own frame setup.
    let mut recovered = Vec::with_capacity(bounds.len());
    let mut ncuts = 0;
    for &(s, e) in &bounds {
        let Some(&k) = u32::try_from(s).ok().and_then(|s| idx_of.get(&s)) else {
            recovered.push((s, e));
            continue;
        };
        let mut first_alloc = None;
        let mut jj = k;
        while jj < ordered.len() && i128::from(ordered[jj]) < e {
            let ai = by_addr[&ordered[jj]];
            if &*ai.mnem == "stdu" && is_frame(ai) {
                first_alloc = Some(i128::from(ordered[jj]));
                break;
            }
            jj += 1;
        }
        let mut cuts = Vec::new();
        let mut j = k + 1;
        while j < ordered.len() && i128::from(ordered[j]) < e {
            let a = i128::from(ordered[j]);
            if func_entries.contains(&ordered[j]) && a > s + 8 && first_alloc.is_none_or(|f| a > f)
            {
                cuts.push(a);
            }
            j += 1;
        }
        if cuts.is_empty() {
            recovered.push((s, e));
            continue;
        }
        let mut pts = vec![s];
        pts.extend(&cuts);
        pts.push(e);
        recovered.extend(pts.windows(2).map(|w| (w[0], w[1])));
        ncuts += cuts.len();
    }
    if ncuts > 0 {
        println!("  Boundary recovery: split {ncuts} merged function(s) via prologue scan");
        bounds = recovered;
    }

    let mut jt: jumptables::Tables = Vec::new();
    let mut jt_targets: BTreeSet<i128> = BTreeSet::new();
    let mut toc_candidates: Vec<i128> = Vec::new();
    let code_end = args.code_end.map(i128::from);
    if args.raw
        && let Some(toc) = args.toc.filter(|&t| t != 0)
    {
        let lo = bounds.iter().map(|b| b.0).min().unwrap_or(0);
        let mut hi = bounds.iter().map(|b| b.1).max().unwrap_or(0);
        if let Some(ce) = code_end {
            hi = hi.min(ce);
        }
        let read = |a: i128| -> Option<u32> {
            let off = a - i128::from(base);
            if off < 0 || off > file.len() as i128 - 4 {
                return None;
            }
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "checked above"
            )]
            let o = off as usize;
            let b: [u8; 4] = file[o..o + 4].try_into().ok()?;
            Some(if args.little_endian {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            })
        };
        jt = jumptables::discover(&all, &read, &[i128::from(toc)], lo, hi, &[]);
        for (_, ts) in &jt {
            jt_targets.extend(ts.iter().map(|&t| i128::from(t)));
        }
        println!(
            "  jump tables (raw, toc=0x{toc:X}): {} dispatchers, {} case targets",
            jt.len(),
            jt_targets.len()
        );
    }
    if let Some(e) = &elf {
        let seg_map: Vec<(i128, i128, &[u8])> = e
            .program_headers
            .iter()
            .filter(|ph| ph.p_type == PT_LOAD && ph.p_filesz > 0)
            .map(|ph| {
                (
                    i128::from(ph.p_vaddr),
                    i128::from(ph.p_vaddr + ph.p_filesz),
                    e.segment(ph),
                )
            })
            .collect();
        let read = |a: i128| -> Option<u32> {
            for &(v0, v1, d) in &seg_map {
                if v0 <= a && a + 4 <= v1 {
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "inside the segment"
                    )]
                    let o = (a - v0) as usize;
                    let b: [u8; 4] = d.get(o..o + 4)?.try_into().ok()?;
                    return Some(if big {
                        u32::from_be_bytes(b)
                    } else {
                        u32::from_le_bytes(b)
                    });
                }
            }
            None
        };
        let text_lo = bounds.iter().map(|b| b.0).min().unwrap_or(0);
        let mut text_hi = bounds.iter().map(|b| b.1).max().unwrap_or(0);
        if let Some(ce) = code_end {
            text_hi = text_hi.min(ce);
        }
        let entry = i128::from(e.e_entry);
        let mut toc = read((entry + 4) & 0xFFFF_FFFF).map_or(0, i128::from);
        let code = read(entry & 0xFFFF_FFFF).map_or(0, i128::from);
        if toc == code || toc == 0 {
            let got = e
                .section_headers
                .iter()
                .find(|s| s.name == ".got")
                .map(|s| s.sh_addr);
            if let Some(g) = got.filter(|&g| g != 0) {
                toc = (i128::from(g) + 0x8000) & 0xFFFF_FFFF;
                println!("  TOC: entry descriptor bogus, using .got+0x8000 = 0x{toc:X}");
            } else {
                let starts: HashSet<i128> = bounds.iter().map(|b| b.0).collect();
                let mut freq = Counter::default();
                for &(v0, v1, d) in &seg_map {
                    if v0 <= text_lo && text_lo < v1 {
                        continue;
                    }
                    let mut off = 0;
                    while off + 16 < d.len() {
                        let c = be_uint(&d[off..off + 8], big);
                        let t = be_uint(&d[off + 8..off + 16], big);
                        if starts.contains(&c) && t & 3 == 0 && t != c {
                            freq.add(t);
                        }
                        off += 4;
                    }
                }
                match most_common(&freq.items, 1).first() {
                    Some(&(t, n)) if n >= 8 => {
                        toc = t;
                        println!(
                            "  TOC: entry descriptor bogus, no .got; OPD-majority toc = 0x{toc:X} ({n} descriptors)"
                        );
                    }
                    Some(&(t, n)) => {
                        println!(
                            "  TOC: entry descriptor bogus, no .got; OPD scan inconclusive (best 0x{t:X} x{n})"
                        );
                    }
                    None => println!(
                        "  TOC: entry descriptor bogus, no .got; OPD scan found no descriptors"
                    ),
                }
            }
        }
        toc_candidates = vec![toc];
        for t in descriptor_tocs(&seg_map, text_lo, text_hi) {
            if !toc_candidates.contains(&t) {
                toc_candidates.push(t);
            }
        }
        if toc_candidates.len() > 1 {
            let l: Vec<String> = toc_candidates.iter().map(|&t| py_hex_str(t)).collect();
            println!("  TOC candidates: {}", l.join(", "));
        }
        let mut starts0: Vec<i128> = bounds.iter().map(|b| b.0).collect();
        starts0.sort_unstable();
        jt = jumptables::discover(&all, &read, &toc_candidates, text_lo, text_hi, &starts0);
        for (_, ts) in &jt {
            jt_targets.extend(ts.iter().map(|&t| i128::from(t)));
        }
        let mut fb: BTreeMap<i128, i128> = BTreeMap::new();
        for &(s, e) in &bounds {
            fb.insert(s, e);
        }
        let starts0: Vec<i128> = fb.keys().copied().collect();
        let mut enclosed: HashSet<i128> = HashSet::new();
        for (disp, cases) in &jt {
            if cases.is_empty() {
                continue;
            }
            let disp = i128::from(*disp);
            let k = starts0.partition_point(|&s| s <= disp);
            let Some(fs) = k
                .checked_sub(1)
                .map(|k| starts0[k])
                .filter(|fs| fb[fs] > disp)
            else {
                continue;
            };
            let near: Vec<i128> = cases
                .iter()
                .map(|&c| i128::from(c))
                .filter(|&c| (c - disp).abs() <= MAX_MID_TAIL)
                .collect();
            let Some(&maxc) = near.iter().max() else {
                continue;
            };
            let kk = starts0.partition_point(|&s| s <= maxc);
            let new_end = starts0.get(kk).copied().unwrap_or(text_hi);
            let Some(cur) = fb.get_mut(&fs) else { continue };
            if new_end > *cur {
                *cur = new_end;
            }
            let end = *cur;
            enclosed.extend(
                cases
                    .iter()
                    .map(|&c| i128::from(c))
                    .filter(|&c| fs <= c && c < end),
            );
        }
        let allstarts: Vec<i128> = fb
            .keys()
            .copied()
            .chain(jt_targets.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut added = 0;
        for &t in &jt_targets {
            if fb.contains_key(&t) || enclosed.contains(&t) {
                continue;
            }
            let k = allstarts.partition_point(|&s| s <= t);
            fb.insert(t, allstarts.get(k).copied().unwrap_or(text_hi));
            added += 1;
        }
        bounds = fb.into_iter().collect();
        println!(
            "  jump tables: {} dispatchers, {} case targets, {} kept internal, +{added} case funcs",
            jt.len(),
            jt_targets.len(),
            enclosed.len()
        );
    }

    // Fall-through repair: a function cut short of its next one gets a tail function.
    {
        let mut fbmap: HashMap<i128, i128> = HashMap::new();
        for &(s, e) in &bounds {
            fbmap.insert(s, e);
        }
        let mut starts: Vec<i128> = {
            let mut v: Vec<i128> = fbmap.keys().copied().collect();
            v.sort_unstable();
            v
        };
        let mut tails = 0;
        let mut work = bounds.clone();
        let get = |a: i128| u32::try_from(a).ok().and_then(|a| by_addr.get(&a));
        while let Some((_, e)) = work.pop() {
            if fbmap.contains_key(&e) {
                continue;
            }
            match get(e - 4) {
                Some(last)
                    if !matches!(&*last.mnem, "b" | "ba" | "blr" | "bctr" | "rfi" | "rfid") => {}
                _ => continue,
            }
            if get(e).is_none() {
                continue;
            }
            let k = starts.partition_point(|&s| s <= e);
            let Some(&nxt) = starts.get(k) else { continue };
            if nxt <= e {
                continue;
            }
            fbmap.insert(e, nxt);
            starts.insert(k, e);
            work.push((e, nxt));
            tails += 1;
        }
        if tails > 0 {
            let mut v: Vec<(i128, i128)> = fbmap.into_iter().collect();
            v.sort_unstable();
            bounds = v;
            println!("  fall-through repair: +{tails} tail function(s) for truncated bounds");
        }
    }

    if let Some(ce) = code_end {
        let before = bounds.len();
        bounds = bounds
            .into_iter()
            .filter(|b| b.0 < ce)
            .map(|(s, e)| (s, e.min(ce)))
            .collect();
        if before != bounds.len() {
            println!(
                "  code-end 0x{ce:08X}: dropped {} out-of-text functions",
                before - bounds.len()
            );
        }
    }

    if !hle.is_empty() {
        let smin = i128::from(*hle.keys().min().unwrap_or(&0));
        let smax = i128::from(*hle.keys().max().unwrap_or(&0));
        let send = smax + STUB;
        let mut kept: BTreeSet<(i128, i128)> = BTreeSet::new();
        let mut trimmed = 0;
        for &(s, e) in &bounds {
            if e <= smin || s >= send {
                kept.insert((s, e));
                continue;
            }
            trimmed += 1;
            if s < smin {
                kept.insert((s, smin));
            }
            if e > send {
                kept.insert((send, e));
            }
        }
        kept.extend(hle.keys().map(|&a| (i128::from(a), i128::from(a) + STUB)));
        bounds = kept.into_iter().collect();
        println!(
            "  hle-stubs: {} import stubs -> ps3_hle_call (trimmed {trimmed} overlapping function(s))",
            hle.len()
        );
    }

    println!("Lifting {} functions...", bounds.len());
    let mut prefix = args.symbol_prefix.clone();
    if !prefix.is_empty() && !prefix.ends_with('_') {
        eprintln!(
            "[ppu_lifter] symbol prefix '{prefix}' has no trailing underscore; using '{prefix}_'"
        );
        prefix.push('_');
    }
    let straight_min = std::env::var("PS3RECOMP_STRAIGHT_MIN")
        .ok()
        .and_then(|v| {
            if v.is_empty() {
                Some(0)
            } else {
                v.trim().parse().ok()
            }
        })
        .unwrap_or(0);
    let mut s = Settings {
        prefix,
        function_entries: func_entries,
        jump_tables: jt.iter().cloned().collect(),
        code_lo: 0,
        code_hi: code_end,
        hle_stub_nids: hle,
        toc_base: 0,
        insn_patches: HashMap::new(),
        straight_min,
    };
    if toc_candidates.len() == 1 {
        #[allow(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "a 32-bit TOC"
        )]
        {
            s.toc_base = toc_candidates[0] as u64;
        }
    }
    if s.code_hi.is_none() && !bounds.is_empty() {
        s.code_lo = bounds.iter().map(|b| b.0).min().unwrap_or(0);
        s.code_hi = bounds.iter().map(|b| b.1).max();
    }
    if let Some(p) = &args.insn_patches {
        s.insn_patches = load_insn_patches(p)?;
        println!("  insn-patches: {} from {p}", s.insn_patches.len());
    }
    let mut names: HashMap<u32, String> = HashMap::new();
    if let Some(p) = &args.names {
        let v: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?)
                .map_err(|e| format!("{p}: {e}"))?;
        let mut loaded = 0;
        for (k, v) in v.as_object().into_iter().flatten() {
            let Some(addr) = py_hex(k) else { continue };
            let label = match v {
                serde_json::Value::Object(o) => match o.get("label") {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(serde_json::Value::Null | serde_json::Value::Bool(false)) | None => {
                        String::new()
                    }
                    Some(x) => x.to_string(),
                },
                serde_json::Value::String(s) => s.clone(),
                x => x.to_string(),
            };
            if !label.is_empty() {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "a 32-bit address"
                )]
                names.insert(addr as u32, label);
                loaded += 1;
            }
        }
        println!("  Loaded {loaded} recovered names from {p}");
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.jobs.max(1))
        .build()
        .map_err(|e| e.to_string())?;
    let mut lifter = Lifter {
        s,
        segs: &segs,
        big_endian: big,
        functions: Vec::new(),
        call_targets: BTreeSet::new(),
        branch_targets: BTreeSet::new(),
        landed: HashSet::new(),
        bodies: Bodies::new()?,
    };
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "32-bit addresses"
    )]
    let b32: Vec<(u32, u32)> = bounds.iter().map(|&(s, e)| (s as u32, e as u32)).collect();
    pool.install(|| -> Result<(), String> {
        if args.jobs > 1 {
            println!("  parallel lift: {} workers", args.jobs);
        }
        lifter.lift_all(&b32, true)?;
        let mut total = 0;
        for pass in 1..=25 {
            let n = lifter.mid_function_entries()?;
            if n == 0 {
                break;
            }
            total += n;
            println!(
                "  Mid-function pass {pass}: generated {n} tail-entry wrappers ({total} total)"
            );
        }
        if total > 0 {
            println!("  Generated {total} mid-function tail-entry wrappers total");
        }
        Ok(())
    })?;
    lifter.bodies.finish()?;
    if !lifter.s.insn_patches.is_empty() {
        let mut missing: Vec<u32> = lifter
            .s
            .insn_patches
            .keys()
            .copied()
            .filter(|a| !lifter.landed.contains(a))
            .collect();
        missing.sort_unstable();
        if !missing.is_empty() {
            let l: Vec<String> = missing.iter().map(|a| format!("0x{a:08X}")).collect();
            return Err(format!(
                "[ppu_lifter] insn patches at no lifted instruction: {}",
                l.join(", ")
            ));
        }
    }

    let out_dir = Path::new(&args.output);
    fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let starts: HashSet<u32> = lifter.functions.iter().map(|f| f.start).collect();
    let n_funcs = lifter.functions.len();
    let n_calls = lifter.call_targets.len();
    let lift = Lift {
        prefix: lifter.s.prefix.clone(),
        weak: args.weak,
        cr_liveness: !args.compat,
        header_name: args.header_name.clone(),
        header_preamble: HEADER_PREAMBLE.into(),
        source_preamble: SOURCE_PREAMBLE.into(),
        names: names
            .into_iter()
            .filter(|(a, _)| starts.contains(a))
            .collect(),
        targets: lifter
            .call_targets
            .union(&lifter.branch_targets)
            .copied()
            .collect(),
        bodies: vec![lifter.bodies.path.clone()],
        functions: std::mem::take(&mut lifter.functions),
    };
    let header_path = out_dir.join(&args.header_name);
    let hdr_new = emit::write_if_changed(&header_path, lift.header().as_bytes())
        .map_err(|e| format!("{}: {e}", header_path.display()))?;
    let base_name = args
        .source_name
        .strip_suffix(".c")
        .unwrap_or(&args.source_name);
    let wrote = if hdr_new { "Wrote" } else { "Unchanged" };
    let paths: Vec<PathBuf> = if args.single_file {
        let src = out_dir.join(&args.source_name);
        println!("Writing single-file C source -> {} ...", args.source_name);
        let text = lift.source().map_err(|e| format!("source: {e}"))?;
        emit::write_if_changed(&src, text.as_bytes())
            .map_err(|e| format!("{}: {e}", src.display()))?;
        println!("{wrote} {}", header_path.display());
        println!("Wrote {}", args.source_name);
        vec![src]
    } else {
        println!("Writing C source (split into chunks)...");
        let paths = lift
            .write_source_files(out_dir, base_name, ".cpp", args.chunk_lines, args.chunks)
            .map_err(|e| format!("{}: {e}", out_dir.display()))?;
        println!("{wrote} {}", header_path.display());
        let fname = |p: &PathBuf| {
            p.file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
        };
        println!(
            "Wrote {} source chunks: {} .. {}",
            paths.len(),
            paths.first().map_or_else(String::new, fname),
            paths.last().map_or_else(String::new, fname)
        );
        paths
    };
    let keep: HashSet<std::ffi::OsString> = paths
        .iter()
        .filter_map(|p| p.file_name().map(ToOwned::to_owned))
        .collect();
    let mut stale: Vec<String> = vec![args.source_name.clone()];
    if let Ok(rd) = fs::read_dir(out_dir) {
        let pre = format!("{base_name}_");
        let mut found: Vec<String> = rd
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| {
                n.starts_with(&pre)
                    && Path::new(n)
                        .extension()
                        .is_some_and(|x| x == "c" || x == "cpp")
            })
            .collect();
        found.sort();
        stale.extend(found);
    }
    for name in stale {
        let p = out_dir.join(&name);
        if p.exists() && !keep.contains(std::ffi::OsStr::new(&name)) && fs::remove_file(&p).is_ok()
        {
            println!("  removed stale {name}");
        }
    }
    println!("  {n_funcs} functions lifted");
    println!("  {n_calls} unique call targets");
    Ok(())
}

#[cfg(test)]
mod tests;
