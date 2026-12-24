//! The PPU function-boundary finder, ported from ps3recomp's `tools/find_functions.py`.
//!
//! Its passes run in the Python's order, on the disassembler's text, so the function list it
//! writes for the lifter is the same file: prologues, leaf `bl` targets, `.opd` seeds (and
//! the slivers they make redundant), extents grown over each function's own basic blocks,
//! call targets no pass bounded, branch targets that look like functions, then overlap
//! clipping. The leaf pass walks its targets in `CPython`'s `set` order, as the Python did,
//! because an earlier target's function can end a later one's scan.

#![warn(clippy::pedantic, clippy::nursery)]

use super::disasm::{Insn, disassemble};
use super::pyset::PySet;
use crate::tools::ppu_loader::Elf;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::time::Instant;

const PT_LOAD: u32 = 1;

/// A detected function (`find_functions.Function`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Function {
    pub start: u64,
    /// The address after the last instruction.
    pub end: u64,
    pub stack_size: u64,
    pub calls: Vec<u64>,
    pub callers: Vec<u64>,
    pub has_prologue: bool,
    pub has_epilogue: bool,
    pub is_leaf: bool,
}

impl Function {
    #[must_use]
    pub const fn size(&self) -> i64 {
        self.end.cast_signed() - self.start.cast_signed()
    }
}

fn is_mflr_r0(i: &Insn) -> bool {
    i.mnem == "mflr" && i.ops.trim() == "r0"
}

fn is_mtlr_r0(i: &Insn) -> bool {
    i.mnem == "mtlr" && i.ops.trim() == "r0"
}

fn is_blr(i: &Insn) -> bool {
    i.mnem == "blr"
}

fn squeezed(i: &Insn) -> String {
    i.ops.replace(' ', "")
}

fn is_store_lr(i: &Insn) -> bool {
    (i.mnem == "stw" || i.mnem == "std") && {
        let o = squeezed(i);
        o.starts_with("r0,") && o.contains("(r1)")
    }
}

fn is_stack_alloc(i: &Insn) -> bool {
    (i.mnem == "stwu" || i.mnem == "stdu") && {
        let o = squeezed(i);
        o.starts_with("r1,") && o.contains("(r1)") && o.contains('-')
    }
}

/// Python's `int(s, 16)`: optional sign, optional `0x`, hex digits with `_` separators.
#[must_use]
pub fn py_int16(s: &str) -> Option<i64> {
    let s = s.trim();
    let (neg, s) = s
        .strip_prefix('-')
        .map_or_else(|| (false, s.strip_prefix('+').unwrap_or(s)), |r| (true, r));
    let s = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    if s.is_empty() || s.starts_with('_') || s.ends_with('_') || s.contains("__") {
        return None;
    }
    let v = i64::from_str_radix(&s.replace('_', ""), 16).ok()?;
    Some(if neg { -v } else { v })
}

/// Python's `int(s, 0)` for the forms the disassembler prints (`-0x50`, `0x10`, `12`).
#[must_use]
pub fn py_int0(s: &str) -> Option<i64> {
    let t = s.trim();
    let (neg, body) = t
        .strip_prefix('-')
        .map_or_else(|| (false, t.strip_prefix('+').unwrap_or(t)), |r| (true, r));
    let v = if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        i64::from_str_radix(&h.replace('_', ""), 16).ok()?
    } else if body.len() > 1 && body.starts_with('0') {
        // Python refuses a leading zero in a base-0 decimal unless it is all zeros.
        if body.bytes().all(|b| b == b'0') {
            0
        } else {
            return None;
        }
    } else {
        body.replace('_', "").parse().ok()?
    };
    Some(if neg { -v } else { v })
}

fn bl_target(i: &Insn) -> Option<u64> {
    if i.mnem != "bl" {
        return None;
    }
    py_int16(&i.ops).and_then(|v| u64::try_from(v).ok())
}

/// `abs(int(ops.split(",")[1].split("(")[0], 0))` of a `stwu`/`stdu`.
fn frame_size(i: &Insn) -> Option<u64> {
    let o = squeezed(i);
    let part = o.split(',').nth(1)?;
    let d = part.split('(').next()?;
    py_int0(d).map(i64::unsigned_abs)
}

fn note(msg: &str) {
    eprintln!("[find_functions] {msg}");
}

/// The passes over one instruction stream (`FunctionFinder`).
pub struct Finder<'a> {
    insns: &'a [Insn],
    min_size: i64,
    seeds: HashSet<u64>,
    idx: HashMap<u64, usize>,
    pub functions: BTreeMap<u64, Function>,
}

impl<'a> Finder<'a> {
    #[must_use]
    pub fn new(insns: &'a [Insn], min_size: i64, seeds: HashSet<u64>) -> Self {
        let mut idx = HashMap::with_capacity(insns.len());
        for (i, insn) in insns.iter().enumerate() {
            idx.insert(u64::from(insn.addr), i);
        }
        Self {
            insns,
            min_size,
            seeds,
            idx,
            functions: BTreeMap::new(),
        }
    }

    fn addr(&self, i: usize) -> u64 {
        u64::from(self.insns[i].addr)
    }

    pub fn find_prologue_functions(&mut self) {
        let n = self.insns.len();
        let mut i = 0;
        while i < n {
            if !is_mflr_r0(&self.insns[i]) {
                i += 1;
                continue;
            }
            let mut found_store = false;
            let mut stack_size = 0;
            for nxt in &self.insns[i + 1..(i + 5).min(n)] {
                if is_store_lr(nxt) {
                    found_store = true;
                }
                if is_stack_alloc(nxt) {
                    stack_size = frame_size(nxt).unwrap_or(0);
                    break;
                }
            }
            if !found_store {
                i += 1;
                continue;
            }
            let mut start_idx = i;
            if i > 0 && is_stack_alloc(&self.insns[i - 1]) {
                start_idx = i - 1;
                if let Some(s) = frame_size(&self.insns[i - 1]) {
                    stack_size = s;
                }
            }
            let start = self.addr(start_idx);
            let mut func = Function {
                start,
                stack_size,
                has_prologue: true,
                ..Function::default()
            };
            let mut end = None;
            for j in i + 1..n {
                let curr = &self.insns[j];
                if let Some(t) = bl_target(curr) {
                    func.calls.push(t);
                }
                if is_blr(curr) {
                    if self.insns[j.saturating_sub(3)..j].iter().any(is_mtlr_r0) {
                        func.has_epilogue = true;
                    }
                    end = Some(u64::from(curr.addr) + 4);
                    break;
                }
                if j > i + 2 && is_mflr_r0(curr) {
                    end = Some(u64::from(curr.addr));
                    break;
                }
            }
            let end = end.unwrap_or_else(|| self.addr((i + 100).min(n - 1)) + 4);
            func.end = end;
            if func.size() >= self.min_size {
                self.functions.insert(start, func);
            }
            let end_idx = self.idx.get(&end).copied().unwrap_or(i + 1);
            i = if end_idx > i { end_idx } else { i + 1 };
        }
    }

    /// `covered(addr)`: inside a known function, by its start and end.
    fn coverage(&self) -> impl Fn(u64) -> bool + use<> {
        let spans: Vec<(u64, u64)> = self.functions.values().map(|f| (f.start, f.end)).collect();
        move |addr| {
            let k = spans.partition_point(|s| s.0 <= addr);
            k > 0 && addr < spans[k - 1].1
        }
    }

    /// `_code_span_fn`: between the lowest and highest seed, or nowhere without seeds.
    fn code_span(&self) -> impl Fn(u64) -> bool + use<> {
        let lo = self.seeds.iter().min().copied();
        let hi = self.seeds.iter().max().copied();
        move |addr| matches!((lo, hi), (Some(l), Some(h)) if l <= addr && addr <= h)
    }

    pub fn find_leaf_functions(&mut self) {
        let mut targets = PySet::new();
        for f in self.functions.values() {
            targets.extend(f.calls.iter().copied());
        }
        let covered = self.coverage();
        let in_code = self.code_span();
        for insn in self.insns {
            let a = u64::from(insn.addr);
            if insn.mnem == "bl"
                && (covered(a) || in_code(a))
                && let Some(t) = bl_target(insn)
            {
                targets.insert(t);
            }
        }
        let n = self.insns.len();
        for target in targets.iter() {
            if self.functions.contains_key(&target) {
                continue;
            }
            let Some(&idx) = self.idx.get(&target) else {
                continue;
            };
            let mut func = Function {
                start: target,
                is_leaf: true,
                ..Function::default()
            };
            let mut found = false;
            for curr in &self.insns[idx..(idx + 200).min(n)] {
                if let Some(t) = bl_target(curr) {
                    func.calls.push(t);
                    func.is_leaf = false;
                }
                let a = u64::from(curr.addr);
                if is_blr(curr) {
                    func.end = a + 4;
                    found = true;
                    break;
                }
                if a != target && self.functions.contains_key(&a) {
                    func.end = a;
                    found = true;
                    break;
                }
            }
            if found && func.size() >= self.min_size {
                self.functions.insert(target, func);
            }
        }
    }

    fn all_bl_targets(&self) -> HashSet<u64> {
        self.insns.iter().filter_map(bl_target).collect()
    }

    fn basic_block_end(&self, addr: u64) -> u64 {
        let Some(&idx) = self.idx.get(&addr) else {
            return addr;
        };
        for (i, insn) in self.insns.iter().enumerate().skip(idx) {
            let a = u64::from(insn.addr);
            if i > idx && self.functions.contains_key(&a) {
                return a;
            }
            if matches!(&*insn.mnem, "blr" | "bctr" | "b" | "blrl" | "rfid") {
                return a + 4;
            }
        }
        self.addr(self.insns.len() - 1) + 4
    }

    pub fn find_call_target_functions(&mut self) {
        let covered = self.coverage();
        let mut targets = BTreeSet::new();
        for insn in self.insns {
            if insn.mnem != "bl" || !covered(u64::from(insn.addr)) {
                continue;
            }
            if let Some(t) = bl_target(insn)
                && !covered(t)
                && !self.functions.contains_key(&t)
            {
                targets.insert(t);
            }
        }
        for target in targets {
            let end = self.basic_block_end(target);
            if end > target {
                self.functions.insert(
                    target,
                    Function {
                        start: target,
                        end,
                        ..Function::default()
                    },
                );
            }
        }
    }

    /// The first `0x…` operand of a `b`/`bc`-family branch that is not a call or return.
    fn cfg_target(insn: &Insn) -> Option<u64> {
        let m = &*insn.mnem;
        if !m.starts_with('b') || matches!(m, "bl" | "blr" | "bctr" | "bctrl" | "blrl") {
            return None;
        }
        let p = insn
            .ops
            .split(',')
            .map(str::trim)
            .find(|p| p.starts_with("0x"))?;
        py_int16(p).and_then(|v| u64::try_from(v).ok())
    }

    fn has_prologue(&self, addr: u64) -> bool {
        let Some(&idx) = self.idx.get(&addr) else {
            return false;
        };
        let i = &self.insns[idx];
        is_mflr_r0(i)
            || is_stack_alloc(i)
            || self.insns[idx + 1..(idx + 3).min(self.insns.len()).max(idx + 1)]
                .iter()
                .any(is_mflr_r0)
    }

    pub fn find_branch_target_functions(&mut self) {
        let covered = self.coverage();
        let mut all = BTreeSet::new();
        for insn in self.insns {
            let m = &*insn.mnem;
            if m.starts_with('b') && !matches!(m, "bl" | "blr" | "bctr" | "bctrl" | "blrl") {
                if !covered(u64::from(insn.addr)) {
                    continue;
                }
                for p in insn.ops.trim().split(',').map(str::trim) {
                    if p.starts_with("0x")
                        && let Some(v) = py_int16(p).and_then(|v| u64::try_from(v).ok())
                    {
                        all.insert(v);
                    }
                }
            }
        }
        let new: Vec<u64> = all
            .into_iter()
            .filter(|t| !covered(*t) && !self.functions.contains_key(t))
            .collect();
        let bl = self.all_bl_targets();
        let n = self.insns.len();
        for target in new {
            if !(bl.contains(&target) || self.seeds.contains(&target) || self.has_prologue(target))
            {
                continue;
            }
            let Some(&idx) = self.idx.get(&target) else {
                continue;
            };
            let mut func = Function {
                start: target,
                ..Function::default()
            };
            let mut found = false;
            for curr in &self.insns[idx..(idx + 500).min(n)] {
                let a = u64::from(curr.addr);
                if is_blr(curr) {
                    func.end = a + 4;
                    found = true;
                    break;
                }
                if a != target && self.functions.contains_key(&a) {
                    func.end = a;
                    found = true;
                    break;
                }
            }
            if found && func.size() >= 4 {
                self.functions.insert(target, func);
            }
        }
    }

    pub fn extend_function_extents(&mut self) -> usize {
        let starts: Vec<u64> = self.functions.keys().copied().collect();
        let n = self.insns.len();
        let mut grown = 0;
        for (k, &start) in starts.iter().enumerate() {
            let cap = starts.get(k + 1).copied().unwrap_or_else(|| {
                self.insns
                    .last()
                    .map_or(start + 4, |l| u64::from(l.addr) + 4)
            });
            if !self.idx.contains_key(&start) {
                continue;
            }
            let fend = self.functions[&start].end;
            let mut seen = HashSet::new();
            let mut work = vec![start];
            let mut max_end = fend;
            while let Some(b) = work.pop() {
                if seen.contains(&b) || !(start <= b && b < cap) {
                    continue;
                }
                seen.insert(b);
                let Some(&j0) = self.idx.get(&b) else {
                    continue;
                };
                for insn in &self.insns[j0..n] {
                    let a = u64::from(insn.addr);
                    if a >= cap {
                        break;
                    }
                    max_end = max_end.max(a + 4);
                    if let Some(t) = Self::cfg_target(insn)
                        && start <= t
                        && t < cap
                    {
                        work.push(t);
                    }
                    if is_blr(insn) || matches!(&*insn.mnem, "b" | "ba" | "bctr") {
                        break;
                    }
                }
            }
            let new_end = max_end.max(fend).min(cap);
            if new_end > fend {
                if let Some(f) = self.functions.get_mut(&start) {
                    f.end = new_end;
                }
                grown += 1;
            }
        }
        grown
    }

    pub fn apply_seeds(&mut self) -> usize {
        let live: Vec<u64> = self
            .seeds
            .iter()
            .copied()
            .filter(|a| self.idx.contains_key(a) && !self.functions.contains_key(a))
            .collect();
        let all: BTreeSet<u64> = self
            .functions
            .keys()
            .copied()
            .chain(live.iter().copied())
            .collect();
        let all: Vec<u64> = all.into_iter().collect();
        let n = self.insns.len();
        for &addr in &live {
            let k = all.partition_point(|s| *s <= addr);
            let nxt = all.get(k).copied();
            let idx = self.idx[&addr];
            let mut end = None;
            for cur in &self.insns[idx..(idx + 2000).min(n)] {
                let a = u64::from(cur.addr);
                if let Some(x) = nxt
                    && a >= x
                {
                    end = Some(x);
                    break;
                }
                if is_blr(cur) {
                    end = Some(a + 4);
                    break;
                }
            }
            let end = end.unwrap_or_else(|| nxt.unwrap_or(addr + 4));
            self.functions.insert(
                addr,
                Function {
                    start: addr,
                    end: end.max(addr + 4),
                    ..Function::default()
                },
            );
        }
        live.len()
    }

    pub fn drop_prologue_slivers(&mut self, bl_targets: &HashSet<u64>) -> usize {
        if self.seeds.is_empty() {
            return 0;
        }
        let mut seeds: Vec<u64> = self.seeds.iter().copied().collect();
        seeds.sort_unstable();
        let mut drop = Vec::new();
        for &start in self.functions.keys() {
            if self.seeds.contains(&start) || bl_targets.contains(&start) {
                continue;
            }
            let k = seeds.partition_point(|s| *s <= start);
            if k == 0 {
                continue;
            }
            let seed = seeds[k - 1];
            if seed == start || start - seed > 32 {
                continue;
            }
            let (Some(&i0), Some(&i1)) = (self.idx.get(&seed), self.idx.get(&start)) else {
                continue;
            };
            if i0 < i1
                && self.insns[i0..i1]
                    .iter()
                    .any(|x| matches!(&*x.mnem, "blr" | "b" | "rfid"))
            {
                continue;
            }
            drop.push(start);
        }
        for s in &drop {
            self.functions.remove(s);
        }
        drop.len()
    }

    pub fn clip_overlaps(&mut self) -> usize {
        let starts: Vec<u64> = self.functions.keys().copied().collect();
        let mut clipped = 0;
        for (k, start) in starts.iter().enumerate() {
            let nxt = starts.get(k + 1).copied();
            let Some(f) = self.functions.get_mut(start) else {
                continue;
            };
            if let Some(x) = nxt
                && f.end > x
            {
                f.end = x;
                clipped += 1;
            }
            if f.end <= *start {
                f.end = nxt.map_or(start + 4, |x| (start + 4).min(x));
            }
        }
        clipped
    }

    pub fn build_call_graph(&mut self) {
        let edges: Vec<(u64, u64)> = self
            .functions
            .iter()
            .flat_map(|(a, f)| f.calls.iter().map(move |t| (*t, *a)))
            .collect();
        for (callee, caller) in edges {
            if let Some(f) = self.functions.get_mut(&callee) {
                f.callers.push(caller);
            }
        }
    }

    /// Every pass in order (`FunctionFinder.run`), with the Python's stderr progress notes.
    pub fn run(&mut self) -> Vec<Function> {
        let t0 = Instant::now();
        let secs = |t: Instant| t.elapsed().as_secs_f64();
        self.find_prologue_functions();
        note(&format!(
            "prologue pass: {} functions ({:.1}s)",
            self.functions.len(),
            secs(t0)
        ));
        let t = Instant::now();
        self.find_leaf_functions();
        note(&format!(
            "leaf pass: {} functions ({:.1}s)",
            self.functions.len(),
            secs(t)
        ));
        if !self.seeds.is_empty() {
            let t = Instant::now();
            let added = self.apply_seeds();
            let bl = self.all_bl_targets();
            let dropped = self.drop_prologue_slivers(&bl);
            note(&format!(
                "seed pass: +{added} seeded starts, -{dropped} prologue slivers -> {} ({:.1}s)",
                self.functions.len(),
                secs(t)
            ));
        }
        let t = Instant::now();
        let grown = self.extend_function_extents();
        note(&format!(
            "extent pass: {grown} functions grown over their basic blocks ({:.1}s)",
            secs(t)
        ));
        let t = Instant::now();
        let before = self.functions.len();
        self.find_call_target_functions();
        note(&format!(
            "call-target pass: +{} bl targets no other pass found -> {} ({:.1}s)",
            self.functions.len() - before,
            self.functions.len(),
            secs(t)
        ));
        let t = Instant::now();
        self.find_branch_target_functions();
        note(&format!(
            "branch-target pass: {} functions ({:.1}s)",
            self.functions.len(),
            secs(t)
        ));
        let t = Instant::now();
        let clipped = self.clip_overlaps();
        note(&format!(
            "overlap clipping: {clipped} ranges trimmed ({:.1}s)",
            secs(t)
        ));
        self.build_call_graph();
        note(&format!(
            "done: {} functions total ({:.1}s)",
            self.functions.len(),
            secs(t0)
        ));
        self.functions.values().cloned().collect()
    }
}

/// Function starts from the `.opd` descriptor table (`collect_opd_seeds`): `{code, toc}`
/// word pairs in the data segments whose `toc` repeats at least 16 times, plus the entry.
#[must_use]
pub fn collect_opd_seeds(elf: &Elf, exec: &[(u64, u64)]) -> HashSet<u64> {
    let word = |b: &[u8]| {
        let w: [u8; 4] = b.try_into().unwrap_or_default();
        u64::from(if elf.big_endian {
            u32::from_be_bytes(w)
        } else {
            u32::from_le_bytes(w)
        })
    };
    let in_exec = |a: u64| exec.iter().any(|&(lo, hi)| lo <= a && a < hi);
    let data: Vec<(u64, &[u8])> = elf
        .program_headers
        .iter()
        .filter(|ph| ph.p_type == PT_LOAD && ph.p_filesz > 0 && ph.p_flags & 1 == 0)
        .map(|ph| (ph.p_vaddr, elf.segment(ph)))
        .collect();
    let nonexec = || {
        elf.program_headers
            .iter()
            .filter(|ph| ph.p_type == PT_LOAD && ph.p_memsz > 0 && ph.p_flags & 1 == 0)
    };
    let lo = nonexec().map(|ph| ph.p_vaddr).min().unwrap_or(0);
    let hi = nonexec()
        .map(|ph| ph.p_vaddr + ph.p_memsz)
        .max()
        .unwrap_or(0);
    let plausible = |a: u64| a != 0 && !in_exec(a) && lo <= a && a < hi;
    let mut freq: HashMap<u64, usize> = HashMap::new();
    for (_, d) in &data {
        for w in d.windows(8).step_by(4) {
            let (code, toc) = (word(&w[..4]), word(&w[4..]));
            if code % 4 == 0 && in_exec(code) && plausible(toc) {
                *freq.entry(toc).or_default() += 1;
            }
        }
    }
    let keep: HashSet<u64> = freq
        .into_iter()
        .filter(|&(_, c)| c >= 16)
        .map(|(t, _)| t)
        .collect();
    let mut seeds = HashSet::new();
    if !keep.is_empty() {
        for (_, d) in &data {
            for w in d.windows(8).step_by(4) {
                let (code, toc) = (word(&w[..4]), word(&w[4..]));
                if keep.contains(&toc) && code % 4 == 0 && in_exec(code) {
                    seeds.insert(code);
                }
            }
        }
    }
    let entry = elf.e_entry;
    for (vaddr, d) in &data {
        if *vaddr <= entry && entry + 4 <= vaddr + d.len() as u64 {
            let at = usize::try_from(entry - vaddr).unwrap_or(usize::MAX);
            let code = word(&d[at..at + 4]);
            if in_exec(code) && code % 4 == 0 {
                seeds.insert(code);
            }
            break;
        }
    }
    if in_exec(entry) {
        seeds.insert(entry);
    }
    seeds
}

/// Function starts from Ghidra/IDA `functions.json` exports (`load_external_seeds`).
#[must_use]
pub fn load_external_seeds(paths: &[String], exec: &[(u64, u64)]) -> HashSet<u64> {
    let in_exec = |a: i128| {
        exec.iter()
            .any(|&(lo, hi)| i128::from(lo) <= a && a < i128::from(hi))
    };
    let norm = |v: &serde_json::Value| -> Option<i128> {
        match v {
            serde_json::Value::String(s) => py_int16(s).map(i128::from),
            serde_json::Value::Number(n) => n
                .as_i64()
                .map(i128::from)
                .or_else(|| n.as_u64().map(i128::from))
                .or_else(|| {
                    n.as_f64()
                        .and_then(|f| format!("{:.0}", f.trunc()).parse().ok())
                }),
            serde_json::Value::Bool(b) => Some(i128::from(*b)),
            _ => None,
        }
    };
    let mut out = HashSet::new();
    for path in paths {
        let data: serde_json::Value = match std::fs::read_to_string(path)
            .map_err(|e| e.to_string())
            .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()))
        {
            Ok(v) => v,
            Err(e) => {
                note(&format!("seed-json: cannot read {path}: {e}"));
                continue;
            }
        };
        let items = match &data {
            serde_json::Value::Array(a) => a.clone(),
            serde_json::Value::Object(o) => o
                .get("functions")
                .and_then(|f| f.as_array().cloned())
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        for it in &items {
            let a = if let Some(o) = it.as_object() {
                let truthy = o.get("thunk").is_some_and(|t| match t {
                    serde_json::Value::Null => false,
                    serde_json::Value::Bool(b) => *b,
                    serde_json::Value::Number(n) => n.as_f64() != Some(0.0),
                    serde_json::Value::String(s) => !s.is_empty(),
                    serde_json::Value::Array(a) => !a.is_empty(),
                    serde_json::Value::Object(m) => !m.is_empty(),
                });
                if truthy {
                    continue;
                }
                ["addr", "start", "address", "ea"]
                    .iter()
                    .find_map(|k| o.get(*k))
                    .and_then(norm)
            } else {
                norm(it)
            };
            if let Some(a) = a
                && a % 4 == 0
                && in_exec(a)
                && let Ok(a) = u64::try_from(a)
            {
                out.insert(a);
            }
        }
    }
    out
}

/// The command line of `find_functions.py`.
#[allow(clippy::struct_excessive_bools, reason = "argparse switches")]
#[derive(Debug, Default)]
pub struct Args {
    pub input: String,
    pub raw: bool,
    pub base: u64,
    pub little_endian: bool,
    pub json: bool,
    pub call_graph: bool,
    pub min_size: i64,
    pub no_opd: bool,
    pub seed_json: Vec<String>,
    pub output: Option<String>,
}

/// The instruction stream of an ELF's executable segments (or its first loaded one), with
/// their `[lo, hi)` ranges; `None` when the file does not parse as an ELF.
#[must_use]
pub fn exec_insns(elf: &Elf) -> (Vec<Insn>, Vec<(u64, u64)>) {
    let mut insns = Vec::new();
    let mut ranges = Vec::new();
    let take = |ph: &crate::tools::ppu_loader::ProgramHeader,
                insns: &mut Vec<Insn>,
                ranges: &mut Vec<(u64, u64)>| {
        #[allow(clippy::cast_possible_truncation, reason = "PS3 addresses are 32-bit")]
        insns.extend(disassemble(
            elf.segment(ph),
            ph.p_vaddr as u32,
            elf.big_endian,
        ));
        ranges.push((ph.p_vaddr, ph.p_vaddr + ph.p_filesz));
    };
    for ph in &elf.program_headers {
        if ph.p_type == PT_LOAD && ph.p_flags & 1 != 0 {
            take(ph, &mut insns, &mut ranges);
        }
    }
    if insns.is_empty()
        && let Some(ph) = elf
            .program_headers
            .iter()
            .find(|ph| ph.p_type == PT_LOAD && ph.p_filesz > 0)
    {
        take(ph, &mut insns, &mut ranges);
    }
    (insns, ranges)
}

/// `find_functions.py`'s `main`: returns the process exit code and what it printed.
///
/// # Errors
/// When the input cannot be read or the output cannot be written.
pub fn main(args: &Args) -> Result<(u8, String), String> {
    let file = std::fs::read(&args.input).map_err(|e| format!("{}: {e}", args.input))?;
    let big = !args.little_endian;
    let mut seeds = HashSet::new();
    #[allow(clippy::cast_possible_truncation, reason = "PS3 addresses are 32-bit")]
    let raw = |file: &[u8], big| {
        (
            disassemble(file, args.base as u32, big),
            vec![(args.base, args.base + file.len() as u64)],
        )
    };
    let (insns, ranges) = if args.raw {
        raw(&file, big)
    } else {
        match Elf::parse(file.clone()) {
            Ok(elf) => {
                let (insns, ranges) = exec_insns(&elf);
                if !args.no_opd {
                    let t = Instant::now();
                    seeds = collect_opd_seeds(&elf, &ranges);
                    note(&format!(
                        "opd scan: {} descriptor code addresses ({:.1}s)",
                        seeds.len(),
                        t.elapsed().as_secs_f64()
                    ));
                    let text: u64 = ranges.iter().map(|(lo, hi)| hi - lo).sum();
                    if text > 0x40000 && seeds.len() <= 1 {
                        note(&format!(
                            "WARNING: only {} .opd descriptor(s) found in {} KB of text -- the \
                             table was likely missed; address-taken functions may go undetected",
                            seeds.len(),
                            text / 1024
                        ));
                    }
                }
                (insns, ranges)
            }
            Err(e) => {
                eprintln!("Warning: ELF parse failed ({e}), treating as raw");
                raw(&file, big)
            }
        }
    };
    if insns.is_empty() {
        eprintln!("No instructions to analyse.");
        return Ok((1, String::new()));
    }
    if !args.seed_json.is_empty() {
        let ext = load_external_seeds(&args.seed_json, &ranges);
        let new = ext.difference(&seeds).count();
        let in_range = ext.len();
        seeds.extend(ext);
        note(&format!(
            "external seeds: +{new} new starts from {} file(s) ({in_range} in range)",
            args.seed_json.len()
        ));
    }
    note(&format!(
        "disassembled {} instructions across {} executable segment(s)",
        insns.len(),
        ranges.len()
    ));
    let mut finder = Finder::new(&insns, args.min_size, seeds.clone());
    let functions = finder.run();
    if !seeds.is_empty() {
        let starts: HashSet<u64> = functions.iter().map(|f| f.start).collect();
        let unseated: Vec<u64> = seeds
            .iter()
            .copied()
            .filter(|a| !starts.contains(a))
            .collect();
        if let Some(first) = unseated.iter().min() {
            note(&format!(
                "WARNING: {} seed addresses are not function starts (first: 0x{first:08X})",
                unseated.len()
            ));
        } else {
            note("verified: every .opd descriptor address is a function start");
        }
    }
    let mut out = String::new();
    if let Some(path) = &args.output {
        std::fs::write(path, output_json(&functions)).map_err(|e| format!("{path}: {e}"))?;
        let _ = writeln!(out, "Wrote {} functions to {path}", functions.len());
        return Ok((0, out));
    }
    if args.json {
        out.push_str(&full_json(&functions, args.call_graph));
        out.push('\n');
    } else {
        table(&mut out, &functions, args.call_graph);
    }
    Ok((0, out))
}

/// `json.dump([{"start", "end"}], indent=2)`, the lifter's `--functions` input.
#[must_use]
pub fn output_json(functions: &[Function]) -> String {
    if functions.is_empty() {
        return "[]".into();
    }
    let mut s = String::from("[");
    for (i, f) in functions.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(
            s,
            "\n  {{\n    \"start\": \"0x{:08X}\",\n    \"end\": \"0x{:08X}\"\n  }}",
            f.start, f.end
        );
    }
    s.push_str("\n]");
    s
}

fn full_json(functions: &[Function], call_graph: bool) -> String {
    use serde_json::{Map, Value};
    let hex = |a: u64| Value::String(format!("0x{a:08X}"));
    let funcs: Vec<Value> = functions
        .iter()
        .map(|f| {
            let mut m = Map::new();
            m.insert("start".into(), hex(f.start));
            m.insert("end".into(), hex(f.end));
            m.insert("size".into(), f.size().into());
            m.insert("stack_size".into(), f.stack_size.into());
            m.insert("has_prologue".into(), f.has_prologue.into());
            m.insert("has_epilogue".into(), f.has_epilogue.into());
            m.insert("is_leaf".into(), f.is_leaf.into());
            m.insert(
                "calls".into(),
                Value::Array(f.calls.iter().map(|a| hex(*a)).collect()),
            );
            m.insert("num_callers".into(), f.callers.len().into());
            Value::Object(m)
        })
        .collect();
    let mut top = Map::new();
    top.insert("total_functions".into(), functions.len().into());
    top.insert("functions".into(), Value::Array(funcs));
    if call_graph {
        let edges = functions
            .iter()
            .flat_map(|f| {
                f.calls.iter().map(move |t| {
                    let mut e = Map::new();
                    e.insert("from".into(), hex(f.start));
                    e.insert("to".into(), hex(*t));
                    Value::Object(e)
                })
            })
            .collect();
        top.insert("call_graph".into(), Value::Array(edges));
    }
    py_dumps2(&Value::Object(top))
}

/// `json.dumps(v, indent=2)` for the keys-in-order maps above (`serde_json`'s
/// `preserve_order` is off, so maps here are built only with already-sorted or fixed keys
/// and re-ordered below).
fn py_dumps2(v: &serde_json::Value) -> String {
    fn go(out: &mut String, v: &serde_json::Value, depth: usize, order: &[&str]) {
        use serde_json::Value;
        let pad = |out: &mut String, d: usize| {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', d * 2));
        };
        match v {
            Value::Array(a) if a.is_empty() => out.push_str("[]"),
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    pad(out, depth + 1);
                    go(out, x, depth + 1, order);
                }
                pad(out, depth);
                out.push(']');
            }
            Value::Object(m) if m.is_empty() => out.push_str("{}"),
            Value::Object(m) => {
                out.push('{');
                let mut keys: Vec<&String> = m.keys().collect();
                keys.sort_by_key(|k| order.iter().position(|o| o == k).unwrap_or(usize::MAX));
                for (i, k) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    pad(out, depth + 1);
                    let _ = write!(out, "{}: ", Value::String(k.clone()));
                    go(out, &m[k], depth + 1, order);
                }
                pad(out, depth);
                out.push('}');
            }
            other => out.push_str(&other.to_string()),
        }
    }
    const ORDER: [&str; 14] = [
        "total_functions",
        "functions",
        "call_graph",
        "start",
        "end",
        "size",
        "stack_size",
        "has_prologue",
        "has_epilogue",
        "is_leaf",
        "calls",
        "num_callers",
        "from",
        "to",
    ];
    let mut s = String::new();
    go(&mut s, v, 0, &ORDER);
    s
}

fn table(out: &mut String, functions: &[Function], call_graph: bool) {
    let _ = writeln!(out, "Found {} functions:\n", functions.len());
    let _ = writeln!(
        out,
        "{:>12}  {:>12}  {:>8}  {:>6}  {:>3}  {:>3}  {:>4}  {:>5}  {:>7}",
        "Start", "End", "Size", "Stack", "Pro", "Epi", "Leaf", "Calls", "Callers"
    );
    let _ = writeln!(out, "{}", "-".repeat(80));
    let yn = |b: bool| if b { "Y" } else { "-" };
    for f in functions {
        let _ = writeln!(
            out,
            "0x{:08X}  0x{:08X}  {:8}  {:6}  {:>3}  {:>3}  {:>4}  {:5}  {:7}",
            f.start,
            f.end,
            f.size(),
            f.stack_size,
            yn(f.has_prologue),
            yn(f.has_epilogue),
            yn(f.is_leaf),
            f.calls.len(),
            f.callers.len()
        );
    }
    if call_graph {
        let edges: usize = functions.iter().map(|f| f.calls.len()).sum();
        let _ = writeln!(out, "\nCall graph ({edges} edges):");
        for f in functions.iter().filter(|f| !f.calls.is_empty()) {
            let t: Vec<String> = f
                .calls
                .iter()
                .take(10)
                .map(|t| format!("0x{t:08X}"))
                .collect();
            let more = if f.calls.len() > 10 {
                format!(" ... (+{})", f.calls.len() - 10)
            } else {
                String::new()
            };
            let _ = writeln!(out, "  0x{:08X} -> {}{more}", f.start, t.join(", "));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(words: &[u32], base: u32) -> Vec<Insn> {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
        disassemble(&bytes, base, true)
    }

    #[test]
    fn finds_a_prologue_function_and_its_leaf_callee() {
        // 0x100: mflr r0; std r0,16(r1); stdu r1,-0x70(r1); bl 0x120; addi r1,r1,0x70;
        //        ld r0,16(r1); mtlr r0; blr; 0x120: li r3,0; blr
        let insns = stream(
            &[
                0x7C08_02A6,
                0xF801_0010,
                0xF821_FF91,
                0x4800_0015,
                0x3821_0070,
                0xE801_0010,
                0x7C08_03A6,
                0x4E80_0020,
                0x3860_0000,
                0x4E80_0020,
            ],
            0x100,
        );
        let mut f = Finder::new(&insns, 8, HashSet::new());
        let fs = f.run();
        let spans: Vec<(u64, u64)> = fs.iter().map(|f| (f.start, f.end)).collect();
        assert_eq!(spans, [(0x100, 0x120), (0x120, 0x128)]);
        assert_eq!(fs[0].stack_size, 0x70);
        assert!(fs[0].has_epilogue && fs[1].is_leaf);
        assert_eq!(
            output_json(&fs[..1]),
            "[\n  {\n    \"start\": \"0x00000100\",\n    \"end\": \"0x00000120\"\n  }\n]"
        );
    }

    #[test]
    fn parses_ints_as_python_does() {
        assert_eq!(py_int16("0x1F"), Some(31));
        assert_eq!(py_int16(" 1f "), Some(31));
        assert_eq!(py_int0("-0x70"), Some(-0x70));
        assert_eq!(py_int0("012"), None);
        assert_eq!(py_int0("0"), Some(0));
    }
}
