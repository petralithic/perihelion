//! Switch dispatchers and their case tables (`discover_jump_tables`, `_const_base_targets`).

use super::ops::{py_hex, py_int0};
use crate::ppu::disasm::Insn;

/// Dispatchers in the order they were found, each with its sorted case targets.
pub type Tables = Vec<(u32, Vec<u32>)>;

/// `w.operands.split(',')`, each part stripped (an empty string gives one empty part).
fn split(s: &str) -> Vec<&str> {
    s.split(',').map(str::trim).collect()
}

/// `mem_disp`: the displacement of `disp(rN)`.
fn mem_disp(op: &str) -> Option<i128> {
    py_int0(op.split('(').next().unwrap_or("").trim())
}

/// The hex target in a branch's last operand.
fn last_target(x: &Insn) -> Option<i128> {
    let last = x.ops.rsplit(',').next().unwrap_or("").trim();
    if last.starts_with("0x") {
        py_hex(last)
    } else {
        None
    }
}

const fn is_cmp(m: &str) -> bool {
    matches!(m.as_bytes(), b"cmplwi" | b"cmpwi")
}

fn is_st_or_lf(m: &str) -> bool {
    m.starts_with("st") || m.starts_with("lf")
}

/// `_const_base_targets`: the landing sites of a table-less computed jump.
fn const_base_targets(
    win: &[Insn],
    rc: &str,
    read_u32: &dyn Fn(i128) -> Option<u32>,
    text_lo: i128,
    text_hi: i128,
    bctr: i128,
) -> Option<Vec<u32>> {
    let mut konst: i128 = 0;
    let mut have_add = false;
    let mut done = false;
    for w in win.iter().rev() {
        let ops = split(&w.ops);
        let m: &str = &w.mnem;
        if m == "mtctr" || ops[0] != rc {
            continue;
        }
        if m == "add" && !have_add && ops[1..ops.len().min(3)].contains(&rc) {
            have_add = true;
        } else if (m == "addis" || m == "addi") && have_add && ops.len() == 3 && ops[1] == rc {
            konst += py_int0(ops[2])? << if m == "addis" { 16 } else { 0 };
        } else if (m == "li" || m == "lis") && have_add && ops.len() == 2 {
            konst += py_int0(ops[1])? << if m == "lis" { 16 } else { 0 };
            done = true;
            break;
        } else {
            return None;
        }
    }
    if !done {
        return None;
    }
    let base = konst & 0xFFFF_FFFF;
    if !(text_lo <= base && base < text_hi) || base & 3 != 0 || (base - bctr).abs() > 0x1000 {
        return None;
    }
    let mut targets = Vec::new();
    for k in 0..64 {
        let a = base + 4 * k;
        let v = read_u32(a)?;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "masked to 32 bits"
        )]
        targets.push(a as u32);
        if v == 0x4E80_0020 || v == 0x4E80_0420 || (v >> 26 == 18 && v & 1 == 0) {
            return Some(targets);
        }
    }
    None
}

/// One candidate table base: `(r_base, disp, base_is_ld, disp2, disp2_is_ld)`.
struct Base<'a> {
    reg: &'a str,
    disp: i128,
    is_ld: bool,
    disp2: Option<i128>,
    disp2_is_ld: bool,
}

struct Scanner<'a> {
    insns: &'a [Insn],
    addrs: Vec<u32>,
    func_starts: &'a [i128],
}

impl Scanner<'_> {
    fn bisect_addr(&self, a: i128) -> usize {
        self.addrs.partition_point(|&x| i128::from(x) < a)
    }

    /// `_scan_lo`: the first instruction the base scans may look at.
    fn scan_lo(&self, i: usize) -> usize {
        let fs = self.func_starts;
        if !fs.is_empty() {
            let here = i128::from(self.insns[i].addr);
            let mut k = fs.partition_point(|&s| s <= here).cast_signed() - 1;
            while k > 0 {
                let j = self.bisect_addr(fs[k.cast_unsigned()]);
                if j == 0 || matches!(&*self.insns[j - 1].mnem, "b" | "blr" | "bctr" | "ba") {
                    break;
                }
                k -= 1;
            }
            if k >= 0 {
                return self.bisect_addr(fs[k.cast_unsigned()]);
            }
        }
        (0..i)
            .rev()
            .find(|&k| &*self.insns[k].mnem == "blr")
            .map_or(0, |k| k + 1)
    }

    /// `_live`: `insns[lo:i]` minus the blocks that end by leaving the function.
    fn live(&self, lo: usize, i: usize) -> Vec<&Insn> {
        let seg = &self.insns[lo..i];
        let mut targets = std::collections::HashSet::new();
        for x in seg {
            if x.mnem.starts_with('b')
                && !matches!(&*x.mnem, "blr" | "bctr" | "bctrl" | "blrl")
                && let Some(t) = last_target(x)
            {
                targets.insert(t);
            }
        }
        let ends_block =
            |x: &Insn| x.mnem.starts_with('b') && !matches!(&*x.mnem, "bl" | "bctrl" | "blrl");
        let fs = self.func_starts;
        let lo_addr = if fs.is_empty() {
            0
        } else {
            i128::from(self.insns[self.scan_lo(i)].addr)
        };
        let hi_addr = i128::from(self.insns[i].addr);
        let leaves = |x: &Insn| {
            if &*x.mnem == "blr" {
                return true;
            }
            if &*x.mnem != "b" || fs.is_empty() {
                return false;
            }
            let Some(t) = last_target(x) else {
                return false;
            };
            if t < lo_addr {
                return true;
            }
            if t > hi_addr {
                let k2 = fs.partition_point(|&s| s < t);
                return k2 < fs.len() && fs[k2] == t;
            }
            false
        };
        let mut out = Vec::new();
        let mut k = seg.len().cast_signed() - 1;
        while k >= 0 {
            let x = &seg[k.cast_unsigned()];
            if leaves(x) {
                while k > 0
                    && !targets.contains(&i128::from(seg[k.cast_unsigned()].addr))
                    && !ends_block(&seg[k.cast_unsigned() - 1])
                {
                    k -= 1;
                }
                k -= 1;
                continue;
            }
            out.push(x);
            k -= 1;
        }
        out.reverse();
        out
    }
}

/// `discover_jump_tables`: `mtctr rX; bctr` dispatchers and the cases their tables hold.
#[allow(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "the Python's one pass"
)]
pub fn discover(
    insns: &[Insn],
    read_u32: &dyn Fn(i128) -> Option<u32>,
    toc: &[i128],
    text_lo: i128,
    text_hi: i128,
    func_starts: &[i128],
) -> Tables {
    let debug = std::env::var("JT_DEBUG")
        .ok()
        .and_then(|v| py_int0(&v))
        .unwrap_or(0);
    let dbg = |addr: u32, msg: &dyn Fn() -> String| {
        if debug != 0 && i128::from(addr) == debug {
            println!("  [JT_DEBUG 0x{addr:X}] {}", msg());
        }
    };
    let sc = Scanner {
        insns,
        addrs: if func_starts.is_empty() {
            Vec::new()
        } else {
            insns.iter().map(|x| x.addr).collect()
        },
        func_starts,
    };
    let mut tables: Tables = Vec::new();
    for i in 0..insns.len() {
        if &*insns[i].mnem != "bctr" {
            continue;
        }
        let here = insns[i].addr;
        dbg(here, &|| "bctr found".into());
        let win = &insns[i.saturating_sub(30)..i];
        let win_cand = sc.live(sc.scan_lo(i), i);
        let mut rc = None;
        for w in win.iter().rev() {
            if &*w.mnem == "mtctr" {
                rc = Some(w.ops.trim());
                break;
            }
            if matches!(&*w.mnem, "bctr" | "bctrl" | "blr" | "bl" | "blrl") {
                break;
            }
        }
        dbg(here, &|| format!("rC={}", rc.unwrap_or("None")));
        let Some(rc) = rc else { continue };
        if let Some(cb) = const_base_targets(win, rc, read_u32, text_lo, text_hi, i128::from(here))
            && !cb.is_empty()
        {
            tables.push((here, cb));
            continue;
        }
        // The index load: `lwzx`/`lwax`, or `add rT,rA,rB; lwz rV,0(rT)`.
        let mut lwzx: Option<(u32, String)> = win
            .iter()
            .rev()
            .find(|w| matches!(&*w.mnem, "lwzx" | "lwax"))
            .map(|w| (w.addr, w.ops.to_string()));
        if lwzx.is_none() {
            for w in win.iter().rev() {
                if &*w.mnem != "lwz" {
                    continue;
                }
                let a = split(&w.ops);
                if a.len() == 2 && a[1].contains('(') && mem_disp(a[1]) == Some(0) {
                    let rt = a[1]
                        .split('(')
                        .nth(1)
                        .unwrap_or("")
                        .trim_end_matches(')')
                        .trim();
                    if let Some(add) = win
                        .iter()
                        .rev()
                        .find(|v| &*v.mnem == "add" && split(&v.ops)[0] == rt)
                    {
                        let ap = split(&add.ops);
                        lwzx = Some((w.addr, format!("{}, {}, {}", a[0], ap[1], ap[2])));
                        break;
                    }
                }
            }
        }
        dbg(here, &|| {
            format!("lwzx={}", lwzx.as_ref().map_or("None", |l| l.1.as_str()))
        });
        let Some((lwzx_addr, lwzx_ops)) = lwzx else {
            continue;
        };
        let p = split(&lwzx_ops);
        if p.len() != 3 {
            continue;
        }
        let mut off: Vec<&str> = vec![p[0]];
        for w in win {
            if matches!(&*w.mnem, "extsw" | "extsb" | "extsh") {
                let a = split(&w.ops);
                if a.len() >= 2 && off.contains(&a[1]) && !off.contains(&a[0]) {
                    off.push(a[0]);
                }
            }
        }
        let mut cands = vec![p[1], p[2]];
        'adds: for w in win {
            if &*w.mnem != "add" {
                continue;
            }
            let a = split(&w.ops);
            if a.len() != 3 {
                continue;
            }
            for (o, b) in [(a[1], a[2]), (a[2], a[1])] {
                if off.contains(&o) && cands.contains(&b) {
                    let mut c2 = vec![b];
                    c2.extend(cands.iter().copied().filter(|c| *c != b));
                    cands = c2;
                    break 'adds;
                }
            }
        }
        let mut bases: Vec<Base<'_>> = Vec::new();
        for cand in cands {
            let mut disp = None;
            let mut is_ld = false;
            let mut disp2 = None;
            let mut disp2_is_ld = false;
            for w in win_cand.iter().rev().filter(|x| x.addr < lwzx_addr) {
                let a = split(&w.ops);
                if a[0] != cand || is_st_or_lf(&w.mnem) {
                    continue;
                }
                let load = matches!(&*w.mnem, "lwz" | "ld") && a.len() == 2;
                if load && a[1].contains("(r2)") {
                    disp = mem_disp(a[1]);
                    is_ld = &*w.mnem == "ld";
                } else if load && a[1].contains("(r1)") {
                    // A spill: the slot's nearest store, then that register's TOC load.
                    let (slot, at) = (mem_disp(a[1]), w.addr);
                    let mut src = None;
                    for w2 in win_cand.iter().rev().filter(|x| x.addr < at) {
                        let b = split(&w2.ops);
                        let st = matches!(&*w2.mnem, "std" | "stw");
                        if st && b.len() == 2 && b[1].contains("(r1)") && mem_disp(b[1]) == slot {
                            src = Some((b[0], w2.addr));
                            break;
                        }
                        if b[0] == "r1" && !st {
                            break;
                        }
                    }
                    if let Some((sreg, sat)) = src {
                        for w2 in win_cand.iter().rev().filter(|x| x.addr < sat) {
                            let b = split(&w2.ops);
                            if b[0] != sreg || is_st_or_lf(&w2.mnem) {
                                continue;
                            }
                            if matches!(&*w2.mnem, "lwz" | "ld")
                                && b.len() == 2
                                && b[1].contains("(r2)")
                            {
                                disp = mem_disp(b[1]);
                                is_ld = &*w2.mnem == "ld";
                            }
                            break;
                        }
                    }
                } else if load && a[1].contains('(') {
                    // Two levels: `lwz rB,d2(rM)` with rM itself loaded from the TOC.
                    let open = a[1].find('(').unwrap_or(0);
                    let mid = a[1]
                        .get(open + 1..a[1].len().saturating_sub(1))
                        .unwrap_or("")
                        .trim();
                    let d2 = mem_disp(a[1]);
                    let d2_is_ld = &*w.mnem == "ld";
                    let mut scan = sc.live(i.saturating_sub(30), i);
                    let mut resolved = false;
                    for pass in 0..2 {
                        for w2 in scan.iter().rev() {
                            let b = split(&w2.ops);
                            if b[0] != mid || is_st_or_lf(&w2.mnem) {
                                continue;
                            }
                            let l2 = matches!(&*w2.mnem, "lwz" | "ld") && b.len() == 2;
                            if l2 && b[1].replace(' ', "").ends_with("(r1)") {
                                continue;
                            }
                            if l2 && b[1].contains("(r2)") {
                                disp = mem_disp(b[1]);
                                is_ld = &*w2.mnem == "ld";
                                disp2 = d2;
                                disp2_is_ld = d2_is_ld;
                            }
                            resolved = true;
                            break;
                        }
                        if resolved || pass == 1 {
                            break;
                        }
                        scan = sc.live(sc.scan_lo(i), i);
                    }
                }
                break;
            }
            if let Some(d) = disp {
                bases.push(Base {
                    reg: cand,
                    disp: d,
                    is_ld,
                    disp2,
                    disp2_is_ld,
                });
            }
        }
        dbg(here, &|| {
            let b: Vec<String> = bases
                .iter()
                .map(|b| {
                    let py_b = |v: bool| if v { "True" } else { "False" };
                    format!(
                        "('{}', {}, {}, {}, {})",
                        b.reg,
                        b.disp,
                        py_b(b.is_ld),
                        b.disp2.map_or_else(|| "None".into(), |d| d.to_string()),
                        py_b(b.disp2_is_ld)
                    )
                })
                .collect();
            let t: Vec<String> = toc.iter().map(ToString::to_string).collect();
            format!("bases=[{}] toc=[{}]", b.join(", "), t.join(", "))
        });
        if bases.is_empty() || toc.is_empty() {
            continue;
        }
        let mut best: Vec<u32> = Vec::new();
        let mut best_key = (0usize, 0usize);
        for b in &bases {
            let is_offset = win.iter().any(|w| {
                let a = split(&w.ops);
                &*w.mnem == "add" && a[0] == rc && a[1..].contains(&b.reg)
            });
            let idx_reg = if b.reg == p[2] { p[1] } else { p[2] };
            let mut raw_idx = idx_reg;
            for w in win.iter().rev() {
                let a = split(&w.ops);
                if a[0] == idx_reg {
                    if matches!(
                        &*w.mnem,
                        "rldic"
                            | "rldicl"
                            | "rldicr"
                            | "rlwinm"
                            | "clrlsldi"
                            | "sldi"
                            | "slwi"
                            | "clrldi"
                    ) && a.len() >= 2
                    {
                        raw_idx = a[1];
                    }
                    break;
                }
            }
            let bound = |list: &mut dyn Iterator<Item = &Insn>| {
                let mut count: Option<i128> = None;
                for w in list {
                    if !is_cmp(&w.mnem) {
                        continue;
                    }
                    let a = split(&w.ops);
                    let reg = if a[0].starts_with("cr") {
                        a.get(1).copied()
                    } else {
                        Some(a[0])
                    };
                    if reg == Some(raw_idx)
                        && let Some(c) = py_int0(a[a.len() - 1])
                        && count.is_none_or(|n| c > n)
                    {
                        count = Some(c);
                    }
                }
                count
            };
            let mut count = bound(&mut win.iter().rev());
            if count.is_none() {
                count = bound(&mut win_cand.iter().rev().copied());
            }
            let count = match count {
                Some(c) if (0..=4096).contains(&c) => c,
                _ => 256,
            };
            let scan = (count + 1).clamp(256, 4096);
            for &cand in toc {
                if cand == 0 {
                    continue;
                }
                let read_ptr = |ea: i128, is_ld: bool| -> Option<i128> {
                    let ea = ea & 0xFFFF_FFFF;
                    if !is_ld {
                        return read_u32(ea).map(i128::from);
                    }
                    if read_u32(ea).is_some_and(|v| v != 0) {
                        return None;
                    }
                    read_u32((ea + 4) & 0xFFFF_FFFF).map(i128::from)
                };
                let mut table_base = read_ptr(cand + b.disp, b.is_ld);
                if let (Some(tb), Some(d2)) = (table_base, b.disp2) {
                    table_base = read_ptr(tb + d2, b.disp2_is_ld);
                }
                dbg(here, &|| {
                    format!(
                        "r_base={} cand_toc=0x{cand:X} table_base={} count={count} is_offset={} text=[0x{text_lo:X},0x{text_hi:X})",
                        b.reg,
                        table_base.map_or_else(|| "None".into(), |t| format!("{t:#x}")),
                        if is_offset { "True" } else { "False" }
                    )
                });
                let Some(tb) = table_base else { continue };
                let mut targets: Vec<i128> = Vec::new();
                let mut min_fwd: Option<i128> = None;
                for k in 0..scan {
                    let ea = (tb + k * 4) & 0xFFFF_FFFF;
                    if let Some(f) = min_fwd
                        && ea >= f
                    {
                        dbg(here, &|| {
                            format!("  stop at k={k}: cursor 0x{ea:X} reached first case 0x{f:X}")
                        });
                        break;
                    }
                    let Some(v) = read_u32(ea) else { break };
                    let v = i128::from(v);
                    let t = if is_offset {
                        let off = if v & 0x8000_0000 != 0 {
                            v - (1 << 32)
                        } else {
                            v
                        };
                        (tb + off) & 0xFFFF_FFFF
                    } else {
                        v
                    };
                    let valid = text_lo <= t && t < text_hi && t % 4 == 0;
                    if k < 3 {
                        dbg(here, &|| {
                            format!(
                                "  entry[{k}] raw=0x{v:X} -> target=0x{t:X} valid={}",
                                if valid { "True" } else { "False" }
                            )
                        });
                    }
                    if valid {
                        targets.push(t);
                        if t > tb && min_fwd.is_none_or(|f| t < f) {
                            min_fwd = Some(t);
                        }
                    } else if !targets.is_empty() || k >= 4 {
                        break;
                    }
                }
                dbg(here, &|| format!("decoded {} targets", targets.len()));
                let h = i128::from(here);
                let key = (
                    targets.iter().filter(|&&t| (t - h).abs() < 0x40000).count(),
                    targets.len(),
                );
                if key > best_key {
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "masked to 32 bits"
                    )]
                    {
                        best = targets.iter().map(|&t| t as u32).collect();
                    }
                    best_key = key;
                }
            }
        }
        if !best.is_empty() {
            best.sort_unstable();
            best.dedup();
            tables.push((here, best));
        }
    }
    tables
}
