//! SPU function boundaries (ps3recomp's `tools/find_spu_functions.py`): the seeds (entry,
//! `STT_FUNC` symbols, branch and call targets, link-register and computed-branch immediates,
//! jump tables, continuation immediates, Duff's-device ladders, data function-pointer
//! tables) and each start's end, as the Python found them.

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
    reason = "local-store casts and Python-shaped functions"
)]

use super::spu_disasm::{Insn, Mnemonic as M, disassemble};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write;

const STT_FUNC: u32 = 2;
const SHT_SYMTAB: u32 = 2;

/// A program header the finder uses.
#[derive(Clone, Copy, Debug)]
pub struct Phdr {
    pub kind: u32,
    pub off: u32,
    pub vaddr: u32,
    pub filesz: u32,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug)]
struct Shdr {
    kind: u32,
    off: u32,
    size: u32,
    entsize: u32,
}

/// The parts of an SPU ELF the finder reads.
#[derive(Clone, Debug)]
pub struct Elf {
    pub entry: u32,
    pub phs: Vec<Phdr>,
    shs: Vec<Shdr>,
}

fn be32(b: &[u8], o: usize) -> Result<u32, String> {
    b.get(o..o + 4)
        .map(|w| u32::from_be_bytes([w[0], w[1], w[2], w[3]]))
        .ok_or_else(|| "unpack requires a buffer of 4 bytes".to_string())
}

fn be16(b: &[u8], o: usize) -> Result<u32, String> {
    b.get(o..o + 2)
        .map(|w| u32::from(u16::from_be_bytes([w[0], w[1]])))
        .ok_or_else(|| "unpack requires a buffer of 2 bytes".to_string())
}

/// `parse_elf`: the header, program headers and section headers, with the Python's errors.
pub fn parse_elf(buf: &[u8]) -> Result<Elf, String> {
    if buf.get(..4) != Some(b"\x7fELF".as_slice()) {
        return Err("Not an ELF file".into());
    }
    if buf.get(5) != Some(&2) {
        return Err("Not big-endian (SPU ELFs are BE)".into());
    }
    if be16(buf, 0x12)? != 23 {
        return Err("Not an SPU ELF (e_machine != 23)".into());
    }
    let entry = be32(buf, 0x18)?;
    let (phoff, shoff) = (be32(buf, 0x1C)? as usize, be32(buf, 0x20)? as usize);
    let (phes, phnum) = (be16(buf, 0x2A)? as usize, be16(buf, 0x2C)? as usize);
    let (shes, shnum) = (be16(buf, 0x2E)? as usize, be16(buf, 0x30)? as usize);
    let mut phs = Vec::with_capacity(phnum);
    for i in 0..phnum {
        let o = phoff + i * phes;
        phs.push(Phdr {
            kind: be32(buf, o)?,
            off: be32(buf, o + 4)?,
            vaddr: be32(buf, o + 8)?,
            filesz: be32(buf, o + 16)?,
            flags: be32(buf, o + 24)?,
        });
    }
    let mut shs = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let o = shoff + i * shes;
        be32(buf, o + 36)?;
        shs.push(Shdr {
            kind: be32(buf, o + 4)?,
            off: be32(buf, o + 16)?,
            size: be32(buf, o + 20)?,
            entsize: be32(buf, o + 36)?,
        });
    }
    Ok(Elf { entry, phs, shs })
}

/// `buf[a..b]` with Python's clamping.
fn slice(buf: &[u8], a: usize, b: usize) -> &[u8] {
    let a = a.min(buf.len());
    &buf[a..b.clamp(a, buf.len())]
}

/// `(addr, size)` of every `STT_FUNC` symbol (`read_symbols`), truncated to the bytes held.
fn read_symbols(buf: &[u8], shs: &[Shdr]) -> Result<Vec<(u32, u32)>, String> {
    let mut out = Vec::new();
    for sh in shs.iter().filter(|s| s.kind == SHT_SYMTAB) {
        if sh.entsize == 0 {
            continue;
        }
        let (off, ent) = (sh.off as usize, sh.entsize as usize);
        let avail = buf.len().saturating_sub(off) / ent;
        for i in 0..(sh.size as usize / ent).min(avail) {
            let o = off + i * ent;
            let (value, size, info) = (be32(buf, o + 4)?, be32(buf, o + 8)?, buf.get(o + 12));
            be16(buf, o + 14)?;
            if info.is_some_and(|i| u32::from(*i) & 0xF == STT_FUNC) {
                out.push((value, size));
            }
        }
    }
    Ok(out)
}

const fn is_exec_load(ph: &Phdr) -> bool {
    ph.kind == 1 && ph.flags & 1 != 0
}

/// `text_image`: every executable `PT_LOAD` in one image from the lowest address, gaps
/// zeroed. Returns the bytes and their address.
pub fn text_image(buf: &[u8], phs: &[Phdr]) -> Result<(Vec<u8>, u32), String> {
    let xs: Vec<&Phdr> = phs.iter().filter(|p| is_exec_load(p)).collect();
    let lo = xs
        .iter()
        .map(|p| p.vaddr)
        .min()
        .ok_or("No executable PT_LOAD segment found")?;
    let hi = xs
        .iter()
        .map(|p| u64::from(p.vaddr) + u64::from(p.filesz))
        .max()
        .unwrap_or(0);
    let mut img = vec![0u8; usize::try_from(hi - u64::from(lo)).map_err(|e| e.to_string())?];
    for p in xs {
        let src = slice(buf, p.off as usize, p.off as usize + p.filesz as usize);
        let at = (p.vaddr - lo) as usize;
        img[at..at + src.len()].copy_from_slice(src);
    }
    Ok((img, lo))
}

/// `pick_text`: `(file offset, vaddr, size)` of the first executable `PT_LOAD`.
pub fn pick_text(phs: &[Phdr]) -> Result<(u32, u32, u32), String> {
    phs.iter()
        .find(|p| is_exec_load(p))
        .map(|p| (p.off, p.vaddr, p.filesz))
        .ok_or_else(|| "No executable PT_LOAD segment found".into())
}

/// Python's `int(tok, 16) if tok.lower().startswith(("0x", "-0x")) else int(tok, 10)`.
pub fn parse_imm(tok: &str) -> Option<i64> {
    let lower = tok.to_ascii_lowercase();
    let (neg, rest) = lower
        .strip_prefix('-')
        .map_or((false, lower.as_str()), |r| (true, r));
    let v = if let Some(h) = rest.strip_prefix("0x") {
        if h.is_empty() || h.starts_with(['+', '-']) {
            return None;
        }
        i64::from_str_radix(h, 16).ok()?
    } else {
        return tok.parse().ok();
    };
    Some(if neg { -v } else { v })
}

/// Python's `int(tok, 0)` for the forms the disassembler prints.
pub fn parse_int0(tok: &str) -> Option<i64> {
    let (neg, rest) = tok.strip_prefix('-').map_or((false, tok), |r| (true, r));
    let v = if let Some(h) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        i64::from_str_radix(h, 16).ok()?
    } else if rest.len() > 1 && rest.starts_with('0') {
        // int("010", 0) is an error; only all-zero literals are allowed.
        if rest.bytes().all(|b| b == b'0') {
            0
        } else {
            return None;
        }
    } else {
        rest.parse::<i64>().ok()?
    };
    Some(if neg { -v } else { v })
}

/// Every resolved target of a direct branch or call (`collect_branch_targets`).
pub fn branch_targets(insns: &[Insn]) -> HashSet<i64> {
    let mut out = HashSet::new();
    for i in insns {
        if matches!(
            i.mn,
            M::Brsl | M::Brasl | M::Br | M::Bra | M::Brz | M::Brnz | M::Brhz | M::Brhnz
        ) {
            for t in i.ops() {
                if let Some(h) = t.strip_prefix("0x")
                    && let Ok(v) = i64::from_str_radix(h, 16)
                {
                    out.insert(v);
                }
            }
        }
    }
    out
}

/// `collect_brsl_targets`: the targets of `brsl`/`brasl`.
pub fn brsl_targets(insns: &[Insn]) -> HashSet<i64> {
    insns
        .iter()
        .filter(|i| matches!(i.mn, M::Brsl | M::Brasl))
        .flat_map(|i| {
            i.operands.split(',').filter_map(|t| {
                t.trim()
                    .strip_prefix("0x")
                    .and_then(|h| i64::from_str_radix(h, 16).ok())
            })
        })
        .collect()
}

/// `il`/`ila` with exactly `(reg, imm)` operands: the register and the parsed immediate.
fn imm_load(i: &Insn) -> Option<(&str, Option<i64>)> {
    if !matches!(i.mn, M::Il | M::Ila) {
        return None;
    }
    match i.ops().as_slice() {
        [r, t] => Some((r, parse_imm(t))),
        _ => None,
    }
}

/// `collect_link_register_targets`: immediates loaded into `$r0`.
fn link_register_targets(insns: &[Insn]) -> HashSet<i64> {
    insns
        .iter()
        .filter_map(imm_load)
        .filter(|(r, _)| *r == "$r0")
        .filter_map(|(_, v)| v)
        .collect()
}

/// `collect_computed_branch_targets`: the nearest `il`/`ila` of an indirect branch's
/// target register within 8 instructions.
fn computed_branch_targets(insns: &[Insn]) -> HashSet<i64> {
    const WINDOW: usize = 8;
    let mut out = HashSet::new();
    for (idx, ins) in insns.iter().enumerate() {
        if !matches!(
            ins.mn,
            M::Bi | M::Bisl | M::Bisled | M::Biz | M::Binz | M::Bihz | M::Bihnz
        ) {
            continue;
        }
        let ops = ins.ops();
        let Some(reg) = ops.last().filter(|r| r.starts_with("$r")) else {
            continue;
        };
        for w in insns[idx.saturating_sub(WINDOW)..idx].iter().rev() {
            if let Some((r, v)) = imm_load(w)
                && r == *reg
            {
                out.extend(v);
                break;
            }
        }
    }
    out
}

/// `collect_jump_table_targets`: every 4-aligned in-code `il`/`ila` immediate tried as a
/// table of absolute or table-relative entries.
fn jump_table_targets(
    insns: &[Insn],
    valid: &HashSet<i64>,
    code: &[u8],
    code_start: i64,
    code_end: i64,
) -> HashSet<i64> {
    const MAX_ENTRIES: usize = 32;
    let mut out = HashSet::new();
    let mut seen = HashSet::new();
    for (_, tbl) in insns.iter().filter_map(imm_load) {
        let Some(tbl) = tbl else { continue };
        if tbl == 0 || tbl & 3 != 0 || !(code_start..code_end).contains(&tbl) {
            continue;
        }
        if !seen.insert(tbl) {
            continue;
        }
        #[allow(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "in code"
        )]
        let off = (tbl - code_start) as usize;
        let mut entries = HashSet::new();
        for k in 0..MAX_ENTRIES {
            let o = off + 4 * k;
            let Some(w) = code.get(o..o + 4) else { break };
            let wrd = i64::from(u32::from_be_bytes([w[0], w[1], w[2], w[3]]));
            if wrd & 3 != 0 {
                break;
            }
            let abs_ok = valid.contains(&wrd);
            let rel = (tbl + wrd) & 0x3FFFF;
            let rel_ok = rel.trailing_zeros() >= 2 && valid.contains(&rel);
            if !abs_ok && !rel_ok {
                break;
            }
            if abs_ok {
                entries.insert(wrd);
            }
            if rel_ok {
                entries.insert(rel);
            }
        }
        if entries.len() >= 2 {
            out.extend(entries);
        }
    }
    out
}

/// `collect_ila_continuation_targets`: `il`/`ila`/`ilhu`+`iohl` immediates that are
/// instruction starts in the code.
fn continuation_targets(
    insns: &[Insn],
    valid: &HashSet<i64>,
    code_start: i64,
    code_end: i64,
) -> HashSet<i64> {
    let mut out = HashSet::new();
    let mut ilhu: HashMap<&str, i64> = HashMap::new();
    for ins in insns {
        let ops = ins.ops();
        let [reg, tok] = ops.as_slice() else { continue };
        let Some(imm) = parse_imm(tok) else { continue };
        let cand = match ins.mn {
            M::Il | M::Ila => imm,
            M::Ilhu => {
                ilhu.insert(reg, (imm & 0xFFFF) << 16);
                continue;
            }
            M::Iohl => match ilhu.remove(reg) {
                Some(hi) => hi | (imm & 0xFFFF),
                None => continue,
            },
            _ => continue,
        };
        if cand != 0
            && cand.trailing_zeros() >= 2
            && (code_start..code_end).contains(&cand)
            && valid.contains(&cand)
        {
            out.insert(cand);
        }
    }
    out
}

/// `collect_duff_targets`: entries into an unrolled ladder reached by `bi` through a
/// PC-getter (`brsl $rX, .+4`) plus `ai` offsets.
fn duff_targets(insns: &[Insn], code_start: i64, code_end: i64) -> HashSet<i64> {
    const WINDOW: usize = 12;
    const SPAN: i64 = 64;
    let mut out = HashSet::new();
    for (idx, ins) in insns.iter().enumerate() {
        if ins.mn != M::Bi {
            continue;
        }
        let ops = ins.ops();
        let [reg] = ops.as_slice() else { continue };
        if !reg.starts_with("$r") || *reg == "$r0" {
            continue;
        }
        let (mut link, mut imm) = (None, 0i64);
        for w in insns[idx.saturating_sub(WINDOW)..idx].iter().rev() {
            let wops = w.ops();
            if w.mn == M::Ai && wops.len() == 3 && wops[0] == *reg && wops[1] == *reg {
                match parse_int0(wops[2]) {
                    Some(v) => imm += v,
                    None => break,
                }
                continue;
            }
            if matches!(w.mn, M::Brsl | M::Brasl) && wops.first() == Some(reg) {
                let Some(tgt) = wops.last().and_then(|t| parse_int0(t)) else {
                    break;
                };
                if tgt == i64::from(w.addr) + 4 {
                    link = Some(i64::from(w.addr) + 4);
                }
                break;
            }
        }
        let Some(link) = link else { continue };
        if imm <= 0 {
            continue;
        }
        let base = link + imm;
        out.extend(
            (0..=SPAN)
                .step_by(4)
                .map(|o| base + o)
                .filter(|t| (code_start..code_end).contains(t)),
        );
    }
    out
}

/// `collect_function_pointer_tables`: runs of three or more in-code instruction starts in
/// any `PT_LOAD`'s bytes, at least two of them distinct.
fn function_pointer_tables(
    buf: &[u8],
    phs: &[Phdr],
    code_start: i64,
    code_end: i64,
    valid: &HashSet<i64>,
) -> HashSet<i64> {
    const MIN_RUN: usize = 3;
    const MAX_RUN: usize = 1024;
    let mut out = HashSet::new();
    let flush = |run: &mut Vec<i64>, out: &mut HashSet<i64>| {
        if run.len() >= MIN_RUN && run.iter().collect::<HashSet<_>>().len() >= 2 {
            out.extend(run.iter().copied());
        }
        run.clear();
    };
    for ph in phs.iter().filter(|p| p.kind == 1) {
        let seg = slice(buf, ph.off as usize, ph.off as usize + ph.filesz as usize);
        let mut run = Vec::new();
        let mut i = (ph.vaddr.wrapping_neg() & 3) as usize;
        while i + 4 <= seg.len() {
            let w = i64::from(u32::from_be_bytes([
                seg[i],
                seg[i + 1],
                seg[i + 2],
                seg[i + 3],
            ]));
            if w.trailing_zeros() >= 2 && (code_start..code_end).contains(&w) && valid.contains(&w)
            {
                run.push(w);
                if run.len() >= MAX_RUN {
                    flush(&mut run, &mut out);
                }
            } else {
                flush(&mut run, &mut out);
            }
            i += 4;
        }
        flush(&mut run, &mut out);
    }
    out
}

fn is_return(i: &Insn) -> bool {
    i.mn == M::Bi && i.ops() == ["$r0"]
}

/// An lv2 stop-and-signal the kernel resumes from at the next instruction.
pub const fn is_resuming_stop_code(code: u32) -> bool {
    matches!(code, 0x100 | 0x110 | 0x111)
}

fn find_end(start: i64, by_addr: &HashMap<i64, &Insn>, sorted: &[i64], code_end: i64) -> i64 {
    let next = sorted
        .iter()
        .copied()
        .find(|&s| s > start)
        .unwrap_or(code_end);
    let mut pc = start;
    while pc < next && pc < code_end {
        let Some(i) = by_addr.get(&pc) else { break };
        if is_return(i) {
            return pc + 4;
        }
        let resuming = i.mn == M::Stop && is_resuming_stop_code(i.raw & 0x3FFF);
        if matches!(i.mn, M::Stop | M::Stopd | M::Br | M::Bra | M::Iret) && !resuming {
            return pc + 4;
        }
        pc += 4;
    }
    next.min(code_end)
}

/// Python's `f"{n:,}"`.
pub fn thousands(n: i64) -> String {
    let s = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    if n < 0 { format!("-{out}") } else { out }
}

/// What [`detect`] found.
pub struct Detected {
    /// `(start, end)` per function, sorted and without overlaps.
    pub funcs: Vec<(i64, i64)>,
    /// File offset, base address and size of the text.
    pub text_off: u32,
    pub base: i64,
    pub size: usize,
    /// What the Python printed with `verbose`.
    pub log: String,
}

/// `detect_functions(buf, base_override, raw=raw)`. The log holds the Python's verbose
/// output.
#[allow(
    clippy::too_many_lines,
    reason = "the Python's seeding and end discovery"
)]
pub fn detect(buf: &[u8], base_override: Option<i64>, raw: bool) -> Result<Detected, String> {
    let mut log = String::new();
    let (elf, text_off, code, text_va) = if raw {
        let base = base_override.unwrap_or(0);
        let len = u32::try_from(buf.len()).map_err(|e| e.to_string())?;
        #[allow(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "LS"
        )]
        let va = base as u32;
        let phs = vec![Phdr {
            kind: 1,
            off: 0,
            vaddr: va,
            filesz: len,
            flags: 1,
        }];
        let elf = Elf {
            entry: va,
            phs,
            shs: Vec::new(),
        };
        (elf, 0, buf.to_vec(), base)
    } else {
        let elf = parse_elf(buf)?;
        let (text_off, _, _) = pick_text(&elf.phs)?;
        let (code, va) = text_image(buf, &elf.phs)?;
        (elf, text_off, code, i64::from(va))
    };
    let base = base_override.unwrap_or(text_va);
    #[allow(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        reason = "LS"
    )]
    let insns = disassemble(&code, base as u32);
    let by_addr: HashMap<i64, &Insn> = insns.iter().map(|i| (i64::from(i.addr), i)).collect();
    let valid: HashSet<i64> = by_addr.keys().copied().collect();
    let code_start = base;
    let code_end = base + code.len() as i64;
    let in_code = |t: i64| (code_start..code_end).contains(&t);

    let syms = if elf.shs.is_empty() {
        Vec::new()
    } else {
        read_symbols(buf, &elf.shs)?
    };
    let mut seeds = BTreeSet::new();
    let mut sized = Vec::new();
    if in_code(i64::from(elf.entry)) {
        seeds.insert(i64::from(elf.entry));
    }
    for &(addr, size) in &syms {
        let a = i64::from(addr);
        if in_code(a) {
            seeds.insert(a);
            if size > 0 {
                sized.push((a, a + i64::from(size)));
            }
        }
    }
    let branches = branch_targets(&insns);
    seeds.extend(branches.iter().copied().filter(|&t| in_code(t)));
    let fptr = function_pointer_tables(buf, &elf.phs, code_start, code_end, &valid);
    let more = [
        link_register_targets(&insns),
        computed_branch_targets(&insns),
        jump_table_targets(&insns, &valid, &code, code_start, code_end),
        continuation_targets(&insns, &valid, code_start, code_end),
        duff_targets(&insns, code_start, code_end),
    ];
    for t in more.iter().flatten().chain(&fptr) {
        if in_code(*t) && t.trailing_zeros() >= 2 && valid.contains(t) {
            seeds.insert(*t);
        }
    }
    if !fptr.is_empty() {
        let list: BTreeSet<i64> = fptr.iter().copied().collect();
        let list: Vec<String> = list.iter().map(|a| format!("0x{a:X}")).collect();
        let _ = writeln!(
            log,
            "  {} data function-pointer-table target(s): {}",
            fptr.len(),
            list.join(", ")
        );
    }
    if seeds.is_empty() {
        seeds.insert(code_start);
    }
    let sorted: Vec<i64> = seeds.into_iter().collect();
    let sized_by_start: HashMap<i64, i64> = sized.into_iter().collect();

    let mut funcs: Vec<(i64, i64)> = sorted
        .iter()
        .map(|&s| {
            let e = sized_by_start
                .get(&s)
                .copied()
                .unwrap_or_else(|| find_end(s, &by_addr, &sorted, code_end));
            (s, e)
        })
        .filter(|(s, e)| e > s)
        .collect();
    funcs.sort_unstable();
    let mut cleaned: Vec<(i64, i64)> = Vec::new();
    for (s, e) in funcs {
        match cleaned.last_mut() {
            Some(last) if s < last.1 => last.1 = last.1.max(e),
            _ => cleaned.push((s, e)),
        }
    }

    let n = code.len() as i64;
    let _ = writeln!(
        log,
        "Text segment: va=0x{code_start:X} .. 0x{code_end:X} ({} bytes, {} instructions)",
        thousands(n),
        thousands(n / 4)
    );
    let nbrsl = brsl_targets(&insns).len();
    #[allow(clippy::cast_possible_wrap, reason = "counts")]
    let other = branches.len() as i64 - nbrsl as i64;
    let _ = writeln!(
        log,
        "Seeds: entry={}, {} STT_FUNC symbols, {nbrsl} brsl/brasl + {other} other branch targets, {} unique starts",
        if elf.entry == 0 { "none" } else { "set" },
        syms.len(),
        sorted.len()
    );
    let _ = writeln!(log, "Detected {} function(s)", cleaned.len());
    if !cleaned.is_empty() {
        let cov: i64 = cleaned.iter().map(|(s, e)| e - s).sum();
        #[allow(clippy::cast_precision_loss, reason = "a percentage")]
        let pct = 100.0 * cov as f64 / n as f64;
        let _ = writeln!(
            log,
            "Function coverage: {} / {} bytes ({pct:.1}%) -- the rest is data/padding embedded in .text",
            thousands(cov),
            thousands(n)
        );
    }
    Ok(Detected {
        funcs: cleaned,
        text_off,
        base,
        size: code.len(),
        log,
    })
}

/// `ps3-tools find-spu-functions INPUT [--out JSON] [--code-out BIN] [--raw] [--base A]`,
/// as `find_spu_functions.py`.
pub fn main(argv: &[String]) -> u8 {
    let run = || -> Result<String, String> {
        let (mut input, mut out, mut code_out, mut raw, mut base) = (None, None, None, false, None);
        let mut it = argv.iter();
        while let Some(arg) = it.next() {
            let (key, inline) = match arg.split_once('=') {
                Some((k, v)) if k.starts_with("--") => (k, Some(v.to_string())),
                _ => (arg.as_str(), None),
            };
            let mut val = || {
                inline
                    .clone()
                    .or_else(|| it.next().cloned())
                    .ok_or_else(|| format!("argument {key}: expected one argument"))
            };
            match key {
                "--out" => out = Some(val()?),
                "--code-out" => code_out = Some(val()?),
                "--raw" => raw = true,
                "--base" => {
                    let v = val()?;
                    base = Some(parse_int0(v.trim()).ok_or_else(|| {
                        format!("argument --base: invalid <lambda> value: '{v}'")
                    })?);
                }
                s if !s.starts_with('-') && input.is_none() => input = Some(s.to_string()),
                s => return Err(format!("unrecognized arguments: {s}")),
            }
        }
        let input = input.ok_or("the following arguments are required: input")?;
        let buf = std::fs::read(&input).map_err(|e| format!("{input}: {e}"))?;
        let found = detect(&buf, base, raw)?;
        let mut text = found.log.clone();
        let list = super::pyjson::Json::List(
            found
                .funcs
                .iter()
                .map(|&(s, e)| {
                    super::pyjson::Obj::new()
                        .with("start", super::pyjson::Json::Int(s.into()))
                        .with("end", super::pyjson::Json::Int(e.into()))
                        .into()
                })
                .collect(),
        );
        let json = super::pyjson::dumps_indent(&list, Some(2));
        if let Some(path) = &out {
            std::fs::write(path, &json).map_err(|e| format!("{path}: {e}"))?;
            let _ = writeln!(text, "Wrote {path} ({} function(s))", found.funcs.len());
        } else {
            let _ = writeln!(text, "{json}");
        }
        if let Some(path) = &code_out {
            let lo = (found.text_off as usize).min(buf.len());
            let hi = lo.saturating_add(found.size).min(buf.len());
            std::fs::write(path, &buf[lo..hi]).map_err(|e| format!("{path}: {e}"))?;
            let _ = writeln!(
                text,
                "Wrote {path} ({} bytes, base 0x{:X})",
                found.size, found.base
            );
        }
        Ok(text)
    };
    match run() {
        Ok(s) => {
            print!("{s}");
            0
        }
        Err(e) => {
            eprintln!("find_spu_functions: error: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_number_forms() {
        assert_eq!(thousands(1_234_567), "1,234,567");
        assert_eq!(thousands(999), "999");
        assert_eq!(parse_imm("0x2CF0"), Some(0x2CF0));
        assert_eq!(parse_imm("-0x10"), Some(-16));
        assert_eq!(parse_imm("-4"), Some(-4));
        assert_eq!(parse_imm("$r4"), None);
        assert_eq!(parse_int0("36"), Some(36));
        assert_eq!(parse_int0("0x24"), Some(36));
        assert_eq!(parse_int0("012"), None);
    }
}
