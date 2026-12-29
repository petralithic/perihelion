//! The PPU loader, ported from ps3recomp's `tools/ppu_loader.py` (and the parts of
//! `tools/elf_parser.py` it reads): a decrypted PS3 PPU ELF to what a static recompilation
//! needs, written as the Python wrote it, byte for byte.
//!
//! - `<name>.functions.json`: `[{start, end, toc, opd}]` from the OPD (function descriptor)
//!   table, each function running to the next one in its code segment;
//! - `<name>.image.json`: the PT_LOAD segments `{vaddr, filesz, memsz, flags, file_offset}`;
//! - `<name>.loader.json`: entry (OPD and code), TOC, OPD extent and counts;
//! - `<name>.imports.json`: the firmware imports `[{library, nid, stub}]` from the
//!   `proc_prx_param` segment's libstub table.
//!
//! Input is a decrypted ELF (a SELF-wrapped one is refused).

use super::pyjson::{self, Json, Obj, hex};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;

const PT_LOAD: u32 = 1;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;
const PT_PROC_PRX_PARAM: u32 = 0x6000_0002;

pub struct ProgramHeader {
    pub p_type: u32,
    pub p_flags: u32,
    pub p_offset: u64,
    pub p_vaddr: u64,
    pub p_filesz: u64,
    pub p_memsz: u64,
}

pub struct SectionHeader {
    pub sh_flags: u64,
    pub sh_addr: u64,
    pub sh_size: u64,
    /// The name from the section-name string table (`name_str`), empty when unresolved.
    pub name: String,
}

/// A big- or little-endian ELF32/ELF64 file, as elf_parser.py's `ELFFile.load` reads it.
pub struct Elf {
    pub data: Vec<u8>,
    pub e_type: u16,
    pub e_entry: u64,
    pub program_headers: Vec<ProgramHeader>,
    pub section_headers: Vec<SectionHeader>,
    /// `EI_DATA == ELFDATA2MSB`.
    pub big_endian: bool,
}

/// Section names from the `e_shstrndx` string table (`_resolve_section_names`): each a
/// NUL-terminated string of at most 256 bytes, decoded as UTF-8 with replacement.
#[allow(
    clippy::too_many_arguments,
    reason = "the parsed header fields it reads"
)]
fn resolve_section_names(
    data: &[u8],
    sections: &mut [SectionHeader],
    shoff: u64,
    shentsize: u64,
    shstrndx: usize,
    is64: bool,
    big: bool,
) {
    if shstrndx == 0 || shstrndx >= sections.len() {
        return;
    }
    let field = |i: usize, o64: usize, o32: usize, n64: usize| {
        let off = usize::try_from(shoff + i as u64 * shentsize).unwrap_or(usize::MAX);
        let (o, n) = if is64 { (o64, n64) } else { (o32, 4) };
        be(data, off.saturating_add(o), n, big).unwrap_or(0)
    };
    let str_off = field(shstrndx, 24, 16, 8);
    let str_size = sections[shstrndx].sh_size;
    for (i, sh) in sections.iter_mut().enumerate() {
        let name = field(i, 0, 0, 4);
        if name < str_size {
            let at = usize::try_from(str_off + name).unwrap_or(usize::MAX);
            let tail = data.get(at..).unwrap_or_default();
            let tail = &tail[..tail.len().min(256)];
            let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
            sh.name = String::from_utf8_lossy(&tail[..end]).into_owned();
        }
    }
}

fn be(data: &[u8], off: usize, n: usize, big: bool) -> Option<u64> {
    let b = data.get(off..off + n)?;
    Some(if big {
        b.iter().fold(0, |a, x| (a << 8) | u64::from(*x))
    } else {
        b.iter().rev().fold(0, |a, x| (a << 8) | u64::from(*x))
    })
}

impl Elf {
    pub fn parse(data: Vec<u8>) -> Result<Self, String> {
        if data.get(..4) != Some(b"\x7fELF") {
            return Err(if data.get(..3) == Some(b"SCE") {
                "a SELF (encrypted or wrapped) file: decrypt it to an ELF first".into()
            } else {
                "Could not locate ELF header in file".into()
            });
        }
        let is64 = data.get(4) == Some(&2);
        let big = data.get(5) == Some(&2);
        let r = |off: usize, n: usize| be(&data, off, n, big).ok_or("truncated ELF header");
        let e_type = r(16, 2)? as u16;
        let (e_entry, phoff, shoff, phentsize, phnum, shentsize, shnum) = if is64 {
            (
                r(24, 8)?,
                r(32, 8)?,
                r(40, 8)?,
                r(54, 2)?,
                r(56, 2)?,
                r(58, 2)?,
                r(60, 2)?,
            )
        } else {
            (
                r(24, 4)?,
                r(28, 4)?,
                r(32, 4)?,
                r(42, 2)?,
                r(44, 2)?,
                r(46, 2)?,
                r(48, 2)?,
            )
        };
        let mut program_headers = Vec::new();
        for i in 0..phnum {
            let off = (phoff + i * phentsize) as usize;
            if off + phentsize as usize > data.len() {
                break;
            }
            let g = |o: usize, n: usize| be(&data, off + o, n, big).unwrap_or(0);
            program_headers.push(if is64 {
                ProgramHeader {
                    p_type: g(0, 4) as u32,
                    p_flags: g(4, 4) as u32,
                    p_offset: g(8, 8),
                    p_vaddr: g(16, 8),
                    p_filesz: g(32, 8),
                    p_memsz: g(40, 8),
                }
            } else {
                ProgramHeader {
                    p_type: g(0, 4) as u32,
                    p_offset: g(4, 4),
                    p_vaddr: g(8, 4),
                    p_filesz: g(16, 4),
                    p_memsz: g(20, 4),
                    p_flags: g(24, 4) as u32,
                }
            });
        }
        let mut section_headers = Vec::new();
        if shoff != 0 && shnum != 0 {
            for i in 0..shnum {
                let off = (shoff + i * shentsize) as usize;
                if off + shentsize as usize > data.len() {
                    break;
                }
                let g = |o: usize, n: usize| be(&data, off + o, n, big).unwrap_or(0);
                section_headers.push(if is64 {
                    SectionHeader {
                        sh_flags: g(8, 8),
                        sh_addr: g(16, 8),
                        sh_size: g(32, 8),
                        name: String::new(),
                    }
                } else {
                    SectionHeader {
                        sh_flags: g(8, 4),
                        sh_addr: g(12, 4),
                        sh_size: g(20, 4),
                        name: String::new(),
                    }
                });
            }
        }
        let shstrndx = r(if is64 { 62 } else { 50 }, 2)? as usize;
        resolve_section_names(
            &data,
            &mut section_headers,
            shoff,
            shentsize,
            shstrndx,
            is64,
            big,
        );
        Ok(Self {
            data,
            e_type,
            e_entry,
            program_headers,
            section_headers,
            big_endian: big,
        })
    }

    /// `raw[p_offset : p_offset + p_filesz]`, clamped to the file as a Python slice is.
    pub fn segment(&self, ph: &ProgramHeader) -> &[u8] {
        let len = self.data.len() as u64;
        let lo = ph.p_offset.min(len) as usize;
        let hi = ph.p_offset.saturating_add(ph.p_filesz).min(len) as usize;
        &self.data[lo..hi.max(lo)]
    }

    /// `size` bytes at guest address `vaddr`, from the first loaded segment that has them all.
    pub fn read_vaddr(&self, vaddr: u64, size: u64) -> Option<&[u8]> {
        self.program_headers
            .iter()
            .filter(|ph| {
                ph.p_type == PT_LOAD
                    && ph.p_filesz != 0
                    && ph.p_vaddr <= vaddr
                    && vaddr < ph.p_vaddr + ph.p_filesz
            })
            .find_map(|ph| {
                let data = self.segment(ph);
                let off = vaddr - ph.p_vaddr;
                (off + size <= data.len() as u64)
                    .then(|| &data[off as usize..(off + size) as usize])
            })
    }

    fn u32_at(&self, vaddr: u64) -> Option<u64> {
        self.read_vaddr(vaddr, 4).and_then(|b| be(b, 0, 4, true))
    }

    /// Up to 64 bytes of a NUL-terminated string, as Latin-1.
    fn cstr(&self, mut vaddr: u64) -> String {
        let mut out = String::new();
        for _ in 0..64 {
            match self.read_vaddr(vaddr, 1) {
                Some([c]) if *c != 0 => out.push(char::from(*c)),
                _ => break,
            }
            vaddr += 1;
        }
        out
    }

    /// `[(lo, hi)]` of the code: the executable loaded segments, each up to where the section
    /// table ends its instructions. The linker puts read-only data after the code in the same
    /// segment, and data taken for code becomes thousands of functions nothing calls.
    ///
    /// A segment stays whole when the table marks no code in it, or when a branch in the marked
    /// code leads past its end.
    pub fn code_ranges(&self) -> Vec<(u64, u64)> {
        self.executable_segments()
            .into_iter()
            .map(|(lo, hi)| (lo, self.marked_end(lo, hi).unwrap_or(hi)))
            .collect()
    }

    /// Where the section table ends the code of the segment `[lo, hi)`, if it can be trusted.
    fn marked_end(&self, lo: u64, hi: u64) -> Option<u64> {
        let marked: Vec<(u64, u64)> = self
            .section_headers
            .iter()
            .filter(|s| s.sh_flags & (SHF_ALLOC | SHF_EXECINSTR) == SHF_ALLOC | SHF_EXECINSTR)
            .map(|s| (s.sh_addr, s.sh_addr.saturating_add(s.sh_size)))
            .filter(|&(a, b)| lo <= a && a < b && b <= hi)
            .collect();
        let end = marked.iter().map(|m| m.1).max()?;
        let leaves = marked.iter().any(|&(a, b)| {
            self.read_vaddr(a, b - a).is_none_or(|code| {
                code.as_chunks::<4>()
                    .0
                    .iter()
                    .zip((a..).step_by(4))
                    .any(|(w, at)| {
                        let w = if self.big_endian {
                            u32::from_be_bytes(*w)
                        } else {
                            u32::from_le_bytes(*w)
                        };
                        branch_target(w, at).is_some_and(|t| end <= t && t < hi)
                    })
            })
        });
        (!leaves).then_some(end)
    }

    /// `[(lo, hi)]` of the executable loaded segments.
    fn executable_segments(&self) -> Vec<(u64, u64)> {
        self.program_headers
            .iter()
            .filter(|ph| ph.p_type == PT_LOAD && ph.p_flags & 1 != 0 && ph.p_filesz != 0)
            .map(|ph| (ph.p_vaddr, ph.p_vaddr + ph.p_filesz))
            .collect()
    }
}

/// Where the instruction `w` at `at` branches to, for a branch that holds its target.
fn branch_target(w: u32, at: u64) -> Option<u64> {
    let offset = match w >> 26 {
        18 => (w << 6).cast_signed() >> 6 & !3,
        16 => i32::from((w as u16).cast_signed()) & !3,
        _ => return None,
    };
    let base = if w & 2 == 0 { at } else { 0 };
    Some(base.wrapping_add_signed(offset.into()) & 0xFFFF_FFFF)
}

fn in_ranges(addr: u64, rs: &[(u64, u64)]) -> bool {
    rs.iter().any(|(lo, hi)| *lo <= addr && addr < *hi)
}

struct OpdEntry {
    opd: u64,
    func: u64,
    toc: u64,
}

/// The tightest section holding `entry`.
fn find_opd(elf: &Elf, entry: u64) -> Option<(u64, u64)> {
    let mut best: Option<(u64, u64)> = None;
    for s in &elf.section_headers {
        if s.sh_size != 0
            && s.sh_addr <= entry
            && entry < s.sh_addr + s.sh_size
            && best.is_none_or(|b| s.sh_size < b.1)
        {
            best = Some((s.sh_addr, s.sh_size));
        }
    }
    best
}

fn parse_opd(elf: &Elf, va: u64, size: u64, code: &[(u64, u64)]) -> (Vec<OpdEntry>, u64) {
    let Some(blob) = elf.read_vaddr(va, size) else {
        return (Vec::new(), 0);
    };
    let mut entries = Vec::new();
    // Insertion-ordered counts: the first of equally common TOCs wins, as max() does.
    let mut hist: Vec<(u64, u64)> = Vec::new();
    let mut off = 0;
    while off + 7 < blob.len() {
        let func = be(blob, off, 4, true).unwrap_or(0);
        let toc = be(blob, off + 4, 4, true).unwrap_or(0);
        off += 8;
        if (func == 0 && toc == 0) || !in_ranges(func, code) {
            continue;
        }
        entries.push(OpdEntry {
            opd: va + off as u64 - 8,
            func,
            toc,
        });
        match hist.iter_mut().find(|(t, _)| *t == toc) {
            Some(h) => h.1 += 1,
            None => hist.push((toc, 1)),
        }
    }
    let mut module_toc = 0;
    let mut best = 0;
    for (t, n) in hist {
        if n > best {
            best = n;
            module_toc = t;
        }
    }
    (entries, module_toc)
}

/// `[{library, nid, stub}]` from the `proc_prx_param` libstub table.
fn parse_imports(elf: &Elf) -> Vec<Json> {
    let Some(pp) = elf
        .program_headers
        .iter()
        .find(|ph| ph.p_type == PT_PROC_PRX_PARAM)
        .map(|ph| ph.p_vaddr)
    else {
        return Vec::new();
    };
    let Some(hdr) = elf.read_vaddr(pp, 0x20) else {
        return Vec::new();
    };
    if be(hdr, 4, 4, true) != Some(0x1B43_4CEC) {
        return Vec::new();
    }
    let start = be(hdr, 24, 4, true).unwrap_or(0);
    let end = be(hdr, 28, 4, true).unwrap_or(0);
    // [module name, function count, NID table, stub table]
    let mut libs: Vec<(String, u64, Option<u64>, Option<u64>)> = Vec::new();
    let mut va = start;
    while va < end {
        let s_size = elf.read_vaddr(va, 1).map_or(0, |b| u64::from(b[0]));
        if s_size == 0 {
            break;
        }
        let nfunc = elf
            .read_vaddr(va + 6, 2)
            .and_then(|b| be(b, 0, 2, true))
            .unwrap_or(0);
        let name = elf.cstr(elf.u32_at(va + 0x10).unwrap_or(0));
        libs.push((name, nfunc, elf.u32_at(va + 0x14), elf.u32_at(va + 0x18)));
        va += s_size;
    }
    // PSL1GHT's toolchain writes zero counts with full tables: each table runs to the next.
    let truthy = |x: Option<u64>| x.filter(|v| *v != 0);
    if libs
        .iter()
        .any(|l| l.1 == 0 && truthy(l.2).is_some() && truthy(l.3).is_some())
    {
        let mut nid_starts: Vec<u64> = libs.iter().filter_map(|l| truthy(l.2)).collect();
        let mut stub_starts: Vec<u64> = libs.iter().filter_map(|l| truthy(l.3)).collect();
        nid_starts.sort_unstable();
        stub_starts.sort_unstable();
        let span = |s: u64, starts: &[u64], fallback: Option<u64>| -> Option<u64> {
            let end = starts.iter().copied().filter(|x| *x > s).min().or(fallback);
            end.filter(|e| *e != 0 && *e > s).map(|e| (e - s) / 4)
        };
        for l in &mut libs {
            if let (0, Some(n), Some(st)) = (l.1, truthy(l.2), truthy(l.3)) {
                let c = [
                    span(n, &nid_starts, Some(start)),
                    span(st, &stub_starts, None),
                ]
                .into_iter()
                .flatten()
                .filter(|c| (1..=4096).contains(c))
                .min();
                if let Some(c) = c {
                    l.1 = c;
                }
            }
        }
    }
    let mut out = Vec::new();
    for (name, nfunc, nids, stubs) in libs {
        let (Some(nids), Some(stubs)) = (nids, stubs) else {
            continue;
        };
        for i in 0..nfunc {
            if let (Some(nid), Some(stub)) = (elf.u32_at(nids + i * 4), elf.u32_at(stubs + i * 4)) {
                out.push(
                    Obj::new()
                        .with("library", name.clone().into())
                        .with("nid", hex(nid.into()).into())
                        .with("stub", hex(stub.into()).into())
                        .into(),
                );
            }
        }
    }
    out
}

/// What [`run`] found, for its summary line.
pub struct Summary {
    pub functions: usize,
    /// The bytes of the executable segments left out of the code ([`Elf::code_ranges`]).
    pub data_after_code: u64,
    pub imports: usize,
    pub entry_code: u64,
    pub toc: u64,
}

/// ppu_loader.py `INPUT --output DIR`.
pub fn run(input: &Path, output: &Path) -> Result<Summary, String> {
    let data = fs::read(input).map_err(|e| format!("{}: {e}", input.display()))?;
    let elf = Elf::parse(data)?;
    let entry = elf.e_entry;
    let segments = elf.executable_segments();
    let mut code = elf.code_ranges();
    let (mut entry_code, mut entry_toc) = (entry, 0);
    if let Some(od) = elf.read_vaddr(entry, 8) {
        let f = be(od, 0, 4, true).unwrap_or(0);
        if in_ranges(f, &segments) {
            entry_code = f;
            entry_toc = be(od, 4, 4, true).unwrap_or(0);
        }
    }
    let opd = find_opd(&elf, entry);
    let (entries, module_toc) = opd.map_or((Vec::new(), 0), |(va, sz)| {
        parse_opd(&elf, va, sz, &segments)
    });
    // A descriptor past the marked code: the section table is wrong about where it ends.
    if entries.iter().any(|e| !in_ranges(e.func, &code)) {
        code.clone_from(&segments);
    }
    let bytes = |rs: &[(u64, u64)]| rs.iter().map(|(lo, hi)| hi - lo).sum::<u64>();
    let data_after_code = bytes(&segments) - bytes(&code);
    if entry_toc == 0 {
        entry_toc = module_toc;
    }
    let addrs: Vec<u64> = entries
        .iter()
        .map(|e| e.func)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    // Later descriptors of the same function win, as the dict comprehensions did.
    let mut toc_of = HashMap::new();
    let mut opd_of = HashMap::new();
    for e in &entries {
        toc_of.insert(e.func, e.toc);
        opd_of.insert(e.func, e.opd);
    }
    let mut funcs = Vec::new();
    for (i, &start) in addrs.iter().enumerate() {
        let mut end = code
            .iter()
            .find(|(lo, hi)| *lo <= start && start < *hi)
            .map(|r| r.1);
        if let (Some(next), Some(e)) = (addrs.get(i + 1), end)
            && *next <= e
        {
            end = Some(*next);
        }
        funcs.push(Json::from(
            Obj::new()
                .with("start", hex(start.into()).into())
                .with("end", hex(end.unwrap_or(start).into()).into())
                .with("toc", hex(toc_of[&start].into()).into())
                .with("opd", hex(opd_of[&start].into()).into()),
        ));
    }
    let image: Vec<Json> = elf
        .program_headers
        .iter()
        .filter(|ph| ph.p_type == PT_LOAD && ph.p_memsz != 0)
        .map(|ph| {
            Obj::new()
                .with("vaddr", hex(ph.p_vaddr.into()).into())
                .with("filesz", hex(ph.p_filesz.into()).into())
                .with("memsz", hex(ph.p_memsz.into()).into())
                .with("flags", Json::Int(ph.p_flags.into()))
                .with("file_offset", hex(ph.p_offset.into()).into())
                .into()
        })
        .collect();
    fs::create_dir_all(output).map_err(|e| format!("{}: {e}", output.display()))?;
    let name = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let opd_va = opd.map(|o| o.0).filter(|v| *v != 0);
    let opd_size = opd.map(|o| o.1).filter(|v| *v != 0);
    let opt_hex = |v: Option<u64>| v.map_or(Json::Null, |v| hex(v.into()).into());
    let loader = Obj::new()
        .with("entry_opd", hex(entry.into()).into())
        .with("entry_code", hex(entry_code.into()).into())
        .with("entry_toc", hex(entry_toc.into()).into())
        .with("module_toc", hex(module_toc.into()).into())
        .with("opd_base", opt_hex(opd_va))
        .with("opd_size", opt_hex(opd_size))
        .with("opd_count", Json::Int(entries.len() as i128))
        .with("function_count", Json::Int(addrs.len() as i128))
        .with("e_type", Json::Int(elf.e_type.into()))
        .with("load_segments", Json::Int(image.len() as i128));
    let imports = parse_imports(&elf);
    let summary = Summary {
        functions: funcs.len(),
        data_after_code,
        imports: imports.len(),
        entry_code,
        toc: entry_toc,
    };
    for (suffix, v) in [
        ("functions", Json::List(funcs)),
        ("image", Json::List(image)),
        ("loader", loader.into()),
        ("imports", Json::List(imports)),
    ] {
        let path = output.join(format!("{name}.{suffix}.json"));
        fs::write(&path, pyjson::dumps(&v)).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LO: u32 = 0x1_0000;
    const CODE_END: u32 = 0x1_0110;
    const SEG_END: u32 = 0x1_0200;
    const DATA: u32 = 0x2_0000;

    /// An ELF64 with one executable segment, its code (`words` at 0x10100) up to `CODE_END` and
    /// constants after it, and a data segment with a descriptor per `funcs`. The section table
    /// marks the code as code if `marked`.
    fn elf(words: [u32; 4], funcs: &[u32], marked: bool) -> Vec<u8> {
        let mut f = vec![0u8; 0x400];
        let put = |f: &mut Vec<u8>, at: usize, v: u64, n: usize| {
            f[at..at + n].copy_from_slice(&v.to_be_bytes()[8 - n..]);
        };
        f[..6].copy_from_slice(b"\x7fELF\x02\x02");
        for (at, v, n) in [
            (24, DATA.into(), 8),
            (32, 64, 8),
            (54, 56, 2),
            (56, 2, 2),
            (58, 64, 2),
        ] {
            put(&mut f, at, v, n);
        }
        let opd = funcs.len() as u64 * 8;
        for (i, (flags, off, va, size)) in [
            (5, 0, LO.into(), u64::from(SEG_END - LO)),
            (6, 0x200, DATA.into(), opd),
        ]
        .into_iter()
        .enumerate()
        {
            let at = 64 + i * 56;
            put(&mut f, at, 1, 4);
            put(&mut f, at + 4, flags, 4);
            put(&mut f, at + 8, off, 8);
            put(&mut f, at + 16, va, 8);
            put(&mut f, at + 32, size, 8);
            put(&mut f, at + 40, size, 8);
        }
        for (i, w) in words.into_iter().enumerate() {
            put(&mut f, 0x100 + i * 4, w.into(), 4);
        }
        // Constants that read as branches into themselves.
        for at in (0x110..0x200).step_by(4) {
            put(&mut f, at, 0x4800_0008, 4);
        }
        for (i, func) in funcs.iter().enumerate() {
            put(&mut f, 0x200 + i * 8, (*func).into(), 4);
            put(&mut f, 0x204 + i * 8, 0x2_8000, 4);
        }
        put(&mut f, 40, 0x280, 8);
        put(&mut f, 60, 4, 2);
        for (i, (flags, va, size)) in [
            (
                if marked { 6 } else { 2 },
                0x1_0100,
                u64::from(CODE_END - 0x1_0100),
            ),
            (2, CODE_END.into(), u64::from(SEG_END - CODE_END)),
            (3, DATA.into(), opd),
        ]
        .into_iter()
        .enumerate()
        {
            let at = 0x280 + (i + 1) * 64;
            put(&mut f, at + 4, 1, 4);
            put(&mut f, at + 8, flags, 8);
            put(&mut f, at + 16, va, 8);
            put(&mut f, at + 32, size, 8);
        }
        f
    }

    const NOP: u32 = 0x6000_0000;
    const BLR: u32 = 0x4E80_0020;

    /// The end of the last function the loader lists, and the bytes it left out.
    fn last_end(name: &str, file: &[u8]) -> (String, u64) {
        let dir = std::env::temp_dir().join(format!("ppu-loader-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let input = dir.join("G.ELF");
        fs::write(&input, file).unwrap();
        let s = run(&input, &dir).unwrap();
        let v: serde_json::Value =
            serde_json::from_slice(&fs::read(dir.join("G.functions.json")).unwrap()).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        let end = v.as_array().unwrap().last().unwrap()["end"].clone();
        (end.as_str().unwrap().into(), s.data_after_code)
    }

    #[test]
    fn the_functions_end_where_the_section_table_ends_the_code() {
        let file = elf([NOP, BLR, NOP, BLR], &[0x1_0100, 0x1_0108], true);
        let (end, left_out) = last_end("sections", &file);
        assert_eq!(end.to_uppercase(), "0X10110");
        assert_eq!(left_out, u64::from(SEG_END - CODE_END));
    }

    #[test]
    fn a_table_the_code_contradicts_is_not_believed() {
        let whole = |name: &str, file: &[u8]| {
            let (end, left_out) = last_end(name, file);
            assert_eq!((&*end.to_uppercase(), left_out), ("0X10200", 0), "{name}");
        };
        let calm = [NOP, BLR, NOP, BLR];
        whole("unmarked", &elf(calm, &[0x1_0100], false));
        whole("descriptor", &elf(calm, &[0x1_0100, 0x1_0120], true));
        // b, bl, bc and ba past the code's end.
        for (k, w) in [0x4800_0020, 0x4800_0021, 0x4082_0020, 0x4801_0122]
            .into_iter()
            .enumerate()
        {
            whole(
                &format!("branch-{k}"),
                &elf([w, BLR, NOP, BLR], &[0x1_0100], true),
            );
        }
        // One back into the code, and one out of the segment, change nothing.
        for w in [0x4800_0008, 0x4BFF_FFFC, 0x4900_0000] {
            let e = last_end("near", &elf([NOP, w, NOP, BLR], &[0x1_0100], true));
            assert_eq!(e.1, u64::from(SEG_END - CODE_END));
        }
    }
}
