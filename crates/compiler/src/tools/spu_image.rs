//! Embedded SPU ELF images: validation and discovery (ps3recomp's `tools/spu_elf.py`),
//! extraction from a PPU executable (`tools/extract_spu_images.py`) and wrapping raw SPU code
//! in a minimal SPU ELF (`tools/wrap_spu_elf.py`), byte for byte as the Python did.
//!
//! An image's size is the extent the runtime fingerprints (`spu_workload.c`): every segment,
//! the section headers and every section with file content.

use std::fs;
use std::path::Path;

const LS_SIZE: u64 = 256 * 1024;

fn u16_at(b: &[u8], o: usize) -> u64 {
    u64::from(u16::from_be_bytes([b[o], b[o + 1]]))
}

fn u32_at(b: &[u8], o: usize) -> u64 {
    u64::from(u32::from_be_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]))
}

/// A `PT_LOAD` of a validated image (`spu_elf.py`'s `loads`/`executable` entries).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Load {
    pub off: u64,
    pub addr: u64,
    pub filesz: u64,
    pub memsz: u64,
    pub flags: u64,
}

/// A section of a validated image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Section {
    pub kind: u64,
    pub flags: u64,
    pub addr: u64,
    pub off: u64,
    pub size: u64,
}

/// What `validate_spu_elf` returned for a valid image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpuElf {
    /// The runtime-compatible extent.
    pub size: u64,
    pub entry: u64,
    pub loads: Vec<Load>,
    /// The `PT_LOAD`s with `PF_X` and file content.
    pub executable: Vec<Load>,
    pub sections: Vec<Section>,
}

/// The runtime-compatible extent of the SPU ELF at `buf[offset..]`, or why it isn't one.
pub fn validate(buf: &[u8], offset: usize) -> Result<u64, &'static str> {
    inspect(buf, offset).map(|i| i.size)
}

/// `validate_spu_elf`: the SPU ELF at `buf[offset..]` with its layout, or why it isn't one.
#[allow(clippy::too_many_lines, reason = "spu_elf.py's checks in order")]
pub fn inspect(buf: &[u8], offset: usize) -> Result<SpuElf, &'static str> {
    let available = (buf.len() - offset.min(buf.len())) as u64;
    let check = |ok: bool, msg: &'static str| if ok { Ok(()) } else { Err(msg) };
    let extent = |start: u64, size: u64, msg: &'static str| {
        check(start <= available && size <= available - start, msg).map(|()| start + size)
    };
    extent(0, 52, "ELF header exceeds available file bytes")?;
    let b = &buf[offset..];
    let (kind, machine, version, entry) =
        (u16_at(b, 16), u16_at(b, 18), u32_at(b, 20), u32_at(b, 24));
    let (phoff, shoff) = (u32_at(b, 28), u32_at(b, 32));
    let (ehsize, phes, phnum, shes, shnum, shstr) = (
        u16_at(b, 40),
        u16_at(b, 42),
        u16_at(b, 44),
        u16_at(b, 46),
        u16_at(b, 48),
        u16_at(b, 50),
    );
    check(
        &b[..7] == b"\x7fELF\x01\x02\x01" && machine == 23,
        "expected ELF32 big-endian EM_SPU version 1",
    )?;
    check(
        version == 1 && ehsize == 52,
        "invalid ELF header version/size",
    )?;
    check(
        kind == 2 || kind == 3,
        "expected executable or shared SPU ELF",
    )?;
    check(
        phnum > 0 && phes == 32 && phoff >= 52,
        "invalid program header table",
    )?;
    extent(
        phoff,
        phes * phnum,
        "program header table exceeds available file bytes",
    )?;
    check(
        shnum != 0xffff && phnum != 0xffff && shstr != 0xffff,
        "extended ELF numbering is unsupported",
    )?;
    if shnum != 0 {
        check(shes == 40 && shoff >= 52, "invalid section header table")?;
        extent(
            shoff,
            shes * shnum,
            "section header table exceeds available file bytes",
        )?;
        check(
            shstr == 0 || shstr < shnum,
            "invalid section-name table index",
        )?;
    } else {
        check(
            shoff == 0 && shstr == 0,
            "section table offset/index without sections",
        )?;
    }
    let mut end = shoff + shes * shnum;
    let mut loads = Vec::new();
    let mut exec: Vec<Load> = Vec::new();
    let mut sections = Vec::new();
    for i in 0..phnum {
        let o = (phoff + i * phes) as usize;
        let (typ, off, addr, filesz, memsz, flags, align) = (
            u32_at(b, o),
            u32_at(b, o + 4),
            u32_at(b, o + 8),
            u32_at(b, o + 16),
            u32_at(b, o + 20),
            u32_at(b, o + 24),
            u32_at(b, o + 28),
        );
        end = end.max(extent(off, filesz, "segment exceeds available file bytes")?);
        if typ == 1 {
            check(
                filesz <= memsz && addr <= LS_SIZE && memsz <= LS_SIZE - addr,
                "PT_LOAD exceeds local store or has filesz > memsz",
            )?;
            check(
                align <= 1 || align.is_power_of_two(),
                "invalid segment alignment",
            )?;
            let ph = Load {
                off,
                addr,
                filesz,
                memsz,
                flags,
            };
            loads.push(ph);
            if flags & 1 != 0 && filesz != 0 {
                check(
                    addr % 4 == 0 && filesz % 4 == 0,
                    "unaligned executable segment",
                )?;
                exec.push(ph);
            }
        }
    }
    check(!loads.is_empty(), "no PT_LOAD segments")?;
    check(
        entry < LS_SIZE && entry % 4 == 0,
        "invalid entry local-store address",
    )?;
    for i in 0..shnum {
        let o = (shoff + i * shes) as usize;
        let (typ, flags, addr, off, size, link) = (
            u32_at(b, o + 4),
            u32_at(b, o + 8),
            u32_at(b, o + 12),
            u32_at(b, o + 16),
            u32_at(b, o + 20),
            u32_at(b, o + 24),
        );
        let (align, entsize) = (u32_at(b, o + 32), u32_at(b, o + 36));
        if typ != 8 {
            end = end.max(extent(off, size, "section exceeds available file bytes")?);
        }
        check(
            align <= 1 || align.is_power_of_two(),
            "invalid section alignment",
        )?;
        if typ == 2 {
            check(
                entsize == 16 && size % 16 == 0 && link < shnum,
                "invalid symbol table layout",
            )?;
        }
        if flags & 4 != 0 && size != 0 {
            check(
                typ != 8 && addr % 4 == 0 && size % 4 == 0,
                "invalid executable section",
            )?;
            check(
                exec.iter().any(|p| {
                    p.addr <= addr
                        && addr + size <= p.addr + p.filesz
                        && off as i64 - p.off as i64 == addr as i64 - p.addr as i64
                }),
                "executable section is not mapped by executable PT_LOAD",
            )?;
        }
        sections.push(Section {
            kind: typ,
            flags,
            addr,
            off,
            size,
        });
    }
    check(
        end >= 52.max(phoff + phes * phnum),
        "runtime fingerprint extent omits ELF/program headers",
    )?;
    Ok(SpuElf {
        size: end,
        entry,
        loads,
        executable: exec,
        sections,
    })
}

/// `(offset, size)` of every valid embedded SPU ELF, nested ones included.
pub fn find(buf: &[u8]) -> Vec<(usize, u64)> {
    scan(buf)
        .into_iter()
        .filter_map(|(offset, r)| r.ok().map(|i| (offset, i.size)))
        .collect()
}

/// `scan_spu_candidates`: every `EM_SPU` ELF magic in `buf` (nested ones included) with
/// its layout or why it is not a valid image.
pub fn scan(buf: &[u8]) -> Vec<(usize, Result<SpuElf, &'static str>)> {
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(p) = memchr_elf(&buf[pos..]) {
        let offset = pos + p;
        pos = offset + 4;
        if offset + 20 > buf.len() || buf[offset + 18..offset + 20] != [0, 0x17] {
            continue;
        }
        out.push((offset, inspect(buf, offset)));
    }
    out
}

fn memchr_elf(b: &[u8]) -> Option<usize> {
    b.windows(4).position(|w| w == b"\x7fELF")
}

/// `extract_spu_images.py INPUT --output DIR`: `spu_NNNN_at_OFFSET.elf` per image. Returns
/// how many it wrote.
pub fn extract(input: &Path, output: &Path) -> Result<usize, String> {
    let buf = fs::read(input).map_err(|e| format!("{}: {e}", input.display()))?;
    fs::create_dir_all(output).map_err(|e| format!("{}: {e}", output.display()))?;
    let found = find(&buf);
    for (idx, &(off, size)) in found.iter().enumerate() {
        let p = output.join(format!("spu_{idx:04}_at_{off:08X}.elf"));
        fs::write(&p, &buf[off..off + size as usize])
            .map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(found.len())
}

/// A symbol for [`wrap`]: a global function at `addr` (virtual, base included).
pub struct Symbol {
    pub name: String,
    pub addr: u32,
    pub size: u32,
}

fn strtab(names: &[&str]) -> (Vec<u8>, Vec<(String, u32)>) {
    let mut buf = vec![0u8];
    let mut offs: Vec<(String, u32)> = vec![(String::new(), 0)];
    for s in names {
        if offs.iter().any(|(n, _)| n == s) {
            continue;
        }
        offs.push(((*s).to_string(), buf.len() as u32));
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
    }
    (buf, offs)
}

fn off_of(offs: &[(String, u32)], name: &str) -> u32 {
    offs.iter().find(|(n, _)| n == name).map_or(0, |o| o.1)
}

fn words(out: &mut Vec<u8>, ws: &[u32]) {
    for w in ws {
        out.extend_from_slice(&w.to_be_bytes());
    }
}

/// `wrap_spu_elf.py`'s `wrap`: `code` as a minimal SPU ELF with one executable `PT_LOAD` at
/// `base`, entry `entry` (`base` when 0), `.text`, `.shstrtab` and, with symbols, `.symtab`
/// and `.strtab`.
pub fn wrap(code: &[u8], base: u32, entry: u32, symbols: &[Symbol]) -> Vec<u8> {
    let entry = if entry == 0 && base != 0 { base } else { entry };
    let phoff = 52u32;
    let code_off = (phoff + 32 + 15) & !15;
    let mut cursor = code_off + code.len() as u32;
    let names: Vec<&str> = symbols.iter().map(|s| s.name.as_str()).collect();
    let (str_buf, str_offs) = strtab(&names);
    let mut sym_bytes = Vec::new();
    let (mut symtab_off, mut strtab_off) = (0, 0);
    if !symbols.is_empty() {
        symtab_off = cursor;
        sym_bytes.extend_from_slice(&[0u8; 16]);
        for s in symbols {
            words(
                &mut sym_bytes,
                &[off_of(&str_offs, &s.name), s.addr, s.size],
            );
            sym_bytes.extend_from_slice(&[0x12, 0, 0, 1]);
        }
        cursor += sym_bytes.len() as u32;
        strtab_off = cursor;
        cursor += str_buf.len() as u32;
    }
    let mut sections = vec![".text", ".shstrtab"];
    if !symbols.is_empty() {
        sections.extend([".symtab", ".strtab"]);
    }
    let (shstr_buf, shstr_offs) = strtab(&sections);
    let shstrtab_off = cursor;
    cursor += shstr_buf.len() as u32;
    let shdr_off = (cursor + 3) & !3;
    // The NULL header, with the alignment 1 the Python packed for it.
    let mut shdrs = Vec::new();
    words(&mut shdrs, &[0, 0, 0, 0, 0, 0, 0, 0, 1, 0]);
    words(
        &mut shdrs,
        &[
            off_of(&shstr_offs, ".text"),
            1,
            6,
            base,
            code_off,
            code.len() as u32,
            0,
            0,
            16,
            0,
        ],
    );
    words(
        &mut shdrs,
        &[
            off_of(&shstr_offs, ".shstrtab"),
            3,
            0,
            0,
            shstrtab_off,
            shstr_buf.len() as u32,
            0,
            0,
            1,
            0,
        ],
    );
    if !symbols.is_empty() {
        words(
            &mut shdrs,
            &[
                off_of(&shstr_offs, ".symtab"),
                2,
                0,
                0,
                symtab_off,
                sym_bytes.len() as u32,
                4,
                1,
                4,
                16,
            ],
        );
        words(
            &mut shdrs,
            &[
                off_of(&shstr_offs, ".strtab"),
                3,
                0,
                0,
                strtab_off,
                str_buf.len() as u32,
                0,
                0,
                1,
                0,
            ],
        );
    }
    let shnum: u16 = if symbols.is_empty() { 3 } else { 5 };
    let mut out = b"\x7fELF\x01\x02\x01".to_vec();
    out.extend_from_slice(&[0u8; 9]);
    out.extend_from_slice(&2u16.to_be_bytes());
    out.extend_from_slice(&23u16.to_be_bytes());
    words(&mut out, &[1, entry, phoff, shdr_off, 0]);
    for h in [52u16, 32, 1, 40, shnum, 2] {
        out.extend_from_slice(&h.to_be_bytes());
    }
    words(
        &mut out,
        &[
            1,
            code_off,
            base,
            base,
            code.len() as u32,
            code.len() as u32,
            5,
            16,
        ],
    );
    out.resize(code_off as usize, 0);
    out.extend_from_slice(code);
    out.extend_from_slice(&sym_bytes);
    if !symbols.is_empty() {
        out.extend_from_slice(&str_buf);
    }
    out.extend_from_slice(&shstr_buf);
    out.resize((shdr_off as usize).max(out.len()), 0);
    out.extend_from_slice(&shdrs);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapped_image_validates_to_its_length() {
        let code = [0x40u8, 0x20, 0x00, 0x00].repeat(8);
        let elf = wrap(&code, 0x3F580, 0x3F5A0, &[]);
        assert_eq!(validate(&elf, 0), Ok(elf.len() as u64));
        let mut embedded = vec![0u8; 12];
        embedded.extend_from_slice(&elf);
        assert_eq!(find(&embedded), vec![(12, elf.len() as u64)]);
        let with_syms = wrap(
            &code,
            0,
            0,
            &[Symbol {
                name: "main".into(),
                addr: 0,
                size: 32,
            }],
        );
        assert_eq!(validate(&with_syms, 0), Ok(with_syms.len() as u64));
    }
}
