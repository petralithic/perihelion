//! A decrypted PRX module relocated for static lifting (firmware LLE), ported from ps3recomp's
//! `tools/lift_prx.py`, its files written byte for byte as the Python wrote them.
//!
//! [`Prx::build_image`] places the LOAD segments at a guest base and applies the
//! SCE_PPURELA relocations (24-byte entries `{offset u64, pad u16, index_value u8, index_addr
//! u8, type u32, ptr u64}`: target = `seg[index_addr] + offset`, value = `(index_value == 0xFF
//! ? 0 : seg[index_value]) + ptr`; types 1 ADDR32, 4 ADDR16_LO, 5 ADDR16_HI, 6 ADDR16_HA, 44
//! REL64), as RPCS3's loader documents the format. [`run`] writes `<name>_image.bin`,
//! `<name>_functions.json` (function seeds: exported functions and every internal OPD),
//! `<name>_exports.json` and `<name>_imports.json`.

use super::pyjson::{self, Json, Obj};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

pub fn be16(b: &[u8], o: usize) -> u64 {
    u64::from(u16::from_be_bytes([b[o], b[o + 1]]))
}

pub fn be32(b: &[u8], o: usize) -> u64 {
    u64::from(u32::from_be_bytes(b[o..o + 4].try_into().unwrap_or([0; 4])))
}

pub fn be64(b: &[u8], o: usize) -> u64 {
    u64::from_be_bytes(b[o..o + 8].try_into().unwrap_or([0; 8]))
}

/// The NUL-terminated string at `o`, as ASCII with U+FFFD for other bytes.
pub fn cstr(b: &[u8], o: usize) -> String {
    let end = b[o..]
        .iter()
        .position(|c| *c == 0)
        .map_or(b.len(), |p| o + p);
    b[o..end]
        .iter()
        .map(|c| {
            if c.is_ascii() {
                char::from(*c)
            } else {
                '\u{fffd}'
            }
        })
        .collect()
}

pub struct Prx {
    pub data: Vec<u8>,
    /// (p_offset, p_vaddr, p_filesz, p_memsz)
    pub loads: Vec<(u64, u64, u64, u64)>,
    pub rela: Option<(u64, u64)>,
    /// File offset of the module info: the first LOAD segment's p_paddr.
    pub modinfo_off: usize,
}

/// A library's functions: `(NID "0x%08X", address "0x%08X")` in table order.
pub type Table = Vec<(String, String)>;

/// Libraries in table order, each with its functions.
pub type Libraries = Vec<(String, Table)>;

/// The relocated image and how many relocations of each type it took.
pub type Image = (Vec<u8>, Vec<(u32, usize)>);

/// A module's name, TOC, exports and imports.
pub type ModInfo = (String, u64, Libraries, Libraries);

impl Prx {
    pub fn parse(data: Vec<u8>) -> Result<Self, String> {
        if data.len() < 0x40 || &data[..4] != b"\x7fELF" || data[4] != 2 || data[5] != 2 {
            return Err("not an ELF64 big-endian file (decrypted .prx expected)".into());
        }
        if be16(&data, 0x12) != 0x15 {
            return Err("not a PPC64 module".into());
        }
        let phoff = be64(&data, 0x20) as usize;
        let phnum = be16(&data, 0x38) as usize;
        let mut loads = Vec::new();
        let mut rela = None;
        let mut modinfo = None;
        for i in 0..phnum {
            let o = phoff + i * 0x38;
            if o + 0x38 > data.len() {
                return Err("truncated program headers".into());
            }
            let p_type = be32(&data, o);
            let (off, vaddr, paddr) = (
                be64(&data, o + 8),
                be64(&data, o + 0x10),
                be64(&data, o + 0x18),
            );
            let (filesz, memsz) = (be64(&data, o + 0x20), be64(&data, o + 0x28));
            if p_type == 1 {
                loads.push((off, vaddr, filesz, memsz));
                modinfo.get_or_insert(paddr as usize);
            } else if p_type == 0x7000_00A4 {
                rela = Some((off, filesz));
            }
        }
        Ok(Self {
            data,
            loads,
            rela,
            modinfo_off: modinfo.ok_or("no LOAD segment")?,
        })
    }

    /// The relocated image and how many relocations of each type it took.
    pub fn build_image(&self, base: u64) -> Result<Image, String> {
        let top = self.loads.iter().map(|l| l.1 + l.3).max().unwrap_or(0) as usize;
        let mut img = vec![0u8; top];
        let mut seg_bases = Vec::new();
        for &(off, vaddr, filesz, _) in &self.loads {
            let (off, vaddr, filesz) = (off as usize, vaddr as usize, filesz as usize);
            img[vaddr..vaddr + filesz].copy_from_slice(&self.data[off..off + filesz]);
            seg_bases.push(base + vaddr as u64);
        }
        let (ro, rsz) = self.rela.ok_or("no relocation segment")?;
        let mut counts: Vec<(u32, usize)> = Vec::new();
        for i in 0..(rsz / 24) as usize {
            let o = ro as usize + i * 24;
            let d = &self.data;
            let offset = be64(d, o);
            let (index_value, index_addr) = (d[o + 10], d[o + 11] as usize);
            let rtype = be32(d, o + 12) as u32;
            let ptr = be64(d, o + 16);
            let target = (seg_bases[index_addr] - base + offset) as usize;
            let value = u128::from(if index_value == 0xFF {
                0
            } else {
                seg_bases[index_value as usize]
            }) + u128::from(ptr);
            match counts.iter_mut().find(|c| c.0 == rtype) {
                Some(c) => c.1 += 1,
                None => counts.push((rtype, 1)),
            }
            let mut put = |bytes: &[u8]| -> Result<(), String> {
                img.get_mut(target..target + bytes.len())
                    .ok_or_else(|| format!("relocation {i} writes outside the image"))?
                    .copy_from_slice(bytes);
                Ok(())
            };
            match rtype {
                1 => put(&(value as u32).to_be_bytes())?,
                4 => put(&(value as u16).to_be_bytes())?,
                5 => put(&((value >> 16) as u16).to_be_bytes())?,
                6 => put(&(((value + 0x8000) >> 16) as u16).to_be_bytes())?,
                44 => put(&(value as u64).to_be_bytes())?,
                _ => {
                    return Err(format!(
                        "unhandled relocation type {rtype} (entry {i}) — extend lift_prx.py"
                    ));
                }
            }
        }
        counts.sort_unstable();
        Ok((img, counts))
    }

    /// The module's name, TOC, exports and imports, from the relocated image.
    pub fn parse_modinfo(&self, img: &[u8], base: u64) -> ModInfo {
        let (d, mi) = (&self.data, self.modinfo_off);
        let name = cstr(&d[mi + 4..mi + 32], 0);
        let toc = be32(d, mi + 0x20);
        let rel = |va: u64| (va - base) as usize;
        let table = |o: usize, nfunc: usize, fmt: fn(u64) -> String| -> Table {
            let (nids, addrs) = (be32(img, o + 20), be32(img, o + 24));
            (0..nfunc)
                .map(|i| {
                    (
                        format!("0x{:08X}", be32(img, rel(nids) + i * 4)),
                        fmt(be32(img, rel(addrs) + i * 4)),
                    )
                })
                .collect()
        };
        let upper = |v: u64| format!("0x{v:08X}");
        // Setting a library twice replaces its table where it first appeared (a dict).
        let set = |list: &mut Vec<(String, Table)>, lib: String, t: Table| match list
            .iter_mut()
            .find(|(l, _)| *l == lib)
        {
            Some(slot) => slot.1 = t,
            None => list.push((lib, t)),
        };
        let walk =
            |start: u64, end: u64, missing: &str, default_size: usize, only_nonempty: bool| {
                let mut out = Vec::new();
                let mut o = start as usize;
                while (o as u64) < end {
                    let size = img[o] as usize;
                    let nfunc = be16(img, o + 6) as usize;
                    let lib_ptr = be32(img, o + 16);
                    let lib = if lib_ptr == 0 {
                        missing.to_string()
                    } else {
                        cstr(img, rel(lib_ptr))
                    };
                    if !only_nonempty || nfunc != 0 {
                        set(&mut out, lib, table(o, nfunc, upper));
                    }
                    o += if size == 0 { default_size } else { size };
                }
                out
            };
        let exports = walk(
            be32(d, mi + 0x24),
            be32(d, mi + 0x28),
            "!syslib",
            0x1C,
            true,
        );
        let imports = walk(be32(d, mi + 0x2C), be32(d, mi + 0x30), "?", 0x2C, false);
        (name, toc, exports, imports)
    }
}

fn tables(t: &[(String, Table)]) -> Json {
    let mut o = Obj::new();
    for (lib, entries) in t {
        let mut e = Obj::new();
        for (k, v) in entries {
            e.set(k.clone(), v.clone().into());
        }
        o.set(lib.clone(), e.into());
    }
    o.into()
}

/// lift_prx.py `INPUT --base BASE --output DIR`; returns the image and the relocated TOC.
pub fn run(input: &Path, base: u64, output: &Path) -> Result<(Vec<u8>, u64), String> {
    let data = fs::read(input).map_err(|e| format!("{}: {e}", input.display()))?;
    let prx = Prx::parse(data)?;
    let (img, counts) = prx.build_image(base)?;
    let (name, toc, exports, imports) = prx.parse_modinfo(&img, base);
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    fs::create_dir_all(output).map_err(|e| format!("{}: {e}", output.display()))?;

    // Seeds: each exported function's code (from its relocated OPD) and every internal OPD,
    // {code in text, module TOC}, region-bounded; the lifter's discovery fills interiors.
    let (_, text_va, text_sz, _) = prx.loads[0];
    let mut code_addrs = BTreeSet::new();
    let mut opd_map = Obj::new();
    for (_, entries) in &exports {
        for (_, opd) in entries {
            let ea = u64::from_str_radix(&opd[2..], 16).map_err(|e| e.to_string())?;
            let code = be32(&img, (ea - base) as usize);
            code_addrs.insert(code);
            opd_map.set(opd.clone(), format!("0x{code:08X}").into());
        }
    }
    let (text_lo, text_hi) = (base + text_va, base + text_va + text_sz);
    let toc_ea = toc + base;
    let mut n_opd_seeds = 0;
    let mut off = 0;
    while off + 7 < img.len() {
        if be32(&img, off + 4) == toc_ea {
            let code = be32(&img, off);
            if (text_lo..text_hi).contains(&code) && code & 3 == 0 && code_addrs.insert(code) {
                n_opd_seeds += 1;
            }
        }
        off += 4;
    }
    let seeds: Vec<u64> = code_addrs.into_iter().collect();
    let funcs: Vec<Json> = seeds
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let e = seeds.get(i + 1).copied().unwrap_or(text_hi);
            Obj::new()
                .with("start", format!("0x{s:08X}").into())
                .with("end", format!("0x{e:08X}").into())
                .into()
        })
        .collect();
    let write = |file: String, bytes: &[u8]| {
        let p = output.join(file);
        fs::write(&p, bytes).map_err(|e| format!("{}: {e}", p.display()))
    };
    write(format!("{stem}_image.bin"), &img)?;
    write(
        format!("{stem}_functions.json"),
        pyjson::dumps(&Json::List(funcs.clone())).as_bytes(),
    )?;
    let exp = Obj::new()
        .with("module", name.clone().into())
        .with("base", format!("0x{base:08X}").into())
        .with("toc", format!("0x{toc_ea:08X}").into())
        .with("exports", tables(&exports))
        .with("opd_to_code", opd_map.into());
    write(
        format!("{stem}_exports.json"),
        pyjson::dumps(&exp.into()).as_bytes(),
    )?;
    write(
        format!("{stem}_imports.json"),
        pyjson::dumps(&tables(&imports)).as_bytes(),
    )?;
    let n_exp: usize = exports.iter().map(|e| e.1.len()).sum();
    let n_imp: usize = imports.iter().map(|e| e.1.len()).sum();
    println!("module '{name}'  base 0x{base:08X}  TOC 0x{toc_ea:08X}");
    println!(
        "relocations applied: {}",
        counts
            .iter()
            .map(|(t, n)| format!("type{t} x{n}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "exports: {n_exp} funcs in {} libs; imports: {n_imp} funcs in {} libs; function seeds: {} ({n_opd_seeds} from internal OPD scan)",
        exports.len(),
        imports.len(),
        funcs.len()
    );
    Ok((img, toc_ea))
}
