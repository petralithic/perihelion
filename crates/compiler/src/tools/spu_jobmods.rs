//! WWS job modules embedded in a game's program: finds them, lifts each with
//! [`super::spu_lifter`] and writes the C that registers them with the SPU runtime.
//!
//! Insomniac's job manager (WWS) streams one small SPU program at a time into a code buffer in
//! local store, LS 0x4000 for nearly every module, and branches to its entry. The modules are
//! not ELFs, so `extract-spu-images` does not see them. Each starts with a 0x30-byte header, big-endian:
//!
//! | Offset | Word |
//! | --- | --- |
//! | 0x00 | four `ila` instructions, different in every module |
//! | 0x10 | entry, from the module's start |
//! | 0x14 | size in local store, bss included |
//! | 0x20 | `0xC0DEC0DE` |
//! | 0x28 | the address it is linked for |
//!
//! Ported from ps3recomp's `tools/lift_jobmods.py` (its `--engine-elf` mode) and the module
//! layout in `tools/extract_jobmods.py`, both MIT, see CREDITS.md. What differs is listed in
//! docs/ARCHITECTURE.md, "WWS job modules".

use super::ppu_loader::Elf;
use super::pyjson::{Json, Obj, dumps_indent};
use super::spu_image::wrap;
use super::spu_lifter::cli::{Args as LiftArgs, run as lift};
use super::spu_workloads::debase_includes;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};

const MAGIC: [u8; 4] = [0xC0, 0xDE, 0xC0, 0xDE];
const MAGIC_AT: usize = 0x20;
/// The header, and so the offset of a module's first instruction.
const HEADER: u32 = 0x30;
/// The job code buffer: where a module is linked unless its header says otherwise.
const CODE_BUFFER: u32 = 0x4000;
const LS_SIZE: u32 = 0x4_0000;
/// The size in the header counts this much bss after the initialised image.
const BSS_TAIL: u32 = 32;
/// The first image id of the job modules, above a game's own images.
const FIRST_IMAGE: usize = 200;

fn word(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at + 4)
        .map(|w| u32::from_be_bytes([w[0], w[1], w[2], w[3]]))
}

const fn is_ila(w: u32) -> bool {
    w >> 25 == 0x21
}

/// The immediate of an RI16 or RI18 instruction word.
const fn i16_field(w: u32) -> u32 {
    (w >> 7) & 0xFFFF
}
const fn i18_field(w: u32) -> u32 {
    (w >> 7) & 0x3_FFFF
}

/// One module as it lies in the program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Module {
    /// Where it is in the file.
    pub offset: u64,
    /// Where the program has it in memory, which is where its DMA reads from.
    pub ea: u32,
    /// The local-store address it is linked for.
    pub base: u32,
    /// Its entry, from its start.
    pub entry: u32,
    /// The size its header names, bss included.
    pub ls_size: u32,
    /// Header, code and initialised data.
    pub image: Vec<u8>,
}

impl Module {
    #[must_use]
    pub fn sha1(&self) -> String {
        sha1_smol::Sha1::from(&self.image).digest().to_string()
    }

    /// `jobmod_<sha1>_e<entry>`: the name of its lift, the same for the same content anywhere.
    #[must_use]
    pub fn name(&self) -> String {
        format!("jobmod_{}_e{:04X}", &self.sha1()[..12], self.entry)
    }

    /// The code of its image is within these local-store addresses.
    fn span(&self) -> Range<u32> {
        let len = u32::try_from(self.image.len()).unwrap_or(LS_SIZE);
        self.base + HEADER..self.base + len
    }

    fn at(&self, lsa: u32) -> u32 {
        lsa.checked_sub(self.base)
            .and_then(|o| word(&self.image, o as usize))
            .unwrap_or(0)
    }

    /// Every instruction-sized word after the header, with its address, up to `spare` bytes
    /// before the image's end.
    fn words(&self, spare: u32) -> impl Iterator<Item = (u32, u32)> + '_ {
        let Range { start, end } = self.span();
        (start..end.saturating_sub(spare))
            .step_by(4)
            .map(|a| (a, self.at(a)))
    }
}

/// The address a module's header links it for, `None` for a word that can't be one.
fn link_base(named: u32, ls_size: u32) -> Option<u32> {
    (named != 0 && named % 0x10 == 0 && named < LS_SIZE && ls_size <= LS_SIZE - named)
        .then_some(named)
}

/// The header at `blob[at..]`: link base, entry and size, or `None` when it is not a module's.
fn header(blob: &[u8], at: usize) -> Option<(u32, u32, u32)> {
    let w = |i: usize| word(blob, at + 4 * i);
    let (entry, ls_size) = (w(4)?, w(5)?);
    let base = link_base(w(10)?, ls_size).or_else(|| {
        // No usable base: only the four `ila`s can still tell a header from stray data.
        let ilas = (0..4).all(|i| w(i).is_some_and(is_ila));
        link_base(CODE_BUFFER, ls_size).filter(|_| ilas)
    })?;
    let fits = entry % 4 == 0 && entry >= HEADER && entry < ls_size.saturating_sub(BSS_TAIL);
    fits.then_some((base, entry, ls_size))
}

/// Every module in the loaded segments of `elf`, in address order.
///
/// A header's size counts bss the file does not hold, so a module can seem to run into its
/// neighbour: it ends at the next header, or at its segment's end.
#[must_use]
pub fn find(elf: &Elf) -> Vec<Module> {
    let mut out = Vec::new();
    for ph in elf.program_headers.iter().filter(|p| p.p_type == 1) {
        let blob = elf.segment(ph);
        let heads: Vec<_> = blob
            .windows(MAGIC.len())
            .enumerate()
            .filter(|(_, w)| *w == MAGIC)
            .filter_map(|(i, _)| i.checked_sub(MAGIC_AT))
            .filter(|at| at % 16 == 0)
            .filter_map(|at| header(blob, at).map(|h| (at, h)))
            .collect();
        for (i, &(at, (base, entry, ls_size))) in heads.iter().enumerate() {
            let limit = heads.get(i + 1).map_or(blob.len(), |n| n.0);
            let end = limit.min(at + (ls_size - BSS_TAIL) as usize);
            let Ok(ea) = u32::try_from(ph.p_vaddr + at as u64) else {
                continue;
            };
            if at + entry as usize >= end {
                continue;
            }
            out.push(Module {
                offset: ph.p_offset + at as u64,
                ea,
                base,
                entry,
                ls_size,
                image: blob[at..end].to_vec(),
            });
        }
    }
    out.sort_by_key(|m| m.ea);
    out
}

/// Returns built by hand, as `(the ila's address, target)`:
///
/// ```text
/// ila $r0, off
/// a   $r0, $r0, $r126    ($r126: the module's load address)
/// br  body
/// ```
///
/// Each entry does this once. The body comes back through `bi $r0` to an address no branch
/// names, which the lift needs as an entry of its own.
fn manual_links(m: &Module) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for (a, w) in m.words(20) {
        if !is_ila(w) || w & 0x7F != 0 {
            continue;
        }
        // `a $r0, $r0, $rX`, within the next four instructions.
        let adds_base = (1..5).any(|k| {
            let w = m.at(a + 4 * k);
            w >> 21 == 0x0C0 && w & 0x3FFF == 0
        });
        let target = m.base + i18_field(w);
        if adds_base && target % 4 == 0 && m.span().contains(&target) {
            out.push((a, target));
        }
    }
    out
}

/// The cases of position-independent switch tables, as `(the bi's address, target)`.
///
/// A table follows its `bi`, its entries are relative to itself, and an `ila` names its offset:
/// no case's address appears in the code.
fn switch_cases(m: &Module) -> Vec<(u32, u32)> {
    let named: BTreeSet<u32> = m
        .words(4)
        .filter(|&(_, w)| is_ila(w))
        .map(|(_, w)| i18_field(w))
        .collect();
    let mut out = Vec::new();
    for (a, w) in m.words(16) {
        let table = a + 4;
        if w >> 21 != 0x1A8 || w & 0x7F != 0 || !named.contains(&(table - m.base)) {
            continue;
        }
        let cases: Vec<u32> = (table..m.span().end.saturating_sub(3))
            .step_by(4)
            .map(|at| table.wrapping_add(m.at(at)))
            .take_while(|t| t % 4 == 0 && m.span().contains(t))
            .collect();
        if cases.len() >= 2 {
            out.extend(cases.into_iter().map(|t| (a, t)));
        }
    }
    out
}

/// The instructions that direct branches and falling through reach from `entries`.
fn reachable(m: &Module, entries: &BTreeSet<u32>) -> BTreeSet<u32> {
    let span = m.span();
    let mut seen = BTreeSet::new();
    let mut work: Vec<u32> = entries.iter().copied().collect();
    while let Some(mut pc) = work.pop() {
        while span.contains(&pc) && pc % 4 == 0 && pc + 4 <= span.end && seen.insert(pc) {
            let w = m.at(pc);
            let (op9, op11) = (w >> 23, w >> 21);
            match op9 {
                // br, brsl, brz, brnz, brhz, brhnz
                0x064 | 0x066 | 0x040 | 0x042 | 0x044 | 0x046 => {
                    let words = i16_field(w) as u16 as i16;
                    work.push(pc.wrapping_add_signed(i32::from(words) * 4) & (LS_SIZE - 1));
                }
                // bra, brasl
                0x060 | 0x062 => work.push((i16_field(w) << 2) & (LS_SIZE - 1)),
                _ => {}
            }
            // br, bra, bi and iret never fall through.
            if matches!(op9, 0x064 | 0x060) || matches!(op11, 0x1A8 | 0x1AA) {
                break;
            }
            pc += 4;
        }
    }
    seen
}

/// What a module's lift starts from.
struct Code {
    /// One past the last instruction reached.
    end: u32,
    /// Entries only data or a computed branch names.
    seeds: Vec<u32>,
}

/// A module's code, from its entry, its first instruction (some are a bare `bi $r0` reached
/// only through a pointer) and `extra`. A hand-made return or a switch case counts once the
/// code naming it is itself reached, so data that happens to decode as one can't pull the end
/// into the data. `None` when nothing is reached.
fn code(m: &Module, extra: &[u32]) -> Option<Code> {
    let first = m.base + HEADER;
    let (links, cases) = (manual_links(m), switch_cases(m));
    let extra: Vec<u32> = extra
        .iter()
        .copied()
        .filter(|a| m.span().contains(a))
        .collect();
    let mut entries: BTreeSet<u32> = [m.base + m.entry, first].into();
    entries.extend(&extra);
    let end = loop {
        let seen = reachable(m, &entries);
        let before = entries.len();
        entries.extend(
            links
                .iter()
                .chain(&cases)
                .filter(|(site, _)| seen.contains(site))
                .map(|&(_, t)| t),
        );
        if entries.len() == before {
            break seen.last()? + 4;
        }
    };
    let sorted = |xs: &[(u32, u32)]| xs.iter().map(|x| x.1).collect::<BTreeSet<u32>>();
    let seeds = extra
        .into_iter()
        .chain([first])
        .chain(sorted(&links))
        .chain(sorted(&cases))
        .filter(|&a| a < end)
        .collect();
    Some(Code { end, seeds })
}

/// How the runtime tells which module is in the code buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Register {
    /// By the address a module is streamed from, its code compared once per load.
    #[default]
    Address,
    /// By its first 16 bytes, for a game that copies its modules before streaming them.
    Signature,
}

/// `lift-jobmods`' arguments.
#[derive(Clone, Debug, Default)]
pub struct Args {
    pub input: PathBuf,
    pub out: PathBuf,
    /// Only print the modules.
    pub list: bool,
    /// The registration source; `<out>/jobmods_register.c` when not given.
    pub register_file: Option<PathBuf>,
    pub register: Register,
    /// Starts the registration functions' names.
    pub symbol_prefix: String,
    /// More entries, offered to every module that spans them: an address seen at run time does
    /// not say which module was there.
    pub extra_funcs: Vec<u32>,
    /// The lifter's options; its input, output, names and entries are set per module.
    pub lift: LiftArgs,
}

/// A lifted module: one lift for every copy of the same content.
struct Lifted {
    module: Module,
    name: String,
    eas: Vec<u32>,
    code_end: u32,
    functions: usize,
    unsupported: u64,
}

impl Lifted {
    fn code(&self) -> &[u8] {
        &self.module.image[HEADER as usize..(self.code_end - self.module.base) as usize]
    }

    fn manifest(&self) -> Json {
        let int = |x: u32| Json::Int(x.into());
        let m = &self.module;
        let signature = m.image[..16].iter().fold(String::new(), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        });
        Obj::new()
            .with("name", self.name.clone().into())
            .with("prefix", format!("{}_", self.name).into())
            .with("base", int(m.base))
            .with("entry", int(m.base + m.entry))
            .with("entry_off", int(m.entry))
            .with("sig", signature.into())
            .with("size", Json::Int(m.image.len() as i128))
            .with("funcs", Json::Int(self.functions as i128))
            .with("unsupported", Json::Int(self.unsupported.into()))
            .with("ea", int(m.ea))
            .with(
                "eas",
                Json::List(self.eas.iter().map(|&e| int(e)).collect()),
            )
            .with("code_end", int(self.code_end))
            .into()
    }
}

fn io<T>(r: std::io::Result<T>, path: &Path) -> Result<T, String> {
    r.map_err(|e| format!("{}: {e}", path.display()))
}

/// Lifts one module into `<out>/<name>/`; `None` when none of its code is reached.
fn lift_module(args: &Args, module: &Module, eas: Vec<u32>) -> Result<Option<Lifted>, String> {
    let name = module.name();
    let Some(code) = code(module, &args.extra_funcs) else {
        return Ok(None);
    };
    let wrapped = args.out.join(format!("{name}.elf"));
    let elf = wrap(&module.image, module.base, module.base + module.entry, &[]);
    io(fs::write(&wrapped, elf), &wrapped)?;
    let output = args.out.join(&name);
    let extra: Vec<String> = code.seeds.iter().map(|a| format!("{a:#x}")).collect();
    let run = lift(&LiftArgs {
        auto_functions: Some(wrapped.clone()),
        base: module.base.into(),
        symbol_prefix: format!("{name}_"),
        output: output.clone(),
        code_end: code.end.into(),
        extra_funcs: extra.join(","),
        ..args.lift.clone()
    });
    io(fs::remove_file(&wrapped), &wrapped)?;
    let run = run.map_err(|e| format!("{name}: {e}"))?;
    for file in ["spu_recomp.h", "spu_recomp.c"] {
        debase_includes(&output.join(file));
    }
    Ok(Some(Lifted {
        module: module.clone(),
        name,
        eas,
        code_end: code.end,
        functions: run.functions.len(),
        unsupported: run.unsupported,
    }))
}

/// The registration source: every module's functions under an image id of its own, and what
/// makes the runtime switch to that image.
fn registration(mods: &[Lifted], by: Register, symbol: &str) -> String {
    let mut s = String::from(
        "/* GENERATED by ps3-tools lift-jobmods. WWS job modules: each streams into the job code\n \
         * buffer in local store, one at a time, and registers its lifted functions under an\n \
         * image id of its own. ",
    );
    s.push_str(match by {
        Register::Address => {
            "The runtime knows one by the address it is streamed from and\n \
             * compares its code once per load. Holds the game's code bytes, like the lifted C. */\n\
             #include <stdint.h>\n#include <stdio.h>\n#include \"spu_overlay_residency.h\"\n\n"
        }
        Register::Signature => {
            "The runtime knows one by its first 16 bytes. */\n\
             #include <stdint.h>\n\n\
             extern void spu_overlay_register_sig(const uint8_t sig[16], int image_id);\n"
        }
    });
    s.push_str("extern void spu_begin_image(int image_id);\n\n");
    let bytes = |b: &[u8]| {
        b.iter()
            .map(|x| format!("0x{x:02X}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    // Writing to a String can't fail.
    for m in mods {
        let _ = writeln!(s, "extern void {}_spu_recomp_register(void);", m.name);
    }
    s.push('\n');
    if by == Register::Address {
        for (image, m) in (FIRST_IMAGE..).zip(mods) {
            let code = m.code();
            let _ = writeln!(s, "static const uint8_t code_{image}[{}] = {{", code.len());
            for line in code.chunks(16) {
                let _ = writeln!(s, "    {},", bytes(line));
            }
            s.push_str("};\n");
        }
        s.push('\n');
    }
    let _ = writeln!(s, "void {symbol}_jobmods_register_all(void)\n{{");
    for (image, m) in (FIRST_IMAGE..).zip(mods) {
        let (name, base) = (&m.name, m.module.base);
        let entry = base + m.module.entry;
        let functions = format!("spu_begin_image({image}); {name}_spu_recomp_register();");
        match by {
            Register::Address => {
                let _ = writeln!(
                    s,
                    "    {{ static const spu_overlay_code_segment seg = {{0x{:X}u, sizeof code_{image}, code_{image}}};\n      \
                     {functions}   /* {name} entry 0x{entry:X} */",
                    base + HEADER,
                );
                for ea in &m.eas {
                    let _ = writeln!(
                        s,
                        "      if (!spu_overlay_register_verified_region(0x{ea:08X}u, 0x{base:X}u, 0x{:X}u, {image}, &seg, 1))\n          \
                         fprintf(stderr, \"[jobmods] image {image}: verified region 0x{ea:08X} not registered, interpreted\\n\");",
                        m.code_end - base,
                    );
                }
                s.push_str("    }\n");
            }
            Register::Signature => {
                let _ = writeln!(
                    s,
                    "    {{ static const uint8_t sig[16] = {{{}}};\n      {functions}\n      \
                     spu_overlay_register_sig(sig, {image}); }}   /* {name} entry 0x{entry:X} */",
                    bytes(&m.module.image[..16]),
                );
            }
        }
    }
    let _ = write!(
        s,
        "    spu_begin_image(0);\n}}\n\n\
         __attribute__((constructor)) static void {symbol}_jobmods_register_ctor(void)\n{{\n    \
         {symbol}_jobmods_register_all();\n}}\n"
    );
    s
}

/// The modules as a table, one line each.
fn table(mods: &[Module]) -> String {
    let mut s =
        String::from("file offset  address     size     size in LS  linked at  entry    sha1\n");
    for m in mods {
        let _ = writeln!(
            s,
            "0x{:08X}   0x{:08X}  0x{:05X}  0x{:05X}     0x{:05X}    0x{:05X}  {}",
            m.offset,
            m.ea,
            m.image.len(),
            m.ls_size,
            m.base,
            m.entry,
            m.sha1()
        );
    }
    s
}

/// Groups copies of the same content: each module once, with every address holding it.
fn distinct(found: &[Module]) -> Vec<(&Module, Vec<u32>)> {
    let mut out: Vec<(&Module, Vec<u32>)> = Vec::new();
    for m in found {
        match out
            .iter_mut()
            .find(|(o, _)| o.image == m.image && o.base == m.base)
        {
            Some((_, eas)) => eas.push(m.ea),
            None => out.push((m, vec![m.ea])),
        }
    }
    out
}

/// Runs `lift-jobmods`: prints the modules of the program and, unless only listing, lifts them.
/// Returns how many there are.
///
/// # Errors
/// A file that can't be read or written, a program that isn't a big-endian ELF, a module that
/// doesn't lift, or two modules one signature can't tell apart.
pub fn run(args: &Args) -> Result<usize, String> {
    let elf = Elf::parse(io(fs::read(&args.input), &args.input)?)?;
    if !elf.big_endian {
        return Err(format!("{}: not a big-endian ELF", args.input.display()));
    }
    let found = find(&elf);
    print!("{}", table(&found));
    println!("{} job module(s)", found.len());
    if args.list || found.is_empty() {
        return Ok(found.len());
    }
    let modules = distinct(&found);
    if args.register == Register::Signature {
        for (i, (a, _)) in modules.iter().enumerate() {
            if let Some((b, _)) = modules[..i]
                .iter()
                .find(|b| b.0.image[..16] == a.image[..16])
            {
                return Err(format!(
                    "{} and {} start with the same 16 bytes: register them by address",
                    b.name(),
                    a.name()
                ));
            }
        }
    }
    io(fs::create_dir_all(&args.out), &args.out)?;
    let mut lifted = Vec::new();
    for (module, eas) in modules {
        let Some(m) = lift_module(args, module, eas)? else {
            eprintln!(
                "lift-jobmods: {}: no reachable code, skipped",
                module.name()
            );
            continue;
        };
        println!(
            "  {}: {} function(s), code to 0x{:X}, {} unsupported instruction(s)",
            m.name, m.functions, m.code_end, m.unsupported
        );
        lifted.push(m);
    }
    let manifest = args.out.join("jobmods_manifest.json");
    let json = Json::List(lifted.iter().map(Lifted::manifest).collect());
    io(
        fs::write(&manifest, dumps_indent(&json, Some(2))),
        &manifest,
    )?;
    let register = args
        .register_file
        .clone()
        .unwrap_or_else(|| args.out.join("jobmods_register.c"));
    if let Some(dir) = register.parent() {
        io(fs::create_dir_all(dir), dir)?;
    }
    let source = registration(&lifted, args.register, &args.symbol_prefix);
    io(fs::write(&register, source), &register)?;
    println!(
        "{} module(s) lifted, registered in {}",
        lifted.len(),
        register.display()
    );
    Ok(found.len())
}

#[cfg(test)]
mod tests;
