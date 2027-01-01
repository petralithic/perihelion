//! ps3-tools: ps3recomp's lift-preparation tools in Rust, with the Python tools' arguments.
//!
//! ```text
//! ps3-tools ppu-loader ELF [--output DIR]
//! ps3-tools lift-prx PRX [--base ADDR] [--output DIR]
//! ps3-tools extract-spu-images ELF [--output DIR]
//! ps3-tools lift-jobmods ELF --list
//! ps3-tools lift-jobmods ELF --out DIR [--register FILE] [--by-signature] [--symbol-prefix P]
//!     [--extra-funcs A,B] [--merge-chunks | --regions] [--reg-cache] [--fx-blocks] [--st-fuse]
//! ps3-tools wrap-spu-elf RAW --out ELF [--base ADDR] [--entry ADDR]
//! ps3-tools spu-lifter ...            (spu_lifter.py's arguments)
//! ps3-tools spu-disasm ...            (spu_disasm.py's)
//! ps3-tools find-spu-functions ...    (find_spu_functions.py's)
//! ps3-tools build-spu-workloads ...   (build_spu_workloads.py's; --input is
//!                                      spu_program_pipeline.py)
//! ps3-tools ppu-disasm INPUT [--raw] [--base A] [--offset N] [--length N] [--va A] [--functions] [--json] [--little-endian]
//! ps3-tools find-functions INPUT [--raw] [--base A] [--little-endian] [--json] [--call-graph]
//!     [--min-size N] [--no-opd] [--seed-json FILE]... [--output FILE]
//! ps3-tools ghidra-names GHIDRA_DIR [-o names.json]
//! ps3-tools gen-hle-nids [--root PS3RECOMP_DIR] [--all] [--out FILE] [MODULE...]
//! ps3-tools ppu-lifter INPUT [--output DIR] [--functions FILE] [--hle-stubs FILE] [--names FILE]
//!     [--jobs N] [--raw --base A --toc A] [--symbol-prefix P] [--code-end A] [--insn-patches FILE]
//!     [--header-name H] [--source-name C] [--single-file] [--chunk-lines N] [--chunks N]
//!     [--weak] [--little-endian] [--compat]
//! ```
//! Addresses take `0x` hex or decimal. extract-spu-images and lift-jobmods exit 1 when they find
//! nothing, as the Python did.

use perihelion_compiler::ppu::{disasm, find_functions, ghidra_names, lift, locals};
use perihelion_compiler::tools::{
    hle_nids, ppu_loader, prx, spu_disasm, spu_functions, spu_image, spu_jobmods, spu_lifter,
    spu_workloads,
};
use std::path::PathBuf;
use std::process::ExitCode;

fn number(s: &str) -> Result<u64, String> {
    let t = s.trim();
    t.strip_prefix("0x")
        .or_else(|| t.strip_prefix("0X"))
        .map_or_else(|| t.parse(), |h| u64::from_str_radix(h, 16))
        .map_err(|e| format!("{s}: {e}"))
}

/// `--name value` and `--name=value` of an argparse command line, plus its positionals.
struct Cli {
    flags: Vec<(String, Option<String>)>,
    positional: Vec<String>,
}

impl Cli {
    /// Splits `rest`; `valued` lists the options that take a value.
    fn parse(rest: &[String], valued: &[&str]) -> Result<Self, String> {
        let mut flags = Vec::new();
        let mut positional = Vec::new();
        let mut it = rest.iter();
        while let Some(a) = it.next() {
            if a.starts_with('-') && a.len() > 1 && a.parse::<f64>().is_err() {
                let (name, inline) = a
                    .split_once('=')
                    .map_or((a.as_str(), None), |(n, v)| (n, Some(v.to_string())));
                if valued.contains(&name) {
                    let v = match inline {
                        Some(v) => v,
                        None => it
                            .next()
                            .cloned()
                            .ok_or_else(|| format!("{name} needs a value"))?,
                    };
                    flags.push((name.to_string(), Some(v)));
                } else {
                    flags.push((name.to_string(), None));
                }
            } else {
                positional.push(a.clone());
            }
        }
        Ok(Self { flags, positional })
    }

    fn has(&self, names: &[&str]) -> bool {
        self.flags.iter().any(|(n, _)| names.contains(&n.as_str()))
    }

    /// The last value given for any of `names` (argparse keeps the last).
    fn value(&self, names: &[&str]) -> Option<&str> {
        self.flags
            .iter()
            .rev()
            .find(|(n, _)| names.contains(&n.as_str()))
            .and_then(|(_, v)| v.as_deref())
    }

    fn values(&self, names: &[&str]) -> Vec<String> {
        self.flags
            .iter()
            .filter(|(n, _)| names.contains(&n.as_str()))
            .filter_map(|(_, v)| v.clone())
            .collect()
    }

    fn check(&self, known: &[&str]) -> Result<(), String> {
        match self
            .flags
            .iter()
            .find(|(n, _)| !known.contains(&n.as_str()))
        {
            Some((n, _)) => Err(format!("unknown argument {n}")),
            None => Ok(()),
        }
    }
}

fn find_functions(rest: &[String]) -> Result<u8, String> {
    let valued = ["--base", "--min-size", "--seed-json", "--output", "-o"];
    let cli = Cli::parse(rest, &valued)?;
    cli.check(&[
        "--raw",
        "--base",
        "--little-endian",
        "--json",
        "--call-graph",
        "--min-size",
        "--no-opd",
        "--seed-json",
        "--output",
        "-o",
    ])?;
    let [input] = cli.positional.as_slice() else {
        return Err("usage: ps3-tools find-functions INPUT [options]".into());
    };
    let args = find_functions::Args {
        input: input.clone(),
        raw: cli.has(&["--raw"]),
        base: cli.value(&["--base"]).map_or(Ok(0), number)?,
        little_endian: cli.has(&["--little-endian"]),
        json: cli.has(&["--json"]),
        call_graph: cli.has(&["--call-graph"]),
        min_size: cli.value(&["--min-size"]).map_or(Ok(8), |s| {
            s.trim().parse().map_err(|e| format!("--min-size: {e}"))
        })?,
        no_opd: cli.has(&["--no-opd"]),
        seed_json: cli.values(&["--seed-json"]),
        output: cli.value(&["--output", "-o"]).map(str::to_string),
    };
    let (code, out) = find_functions::main(&args)?;
    print!("{out}");
    Ok(code)
}

/// `ppu_disasm.py`: every instruction of the executable segments (or `--raw` bytes), or
/// with `--functions` the prologue/epilogue function list.
#[allow(
    clippy::too_many_lines,
    reason = "ppu_disasm.py's main, branch for branch"
)]
fn ppu_disasm(rest: &[String]) -> Result<u8, String> {
    use std::io::Write as _;
    let valued = ["--base", "--offset", "--length", "--va"];
    let cli = Cli::parse(rest, &valued)?;
    cli.check(&[
        "--base",
        "--raw",
        "--functions",
        "--json",
        "--offset",
        "--length",
        "--va",
        "--little-endian",
    ])?;
    let [input] = cli.positional.as_slice() else {
        return Err("usage: ps3-tools ppu-disasm INPUT [options]".into());
    };
    let num = |n: &str| cli.value(&[n]).map(number).transpose();
    let file = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
    let big = !cli.has(&["--little-endian"]);
    let offset = usize::try_from(num("--offset")?.unwrap_or(0)).map_err(|e| e.to_string())?;
    let length = usize::try_from(num("--length")?.unwrap_or(0)).map_err(|e| e.to_string())?;
    let base = u32::try_from(num("--base")?.unwrap_or(0)).map_err(|e| e.to_string())?;
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let io = |e: std::io::Error| e.to_string();
    if let Some(va) = num("--va")? {
        let elf = ppu_loader::Elf::parse(file)?;
        let Some(seg) = elf
            .program_headers
            .iter()
            .find(|ph| ph.p_type == 1 && ph.p_vaddr <= va && va < ph.p_vaddr + ph.p_filesz)
        else {
            eprintln!("Error: vaddr 0x{va:08X} not in any PT_LOAD file-backed range");
            return Ok(1);
        };
        let at = usize::try_from(seg.p_offset + (va - seg.p_vaddr)).unwrap_or(usize::MAX);
        let n = if length == 0 { 0x40 } else { length };
        let data = elf.data.get(at..).unwrap_or_default();
        let data = &data[..n.min(data.len())];
        let va = u32::try_from(va).map_err(|e| e.to_string())?;
        for i in disasm::disassemble(data, va, elf.big_endian) {
            writeln!(out, "{i}").map_err(io)?;
        }
        return Ok(0);
    }
    let slice = |file: &[u8]| {
        let d = file.get(offset..).unwrap_or_default();
        if length == 0 {
            d.to_vec()
        } else {
            d[..length.min(d.len())].to_vec()
        }
    };
    let insns = if cli.has(&["--raw"]) {
        disasm::disassemble(&slice(&file), base, big)
    } else {
        match ppu_loader::Elf::parse(file.clone()) {
            Ok(elf) => find_functions::exec_insns(&elf).0,
            Err(e) => {
                eprintln!("Warning: Could not parse as ELF ({e}), treating as raw binary");
                disasm::disassemble(&slice(&file), base, big)
            }
        }
    };
    let json = cli.has(&["--json"]);
    if cli.has(&["--functions"]) {
        let funcs = disasm::detect_functions(&insns);
        if json {
            let items: Vec<String> = funcs
                .iter()
                .map(|f| {
                    format!(
                        "  {{\n    \"start\": \"0x{:X}\",\n    \"end\": \"0x{:X}\",\n    \"size\": {}\n  }}",
                        f.start,
                        f.end,
                        f.end - f.start
                    )
                })
                .collect();
            if items.is_empty() {
                writeln!(out, "[]").map_err(io)?;
            } else {
                writeln!(out, "[\n{}\n]", items.join(",\n")).map_err(io)?;
            }
        } else {
            writeln!(out, "Detected {} functions:", funcs.len()).map_err(io)?;
            for f in &funcs {
                writeln!(
                    out,
                    "  0x{:08X} - 0x{:08X}  ({} bytes)",
                    f.start,
                    f.end,
                    f.end - f.start
                )
                .map_err(io)?;
            }
        }
        return Ok(0);
    }
    if json {
        if insns.is_empty() {
            writeln!(out, "[]").map_err(io)?;
            return Ok(0);
        }
        write!(out, "[").map_err(io)?;
        for (k, i) in insns.iter().enumerate() {
            let sep = if k == 0 { "" } else { "," };
            write!(
                out,
                "{sep}\n  {{\n    \"addr\": \"0x{:08X}\",\n    \"hex\": \"{:08X}\",\n    \"mnemonic\": {},\n    \"operands\": {}\n  }}",
                i.addr,
                i.raw,
                serde_json::Value::String(i.mnem.to_string()),
                serde_json::Value::String(i.ops.to_string())
            )
            .map_err(io)?;
        }
        writeln!(out, "\n]").map_err(io)?;
    } else {
        for i in &insns {
            writeln!(out, "{i}").map_err(io)?;
        }
    }
    Ok(0)
}

/// `ppu_lifter.py`: PPU code to C, the header and the source chunks.
fn ppu_lifter(rest: &[String]) -> Result<u8, String> {
    let valued = [
        "--output",
        "-o",
        "--header-name",
        "--source-name",
        "--base",
        "--functions",
        "--names",
        "--jobs",
        "-j",
        "--chunk-lines",
        "--chunks",
        "--code-end",
        "--toc",
        "--symbol-prefix",
        "--hle-stubs",
        "--insn-patches",
    ];
    let cli = Cli::parse(rest, &valued)?;
    let mut known = valued.to_vec();
    known.extend([
        "--single-file",
        "--raw",
        "--little-endian",
        "--weak",
        "--compat",
    ]);
    cli.check(&known)?;
    let [input] = cli.positional.as_slice() else {
        return Err("usage: ps3-tools ppu-lifter INPUT [options]".into());
    };
    let d = lift::Args::default();
    let count = |names: &[&str], default: usize| -> Result<usize, String> {
        cli.value(names).map_or(Ok(default), |s| {
            s.trim().parse().map_err(|e| format!("{}: {e}", names[0]))
        })
    };
    let text = |names: &[&str], default: &str| cli.value(names).unwrap_or(default).to_string();
    let args = lift::Args {
        input: input.clone(),
        output: text(&["--output", "-o"], &d.output),
        header_name: text(&["--header-name"], &d.header_name),
        source_name: text(&["--source-name"], &d.source_name),
        single_file: cli.has(&["--single-file"]),
        raw: cli.has(&["--raw"]),
        base: cli.value(&["--base"]).map_or(Ok(0), number)?,
        little_endian: cli.has(&["--little-endian"]),
        functions: cli.value(&["--functions"]).map(str::to_string),
        names: cli.value(&["--names"]).map(str::to_string),
        jobs: count(&["--jobs", "-j"], d.jobs)?,
        chunk_lines: count(&["--chunk-lines"], d.chunk_lines)?,
        chunks: count(&["--chunks"], d.chunks)?,
        code_end: cli.value(&["--code-end"]).map(number).transpose()?,
        toc: cli.value(&["--toc"]).map(number).transpose()?,
        symbol_prefix: text(&["--symbol-prefix"], ""),
        weak: cli.has(&["--weak"]),
        hle_stubs: cli.value(&["--hle-stubs"]).map(str::to_string),
        insn_patches: cli.value(&["--insn-patches"]).map(str::to_string),
        compat: cli.has(&["--compat"]),
    };
    lift::run(&args)?;
    Ok(0)
}

/// Puts the guest registers of a finished lift in C locals ([`locals`]).
fn ppu_locals(rest: &[String]) -> Result<u8, String> {
    let cli = Cli::parse(rest, &["--observed"])?;
    cli.check(&["--frames", "--direct", "--observed"])?;
    let observed = cli
        .value(&["--observed"])
        .unwrap_or("")
        .split(',')
        .filter(|a| !a.is_empty())
        .map(|a| u32::from_str_radix(a, 16).map_err(|e| format!("--observed {a}: {e}")))
        .collect::<Result<_, _>>()?;
    let [dir] = cli.positional.as_slice() else {
        return Err(
            "usage: ps3-tools ppu-locals RECOMP_DIR [--frames] [--direct] [--observed HEX,...]"
                .into(),
        );
    };
    let s = locals::run(
        std::path::Path::new(dir),
        locals::Options {
            frames: cli.has(&["--frames"]),
            direct: cli.has(&["--direct"]),
        },
        &observed,
    )?;
    println!(
        "ppu-locals: {} functions, {} unparsed, {} not worth it, {} write-backs, {} reloads",
        s.functions, s.unparsed, s.unpaid, s.stores, s.loads
    );
    Ok(0)
}

/// `ghidra_names.py`: a names file from a Ghidra export.
fn ghidra_names(rest: &[String]) -> Result<u8, String> {
    let valued = ["--output", "-o", "--min-string-len"];
    let cli = Cli::parse(rest, &valued)?;
    cli.check(&valued)?;
    let [dir] = cli.positional.as_slice() else {
        return Err("usage: ps3-tools ghidra-names GHIDRA_DIR [-o names.json]".into());
    };
    let out = cli.value(&["--output", "-o"]).map(std::path::Path::new);
    print!("{}", ghidra_names::main(std::path::Path::new(dir), out)?);
    Ok(0)
}

/// The WWS job modules of a program: listed, or lifted with the source that registers them.
fn lift_jobmods(rest: &[String]) -> Result<u8, String> {
    let valued = [
        "--out",
        "-o",
        "--register",
        "--symbol-prefix",
        "--extra-funcs",
    ];
    let cli = Cli::parse(rest, &valued)?;
    let mut known = valued.to_vec();
    known.extend([
        "--list",
        "--by-signature",
        "--merge-chunks",
        "--regions",
        "--reg-cache",
        "--fx-blocks",
        "--st-fuse",
    ]);
    cli.check(&known)?;
    let [input] = cli.positional.as_slice() else {
        return Err("usage: ps3-tools lift-jobmods ELF (--list | --out DIR [options])".into());
    };
    let list = cli.has(&["--list"]);
    let out = match cli.value(&["--out", "-o"]) {
        Some(dir) => dir.into(),
        None if list => PathBuf::new(),
        None => return Err("--out is required".into()),
    };
    let extra_funcs = cli
        .value(&["--extra-funcs"])
        .unwrap_or("")
        .split(',')
        .filter(|a| !a.trim().is_empty())
        .map(|a| number(a).and_then(|n| u32::try_from(n).map_err(|e| format!("{a}: {e}"))))
        .collect::<Result<_, _>>()?;
    let n = spu_jobmods::run(&spu_jobmods::Args {
        input: input.into(),
        out,
        list,
        register_file: cli.value(&["--register"]).map(PathBuf::from),
        register: if cli.has(&["--by-signature"]) {
            spu_jobmods::Register::Signature
        } else {
            spu_jobmods::Register::Address
        },
        symbol_prefix: cli
            .value(&["--symbol-prefix"])
            .unwrap_or("port")
            .to_string(),
        extra_funcs,
        lift: spu_lifter::cli::Args {
            merge_chunks: cli.has(&["--merge-chunks"]),
            regions: cli.has(&["--regions"]),
            reg_cache: cli.has(&["--reg-cache"]),
            fx_blocks: cli.has(&["--fx-blocks"]),
            st_fuse: cli.has(&["--st-fuse"]),
            ..spu_lifter::cli::Args::default()
        },
    })?;
    Ok(u8::from(n == 0))
}

/// The ps3recomp tree this binary was built from, the default `--root`.
const PS3RECOMP_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../ps3recomp");

fn gen_hle_nids(rest: &[String]) -> Result<u8, String> {
    let valued = ["--out", "--root"];
    let cli = Cli::parse(rest, &valued)?;
    cli.check(&["--out", "--root", "--all"])?;
    let root = std::path::Path::new(cli.value(&["--root"]).unwrap_or(PS3RECOMP_DIR));
    let out = std::path::Path::new(cli.value(&["--out"]).unwrap_or("ppu_hle_nids.cpp"));
    println!(
        "{}",
        hle_nids::run(root, cli.has(&["--all"]), &cli.positional, out)?
    );
    Ok(0)
}

fn run(args: &[String]) -> Result<u8, String> {
    let (cmd, rest) = args.split_first().ok_or("usage: ps3-tools COMMAND ...")?;
    match cmd.as_str() {
        "find-functions" => return find_functions(rest),
        "ppu-disasm" => return ppu_disasm(rest),
        "ppu-lifter" => return ppu_lifter(rest),
        "ghidra-names" => return ghidra_names(rest),
        "ppu-locals" => return ppu_locals(rest),
        "gen-hle-nids" => return gen_hle_nids(rest),
        "lift-jobmods" => return lift_jobmods(rest),
        _ => {}
    }
    let mut input = None;
    let mut output = None;
    let mut out = None;
    let mut base = None;
    let mut entry = None;
    let mut it = rest.iter();
    while let Some(a) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match a.as_str() {
            "--output" | "-o" => output = Some(PathBuf::from(val()?)),
            "--out" => out = Some(PathBuf::from(val()?)),
            "--base" => base = Some(number(&val()?)?),
            "--entry" => entry = Some(number(&val()?)?),
            s if !s.starts_with('-') && input.is_none() => input = Some(PathBuf::from(s)),
            s => return Err(format!("unknown argument {s}")),
        }
    }
    let input = input.ok_or("no input file")?;
    match cmd.as_str() {
        "ppu-loader" => {
            let dir = output.unwrap_or_else(|| "ppu_loader_out".into());
            let s = ppu_loader::run(&input, &dir)?;
            println!(
                "ppu-loader: {} functions, {} imports, entry {:#x}, TOC {:#x} -> {}",
                s.functions,
                s.imports,
                s.entry_code,
                s.toc,
                dir.display()
            );
        }
        "lift-prx" => {
            prx::run(
                &input,
                base.unwrap_or(0x0200_0000),
                &output.unwrap_or_else(|| ".".into()),
            )?;
        }
        "extract-spu-images" => {
            let dir = output.unwrap_or_else(|| "spu_images".into());
            let n = spu_image::extract(&input, &dir)?;
            println!("extracted {n} SPU image(s) -> {}", dir.display());
            if n == 0 {
                return Ok(1);
            }
        }
        "wrap-spu-elf" => {
            let code = std::fs::read(&input).map_err(|e| format!("{}: {e}", input.display()))?;
            let base = u32::try_from(base.unwrap_or(0)).map_err(|e| e.to_string())?;
            let entry = entry
                .map_or(Ok(base), u32::try_from)
                .map_err(|e| e.to_string())?;
            let out = out.ok_or("--out is required")?;
            std::fs::write(&out, spu_image::wrap(&code, base, entry, &[]))
                .map_err(|e| format!("{}: {e}", out.display()))?;
        }
        _ => return Err(format!("unknown command {cmd}")),
    }
    Ok(0)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // Tools whose command lines are their Python counterparts' own.
    if let Some((cmd, rest)) = args.split_first() {
        let tool: Option<fn(&[String]) -> u8> = match cmd.as_str() {
            "spu-lifter" => Some(spu_lifter::cli::main),
            "spu-disasm" => Some(spu_disasm::main),
            "find-spu-functions" => Some(spu_functions::main),
            "build-spu-workloads" => Some(spu_workloads::main),
            _ => None,
        };
        if let Some(tool) = tool {
            return ExitCode::from(tool(rest));
        }
    }
    match run(&args) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("ps3-tools: {e}");
            ExitCode::FAILURE
        }
    }
}
