//! `spu_lifter.py`'s command line: input and function boundaries, the boundary options
//! (`--return-entries`, `--extra-funcs`, `--code-end`), the lift and the output files.
//! [`run`] returns what the Python printed, so a caller that captured its output (a
//! pipeline's log) writes the same text.

use super::analysis::{bi_r0_jumps, link_returns, merge_chunk_groups};
use super::{LiftedFunction, Lifter, is_halt_loop};
use crate::tools::pyjson::{Json, Obj, dumps_indent};
use crate::tools::spu_disasm::{Mnemonic as M, disassemble};
use crate::tools::spu_functions::{brsl_targets, detect, parse_elf, parse_int0, text_image};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

/// Bytes of code per `--regions` function.
const REGION_MAX: u32 = 0x1000;

/// The lifter's options, as `spu_lifter.py` takes them.
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools, reason = "the Python's flags")]
pub struct Args {
    pub input: Option<PathBuf>,
    pub output: PathBuf,
    pub header_name: String,
    pub source_name: String,
    pub base: i64,
    pub offset: i64,
    pub length: i64,
    pub functions: Option<PathBuf>,
    pub auto_functions: Option<PathBuf>,
    pub report: Option<PathBuf>,
    pub trace: bool,
    pub symbol_prefix: String,
    pub extra_funcs: String,
    pub return_entries: bool,
    pub code_end: i64,
    pub merge_chunks: bool,
    pub regions: bool,
    pub reg_cache: bool,
    pub fx_blocks: bool,
    pub st_fuse: bool,
    pub reloc: bool,
    pub max_group_insns: i64,
    pub force_indirect: String,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            input: None,
            output: ".".into(),
            header_name: "spu_recomp.h".into(),
            source_name: "spu_recomp.c".into(),
            base: 0,
            offset: 0,
            length: 0,
            functions: None,
            auto_functions: None,
            report: None,
            trace: false,
            symbol_prefix: String::new(),
            extra_funcs: String::new(),
            return_entries: false,
            code_end: 0,
            merge_chunks: false,
            regions: false,
            reg_cache: false,
            fx_blocks: false,
            st_fuse: false,
            reloc: false,
            max_group_insns: 4000,
            force_indirect: String::new(),
        }
    }
}

fn int0(s: &str) -> Result<i64, String> {
    parse_int0(s.trim()).ok_or_else(|| format!("invalid int value: '{s}'"))
}

impl Args {
    /// Parses the Python's arguments (`--opt VALUE` or `--opt=VALUE`).
    pub fn parse(argv: &[String]) -> Result<Self, String> {
        let mut a = Self::default();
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
                "--output" | "-o" => a.output = val()?.into(),
                "--header-name" => a.header_name = val()?,
                "--source-name" => a.source_name = val()?,
                "--base" => a.base = int0(&val()?)?,
                "--offset" => a.offset = int0(&val()?)?,
                "--length" => a.length = int0(&val()?)?,
                "--functions" => a.functions = Some(val()?.into()),
                "--auto-functions" => a.auto_functions = Some(val()?.into()),
                "--report" => a.report = Some(val()?.into()),
                "--symbol-prefix" => a.symbol_prefix = val()?,
                "--extra-funcs" => a.extra_funcs = val()?,
                "--code-end" => a.code_end = int0(&val()?)?,
                "--max-group-insns" => {
                    let v = val()?;
                    a.max_group_insns = v
                        .trim()
                        .parse()
                        .map_err(|_| format!("invalid int value: '{v}'"))?;
                }
                "--force-indirect" => a.force_indirect = val()?,
                "--trace" => a.trace = true,
                "--return-entries" => a.return_entries = true,
                "--merge-chunks" => a.merge_chunks = true,
                "--regions" => a.regions = true,
                "--reg-cache" => a.reg_cache = true,
                "--fx-blocks" => a.fx_blocks = true,
                "--st-fuse" => a.st_fuse = true,
                "--reloc" => a.reloc = true,
                s if (!s.starts_with('-') || s == "-") && a.input.is_none() => {
                    a.input = Some(s.into());
                }
                s => return Err(format!("unrecognized arguments: {s}")),
            }
        }
        Ok(a)
    }

    fn extra(&self) -> Result<Vec<i64>, String> {
        list(&self.extra_funcs)
    }
}

/// A comma-separated address list, empty items skipped.
fn list(s: &str) -> Result<Vec<i64>, String> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(int0)
        .collect()
}

/// What a run printed, and its diagnostics (the `--report` object).
pub struct Run {
    pub stdout: String,
    pub stderr: String,
    pub report: Json,
    /// `(start, end)` of every lifted function, in emission order.
    pub functions: Vec<(u32, u32)>,
    /// Instructions the lifter could not translate.
    pub unsupported: u64,
    /// Direct call and branch targets.
    pub targets: BTreeSet<u32>,
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "LS addresses"
)]
const fn u(x: i64) -> u32 {
    x as u32
}

fn read(p: &Path) -> Result<Vec<u8>, String> {
    fs::read(p).map_err(|e| format!("{}: {e}", p.display()))
}

/// The function bounds of a `--functions` file: `[{"start": a, "end": b}, ...]`, each an
/// integer or a string `int(str(x), 0)` reads.
fn read_functions(p: &Path) -> Result<Vec<(i64, i64)>, String> {
    let text = fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let num = |x: &serde_json::Value| match x {
        serde_json::Value::String(s) => int0(s),
        serde_json::Value::Number(n) => int0(&n.to_string()),
        other => Err(format!("invalid literal for int(): {other}")),
    };
    v.as_array()
        .ok_or("--functions wants a JSON list")?
        .iter()
        .map(|e| Ok((num(&e["start"])?, num(&e["end"])?)))
        .collect()
}

fn hex_list(xs: impl IntoIterator<Item = u32>) -> String {
    xs.into_iter()
        .map(|a| format!("0x{a:X}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Keeps one bound per start, the tightest.
fn tightest(bounds: impl IntoIterator<Item = (i64, i64)>) -> Vec<(i64, i64)> {
    let mut by_start: BTreeMap<i64, i64> = BTreeMap::new();
    for (s, e) in bounds {
        by_start
            .entry(s)
            .and_modify(|x| *x = (*x).min(e))
            .or_insert(e);
    }
    by_start.into_iter().collect()
}

/// `lift_regions`: runs of contiguous bounds up to [`REGION_MAX`] bytes as one C function
/// each, every bound keeping a stub that enters its region at its address. A halt keeps a
/// function of its own: in a region it would be a goto to itself and hold the host thread.
pub(super) fn lift_regions(
    l: &mut Lifter,
    insns: &[crate::tools::spu_disasm::Insn],
    bounds: &[(u32, u32)],
    extra: &[i64],
    err: &mut String,
) {
    let mut strong: HashSet<i64> = brsl_targets(insns);
    strong.extend(extra.iter().copied());
    let mut bs = bounds.to_vec();
    bs.sort_unstable();
    let halts: HashSet<u32> = bs
        .iter()
        .filter(|&&(s, e)| is_halt_loop(insns, s, e))
        .map(|&(s, _)| s)
        .collect();
    let mut regions: Vec<(u32, u32, Vec<u32>)> = Vec::new();
    for &(s, e) in &bs {
        match regions.last_mut() {
            Some(r)
                if s == r.1
                    && !strong.contains(&i64::from(s))
                    && !halts.contains(&s)
                    && !halts.contains(&r.0)
                    && i64::from(e) - i64::from(r.0) <= i64::from(REGION_MAX) =>
            {
                r.1 = e;
                r.2.push(s);
            }
            _ => regions.push((s, e, vec![s])),
        }
    }
    for (rs, re, seeds) in &regions {
        if seeds.len() == 1 {
            l.lift_function(insns, *rs, *re, &[], None);
            continue;
        }
        let rname = format!("{}spu_region_{rs:08X}", l.prefix);
        let k = l.lift_function(insns, *rs, *re, seeds, Some(rname.clone()));
        l.functions[k].region_entries.clone_from(seeds);
        for &a in seeds {
            let nxt = seeds.iter().copied().find(|&b| b > a).unwrap_or(*re);
            l.functions.push(LiftedFunction {
                name: format!("{}spu_func_{a:08X}", l.prefix),
                start: a,
                end: nxt,
                body: vec![format!("{rname}(ctx, 0x{a:X}u);")],
                ..LiftedFunction::default()
            });
        }
    }
    let multi = regions.iter().filter(|r| r.2.len() > 1).count();
    let _ = writeln!(
        err,
        "[spu_lifter] regions: {} block(s) in {} function(s), {multi} multi-block",
        bs.len(),
        regions.len()
    );
}

/// `main()` of `spu_lifter.py`: lifts, writes the header, source and report, and returns
/// what the Python printed.
#[allow(clippy::too_many_lines, reason = "the Python's main, step by step")]
pub fn run(args: &Args) -> Result<Run, String> {
    let (mut out, mut err) = (String::new(), String::new());
    let (data, base, mut bounds): (Vec<u8>, i64, Vec<(i64, i64)>) =
        if let Some(elf_path) = &args.auto_functions {
            let elf = read(elf_path)?;
            let found = detect(&elf, None, false)?;
            out.push_str(&found.log);
            let (data, _) = text_image(&elf, &parse_elf(&elf)?.phs)?;
            let base = if args.base == 0 {
                found.base
            } else {
                args.base
            };
            (data, base, found.funcs)
        } else {
            let input = args.input.as_ref().ok_or("an input file is required")?;
            let mut data = read(input)?;
            // (The Python's "input is an ELF" guard compares four bytes with b"ELF" and so
            // never fires; a raw read of an ELF goes ahead there too.)
            let off = usize::try_from(args.offset.max(0))
                .unwrap_or(0)
                .min(data.len());
            data.drain(..off);
            if args.length != 0 {
                data.truncate(usize::try_from(args.length.max(0)).unwrap_or(0));
            }
            let bounds = match &args.functions {
                Some(p) => read_functions(p)?,
                None => vec![(args.base, args.base + data.len() as i64)],
            };
            (data, args.base, bounds)
        };
    let image_end = base + data.len() as i64;

    if args.return_entries {
        let hi = if args.code_end == 0 {
            image_end
        } else {
            args.code_end
        };
        let rets: BTreeSet<i64> = disassemble(&data, u(base))
            .iter()
            .filter(|i| matches!(i.mn, M::Brsl | M::Brasl | M::Bisl | M::Bisled))
            .map(|i| i64::from(i.addr) + 4)
            .filter(|&a| a < hi)
            .collect();
        let uniq: BTreeSet<(i64, i64)> = bounds.iter().copied().collect();
        let mut newb = Vec::new();
        for (s0, e0) in uniq {
            let mut prev = s0;
            for &a in rets.range(s0 + 1..e0.max(s0 + 1)) {
                newb.push((prev, a));
                prev = a;
            }
            newb.push((prev, e0));
        }
        let before = bounds.len();
        bounds = tightest(newb);
        let _ = writeln!(
            err,
            "[spu_lifter] return entries: {} call return address(es), {before} -> {} bound(s)",
            rets.len(),
            bounds.len()
        );
    }

    let extra = args.extra()?;
    if !extra.is_empty() {
        let mut bset: Vec<(i64, i64)> = bounds
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        for &a in &extra {
            let mut newb = Vec::new();
            let mut split = false;
            for &(s, e) in &bset {
                if s < a && a < e {
                    newb.push((s, a));
                    newb.push((a, e));
                    split = true;
                } else {
                    newb.push((s, e));
                }
            }
            if !split && !bset.iter().any(|&(s, _)| s == a) {
                let nxt = bset
                    .iter()
                    .map(|&(s, _)| s)
                    .filter(|&s| s > a)
                    .chain([image_end])
                    .min()
                    .unwrap_or(image_end);
                newb.push((a, nxt));
            }
            bset = newb
                .into_iter()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
        }
        bounds = tightest(bset);
        let _ = writeln!(
            err,
            "[spu_lifter] added extra funcs: {}",
            extra
                .iter()
                .map(|a| format!("0x{a:X}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    if args.code_end != 0 {
        let ce = args.code_end;
        let before = bounds.len();
        bounds = bounds
            .into_iter()
            .filter(|&(s, _)| s < ce)
            .map(|(s, e)| (s, e.min(ce)))
            .collect();
        let _ = writeln!(
            err,
            "[spu_lifter] code-end 0x{ce:X}: kept {}/{before} bound(s), data tail left un-disassembled",
            bounds.len()
        );
    }

    let insns = disassemble(&data, u(base));
    let bounds: Vec<(u32, u32)> = bounds.into_iter().map(|(s, e)| (u(s), u(e))).collect();

    let mut l = Lifter::new(args.trace, &args.symbol_prefix, args.reloc);
    err.push_str(&std::mem::take(&mut l.stderr));
    l.reg_cache = args.reg_cache;
    l.fx_blocks = args.fx_blocks;
    l.st_fuse = args.st_fuse;
    l.bi_r0_jump = bi_r0_jumps(&insns, &bounds);
    if !l.bi_r0_jump.is_empty() {
        let sorted: BTreeSet<u32> = l.bi_r0_jump.iter().copied().collect();
        let _ = writeln!(
            out,
            "  {} `bi $r0` computed-jump site(s) (r0 set by lqa/lqr/il/ila, not a link): {}",
            sorted.len(),
            hex_list(sorted)
        );
    }
    l.link_return = link_returns(&insns, &bounds);
    if !args.force_indirect.is_empty() {
        let forced: BTreeSet<u32> = list(&args.force_indirect)?.into_iter().map(u).collect();
        let dropped: BTreeSet<u32> = forced
            .iter()
            .copied()
            .filter(|a| l.link_return.contains(a))
            .collect();
        for a in &forced {
            l.link_return.remove(a);
            l.bi_r0_jump.insert(*a);
        }
        let was = if dropped.is_empty() {
            String::new()
        } else {
            format!(" (was link-return: {})", hex_list(dropped))
        };
        let _ = writeln!(
            err,
            "[spu_lifter] forced indirect dispatch at: {}{was}",
            hex_list(forced)
        );
    }
    if !l.link_return.is_empty() {
        let sorted: BTreeSet<u32> = l.link_return.iter().copied().collect();
        let _ = writeln!(
            out,
            "  {} non-r0 link-register return site(s) (`bi $rN` where rN is a brsl/bisl link reg): {}",
            sorted.len(),
            hex_list(sorted)
        );
    }
    l.func_starts = bounds.iter().map(|&(s, _)| s).collect();
    if args.regions {
        lift_regions(&mut l, &insns, &bounds, &extra, &mut err);
    } else {
        let groups = if args.merge_chunks {
            let mut seeds: HashSet<u32> = HashSet::from([u(base)]);
            seeds.extend(extra.iter().map(|&a| u(a)));
            let groups = merge_chunk_groups(&insns, &bounds, args.max_group_insns, seeds);
            let _ = writeln!(
                out,
                "  {} merged function group(s) (--merge-chunks, max {} insns)",
                groups.len(),
                args.max_group_insns
            );
            groups
        } else {
            std::collections::HashMap::new()
        };
        for &(s, e) in &bounds {
            l.lift_function(&insns, s, groups.get(&s).copied().unwrap_or(e), &[], None);
        }
    }

    fs::create_dir_all(&args.output).map_err(|e| format!("{}: {e}", args.output.display()))?;
    let hp = args.output.join(&args.header_name);
    let sp = args.output.join(&args.source_name);
    fs::write(&hp, l.emit_header()).map_err(|e| format!("{}: {e}", hp.display()))?;
    fs::write(&sp, l.emit_source(&args.header_name))
        .map_err(|e| format!("{}: {e}", sp.display()))?;

    let ints = |xs: &BTreeSet<u32>| Json::List(xs.iter().map(|&x| Json::Int(x.into())).collect());
    let mut unsupported = Obj::new();
    for &(mn, n) in &l.unsupported {
        unsupported.set(mn, Json::Int(n.into()));
    }
    let report = Json::Obj(
        Obj::new()
            .with(
                "functions",
                Json::List(
                    l.functions
                        .iter()
                        .map(|f| {
                            Json::List(vec![Json::Int(f.start.into()), Json::Int(f.end.into())])
                        })
                        .collect(),
                ),
            )
            .with("unsupported", Json::Obj(unsupported))
            .with("call_targets", ints(&l.call_targets))
            .with("branch_targets", ints(&l.branch_targets)),
    );
    if let Some(p) = &args.report {
        fs::write(p, dumps_indent(&report, Some(2)))
            .map_err(|e| format!("{}: {e}", p.display()))?;
    }

    let _ = writeln!(out, "Wrote {}", hp.display());
    let _ = writeln!(out, "Wrote {}", sp.display());
    let _ = writeln!(out, "  {} function(s) lifted", l.functions.len());
    let _ = writeln!(out, "  {} call target(s)", l.call_targets.len());
    if !l.unsupported.is_empty() {
        let total: u64 = l.unsupported.iter().map(|(_, n)| n).sum();
        let _ = writeln!(
            out,
            "  {total} unsupported instruction(s) across {} mnemonic(s):",
            l.unsupported.len()
        );
        let mut by_count = l.unsupported.clone();
        by_count.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        for (mn, n) in by_count {
            let _ = writeln!(out, "      {mn:<10} {n}");
        }
    }
    Ok(Run {
        stdout: out,
        stderr: err,
        report,
        functions: l.functions.iter().map(|f| (f.start, f.end)).collect(),
        unsupported: l.unsupported.iter().map(|(_, n)| n).sum(),
        targets: l.call_targets.union(&l.branch_targets).copied().collect(),
    })
}

/// `ps3-tools spu-lifter ARGS...`: runs, prints what the Python printed and returns the
/// exit code (2 for a usage error, 1 for a failure).
pub fn main(argv: &[String]) -> u8 {
    let args = match Args::parse(argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("usage: spu_lifter [options] [input]\nspu_lifter: error: {e}");
            return 2;
        }
    };
    match run(&args) {
        Ok(r) => {
            // Python writes stderr at once and its block-buffered stdout at exit, so a
            // log that takes both (`2>&1`) has the notes first.
            eprint!("{}", r.stderr);
            print!("{}", r.stdout);
            0
        }
        Err(e) => {
            eprintln!("spu_lifter: {e}");
            1
        }
    }
}
