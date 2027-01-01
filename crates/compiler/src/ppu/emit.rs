//! The PPU lifter's output stage: lifted function bodies to the C header and source files.
//!
//! Ported from ps3recomp's `tools/ppu_lifter.py` (`PPULifter.emit_header`, `_preamble_lines`,
//! `_emit_functions`, `_function_def_lines`, `_table_lines`, `emit_source`,
//! `write_source_files`, and the `_fuse_cr` post-pass), output byte for byte the same. The
//! Rust lifter ([`crate::ppu::lift`]) builds a [`Lift`] and calls it directly; the Python
//! lifter, kept until its callers switch, hands it its functions through `ppu-emit`
//! (src/bin/ppu-emit.rs).

use regex::{NoExpand, Regex};
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

/// One lifted function, as `ppu_lifter.LiftedFunction` holds it.
#[derive(Debug, Clone, Deserialize)]
pub struct Function {
    pub name: String,
    pub start: u32,
    pub end: u32,
    /// The C lines, joined by `\n` or (`{"file", "at", "len"}`) a byte range of one of the
    /// lift's `bodies` files, read when the function is emitted.
    pub body: Body,
    #[serde(default)]
    pub calls: Vec<u32>,
    #[serde(default)]
    pub fallthrough_to: u32,
    #[serde(default)]
    pub straight: bool,
}

/// A function's C lines: one `\n`-joined string, or a byte range of a `bodies` file, so a
/// whole game's bodies (about 2.5 GB) aren't all held while the sources are written.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum Body {
    Text(String),
    At {
        #[serde(default)]
        file: usize,
        at: u64,
        len: usize,
    },
}

/// What the output stage needs of a `PPULifter`.
#[derive(Debug, Clone, Deserialize)]
pub struct Lift {
    #[serde(default)]
    pub prefix: String,
    #[serde(default)]
    pub weak: bool,
    /// Fuse compares into branches by CR liveness ([`super::crfuse`]); off, the Python's
    /// `_fuse_cr` runs, which leaves the lifter's branches alone.
    #[serde(default)]
    pub cr_liveness: bool,
    pub header_name: String,
    /// `HEADER_PREAMBLE` and `SOURCE_PREAMBLE` (still defined in the Python lifter).
    pub header_preamble: String,
    pub source_preamble: String,
    pub functions: Vec<Function>,
    /// Labels (`name_map`) by start address.
    #[serde(default)]
    pub names: HashMap<u32, String>,
    /// The call and branch targets (`call_targets | branch_targets`).
    #[serde(default)]
    pub targets: Vec<u32>,
    /// The files the `{"file", "at", "len"}` bodies are ranges of, by index.
    #[serde(default)]
    pub bodies: Vec<PathBuf>,
}

/// The static-inline helpers every lifted source file carries after the source preamble.
pub const HELPERS: &str = include_str!("emit_helpers.c");

static CRSET: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^\{ (?P<ta>[A-Za-z0-9_]+) a = (?P<a>.*?); (?P<tb>[A-Za-z0-9_]+) b = (?P<b>.*?); uint32_t cr_val = (?P<val>.*?); ctx->cr = \(ctx->cr & ~\(0xFu << (?P<shift>\d+)\)\) \| \(cr_val << (?P<shift2>\d+)\); \}$",
    )
    .unwrap()
});
static CRBR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^(?P<ind>\s*)if \((?P<neg>!)?\(+ctx->cr >> (?P<shift>\d+)\) & (?P<mask>0x[0-9A-Fa-f]+|\d+)\)+\) (?P<rest>.*)$",
    )
    .unwrap()
});
static INSN_PATCH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^if \(([A-Za-z_]\w*)\) \{ .* /\* insn patch 0x[0-9A-F]{8}: ").unwrap()
});
static CRVAL_U: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\((?P<u>.+?)\) \? 1 : \((?P<lt>.+?)\) \? 8 : \((?P<gt>.+?)\) \? 4 : 2$").unwrap()
});
static CRVAL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\((?P<lt>.+?)\) \? 8 : \((?P<gt>.+?)\) \? 4 : 2$").unwrap());
static WORD_A: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\ba\b").unwrap());
static WORD_B: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\bb\b").unwrap());

/// Python's `int(s, 0)` for the masks a branch tests (hex or decimal).
fn parse_int(s: &str) -> Option<u64> {
    match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => s.parse().ok(),
    }
}

/// A C condition for the tested bits of a compare's `cr_val` ternary (`_crval_to_c`).
fn crval_to_c(val: &str, mask: u64, decl_a: &str, a_expr: &str, b_expr: &str) -> Option<String> {
    let (u, lt, gt) = if let Some(m) = CRVAL_U.captures(val) {
        (
            Some(m["u"].to_string()),
            m["lt"].to_string(),
            m["gt"].to_string(),
        )
    } else {
        let m = CRVAL.captures(val)?;
        (None, m["lt"].to_string(), m["gt"].to_string())
    };
    if !matches!(decl_a, "float" | "double") {
        // Integer compares have no unordered bit, and SO comes from XER, not the compare.
        if u.is_some() || mask & 1 != 0 {
            return None;
        }
        let op = match mask {
            8 => "<",
            4 => ">",
            2 => "==",
            0xA => "<=",
            0xC => ">=",
            _ => return None,
        };
        return Some(format!("(({a_expr}) {op} ({b_expr}))"));
    }
    // FP: the NaN-correct form, with the operand expressions for the block's locals.
    let a_sub = format!("({a_expr})");
    let b_sub = format!("({b_expr})");
    let sub = |e: &str| {
        let e = WORD_A.replace_all(e, NoExpand(&a_sub)).into_owned();
        WORD_B.replace_all(&e, NoExpand(&b_sub)).into_owned()
    };
    let u = u.map(|u| sub(&u));
    let lt = sub(&lt);
    let gt = sub(&gt);
    let eq = [
        u.as_ref().map(|u| format!("!({u})")),
        Some(format!("!({lt})")),
        Some(format!("!({gt})")),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>()
    .join(" && ");
    let mut conds = Vec::new();
    for (bit, c) in [(8, Some(lt)), (4, Some(gt)), (2, Some(eq)), (1, u)] {
        if mask & bit == 0 {
            continue;
        }
        conds.push(format!("({})", c?));
    }
    if conds.is_empty() {
        return None;
    }
    Some(conds.join(" || "))
}

/// Fuse a compare that only feeds the conditional branch right after it into one C
/// comparison (`_fuse_cr`). Refuses whenever the CR field could be read later: a backward
/// target, a read, call or trampoline before the target, or a read (or, for the
/// non-volatile fields, an exit) while the field is still live after it.
pub fn fuse_cr<S: AsRef<str>>(body: &[S]) -> Vec<String> {
    let mut out = Vec::with_capacity(body.len());
    let n = body.len();
    let mut i = 0;
    while i < n {
        match fuse_at(body, i) {
            Some(line) => {
                out.push(line);
                i += 2;
            }
            None => {
                out.push(body[i].as_ref().to_owned());
                i += 1;
            }
        }
    }
    out
}

fn fuse_at<S: AsRef<str>>(body: &[S], i: usize) -> Option<String> {
    let n = body.len();
    let set = CRSET.captures(body[i].as_ref().trim())?;
    if i + 1 >= n {
        return None;
    }
    let br = CRBR.captures(body[i + 1].as_ref())?;
    let shift = &set["shift"];
    if br["shift"].parse::<u64>().ok()? != shift.parse::<u64>().ok()? {
        return None;
    }
    let mask = parse_int(&br["mask"])?;
    let cond = crval_to_c(&set["val"], mask, &set["ta"], &set["a"], &set["b"]);
    let rest = br["rest"].trim();
    let cond = cond.filter(|_| rest.starts_with("goto "))?;
    let target = rest[5..].trim_end_matches(';').trim();
    let label = format!("{target}:");
    let tgt = (i + 2..n).find(|&j| body[j].as_ref().trim() == label)?;
    let read = format!(">> {shift}");
    for lj in &body[i + 2..=tgt] {
        let lj = lj.as_ref();
        if (lj.contains("ctx->cr") && !lj.contains("& ~(0xFu") && lj.contains(&read))
            || [
                "func_",
                "ps3_indirect_call",
                "g_trampoline_fn",
                "lv2_syscall",
            ]
            .iter()
            .any(|k| lj.contains(k))
        {
            return None;
        }
    }
    let nonvolatile = matches!(shift, "20" | "16" | "12");
    let write = format!("& ~(0xFu << {shift})");
    let read_closed = format!(">> {shift})");
    let mut killed = false;
    for lj in &body[tgt + 1..] {
        let lj = lj.as_ref().trim();
        if lj.ends_with(':') {
            killed = false;
            continue;
        }
        let writes = lj.contains(&write);
        let reads = lj.contains("ctx->cr") && lj.contains(&read_closed);
        if reads && !killed {
            return None;
        }
        if writes {
            killed = true;
            continue;
        }
        if nonvolatile && !killed && (lj.contains("return") || lj.contains("g_trampoline_fn")) {
            return None;
        }
    }
    let cond = if br.name("neg").is_some() {
        format!("(!({cond}))")
    } else {
        format!("({cond})")
    };
    Some(format!(
        "{}if {cond} goto {target};  /* CR fusion: {} cmp, field shift {shift} */",
        &br["ind"], &set["ta"]
    ))
}

/// What a program's lift tells the runtime, after its function table: the functions, when the
/// port asks, and before `main` that its accesses go through the fastmem view, if they do. A
/// module's lift (one with a prefix) runs beside a program and has neither.
pub const PROGRAM: &str = include_str!("lift/program.h");

impl Lift {
    fn weak_attr(&self) -> &'static str {
        if self.weak {
            "__attribute__((weak)) "
        } else {
            ""
        }
    }

    /// The header (`emit_header`).
    pub fn header(&self) -> String {
        let preamble = if self.prefix.is_empty() {
            self.header_preamble.clone()
        } else {
            self.header_preamble
                .replace("function_table", &format!("{}function_table", self.prefix))
        };
        let mut lines = vec![preamble];
        for f in &self.functions {
            lines.push(format!("void {}(ppu_context* PPU_NOALIAS ctx);", f.name));
        }
        let defined: BTreeSet<u32> = self.functions.iter().map(|f| f.start).collect();
        let targets: BTreeSet<u32> = self.targets.iter().copied().collect();
        for t in targets.difference(&defined) {
            lines.push(format!(
                "void {}func_{t:08X}(ppu_context* PPU_NOALIAS ctx); /* external */",
                self.prefix
            ));
        }
        lines.push(String::new());
        lines.join("\n")
    }

    /// The source preamble every chunk starts with (`_preamble_lines`): the preamble itself
    /// is one entry, as the chunk line counts count it.
    pub fn preamble_lines(&self) -> Vec<String> {
        let mut lines = vec![self.source_preamble.replace(
            "#include \"ppu_recomp.h\"",
            &format!("#include \"{}\"", self.header_name),
        )];
        lines.extend(HELPERS.lines().map(String::from));
        lines
    }

    /// One definition per start address, the widest extent winning (`_emit_functions`).
    pub fn emit_functions(&self) -> Vec<&Function> {
        let mut best: HashMap<u32, &Function> = HashMap::new();
        for f in &self.functions {
            let cur = best.entry(f.start).or_insert(f);
            if f.end > cur.end {
                *cur = f;
            }
        }
        if best.len() == self.functions.len() {
            return self.functions.iter().collect();
        }
        let mut seen = BTreeSet::new();
        let out: Vec<&Function> = self
            .functions
            .iter()
            .filter(|f| seen.insert(f.start))
            .map(|f| best[&f.start])
            .collect();
        eprintln!(
            "[ppu_lifter] dropped {} duplicate function definition(s); kept the widest extent for each",
            self.functions.len() - out.len()
        );
        let mut by_addr: HashMap<u32, Vec<&Function>> = HashMap::new();
        for f in &self.functions {
            by_addr.entry(f.start).or_default().push(f);
        }
        let mut dup: Vec<u32> = by_addr
            .iter()
            .filter(|(_, v)| v.len() > 1)
            .map(|(a, _)| *a)
            .collect();
        dup.sort_unstable();
        for a in dup {
            let spans = by_addr[&a]
                .iter()
                .map(|d| format!("0x{:08X}-0x{:08X}", d.start, d.end))
                .collect::<Vec<_>>()
                .join(", ");
            eprintln!(
                "[ppu_lifter]   0x{a:08X}: {spans} -> kept 0x{:08X} end",
                best[&a].end
            );
        }
        out
    }

    /// The C lines of one function: body and fallthrough trampoline (`_function_def_lines`).
    fn function_lines(
        &self,
        f: &Function,
        emitted: &Emitted,
        bodies: &mut [fs::File],
    ) -> io::Result<Vec<String>> {
        let read;
        let text = match &f.body {
            Body::Text(t) => t,
            Body::At { file, at, len } => {
                let mut buf = vec![0; *len];
                let file = bodies.get_mut(*file).ok_or(io::ErrorKind::NotFound)?;
                file.seek(SeekFrom::Start(*at))?;
                file.read_exact(&mut buf)?;
                read = String::from_utf8(buf).map_err(io::Error::other)?;
                &read
            }
        };
        let body: Vec<&str> = if text.is_empty() {
            Vec::new()
        } else {
            text.split('\n').collect()
        };
        let mut lines = Vec::with_capacity(body.len() + 8);
        if let Some(label) = self.names.get(&f.start) {
            lines.push(format!("/* {label} */"));
        }
        let weak = self.weak_attr();
        let guards: BTreeSet<&str> = body
            .iter()
            .filter_map(|l| INSN_PATCH.captures(l.trim()))
            .map(|m| m.get(1).unwrap().as_str())
            .collect();
        for g in &guards {
            lines.extend([
                "#ifdef __cplusplus".to_string(),
                format!("extern \"C\" int {g};"),
                "#else".to_string(),
                format!("extern int {g};"),
                "#endif".to_string(),
            ]);
        }
        if f.straight
            && guards.is_empty()
            && f.calls.iter().all(|c| emitted.by_addr.contains_key(c))
        {
            let n = (i64::from(f.end) - i64::from(f.start)).div_euclid(4);
            lines.push(format!(
                "void {weak}{}(ppu_context* PPU_NOALIAS ctx) {{",
                f.name
            ));
            lines.push(format!(
                "    ppu_straight_run(ctx, 0x{:08X}u, 0x{:08X}u);  /* {n} straight-line instructions */",
                f.start, f.end
            ));
            lines.push("}".into());
            lines.push(String::new());
            return Ok(lines);
        }
        lines.push(format!(
            "void {weak}{}(ppu_context* PPU_NOALIAS ctx) {{",
            f.name
        ));
        lines.push("    PPU_MM_SNAP".into());
        let fused = if self.cr_liveness {
            super::crfuse::fuse_cr(&body)
        } else {
            fuse_cr(&body)
        };
        for b in fused {
            lines.push(if b.ends_with(':') {
                b
            } else {
                format!("    {b}")
            });
        }
        if f.fallthrough_to != 0 {
            // Chain to the true continuation, else to the next function in address order
            // only when it starts exactly there (a contiguous split); otherwise halt.
            let target = emitted
                .by_addr
                .get(&f.fallthrough_to)
                .map(|t| &t.name)
                .or_else(|| {
                    let i = emitted.index.get(&f.start)?;
                    let next = emitted.sorted.get(i + 1)?;
                    let nxt = emitted.by_addr[next];
                    (nxt.start == f.fallthrough_to).then_some(&nxt.name)
                });
            match target {
                Some(t) => lines.push(format!(
                    "        {{ g_trampoline_fn = (void(*)(void*)){t}; return; }}"
                )),
                None => {
                    println!(
                        "  WARNING: {} has no continuation at 0x{:08X}; emitting halt",
                        f.name, f.fallthrough_to
                    );
                    lines.push(format!(
                        "        /* missing continuation 0x{:08X}: halt */ return;",
                        f.fallthrough_to
                    ));
                }
            }
        }
        lines.push("}".into());
        lines.push(String::new());
        Ok(lines)
    }

    /// The exported function table, emitted once into the last chunk (`_table_lines`).
    fn table_lines(&self, funcs: &[&Function]) -> Vec<String> {
        let p = &self.prefix;
        let mut lines = vec![
            "/* Function table */".to_string(),
            format!("const func_entry {p}function_table[] = {{"),
        ];
        for f in funcs {
            lines.push(format!(
                "    {{ 0x{:08X}ULL, {}, \"{}\" }},",
                f.start, f.name, f.name
            ));
        }
        lines.push("    { 0, NULL, NULL }".into());
        lines.push("};".into());
        lines.push(format!(
            "const uint64_t {p}function_table_count = {};",
            funcs.len()
        ));
        if p.is_empty() {
            lines.push(PROGRAM.trim_end().into());
        }
        lines.push(String::new());
        lines
    }

    /// The whole source in one file (`emit_source`).
    ///
    /// # Errors
    /// Reading a body from a `bodies` file.
    pub fn source(&self) -> io::Result<String> {
        let funcs = self.emit_functions();
        let emitted = Emitted::new(&funcs);
        let mut bodies = self.bodies_files()?;
        let mut lines = self.preamble_lines();
        for f in &funcs {
            lines.extend(self.function_lines(f, &emitted, &mut bodies)?);
        }
        lines.extend(self.table_lines(&funcs));
        Ok(lines.join("\n"))
    }

    fn bodies_files(&self) -> io::Result<Vec<fs::File>> {
        self.bodies.iter().map(fs::File::open).collect()
    }

    /// The lines of FUNCS (`function_lines`), in order, built on all cores. Called a chunk
    /// or window at a time: building every function's lines up front held a second copy
    /// of the whole game's source beside the parsed bodies.
    fn lines_of(&self, funcs: &[&Function], emitted: &Emitted) -> io::Result<Vec<Vec<String>>> {
        let workers = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
        let per = funcs.len().div_ceil(workers).max(1);
        std::thread::scope(|s| {
            let parts: Vec<_> = funcs
                .chunks(per)
                .map(|part| {
                    s.spawn(move || {
                        // Each thread reads through its own handles (a shared one has one offset).
                        let mut bodies = self.bodies_files()?;
                        part.iter()
                            .map(|f| self.function_lines(f, emitted, &mut bodies))
                            .collect::<io::Result<Vec<_>>>()
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(funcs.len());
            for h in parts {
                out.extend(h.join().unwrap()?);
            }
            Ok(out)
        })
    }

    /// The source split into chunk files (`write_source_files`): every `max_lines` lines
    /// (PS3RECOMP_CHUNK_LINES overrides it), or with `chunks > 0` that many files cut by
    /// guest code bytes plus `<base>_table<ext>`. Returns the paths that make up the output.
    pub fn write_source_files(
        &self,
        out_dir: &Path,
        base: &str,
        ext: &str,
        max_lines: usize,
        chunks: usize,
    ) -> io::Result<Vec<PathBuf>> {
        let funcs = self.emit_functions();
        let emitted = Emitted::new(&funcs);
        let preamble = self.preamble_lines();
        let max_lines = std::env::var("PS3RECOMP_CHUNK_LINES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(max_lines);
        let mut written = Vec::new();
        let mut changed = 0;
        let mut chunk_idx = 0;
        let mut flush =
            |body: &[String], trailer: &[String], name: Option<String>| -> io::Result<()> {
                let path =
                    out_dir.join(name.unwrap_or_else(|| format!("{base}_{chunk_idx:03}{ext}")));
                let text = (preamble.iter().chain(body).chain(trailer))
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join("\n");
                let new = write_if_changed(&path, text.as_bytes())?;
                changed += usize::from(new);
                println!(
                    "  {} {} ({} lines)",
                    if new { "wrote" } else { "unchanged" },
                    path.file_name().unwrap().to_string_lossy(),
                    preamble.len() + body.len() + trailer.len()
                );
                written.push(path);
                chunk_idx += 1;
                Ok(())
            };
        let n = funcs.len();
        if chunks > 0 {
            let mut by_addr = funcs.clone();
            by_addr.sort_by_key(|f| f.start);
            let size = |f: &Function| (i64::from(f.end) - i64::from(f.start)).max(4);
            let total = by_addr.iter().map(|f| size(f)).sum::<i64>().max(1);
            let mut groups: Vec<Vec<&Function>> = vec![Vec::new(); chunks];
            let mut acc = 0i64;
            for f in by_addr {
                let k = ((acc * chunks as i64 / total) as usize).min(chunks - 1);
                groups[k].push(f);
                acc += size(f);
            }
            let mut done = 0;
            for (k, group) in groups.iter().enumerate() {
                let mut cur = Vec::new();
                for def in self.lines_of(group, &emitted)? {
                    if done % 10000 == 0 {
                        println!("  ... emitting {done}/{n} functions");
                    }
                    cur.extend(def);
                    done += 1;
                }
                if preamble.len() + cur.len() > max_lines {
                    println!(
                        "  WARNING: chunk {k} has {} lines (> {max_lines}); raise --chunks for MSVC",
                        preamble.len() + cur.len()
                    );
                }
                flush(&cur, &[], Some(format!("{base}_{k:03}{ext}")))?;
            }
            flush(
                &[],
                &self.table_lines(&funcs),
                Some(format!("{base}_table{ext}")),
            )?;
            println!("  {changed} of {} source files changed", written.len());
            return Ok(written);
        }
        let mut cur: Vec<String> = Vec::new();
        let mut cur_len = preamble.len();
        let mut i = 0;
        for window in funcs.chunks(WINDOW) {
            for def in self.lines_of(window, &emitted)? {
                if i % 10000 == 0 {
                    println!("  ... emitting {i}/{n} functions");
                }
                i += 1;
                if !cur.is_empty() && cur_len + def.len() > max_lines {
                    flush(&cur, &[], None)?;
                    cur.clear();
                    cur_len = preamble.len();
                }
                cur_len += def.len();
                cur.extend(def);
            }
        }
        flush(&cur, &self.table_lines(&funcs), None)?;
        println!("  {changed} of {} source files changed", written.len());
        Ok(written)
    }
}

/// Functions whose lines are built at once in the line-count split: enough to keep every
/// core busy, few enough that their lines (about 50 KB of text a function on a whole game,
/// held as one string per line) stay small beside the chunk being written.
const WINDOW: usize = 512;

/// The emitted functions by start address, and their address order.
struct Emitted<'a> {
    by_addr: HashMap<u32, &'a Function>,
    sorted: Vec<u32>,
    index: HashMap<u32, usize>,
}

impl<'a> Emitted<'a> {
    fn new(funcs: &[&'a Function]) -> Self {
        let by_addr: HashMap<u32, &Function> = funcs.iter().map(|f| (f.start, *f)).collect();
        let mut sorted: Vec<u32> = by_addr.keys().copied().collect();
        sorted.sort_unstable();
        let index = sorted.iter().enumerate().map(|(i, a)| (*a, i)).collect();
        Self {
            by_addr,
            sorted,
            index,
        }
    }
}

/// Write CONTENTS to PATH unless it holds them already, through a `.tmp` beside it, so an
/// unchanged file keeps its mtime. Returns whether it wrote.
pub fn write_if_changed(path: &Path, contents: &[u8]) -> io::Result<bool> {
    if fs::read(path).is_ok_and(|old| old == contents) {
        return Ok(false);
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    fs::write(&tmp, contents)?;
    fs::rename(&tmp, path)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    const SET7: &str = "{ int32_t a = (int32_t)ctx->gpr[3]; int32_t b = 0; uint32_t cr_val = (a < b) ? 8 : (a > b) ? 4 : 2; ctx->cr = (ctx->cr & ~(0xFu << 0)) | (cr_val << 0); }";

    #[test]
    fn fuses_an_adjacent_compare_and_forward_branch() {
        let body = s(&[
            SET7,
            "if (((ctx->cr >> 0) & 2)) goto loc_10;",
            "ctx->gpr[4] = 1;",
            "loc_10:",
            "return;",
        ]);
        let out = fuse_cr(&body);
        assert_eq!(
            out[0],
            "if ((((int32_t)ctx->gpr[3]) == (0))) goto loc_10;  /* CR fusion: int32_t cmp, field shift 0 */"
        );
        assert_eq!(out.len(), 4);
    }

    #[test]
    fn refuses_a_backward_branch_and_a_later_read() {
        let back = s(&["loc_10:", SET7, "if (((ctx->cr >> 0) & 2)) goto loc_10;"]);
        assert_eq!(fuse_cr(&back), back);
        let read = s(&[
            SET7,
            "if (((ctx->cr >> 0) & 2)) goto loc_10;",
            "loc_10:",
            "ctx->gpr[5] = (ctx->cr >> 0) & 1;",
        ]);
        assert_eq!(fuse_cr(&read), read);
    }

    #[test]
    fn fp_compares_keep_the_nan_form() {
        let c = crval_to_c(
            "(a != a || b != b) ? 1 : (a < b) ? 8 : (a > b) ? 4 : 2",
            2,
            "double",
            "x",
            "y",
        );
        assert_eq!(
            c.as_deref(),
            Some("(!((x) != (x) || (y) != (y)) && !((x) < (y)) && !((x) > (y)))")
        );
    }
}

#[cfg(test)]
mod body_form_tests {
    use super::Lift;

    #[test]
    fn a_file_range_body_emits_like_its_text() {
        let dir = std::env::temp_dir().join(format!("ppu-emit-bodies-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("other"), "").unwrap();
        std::fs::write(dir.join("bodies"), "xxctx->gpr[3] = 1;\nreturn;yy").unwrap();
        let source = |body: serde_json::Value, files: &[&str]| {
            let mut l: Lift = serde_json::from_value(serde_json::json!({
                "header_name": "h.h", "header_preamble": "", "source_preamble": "",
                "functions": [{"name": "func_4", "start": 4, "end": 12, "body": body}],
            }))
            .unwrap();
            l.bodies = files.iter().map(|f| dir.join(f)).collect();
            l.source()
        };
        let inline = source("ctx->gpr[3] = 1;\nreturn;".into(), &[]).unwrap();
        let range = serde_json::json!({"file": 1, "at": 2, "len": 24});
        assert_eq!(source(range, &["other", "bodies"]).unwrap(), inline);
        // "file" defaults to the first; no files at all is an error.
        let first = serde_json::json!({"at": 2, "len": 24});
        assert_eq!(source(first.clone(), &["bodies"]).unwrap(), inline);
        assert!(source(first, &[]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
