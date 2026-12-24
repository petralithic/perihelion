//! `wasm-limits`: measures compiled WebAssembly against the limits every browser engine enforces
//! (the WebAssembly JS API's implementation limits, the same in V8, `SpiderMonkey` and
//! `JavaScriptCore`), so a lift that would not load in a browser is caught at build time.
//!
//! Takes `.o` objects (wasm-ld relocatable output, names from the `linking` symbol table) or linked
//! `.wasm` modules (names from the `name` section), files or directories. Prints the largest
//! function bodies and local counts and exits 1 when any function or module is over a limit.
//! Object bodies are measured before linking, with relocation fields padded to five bytes, so
//! they are an upper bound on the linked size.
//!
//! ```text
//! wasm-limits [--top N] PATH...
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use wasmparser::{KnownCustom, Linking, Name, Parser, Payload, SymbolInfo, TypeRef, ValType};

/// Largest function body, in bytes (JS API: "The maximum size of a function body").
const MAX_BODY: usize = 7_654_321;
/// Most locals in one function, parameters included as V8 counts them.
const MAX_LOCALS: u64 = 50_000;
/// Most functions in one module, imported and defined.
const MAX_FUNCTIONS: usize = 1_000_000;
/// Largest module V8 accepts, in bytes.
const MAX_MODULE: usize = 1 << 30;

/// One defined function's measurements.
struct Func {
    file: PathBuf,
    name: String,
    body: usize,
    locals: u64,
}

/// What one file holds.
struct FileStats {
    funcs: Vec<Func>,
    total_functions: usize,
    bytes: usize,
}

fn measure(path: &Path) -> Result<FileStats, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let err = |e: wasmparser::BinaryReaderError| format!("{}: {e}", path.display());
    let mut param_counts: Vec<u64> = Vec::new();
    let mut defined_types: Vec<u32> = Vec::new();
    let mut imported = 0u32;
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut bodies: Vec<(usize, u64)> = Vec::new();
    for payload in Parser::new(0).parse_all(&bytes) {
        match payload.map_err(err)? {
            Payload::TypeSection(r) => {
                for ty in r.into_iter_err_on_gc_types() {
                    param_counts.push(ty.map_err(err)?.params().len() as u64);
                }
            }
            Payload::ImportSection(r) => {
                for import in r.into_imports() {
                    if matches!(import.map_err(err)?.ty, TypeRef::Func(_)) {
                        imported += 1;
                    }
                }
            }
            Payload::FunctionSection(r) => {
                for ty in r {
                    defined_types.push(ty.map_err(err)?);
                }
            }
            Payload::CodeSectionEntry(body) => {
                let mut locals = 0u64;
                for decl in body.get_locals_reader().map_err(err)? {
                    let (count, _ty): (u32, ValType) = decl.map_err(err)?;
                    locals += u64::from(count);
                }
                bodies.push((body_len(&body), locals));
            }
            Payload::CustomSection(c) => match c.as_known() {
                KnownCustom::Linking(r) => {
                    for sub in r.subsections() {
                        if let Linking::SymbolTable(map) = sub.map_err(err)? {
                            for sym in map {
                                if let SymbolInfo::Func {
                                    index,
                                    name: Some(name),
                                    ..
                                } = sym.map_err(err)?
                                {
                                    names.entry(index).or_insert_with(|| name.to_owned());
                                }
                            }
                        }
                    }
                }
                KnownCustom::Name(r) => {
                    for sub in r {
                        if let Name::Function(map) = sub.map_err(err)? {
                            for naming in map {
                                let naming = naming.map_err(err)?;
                                names.insert(naming.index, naming.name.to_owned());
                            }
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
    let funcs = bodies
        .into_iter()
        .zip(&defined_types)
        .enumerate()
        .map(|(i, ((body, locals), &ty))| {
            let index = imported + u32::try_from(i).unwrap_or(u32::MAX);
            let params = param_counts.get(ty as usize).copied().unwrap_or(0);
            Func {
                file: path.to_owned(),
                name: names
                    .remove(&index)
                    .unwrap_or_else(|| format!("func[{index}]")),
                body,
                locals: locals + params,
            }
        })
        .collect::<Vec<_>>();
    Ok(FileStats {
        total_functions: imported as usize + defined_types.len(),
        funcs,
        bytes: bytes.len(),
    })
}

fn collect(path: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    if path.is_dir() {
        let mut entries = std::fs::read_dir(path)?
            .map(|e| e.map(|e| e.path()))
            .collect::<Result<Vec<_>, _>>()?;
        entries.sort();
        for entry in entries {
            collect(&entry, out)?;
        }
    } else if path.extension().is_some_and(|e| e == "o" || e == "wasm") {
        out.push(path.to_owned());
    }
    Ok(())
}

fn main() -> ExitCode {
    let mut top = 10usize;
    let mut paths = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--top" {
            top = args.next().and_then(|n| n.parse().ok()).unwrap_or(top);
        } else if arg == "-h" || arg == "--help" {
            println!(
                "wasm-limits [--top N] PATH...  (objects .o or modules .wasm, files or directories)"
            );
            return ExitCode::SUCCESS;
        } else {
            paths.push(PathBuf::from(arg));
        }
    }
    let mut files = Vec::new();
    for p in &paths {
        if let Err(e) = collect(p, &mut files) {
            eprintln!("wasm-limits: {}: {e}", p.display());
            return ExitCode::from(2);
        }
    }
    if files.is_empty() {
        eprintln!("wasm-limits: no .o or .wasm files given");
        return ExitCode::from(2);
    }
    let mut all = Vec::new();
    let mut over = false;
    for file in &files {
        match measure(file) {
            Ok(stats) => {
                let is_module = file.extension().is_some_and(|e| e == "wasm");
                if is_module && (stats.bytes > MAX_MODULE || stats.total_functions > MAX_FUNCTIONS)
                {
                    println!(
                        "OVER module {}: {} bytes, {} functions",
                        file.display(),
                        stats.bytes,
                        stats.total_functions
                    );
                    over = true;
                }
                all.extend(stats.funcs);
            }
            Err(e) => {
                eprintln!("wasm-limits: {e}");
                return ExitCode::from(2);
            }
        }
    }
    let total_body: usize = all.iter().map(|f| f.body).sum();
    println!(
        "{} files, {} defined functions, {total_body} bytes of function bodies",
        files.len(),
        all.len()
    );
    for f in all
        .iter()
        .filter(|f| f.body > MAX_BODY || f.locals > MAX_LOCALS)
    {
        println!(
            "OVER {} {}: body {} bytes (limit {MAX_BODY}), {} locals (limit {MAX_LOCALS})",
            f.file.display(),
            f.name,
            f.body,
            f.locals
        );
        over = true;
    }
    let mut by_body: Vec<&Func> = all.iter().collect();
    by_body.sort_unstable_by_key(|f| std::cmp::Reverse(f.body));
    println!("largest bodies:");
    for f in by_body.iter().take(top) {
        println!("  {:>10} bytes {:>7} locals  {}", f.body, f.locals, f.name);
    }
    by_body.sort_unstable_by_key(|f| std::cmp::Reverse(f.locals));
    println!("most locals:");
    for f in by_body.iter().take(top) {
        println!("  {:>10} bytes {:>7} locals  {}", f.body, f.locals, f.name);
    }
    if over {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

/// A function body's size in bytes, its locals declarations included.
fn body_len(body: &wasmparser::FunctionBody<'_>) -> usize {
    let range = body.range();
    usize::try_from(range.end - range.start).unwrap_or(usize::MAX)
}
